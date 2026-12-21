

class BandOpticalBaselineSolver(torch.nn.Module):
    """Non-energetic Kubo-Greenwood and length-gauge SHG on one shared frame.

    The orbital frame, occupation count, spin multiplicity and units are
    explicit. Both backends use identical contractions. Forward acts on one
    packed row, onsite first. The band path is never an integration mesh.
    """
    def __init__(self, cfg=None, *, k_chunk_size=512):
        super().__init__()
        self.local_fields = bool(getattr(cfg, "optical_local_fields", False))
        self.microscopic = bool(getattr(cfg, "optical_microscopic_fields", False))
        self.shg_quadrature = _ipa_shg_rule(cfg)
        self.mixing_rule = _ipa_mixing_rule(cfg)
        self.field_model = _ipa_field_model(cfg)
        self.local_fields = self.local_fields or self.field_model in ("gaussian_all","site_all","transition")
        if self.microscopic and (self.local_fields or not getattr(cfg,"optical_frozen_frame",False)):
            raise ValueError("Supply a frozen frame for microscopic fields and disable dipole screening")
        self.k_grid = int(getattr(cfg, "optical_k_grid", 6))
        self._cache_velocity_bytes=6<<20
        policy = getattr(cfg,"optical_mesh_policy","fixed")
        axes = getattr(cfg,"optical_axis_policy","prior")
        if axes not in ("prior","electronic","calibrate") or (axes!="prior" and not getattr(cfg,"optical_frozen_frame",False)):
            raise ValueError("Electronic axis policies require a frozen frame")
        basis = getattr(cfg,"optical_pole_model","continuum")
        if basis not in _CLOSURE_CHOICES["optical_pole_model"] or (basis!="continuum" and not getattr(cfg,"optical_frozen_frame",False)):
            raise ValueError("Use the continuum basis or supply a frozen frame for the electronic optical basis")
        pair = getattr(cfg,"optical_pair_model","none")
        span = float(getattr(cfg,"optical_pair_span_ev",.1))
        if (pair not in _CLOSURE_CHOICES["optical_pair_model"] or (pair!="none" and axes=="prior")
                or not math.isfinite(span) or span<1.e-6):
            raise ValueError("Pair physics requires frozen electronic axes and a finite energy support >= 1e-6 eV")
        self.adaptive=policy=="adaptive"
        self.rigid=policy=="rigid_stars"
        self.cubature=self.rigid or policy=="cubature"
        if self.cubature and getattr(cfg,"optical_frozen_frame",False):
            raise ValueError("Positive optical cubature requires a live Hamiltonian")
        if policy not in _CLOSURE_CHOICES["optical_mesh_policy"] or (policy=="archive" and not getattr(cfg,"optical_frozen_frame",False)):
            raise ValueError("Per-structure optical meshes require a frozen electronic archive")
        if self.adaptive and getattr(cfg,"optical_frozen_frame",False):
            raise ValueError("Adaptive re-evaluation requires live Hamiltonian blocks")
        self.window = float(getattr(cfg, "optical_band_window_ev", 8.))
        self.eta = float(getattr(cfg, "optical_eta_ipa_ev", .08))
        self.spinor = bool(getattr(cfg, "enable_soc", False))
        # Keep old fixed and archive reductions bitwise identical. On
        # adaptive meshes use the scratch-space limit to batch small pencils.
        self.chunk = min(512 if self.adaptive or self.cubature else 16,int(k_chunk_size))
        if (self.k_grid < 1 or self.chunk < 1 or not math.isfinite(self.eta) or self.eta < 1.e-5
                or not math.isfinite(self.window) or self.window <= 0.):
            raise ValueError("IPA needs a positive k mesh and energy window, and eta >= 1e-5 eV")

    @staticmethod
    def covariant_operators(hj, sj=None, position=None, *, xp=torch, return_vectors=False):
        """Return energies, hbar v_a, D_b(hbar v_a) and F_ba in one eigenframe.

        Supply complete Hermitian matrix derivatives, with shape (k,10,b,b,2)
        in the order 0,x,y,z,xx,xy,xz,yy,yz,zz. H is in eV, k in inverse
        angstrom. Omit S only in a constant orthonormal metric. The explicit
        connection is (B_a, d_b B_a) in angstrom and angstrom squared, with
        3 and (3,3) Cartesian entries respectively. In the cell gauge B
        is the Fourier sum of <p0|r-R/2|qR>. In the orbital-centre gauge
        use the residual about the two centres instead. Never mix gauges.

        Use all orbitals and a consistent energy zero for H and its derivatives.
        With no B, position is represented by the metric connection alone.
        The optional last output is the generalized eigenvector matrix.
        """
        shape=tuple(hj.shape)
        if (len(shape)!=5 or shape[1]!=10 or shape[-1]!=2 or shape[2]!=shape[3]
                or not shape[0] or not shape[2] or hj.dtype not in (xp.float32,xp.float64)
                or (sj is not None and (tuple(sj.shape)!=shape or sj.dtype!=hj.dtype))):
            raise ValueError("Supply H and optional S with six independent second derivatives")
        if position is not None:
            if (not isinstance(position,(tuple,list)) or len(position)!=2 or
                    any(t is None or t.dtype!=hj.dtype or tuple(t.shape)!=(shape[0],*axes,*shape[2:])
                        for t,axes in zip(position,((3,),(3,3))))):
                raise ValueError("Supply B_a and d_b B_a in the same basis as H and S")
            position=tuple(position)
        e,c=_band_eigh(hj[:,0],None if sj is None else sj[:,0],xp)
        values=_ipa_in_frame(e,c,hj,sj,xp,position,curvature=True)
        return (*values,c) if return_vectors else values

    transport_velocity_jet = staticmethod(_kp_displace)
    path_from_velocity_grid = staticmethod(_kp_path)

    @staticmethod
    def neutral_fermi_level(energies,occupied,*,kbt_ev=_IPA_KBT_EV,multiplicity=None,xp=torch):
        """Uniform quadrature or positive integer stars. No optical or band labels."""
        if multiplicity is not None:
            w = np.asarray(multiplicity.detach().cpu() if torch.is_tensor(multiplicity) else multiplicity)
            if (w.shape!=(energies.shape[0],) or w.dtype.kind not in "iu" or np.any(w<=0)
                    or (energies.dtype != xp.float64 and int(w.sum())*energies.shape[1]>2**24)):
                raise ValueError("Use positive integer star counts, and float64 beyond the exact count range")
            multiplicity = w
        return _ipa_chemical_potential(energies,occupied,xp,kbt_ev,multiplicity=multiplicity)

    @staticmethod
    def energy(like):
        return like*0.

    @staticmethod
    def compute_velocities(h, s, row, points, positions, cell, xp=torch, *, second=True, site=None,
                           position_residual=None, _feedback=False, _frame=None):
        phase = None if _frame is None else _frame[0]
        if position_residual is not None:
            if site is not None or tuple(position_residual.shape) != (len(row.pairs), 3, *h.shape[1:]):
                raise ValueError("Supply the complete residual position operator once, shape (blocks,3,d,d,2)")
            if phase is None:
                phase = _band_phase(points, row.offset, h, xp)
            site = _ipa_position_jet(position_residual, row, points, positions, cell, phase, second, xp)
        elif site is not None and _band_support(row) is not None:
            site = row.orbitals.project(site,xp)
        jet = _ipa_jet(h, s, row, points, positions, cell, xp, second=second, phase=phase)
        if _frame is not None:
            if _feedback is not False:
                raise ValueError("A frozen electronic frame has no live feedback")
            return _ipa_in_frame(*_frame[1:],*jet,xp,site)
        return _ipa_jet_frames(*jet,xp,site,_feedback) if _feedback is not False else _ipa_rotate_jet(*jet,xp,site)

    @staticmethod
    def kubo_greenwood(e, vel, occupied, omega, eta, xp=torch, *, shift=0., resonant_only=False):
        t, r, _ = _ipa_transitions(e, vel, None, occupied, xp)
        return _ipa_kg_stream(t, r, omega, eta, xp, shift=shift, resonant_only=resonant_only)

    @staticmethod
    def aversa_sipe(e, vel, curvature, occupied, omega, eta, xp=torch, *, shift=0., quadrature="product"):
        """One complete, equally weighted mesh. Returns the per-spin sum.
        The periodic ward rule requires a complete torus or a representative
        quadrature enclosing both time-reversed partners.
        """
        t, r, y = _ipa_transitions(e, vel, curvature, occupied, xp)
        if quadrature=="ward":
            return _ipa_ward_sum(*_ipa_ward_tile(t+shift,r,y,vel,omega,eta,xp,False,None,None),xp)
        if quadrature!="product":
            raise ValueError("Unknown SHG quadrature")
        return _ipa_as_stream(t+shift, r, y, vel, omega, eta, xp)

    def from_position_matrices(self, h, s, dipoles, occupied, grids, xp=torch, *, eta=None):
        """0D reference with full finite-basis dipoles. Inputs are pairs.
        H is in eV and S is dimensionless (None for identity).
        """
        if not 0 < occupied < h.shape[0] or tuple(dipoles.shape) != (3, *h.shape):
            raise ValueError("0D IPA needs occupied and empty levels and three AO position matrices")
        frame = _ipa_dipole_jet(h, s, dipoles, xp,feedback=True)
        return self._integrate(lambda _: frame, [(0, 1)], frame[0], occupied, grids,
                               self.eta if eta is None else eta, xp, dimension=0)

    def lossless_static(self,h,s,row,positions,cell,pbc,*,xp=torch,spinor=None,site=None,
                        time_reversal=None,position_residual=None):
        """Direct insulating electronic derivatives in the static limit.

        Keep the original broadened spectra separate. Both returned tensors
        use the extensive convention of FrozenOpticalTransitions.
        """
        zero = _barray(np.zeros(1),h,xp)
        out = self.forward(h,s,row,positions,cell,pbc,{"shg":zero},xp=xp,eta=0.,
                           spinor=spinor,site=site,time_reversal=time_reversal,
                           position_residual=position_residual)
        return {"alpha":out["alpha"],"shg":out["shg"][0,...,0]}
    def forward(self, h, s, row, positions, cell, pbc, grids, *, xp=torch, eta=None, seed=None,
                bse_shift=0., shg_shift=0., observed_eta=None, points=None, spinor=None, site=None,
                time_reversal=None, position_residual=None, edge_witness=None, _frozen=None, _probed=False, _evidence=None,
                _feedback=None, rule=None, shells=None, _panels=None, observation_delta=None):
        """Return extensive IPA increments per cell. Project exactly once at fusion."""
        if _epc_guard_digits(h, xp):
            # Resolved weak odd tensors can be orders smaller than opposite
            # directions at k and -k. Keep the eigensolver's guard digits
            # until these terms cancel. Public tensors retain input precision.
            with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
                def high(x):
                    if xp is torch:
                        return x.double() if torch.is_tensor(x) else x
                    return _mlx_epc_wide(x)
                result = self.forward(high(h), high(s), row, high(positions), high(cell), pbc,
                                      {k: high(g) for k, g in grids.items()}, xp=xp, eta=high(eta),
                                      seed=seed, bse_shift=high(bse_shift), shg_shift=high(shg_shift),
                                      observed_eta=high(observed_eta), points=points, spinor=spinor, site=high(site),
                                      observation_delta=high(observation_delta),
                                      time_reversal=time_reversal, position_residual=high(position_residual),
                                      edge_witness=None if edge_witness is None else tuple(high(z) for z in edge_witness),
                                      _frozen=_frozen,_probed=_probed,_feedback=_feedback,
                                      rule=rule,shells=shells,_panels=_panels,
                                      _evidence=None if _evidence is None else tuple(high(z) for z in _evidence))
                return ({k: q.float() for k, q in result.items()} if xp is torch else _mlx_epc_features(result))
        n = h.shape[1]*(row.nodes.stop-row.nodes.start)
        if not 0 < row.occupied < _physical_bands(row,n):
            raise ValueError("IPA needs a supplied n_occupied in the Hamiltonian spin frame")
        reciprocal = (bool(row.real_hopping) if time_reversal is None else bool(time_reversal))
        torus = points is None
        weights=None
        divisions=self.k_grid
        star=None
        if self.cubature:
            if not isinstance(rule,OpticalKRule) or not reciprocal or not torus:
                raise ValueError("Positive optical cubature needs a time-reversal symmetric pencil and one OpticalKRule per graph")
            divisions=int(rule.verify().mesh)
            order=rule.check(row,positions,cell,pbc,h.shape[1],self.spinor if spinor is None else spinor)
            full=_ipa_quadrature(tuple(map(bool,pbc)),divisions)
            if not _probed:
                edge_witness=_ipa_edge_witness(h,s,row,pbc,reciprocal,xp,edge_witness)
            stop=torch.detach if xp is torch else mx.stop_gradient
            if (self.shg_quadrature!="ward" and rule.isolated(stop(h),None if s is None else stop(s),row,order)):
                points,weights=full[rule.ids],rule.weight
                if (self.rigid and s is None and not rule.spinor and shells and site is None and
                        _band_support(row) is None and sum(2*l+1 for l in shells)==h.shape[1]):
                    star=_optical_star_plan(rule,row,shells)
                    if star is not None:
                        # This option fixes the supplied decorated motif. It
                        # is inappropriate for strain or position derivatives.
                        # Reject genuine symmetry breaking, including an
                        # incompatible dipole frame, before using any orbit.
                        field=_ipa_star_project(h,star,xp)
                        electric=(None if position_residual is None else
                                  _ipa_star_project(position_residual,star,xp,dipole=True))
                        def unchanged(a,b):
                            normal=xp.max(xp.abs(stop(a)))
                            return xp.max(xp.abs(stop(a)-stop(b)))<=64.*(2.**-23)*normal+1.e-10
                        good=unchanged(h,field)
                        if electric is not None:good=good & unchanged(position_residual,electric)
                        if bool(good.item()) and rule.isolated(stop(field),None,row,order):
                            original=h,position_residual,positions,cell
                            h,position_residual=field,electric
                            positions=_barray(rule.pose[:-3,1:],h,xp)
                            cell=_barray(rule.pose[-3:,1:],h,xp)
                            points,weights=full[star[0]],star[1]
                        else:star=None
                probes=full[rule.probes]
                if len(probes):
                    hq=_bloch_blocks(stop(h),row,probes,xp)
                    sq=None if s is None else _bloch_blocks(stop(s),row,probes,xp)
                    edges=_ipa_extrema(_band_values(hq,sq,xp),row.occupied,xp)
                    edge_witness=_ipa_union(edges,edge_witness,xp)
            else:
                points=full[:len(full)//2] if len(full)%2==0 else full
        elif rule is not None:
            raise ValueError("Select optical_mesh_policy='cubature' to use a positive rule")
        if points is None:
            if not _probed:
                edge_witness = _ipa_edge_witness(h, s, row, pbc, reciprocal, xp, edge_witness)
            points = _ipa_mesh(pbc, self.k_grid, seed)
            # A nonmagnetic partner conjugates the full orbital residue,
            # never its retarded denominator. Use the entire mesh in a
            # magnetic field, and keep the correct Gamma weight on odd grids.
            if reciprocal and len(points) % 2 == 0:
                sampled = seed is not None and self.k_grid**sum(map(int, pbc)) > 24
                points = points[::2] if sampled else points[:len(points)//2]
        elif reciprocal and not self.cubature and not np.array_equal(-points[::-1], points):
            reciprocal = False
        if (not len(points) or not np.isfinite(points).all() or
                np.any(np.abs(np.asarray(points)[:, ~np.asarray(pbc, bool)]) > 1.e-10)):
            raise ValueError("IPA mesh has a nonperiodic component or invalid k point")
        second = "shg" in grids
        # Reserve scratch for the moving frame, mixed SHG vertices and the
        # resonant coefficients. No upper bound on N or atom-count exclusion.
        scalar = 8 if h.dtype == xp.float64 else 4
        chunk = max(1, min(self.chunk, (16 << 20)//(scalar*n*n*(480 if second else 100))))
        # Reuse only within the matching MLX forward/first adjoint. The
        # spectrum canvas is small; never cache all k-resolved jets.
        saved=None if _panels is None else _panels.get("occupation")
        def matches(grid):
            return saved is not None and np.array_equal(saved[0],grid)
        def sample(grid):
            parts=[(j,min(len(grid),j+chunk)) for j in range(0,len(grid),chunk)]
            inputs=h,s,positions,cell,site,position_residual
            def build(part,values=inputs,grad=False if _frozen is not None else _feedback):
                a,b=part
                H,S,x,C,local,vertex=values
                return self.compute_velocities(H,S,row,grid[a:b],x,C,xp,second=second,
                                              site=local,position_residual=vertex,_feedback=grad)
            live=_frozen is None and _ipa_feedback_active(h,s,xp,_feedback)
            stream=xp is not torch and live and len(parts)>2
            if not stream and len(grid)*n*n*scalar*(24 if second else 6)<=self._cache_velocity_bytes:
                frames={tile:build(tile) for tile in parts}
                return frames.__getitem__,parts,_bcat([frames[tile][0]for tile in parts],0,xp),None
            # Scanning energies and differentiating velocity jets have
            # different memory costs. Never keep all jets for the VJP.
            levels=_ipa_stream_levels(h,s,row,grid,parts,xp,live,bridge=_panels is not None,
                                      reference=saved[1] if matches(grid) else None)
            return build,parts,levels,inputs if stream else None
        read,tiles,levels,source=sample(points)
        if torus:
            track=[] if self.adaptive and any(pbc) else None
            if matches(points):
                edge_witness=saved[2]
            else:
                edge_witness=_ipa_hopping_guard(h,s,row,pbc,points,divisions,levels,
                                                edge_witness,xp,_evidence,track=track)

            if weights is not None:
                a,b,_=_ipa_union(_ipa_extrema(stop(levels),row.occupied,xp),edge_witness,xp)
                if not bool((b-a>_IPA_DEG_EV).item()):
                    # A path or an off-mesh witness can close the gap even
                    # if the compressed mesh itself remained isolated.
                    # Restore uniform Fermi weights for neutrality and Drude.
                    weights=None
                    if star is not None:
                        h,position_residual,positions,cell=original
                        star=None
                    points=full[:len(full)//2] if len(full)%2==0 else full
                    read,tiles,levels,source=sample(points)
            if track is not None:
                bounds=_ipa_union(_ipa_extrema(levels,row.occupied,xp),edge_witness,xp)
                stop=torch.detach if xp is torch else mx.stop_gradient
                if bool(stop(bounds[1]-bounds[0]>_IPA_DEG_EV).item()):
                    class GapClosure(Exception):
                        pass
                    pilot=tuple(stop(x) for x in bounds)
                    def witness(q):
                        nonlocal pilot
                        args=(stop(h),None if s is None else stop(s),row,q,stop(positions),stop(cell),xp)
                        e,v,_=self.compute_velocities(*args,second=False,site=None if site is None else stop(site),
                                 position_residual=None if position_residual is None else stop(position_residual))
                        t,r,_=_ipa_transitions(e,v,None,row.occupied,xp)
                        # No discarded node, including a coarse trial
                        # replaced by its children, may hide a crossing.
                        pilot=_ipa_union(_ipa_extrema(stop(e),row.occupied,xp),pilot,xp)
                        if bool((pilot[1]-pilot[0]<=_IPA_DEG_EV).item()):
                            raise GapClosure()
                        z=_mlx_numpy_of(stop(r))
                        return (z[...,0]+1.j*z[...,1]).transpose(0,2,3,1),_mlx_numpy_of(stop(t))
                    track.extend(_ipa_edge_probes(tuple(map(bool,pbc)),False))
                    try:
                        rule=_ipa_subcells(points,track,_mlx_numpy_of(stop(cell)),pbc,self.k_grid,witness,chunk)
                    except GapClosure:
                        rule=None
                    edge_witness=pilot
                    if rule is not None:
                        q,mass=rule
                        fine,parts,t,alternate=sample(q)
                        span=_ipa_union(_ipa_extrema(t,row.occupied,xp),pilot,xp)
                        if bool(stop(span[1]-span[0]>_IPA_DEG_EV).item()):
                            read,tiles,levels,source=fine,parts,t,alternate
                            weights=mass
                        # A new crossing may veto insulating SHG. The
                        # carrier response retains uniform Fermi weights.
                        edge_witness=span
        if (_panels is not None and not self.adaptive and _feedback is False and
                len(tiles)>2 and math.prod(levels.shape)*scalar<=(2<<20)):
            edges=None if edge_witness is None else tuple(mx.stop_gradient(z)for z in edge_witness)
            mx.eval(levels,edges or ())
            _panels["occupation"]=(np.array(points,copy=True),mx.stop_gradient(levels),edges)
        result=self._integrate(read, tiles, levels, row.occupied, grids,
                               self.eta if eta is None else eta, xp, dimension=sum(map(int, pbc)),
                               bse_shift=bse_shift, shg_shift=shg_shift, observed_eta=observed_eta, spinor=spinor,
                               observation_delta=observation_delta,
                               reciprocal=reciprocal, frozen=_frozen, edge_witness=edge_witness, cell_weights=weights,
                               edge_grad=_feedback is not False,source=source,bank=_panels)
        return _ipa_star_output(result,star,xp)

    def _integrate(self, read, tiles, levels, occ, grids, eta, xp, *, dimension, bse_shift=0.,
                   shg_shift=0., observed_eta=None, spinor=None, reciprocal=False, frozen=None, edge_witness=None,
                   cell_weights=None, edge_grad=True, source=None, bank=None, observation_delta=None):
        count=levels.shape[0] if cell_weights is None else float(np.sum(cell_weights))
        scale = (1. if (self.spinor if spinor is None else spinor) else 2.)/count
        live=edge_grad and frozen is None and _ipa_feedback_active(levels,None,xp,None)
        mesh = _inline_edge_extrema(levels,occ,xp,direct=True) if live else _ipa_extrema(levels,occ,xp)
        vbm, cbm, direct = _ipa_union(mesh, edge_witness, xp)
        if live and edge_witness is not None:
            # Off-mesh witnesses veto occupations. A duplicate detached
            # probe cannot remove half the tangent of a measured extremum.
            stop=_ArrayOps(xp,levels).stop
            eps=1.e-10 if levels.dtype==xp.float64 else 1.e-5
            def guarded(value,sample):
                y=stop(value)
                x=stop(sample)
                return y+xp.where(xp.abs(y-x)<=eps,sample-x,xp.zeros_like(sample))
            vbm,cbm,direct=tuple(guarded(y,x) for y,x in zip((vbm,cbm,direct),mesh))
        eg = cbm-vbm
        opened = eg > _IPA_DEG_EV
        if isinstance(eta,(int,float)) and eta==0. and not bool(opened.item()):
            raise ValueError("Static IPA requires an isolated valence subspace")
        zero = xp.zeros_like(eg)
        # A negative scissor may not reverse occupations. A metal has no
        # globally isolated occupied manifold for insulating SHG.
        def safe_shift(value):
            shift = value+zero
            return xp.where(opened & (eg+shift > _IPA_DEG_EV), shift, zero)
        bse, shg = safe_shift(bse_shift), safe_shift(shg_shift)
        mu = None
        host_open = None
        if cell_weights is not None:
            host_open=True   # checked on the fine mesh as well
        elif xp is torch and levels.device.type == "cpu":
            host_open = bool(opened.detach())
        elif xp is not torch and frozen is not None:
            host_open = bool(mx.stop_gradient(opened).item())
        if not host_open:
            mu = _ipa_chemical_potential(levels, occ, xp)
        dc = zero.reshape(1)
        state = {}
        def accumulate(name, x):
            state[name] = state[name]+x if name in state else x
        if "shg" in grids and host_open is False:
            # There is no isolated valence bundle. Do not pay the cost of
            # a three-band response, even at the unresolved Fermi crossing.
            grid = grids["shg"]
            shape = (len(grid), 3, 3, 3, 6 if frozen else 2)
            state["shg"] = xp.zeros_like(zero).reshape(1,1,1,1,1)+_barray(np.zeros(shape), levels, xp)
        def portion(tile,frame,params,add,ids=None):
            e,v,w=frame[:3]
            mu,eta,bse,shg,observed_eta,readout,grids=params
            if ids is None:
                record=add
            else:
                stop=_ArrayOps(xp,e).stop
                def record(key,value):
                    add(key,value-stop(value))
            if mu is None:
                t, r, _ = _ipa_transitions(e, v, None, occ, xp)
                tw = None
                if cell_weights is not None:
                    quadrature=_barray(np.sqrt(cell_weights[slice(*tile)]),e,xp)
                    if ids is not None:quadrature=quadrature[ids]
                    r=r*quadrature[:,None,None,None,None]
            else:
                t, r, tw, mp = _ipa_metal(e, v, mu, occ, opened, xp)
                if dimension:
                    record("plasma", mp)
            def linear(grid, damping, shift=0., observable=False):
                return _ipa_kg_stream(t, r, grid, damping, xp, weights=tw, shift=shift, resonant_only=observable,
                                      reciprocal=reciprocal, frozen=frozen, window=self.window)
            static = linear(dc, eta)[0]
            record("alpha", static[..., 0])
            if self.field_model=="transition":
                # r already includes the subcell quadrature. With opened
                # true all occupation differences retained by r are one.
                # In a conductor the signed field is disabled entirely.
                weight=2.*xp.sum(r*r,axis=(1,-1))
                def static_trace(x):
                    safe=x>_IPA_DEG_EV
                    return xp.sum(xp.where(safe,weight/xp.where(safe,x,1.),0.))
                record("lf_sum",static_trace(t))
                record("lf_sum_shg",static_trace(t+shg))
            if frozen:
                record("alpha_eta", static[..., 4])
            if "rpa" in grids:
                record("rpa", linear(grids["rpa"], eta))
            if "bse" in grids:
                record("bse", linear(grids["bse"], eta, bse))
                if observed_eta is not None:
                    moment = bse if readout is None else bse-readout
                    record("bse_observed", linear(grids["bse"], observed_eta, moment, True))
            if "shg" in grids and host_open is not False:
                # Stop before forming nonlinear vertices at a Fermi crossing.
                # The public mask then selects the trained pole response.
                z = xp.where(opened, v, xp.zeros_like(v))
                q = xp.where(opened, w, xp.zeros_like(w))
                dt, dp, dy = _ipa_transitions(e, z, q, occ, xp)
                if cell_weights is not None:
                    # Both the mixed term r*D r and the three-band term
                    # r*L r are bilinear. Weight the oscillator measure
                    # exactly once. The velocity operator is unchanged.
                    dp=dp*quadrature[:,None,None,None,None]
                    dy=dy*quadrature[:,None,None,None,None,None]
                if self.shg_quadrature=="ward" and dimension:
                    terms = _ipa_ward_tile(dt+shg,dp,dy,z,grids["shg"],eta,xp,reciprocal,frozen,self.window)
                    for name, value in zip(("shg","ward_profile","ward_defect","ward_mass"),terms):
                        record(name,value)
                else:
                    record("shg", _ipa_as_stream(dt+shg, dp, dy, z, grids["shg"], eta, xp, reciprocal, frozen, self.window))
                if self.local_fields:
                    record("lf_in", linear(grids["shg"], eta, shg))
                    record("lf_out", linear(2.*grids["shg"], 2.*eta, shg))
        # A custom VJP may retain collect. Never close over the total
        # it produces: that would form a cycle through its own outputs.
        def collect(tile,frame,params,add):
            portion(tile,frame,params,add)
            if len(frame)>3:
                stop=_ArrayOps(xp,frame[0]).stop
                fixed=tuple(stop(x)if hasattr(x,"dtype")else x for x in params[:-1])
                auxiliary=(*fixed,{name:stop(q)for name,q in params[-1].items()})
                for ids,rotated in frame[3]():
                    portion(tile,rotated,auxiliary,add,ids)
        params=mu,eta,bse,shg,observed_eta,observation_delta,grids
        if source is not None:
            dc=mx.stop_gradient(dc)
            opened=mx.stop_gradient(opened)
            state=_mlx_ipa_tile_sum(read,tiles,source,params,collect,bank)
        else:
            for tile in tiles:
                collect(tile,read(tile),params,accumulate)
                if xp is not torch and frozen is not None:
                    mx.eval(state)
            if bank is not None and len(tiles)>2:
                mx.eval(state)
                bank["sum"]={k:mx.stop_gradient(v)for k,v in state.items()}
        if "ward_defect" in state:
            state["shg"] = _ipa_ward_sum(state["shg"], state.pop("ward_profile"), state.pop("ward_defect"),
                                        state.pop("ward_mass"), xp)
        state.setdefault("plasma", xp.zeros_like(state["alpha"]))
        state = {name: value*(scale*(_IPA_C2 if name == "shg" else COULOMB_EV_ANGSTROM))
                 for name, value in state.items()}
        if frozen:
            for key in ("rpa", "bse", "bse_observed", "shg", "lf_in", "lf_out"):
                if key not in state:
                    continue
                data = state[key]
                state[key] = data[..., :2]
                if key != "bse_observed":
                    state[key+"_eta"] = data[..., 4:6]*(2. if key=="lf_out" else 1.)
                if key.startswith("bse"):
                    allowed = opened & (eg+bse_shift > _IPA_DEG_EV)
                    state[key+"_shift"] = xp.where(allowed, data[..., 2:4], xp.zeros_like(data[..., 2:4]))
                    if key=="bse_observed" and observation_delta is not None:
                        state[key+"_sensor_shift"] = -data[...,2:4]
        state.update(mesh_gap_ev=mesh[1]-mesh[0], mesh_direct_ev=mesh[2], gap_ev=eg, direct_gap_ev=direct,
                     shg_valid=xp.where(opened, zero+1., zero),
                     bse_shift_ev=bse, shg_shift_ev=shg)
        if self.local_fields:
            state["lf_eligible"] = state["shg_valid"]
        return state
