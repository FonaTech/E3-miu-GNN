

@dataclass(frozen=True)
class FrozenOpticalTransitions:
    """Portable cache of *vertices*, not spectra, labels or eigenvector phases.

    Use the full thermal KG+Drude response if no isolated bundle exists.
    Reciprocal insulators receive the AS vertex. An explicit thermal
    grid can also store the intraband and interband SHG vertices. Keep
    both poles of every retarded pair. Lifetime and scissors derivatives are
    live. For feedback to H/S, changing structures, TR breaking or
    excitonic SHG use the online evaluator.
    """
    energy: np.ndarray
    linear: np.ndarray
    nonlinear: np.ndarray
    gap: float
    occupied: int
    spinor: bool
    mesh: Union[int,Tuple[int,int,int]]
    min_eta: float
    source: str
    fingerprint: str
    pose: np.ndarray
    edges: Optional[np.ndarray] = None
    plasma: Optional[np.ndarray] = None
    collective: Optional[CollectiveOpticalResidues] = None
    shg_quadrature: str = "product"
    thermal: Optional[_ThermalSHG] = None

    @staticmethod
    def geometry(z, positions, cell, pbc):
        z = np.asarray(z, np.float64).reshape(-1, 1)
        x = np.asarray(positions, np.float64).reshape(len(z), 3)
        flags = np.asarray(pbc, bool).reshape(3, 1)
        a = np.asarray(cell, np.float64).reshape(3, 3)
        return np.concatenate((np.column_stack((z, x-x[:1])),
                               np.column_stack((flags, np.where(flags, a, 0.)))))

    def verify(self):
        if self.shg_quadrature not in ("product", "ward"):
            raise ValueError("Invalid archived SHG quadrature")
        n = len(self.energy)
        if (self.source not in ("trained_band", "projected_train", "independent_electronic")
                or len(self.fingerprint) != 64 or any(c not in "0123456789abcdef" for c in self.fingerprint)):
            raise ValueError("Identify the frozen electronic source and its lowercase SHA256")
        insulator = self.gap > _IPA_DEG_EV and self.thermal is None
        if self.thermal is not None:
            self.thermal.verify(self.min_eta)
            if self.collective is not None:
                raise ValueError("Thermal SHG requires the independent-electron response")
        if self.edges is not None:
            if (self.edges.shape != (3,) or self.plasma is None or self.plasma.shape != (3, 3)
                    or not np.isfinite(self.edges).all() or not np.isfinite(self.plasma).all()
                    or self.gap > min(self.edges[0], self.edges[2])+1.e-9
                    or self.edges[2] > self.edges[1]+1.e-9 or self.edges[2] < -1.e-9
                    or not np.allclose(self.plasma, self.plasma.T, atol=1.e-12, rtol=1.e-12)
                    or np.linalg.eigvalsh(self.plasma).min() < -1.e-11*max(1., np.abs(self.plasma).max())
                    or ((insulator or not np.any(self.pose[-3:, 0])) and np.any(self.plasma))):
                raise ValueError("Invalid occupation witness or non-passive Drude vertex")
        elif self.plasma is not None or not insulator:
            raise ValueError("An unresolved gap needs a thermal electronic cache")
        if (self.energy.shape != (n,) or self.linear.shape != (n, 6) or
                self.nonlinear.shape[1:] != (2*n if insulator else 0, 18) or len(self.nonlinear) not in range(1, 6) or
                self.pose.ndim != 2 or self.pose.shape[1] != 4 or len(self.pose) < 4 or
                not all(np.isfinite(x).all() for x in (self.energy, self.linear, self.nonlinear, self.pose)) or
                not np.isfinite(self.gap) or np.any(self.energy <= (0. if self.thermal is not None else _IPA_DEG_EV)) or self.occupied < 1 or
                (insulator and (not n or self.gap > self.energy.min()+1.e-9)) or
                not 0 < self.min_eta < float("inf")):
            raise ValueError("Invalid transition cache, gap, filling or units")
        _ipa_mesh_shape(self.mesh,self.pose[-3:,0])
        _passive_residues(self.linear,"Non-passive linear oscillator in IPA cache")
        if self.collective is not None:
            self.collective.verify(self)
        return self

    def digest(self):
        h = hashlib.sha256(b"e3mu-transitions-v1")
        if self.shg_quadrature!="product":
            h.update(("shg:"+self.shg_quadrature).encode())
        h.update(f"{float(self.gap):.17g}:{int(self.occupied)}:{int(self.spinor)}:{_ipa_mesh_key(self.mesh)}:"
                 f"{float(self.min_eta):.17g}:{self.source}:{self.fingerprint}".encode())
        _hash_optical_arrays(h,(self.energy,self.linear,self.nonlinear,self.pose,self.edges,self.plasma))
        if self.thermal is not None:
            h.update(self.thermal.digest().encode())
        if self.collective is not None:
            q = self.collective
            h.update(q.schema.encode("ascii"))
            h.update(f"{float(q.min_eta):.17g}:{float(q.edge_ev):.17g}:{q.fingerprint}".encode())
            q._hash_window(h)
            _hash_optical_arrays(h,(q.energy,q.linear,q.nonlinear,q.current_moment))
        return h.hexdigest()

    def lossless_static(self, xp=torch, *, microscopic=False):
        """Insulating equilibrium electronic coefficients, per cell.

        alpha is extensive (A^3). Divide by the periodic measure, with
        I + 4 pi alpha / volume in 3D for the dielectric function. The
        SHG coefficient is the zero-dispersion limit, prior to dividing
        by the same measure. Finite-linewidth values at w=0 generally
        evaluate a different point on the imaginary frequency axis.
        """
        if self.gap<=_IPA_DEG_EV or self.thermal is not None:
            raise ValueError("A metal has no insulating static electric enthalpy expansion")
        frame = self.collective if microscopic else self
        if frame is None:
            raise ValueError("No microscopic vertices in this archive")
        with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
            zero = xp.zeros((1,),dtype=xp.float64)
            op = _ArrayOps(xp,zero)
            t = op.const(frame.energy)
            index = op.index(_IPA_EXPAND)
            # Exact z=0 contractions. Do not access the analytic continuation
            # index, interpolate the first frequency bins or project i <-> j.
            alpha = (2./t)@op.const(frame.linear)
            poles = op.concat((1./t,2./t),0)
            weight = 2.*poles
            odd = zero
            for j,coeff in enumerate(frame.nonlinear):
                if j:
                    weight = weight*poles
                odd = odd+weight@op.const(coeff)
            return {"alpha":alpha[index].reshape(3,3),
                    "shg":odd.reshape(3,6)[:,index].reshape(3,3,3)}
    def write(self, handle, index, *, linewidth_strips=(), limit_ev=12., pole_basis=None):
        """Add to a fresh canonical data view. Never overwrite a frozen row."""
        self.verify()
        g = handle.require_group("ipa_transitions").create_group(str(int(index)))
        for key in ("energy", "linear", "nonlinear", "pose", "edges", "plasma"):
            a = getattr(self, key)
            if a is None:
                continue
            options = dict(compression="gzip", compression_opts=2, shuffle=True) if a.size > 1000 else {}
            g.create_dataset(key, data=a, **options)
        for key in ("gap", "occupied", "spinor", "mesh", "min_eta", "source", "fingerprint"):
            g.attrs[key] = getattr(self, key)
        if self.collective is not None:
            self.collective._write(g.create_group("collective"))
        if self.shg_quadrature!="product":
            g.attrs["shg_quadrature"] = self.shg_quadrature
        g.attrs.update(schema="e3mu-transitions-v1", units="eV,angstrom,extensive", sha256=self.digest())
        if self.thermal is not None:self.thermal.write(g)
        if len(linewidth_strips):
            _ipa_write_index(g,self,linewidth_strips,float(limit_ev))
        if pole_basis is not None:
            compile_optical_basis(g,**pole_basis)

    @classmethod
    def read(cls, g):
        a = g.attrs
        if a.get("schema") != "e3mu-transitions-v1" or a.get("units") != "eV,angstrom,extensive":
            raise ValueError("Invalid frozen transition schema or units")
        frame = cls(g["energy"][:], g["linear"][:], g["nonlinear"][:], float(a["gap"]),
                    int(a["occupied"]), bool(a["spinor"]), _ipa_mesh_key(a["mesh"]), float(a["min_eta"]),
                    str(a["source"]), str(a["fingerprint"]), g["pose"][:],
                    g["edges"][:] if "edges" in g else None, g["plasma"][:] if "plasma" in g else None,
                    shg_quadrature=str(a.get("shg_quadrature","product")))
        if "collective" in g:
            frame = replace(frame, collective=CollectiveOpticalResidues._read(g["collective"]))
        if "thermal_shg" in g:
            frame=replace(frame,thermal=_ThermalSHG.read(g["thermal_shg"],frame.min_eta))
        if frame.digest() != a.get("sha256"):
            raise ValueError("Stale or corrupt IPA transition cache")
        return frame.verify()

    @classmethod
    def from_velocity_grid(cls, energies, hbar_velocity, occupied, pose, *, mesh, k_fractional,
                           fingerprint, time_reversal, weights=None, rotations=None, spinor=False,
                           velocity_derivative=None, local_commutator=False, eta=.08,
                           edge_witness=None, chunk=16, source="independent_electronic", shg_quadrature="product",
                           refinement_mesh=None, refinement_info=None, thermal_kbt_ev=None, thermal_when_unresolved=False,
                           connection_curvature=None):
        """Compile a reciprocal electronic calculation without optical labels.

        Energies are in eV and hbar_velocity[k,axis,n,m] in eV Å. Supply
        D_b(hbar v_a)[k,b,a,n,m] in eV Å², both as complex matrices in
        the same band gauge. For a local continuum Hamiltonian the double
        commutator is diagonal. Only then set local_commutator=True. A
        finite PAW momentum-only reconstruction in this convention is an
        approximation. No empirical broadening or gain is fitted here.

        An optional connection_curvature[k,b,a,n,m] in angstrom^2 supplies
        F_ba=-i[X_b,X_a] for the projected position including i d/dk.
        It transforms in the same electronic frame as W_ba=D_b(hbar v_a).
        At finite temperature W_ba-W_ab constrains only the off-block part.
        For a projected metal supply F including the full degenerate blocks.

        The caller certifies a time-reversal invariant electronic state,
        including spinors when requested. k_fractional is a full grid or
        exactly one representative per star. Include all orthogonal
        point operations, including improper ones, used for reduction.

        Optional refinement_mesh specifies a Gamma-centred quadrature for
        local k.p propagation. The original k grid remains the only source
        of electronic inputs. This is a finite-basis approximation. Check
        convergence against independently solved levels and spectra. The
        optional refinement_info receives geometry-only diagnostics and
        the original signed gap. A path is not a quadrature.

        refinement_mesh=("cubature", target_mesh) also integrates cells
        with a large occupied-projector derivative. Add radial and angular
        orders to the tuple to study convergence (defaults 6, 4). This
        requires the original velocity matrices, not just pole residues.
        Keep a sufficiently dense background mesh for optical resonances.

        thermal_kbt_ev > 0 opts into the finite-temperature density-matrix
        response, at fixed electron count and with no rigid scissors or
        local-field dressing. The thermal energy is not the spectral linewidth.
        If unset, unresolved gaps retain the legacy linear carrier response
        with the learned SHG fallback. Only k-integrated TR-even optics are
        supported here. With thermal_when_unresolved=True only an unresolved
        signed gap selects thermal occupations. Check k and band convergence.
        """
        if not time_reversal or chunk<1 or int(chunk)!=chunk:
            raise ValueError("Reciprocal optical compilation requires time reversal and a positive tile")
        if (velocity_derivative is None) != bool(local_commutator):
            raise ValueError("Supply the covariant velocity derivative or declare the local commutator")
        edge_witness=_ipa_checked_edges(edge_witness)
        e = np.asarray(energies)
        pose = np.asarray(pose,np.float64)
        if (pose.ndim!=2 or pose.shape[1]!=4 or len(pose)<4 or not np.isfinite(pose).all()
                or e.ndim!=2 or e.shape[0]!=len(k_fractional) or np.iscomplexobj(e)):
            raise ValueError("Invalid geometry or real level table")
        shape = (len(e),3,e.shape[1],e.shape[1])
        if tuple(hbar_velocity.shape)!=shape or (velocity_derivative is not None and
                tuple(velocity_derivative.shape)!=(len(e),3,*shape[1:])):
            raise ValueError("Expected eigenstate velocity and derivative matrices")
        if connection_curvature is not None and (velocity_derivative is None or
                tuple(connection_curvature.shape)!=tuple(velocity_derivative.shape)):
            raise ValueError("Match connection_curvature and the covariant derivative on every k point")
        if thermal_when_unresolved and thermal_kbt_ev is None:
            raise ValueError("Supply thermal_kbt_ev for thermal occupations")
        if thermal_kbt_ev is not None and not 0.<float(thermal_kbt_ev)<float("inf"):
            raise ValueError("Thermal kBT must be positive and finite")
        if refinement_mesh is None:
            counts,ops = _ipa_velocity_stars(pose,mesh,k_fractional,rotations,weights)
        def hermitian(x):
            m = np.asarray(x,np.complex128)
            err = abs(m-m.conj().swapaxes(-1,-2)).max()
            if not np.isfinite(err) or err>1.e-7*max(abs(m).max(),1.):
                raise ValueError("Non-Hermitian velocity input")
            return np.stack((.5*(m.real+m.real.swapaxes(-1,-2)),
                             .5*(m.imag-m.imag.swapaxes(-1,-2))),axis=-1)
        if refinement_mesh is not None:
            return _kp_compile(cls,e,hbar_velocity,velocity_derivative,occupied,pose,mesh,
               k_fractional,rotations,weights,target=refinement_mesh,info=refinement_info,
               mono=bool(local_commutator),hermitian=hermitian,spinor=spinor,source=source,
               fingerprint=fingerprint,eta=eta,edge_witness=edge_witness,chunk=chunk,
               shg_quadrature=shg_quadrature,thermal_kbt_ev=thermal_kbt_ev,
               thermal_when_unresolved=thermal_when_unresolved,connection_curvature=connection_curvature)
        def stream():
            for lo in range(0,len(e),int(chunk)):
                part = slice(lo,lo+int(chunk))
                v = hermitian(hbar_velocity[part])
                w = None if local_commutator else hermitian(velocity_derivative[part])
                if connection_curvature is None:yield e[part],v,w
                else:yield e[part],v,w,hermitian(connection_curvature[part])
        table = cls.compile(stream,occupied,pose,mesh=mesh,spinor=spinor,source=source,
                            fingerprint=fingerprint,eta=eta,edge_witness=edge_witness,
                            multiplicity=counts,_local_commutator=bool(local_commutator),
                            shg_quadrature=shg_quadrature,thermal_kbt_ev=thermal_kbt_ev,
                            thermal_when_unresolved=thermal_when_unresolved,_ward_info=refinement_info)
        _optical_dc_diagnostic(refinement_info,ops)
        return _PAOStars(None,None,counts,ops).project(table)

    @classmethod
    def compile(cls, frames, occupied, pose, *, mesh, spinor=False, source, fingerprint, eta=.08,
                edge_witness=None, multiplicity=None, _local_commutator=False, _refine=None, shg_quadrature="product",
                _quadrature_denominator=1, thermal_kbt_ev=None, thermal_when_unresolved=False, _ward_info=None):
        """Compile a complete TR grid or equal multiplicities of reciprocal partners.

        Pass a replayable function of no arguments for large meshes. This keeps
        only eigenvalues and contracted vertices resident across the two passes.
        Edge probes only certify a gap closure, never enter the occupation sum.
        """
        if shg_quadrature not in ("product","ward"):
            raise ValueError("Choose product or ward for the frozen SHG vertex")
        ward = shg_quadrature=="ward" and bool(np.any(pose[-3:,0]))
        def host(x):
            return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        def make(x):
            return torch.as_tensor(host(x).copy(), dtype=torch.float64)
        lower = float(eta)*math.exp(-2.)
        thermal=thermal_kbt_ev is not None
        kbt=float(thermal_kbt_ev) if thermal else _IPA_KBT_EV
        if not (0.<kbt<float("inf") and 0.<lower<float("inf")):
            raise ValueError("Positive finite thermal energy and optical linewidth required")
        if not callable(frames):
            parts = tuple(frames)
            frames = lambda: iter(parts)
        rows = [make(part[0]) for part in frames()]
        if not rows or not sum(len(r) for r in rows):
            raise ValueError("No k points in the frozen optical transition cache")
        levels = torch.cat(rows, dim=0)
        nk = len(levels)
        if (not 0 < occupied < levels.shape[-1] or not torch.isfinite(levels).all()
                or torch.any(torch.diff(levels, dim=-1) < -1.e-10)):
            raise ValueError("IPA caching requires ordered levels and occupied and empty bands")
        v, c, d = _ipa_extrema(levels, occupied, torch)
        if _refine is not None:
            edge_witness = _refine(levels,edge_witness)
        extra = None if edge_witness is None else tuple(make(x).reshape(()) for x in edge_witness)
        vbm, cbm, direct = _ipa_union((v, c, d), extra, torch)
        gap = float(cbm-vbm)
        if thermal_when_unresolved and gap>_IPA_DEG_EV:thermal=False
        opened = gap > _IPA_DEG_EV and not thermal
        nfull, counts = nk, None
        fractional=_quadrature_denominator is None
        if fractional:
            if multiplicity is None:raise ValueError("Optical cell quadrature needs integration weights")
            _quadrature_denominator=1
        if (not isinstance(_quadrature_denominator,int) or _quadrature_denominator<1
                or _quadrature_denominator!=1 and multiplicity is None):
            raise ValueError("Invalid star multiplicity denominator")
        expected=_quadrature_denominator*math.prod(_ipa_mesh_shape(mesh,pose[-3:,0]))
        if multiplicity is not None:
            counts = np.asarray(multiplicity)
            if fractional:
                if (counts.shape!=(nk,) or counts.dtype.kind!='f' or not np.isfinite(counts).all()
                        or counts.min()<=0. or abs(math.fsum(counts)-expected)>1.e-12*expected):
                    raise ValueError("Subcells must conserve positive reciprocal measure")
                nfull=expected
            else:
                if counts.shape!=(nk,) or counts.dtype.kind not in 'iu' or np.any(counts<1):
                    raise ValueError("A star needs positive integer multiplicities for every representative")
                nfull = int(counts.sum())
                if nfull!=expected:
                    raise ValueError("Reciprocal star weights do not cover the requested mesh")
            counts = torch.as_tensor(counts,dtype=torch.float64 if fractional else torch.long)
        mesh = _ipa_mesh_key(mesh)
        if isinstance(mesh,tuple) and nfull!=expected:
            raise ValueError("Missing k samples on a tensor mesh")
        mu = None if opened else (_optical_fermi_level(levels,occupied,counts,kbt) if thermal or fractional
                                  else _ipa_chemical_potential(levels, occupied, torch, multiplicity=counts))
        if thermal:acc=_FermiMoments(lower,dipole=not np.any(pose[-3:,0]))
        plasma = torch.zeros(3, 3, dtype=levels.dtype)
        pieces, cursor = [], 0
        scale=(1. if spinor else 2.)/nfull
        if opened:
            # The exact transition count is known before the velocity
            # pass. Store each tile directly in final pole order: a list
            # plus concatenate, transpose and scale costs several times
            # the archive itself for refined cells.
            pairs=occupied*(levels.shape[1]-occupied)
            energy=np.empty(nk*pairs,np.float64)
            strength=np.empty((len(energy),6),np.float64)
            tensor=np.empty((5,2,len(energy),18),np.float64)
        for part in frames():
            e, vel, w = (None if x is None else make(x) for x in part[:3])
            curvature=None if len(part)==3 else _verify_optical_curvature(host(e),host(w),host(part[3]))
            if not torch.equal(e, levels[cursor:cursor+len(e)]):
                raise ValueError("Electronic mesh or Hamiltonian changed between cache passes")
            weights = None if multiplicity is None else counts[cursor:cursor+len(e)].to(e)
            cursor += len(e)
            if opened:
                if w is None and _local_commutator:
                    w = e.new_zeros(()).expand(len(e),3,3,e.shape[-1],e.shape[-1],2)
                if w is None:
                    raise ValueError("An insulating AS frame needs the generalized k derivative")
                t, r, y = _ipa_transitions(e, vel, w, occupied, torch)
                b = _ipa_as_residues(t, r, y, vel, lower, torch, stream=True, ward=ward, paired=True)[..., 0]
                b = b.reshape(2, b.shape[1], -1, 3, 9)[..., _IPA_DYADS].flatten(-2)
            else:
                molecular=thermal and acc.dipole
                if not molecular:
                    t, r, df, mp = _ipa_metal(e, vel, mu, occupied, torch.tensor(False), torch,
                                              multiplicity=weights,kbt=kbt)
                if thermal:
                    if not _local_commutator and w is None:
                        raise ValueError("Thermal SHG needs the covariant velocity derivative")
                    def complex_matrix(v):
                        a=host(v)
                        return a[...,0]+1j*a[...,1]
                    coeff=np.ones(len(e)) if weights is None else host(weights)
                    loewner=_fermi_vertices(host(e),kbt,float(mu))
                    if molecular:
                        # A split multiplet of a molecule cannot be counted
                        # as a free carrier. Retain its finite dipole residue.
                        i,j=torch.triu_indices(e.shape[-1],e.shape[-1],1)
                        dt=e[:,j]-e[:,i]
                        df=-make(loewner)[:,i,j]*dt
                        t=dt[:,:,None]
                        inv=torch.where(dt>0.,dt,torch.ones_like(dt))
                        r=(-_ipa_i(vel[:,:,j,i],torch)/inv[:,None,:,None])[:,:,:,None]
                    acc.collect(host(e),complex_matrix(vel),None if _local_commutator else complex_matrix(w),
                                loewner,coeff*(scale*_IPA_C2),curvature)
                if np.any(pose[-3:, 0]):
                    plasma += mp
            p = r.permute(0, 2, 3, 1, 4).reshape(-1, 3, 2)
            if weights is not None:
                mult = weights[:,None,None].expand_as(t).flatten()
                if opened:
                    b = b*mult[None,None,:,None]
            t = t.flatten()
            if not opened:
                df = df.flatten()
                keep = ((df>0.)&(t>0.)) if molecular else (df>_IPA_MIN_DF)&(t>_IPA_DEG_EV)
                p, t = p[keep], t[keep]
            g = (p @ p.transpose(1, 2)).reshape(-1, 9)[:, _IPA_DYADS]
            if not opened:
                g = g*df[keep, None]
            if weights is not None:
                g = g*(mult if opened else mult[keep])[:,None]
            if opened:
                ix=slice((cursor-len(e))*pairs,cursor*pairs)
                energy[ix]=host(t)
                np.multiply(host(g),scale*COULOMB_EV_ANGSTROM,out=strength[ix])
                np.multiply(host(b).swapaxes(0,1),scale*_IPA_C2,out=tensor[:,:,ix])
            else:
                pieces.append((host(t),host(g)))
        if cursor != nk:
            raise ValueError("Missing optical mesh tiles on replay")
        if opened:
            tensor=tensor.reshape(5,2*len(energy),18)
            while len(tensor)>1 and not np.any(tensor[-1]):
                tensor=tensor[:-1]
        else:
            t,g=zip(*pieces)
            energy=np.concatenate(t)
            strength=np.concatenate(g)*(scale*COULOMB_EV_ANGSTROM)
            tensor=np.zeros((1,0,18),np.float64)
        edges=np.array([float(c-v),float(d),float(direct)],dtype=np.float64)
        if opened and ward:
            _ipa_ward_archive(energy,strength,tensor,audit=_ward_info)
        vertex=None
        if thermal:
            vertex=_ThermalSHG(*acc.export(),acc.rad,kbt,float(mu),bool(_local_commutator))
        return cls(energy, strength, tensor, gap, occupied, spinor, mesh, lower, source,
                   fingerprint, pose, edges, host(plasma)*(scale*COULOMB_EV_ANGSTROM),
                   shg_quadrature="ward" if ward else "product",thermal=vertex).verify()

    def response(self, grids, width, shift, xp=torch, *, observation=None, window=8., _adjoint=True, local_fields=False,
                 microscopic=False, _strip=None, _bounds=None, _shared=None, _driven_ev=None, _optical_stretch=None, observation_delta=None):
        """Exactly the same causal integral as online evaluation. No fixed
        photon grid, reference transition energies or fitted peak ratios.
        """
        width = width.reshape(())
        shift = shift.reshape(())
        if _epc_guard_digits(width, xp):
            with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
                def wide(x):
                    return x.double() if xp is torch else x.astype(mx.float64)
                results = self.response({k:wide(v) for k,v in grids.items()}, wide(width), wide(shift), xp,
                                        observation=observation, observation_delta=None if observation_delta is None else wide(observation_delta), window=window, _adjoint=_adjoint, local_fields=local_fields,
                                        microscopic=microscopic,_strip=_strip,_bounds=_bounds,_shared=_shared,_driven_ev=_driven_ev,
                                        _optical_stretch=None if _optical_stretch is None else wide(_optical_stretch))
                return ({k:v.float() for k,v in results.items()} if xp is torch else _mlx_epc_features(results))
        t = _barray(self.energy, width, xp)
        expand = _bindex(_IPA_EXPAND, t, xp)
        gap = _barray(self.gap, width, xp)
        zero = xp.zeros_like(width)
        opened = self.gap > _IPA_DEG_EV and self.thermal is None
        shift = xp.where(gap+shift > _IPA_DEG_EV, shift, zero) if opened else zero
        def kg(w, damping, offset=None, positive=False):
            if not len(self.energy):
                return _barray(np.zeros((len(w), 3, 3, 2)), width, xp)
            x = _ipa_fixed_integral(t, self.linear[None], w, damping, xp, window,
                                    shift=offset, positive=positive, adjoint=_adjoint)
            return x[:, expand].reshape(len(w), 3, 3, 2)
        alpha = kg(zero.reshape(1), width)[0,...,0]
        edge = _barray(self.edges, width, xp) if self.edges is not None else _bstack((gap, xp.min(t), xp.min(t)), 0, xp)
        plasma = _barray(self.plasma, width, xp) if self.plasma is not None else xp.zeros_like(alpha)
        out = dict(alpha=alpha, plasma=plasma, gap_ev=gap, direct_gap_ev=edge[2],
                   mesh_gap_ev=edge[0], mesh_direct_ev=edge[1], shg_valid=zero+float(opened or self.thermal is not None),
                   bse_shift_ev=shift, shg_shift_ev=zero)
        if microscopic:
            if local_fields or self.collective is None:
                raise ValueError("Select a single local-field model and supply its microscopic vertices")
            q = self.collective
            if q.projected is not False:
                q.check_window(q.required_edge(grids,xp) if _driven_ev is None else _driven_ev)
            dressed = _barray(q.energy, width, xp)
            def integral(centers, vals, w, rank):
                value=_ipa_fixed_integral(centers, vals, w, width, xp, window, adjoint=_adjoint,
                                          stretch=_optical_stretch)
                if _optical_stretch is None:return value
                # H' = H/rho, X' = sqrt(rho) X. Each of the two SHG
                # resolvents gains rho, all three dipoles gain sqrt(rho).
                # Apply once to the full nonlinear amplitude, never to
                # individual residues or to the unit dielectric background.
                rho=1.+_optical_stretch
                return value*(rho*rho if rank==2 else rho*rho*rho*xp.sqrt(rho))
            def project(vals, omega):
                a = integral(dressed,vals,omega,2)
                return a[:,expand].reshape(len(omega),3,3,2)
            out["field_alpha"] = project(q.linear[None],zero.reshape(1))[0,...,0]
            if "rpa" in grids:
                out["field_rpa"] = project(q.linear[None],grids["rpa"])
            if "shg" in grids:
                w = grids["shg"]
                centers = _bcat((dressed,.5*dressed),0,xp)
                v = integral(centers,q.nonlinear,w,3)
                out["field_shg"] = v.reshape(len(w),3,6,2)[:,:,expand].reshape(len(w),3,3,3,2)
        if local_fields:
            out["lf_eligible"] = zero+float(opened)
        if "rpa" in grids:
            out["rpa"] = kg(grids["rpa"], width)
        if "bse" in grids:
            out["bse"] = kg(grids["bse"], width, shift)
            if observation is not None:
                observed = shift if observation_delta is None else shift-observation_delta
                out["bse_observed"] = kg(grids["bse"], float(observation), observed, True)
        if "shg" in grids:
            w = grids["shg"]
            if self.thermal is not None:
                strip=_thermal_replay(self,w,_bounds,_strip)
                y=(self.thermal.response(w,width,xp,tape=_strip if _adjoint else None) if strip is None else
                   _ipa_lookup_jets(strip[0],strip[1],w,width,xp,True,cache=_strip,
                                    name="odd",adjoint=_adjoint,plan=_shared))
                out["shg"]=y.reshape(len(w),3,6,2)[:,:,expand].reshape(len(w),3,3,3,2)
                return out
            if not opened:
                out["shg"] = _barray(np.zeros((len(w), 3,3,3,2)), width, xp)
                return out
            if local_fields:
                out["lf_in"], out["lf_out"] = kg(w, width), kg(2.*w, 2.*width)
            centers = _bcat((t, .5*t), 0, xp)
            y = _ipa_fixed_integral(centers, self.nonlinear, w, width, xp, window, adjoint=_adjoint)
            out["shg"] = y.reshape(len(w), 3, 6, 2)[:, :, expand].reshape(len(w), 3, 3, 3, 2)
        return out


# A frozen optical archive can also contain an index of the retarded resolvent.
# It never replaces the signed vertices, which remain the accuracy fallback.
_IPA_JET_SIZE = 48
_IPA_JET_STEP = .64
_IPA_GRID_SCHEMA = "e3mu-cauchy-2"


def _ipa_pole_jets(energy, residues, h, limit, *, paired=False):
    """Taylor jets of the Cauchy transform on h <= Im z <= 2h.

    For z_j = j d + 1.5i h and radius R = 1.5h the coefficient of
    ((z-z_j)/R)**p for pole order m is
        binom(p+m-1,p) R**p sum_T c_m(T)/(T-z_j)**(m+p).
    The evaluation disks use at most 0.397 of the distance to the nearest
    real pole. Partitioning T does not quantize transition energies.
    A 26-point Chebyshev interpolant assigns each pole within its interval.
    A zero-padded *linear* convolution accumulates all targets of equal Im z.
    Do not use a circular FFT on a finite experimental frequency interval.
    """
    from scipy.fft import fft, ifft, next_fast_len
    from scipy.sparse import csr_matrix

    step = h*_IPA_JET_STEP
    radius = 1.5*h
    size = int(math.ceil(limit/step))
    if not (1 <= size <= 16384):
        raise ValueError("Invalid optical expansion range. Use the exact pole archive for a larger interval.")
    targets = step*np.arange(-size, size+1)+1j*radius
    dim = residues.shape[-1]
    out = np.zeros((len(targets), _IPA_JET_SIZE, dim), np.complex128)
    order = 26
    nodes = np.cos(np.pi*np.arange(order)/(order-1))
    sign = (-1.)**np.arange(order)
    sign[[0,-1]] *= .5

    def weights(unit):
        d = unit[:,None]-nodes[None,:]
        hit = np.abs(d) < 1.e-14
        v = sign[None,:]/np.where(hit, 1., d)
        v = np.where(hit.any(1)[:,None], hit, v)
        return v/v.sum(1, keepdims=True)

    def direct(x, values, m):
        f = 1./(x[None,:]-targets[:,None])
        power = f**m
        for p in range(_IPA_JET_SIZE):
            out[:,p] += power@values
            power *= ((m+p)/(p+1)*radius)*f

    boundary = size+max(8, min(size, int(math.ceil(4./step))))
    outer = (boundary+.5)*step
    cells = np.rint(np.minimum(energy, outer)/step).astype(np.int64)
    last = np.max(energy)
    for m, c in enumerate(residues, 1):
        use = np.any(c != 0., axis=1)
        ids = np.flatnonzero((energy < outer) & use)
        if 0 < len(ids) < order:
            direct(energy[ids], c[ids], m)
        elif len(ids):
            a, b = cells[ids].min(), cells[ids].max()
            source = np.zeros(((b-a+1)*order, dim), np.float64)
            for p in range(0, len(ids), 16384):
                sl = ids[p:p+16384]
                i = cells[sl]
                lam = weights(2.*(energy[sl]/step-i))
                col = (i[:,None]-a)*order+np.arange(order)[None,:]
                assignment = csr_matrix((lam.ravel(), col.ravel(), np.arange(len(sl)+1)*order),
                                        shape=(len(sl), len(source)))
                source += assignment.T@c[sl]
            length = next_fast_len(b-a+len(targets))
            series = fft(source.reshape(-1,order,dim), n=length, axis=0)
            offsets = np.arange(length)
            offsets = np.where(offsets > size-a, offsets-length, offsets)
            f = 1./(step*(.5*nodes[None,:]-offsets[:,None])-1j*radius)
            power = f**m
            ptr = np.arange(-size-a, size+1-a)%length
            # Bound compilation scratch separately from the output table.
            tile = max(1, min(8, 16384//length))
            for p in range(0, _IPA_JET_SIZE, tile):
                kernels = []
                for j in range(p, min(_IPA_JET_SIZE,p+tile)):
                    kernels.append(power)
                    power = power*(((m+j)/(j+1)*radius)*f)
                packed = fft(np.stack(kernels, axis=1), axis=0)
                values = ifft(packed@series, axis=0)
                out[:,p:p+len(kernels)] += values[ptr]
        # Exterior intervals grow with their distance to the optical window.
        # Retain their static and dispersive contributions without aliasing.
        far = outer
        width = far-targets[-1].real
        while far <= last:
            tail = (energy >= far) & (energy < far+width) & use
            if np.any(tail):
                x, v = energy[tail], c[tail]
                if len(x)>order:
                    v = weights(2.*(x-far)/width-1.).T@v
                    x = far+.5*width*(nodes+1.)
                direct(x,v,m)
            far += width
            width *= 2.
    if paired:
        parity = (-1.)**np.arange(_IPA_JET_SIZE)
        out = out[size:]+parity[None,:,None]*out[size::-1].conj()
    if not np.isfinite(out).all():
        raise ArithmeticError("Non-finite Cauchy coefficients")
    return np.stack((out.real,out.imag),axis=-1)

def _ipa_index_signature(index):
    """Bind each moment to its pole set, ordinate, grid and channel."""
    a = index.attrs
    h = hashlib.sha256(a["schema"].encode())
    h.update(a["source_sha256"].encode())
    h.update(np.asarray([_IPA_JET_STEP, _IPA_JET_SIZE, a["limit_ev"], *a["lower_ev"]], dtype="<f8"))
    for j in range(len(a["lower_ev"])):
        for kind in ("linear", "nonlinear"):
            ds = index[f"{j}/{kind}"]
            h.update(f"{j}/{kind}:{ds.shape}:{ds.dtype.str}:{ds.attrs['sha256']}".encode())
    return h.hexdigest()


def _ipa_archive_signature(group):
    """Check the stored pole bank without expanding it into training memory.

    This extra digest applies to physical HDF5 chunks. A repacked file or
    driver without raw chunk I/O falls back to the canonical decoded SHA256.
    Index files without this optional seal also use the full verification.
    """
    h = hashlib.sha256(b"e3mu-encoded-source-v1")
    if "thermal_shg" in group:
        th=_ThermalSHG.read(group["thermal_shg"],float(group.attrs["min_eta"]))
        h.update(th.digest().encode())
    if "shg_quadrature" in group.attrs:
        h.update(("shg:"+str(group.attrs["shg_quadrature"])).encode())
    for name in ("schema","units","sha256","gap","occupied","spinor","mesh",
                 "min_eta","source","fingerprint"):
        h.update(f"{name}={group.attrs[name]}\n".encode())
    for name in ("energy","linear","nonlinear","pose","edges","plasma"):
        ds = group[name]
        h.update(f"{name}:{ds.dtype.str}:{ds.shape}:{ds.chunks}".encode())
        if ds.chunks is None:
            h.update(np.ascontiguousarray(ds[:]))
        else:
            if not (hasattr(ds.id,"read_direct_chunk") and hasattr(ds,"iter_chunks")):
                return None
            if group.file.mode!="r":
                ds.flush()
            h.update(f"{ds.compression}:{ds.compression_opts}:{ds.shuffle}:{ds.fletcher32}".encode())
            for sl in ds.iter_chunks():
                off = tuple(a.start for a in sl)
                mask, raw = ds.id.read_direct_chunk(off)
                h.update(f"{mask}:{len(raw)}:".encode())
                h.update(raw)
    return h.hexdigest()


def _ipa_write_index(g, table, bands, limit):
    """Embed optional, reconstructible moments of a reciprocal electronic vertex."""
    if (table.gap <= _IPA_DEG_EV and table.thermal is None) or table.collective is not None or table.edges is None:
        raise ValueError("Index a reciprocal IPA insulator or a complete thermal optical table.")
    levels = sorted(set(float(v) for v in bands))
    if not (levels and all(math.isfinite(v) for v in levels)
            and levels[0] >= table.min_eta and math.isfinite(limit) and limit > 0.):
        raise ValueError("Provide positive linewidth strips compatible with the frozen poles")
    index = g.create_group("retarded_index")
    index.attrs.update(source_sha256=table.digest(), limit_ev=float(limit), lower_ev=levels)
    for i,h in enumerate(levels):
        for kind in ("linear", "nonlinear"):
            paired = kind=="nonlinear"
            t = table.energy
            x = np.concatenate([t,.5*t]) if paired else t
            c = table.nonlinear if paired else table.linear[None]
            if paired and table.thermal is not None:
                v=table.thermal
                data=_thermal_m2l(v.energy,v.moments,v.radius,h,limit)
            elif not paired and not len(x):
                n=math.ceil(limit/(h*_IPA_JET_STEP))
                if not 1<=n<=16384:raise ValueError("Invalid thermal Cauchy grid size")
                data=np.zeros((2*n+1,_IPA_JET_SIZE,6,2))
            else:
                data = _ipa_pole_jets(x,c,h,limit,paired=paired)
            d = index.create_dataset(f"{i}/{kind}", data=data)
            d.attrs["sha256"] = hashlib.sha256(data).hexdigest()
            del data
    index.attrs["schema"] = _IPA_GRID_SCHEMA
    index.attrs["sha256"] = _ipa_index_signature(index)
    seal = _ipa_archive_signature(g)
    if seal:
        index.attrs["encoded_sha256"] = seal


_ipa_index_file = _source_identity  # compatibility for existing archive clients


@functools.lru_cache(maxsize=8)
def _ipa_mapped_bytes(pid, filename, identity):
    """One private, copy-on-write virtual mapping per immutable archive.

    Keep no HDF5 handle or tensor tape. Mapping is lazy at page granularity.
    Index readers check identity and bounds before every public access.
    The pid prevents reusing a parent's mapping in a forked worker.
    """
    view = np.memmap(filename, mode="c", dtype=np.uint8)
    if view.nbytes!=identity[2] or _ipa_index_file(filename)!=identity:
        raise ValueError("The frozen electronic archive was replaced while mapping it")
    return view


def _ipa_mapped_block(path, identity, position, shape):
    data = _ipa_mapped_bytes(os.getpid(), path, identity)
    return np.ndarray(shape, dtype="<f8", buffer=data, offset=position)


def _ipa_line_bounds(grids, width, xp, tape=None, intervals=None):
    """Single host rendezvous per optical job for discrete archive routing.

    Keep the coordinates and lifetime themselves on the live AD path below.
    A tape belongs to one forward and its own adjoint. Never certify the grid
    of another batch from a shape or a sampled prefix.
    """
    if xp is torch or not all(len(x) for x in grids.values()):
        return None
    key=("ipa_grid_limits",tuple(grids))
    if tape is not None and key in tape:
        return tape[key]
    if intervals is not None:
        # The host knows the original interpolation extent before lowering
        # the device tensors. Only the learned width needs synchronization.
        answer=_ipa_ordinate(width,xp),{k:intervals[k] for k in grids}
        if tape is not None:tape[key]=answer
        return answer
    items=[width.reshape(())]
    for x in grids.values():
        items.extend((mx.min(x),mx.max(x)))
    q=np.asarray(mx.stop_gradient(mx.stack(items)))
    answer=float(q[0]),{name:(float(q[i*2+1]),float(q[i*2+2])) for i,name in enumerate(grids)}
    if tape is not None:
        tape[key]=answer
    return answer


def _eh_batch_bounds(grid, width, shifts, offsets, xp, tape=None, *, pair_edges=None, observation_delta=None):
    """Batch the eligibility test for dressed and bare matrix resolvents."""
    if xp is torch or len(grid)<8:
        return None
    key="eh_grid_limits"
    if tape is not None and key in tape:
        return tape[key]
    m=mx.max(mx.abs(grid)).reshape(1)
    def extent(u):
        return u if observation_delta is None else mx.maximum(mx.abs(u),mx.abs(u-observation_delta))
    items=(width.reshape(1),m,extent(shifts-offsets),extent(shifts))
    if pair_edges is not None:
        # The signed native and physical positive readouts can be on
        # opposite sides of the excitation threshold. Bound both at once.
        items+= (mx.maximum(mx.abs(pair_edges[0]),mx.abs(pair_edges[1])),)
    q=mx.concatenate(items)
    w,b,*a=np.asarray(mx.stop_gradient(q)).tolist()
    answer=[(w,b+abs(x)) for x in a]
    if tape is not None:
        tape[key]=answer
    return answer


def _ipa_ordinate(x, xp):
    if isinstance(x, (int,float)):
        return float(x)
    val = x.detach().cpu().item() if xp is torch else mx.stop_gradient(x).item()
    return float(val)


def _ipa_strip_basis(h,x,damping,xp,slope):
    """Powers and optional derivatives, with a common analytic jet center."""
    scale = h*_IPA_JET_STEP
    idx = torch.round(x.detach()/scale) if xp is torch else mx.stop_gradient(mx.round(x/scale))
    z = _bstack(((x-idx*scale)/(1.5*h),xp.zeros_like(x)+(damping/(1.5*h)-1.)), -1, xp)
    powers = _bstack((_bpair(xp.ones_like(x),xp),z),1,xp)
    for step in (2,4,8,16,32):
        z = _bmul(z,z,xp)
        part = _bmul(powers[:,:min(step,_IPA_JET_SIZE-step)],z[:,None],xp)
        powers = _bcat((powers,part),1,xp)
    if slope:
        order = _barray(np.arange(1,_IPA_JET_SIZE)/(1.5*h),x,xp)
        p = _bcat((xp.zeros_like(powers[:,:1]),powers[:,:-1]*order[None,:,None]),1,xp)
        powers = _bstack((powers,p),1,xp)
    else:
        powers = powers[:,None]
    return idx,powers


def _ipa_strip_contract(data, h, x, damping, xp, paired, *, slope=False, plan=None, key=None):
    """Cauchy transform and optional complex derivative in one contraction.

    The prefactor j*z**(j-1) has no singularity at the Taylor origin.
    Materialize independent strips in bounded tiles. Real and imaginary
    rows share a single interleaved coefficient matrix on MLX. Only the
    nondifferentiable integer disk addresses index the host archive.
    """
    offset = 0 if paired else data.shape[0]//2
    # plan is owned by a single _ipa_fuse call. Every structure at a
    # given harmonic sees the SAME frequencies and lifetime. Reuse only
    # those strips, never the scissor-shifted or observed BSE arguments.
    # Bound the resident size even for many distinct indexed linewidths.
    if xp is torch:
        plan = None
    address = (key,h,slope,x.dtype)
    entry = None if plan is None else plan.get(address)
    if entry is None:
        idx,powers = _ipa_strip_basis(h,x,damping,xp,slope)
        if plan is not None:
            size = powers.nbytes+4*len(x)
            if size <= plan["budget"]:
                entry = np.asarray(idx).astype(np.int32), mx.contiguous(mx.swapaxes(powers,-1,-2))
                plan[address] = entry
                plan["budget"] -= size
    if entry is not None:
        idx,powers = entry
    width = data.shape[-2]
    pieces = []
    if xp is torch:
        selectors = idx.long()+offset
        source = _barray(data,x,xp)
    else:
        selectors = (np.asarray(mx.stop_gradient(idx)).astype(np.int32) if entry is None else idx)+offset
    # Adjacent (even reversed) photon grids share Cauchy disks. Read a
    # contiguous slab once, let MLX gather repeated addresses natively.
    # Limit both the host slab and expanded tensor, even on irregular
    # probes spanning unrelated parts of a very large archive.
    block = max(16,((4 if xp is torch else 16)<<20)//(16*width*_IPA_JET_SIZE))
    for start in range(0,len(x),block):
        s = slice(start,start+block)
        p = powers[s]
        if xp is torch:
            c = torch.index_select(source,0,selectors[s])
            y = torch.view_as_real(torch.view_as_complex(p.contiguous())@torch.view_as_complex(c))
        else:
            addresses = selectors[s]
            lo, hi = int(addresses.min()), int(addresses.max())+1
            if lo < 0 or hi > len(data):
                raise IndexError("Optical Cauchy disk outside the validated strip")
            if hi-lo <= len(addresses) and hi-lo <= block//2:
                src = mx.array(data[lo:hi],dtype=x.dtype).reshape(hi-lo,_IPA_JET_SIZE,-1)
                c = mx.take(src,mx.array(addresses-lo),axis=0)
            else:
                c = mx.array(data[addresses],dtype=x.dtype).reshape(len(p),_IPA_JET_SIZE,-1)
            w = (mx.swapaxes(p,-1,-2) if entry is None else p).reshape(len(p),-1,_IPA_JET_SIZE)
            tmp = (w@c).reshape(len(p),p.shape[1],2,width,2)
            y = mx.stack((tmp[:,:,0,:,0]-tmp[:,:,1,:,1],
                          tmp[:,:,1,:,0]+tmp[:,:,0,:,1]),axis=-1)
            mx.eval(y)
        pieces.append(y)
    return _bcat(pieces,0,xp)


class _IPAIndexed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, width, data, h, paired):
        value = _ipa_strip_contract(data,h,x,width,torch,paired,slope=True)
        ctx.save_for_backward(x,width,value[:,1])
        ctx.extra = (data,h,paired)
        return value[:,0]

    @staticmethod
    def backward(ctx, bar):
        x,width,grad = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Nested derivatives must keep the live frequency variables.
            data,h,paired = ctx.extra
            grad = _ipa_strip_contract(data,h,x,width,torch,paired,slope=True)[:,1]
        dx = torch.sum(grad*bar,dim=(1,2))
        dy = torch.sum(grad[...,0]*bar[...,1]-grad[...,1]*bar[...,0],dim=1)
        return dx,dy.sum_to_size(width.shape),None,None,None


def _ipa_strip_state(job, key, xp):
    # MLX replays the *same* minibatch in the adjoint. The short-lived
    # tape belongs to one forward call and cannot be reused across steps.
    if xp is torch:
        return None
    tape = job.get("tape")
    if tape is None:
        return False
    return tape.setdefault(("optical_strips",key),{})


def _ipa_lookup_jets(data,h,x,damping,xp,paired,*,cache=None,name=None,adjoint=True,plan=None):
    if xp is torch:
        width = damping if torch.is_tensor(damping) else x.new_tensor(damping)
        if (getattr(torch._C,"_are_functorch_transforms_active",lambda:False)() or
                torch.autograd.forward_ad.unpack_dual(x).tangent is not None or
                torch.autograd.forward_ad.unpack_dual(width).tangent is not None):
            return _ipa_dense_strip(data,h,x,width,xp,paired)
        if torch.is_grad_enabled() and (x.requires_grad or width.requires_grad):
            return _IPAIndexed.apply(x,width,data,h,paired)
        return _ipa_strip_contract(data,h,x,width,xp,paired)[:,0]
    if cache is None:
        # General operator API, including independent and nested AD queries.
        return _ipa_dense_strip(data,h,x,damping,xp,paired)
    need = bool(adjoint and cache is not False)
    width = damping if hasattr(damping,"shape") else mx.array(damping,dtype=x.dtype)
    if cache is not False and name in cache:
        value = cache[name]
    else:
        value = _ipa_strip_contract(data,h,mx.stop_gradient(x),mx.stop_gradient(width),
                                    mx,paired,slope=need,plan=plan,key=name)
        if cache is not False:
            mx.eval(value)
            cache[name] = value
    if not need:
        return value[:,0]
    return _ipa_jet_pullback(value,x,width)


def _ipa_jet_pullback(value,x,width):
    # F(z) is analytic in each overlap disk. dF/deta = i dF/dx.
    delta = mx.stack((x-mx.stop_gradient(x),mx.zeros_like(x)+(width-mx.stop_gradient(width))),axis=-1)
    return value[:,0]+_bmul(delta[:,None],value[:,1],mx)


def _ipa_dense_strip(data, h, x, damping, xp, paired):
    """The integer address is constant on a Taylor disk. Both components
    of the complex argument are live, including the BSE scissor shift.
    Evaluate all 48 powers with six levels of doubling on either backend.
    """
    idx,powers = _ipa_strip_basis(h,x,damping,xp,False)
    powers = powers[:,0]
    offset = 0 if paired else data.shape[0]//2
    selectors = idx.long()+offset if xp is torch else idx.astype(mx.int32)+offset
    # Materialize only the requested strips. The source is read-only.
    values = _barray(data,x,xp)[selectors]
    if xp is torch and x.device.type=="cpu":
        a = torch.view_as_complex(powers.contiguous())
        b = torch.view_as_complex(values.contiguous())
        return torch.view_as_real((a[:,None]@b)[:,0])
    return _ipa_mm(powers[:,None],values,xp)[:,0]


@functools.lru_cache(maxsize=8)
def _pair_source_bytes(pid,filename,identity):
    a=np.memmap(filename,mode="r",dtype=np.uint8)
    if a.size!=identity[2] or _ipa_index_file(filename)!=identity:
        raise ValueError("The oscillator archive changed during mapping")
    return a
