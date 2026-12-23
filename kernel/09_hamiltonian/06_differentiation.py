

class ExactADSupercellEngine:
    """Image-resolved real-space Jacobians and two-JVP Bloch contractions.

    Use one instance per geometry and parameter snapshot. k and q are fractional.
    Orbital matrices are in eV, displacements in angstrom, masses in amu.
    No global supercell Hessian or dense image Jacobian is needed for a mode.
    """
    @_exact_precision_scope
    @torch.enable_grad()
    def __init__(self, model, batch, *, engine=None, _precision_cache=None, _energy_only=False, _phonon_points=None,
                 _force_rows=False, _row_workspace=None, _phonon_group=None):
        _require_curvature_cutoff(model.cfg, "Exact-AD")
        self.xp = mx if (engine or compute_engine()) == "mlx" else torch
        self.model, batch = _elastic_precision_view(model, batch.clone().detach().cpu(), _precision_cache)
        if self.xp is torch:
            if _precision_cache is None:
                self.model = _exact_norm_view(self.model)
            else:
                if "exact" not in _precision_cache:
                    _precision_cache["exact"] = _exact_norm_view(self.model)
                self.model = _precision_cache["exact"]
        batch = batch.to(next(self.model.parameters()).device)
        # Pure force constants depend on the PES. In particular a Base
        # checkpoint needs no orbital parameters, occupations or parity gates.
        self.band = None if _energy_only else self.model.socket_modules["band_hamiltonian"]
        if not _energy_only and not self.model.edge_readout.enable_parity_split:
            raise ValueError("Activate band_hamiltonian before Exact-AD")
        self.probes = None
        radius = self.model.ground.core.r_max if _energy_only else self.band.radius
        ground = self.model.ground
        self.force_rows = bool(_force_rows)
        # A spin-conditioned FiLM input itself depends on one shell. Its
        # feature must be complete at the boundary of every message cone.
        extra = (self.model.cfg.enable_film and self.model.spin_layer is not None and
                 "spin_hamiltonian" in self.model.active_sockets and getattr(batch, "spins", None) is not None)
        moments = (_moment_topology(batch, ground.moment_cutoff, ground.core.r_max)
                   if ground.moment_cutoff and not self.force_rows else None)
        image_limit = None
        if _row_workspace is not None:
            degree = max(1, int(batch.edge_index.size(1))//len(batch.positions))
            # Budget the unfolded topology and batched derivative work arrays.
            per_image = (9*len(batch.positions)*8 + 512 +
                         8*degree*self.model.cfg.num_channels*(8+2*len(ground.core.layers)))
            image_limit = _row_workspace // per_image
        self.local = local = LocalSupercellUnfolder(batch, ground.core, radius,
                                                     energy_only=_energy_only, phonon_points=_phonon_points,
                                                     moments=moments, extra_hop=extra, force_rows=self.force_rows,
                                                     image_limit=image_limit, phonon_group=_phonon_group)
        if _phonon_group is not None:
            self.force_rows = True
        if not _energy_only:
            self.row, = _band_plan(batch, local.links, local.offsets, self.band.shells, self.band.soc)
        self.n, self.e = len(batch.positions), local.links.size(1)
        self.pbc = batch.pbc.reshape(3).cpu().numpy().astype(bool)
        self.offset = local.graph.node_cell_offset.cpu().numpy()
        self.g = local.graph.unfolded_batch
        # This is the unfolded short-range primitive energy. Charge-dependent
        # periodic D4 belongs to coupled(), evaluated on the periodic quotient.
        self.primitive = batch
        self.molecular_d4 = bool(not self.pbc.any() and self.n > 1 and self.model.d4 is not None
                                 and "d4_dispersion" in self.model.active_sockets)
        self.spin = bool(self.model.spin_layer is not None and "spin_hamiltonian" in self.model.active_sockets
                         and getattr(self.g, "spins", None) is not None)
        self.g._curvature_probe = True
        if self.xp is torch:
            self.zero = local.graph.u_unfold
            self.base = self.g.positions.detach()
            self.prim = local.graph.node_prim_idx
        else:
            # Several primitive cells share one immutable FP64 potential
            # during this batch. Upload weights once, keep geometry local.
            shared = _precision_cache if _energy_only and not self.molecular_d4 else None
            bundle = None if shared is None else shared.get("mlx_phonon_bundle")
            if bundle is None:
                engine = MLXEngine(self.model)
                p = engine.sync_weights(self.model)
                if shared is not None:
                    shared["mlx_phonon_bundle"] = (engine, p)
            else:
                engine, p = bundle
            if self.molecular_d4:
                opts = engine._options(self.model, dict(training=False, compute_forces=False,
                                                       compute_dipole=False, compute_polarizability=False))
                x, _, self.flags, _ = engine._prepare_inputs(self.g, opts, mx.float64, torch.float64, self.model)
            else:
                x = _mlx_build_inputs(self.g, backend=engine.backend, dtype=mx.float64, field_scale=1.,
                                      need_dense=False, need_spin_pairs=False, torch_dtype=torch.float64)
            x.edge_seg = _MLXForwardSegments(x.src_np, x.n_atoms)
            spec = replace(engine.spec, band_active=False, epc_active=False, elastic_active=False,
                           binding_active=False, optical_sockets=())
            self.ctx = _MLXCtx(p, x, spec, mx.float64, p[engine.st_basis_name],
                               p.get(engine.st3_basis_name), d4_bridge=engine.d4)
            if self.e and (hasattr(self.band, "environment_shift") or hasattr(self.band, "crystal_field")):
                owners = local.links[0].detach().cpu().numpy()
                order = np.argsort(owners, kind="stable")
                self.shell_reduce = (mx.array(order, dtype=mx.int32), _MLXForwardSegments(owners[order], self.n))
            self.topology = _mlx_edge_indices(local.index, self.g.batch, local.offsets.new_zeros(2*self.e, 3),
                                                local.rev, local.onsite)
            self.zero, self.base = mx.zeros_like(x.pos), x.pos
            self.prim = _mlx_to_mx(local.graph.node_prim_idx, mx.int32)

        self.moment, self.moment_primitive = None, None
        if moments is not None and moments[0].shape[1] and not self.molecular_d4:
            self.moment_primitive = moments
            off, shift = None, None
            edges = local.graph.moment_links
            if _phonon_group is not None:
                vec = moments[1].to(batch.positions)@batch.cell.reshape(3, 3)
                shift = _barray(vec.detach().cpu().numpy(), self.zero, self.xp)
            elif local.harmonic_R is not None:
                item, shifts = moments
                edges = torch.cat((item, item+self.n, item+2*self.n), 1)
                off = shifts.detach().cpu().numpy()
                vec = shifts.to(batch.positions)@batch.cell.reshape(3, 3)
                shift = _barray(vec.detach().cpu().numpy(), self.zero, self.xp)
            sites = len(self.g.positions) if _phonon_group is not None else self.n*(3 if off is not None else 1)
            arrays = (edges[0], edges[1], self.g.atom_types.reshape(-1)[:sites])
            self.moment = (off, shift, *(_bindex(v.detach().cpu().numpy(), self.zero, self.xp) for v in arrays))

    def _moment_sum(self, u, q, weights):
        """Use the very same site energy in image, harmonic and ordinary AD."""
        xp = self.xp
        offsets, shift, src, dst, species = self.moment
        pos = self.base+u
        vec = pos[dst]-pos[src]
        if offsets is not None:
            h = _harmonic_transfer(offsets, q, u, xp)
            end = u[dst]
            vec = vec + _bcat((shift, shift, shift), 0, xp) + (_bloch_neighbour(end, h)-end)
        elif shift is not None:
            vec = (vec.reshape(-1, len(shift), 3) + shift).reshape(-1, 3)
        basis = _moment_basis(vec, src, len(species), self.model.ground.moment_cutoff, xp)
        return xp.sum(basis*weights[species])

    def _read(self, u, *, energy=False, gamma=True, transfer=None, q=None):
        pos, local, band = self.base + u, self.local, self.band
        if (local.harmonic_R is not None) != (transfer is not None):
            raise ValueError("A harmonic energy derivative requires the matching Bloch edge transfer")
        sites = len(pos) if self.force_rows else (self.n if transfer is None else 3*self.n)
        if band is None and not energy:
            raise ValueError("An energy-only Exact-AD view has no orbital derivative")
        if self.xp is torch:
            g = copy.copy(self.g)
            g.positions = pos
            if transfer is not None:
                g._bloch_transfer = transfer
                end = u[g.edge_index[1]]
                g.shifts = g.shifts + (_bloch_neighbour(end, transfer)-end)
            core = self.model.ground.core
            if energy and self.molecular_d4:
                with compute_engine_scope("torch"):
                    out = self.model(g, training=False, compute_forces=False, compute_dipole=False,
                                     compute_polarizability=False, compute_effective_field=False)
                return (out["energy_short"]+out["energy_d4"]).sum()
            if self.model.cfg.enable_film:
                # The nonlocal electric response belongs to the separate
                # polar vertex. Retain the local spin conditioning here.
                g.film_condition = None
                if self.spin:
                    zero = torch.zeros_like(pos[:, 0])
                    sn = _smooth_scalar_bound(g.spins.square().sum(-1), max_abs=4.)
                    sp = _smooth_scalar_bound(self.model._spin_condition(g, g.spins), max_abs=4.)
                    g.film_condition = torch.stack((zero, zero, sn, sp), -1)
            features = core(g)
            if energy:
                # The curvature of an isolated atom is zero, including its parameter derivative.
                value = self.model.ground.energy_head(features[0][:sites])[:, 0].sum() + 0.*u.square().sum()
                if self.moment is not None:
                    value = value + self._moment_sum(u, q, self.model.ground.moment_coefficients)
                return value
            if len(features) == 6:
                s, v, t2 = features[:3]
                a, t3 = torch.zeros_like(v), None
            else:
                s, v, a, t2, t3 = features[:5]
            index = local.index
            vec = pos[index[1]]-pos[index[0]]
            r = _torch_bond_norm(vec).clamp_min(1.e-12)
            state = SimpleNamespace(s=s, v=v, a=a, t2=t2, t3=t3, edge_index=index,
                                    edge_vec=vec, edge_r=r, edge_rev_index=local.rev,
                                    is_onsite_edge=local.onsite, cutoff=_c2_cutoff_unit((r/band.radius).clamp(0., 1.)))
            vars(state).update(self.model.edge_readout(state, core.rbf(r*(core.r_max/band.radius))))
            nodes = {key: None if value is None else value[:self.n] for key, value in
                     (("s", s), ("v", v), ("a", a), ("t2", t2), ("t3", t3))}
            moments = None
            if band.soc and self.spin:
                adapted = self.model.response.adapter(state)["s"][:self.n]
                magnitude = self.model.spin_layer.moment_head(adapted)+_SOFTPLUS_UNIT_SHIFT
                moments = torch.nn.functional.softplus(magnitude)*g.spins[:self.n]
            nodes["band_source_s"] = s
            if getattr(g, "atomic_numbers", None) is not None:
                nodes["site_z"] = g.atomic_numbers[:self.n]
                nodes["band_site_z"] = g.atomic_numbers
            nodes["band_central_edges"] = self.e
            if hasattr(band,"multicentre"):
                a,b = g.edge_index
                nodes["band_multipoles"] = _multicentre_moments(
                    pos[b]+g.shifts-pos[a],g.atomic_numbers,g.edge_index,min(core.r_max,band.radius),torch)
            blocks = _band_real_blocks(dict(band.named_parameters()), nodes, vars(state), band.basis.to(pos),
                                       band.basis3.to(pos), band.shells, band.soc, band.orthogonal, moments, torch, radius=band.radius)
        else:
            c = self.ctx
            if energy and self.molecular_d4:
                spins = c.X.spins if self.spin else mx.zeros_like(pos)
                out = _mlx_mixed_terms(replace(c, qeq_geometry=None), pos, None, spins, c.X.field, self.flags)
                return mx.sum(out["energy_short"]+out["energy_d4"])
            shift = c.X.shifts
            if transfer is not None:
                c = replace(c, X=replace(c.X, extras={**c.X.extras, "bloch_transfer": transfer}))
                end = mx.take(u, c.X.dst, axis=0)
                shift = shift + (_bloch_neighbour(end, transfer)-end)
            geo = _mlx_make_geometry(c, pos, c.X.cells, shift)
            condition = None
            if c.spec.enable_film and self.spin:
                zero = mx.zeros_like(pos[:, 0])
                sn = _mlx_smooth_scalar_bound(mx.sum(c.X.spins**2, axis=-1), max_abs=4.)
                sp = _mlx_smooth_scalar_bound(_mlx_spin_condition(c, geo, c.X.spins), max_abs=4.)
                condition = mx.stack((zero, zero, sn, sp), axis=-1)
            features = _mlx_run_core(c, c.spec.ground, geo, condition, c.X.film_activity)
            if energy:
                value = mx.sum(_mlx_mlp(c.P, "ground.energy_head", features["s"][:sites])[:, 0])
                if self.moment is not None:
                    value = value + self._moment_sum(u, q, c.P["ground.moment_coefficients"])
                return value
            edge = _mlx_band_graph(c, pos, c.X.cells, features, self.topology, band.radius)
            p = {key: c.P["socket_modules.band_hamiltonian."+key] for key, _ in band.named_parameters()}
            nodes = {k: None if v is None else v[:self.n] for k, v in features.items()}
            moments = None
            if band.soc and self.spin:
                adapted = _mlx_adapt_features(c, features)["s"][:self.n]
                magnitude = _mlx_mlp(c.P, "spin_layer.moment_head", adapted)+_SOFTPLUS_UNIT_SHIFT
                moments = _mlx_softplus(magnitude)*c.X.spins[:self.n]
            nodes["band_source_s"] = features["s"]
            if c.X.atomic_numbers is not None:
                nodes["site_z"] = c.X.atomic_numbers[:self.n]
                nodes["band_site_z"] = c.X.atomic_numbers
            nodes["band_central_edges"] = self.e
            if hasattr(self, "shell_reduce"):
                nodes["band_shell_reduce"] = self.shell_reduce
            if "multicentre" in p:
                nodes["band_multipoles"] = _multicentre_moments(
                    geo.edge_vec,c.X.atomic_numbers,(c.X.src,c.X.dst),
                    min(c.spec.ground.r_max,band.radius),mx,reduction=(None,c.X.edge_seg))
            basis,basis3=_mlx_orbital_bases(c,"socket_modules.band_hamiltonian.")
            blocks = _band_real_blocks(p, nodes, edge, basis, basis3, band.shells,
                                       band.soc, band.orthogonal, moments, mx, radius=band.radius)
        h0, he, s0, se = blocks
        se = se[:self.e]
        factor = _band_overlap_scale(se, self.row, self.xp, jvp=True)
        # The global scalar bound has crystal momentum zero. The translation-
        # invariant subgradient averages equivalent image maxima. Its variation
        # vanishes for q != 0 and must not multiply a single local image.
        if not gamma:
            factor = factor.detach() if self.xp is torch else mx.stop_gradient(factor)
        return _bstack((_bcat((h0, he[:self.e]), 0, self.xp),
                        _bcat((s0, se*factor), 0, self.xp)), 0, self.xp)

    def _check_q(self, q):
        if not np.isfinite(q).all() or np.any(np.abs(np.asarray(q)[..., ~self.pbc]) > 1.e-9):
            raise ValueError("Wave vector outside the periodic subspace")
        grid = self.local.folded_q
        if grid is not None:
            delta = np.asarray(q).reshape(-1, 1, 3) - grid
            if not np.all(np.any(np.max(abs(delta-np.rint(delta)), axis=-1) <= 1.e-14, axis=1)):
                raise ValueError("Wave vector not in this exact displacement quotient")

    @_exact_precision_scope
    @torch.enable_grad()
    def compute_bloch_gS_jvp(self, k, q, mode, masses, *, include_overlap=False, realspace=False):
        """Return dH and optionally dS. Keep the overlap Pulay term available."""
        xp = self.xp
        self._check_q(k)
        self._check_q(q)
        t = _mode_displacements(mode, masses, self.offset, self.prim, q, self.zero, xp)
        read = functools.partial(self._read, gamma=bool(np.max(np.abs(q-np.rint(q))) < 1.e-14))
        if xp is torch:
            a, b = [torch.func.jvp(read, (self.zero,), (t[..., j],))[1] for j in range(2)]
        else:
            a, b = [mx.jvp(read, [self.zero], [t[..., j]])[1][0] for j in range(2)]
        z = _bstack((a[..., 0]-b[..., 1], a[..., 1]+b[..., 0]), -1, xp)
        def project(block):
            return block if realspace else _bloch_blocks(block, self.row, np.asarray(k).reshape(-1, 3), xp)
        return (project(z[0]), project(z[1])) if include_overlap else project(z[0])

    @_exact_precision_scope
    @torch.enable_grad()
    def extract_realspace_gS(self, chunk_size=16, *, create_graph=False):
        """Explicit output only. Bound VJP work space independently of orbital count."""
        xp = self.xp
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        def h(u):
            return self._read(u)[0] + 0.*_bsum(u, (0, 1), xp)
        blocks = h(self.zero)
        count = math.prod(blocks.shape)
        pieces = []
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            if xp is torch:
                seed = blocks.new_zeros((end-start, count))
                seed[:, start:end].fill_diagonal_(1.)
                part, = torch.autograd.grad(blocks.flatten(), self.zero, seed, is_grads_batched=True,
                                            retain_graph=create_graph or end < count, create_graph=create_graph)
            else:
                def backward(seed):
                    return mx.vjp(h, [self.zero], [seed.reshape(blocks.shape)])[1][0]
                seed = (mx.arange(start, end)[:, None] == mx.arange(count)[None, :]).astype(blocks.dtype)
                part = _mlx_curvature_map(backward)(seed)
                mx.eval(part)
            pieces.append(part)
        jac = _bcat(pieces, 0, xp).reshape(*blocks.shape, *self.zero.shape)
        return xp.moveaxis(jac, -3, -1)

    @classmethod
    def coupled(cls,model,batch,*,engine=None,workspace_mib=512,response=True):
        """Explicitly choose total-energy force constants without allocating a local cone."""
        return CoupledForceConstants(model,batch,engine=engine,workspace_mib=workspace_mib,response=response)

    def total_dynamical_matrix(self,q,masses,**options):
        return self.coupled(self.model,self.primitive,
            engine="torch" if self.xp is torch else "mlx").dynamical_matrix(q,masses,**options)

    @_exact_precision_scope
    @torch.enable_grad()
    def dynamical_matvec(self, q, mode, masses, *, create_graph=False):
        """B(q)^* Hess(E_central) B(q), in eV/(amu angstrom^2).

        Both contractions are essential: summing energies of the truncated
        boundary or omitting the adjoint phase double counts image forces.
        """
        xp = self.xp
        self._check_q(q)
        if self.local.harmonic_R is not None:
            v = _mode_displacements(mode, masses, self.offset[:self.n], self.prim[:self.n], q, self.zero, xp)
            col = _harmonic_hvp(self, q, v[None, ..., 0], v[None, ..., 1], create_graph)[0]
            return col/_barray(np.sqrt(masses), self.zero, xp)[:, None, None]
        t = _mode_displacements(mode, masses, self.offset, self.prim, q, self.zero, xp)
        if xp is torch:
            grad = torch.autograd.grad(self._read(self.zero, energy=True), self.zero, create_graph=True)[0]
            def hvp(j):
                return torch.autograd.grad(grad, self.zero, t[..., j], retain_graph=create_graph or j == 0,
                                           create_graph=create_graph)[0]
        else:
            grad = mx.grad(lambda u: self._read(u, energy=True))
            def hvp(j):
                return mx.vjp(grad, [self.zero], [t[..., j]])[1][0]
        y = _bstack((hvp(0), hvp(1)), -1, xp)
        phase = _band_phase(-np.asarray(q).reshape(1, 3), self.offset, self.zero, xp)[0]
        folded = _bscatter(_bmul(phase[:, None], y, xp), self.prim, self.n, xp)
        return folded / _barray(np.sqrt(masses), self.zero, xp)[:, None, None]

    @_exact_precision_scope
    @torch.enable_grad()
    def partial_modes(self, q, masses, count, *, fields=None, include_translations=False, internal=None,
                      block_size=4, max_basis=None, max_steps=80, rtol=1.e-8, atol=1.e-10, seed=0):
        """Thick-restart block Lanczos for the lowest *signed* phonon spectrum.

        Count includes translations only when requested. A repeated boundary
        frequency is returned as a whole multiplet. Mass-weighted modes have
        shape [branch, atom, xyz, Re/Im]. This is an inference operation. Only
        the small Ritz problem and orthogonalization use host complex doubles.
        """
        q = np.asarray(q, dtype=np.float64)
        masses = np.asarray(masses, dtype=np.float64)
        self._check_q(q)
        n = self.n
        if q.shape != (3,) or masses.shape != (n,) or np.any(masses <= 0.) or not np.isfinite(masses).all():
            raise ValueError("A reciprocal vector and one positive mass per atom are required")
        gamma = np.max(np.abs(q-np.rint(q))) < 1.e-14
        t = _mass_translations(masses) if gamma else np.empty((3*n, 0))
        add = bool(gamma and include_translations)
        available = 3*n-t.shape[1]
        if not 1 <= count <= available+(3 if add else 0) or int(count) != count:
            raise ValueError("Requested more phonon branches than available in the projected space")
        if (block_size < 1 or int(block_size) != block_size or max_steps < 1 or int(max_steps) != max_steps
                or not (math.isfinite(atol+rtol) and atol > 0. and rtol > 0.)
                or (max_basis is not None and (max_basis < 1 or int(max_basis) != max_basis))):
            raise ValueError("Invalid block dimension, iteration limit or residual tolerance")
        count, block_size = int(count), int(block_size)
        max_basis = int(max_basis) if max_basis is not None else None
        select = min(count, available)
        size = min(available, max_basis if max_basis is not None else max(8*block_size, 4*(select+3)))
        if size < min(available, select+block_size+1):
            raise ValueError("Lanczos subspace needs room for a guard state and a restart block")
        source = kernel = None
        if fields is not None:
            source = _complex_numpy(fields[1])/np.repeat(np.sqrt(masses), 3)[None, :]
            kernel = _mlx_numpy_of(fields[2]).reshape(-1, 1)
            if source.shape != (len(kernel), 3*n) or not np.isfinite(kernel).all() or not np.isfinite(source).all():
                raise ValueError("Invalid nonanalytic force-constant factors")
        def project(x):
            return x-t@(t.T@x) if gamma else x
        def operator(x):
            result = []
            # Bound the HVP tape, including for a large first block.
            for i in range(0, x.shape[1], block_size):
                basis = x[:, i:i+block_size].T
                if self.molecular_d4:
                    result.extend(_complex_numpy(self.dynamical_matvec(q, v.reshape(n, 3), masses)).reshape(-1,1)
                                  for v in basis)
                else:
                    col = _dynamical_columns(self, q, masses, 0, len(basis), vectors=basis)
                    result.append(_complex_numpy(col).astype(np.complex128, copy=False))
            y = np.concatenate(result, 1)
            if internal is not None:
                y += internal(x)
            if source is not None:
                y += source.conj().T@(kernel*(source@x))
            if not np.isfinite(y).all():
                raise FloatingPointError("Nonfinite block Hessian action")
            return project(y)
        rng = np.random.default_rng(seed)
        real_q = np.max(abs(2.*q-np.rint(2.*q))) < 1.e-14
        def noise(width):
            v = rng.normal(size=(3*n, width))
            return v if real_q else v+1j*rng.normal(size=v.shape)
        vec = act = np.empty((3*n, 0), dtype=np.complex128)
        trials = noise(min(size, max(select+2, block_size)))
        steps = matvecs = kept = 0
        # Full reorthogonalization is necessary at highly degenerate points.
        # Propagate paired images through each restart without redoing HVPs.
        while select and steps < max_steps:
            for _ in range(2):
                trials = project(trials-vec@(vec.conj().T@trials))
            if real_q and np.linalg.norm(trials.imag) <= 1.e-13*np.linalg.norm(trials):
                trials = trials.real
            u, s, _ = np.linalg.svd(trials, full_matrices=False)
            v = u[:, :min(int(np.sum(s > 1.e-13)), size-vec.shape[1])]
            if not v.shape[1]:
                if vec.shape[1] >= size:
                    raise RuntimeError("Lanczos basis exhausted before a complete multiplet converged")
                trials = noise(block_size)
                steps += 1
                continue
            a = operator(v)
            matvecs += v.shape[1]
            steps += 1
            vec, act = np.column_stack((vec, v)), np.column_stack((act, a))
            small = vec.conj().T@act
            vals, rot = np.linalg.eigh(.5*(small+small.conj().T))
            x, ax = vec@rot, act@rot
            diff = ax-x*vals
            residual = np.linalg.norm(diff, axis=0)
            if len(vals) >= select:
                tol = atol+rtol*np.abs(vals)
                kept = int(np.searchsorted(vals, vals[select-1]+tol[select-1], side="right"))
                freq = np.sign(vals)*np.sqrt(abs(vals))*_PHONON_EV
                while kept < len(vals) and freq[kept]-freq[kept-1] < 1.e-7:
                    kept += 1
                guard = min(kept+1, len(vals))
                if (kept < len(vals) or len(vals) == available) and np.all(residual[:guard] <= tol[:guard]):
                    break
                if len(vals) == available:
                    raise RuntimeError(f"Non-Hermitian or inaccurate phonon action, residual {residual[:guard].max():.3g}")
            if vec.shape[1] >= size:
                retain = min(size-block_size, max(select+2, size//2))
                if kept >= retain and kept >= size-block_size:
                    raise RuntimeError("Increase max_basis to keep the boundary multiplet and a guard state")
                vec, act = x[:, :retain], ax[:, :retain]
            pending = np.flatnonzero(residual > atol+rtol*np.abs(vals))[:block_size]
            trials = diff[:, pending]
            if trials.shape[1] < block_size:
                trials = np.column_stack((trials, noise(block_size-trials.shape[1])))
        else:
            if select:
                raise RuntimeError(f"Phonon subspace failed to converge after {steps} block iterations")
            vals, residual, x = np.empty(0), np.empty(0), vec
        vals, residual, x = vals[:kept], residual[:kept], x[:, :kept]
        if add:
            vals = np.r_[vals, np.zeros(3)]
            residual, x = np.r_[residual, np.zeros(3)], np.column_stack((x, t))
            ix = np.argsort(vals, kind="stable")
            boundary = vals[ix[count-1]]
            end = int(np.searchsorted(vals[ix], boundary+atol+rtol*abs(boundary), side="right"))
            freq = np.sign(vals[ix])*np.sqrt(abs(vals[ix]))*_PHONON_EV
            while end < len(ix) and freq[end]-freq[end-1] < 1.e-7:
                end += 1
            ix = ix[:end]
            vals, residual, x = vals[ix], residual[ix], x[:, ix]
        freq = np.sign(vals)*np.sqrt(np.abs(vals))*(_PHONON_EV*1000.)
        modes = x.T.reshape(-1, n, 3)
        return dict(eigenvalues=vals, phonon_freq_mev=freq, phonon_modes=np.stack((modes.real, modes.imag), -1),
                    residual=residual, iterations=steps, matvecs=matvecs, converged=True)

    @_exact_precision_scope
    def stability_probe(self, q, masses, *, max_iter=16, rtol=1.e-7, seed=0):
        """Lowest short-range Ritz mode without storing the force-constant matrix.

        Work is bounded by max_iter HVPs. A small residual certifies a Ritz
        pair, not the absence of softer modes in an unvisited subspace.
        """
        self._check_q(q)
        masses = np.asarray(masses, dtype=np.float64)
        if (masses.shape != (self.n,) or not np.isfinite(masses).all() or np.any(masses <= 0.) or
                int(max_iter) < 1 or not np.isfinite(rtol) or rtol <= 0.):
            raise ValueError("Expected one positive mass per atom, positive max_iter and rtol")
        gamma = np.max(np.abs(q-np.rint(q))) < 1.e-14
        trans = _mass_translations(masses) if gamma else None
        def project(x):
            return x if trans is None else x-trans@(trans.T@x)
        size = 3*self.n
        count = min(int(max_iter), size-(3 if gamma else 0))
        if count == 0:
            return dict(eigenvalue=0., signed_frequency_mev=0., iterations=0, residual=0.,
                        converged=True, unstable=False, mode=None)
        rng = np.random.default_rng(seed)
        v = project(rng.standard_normal(size)+1j*rng.standard_normal(size))
        v /= np.linalg.norm(v)
        basis, images = [], []
        for _ in range(count):
            vector = np.stack((v.real, v.imag), -1).reshape(self.n, 3, 2)
            y = _mlx_numpy_of(self.dynamical_matvec(q, vector, masses))
            w = project((y[..., 0]+1j*y[..., 1]).reshape(-1))
            if not np.isfinite(w).all():
                raise FloatingPointError("Non-finite dynamical Hessian-vector product")
            basis.append(v)
            images.append(w)
            b, a = np.stack(basis, 1), np.stack(images, 1)
            small = b.conj().T@a
            vals, coeff = np.linalg.eigh(.5*(small+small.conj().T))
            eig, mode = float(vals[0]), b@coeff[:, 0]
            residual = float(np.linalg.norm(a@coeff[:, 0]-eig*mode))
            tol = rtol*max(abs(eig), 1.e-10)
            if residual <= tol:
                break
            # Reorthogonalize twice to prevent ghost eigenvalues near zero.
            v = w-b@(b.conj().T@w)
            v = project(v-b@(b.conj().T@v))
            norm = np.linalg.norm(v)
            if norm <= 1.e-14*max(1., np.linalg.norm(w)):
                break
            v /= norm
        return dict(eigenvalue=eig, signed_frequency_mev=math.copysign(_PHONON_EV*1.e3*math.sqrt(abs(eig)), eig),
                    iterations=len(basis), residual=residual, converged=residual <= tol,
                    unstable=eig+residual < -1.e-11, mode=mode.reshape(self.n, 3))
