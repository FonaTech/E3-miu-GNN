

class QuantumWindowEngine:
    """Single-geometry inference snapshot for band, phonon and EPC windows.

    Use a model in eval mode. The full training API and its gradients are
    unchanged. Native block actions are shared across Torch and MLX.
    'krylov' uses a matrix-free folded spectrum and overlap CG. 'sparse'
    uses an optional host SciPy sparse LU preconditioner. It is faster for
    many interior windows but its fill-in can exceed the hopping storage.
    """

    @torch.no_grad()
    def __init__(self, model, batch, *, engine=None, epc=False, k_chunk=8):
        if model.training or len(batch.ptr) != 2:
            raise ValueError("Quantum windows need one structure and model.eval()")
        if "band_hamiltonian" not in model.active_sockets or (epc and "epc_socket" not in model.active_sockets):
            raise ValueError("Activate the requested band and EPC sockets before taking a snapshot")
        if int(k_chunk) != k_chunk or k_chunk < 1:
            raise ValueError("k_chunk must be a positive integer")
        self.backend = engine or compute_engine()
        if self.backend not in ("torch", "mlx"):
            raise ValueError("Choose torch or mlx")
        self.k_chunk, self.model = int(k_chunk), model
        self.batch = b = batch.clone()
        self.pbc = _mlx_numpy_of(b.pbc).reshape(3).astype(bool)
        self.cell = _mlx_numpy_of(b.cell).reshape(3,3).astype(float)
        self.n = len(b.positions)
        projection = _band_edge_projection(b, b.positions)
        use_attention = bool(epc and self.pbc.any() and getattr(model, "optical", None) is not None
                             and model.optical.attention_gate.detach().count_nonzero()
                             and (_epc_arrays(b, "epc_metal_input", 0, 0) is None or
                                  _epc_arrays(b, "epc_screening_input", 0, 2) is None))
        request = dict(k_chunk=self.k_chunk, epc=epc, optical_attention=use_attention, capture_readout=epc,
                       population=None if projection is None else _mlx_numpy_of(projection).reshape(-1))
        b._band_snapshot = request
        b._quantum_label_filter = b.epc_anchor = b._epc_label_outputs = False
        # A training batch may have bypassed screening for short-only targets.
        # Inference reports both amplitudes and always reconstructs the total.
        b._epc_short_rows = ()
        b._epc_compact = True
        b._epc_no_born = not self.pbc.any() or _epc_arrays(b, "epc_born_input", 0, 3) is not None
        try:
            with compute_engine_scope(self.backend):
                out = model(b, compute_forces=False, compute_dipole=False, compute_effective_field=False,
                            compute_polarizability=False, training=False)
        finally:
            del b._band_snapshot
        self.xp = xp = torch if self.backend == "torch" else mx
        self.out = {k: v for k, v in out.items() if k in _WINDOW_INPUTS}
        self.h, self.s = self.out["H_realspace"], self.out["S_realspace"]
        self.d, self.size = self.h.shape[1], self.h.shape[1]*self.n
        self.row, self.epc = request["row"], request.get("epc_row")
        self.size = _physical_bands(self.row,self.size)
        self.grid = request.get("wave_grid")
        self._derivative = self._ifc = None
        self._active = frozenset(model.active_sockets)
        self._version = tuple((id(p), p._version) for p in model.parameters())
        self.masses = self.epc.masses if epc else None
        if epc:
            with self._scope():
                # The full edge snapshot can be released immediately. A later
                # fixed-state response fit needs just the on-site descriptors.
                self._epc_env = _epc_species_features(request.pop("coefficients")[0], xp)
                self.positions = _barray(_mlx_numpy_of(b.positions), self.h, xp)
                born = self.epc.born_input
                if born is not None:
                    born = _barray(born, self.h, xp)
                elif self.pbc.any():
                    born = self.out["bec"]
                else:
                    born = _barray(np.zeros((self.n,3,3)), self.h, xp)
                self.born = _epc_neutral_born(born, xp)
                self.alpha = (self.out["static_polarizability_reduced"][0] if self.epc.screening is None
                              else _barray(self.epc.screening, self.h, xp))
                self.metal = (self.out["zero_gap_prob"][0] if self.epc.metal is None
                              else _barray(self.epc.metal, self.h, xp))
                self.q_tf = self.out["_epc_q_tf"][0] if self.epc.q_tf is None else self.epc.q_tf
                if xp is not torch:
                    mx.eval(self.born, self.alpha, self.metal)

    def _scope(self):
        if self.xp is torch:
            return torch.no_grad()
        return MLXEngine._Scope(MLXEngine.device_for(self.h.dtype))

    def _directions(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(points) or not np.isfinite(points).all() or np.any(np.abs(points[:, ~self.pbc]) > 1.e-10):
            raise ValueError("Wave vectors must be finite and in the periodic subspace")
        return points

    def _dense(self, k, *, vectors=True):
        h = _bloch_blocks(self.h, self.row, k, self.xp)
        s = None if self.row.orthogonal else _bloch_blocks(self.s, self.row, k, self.xp)
        if not vectors:
            return _band_values(h, s, self.xp), None
        return (_band_inference_frame(h, s, self.xp) if self.epc is None else
                _band_eigh(h, s, self.xp))

    def _band_tiles(self, k, indices=None, *, vectors=True):
        ids = _quantum_axis_indices(indices, self.size, "band window") if indices is not None else None
        for start in range(0, len(k), self.k_chunk):
            points = k[start:start+self.k_chunk]
            with self._scope():
                e, c = self._dense(points, vectors=vectors)
                energies = _mlx_numpy_of(e)
                if ids is not None:
                    include = np.zeros(self.size, bool)
                    include[ids] = True
                    if np.any((np.diff(energies, axis=1) < 1.e-4) & (include[1:] != include[:-1])):
                        raise ValueError("Band selection splits a degenerate multiplet")
                    energies = energies[:, ids]
                    if vectors:
                        c = c[:, :, _bindex(ids, c, self.xp), :]
                tile = dict(k_points=points.copy(), eigenvalues_k=energies.copy(), start=start)
                if vectors:
                    tile["eigenvectors_k"] = _mlx_numpy_of(c).copy()
            yield tile

    def fermi_level(self, k_points=None, *, electron_count=None, temperature_k=300., spin_weight=None,
                    k_weights=None, full_bz_weights=False):
        """Solve charge conservation on a BZ quadrature without shifting any output.

        The count is per cell in the *modelled* orbitals, excluding frozen
        cores. With no explicit count use n_occupied times the spin weight.
        The default spin weight is one for spinors, two for scalar bands.
        Supply one for a single independent spin sector. An explicit scalar
        quadrature may use symmetry weights only for a symmetry of this H.
        A line path and its extrema alone do not determine a Fermi energy.
        """
        points = self._directions(self.row.k if k_points is None else k_points)
        if k_points is None and k_weights is None:
            k_weights = (self.epc.k_weights if self.epc is not None else _epc_arrays(self.batch, "k_weights", 0, 1))
        if self.pbc.any():
            weights = _transport_mesh(points, self.pbc, k_weights, "k_weights", full_bz_weights)
        else:
            if len(points) != 1:
                raise ValueError("An isolated system has a single Gamma point")
            if k_weights is not None:
                _mesh_weights(k_weights, 1, "k_weights")
            weights = np.ones(1)
        spinor = self.model.socket_modules["band_hamiltonian"].soc
        spin = float(spin_weight) if spin_weight is not None else (1. if spinor else 2.)
        if not (math.isfinite(spin) and spin > 0.) or (spinor and spin != 1.):
            raise ValueError("Invalid multiplicity. Spinor levels count each spin explicitly")
        number = self.row.occupied*spin if electron_count is None else float(electron_count)
        temp = np.atleast_1d(np.asarray(temperature_k, float))
        if (temp.ndim != 1 or not len(temp) or not np.isfinite(temp).all() or (temp <= 0.).any()
                or not 0. < number < spin*self.size):
            raise ValueError("Require positive temperatures and an electron count inside the modelled subspace")
        # Store only the spectrum. Each (generalized) solve is k-tiled.
        energies = np.empty((len(points), self.size))
        for item in self._band_tiles(points, vectors=False):
            start = item["start"]
            energies[start:start+len(item["k_points"])] = item["eigenvalues_k"]
        keep = weights > 0.
        if not keep.all():
            energies, weights = energies[keep], weights[keep]
        mu, n, deriv = np.asarray([_fermi_fixed_count(energies, weights, number/spin, _KB_EV_K*t)
                                   for t in temp]).T
        return dict(fermi_ev=mu, temperature_k=temp.copy(), electron_count=spin*n,
                    dn_dmu_per_ev=spin*deriv, spin_weight=spin)

    def bands(self, k_points=None, *, band_indices=None, energy_window=None, max_states=16,
              solver="sparse", max_steps=96, rtol=None, seed=0, vectors=True):
        """Yield k tiles or variable-width eV windows, without retaining previous tiles.

        Band indices are zero based. An energy interval is not an index
        promise. Every eigenpair is checked in H C = S C E. A residual
        alone is not a proof that no other eigenvalues lie in an interval.
        """
        k = self._directions(self.row.k if k_points is None else k_points)
        if energy_window is None:
            yield from self._band_tiles(k, band_indices, vectors=vectors)
            return
        if (band_indices is not None or solver not in ("sparse", "krylov") or
                int(max_states) != max_states or max_states <= 0 or max_steps < 1):
            raise ValueError("Supply an energy interval, a positive state limit and sparse or krylov")
        low, high = map(float, energy_window)
        if not math.isfinite(low+high) or not low < high:
            raise ValueError("Expected a finite increasing energy interval")
        for i, point in enumerate(k):
            with self._scope():
                op = _SparseBlochPencil(self.h, self.s, self.row, point, self.xp)
                tol = max(64*op.eps, 1.e-10) if rtol is None else float(rtol)
                if not math.isfinite(tol) or tol <= 0:
                    raise ValueError("Positive relative residual tolerance required")
                e, c, r, steps = op.solve((low, high), int(max_states), rtol=tol, max_steps=int(max_steps),
                                          solver=solver, seed=seed+i)
                item = dict(k_points=point[None].copy(), eigenvalues_k=e[None], start=i,
                            residual=r[None], iterations=steps)
                if vectors:
                    item["eigenvectors_k"] = np.stack((c.real, c.imag), -1)[None]
            yield item

    def _current_snapshot(self):
        if self.model.training or self._active != frozenset(self.model.active_sockets) or (
                self._version != tuple((id(p), p._version) for p in self.model.parameters())):
            raise RuntimeError("Take a new quantum snapshot after updating the model")

    def prepare_force_constants(self, *, workspace_mib=256):
        """Amortize the short-range Hessian over repeated full mode sweeps.

        The stored IFCs never replace supplied DFPT modes or a partial
        matrix-free solve. Returns the same frozen table on subsequent calls.
        """
        self._current_snapshot()
        if self._ifc is None:
            self._ifc = generate_force_constants(self.model, self.batch, engine=self.backend,
                                                 workspace_mib=workspace_mib)
        return self._ifc

    def _ad(self):
        self._current_snapshot()
        if self._derivative is None:
            phonons = _epc_mode(self.model.cfg.epc_ad_mode) == "head"
            self._derivative = ExactADSupercellEngine(self.model, self.batch, engine=self.backend,
                                                      _energy_only=phonons,
                                                      _phonon_points=np.empty((0, 3)) if phonons else None)
        return self._derivative

    def _fields(self, q, *, split_vertex=False):
        if self.epc is None:
            raise ValueError("Take the snapshot with epc=True")
        row = self.epc
        if row.short_only:
            return (None, None) if split_vertex else None
        waves = _epc_waves(self.cell, self.pbc, q, row.ewald, grid=self.grid)
        return _epc_polar_fields(waves, self.positions, self.born, self.alpha, self.metal, row, self.xp,
                                 gamma=bool(np.all(q == np.rint(q))), q_tf=self.q_tf, split_vertex=split_vertex)

    def harmonic_response(self, q_point, displacement=None, *, polar=True):
        """Decompose the *same* harmonic operator used for a mode solve.

        One fractional q, Cartesian Bloch amplitudes u in Å, one unit-cell
        Fourier norm. Energy = u† Phi u / 2, force = -Phi u, in eV and eV/Å.
        At non-real q the real and imaginary entries are independent
        quadratures. Sum energies over a normalized full Fourier mesh
        (no additional factor of two for a self-conjugate wave vector).

        This is an expansion about one fixed structure. No constant term
        or reference prestress is included. Only 'pes' is the derivative
        of the global ground-state PES. 'internal' is a learned local
        second variation and 'polar' is the explicit dipolar contribution.
        Supply batch.phonon_pes_only=True to suppress the internal part.
        """
        self._current_snapshot()
        if self.epc is None or self.epc.modes is not None:
            raise ValueError("Take an EPC snapshot without supplied phonon eigenmodes")
        points = self._directions(q_point)
        if len(points) != 1:
            raise ValueError("Harmonic response expects one wave vector")
        q, xp = points[0], self.xp
        with self._scope():
            bare = (self._ifc.dynamical_matrix(q, self.masses) if self._ifc is not None
                    else _epc_dynamical_matrix(self._ad(), q, self.masses))
            bare = bare.to(self.h) if xp is torch else _mlx_from_double(bare, self.h.dtype)
            tangent = _harmonic_increment(self.epc, points, self.out.get("_epc_stiffness"), xp)
            fields = self._fields(q) if polar else None
            d = xp.zeros_like(bare) if tangent is None else tangent[0]
            long = xp.zeros_like(bare) if fields is None else _epc_nonanalytic(fields, self.masses, xp)
            matrices = {key:_complex_numpy(_phonon_project_asr(x, q, self.masses, xp)).copy()
                        for key, x in (("pes", bare), ("internal", d), ("polar", long),
                                       ("total", bare+d+long))}
        result = dict(q_point=q.copy(), dynamical=matrices)
        if displacement is not None:
            u = np.asarray(displacement)
            if u.shape not in ((self.n, 3), (3*self.n,)) or not np.isfinite(u).all():
                raise ValueError("Expected finite Cartesian displacement amplitudes [atom,3]")
            root = np.repeat(np.sqrt(self.masses), 3)
            u = u.reshape(-1)
            reaction = root*(matrices["total"]@(root*u))
            result.update(energy_ev=.5*float(np.vdot(u, reaction).real),
                          forces_ev_per_angstrom=-reaction.reshape(self.n, 3))
        return result

    def _displacement_action(self, q):
        op = self.epc.internal_strain
        stiffness = self.out.get("_epc_stiffness")
        if op is None or stiffness is None:
            return None
        xp = self.xp
        def apply(x):
            u = _barray(np.stack((x.real, x.imag), -1)[None], stiffness, xp)
            return _complex_numpy(op.action(q[None], stiffness, u, xp)[0])
        return apply

    def phonons(self, q_points=None, *, count, **options):
        """Iterate exact short-range HVPs plus the low-rank long-range update."""
        if self.epc is None:
            raise ValueError("Take the snapshot with epc=True")
        for q in self._directions(self.epc.q if q_points is None else q_points):
            with self._scope():
                fields = self._fields(q)
                if fields is not None and self.xp is not torch:
                    mx.eval(*fields)
                item = self._ad().partial_modes(q, self.masses, count, fields=fields,
                                                internal=self._displacement_action(q), **options)
            yield dict(item, q_point=q.copy())


    def _modes(self, j, fields, limit, short_matrix=None):
        epc, xp = self.epc, self.xp
        if epc.modes is not None:
            omega, vectors = epc.frequencies[j], epc.modes[j]
            if limit is not None:
                if not 1 <= limit <= len(omega):
                    raise ValueError("Invalid requested DFPT mode count")
                end = limit
                while end < len(omega) and omega[end]-omega[end-1] < 1.e-7:
                    end += 1
                omega, vectors = omega[:end], vectors[:end]
            return omega, vectors
        q = epc.q[j]
        if limit is not None and limit < 3*self.n:
            data = self._ad().partial_modes(q, self.masses, limit, fields=fields, include_translations=True,
                                            internal=self._displacement_action(q))
            return data["phonon_freq_mev"]*.001, data["phonon_modes"]
        h = short_matrix if short_matrix is not None else _epc_dynamical_matrix(self._ad(), q, self.masses)
        local = replace(epc, dynamical=[h], q=q[None])
        freq, modes = _epc_solve_modes(local, 0, fields, self.h, xp, stiffness=self.out.get("_epc_stiffness"))
        return _mlx_numpy_of(freq), _mlx_numpy_of(modes)

    def _select(self, e, c, ids):
        if ids is None:
            return e, c
        ids = _quantum_axis_indices(ids, self.size, "EPC band indices")
        mask = np.zeros(self.size, dtype=bool)
        mask[ids] = True
        if np.any((np.diff(_mlx_numpy_of(e), axis=1) < 1.e-4) & (mask[:-1] != mask[1:])):
            raise ValueError("EPC band window splits a degenerate electronic multiplet")
        ix = _bindex(ids, c, self.xp)
        return e[:, ix], c[:, :, ix, :]

    def _projected_vertex(self, points, q, incoming, outgoing, fields, modes):
        """Contract three-centre derivatives in the selected subspaces only.

        The two independent image phases survive including for self images.
        Contract Q-space charge sources with modes before returning to sites.
        Neither an N by N polar kernel nor a 3N by nband^2 vertex is needed.
        """
        xp, row, epc = self.xp, self.row, self.epc
        n, d, nk, nm = self.n, self.d, len(points), len(modes)
        e, c = incoming
        f, v = outgoing
        ni, nf = e.shape[1], f.shape[1]
        if _band_support(row) is not None:
            c,v = row.orbitals.lift(c,xp),row.orbitals.lift(v,xp)
        c = c.reshape(nk, n, d, ni, 2)
        v = v.reshape(nk, n, d, nf, 2)
        midpoint = .5*(f[:, :, None]+e[:, None, :])
        displacement = _barray(modes/np.sqrt(self.masses)[None, :, None, None], self.h, xp)
        # Site potential V_i(q) after contraction with e_nu/sqrt(M).
        pot = None
        if fields is not None:
            phase, charge, dielectric = fields
            delta = xp.swapaxes(displacement.reshape(nm, 3*n, 2), 0, 1)
            rho = _epc_mm(charge, delta, xp)*dielectric[:, None, None]
            value = _epc_mm(xp.swapaxes(phase, 0, 1), rho, xp)
            pot = _bstack((-value[..., 1], value[..., 0]), -1, xp)
        if _epc_mode(self.model.cfg.epc_ad_mode) == "head":
            gain = _epc_triplet_projection(self.out["_epc_field"], epc, q, displacement, xp)
            blocks = [self.out[k] for k in _EPC_FACTORS[:2]]
        else:
            # Each exact mode costs two real JVPs, independent of k count.
            deriv = [self._ad().compute_bloch_gS_jvp(points, q, mode, self.masses,
                                                      include_overlap=True, realspace=True) for mode in modes]
            blocks = [_bstack([x.detach().to(self.h) if xp is torch else _mlx_from_double(x, self.h.dtype)
                               for x in group], 1, xp) for group in zip(*deriv)]
            gain = None
        npath = blocks[0].shape[1]
        source, destination = np.divmod(row.pairs, n)
        bound = max(1, (1 << 19)//(nk*max(npath, nm)*max(ni, d)*max(nf, d)))
        short = long = None
        for start in range(0, len(source), bound):
            slab = slice(start, start+bound)
            src = _bindex(source[slab], self.h, xp)
            dst = _bindex(destination[slab], self.h, xp)
            ids = _bindex(epc.records[slab], self.h, xp)
            left, right = _bdagger(v[:, src], xp), c[:, dst]
            bloch = _band_phase(points, row.offset[slab], self.h, xp)
            m = len(source[slab])
            def project(op):
                return _epc_mm(_epc_mm(left[:, :, None], op[ids][None], xp), right[:, :, None], xp)
            a = project(blocks[0])
            if not row.orthogonal:
                a = a - midpoint[:, None, None, :, :, None]*project(blocks[1])
            a = a.reshape(nk, m, npath, nf*ni, 2)
            if gain is not None:
                a = _epc_mm(gain[None, slab], a, xp)
            part = _bsum(_bmul(bloch[:, :, None, None], a, xp), 1, xp)
            if gain is not None and "_epc_stretch" in self.out and start+m > n:
                # Project each bond into the requested electronic window
                # before expanding the mode axis. The local term has k phase 1.
                sl = slice(max(n, start), start+m)
                ds, ii, links = _epc_strain_wave(self.out, epc, q, displacement, sl, xp)
                values = self.out["_epc_stretch"][links]
                vleft = left[:, sl.start-start:]
                right_h = right[:, sl.start-start:]
                hop = _epc_mm(_epc_mm(vleft, _bpair(values[None, :, 0], xp), xp), right_h, xp)
                local = _epc_mm(_epc_mm(vleft, _bpair(values[None, :, 1], xp), xp), c[:, ii], xp)
                dh = _bmul(hop, bloch[:, sl.start-start:, None, None], xp)+local
                part = part+_epc_mm(xp.swapaxes(ds, 0, 1)[None], dh.reshape(nk, len(links), nf*ni, 2), xp)
            short = part if short is None else short+part
            if pot is not None:
                # The anticommutator contributes the metric at k and k+q,
                # with the same phase gauge as the hopping Hamiltonian.
                psi = _band_phase(q[None], row.offset[slab], self.h, xp)[0]
                delta = .5*(pot[src]+_bmul(psi[:, None], pot[dst], xp))
                s = _epc_mm(_epc_mm(left, self.s[ids][None], xp), right, xp)
                weight = _bmul(bloch[:, :, None], delta[None], xp)
                part = _bsum(_bmul(weight[:, :, :, None], s.reshape(nk,m,1,nf*ni,2), xp), 1, xp)
                long = part if long is None else long+part
            if xp is not torch:
                mx.eval(short)
                if long is not None:
                    mx.eval(long)
        short = short.reshape(nk, nm, nf, ni, 2)
        if getattr(epc, "translation_basis", None) is not None:
            short = short + _epc_lab_amplitude(self.out, epc, points, q, incoming, outgoing, displacement, xp)
        return short, short if long is None else short+long.reshape(short.shape)

    def _coupling_tile(self, k, j, states, fields, tile, modes, freq, mode_ids, amplitudes, reduce=None,
                       projected=None):
        xp = self.xp
        (e, _), (f, _) = states
        omega = _barray(freq, self.h, xp)
        short, total = (self._projected_vertex(k, self.epc.q[j], *states, fields, modes)
                        if projected is None else projected)
        zpf2 = _epc_zero_point(omega, xp)
        # Average the intensity over complete electronic and mode multiplets.
        # Use the unquantized norm for the latter, matching the full forward.
        val = _bsum(total*total, -1, xp)
        mixed = _epc_averager(f, xp)[:,None] @ val @ _epc_averager(e, xp)[:,None]
        g2 = xp.einsum("uv,kvij->kiju", _epc_averager(omega, xp, 1.e-7), mixed)*zpf2
        if reduce is not None:
            return dict(k_start=tile, q_index=j, phonon_freq_mev=1000.*freq,
                        reduced=reduce(e, f, omega, g2, xp))
        item = dict(k_start=tile, q_index=j, mode_indices=mode_ids.copy(),
                    k_points=k.copy(), q_point=self.epc.q[j].copy(), incoming_ev=_mlx_numpy_of(e).copy(),
                    outgoing_ev=_mlx_numpy_of(f).copy(), phonon_freq_mev=1000.*freq.copy(),
                    g_mnnu_sq=_mlx_numpy_of(g2).copy())
        if amplitudes:
            # Complex amplitudes transform with the chosen eigenvectors.
            # Only the trace intensity above is gauge independent.
            zpf = xp.sqrt(zpf2)
            raw = total*zpf[None, :, None, None, None]
            item["g_mnnu_ev"] = _complex_numpy(raw).transpose(0,2,3,1).copy()
            item["g_short_mnnu_ev"] = _complex_numpy(short*zpf[None, :, None, None, None]).transpose(0,2,3,1).copy()
        return item

    def couplings(self, *, initial_bands=None, final_bands=None, energy_window=None, max_states=16,
                  solver="sparse", mode_count=None, mode_indices=None, mode_chunk=8, q_chunk=2,
                  amplitudes=False, _reduce=None, _response_frame=False):
        """Yield one q and bounded k/mode tiles, g² [k, final, initial, mode] in eV².

        Dense indexed windows share k+q solves. Ragged energy windows instead
        solve one pair at a time without retaining full eigensystems.
        """
        if self.epc is None:
            raise ValueError("Take the snapshot with epc=True")
        if energy_window is not None and (initial_bands is not None or final_bands is not None):
            raise ValueError("Choose electronic indices or one energy window")
        if mode_count is not None and (not 1 <= mode_count <= 3*self.n or int(mode_count) != mode_count):
            raise ValueError("Invalid mode count")
        if any(int(w) != w or w < 1 for w in (q_chunk, mode_chunk)):
            raise ValueError("Positive integer q and mode chunk sizes required")
        mode_count = int(mode_count) if mode_count is not None else None
        xp, r, q = self.xp, self.row, self.epc.q
        kc = 1 if energy_window is not None else self.k_chunk
        self._current_snapshot()
        # A long q sweep with a compact incoming window need only apply
        # the three-centre readout once. Never cache a full spectrum of
        # final states. Sparse/ragged and AD requests keep the link stream.
        active = (energy_window is None and kc >= len(r.k) and len(q) >= 12 and
                  r.orthogonal and _epc_mode(self.model.cfg.epc_ad_mode) == "head")
        if active and self.epc.translation_basis is not None:
            active = r.real_hopping and _epc_image_layout(r,self.n) is not None
        action = previous = None
        tables = None
        if self.epc.modes is None and mode_count in (None, 3*self.n) and self._ifc is not None:
            tables = self._ifc.iter_dynamical(q, self.masses, chunk_size=q_chunk)
        for first in range(0, len(q), int(q_chunk)):
            part = q[first:first+int(q_chunk)]
            frames, polar, group = [], None, None
            if tables is not None:
                with MLXEngine._Scope(mx.cpu) if xp is not torch else torch.no_grad():
                    group = next(tables)
            # A reciprocal grid can be large for a very elongated cell.
            # Keep ragged stencils and partial spectra on the streaming path.
            grid_size = len(self.grid[0]) if self.grid is not None else 0
            tiled = (active and len(part) > 1 and mode_count is None and
                     (group is not None or self.epc.modes is not None) and
                     (grid_size or self.epc.short_only or not self.epc.dimension) and
                     len(part)*max(grid_size, 3*self.n)*self.n <= (1 << 19))
            with self._scope():
                if tiled:
                    frames, polar = _epc_window_frames(self, first, part, group, mode_indices)
                else:
                    for j, point in enumerate(part, first):
                        dyn_fields, fields = self._fields(point, split_vertex=True)
                        matrix = None if group is None else group[j-first]
                        freq, modes = self._modes(j, dyn_fields, mode_count, matrix)
                        selected = np.arange(len(freq)) if mode_indices is None else _quantum_axis_indices(
                            mode_indices, len(freq), "mode_indices")
                        dense = np.zeros(len(freq), bool)
                        dense[selected] = True
                        if np.any((np.diff(freq) < 1.e-7) & (dense[1:] != dense[:-1])):
                            raise ValueError("Mode selection splits a degenerate multiplet")
                        frames.append((fields, freq, modes, selected))
            for start in range(0, len(r.k), kc):
                k = r.k[start:start+kc]
                if energy_window is None:
                    points, lookup = _epc_shift_indices(k, part)
                    with self._scope():
                        e, c = self._dense(np.concatenate((k, points)))
                        incoming = self._select(e[:len(k)], c[:len(k)], initial_bands)
                else:
                    def window(point):
                        lo, hi = map(float, energy_window)
                        if not lo < hi or int(max_states) != max_states or max_states < 1:
                            raise ValueError("Require an increasing window and positive max_states")
                        # Retain a guard on *both* sides when testing the gauge.
                        data = next(self.bands(point, energy_window=(lo-1.e-4, hi+1.e-4),
                                               max_states=int(max_states)+4, solver=solver))
                        e = data["eigenvalues_k"][0]
                        keep = _complete_band_interval(e, lo, hi, max_states)
                        if not keep.any():
                            return None
                        return (_barray(e[keep][None], self.h, xp),
                                _barray(data["eigenvectors_k"][:, :, keep, :], self.h, xp))
                    with self._scope():
                        incoming = window(k)
                    if incoming is None:
                        continue
                projected = shifted = None
                if active:
                    nm = len(frames[0][-1])
                    ni = incoming[0].shape[-1]
                    nf = self.size if final_bands is None else np.size(final_bands)
                    # A dense orbital velocity tile can dominate the action
                    # for a laboratory-frame vertex. Bound both temporaries.
                    size = max(ni,nf)*self.size*max(ni,nf,nm)
                    if self.epc.translation_basis is not None:
                        size = max(size, self.size**2*3*len(_EPC_FRAME_RADII))
                    if (_band_support(self.row) is None and 0 < nm <= mode_chunk and all(len(t[-1]) == nm for t in frames)
                            and (len(part)+1)*len(k)*size <= 1 << 20):
                        with self._scope():
                            if action is None:
                                action = _epc_incident_action(self.out, self.epc, k, incoming[1], xp)
                                previous = incoming
                                active = action is not None
                            if active:
                                ids = _bindex(lookup.reshape(-1), self.h, xp)
                                f, v = self._select(e[ids], c[ids], final_bands)
                                shifted = [(f[i:i+len(k)], v[i:i+len(k)]) for i in range(0, len(lookup.ravel()), len(k))]
                                projected = _epc_incident_tile(self.out, self.epc, part, k, incoming, shifted,
                                                               action, frames, xp, source=previous[1],
                                                               polar=polar)
                if projected is not None:
                    with self._scope():
                        ready = _epc_window_output(k, part, start, first, incoming, (f, v), frames, projected, xp,
                                                   amplitudes=amplitudes, response_frame=_response_frame,
                                                   reduce=_reduce)
                    yield from ready
                    continue
                for local, (fields, freq, modes, selected) in enumerate(frames):
                    j = first+local
                    with self._scope():
                        if energy_window is not None:
                            outgoing = window(k+part[local])
                            if outgoing is None:
                                continue
                        else:
                            ix = _bindex(lookup[local], self.h, xp)
                            outgoing = self._select(e[ix], c[ix], final_bands)
                    offset = 0
                    while offset < len(selected):
                        end = min(offset+int(mode_chunk), len(selected))
                        while end < len(selected) and freq[selected[end]]-freq[selected[end-1]] < 1.e-7:
                            end += 1
                        ids = selected[offset:end]
                        with self._scope():
                            item = self._coupling_tile(k, j, (incoming, outgoing), fields, start, modes[ids],
                                                       freq[ids], ids, amplitudes, _reduce)
                            if _response_frame:
                                # Match the exact electronic gauges used to
                                # contract this complex DFPT observation.
                                item["_response_frame"] = (_complex_numpy(incoming[1]),
                                                           _complex_numpy(outgoing[1]), modes[ids])
                        yield item
                        offset = end


    def _velocity_tile(self, points, levels, states):
        """Use a shared image sum for all Cartesian derivatives on a small k tile.

        Fallback cost is linear in the number of bonds for a narrow subspace.
        The dense route is bounded in *elements*, including the image buffer
        if a motif is too sparse for the grouped Bloch product.
        """
        xp, row = self.xp, self.row
        nk, nb = levels.shape
        if (nk < 2 or nb == 0 or
                nk*max(self.size**2, len(row.pairs)*self.d**2) > (1 << 19)):
            result = [self._velocity_block(k, e, c) for k, e, c in zip(points, levels, states)]
            return tuple(map(np.stack, zip(*result)))
        phase = _band_phase(points, row.offset, self.h, xp)
        ir = _bstack((-phase[..., 1], phase[..., 0]), -1, xp)
        r = _barray((row.offset@self.cell).T, self.h, xp)
        derivative = (ir[:, None]*r[None, :, :, None]).reshape(3*nk, -1, 2)
        c = _barray(states, self.h, xp)[:, None]
        def apply(block):
            a = _bloch_blocks(block, row, points, xp, phase=derivative)
            return _epc_mm(a.reshape(nk, 3, self.size, self.size, 2), c, xp)
        dh = apply(self.h)
        ds = None if row.orthogonal else apply(self.s)
        gaps = np.diff(levels, axis=1)
        if not np.any(gaps < 1.e-4):
            if ds is not None:
                dh = dh-ds*_barray(levels, self.h, xp)[:, None, None, :, None]
            v = _mlx_numpy_of(_bsum(c*dh, (2, 4), xp)).transpose(0, 2, 1)
            v = v.astype(np.float64)*(1.e-10/_HBAR_EV_S)
            return v, v[..., :, None]*v[..., None, :]
        # Löwdin covariant velocity in a degenerate subspace. Take traces
        # of vv†, including off-diagonal matrix elements within a multiplet.
        ct = _bdagger(c, xp)
        val = _epc_mm(ct, dh, xp)
        if ds is not None:
            e = _barray(levels, self.h, xp)
            mean = .5*(e[:, :, None]+e[:, None, :])
            val = val-_epc_mm(ct, ds, xp)*mean[:, None, :, :, None]
        z = _complex_numpy(val).astype(np.complex128)*(1.e-10/_HBAR_EV_S)
        labels = np.cumsum(np.column_stack((np.ones(nk, bool), gaps >= 1.e-4)), axis=1)
        same = labels[:, :, None] == labels[:, None, :]
        norm = same/same.sum(axis=-1, keepdims=True)
        v = norm @ z.real.diagonal(axis1=2, axis2=3).transpose(0, 2, 1)
        z = z*same[:, None]
        dyad = np.einsum("kaij,kbij->kiab", z, z.conj()).real
        return v, (norm @ dyad.reshape(nk, nb, 9)).reshape(nk, nb, 3, 3)

    def _velocity_block(self, point, levels, states):
        """dE/dk_cart from the image phases, including the overlap derivative.

        At degeneracy a velocity per individual state is gauge dependent.
        Return the centroid and trace of products of the projected velocity
        matrices, divided by multiplicity. A centroid squared would lose
        the counter-propagating channels at a crossing.
        """
        xp, row, n, d = self.xp, self.row, self.n, self.d
        size = len(levels)
        if not size:
            return np.empty((0, 3)), np.empty((0, 3, 3))
        left, right, lengths = _multiplet_pairs(levels)
        ci = _barray(states,self.h,xp)
        if _band_support(row) is not None:
            ci = row.orbitals.lift(ci,xp)
        ci = ci.reshape(n,d,size,2)
        src, dst = np.divmod(row.pairs, n)
        phase = _band_phase(point[None], row.offset, self.h, xp)[0]
        delta = row.offset@self.cell
        ir = _bstack((-phase[:, 1], phase[:, 0]), -1, xp)[:, None, :]*_barray(delta, self.h, xp)[:, :, None]
        step = max(1, (1 << 18)//(3*d*size))
        def derivative(block):
            total = None
            for start in range(0, len(src), step):
                sl = slice(start, start+step)
                x = ci[_bindex(dst[sl], self.h, xp)]
                product = _epc_mm(block[sl], x, xp)
                mat = _bmul(ir[sl, None, None, :, :], product[:, :, :, None, :], xp)
                z = _bscatter(mat, _bindex(src[sl], self.h, xp), n, xp)
                total = z if total is None else total+z
                if xp is not torch:
                    mx.eval(total)
            return total.reshape(n*d, size, 3, 2)
        dh = derivative(self.h)
        ds = None if row.orthogonal else derivative(self.s)
        c = ci.reshape(n*d, size, 2)
        parts = []
        step = max(1, (1 << 18)//(3*n*d))
        for start in range(0, len(left), step):
            i, j = left[start:start+step], right[start:start+step]
            ik, jk = _bindex(i, self.h, xp), _bindex(j, self.h, xp)
            a = dh[:, jk]
            if ds is not None:
                e = _barray(.5*(levels[i]+levels[j]), self.h, xp)
                a = a-ds[:, jk]*e[None, :, None, None]
            b = c[:, ik, None, :]
            block = _bmul(_bstack((b[..., 0], -b[..., 1]), -1, xp), a, xp)
            parts.append(_complex_numpy(_bsum(block, 0, xp)).astype(np.complex128))
        vel = np.vstack(parts)*(1.e-10/_HBAR_EV_S)
        v = _average_band_groups(vel[left == right].real, lengths)
        dyad = np.real(vel[:, :, None]*vel.conj()[:, None, :])
        vv = np.add.reduceat(dyad, np.r_[0, np.flatnonzero(np.diff(left))+1], axis=0)
        return v, _average_band_groups(vv, lengths)

    def velocities(self, k_points=None, *, band_indices=None, energy_window=None, max_states=16, solver="sparse"):
        """Stream group velocities and gauge-invariant dyadics for a localized basis."""
        if not self.pbc.any():
            raise ValueError("An isolated cluster has no periodic group velocity")
        interval = None
        if energy_window is not None:
            if band_indices is not None:
                raise ValueError("Choose an energy window or band indices")
            lo, hi = map(float, energy_window)
            if not lo < hi or int(max_states) != max_states or max_states < 1:
                raise ValueError("Require an increasing window and positive max_states")
            interval = (lo-1.e-4, hi+1.e-4)
        for item in self.bands(k_points, band_indices=band_indices, energy_window=interval,
                               max_states=max_states+4, solver=solver):
            e, c = item["eigenvalues_k"], item.pop("eigenvectors_k")
            if interval is not None:
                keep = _complete_band_interval(e[0], lo, hi, max_states)
                e, c = e[:, keep], c[:, :, keep, :]
                item["eigenvalues_k"], item["residual"] = e, item["residual"][:, keep]
            with self._scope():
                item["velocity_m_s"], item["velocity_dyadic_m2_s2"] = self._velocity_tile(item["k_points"], e, c)
            yield item

    def linewidths(self, *, temperature_k, fermi_ev, broadening_ev=None, initial_bands=None, final_bands=None,
                   mode_chunk=8, q_chunk=2, full_bz_weights=False):
        """SERTA half-widths [temperature,k,initial] in meV, no retained g² tensor."""
        if self.epc is None or not self.pbc.any():
            raise ValueError("SERTA requires a periodic EPC snapshot")
        temp = np.atleast_1d(np.asarray(temperature_k, float))
        mu = np.broadcast_to(np.asarray(fermi_ev, float), temp.shape)
        if (temp.ndim != 1 or not len(temp) or not np.all(np.isfinite(temp+mu)) or (temp < 0.).any()):
            raise ValueError("Finite nonnegative temperatures and finite chemical potentials required")
        row = self.epc
        sigma = row.broadening_ev if broadening_ev is None else float(broadening_ev)
        weights = _transport_mesh(row.q, self.pbc, row.q_weights, "q_weights", full_bz_weights)
        if final_bands is None and row.scattering_bands is not None:
            final_bands = row.scattering_bands
        ni = len(initial_bands) if initial_bands is not None else self.size
        acc = np.zeros((len(temp), len(self.row.k), ni))
        def reduce_width(e, f, omega, g2, xp):
            # Contract on the native device. Only [T, K, initial] crosses to host.
            values = _epc_scattering(e, f, omega, g2, mu, xp, kbt=temp*_KB_EV_K,
                                     sigma=sigma, linewidth_only=True, cutoff_ev=row.phfreq_cutoff_mev*.001)
            return _mlx_numpy_of(xp.swapaxes(values, 0, 1))
        for b in self.couplings(initial_bands=initial_bands, final_bands=final_bands, q_chunk=q_chunk,
                                mode_chunk=mode_chunk, _reduce=reduce_width):
            j, k = b["q_index"], b["k_start"]
            if weights[j] == 0.:
                continue
            if np.min(b["phonon_freq_mev"]) < -1.e-5:
                raise ValueError("SERTA transport is undefined for unstable phonons at q index "+str(j))
            widths = b["reduced"]
            acc[:, k:k+widths.shape[1]] += widths*weights[j]
        if np.any(acc < 0.) or not np.isfinite(acc).all():
            raise FloatingPointError("Invalid SERTA half-widths")
        return acc*1000.

    def transport(self, *, temperature_k, fermi_ev=None, carrier_density_cm=None, carrier="all",
                  relaxation_time_fs=None, linewidth_mev=None, broadening_ev=None, band_indices=None,
                  final_bands=None, spin_weight=None, mode_chunk=8, q_chunk=2, full_bz_weights=False,
                  star_rotations=None, k_fraction=1.):
        """Zero-field relaxation-time transport on a full-zone k (and SERTA q) mesh.

        Pass a positive RTA lifetime, an independent |Im Sigma| in meV, or
        neither for a streaming EPC calculation. Lifetimes and half-widths
        broadcast to [T,k,initial]. The chemical potential uses the absolute
        H reference. Density is in cm^-D. 'electrons' or 'holes' use n_occupied
        to partition states. A truncated window gives partial transport only.
        With full_bz_weights=True supply full-zone integration weights. To
        use an irreducible k mesh, also pass the Cartesian point-group
        star_rotations and orbit-integrated weights (one per representative).
        q integration still requires the full zone at each fixed k. For a
        truncated k mesh, k_fraction is its known fraction of zone measure.
        Truncated results are partial and require an external Fermi level.
        Explicit-mu quadrature keeps one velocity tile and thin QR factors
        in addition to the returned scalar rates. Fixed density also needs
        an energy mesh to solve for mu, without retaining a full g tensor.
        No scattering-in, boundary/impurity rates or Hall response are assumed.
        """
        dim = int(self.pbc.sum())
        if not dim or carrier not in ("electrons", "holes", "all"):
            raise ValueError("Choose a periodic system and carrier all, electrons or holes")
        if linewidth_mev is not None and relaxation_time_fs is not None:
            raise ValueError("Specify only one source of relaxation times")
        temp = np.atleast_1d(np.asarray(temperature_k, float))
        if temp.ndim != 1 or not len(temp) or not np.isfinite(temp).all() or (temp <= 0.).any():
            raise ValueError("Transport temperatures must be finite and positive")
        occupied = self.row.occupied
        if carrier != "all" and not occupied:
            raise ValueError("Supply n_occupied to separate holes and electrons")
        allowed = (np.arange(self.size) if carrier == "all" else np.arange(occupied) if carrier == "holes"
                   else np.arange(occupied, self.size))
        ids = allowed if band_indices is None else _quantum_axis_indices(band_indices, self.size, "band_indices")
        if not np.all(np.isin(ids, allowed)):
            raise ValueError("Carrier selection conflicts with band indices")
        if self.epc is not None:
            kw = self.epc.k_weights
        else:
            kw = _epc_arrays(self.batch, "k_weights", 0, 1)
        fraction = float(k_fraction)
        if not 0. < fraction <= 1. or (fraction < 1. and fermi_ev is None):
            raise ValueError("Require 0 < k_fraction <= 1 and fermi_ev for a partial k integration")
        if (star_rotations is not None or fraction < 1.) and not full_bz_weights:
            raise ValueError("Reduced k sampling needs explicit orbit-integrated k_weights")
        weights = _transport_mesh(self.row.k, self.pbc, kw, "k_weights", full_bz_weights)
        spinor = self.model.socket_modules["band_hamiltonian"].soc
        spin = float(spin_weight) if spin_weight is not None else (1. if spinor else 2.)
        if not (math.isfinite(spin) and spin > 0.) or (spinor and spin != 1.):
            raise ValueError("Positive spin multiplicity needed. Spinors already contain both spins")
        vectors = self.cell[self.pbc]
        measure = float(np.sqrt(np.linalg.det(vectors@vectors.T)))
        if not math.isfinite(measure) or measure <= 0.:
            raise ValueError("Invalid periodic measure")
        if (fermi_ev is None) == (carrier_density_cm is None):
            raise ValueError("Specify either fermi_ev or carrier_density_cm, not both")
        n_k = len(self.row.k)
        shape = (len(temp), n_k, len(ids))
        density_factor = (spin*fraction)/(measure*1.e-8**dim)
        source = self.velocities(band_indices=ids)
        if fermi_ev is not None:
            mu = np.broadcast_to(np.asarray(fermi_ev, float), temp.shape)
            if not np.isfinite(mu).all():
                raise ValueError("Non-finite Fermi energy")
        else:
            # Inverting a carrier count needs energies for the entire mesh.
            # Retain small tiles once. On a large mesh avoid storing all
            # velocity dyadics, using a first pass with no eigenvectors.
            if n_k*len(ids) <= (1 << 16):
                source = list(source)
                values = source
            else:
                values = self._band_tiles(self.row.k, ids, vectors=False)
            spectrum = np.empty(shape[1:])
            for tile in values:
                start = tile["start"]
                e, _ = _transport_multiplets(tile["eigenvalues_k"])
                spectrum[start:start+len(e)] = e
            mu = _transport_statistics(spectrum, weights, density_factor, temp, None,
                                       carrier_density_cm, carrier)[0]
            del spectrum, values
        if relaxation_time_fs is None and linewidth_mev is None:
            linewidth_mev = self.linewidths(temperature_k=temp, fermi_ev=mu, broadening_ev=broadening_ev,
                                             initial_bands=ids, final_bands=final_bands, mode_chunk=mode_chunk,
                                             q_chunk=q_chunk, full_bz_weights=full_bz_weights)
            method = "SERTA"
        else:
            method = "RTA" if relaxation_time_fs is not None else "external_self_energy"
        if linewidth_mev is not None:
            gamma = np.broadcast_to(np.asarray(linewidth_mev, float), shape).copy()
            if not np.isfinite(gamma).all() or (gamma < 0.).any():
                raise ValueError("Require finite nonnegative linewidths")
            tau = np.empty(shape)
        else:
            tau = np.broadcast_to(np.asarray(relaxation_time_fs, float), shape)*1.e-15
            if not np.isfinite(tau).all() or (tau <= 0.).any():
                raise ValueError("The supplied lifetimes must be finite and positive")
        density = np.zeros_like(temp)
        def currents():
            factor = (spin*fraction)/(measure*1.e-10**dim)
            for tile in source:
                e, groups = _transport_multiplets(tile["eigenvalues_k"])
                a = tile["start"]
                ix = slice(a, a+len(e))
                if linewidth_mev is not None:
                    # Trace over a degenerate space before taking reciprocals.
                    for i, group in groups.items():
                        gamma[:, a+i] = _average_band_groups(gamma[:, a+i].T, group).T
                    if np.any(gamma[:, ix] <= 0.):
                        raise ValueError("Vanishing linewidth. Refine the mesh or supply physical RTA rates")
                    tau[:, ix] = _HBAR_EV_S/(.002*gamma[:, ix])
                _, df, rho = _transport_statistics(e, weights[ix], density_factor, temp, mu, None, carrier)
                density[:] += rho
                beta = factor*weights[None, ix, None]*df*tau[:, ix]
                yield e, tile["velocity_m_s"], tile["velocity_dyadic_m2_s2"], groups, beta
        sigma, thermopower, kappa = _transport_integrate(currents(), vectors, temp, mu, star_rotations)
        out = dict(method=method, temperature_k=temp, fermi_ev=mu, dimension=dim, band_indices=ids,
                   final_bands=final_bands, conductivity=sigma, seebeck_v_k=thermopower,
                   electronic_thermal_conductivity=kappa, relaxation_time_fs=tau*1.e15,
                   conductivity_units=("S m", "S", "S/m")[dim-1],
                   thermal_conductivity_units=("W m/K", "W/K", "W/m/K")[dim-1],
                   k_fraction=fraction, full_carrier_window=fraction == 1. and np.array_equal(ids, allowed))
        if linewidth_mev is not None:
            out["linewidth_mev"] = gamma
        if carrier != "all":
            if not np.isfinite(density).all() or (density <= 0.).any():
                raise ValueError("Carrier density is zero within numerical precision")
            out["carrier_density_cm"] = density
            out["mobility_cm2_v_s"] = sigma*1.e4/(_ELECTRON_CHARGE_C*density[:, None, None]*100.**dim)
        return out
