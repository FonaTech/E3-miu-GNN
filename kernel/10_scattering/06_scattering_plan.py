

def _epc_plan(model, batch, geometry, plan, reverse, training, backend):
    cfg = model.cfg
    mode = _epc_mode(getattr(cfg, "epc_ad_mode", None))
    use_exact = not training and mode in ("hybrid", "exact")
    requested = _epc_requested_outputs(batch)
    vibrational = requested == ("phonon_freq_mev",)
    use_exact = use_exact and not vibrational
    anchor = bool(training and not vibrational and getattr(batch, "epc_anchor", True))
    if anchor or use_exact:
        _require_curvature_cutoff(cfg, "Exact-AD")
    if training and mode == "exact":
        raise ValueError("epc_ad_mode=exact is inference only. Use hybrid for head training and exact inference.")
    rows, precision_cache, pending = [], {}, []
    atoms = batch.positions.shape[0]
    rng = np.random.default_rng(int(getattr(batch, "epc_probe_seed", 0)) % (2**32))
    if anchor and not hasattr(batch, "epc_probe_seed"):
        rng = np.random.default_rng(int(torch.randint(2**31-1, ()).item()))
    band = model.socket_modules["band_hamiltonian"]
    d = (1+int(band.soc))*sum(2*l+1 for l in band.shells)
    records = _quantum_records(batch)
    if getattr(batch, "_quantum_label_filter", False) and (not records or not any(r.epc for r in records)):
        return rows
    # Read constants once per batch. In particular measure() builds the
    # entire vector, and item conversion on an accelerator synchronizes it.
    axes_all = _mlx_numpy_of(geometry.periodic_axes).astype(bool, copy=False)
    cell_all = geometry.cell.detach().cpu().double().numpy()
    metric_all = _mlx_numpy_of(geometry.measure())
    host_reverse = None if vibrational else _mlx_numpy_of(reverse)
    rotate = not vibrational and (band.soc or band.shells != (0,))
    reference = not bool(getattr(batch, "phonon_pes_only", False))
    xyz_all = _mlx_numpy_of(batch.positions).astype(np.float64, copy=False) if rotate or reference else None
    for g, r in enumerate(plan):
        if getattr(batch, "_quantum_label_filter", False) and (not records or not records[g].epc):
            continue
        n = r.nodes.stop-r.nodes.start
        axes, cell = axes_all[g], cell_all[g]
        dimension = int(axes.sum())
        q = _epc_arrays(batch, "q_points", g, 2)
        if q is None:
            q = _default_phonon_grid(axes, getattr(cfg, "q_grid", None))
        q = np.asarray(q, dtype=float).reshape(-1, 3)
        if not len(q) or np.any(np.abs(q[:, ~axes]) > 1.e-8):
            raise ValueError("Invalid q grid or nonperiodic q component")
        masses = _phonon_site_masses(model, batch, g, r.nodes, precision_cache)
        ewald = float(getattr(cfg, "epc_ewald", None) or .12)
        radius = float(getattr(cfg, "epc_wire_radius", None) or 1.)
        if not (math.isfinite(ewald) and ewald > 0. and math.isfinite(radius) and radius > 0.):
            raise ValueError("epc_ewald and epc_wire_radius must be finite and positive")
        ewald, metric = _epc_range_parameters(cell, axes, ewald, _epc_arrays(batch, "epc_range_tensor", g, 2))
        origin = _epc_arrays(batch, "epc_phase_origin", g, 0)
        if origin is not None:
            origin = int(_quantum_axis_indices(np.asarray(origin).reshape(1), n, "epc_phase_origin")[0])
        grid = _epc_wave_grid(cell, axes, ewald)
        # A force-constant label never needs electronic triplets or k+q eigenvectors.
        empty = np.empty(0, dtype=np.int64)
        triples = ((empty, empty.reshape(0, 5), empty, empty, empty) if vibrational else
                   _epc_triples(r, host_reverse, atoms))
        waves = (None if r.snapshot is not None else
                 [_epc_waves(cell, axes, point, ewald, grid=grid) for point in q])
        material = _EPCRow(r, *triples, q, waves,
                           dimension, float(metric_all[g]), masses, radius, ewald,
                           getattr(cfg, "frohlich_metal_gate", None) is not False)
        material.graph = g
        frame = _epc_arrays(batch, "epc_lab_frame", g, 0)
        if frame is not None and (frame.size != 1 or float(frame.item()) not in (0., 1.)):
            raise ValueError("epc_lab_frame must be 0 (comoving) or 1 (fixed electronic coordinates)")
        lab = bool(frame.item()) if frame is not None else bool(getattr(cfg, "epc_lab_frame", None))
        if lab and not vibrational:
            material.translation_basis = _epc_translation_basis(band.shells, band.soc)
        material.image_layout = None if vibrational or band.soc or not band.orthogonal else _epc_image_layout(r, n)
        material.range_tensor, material.phase_origin = metric, origin
        material.requested = requested
        material.observe_work = bool(getattr(batch, "_pes_dynamical", False) and (
            (records and records[g].dynamical_target is not None)
            or g in (getattr(batch, "_independent_dynamical", None) or {})))
        material.frequency_target = bool(requested and records and "phonon_freq_mev" in records[g].targets
                                         and "phonon_modes" not in records[g].inputs)
        material.return_short_dynamical = bool(
            (getattr(batch, "_pes_dynamical", False) and records and records[g].dynamical_target is not None)
            or (getattr(batch, "_pes_envelope", False) and material.frequency_target and
                _phonon_dense_probe(3*n, len(material.q), 0)))
        if records and "epc_g_mev" in records[g].targets:
            selection = records[g].inputs
            windows = tuple(_quantum_axis_indices(selection[key], _physical_bands(r,d*n), key) if key in selection else None
                            for key in ("epc_initial_bands", "epc_final_bands"))
            if records[g].phase_target is not None:
                material.phase_window = (*windows, records[g].epc_range == "short")
                material.force_coherence = bool(material.frequency_target and records[g].force_purity is not None)
            if material.frequency_target and records[g].epc_range != "short":
                # The short derivative is already available as deformation_potential.
                # Only descriptors of a measured band window reach the forward.
                material.vertex_window = windows
        material.short_only = g in getattr(batch, "_epc_short_rows", ())
        material.field_scale = float(cfg.field_scale)
        material.sheet_normal = _epc_sheet_axis(cell, axes, cfg)
        material.k_weights = _mesh_weights(_epc_arrays(batch, "k_weights", g, 1), len(r.k), "k_weights")
        material.q_weights = _mesh_weights(_epc_arrays(batch, "q_weights", g, 1), len(q), "q_weights")
        temp = _epc_arrays(batch, "temperature_k", g, 0)
        eta = _epc_arrays(batch, "broadening_ev", g, 0)
        material.temperature_k = 300. if temp is None else float(temp.item())
        material.broadening_ev = .025 if eta is None else float(eta.item())
        if material.temperature_k < 0. or material.broadening_ev <= 0.:
            raise ValueError("Require temperature_k >= 0 K, broadening_ev > 0 eV")
        tg = _epc_arrays(batch, "temperature_grid_k", g, 1)
        chempot = _epc_arrays(batch, "chemical_potentials_ev", g, 1)
        if tg is not None:
            if temp is not None or tg.ndim != 1 or not len(tg) or np.any(tg < 0.):
                raise ValueError("Provide one temperature_k or a nonempty temperature_grid_k in K")
            material.temperature_grid_k = np.asarray(tg, float)
        if chempot is not None:
            if tg is None or chempot.shape != tg.shape:
                raise ValueError("chemical_potentials_ev must match temperature_grid_k in the electronic frame")
            material.chemical_potentials_ev = np.asarray(chempot, float)
        fb = _epc_arrays(batch, "scattering_bands", g, 1)
        if fb is not None:
            material.scattering_bands = _quantum_axis_indices(fb, _physical_bands(r,d*n), "scattering_bands")
        cutoff = _epc_arrays(batch, "phfreq_cutoff_mev", g, 0)
        if cutoff is not None:
            material.phfreq_cutoff_mev = float(cutoff.item())
            if material.phfreq_cutoff_mev < 0.:
                raise ValueError("phfreq_cutoff_mev must be nonnegative")
        # A linewidth target is a BZ integral. Never infer equal quadrature
        # weights from a line plot. Keep legacy Gamma-only observations.
        if (records and "electron_linewidth_mev" in records[g].targets and dimension
                and (len(q) > 1 or np.any(np.abs(q-np.rint(q)) > 1.e-8))):
            material.q_weights = _transport_mesh(q, axes, material.q_weights, "q_weights",
                                                 material.q_weights is not None)
        # External conditioning is never inferred from supervised labels.
        # 3D epsilon_infty, 2D alpha/area, 1D alpha/length, 0D unused.
        screen = _epc_arrays(batch, "epc_screening_input", g, 2)
        if screen is not None:
            if (screen.shape != (3, 3) or not np.allclose(screen, screen.T, atol=1.e-7) or
                    np.linalg.eigvalsh(screen).min() < (1.e-8 if dimension == 3 else -1.e-10)):
                raise ValueError("Invalid dimensionally reduced electronic screening tensor")
            material.screening = .5*(screen+screen.T)
        probability = _epc_arrays(batch, "epc_metal_input", g, 0)
        if probability is not None:
            material.metal = float(probability.item())
            if not 0. <= material.metal <= 1.:
                raise ValueError("epc_metal_input must be a probability")
        born = _epc_arrays(batch, "epc_born_input", g, 3)
        if born is not None:
            if born.shape != (n, 3, 3):
                raise ValueError("epc_born_input must be [atom, polarization, displacement] in e")
            material.born_input = born
        elif dimension and not material.short_only:
            if not math.isfinite(material.field_scale) or material.field_scale <= 0.:
                raise ValueError("Polar EPC requires a positive field_scale or epc_born_input in e")
        q_tf = _epc_arrays(batch, "q_tf_inv_angstrom", g, 0)
        if q_tf is not None:
            material.q_tf = float(q_tf.item())
            if material.q_tf < 0.:
                raise ValueError("q_tf_inv_angstrom must be nonnegative")
        dn = _epc_arrays(batch, "epc_dn_dmu", g, 0)
        if dn is not None:
            if q_tf is not None or dn.size != 1 or float(dn.item()) < 0.:
                raise ValueError("Specify either a nonnegative epc_dn_dmu or q_tf_inv_angstrom")
            material.dn_dmu = float(dn.item())
        elif probability is None:
            prior = getattr(getattr(model, "optical", None), "prior", None)
            material.carrier_threshold = float(getattr(prior, "carrier_threshold", .5))
        quad = _epc_arrays(batch, "dynamical_quadrupole", g, 4)
        if quad is not None:
            material.quadrupole = _validate_epc_quadrupole(quad, n)
        if rotate:
            xyz = xyz_all[r.nodes]
            material.rotation = _epc_rotation_stencil(r, xyz, cell, band.radius)
        material.asr_radius = grid[-1]
        material.compact = bool(requested or getattr(batch, "_quantum_label_filter", False) or getattr(batch, "_epc_compact", False))
        mu = _epc_arrays(batch, "fermi_ev", g, 0)
        if mu is not None:
            material.fermi = float(np.asarray(mu).item())
        if anchor:
            material.probe = rng.choice([-1., 1.], size=(2, len(r.pairs), d, d, 2))/math.sqrt(2.*d*d*len(r.pairs)/n)
        # Supplying eigenmodes explicitly fixes a DFPT frame. Frequencies
        # alone are labels and must not be fed back as a predicted spectrum.
        modes = _epc_arrays(batch, "phonon_modes", g, 5)
        if modes is None and reference:
            material.internal_strain = _InternalStrain.at(
                r, xyz_all[r.nodes], cell, min(band.radius, cfg.r_max), masses)
        if modes is not None:
            omega = _epc_arrays(batch, "phonon_freq_mev", g, 2)
            if omega is None:
                raise ValueError("An explicit phonon mode basis requires its frequencies")
            omega = np.asarray(omega, float).reshape(len(q), -1)*.001
            if np.iscomplexobj(modes):
                modes = np.stack((modes.real, modes.imag), -1)
            if modes.ndim == 4:
                modes = np.stack((modes, np.zeros_like(modes)), -1)
            if modes.shape != (*omega.shape, n, 3, 2) or not omega.shape[1]:
                raise ValueError("phonon_modes must have shape (Q, modes, atoms, 3[, 2])")
            u = (modes[..., 0]+1j*modes[..., 1]).reshape(len(q), omega.shape[1], -1)
            if not np.allclose(u@u.conj().transpose(0, 2, 1), np.eye(omega.shape[1]), atol=2.e-5):
                raise ValueError("phonon_modes must be orthonormal mass-weighted polarizations")
            order = np.argsort(omega, axis=1, kind="stable")
            material.frequencies = np.take_along_axis(omega, order, axis=1)
            # External DFPT modes can carry tiny positive or negative
            # Gamma acoustic frequencies. Detect translations in mass
            # coordinates, independent of row order, phase or polarization.
            # A genuine soft optical mode is not removed by a frequency cut.
            gamma = np.flatnonzero(np.max(np.abs(q-np.rint(q)), axis=1) < 1.e-14)
            if gamma.size:
                t = _mass_translations(masses)
                internal = u[gamma]-(u[gamma]@t)@t.T
                acoustic = np.sum(np.abs(internal)**2, axis=-1) <= 1.e-12
                acoustic = np.take_along_axis(acoustic, order[gamma], axis=1)
                material.frequencies[gamma] = np.where(acoustic, 0., material.frequencies[gamma])
            material.modes = np.take_along_axis(modes, order[..., None, None, None], axis=1)
        if r.snapshot is not None:
            # Stream mode/field blocks later. Do not build a complete D(q).
            r.snapshot["epc_row"] = replace(material, band=r.snapshot["row"])
            r.snapshot["wave_grid"] = grid
        elif modes is None or use_exact:
            def single_graph():
                return batch if len(plan) == 1 else _TGBatch.from_data_list([batch.get_example(g)])
            if not training and cfg.phonon_eval_mode=="coupled_exact" and modes is None:
                coupled = CoupledForceConstants(model,single_graph(),engine=backend,
                           terms=getattr(batch,"_coupled_terms",None))
                material.total_dynamical = [coupled.dynamical_matrix(t,masses) for t in q]
                # Training diagnostics explicitly asking for bare short
                # moments continue to receive a separate raw PES evaluation.
                if not (material.return_short_dynamical or material.frequency_target):
                    if use_exact:
                        material.exact = ExactADSupercellEngine(model,single_graph(),engine=backend,
                                                               _precision_cache=precision_cache)
                    material.dynamical = material.total_dynamical
                    rows.append(material)
                    continue
            # Only a full spectrum over many q points benefits from the
            # real-space table. Training always retains the phonon adjoint.
            if not (training or model.training or use_exact) and len(q) >= max(64, 24*n):
                try:
                    table = generate_force_constants(model, single_graph(), engine=backend)
                except MemoryError:
                    pass  # The bounded HVP path below needs no full image halo.
                else:
                    with MLXEngine._Scope(mx.cpu) if backend == "mlx" else torch.no_grad():
                        material.dynamical = [slab[t] for slab in table.iter_dynamical(q, masses)
                                              for t in range(len(slab))]
                    rows.append(material)
                    continue
            if use_exact:
                single = single_graph()
                engine = ExactADSupercellEngine(model, single, engine=backend, _precision_cache=precision_cache)
                material.exact = engine
            else:
                _require_curvature_cutoff(cfg, "Exact-AD")
                if not np.isfinite(q).all() or np.any(np.abs(q[:, ~axes]) > 1.e-9):
                    raise ValueError("Wave vector outside the periodic subspace")
                # Molecular D4 involves the evolving QEq solution. Its
                # Hessian is not a function of the frozen PES alone.
                if not (not dimension and n > 1 and model.d4 is not None and "d4_dispersion" in model.active_sockets):
                    if "short" not in precision_cache:
                        precision_cache["short"] = _FrozenDynamicalCache.for_batch(model, backend)
                    cache = precision_cache["short"]
                    if cache is not None:
                        if "geometry_keys" not in precision_cache:
                            precision_cache["geometry_keys"] = cache.geometry_keys(batch, plan)
                        ident = precision_cache["geometry_keys"][g]+hashlib.blake2b(
                            np.ascontiguousarray(masses, dtype=np.float64), digest_size=16).digest()
                        keys, values, missing = cache.lookup(ident, q, backend)
                        if material.internal_strain is not None:
                            material.internal_strain = material.internal_strain.cached(q, cache, ident)
                        if missing:
                            pending.append((g, material, keys, missing))
                        material.dynamical = values
                        rows.append(material)
                        continue
                engine = None
            if modes is None:
                material.dynamical, material.phonon_engine = _short_dynamical_mesh(
                    model, single if use_exact else single_graph(), q, masses, backend, training, precision_cache, engine)
        rows.append(material)
    if pending:
        _fill_frozen_meshes(model, batch, plan, pending, backend, precision_cache)
    return rows


def _mlx_from_double(value, dtype):
    with MLXEngine._Scope(mx.cpu):
        return value.astype(dtype)


def _phonon_project_asr(h, q, masses, xp):
    """Project both legs onto the mass-weighted internal space at reciprocal origins."""
    gamma = np.max(np.abs(q-np.rint(q)), axis=-1) < 1.e-14
    if not np.any(gamma):
        return h
    t = _barray(_mass_translations(masses), h, xp)
    def project(a):
        a = a-t@(t.T@a)
        return a-(a@t)@t.T
    proj = _bstack((project(h[..., 0]), project(h[..., 1])), -1, xp)
    return proj if np.ndim(gamma) == 0 else xp.where(
        (_bindex(gamma, h, xp) > 0)[:, None, None, None], proj, h)


def _phonon_short_mean(h, q, masses, xp):
    """Mean signed eigenvalue in meV² before polar fields, in the same ASR frame.

    tr(P D P) = tr(D) - tr(T^T D T) at Gamma. No eigensolve, dense
    projector or additional displacement derivative is needed.
    """
    d = h[..., 0]
    trace = xp.diagonal(d, 0, -2, -1).sum(-1)
    gamma = np.max(np.abs(q-np.rint(q)), axis=-1) < 1.e-14
    if np.any(gamma):
        t = _barray(_mass_translations(masses), d, xp)
        removed = _bsum(_bsum((d@t)*t, -2, xp), -1, xp)
        trace = trace-removed if np.ndim(gamma) == 0 else xp.where(
            _bindex(gamma, d, xp) > 0, trace-removed, trace)
    return trace*((1000.*_PHONON_EV)**2/d.shape[-1])


def _phonon_spread_from_scatter(scatter, n, xp):
    """Standard deviation in meV² with the zero subgradient at isotropy."""
    active = scatter > 0.
    rms = xp.sqrt(xp.where(active, scatter, 1.)/n)
    return xp.where(active, rms*(1000.*_PHONON_EV)**2, 0.)


def _phonon_short_moments(h, q, masses, xp):
    """Two exact moments of the mass-projected Hermitian operator.

    Center before squaring. tr(D²)/n - tr(D)²/n² loses the splitting of
    nearly equal branches in FP32, including its derivative. Working on
    the two real quadratures also avoids differentiating eigenvectors.
    """
    # Keep the public trace bitwise compatible. The shifted reduction
    # below is private to the variance and never replaces that observable.
    trace = _phonon_short_mean(h, q, masses, xp)
    h = _phonon_project_asr(h, q, masses, xp)
    real, imag = h[..., 0], h[..., 1]
    n = real.shape[-1]
    diag = xp.diagonal(real, 0, -2, -1)
    origin = diag[..., :1]
    mean = origin[..., 0] + _bsum(diag-origin, -1, xp)/n
    eye = (torch.eye(n, device=h.device, dtype=h.dtype) if xp is torch
           else mx.eye(n, dtype=h.dtype))
    centered = real - mean[..., None, None]*eye
    scatter = _bsum(centered*centered+imag*imag, (-2, -1), xp)
    return trace, _phonon_spread_from_scatter(scatter, n, xp)


def _epc_diagonalize_modes(row, h, q, fields, like, xp, *, curvature=False, spectral=False, polar=None, stiffness=None, total=None):
    """Common scalar and tiled phonon solve, with a per-q roundoff floor."""
    h = h.to(like) if xp is torch else h if h.dtype == like.dtype else _mlx_from_double(h, like.dtype)
    if curvature:
        short_mean, short_spread = _phonon_short_moments(h, q, row.masses, xp)
    if total is not None:
        # The total energy already contains electrostatics and internal
        # relaxation. Neither the fitted force correction nor a second
        # macroscopic term belongs in this finite-q matrix.
        h = total.to(like) if xp is torch else total if total.dtype==like.dtype else _mlx_from_double(total,like.dtype)
    else:
        # Keep the bare-PES observations for Base/Joint. The perturbation
        # enters the mode solve once, alongside the nonanalytic increment.
        increment = _harmonic_increment(row, np.atleast_2d(q), stiffness, xp)
        if increment is not None:
            h = h + (increment[0] if np.ndim(q) == 1 else increment)
        if fields is not None:
            polar = _epc_nonanalytic(fields, row.masses, xp)
        if polar is not None:
            h = h + polar
    n = len(row.masses)
    h = _phonon_project_asr(h, q, row.masses, xp)
    if spectral and xp is not torch:
        # A full doubled real eigenspace and its projector VJP suffice
        # for a signed spectrum, even for degenerate phonons.
        vals, _ = _mlx_orthogonal_trace(h)
    else:
        vals, vecs = _band_eigh(h, None, xp)
    # Keep imaginary modes signed. Treat translational zero modes as exact
    # zeros instead of interpreting roundoff as an infrared resonance.
    eps = np.finfo(np.float64 if like.dtype == xp.float64 else np.float32).eps
    valid = xp.abs(vals) > float(8.*eps)*_bmax(xp.abs(vals), -1, xp)[..., None]
    mag = xp.sqrt(xp.where(valid, xp.abs(vals), xp.ones_like(vals)))
    omega = xp.where(valid, xp.sign(vals)*mag*_PHONON_EV, xp.zeros_like(vals))
    modes = None if spectral else xp.swapaxes(vecs, -3, -2).reshape(*vecs.shape[:-3], 3*n, n, 3, 2)
    if curvature:
        # Keep the eigenvalues themselves on the tape. Squaring the
        # displayed frequency would lose the derivative at a soft crossing.
        return omega, modes, vals*(1000.*_PHONON_EV)**2, short_mean, short_spread
    return omega, modes


def _epc_frequency_tiles(row, positions, born, alpha, metal, carriers, no_field, like, xp, *, stiffness=None):
    """Yield one compact solve per q tile. Never build k+q bands or a complex frame.

    Polar source counts may differ at every q. Stack only the resulting
    fixed-size Hermitian operators and keep the cached short Hessians read-only.
    """
    width = 3*len(row.masses)
    tile = max(1, min(32, (1 << 19)//(width*width)))
    for start in range(0, len(row.q), tile):
        q = row.q[start:start+tile]
        h = row.dynamical[start:start+len(q)]
        if xp is torch:
            short = _bstack([m.to(like) for m in h], 0, xp)
        else:
            # Cached force constants can be MLX CPU doubles, even in a
            # float32 Metal batch. Convert before entering the device stream.
            short = _bstack([m if m.dtype == like.dtype else _mlx_from_double(m, like.dtype)
                             for m in h], 0, xp)
        polar = None
        total = getattr(row,"total_dynamical",None)
        if total is not None:
            # Convert double tiles on the host before entering the Metal stream.
            if total is row.dynamical:
                total = short
            else:
                parts = total[start:start+len(q)]
                total = _bstack([v.to(like) if xp is torch else v if v.dtype==like.dtype else
                                  _mlx_from_double(v,like.dtype) for v in parts],0,xp)
        elif not no_field:
            parts = []
            for j, point in enumerate(q):
                fields = _epc_polar_fields(row.waves[start+j], positions, born, alpha, metal, row, xp,
                                           gamma=bool(np.all(point == np.rint(point))), carriers=carriers)
                parts.append(_epc_nonanalytic(fields, row.masses, xp) if fields is not None
                             else xp.zeros_like(short[j]))
            polar = _bstack(parts, 0, xp)
        values = _epc_diagonalize_modes(row, short, q, None, like, xp, curvature=row.frequency_target,
                                        spectral=True, polar=polar, stiffness=stiffness, total=total)
        yield values, short


def _epc_solve_modes(row, i, fields, like, xp, *, curvature=False, stiffness=None):
    if row.modes is not None:
        if curvature:
            raise ValueError("Conditioning modes cannot supervise their own frequencies")
        return _barray(row.frequencies[i], like, xp), _barray(row.modes[i], like, xp)
    h = row.dynamical[i]
    total = getattr(row,"total_dynamical",None)
    return _epc_diagonalize_modes(row, h, row.q[i], fields, like, xp, curvature=curvature,
                                  stiffness=stiffness,total=None if total is None else total[i])


def _epc_exact_fold(row, q, modes, like, xp):
    pairs = []
    for mode in _mlx_numpy_of(modes):
        h, s = row.exact.compute_bloch_gS_jvp(row.band.k, q, mode, row.masses, include_overlap=True)
        pairs.append(tuple(x.detach().to(like) if xp is torch else _mlx_from_double(x, like.dtype) for x in (h, s)))
    return tuple(_bstack(part, 1, xp) for part in zip(*pairs))


def _epc_shift_indices(k, q):
    """Look up reciprocal equivalents in the cell-periodic basis only.

    U(k+G) = U(k) is a valid shared gauge for this Fourier convention.
    The keys have finer resolution than the phase roundoff of the FP32
    input path. The first representative retains its original coordinates.
    """
    nk = len(k)
    shifted = (k[None]+q[:, None]).reshape(-1, 3)
    points = np.concatenate((k, shifted))
    scale = 1 << 44
    keys = np.rint((points-np.rint(points))*scale).astype(np.int64) % scale
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    new = first >= nk
    index = np.where(new, nk + np.cumsum(new)-1, first)
    return points[first[new]], index[inv[nk:]].reshape(len(q), nk)


class _EPCShiftTape:
    """Step-local MLX frames and immutable polar vertices, jointly byte bounded."""
    def __init__(self):
        self.remaining = 16 << 20
        self.frames = {}

    def save(self, key, values, vectors):
        size = (values.size+vectors.size)*(8 if vectors.dtype == mx.float64 else 4)
        if size <= self.remaining:
            self.frames[key] = values, vectors
            self.remaining -= size


def _epc_shifted_states(row, out, ids, e, c, sin, xp, *, q_chunk=None, tape=None, slot=0, replay=False):
    """Reuse k+q states on commensurate grids and tile the other solves."""
    r, nk, d = row.band, len(row.band.k), e.shape[-1]
    # Bound *additional* simultaneous eigenproblems independently of q.
    # The full returned coupling tensor still costs O(K Q N_b² N_modes).
    chunk = max(1, min(int(q_chunk or 16), 524288//(nk*d*d)))
    hk = sk = None
    for start in range(0, len(row.q), chunk):
        qs = row.q[start:start+chunk]
        if len(qs) == 1 and np.max(abs(qs-np.rint(qs))) < 1.e-14:
            yield e, c, sin
            continue
        points, lookup = _epc_shift_indices(r.k, qs)
        if len(points):
            if hk is None:
                hk = out["H_realspace"][ids]
                if not r.orthogonal:
                    sk = _spatial_metric(out["S_realspace"][ids], r)
            key = slot, start
            saved = tape.frames.get(key) if replay and tape is not None else None
            if _epc_guard_digits(hk, xp):
                h, metric, f, v = _epc_bloch_frame(hk, sk, r, points, xp, replay=saved is not None)
            else:
                h = _bloch_blocks(hk, r, points, xp)
                metric = None if r.orthogonal else _bloch_blocks(sk, r, points, xp)
                if saved is None:
                    f, v = _band_eigh(h, metric, xp)
            metric = _public_metric(h, metric, xp)
            if saved is not None:
                # Preserve the exact forward gauge. The VJP still differentiates
                # H(k+q) and S(k+q), including all their real-space parameters.
                s = mx.zeros((0,), dtype=h.dtype) if metric is None else metric
                f, v = _mlx_epc_replay(h, s, *saved)
            elif tape is not None and not replay:
                tape.save(key, f, v)
            if lookup.min() >= nk:
                lookup = lookup-nk
                shifted = (f, v) if r.orthogonal else (f, v, metric)
            else:
                shifted = (_bcat((e, f), 0, xp), _bcat((c, v), 0, xp))
                if not r.orthogonal:
                    shifted += (_bcat((sin, metric), 0, xp),)
        else:
            shifted = (e, c) if r.orthogonal else (e, c, sin)
        for idx in lookup:
            if np.array_equal(idx, idx[0]+np.arange(nk)):
                take = slice(int(idx[0]), int(idx[0])+nk)
            else:
                take = _bindex(idx, e, xp)
            yield shifted[0][take], shifted[1][take], sin if r.orthogonal else shifted[2][take]


def _epc_zero_point(omega, xp):
    """Mass-weighted zero-point *variance* in amu Å² for hbar omega in eV.

    Intensities use this factor once. Only amplitude exports take its
    square root. Never differentiate a square root on a padded zero mode.
    """
    valid = omega > 0.
    return xp.where(valid, .5*_PHONON_EV**2/xp.where(valid, omega, xp.ones_like(omega)), xp.zeros_like(omega))


def _epc_project_tile(tile, contributions, e, c, window, xp):
    """Fold the q axis into the k batch only after evaluating both Bloch phases."""
    nq, k, d = len(tile), e.shape[0], e.shape[1]
    f, v, vertex, freq, correction = zip(*tile)
    nm = freq[0].shape[0]
    def group(values):
        return _bstack(values, 1, xp).reshape(k*nq, *values[0].shape[1:])
    def repeat(values):
        return xp.broadcast_to(values[:, None], (k, nq, *values.shape[1:])).reshape(k*nq, *values.shape[1:])
    fi = group(f)
    ei = repeat(e)
    omega = xp.broadcast_to(_bstack(freq, 0, xp)[None], (k, nq, nm)).reshape(k*nq, nm)
    norm, projected = _epc_band_intensity(group(vertex), None, (ei, repeat(c)), (fi, group(v)),
                                           omega, xp, orthogonal=True, coherent=True,
                                           connection=group(correction) if correction[0] is not None else None)
    zpf2 = _epc_zero_point(omega, xp)
    result = {"g_mnnu_sq": (norm*zpf2[:, None, None, :]).reshape(k, nq, d, d, nm)}
    if "deformation_potential" in contributions:
        result["deformation_potential"] = xp.sqrt(norm+1.e-30).reshape(k, nq, d, d, nm)
    if "epc_purity" in contributions:
        result["epc_purity"] = (_barray(np.zeros((k, nq, 3)), e, xp) if window is None else
                                 _epc_phase_contraction(projected, ei, fi, zpf2, window, xp).reshape(k, nq, 3))
    return result


def _epc_fold_tile(short, start, row, q, displacement, xp):
    """Sum ion images for several q points by one bounded batched GEMM.

    The incidence table is sorted by (electronic block, primitive ion, R).
    Neither the number of images nor the number of sites is fixed. Pad only
    dense image lists. Sparse structures use the original segment reductions.
    """
    tr = row.triples
    edges, n = len(row.records), len(row.masses)
    count = np.bincount(tr[:, 0]*n+tr[:, 1], minlength=edges*n)
    width = int(count.max())
    if not width or width*edges*n > 2*len(tr):
        return None
    field = short["_epc_field"][start:start+len(tr)]
    paths, nq, nm = field.shape[1], len(q), displacement.shape[1]
    off = np.cumsum(count)-count
    slot = np.arange(width)[None]
    present = slot < count[:, None]
    index = _bindex(np.where(present, off[:, None]+slot, 0), field, xp)
    phase = _band_phase(q, tr[:, 2:], field, xp)
    phase = xp.swapaxes(phase, 0, 1).reshape(len(tr), 2*nq)[index]
    phase = phase*_barray(present[..., None], field, xp)
    basis = field.reshape(len(tr), paths*3)[index]
    summed = (_bt(phase, xp) @ basis).reshape(edges, n, nq, 2, paths, 3)
    axes = (0, 2, 4, 1, 5, 3)
    polar = summed.permute(*axes) if xp is torch else mx.transpose(summed, axes)
    arm = xp.swapaxes(displacement.reshape(nq, nm, 3*n, 2), 1, 2)
    response = _epc_mm(polar.reshape(edges, nq, paths, 3*n, 2), arm, xp)
    gain = xp.swapaxes(response, 2, 3).reshape(edges, nq*nm, paths, 2)
    r = row.band
    ids = _bindex(row.records, field, xp)
    block = short["_epc_hop_h"][ids]
    nk, d = len(r.k), block.shape[-2]*n
    wave = (None if nk == 1 and not np.any(r.k) else
            xp.swapaxes(_band_phase(r.k, r.offset, field, xp), 0, 1))
    value = _epc_image_fold(short, row, q, displacement, gain, ids, block, wave, xp)
    return value.reshape(nk, nq, nm, d, d, 2)


def _epc_wide_tile(out, rows, xp):
    """Bound the scratch memory of a coherent, single-rounding contraction.

    Rounded eigenvectors inside a nearly cancelling short/long interference
    term lose information that cannot be recovered in a later norm or VJP.
    Use the eigensolver's native stream for a compact coherent vertex. Keep
    large slabs, exact Hessian tapes and general metrics on the streamed path.
    """
    if not _epc_guard_digits(out["H_realspace"], xp):
        return False
    size = 0
    for row in rows:
        if (not row.band.orthogonal or row.modes is None or row.exact is not None
                or row.requested == ("phonon_freq_mev",)):
            return False
        d = out["H_realspace"].shape[1]*len(row.masses)
        size += len(row.band.k)*len(row.q)*row.modes.shape[1]*d*d
        if size > 1 << 19:
            return False
    return sum(math.prod(out[key].shape) for key in ("H_realspace", *_EPC_FACTORS)
               if key in out) <= 1 << 21


def _epc_vertex_window(vertex, window, xp):
    """Keep the mass-weighted |dH|² only for observed columns, before quantization."""
    if window is None:
        return xp.zeros_like(vertex[:, :1, :1, :1])
    for axis, ids in ((1, window[1]), (2, window[0])):
        if ids is None:
            continue
        if len(ids) == int(ids[-1])-int(ids[0])+1:
            vertex = vertex[(slice(None),)*axis+(slice(int(ids[0]), int(ids[-1])+1),)]
        else:
            index = _bindex(ids, vertex, xp)
            vertex = vertex.index_select(axis, index) if xp is torch else mx.take(vertex, index, axis=axis)
    return vertex


def _epc_observables(out, bec, positions, rows, xp, *, target=None, tape=None, replay=False):
    """Compute and differentiate one coherent amplitude before rounding to the batch dtype."""
    if not _epc_wide_tile(out, rows, xp):
        return _epc_contract(out, bec, positions, rows, xp, target=target, tape=tape, replay=replay)
    # No detaching, copying through NumPy or crossing autodiff engines.
    # Keep public tensors, parameter storage and optimizer state at FP32.
    with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
        def wide(x):
            if xp is torch:
                return x.double() if torch.is_tensor(x) and x.dtype == torch.float32 else x
            return _mlx_epc_wide(x)
        keys = ("H_realspace", "eigenvalues_k", "eigenvectors_k", "S_k",
                "vbm_ev", "cbm_ev", "band_gap_ev", "zero_gap_prob",
                "static_polarizability_reduced", *_EPC_FACTORS)
        values = {key: wide(out[key]) for key in keys if key in out}
        result = _epc_contract(values, wide(bec), wide(positions), rows, xp,
                               target=wide(target), tape=tape, replay=replay)
        return {key: (v.float() if xp is torch else v.astype(mx.float32)) for key, v in result.items()}
