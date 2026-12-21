

def _epc_contract(out, bec, positions, rows, xp, *, target=None, tape=None, replay=False):
    """Return eV^2 couplings [batch,k,q,m,n,nu] and linewidths in meV."""
    totals = {key: [] for key in (rows[0].requested or _EPC_OUTPUTS[:-2])}
    thermal = any(row.temperature_grid_k is not None for row in rows)
    if any(row.phase_window is not None for row in rows):
        totals["epc_purity"] = []
    if any(row.return_short_dynamical and row.dynamical is not None for row in rows):
        totals["phonon_dynamical_short"] = []
    if any(row.force_coherence for row in rows):
        totals["epc_force_purity"] = []
    if any(row.vertex_window is not None for row in rows):
        totals["epc_vertex_sq"] = []
    if any(row.frequency_target for row in rows):
        totals["phonon_eigenvalues_mev2"] = []
        totals["phonon_short_mean_mev2"] = []
        totals["phonon_short_spread_mev2"] = []
    vibrational = rows[0].requested == ("phonon_freq_mev",)
    start = 0
    charges = []
    indices = [r.graph if r.graph is not None else i for i, r in enumerate(rows)]
    for i, row in zip(indices, rows):
        r = row.band
        n, k = len(row.masses), len(r.k)
        d = _physical_bands(r,out["H_realspace"].shape[1]*n)
        born = _epc_neutral_born(bec[r.nodes] if row.born_input is None else
                                  _barray(row.born_input, bec, xp), xp)
        charges.append(born)
        alpha = out["static_polarizability_reduced"][i]
        p = out["zero_gap_prob"][i]
        if row.screening is not None:
            alpha = _barray(row.screening, alpha, xp)
        if row.metal is not None:
            p = _barray(row.metal, alpha, xp)
        e = out["eigenvalues_k"][i, :k, :d]
        c = None if vibrational else out["eigenvectors_k"][i, :k, :d, :d]
        sin = None if vibrational else out["S_k"][i, :k, :d, :d]
        mu = (row.fermi if row.fermi is not None else
              .5*(out["vbm_ev"][i]+out["cbm_ev"][i]) if r.occupied else 0.)
        ids = _bindex(row.records, e, xp)
        contributions = {key: [] for key in totals}
        shifted = (itertools.repeat((None, None, None), len(row.q)) if vibrational else
                   _epc_shifted_states(row, out, ids, e, c, sin, xp,
                                       tape=tape, slot=i, replay=replay))
        folded = None
        if (_band_support(r) is None and not vibrational and row.exact is None and row.modes is not None
                and getattr(row, "image_layout", None) is not None
                and 2 <= len(row.q) <= 8 and len(row.triples)*len(row.q) <= (1 << 19)
                and len(row.records)*n <= 2*len(row.triples)
                and len(row.records)*k*len(row.q)*row.modes.shape[1]*(d//n)**2 <= (1 << 19)):
            disp = _barray(row.modes, e, xp)/_barray(np.sqrt(row.masses), e, xp)[None, None, :, None, None]
            folded = _epc_fold_tile(out, start, row, row.q, disp, xp)
        translation = None
        if (_band_support(r) is None and row.translation_basis is not None and row.image_layout is not None
                and row.modes is not None and 1 <= len(row.q) <= 8
                and k*(1+len(row.q))*max(d*d*n*len(_EPC_FRAME_RADII)*3, d*d*row.modes.shape[1],
                                         row.image_layout[0].size*3) <= (1 << 19)):
            shifted = list(shifted)
            if folded is None:
                disp = _barray(row.modes, e, xp)/_barray(np.sqrt(row.masses), e, xp)[None, None, :, None, None]
            translation = _epc_translation_tile(out, row, e, c, shifted, disp, xp)
        combine = (folded is not None and "g_mnnu_sq" in contributions
                   and "electron_linewidth" not in contributions and "g_long_bloch" not in contributions
                   and (row.short_only or ("deformation_potential" not in contributions
                                           and not (row.phase_window and row.phase_window[2]))))
        # A fixed, identically zero multipole has no macroscopic field.
        # Never take this shortcut for predicted charges: their derivative
        # is generally nonzero even at an exactly nonpolar configuration.
        no_field = (row.short_only or not row.dimension or
                    (row.born_input is not None and not np.any(row.born_input)
                     and getattr(row, "quadrupole", None) is None))
        # During the MLX weight adjoint only, a fully prescribed DFPT
        # vertex in an orthogonal basis is constant. A learned screening
        # wave number, basis metric or phonon must remain on the tape.
        fixed = (tape is not None and xp is not torch and not no_field and not vibrational
                 and r.orthogonal and row.modes is not None and row.born_input is not None
                 and row.screening is not None and row.metal is not None
                 and (row.q_tf is not None or row.dn_dmu is not None or not row.metal_gate or not float(row.metal)))
        # A carrier susceptibility is a property of the structure at fixed
        # thermodynamic conditions. Evaluate its gate just once for all q.
        carriers = None
        if row.metal_gate and not no_field and not (fixed and replay):
            q_tf = row.q_tf if row.q_tf is not None else out.get("_epc_q_tf", (1.,))[0]
            carriers = _epc_carriers(row.dimension, p, q_tf, row.radius, xp,
                                     threshold=row.carrier_threshold, dn_dmu=row.dn_dmu)
        if vibrational and row.modes is None:
            for values, short in _epc_frequency_tiles(row, positions[r.nodes], born, alpha, p, carriers,
                                                       no_field, e, xp, stiffness=out.get("_epc_stiffness")):
                contributions["phonon_freq_mev"].append(1000.*values[0])
                if "phonon_eigenvalues_mev2" in totals:
                    if row.frequency_target:
                        signed, mean, spread = values[2:]
                    else:
                        signed = xp.zeros_like(values[0][:, :1])
                        mean = spread = signed[:, 0]
                    contributions["phonon_eigenvalues_mev2"].append(signed)
                    contributions["phonon_short_mean_mev2"].append(mean)
                    contributions["phonon_short_spread_mev2"].append(spread)
                if "phonon_dynamical_short" in totals:
                    contributions["phonon_dynamical_short"].append(
                        short if row.return_short_dynamical else xp.zeros_like(short[:, :1, :1]))
            for key, parts in contributions.items():
                totals[key].append(parts[0] if len(parts) == 1 else _bcat(parts, 0, xp))
            continue
        tile = []
        for j, (f, v, sout) in enumerate(shifted):
            q = row.q[j]
            saved = tape.frames.get(("polar", i, j)) if fixed and replay else None
            dyn_fields, fields = (None, None) if no_field or saved is not None else _epc_polar_fields(
                                       row.waves[j], positions[r.nodes], born, alpha, p, row, xp,
                                       gamma=bool(np.all(q == np.rint(q))), split_vertex=True,
                                       carriers=carriers)
            solved = _epc_solve_modes(row, j, dyn_fields, e, xp, curvature=row.frequency_target,
                                      stiffness=out.get("_epc_stiffness"))
            omega, modes = solved[:2]
            contributions["phonon_freq_mev"].append(1000.*omega)
            if "phonon_eigenvalues_mev2" in contributions:
                # Mixed ragged batches can also contain prescribed DFPT
                # eigenvectors. These are inputs, never training targets.
                signed, short, spread = solved[2:] if row.frequency_target else (
                    _barray(np.zeros(1), e, xp), _barray(0., e, xp), _barray(0., e, xp))
                contributions["phonon_eigenvalues_mev2"].append(signed)
                contributions["phonon_short_mean_mev2"].append(short)
                contributions["phonon_short_spread_mev2"].append(spread)
            if "phonon_dynamical_short" in totals:
                # Reuse D before adding the nonanalytic field. Unlabelled
                # and externally conditioned rows carry padding only. The
                # empty slot has one complex entry independent of k or bands.
                if not row.return_short_dynamical or row.dynamical is None:
                    dyn = _barray(np.zeros((1, 1, 2)), e, xp)
                else:
                    dyn = row.dynamical[j]
                    if xp is torch:
                        dyn = dyn.to(e)
                    elif dyn.dtype != e.dtype:
                        dyn = _mlx_from_double(dyn, e.dtype)
                contributions["phonon_dynamical_short"].append(dyn)
            if vibrational:
                continue
            displacement = modes/_barray(np.sqrt(row.masses), e, xp)[None, :, None, None]
            if folded is not None:
                dh = folded[:, j]
                ds = None  # The image layout exists only for S = I.
            elif row.exact is not None:
                dh, ds = _epc_exact_fold(row, q, modes, e, xp)
            else:
                dh, ds = _epc_fold(out, start, row, q, displacement, xp)
            if _band_support(r) is not None and dh.shape[-2]!=d:
                dh,ds = r.orbitals.project(dh,xp),r.orbitals.project(ds,xp)
            if saved is not None:
                kernel, lr = saved
                vertex = dh+lr
            elif fields is None:
                kernel = (_barray(np.zeros((n, n, 3, 2)), e, xp)
                          if "g_long_bloch" in contributions else None)
                vertex = dh
            else:
                kernel, lr = _epc_long_range(fields, displacement, sin, sout, xp, orthogonal=r.orthogonal, orbitals=_band_support(r))
                if fixed and not replay:
                    tape.save(("polar", i, j), kernel, lr)
                vertex = dh+lr
            correction = None
            if translation is not None:
                correction = translation[j]
            elif row.translation_basis is not None:
                correction = _epc_lab_amplitude(out, row, r.k, q, (e, c), (f, v), displacement, xp)
            if combine:
                tile.append((f, v, vertex, omega, correction))
                continue
            norm2, projected = _epc_band_intensity(vertex, ds, (e, c), (f, v), omega, xp,
                                                       metric=(sin, sout), orthogonal=r.orthogonal,
                                                       coherent=True, connection=correction)
            short_phase = row.phase_window is not None and row.phase_window[2]
            if "deformation_potential" in contributions or short_phase:
                short2 = norm2
                if fields is not None or saved is not None:
                    short2, a = _epc_band_intensity(dh, ds, (e, c), (f, v), omega, xp,
                                                     metric=(sin, sout), orthogonal=r.orthogonal,
                                                       coherent=True, connection=correction)
                    if short_phase:
                        projected = a
                if "deformation_potential" in contributions:
                    contributions["deformation_potential"].append(xp.sqrt(short2 + 1.e-30))
            if "epc_vertex_sq" in contributions:
                contributions["epc_vertex_sq"].append(_epc_vertex_window(norm2, row.vertex_window, xp))
            zpf2 = _epc_zero_point(omega, xp)
            g2 = norm2*zpf2
            if "epc_purity" in contributions:
                window = row.phase_window
                if window is None:
                    purity = _barray(np.zeros((k, 3)), e, xp)
                elif projected is not None:
                    purity = _epc_phase_contraction(projected, e, f, zpf2, window, xp)
                else:
                    purity = _epc_phase_moments(dh if window[2] else vertex, ds, e, c, f, v, zpf2, window, xp)
                contributions["epc_purity"].append(purity)
                if "epc_force_purity" in contributions:
                    force = xp.zeros_like(purity)
                    if row.force_coherence:
                        z = xp.ones_like(zpf2)
                        force = (_epc_phase_contraction(projected, e, f, z, window, xp)
                                 if projected is not None else
                                 _epc_phase_moments(dh if window[2] else vertex, ds, e, c, f, v, z, window, xp))
                    contributions["epc_force_purity"].append(force)
            if "electron_linewidth" in contributions:
                temp = 300. if row.temperature_k is None else row.temperature_k
                if thermal:
                    temp = row.temperature_grid_k if row.temperature_grid_k is not None else np.array([temp])
                need_lambda = "eliashberg_lambda" in contributions
                scattering = _epc_scattering(
                    e, f, omega, g2, mu if row.chemical_potentials_ev is None else row.chemical_potentials_ev, xp,
                    kbt=temp*_KB_EV_K, sigma=row.broadening_ev or .025, k_weights=row.k_weights,
                    cutoff_ev=.001*row.phfreq_cutoff_mev, scattering_bands=row.scattering_bands,
                    linewidth_only=not need_lambda)
                contributions["electron_linewidth"].append(1000.*(scattering[0] if need_lambda else scattering))
                if need_lambda:
                    _, strength, lam = scattering
                    contributions["eliashberg_lambda"].append(lam)
                    contributions["eliashberg_weights"].append(strength)
            if "g_long_bloch" in contributions:
                contributions["g_long_bloch"].append(kernel)
            if "g_mnnu_sq" in contributions:
                contributions["g_mnnu_sq"].append(g2)
        packed = _epc_project_tile(tile, contributions, e, c, row.phase_window, xp) if combine else {}
        if combine and "epc_force_purity" in contributions:
            packed["epc_force_purity"] = xp.zeros_like(packed["epc_purity"])
        if combine and "epc_vertex_sq" in contributions:
            # Precomputed modes carry their own zero-point factor. A mixed
            # batch may request the derivative on a different, dynamical row.
            packed["epc_vertex_sq"] = xp.zeros_like(packed["g_mnnu_sq"][:, :, :1, :1, :1])
        for key, parts in contributions.items():
            if key in packed:
                totals[key].append(packed[key])
                continue
            if key in ("electron_linewidth", "eliashberg_lambda"):
                result = (sum(parts)/len(parts) if row.q_weights is None else
                          sum(x*float(w) for x, w in zip(parts, row.q_weights)))
            else:
                result = _bstack(parts, 1 if key in ("g_mnnu_sq", "deformation_potential", "epc_purity", "epc_force_purity", "epc_vertex_sq") else 0, xp)
                if key == "eliashberg_weights":
                    result = (result/len(parts) if row.q_weights is None else
                              result*_barray(row.q_weights, result, xp).reshape((-1,)+(1,)*(result.ndim-1)))
            totals[key].append(result)
        start += len(row.triples)
    result = {key: _band_pad_stack(items, xp) for key, items in totals.items()}
    result["born_neutral"] = _bcat(charges, 0, xp)
    result["epc_gamma_loss"] = (_epc_gamma_error(out, rows, target, xp) if target is not None
                                else xp.zeros_like(out["band_gap_ev"]))
    count = out["band_gap_ev"].shape[0]
    if len(rows) != count:
        row_ids = _bindex(np.asarray(indices), positions, xp)
        atom_ids = _bindex(np.concatenate([np.arange(r.band.nodes.start, r.band.nodes.stop) for r in rows]),
                           positions, xp)
        for key, values in result.items():
            if key == "born_neutral":
                result[key] = _bscatter(values, atom_ids, positions.shape[0], xp)
            elif key != "epc_gamma_loss" or target is not None:
                result[key] = _bscatter(values, row_ids, count, xp)
    if "_epc_stiffness" in out and any(r.observe_work and r.internal_strain is not None for r in rows):
        # Seven real coefficients per atom, in full node order, irrespective
        # of electronic batching or the number of sampled q points.
        result["phonon_internal_work"] = out["_epc_stiffness"]
    return result
