

def _dynamical_training_term(model, batch, cfg, out, *, training=False, epoch=0, step=0):
    """Supervise the short-range PES independently of any orbital basis.

    Joint reuses the EPC Hessian and its single adjoint. Base evaluates
    selected HVPs without building an electronic graph or a Born Jacobian.
    """
    weight = float(cfg.w_dynamical_matrix)
    if weight <= 0. or cfg.mode not in ("base", "joint"):
        return None, {}
    records = _quantum_records(batch) or ()
    independent = getattr(batch, "_independent_dynamical", None) if training else None
    if independent:
        records = [independent.get(i, r) for i, r in enumerate(records)]
    indices = [i for i, r in enumerate(records) if r.dynamical_target is not None and r.dynamical_target[1].any()]
    if not indices:
        return None, {}
    _require_curvature_cutoff(model.cfg, "PES phonon supervision")
    rng = np.random.default_rng([int(cfg.seed) % 2**32, int(epoch), int(step), 391])
    if training:
        n = math.ceil(cfg.dynamical_sample_fraction*len(indices))
        indices = rng.choice(indices, n, replace=False).tolist()
    cache, losses, errors = {}, [], []
    work_errors = []
    coefficients = out.get("phonon_internal_work") if cfg.mode == "joint" else None
    frames = out["_dynamical_work_frames"] if coefficients is not None else {}
    device = batch.positions.device
    boundaries = batch.ptr.detach().cpu().tolist()
    for i in indices:
        record = records[i]
        values, mask, ewald = record.dynamical_target
        _require_dynamical_range(batch, i, model.cfg, ewald)
        slots = np.flatnonzero(mask)
        if training:
            slots = [rng.choice(slots)]
        qs = record.inputs["q_points"]
        nodes = slice(boundaries[i], boundaries[i+1])
        masses = _phonon_site_masses(model, batch, i, nodes)
        width = 3*len(masses)
        if values.shape != (len(qs), width, width, 2):
            raise ValueError("PES phonon reference and displacement space do not agree")
        # Independent probes carry *full-grid* indices. Even if another
        # sample returns a padded short matrix, that slot belongs to the
        # reduced EPC grid and cannot be indexed by the reference slot.
        reuse = (not (independent and i in independent) and "phonon_dynamical_short" in out
                 and record.epc and "phonon_modes" not in record.inputs)
        if not reuse:
            single = batch if len(records) == 1 else _TGBatch.from_data_list([batch.get_example(i)])
            engine = ExactADSupercellEngine(model, single, _precision_cache=cache,
                                             _energy_only=True, _phonon_points=qs[slots])
            params = [p for _, p in _phonon_parameters(engine)] if training else []
        terms, rel, measured = [], [], []
        for j in slots:
            q = qs[j]
            probes = None
            if 0 < cfg.dynamical_probes < width:
                # An evaluation trace estimate must be independent of batch
                # size, shuffle, validation epoch and optimizer seed.
                gen = (rng if training else np.random.default_rng(
                       [391, width, *np.rint(np.mod(q, 1.)*1.e7).astype(int)]))
                probes = gen.choice([-1., 1.], size=(int(cfg.dynamical_probes), width))
            if reuse:
                matrix = out["phonon_dynamical_short"][i, j, :width, :width]
                if probes is not None:
                    matrix = torch.einsum("ijc,rj->irc", matrix, _barray(probes, matrix, torch))
            else:
                work = copy.copy(engine)
                work.probes = probes
                matrix = _PhononMatrixAdjoint.apply(work, q, masses, *params)
            increment = None
            if i in frames:
                increment = _internal_work_columns(frames[i], coefficients[nodes], q, probes).to(matrix)
            value, norm = _dynamical_objective(matrix, values[j], q, masses, probes,
                                                increment=increment, diagnostics=measured)
            terms.append(value.to(device=device, dtype=batch.positions.dtype))
            rel.append(norm.to(device=device, dtype=batch.positions.dtype))
        losses.append(torch.stack(terms).mean())
        errors.append(torch.stack(rel).mean())
        if measured:
            work_errors.append(torch.stack(measured).mean())
    terms = weight*torch.stack(losses)
    metrics = {"dynamical_relative": (float(torch.stack(errors).sum()), len(errors)),
               "objective_dynamical_short": (float(terms.detach().sum()), len(errors))}
    if work_errors:
        metrics["dynamical_response_relative"] = float(torch.stack(work_errors).sum()), len(work_errors)
    return terms.mean(), metrics


def _phonon_stationary_masks(batch, cfg):
    """A phonon label alone does not assert zero forces or zero external load."""
    fw = float(getattr(cfg, "phonon_force_penalty", None) or 0.)
    vw = float(getattr(cfg, "phonon_virial_penalty", None) or 0.)
    if cfg.mode not in ("base", "joint") or (not fw and not vw):
        return None, None
    records = _quantum_records(batch)
    kinds = getattr(batch, "configuration_type", None)
    if not records or kinds is None:
        return None, None
    if isinstance(kinds, str):
        kinds = [kinds]*len(records)
    if len(kinds) != len(records):
        raise ValueError("One configuration_type per phonon record is required")
    eligible = [_configuration_kind(k) == "equilibrium" and
                (r.dynamical_target is not None or ("phonon_freq_mev" in r.targets
                 and bool(r.targets["phonon_freq_mev"][1].any()))) for r, k in zip(records, kinds)]
    if not any(eligible):
        return None, None
    use = torch.tensor(eligible, device=batch.positions.device, dtype=torch.bool)
    field = getattr(batch, "field", None)
    if field is not None:
        use &= ~torch.as_tensor(field, device=use.device).reshape(-1, 3).ne(0.).any(-1)
    def observed(names):
        return _graph_label_activity(batch, names, dtype=batch.positions.dtype).bool()
    free = use & ~observed(("forces",)) if fw else None
    unloaded = (use & batch.pbc.reshape(-1, 3).bool().any(-1)
                & ~observed(("stress", "stress_wire", "stress_sheet"))) if vw else None
    return tuple(bits if bits is not None and bool(bits.any()) else None for bits in (free, unloaded))


def _phonon_stationarity(out, batch, cfg, masks, *, weighted=True):
    """Equal weight per crystal. Use ionic forces and per-atom strain work.

    Projected virial / N (eV per atom) is intensive in every periodic rank
    and independent of transverse vacuum. A separate switch allows fixed-cell
    relaxations to constrain ions only. Neither term creates reference data.
    """
    free, unloaded = masks
    terms = {}
    count = batch.ptr[1:]-batch.ptr[:-1]
    if free is not None:
        f = out["forces"]
        mse = scatter_sum(f.square().mean(-1), batch.batch, dim_size=len(count))/count
        if weighted:
            terms["phonon_force_penalty"] = float(cfg.phonon_force_penalty)*mse[free]
        else:
            terms["equilibrium_force_rms"] = mse[free].sqrt()
    if unloaded is not None:
        geom = PeriodicGeometry.from_batch(batch)
        d = geom.dimension
        stress = torch.zeros_like(geom.parallel)
        for rank, key in enumerate(("stress_wire", "stress_sheet", "stress"), 1):
            sigma = out[key]
            if rank == 2:
                sigma = sigma/_L1_EV_PER_ANGSTROM2_TO_N_PER_M
            stress = torch.where((d == rank)[:, None, None], sigma, stress)
        work = (geom.parallel @ stress @ geom.parallel)*(geom.measure()/count)[:, None, None]
        dim = d*(d+1)//2
        mse = work[unloaded].square().sum((-1, -2))/dim[unloaded]
        if weighted:
            terms["phonon_virial_penalty"] = float(cfg.phonon_virial_penalty)*mse
        else:
            terms["equilibrium_virial_rms"] = mse.sqrt()
    return terms


@torch.no_grad()
def _equilibrium_metrics(out, batch, cfg, masks):
    """Measure stationarity before any local relaxation, independently of loss weights.

    A relaxed-cell tangent evaluated at a nearby minimum says nothing about
    residual forces at the input geometry. Average the individual cell RMS
    values, keeping these constraints separate from observed force/stress MAEs.
    """
    if all(mask is None for mask in masks):
        return {}
    terms = _phonon_stationarity(out, batch, cfg, masks, weighted=False)
    return {name: (float(v.sum()), v.numel()) for name, v in terms.items()}


def _stratified_q_indices(q, support, count, cell, periodic, generator):
    """One random origin on a periodic, uniformly weighted set of labels.

    Sort by traces of Bloch phases on complete short lattice shells. This
    keeps symmetry-related momenta close without identifying any two
    measurements, assuming time reversal, or using a frequency as a label
    for the sampler. A tie is *not* proof of a common crystal star.
    A uniform circular offset gives every point probability count/n.
    """
    ids = np.flatnonzero(support)
    n = len(ids)
    if n <= count:
        return ids
    if count < 2 or not np.any(periodic):
        return np.sort(generator.choice(ids, count, replace=False))
    from ase.geometry import minkowski_reduce
    flags = np.asarray(periodic, bool)
    reduced, transform = minkowski_reduce(np.asarray(cell, float).reshape(3, 3), pbc=flags)
    # The shortest shells suffice for stratification. Even in an accidental
    # degeneracy, never merge weights, omit a q, or count a missing label.
    d = int(flags.sum())
    images = np.asarray(list(itertools.product((-1, 0, 1), repeat=d)), dtype=int)
    images = images[np.any(images != 0, axis=1)]
    d2 = np.sum((images @ np.asarray(reduced)[flags])**2, axis=-1)
    scale = max(float(d2.min()), 1.e-12)
    shell, index = np.unique(np.round(d2/scale, 6), return_inverse=True)
    phase = 2.*math.pi*(np.asarray(q)[ids] @ (images @ transform[flags]).T)
    char = np.round(np.cos(phase) @ np.eye(len(shell))[index], 6)
    order = np.lexsort((generator.permutation(n), *char.T[::-1]))
    walk = (generator.integers(n) + (np.arange(count)*n)//count) % n
    return np.sort(ids[order[walk]])


def _epc_training_view(batch, cfg, epoch, step, schedule):
    """Construct one reproducible optimizer view without altering the dataset.

    The q axis is thinned only for local observations. A linewidth is
    already an integral over the supplied mesh, and retains all its q's.
    """
    records = _quantum_records(batch)
    if not records or not any(r.epc for r in records):
        return batch
    warm, count, interval = schedule
    b = copy.copy(batch)
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed) % 2**32, int(epoch), int(step)]))
    b.epc_probe_seed = int(rng.integers(2**31-1))
    active = epoch > warm and _quantum_weight(cfg, "w_epc") > 0.
    if not active and cfg.mode == "joint" and getattr(cfg, "w_phonon_trace", 0.) > 0.:
        # The PES objective needs neither the band warmup nor the EPC socket.
        b._trace_records = records
    b.epc_anchor = bool(active and interval and _quantum_weight(cfg, "w_epc_gamma") and
                        (int(epoch)-warm-1 + int(step)-1) % interval == 0)
    selected, short, need_born = [], [], False
    independent = {}
    cells = axes = None
    periodic = batch.pbc.reshape(-1, 3).any(-1).detach().cpu().tolist()
    for i, r in enumerate(records):
        if not r.epc:
            selected.append(r)
            continue
        if not active:
            selected.append(replace(r, targets={k:v for k, v in r.targets.items()
                                                if k not in _EPC_TARGETS.values()}))
            continue
        linewidth = "electron_linewidth_mev" in r.targets
        pure = (not linewidth and r.epc_range == "short" and "phonon_modes" in r.inputs)
        if pure:
            short.append(i)
        if periodic[i] and not pure and "epc_born_input" not in r.inputs:
            need_born = True
        q = r.inputs.get("q_points")
        if not linewidth and count and q is not None and len(q) > count:
            # Sample only the support of the pointwise observables. A
            # short-range Hessian can have a different mask from |g| or ω.
            # Never rescale an integrated linewidth using a subsampled grid.
            local = (("epc_g_mev", 1), ("phonon_freq_mev", 0))
            support = np.zeros(len(q), dtype=bool)
            for key, axis in local:
                if key in r.targets:
                    bits = r.targets[key][1]
                    support |= bits.any(axis=tuple(j for j in range(bits.ndim) if j != axis))
            if r.dynamical_target is not None and cfg.mode == "joint" and float(cfg.w_dynamical_matrix) > 0.:
                if "phonon_modes" in r.inputs and not np.array_equal(support, r.dynamical_target[1]):
                    # Supplied eigenmodes already decouple the EPC graph from
                    # the PES Hessian. Draw the latter on its own reference
                    # grid. A rare, disjoint force-constant probe must not
                    # consume an EPC slot or vanish on most optimizer steps.
                    independent[i] = r
                else:
                    support |= r.dynamical_target[1]
            candidates = np.flatnonzero(support)
            if not candidates.size:
                selected.append(replace(r, targets={k:v for k, v in r.targets.items()
                                                    if k not in _EPC_TARGETS.values()}, phase_target=None))
                continue
            if ("phonon_freq_mev" in r.targets and "epc_g_mev" not in r.targets
                    and count > 1 and len(candidates) > count and hasattr(batch, "cell")
                    and (r.dynamical_target is None or cfg.mode != "joint" or not cfg.w_dynamical_matrix
                         or np.array_equal(support, r.dynamical_target[1]))):
                if cells is None:
                    cells = _mlx_numpy_of(batch.cell).reshape(-1, 3, 3)
                    axes = _mlx_numpy_of(batch.pbc).astype(bool).reshape(-1, 3)
                ix = _stratified_q_indices(q, support, count, cells[i], axes[i], rng)
            else:
                ix = np.sort(rng.choice(candidates, min(count, len(candidates)), replace=False))
            inp = dict(r.inputs)
            for key in ("q_points", "phonon_modes", "phonon_freq_mev", "epc_mode_groups"):
                if key in inp:
                    inp[key] = np.take(inp[key], ix, axis=0)
            if "epc_final_groups" in inp:
                inp["epc_final_groups"] = np.take(inp["epc_final_groups"], ix, axis=1)
            # No global integrals enter a pointwise subsampled loss.
            inp.pop("q_weights", None)
            targets = dict(r.targets)
            for key, axis in local:
                if key in targets:
                    values, bits = targets.pop(key)
                    keep = np.take(bits, ix, axis=axis)
                    if keep.any():
                        targets[key] = (np.take(values, ix, axis=axis), keep)
            phase = r.phase_target if "epc_g_mev" in targets else None
            if phase is not None:
                phase = tuple(np.take(a, ix, axis=1) for a in phase)
            dyn = r.dynamical_target
            if dyn is not None:
                # A sparse DFPT operator must get its own draw if a
                # uniformly sampled EPC tile has no such q. Conditional
                # on a hit the selected labelled slots are exchangeable,
                # so reuse one of them. On a miss defer the single extra
                # HVP block until after dynamical_sample_fraction acts.
                if dyn[1][ix].any():
                    dyn = (dyn[0][ix], dyn[1][ix], dyn[2])
                else:
                    if cfg.mode == "joint" and cfg.w_dynamical_matrix > 0. and dyn[1].any():
                        independent[i] = r
                    dyn = None
            force = None if phase is None or r.force_purity is None else np.take(r.force_purity, ix, axis=1)
            r = replace(r, inputs=inp, targets=targets, phase_target=phase, dynamical_target=dyn, force_purity=force)
        selected.append(r)
    b.quantum_record = selected
    if independent:
        b._independent_dynamical = independent
    b._epc_no_born = not need_born
    b._epc_short_rows = tuple(short)
    b._epc_label_outputs = True
    return b


def _quantum_weight(cfg, name):
    weight = getattr(cfg, name, None)
    if weight is None:
        return 1.
    if not math.isfinite(float(weight)) or float(weight) < 0.:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(weight)


def _quantum_select_columns(key, value, inputs):
    if key == "eigenvalues_k":
        fields = ((1, "band_indices"),)
    elif key == "g_mnnu_sq":
        fields = ((2, "epc_final_bands"), (3, "epc_initial_bands"))
    elif key == "electron_linewidth":
        fields = ((value.ndim-1, "epc_initial_bands"),)
    else:
        return value
    for dim, name in fields:
        if name in inputs:
            value = value.index_select(dim, torch.as_tensor(inputs[name], dtype=torch.long, device=value.device))
    return value


def _quantum_block_rows(out, batch, g, record, name):
    index = out["band_block_index"]
    begin, end = (int(x) for x in batch.ptr[g:g+2])
    ids = torch.where((index[:, 0] >= begin) & (index[:, 0] < end))[0]
    request = record.block_index.get(name)
    if request is None:
        return ids
    if request.ndim != 2 or request.shape[1] != 5 or not np.equal(request, request.round()).all():
        raise ValueError("block_index must list integer (src,dst,Rx,Ry,Rz)")
    rows = index[ids].detach().cpu().numpy()
    rows[:, :2] -= begin
    lookup = {tuple(row): j for j, row in enumerate(rows)}
    try:
        gather = [lookup[tuple(row)] for row in request]
    except KeyError as exc:
        raise ValueError(f"Labelled hopping {exc.args[0]} missing from band_cutoff graph") from exc
    if len(set(gather)) != len(gather):
        raise ValueError("Duplicate CSR image block")
    return ids[torch.tensor(gather, device=ids.device)]


def _band_resolvent_measure(ref, mask, inputs):
    """Normalized spectral weight of the measured resolvent at mu+i*gamma.

    Use the RMS intra-band dispersion as the resolution, with the nominal
    spectral loss scale as a floor. This is an integration measure for a
    second view of the same labels, not a temperature, lifetime or DOS.
    Derive all weights from observed data before stochastic k selection.
    """
    mu = inputs.get("fermi_ev")
    if mu is None or not np.any(mask):
        return None
    if "_k_resolvent" in inputs:
        return inputs["_k_resolvent"]
    delta = np.where(mask, np.asarray(ref, float)-float(mu), 0.)
    count = np.sum(mask, axis=0)
    centre = delta.sum(axis=0)/np.maximum(count, 1)
    scale = VALIDATION_MAE_SCALES["band_eigenvalues_ev"]
    width2 = scale**2+np.sum(np.where(mask, (delta-centre)**2, 0.))/count.sum()
    measure = mask/(width2+delta*delta)
    return measure/measure.sum()


def _band_resolvent_term(delta, measure, xp):
    error = xp.where(measure > 0., delta, xp.zeros_like(delta))
    return (_huber_elements(error, 1., xp)*measure).sum()


def _band_spectral_distance(delta, mask, xp, *, inclusion=None):
    """Mean of component Huber and Huber on the RMS of each k spectrum.

    For ordered equal-weight levels the latter is the 1D quadratic
    transport distance. Its gradient distinguishes a remote misplaced
    manifold from small errors even after the scalar Huber saturates.
    The component term retains resolution near the edges. Both terms
    have identical local curvature and bounded influence per k point.
    """
    clean = xp.where(mask, delta, xp.zeros_like(delta))
    counts = _bsum(mask, -1, xp)
    counts = counts.to(clean.dtype) if xp is torch else counts.astype(clean.dtype)
    ones = xp.ones_like(counts)
    n = xp.maximum(counts, ones)
    ms = _bsum(clean*clean, -1, xp)/n
    # Safe at zero. In particular d sqrt(0) is never evaluated by either VJP.
    radial = xp.where(ms <= 1., .5*ms, xp.sqrt(xp.maximum(ms, ones))-.5)
    scalar = _bsum(_huber_elements(clean, 1., xp), -1, xp)
    w = ones if inclusion is None else inclusion
    denom = (w*counts).sum()
    return .5*(w*(scalar+counts*radial)).sum()/xp.where(denom > 0., denom, xp.ones_like(denom))


def _dispersion_profiles(pred, target, mask, xp, *, inclusion=None):
    """Power and cross-power about each observed ordered level's own k/q mean.

    Each column can have a different observed mesh. A single point has no
    identifiable dispersion. Subsampled band views always have complete
    columns; use the same inverse-inclusion measure for all three moments.
    """
    if inclusion is None:
        zero = xp.zeros_like(pred)
        weight = xp.where(mask, xp.ones_like(pred), zero)
        count = _bsum(weight, 0, xp)
        weight = weight * (count > 1)
        divisor = xp.maximum(count, xp.ones_like(count))
        size = weight.sum()
        weight_sum = xp.maximum(size, xp.ones_like(size))

        # Start at an observed level so even a large flat offset centers
        # to exactly zero. Columns without a pair already have weight zero.
        if xp is torch:
            start = weight.argmax(dim=0)
            columns = torch.arange(pred.shape[1], device=pred.device)
        else:
            start, columns = xp.argmax(weight, axis=0), xp.arange(pred.shape[1])
        def center(v):
            clean = xp.where(mask, v, zero)
            rel = xp.where(mask, clean-clean[start, columns], zero)
            return rel - _bsum(rel, 0, xp)/divisor
        a, b = center(pred), center(target)
        weight = weight/weight_sum
    else:
        # Supplied only by _band_training_view after valid.all().
        weight = inclusion[:, None]/inclusion.sum()
        a, b = pred-pred[:1], target-target[:1]
        a = a - _bsum(weight*a, 0, xp)
        b = b - _bsum(weight*b, 0, xp)
        weight = weight/pred.shape[1]
    return a, b, weight


def _dispersion_moments(pred, target, mask, xp, *, inclusion=None):
    a, b, weight = _dispersion_profiles(pred, target, mask, xp, inclusion=inclusion)
    return (weight*(a*a)).sum(), (weight*(b*b)).sum(), (weight*((a-b)**2)).sum()


def _band_dispersion_alignment(pred, target, mask, scale, xp, *, inclusion=None):
    """Robust distance between the two *centered* dispersion profiles.

    A ratio with predicted power in the denominator gives a nonzero
    preferred bandwidth at arbitrarily small positive correlation. Use
    only the observed power to set a Charbonnier scale. The objective is
    convex in the centered prediction and has no such amplitude bias.
    The rationalized form has unit value in units of sqrt(B+s²)/s at
    D=B+s², no cancellation near equality, and bounded radial gradient.
    """
    if pred.shape[0] < 2:
        return 0.
    _, b, d = _dispersion_moments(pred, target, mask, xp, inclusion=inclusion)
    c = scale*scale+b
    return (math.sqrt(2.)+1.)*d/(scale*(xp.sqrt(c+d)+xp.sqrt(c)))


def _band_centered_term(delta, mask, xp):
    """Unthinned band loss. Never average padded columns or masked k points."""
    counts = _bsum(mask, 0, xp)
    if xp is not torch:
        # Keep MLX on the current stream, with no host reduction of a mask.
        counts = counts.astype(delta.dtype)
    centered = delta - _bsum(delta, 0, xp)/xp.maximum(counts, xp.ones_like(counts))
    valid = mask & (counts > 1)
    dispersion = _huber_elements(xp.where(valid, centered, xp.zeros_like(delta)), 1., xp).sum()
    denom = xp.where(counts > 1, counts, xp.zeros_like(counts)).sum()
    return dispersion/xp.maximum(denom, xp.ones_like(denom))


@functools.lru_cache(maxsize=64)
def _band_mesh_edges(keys, lattice, periodic):
    """Four nearest reciprocal neighbours, including ties, in physical units.

    Use a reduced reciprocal lattice so a shear or an equivalent cell
    choice does not determine which points are connected. Every observed
    spectrum keeps its absolute loss. Duplicated coordinates are excluded
    from this extra term rather than assigning them a singular velocity.
    """
    from ase.geometry import minkowski_reduce
    from scipy.spatial import cKDTree
    flags = np.asarray(periodic, bool)
    grid = np.frombuffer(keys, dtype=np.int64).reshape(-1, 3)
    unique, ids, counts = np.unique(grid, axis=0, return_index=True, return_counts=True)
    unique, ids = unique[counts == 1], ids[counts == 1]
    if len(ids) < 2:
        return None
    rec = _epc_reciprocal(np.asarray(lattice).reshape(3,3), flags)
    basis, transform = minkowski_reduce(rec, pbc=flags)
    frac = (unique*1.e-12 @ np.linalg.inv(transform))[:, flags]
    x = (frac-np.floor(frac)) @ basis[flags]
    images = np.asarray(list(itertools.product((-1., 0., 1.), repeat=int(flags.sum()))))
    coords = (x[None]+(images @ basis[flags])[:, None]).reshape(-1, 3)
    tree = cKDTree(coords)
    dist, _ = tree.query(x, k=min(5, len(ids)))
    # Edges can join different path segments only when close in the
    # physical metric. A remote singleton cannot stretch the mesh.
    step = float(np.median(dist[:,1]))
    if step < 1.e-10:
        return None
    radius = np.minimum(2.5*step, dist[:, -1])*(1.+1.e-9)
    adj = tree.query_ball_point(x, r=radius)
    i = np.repeat(np.arange(len(ids)), [len(a) for a in adj])
    neighbors = np.concatenate(adj).astype(np.int64)
    j = neighbors % len(ids)
    valid = (i != j) & (np.linalg.norm(x[i]-coords[neighbors], axis=1) > 1.e-10)
    if not valid.any():
        return None
    pairs = np.unique(np.sort(np.stack((i[valid], j[valid]), 1), axis=1), axis=0)
    return tuple(ids[pairs.T])


def _band_change_plan(points, bits, cell, pbc, like, xp, *, sample=None):
    """Build the geometry on the original mesh, including for sampled losses."""
    if sample is not None:
        points, take, fixed = sample
    if points is None or len(points) < 2:
        return None
    periodic = tuple(map(bool, _mlx_numpy_of(pbc).reshape(3)))
    if not any(periodic):
        return None
    observed = np.flatnonzero(np.any(bits, axis=1)) if sample is None else np.arange(len(points))
    if len(observed) < 2:
        return None
    grid = np.asarray(points, np.float64)[observed]
    keys = np.rint(np.remainder(grid, 1.)*1.e12).astype(np.int64) % 10**12
    lattice = tuple(map(float, _mlx_numpy_of(cell).reshape(9)))
    plan = _band_mesh_edges if len(grid) <= 4096 else _band_mesh_edges.__wrapped__
    pair = plan(keys.tobytes(), lattice, periodic)
    if pair is None:
        return None
    x, y = observed[pair[0]], observed[pair[1]]
    if sample is not None:
        # Endpoints and extremes are certain. A random/random pair is
        # sampled *without replacement*, so 1/(p_i p_j) would be biased.
        total = len(x)*bits.shape[1]
        rem = len(fixed)-int(fixed.sum())
        draws = len(take)-int(fixed.sum())
        if draws < 2:
            return None  # No unbiased pair estimator with a single random draw.
        index = np.full(len(points), -1, dtype=np.int64)
        index[take] = np.arange(len(take))
        valid = (index[x]>=0) & (index[y]>=0)
        if not valid.any():
            return None
        x, y = x[valid], y[valid]
        degree = (~fixed[x]).astype(int) + (~fixed[y]).astype(int)
        inv = np.array([1., rem/draws, rem*(rem-1)/(draws*(draws-1))])
        weights = _barray((inv[degree]/total)[:,None], like, xp)
        return _bindex(index[x],like,xp), _bindex(index[y],like,xp), weights
    mask = bits[x] & bits[y]
    n = int(np.count_nonzero(mask))
    if not n:
        return None
    return _bindex(x,like,xp), _bindex(y,like,xp), _barray(mask.astype(float)/n,like,xp)


def _band_change_term(delta, plan, xp):
    """Huber loss of measured energy changes, invariant to a constant zero per band."""
    if plan is None:
        return 0.
    i, j, weights = plan
    return .65*(_huber_elements(delta[i]-delta[j], 1., xp)*weights).sum()


def _frontier_shape(delta, observed, inputs, xp, *, inclusion=None):
    """Excitation profile at fixed filling. Neither an absolute energy nor a path minimum.

    The vertical electron-hole cost at EVERY measured momentum has its
    own slope. The difference cancels any common potential shift at k.
    Never create a fictitious frontier across holes in a labelled window.
    """
    occupied = inputs.get("n_occupied")
    if not occupied or len(delta) < 2:
        return 0.
    cols = np.asarray(inputs.get("band_indices", np.arange(delta.shape[1])))
    ids = [np.flatnonzero(cols == int(occupied) + offset) for offset in (-1, 0)]
    if any(len(x) != 1 for x in ids):
        return 0.
    lo, hi = (int(x[0]) for x in ids)
    mask = observed[:, lo] & observed[:, hi]
    pair = delta[:, hi]-delta[:, lo]
    weight = xp.where(mask, xp.ones_like(pair), xp.zeros_like(pair))
    if inclusion is not None:
        weight = weight*inclusion
    mass = weight.sum()
    return (_huber_elements(.5*pair, .5, xp)*weight).sum()/xp.where(mass > 0., mass, xp.ones_like(mass))


def _band_edge_balance(observed):
    # An indirect and a vertical extremum of the same measured bands
    # share a budget. Preserve the scale for labels without a spectrum.
    return math.sqrt(2./max(2, int(np.count_nonzero(np.any(observed, axis=0)))))


def _band_fermi_reference(record):
    """A gap fixes an interval for the chemical potential, not its midpoint.

    Use this inequality only when the data actually certify both occupied
    and empty edges, a positive insulating gap and a compatible reference.
    A metallic, doped, unaligned or partially observed window is left alone.
    """
    mu = record.inputs.get("fermi_ev")
    occ = record.inputs.get("n_occupied")
    spec = record.targets.get("band_eigenvalues_ev")
    gap = record.targets.get("band_gap_ev")
    if mu is None or not occ or spec is None or gap is None:
        return None
    if not np.any(gap[1]) or float(np.asarray(gap[0]).item()) <= 0.:
        return None
    energy, observed = spec
    ids = np.asarray(record.inputs.get("band_indices", np.arange(energy.shape[1])))
    edges = [np.flatnonzero(ids == level) for level in (occ-1, occ)]
    if any(len(ix) != 1 or not np.all(observed[:, ix[0]]) for ix in edges):
        return None
    v, c = (energy[:, ix[0]] for ix in edges)
    mu = float(np.asarray(mu).item())
    return mu if v.max() < mu < c.min() else None


def _band_fermi_penalty(vbm, cbm, mu, scale, xp):
    """One-sided Huber penalties on the two contacts, in the spectral energy unit."""
    outside = _bstack((vbm-mu, mu-cbm), 0, xp)/scale
    return _huber_elements(xp.maximum(outside, xp.zeros_like(outside)), 1., xp).sum()
