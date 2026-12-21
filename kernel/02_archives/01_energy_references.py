

def fit_atomic_energies_from_hdf5_plan(
    plan: HDF5StreamPlan, zs: Sequence[int]
) -> np.ndarray:
    """Fit a bounded-memory ridge reference model from canonical HDF5."""
    z_to_col = {int(z): index for index, z in enumerate(zs)}
    energy_mask = plan.label_masks.get("energy")
    if energy_mask is None:
        raise ValueError("Cannot fit atomic energies: dataset has no energy mask")
    normal = np.zeros((len(zs), len(zs)), dtype=np.float64)
    rhs = np.zeros((len(zs),), dtype=np.float64)
    ratio_chunks: List[np.ndarray] = []
    ratio_buffer: List[float] = []
    with h5py.File(plan.path, "r") as handle:
        structures = handle["structures"]
        energies = handle["labels/energy"]
        for raw_index in plan.train_indices:
            index = int(raw_index)
            if not bool(energy_mask[index]):
                continue
            energy = float(energies[index])
            if not math.isfinite(energy):
                continue
            start, end = int(plan.atom_ptr[index]), int(plan.atom_ptr[index + 1])
            numbers = np.asarray(
                structures["atomic_numbers"][start:end], dtype=int
            )
            counts = np.zeros((len(zs),), dtype=np.float64)
            for number in numbers:
                counts[z_to_col[int(number)]] += 1.0
            normal += np.outer(counts, counts)
            rhs += counts * energy
            ratio_buffer.append(energy / max(1, len(numbers)))
            if len(ratio_buffer) >= 65536:
                ratio_chunks.append(np.asarray(ratio_buffer, dtype=np.float64))
                ratio_buffer.clear()
    if ratio_buffer:
        ratio_chunks.append(np.asarray(ratio_buffer, dtype=np.float64))
    if not ratio_chunks:
        raise ValueError("Cannot fit atomic energies: empty dataset")
    largest_singular = math.sqrt(
        max(0.0, float(np.linalg.eigvalsh(normal)[-1]))
    )
    ridge_root = max(1e-12, 1e-3 * largest_singular)
    ridge = ridge_root * ridge_root
    prior = float(np.median(np.concatenate(ratio_chunks)))
    system = normal + ridge * np.eye(len(zs), dtype=np.float64)
    target = rhs + ridge * np.full(len(zs), prior, dtype=np.float64)
    solution = np.linalg.solve(system, target)
    if not np.isfinite(solution).all():
        raise FloatingPointError("Atomic reference-energy fit produced non-finite values")
    return np.asarray(solution, dtype=float).reshape(-1)


def _hdf5_element_count_blocks(archive, plan, indices, elements):
    """Yield composition counts from contiguous HDF5 reads in bounded blocks."""
    numbers = archive["structures/atomic_numbers"]
    columns = np.full(119, -1, dtype=np.int64)
    columns[np.asarray(elements, dtype=np.int64)] = np.arange(len(elements))
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    for block in np.split(indices, np.flatnonzero(np.diff(indices // 4096)) + 1):
        if not block.size:
            continue
        start, stop = int(block[0]), int(block[-1]) + 1
        ptr = plan.atom_ptr[start:stop + 1]
        sizes = np.diff(ptr)
        atoms = columns[numbers[ptr[0]:ptr[-1]]]
        if np.any(atoms < 0):
            raise ValueError("Energy-reference fit found an element outside the model table")
        row_ids = np.repeat(np.arange(stop - start), sizes)
        counts = np.bincount(row_ids * len(elements) + atoms,
                             minlength=(stop - start) * len(elements)).reshape(-1, len(elements))
        yield block, counts[block - start], start, stop


def _solve_reference_offset_table(normal, rhs, sum_residual, samples, elements, baseline, names, log):
    """Hierarchical shrinkage solver for per-reference elemental energy offsets.

    First estimates each reference's global per-atom energy shift relative to the
    shared elemental baseline (stable even for 1-sample sources), then solves
    for adaptively regularized elemental residuals around that shifted baseline.
    Stores ``"__default_shift__"`` so elements unseen in a source's training split
    still inherit that reference's global energy zero rather than an unshifted prior.
    """
    result = {}
    for i in sorted(samples):
        name = str(names[i])
        n_samp = int(samples[i])
        active = np.diag(normal[i]) > 0.0
        n_active = int(active.sum())
        log(f"[{_now()}] Energy reference {name!r}: fit samples={n_samp}, "
            f"covered elements={n_active}")
        if not name or n_samp < 1 or n_active == 0:
            continue
        delta_global = float(sum_residual[i]) / float(n_samp)
        shifted_base = baseline + delta_global
        gram = normal[i][np.ix_(active, active)]
        base_active = shifted_base[active]
        if n_samp == 1:
            delta = np.zeros(n_active, dtype=np.float64)
        else:
            diag = np.diag(gram)
            if n_samp >= 2 * n_active:
                # Well-determined multi-element source: small ridge resolves
                # collinear stoichiometries toward the source's global shift.
                ridge = 1e-6 * max(1.0, float(np.max(diag)))
            else:
                # Underdetermined / small source: shrink elemental residuals
                # smoothly toward the global per-atom shift to prevent overfitting.
                ridge = max(0.05, (float(n_active) / float(n_samp)) * max(0.05, float(np.mean(diag))))
            delta = np.linalg.solve(
                gram + ridge * np.eye(n_active, dtype=np.float64),
                rhs[i][active] - gram @ base_active,
            )
        entry = {str(z): float(value) for z, value in zip(np.asarray(elements)[active], base_active + delta)}
        entry["__default_shift__"] = float(delta_global)
        result[name] = entry
    return result


def _fit_hdf5_reference_offsets(plan, elements, prior, *, validation_indices=None, log=print):
    """Fit independent elemental offsets using only the training rows of the plan.

    Returns ``{}`` on single-reference datasets (fewer than two distinct
    ``energy_reference`` labels among energy-labeled training structures).
    """
    references = plan.metadata_values.get("energy_reference")
    mask = plan.label_masks.get("energy")
    if references is None or mask is None:
        return {}
    mask = np.asarray(mask, dtype=bool)
    names, reference_ids = np.unique(np.asarray(references, dtype=str), return_inverse=True)
    train = np.asarray(plan.train_indices, dtype=np.int64)
    validation = np.asarray(plan.val_indices if validation_indices is None else validation_indices,
                            dtype=np.int64)
    train = train[mask[train]]
    validation = validation[mask[validation]]
    if train.size == 0:
        return {}
    train_reference_ids = np.unique(reference_ids[train])
    unique_refs = {str(names[i]).strip() for i in train_reference_ids}
    if len(unique_refs) < 2:
        return {}
    width = len(elements)
    normal = {int(i): np.zeros((width, width), dtype=np.float64) for i in train_reference_ids}
    rhs = {int(i): np.zeros(width, dtype=np.float64) for i in train_reference_ids}
    sum_residual = {int(i): 0.0 for i in train_reference_ids}
    samples = {int(i): 0 for i in train_reference_ids}
    baseline = np.asarray(prior, dtype=np.float64)
    with h5py.File(plan.path, "r") as archive:
        energies = archive["labels/energy"]
        for rows, counts, start, stop in _hdf5_element_count_blocks(archive, plan, train, elements):
            # Read a contiguous span for HDF5 efficiency, then use only selected training targets.
            targets = energies[start:stop][rows - start]
            sizes = counts.sum(axis=1)
            ids = reference_ids[rows]
            valid = np.isfinite(targets) & (sizes > 0)
            for i in np.unique(ids[valid]):
                idx = int(i)
                if not names[idx]:
                    continue
                use = valid & (ids == idx)
                a = counts[use] / sizes[use, None]
                y = targets[use] / sizes[use]
                normal[idx] += a.T @ a
                rhs[idx] += a.T @ y
                sum_residual[idx] += float(np.sum(y - a @ baseline))
                samples[idx] += int(use.sum())
        result = _solve_reference_offset_table(
            normal, rhs, sum_residual, samples, elements, baseline, names, log
        )
        val_elements: Dict[int, set] = {}
        for rows, counts, _, _ in _hdf5_element_count_blocks(archive, plan, validation, elements):
            ids = reference_ids[rows]
            for i in np.unique(ids):
                seen = np.flatnonzero(counts[ids == i].any(axis=0))
                val_elements.setdefault(int(i), set()).update(str(elements[j]) for j in seen)
        for i, observed in sorted(val_elements.items()):
            name = str(names[i])
            fitted_keys = {k for k in result.get(name, {}) if k != "__default_shift__"}
            missing = sorted(observed - fitted_keys, key=int)
            if missing and name:
                fallback = ("shared baseline + global reference shift"
                            if name in result else "shared baseline")
                log(f"[{_now()}] WARN: Validation energy reference {name!r} has no element-specific "
                    f"offset for Z={missing}; those elements use the {fallback}.")
    return result


def _fit_config_reference_offsets(train_cfgs, elements, prior, *, log=print):
    """Fit multi-reference elemental offsets for materialized (non-HDF5) datasets."""
    if not train_cfgs:
        return {}
    ref_list = []
    usable = []
    for cfg in train_cfgs:
        if "energy" not in cfg.properties or float(cfg.property_weights.get("energy", 1.0)) <= 0.0:
            continue
        energy = float(cfg.properties["energy"])
        if not math.isfinite(energy) or len(cfg.atomic_numbers) == 0:
            continue
        ref = str(cfg.properties.get("energy_reference", "") or "").strip()
        ref_list.append(ref)
        usable.append((cfg, ref, energy))
    if len(set(ref_list)) < 2:
        return {}
    names = sorted(set(ref_list))
    name_to_id = {name: i for i, name in enumerate(names)}
    z_to_col = {int(z): j for j, z in enumerate(elements)}
    width = len(elements)
    normal = {i: np.zeros((width, width), dtype=np.float64) for i in range(len(names))}
    rhs = {i: np.zeros(width, dtype=np.float64) for i in range(len(names))}
    sum_residual = {i: 0.0 for i in range(len(names))}
    samples = {i: 0 for i in range(len(names))}
    baseline = np.asarray(prior, dtype=np.float64)
    for cfg, ref, energy in usable:
        idx = name_to_id[ref]
        if not ref:
            continue
        counts = np.zeros(width, dtype=np.float64)
        for z in cfg.atomic_numbers:
            col = z_to_col.get(int(z), -1)
            if col < 0:
                raise ValueError("Energy-reference fit found an element outside the model table")
            counts[col] += 1.0
        n_atoms = float(counts.sum())
        a = counts / n_atoms
        y = energy / n_atoms
        normal[idx] += np.outer(a, a)
        rhs[idx] += a * y
        sum_residual[idx] += float(y - float(a @ baseline))
        samples[idx] += 1
    return _solve_reference_offset_table(
        normal, rhs, sum_residual, samples, elements, baseline, names, log
    )


def _topology_cache_spec(
    plan: HDF5StreamPlan, cutoff: float
) -> Tuple[Dict[str, Any], np.ndarray]:
    source = Path(plan.path)
    selected = plan.selected_indices
    identity = _source_identity(source)
    if plan.source_identity is not None and plan.source_identity != identity:
        raise ValueError("HDF5 source changed after indexing. Rebuild the split before caching topology.")
    backend = (
        "mace-periodic" if HAS_MACE_NEIGHBORHOOD else "ase-periodic"
    ) + "+exact-nonperiodic-v2"
    spec = {
        "version": HDF5_TOPOLOGY_CACHE_VERSION,
        "source": str(source.resolve()),
        "source_size": int(plan.source_size),
        "source_mtime_ns": int(plan.source_mtime_ns),
        "source_identity": list(identity),
        "selected_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        "selected_count": int(selected.size),
        "cutoff": format(float(cutoff), ".17g"),
        "backend": backend,
    }
    return spec, selected
