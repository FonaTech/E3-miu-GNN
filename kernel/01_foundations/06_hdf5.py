

def iter_hdf5_configurations(
    path: str,
    *,
    split: Optional[str] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
    selected_indices: Optional[Sequence[int]] = None,
) -> Iterable[Configuration]:
    """Yield selected canonical structures while keeping HDF5 arrays on disk."""
    if not HAS_H5PY:
        raise RuntimeError("HDF5 support requires h5py")
    with h5py.File(path, "r") as handle:
        schema = str(handle.attrs.get("schema_version", ""))
        if schema not in {HDF5_SCHEMA_VERSION, COMPOSITE_HDF5_SCHEMA_VERSION}:
            raise ValueError(f"Unsupported HDF5 schema: {schema!r}")
        missing_groups = [
            name for name in HDF5_CANONICAL_ROOT_GROUPS if name not in handle
        ]
        if missing_groups:
            raise ValueError(
                "HDF5 file does not contain a canonical numerical payload: "
                + ", ".join(missing_groups)
            )
        structures, labels, masks, metadata_group = (
            handle["structures"], handle["labels"], handle["masks"], handle["metadata"]
        )
        wavefunction_dim = _wavefunction_dimension_from_hdf5_labels(labels)
        optical_grids = _hdf5_optical_grids(handle)
        component_names = _hdf5_component_axes(handle)
        quantum = _quantum_layout(handle)
        atom_ptr = np.asarray(structures["atom_ptr"], dtype=np.int64)
        split_values = (
            [str(x) for x in metadata_group["split"].asstr()[:]]
            if split is not None else None
        )
        fraction = float(sample_fraction)
        if not (0.0 < fraction <= 1.0):
            raise ValueError("sample_fraction must be in (0, 1]")
        sampled_indices: Optional[set] = None
        if fraction < 1.0:
            group_values = (
                [str(x) for x in metadata_group["group_id"].asstr()[:]]
                if "group_id" in metadata_group
                else [f"structure-{index}" for index in range(len(atom_ptr) - 1)]
            )
            target_structures = max(2, int(round((len(atom_ptr) - 1) * fraction)))
            group_indices: Dict[str, List[int]] = {}
            for index, group in enumerate(group_values):
                group_indices.setdefault(group, []).append(index)
            ranked_groups = sorted(
                group_indices,
                key=lambda group: hashlib.sha256(
                    f"{int(sample_seed)}|{group}".encode("utf-8")
                ).hexdigest(),
            )
            for group, indices in group_indices.items():
                indices.sort(
                    key=lambda index: hashlib.sha256(
                        f"{int(sample_seed)}|{group}|{index}".encode("utf-8")
                    ).hexdigest()
                )
            sampled_indices = set()
            depth = 0
            while len(sampled_indices) < target_structures:
                made_progress = False
                for group in ranked_groups:
                    indices = group_indices[group]
                    if depth >= len(indices):
                        continue
                    sampled_indices.add(indices[depth])
                    made_progress = True
                    if len(sampled_indices) >= target_structures:
                        break
                if not made_progress:
                    break
                depth += 1
        index_filter = (
            None
            if selected_indices is None
            else {int(value) for value in selected_indices}
        )
        def observed_row(name, index):
            if name not in masks:
                return False
            flag = masks[name][index]
            if not np.isfinite(flag).all():
                raise ValueError(f"Nonfinite {name} mask at row {index}")
            return bool(np.any(flag > 0))

        for index in range(len(atom_ptr) - 1):
            if index_filter is not None and index not in index_filter:
                continue
            if split is not None and split_values is not None and split_values[index] != split:
                continue
            if sampled_indices is not None and index not in sampled_indices:
                continue
            start, end = int(atom_ptr[index]), int(atom_ptr[index + 1])
            props: Dict[str, Any] = {}
            if wavefunction_dim > 0:
                props["wavefunction_dim"] = int(wavefunction_dim)
            weights: Dict[str, float] = {}
            for name in HDF5_ALL_STRUCTURE_LABELS:
                if name in _COMPONENT_GRAPH_LABELS:
                    continue
                observed = observed_row(name, index)
                if name in labels and (observed or name in _HDF5_PHYSICAL_INPUTS):
                    value = np.asarray(labels[name][index])
                    if observed or np.isfinite(value).all():
                        props[name] = float(value) if value.shape == () else value
                        weights[name] = float(observed)
            for name in HDF5_ATOM_LABELS:
                observed = observed_row(name, index)
                if name in labels and (observed or name in _HDF5_PHYSICAL_INPUTS):
                    value = np.asarray(labels[name][start:end])
                    if observed or np.isfinite(value).all():
                        props[name] = value
                        weights[name] = float(observed)
            _read_hdf5_electronic_labels(handle, index, props, weights, optical_grids, component_names, quantum)
            for name in HDF5_METADATA_FIELDS:
                if name in metadata_group:
                    props[name] = str(metadata_group[name].asstr()[index])
            yield Configuration(
                atomic_numbers=np.asarray(structures["atomic_numbers"][start:end], dtype=int),
                positions=np.asarray(structures["positions"][start:end], dtype=float),
                properties=props,
                property_weights=weights,
                cell=np.asarray(structures["cell"][index], dtype=float),
                pbc=tuple(bool(x) for x in structures["pbc"][index]),
                config_type="Default",
                head=str(props.get("method_id", "Default")),
            )


def load_hdf5_configurations(
    path: str,
    *,
    split: Optional[str] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
    selected_indices: Optional[Sequence[int]] = None,
) -> List[Configuration]:
    """Materialize a selected canonical subset for graph construction/training."""
    return list(
        iter_hdf5_configurations(
            path,
            split=split,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            selected_indices=selected_indices,
        )
    )


def _stat_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _source_identity(path):
    return _stat_identity(os.stat(path))


def _source_key(path):
    resolved = str(Path(path).expanduser().resolve())
    return resolved, _source_identity(resolved)


def _stream_key(path, cfg, fraction):
    return ("hdf5_stream_plan", _source_key(path), float(cfg.val_fraction), int(cfg.seed), float(fraction))


def _frame_key(path, cfg, role, fraction, seed):
    # Custom readers can combine multiple files or generate records in memory.
    if dataset_adapter(path).storage == "records":
        return None
    return ("frames", _source_key(path), role, repr(cfg.keys), float(fraction), int(seed))


def _graph_key(sources, cfg, zs, cutoff):
    # Group IDs can legitimately coincide across files or perturbed replicas.
    if not sources or None in sources:
        return None
    return ("graphs", tuple(sources), int(cfg.seed), float(cfg.val_fraction),
            tuple(map(int, zs)), float(cutoff), torch.get_default_dtype())


HDF5_TOPOLOGY_CACHE_VERSION = "e3mu-topology-cache-v5-shift-dictionary"


def _compact_unsigned_dtype_for_upper_bound(upper_bound: int) -> np.dtype:
    """Return an unsigned dtype that safely represents a declared upper bound."""
    maximum = max(0, int(upper_bound))
    if maximum <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if maximum <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if maximum <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    if maximum <= np.iinfo(np.uint64).max:
        return np.dtype(np.uint64)
    raise OverflowError(f"Cannot represent upper bound {maximum} with uint64")


def _encode_bitwise_shift_dictionary(
    shifts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode nonzero float64 shift rows without changing their bit patterns."""
    exact = np.ascontiguousarray(shifts, dtype=np.float64).reshape(-1, 3)
    bits = exact.view(np.uint64).reshape(-1, 3)
    # An all-positive-zero row needs no stored value. Any other bit pattern,
    # including signed zero or a non-canonical NaN payload, is retained.
    local_indices = np.flatnonzero(np.any(bits != 0, axis=1))
    if local_indices.size == 0:
        return (
            np.empty((0,), dtype=np.uint64),
            np.empty((0,), dtype=np.uint64),
            np.empty((0, 3), dtype=np.float64),
        )
    unique_bits, codes = np.unique(
        bits[local_indices], axis=0, return_inverse=True
    )
    dictionary = (
        np.ascontiguousarray(unique_bits)
        .view(np.float64)
        .reshape(-1, 3)
    )
    return (
        local_indices.astype(np.uint64, copy=False),
        np.asarray(codes, dtype=np.uint64),
        dictionary,
    )


@dataclass
class HDF5StreamPlan:
    """Small in-memory index for an otherwise disk-resident canonical corpus."""

    path: str
    atom_ptr: np.ndarray
    group_ids: Tuple[str, ...]
    split_values: Tuple[str, ...]
    metadata_values: Dict[str, Tuple[str, ...]]
    label_masks: Dict[str, np.ndarray]
    train_indices: np.ndarray
    val_indices: np.ndarray
    elements: Tuple[int, ...]
    split_info: Dict[str, Any]
    source_size: int
    source_mtime_ns: int
    label_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    gap_classes: Optional[np.ndarray] = None
    optical_grids: Dict[str, np.ndarray] = field(default_factory=dict)
    component_axes: Optional[Dict[str, str]] = None
    source_identity: Optional[Tuple[int, ...]] = None
    ipa_gap_classes: Optional[np.ndarray] = None

    @property
    def selected_indices(self) -> np.ndarray:
        return np.sort(
            np.concatenate([self.train_indices, self.val_indices]).astype(
                np.int64, copy=False
            )
        )


def _curriculum_role_matches(value: str, mode: str) -> bool:
    """Return whether one canonical record participates in a training stage."""
    normalized = str(value or "all").strip().lower().replace("_", "-")
    selected_mode = str(mode or "joint").strip().lower()
    if normalized in {"", "all", "any", "legacy", "unknown", "mixed"}:
        return True
    tokens = {
        token.strip()
        for token in re.split(r"[,;+|/]", normalized)
        if token.strip()
    }
    aliases = {
        "base": {"base", "foundation", "l1", "ground"},
        "response": {"response", "l2", "l3", "domain", "spin"},
        "joint": {"joint", "mixed", "coupled"},
    }
    if selected_mode == "joint":
        return bool(tokens & (aliases["base"] | aliases["response"] | aliases["joint"]))
    return bool(tokens & aliases.get(selected_mode, {selected_mode}))


def _filter_hdf5_stream_plan_for_mode(
    plan: HDF5StreamPlan, mode: str
) -> HDF5StreamPlan:
    """Select stage-role indices while preserving legacy HDF5 behavior."""
    roles = plan.metadata_values.get("curriculum_role")
    if roles is None or not any(str(value).strip() for value in roles):
        return plan
    train = np.asarray(
        [
            int(index)
            for index in plan.train_indices
            if _curriculum_role_matches(roles[int(index)], mode)
        ],
        dtype=np.int64,
    )
    val = np.asarray(
        [
            int(index)
            for index in plan.val_indices
            if _curriculum_role_matches(roles[int(index)], mode)
        ],
        dtype=np.int64,
    )
    if train.size == 0 or val.size == 0:
        raise ValueError(
            f"Canonical curriculum role filter for mode={mode!r} produced "
            f"train={train.size}, val={val.size}."
        )
    # In Response mode, optical/spectral rows are often exclusively gapped
    # semiconductors. If one band-gap class (zero=1 or positive=2) is missing
    # from the role-filtered split while present in the full split, supplement
    # a deterministic balanced slice of gap-labeled rows from the missing class
    # so the metal/insulator classifier can train and validate cleanly.
    supplemented_gap = {}
    if str(mode).strip().lower() == "response" and plan.gap_classes is not None:
        gap_cls = np.asarray(plan.gap_classes, dtype=np.int32)
        def _balance_gap_split(selected: np.ndarray, full_pool: np.ndarray, tag: str) -> np.ndarray:
            sel_cls = gap_cls[selected]
            n_zero = int((sel_cls == 1).sum())
            n_pos = int((sel_cls == 2).sum())
            if (n_zero > 0) == (n_pos > 0):
                return selected
            missing_class = 1 if n_zero == 0 else 2
            present_count = n_pos if missing_class == 1 else n_zero
            pool_arr = np.asarray(full_pool, dtype=np.int64)
            candidates = pool_arr[(gap_cls[pool_arr] == missing_class) & ~np.isin(pool_arr, selected)]
            if candidates.size == 0:
                return selected
            take = min(int(candidates.size), max(64, int(present_count)))
            ranked = np.asarray(
                sorted(
                    candidates.tolist(),
                    key=lambda idx: hashlib.sha256(
                        f"response_gap_balance|{tag}|{idx}".encode("utf-8")
                    ).hexdigest(),
                ),
                dtype=np.int64,
            )[:take]
            supplemented_gap[tag] = int(ranked.size)
            return np.union1d(selected, ranked).astype(np.int64, copy=False)
        train = _balance_gap_split(train, plan.train_indices, "train")
        val = _balance_gap_split(val, plan.val_indices, "val")
    split_info = dict(plan.split_info)
    split_info.update({
        "curriculum_mode": str(mode),
        "curriculum_filtered": True,
        "train_structures": int(train.size),
        "val_structures": int(val.size),
        "train_groups": len({plan.group_ids[int(index)] for index in train}),
        "val_groups": len({plan.group_ids[int(index)] for index in val}),
        **({"response_gap_balance_added": supplemented_gap} if supplemented_gap else {}),
    })
    return replace(
        plan,
        train_indices=train,
        val_indices=val,
        split_info=split_info,
    )


def _group_stratified_hdf5_sample_indices(
    group_ids: Sequence[str], *, fraction: float, seed: int
) -> np.ndarray:
    """Match canonical group-aware subsetting without materializing structures."""
    count = len(group_ids)
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    if float(fraction) >= 1.0 or count <= 2:
        return np.arange(count, dtype=np.int64)
    target = max(2, int(round(count * float(fraction))))
    group_indices: Dict[str, List[int]] = {}
    for index, group_id in enumerate(group_ids):
        group_indices.setdefault(str(group_id), []).append(index)
    ranked_groups = sorted(
        group_indices,
        key=lambda group: hashlib.sha256(
            f"{int(seed)}|{group}".encode("utf-8")
        ).hexdigest(),
    )
    for group, indices in group_indices.items():
        indices.sort(
            key=lambda index: hashlib.sha256(
                f"{int(seed)}|{group}|{index}".encode("utf-8")
            ).hexdigest()
        )
    selected: List[int] = []
    depth = 0
    while len(selected) < target:
        made_progress = False
        for group in ranked_groups:
            indices = group_indices[group]
            if depth >= len(indices):
                continue
            selected.append(int(indices[depth]))
            made_progress = True
            if len(selected) >= target:
                break
        if not made_progress:
            break
        depth += 1
    return np.asarray(sorted(selected), dtype=np.int64)


def _gap_classes_numpy(target, mask):
    target = np.asarray(target).reshape(-1)
    bits = np.asarray(mask).reshape(-1)
    mask = np.isfinite(bits) & (bits > 0.) & np.isfinite(target)
    # Match the supervised classifier. A positive, unresolved gap is not
    # evidence for a Fermi surface, even in the sampling index.
    return np.where(mask & (target == 0.), 1,
                    np.where(mask & (target > _FUNDAMENTAL_GAP_FLOOR), 2, 0)).astype(np.int32)


def _shared_gap_axis(model, cfg):
    # Tensor identity is lost across the MLX/autograd bridge. Equal initial
    # values also need not imply a shared Jacobian on independent references.
    prior = getattr(getattr(model, "optical", None), "prior", None)
    arch = getattr(model, "cfg", None) or getattr(cfg, "model", None)
    split = (prior.ipa_contrast is not None if hasattr(prior, "ipa_contrast")
             else bool(getattr(arch, "independent_ipa", False)))
    return not split and getattr(arch, "optical_axis_policy", "prior") == "prior"


def _count_gap_axes(principal, ipa, shared):
    """Count the observations actually scored by _stage_b_optical_loss."""
    if ipa is not None and shared and principal is not None:
        ipa = np.where(principal > 0, 0, ipa)
    return tuple(sum(int(np.count_nonzero(x == c)) for x in (principal, ipa) if x is not None)
                 for c in (1, 2))


def _training_gap_counts(plan, rows, shared, mixed=None):
    rows = np.asarray(rows, dtype=np.int64)
    def classes(name, supplement):
        codes = getattr(plan, name, None)
        current = None if codes is None else np.asarray(codes)[rows]
        raw = None if mixed is None else mixed.electronic_priors.get(supplement)
        if raw is None:
            return current
        supplied = _gap_classes_numpy(raw[rows], np.isfinite(raw[rows]))
        return supplied if current is None else np.where(current > 0, current, supplied)
    return _count_gap_axes(classes("gap_classes", "fundamental_gap"),
                           classes("ipa_gap_classes", "ipa_band_gap"), shared)


def _hdf5_optical_grids(handle):
    """Return shared photon grids for dense canonical response labels."""
    result = {}
    for channel in _SUPERVISED_SPECTRA:
        name = f"{channel}_spectrum"
        grid_path = f"grids/{channel}_energy"
        if f"labels/{name}" not in handle or f"masks/{name}" not in handle:
            continue
        if grid_path not in handle:
            mask = handle[f"masks/{name}"]
            for start in range(0, len(mask), 256):
                if np.any(mask[start:start + 256]):
                    raise ValueError(f"Missing photon grid for observed {name}")
            continue
        grid = np.asarray(handle[grid_path][:], dtype=float)
        shape = handle[f"labels/{name}"].shape
        tensor_shape = (3, 3, 3, 2) if channel == "shg" else (3, 3, 2)
        if (grid.ndim != 1 or not grid.size or shape[1:] != (len(grid),) + tensor_shape
                or not np.isfinite(grid).all() or grid[0] < 0. or (np.diff(grid) <= 0).any()):
            raise ValueError(f"Invalid canonical {channel} spectrum or photon grid")
        result[channel] = grid
    return result


def prepare_hdf5_stream_plan(
    path: str,
    *,
    val_fraction: float,
    seed: int,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
    require_train_val: bool = True,
) -> HDF5StreamPlan:
    """Read only canonical indices, masks, and split metadata into memory."""
    if not HAS_H5PY:
        raise RuntimeError("HDF5 streaming requires h5py")
    resolved = str(Path(path).expanduser().resolve())
    source_stat = Path(resolved).stat()
    with h5py.File(resolved, "r") as handle:
        schema = str(handle.attrs.get("schema_version", ""))
        if schema not in {HDF5_SCHEMA_VERSION, COMPOSITE_HDF5_SCHEMA_VERSION}:
            raise ValueError(f"Unsupported HDF5 schema: {schema!r}")
        missing_groups = [
            name for name in HDF5_CANONICAL_ROOT_GROUPS if name not in handle
        ]
        if missing_groups:
            raise ValueError(
                "HDF5 file does not contain a canonical numerical payload: "
                + ", ".join(missing_groups)
            )
        structures = handle["structures"]
        labels = handle["labels"]
        metadata = handle["metadata"]
        masks = handle["masks"]
        _wavefunction_dimension_from_hdf5_labels(labels)
        atom_ptr = np.asarray(structures["atom_ptr"][:], dtype=np.int64)
        n_structures = len(atom_ptr) - 1
        group_ids = tuple(
            str(value) for value in metadata["group_id"].asstr()[:]
        )
        split_values = tuple(
            str(value).strip().lower() for value in metadata["split"].asstr()[:]
        )
        metadata_values = {
            name: tuple(str(value) for value in metadata[name].asstr()[:])
            for name in HDF5_METADATA_FIELDS
            if name in metadata
        }
        if len(group_ids) != n_structures or len(split_values) != n_structures:
            raise ValueError("Canonical metadata length does not match atom_ptr")
        selected = _group_stratified_hdf5_sample_indices(
            group_ids, fraction=float(sample_fraction), seed=int(sample_seed)
        )

        group_indices: Dict[str, List[int]] = {}
        group_split: Dict[str, str] = {}
        for raw_index in selected:
            index = int(raw_index)
            group_id = group_ids[index]
            group_indices.setdefault(group_id, []).append(index)
            split_name = split_values[index]
            if split_name in ("train", "val", "test"):
                previous = group_split.setdefault(group_id, split_name)
                if previous != split_name:
                    raise ValueError(
                        f"group_id {group_id!r} appears in both {previous!r} "
                        f"and {split_name!r}"
                    )

        explicit_train = [group for group, name in group_split.items() if name == "train"]
        explicit_val = [group for group, name in group_split.items() if name == "val"]
        test_groups = {group for group, name in group_split.items() if name == "test"}
        used_explicit = bool(explicit_train and explicit_val)
        if used_explicit:
            train_groups = set(explicit_train)
            val_groups = set(explicit_val)
            train_groups.update(
                set(group_indices) - train_groups - val_groups - test_groups
            )
        else:
            eligible = sorted(
                set(group_indices) - test_groups,
                key=lambda value: hashlib.sha256(
                    f"{int(seed)}|{value}".encode("utf-8")
                ).hexdigest(),
            )
            if len(eligible) <= 1:
                train_groups = set(eligible)
                val_groups = set(eligible)
            else:
                n_val_groups = max(
                    1,
                    min(
                        len(eligible) - 1,
                        int(round(len(eligible) * float(val_fraction))),
                    ),
                )
                val_groups = set(eligible[:n_val_groups])
                train_groups = set(eligible[n_val_groups:])
        train_indices = np.asarray(
            [
                index
                for group in sorted(train_groups)
                for index in group_indices[group]
            ],
            dtype=np.int64,
        )
        val_indices = np.asarray(
            [
                index
                for group in sorted(val_groups)
                for index in group_indices[group]
            ],
            dtype=np.int64,
        )
        if require_train_val and (train_indices.size == 0 or val_indices.size == 0):
            raise ValueError("Grouped split produced an empty training or validation set")

        label_masks = _quantum_support(handle, n_structures)
        for name in itertools.chain(HDF5_ALL_STRUCTURE_LABELS, HDF5_ATOM_LABELS):
            if name in masks and name not in _COMPONENT_GRAPH_LABELS:
                raw = masks[name][:]
                if not np.isfinite(raw).all():
                    raise ValueError(f"Nonfinite mask for {name}")
                label_masks[name] = (raw > 0).reshape(n_structures)
        gap_name = next((name for name in ("band_gap", "optical_gap")
                         if name in labels and name in masks), None)
        gap_classes = None
        if gap_name is not None:
            raw_gap, raw_mask = labels[gap_name][:], masks[gap_name][:]
            mixed_gap = handle.attrs.get("collection") in {_M2D_JOINT_COLLECTION, "mixed-2d-l1-v1"}
            if not np.isfinite(raw_mask).all() or (not mixed_gap and np.any((raw_mask.reshape(raw_gap.shape) > 0) & ~np.isfinite(raw_gap))):
                raise ValueError(f"Nonfinite active {gap_name} label or mask")
            gap_classes = _gap_classes_numpy(raw_gap, raw_mask)
            label_masks["band_gap"] = gap_classes > 0
        ipa_gap_classes = None
        if "ipa_band_gap" in labels and "ipa_band_gap" in masks:
            raw_gap, raw_mask = labels["ipa_band_gap"][:], masks["ipa_band_gap"][:]
            if not np.isfinite(raw_mask).all() or np.any((raw_mask.reshape(raw_gap.shape) > 0) & ~np.isfinite(raw_gap)):
                raise ValueError("Nonfinite active ipa_band_gap label or mask")
            ipa_gap_classes = _gap_classes_numpy(raw_gap, raw_mask)
            label_masks["ipa_band_gap"] = ipa_gap_classes > 0
        optical_grids = _hdf5_optical_grids(handle)
        optical_labels = [channel + "_spectrum" for channel in optical_grids]
        component_axes = _hdf5_component_axes(handle)
        for name, logical in component_axes.items():
            label_masks[logical] = _component_observations(handle, name, n_structures)
        for spectrum in optical_labels:
            label_masks[spectrum] = _observed_rows(masks[spectrum], spectrum, n_structures)
        label_shapes = {
            component_axes.get(name, str(name)): tuple(int(value) for value in labels[name].shape[1:])
            for name in labels
        }
        elements: set = set()
        atomic_numbers_dataset = structures["atomic_numbers"]
        # Match the materialized path's checkpoint element table, including
        # types present only in the held-out test split. Read atomic numbers in
        # bounded contiguous chunks; geometry and labels remain disk-resident.
        element_chunk_atoms = 1_000_000
        for start in range(0, int(atomic_numbers_dataset.shape[0]), element_chunk_atoms):
            end = min(int(atomic_numbers_dataset.shape[0]), start + element_chunk_atoms)
            values = np.asarray(
                atomic_numbers_dataset[start:end], dtype=np.int16
            )
            elements.update(int(value) for value in np.unique(values))

    split_info = {
        "strategy": "metadata" if used_explicit else "stable_group_hash",
        "train_structures": int(train_indices.size),
        "val_structures": int(val_indices.size),
        "test_structures_excluded": int(
            sum(len(group_indices[group]) for group in test_groups)
        ),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": sorted(train_groups & val_groups),
        "streaming": True,
    }
    return HDF5StreamPlan(
        path=resolved,
        atom_ptr=atom_ptr,
        group_ids=group_ids,
        split_values=split_values,
        metadata_values=metadata_values,
        label_masks=label_masks,
        train_indices=train_indices,
        val_indices=val_indices,
        elements=tuple(sorted(elements)),
        split_info=split_info,
        source_size=int(source_stat.st_size),
        source_mtime_ns=int(source_stat.st_mtime_ns),
        source_identity=_stat_identity(source_stat),
        label_shapes=label_shapes,
        gap_classes=gap_classes,
        ipa_gap_classes=ipa_gap_classes,
        optical_grids=optical_grids,
        component_axes=component_axes,
    )


def _hdf5_elements_for_indices(
    plan: HDF5StreamPlan, indices: Sequence[int]
) -> Tuple[int, ...]:
    """Read the element set for selected structures with bounded memory."""
    selected = np.unique(np.asarray(indices, dtype=np.int64))
    if selected.size == 0:
        return ()
    spans: List[Tuple[int, int]] = []
    for raw_index in selected:
        index = int(raw_index)
        start = int(plan.atom_ptr[index])
        end = int(plan.atom_ptr[index + 1])
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    elements: set[int] = set()
    chunk_atoms = 1_000_000
    with h5py.File(plan.path, "r") as handle:
        numbers = handle["structures/atomic_numbers"]
        for span_start, span_end in spans:
            for start in range(span_start, span_end, chunk_atoms):
                end = min(span_end, start + chunk_atoms)
                elements.update(
                    int(value)
                    for value in np.unique(
                        np.asarray(numbers[start:end], dtype=np.int16)
                    )
                )
    return tuple(sorted(elements))
