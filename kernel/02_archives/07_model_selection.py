

def dynamic_architecture_search_space(
    values: Any,
    capability: Optional[Dict[str, Any]] = None,
) -> Dict[str, tuple]:
    """Build data- and architecture-aware overrides for AutoSearch samplers."""
    capability = capability or {"ready": False}
    periodic = int(capability.get("periodic_structures", 0) or 0) > 0
    r_choices = (
        [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        if periodic
        else [4.0, 5.0, 6.0, 7.0, 8.0]
    )
    active_physics = sum(
        int(_architecture_value(values, name))
        for name in (
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
            "enable_spin", "enable_film",
        )
    )
    channel_choices = [64, 96, 128] if active_physics >= 4 else [32, 48, 64, 96]
    r_max = max(0.5, _live_numeric_parameter(values, "r_max", 5.0))
    r_choices = sorted({*r_choices, round(r_max, 6)})
    hardness = max(
        1e-4, _live_numeric_parameter(values, "qeq_hardness_min", 0.25)
    )
    qeq_low = max(0.10, 0.03 * r_max)
    qeq_high = min(1.20, max(0.35, 0.16 * r_max))
    spin_low = min(r_max, max(0.5, min(4.0, 0.65 * r_max)))
    current_spin = _compatible_spin_cutoff(
        r_max, _live_numeric_parameter(values, "spin_cutoff", r_max)
    )
    spin_choices = sorted(
        {
            round(max(spin_low, min(r_max, value)), 6)
            for value in (
                spin_low,
                0.80 * r_max,
                0.90 * r_max,
                current_spin,
                r_max,
            )
        }
    )
    return {
        "lr": ("log_uniform", 1e-4, 2e-3 if active_physics >= 4 else 5e-3),
        "batch_size": ("choice", [1, 2, 4, 8] if active_physics >= 3 else [2, 4, 8, 16]),
        "r_max": ("choice", r_choices),
        "num_channels": ("choice", channel_choices),
        "qeq_smearing": ("uniform", qeq_low, qeq_high),
        "qeq_stability_floor": (
            "log_uniform", max(1e-3, 0.04 * hardness), max(0.05, min(2.0, 4.0 * hardness))
        ),
        "qeq_pme_lr_wavelength": (
            "uniform", max(0.35, 0.08 * r_max), min(2.0, 0.30 * r_max)
        ),
        "qeq_pme_smearing": (
            "uniform", max(0.35, 0.10 * r_max), min(2.5, 0.35 * r_max)
        ),
        # The direct DEQ equilibrium solve has no iterative damping/truncation;
        # only its physical polarizability cap remains an active dimension.
        "deq_alpha_max": (
            "log_uniform",
            max(5.0, 10.0 * hardness),
            max(25.0, min(300.0, 400.0 * hardness)),
        ),
        "deq_damping": ("uniform", 0.2, 0.8),
        "spin_cutoff": ("choice", spin_choices),
        "coupling_iterations": (
            "randint", 1, 2 if active_physics >= 4 else 4
        ),
        "coupling_tol": (
            "log_uniform", 1e-7, 1e-4 if active_physics >= 4 else 1e-3
        ),
        "chem_aug_prob": ("choice", [0.0, 0.025, 0.05, 0.10, 0.20, 0.30]),
        "chem_aug_noise_std": ("choice", [0.0, 0.005, 0.01, 0.025, 0.05, 0.10]),
        "chem_aug_mix_max": ("choice", [0.0, 0.025, 0.05, 0.10, 0.20, 0.30]),
    }


def estimate_model_parameter_count(
    cfg: ModelConfig,
    elements: Sequence[int],
) -> Dict[str, int]:
    """Instantiate the configured architecture on CPU and count its parameters."""
    element_values = sorted({int(value) for value in elements if int(value) > 0}) or [1]
    z_table = AtomicNumberTable(element_values)
    model_cls = (
        MixedGranularityE3GNN
        if any(
            bool(getattr(cfg, name, False))
            for name in (
                "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
                "enable_spin", "enable_film", "enable_waloss",
            )
        )
        else DualLayerFieldModel
    )
    with _isolated_torch_runtime():
        model = model_cls(
            z_table=z_table,
            atomic_energies_1d=np.zeros(len(element_values), dtype=float),
            cfg=cfg,
        )
        counts = {
            "total": sum(int(parameter.numel()) for parameter in model.parameters()),
            "trainable": sum(
                int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad
            ),
            "ground": sum(
                int(parameter.numel()) for parameter in model.ground.parameters()
            ),
            "response": sum(
                int(parameter.numel()) for parameter in model.response.parameters()
            ),
            "physics": sum(
                int(parameter.numel())
                for name, parameter in model.named_parameters()
                if not name.startswith("ground.") and not name.startswith("response.")
            ),
            "elements": len(element_values),
        }
        del model
    return counts


def get_neighborhood(
    *,
    positions: np.ndarray,
    cutoff: float,
    pbc: Tuple[bool, bool, bool],
    cell: Optional[np.ndarray],
) -> Tuple[np.ndarray, Any, Any]:
    """Build a neighbor list with either MACE or ASE.

    MACE is preferred when available because it handles periodic systems more
    robustly and is typically faster. ASE remains the fallback so the parser and
    training loop still work in a minimal environment.
    """
    if not any(bool(value) for value in pbc):
        edge_index, _shifts = _fast_nonperiodic_neighborhood(
            np.asarray(positions, dtype=float), float(cutoff)
        )
        return edge_index, None, None
    if HAS_MACE_NEIGHBORHOOD and _mace_get_neighborhood is not None:
        return _mace_get_neighborhood(positions=positions, cutoff=float(cutoff), pbc=pbc, cell=cell)
    atoms = Atoms(numbers=np.ones((len(positions),), dtype=int), positions=positions, cell=cell, pbc=pbc)
    i, j = neighbor_list("ij", atoms, cutoff=float(cutoff))
    edge_index = np.stack([i, j], axis=0)
    return edge_index, None, None


def avg_num_neighbors_from_configs(configs: Sequence[Configuration], r_max: float) -> float:
    """Estimate the average number of neighbors per atom for a cutoff."""
    tot_neighbors = 0
    tot_atoms = 0
    for cfg in configs:
        edge_index, *_ = get_neighborhood(positions=cfg.positions, cutoff=float(r_max), pbc=cfg.pbc, cell=cfg.cell)
        tot_neighbors += int(edge_index.shape[1])
        tot_atoms += int(len(cfg.atomic_numbers))
    if tot_atoms == 0:
        return 1.0
    return max(1.0, float(tot_neighbors) / float(tot_atoms))


def fit_atomic_energies(frames: Sequence[ExtXYZFrame], zs: Sequence[int]) -> np.ndarray:
    """Legacy atomic-energy fit directly from raw ``ExtXYZFrame`` objects."""
    z_to_col = {int(z): i for i, z in enumerate(zs)}
    y, A = [], []
    for fr in frames:
        if fr.energy_weight <= 0.0: continue
        y.append(float(fr.energy))
        counts = np.zeros((len(zs),), dtype=float)
        for z in fr.atomic_numbers: counts[z_to_col[int(z)]] += 1.0
        A.append(counts)
    if not y: raise ValueError("Cannot fit atomic energies: no frames have energy labels.")
    x, *_ = np.linalg.lstsq(np.asarray(A), np.asarray(y), rcond=None)
    return x.astype(float).reshape(-1)


def split_train_val(data: Sequence[Any], val_fraction: float, seed: int) -> Tuple[List[Any], List[Any]]:
    """Randomly split a sequence into train and validation subsets."""
    if not (0.0 < float(val_fraction) < 1.0):
        raise ValueError("val_fraction must be between 0 and 1")
    rng = np.random.default_rng(int(seed))
    idx = np.arange(len(data))
    rng.shuffle(idx)
    n_val = max(1, int(round(float(val_fraction) * len(data))))
    return [data[int(i)] for i in idx[n_val:]], [data[int(i)] for i in idx[:n_val]]


def _is_hdf5_path(path: str) -> bool:
    return Path(path).suffix.lower() in (".h5", ".hdf5", ".hdf")


def _hdf5_schema(path: str) -> str:
    if not _is_hdf5_path(path) or not HAS_H5PY:
        return ""
    try:
        with h5py.File(Path(path).expanduser(), "r") as handle:
            return str(handle.attrs.get("schema_version", ""))
    except Exception:
        return ""


def _is_composite_hdf5_path(path: str) -> bool:
    return _hdf5_schema(path) == COMPOSITE_HDF5_SCHEMA_VERSION


def load_configurations_auto(
    path: str,
    keys: DatasetKeys,
    *,
    stop_flag: Optional[Callable[[], bool]] = None,
    log: Optional[Callable[[str], None]] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
) -> Tuple[List[Configuration], List[np.ndarray]]:
    """Auto-detect archive format (HDF5, extXYZ, ASE ``.traj``, Parquet) and load ``Configuration`` records."""
    source = dataset_adapter(path)
    if source.storage=="records":
        rows,fields = [],[]
        for c in source.reader(path):
            if stop_flag and stop_flag():
                raise InterruptedError("Reading trajectory cancelled")
            rows.append(c)
            fields.append(np.asarray(c.properties.get("field",np.zeros(3)),float).reshape(3))
        return subsample_configurations_grouped(rows,fields,fraction=sample_fraction,seed=sample_seed)
    if source.storage in ("hdf5","archive","composite"):
        configurations = load_hdf5_configurations(
            path,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
        )
        fields = [
            np.asarray(cfg.properties.get("field", np.zeros(3)), dtype=float).reshape(3)
            for cfg in configurations
        ]
        if log:
            log(f"[{_now()}] Loaded canonical HDF5 frames: {len(configurations)}")
        return configurations, fields
    return load_extxyz_configurations(
        path,
        keys,
        require_energy=False,
        require_forces=False,
        require_field=False,
        stop_flag=stop_flag,
        log=log,
        sample_fraction=sample_fraction,
        sample_seed=sample_seed,
    )


def subsample_configurations_grouped(
    configurations: Sequence[Configuration],
    fields: Sequence[np.ndarray],
    *,
    fraction: float,
    seed: int,
) -> Tuple[List[Configuration], List[np.ndarray]]:
    """Deterministically subsample configurations by physical parent group while preserving rare targets."""
    if not (0.0 < float(fraction) < 1.0) or len(configurations) <= 2:
        return list(configurations), list(fields)
    groups: Dict[str, List[int]] = {}
    for index, cfg in enumerate(configurations):
        group_id = str(cfg.properties.get("group_id", f"structure-{index}"))
        groups.setdefault(group_id, []).append(index)
    ranked = sorted(
        groups,
        key=lambda value: hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest(),
    )
    target = max(2, int(round(len(configurations) * float(fraction))))
    selected: List[int] = []
    for group_id in ranked:
        selected.extend(groups[group_id])
        if len(selected) >= target:
            break
    selected = sorted(selected)
    return [configurations[i] for i in selected], [np.asarray(fields[i]) for i in selected]


def split_configurations_grouped(
    configurations: Sequence[Configuration],
    fields: Sequence[np.ndarray],
    *,
    val_fraction: float,
    seed: int,
) -> Tuple[List[Configuration], List[np.ndarray], List[Configuration], List[np.ndarray], Dict[str, Any]]:
    """Split configurations into train and validation subsets without splitting any physical parent group."""
    if not (0.0 < float(val_fraction) < 1.0):
        raise ValueError("val_fraction must be between 0 and 1")
    if len(configurations) != len(fields):
        raise ValueError("Configuration/field length mismatch")
    group_indices: Dict[str, List[int]] = {}
    group_split: Dict[str, str] = {}
    for index, cfg in enumerate(configurations):
        group_id = str(cfg.properties.get("group_id", f"structure-{index}"))
        group_indices.setdefault(group_id, []).append(index)
        split_name = str(cfg.properties.get("split", "")).strip().lower()
        if split_name in ("train", "val", "test"):
            previous = group_split.setdefault(group_id, split_name)
            if previous != split_name:
                raise ValueError(f"group_id {group_id!r} appears in both {previous!r} and {split_name!r}")

    explicit_train = [group for group, name in group_split.items() if name == "train"]
    explicit_val = [group for group, name in group_split.items() if name == "val"]
    test_groups = {group for group, name in group_split.items() if name == "test"}
    used_explicit = bool(explicit_train and explicit_val)
    if used_explicit:
        train_groups = set(explicit_train)
        val_groups = set(explicit_val)
        unassigned = set(group_indices) - train_groups - val_groups - test_groups
        train_groups.update(unassigned)
    else:
        eligible = sorted(
            set(group_indices) - test_groups,
            key=lambda value: hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest(),
        )
        if len(eligible) <= 1:
            train_groups = set(eligible)
            val_groups = set(eligible)
        else:
            n_val_groups = max(1, min(len(eligible) - 1, int(round(len(eligible) * float(val_fraction)))))
            val_groups = set(eligible[:n_val_groups])
            train_groups = set(eligible[n_val_groups:])

    train_indices = [index for group in sorted(train_groups) for index in group_indices[group]]
    val_indices = [index for group in sorted(val_groups) for index in group_indices[group]]
    if not train_indices or not val_indices:
        raise ValueError("Grouped split produced an empty training or validation set")
    overlap = train_groups & val_groups
    info = {
        "strategy": "metadata" if used_explicit else "stable_group_hash",
        "train_structures": len(train_indices),
        "val_structures": len(val_indices),
        "test_structures_excluded": sum(len(group_indices[group]) for group in test_groups),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": sorted(overlap),
    }
    return (
        [configurations[i] for i in train_indices],
        [np.asarray(fields[i], dtype=float) for i in train_indices],
        [configurations[i] for i in val_indices],
        [np.asarray(fields[i], dtype=float) for i in val_indices],
        info,
    )


class AtomicDataDataset(Dataset):
    """Dataset wrapper that builds graphs lazily from raw frames.

    This path is useful when the caller wants PyTorch's dataset abstraction
    while postponing neighbor-list construction until sampling time.
    """
    def __init__(self, frames: List[ExtXYZFrame], z_table: AtomicNumberTable, r_max: float):
        self.frames = frames
        self.z_table = z_table
        self.r_max = float(r_max)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> _TGData:
        fr = self.frames[idx]

        cell = np.asarray(fr.cell, dtype=float).reshape(3, 3)
        atoms = Atoms(numbers=fr.atomic_numbers, positions=fr.positions, cell=cell, pbc=fr.pbc)
        i, j, S = neighbor_list("ijS", atoms, cutoff=self.r_max)

        edge_index = torch.tensor(np.stack([i, j], axis=0), dtype=torch.long)
        shift_vectors = np.einsum(
            "ni,ij->nj", np.asarray(S, dtype=float), np.asarray(atoms.cell.array, dtype=float)
        )
        shifts = torch.tensor(shift_vectors, dtype=torch.get_default_dtype())
        atom_types = np.asarray([self.z_table.z_to_index[int(z)] for z in fr.atomic_numbers], dtype=int)

        data = _TGData(
            positions=torch.tensor(fr.positions, dtype=torch.get_default_dtype()),
            atom_types=torch.tensor(atom_types, dtype=torch.long),
            edge_index=edge_index,
            shifts=shifts,
            cell=torch.tensor(cell, dtype=torch.get_default_dtype()),
            pbc=torch.tensor(np.asarray(fr.pbc, dtype=bool), dtype=torch.bool).view(1, 3),
        )
        data.num_nodes = int(len(fr.atomic_numbers))
        _set_energy_label(data, fr.energy)
        data.forces = torch.tensor(fr.forces, dtype=torch.get_default_dtype())
        data.field = torch.tensor(fr.field, dtype=torch.get_default_dtype()).view(1, 3)
        data.dipole = torch.tensor(fr.dipole, dtype=torch.get_default_dtype()).view(1, 3)
        data.polarizability = torch.tensor(fr.polarizability, dtype=torch.get_default_dtype()).view(1, 3, 3)
        data.total_charge = torch.tensor(fr.total_charge, dtype=torch.get_default_dtype()).view(1)
        data.energy_weight = torch.tensor(fr.energy_weight, dtype=torch.get_default_dtype()).view(1)
        data.forces_weight = torch.tensor(fr.forces_weight, dtype=torch.get_default_dtype()).view(1)
        data.dipole_weight = torch.tensor(fr.dipole_weight, dtype=torch.get_default_dtype()).view(1)
        data.polarizability_weight = torch.tensor(fr.polarizability_weight, dtype=torch.get_default_dtype()).view(1)

        return data


def _as_bool_tensor(x: Any, *, device: torch.device) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(device=device, dtype=torch.bool)
    try:
        return torch.tensor(np.asarray(x, dtype=bool), device=device, dtype=torch.bool)
    except Exception:
        return None


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    """Sum-reduce ``src`` along ``dim`` grouped by integer ``index`` (size ``dim_size``)."""
    if dim != 0:
        raise NotImplementedError("scatter_sum supports dim=0 only")
    if index.dtype != torch.long:
        index = index.to(torch.long)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    if src.ndim == 1:
        out = torch.zeros((dim_size,), dtype=src.dtype, device=src.device)
    elif src.ndim == 2:
        out = torch.zeros((dim_size, int(src.shape[1])), dtype=src.dtype, device=src.device)
    elif src.ndim == 3:
        out = torch.zeros((dim_size, int(src.shape[1]), int(src.shape[2])), dtype=src.dtype, device=src.device)
    elif src.ndim == 4:
        out = torch.zeros(
            (dim_size, int(src.shape[1]), int(src.shape[2]), int(src.shape[3])),
            dtype=src.dtype,
            device=src.device,
        )
    else:
        raise NotImplementedError("scatter_sum unsupported src.ndim (expected 1..4)")
    if src.numel() == 0:
        return out
    out.index_add_(0, index, src)
    return out
