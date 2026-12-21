

@contextmanager
def _m2d_dtype(name):
    previous = torch.get_default_dtype()
    if isinstance(name, torch.dtype):
        target = name
    else:
        target = {
            "float32": torch.float32, "float64": torch.float64,
            "float": torch.float32, "double": torch.float64,
            "torch.float32": torch.float32, "torch.float64": torch.float64,
        }.get(str(name).strip().lower())
    if target not in (torch.float32, torch.float64):
        raise ValueError(f"Unsupported legacy mixed-2D dtype {name!r}")
    torch.set_default_dtype(target)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _m2d_sheet_force_profile(handle, eligible, force_mask):
    """Characterize masked training structures without using validation labels."""
    rows = np.flatnonzero(eligible & force_mask)
    ptr = handle["structures/atom_ptr"][:]
    forces = handle["labels/forces"] if rows.size else None
    relaxed = 0
    max_force = 0.
    # Read successive atoms in blocks even when the archive is compressed.
    for start in range(0, rows.size, 1024):
        group = rows[start:start + 1024]
        # Split sparse row runs to avoid scanning unrelated parts of a mixed archive.
        runs = np.split(group, np.flatnonzero(np.diff(group) > 1) + 1)
        for run in runs:
            left = int(ptr[run[0]])
            atoms = forces[left:int(ptr[run[-1]+1])]
            norms = np.linalg.norm(atoms, axis=-1)
            maxima = np.maximum.reduceat(norms, ptr[run] - left)
            finite = np.isfinite(maxima)
            relaxed += int(np.count_nonzero(finite & (maxima <= _M2D_RELAXED_FORCE_MAX)))
            if finite.any():
                max_force = max(max_force, float(maxima[finite].max()))
    fraction = relaxed / len(rows) if len(rows) else None
    return {"observed": int(len(rows)), "relaxed": relaxed, "fraction": fraction,
            "max_force": max_force, "relaxed_dominated": fraction is not None and fraction >= _M2D_RELAXED_FRACTION}


def _m2d_default_weights(profile=None, *, includes_mass=False):
    weights = dict(_M2D_WEIGHTS)
    if profile and profile["relaxed_dominated"] and not includes_mass:
        weights.update(_M2D_RELAXED_WEIGHTS)
    return weights


def _joint_label_balanced_epoch_order(indices, codes, batch_size, rng):
    if batch_size < 2 or len(indices) <= batch_size:
        return indices
    ranked = indices[np.argsort(codes[indices], kind="stable")]
    classes = codes[ranked] & 3
    groups = {label: ranked[classes == label] for label in (1, 2)}
    starts = np.arange(0, len(indices), batch_size)
    compatible = starts[starts + 1 < len(indices)]
    count = min(len(compatible), len(groups[1]), len(groups[2]))
    if not count:
        return _label_balanced_epoch_order(indices, codes, batch_size, rng)
    starts = rng.permutation(compatible)[:count]
    order = np.full(len(indices), -1, dtype=np.int64)
    chosen = np.zeros(len(codes), dtype=bool)
    for label, group in groups.items():
        sample = group[np.linspace(0, len(group) - 1, count, dtype=int)]
        order[starts + label - 1] = sample
        chosen[sample] = True
    free = np.flatnonzero(order < 0)
    slots = free[np.lexsort((rng.random(len(free)), free % batch_size))]
    order[slots] = ranked[~chosen[ranked]]
    return order


def _label_balanced_epoch_order(indices, codes, batch_size, rng):
    """Distribute scarce labels across batches without repeating any observation."""
    if len(indices) <= batch_size:
        return indices
    order = indices[np.argsort(codes[indices], kind="stable")]
    batches = (len(indices) + batch_size - 1) // batch_size
    columns = rng.permutation(batches) * batch_size
    locations = (np.arange(batch_size)[:, None] + columns).reshape(-1)
    locations = locations[locations < len(indices)]
    shuffled = np.empty_like(indices)
    shuffled[locations] = order
    return shuffled


# ---------------------------------------------------------------------------
# Compatibility entry points for training and evaluating sheet models.
# Convert the original command-line options to the shared configuration
# before dispatching to the MixedGranularityE3GNN training pipeline.
# ---------------------------------------------------------------------------
_NATIVE_TO_UNIFIED_WEIGHTS = {
    "energy": "w_energy",
    "forces": "w_forces",
    "stress_3d": "w_stress",
    "stress_sheet": "w_stress_sheet",
    "electronic": "w_alpha_static",
    "fundamental_gap": "w_optical_prior",
    "rpa": "w_rpa",
    "bse": "w_bse",
    "shg": "w_shg",
    "ionic": "w_ionic_dielectric",
    "relaxed": "w_relaxed_dielectric",
    "stiffness_sheet": "w_stiffness_sheet",
    "exciton_binding": "w_exciton_binding",
    "binding_energy_areal": "w_binding_energy_areal",
}
_NATIVE_RETIRED_WEIGHTS = frozenset(set(_M2D_WEIGHTS) - set(_NATIVE_TO_UNIFIED_WEIGHTS))


def _unified_model_settings(args):
    """Build a unified ModelConfig from the legacy 2D architecture namespace."""
    mapping = {arg: key for key, arg in _M2D_ARCH_FIELDS.items()
               if arg not in {"oscillators", "l1_symmetry", "continuous_chem"}}
    provided = {key: getattr(args, arg, None) for arg, key in mapping.items()}
    provided["enable_continuous_chem"] = getattr(args, "continuous_chem", None)
    oscillators = getattr(args, "oscillators", None)
    values = {"num_channels": 32, "num_interactions": 3, "r_max": 5.5, "dtype": "float32"}
    values.update({key: value for key, value in provided.items() if value is not None})
    if not 1 <= int(values.get("chem_max_z", 96)) <= 118:
        raise ValueError("Maximum descriptor atomic number must be in [1, 118].")
    if oscillators is not None and int(oscillators) < 2:
        raise ValueError("At least two response oscillators are required")
    if (min(int(values.get("num_radial_basis", 1)), int(values["num_channels"]),
            int(values["num_interactions"])) < 1
            or not math.isfinite(float(values["r_max"])) or float(values["r_max"]) <= 0):
        raise ValueError("Channels, interactions, radial basis count and cutoff must be positive")
    parity, rank3 = _M2D_L1_SYMMETRIES[getattr(args, "l1_symmetry", None) or "o3-l3"]
    cfg = ModelConfig(**values, e3mu_use_parity=parity, e3mu_use_l3=rank3)
    return cfg, (24 if oscillators is None else int(oscillators))


def _legacy_namespace_to_train_config(args, *, log=None):
    """Map the retired mixed-2D namespace onto the unified TrainConfig."""
    write_log = log or (lambda message: None)
    requested_mode = str(getattr(args, "mode", "joint"))
    mode = {"pretrain": "base", "ground": "base", "response": "response",
            "joint": "joint"}.get(requested_mode, requested_mode)
    model = getattr(args, "model", None)
    if model is None:
        model, _oscillators = _unified_model_settings(args)
    elif not isinstance(model, ModelConfig):
        model = ModelConfig(**dict(model))
    overrides = {}
    for item in getattr(args, "weight", ()) or ():
        if "=" not in str(item):
            raise ValueError(f"Loss weight must be TASK=VALUE, got {item!r}")
        key, value = str(item).split("=", 1)
        if key not in _M2D_WEIGHTS:
            raise ValueError(f"Unknown mixed-2D loss weight {key!r}")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Loss weight {key} must be finite and non-negative")
        overrides[key] = value
    if not overrides:
        defaults = _m2d_default_weights(
            None, includes_mass=bool(getattr(args, "joint_mass_rows", 0)))
        overrides = {name: float(defaults[name]) for name in _NATIVE_TO_UNIFIED_WEIGHTS
                     if name != "fundamental_gap"}
    retired = sorted(name for name, value in overrides.items()
                     if name in _NATIVE_RETIRED_WEIGHTS and value > 0.0)
    if retired:
        write_log(
            "The optical kernel has no independent head for "
            + ", ".join(retired)
            + "; those legacy weights are not forwarded."
        )
    cfg = TrainConfig(
        mode=mode,
        dataset=str(getattr(args, "bundle", "") or ""),
        response_data=str(getattr(args, "companion", "") or ""),
        base_ckpt=str(getattr(args, "init_checkpoint", "") or ""),
        out_ckpt=str(getattr(args, "out", "model.pt") or "model.pt"),
        model=model,
        device=str(getattr(args, "device", "auto") or "auto"),
        cpu_threads=(getattr(args, "cpu_threads", "auto")
                     if getattr(args, "cpu_threads", None) is not None else "auto"),
        epochs=int(getattr(args, "epochs", 25) or 25),
        lr=float(getattr(args, "lr", 1e-3) or 1e-3),
        batch_size=int(getattr(args, "batch_size", 4) or 4),
        seed=int(getattr(args, "seed", 0) or 0),
        force_loss=str(getattr(args, "force_loss", None) or _train_config_default("force_loss")),
        force_huber_delta=float(getattr(args, "force_huber_delta", None) or _train_config_default("force_huber_delta")),
        stress_loss=str(getattr(args, "stress_loss", None) or _train_config_default("stress_loss")),
        stress_huber_delta=float(getattr(args, "stress_huber_delta", None) or _train_config_default("stress_huber_delta")),
        lr_scheduler=str(getattr(args, "lr_scheduler", "flat") or "flat"),
        subset_fraction=float(getattr(args, "fraction", 1.0)),
        training_stage={"base": "A", "response": "B", "joint": "C"}[mode],
    )
    for name, value in overrides.items():
        attribute = _NATIVE_TO_UNIFIED_WEIGHTS.get(name)
        if attribute is not None:
            setattr(cfg, attribute, float(value))
    gap_options = {}
    if cfg.w_optical_prior is not None:
        gap_options["w_optical_prior"] = cfg.w_optical_prior
    for key in (*_OPTICAL_TRAIN_FIELDS, "optical_delta_mode", "optical_position_fit", "validation_task_scope", "lr_ground", *_GAP_LOSS_FIELDS, "w_optical_prior", "gap_threshold_mode", "gap_fixed_threshold"):
        value = getattr(args, key, None)
        if value is not None:
            gap_options[key] = value
    cfg = replace(cfg, w_optical_prior=None, **_migrate_gap_weights(gap_options))
    supplied = {k:getattr(args, k) for k in (*_CLI_DESKTOP_MODEL, "learn_ipa_response") if getattr(args, k, None) is not None}
    if getattr(args, "oscillators", None) is not None:
        supplied["optics_poles"] = _gui_optics_poles(args.oscillators)
    cfg.model = replace(cfg.model, **supplied, **_quantum_model_options(vars(args)))
    for key in (*_ELASTIC_TRAIN_FIELDS, *_QUANTUM_TRAIN_FIELDS, *_CLI_DESKTOP_TRAIN, *_CLI_LEGACY_EXTRAS,
                "stratify_force_weights", "w_ipa"):
        if getattr(args, key, None) is not None:
            setattr(cfg, key, getattr(args, key))
    if getattr(args, "shg_energy_reference", None) is not None:
        cfg.model = replace(cfg.model, shg_energy_reference=args.shg_energy_reference)
    sheet_delta = getattr(args, "sheet_huber_delta", None)
    if sheet_delta:
        cfg.sheet_stress_huber_delta = float(sheet_delta)
    cache = str(getattr(args, "topology_cache", "") or "").strip()
    if cache:
        cfg.graph_cache_dir = cache
        cfg.cache_neighbor_graphs = True
    if hasattr(args, "save_epoch_artifacts"):
        cfg.save_epoch_artifacts = bool(args.save_epoch_artifacts)
    if getattr(args, "no_epoch_plots", False):
        cfg.save_epoch_plots = False
    cfg.mixed2d_include_unsafe_train = bool(getattr(args, "include_unsafe_train", False))
    cfg.mixed2d_baseline = bool(getattr(args, "baseline", False))
    cfg.mixed2d_prototype_holdout = bool(getattr(args, "prototype_holdout", False))
    cfg.mixed2d_joint_mass_rows = getattr(args, "joint_mass_rows", None)
    cfg.companion = getattr(args, "companion", None)
    cfg.warmup_freeze_epochs = int(getattr(args, "warmup_freeze_epochs", 0))
    if getattr(args, "w_static_polarizability_reduced", None) is not None:
        cfg.w_static_polarizability_reduced = args.w_static_polarizability_reduced
    if getattr(args, "phase_id", None):
        setattr(cfg, "phase_id", str(args.phase_id))
    if getattr(args, "freeze_backbone", False) or getattr(args, "retain_ground", False):
        if mode == "joint":
            cfg.warmup_freeze_epochs = cfg.epochs
        if mode in ("response", "joint"):
            write_log("The ground backbone and shared mechanical heads stay frozen throughout this run.")
    return cfg


def train_mixed_2d(args, *, progress=None, stop=None, log=None, data_cache=None):
    """Deprecated shim: forward a legacy mixed-2D namespace to train_dual_layer."""
    warnings.warn(
        "train-2d / train_mixed_2d are deprecated. Forwarding to "
        "the unified MixedGranularityE3GNN training pipeline.",
        DeprecationWarning, stacklevel=2,
    )
    write_log = log or (lambda message: print(message, file=sys.stderr, flush=True))
    emit = progress or (lambda event: None)

    def forward_progress(event):
        payload = dict(event)
        payload.setdefault("native", False)
        emit(payload)

    cfg = _legacy_namespace_to_train_config(args, log=write_log)
    checkpoint, validation_score = train_dual_layer(
        cfg, write_log, progress=forward_progress, stop_flag=stop, _cache=data_cache,
    )
    return {
        "checkpoint": str(checkpoint),
        "val_score": float(validation_score),
        "stopped": bool(stop() if stop is not None else False),
    }


def _kai2_training_scheduler(optimizer, schedule, epochs, *, eta_min=0.):
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)
    if schedule != "warmup-cosine" or epochs < 3:
        return None
    warmup = max(1, min(3, epochs // 8))

    def multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1.) / (warmup + 1.)
        phase = min(1., (epoch - warmup) / max(1, epochs - warmup))
        return .05 + .95 * .5 * (1. + math.cos(math.pi * phase))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def evaluate_mixed_2d(args):
    """Deprecated shim: evaluate a unified checkpoint on the mixed-2D archive."""
    warnings.warn(
        "evaluate-2d / evaluate_mixed_2d are deprecated. Forwarding "
        "to the unified evaluate_checkpoint path.",
        DeprecationWarning, stacklevel=2,
    )
    return evaluate_checkpoint(
        str(args.checkpoint), str(args.bundle), split=str(args.split),
        batch_size=int(getattr(args, "batch_size", 4) or 4),
        device_name=str(getattr(args, "device", "auto") or "auto"),
        inference_dtype=getattr(args,"inference_dtype","checkpoint"),cpu_threads=getattr(args,"cpu_threads",None),
        match_training_validation=bool(getattr(args, "match_training_validation", False)),
        mode=getattr(args, "mode", None), joint_mass_rows=getattr(args, "joint_mass_rows", None),
        companion=getattr(args, "companion", None), epc_ad_mode=getattr(args, "epc_ad_mode", None),
    )
