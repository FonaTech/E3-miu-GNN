

def _train_dual_layer_impl(cfg: TrainConfig, log: Callable, progress: Optional[Callable] = None, stop_flag: Optional[Callable] = None, _cache: Optional[Dict] = None) -> "Tuple[str, float]":
    """Train the mixed-granularity model and return ``(checkpoint_path, val_metric)``.

    Depending on ``cfg.mode``, the routine can train:
        - the ground-state branch only,
        - the response branch on top of a frozen base checkpoint or a frozen
          randomly initialized Layer 1 when explicitly started from scratch,
        - or both branches jointly.

    WALoss is an auxiliary electronic Response objective.  In Response mode its
    gradient stops at the frozen ground/response boundary; in Joint mode it can
    refine the shared Response representation together with other L2/L3 labels.
    It never substitutes orbital data for PES energy/force supervision and its
    predicted matrix is not inserted into the conservative energy Hamiltonian.

    The returned validation metric is a normalized mean of all active target
    MAEs, so AutoSearch can compare mixed physical quantities without units
    or candidate loss weights determining the ranking. If the caller requests
    a stop before any validation epoch completes, the function returns
    ``("", inf)`` and leaves any existing output checkpoint untouched.
    """
    ipa_mode = _ipa_training_mode(cfg)
    cfg = _population_training_view(cfg, ipa_mode)
    for key in ("phonon_force_penalty", "phonon_virial_penalty"):
        if getattr(cfg, key, None) is not None:
            _quantum_weight(cfg, key)
    _check_optical_tuning(cfg)
    for key in _OPTICAL_TRAIN_FIELDS:
        value = float(getattr(cfg, key))
        if key == "shg_resolution" and not 0. <= value <= 1.:
            raise ValueError("shg_resolution must lie in [0, 1]")
        if key == "bse_resonant_eta_ev":
            _bse_eta(value)
            continue
        if not math.isfinite(value) or (key != "optical_sample_loss_cap" and value < 0.):
            raise ValueError(f"Invalid {key}: {value}")
    if not math.isfinite(cfg.w_elastic_consistency) or cfg.w_elastic_consistency < 0.:
        raise ValueError("w_elastic_consistency must be finite and nonnegative")
    if cfg.elastic_ion_mode not in ("auto", "clamped", "relaxed"):
        raise ValueError("elastic_ion_mode must be auto, clamped or relaxed")
    if cfg.elastic_consistency_warmup_epochs < 0 or int(cfg.elastic_consistency_warmup_epochs) != cfg.elastic_consistency_warmup_epochs:
        raise ValueError("elastic_consistency_warmup_epochs must be a nonnegative integer")
    if not 0. < cfg.elastic_sample_fraction <= 1.:
        raise ValueError("elastic_sample_fraction must be in (0, 1]")
    _band_prior_template(cfg.band_prior_template)
    if int(cfg.ionic_anchor_interval)<=0 or not math.isfinite(cfg.w_ionic_anchor) or cfg.w_ionic_anchor<0.:
        raise ValueError("ionic_anchor_interval must be positive and w_ionic_anchor nonnegative")
    if cfg.mode!="base" and cfg.model.ionic_closure!="legacy":
        _require_curvature_cutoff(cfg.model,"ionic dielectric response")
    if not 0. < cfg.elastic_strain_step <= .05:
        raise ValueError("elastic_strain_step must be in (0, 0.05]")
    if not math.isfinite(cfg.elastic_relax_radius) or cfg.elastic_relax_radius < 0.:
        raise ValueError("elastic_relax_radius must be finite and nonnegative")
    if not math.isfinite(cfg.elastic_time_budget) or cfg.elastic_time_budget < 0.:
        raise ValueError("elastic_time_budget must be finite and nonnegative")
    if not 0. < cfg.elastic_cg_rtol < 1.:
        raise ValueError("elastic_cg_rtol must be in (0, 1)")
    for name in ("elastic_consistency_interval", "elastic_consistency_ramp_epochs", "elastic_relax_max_atoms",
                 "elastic_cg_max_iter"):
        value = getattr(cfg, name)
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if int(cfg.elastic_validation_samples) != cfg.elastic_validation_samples or cfg.elastic_validation_samples < 0:
        raise ValueError("elastic_validation_samples must be a nonnegative integer")
    if not 0. < cfg.dynamical_sample_fraction <= 1.:
        raise ValueError("dynamical_sample_fraction must be in (0, 1]")
    if int(cfg.dynamical_probes) != cfg.dynamical_probes or cfg.dynamical_probes < 0:
        raise ValueError("dynamical_probes must be a nonnegative integer")
    train_dynamical = _quantum_weight(cfg, "w_dynamical_matrix") > 0. and cfg.mode in ("base", "joint")
    train_trace = _quantum_weight(cfg, "w_phonon_trace") > 0. and cfg.mode in ("base", "joint")
    if train_dynamical or train_trace:
        _require_curvature_cutoff(cfg.model, "PES phonon supervision")
    train_elastic = cfg.mode in ("base", "joint") and cfg.w_elastic_consistency > 0.
    if train_elastic and (not cfg.active_sockets or "elastic_mechanics" in cfg.active_sockets):
        _require_curvature_cutoff(cfg.model)
    configured_weights = {name: float(getattr(cfg, name)) for name in _CHECKPOINT_LOSS_WEIGHTS}
    if not 0. < float(cfg.subset_fraction) <= 1.:
        raise ValueError("subset_fraction must be in (0, 1]")
    if int(cfg.warmup_freeze_epochs) < 0:
        raise ValueError("warmup_freeze_epochs must be nonnegative")
    if cfg.mode == "base":
        cfg = replace(cfg, w_optical_prior=None, **dict.fromkeys(_GAP_LOSS_FIELDS, 0.))
    if cfg.mode == "joint":
        multiplier = float(cfg.joint_pes_anchor_multiplier)
        if not math.isfinite(multiplier) or multiplier <= 0.:
            raise ValueError("joint_pes_anchor_multiplier must be finite and positive")
        cfg = replace(cfg, **{key: configured_weights[key] * multiplier for key in _JOINT_PES_WEIGHTS})
        log(f"[{_now()}] Joint PES anchor multiplier={multiplier:g}")
    checkpoint_weights = {
        "training_mode": str(cfg.mode),
        "elastic_consistency": {key: getattr(cfg, key) for key in _ELASTIC_TRAIN_FIELDS},
        "loss_weights_basis": "configured",
        "phonon_force_penalty": cfg.phonon_force_penalty,
        "phonon_virial_penalty": cfg.phonon_virial_penalty,
        "loss_weights": configured_weights,
        "effective_loss_weights": {name: float(getattr(cfg, name)) for name in configured_weights},
    }
    # Mixed archives supply energy and optical fields on the same graph.
    # The HDF5 adapter reads the fields and the masks that identify
    # the targets available for each structure.
    if int(cfg.epochs) < 1:
        raise ValueError(f"epochs must be at least 1, got {cfg.epochs}")
    if int(cfg.batch_size) < 1:
        raise ValueError(f"batch_size must be at least 1, got {cfg.batch_size}")
    # Fail before reading/allocating a model when the requested objective cannot
    # be physical.  w_waloss activates an auxiliary Response head, so a Base-only
    # optimizer would have no trainable path to that loss.  At least one internal
    # component must remain active or the outer weight would multiply an
    # identically zero objective.
    for name in (
        "w_waloss", "waloss_diagonal_weight", "waloss_off_diagonal_weight"
    ):
        value = float(getattr(cfg, name, 0.0))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if float(cfg.w_waloss) > 0.0 and not bool(cfg.model.enable_waloss):
        raise ValueError("w_waloss > 0 requires model.enable_waloss=True")
    if float(cfg.w_waloss) > 0.0 and str(cfg.mode).strip().lower() == "base":
        raise ValueError(
            "WALoss trains the electronic response head and is available in "
            "Response or Joint mode, not Base mode"
        )
    if (
        float(cfg.w_waloss) > 0.0
        and float(cfg.waloss_diagonal_weight) == 0.0
        and float(cfg.waloss_off_diagonal_weight) == 0.0
    ):
        raise ValueError(
            "w_waloss > 0 requires a positive diagonal or off-diagonal component"
        )
    if int(getattr(cfg, "nonfinite_recovery_attempts", 3)) < 0:
        raise ValueError("nonfinite_recovery_attempts cannot be negative")
    _nonfinite_lr_decay = float(getattr(cfg, "nonfinite_lr_decay", 0.25))
    if not math.isfinite(_nonfinite_lr_decay) or not 0.0 < _nonfinite_lr_decay < 1.0:
        raise ValueError("nonfinite_lr_decay must be finite and strictly between 0 and 1")
    if int(getattr(cfg, "max_bad_samples", 1000)) < 0:
        raise ValueError("max_bad_samples cannot be negative")
    _max_bad_fraction = float(getattr(cfg, "max_bad_sample_fraction", 0.01))
    if not math.isfinite(_max_bad_fraction) or not 0.0 <= _max_bad_fraction <= 1.0:
        raise ValueError("max_bad_sample_fraction must be finite and in [0, 1]")

    device, runtime_dtype = resolve_device(getattr(cfg, "device", "auto"), dtype=cfg.model.dtype)
    thread_runtime = _configure_torch_cpu_threads(
        getattr(cfg, "cpu_threads", "auto"), device
    )
    cfg.cpu_threads = thread_runtime["requested"]
    cfg.model.dtype = runtime_dtype

    # The public wrapper train_dual_layer restores the caller's default dtype
    # when this function returns or raises.
    with _TORCH_RUNTIME_LOCK:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        set_default_dtype(runtime_dtype)

    log(f"[{_now()}] Device: {device}, dtype={runtime_dtype}{_engine_note()}")
    log(
        f"[{_now()}] CPU threads: requested={thread_runtime['requested']} "
        f"effective={thread_runtime['effective']}/{thread_runtime['available']} "
        f"interop={thread_runtime['interop']} policy={thread_runtime['source']}"
        + (
            f" inherited_OMP_NUM_THREADS={thread_runtime['inherited_omp']} "
            "(overridden for PyTorch)"
            if thread_runtime["inherited_omp"]
            and str(thread_runtime["inherited_omp"]) != str(thread_runtime["effective"])
            else ""
        )
    )
    log(f"[{_now()}] Neighborhood: {'mace' if HAS_MACE_NEIGHBORHOOD else 'ase'}")
    log(f"[{_now()}] CWD: {os.getcwd()}")
    log(f"[{_now()}] Script: {Path(__file__).resolve()}")
    active_architecture = [
        name
        for name in (
            "e3mu_use_parity", "e3mu_use_l3", "enable_continuous_chem",
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
            "enable_spin", "enable_film", "enable_dmi", "enable_waloss",
        )
        if bool(getattr(cfg.model, name, False))
    ]
    active_losses = {
        name: float(getattr(cfg, name))
        for name in (
            "w_energy", "w_forces", "w_stress", "w_stress_sheet",
            "w_stress_wire", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability",
            "w_c6", "w_bec", "w_magnetic_moments", "w_effective_field",
            "w_j", "w_di", "w_dmi", "w_waloss", "w_bec_sum_rule",
            "w_coupling_consistency",
        )
        if float(getattr(cfg, name)) > 0.0
    }
    log(
        f"[{_now()}] Architecture: "
        f"{', '.join(active_architecture) if active_architecture else 'local SO(3) only'}; "
        f"rbf={cfg.model.rbf_type} channels={cfg.model.num_channels} "
        f"interactions={cfg.model.num_interactions} radial_basis={cfg.model.num_radial_basis}"
    )
    log(
        f"[{_now()}] Optimizer: Adam lr={float(cfg.lr):g} "
        f"batch_size={int(cfg.batch_size)} grad_clip_norm={float(cfg.grad_clip_norm):g}; "
        f"force_loss={str(getattr(cfg, 'force_loss', _train_config_default('force_loss'))).lower()}"
        + (
            f"(delta={float(getattr(cfg, 'force_huber_delta', _train_config_default('force_huber_delta'))):g})"
            if str(getattr(cfg, "force_loss", _train_config_default("force_loss"))).lower() == "huber"
            else ""
        )
        + f" stress_loss={str(getattr(cfg, 'stress_loss', 'huber')).lower()}"
        + (
            f"(delta={float(getattr(cfg, 'stress_huber_delta', _train_config_default('stress_huber_delta'))):g})"
            if str(getattr(cfg, "stress_loss", _train_config_default("stress_loss"))).lower() == "huber"
            else ""
        )
        + f" response_hamiltonian={_workflow_uses_response_terms(cfg)}"
        + f"; loss_weights={json.dumps(active_losses, sort_keys=True)}"
    )
    _validation_targets = {
        str(value) for value in getattr(cfg, "validation_targets", ())
    }

    # Reuse parsed datasets when ``_cache`` is available so repeated search
    # trials do not spend most of their time on disk I/O.
    frame_keys = []
    def _load_cached(path: str, role: str) -> Tuple[List[Configuration], List[np.ndarray]]:
        subset = float(getattr(cfg, "subset_fraction", 1.0))
        # Canonical HDF5 supports group-aware sampling before atom arrays are
        # materialized.  This is critical for low-memory Auto Research trials.
        parse_fraction = subset if subset < 1.0 else 1.0
        parse_seed = int(cfg.seed) + (1 if role == "static" else 2 if role == "response" else 0)
        cache_key = _frame_key(path, cfg, role, parse_fraction, parse_seed) if _cache is not None else None
        frame_keys.append(cache_key)
        if cache_key is not None and cache_key in _cache:
            cached_cfgs, cached_fields = _cache[cache_key]
            log(f"[{_now()}] {role.title()} frames from cache: {len(cached_cfgs)}")
            return list(cached_cfgs), list(cached_fields)
        loaded_cfgs, loaded_fields = load_configurations_auto(
            path,
            cfg.keys,
            stop_flag=stop_flag,
            log=log,
            sample_fraction=parse_fraction,
            sample_seed=parse_seed,
        )
        if cache_key is not None:
            if _source_key(path) != cache_key[1]:
                raise ValueError("Dataset changed during parsing. Retry with immutable inputs.")
            _cache[cache_key] = (loaded_cfgs, loaded_fields)
        log(f"[{_now()}] Loaded {role} frames: {len(loaded_cfgs)}")
        return loaded_cfgs, loaded_fields

    def _release_mps_cache() -> None:
        if device.type != "mps":
            return
        torch.mps.synchronize()
        torch.mps.empty_cache()

    def _cancelled_result(stage: str) -> "Tuple[str, float]":
        log(
            f"[{_now()}] Training stop requested during {stage}; "
            "no unvalidated checkpoint was written."
        )
        if progress is not None:
            progress(
                {
                    "type": "run_stopped",
                    "stage": str(stage),
                    "checkpoint_saved": False,
                }
            )
        gc.collect()
        _release_mps_cache()
        return "", float("inf")

    # A GUI process may have just estimated several candidate models. Start a
    # real run without inheriting their reclaimable MPS allocator blocks.
    _release_mps_cache()

    stream_plan: Optional[HDF5StreamPlan] = None
    reference_fit_plan: Optional[HDF5StreamPlan] = None
    source_adapter = dataset_adapter(cfg.dataset) if cfg.dataset else None
    mixed2d_archive = source_adapter.archive(cfg) if source_adapter else None
    fit_full_reference_split = cfg.fit_energy_reference_offsets and (
        cfg.subset_fraction < 1.0
        or (mixed2d_archive is not None and mixed2d_archive.joint_mass_rows != 0)
    )
    use_hdf5_stream = bool(
        cfg.dataset
        and source_adapter.storage in ("archive","hdf5","composite")
        and (getattr(cfg,"stream_hdf5",True) or source_adapter.storage!="hdf5")
    )
    composite_plan: Optional[CompositeStreamPlan] = None
    use_composite_stream = bool(use_hdf5_stream and source_adapter.storage=="composite")
    if use_composite_stream:
        composite_plan = prepare_composite_stream_plan(
            cfg.dataset,
            mode=cfg.mode,
            val_fraction=float(cfg.val_fraction),
            seed=int(cfg.seed),
            sample_fraction=float(cfg.subset_fraction),
        )
        split_info = dict(composite_plan.split_info)
        zs = list(composite_plan.elements)
        composite_storage = (
            "packed OMat24 arrays"
            if composite_plan.omat_packed
            else "embedded materialized Parquet shards"
        )
        log(
            f"[{_now()}] Composite HDF5 streaming index: "
            f"train={split_info['train_structures']} val={split_info['val_structures']} "
            f"(OMat24={split_info['train_omat24']}/{split_info['val_omat24']}, "
            f"Large={split_info['train_large']}/{split_info['val_large']}); "
            f"{composite_storage} remain on disk."
        )
        log(f"[{_now()}] Grouped split: {json.dumps(split_info, sort_keys=True)}")
        static_cfgs = static_fields = resp_cfgs = resp_fields = []
        all_cfgs = all_fields = train_cfgs = train_fields = val_cfgs = val_fields = []
    elif use_hdf5_stream:
        if mixed2d_archive is not None:
            stream_plan = mixed2d_archive.plan
            if fit_full_reference_split:
                # Use every eligible foundation row and every safe sheet row
                # from the frozen training split, independent of loader caps.
                archive = mixed2d_archive
                eligible = archive.valid & (
                    (archive.is_2d_source & archive.train_mask) | archive.mass_joint
                )
                full_train = stream_plan.train_indices
                reference_fit_plan = replace(stream_plan, train_indices=full_train[eligible[full_train]])
            mixed_train, mixed_val = (
                _mixed2d_dataset_indices(
                    mixed2d_archive, split, fraction=float(cfg.subset_fraction),
                    seed=int(cfg.seed), include_foundation=True,
                )
                for split in ("train", "val")
            )
            if mixed_train.size == 0 or mixed_val.size == 0:
                raise ValueError(
                    "The mixed L1/L2 archive has no usable "
                    f"train/validation rows for mode={mixed2d_archive.mode!r} "
                    f"(train={mixed_train.size}, val={mixed_val.size})."
                )
            companion = (mixed2d_archive.source.response if mixed2d_archive.root == mixed2d_archive.source.ground
                         else mixed2d_archive.source.ground)
            selected_split_info = dict(
                stream_plan.split_info,
                train_structures=int(mixed_train.size),
                val_structures=int(mixed_val.size),
                train_groups=len({stream_plan.group_ids[int(i)] for i in mixed_train}),
                val_groups=len({stream_plan.group_ids[int(i)] for i in mixed_val}),
                train_foundation_structures=int((~mixed2d_archive.is_2d_source[mixed_train]).sum()),
                val_foundation_structures=int((~mixed2d_archive.is_2d_source[mixed_val]).sum()),
                subset_fraction=float(cfg.subset_fraction),
                mode=mixed2d_archive.mode,
                companion=str(companion) if companion is not None and not mixed2d_archive.integrated else None,
                include_unsafe_train=bool(cfg.mixed2d_include_unsafe_train),
                baseline=bool(cfg.mixed2d_baseline),
                prototype_holdout=bool(cfg.mixed2d_prototype_holdout),
                joint_mass_rows=int(mixed2d_archive.joint_mass_rows),
                seed=int(cfg.seed),
            )
            stream_plan = replace(
                stream_plan, train_indices=mixed_train, val_indices=mixed_val,
                split_info=selected_split_info,
            )
            log(
                f"[{_now()}] Mixed L1/L2 HDF5 adapter: collection="
                f"{_m2d_file_kind(cfg.dataset)} mode={mixed2d_archive.mode} "
                f"elements={len(mixed2d_archive.zs)}"
            )
        else:
            plan_fraction = 1.0 if fit_full_reference_split else float(cfg.subset_fraction)
            plan_key = _stream_key(cfg.dataset, cfg, plan_fraction)
            stream_plan = _cache.get(plan_key) if _cache is not None else None
            if stream_plan is None:
                stream_plan = prepare_hdf5_stream_plan(
                    cfg.dataset,
                    val_fraction=float(cfg.val_fraction),
                    seed=int(cfg.seed),
                    sample_fraction=plan_fraction,
                    sample_seed=int(cfg.seed),
                )
                if _cache is not None:
                    _cache[plan_key] = stream_plan
            stream_plan = _filter_hdf5_stream_plan_for_mode(stream_plan, cfg.mode)
            if fit_full_reference_split:
                reference_fit_plan = stream_plan
                sampled_train, sampled_val = (
                    rows[_group_stratified_hdf5_sample_indices(
                        [stream_plan.group_ids[int(row)] for row in rows],
                        fraction=float(cfg.subset_fraction), seed=int(cfg.seed) + offset,
                    )]
                    for offset, rows in enumerate((stream_plan.train_indices, stream_plan.val_indices))
                )
                stream_plan = replace(
                    stream_plan, train_indices=sampled_train, val_indices=sampled_val,
                    split_info=dict(
                        stream_plan.split_info,
                        train_structures=int(sampled_train.size), val_structures=int(sampled_val.size),
                        train_groups=len({stream_plan.group_ids[int(i)] for i in sampled_train}),
                        val_groups=len({stream_plan.group_ids[int(i)] for i in sampled_val}),
                    ),
                )
        split_info = dict(stream_plan.split_info)
        zs = list(stream_plan.elements)
        log(
            f"[{_now()}] Canonical HDF5 streaming index: "
            f"train={len(stream_plan.train_indices)} "
            f"val={len(stream_plan.val_indices)}; structures and labels remain on disk."
        )
        log(f"[{_now()}] Grouped split: {json.dumps(split_info, sort_keys=True)}")
        static_cfgs = static_fields = resp_cfgs = resp_fields = []
        all_cfgs = all_fields = train_cfgs = train_fields = val_cfgs = val_fields = []
    elif cfg.dataset:
        unified_cfgs, unified_fields = _load_cached(cfg.dataset, "unified")
        static_cfgs, static_fields = unified_cfgs, unified_fields
        resp_cfgs, resp_fields = [], []
    else:
        if cfg.mode in ("base", "joint"):
            if not cfg.static_data:
                raise ValueError("static_data or dataset is required for mode 'base'/'joint'")
            static_cfgs, static_fields = _load_cached(cfg.static_data, "static")
        else:
            static_cfgs, static_fields = [], []
        if cfg.mode in ("response", "joint"):
            if not cfg.response_data:
                raise ValueError("response_data or dataset is required for mode 'response'/'joint'")
            resp_cfgs, resp_fields = _load_cached(cfg.response_data, "response")
        else:
            resp_cfgs, resp_fields = [], []

        # The two legacy files intentionally represent different supervision
        # roles and may use unrelated absolute energy references.  Namespace
        # their group identifiers and keep response frames from supervising the
        # shared ground-state energy/force branch.  Canonical HDF5 datasets use
        # their explicit per-label masks and are not altered here.
        if static_cfgs:
            static_cfgs, _unused_masked = _prepare_legacy_dataset_role(
                static_cfgs, role="static", suppress_ground_labels=False
            )
        if resp_cfgs:
            resp_cfgs, masked = _prepare_legacy_dataset_role(
                resp_cfgs, role="response", suppress_ground_labels=True
            )
            if masked["energy"] or masked["forces"]:
                log(
                    f"[{_now()}] Legacy response role: masked ground-state labels "
                    f"(energy={masked['energy']}, forces={masked['forces']}); "
                    "response targets remain active."
                )

    if not use_hdf5_stream:
        if cfg.mode == "base" or cfg.dataset:
            all_cfgs, all_fields = static_cfgs, static_fields
        elif cfg.mode == "response":
            all_cfgs, all_fields = resp_cfgs, resp_fields
        else:
            all_cfgs, all_fields = static_cfgs + resp_cfgs, static_fields + resp_fields
        if not all_cfgs:
            raise ValueError("No data provided.")
        train_cfgs, train_fields, val_cfgs, val_fields, split_info = split_configurations_grouped(
            all_cfgs,
            all_fields,
            val_fraction=cfg.val_fraction,
            seed=cfg.seed,
        )
        log(f"[{_now()}] Grouped split: {json.dumps(split_info, sort_keys=True)}")
        zs = sorted({int(z) for c in all_cfgs for z in c.atomic_numbers})
    if composite_plan is not None:
        available_validation_labels = _hdf5_available_validation_labels(
            composite_plan.large_plan, composite_plan.val_large_indices
        )
        if composite_plan.val_omat_indices.size:
            available_validation_labels.update(CORE_VALIDATION_TARGETS)
    elif stream_plan is not None:
        available_validation_labels = _hdf5_available_validation_labels(
            stream_plan, stream_plan.val_indices
        )
    else:
        available_validation_labels = {
            str(name)
            for configuration in val_cfgs
            for name in configuration.properties
            if float(configuration.property_weights.get(name, 1.0)) > 0.0
        }
    if composite_plan is not None:
        available_training_labels = _hdf5_available_validation_labels(
            composite_plan.large_plan, composite_plan.train_large_indices
        )
        wavefunction_shape = composite_plan.large_plan.label_shapes.get(
            "orbital_hamiltonian", ()
        )
        inferred_waloss_dim = int(wavefunction_shape[0]) if wavefunction_shape else 0
    elif stream_plan is not None:
        available_training_labels = _hdf5_available_validation_labels(
            stream_plan, stream_plan.train_indices
        )
        wavefunction_shape = stream_plan.label_shapes.get(
            "orbital_hamiltonian", ()
        )
        inferred_waloss_dim = int(wavefunction_shape[0]) if wavefunction_shape else 0
    else:
        available_training_labels = {
            str(name)
            for configuration in train_cfgs
            for name in configuration.properties
            if float(configuration.property_weights.get(name, 1.0)) > 0.0
        }
        inferred_waloss_dim = _wavefunction_dimension_from_configurations(all_cfgs)
        _propagate_wavefunction_dimension(all_cfgs, inferred_waloss_dim)
    if available_training_labels.intersection({"optical_gap", "egap"}):
        available_training_labels.add("band_gap")
    if stream_plan is None and composite_plan is None:
        for configs, support in ((train_cfgs, available_training_labels), (val_cfgs, available_validation_labels)):
            for configuration in configs:
                record = configuration.properties.get("quantum_record")
                if record is not None:
                    support.update(record.targets)
    has_gap_targets = bool(available_training_labels.intersection({"band_gap", *_TRANSITION_LABELS}))
    if available_training_labels.intersection(_IPA_LABELS):
        if cfg.model.independent_ipa is False:
            raise ValueError("Independent IPA observations require independent_ipa=True or automatic selection")
        cfg = replace(cfg, model=replace(cfg.model, independent_ipa=True))
        log(f"[{_now()}] Separate single-particle references for Hamiltonian and IPA labels.")
    if cfg.model.condition_charge is None:
        has_nonzero_charge = False
        if composite_plan is not None:
            with h5py.File(composite_plan.large_plan.path, "r") as _qh:
                if "labels/total_charge" in _qh and composite_plan.train_large_indices.size:
                    _q = np.asarray(_qh["labels/total_charge"][:], dtype=np.float64)[composite_plan.train_large_indices]
                    has_nonzero_charge = bool(np.any(np.isfinite(_q) & (np.abs(_q) > 1e-6)))
        elif stream_plan is not None:
            with h5py.File(stream_plan.path, "r") as _qh:
                if "labels/total_charge" in _qh and stream_plan.train_indices.size:
                    _ds = _qh["labels/total_charge"]
                    _rows = np.asarray(stream_plan.train_indices, dtype=np.int64)
                    if len(_ds) <= 500_000:
                        _q = np.asarray(_ds[:], dtype=np.float64)[_rows]
                        has_nonzero_charge = bool(np.any(np.isfinite(_q) & (np.abs(_q) > 1e-6)))
                    else:
                        _rows_sorted = np.sort(_rows)
                        for _off in range(0, _rows_sorted.size, 250_000):
                            _chunk = _rows_sorted[_off:_off + 250_000]
                            _lo, _hi = int(_chunk[0]), int(_chunk[-1]) + 1
                            _q = np.asarray(_ds[_lo:_hi], dtype=np.float64)[_chunk - _lo]
                            if np.any(np.isfinite(_q) & (np.abs(_q) > 1e-6)):
                                has_nonzero_charge = True
                                break
        elif train_cfgs:
            has_nonzero_charge = any(
                math.isfinite(float(c.properties.get("total_charge", 0.0)))
                and abs(float(c.properties.get("total_charge", 0.0))) > 1e-6
                for c in train_cfgs
            )
        if has_nonzero_charge:
            cfg = replace(cfg, model=replace(cfg.model, condition_charge=True))
            log(f"[{_now()}] Nonzero total_charge detected in training structures; enabling PES charge conditioning.")
    # Model construction needs K, but canonical HDF5 intentionally stores K in
    # the label shape rather than hard-coding an orbital count in the program.
    # Infer it after the exact train/validation selection is known, then require
    # any explicit GUI/JSON value to agree.  This prevents silently truncating or
    # padding physically different subspaces to fit a checkpoint head.
    if bool(cfg.model.enable_waloss):
        configured_waloss_dim = int(cfg.model.waloss_dim)
        if configured_waloss_dim == 0:
            if inferred_waloss_dim <= 0:
                raise ValueError(
                    "model.enable_waloss=True requires waloss_dim > 0 or a "
                    "dataset with paired WALoss matrix labels"
                )
            cfg.model.waloss_dim = int(inferred_waloss_dim)
        elif inferred_waloss_dim > 0 and configured_waloss_dim != inferred_waloss_dim:
            raise ValueError(
                f"Configured waloss_dim={configured_waloss_dim} does not match "
                f"dataset orbital dimension {inferred_waloss_dim}"
            )
        log(
            f"[{_now()}] WALoss aligned orbital subspace: "
            f"dimension={int(cfg.model.waloss_dim)}; real-symmetric Hamiltonian; "
            "reference eigenvectors are columns."
        )
    if float(cfg.w_waloss) > 0.0:
        # Both splits must support the same physical observable.  Training with
        # WALoss labels but selecting checkpoints without orbital validation
        # would make early stopping and Auto Research scientifically undefined.
        required_waloss_labels = set(HDF5_WAVEFUNCTION_LABELS)
        missing_train = sorted(required_waloss_labels - available_training_labels)
        missing_validation = sorted(
            required_waloss_labels - available_validation_labels
        )
        if missing_train or missing_validation:
            raise ValueError(
                "WALoss requires paired labels in both train and validation "
                f"splits; missing train={missing_train}, val={missing_validation}"
            )
    stage_validation_targets = _stage_default_validation_targets(
        cfg.mode, cfg.model, available_validation_labels
    )
    _validation_targets.update(stage_validation_targets)
    if train_trace:
        if "phonon_freq_mev" not in available_training_labels:
            raise ValueError("w_phonon_trace requires signed epc/phonon_freq_mev targets without supplied modes")
        log(f"[{_now()}] PES spectral envelopes and curvature moments from full signed phonon spectra, "
            f"weight={cfg.w_phonon_trace:g} fraction={cfg.dynamical_sample_fraction:g}. "
            "Missing Born tensors leave the upper shift unbounded.")
    elif cfg.mode == "base" and "phonon_freq_mev" in available_training_labels and not train_dynamical:
        log(f"[{_now()}] Signed phonon labels are available. Base has no direct phonon curvature supervision "
            "(w_phonon_trace=0). Response can fit a local harmonic increment and polar fields. "
            "The bare PES curvature stays frozen there.")
    if train_dynamical:
        if "dynamical_short" not in available_training_labels:
            raise ValueError("w_dynamical_matrix requires training observations of epc/dynamical_short")
        if "dynamical_short" in available_validation_labels:
            _validation_targets.add("dynamical_relative")
        log(f"[{_now()}] Short-range dynamical matrix loss: weight={cfg.w_dynamical_matrix:g} "
            f"fraction={cfg.dynamical_sample_fraction:g} probes={cfg.dynamical_probes} (0=full)")
    diagnostic_only_targets = sorted(
        name for name in _validation_targets if _is_diagnostic_metric(name)
    )
    scored_validation_targets = sorted(
        name for name in _validation_targets if not _is_diagnostic_metric(name)
    )
    log(
        f"[{_now()}] Validation metric contract [{cfg.mode}]: "
        + (
            ", ".join(sorted(_validation_targets))
            if _validation_targets else "no labeled targets"
        )
    )
    if diagnostic_only_targets:
        log(
            f"[{_now()}] Diagnostic-only validation metrics (not scored or plotted): "
            + ", ".join(diagnostic_only_targets)
        )
    conditioning_inputs = sorted(
        available_validation_labels
        & {"field", "spins", "reference_spins", "strain"}
    )
    supported_response = _supported_response_validation_targets(cfg.model)
    omitted_response = sorted(
        (
            available_validation_labels
            & set(RESPONSE_VALIDATION_TARGETS)
            - set(_validation_targets)
        )
        if str(cfg.mode).strip().lower() in {"response", "joint"}
        else set()
    )
    if conditioning_inputs:
        log(
            f"[{_now()}] Validation conditioning inputs (no inverse MAE head): "
            + ", ".join(conditioning_inputs)
        )
    if omitted_response:
        omission_reasons = []
        for name in omitted_response:
            if name == "c6" and not bool(cfg.model.enable_d4):
                reason = "enable_d4=False"
            elif name in {
                "magnetoelastic_stress", "magnetic_moments", "effective_field",
                "J_effective", "Di", "Di_effective", "DMI_effective",
            } and not bool(cfg.model.enable_spin):
                reason = "enable_spin=False"
            elif name == "DMI_effective" and not bool(cfg.model.enable_dmi):
                reason = "enable_dmi=False"
            elif name not in supported_response:
                reason = "selected architecture has no output head"
            else:
                reason = "required paired conditioning label is absent"
            omission_reasons.append(f"{name} ({reason})")
        log(
            f"[{_now()}] Validation metrics hidden for this stage: "
            + ", ".join(omission_reasons)
        )
    if progress is not None:
        progress({
            "type": "metric_contract",
            "training_mode": str(cfg.mode),
            "available_labels": sorted(available_validation_labels),
            "validation_targets": sorted(_validation_targets),
            "scored_validation_targets": scored_validation_targets,
            "diagnostic_only_targets": diagnostic_only_targets,
            "conditioning_inputs": conditioning_inputs,
            "hidden_response_targets": omitted_response,
        })
    if stop_flag is not None and stop_flag():
        return _cancelled_result("dataset indexing")
    z_table = AtomicNumberTable(zs)
    log(f"[{_now()}] Elements: {zs}")
    if not math.isfinite(cfg.w_ipa) or cfg.w_ipa < 0.:
        raise ValueError("w_ipa must be finite and nonnegative")
    if cfg.mode != "base" and cfg.w_ipa > 0.:
        if "ipa_spectrum" not in available_training_labels:
            raise ValueError("w_ipa requires observed ipa_spectrum labels in the training split")
        cfg = replace(cfg, model=replace(cfg.model, learn_ipa_response=True))
    spectrum_map = _FIT_SPECTRUM_SOCKETS if cfg.model.learn_ipa_response else _SPECTRUM_SOCKETS
    observed_spectrum_sockets = {socket for ch, socket in spectrum_map.items()
                                 if cfg.mode != "base" and ch + "_spectrum" in available_validation_labels}
    if cfg.mode != "base" and "static_polarizability_reduced" in available_validation_labels:
        observed_spectrum_sockets.add("static_em")
    quantum_sockets = (_quantum_sockets(available_training_labels | available_validation_labels)
                       if cfg.mode != "base" else set())
    if cfg.auto_quantum_sockets and cfg.active_sockets:
        auto = set(cfg.auto_quantum_sockets) & {"band_hamiltonian", "epc_socket"}
        cfg = replace(cfg, active_sockets=tuple(sorted((set(cfg.active_sockets)-auto) | (quantum_sockets & auto))))
    if ipa_mode != "off" or (cfg.mode!="base" and _requires_band_features(cfg.model)):
        if not str(cfg.base_ckpt or "").strip():
            raise ValueError("Live or IPA optical training requires a trained Band checkpoint. Train the Band stage first.")
        if not cfg.model.optical_frozen_frame:
            quantum_sockets.add("band_hamiltonian")
        if (ipa_mode=="joint_diff" or cfg.enable_band_optical_grad) and "band_eigenvalues_ev" not in available_training_labels:
            raise ValueError("Optical feedback needs observed training eigenvalues")
        cfg = replace(cfg, model=replace(cfg.model, enable_parity_split=True))
    requested_quantum = set(cfg.active_sockets or ()) & {"band_hamiltonian", "epc_socket"}
    if cfg.mode != "base" and (requested_quantum if cfg.active_sockets else quantum_sockets):
        # Install parity gates before copying weights or building the optimizer.
        cfg = replace(cfg, model=replace(cfg.model, enable_parity_split=True))
    use_mixed_model = (
        train_elastic or train_dynamical or train_trace or bool(observed_spectrum_sockets) or bool(quantum_sockets)
        or _model_uses_mixed_granularity(cfg.model)
        or mixed2d_archive is not None
        or bool(tuple(getattr(cfg, "active_sockets", ()) or ()))
        or float(getattr(cfg, "w_static_polarizability_reduced", None) or 0.0) > 0.0
        or (has_gap_targets and any(_gap_loss_weights(cfg)))
        or any(float(getattr(cfg, name, 0.0) or 0.0) > 0.0
               for name in ("w_ipa", "w_rpa", "w_bse", "w_shg", "w_alpha_static", "w_optical_prior",
                            "w_ionic_dielectric", "w_relaxed_dielectric",
                            "w_stiffness_sheet", "w_exciton_binding",
                            "w_binding_energy_areal"))
    )
    # Zero-vacuum sheet preflight. It runs before any model or graph is built
    # and reads only pbc and cell; the Ewald kernels are never consulted.
    vacuum_padding = _zero_vacuum_preflight(
        cfg, log,
        stream_plan=stream_plan,
        configs=None if (stream_plan is not None or composite_plan is not None)
        else list(train_cfgs) + list(val_cfgs),
    )

    def _fit_atomic_references() -> np.ndarray:
        if composite_plan is not None:
            return fit_atomic_energies_from_composite_plan(composite_plan, zs)
        if stream_plan is not None:
            energy_mask = stream_plan.label_masks.get("energy")
            selected = np.asarray(stream_plan.train_indices, dtype=np.int64)
            has_training_energy = bool(
                energy_mask is not None
                and selected.size
                and np.any(np.asarray(energy_mask, dtype=bool)[selected])
            )
            if has_training_energy:
                return fit_atomic_energies_from_hdf5_plan(stream_plan, zs)
            if response_from_scratch:
                log(
                    f"[{_now()}] Response-from-scratch data has no active energy "
                    "labels; frozen Layer-1 atomic references are initialized to zero."
                )
                return np.zeros((len(zs),), dtype=float)
            if energy_mask is not None:
                return fit_atomic_energies_from_hdf5_plan(stream_plan, zs)
        energy_fit_cfgs = [
            item for item in train_cfgs
            if "energy" in item.properties
            and float(item.property_weights.get("energy", 1.0)) > 0.0
        ]
        if energy_fit_cfgs:
            return fit_atomic_energies_from_configs(energy_fit_cfgs, zs)
        log(f"[{_now()}] No training energy labels; atomic reference energies initialized to zero.")
        return np.zeros((len(zs),), dtype=float)

    def _warm_start(path: str, *, purpose: str) -> DualLayerFieldModel:
        if not Path(path).expanduser().is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
        loaded, report = _initialize_model_from_checkpoint(
            checkpoint_path=path,
            target_cfg=cfg.model,
            target_elements=zs,
            missing_atomic_energies_factory=_fit_atomic_references,
            # The warm-started architecture follows the same rule as a fresh
            # model, so a Response/Joint stage keeps the socket kernel of its
            # Base stage even when no enable_* flag is set.
            mixed=use_mixed_model,
        )
        log(
            f"[{_now()}] Pretrained {purpose}: {path}; "
            f"loaded={len(report['loaded'])} tensors/"
            f"{int(report['loaded_numel']):,} values, "
            f"shared_elements={len(report['shared_elements'])}, "
            f"new_elements={report['missing_dataset_elements']}, "
            f"fitted_new_element_references="
            f"{report['fitted_missing_atomic_energies']}, "
            f"initialized_extensions={len(report['initialized_extensions'])}, "
            f"architecture_skips={len(report['skipped'])}, "
            f"physics_revision={loaded.cfg.physics_revision}. Optimizer starts fresh."
        )
        if ((ipa_mode in ("pretrain", "residual", "joint_diff") or
             (cfg.mode!="base" and _requires_band_features(cfg.model))) and not cfg.model.optical_frozen_frame):
            _ipa_require_teacher(loaded, report)
        return loaded

    # Instantiate the model and freeze / unfreeze branches according to mode.
    response_from_scratch = bool(
        cfg.mode == "response" and not str(cfg.base_ckpt).strip()
    )
    if cfg.mode == "response" and str(cfg.base_ckpt).strip():
        model = _warm_start(cfg.base_ckpt, purpose="initialization for Response")
        model.freeze_ground()
        model.unfreeze_response()
        z_table = AtomicNumberTable(model.z_table_zs)
    elif cfg.mode == "joint" and cfg.base_ckpt:
        model = _warm_start(cfg.base_ckpt, purpose="initialization for Joint")
        model.unfreeze_ground()
        model.unfreeze_response()
        z_table = AtomicNumberTable(model.z_table_zs)
    elif cfg.mode == "base" and cfg.base_ckpt:
        model = _warm_start(cfg.base_ckpt, purpose="initialization for Base")
        model.unfreeze_ground()
        model.freeze_response()
        z_table = AtomicNumberTable(model.z_table_zs)
    else:
        if progress is not None:
            progress({"type": "prep", "task": "Fit atomic energies", "overall_frac": 0.01, "current": 0, "total": 1, "stage": "start"})
        log(f"[{_now()}] Fitting atomic energies ...")
        atomic_energies = _fit_atomic_references()
        if progress is not None:
            progress({"type": "prep", "task": "Fit atomic energies", "overall_frac": 0.03, "current": 1, "total": 1, "stage": "done"})
        model_cls = MixedGranularityE3GNN if use_mixed_model else DualLayerFieldModel
        with _TORCH_RUNTIME_LOCK:
            # Re-seed immediately before construction so a GUI estimator cannot
            # perturb initialization between data preparation and this point.
            torch.manual_seed(cfg.seed)
            model = model_cls(
                z_table=z_table,
                atomic_energies_1d=atomic_energies,
                cfg=cfg.model,
            )
        if cfg.mode == "base":
            model.unfreeze_ground()
            model.freeze_response()
        elif cfg.mode == "response":
            model.freeze_ground()
            model.unfreeze_response()
            log(
                f"[{_now()}] WARN: Response training starts without a Base "
                "checkpoint. Layer 1 is randomly initialized and frozen; only "
                "the response/physics branch is optimized."
            )
        else:
            model.unfreeze_ground()
            model.unfreeze_response()

    path_fit=str(getattr(cfg,"optical_position_fit","") or "").strip()
    if path_fit:
        if (cfg.mode=="base" or not isinstance(model,MixedGranularityE3GNN)
                or not (ipa_mode!="off" or cfg.model.optical_band_inline)):
            raise ValueError("A signed position fit requires live band optics in Response or Joint")
        _ipa_require_teacher(model)
        prior_fit=model.optical_position_sha256
        model.bind_optical_position(path_fit)
        if prior_fit and prior_fit!=model.optical_position_sha256:
            raise ValueError("The specified electric vertex conflicts with the checkpoint gauge")
    if getattr(model,"_position_fit",None) is not None:
        log(f"[{_now()}] Bound signed electric operator SHA256={model.optical_position_sha256}")

    if cfg.fit_energy_reference_offsets and not cfg.model.energy_reference_offsets:
        offsets = {}
        if stream_plan is not None:
            fit_plan = reference_fit_plan if reference_fit_plan is not None else stream_plan
            offsets = _fit_hdf5_reference_offsets(
                fit_plan, model.z_table_zs, model.ground.atomic_energies.detach().cpu().numpy(),
                validation_indices=stream_plan.val_indices, log=log,
            )
        elif composite_plan is None and train_cfgs:
            offsets = _fit_config_reference_offsets(
                train_cfgs, model.z_table_zs, model.ground.atomic_energies.detach().cpu().numpy(),
                log=log,
            )
        if offsets:
            model.cfg.energy_reference_offsets = offsets
            model.ground.energy_reference_offsets = offsets
            log(f"[{_now()}] Fitted elemental offsets for {len(offsets)} energy references")

    model._response_phantom_active = cfg.mode == "response" and cfg.model.response_phantom_gradient
    # An explicit stage selects the socket set; a positive
    # optical weight activates its socket even when no stage was requested.
    if isinstance(model, MixedGranularityE3GNN):
        if getattr(model, "optical", None) is not None:
            model.optical.set_ipa_mode(ipa_mode)
        if getattr(cfg, "training_stage", None) and not cfg.active_sockets:
            stage = str(cfg.training_stage).lower()
            stage = {"a": "base", "b": "response", "c": "joint"}.get(stage, stage)
            permitted = model.socket_stage_sets().get(stage)
            if permitted is None:
                raise ValueError(f"Unknown training stage {stage}")
            # The registry advertises capabilities. A legacy stream should
            # neither materialize parity gates nor solve bands by default.
            stage_ids = set(permitted or model.sockets.ids()) - {"band_hamiltonian", "epc_socket"}
            model.set_active_sockets(stage_ids)
        chosen = tuple(getattr(cfg, "active_sockets", ()) or ())
        if chosen:
            # Explicit socket selection. Base and Response keep
            # their stage sets; Joint exposes every selected socket.
            known = set(model.sockets.ids())
            unknown = sorted(set(chosen) - known)
            if unknown:
                raise ValueError(f"TrainConfig.active_sockets has unknown ids {unknown}")
            stage = str(getattr(cfg, "training_stage", None) or cfg.mode).strip().lower()
            stage = {"a": "base", "b": "response", "c": "joint"}.get(stage, stage)
            allowed = model.socket_stage_sets().get(stage)
            selected = set(chosen) if not allowed else set(chosen) & set(allowed)
            model.set_active_sockets(selected)
            log(f"[{_now()}] Active sockets ({stage}): {', '.join(sorted(selected)) or 'none'}")
        if ipa_mode == "pretrain":
            # The stage is supervised by frozen independent-particle spectra.
            model.set_active_sockets(("pes_core", "linear_optics_rpa", "nonlinear_shg")+
                                     (() if cfg.model.optical_frozen_frame else ("band_hamiltonian",)))
        requested = set(model.active_sockets)
        if not chosen:
            requested.update(observed_spectrum_sockets)
            requested.update(quantum_sockets)
            if train_elastic:
                requested.add("elastic_mechanics")
        # The electronic prior is the student even for clean band-only
        # datasets. This does not allocate an RPA grid or an RPA loss.
        if "band_hamiltonian" in requested and _quantum_weight(cfg, "w_band_distillation") > 0.:
            requested.add("linear_optics_rpa")
        if (has_gap_targets
                and (not chosen or "linear_optics_rpa" in requested)
                and any(_gap_loss_weights(cfg))):
            requested.add("linear_optics_rpa")
        if (has_gap_targets and cfg.mode != "base" and "linear_optics_rpa" in requested and
                not any(_gap_loss_weights(cfg))):
            log(f"[{_now()}] Gap labels found with direct gap regression and classification weights disabled. "
                "Band energies and transition anchors do not replace supervision of the metallic probability.")
        if float(getattr(cfg, "w_static_polarizability_reduced", None) or 0.0) > 0.0:
            requested.add("static_em")
        for weight_name, socket_id in (("w_rpa", "linear_optics_rpa"),
                                       ("w_ipa", "linear_optics_rpa"),
                                       ("w_bse", "exciton_bse"),
                                       ("w_shg", "nonlinear_shg"),
                                       ("w_alpha_static", "static_em"),
                                       ("w_optical_prior", "linear_optics_rpa"),
                                       ("w_ionic_dielectric", "static_em"),
                                       ("w_relaxed_dielectric", "static_em"),
                                       ("w_stiffness_sheet", "elastic_mechanics"),
                                       ("w_exciton_binding", "exciton_bse"),
                                       ("w_binding_energy_areal", "pes_core")):
            if float(getattr(cfg, weight_name, 0.0) or 0.0) > 0.0:
                requested.add(socket_id)
        if ipa_mode != "off":
            if not cfg.model.optical_frozen_frame:
                requested.add("band_hamiltonian")
            elif not _quantum_weight(cfg, "w_band_hamiltonian") and "epc_socket" not in requested:
                requested.discard("band_hamiltonian")
            basis = "frozen transition archive" if cfg.model.optical_frozen_frame else f"k grid {cfg.model.optical_k_grid}"
            log(f"[{_now()}] Optical baseline {ipa_mode}, {basis}, "
                f"broadening {cfg.model.optical_eta_ipa_ev:g} eV, full validation mesh")
        if requested != set(model.active_sockets):
            model.set_active_sockets(requested)
        if str(getattr(cfg, "mode", "")).strip().lower() == "base":
            # Base only requests ground terms, including optional mechanical heads.
            unsupported = sorted(name for name, weight in (
                ("w_ionic_dielectric", "w_ionic_dielectric"),
                ("w_relaxed_dielectric", "w_relaxed_dielectric"),
                ("w_exciton_binding", "w_exciton_binding"),
            ) if float(getattr(cfg, weight, 0.0)) > 0.0)
            if unsupported:
                log(f"[{_now()}] WARNING: {', '.join(unsupported)} need the response "
                    "forward (mode=response or mode=joint); Base mode returns zero "
                    "for those heads and they receive no gradient.")
        if "epc_socket" in model.active_sockets and cfg.mode != "base":
            if _epc_mode(model.cfg.epc_ad_mode) == "exact":
                raise ValueError("epc_ad_mode=exact is inference only. Use hybrid for training.")
            model.phonon_cache_mib = _phonon_cache_limit(cfg.phonon_cache_mib)
            warm, count, interval = _epc_schedule(cfg, available_training_labels)
            if interval and _quantum_weight(cfg, "w_epc_gamma") > 0. and _quantum_weight(cfg, "w_epc") > 0.:
                _require_curvature_cutoff(model.cfg, "Exact-AD")
            log(f"[{_now()}] EPC band warmup={warm} epochs, pointwise q={count or 'all'}, "
                f"Gamma interval={interval or 'off'}. Linewidth and validation use the full mesh.")
        if train_elastic and "elastic_mechanics" not in model.active_sockets:
            log(f"[{_now()}] Elastic consistency disabled by explicit socket selection.")
            train_elastic = False
        if train_elastic:
            _require_curvature_cutoff(model.cfg)
            log(f"[{_now()}] Elastic consistency ions={cfg.elastic_ion_mode} "
                f"weight={cfg.w_elastic_consistency:g} ramp={cfg.elastic_consistency_ramp_epochs} "
                f"interval={cfg.elastic_consistency_interval} fraction={cfg.elastic_sample_fraction:g} "
                f"strain={cfg.elastic_strain_step:g} radius={cfg.elastic_relax_radius:g} Å "
                f"dense<={cfg.elastic_relax_max_atoms} "
                f"CG(max_iter={cfg.elastic_cg_max_iter}, rtol={cfg.elastic_cg_rtol:g}) "
                f"time_budget={cfg.elastic_time_budget:g} (0=fixed schedule)")
        # A scheduled probe can request the head independently. Ordinary
        # Base batches without auxiliary labels keep their original fast path.
        model._ground_auxiliary_heads = bool(
            str(getattr(cfg, "mode", "")).strip().lower() == "base"
            and (float(getattr(cfg, "w_stiffness_sheet", 0.0)) > 0.0
                 or float(getattr(cfg, "w_binding_energy_areal", 0.0)) > 0.0))
    if (not has_gap_targets
            or "linear_optics_rpa" not in getattr(model, "active_sockets", ())):
        cfg = replace(cfg, w_optical_prior=None, **dict.fromkeys(_GAP_LOSS_FIELDS, 0.))
    elif cfg.mode != "base":
        _w_pos, _w_zero, _w_onset = _gap_loss_weights(cfg)
        if _w_zero > 0.0:
            _n_zero_gap = _n_pos_gap = 0
            shared_axis = _shared_gap_axis(model, cfg)
            if composite_plan is not None:
                _n_zero_gap, _n_pos_gap = _training_gap_counts(
                    composite_plan.large_plan, composite_plan.train_large_indices, shared_axis)
            elif stream_plan is not None:
                _n_zero_gap, _n_pos_gap = _training_gap_counts(
                    stream_plan, stream_plan.train_indices, shared_axis, mixed2d_archive)
            elif train_cfgs:
                for _c in train_cfgs:
                    for names in (("band_gap", "optical_gap", "egap"), ("ipa_band_gap",)):
                        name = next((k for k in names if k in _c.properties), None)
                        if name is None or float(_c.property_weights.get(name, 1.)) <= 0.:
                            continue
                        value = float(_c.properties[name])
                        if not math.isfinite(value):
                            continue
                        if value == 0.:
                            _n_zero_gap += 1
                        elif value > _FUNDAMENTAL_GAP_FLOOR:
                            _n_pos_gap += 1
                        else:
                            continue
                        if shared_axis:
                            break
            log(f"[{_now()}] Supervised gap references on training rows "
                f"(zero={_n_zero_gap}, positive={_n_pos_gap}, shared_axis={shared_axis}).")
            if (_n_zero_gap == 0) != (_n_pos_gap == 0):
                cfg = replace(cfg, w_optical_prior=None, w_gap_pos=_w_pos,
                              w_zero_gap=0.0, w_optical_onset_consistency=_w_onset)
                log(f"[{_now()}] WARN: Training split has single-class band gaps "
                    f"(zero={_n_zero_gap}, positive={_n_pos_gap}); disabling w_zero_gap "
                    "to prevent metal-classifier logit divergence.")
    model.to(device=device, dtype=torch.get_default_dtype())

    # Stream canonical HDF5 or materialize legacy inputs after the group-safe split.
    stopped = False
    if composite_plan is not None:
        train_data = CompositeAtomicDataDataset(
            composite_plan,
            composite_plan.train_omat_indices,
            composite_plan.train_large_indices,
            z_table=z_table,
            cutoff=float(model.cfg.r_max),
        )
        val_data = CompositeAtomicDataDataset(
            composite_plan,
            composite_plan.val_omat_indices,
            composite_plan.val_large_indices,
            z_table=z_table,
            cutoff=float(model.cfg.r_max),
        )
        if bool(getattr(cfg, "cache_neighbor_graphs", True)):
            cache_omat = np.unique(np.concatenate((
                composite_plan.train_omat_indices.astype(np.int64, copy=False),
                composite_plan.val_omat_indices.astype(np.int64, copy=False),
            )))
            cache_large = np.unique(np.concatenate((
                composite_plan.train_large_indices.astype(np.int64, copy=False),
                composite_plan.val_large_indices.astype(np.int64, copy=False),
            )))
            topology_cache = build_composite_topology_cache(
                composite_plan,
                cache_omat,
                cache_large,
                z_table=z_table,
                cutoff=float(model.cfg.r_max),
                cache_directory=str(getattr(cfg, "graph_cache_dir", "")),
                log=log,
                progress=progress,
                stop_flag=stop_flag,
            )
            if topology_cache is None:
                return _cancelled_result("composite topology-cache construction")
            log(
                f"[{_now()}] Attaching disk topology cache lazily: "
                f"train={len(train_data)} validation={len(val_data)}."
            )
            if progress is not None:
                progress({
                    "type": "prep",
                    "task": "Attach disk topology cache",
                    "overall_frac": 0.20,
                    "current": 0,
                    "total": 2,
                    "stage": "train_index",
                })
            train_data.attach_topology_cache(topology_cache)
            if progress is not None:
                progress({
                    "type": "prep",
                    "task": "Attach disk topology cache",
                    "overall_frac": 0.20,
                    "current": 1,
                    "total": 2,
                    "stage": "validation_index",
                })
            val_data.attach_topology_cache(topology_cache)
            if progress is not None:
                progress({
                    "type": "prep",
                    "task": "Attach disk topology cache",
                    "overall_frac": 0.20,
                    "current": 2,
                    "total": 2,
                    "stage": "done",
                })
        else:
            log(
                f"[{_now()}] Composite HDF5 uses on-demand neighbor construction; "
                "enable cache_neighbor_graphs to reuse exact topology across epochs."
            )
        neighbor_sampled = len(train_data) > 1_000_000
        if neighbor_sampled:
            sample_size = min(16384, len(train_data))
            sample_indices = np.linspace(
                0, len(train_data) - 1, num=sample_size, dtype=np.int64
            )
            sampled_atoms = int(np.sum(
                train_data.atom_counts[sample_indices], dtype=np.int64
            ))
            sampled_edges = (
                int(np.sum(
                    train_data.edge_counts[sample_indices], dtype=np.int64
                ))
                if train_data.edge_counts is not None else 0
            )
            train_atoms = sampled_atoms
        else:
            train_atoms = int(np.sum(train_data.atom_counts, dtype=np.int64))
        if train_data.edge_counts is not None:
            train_edges = (
                sampled_edges
                if neighbor_sampled
                else int(np.sum(train_data.edge_counts, dtype=np.int64))
            )
            avg_n = float(train_edges) / float(max(1, train_atoms))
        else:
            avg_n = float("nan")
        log(
            f"[{_now()}] Composite dataset streaming: train={len(train_data)} "
            f"val={len(val_data)} mode={cfg.mode} "
            + (
                f"avg_neighbors/atom~{avg_n:.2f} (sampled); "
                if math.isfinite(avg_n) and neighbor_sampled
                else f"avg_neighbors/atom={avg_n:.2f}; "
                if math.isfinite(avg_n)
                else ""
            )
            + (
                "packed OMat24 arrays are read in contiguous batch spans; "
                if composite_plan.omat_packed
                else "source shards are opened lazily; "
            )
            + "RAM retains only selectors/masks."
        )
    elif stream_plan is not None:
        if mixed2d_archive is not None:
            stream = ("joint" if (mixed2d_archive.pes and mixed2d_archive.optical)
                      else "pes" if mixed2d_archive.pes else "response")
            train_data = Mixed2DGraphDataset(
                mixed2d_archive, stream, mixed_train,
                z_table=z_table, cutoff=float(model.cfg.r_max), topology_cache=None,
            )
            val_data = Mixed2DGraphDataset(
                mixed2d_archive, stream, mixed_val,
                z_table=z_table, cutoff=float(model.cfg.r_max), topology_cache=None,
            )
            log(
                f"[{_now()}] Mixed L1/L2 graph adapter: stream={stream} "
                f"train={len(train_data)} val={len(val_data)}; "
                "Energy and optical targets are attached per graph, "
                "neighbors are built on demand."
            )
        else:
            topology_cache: Optional[str] = None
            if bool(getattr(cfg, "cache_neighbor_graphs", True)):
                topology_cache = build_hdf5_topology_cache(
                    stream_plan,
                    cutoff=float(model.cfg.r_max),
                    cache_directory=str(getattr(cfg, "graph_cache_dir", "")),
                    log=log,
                    progress=progress,
                    stop_flag=stop_flag,
                )
                if topology_cache is None:
                    return _cancelled_result("disk topology-cache construction")
                log(
                    f"[{_now()}] Attaching disk topology cache lazily: "
                    f"train={len(stream_plan.train_indices)} "
                    f"validation={len(stream_plan.val_indices)}."
                )
            else:
                log(
                    f"[{_now()}] HDF5 streaming uses on-demand neighbor construction; "
                    "enable cache_neighbor_graphs to reuse exact topology across epochs."
                )
            train_data = HDF5AtomicDataDataset(
                stream_plan,
                stream_plan.train_indices,
                z_table=z_table,
                cutoff=float(model.cfg.r_max),
                topology_cache=topology_cache,
            )
            val_data = HDF5AtomicDataDataset(
                stream_plan,
                stream_plan.val_indices,
                z_table=z_table,
                cutoff=float(model.cfg.r_max),
                topology_cache=topology_cache,
            )
        neighbor_sample_size = min(16384, len(train_data))
        neighbor_sample_indices = np.linspace(
            0,
            max(0, len(train_data) - 1),
            num=neighbor_sample_size,
            dtype=np.int64,
        ) if neighbor_sample_size else np.empty((0,), dtype=np.int64)
        train_atoms = int(np.sum(
            train_data.atom_counts[neighbor_sample_indices], dtype=np.int64
        ))
        if train_data.edge_counts is not None:
            train_edges = int(np.sum(
                train_data.edge_counts[neighbor_sample_indices], dtype=np.int64
            ))
            avg_n = float(train_edges) / float(max(1, train_atoms))
        else:
            avg_n = float("nan")
        log(
            f"[{_now()}] Dataset streaming: train={len(train_data)} "
            f"val={len(val_data)} strategy={split_info['strategy']} "
            + (
                f"avg_neighbors/atom~{avg_n:.2f} (sampled); "
                if math.isfinite(avg_n) else ""
            )
            + "RAM retains only indices/masks; HDF5 graphs load per batch."
        )
    else:
        selected_cfgs = train_cfgs + val_cfgs
        selected_fields = train_fields + val_fields
        total_all = int(len(selected_cfgs))
        n_train_graphs = len(train_cfgs)
        if total_all <= 0:
            raise ValueError("No frames to train on after mode selection.")
        graph_cache_key = _graph_key(frame_keys, cfg, zs, model.cfg.r_max)
        cached_graphs = _cache.get(graph_cache_key) if graph_cache_key is not None else None
        graph_start = time.perf_counter()
        if cached_graphs is not None:
            data_all = list(cached_graphs)
            log(
                f"[{_now()}] Reused {len(data_all)} cached graphs "
                f"for cutoff={float(model.cfg.r_max):g}."
            )
        else:
            data_all = []
            emit_every = max(1, min(25, total_all // 10 or 1))
            if progress is not None:
                progress(
                    {
                        "type": "prep",
                        "task": "Build neighbor graphs",
                        "overall_frac": 0.05,
                        "current": 0,
                        "total": int(total_all),
                        "stage": "neighbor_list",
                    }
                )
            log(f"[{_now()}] Building {total_all} neighbor graphs ...")
            for i, (c, f) in enumerate(zip(selected_cfgs, selected_fields), start=1):
                if stop_flag is not None and stop_flag():
                    stopped = True
                    break
                data_all.append(_field_graph(c, f, z_table, model.cfg.r_max))
                if progress is not None and (
                    i == total_all or (i % emit_every == 0)
                ):
                    frac = 0.05 + 0.15 * (float(i) / float(max(1, total_all)))
                    progress(
                        {
                            "type": "prep",
                            "task": "Build neighbor graphs",
                            "overall_frac": float(max(0.0, min(1.0, frac))),
                            "current": int(i),
                            "total": int(total_all),
                            "stage": "neighbor_list",
                        }
                    )
            if not stopped and graph_cache_key is not None:
                for key in [
                    value
                    for value in _cache
                    if isinstance(value, tuple) and value and value[0] == "graphs"
                ]:
                    if key != graph_cache_key:
                        del _cache[key]
                _cache[graph_cache_key] = tuple(data_all)
            log(
                f"[{_now()}] Built {len(data_all)} neighbor graphs in "
                f"{time.perf_counter() - graph_start:.2f} s."
            )
        if stopped:
            return _cancelled_result("neighbor-graph construction")
        train_data = data_all[:n_train_graphs]
        val_data = data_all[n_train_graphs:]
        train_atoms = sum(int(graph.num_nodes) for graph in train_data)
        train_edges = sum(int(graph.edge_index.shape[1]) for graph in train_data)
        avg_n = float(train_edges) / float(max(1, train_atoms))
        del data_all, selected_cfgs, selected_fields
        gc.collect()
        log(
            f"[{_now()}] Dataset graphs: train={len(train_data)} "
            f"val={len(val_data)} strategy={split_info['strategy']} "
            f"avg_neighbors/atom={avg_n:.2f}"
        )

    # Zero-vacuum padding is a preprocessing step on the finished graphs.
    # Streamed datasets pad each batch as it is read; materialized lists pad
    # copies so a cached graph tuple is never modified in place.
    _pme_guard = bool(getattr(cfg.model, "enable_pme", False)) and vacuum_padding is None
    if isinstance(train_data, (HDF5AtomicDataDataset, CompositeAtomicDataDataset)):
        for dataset in (train_data, val_data):
            dataset.vacuum_padding = vacuum_padding
            dataset.zero_vacuum_guard = _pme_guard
    elif vacuum_padding is not None:
        train_data = _pad_zero_vacuum_graph_list(train_data, vacuum_padding)
        val_data = _pad_zero_vacuum_graph_list(val_data, vacuum_padding)

    _input_bad_samples: Dict[str, Dict[str, Any]] = {}
    # Release every materialized representation before optimization. Streamed
    # datasets retain only their compact plan plus disk-backed dataset objects.
    all_cfgs = all_fields = train_cfgs = train_fields = val_cfgs = val_fields = []
    static_cfgs = static_fields = resp_cfgs = resp_fields = []
    gc.collect()

    _ipa_freeze_teacher(model, ipa_mode)
    # Keep dead/fallback legacy heads registered in state_dict for strict
    # checkpoint transfer without spending optimizer/EMA/MLX VJP work on them.
    if getattr(model, "optical", None) is not None:
        if getattr(model.optical, "prior", None) is not None and hasattr(model.optical.prior, "gap"):
            model.optical.prior.gap.requires_grad_(False)
        if "static_em" in getattr(model, "socket_modules", {}):
            model.socket_modules["static_em"].requires_grad_(False)
    decay = float(cfg.weight_decay)
    if not math.isfinite(decay) or decay < 0.:
        raise ValueError("Weight decay must be finite and nonnegative.")
    ema = _ParameterEMA(cfg.ema_decay)
    log(f"[{_now()}] AdamW weight decay={decay:g} · validation EMA={ema.decay:g}")
    _use_groups = cfg.mode == "joint"
    _lr_g = _joint_ground_lr(cfg)
    _lr_r = cfg.lr_response if cfg.lr_response is not None else float(cfg.lr)
    _warmup_done = not (_use_groups and cfg.warmup_freeze_epochs > 0)
    if _use_groups:
        if not _warmup_done:
            model.freeze_ground()
        ground_ids = {id(p) for module in model._ground_modules() for p in module.parameters()}
        ground_parameters = [p for p in model.parameters() if id(p) in ground_ids]
        response_parameters = [p for p in model.parameters() if id(p) not in ground_ids and p.requires_grad]
        groups = _band_adam_groups(model, response_parameters, _lr_r, log)
        if _warmup_done:
            groups.insert(0, {"params": [p for p in ground_parameters if p.requires_grad], "lr": _lr_g})
        opt = torch.optim.AdamW(groups, weight_decay=decay)
    else:
        groups = _band_adam_groups(model, (p for p in model.parameters() if p.requires_grad), cfg.lr, log)
        opt = torch.optim.AdamW(groups, lr=float(cfg.lr), weight_decay=decay)

    if "exciton_bse" in getattr(model, "active_sockets", ()):
        eta = _bse_training_width(train_data, cfg, available_training_labels, log)
        cfg = replace(cfg, bse_resonant_eta_ev=eta)
    if _pristine_transition_start(model, cfg):
        log(f"[{_now()}] Initialized independent direct-gap increments on a pristine Base prior.")
    if cfg.mode != "base" and cfg.w_ipa > 0.:
        head = getattr(getattr(model,"optical",None),"ipa_reaction", None)
        if head is None or "linear_optics_rpa" not in model.active_sockets:
            raise ValueError("IPA supervision requires the linear optics socket")
        head.enabled.fill_(1.)
        log(f"[{_now()}] Learning bare IPA and local-field screening on the interband axis.")
    strength = _oscillator_training_start(model, cfg, available_training_labels)
    if strength is not None:
        log(f"[{_now()}] Atomic oscillator unit for new linear-response head: initial gain={strength:.5g}")
    elastic_axes = _elastic_scalar_axes(model)
    axis_parameters = _optical_axis_parameters(model, opt)
    moment_head = getattr(model.ground, "moment_coefficients", None)
    moment_origin = moment_head.detach().clone() if train_trace and moment_head is not None else None
    radial_operator = _moment_radial_operator(moment_head) if moment_origin is not None else None
    moment_metric = (moment_head.new_tensor(_moment_work_metric(model.ground.moment_cutoff))
                     if moment_head is not None and moment_head.requires_grad else None)
    _sched = _kai2_training_scheduler(opt, cfg.lr_scheduler, int(cfg.epochs), eta_min=1e-7)

    def _reduce_optimizer_learning_rates(
        optimizer: torch.optim.Optimizer,
    ) -> List[float]:
        updated: List[float] = []
        for group in optimizer.param_groups:
            group["lr"] = max(1e-8, float(group["lr"]) * _nonfinite_lr_decay)
            updated.append(float(group["lr"]))
        if _sched is not None:
            _sched.base_lrs = [
                max(1e-8, float(value) * _nonfinite_lr_decay)
                for value in _sched.base_lrs
            ]
            if hasattr(_sched, "_last_lr"):
                _sched._last_lr = list(updated)
        return updated

    def _prepare_retry_batch(batch: Any) -> None:
        batch.positions = batch.positions.detach()
        if hasattr(batch, "film_condition"):
            batch.film_condition = None
        if hasattr(batch, "film_activity"):
            batch.film_activity = None

    _max_nonfinite_recoveries = int(getattr(cfg, "nonfinite_recovery_attempts", 3))
    _last_validated_state: Dict[str, torch.Tensor] = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    _last_validated_epoch = 0
    _numerical_recoveries: List[Dict[str, Any]] = []
    _bad_samples: Dict[str, Dict[str, Any]] = {}
    _bad_validation_samples: Dict[str, Dict[str, Any]] = {}
    _skipped_occurrences = 0
    _skipped_validation_occurrences = 0
    _consecutive_bad_batches = 0

    # Main training loop for the multi-objective loss:
    #   L_total = L_E + L_F + L_mu + L_alpha
    prog_train_base = 0.20
    prog_train_span = 0.80

    _final_val_loss: float = float("inf")
    _final_val_fmae: float = float("inf")
    _final_val_emae: float = float("inf")
    _final_val_smae: float = float("inf")
    _best_val_loss: float = float("inf")
    _best_validation_score: float = float("inf")
    _best_has_mae = False
    _best_epoch: int = 0
    gap_threshold_mode = _gap_threshold_mode(cfg.gap_threshold_mode)
    fixed_gap_threshold = _gap_threshold(cfg.gap_fixed_threshold)
    _best_gap_calibration = _model_gap_calibration(model)
    if _best_gap_calibration and gap_threshold_mode == "fixed":
        _best_gap_calibration["threshold"] = fixed_gap_threshold
        _set_model_gap_calibration(model, _best_gap_calibration)
    base_mechanics = getattr(model, "base_validation_mechanics", None)
    best_diagnostics = {}
    step_loss_history = []
    _best_state: Optional[Dict[str, torch.Tensor]] = None
    _epochs_without_improvement = 0
    t0 = time.time()

    def _record_bad_sample(
        sample_id: str,
        *,
        epoch: int,
        step: int,
        phase: str,
        reason: BaseException,
    ) -> None:
        nonlocal _skipped_occurrences, _skipped_validation_occurrences
        key = str(sample_id)
        registry = (_bad_validation_samples if phase == "validation" else
                    _input_bad_samples if phase == "input" else _bad_samples)
        entry = registry.setdefault(
            key,
            {
                "sample_id": key,
                "first_epoch": int(epoch),
                "first_step": int(step),
                "phase": str(phase),
                "occurrences": 0,
                "reason": "",
            },
        )
        entry["occurrences"] = int(entry["occurrences"]) + 1
        entry["last_epoch"] = int(epoch)
        entry["last_step"] = int(step)
        entry["reason"] = f"{type(reason).__name__}: {reason}"[:2000]
        if phase == "validation":
            _skipped_validation_occurrences += 1
        elif phase != "input":
            _skipped_occurrences += 1

    def _enforce_bad_sample_limit() -> None:
        bad_count = len(set(_bad_samples) | set(_input_bad_samples))
        fraction_limit = max(
            1,
            int(math.ceil(_max_bad_fraction * max(1, len(train_data)))),
        )
        configured_limit = int(getattr(cfg, "max_bad_samples", 1000))
        effective_limit = min(configured_limit, fraction_limit)
        if bad_count > effective_limit:
            raise FloatingPointError(
                f"Aborting after {bad_count} unique invalid training samples; "
                f"the safety limit is {effective_limit} "
                f"(max_bad_samples={configured_limit}, "
                f"max_bad_sample_fraction={_max_bad_fraction:g}). This indicates "
                "a systematic model, unit, or dataset problem rather than an isolated record."
            )

    def _checked_optimizer_step(batch, result) -> None:
        """Apply one update and roll back any corrupted parameters or moments."""
        rows = None
        if (moment_origin is not None and moment_head.grad is not None
                and "phonon_trace" in result["weighted_terms"]):
            records = getattr(batch, "_trace_records", None) or _quantum_records(batch)
            use = [i for i, r in enumerate(records) if "phonon_freq_mev" in r.targets
                   and np.asarray(r.targets["phonon_freq_mev"][1]).all(-1).any()]
            if use:
                rows = _moment_affine_rows(batch, model.ground)
                rows = rows[torch.as_tensor(use, device=rows.device)]
        previous = (moment_head.detach().clone() if moment_metric is not None
                    and moment_head.grad is not None else None)
        try:
            _elastic_scalar_step(opt, elastic_axes, axis_parameters)
            if previous is not None:
                group = next(g for g in opt.param_groups if any(p is moment_head for p in g["params"]))
                if float(group["lr"]) > 0.:
                    with torch.no_grad():
                        step = moment_head-previous
                        if rows is not None:
                            step = _moment_radial_step(step, radial_operator)
                        moment_head.copy_(previous+step@moment_metric)
                    if rows is not None:
                        _moment_affine_prox_(moment_head, moment_origin, rows, previous=previous)
        except Exception as exc:
            if not _is_isolatable_numerical_exception(exc):
                raise
            model.load_state_dict(_last_validated_state, strict=True)
            pending_quantum.update(supervised_sockets)
            opt.state.clear()
            ema.shadow.clear()
            updated_lrs = _reduce_optimizer_learning_rates(opt)
            raise _BadSampleError(
                "optimizer_exception",
                f"{type(exc).__name__}: {exc}; restored epoch "
                f"{_last_validated_epoch}, lr={updated_lrs}",
            ) from exc
        bad_model = _nonfinite_model_state_names(model)
        bad_optimizer = _nonfinite_optimizer_state_names(opt)
        if not bad_model and not bad_optimizer:
            ema.update(model)
            return
        model.load_state_dict(_last_validated_state, strict=True)
        pending_quantum.update(supervised_sockets)
        opt.state.clear()
        ema.shadow.clear()
        updated_lrs = _reduce_optimizer_learning_rates(opt)
        raise _BadSampleError(
            "nonfinite_optimizer_update",
            f"model={bad_model or ['finite']} optimizer="
            f"{bad_optimizer or ['finite']}; restored epoch "
            f"{_last_validated_epoch}, lr={updated_lrs}",
        )

    band_trial = _band_training_trial(model, cfg, available_training_labels, stream_plan, composite_plan, train_data)
    if band_trial is not None:
        log(f"[{_now()}] Shared atomic-limit initialization from {band_trial[2]} training spectra")
    supervised_sockets = set(getattr(model, "active_sockets", ())) & {"band_hamiltonian", "epc_socket"}
    pending_quantum = supervised_sockets.copy()
    if ipa_mode in ("pretrain", "residual"):
        pending_quantum.discard("band_hamiltonian")
    epc_schedule = _epc_schedule(cfg, available_training_labels) if "epc_socket" in pending_quantum else None
    k_count = getattr(cfg, "band_k_samples", None) or 0
    if isinstance(k_count, bool) or int(k_count) != k_count or k_count < 0:
        raise ValueError("band_k_samples must be a nonnegative integer")
    k_count = int(k_count) if "band_hamiltonian" in pending_quantum else 0
    if k_count:
        log(f"[{_now()}] Pointwise bands use {k_count} k samples where feasible. Validation uses the full mesh.")

    def _forward_loss_backward(
        batch: Any,
        *,
        response_weight_mu: float,
        response_weight_alpha: float,
    ) -> Dict[str, Any]:
        """Run one finite training calculation without mutating optimizer state."""
        use_response_terms = _workflow_uses_response_terms(cfg)
        stationary = _phonon_stationary_masks(batch, cfg)
        if use_response_terms and epc_schedule is not None:
            batch = _epc_training_view(batch, cfg, epoch, step, epc_schedule)
        batch._pes_dynamical = bool(train_dynamical and _warmup_done)
        batch._pes_envelope = (train_trace and _warmup_done and cfg.mode == "joint" and
                               _phonon_envelope_budget(_quantum_records(batch), cfg.dynamical_probes))
        # Resolve global inter-manifold gaps before stochastic k thinning.
        if use_response_terms and pending_quantum:
            moved = _quantum_first_trial(model, _quantum_records(batch) or (), cfg, pending_quantum,
                                         batch=batch, band_trial=band_trial)
            if moved:
                log(f"[{_now()}] First supervised spectral search direction on flat heads {moved}")
        if use_response_terms and k_count:
            batch = _band_training_view(batch, k_count, cfg.seed, epoch, step)
        batch._quantum_label_filter = batch._band_spectral_labels = True
        need_energy = bool(cfg.w_energy > 0.0 and _batch_has_label(batch, "energy"))
        need_forces = bool(cfg.mode != "response" and cfg.w_forces > 0.0 and _batch_has_label(batch, "forces"))
        need_volume_stress = bool(cfg.mode != "response" and cfg.w_stress > 0.0 and _batch_has_label(batch, "stress"))
        need_stress = bool(need_volume_stress or _needs_dimensional_stress(batch, cfg))
        need_mu = bool(cfg.w_dipole > 0.0 and _batch_has_label(batch, "dipole"))
        need_alpha = bool(
            cfg.w_polarizability > 0.0
            and _batch_has_label(batch, "polarizability")
        )
        need_bec = bool(
            (cfg.w_bec > 0.0 or cfg.w_bec_sum_rule > 0.0)
            and _batch_has_label(batch, "bec")
        )
        need_piezoelectric = bool(
            cfg.w_piezoelectric > 0.0
            and _batch_has_label(batch, "piezoelectric")
        )
        need_magnetoelastic = bool(
            cfg.w_magnetoelastic > 0.0
            and _batch_has_label(batch, "magnetoelastic_stress")
            and _batch_has_label(batch, "reference_spins")
        )
        options: Dict[str, Any] = {
            "training": True,
            "compute_forces": need_forces or stationary[0] is not None,
            "compute_stress": need_stress or stationary[1] is not None,
            "compute_bec": need_bec,
            "compute_piezoelectric": need_piezoelectric,
            "compute_stress_components": False,
            "compute_magnetoelastic": need_magnetoelastic,
            "use_response_terms": use_response_terms,
            "retain_graph": bool(
                need_forces
                or need_stress
                or stationary[0] is not None or stationary[1] is not None
                or need_piezoelectric
                or need_magnetoelastic
            ),
        }
        if isinstance(model, MixedGranularityE3GNN):
            options.update(compute_dipole=need_mu, compute_polarizability=need_alpha,
                           compute_effective_field=bool(cfg.w_effective_field > 0. and
                                                        _batch_has_label(batch, "effective_field")))
        _prepare_retry_batch(batch)
        if isinstance(model, MixedGranularityE3GNN):
            batch._bse_train_eta = cfg.bse_resonant_eta_ev
            optics_grids = {}
            batch._ionic_anchor_rows = _ionic_anchor_rows(model,batch,cfg,epoch,step) if use_response_terms else None
            for name, weight_name in (("ipa", "w_ipa"), ("rpa", "w_rpa"), ("bse", "w_bse"),
                                      ("shg", "w_shg")):
                if float(getattr(cfg, weight_name, 0.0)) <= 0.0:
                    continue
                grid = getattr(batch, f"{name}_energy", None)
                mask = getattr(batch, f"{name}_spectrum_mask", None)
                if grid is None or (mask is not None and not bool(mask.any())):
                    continue
                optics_grids[name] = _observed_photon_grid(batch,name,grid)
            _ipa_prepare_grids(optics_grids, batch, cfg,epoch=epoch,
                               seed=(int(cfg.seed)+1000003*int(epoch)+7919*int(step)) % (2**63))
            if optics_grids:
                options["optics_grids"] = optics_grids
        try:
            out = _fit_forward(model, batch, options, need_energy)
        except Exception as exc:
            if _is_isolatable_numerical_exception(exc):
                raise _BadSampleError("forward_exception", str(exc)) from exc
            raise
        bad_outputs = _nonfinite_output_names(out)
        if bad_outputs:
            raise _BadSampleError(
                "nonfinite_forward", f"non-finite outputs={bad_outputs}"
            )

        loss = torch.zeros(
            (), dtype=batch.positions.dtype, device=batch.positions.device
        )
        metrics: Dict[str, Any] = {
            "energy": (0.0, 0),
            "forces": (0.0, 0),
            "stress": (0.0, 0),
            "extra": {},
        }
        weighted_terms = {}
        try:
            if need_energy:
                prediction = out["energy"]
                counts = ((batch.ptr[1:] - batch.ptr[:-1]).to(prediction)
                          if hasattr(batch, "ptr") and batch.ptr.numel() > 1
                          else torch.ones_like(prediction))
                energy_weight = _expanded_property_weight(batch, "energy", prediction, atomwise=False)
                e_pred, e_ref = _fit_energy_pair(out, batch, counts)
                term = _configured_energy_loss(e_pred, e_ref, energy_weight, cfg)
                loss = loss + float(cfg.w_energy) * term
                weighted_terms["energy"] = float(cfg.w_energy) * float(term.detach())
                metrics["extra"]["objective_energy"] = (float(term.detach()), 1)
                metrics["energy"] = _masked_mae_statistics(e_pred, e_ref, energy_weight)
            if need_forces:
                target_forces = batch.forces.to(out["forces"].dtype)
                force_weight = _expanded_property_weight(
                    batch, "forces", out["forces"], atomwise=True
                )
                _use_force_strata = (cfg.balance_force_stress_batches
                                     if getattr(cfg, "stratify_force_weights", None) is None
                                     else bool(cfg.stratify_force_weights))
                train_force_weight = (_stratified_force_weights(batch, target_forces, force_weight)
                                      if _use_force_strata else force_weight)
                term = _configured_force_loss(
                    out["forces"], target_forces, train_force_weight, cfg
                )
                loss = loss + float(cfg.w_forces) * term
                weighted_terms["forces"] = float(cfg.w_forces) * float(term.detach())
                metrics["extra"]["objective_forces"] = (float(term.detach()), 1)
                metrics["forces"] = _masked_mae_statistics(
                    out["forces"], target_forces, force_weight
                )
            if need_volume_stress:
                target_stress = torch.as_tensor(
                    batch.stress,
                    dtype=out["stress"].dtype,
                    device=out["stress"].device,
                ).reshape_as(out["stress"])
                stress_weight = _expanded_property_weight(
                    batch, "stress", out["stress"], atomwise=False
                ) * _volume_stress_mask(batch, out["stress"])
                term = _configured_stress_loss(
                    out["stress"], target_stress, stress_weight, cfg
                )
                loss = loss + float(cfg.w_stress) * term
                weighted_terms["stress"] = float(cfg.w_stress) * float(term.detach())
                metrics["extra"]["objective_stress_3d"] = (float(term.detach()), 1)
                metrics["stress"] = _masked_mae_statistics(
                    _symmetric_tensor_components(out["stress"]),
                    _symmetric_tensor_components(target_stress),
                    stress_weight,
                )
            if need_mu:
                target_mu = (
                    batch.dipole.squeeze(1)
                    if batch.dipole.ndim == 3 else batch.dipole
                )
                mu_weight = _expanded_property_weight(
                    batch, "dipole", out["dipole"], atomwise=False
                )
                mu_weight = _absolute_dipole_weights(batch, mu_weight, cfg.model)
                target_mu = target_mu.to(out["dipole"].dtype)
                term = response_weight_mu * _configured_huber_or_mse(
                    out["dipole"], target_mu, mu_weight, cfg, "dipole_huber_delta"
                )
                weighted_terms["dipole"] = float(term.detach())
                loss = loss + term
                metrics["extra"]["dipole"] = _masked_mae_statistics(
                    out["dipole"], target_mu, mu_weight
                )
            if need_alpha:
                target_alpha = (
                    batch.polarizability.squeeze(1)
                    if batch.polarizability.ndim == 4
                    else batch.polarizability
                )
                alpha_weight = _expanded_property_weight(
                    batch,
                    "polarizability",
                    out["polarizability"],
                    atomwise=False,
                )
                target_alpha = target_alpha.to(out["polarizability"].dtype)
                term = response_weight_alpha * _configured_huber_or_mse(
                    out["polarizability"], target_alpha, alpha_weight, cfg, "polarizability_huber_delta"
                )
                weighted_terms["polarizability"] = float(term.detach())
                loss = loss + term
                metrics["extra"]["polarizability"] = _masked_mae_statistics(
                    out["polarizability"], target_alpha, alpha_weight
                )
            additional_loss, additional_metrics = _additional_physics_loss(
                out, batch, cfg, weighted_terms=weighted_terms
            )
            loss = loss + additional_loss
            metrics["extra"].update(additional_metrics)
            if need_stress:
                dimensional_loss, dimensional_metrics = _dimensional_stress_loss(
                    out, batch, cfg, record_objectives=True,
                )
                loss = loss + dimensional_loss
                metrics["extra"].update(dimensional_metrics)
                for name in _DIMENSIONAL_STRESS_TARGETS:
                    if "objective_" + name in dimensional_metrics:
                        weighted_terms[name] = getattr(cfg, "w_" + name) * dimensional_metrics["objective_" + name][0]
            if any(mask is not None for mask in stationary):
                for key, values in _phonon_stationarity(out, batch, cfg, stationary).items():
                    term = values.mean()
                    loss = loss + term
                    weighted_terms[key] = float(term.detach())
                    metrics["extra"]["objective_"+key] = (float(values.detach().sum()), values.numel())
                    # Match validation: mean of cell RMS values, independent
                    # of the penalty weight, not RMS of the entire batch.
                    name = "equilibrium_force_rms" if key == "phonon_force_penalty" else "equilibrium_virial_rms"
                    rms = (values.detach()/float(getattr(cfg, key))).sqrt()
                    metrics["extra"][name] = (float(rms.sum()), rms.numel())
            if train_dynamical and _warmup_done:
                dyn_loss, stats = _dynamical_training_term(model, batch, cfg, out, training=True, epoch=epoch, step=step)
                if dyn_loss is not None:
                    loss = loss+dyn_loss
                    weighted_terms["dynamical_short"] = float(dyn_loss.detach())
                    metrics["extra"].update(stats)
            if train_trace and _warmup_done:
                trace_loss, stats = _phonon_trace_training_term(model, batch, cfg, out, training=True,
                                                                epoch=epoch, step=step)
                if trace_loss is not None:
                    loss = loss+trace_loss
                    weighted_terms["phonon_trace"] = float(trace_loss.detach())
                    metrics["extra"].update(stats)
            quantum_loss, quantum_metrics = _quantum_loss(out, batch, cfg, training=True, model=model)
            if quantum_loss is not None:
                loss = loss + quantum_loss
                weighted_terms["electronic_epc"] = float(quantum_loss.detach())
            metrics["extra"].update(quantum_metrics)
            teacher = getattr(batch, "band_teacher", None)
            if (teacher is None and "linear_optics_rpa" in getattr(model, "active_sockets", ())
                    and _quantum_weight(cfg, "w_band_distillation") > 0.):
                teacher = _band_training_teacher(out, batch, cfg)
            if teacher is not None and use_response_terms:
                if "linear_optics_rpa" not in getattr(model, "active_sockets", ()):
                    raise ValueError("A DFT band teacher requires the electronic prior to be active")
                distillation = _quantum_weight(cfg, "w_band_distillation")*BandHamiltonianSocket.distillation_loss(out, teacher)
                loss = loss + distillation
                weighted_terms["band_distillation"] = float(distillation.detach())
                metrics["extra"]["objective_band_distillation"] = (float(distillation.detach()), 1)
            non_optical_loss = loss
            if isinstance(model, MixedGranularityE3GNN):
                optical_loss, optical_metrics = _stage_b_optical_loss(
                    out, batch, cfg, model
                )
                loss = loss + optical_loss
                metrics["extra"].update(optical_metrics)
                weighted_terms.update(_weighted_optical_terms(optical_metrics, cfg))
                if cfg.mode != "base":
                    _collect_gap_validation(metrics.setdefault("gap_records", []), out, batch, model)
        except Exception as exc:
            if _is_isolatable_numerical_exception(exc):
                raise _BadSampleError("loss_exception", str(exc)) from exc
            raise
        if not bool(torch.isfinite(loss.detach()).all().cpu()):
            raise _BadSampleError("nonfinite_loss", "loss assembly is non-finite")
        # Release ordinary activations before building the independent probe
        # graphs. Both backwards accumulate into the SAME gradients before
        # one finite check, one clip and one optimizer update.
        have_grad = loss.requires_grad
        try:
            if have_grad:
                loss.backward()
            if train_elastic and _warmup_done and _elastic_training_weight(cfg, epoch, step):
                if not elastic_budget.ready:
                    metrics["extra"]["elastic_skip_budget_batch"] = (1., 1)
                else:
                    started = time.perf_counter()
                    accepted = []
                    reuse = need_forces and not model.cfg.chem_aug_prob
                    elastic_term, stats = _elastic_training_term(
                        model, batch, cfg, epoch, step, accepted=accepted,
                        predicted_forces=out["forces"].detach() if reuse else None)
                    metrics["extra"].update(stats)
                    if elastic_term is not None:
                        if not torch.isfinite(elastic_term.detach()):
                            raise _BadSampleError("nonfinite_loss", "nonfinite elastic consistency")
                        elastic_term.backward()
                        have_grad = True
                        loss = loss.detach() + elastic_term.detach()
                        non_optical_loss = non_optical_loss.detach() + elastic_term.detach()
                        weighted_terms["elastic_consistency"] = float(elastic_term.detach())
                    metrics["elastic_seconds"] = time.perf_counter() - started
                    metrics["elastic_samples"] = accepted
        except Exception as exc:
            if _is_isolatable_numerical_exception(exc):
                raise _BadSampleError("backward_exception", str(exc)) from exc
            raise
        if have_grad:
            if "phonon_trace" in weighted_terms or "dynamical_short" in weighted_terms:
                _moment_common_direction_(model.ground)
            _elastic_scalar_pullback_(elastic_axes)
            _optical_axis_gradients_(axis_parameters)
            grad_norm = _clip_grad_norm_stable(
                model.parameters(), float(cfg.grad_clip_norm)
            )
            if not math.isfinite(grad_norm):
                # The safe norm already checks every gradient before
                # modifying any of them. Count bad elements on failure only.
                bad_parameters = _nonfinite_gradient_parameters(model)
                if bad_parameters:
                    raise _BadSampleError("nonfinite_gradient", f"parameters={bad_parameters}")
                raise _BadSampleError(
                    "gradient_norm_overflow",
                    "individual gradients are finite but their norm overflowed",
                )
        metrics["step_loss"] = float(loss.detach())
        metrics["sample_ids"] = _batch_structure_ids(batch)
        metrics["parent_ids"] = list(getattr(batch, "parent_id", metrics["sample_ids"]))
        metrics["weighted_terms"] = weighted_terms
        metrics["loss"] = float(non_optical_loss.detach().cpu())
        return metrics

    def _validation_forward_with_quarantine(
        batch: Any,
        *,
        options: Dict[str, Any],
        sample_ids: Sequence[str],
        epoch: int,
        step: int,
    ) -> Tuple[Optional[Any], Optional[Dict[str, torch.Tensor]]]:
        """Run validation once, isolating only individually reproducible faults."""
        def calculate(selected: Any, *, probe=False) -> Dict[str, torch.Tensor]:
            # Re-collation after input isolation does not carry private batch
            # attributes. Reinstall the exact scoring contract on *every* try.
            # A diagnostic replay neither drops a grid nor advances counters.
            selected._quantum_label_filter = selected._band_spectral_labels = True
            selected._epc_label_outputs = True
            selected._pes_dynamical = train_dynamical
            selected._pes_envelope = (train_trace and cfg.mode == "joint" and
                                      _phonon_envelope_budget(_quantum_records(selected), cfg.dynamical_probes))
            selected._bse_train_eta = cfg.bse_resonant_eta_ev
            selected._validation_band_stats = {}
            try:
                prediction = _validation_values(_fit_forward(model, selected, options, need_energy))
            except Exception as exc:
                if _is_isolatable_numerical_exception(exc):
                    raise _BadSampleError(
                        "validation_forward_exception", str(exc)
                    ) from exc
                raise
            bad_outputs = _nonfinite_output_names(prediction)
            if bad_outputs:
                del prediction
                raise _BadSampleError(
                    "nonfinite_validation_forward",
                    f"non-finite outputs={bad_outputs}",
                )
            if not probe:
                for key, count in selected._validation_band_stats.items():
                    _val_bands[key] = _val_bands.get(key, 0)+count
            return prediction

        try:
            return batch, calculate(batch)
        except _BadSampleError as batch_error:
            if not bool(getattr(cfg, "skip_bad_samples", True)):
                raise FloatingPointError(
                    f"{batch_error.kind} at validation epoch={epoch}, step={step}; "
                    f"{_batch_structure_summary(batch)}; {batch_error.detail}"
                ) from batch_error
            graphs = _split_graph_batch(batch)
            valid_graphs: List[AtomicData] = []
            invalid_ids: List[str] = []
            for graph_index, graph in enumerate(graphs):
                sample_id = (
                    str(sample_ids[graph_index])
                    if graph_index < len(sample_ids)
                    else f"validation-{epoch}-{step}-{graph_index}"
                )
                single = _TGBatch.from_data_list([graph]).to(device)
                try:
                    calculate(single, probe=True)
                    valid_graphs.append(graph)
                except _BadSampleError as sample_error:
                    _record_bad_sample(
                        sample_id,
                        epoch=epoch,
                        step=step,
                        phase="validation",
                        reason=sample_error,
                    )
                    invalid_ids.append(sample_id)
                finally:
                    del single
            if not invalid_ids:
                del graphs, valid_graphs
                raise FloatingPointError(
                    f"Validation batch failed at epoch={epoch}, step={step}, but "
                    "every structure is finite when evaluated independently. This "
                    "is a systemic batching/backend failure and will not be hidden "
                    "by skipping scientific records."
                ) from batch_error
            log(
                f"[{_now()}] WARN: excluded {len(invalid_ids)} individually "
                f"invalid validation structure(s) at epoch={epoch}, step={step}: "
                f"{invalid_ids[:8]}."
            )
            del batch, graphs
            if not valid_graphs:
                return None, None
            rebuilt = _TGBatch.from_data_list(valid_graphs).to(device)
            del valid_graphs
            try:
                return rebuilt, calculate(rebuilt)
            except _BadSampleError as residual_error:
                del rebuilt
                raise FloatingPointError(
                    f"Validation remained non-finite after removing individually "
                    f"reproducible bad samples at epoch={epoch}, step={step}; "
                    f"{residual_error.detail}"
                ) from residual_error

    # ------------------------------------------------------------------
    # Per-epoch artifact setup: checkpoints, regression plots, MAE chart.
    # Skipped when save_epoch_artifacts=False (e.g. AutoSearch trials).
    # ------------------------------------------------------------------
    _out_p_base = Path(str(cfg.out_ckpt)).expanduser()
    if not _out_p_base.is_absolute():
        _out_p_base = Path(__file__).resolve().parent / _out_p_base
    # Use the checkpoint stem as the subdirectory name so base/response/joint
    # stages each get their own folder (e.g. train/model_base/, train/model_resp/).
    _train_dir = _out_p_base.parent / "train" / _out_p_base.stem
    _plots_dir = _train_dir / "plots"
    _epoch_train_loss_hist: List[float] = []
    _epoch_val_loss_hist: List[float] = []
    _epoch_emae_hist: List[float] = []
    _epoch_fmae_hist: List[float] = []
    _epoch_smae_hist: List[float] = []
    _epoch_force_stats: List[Dict[str, float]] = []
    _epoch_multitask_hist: Dict[str, Dict[str, List[float]]] = {}
    _epoch_residual_hist: Dict[str, List[float]] = {}
    _epoch_memory_hist: List[Dict[str, float]] = []
    _HAS_MPL = False
    _scatter_clip_lo = 2.0
    _scatter_clip_hi = 98.0
    if cfg.save_epoch_artifacts:
        _train_dir.mkdir(parents=True, exist_ok=True)
        _plots_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_epoch_artifacts and bool(getattr(cfg, "save_epoch_plots", True)):
        try:
            import matplotlib                          # type: ignore[import]
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt           # type: ignore[import]
            _HAS_MPL = True
        except ImportError:
            log(f"[{_now()}] WARN: matplotlib not available — per-epoch plots disabled")

    def _subsample_pairs(
        actual: np.ndarray,
        pred: np.ndarray,
        *,
        max_points: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Keep at most ``max_points`` paired samples for lightweight plotting."""
        if actual.size <= max_points or pred.size <= max_points:
            return actual, pred
        ridx = np.random.default_rng(seed).choice(actual.size, max_points, replace=False)
        return actual[ridx], pred[ridx]

    def _global_limits(actual: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
        """Return a symmetric plotting range that covers both axes."""
        lo = float(min(actual.min(), pred.min()))
        hi = float(max(actual.max(), pred.max()))
        if not np.isfinite(lo) or not np.isfinite(hi):
            return -1.0, 1.0
        if hi <= lo:
            pad = max(1e-6, abs(lo) * 0.05 + 1e-6)
            return lo - pad, hi + pad
        pad = 0.03 * (hi - lo)
        return lo - pad, hi + pad

    def _clipped_pairs(
        actual: np.ndarray,
        pred: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, Tuple[float, float]]:
        """Clip scatter pairs to the central percentile window of the actual values."""
        lo = float(np.percentile(actual, _scatter_clip_lo))
        hi = float(np.percentile(actual, _scatter_clip_hi))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return actual, pred, 0, _global_limits(actual, pred)
        in_view = (
            (actual >= lo) & (actual <= hi) &
            (pred >= lo) & (pred <= hi)
        )
        hidden = int((~in_view).sum())
        if not np.any(in_view):
            return actual, pred, 0, _global_limits(actual, pred)
        return actual[in_view], pred[in_view], hidden, (lo, hi)

    def _plot_regression_panel(
        ax,
        *,
        actual: Optional[np.ndarray],
        pred: Optional[np.ndarray],
        color: str,
        xlabel: str,
        ylabel: str,
        title: str,
        limits: Optional[Tuple[float, float]] = None,
        point_size: float = 8.0,
        point_alpha: float = 0.35,
    ) -> None:
        """Draw one actual-vs-predicted regression scatter panel."""
        if actual is None or pred is None or actual.size == 0 or pred.size == 0:
            ax.text(0.5, 0.5, "No validation data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.2)
            return
        lo, hi = limits if limits is not None else _global_limits(actual, pred)
        ax.scatter(actual, pred, s=point_size, alpha=point_alpha, color=color, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "--", color="#111111", lw=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        ax.grid(True, alpha=0.25)
        try:
            ax.set_aspect("equal", adjustable="box")
        except Exception:
            pass

    def _stream_mean_std(sum_v: float, sq_sum_v: float, count_v: int) -> Tuple[float, float]:
        """Recover mean/std from streaming accumulators without storing all samples."""
        if count_v <= 0:
            return float("nan"), float("nan")
        mean_v = float(sum_v) / float(count_v)
        var_v = max(0.0, float(sq_sum_v) / float(count_v) - mean_v * mean_v)
        return mean_v, math.sqrt(var_v)

    loader, v_loader = _training_loaders(train_data, val_data, cfg, device, _validation_targets, log)
    def _log_mps_batch_plan(name: str, selected_loader: Any, count: int) -> None:
        sampler = getattr(selected_loader, "batch_sampler", None)
        if bool(getattr(sampler, "lazy_plan", False)):
            edge_budget = getattr(sampler, "edge_budget", None)
            exact_steps = int(len(selected_loader))
            mean_edges = float(getattr(sampler, "sampled_mean_edges", float("nan")))
            log(
                f"[{_now()}] Batch plan [mps/{name}]: lazy exact streaming; "
                f"requested_structures={int(getattr(sampler, 'requested_batch_size', cfg.batch_size))} "
                f"exact_steps={exact_steps}"
                + (
                    f" edge_budget={int(edge_budget)} sampled_mean_edges={mean_edges:.0f}"
                    if edge_budget is not None and math.isfinite(mean_edges)
                    else ""
                )
                + "; batches are emitted incrementally and every structure is retained."
            )
            return
        edge_loads = getattr(sampler, "edge_loads", None)
        structure_loads = getattr(sampler, "structure_loads", None)
        if not edge_loads or not structure_loads:
            return
        requested_bs = int(getattr(sampler, "requested_batch_size", cfg.batch_size))
        edge_budget = int(getattr(sampler, "edge_budget", 0))
        structure_only_steps = int(math.ceil(count / requested_bs)) if count else 0
        extra_edge_steps = max(0, len(structure_loads) - structure_only_steps)
        full_steps = sum(int(size >= requested_bs) for size in structure_loads)
        underfilled_steps = len(structure_loads) - full_steps
        oversized = int(getattr(sampler, "oversized_structures", 0))
        log(
            f"[{_now()}] Batch plan [mps/{name}]: requested_structures={requested_bs} "
            f"steps={len(structure_loads)} structure_only_steps={structure_only_steps} "
            f"extra_edge_budget_steps={extra_edge_steps}; "
            f"structures/step mean={np.mean(structure_loads):.2f} "
            f"min={min(structure_loads)} max={max(structure_loads)}; "
            f"edge_budget={edge_budget} edges/step mean={np.mean(edge_loads):.0f} "
            f"max={max(edge_loads)}; full_steps={full_steps} "
            f"underfilled_steps={underfilled_steps} "
            f"oversized_single_structures={oversized}."
        )

    if device.type == "mps":
        _log_mps_batch_plan("train", loader, len(train_data))
        _log_mps_batch_plan("validation", v_loader, len(val_data))
        log(
            f"[{_now()}] MPS batching uses exact graphs and all structures; "
            "the edge budget only bounds unified-memory work per step."
        )
    else:
        _effective_bs = max(
            1, min(int(cfg.batch_size), len(train_data) if train_data else 1)
        )
        log(
            f"[{_now()}] Batch plan [{device.type}]: "
            f"requested_structures={int(cfg.batch_size)} "
            f"effective_structures={_effective_bs} steps={len(loader)}; "
            "standard structure-count batching (no edge-budget split)."
        )

    elastic_budget = _ElasticWorkBudget(cfg.elastic_time_budget)
    validation_topology = _StrainTopologyCache() if cfg.mode!="response" else None
    relaxed_ids = set()
    for epoch in range(1, int(cfg.epochs) + 1):
        if stop_flag and stop_flag():
            stopped = True
            break

        # End warmup by reintroducing the ground branch into optimization.
        if not _warmup_done and epoch > getattr(cfg, "warmup_freeze_epochs", 0):
            model.unfreeze_ground()
            opt.add_param_group({"params": [p for p in ground_parameters if p.requires_grad], "lr": _lr_g})
            _warmup_done = True
            log(f"[{_now()}] Warmup done — base unfrozen at epoch {epoch}")
            _sched = _kai2_training_scheduler(opt, cfg.lr_scheduler, int(cfg.epochs) - epoch + 1, eta_min=1e-7)

        # Linearly ramp response-target weights when requested.
        _t = (epoch - 1) / max(1, int(cfg.epochs) - 1)
        _w_mu = float(cfg.w_dipole) + _t * (
            float(cfg.w_dipole_final) - float(cfg.w_dipole)
            if cfg.w_dipole_final is not None else 0.0
        )
        _w_alpha = float(cfg.w_polarizability) + _t * (
            float(cfg.w_polarizability_final) - float(cfg.w_polarizability)
            if cfg.w_polarizability_final is not None else 0.0
        )

        model.train()
        train_loss = 0.0
        update_count, update_sum, peak_step = 0, 0., {}
        train_batches_used = 0
        train_fmae_sum = 0.0;  train_fmae_n = 0
        train_smae_sum = 0.0;  train_smae_n = 0
        train_emae_sum = 0.0;  train_emae_n = 0
        train_extra_metrics: Dict[str, List[float]] = {}
        train_gap_records: List[np.ndarray] = []
        ordinary_seconds = probe_seconds = 0.
        n_steps = max(1, len(loader))
        total_steps_global = int(cfg.epochs) * int(n_steps)
        for step, payload in enumerate(loader, start=1):
            if stop_flag and stop_flag():
                stopped = True
                break
            batch = _consume_training_payload(payload, cfg, _record_bad_sample, epoch, step, "input")
            del payload
            _enforce_bad_sample_limit()
            if batch is None:
                continue
            original_graphs: Optional[List[AtomicData]] = None
            original_ids = _batch_structure_ids(batch)
            step_started = time.perf_counter()
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            try:
                result = _forward_loss_backward(
                    batch,
                    response_weight_mu=_w_mu,
                    response_weight_alpha=_w_alpha,
                )
                _checked_optimizer_step(batch, result)
                _consecutive_bad_batches = 0
                accepted_results = [result]
            except _BadSampleError as batch_error:
                opt.zero_grad(set_to_none=True)
                retry_error = batch_error
                accepted_results = []
                # A backend/kernel fault can be transient. Retry the untouched
                # batch once before classifying any scientific record as bad.
                if _max_nonfinite_recoveries > 0:
                    _release_mps_cache()
                    try:
                        result = _forward_loss_backward(
                            batch,
                            response_weight_mu=_w_mu,
                            response_weight_alpha=_w_alpha,
                        )
                        _checked_optimizer_step(batch, result)
                        accepted_results = [result]
                        _consecutive_bad_batches = 0
                        recovery = {
                            "epoch": int(epoch),
                            "step": int(step),
                            "attempt": 1,
                            "source": "same unchanged batch/model state",
                            "outputs": [batch_error.kind],
                            "learning_rates": [
                                float(group["lr"]) for group in opt.param_groups
                            ],
                        }
                        _numerical_recoveries.append(recovery)
                        log(
                            f"[{_now()}] Numerical recovery "
                            f"{len(_numerical_recoveries)}: epoch={epoch} "
                            f"step={step}, transient {batch_error.kind}; "
                            "retrying the same batch succeeded."
                        )
                    except _BadSampleError as repeated_error:
                        opt.zero_grad(set_to_none=True)
                        retry_error = repeated_error
                if accepted_results:
                    pass
                elif not bool(getattr(cfg, "skip_bad_samples", True)):
                    raise FloatingPointError(
                        f"{retry_error.kind} at epoch={epoch}, step={step}. "
                        f"{_batch_structure_summary(batch)}; {retry_error.detail}"
                    ) from retry_error
                if accepted_results:
                    original_graphs = None
                else:
                    original_graphs = _split_graph_batch(batch)
                del batch
                _release_mps_cache()
                newly_bad: List[str] = []
                for graph_index, graph in enumerate(original_graphs or []):
                    sample_id = (
                        original_ids[graph_index]
                        if graph_index < len(original_ids)
                        else f"epoch-{epoch}-step-{step}-graph-{graph_index}"
                    )
                    if sample_id in _bad_samples:
                        _record_bad_sample(
                            sample_id,
                            epoch=epoch,
                            step=step,
                            phase="train",
                            reason=retry_error,
                        )
                        continue
                    single = _TGBatch.from_data_list([graph]).to(device)
                    opt.zero_grad(set_to_none=True)
                    try:
                        single_result = _forward_loss_backward(
                            single,
                            response_weight_mu=_w_mu,
                            response_weight_alpha=_w_alpha,
                        )
                        _checked_optimizer_step(single, single_result)
                        accepted_results.append(single_result)
                    except _BadSampleError as sample_error:
                        opt.zero_grad(set_to_none=True)
                        _record_bad_sample(
                            sample_id,
                            epoch=epoch,
                            step=step,
                            phase="train",
                            reason=sample_error,
                        )
                        newly_bad.append(sample_id)
                    finally:
                        del single
                        _release_mps_cache()
                if newly_bad:
                    log(
                        f"[{_now()}] WARN: isolated and skipped {len(newly_bad)} "
                        f"invalid structure(s) at epoch={epoch}, step={step}: "
                        f"{newly_bad[:8]}; batch_failure={batch_error.kind}."
                    )
                    if progress is not None:
                        progress(
                            {
                                "type": "bad_samples",
                                "epoch": int(epoch),
                                "step": int(step),
                                "sample_ids": list(newly_bad),
                                "unique_bad_samples": len(_bad_samples),
                            }
                        )
                _enforce_bad_sample_limit()
                if accepted_results:
                    _consecutive_bad_batches = 0
                else:
                    _consecutive_bad_batches += 1
                    if _consecutive_bad_batches >= 8:
                        raise FloatingPointError(
                            "Eight consecutive batches contained no numerically valid "
                            "structures; refusing to mask a systematic divergence."
                        )

            if train_elastic and accepted_results:
                elapsed = time.perf_counter() - step_started
                spent = sum(r.get("elastic_seconds", 0.) for r in accepted_results)
                ordinary_seconds += elastic_budget.charge(elapsed, spent)
                probe_seconds += spent
                for r in accepted_results:
                    for i, kind in r.get("elastic_samples", ()):
                        if kind == "relaxed" and i < len(r["sample_ids"]):
                            sample_id = r["sample_ids"][i]
                            if sample_id and not sample_id.startswith("unknown-"):
                                relaxed_ids.add(sample_id)
            if accepted_results:
                train_batches_used += 1
                train_loss += float(np.mean(
                    [float(result["loss"]) for result in accepted_results]
                ))
            for result in accepted_results:
                update_count += 1
                update_sum += result["step_loss"]
                if not peak_step or result["step_loss"] > peak_step["max_step_loss"]:
                    contributions = {key: float(value) for key, value in result["weighted_terms"].items()}
                    peak_step = dict(epoch=int(epoch), step=int(step), optimizer_update=update_count,
                                     max_step_loss=result["step_loss"], sample_ids=result["sample_ids"], parent_ids=result["parent_ids"],
                                     weighted_terms=dict(sorted(contributions.items(), key=lambda kv: -kv[1])))
                energy_sum, energy_count = result["energy"]
                force_sum, force_count = result["forces"]
                stress_sum, stress_count = result["stress"]
                train_emae_sum += float(energy_sum)
                train_emae_n += int(energy_count)
                train_fmae_sum += float(force_sum)
                train_fmae_n += int(force_count)
                train_smae_sum += float(stress_sum)
                train_smae_n += int(stress_count)
                for name, (value_sum, value_count) in result["extra"].items():
                    accumulator = train_extra_metrics.setdefault(name, [0.0, 0.0])
                    accumulator[0] += float(value_sum)
                    accumulator[1] += float(value_count)
                if result.get("gap_records"):
                    train_gap_records.extend(result["gap_records"])
            accepted_results.clear()
            if original_graphs is not None:
                del original_graphs
            if "batch" in locals():
                del batch

            if progress is not None:
                # Convert epoch / step progress into a single overall fraction.
                frac_epoch = (float(epoch - 1) + float(step) / float(n_steps)) / float(max(1, int(cfg.epochs)))
                frac = prog_train_base + prog_train_span * frac_epoch
                steps_done = int((epoch - 1) * n_steps + step)
                elapsed_s = float(time.time() - t0)
                avg_step = elapsed_s / float(max(1, steps_done))
                eta_s = avg_step * float(max(0, total_steps_global - steps_done))
                progress(
                    {
                        "type": "train",
                        "overall_frac": float(max(0.0, min(1.0, frac))),
                        "epoch": int(epoch),
                        "epochs": int(cfg.epochs),
                        "step": int(step),
                        "steps": int(n_steps),
                        "elapsed_s": elapsed_s,
                        "eta_s": float(eta_s),
                    }
                )
        if stopped:
            break

        # Validation retains the complete k/q paths. Time the scoring and
        # file writers separately, without adding a device synchronization.
        _val_started = time.perf_counter()
        _val_forward_s = _val_metrics_s = 0.
        _val_bands = {}
        with ema.apply(model):
            model.eval()
            val_loss = 0.0
            val_fmae_sum = 0.0;  val_fmae_n = 0
            val_emae_sum = 0.0;  val_emae_n = 0
            val_smae_sum = 0.0;  val_smae_n = 0
            val_step = 0
            val_regression_pairs: Dict[str, _RegressionPairReservoir] = {}

            def _collect_regression_pairs(
                name: str,
                prediction: torch.Tensor,
                target: torch.Tensor,
                weight: torch.Tensor,
            ) -> None:
                if not _HAS_MPL:
                    return
                predicted = prediction.detach()
                actual = target.detach().to(
                    dtype=predicted.dtype, device=predicted.device
                ).reshape_as(predicted)
                if predicted.ndim == 0:
                    predicted = predicted.reshape(1)
                    actual = actual.reshape(1)
                selected_weight = torch.as_tensor(
                    weight, dtype=predicted.dtype, device=predicted.device
                ).reshape(-1)
                if selected_weight.numel() == 1 and predicted.shape[0] > 1:
                    selected_weight = selected_weight.expand(predicted.shape[0])
                if selected_weight.numel() != predicted.shape[0]:
                    raise ValueError(
                        f"Regression weight for {name!r} has "
                        f"{selected_weight.numel()} entries for {predicted.shape[0]} rows"
                    )
                selected = torch.isfinite(selected_weight) & (selected_weight > 0.0)
                if not bool(torch.any(selected).detach().cpu()):
                    return
                reservoir = val_regression_pairs.get(name)
                if reservoir is None:
                    name_seed = int.from_bytes(
                        hashlib.sha256(str(name).encode("utf-8")).digest()[:4],
                        "little",
                    )
                    reservoir = _RegressionPairReservoir(
                        5000,
                        int(cfg.seed) + int(epoch) * 1009 + name_seed,
                    )
                    val_regression_pairs[name] = reservoir
                selected_actual = actual[selected].reshape(-1)
                selected_predicted = predicted[selected].reshape(-1)
                if selected_actual.numel() > 2048:
                    sample_positions = torch.linspace(
                        0,
                        selected_actual.numel() - 1,
                        steps=2048,
                        device=selected_actual.device,
                    ).to(dtype=torch.long)
                    selected_actual = selected_actual[sample_positions]
                    selected_predicted = selected_predicted[sample_positions]
                reservoir.add(
                    selected_actual.cpu().numpy(),
                    selected_predicted.cpu().numpy(),
                )
            val_f_pred_sum = 0.0;      val_f_pred_sq_sum = 0.0;      val_f_pred_maxabs = 0.0;      val_f_pred_n = 0
            val_f_actual_sum = 0.0;    val_f_actual_sq_sum = 0.0;    val_f_actual_maxabs = 0.0;    val_f_actual_n = 0
            val_fn_pred_sum = 0.0;     val_fn_pred_sq_sum = 0.0;     val_fn_pred_max = 0.0;        val_fn_pred_n = 0
            val_fn_actual_sum = 0.0;   val_fn_actual_sq_sum = 0.0;   val_fn_actual_max = 0.0;      val_fn_actual_n = 0
            val_fnorm_mae_sum = 0.0;   val_fnorm_mae_n = 0
            val_extra_metrics: Dict[str, List[float]] = {}
            gap_by_method = {}
            mechanics = _MechanicalValidation(solver_cfg=cfg,topology=validation_topology)
            optics = _OpticalValidation()
            gap_records = []
            val_residual_max: Dict[str, float] = {}
            val_batches_used = 0
            val_steps = max(1, int(len(v_loader)))
            for read_step, payload in enumerate(v_loader, 1):
                if stop_flag and stop_flag():
                    stopped = True
                    break
                batch = _consume_training_payload(payload, cfg, _record_bad_sample, epoch, read_step, "validation")
                del payload
                if batch is None:
                    continue
                val_step += 1
                if progress is not None:
                    progress({
                        "type":   "val",
                        "epoch":  int(epoch),
                        "epochs": int(cfg.epochs),
                        "step":   int(val_step),
                        "steps":  int(val_steps),
                    })
                validation_ids = _batch_structure_ids(batch)
                batch = batch.to(device)
                use_response_terms = _workflow_uses_response_terms(cfg)
                need_energy = bool(
                    (cfg.w_energy > 0.0 or "energy" in _validation_targets)
                    and _batch_has_label(batch, "energy")
                )
                need_forces = bool(
                    cfg.mode != "response" and (cfg.w_forces > 0.0 or "forces" in _validation_targets)
                    and _batch_has_label(batch, "forces")
                )
                need_volume_stress = bool(
                    cfg.mode != "response" and (cfg.w_stress > 0.0 or "stress" in _validation_targets)
                    and _batch_has_label(batch, "stress")
                )
                need_dimensional_stress = _needs_dimensional_stress(
                    batch, cfg, _validation_targets
                )
                need_stress = bool(need_volume_stress or need_dimensional_stress)
                need_mu = bool(
                    (cfg.w_dipole > 0.0 or "dipole" in _validation_targets)
                    and _batch_has_label(batch, "dipole")
                )
                need_alpha = bool(
                    (cfg.w_polarizability > 0.0 or "polarizability" in _validation_targets)
                    and _batch_has_label(batch, "polarizability")
                )
                need_bec = bool(
                    (cfg.w_bec > 0.0 or cfg.w_bec_sum_rule > 0.0 or "bec" in _validation_targets)
                    and _batch_has_label(batch, "bec")
                )
                need_piezoelectric = bool(
                    (
                        cfg.w_piezoelectric > 0.0
                        or "piezoelectric" in _validation_targets
                    )
                    and _batch_has_label(batch, "piezoelectric")
                )
                need_magnetoelastic = bool(
                    (
                        cfg.w_magnetoelastic > 0.0
                        or "magnetoelastic_stress" in _validation_targets
                    )
                    and _batch_has_label(batch, "magnetoelastic_stress")
                    and _batch_has_label(batch, "reference_spins")
                )
                stationary = _phonon_stationary_masks(batch, cfg)
                compute_forces = bool(need_forces or stationary[0] is not None)
                compute_stress = bool(need_stress or stationary[1] is not None)
                need_internal_grad = bool(
                    compute_forces
                    or compute_stress
                    or need_bec
                    or need_piezoelectric
                    or need_magnetoelastic
                )
                with torch.set_grad_enabled(need_internal_grad):
                    forward_options = {
                        "training": False,
                        "compute_forces": compute_forces,
                        "compute_stress": compute_stress,
                        "compute_bec": need_bec,
                        "compute_piezoelectric": need_piezoelectric,
                        "compute_stress_components": False,
                        "compute_magnetoelastic": need_magnetoelastic,
                        "use_response_terms": use_response_terms,
                        "retain_graph": False,
                    }
                    if isinstance(model, MixedGranularityE3GNN):
                        for target, option in (("dipole", "compute_dipole"), ("polarizability", "compute_polarizability"),
                                               ("effective_field", "compute_effective_field")):
                            forward_options[option] = bool(
                                (getattr(cfg, "w_" + target) > 0. or target in _validation_targets)
                                and _batch_has_label(batch, target)
                            )
                        validation_optics_grids = {}
                        for name, socket in _spectrum_sockets(model).items():
                            if cfg.mode == "base" or socket not in model.active_sockets:
                                continue
                            grid = getattr(batch, f"{name}_energy", None)
                            mask = getattr(batch, f"{name}_spectrum_mask", None)
                            if grid is None or (mask is not None and not bool(mask.any())):
                                continue
                            validation_optics_grids[name] = _observed_photon_grid(batch,name,grid)
                        _ipa_prepare_grids(validation_optics_grids, batch, cfg)
                        if validation_optics_grids:
                            forward_options["optics_grids"] = validation_optics_grids
                    _forward_start = time.perf_counter()
                    batch, out = _validation_forward_with_quarantine(
                        batch,
                        options=forward_options,
                        sample_ids=validation_ids,
                        epoch=epoch,
                        step=val_step,
                    )
                    _metrics_start = time.perf_counter()
                    _val_forward_s += _metrics_start-_forward_start
                    if batch is None or out is None:
                        _release_mps_cache()
                        continue
                    mechanics.observe(batch, out, forces=need_forces, stress=need_stress)
                    if any(mask is not None for mask in stationary):
                        # Quarantine may have removed rows during the forward pass.
                        for key, (total, n) in _equilibrium_metrics(out, batch, cfg, _phonon_stationary_masks(batch, cfg)).items():
                            acc = val_extra_metrics.setdefault(key, [0., 0])
                            acc[0] += total
                            acc[1] += n
                    if cfg.mode != "response":
                        mechanics.probe(model, batch, use_response_terms=use_response_terms)
                    l = torch.zeros((), dtype=batch.positions.dtype, device=batch.positions.device)
                    if need_energy:
                        y_e = batch.energy.to(out["energy"].dtype)
                        if y_e.ndim == 0:
                            y_e = y_e.unsqueeze(0)
                        # Per-atom normalisation (same as training loss).
                        if hasattr(batch, "ptr") and batch.ptr.numel() > 1:
                            _npa_val = (batch.ptr[1:] - batch.ptr[:-1]).to(y_e.dtype)
                        else:
                            _npa_val = torch.ones(y_e.numel(), dtype=y_e.dtype, device=y_e.device)
                        w_e = _expanded_property_weight(batch, "energy", out["energy"], atomwise=False)
                        e_pred, e_ref = _fit_energy_pair(out, batch, _npa_val)
                        if float(cfg.w_energy) > 0.0:
                            term = _configured_energy_loss(
                                e_pred, e_ref, w_e, cfg
                            )
                            l = l + float(cfg.w_energy) * term
                            acc = val_extra_metrics.setdefault("objective_energy", [0.0, 0.0])
                            acc[0] += float(term.detach())
                            acc[1] += 1
                        _sum, _count = _masked_mae_statistics(
                            e_pred, e_ref, w_e
                        )
                        val_emae_sum += _sum
                        val_emae_n += _count
                        _collect_regression_pairs(
                            "energy", out["energy"] / _npa_val,
                            y_e / _npa_val, w_e,
                        )
                    if need_forces:
                        y_f = batch.forces.to(out["forces"].dtype)
                        w_f = _expanded_property_weight(batch, "forces", out["forces"], atomwise=True)
                        if float(cfg.w_forces) > 0.0:
                            term = _configured_force_loss(
                                out["forces"], y_f, w_f, cfg
                            )
                            l = l + float(cfg.w_forces) * term
                            acc = val_extra_metrics.setdefault("objective_forces", [0.0, 0.0])
                            acc[0] += float(term.detach())
                            acc[1] += 1
                        _f_pred = out["forces"].detach()
                        _f_true = y_f.detach()
                        _sum, _count = _masked_mae_statistics(_f_pred, _f_true, w_f)
                        val_fmae_sum += _sum
                        val_fmae_n += _count
                        _labeled_atoms = w_f > 0.0
                        _labeled_weights = w_f[_labeled_atoms]
                        _f_pred_labeled = _f_pred[_labeled_atoms]
                        _f_true_labeled = _f_true[_labeled_atoms]
                        _f_pred_flat = _f_pred_labeled.reshape(-1)
                        _f_true_flat = _f_true_labeled.reshape(-1)
                        val_f_pred_sum += float(_f_pred_flat.sum())
                        val_f_pred_sq_sum += float(torch.sum(_f_pred_flat * _f_pred_flat))
                        val_f_pred_maxabs = max(val_f_pred_maxabs, float(_f_pred_flat.abs().max()))
                        val_f_pred_n += int(_f_pred_flat.numel())
                        val_f_actual_sum += float(_f_true_flat.sum())
                        val_f_actual_sq_sum += float(torch.sum(_f_true_flat * _f_true_flat))
                        val_f_actual_maxabs = max(val_f_actual_maxabs, float(_f_true_flat.abs().max()))
                        val_f_actual_n += int(_f_true_flat.numel())

                        _fn_pred = torch.linalg.norm(_f_pred_labeled, dim=-1)
                        _fn_true = torch.linalg.norm(_f_true_labeled, dim=-1)
                        val_fn_pred_sum += float(_fn_pred.sum())
                        val_fn_pred_sq_sum += float(torch.sum(_fn_pred * _fn_pred))
                        val_fn_pred_max = max(val_fn_pred_max, float(_fn_pred.max()))
                        val_fn_pred_n += int(_fn_pred.numel())
                        val_fn_actual_sum += float(_fn_true.sum())
                        val_fn_actual_sq_sum += float(torch.sum(_fn_true * _fn_true))
                        val_fn_actual_max = max(val_fn_actual_max, float(_fn_true.max()))
                        val_fn_actual_n += int(_fn_true.numel())
                        val_fnorm_mae_sum += float(
                            ((_fn_pred - _fn_true).abs() * _labeled_weights).sum().detach()
                        )
                        val_fnorm_mae_n += int(_fn_pred.numel())
                        _collect_regression_pairs("forces", _f_pred, _f_true, w_f)
                        _collect_regression_pairs(
                            "_force_norm", _fn_pred, _fn_true, _labeled_weights
                        )
                    if need_volume_stress:
                        y_s = torch.as_tensor(
                            batch.stress,
                            dtype=out["stress"].dtype,
                            device=out["stress"].device,
                        ).reshape_as(out["stress"])
                        w_s = _expanded_property_weight(
                            batch, "stress", out["stress"], atomwise=False
                        ) * _volume_stress_mask(batch, out["stress"])
                        if float(cfg.w_stress) > 0.0:
                            term = _configured_stress_loss(
                                out["stress"], y_s, w_s, cfg
                            )
                            l = l + float(cfg.w_stress) * term
                            acc = val_extra_metrics.setdefault("objective_stress_3d", [0.0, 0.0])
                            acc[0] += float(term.detach())
                            acc[1] += 1
                        _sum, _count = _masked_mae_statistics(
                            _symmetric_tensor_components(out["stress"]),
                            _symmetric_tensor_components(y_s),
                            w_s,
                        )
                        val_smae_sum += _sum
                        val_smae_n += _count
                        _collect_regression_pairs(
                            "stress",
                            _symmetric_tensor_components(out["stress"]),
                            _symmetric_tensor_components(y_s),
                            w_s,
                        )
                    if need_mu:
                        y_mu = batch.dipole.squeeze(1) if batch.dipole.ndim == 3 else batch.dipole
                        w_mu = _expanded_property_weight(batch, "dipole", out["dipole"], atomwise=False)
                        w_mu = _absolute_dipole_weights(batch, w_mu, cfg.model)
                        if _w_mu > 0.0:
                            l = l + _w_mu * _configured_huber_or_mse(
                                out["dipole"], y_mu.to(out["dipole"].dtype), w_mu, cfg, "dipole_huber_delta"
                            )
                        _sum, _count = _masked_mae_statistics(
                            out["dipole"], y_mu.to(out["dipole"].dtype), w_mu
                        )
                        _acc = val_extra_metrics.setdefault("dipole", [0.0, 0.0])
                        _acc[0] += _sum
                        _acc[1] += _count
                        _collect_regression_pairs(
                            "dipole", out["dipole"],
                            y_mu.to(out["dipole"].dtype), w_mu,
                        )
                    if need_alpha:
                        y_a = batch.polarizability.squeeze(1) if batch.polarizability.ndim == 4 else batch.polarizability
                        w_a = _expanded_property_weight(
                            batch, "polarizability", out["polarizability"], atomwise=False
                        )
                        if _w_alpha > 0.0:
                            l = l + _w_alpha * _configured_huber_or_mse(
                                out["polarizability"], y_a.to(out["polarizability"].dtype), w_a, cfg,
                                "polarizability_huber_delta"
                            )
                        _sum, _count = _masked_mae_statistics(
                            out["polarizability"], y_a.to(out["polarizability"].dtype), w_a
                        )
                        _acc = val_extra_metrics.setdefault("polarizability", [0.0, 0.0])
                        _acc[0] += _sum
                        _acc[1] += _count
                        _collect_regression_pairs(
                            "polarizability", out["polarizability"],
                            y_a.to(out["polarizability"].dtype), w_a,
                        )
                    additional_loss, additional_metrics = _additional_physics_loss(
                        out, batch, cfg, metric_targets=_validation_targets
                    )
                    l = l + additional_loss
                    for name, (value_sum, value_count) in additional_metrics.items():
                        accumulator = val_extra_metrics.setdefault(name, [0.0, 0.0])
                        accumulator[0] += value_sum
                        accumulator[1] += value_count
                    if need_dimensional_stress:
                        dimensional_loss, dimensional_metrics = _dimensional_stress_loss(
                            out, batch, cfg, metric_targets=_validation_targets,
                            record_objectives=True,
                        )
                        l = l + dimensional_loss
                        for name, (value_sum, value_count) in dimensional_metrics.items():
                            accumulator = val_extra_metrics.setdefault(name, [0.0, 0.0])
                            accumulator[0] += value_sum
                            accumulator[1] += value_count
                    quantum_loss, quantum_metrics = _quantum_loss(out, batch, cfg, model=model)
                    if train_trace:
                        term, stats = _phonon_trace_training_term(model, batch, cfg, out)
                        if term is not None:
                            l = l+term.detach()
                            quantum_metrics.update(stats)
                    if train_dynamical:
                        term, stats = _dynamical_training_term(model, batch, cfg, out)
                        if term is not None:
                            l = l+term.detach()
                            quantum_metrics.update(stats)
                    if quantum_loss is not None:
                        l = l + quantum_loss
                    for name, (value_sum, value_count) in quantum_metrics.items():
                        accumulator = val_extra_metrics.setdefault(name, [0., 0.])
                        accumulator[0] += value_sum
                        accumulator[1] += value_count
                    non_optical_loss = l
                    if isinstance(model, MixedGranularityE3GNN):
                        optical_loss, optical_metrics = _stage_b_optical_loss(
                            out, batch, cfg, model, diagnostics=optics
                        )
                        l = l + optical_loss
                        if cfg.mode != "base":
                            _collect_gap_validation(gap_records, out, batch, model, gap_by_method)
                        for name, (value_sum, value_count) in optical_metrics.items():
                            accumulator = val_extra_metrics.setdefault(name, [0.0, 0.0])
                            accumulator[0] += value_sum
                            accumulator[1] += value_count
                    if _HAS_MPL:
                        atomwise_regression_targets = {
                            "charges", "atomic_dipoles", "atomic_polarizability",
                            "c6", "bec", "magnetic_moments", "effective_field", "Di",
                        }
                        for metric_name in additional_metrics:
                            if metric_name in {
                                "orbital_energies", "orbital_couplings"
                            }:
                                waloss_terms = out.get("_waloss_terms")
                                if not isinstance(waloss_terms, dict):
                                    continue
                                prefix = (
                                    "diagonal"
                                    if metric_name == "orbital_energies"
                                    else "off_diagonal"
                                )
                                _collect_regression_pairs(
                                    metric_name,
                                    waloss_terms[f"{prefix}_prediction"],
                                    waloss_terms[f"{prefix}_reference"],
                                    waloss_terms["sample_weight"],
                                )
                                continue
                            if metric_name == "total_charge":
                                predicted_charge = scatter_sum(
                                    out["charges"], batch.batch,
                                    dim_size=_batch_num_graphs(batch),
                                ).reshape(-1)
                                target_charge = _batch_total_charge(
                                    batch, _batch_num_graphs(batch),
                                    predicted_charge.dtype,
                                ).to(device=predicted_charge.device)
                                charge_weight = _expanded_property_weight(
                                    batch, "total_charge", predicted_charge,
                                    atomwise=False,
                                )
                                _collect_regression_pairs(
                                    "total_charge", predicted_charge,
                                    target_charge, charge_weight,
                                )
                                continue
                            if (
                                metric_name in {"bec_sum_rule", "coupling_consistency"}
                                or metric_name not in out
                                or not hasattr(batch, metric_name)
                            ):
                                continue
                            prediction = out[metric_name]
                            target = torch.as_tensor(
                                getattr(batch, metric_name),
                                dtype=prediction.dtype,
                                device=prediction.device,
                            ).reshape_as(prediction)
                            metric_weight = _expanded_property_weight(
                                batch,
                                metric_name,
                                prediction,
                                atomwise=metric_name in atomwise_regression_targets,
                            )
                            if metric_name == "magnetoelastic_stress":
                                prediction = _symmetric_tensor_components(prediction)
                                target = _symmetric_tensor_components(target)
                            _collect_regression_pairs(
                                metric_name, prediction, target, metric_weight
                            )
                    for residual_name in (
                        "qeq_residual", "qeq_stability_shift", "deq_residual",
                        "deq_stability_shift",
                        "deq_iterations", "coupling_residual",
                        "coupling_residual_electric", "coupling_residual_spin",
                    ):
                        if residual_name in out:
                            value = float(torch.max(torch.abs(out[residual_name].detach())).cpu())
                            val_residual_max[residual_name] = max(
                                val_residual_max.get(residual_name, 0.0), value
                            )
                    if not bool(torch.isfinite(l.detach()).all().cpu()):
                        raise FloatingPointError(
                            f"Validation loss assembly is non-finite at epoch={epoch}, "
                            f"step={val_step} despite finite model outputs; "
                            "check active label units and loss weights."
                        )
                    val_loss += float(non_optical_loss.detach().cpu().item())
                    val_batches_used += 1
                    _val_metrics_s += time.perf_counter()-_metrics_start
                del l, out, batch
            if stopped:
                break

            if val_batches_used <= 0:
                raise FloatingPointError(
                    "Validation contains no numerically valid structures; refusing "
                    "to create a checkpoint from training-only metrics."
                )
            _final_val_loss = val_loss / float(val_batches_used) + _epoch_optical_objective(val_extra_metrics, cfg)
            _final_val_fmae = (val_fmae_sum / val_fmae_n) if val_fmae_n > 0 else float("nan")
            _final_val_emae = (val_emae_sum / val_emae_n) if val_emae_n > 0 else float("nan")
            _final_val_smae = (val_smae_sum / val_smae_n) if val_smae_n > 0 else float("nan")
            _final_val_fnorm_mae = (val_fnorm_mae_sum / val_fnorm_mae_n) if val_fnorm_mae_n > 0 else float("nan")
            calibration = _model_gap_calibration(model)
            if gap_threshold_mode == "calibrated" and train_gap_records:
                train_targets = np.concatenate([record[0] for record in train_gap_records])
                if (train_targets == 0.).any() and (train_targets > 0.).any():
                    train_cal = _gap_validation_report(
                        train_gap_records, threshold=calibration.get("threshold", 0.5),
                        calibrate=True,
                    )
                    calibration["threshold"] = train_cal["gap_threshold"]
                    _set_model_gap_calibration(model, calibration)
            gap_results = _gap_validation_report(
                gap_records, threshold=calibration.get("threshold", 0.5),
                calibrate=False)
            if gap_results:
                calibration["threshold"] = gap_results["gap_threshold"]
                _set_model_gap_calibration(model, calibration)
                targets = np.concatenate([record[0] for record in gap_records])
                counts = {
                    "zero_gap_fnr": int((targets == 0.).sum()),
                    "pos_gap_fpr": int((targets > 0.).sum()),
                    "gap_pos_mae": int((targets > 0.).sum()),
                    "gap_brier": len(targets),
                }
                val_extra_metrics.update({
                    key: [value * counts.get(key, 1), counts.get(key, 1)]
                    for key, value in gap_results.items()
                })
            gap_bins = _gap_bin_report(gap_by_method, calibration.get("threshold", .5))
            for key, group in (("band_gap_mae", "all"), ("gap_3_8_ev_mae", "3_to_8_ev")):
                entry = gap_bins[group]
                if entry["count"]:
                    val_extra_metrics[key] = [entry["mae"] * entry["count"], entry["count"]]
            val_extra_metrics.update(mechanics.curvature_metrics())
            spectrum_units = _finalize_spectrum_metrics(val_extra_metrics)
            _finalize_spectrum_metrics(train_extra_metrics)
            validation_mae = {
                name: total / count
                for name, (total, count) in val_extra_metrics.items() if count > 0
            }
            validation_mae.update({
                name: value for name, value, count in (
                    ("energy", _final_val_emae, val_emae_n),
                    ("forces", _final_val_fmae, val_fmae_n),
                    ("stress", _final_val_smae, val_smae_n),
                ) if count > 0
            })
            _val_times = dict(batches=val_batches_used, validation_s=time.perf_counter()-_val_started,
                              forward_s=_val_forward_s, metrics_s=_val_metrics_s, band_work=_val_bands)
            diagnostics = {"mechanics": mechanics.report(), "optics": optics.report(),
                           "gap": gap_bins, "validation_timing": _val_times}
            if train_elastic:
                diagnostics["elastic_coverage"] = dict(
                    relaxed_unique_ids_to_date=len(relaxed_ids), probe_seconds=probe_seconds,
                    ordinary_seconds=ordinary_seconds, extra_time_ratio=probe_seconds / max(ordinary_seconds, 1.e-12))
                diagnostics["elastic_training"] = {
                    name.removeprefix("elastic_"): {"count": int(count), "mean": total / count}
                    for name, (total, count) in train_extra_metrics.items()
                    if name.startswith("elastic_") and count > 0
                }
            if cfg.mode == "joint":
                diagnostics["joint_vs_base"] = _compare_base_mechanics(diagnostics["mechanics"], base_mechanics)
            terms = _training_score_terms(validation_mae, cfg)
            if cfg.validation_task_scope != "observed":
                diagnostics["observed_terms"] = _validation_score_terms(validation_mae)
            diagnostics["selection_terms"] = terms
            scored_mae = float(np.mean(list(terms.values()))) if terms else None
            if ipa_mode == "pretrain":
                selection = {k: validation_mae[k] for k in ("optical_ipa_rpa", "optical_ipa_shg") if k in validation_mae}
                if not selection or not train_extra_metrics.get("optical_ipa_rpa", [0., 0])[1]:
                    raise ValueError("No usable IPA teacher. Check n_occupied and the frozen band checkpoint.")
                diagnostics["selection_terms"] = selection
                scored_mae = float(np.mean(list(selection.values())))
            _epoch_has_mae = scored_mae is not None
            _epoch_score = scored_mae if _epoch_has_mae else 0.0
            if epoch == 1 and not _epoch_has_mae:
                log(f"[{_now()}] No physical validation MAEs. Retaining the latest validated epoch until a score is available.")
            if not math.isfinite(_epoch_score):
                raise FloatingPointError(
                    f"Non-finite normalized validation score at epoch={epoch}; "
                    "no checkpoint will be saved."
                )
            # Best epoch and early stopping use the same per-observable validation score.
            _early_stopping_delta = max(
                0.0, float(getattr(cfg, "early_stopping_min_delta", 0.0))
            )
            _previous_best_validation_score = _best_validation_score if _best_has_mae else float("inf")
            if (not _best_has_mae or
                    (_epoch_has_mae and _epoch_score < _best_validation_score)):
                _best_has_mae = _epoch_has_mae
                _best_val_loss = _final_val_loss
                _best_validation_score = _epoch_score
                _best_epoch = int(epoch)
                best_diagnostics = diagnostics
                best_diagnostics["validation_mae"] = {k: float(v) for k, v in validation_mae.items()
                                                      if not _is_diagnostic_metric(k)}
                _best_gap_calibration = calibration.copy()
                _best_state = {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                }
        _last_validated_state = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        _last_validated_epoch = int(epoch)
        if (
            not _epoch_has_mae
            or _epoch_score < _previous_best_validation_score - _early_stopping_delta
        ):
            _epochs_without_improvement = 0
        else:
            _epochs_without_improvement += 1
        _final_train_loss = train_loss / max(1, train_batches_used) + _epoch_optical_objective(train_extra_metrics, cfg)
        mean_step_loss = update_sum / update_count if update_count else None
        peak_step.update(epoch=int(epoch), updates=update_count, mean_step_loss=mean_step_loss,
                         max_over_mean=peak_step["max_step_loss"] / mean_step_loss if mean_step_loss else None)
        step_loss_history.append(peak_step)
        if cfg.mode == "joint":
            comparison = diagnostics["joint_vs_base"]
            changes = [f"{row['dimension']}D/{row['observable']}={row['change_percent']:+.1f}%"
                       for row in comparison.get("non_equilibrium", []) if row["change_percent"] is not None]
            log(f"[{_now()}] Joint/Base validation: {comparison['status']}; "
                f"non-equilibrium MAE changes: {', '.join(changes) if changes else 'unavailable'}")
        if update_count:
            log(f"[{_now()}] Epoch {epoch} max_step_loss={peak_step['max_step_loss']:.6g} "
                f"mean_step_loss={mean_step_loss:.6g} step={peak_step['step']} "
                f"samples={peak_step['sample_ids']} parents={peak_step['parent_ids']} weighted_terms={peak_step['weighted_terms']}")
        if train_trace and _warmup_done and "pes_trace_floor_mev" not in train_extra_metrics:
            log(f"[{_now()}] No complete 3N frequency targets contributed to the PES trace this epoch. "
                "Check frequency masks, q sampling, prescribed modes and direct matrix labels.")
        _ep_str = (f"Epoch {epoch}: Train={_final_train_loss:.4f} "
                   f"Val={_final_val_loss:.4f}")
        if val_emae_n > 0 or val_fmae_n > 0:
            _ep_str += "  |"
        if val_emae_n > 0:
            _ep_str += (f"  E/atom-MAE  tr={train_emae_sum/max(1,train_emae_n):.4f}"
                        f"  val={_final_val_emae:.4f}  eV/atom")
        if val_fmae_n > 0:
            _ep_str += (f"  F-MAE  tr={train_fmae_sum/max(1,train_fmae_n):.4f}"
                        f"  val={_final_val_fmae:.4f}  eV/Å")
            for row in diagnostics["mechanics"]["by_dimension"]:
                if row["observable"] == "forces" and row["slope"] is not None and row["mae_over_zero_baseline"] is not None:
                    _ep_str += (f"  F-{row['dimension']}D n={row['structures']} slope={row['slope']:.4g}"
                                f" R2={row['r2']:.4g} MAE/zero={row['mae_over_zero_baseline']:.4g}")
        if val_smae_n > 0:
            train_stress_text = (
                f"{train_smae_sum / train_smae_n:.4f}"
                if train_smae_n > 0 else "n/a"
            )
            _ep_str += (
                f"  stress-MAE tr={train_stress_text}"
                f" val={_final_val_smae:.4f} eV/Å^3"
            )
        for metric_name in sorted(val_extra_metrics):
            val_sum, val_count = val_extra_metrics[metric_name]
            train_sum, train_count = train_extra_metrics.get(metric_name, [0.0, 0.0])
            if val_count > 0:
                train_metric_text = (
                    f"{train_sum / train_count:.4g}"
                    if train_count > 0 else "n/a"
                )
                display_name = metric_name if (
                    metric_name.endswith(("_spectrum_mae", "_rms")) or _is_diagnostic_metric(metric_name) or metric_name in _GAP_SCORE_TARGETS
                ) else f"{metric_name.removesuffix('_mae')}-MAE"
                if metric_name not in _SPECTRUM_DETAIL_METRICS:
                    label_unit = spectrum_units.get(metric_name)
                    if metric_name in _BAND_SHAPE_METRICS or metric_name in _DISPERSION_DIAGNOSTICS or metric_name in _STATIC_REDUCED_MAE_KEYS or metric_name in (
                            "band_rms_ev", "phonon_trace_floor_mev", "pes_trace_floor_mev", "phonon_sign_mismatch",
                            "phonon_unresolved", "phonon_moment_floor_mev", "pes_spectral_floor_mev",
                            "phonon_response_precision"):
                        label_unit = VALIDATION_METRIC_UNITS[metric_name]
                    unit = f" [{label_unit}]" if label_unit else ""
                    _ep_str += (f"  {display_name} tr={train_metric_text}"
                                f" val={val_sum/max(1.0, val_count):.4g}{unit}")
                history = _epoch_multitask_hist.setdefault(
                    metric_name, {"train": [], "val": []}
                )
                history["train"].append(
                    train_sum / train_count if train_count > 0 else float("nan")
                )
                history["val"].append(val_sum / max(1.0, val_count))
        for residual_name, value in val_residual_max.items():
            _epoch_residual_hist.setdefault(residual_name, []).append(value)
        if train_elastic and _warmup_done:
            stats = diagnostics["elastic_training"]
            summary = " ".join(f"{name}={item['count']}" for name, item in stats.items()
                               if name not in ("weight", "objective") and not name.endswith(("_iterations", "_residual")))
            if "cg_forward_iterations" in stats:
                summary += (f" cg_iters={stats['cg_forward_iterations']['mean']:.2f}"
                            f" cg_residual={stats['cg_forward_residual']['mean']:.3g}")
            if "cg_adjoint_iterations" in stats:
                summary += (f" adjoint_iters={stats['cg_adjoint_iterations']['mean']:.2f}"
                            f" adjoint_residual={stats['cg_adjoint_residual']['mean']:.3g}")
            summary += (f" relaxed_unique_ids={len(relaxed_ids)}"
                        f" extra_time={diagnostics['elastic_coverage']['extra_time_ratio']:.2%}")
            _ep_str += (f"  elastic w={stats.get('weight', {}).get('mean', 0.):.4g}"
                        f" loss={stats.get('objective', {}).get('mean', 0.):.4g} {summary}")
        phonon_stats = _phonon_cache_stats(model)
        if phonon_stats:
            diagnostics["phonon_cache"] = phonon_stats
            _ep_str += (f"  D_short(q) cumulative hit={phonon_stats['hits']} miss={phonon_stats['misses']}"
                        f" evicted={phonon_stats['evicted']} cache={phonon_stats['bytes']/2**20:.2f} MiB")
        log(_ep_str)
        if val_residual_max:
            log(
                f"[{_now()}] Physics epoch {epoch}: "
                + " ".join(
                    f"{name}={value:.4g}"
                    for name, value in sorted(val_residual_max.items())
                )
            )

        if val_fmae_n > 0:
            _f_pred_mean, _f_pred_std = _stream_mean_std(val_f_pred_sum, val_f_pred_sq_sum, val_f_pred_n)
            _f_true_mean, _f_true_std = _stream_mean_std(val_f_actual_sum, val_f_actual_sq_sum, val_f_actual_n)
            _fn_pred_mean, _fn_pred_std = _stream_mean_std(val_fn_pred_sum, val_fn_pred_sq_sum, val_fn_pred_n)
            _fn_true_mean, _fn_true_std = _stream_mean_std(val_fn_actual_sum, val_fn_actual_sq_sum, val_fn_actual_n)
            _force_stats = {
                "epoch": float(epoch),
                "force_component_pred_mean": float(_f_pred_mean),
                "force_component_pred_std": float(_f_pred_std),
                "force_component_pred_maxabs": float(val_f_pred_maxabs),
                "force_component_actual_mean": float(_f_true_mean),
                "force_component_actual_std": float(_f_true_std),
                "force_component_actual_maxabs": float(val_f_actual_maxabs),
                "force_norm_pred_mean": float(_fn_pred_mean),
                "force_norm_pred_std": float(_fn_pred_std),
                "force_norm_pred_max": float(val_fn_pred_max),
                "force_norm_actual_mean": float(_fn_true_mean),
                "force_norm_actual_std": float(_fn_true_std),
                "force_norm_actual_max": float(val_fn_actual_max),
                "force_norm_mae": float(_final_val_fnorm_mae),
            }
            _epoch_force_stats.append(_force_stats)
            if cfg.save_epoch_artifacts:
                with (_train_dir / "force_stats_history.json").open("w", encoding="utf-8") as _fout:
                    json.dump(_epoch_force_stats, _fout, indent=2, ensure_ascii=True)

        # ── Per-epoch checkpoint ──────────────────────────────────────────────
        if cfg.save_epoch_artifacts:
            _epoch_ckpt = str(_train_dir / f"epoch_{epoch:04d}.pt")
            with ema.apply(model):
                model.save(_epoch_ckpt, extra={
                    **checkpoint_weights,
                    "validation_diagnostics": diagnostics, "step_loss_peak": peak_step,
                    "base_validation_mechanics": diagnostics["mechanics"] if cfg.mode == "base" else base_mechanics,
                    **dict(zip(_GAP_LOSS_FIELDS, _gap_loss_weights(cfg))),
                    **{key: getattr(cfg, key) for key in (*_CLOSURE_TRAIN_FIELDS,*_OPTICAL_TRAIN_FIELDS, "optical_delta_mode", "validation_task_scope", "polarizability_asinh_scales")},
                    "lr_ground": cfg.lr_ground,
                    "gap_threshold_mode": gap_threshold_mode,
                    "gap_fixed_threshold": fixed_gap_threshold,
                })

        # ── MAE history accumulation ──────────────────────────────────────────
        _epoch_train_loss_hist.append(float(_final_train_loss))
        _epoch_val_loss_hist.append(float(_final_val_loss))
        _epoch_emae_hist.append(
            _final_val_emae if val_emae_n > 0 else float("nan")
        )
        _epoch_fmae_hist.append(
            _final_val_fmae if val_fmae_n > 0 else float("nan")
        )
        _epoch_smae_hist.append(
            _final_val_smae if val_smae_n > 0 else float("nan")
        )
        if cfg.save_epoch_artifacts:
            response_history = {
                name: history
                for name, history in _epoch_multitask_hist.items()
                if name in RESPONSE_VALIDATION_TARGETS
            }
            metrics_payload = {
                "validation_diagnostics": diagnostics, "step_loss_history": step_loss_history,
                "training_mode": str(cfg.mode),
                "diagnostic_only_metrics": sorted(
                    name for name in _epoch_multitask_hist if _is_diagnostic_metric(name)
                ),
                "train_loss": _epoch_train_loss_hist,
                "val_loss": _epoch_val_loss_hist,
                "energy_mae": _epoch_emae_hist,
                "force_mae": _epoch_fmae_hist,
                "stress_mae": _epoch_smae_hist,
                "core_mae": {
                    "energy": _epoch_emae_hist,
                    "forces": _epoch_fmae_hist,
                    "stress": _epoch_smae_hist,
                },
                "response_mae": response_history,
                "multitask_mae": _epoch_multitask_hist,
                "physics_residual_max": _epoch_residual_hist,
                "metric_units": {**VALIDATION_METRIC_UNITS, **spectrum_units},
            }

        _plot_started = time.perf_counter()
        # ── Scatter plots + MAE history chart ─────────────────────────────────
        regression_names_for_artifact: List[str] = []
        hidden_regression_names_for_artifact: List[str] = []
        regression_data_path_for_artifact = ""
        if cfg.save_epoch_artifacts and _HAS_MPL:
            _ep_x = list(range(1, epoch + 1))
            force_norm_pairs = val_regression_pairs.get("_force_norm")
            _fn_act_all = (
                force_norm_pairs.actual if force_norm_pairs is not None else None
            )
            _fn_prd_all = (
                force_norm_pairs.predicted if force_norm_pairs is not None else None
            )
            all_regression_names = _ordered_mae_metric_names(
                name for name in val_regression_pairs if not name.startswith("_")
            )
            regression_names = _ordered_plottable_mae_metric_names(
                all_regression_names
            )
            regression_names_for_artifact = list(regression_names)
            hidden_regression_names_for_artifact = [
                name for name in all_regression_names
                if _is_diagnostic_metric(name)
            ]
            regression_mae: Dict[str, float] = {
                **({"energy": _final_val_emae} if val_emae_n > 0 else {}),
                **({"forces": _final_val_fmae} if val_fmae_n > 0 else {}),
                **({"stress": _final_val_smae} if val_smae_n > 0 else {}),
                **{
                    name: total / count
                    for name, (total, count) in val_extra_metrics.items()
                    if count > 0
                },
            }
            regression_data_path = (
                _plots_dir / f"regression_data_epoch_{epoch:04d}.npz"
            )
            _write_regression_plot_data(
                regression_data_path,
                epoch=epoch,
                training_mode=str(cfg.mode),
                metric_names=regression_names,
                pairs=val_regression_pairs,
                mae_values=regression_mae,
            )
            regression_data_path_for_artifact = str(regression_data_path)

            def _render_dynamic_regression(*, clipped: bool) -> None:
                if not regression_names:
                    return
                panel_count = len(regression_names)
                rows, columns = _automatic_panel_grid(panel_count)
                figure, axes = plt.subplots(
                    rows,
                    columns,
                    squeeze=False,
                    figsize=(4.5 * columns, 4.15 * rows),
                )
                flat_axes = np.asarray(axes, dtype=object).reshape(-1)
                for metric_index, metric_name in enumerate(regression_names):
                    metric_axis = flat_axes[metric_index]
                    pairs = val_regression_pairs[metric_name]
                    actual = pairs.actual
                    predicted = pairs.predicted
                    limits = None
                    hidden = 0
                    if clipped:
                        actual, predicted, hidden, limits = _clipped_pairs(
                            actual, predicted
                        )
                    unit = VALIDATION_METRIC_UNITS.get(metric_name, "native unit")
                    metric_label = VALIDATION_METRIC_LABELS.get(
                        metric_name,
                        f"{metric_name.replace('_', ' ')}-MAE",
                    )
                    mae_value = regression_mae.get(metric_name, float("nan"))
                    title = (
                        f"{metric_label}={mae_value:.4g} {unit}"
                        if math.isfinite(mae_value)
                        else metric_label
                    )
                    if clipped and hidden:
                        title += f" | {hidden} clipped"
                    display_name = metric_name.replace("_", " ")
                    _plot_regression_panel(
                        metric_axis,
                        actual=actual,
                        pred=predicted,
                        color=MAE_PLOT_COLORS[
                            metric_index % len(MAE_PLOT_COLORS)
                        ],
                        xlabel=f"Actual {display_name} [{unit}]",
                        ylabel=f"Predicted {display_name} [{unit}]",
                        title=title,
                        limits=limits,
                        point_size=6.0,
                        point_alpha=0.36,
                    )
                for unused_axis in flat_axes[panel_count:]:
                    unused_axis.set_visible(False)
                range_name = (
                    f"Clipped p{int(_scatter_clip_lo)}-p{int(_scatter_clip_hi)}"
                    if clipped else "Full Range"
                )
                figure.suptitle(
                    f"{str(cfg.mode).title()} Validation Regression - "
                    f"Epoch {epoch} - {range_name}",
                    fontsize=12,
                )
                figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
                variant = "clipped" if clipped else "full"
                figure.savefig(
                    str(
                        _plots_dir
                        / f"regression_{variant}_epoch_{epoch:04d}.png"
                    ),
                    dpi=110,
                    bbox_inches="tight",
                )
                plt.close(figure)

            _render_dynamic_regression(clipped=False)
            _render_dynamic_regression(clipped=True)

            # Force-norm parity chart: a more stable view than raw signed components.
            _force_norm_color = "#059669"
            _fig, (_ax_fn_full, _ax_fn_clip) = plt.subplots(1, 2, figsize=(11.5, 5.2))
            if _fn_act_all is not None and _fn_prd_all is not None:
                _fn_act_full, _fn_prd_full = _subsample_pairs(_fn_act_all, _fn_prd_all, max_points=5000, seed=epoch * 17 + 5)
            else:
                _fn_act_full = _fn_prd_full = None
            _plot_regression_panel(
                _ax_fn_full,
                actual=_fn_act_full,
                pred=_fn_prd_full,
                color=_force_norm_color,
                xlabel="Actual ||F|| (eV/Å)",
                ylabel="Predicted ||F|| (eV/Å)",
                title=f"Per-atom ||F||  full range  MAE={_final_val_fnorm_mae:.4f} eV/Å",
                point_size=7.0,
                point_alpha=0.34,
            )
            if _fn_act_all is not None and _fn_prd_all is not None:
                _fn_act_clip, _fn_prd_clip, _fn_hidden, _fn_lim = _clipped_pairs(_fn_act_all, _fn_prd_all)
                _fn_act_clip, _fn_prd_clip = _subsample_pairs(_fn_act_clip, _fn_prd_clip, max_points=5000, seed=epoch * 17 + 6)
                _fn_note = f" [{_fn_hidden} hidden outside p{int(_scatter_clip_lo)}-p{int(_scatter_clip_hi)}]" if _fn_hidden > 0 else ""
            else:
                _fn_act_clip = _fn_prd_clip = None
                _fn_lim = None
                _fn_note = ""
            _plot_regression_panel(
                _ax_fn_clip,
                actual=_fn_act_clip,
                pred=_fn_prd_clip,
                color=_force_norm_color,
                xlabel="Actual ||F|| (eV/Å)",
                ylabel="Predicted ||F|| (eV/Å)",
                title=f"Per-atom ||F||  clipped{_fn_note}",
                limits=_fn_lim,
                point_size=7.0,
                point_alpha=0.38,
            )
            _fig.suptitle(f"Force-Norm Regression  Epoch {epoch}", fontsize=12)
            _fig.tight_layout()
            _fig.savefig(str(_plots_dir / f"force_norm_regression_epoch_{epoch:04d}.png"),
                         dpi=110, bbox_inches="tight")
            plt.close(_fig)

            combined_histories: Dict[str, Sequence[float]] = {
                "energy": _epoch_emae_hist,
                "forces": _epoch_fmae_hist,
                "stress": _epoch_smae_hist,
            }
            combined_histories.update({
                name: history["val"] for name, history in response_history.items()
            })
            metric_names = _ordered_plottable_mae_metric_names(
                combined_histories
            )
            _fig, (loss_axis, axis) = plt.subplots(
                1, 2, figsize=(15.0, 5.8),
                gridspec_kw={"width_ratios": (0.85, 1.35)},
            )
            loss_epochs = np.arange(
                1, len(_epoch_train_loss_hist) + 1, dtype=np.int64
            )
            loss_axis.plot(
                loss_epochs, _epoch_train_loss_hist,
                marker="o", markersize=3, linewidth=1.6, linestyle="--",
                color="#667085", label="Train loss",
            )
            loss_axis.plot(
                loss_epochs, _epoch_val_loss_hist,
                marker="o", markersize=3, linewidth=1.8,
                color="#7a5af8", label="Validation loss",
            )
            loss_axis.set_yscale("linear")
            loss_axis.set_title("Objective History")
            loss_axis.set_xlabel("Epoch")
            loss_axis.set_ylabel("Loss")
            loss_axis.grid(True, alpha=0.3, which="both")
            loss_axis.legend(frameon=False, fontsize=8)
            all_mae_values: List[float] = []
            metric_handles: Dict[str, Any] = {}
            for metric_index, metric_name in enumerate(metric_names):
                values = np.asarray(combined_histories[metric_name], dtype=float)
                finite = np.isfinite(values)
                if not bool(np.any(finite)):
                    continue
                x_values = np.arange(1, values.size + 1, dtype=np.int64)[finite]
                y_values = values[finite]
                all_mae_values.extend(float(value) for value in y_values)
                line = axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    markersize=3,
                    linewidth=1.7,
                    color=MAE_PLOT_COLORS[metric_index % len(MAE_PLOT_COLORS)],
                    label=_mae_metric_legend_label(metric_name),
                )[0]
                metric_handles[metric_name] = line
            _set_combined_mae_axis_scale(axis, all_mae_values)
            axis.set_title("Validation MAE History")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("MAE (native units; units in legend)")
            axis.grid(True, alpha=0.3, which="both")
            if axis.lines:
                legend_bottom = _add_combined_mae_legends(axis, metric_handles)
                _fig.tight_layout(rect=(0.0, legend_bottom, 1.0, 1.0))
            else:
                axis.text(
                    0.5, 0.5, "No labeled validation data",
                    ha="center", va="center", transform=axis.transAxes,
                )
                _fig.tight_layout()
            # Identical image under three backwards-compatible names. Layout,
            # rasterization and compression run once, including in GUI training.
            with io.BytesIO() as image:
                _fig.savefig(image, format="png", dpi=110, bbox_inches="tight")
                payload = image.getvalue()
            (_plots_dir / "mae_history.png").write_bytes(payload)
            if response_history:
                (_plots_dir / "response_mae_history.png").write_bytes(payload)
                (_plots_dir / "multitask_mae_history.png").write_bytes(payload)
            del payload
            plt.close(_fig)

            if _epoch_residual_hist:
                _fig, axis = plt.subplots(figsize=(8.2, 4.8))
                for residual_name, values in sorted(_epoch_residual_hist.items()):
                    axis.semilogy(
                        np.arange(1, len(values) + 1),
                        np.maximum(np.asarray(values, dtype=float), 1e-16),
                        label=residual_name,
                    )
                axis.set_xlabel("Epoch")
                axis.set_ylabel("Validation maximum")
                axis.set_title("Physics Solver Diagnostics")
                axis.grid(True, alpha=0.3)
                axis.legend(fontsize=8)
                _fig.tight_layout()
                _fig.savefig(str(_plots_dir / "physics_residual_history.png"), dpi=110, bbox_inches="tight")
                plt.close(_fig)

        _plot_seconds = time.perf_counter()-_plot_started if cfg.save_epoch_artifacts and _HAS_MPL else 0.
        _val_times["plot_s"] = _plot_seconds
        if cfg.save_epoch_artifacts:
            (_train_dir / "multitask_metrics_history.json").write_text(
                json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        _band_detail = ""
        if _val_bands:
            _band_detail = (f" spectral_k={_val_bands['total_k']} Metal={_val_bands['metal_k']}"
                            f" native={_val_bands['native_k']} retries={_val_bands['retries_k']}")
        log(f"[{_now()}] Validation timing epoch={epoch} wall={_val_times['validation_s']:.3f}s"
            f" forward={_val_forward_s:.3f}s metrics={_val_metrics_s:.3f}s{_band_detail}"
            f" plots_extra={_plot_seconds:.3f}s")
        if progress:
            progress({
                "type": "artifacts",
                "epoch": int(epoch),
                "artifact_dir": str(_train_dir),
                "plots_dir": str(_plots_dir),
                "plots_updated": bool(
                    cfg.save_epoch_artifacts
                    and bool(getattr(cfg, "save_epoch_plots", True))
                    and _HAS_MPL
                ),
                "regression_metrics": list(regression_names_for_artifact),
                "hidden_regression_metrics": list(
                    hidden_regression_names_for_artifact
                ),
                "regression_data_path": regression_data_path_for_artifact,
            })
            progress({"type": "epoch", "epoch": int(epoch), "epochs": int(cfg.epochs)})
        if _sched is not None:
            _sched.step()
        opt.zero_grad(set_to_none=True)
        _release_mps_cache()
        gc.collect()
        memory = _memory_snapshot(device)
        memory["epoch"] = float(epoch)
        baseline_rss = (
            _epoch_memory_hist[0]["rss_mib"] if _epoch_memory_hist else memory["rss_mib"]
        )
        memory["rss_growth_mib"] = memory["rss_mib"] - baseline_rss
        _epoch_memory_hist.append(memory)
        growth_values = [item["rss_growth_mib"] for item in _epoch_memory_hist]
        leak_warning = bool(
            len(growth_values) >= 4
            and all(
                growth_values[index] > growth_values[index - 1] + 8.0
                for index in range(len(growth_values) - 3, len(growth_values))
            )
            and growth_values[-1] > 256.0
        )
        log(
            f"[{_now()}] Memory epoch {epoch}: RSS={memory['rss_mib']:.1f} MiB "
            f"(delta={memory['rss_growth_mib']:+.1f}){_memory_summary(memory, device)}"
            + (
                " [RSS trend warning; monitoring only]"
                if leak_warning else ""
            )
        )
        if cfg.save_epoch_artifacts:
            (_train_dir / "memory_history.json").write_text(
                json.dumps(_epoch_memory_hist, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        if progress is not None:
            validation_multitask_mae = {
                name: float(total / count)
                for name, (total, count) in val_extra_metrics.items()
                if count > 0
            }
            training_multitask_mae = {
                name: float(total / count)
                for name, (total, count) in train_extra_metrics.items()
                if count > 0
            }
            core_mae = {
                **({"energy": float(_final_val_emae)} if val_emae_n > 0 else {}),
                **({"forces": float(_final_val_fmae)} if val_fmae_n > 0 else {}),
                **({"stress": float(_final_val_smae)} if val_smae_n > 0 else {}),
            }
            train_core_mae = {
                **({"energy": train_emae_sum / train_emae_n} if train_emae_n > 0 else {}),
                **({"forces": train_fmae_sum / train_fmae_n} if train_fmae_n > 0 else {}),
                **({"stress": train_smae_sum / train_smae_n} if train_smae_n > 0 else {}),
            }
            response_mae = {
                name: value
                for name, value in validation_multitask_mae.items()
                if name in RESPONSE_VALIDATION_TARGETS
            }
            train_response_mae = {
                name: value
                for name, value in training_multitask_mae.items()
                if name in RESPONSE_VALIDATION_TARGETS
            }
            progress({
                "type": "metrics",
                "training_mode": str(cfg.mode),
                "epoch": int(epoch),
                "epochs": int(cfg.epochs),
                "validation_diagnostics": diagnostics, "step_loss_peak": peak_step,
                "train_loss": float(_final_train_loss),
                "val_loss": float(_final_val_loss),
                "validation_score": float(_epoch_score),
                "validation_score_available": _epoch_has_mae,
                "energy_mae": float(_final_val_emae) if val_emae_n > 0 else None,
                "force_mae": float(_final_val_fmae) if val_fmae_n > 0 else None,
                "stress_mae": float(_final_val_smae) if val_smae_n > 0 else None,
                "core_mae": core_mae,
                "train_core_mae": train_core_mae,
                "response_mae": response_mae,
                "train_response_mae": train_response_mae,
                "multitask_mae": validation_multitask_mae,
                "train_multitask_mae": training_multitask_mae,
                "metric_units": {
                    name: spectrum_units.get(name, VALIDATION_METRIC_UNITS.get(name, "unknown"))
                    for name in set(core_mae) | set(validation_multitask_mae)
                },
                "diagnostic_only_metrics": sorted(
                    name for name in validation_multitask_mae if _is_diagnostic_metric(name)
                ),
                "validation_counts": {
                    **({"energy": int(val_emae_n)} if val_emae_n > 0 else {}),
                    **({"forces": int(val_fmae_n)} if val_fmae_n > 0 else {}),
                    **({"stress": int(val_smae_n)} if val_smae_n > 0 else {}),
                    **{
                        name: int(count)
                        for name, (_total, count) in val_extra_metrics.items()
                        if count > 0
                    },
                },
                "physics_residual_max": dict(val_residual_max),
                "memory": dict(memory),
                "memory_leak_warning": leak_warning,
                "numerical_recoveries": int(len(_numerical_recoveries)),
                "unique_bad_samples": int(len(_bad_samples)),
                "unique_bad_input_samples": int(len(_input_bad_samples)),
                "skipped_bad_sample_occurrences": int(_skipped_occurrences),
                "unique_bad_validation_samples": int(
                    len(_bad_validation_samples)
                ),
                "artifact_dir": str(_train_dir),
                "plots_dir": str(_plots_dir),
            })
        _early_stopping_patience = max(
            0, int(getattr(cfg, "early_stopping_patience", 0))
        )
        if (
            _early_stopping_patience > 0
            and _epochs_without_improvement >= _early_stopping_patience
        ):
            log(
                f"[{_now()}] Early stopping at epoch {epoch}: no validation "
                f"improvement greater than {_early_stopping_delta:g} for "
                f"{_epochs_without_improvement} epochs; best epoch={_best_epoch}."
            )
            if progress is not None:
                progress(
                    {
                        "type": "early_stopping",
                        "epoch": int(epoch),
                        "best_epoch": int(_best_epoch),
                        "patience": int(_early_stopping_patience),
                    }
                )
            break

    if stopped and _best_state is None:
        opt.zero_grad(set_to_none=True)
        for dataset_object in (train_data, val_data):
            close = getattr(dataset_object, "close", None)
            if callable(close):
                close()
        opt = model = loader = v_loader = train_data = val_data = _best_state = None
        _sched = None
        gc.collect()
        _release_mps_cache()
        return _cancelled_result("the first training/validation epoch")

    out_p = Path(str(cfg.out_ckpt)).expanduser()
    if not out_p.is_absolute():
        out_p = Path(__file__).resolve().parent / out_p
    out_path = str(out_p)
    if not out_path.strip():
        raise ValueError("out_ckpt is required (path to save checkpoints/models).")
    Path(os.path.dirname(out_path) or ".").mkdir(parents=True, exist_ok=True)
    if _best_state is None or _best_epoch <= 0 or not math.isfinite(
        _best_validation_score
    ):
        raise FloatingPointError(
            "Training produced no finite validation checkpoint; refusing to save "
            "an unvalidated epoch-0 model."
        )
    if stopped:
        log(
            f"[{_now()}] Training stop requested; saving the best completed "
            f"validation checkpoint from epoch {_best_epoch}."
        )
    model.cpu()
    if _best_state is not None:
        model.load_state_dict(_best_state, strict=True)
    _set_model_gap_calibration(model, _best_gap_calibration)
    model.save(
        out_path,
        extra={
            **checkpoint_weights,
            "validation_diagnostics": best_diagnostics, "step_loss_history": step_loss_history,
            "validation_mae": best_diagnostics.get("validation_mae", {}),
            "base_validation_mechanics": best_diagnostics.get("mechanics") if cfg.mode == "base" else base_mechanics,
            "initialization_mode": (
                "response_from_scratch"
                if response_from_scratch
                else "pretrained_checkpoint"
                if str(cfg.base_ckpt).strip()
                else "random_initialization"
            ),
            "recommended_inference_mode": (
                "ground_only" if str(cfg.mode) == "base" else "full_coupled"
            ),
            "active_sockets": (
                sorted(model.active_sockets)
                if hasattr(model, "active_sockets") else []
            ),
            **dict(zip(_GAP_LOSS_FIELDS, _gap_loss_weights(cfg))),
            "gap_threshold_mode": gap_threshold_mode,
            "gap_fixed_threshold": fixed_gap_threshold,
            **{key: getattr(cfg, key) for key in (*_CLOSURE_TRAIN_FIELDS,*_OPTICAL_TRAIN_FIELDS, "optical_delta_mode", "validation_task_scope", "polarizability_asinh_scales")},
            "lr_ground": cfg.lr_ground,
            "best_epoch": int(_best_epoch),
            "best_val_loss": float(_best_val_loss),
            "validation_score": float(_best_validation_score),
            "validation_score_available": _best_has_mae,
            "split": split_info,
            "memory_history": _checkpoint_safe(_epoch_memory_hist),
            "memory_leak_warning": bool(
                len(_epoch_memory_hist) >= 4
                and all(
                    _epoch_memory_hist[index]["rss_growth_mib"]
                    > _epoch_memory_hist[index - 1]["rss_growth_mib"] + 8.0
                    for index in range(len(_epoch_memory_hist) - 3, len(_epoch_memory_hist))
                )
                and _epoch_memory_hist[-1]["rss_growth_mib"] > 256.0
            ),
            "numerical_recoveries": _checkpoint_safe(_numerical_recoveries),
            "bad_samples": _checkpoint_safe(list(_bad_samples.values())),
            "bad_input_samples": _checkpoint_safe(
                list(_input_bad_samples.values())
            ),
            "skipped_bad_sample_occurrences": int(_skipped_occurrences),
            "bad_validation_samples": _checkpoint_safe(
                list(_bad_validation_samples.values())
            ),
            "skipped_bad_validation_occurrences": int(
                _skipped_validation_occurrences
            ),
        },
    )
    log(
        f"[{_now()}] Saved best checkpoint: {out_path} "
        f"epoch={_best_epoch} val_loss={_best_val_loss:.6g} "
        f"normalized_score={_best_validation_score:.6g}"
    )
    if _bad_samples:
        log(
            f"[{_now()}] Training retained {len(_bad_samples)} quarantined "
            f"sample ID(s), skipped {_skipped_occurrences} occurrence(s); "
            "the complete audit is stored in checkpoint extra.bad_samples."
        )
    if _input_bad_samples:
        log(
            f"[{_now()}] Input validation quarantined {len(_input_bad_samples)} "
            "sample ID(s); the audit is stored in checkpoint "
            "extra.bad_input_samples."
        )
    if _bad_validation_samples:
        log(
            f"[{_now()}] Validation excluded {len(_bad_validation_samples)} "
            "invalid sample ID(s); the audit is stored in checkpoint "
            "extra.bad_validation_samples."
        )
    if cfg.export_sevennet:
        try:
            export_sevennet_torchscript(out_path, log)
        except Exception as e:
            log(f"[{_now()}] WARN: SevenNet TS export failed: {e}")
    # Adam state remains on the accelerator even after model.cpu(). Drop every
    # owner before the next AutoSearch trial, then return allocator pages.
    for dataset_object in (train_data, val_data):
        close = getattr(dataset_object, "close", None)
        if callable(close):
            close()
    opt = model = loader = v_loader = train_data = val_data = _best_state = None
    _sched = None
    gc.collect()
    _release_mps_cache()
    return out_path, _best_validation_score
