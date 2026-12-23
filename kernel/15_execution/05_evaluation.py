

def evaluate_checkpoint(
    checkpoint_path: str,
    dataset_path: str,
    *,
    split: Optional[str] = "test",
    batch_size: int = 4,
    device_name: str = "auto",
    output_json: Optional[str] = None,
    match_training_validation: bool = False,
    baseline_checkpoint: Optional[str] = None,
    mode: Optional[str] = None,
    joint_mass_rows: Optional[int] = None,
    companion: Optional[str] = None,
    epc_ad_mode: Optional[str] = None,
    inference_dtype: str = "checkpoint",
    cpu_threads: Any = None,
) -> Dict[str, Any]:
    """Score with the saved precision or explicitly request an FP64 check.

    Restore the host thread count, engine, default dtype and RNG on return.
    """

    def evaluate_one(path, *, reference=False, selection=None):
        model, device, runtime = _inference_model(path, device_name, inference_dtype, cpu_threads)
        metadata = getattr(model, "checkpoint_metadata", {})
        if not reference and epc_ad_mode is not None:
            model.cfg.epc_ad_mode = _epc_mode(epc_ad_mode)
        if reference and metadata.get("training_mode") not in (None, "base"):
            raise ValueError("The mechanical baseline must be a Base checkpoint")
        evaluated = _evaluate_loaded_checkpoint(
            model, device, path, dataset_path, split=split, batch_size=batch_size,
            match_training_validation=match_training_validation, selection_override=selection,
            base_mechanics_only=reference, mode=mode, joint_mass_rows=joint_mass_rows,
            companion=companion)
        runtime["model_mode"] = ("ground_only" if reference or _ground_evaluation(model, mode)
                                 else "full_coupled")
        evaluated["inference_runtime"] = runtime
        if not reference and epc_ad_mode is not None:
            evaluated.setdefault("validation_diagnostics", {})["epc_ad_mode"] = model.cfg.epc_ad_mode
        protocol = {"mode": metadata.get("training_mode"), **metadata.get("split", {})}
        mixed = evaluated.get("validation_diagnostics", {}).get("mixed2d")
        if mixed is not None:
            protocol.update({key: mixed[key] for key in ("mode", "joint_mass_rows", "seed")})
        return evaluated, protocol

    with _isolated_torch_runtime():
        report, selection = evaluate_one(checkpoint_path)
        if baseline_checkpoint:
            baseline, _ = evaluate_one(baseline_checkpoint, reference=True, selection=selection)
            compared = _compare_base_mechanics(report["validation_diagnostics"]["mechanics"], baseline)
            compared.update(reference_checkpoint=str(Path(baseline_checkpoint).expanduser().resolve()),
                            reference_split=report["split"])
            report["validation_diagnostics"]["joint_vs_base"] = compared
    if output_json:
        output = Path(output_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


_SUPPLEMENT_SOCKETS = {label: spec.socket for label, spec in _SUPPLEMENT_TARGETS.items()}


@contextmanager
def _label_driven_sockets(model: Any, batch: Any):
    """Temporarily activate the sockets that own the batch's supplement labels.

    An evaluation checkpoint may be saved before one of the supplement heads
    was trained, so the labels present in the data decide which sockets must
    build a graph. The previous set is restored in a ``finally`` block, so no
    evaluation leaves the model in a different routing state.
    """
    if not hasattr(model, "active_sockets") or not hasattr(model, "set_active_sockets"):
        yield model
        return
    previous = frozenset(getattr(model, "active_sockets", ()) or ())
    wanted = set(previous)
    for item in _quantum_records(batch) or ():
        wanted.update(_quantum_sockets(item.targets))
    gap, mask = _gap_ground_truth(batch, batch.positions)
    if gap is not None and any(bool(selected.any()) for selected in _gap_classes_tensor(gap, mask)):
        wanted.add("linear_optics_rpa")
    sockets = {**_SUPPLEMENT_SOCKETS, **dict.fromkeys(_TRANSITION_LABELS, "linear_optics_rpa"),
               "static_polarizability_reduced": "static_em",
               **{channel + "_spectrum": socket for channel, socket in _spectrum_sockets(model).items()}}
    for label, socket_id in sockets.items():
        mask = getattr(batch, label + "_mask", None)
        if mask is not None and bool(mask.any()):
            wanted.add(socket_id)
    if hasattr(model, "sockets"):
        wanted.intersection_update(model.sockets.ids())
    implicit=getattr(model,"_implicit_inline_band",None)
    if wanted != previous:
        model.set_active_sockets(wanted)
    saved_filter = getattr(batch, "_quantum_label_filter", False)
    saved_outputs = getattr(batch, "_epc_label_outputs", False)
    saved_spectral = getattr(batch, "_band_spectral_labels", False)
    batch._quantum_label_filter = batch._band_spectral_labels = True
    batch._epc_label_outputs = True
    try:
        yield model
    finally:
        batch._band_spectral_labels = saved_spectral
        batch._epc_label_outputs = saved_outputs
        batch._quantum_label_filter = saved_filter
        if frozenset(getattr(model, "active_sockets", ()) or ()) != previous:
            model.set_active_sockets(previous)
        if implicit is not None:
            model._implicit_inline_band=implicit


def _with_evaluation_dtype(fn):
    """Construct graph coordinates in the loaded model's precision."""
    @functools.wraps(fn)
    def evaluate(model, *args, **kwargs):
        dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.get_default_dtype())
        with _temporary_default_dtype(dtype):
            return fn(model, *args, **kwargs)
    return evaluate


def _ground_evaluation(model, mode):
    if mode is None or mode == "auto":
        return checkpoint_model_mode(model)[0] == "ground_only"
    return mode in ("base", "ground", "pretrain", "ground_only")


@_with_evaluation_dtype
def _evaluate_loaded_checkpoint(
    model: torch.nn.Module,
    device: torch.device,
    checkpoint_path: str,
    dataset_path: str,
    *,
    split: Optional[str],
    batch_size: int,
    match_training_validation: bool = False,
    selection_override=None,
    base_mechanics_only=False, mode=None, joint_mass_rows=None, companion=None,
) -> Dict[str, Any]:
    streamed_dataset: Optional[HDF5AtomicDataDataset] = None
    mixed2d_archive: Optional[Mixed2DArchive] = None
    split = "test" if split is None else str(split).strip().lower()
    metadata = getattr(model, "checkpoint_metadata", {})
    ground_evaluation = _ground_evaluation(model, mode)
    selection = metadata.get("split", {}) if selection_override is None else selection_override
    if match_training_validation:
        if split != "val":
            raise ValueError("Matching the training validation set requires split='val'")
        if not {"subset_fraction", "joint_mass_rows", "seed"} <= selection.keys():
            raise ValueError("Checkpoint lacks mixed-archive validation selection metadata")
    adapter = dataset_adapter(dataset_path)
    kind = _m2d_file_kind(dataset_path) if adapter.storage=="archive" else None
    if kind is not None:
        stage = mode or selection.get("mode") or metadata.get("training_mode") or metadata.get("mode") or kind
        stage = {"base": "ground", "mass": "pretrain"}.get(stage, stage)
        if kind == "mass" and stage == "ground":
            stage = "pretrain"
        default_cap = selection.get("joint_mass_rows", 0) if stage in {"ground", "joint"} else 0
        cap = default_cap if joint_mass_rows is None else joint_mass_rows
        mixed2d_archive = Mixed2DArchive(
            dataset_path, stage, joint_mass_rows=int(cap), seed=int(selection.get("seed", 0)),
            companion=companion or selection.get("companion"),
            include_unsafe_train=bool(selection.get("include_unsafe_train", False)),
            baseline=bool(selection.get("baseline", False)),
            prototype_holdout=bool(selection.get("prototype_holdout", False)),
        )
    if match_training_validation and mixed2d_archive is None:
        raise ValueError("Matching the training validation set requires the mixed L1/L2 archive")
    if adapter.storage=="composite":
        stage = mode or metadata.get("training_mode") or "joint"
        stage = {"ground": "base", "pretrain": "base"}.get(stage, stage)
        composite = prepare_composite_stream_plan(dataset_path, mode=stage, seed=int(selection.get("seed", 0)),
                                                  val_fraction=float(metadata.get("val_fraction", .1)))
        sections = ("train", "val", "test") if split == "all" else (split,)
        large = composite.large_plan
        omat,rows = _composite_selection(composite,stage,sections)
        structure_count = len(omat) + len(rows)
        if not structure_count:
            raise ValueError(f"No structures found for split={split!r}")
        atom_count = int(composite.omat_atom_counts[omat].sum() + (large.atom_ptr[rows+1] - large.atom_ptr[rows]).sum())
        streamed_dataset = CompositeAtomicDataDataset(
            composite, omat, rows, z_table=AtomicNumberTable(model.z_table_zs),
            cutoff=float(model.cfg.r_max), evaluate_observed=True,
        )
        graph_data = streamed_dataset
    elif adapter.storage in ("hdf5","archive"):
        plan = (mixed2d_archive.plan if mixed2d_archive is not None else
                prepare_hdf5_stream_plan(
                    dataset_path,
                    val_fraction=0.1,
                    seed=0,
                    require_train_val=False,
                ))
        if split == "all":
            evaluation_indices = np.arange(len(plan.group_ids), dtype=np.int64)
            if mixed2d_archive is not None:
                evaluation_indices = np.unique(np.concatenate([
                    _mixed2d_dataset_indices(mixed2d_archive, name, seed=mixed2d_archive.seed, include_foundation=True)
                    for name in ("train", "val", "test")
                ])).astype(np.int64, copy=False)
        elif mixed2d_archive is not None:
            evaluation_indices = _mixed2d_dataset_indices(
                mixed2d_archive, str(split).strip().lower(),
                fraction=float(selection.get("subset_fraction", 1.0)) if match_training_validation else 1.0,
                seed=int(selection.get("seed", 0)),
                include_foundation=True,
            )
            if match_training_validation and mode is None and joint_mass_rows is None and evaluation_indices.size != int(selection["val_structures"]):
                raise ValueError("Validation structure count differs from the training checkpoint")
        else:
            requested_split = str(split).strip().lower()
            evaluation_indices = np.asarray(
                [
                    index
                    for index, split_name in enumerate(plan.split_values)
                    if split_name == requested_split
                ],
                dtype=np.int64,
            )
        if evaluation_indices.size == 0:
            raise ValueError(f"No structures found for split={split!r}")
        selected_elements = set(_hdf5_elements_for_indices(plan, evaluation_indices))
        structure_count = int(evaluation_indices.size)
        atom_count = int(
            np.sum(
                plan.atom_ptr[evaluation_indices + 1]
                - plan.atom_ptr[evaluation_indices],
                dtype=np.int64,
            )
        )
        z_table = AtomicNumberTable(model.z_table_zs)
        missing_elements = sorted(selected_elements - set(model.z_table_zs))
        if missing_elements:
            raise ValueError(f"Checkpoint does not contain element types: {missing_elements}")
        if mixed2d_archive is not None:
            mixed_stream = ("joint" if (mixed2d_archive.pes and mixed2d_archive.optical)
                            else "pes" if mixed2d_archive.pes else "response")
            streamed_dataset = Mixed2DGraphDataset(
                mixed2d_archive, mixed_stream, evaluation_indices,
                z_table=z_table,
                cutoff=float(model.cfg.r_max),
                topology_cache=None,
            )
        else:
            streamed_dataset = HDF5AtomicDataDataset(
                plan,
                evaluation_indices,
                z_table=z_table,
                cutoff=float(model.cfg.r_max),
                topology_cache=None,
            )
        graph_data: Sequence[AtomicData] = streamed_dataset
    else:
        configurations, _ = load_configurations_auto(dataset_path, DatasetKeys())
        if split != "all":
            configurations = [cfg for cfg in configurations
                              if str(cfg.properties.get("split", "")).strip().lower() == split]
        if not configurations:
            raise ValueError(f"No structures found for split={split!r}")
        z_table = AtomicNumberTable(model.z_table_zs)
        missing_elements = sorted(
            {int(z) for cfg in configurations for z in cfg.atomic_numbers}
            - set(model.z_table_zs)
        )
        if missing_elements:
            raise ValueError(f"Checkpoint does not contain element types: {missing_elements}")
        graph_data = [
            AtomicData.from_config(cfg, z_table=z_table, cutoff=float(model.cfg.r_max))
            for cfg in configurations
        ]
        structure_count = len(configurations)
        atom_count = int(sum(len(cfg.atomic_numbers) for cfg in configurations))
    loader = DataLoader(
        graph_data,
        batch_size=max(1, min(int(batch_size), len(graph_data))),
        shuffle=False,
        collate_fn=_collate_response_graphs,
        num_workers=0,
    )
    label_specs = [
        ("energy", "energy", False),
        ("energy_per_atom", "energy", False),
        ("total_charge", "total_charge", False),
        ("forces", "forces", True),
        ("stress", "stress", False),
        ("stress_sheet", "stress_sheet", False),
        ("stress_wire", "stress_wire", False),
        ("dipole", "dipole", False),
        ("polarizability", "polarizability", False),
        ("charges", "charges", True),
        ("atomic_dipoles", "atomic_dipoles", True),
        ("atomic_polarizability", "atomic_polarizability", True),
        ("c6", "c6", True),
        ("bec", "bec", True),
        ("piezoelectric", "piezoelectric", False),
        ("magnetoelastic_stress", "magnetoelastic_stress", False),
        ("magnetic_moments", "magnetic_moments", True),
        ("effective_field", "effective_field", True),
        ("J_effective", "J_effective", False),
        ("Di_effective", "Di_effective", False),
        ("DMI_effective", "DMI_effective", False),
        ("ionic_polarizability_reduced", "ionic_polarizability_reduced", False),
        ("relaxed_polarizability_reduced", "relaxed_polarizability_reduced", False),
        ("stiffness_sheet", "stiffness_sheet", False),
        ("exciton_binding", "optical_binding", False),
        ("binding_energy_areal", "binding_energy_areal", False),
    ]
    accumulators: Dict[str, Dict[str, float]] = {}
    per_reference_energy: Dict[str, Dict[str, float]] = {}
    active_nonfinite = {}
    partition_metrics = {"sheet": {}, "foundation": {}}
    # #3: track component count and batch count separately for optical targets
    optical_accumulators: Dict[str, Dict[str, float]] = {}
    gap_records = []
    residual_values: Dict[str, List[float]] = {
        "qeq_residual": [],
        "qeq_stability_shift": [],
        "deq_residual": [],
        "deq_stability_shift": [],
        "coupling_residual": [],
        "coupling_residual_electric": [],
        "coupling_residual_spin": [],
        "charge_conservation": [],
    }
    gap_by_method = {}
    settings = metadata.get("elastic_consistency") or {}
    solver_cfg = TrainConfig(mode="base", model=model.cfg, **{k: settings[k] for k in _ELASTIC_TRAIN_FIELDS if k in settings})
    if metadata.get("training_mode") in ("base", "joint"):
        solver_cfg = replace(solver_cfg, phonon_force_penalty=metadata.get("phonon_force_penalty"),
                             phonon_virial_penalty=metadata.get("phonon_virial_penalty"))
    mechanics = _MechanicalValidation(report_nonfinite=not base_mechanics_only, solver_cfg=solver_cfg)
    optics = _OpticalValidation(nonfinite=active_nonfinite)
    band_path = _BandPathAudit()
    dimension_counts = np.zeros(4, dtype=np.int64)
    spectrum_sockets = _spectrum_sockets(model)
    for batch in loader:
        batch = batch.to(device)
        dimensions = batch.pbc.reshape(-1, 3).sum(dim=1).to(torch.long).cpu().numpy()
        dimension_counts += np.bincount(dimensions, minlength=4)
        batch_has_forces = _batch_has_label(batch, "forces")
        batch_has_stress = bool(
            _batch_has_label(batch, "stress")
            or any(_batch_has_label(batch, name) for name in _DIMENSIONAL_STRESS_TARGETS)
        )
        batch_has_bec = _batch_has_label(batch, "bec")
        batch._bse_train_eta = metadata.get("bse_resonant_eta_ev", 0.)
        batch._pes_dynamical = solver_cfg.w_dynamical_matrix > 0.
        if base_mechanics_only:
            if batch_has_forces or batch_has_stress:
                with torch.enable_grad():
                    out = _validation_values(model(batch, training=False, compute_forces=batch_has_forces,
                                compute_stress=batch_has_stress, use_response_terms=False, retain_graph=False))
                mechanics.observe(batch, out, forces=batch_has_forces, stress=batch_has_stress)
            continue
        if ground_evaluation:
            # Keep energy residuals in the same elemental gauge as force fitting.
            # A base pass returns placeholders for response outputs. They carry
            # no observations and are excluded from the metric accumulators.
            with torch.enable_grad():
                options = dict(training=False, compute_forces=batch_has_forces,
                               compute_stress=batch_has_stress, use_response_terms=False, retain_graph=False)
                raw = _validation_values(_fit_forward(model, batch, options, _batch_has_label(batch, "energy")))
            mechanics.observe(batch, raw, forces=batch_has_forces, stress=batch_has_stress)
            mechanics.probe(model, batch, use_response_terms=False)
            out = {k: raw[k] for k in ("energy", "forces", "stress", "stress_sheet", "stress_wire",
                                      "_fit_energy", "_fit_origin") if k in raw}
        else:
            stationary = _phonon_stationary_masks(batch, solver_cfg)
            with torch.enable_grad():
                forward_options: Dict[str, Any] = {
                    "training": False,
                    "compute_forces": batch_has_forces or stationary[0] is not None,
                    "compute_stress": batch_has_stress or stationary[1] is not None,
                    "compute_bec": batch_has_bec,
                    "use_response_terms": True,
                    "retain_graph": False,
                }
                forward_options["compute_piezoelectric"] = _batch_has_label(batch, "piezoelectric")
                if isinstance(model, MixedGranularityE3GNN):
                    spin_enabled = (getattr(model, "spin_layer", None) is not None
                                    and "spin_hamiltonian" in model.active_sockets)
                    forward_options.update(
                        compute_magnetoelastic=spin_enabled and _batch_has_label(batch, "magnetoelastic_stress"),
                        compute_dipole=_batch_has_label(batch, "dipole"),
                        compute_polarizability=_batch_has_label(batch, "polarizability"),
                        compute_effective_field=_batch_has_label(batch, "effective_field"),
                    )
                with _label_driven_sockets(model, batch):
                    if isinstance(model, MixedGranularityE3GNN):
                        grids = {}
                        for channel, socket in spectrum_sockets.items():
                            if socket not in model.active_sockets:
                                continue
                            grid = getattr(batch, channel + "_energy", None)
                            mask = getattr(batch, channel + "_spectrum_mask", None)
                            if grid is not None and (mask is None or bool(mask.any())):
                                grids[channel] = _observed_photon_grid(batch,channel,grid)
                        if grids:
                            forward_options["optics_grids"] = grids
                    previous_stats = getattr(batch, "_validation_band_stats", None)
                    batch._validation_band_stats = {}
                    try:
                        out = _validation_values(_fit_forward(model, batch, forward_options, _batch_has_label(batch, "energy")))
                    finally:
                        batch._validation_band_stats = previous_stats
                    metadata = getattr(model, "checkpoint_metadata", {})
                    optical_cfg = TrainConfig(mode="joint", **{key: metadata[key] for key in
                        ("optical_sample_loss_cap", "spectral_peak_loss_weight", "polarizability_asinh_scales", "shg_resolution")
                        if key in metadata})
                    active = set(getattr(model, "active_sockets", ()))
                    for channel, socket in spectrum_sockets.items():
                        if socket in active:
                            setattr(optical_cfg, "w_" + channel, 1.0)
                    if "static_em" in active:
                        optical_cfg.w_alpha_static = 1.0
                    _collect_gap_validation(gap_records, out, batch, model, gap_by_method)
                    # The supplement objectives need a label and a mask, not a
                    # photon grid, so they are evaluated for every batch that
                    # carries one of the five targets.
                    for name in ("w_ionic_dielectric", "w_relaxed_dielectric",
                                 "w_stiffness_sheet", "w_exciton_binding",
                                 "w_binding_energy_areal"):
                        setattr(optical_cfg, name, 1.0)
                    mechanics.observe(batch, out, forces=batch_has_forces, stress=batch_has_stress)
                    mechanics.probe(model, batch, use_response_terms=True)
                    _, optical_metrics = _stage_b_optical_loss(out, batch, optical_cfg, model, diagnostics=optics)
                    band_path.observe(_quantum_records(batch))
                    _, quantum_metrics = _quantum_loss(out, batch, replace(optical_cfg, model=model.cfg), model=model)
                    optical_metrics.update(quantum_metrics)
                    optical_metrics.update(_equilibrium_metrics(out, batch, solver_cfg, stationary))
                    if solver_cfg.w_phonon_trace > 0.:
                        _, stats = _phonon_trace_training_term(model, batch, solver_cfg, out)
                        optical_metrics.update(stats)
                    if batch._pes_dynamical:
                        _, stats = _dynamical_training_term(model, batch, solver_cfg, out)
                        optical_metrics.update(stats)
                    for name, (value_sum, value_count) in optical_metrics.items():
                        accumulator = optical_accumulators.setdefault(name, {"sum": 0.0, "components": 0.0, "batches": 0.0})
                        accumulator["sum"] += value_sum
                        accumulator["components"] += value_count
                        if value_count > 0.0:  # Only count batches that actually contribute components
                            accumulator["batches"] += 1.0
        if out.get("charges") is not None:
            out["total_charge"] = scatter_sum(
                out["charges"].detach().reshape(-1), batch.batch, dim_size=batch.num_graphs
            )
        for metric_name, output_name, atomwise in label_specs:
            if metric_name in {"magnetic_moments", "effective_field", "magnetoelastic_stress",
                               "J_effective", "Di_effective", "DMI_effective"}:
                if not (isinstance(model, MixedGranularityE3GNN) and not ground_evaluation and spin_enabled):
                    continue
                if metric_name == "DMI_effective" and not model.cfg.enable_dmi:
                    continue
            target_name = "energy" if metric_name == "energy_per_atom" else metric_name
            if output_name not in out or not hasattr(batch, target_name):
                continue
            prediction = out[output_name].detach()
            target = torch.as_tensor(
                getattr(batch, target_name), dtype=prediction.dtype, device=prediction.device
            )
            if target.numel() != prediction.numel():
                continue
            target = target.reshape_as(prediction)
            # The supplement targets store an element mask, not a per-graph
            # weight; without it an unlabelled row or an unobserved tensor
            # component would enter the MAE/RMSE as a zero reference.
            raw_mask = getattr(batch, f"{target_name}_mask", None)
            if raw_mask is not None and target_name != "bec":
                weight = torch.as_tensor(
                    raw_mask, dtype=prediction.dtype, device=prediction.device
                ).reshape_as(prediction).detach()
            else:
                weight = _expanded_property_weight(
                    batch, target_name, prediction, atomwise=atomwise
                ).detach()
            if target_name == "dipole":
                weight = _absolute_dipole_weights(batch, weight, model.cfg)
            if target_name == "c6":
                activity = out.get("dispersion_activity")
                if activity is None:
                    continue
                weight = weight * activity.reshape(-1)[batch.batch].to(weight)
            if target_name == "stress":
                weight = weight * _volume_stress_mask(batch, prediction)
                prediction = _symmetric_tensor_components(prediction)
                target = _symmetric_tensor_components(target)
            elif target_name in _DIMENSIONAL_STRESS_TARGETS:
                prediction, eligible = _dimensional_stress_components(
                    target_name, prediction, batch)
                target, _ = _dimensional_stress_components(target_name, target, batch)
                weight = weight * eligible
            expanded = weight
            while expanded.ndim < prediction.ndim:
                expanded = expanded.unsqueeze(-1)
            expanded = expanded.expand_as(prediction)
            difference = (_fit_energy_error(out, batch) if target_name == "energy" and "_fit_origin" in out
                          else prediction - target)
            if metric_name == "energy_per_atom":
                difference = difference / (batch.ptr[1:] - batch.ptr[:-1]).to(difference)
            finite = torch.isfinite(difference)
            if not bool(torch.isfinite(expanded).all()):
                raise ValueError(f"Nonfinite evaluation weight for {metric_name}")
            active = expanded > 0
            invalid_count = int((active & ~finite).sum().cpu())
            if invalid_count:
                active_nonfinite[metric_name] = active_nonfinite.get(metric_name, 0) + invalid_count
            valid = active & finite
            safe_diff = torch.where(valid, difference, 0.)
            safe_weight = torch.where(valid, expanded, 0.)
            if metric_name == "energy_per_atom":
                references = getattr(batch, "energy_reference", None)
                if references is not None:
                    for reference, error, mass in zip(
                        references, safe_diff.reshape(-1).cpu().tolist(),
                        safe_weight.reshape(-1).cpu().tolist(),
                    ):
                        if mass <= 0:
                            continue
                        stats = per_reference_energy.setdefault(
                            str(reference), {"count": 0, "weight": 0., "absolute": 0.0, "squared": 0.0, "maximum": 0.0}
                        )
                        stats["count"] += 1
                        stats["weight"] += mass
                        stats["absolute"] += abs(error) * mass
                        stats["squared"] += error ** 2 * mass
                        stats["maximum"] = max(stats["maximum"], abs(error))
            def accumulate(table, weights):
                item = table.setdefault(metric_name, {"absolute": 0., "squared": 0., "count": 0., "weight": 0.})
                item["absolute"] += float((safe_diff.abs() * weights).sum())
                item["squared"] += float((safe_diff.square() * weights).sum())
                item["count"] += int((weights > 0).sum())
                item["weight"] += float(weights.sum())
            accumulate(accumulators, safe_weight)
            if mixed2d_archive is not None:
                membership = batch.mixed2d_foundation
                if atomwise:
                    membership = membership[batch.batch]
                membership = membership.reshape((-1,) + (1,) * (safe_weight.ndim - 1))
                for source, group in (("foundation", membership), ("sheet", ~membership)):
                    accumulate(partition_metrics[source], torch.where(group, safe_weight, 0.))
        for name in (
            "qeq_residual", "qeq_stability_shift", "deq_residual",
            "deq_stability_shift", "coupling_residual",
            "coupling_residual_electric", "coupling_residual_spin",
        ):
            if name in out:
                residual_values[name].extend(
                    torch.as_tensor(out[name]).detach().cpu().reshape(-1).tolist()
                )
        if "charges" in out:
            total_charge = _batch_total_charge(batch, _batch_num_graphs(batch), out["charges"].dtype)
            charge_sum = scatter_sum(out["charges"], batch.batch, dim_size=_batch_num_graphs(batch))
            residual_values["charge_conservation"].extend(
                torch.abs(charge_sum - total_charge).detach().cpu().tolist()
            )
    metrics = {
        name: {
            "mae": values["absolute"] / values["weight"],
            "rmse": math.sqrt(values["squared"] / values["weight"]),
            "components": int(values["count"]),
            "unit": {"energy_per_atom": "eV/atom", "total_charge": "e"}.get(
                name, HDF5_UNITS.get(name, "unknown")
            ),
        }
        for name, values in accumulators.items()
        if values["count"] > 0.0
    }
    residuals = {
        name: {
            "mean": float(np.mean(values)) if values else 0.0,
            "max": float(np.max(values)) if values else 0.0,
        }
        for name, values in residual_values.items() if values
    }
    if streamed_dataset is not None:
        streamed_dataset.close()
    if base_mechanics_only:
        return mechanics.report()
    combined_gap_metrics = {key: (item["sum"], item["components"])
                            for key, item in optical_accumulators.items()}
    _combine_gap_bce_statistics(combined_gap_metrics)
    for key in ("optical_prior", "optical_zero_gap"):
        if key in optical_accumulators:
            optical_accumulators[key]["sum"] = combined_gap_metrics[key][0]
    spectrum_totals = {k: (v["sum"], v["components"]) for k, v in optical_accumulators.items()
                       if k.endswith("_spectrum_mae") and v["components"]}
    units = _finalize_spectrum_metrics(spectrum_totals)
    for name, (total, count) in spectrum_totals.items():
        metrics[name] = {"mae": total / count, "count": int(count),
                         "unit": units.get(name, VALIDATION_METRIC_UNITS[name])}
    for name in (*_QUANTUM_LABELS, "epc_purity_mae", "equilibrium_force_rms", "equilibrium_virial_rms",
                 "dynamical_relative"):
        item = optical_accumulators.get(name)
        if item and item["components"]:
            metrics[name] = {"mae": item["sum"]/item["components"], "count": int(item["components"]),
                             "unit": VALIDATION_METRIC_UNITS[name]}
    threshold = _model_gap_calibration(model).get("threshold", .5)
    gap_results = _gap_validation_report(gap_records, threshold=threshold)
    gap_bins = _gap_bin_report(gap_by_method, threshold)
    for key, group in (("band_gap_mae", "all"), ("gap_3_8_ev_mae", "3_to_8_ev")):
        if gap_bins[group]["count"]:
            gap_results[key] = gap_bins[group]["mae"]
    diagnostics = {"mechanics": mechanics.report(), "optics": optics.report(), "gap": gap_bins}
    # Keep the same structure-level diagnostics as epoch validation.
    # Fractions and cosines are dimensionless, not MAEs or selection votes.
    dispersion = {key: {"value": row["sum"]/row["components"], "count": int(row["components"]),
                        "unit": VALIDATION_METRIC_UNITS[key], "label": VALIDATION_METRIC_LABELS[key]}
                  for key, row in optical_accumulators.items()
                  if row["components"] and (key in _BAND_SHAPE_METRICS or key in _DISPERSION_DIAGNOSTICS)}
    if dispersion:
        diagnostics["dispersion"] = dispersion
    metadata = getattr(model, "checkpoint_metadata", {})
    if metadata.get("training_mode") == "joint" and split == "val":
        diagnostics["joint_vs_base"] = _compare_base_mechanics(diagnostics["mechanics"], metadata.get("base_validation_mechanics"))
    if band_path.energies:
        diagnostics["band_path"] = band_path.report()
    diagnostics["active_nonfinite"] = active_nonfinite
    if mixed2d_archive is not None:
        foundation = ~mixed2d_archive.is_2d_source[evaluation_indices]
        diagnostics["mixed2d"] = {
            "mode": mixed2d_archive.mode, "joint_mass_rows": mixed2d_archive.joint_mass_rows,
            "seed": mixed2d_archive.seed, "partitions": {
                source: {"structures": int(group.sum()),
                         "metrics": {k: {"mae": v["absolute"] / v["weight"],
                                         "rmse": math.sqrt(v["squared"] / v["weight"]),
                                         "components": v["count"]} for k, v in partition_metrics[source].items() if v["weight"]}}
                for source, group in (("sheet", ~foundation), ("foundation", foundation))
            }}
    report = {
        "validation_diagnostics": diagnostics,
        "schema": "e3mu-evaluation-v1",
        "created_at": _now(),
        "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
        "dataset": str(Path(dataset_path).expanduser().resolve()),
        "dataset_sha256": sha256_file(dataset_path),
        "split": split,
        "matched_training_validation": match_training_validation,
        "structures": structure_count,
        "structures_by_dimension": {f"{d}D": int(count) for d, count in enumerate(dimension_counts)},
        "atoms": atom_count,
        "streaming": bool(streamed_dataset is not None),
        "metrics": metrics,
        "energy_per_atom_by_reference": {
            name: {"structures": stats["count"], "mae": stats["absolute"] / stats["weight"],
                   "rmse": math.sqrt(stats["squared"] / stats["weight"]),
                   "max_absolute_error": stats["maximum"], "unit": "eV/atom"}
            for name, stats in sorted(per_reference_energy.items())
        },
        "gap_calibration": _model_gap_calibration(model),
        "gap_metrics": gap_results,
        "optical": {
            name: {
                "objective": values["sum"] / values["components"],
                "count": int(values["components"]),
                "batches": int(values["batches"])
            }
            for name, values in optical_accumulators.items()
            if values["components"] > 0.0 and not name.endswith("_spectrum_mae") and name not in _QUANTUM_LABELS
        },
        "residuals": residuals,
    }
    return report
