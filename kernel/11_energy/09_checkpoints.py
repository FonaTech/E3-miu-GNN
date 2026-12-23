

def _checkpoint_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _checkpoint_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_checkpoint_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None), torch.Tensor)):
        return value
    return str(value)


def _model_uses_mixed_granularity(cfg: ModelConfig) -> bool:
    if cfg.static_em_closure_mode!="legacy" or cfg.ionic_closure!="legacy":
        return True
    return any(
        bool(getattr(cfg, name, False))
        for name in (
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
            "enable_spin", "enable_film", "enable_band_optical_baseline", "optical_band_inline",
        )
    )


_PARITY_STATE_PREFIXES = ("edge_readout.anti_ctx.", "edge_readout.anti_proj.", "edge_readout.sym_gates.")
_QUANTUM_STATE_PREFIXES = ("socket_modules.band_hamiltonian.", "socket_modules.epc_socket.")


def _check_quantum_checkpoint(model, stored, expected):
    """An absent legacy extension is legal. A partial trained extension is not."""
    groups = (_PARITY_STATE_PREFIXES, *((prefix,) for prefix in _QUANTUM_STATE_PREFIXES))
    for prefixes in groups:
        names = {k for k in stored if k.startswith(prefixes)}
        if not names:
            continue
        wanted = {k for k in expected if k.startswith(prefixes)}
        if prefixes == (_QUANTUM_STATE_PREFIXES[0],):
            extension = {prefixes[0]+k for k in _BAND_EXTENSION}
            meta = getattr(stored, "_metadata", {}).get(prefixes[0][:-1], {})
            if not (names & extension) and meta.get("version", 1) < 2:
                wanted.difference_update(extension)
            for version,field in ((6,"multicentre"),(7,"site_triangle")):
                if meta.get("version",1)<version and prefixes[0]+field not in names:
                    wanted.discard(prefixes[0]+field)
            pair = {prefixes[0]+k for k in _BAND_PAIR_FIELDS}
            if meta.get("version", 1) < 5 and not (pair & names):
                wanted.difference_update(pair)
            fields = {prefixes[0]+k for k in _BAND_LOCAL_FIELDS}
            if meta.get("version", 1) < 4 and not (fields & names):
                wanted.difference_update(fields)
            if meta.get("version", 1) < 3 and prefixes[0]+"species_energy" not in names:
                wanted.discard(prefixes[0]+"species_energy")
        if prefixes == (_QUANTUM_STATE_PREFIXES[1],):
            meta = getattr(stored, "_metadata", {}).get(prefixes[0][:-1], {})
            if meta.get("version", 1) < 2 and prefixes[0]+"log_q_tf" not in names:
                wanted.discard(prefixes[0]+"log_q_tf")
            if meta.get("version", 1) < 3 and prefixes[0]+"bond_response" not in names:
                wanted.discard(prefixes[0]+"bond_response")
            if meta.get("version", 1) < 4 and prefixes[0]+"bond_turn" not in names:
                wanted.discard(prefixes[0]+"bond_turn")
            if meta.get("version", 1) < 5 and prefixes[0]+"translation" not in names:
                wanted.discard(prefixes[0]+"translation")
            if meta.get("version", 1) < 6 and prefixes[0]+"bond_contrast" not in names:
                wanted.discard(prefixes[0]+"bond_contrast")
            if meta.get("version", 1) < 7 and prefixes[0]+"internal_stiffness" not in names:
                wanted.discard(prefixes[0]+"internal_stiffness")
            if meta.get("version", 1) < 7 and prefixes[0]+"shell_stiffness" not in names:
                wanted.discard(prefixes[0]+"shell_stiffness")
            if meta.get("version", 1) < 8 and prefixes[0]+"linear_work" not in names:
                wanted.discard(prefixes[0]+"linear_work")
        wrong = sorted((names ^ wanted) | {k for k in names & wanted
                                            if tuple(stored[k].shape) != tuple(expected[k].shape)})
        if wrong:
            raise ValueError(f"Incomplete or incompatible orbital checkpoint tensors {wrong[:5]}")
    model._missing_quantum_extensions = tuple(
        prefix for prefix in _QUANTUM_STATE_PREFIXES if not any(k.startswith(prefix) for k in stored))


def _copy_matching_pretrained_weights(
    target: torch.nn.Module,
    source: torch.nn.Module,
    *,
    source_elements: Sequence[int],
    target_elements: Sequence[int],
    source_cfg: Optional[ModelConfig] = None,
    target_cfg: Optional[ModelConfig] = None,
) -> Dict[str, Any]:
    """Warm-start compatible tensors, remapping element-indexed rows exactly."""
    target_state = target.state_dict()
    source_state = source.state_dict()
    source_index = {int(z): index for index, z in enumerate(source_elements)}
    target_index = {int(z): index for index, z in enumerate(target_elements)}
    shared_elements = sorted(set(source_index) & set(target_index))
    element_keys = {
        "ground.atomic_energies",
        "ground.moment_coefficients",
        "ground.core.embed.weight",
        "response.core.embed.weight",
    }
    loaded: List[str] = []
    remapped: List[str] = []
    skipped: Dict[str, str] = {}
    retained_buffers: List[str] = []
    loaded_numel = 0
    loaded_ground_trainable_numel = 0
    target_parameters = dict(target.named_parameters())
    radial_settings_match = bool(
        source_cfg is not None
        and target_cfg is not None
        and str(source_cfg.rbf_type) == str(target_cfg.rbf_type)
        and float(source_cfg.r_max) == float(target_cfg.r_max)
        and int(source_cfg.num_radial_basis) == int(target_cfg.num_radial_basis)
    )
    adding_spin = getattr(target, "spin_layer", None) is not None and getattr(source, "spin_layer", None) is None
    # Loading an old model synthesizes zero orbital heads. They carry no
    # basis information and cannot constrain the new orbital dimension.
    absent = tuple(getattr(source, "_missing_quantum_extensions", ()))
    active = set(getattr(source, "active_sockets", ()))
    fresh = []
    for prefix in _QUANTUM_STATE_PREFIXES:
        values = [v for k, v in source_state.items() if k.startswith(prefix)]
        if not values or ((prefix in absent or prefix.split(".")[1] not in active)
                          and all(not torch.count_nonzero(v) for v in values)):
            fresh.append(prefix)
    if not any(k.startswith(_PARITY_STATE_PREFIXES) for k in source_state):
        fresh.extend(_PARITY_STATE_PREFIXES)
    if not any(k.startswith("optical.prior.ipa_contrast.") for k in source_state):
        fresh.append("optical.prior.ipa_contrast.")
    if not any(k.startswith("optical.ipa_reaction.") for k in source_state):
        fresh.append("optical.ipa_reaction.")
    if not any(k.startswith("optical.ipa_profile.") for k in source_state):
        fresh.append("optical.ipa_profile.")
    for field in ("optical.contact", "optical.shg_contact", "optical.shg_virtual_mix", "optical.shg_permutation",
                  "optical.shg_drive.weight", "optical.shg_drive.bias",
                  "optical.rank3.radial_multiplets", "optical.rank3.site_multiplets",
                  "optical.rank3.mixed_multiplets", "optical.rank3.bond_response"):
        if field not in source_state:
            fresh.append(field)
    for field in ("optical.static_delta_gate","optical.ionic_delta_gate",
                  *("optical."+name for name in _INLINE_OPTICAL_NAMES)):
        if field not in source_state:
            fresh.append(field)
    if "ground.charge_head.weight" not in source_state:
        fresh.append("ground.charge_head.weight")
    if "ground.moment_coefficients" not in source_state:
        fresh.append("ground.moment_coefficients")
    elif ("ground.moment_coefficients" in target_state and
          source.ground.moment_cutoff != target.ground.moment_cutoff and
          torch.count_nonzero(source_state["ground.moment_coefficients"])):
        raise ValueError("Changing a fitted PES moment radius redefines every radial function")
    initialized: List[str] = []
    for name, target_value in target_state.items():
        if name=="optical.inline_legacy_auto" and name not in source_state:
            # Warm starts assemble a full target state, bypassing module
            # migrations. Only a prior optical head has legacy semantics.
            legacy=("optical.prior.gap.weight" in source_state
                    and "optical.inline_pop_gate" not in source_state
                    and getattr(source_cfg,"optical_population","auto")=="auto")
            target_state[name]=target_value.new_tensor(legacy)
            initialized.append(name)
            continue
        if name.startswith(tuple(fresh)):
            initialized.append(name)
            continue
        source_value = source_state.get(name)
        if source_value is None:
            skipped[name] = "missing from checkpoint"
            continue
        if name == "d4.type_zs" and not torch.equal(source_value.cpu(), target_value.cpu()):
            # This buffer indexes target species. Reordered or added elements use the new table.
            retained_buffers.append(name)
            continue
        if not radial_settings_match and ".core.rbf." in name:
            skipped[name] = "kept target radial-basis geometry"
            continue
        if name in element_keys:
            if name.endswith("embed.weight"):
                if (
                    source_value.ndim != 2
                    or target_value.ndim != 2
                    or source_value.shape[0] != target_value.shape[0]
                ):
                    skipped[name] = (
                        f"incompatible shape {tuple(source_value.shape)} -> "
                        f"{tuple(target_value.shape)}"
                    )
                    continue
                copied = target_value.clone()
                for atomic_number in shared_elements:
                    copied[:, target_index[atomic_number]] = source_value[
                        :, source_index[atomic_number]
                    ].to(dtype=copied.dtype)
            else:
                if source_value.shape[1:] != target_value.shape[1:] or source_value.ndim not in (1, 2):
                    skipped[name] = "invalid atomic-reference shape"
                    continue
                copied = target_value.clone()
                for atomic_number in shared_elements:
                    copied[target_index[atomic_number]] = source_value[
                        source_index[atomic_number]
                    ].to(dtype=copied.dtype)
            target_state[name] = copied
            loaded.append(name)
            remapped.append(name)
            copied_entries = (
                len(shared_elements) * int(copied.shape[0])
                if name.endswith("embed.weight")
                else len(shared_elements)*int(copied[0].numel())
            )
            loaded_numel += copied_entries
            if name.startswith("ground.") and name in target_parameters:
                loaded_ground_trainable_numel += copied_entries
            continue
        if source_value.shape != target_value.shape:
            skipped[name] = (
                f"incompatible shape {tuple(source_value.shape)} -> "
                f"{tuple(target_value.shape)}"
            )
            continue
        copied = source_value.to(dtype=target_value.dtype)
        copied_entries = copied.numel()
        if adding_spin and name.startswith("ground.core.film_layers.") and name.endswith(".weight"):
            # A nonmagnetic checkpoint never trained the two spin-conditioning columns.
            copied = copied.clone()
            copied[:, 2:] = target_value[:, 2:]
            copied_entries = copied[:, :2].numel()
            remapped.append(name)
        target_state[name] = copied
        loaded.append(name)
        loaded_numel += copied_entries
        if name.startswith("ground.") and name in target_parameters:
            loaded_ground_trainable_numel += copied_entries
    if _POSITION_FIT_KEY in source_state and isinstance(target,MixedGranularityE3GNN):
        target_state[_POSITION_FIT_KEY]=source_state[_POSITION_FIT_KEY]
        retained_buffers.append(_POSITION_FIT_KEY)
    target.load_state_dict(target_state, strict=True)
    return {
        "loaded": loaded,
        "remapped": remapped,
        "retained_buffers": retained_buffers,
        "initialized_extensions": initialized,
        "skipped": skipped,
        "shared_elements": shared_elements,
        "missing_dataset_elements": sorted(set(target_index) - set(source_index)),
        "loaded_numel": int(loaded_numel),
        "loaded_ground_trainable_numel": int(loaded_ground_trainable_numel),
    }


def _initialize_model_from_checkpoint(
    *,
    checkpoint_path: str,
    target_cfg: ModelConfig,
    target_elements: Sequence[int],
    atomic_energies: Optional[Sequence[float]] = None,
    missing_atomic_energies_factory: Optional[Callable[[], Sequence[float]]] = None,
    mixed: Optional[bool] = None,
) -> Tuple[DualLayerFieldModel, Dict[str, Any]]:
    """Construct the selected architecture and warm-start compatible weights.

    ``mixed`` selects MixedGranularityE3GNN explicitly; ``None`` keeps the
    historical rule that reads only the ``enable_*`` physics flags.
    """
    source = DualLayerFieldModel.load(
        checkpoint_path, map_location="cpu", allow_unsafe_legacy=True
    )
    # Continue a pre-metric Base without changing the frozen PES or the
    # response frame. Newly initialized models use the metric convention.
    if (target_cfg.d4_periodic_mode=="auto" and getattr(source,"d4",None) is not None
            and not getattr(source.d4,"periodic",False)):
        target_cfg = replace(target_cfg,d4_periodic_mode="legacy")
    if source.cfg.physics_revision == 2 and target_cfg.physics_revision == 3:
        target_cfg = replace(target_cfg, physics_revision=2)
    if getattr(source.cfg, "learn_ipa_response", False):
        target_cfg = replace(target_cfg, learn_ipa_response=True)
    if getattr(source.cfg,"shg_virtual_moments",False):
        target_cfg = replace(target_cfg,shg_virtual_moments=True)
    if getattr(source.cfg,"ipa_modal_screening",False):
        target_cfg = replace(target_cfg,ipa_modal_screening=True)
    if getattr(source.cfg,"shg_normalize_multipoles",False):
        target_cfg = replace(target_cfg,shg_normalize_multipoles=True)
    for key in ("linear_normalize_multipoles","optical_sum_budget","shg_bond_response"):
        if getattr(source.cfg,key,False):
            target_cfg = replace(target_cfg, **{key:True})
    if target_cfg.independent_ipa is None and getattr(source.cfg, "independent_ipa", None):
        target_cfg = replace(target_cfg, independent_ipa=True)
    if target_cfg.condition_charge is None and getattr(source.cfg, "condition_charge", None):
        target_cfg = replace(target_cfg, condition_charge=True)
    if target_cfg.pes_moment_cutoff is None and source.cfg.pes_moment_cutoff:
        target_cfg = replace(target_cfg, pes_moment_cutoff=source.cfg.pes_moment_cutoff)
    if not target_cfg.energy_reference_offsets and source.cfg.energy_reference_offsets:
        target_cfg = replace(target_cfg, energy_reference_offsets=source.cfg.energy_reference_offsets)
    source_index = {
        int(atomic_number): index
        for index, atomic_number in enumerate(source.z_table_zs)
    }
    target_values = [int(value) for value in target_elements]
    missing_elements = sorted(set(target_values) - set(source_index))
    fitted_missing = False
    if atomic_energies is None:
        target_atomic_energies = np.zeros((len(target_values),), dtype=float)
        if missing_elements:
            if missing_atomic_energies_factory is None:
                raise ValueError(
                    "Pretrained checkpoint is missing dataset elements "
                    f"{missing_elements}; target atomic references are required"
                )
            target_atomic_energies = np.asarray(
                missing_atomic_energies_factory(), dtype=float
            ).reshape(-1)
            fitted_missing = True
    else:
        target_atomic_energies = np.asarray(atomic_energies, dtype=float).reshape(-1)
    if target_atomic_energies.size != len(target_values):
        raise ValueError(
            "Target atomic-energy table has "
            f"{target_atomic_energies.size} entries for {len(target_values)} elements"
        )
    source_atomic_energies = (
        source.ground.atomic_energies.detach().cpu().numpy().reshape(-1)
    )
    for target_index, atomic_number in enumerate(target_values):
        if atomic_number in source_index:
            target_atomic_energies[target_index] = source_atomic_energies[
                source_index[atomic_number]
            ]
    use_mixed = _model_uses_mixed_granularity(target_cfg) if mixed is None else bool(mixed)
    model_class = MixedGranularityE3GNN if use_mixed else DualLayerFieldModel
    with _temporary_default_dtype(target_cfg.dtype):
        target = model_class(
            z_table=AtomicNumberTable(target_elements),
            atomic_energies_1d=target_atomic_energies,
            cfg=target_cfg,
        )
    report = _copy_matching_pretrained_weights(
        target,
        source,
        source_elements=source.z_table_zs,
        target_elements=target_elements,
        source_cfg=source.cfg,
        target_cfg=target_cfg,
    )
    if int(report["loaded_ground_trainable_numel"]) <= 0:
        raise ValueError(
            "Pretrained checkpoint has no compatible Layer-1 trainable weights. "
            "Match num_channels, parity mode, and radial basis dimensions."
        )
    report["source_architecture"] = asdict(source.cfg)
    report["target_architecture"] = asdict(target_cfg)
    report["fitted_missing_atomic_energies"] = bool(fitted_missing)
    target.base_validation_mechanics = getattr(source, "checkpoint_metadata", {}).get("base_validation_mechanics")
    return target, report


_SHEET_AUX_SOCKETS = {"stiffness_sheet": "elastic_mechanics", "binding_energy_areal": "pes_core"}
