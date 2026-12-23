

def _coerce_config_bool(value: Any) -> bool:
    """Parse JSON/legacy GUI booleans without treating ``"false"`` as true."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "t", "yes", "y", "on", "enabled"}:
            return True
        if text in {"0", "false", "f", "no", "n", "off", "disabled", ""}:
            return False
        raise ValueError(f"Invalid boolean value: {value!r}")
    return bool(value)


def _coerce_like_default(value: Any, default: Any) -> Any:
    if value is None:
        return None
    if isinstance(default, bool):
        return _coerce_config_bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        return tuple(value) if not isinstance(value, str) else (value,)
    return value


def _deep_merge_config(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Merge generated config values while retaining unknown future fields."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_config(dict(result[key]), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


_GUI_TRAIN_DIRECT_FIELDS: Tuple[str, ...] = (
    "device", "cpu_threads", "dataset", "static_data", "response_data",
    "base_ckpt", "out_ckpt", "epochs", "lr", "batch_size", "val_fraction",
    "seed", "w_energy", "w_forces", "w_stress", "w_piezoelectric",
    "w_magnetoelastic", "force_loss",
    "force_huber_delta", "stress_loss", "stress_huber_delta", "energy_huber_delta",
    "force_residual_scale", "stress_residual_scale", "fit_energy_reference_offsets",
    "balance_force_stress_batches", "stratify_force_weights", "weight_decay", "ema_decay", "w_dipole", "w_polarizability", "w_charges", "w_atomic_dipoles",
    "w_atomic_polarizability", "w_c6", "w_bec", "w_magnetic_moments",
    "w_effective_field", "w_j", "w_di", "w_dmi", "w_bec_sum_rule",
    "w_waloss", "waloss_diagonal_weight", "waloss_off_diagonal_weight",
    "w_coupling_consistency", "label_aware_coupling", "lr_scheduler",
    "export_sevennet", "save_epoch_artifacts", "save_epoch_plots", "stream_hdf5",
    "cache_neighbor_graphs",
    # Fields owned by the socket panel and the unified loss card.
    "w_stress_sheet", "w_stress_wire", "sheet_stress_huber_delta",
    "wire_stress_huber_delta", "w_ipa", "w_rpa", "w_bse", "w_shg", "w_alpha_static",
    "w_static_polarizability_reduced", "w_optical_prior", *_GAP_LOSS_FIELDS, "w_ionic_dielectric",
    "gap_threshold_mode", "gap_fixed_threshold", "optical_delta_mode", "optical_position_fit", "validation_task_scope", *_OPTICAL_TRAIN_FIELDS, *_ELASTIC_TRAIN_FIELDS, "lr_ground",
    "w_relaxed_dielectric", "w_stiffness_sheet", "w_exciton_binding",
    "w_binding_energy_areal", "active_sockets", "auto_quantum_sockets", "training_stage", *_QUANTUM_TRAIN_FIELDS,
    "auto_pad_2d_vacuum", "vacuum_padding_angstrom",
    "mixed2d_include_unsafe_train", "mixed2d_baseline", "mixed2d_prototype_holdout",
    "mixed2d_joint_mass_rows",
)
# TrainConfig fields whose default is None: a blank or None value keeps None,
# anything else is converted with the given type.
_TRAIN_OPTIONAL_FIELD_TYPES: Dict[str, Callable[[Any], Any]] = {
    **dict.fromkeys(_QUANTUM_TRAIN_FIELDS, float),
    **dict.fromkeys(_QUANTUM_INTEGER_FIELDS, int),
    **dict.fromkeys(_OPTICAL_TUNING_FLAGS, _coerce_config_bool),
    "w_optical_prior": float,
    "w_static_polarizability_reduced": float,
    "stratify_force_weights": _ipa_reference_value,
    "mixed2d_joint_mass_rows": int,
    "training_stage": str,
    "lr_ground": float,
    "lr_response": float,
    "w_dipole_final": float,
    "w_polarizability_final": float,
    "mps_edge_budget_override": int,
}


def _coerce_train_field(name: str, value: Any, default: Any) -> Any:
    """Coerce one TrainConfig value, honouring fields whose default is None."""
    if name in _TRAIN_OPTIONAL_FIELD_TYPES:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _TRAIN_OPTIONAL_FIELD_TYPES[name](value)
    if name in ("active_sockets", "auto_quantum_sockets"):
        if value is None or value == "":
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        return tuple(str(item) for item in value)
    return _coerce_like_default(value, default)


def _gui_quantum_train_options(values):
    """Parse the same socket fields at export, validation and launch.

    The two global socket weights are applied once by the router. Window
    weights live inside an observed-channel integral and have no socket
    multiplier of their own.
    """
    result = {}
    for key in _QUANTUM_TRAIN_FIELDS:
        if key in ("w_band_hamiltonian", "w_epc") or values.get(key) is None:
            continue
        try:
            result[key] = (_coerce_config_bool(values[key]) if key in _OPTICAL_TUNING_FLAGS
                           else _parse_gui_numeric_value(key, values[key]))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} — {error}") from error
    return result


def _gui_control_text(text, field):
    """Keep paths and choice identifiers verbatim, even if they look numeric."""
    if field.kind in ("text", "choice"):
        return str(text).strip()
    if field.kind == "bool":
        return _coerce_config_bool(text)
    try:
        return int(str(text), 10) if field.kind == "int" else float(text)
    except (TypeError, ValueError, OverflowError):
        # Partially typed values remain editable until launch validation.
        return str(text).strip()


def _legacy_vars_to_gui_values(raw_vars: Dict[str, Any]) -> Dict[str, Any]:
    mapping = globals().get("LEGACY_TK_VARIABLES", {})
    reverse = {str(variable): str(key) for key, variable in dict(mapping).items()}
    # These aliases predate the shared Qt/Tk variable map.
    reverse.update({"var_out": "out_ckpt", "var_lr_ground_scale": "joint_lr_ground_scale"})
    return {
        reverse[str(name)]: value
        for name, value in raw_vars.items()
        if str(name) in reverse
    }


def _train_payload_from_gui_values(
    values: Dict[str, Any], training_mode: str = "joint"
) -> Dict[str, Any]:
    """Convert GUI-shaped values into a typed, canonical TrainConfig payload."""
    selected_mode = str(training_mode or "joint").strip().lower()
    if selected_mode == "full_chain":
        selected_mode = "joint"
    if selected_mode not in {"base", "response", "joint"}:
        selected_mode = "joint"
    train_defaults = TrainConfig(mode=selected_mode)
    model_defaults = ModelConfig()
    payload: Dict[str, Any] = {"mode": selected_mode}
    for name in _GUI_TRAIN_DIRECT_FIELDS:
        if name not in values:
            continue
        default = getattr(train_defaults, name)
        payload[name] = (
            _parse_cpu_threads(values[name])
            if name == "cpu_threads"
            else _coerce_train_field(name, values[name], default)
        )
    model_payload: Dict[str, Any] = {}
    for name in ModelConfig.__dataclass_fields__:
        if name in values:
            model_payload[name] = _coerce_like_default(
                values[name], getattr(model_defaults, name)
            )
    if "strain_tangent_weight" in values:
        payload.setdefault("w_elastic_consistency", float(values["strain_tangent_weight"]))
    model_payload.update(_quantum_model_options(values))
    payload.update(_gui_quantum_train_options(values))
    if model_payload:
        if bool(model_payload.get("enable_pme")):
            model_payload["enable_qeq"] = True
        if bool(model_payload.get("e3mu_use_l3")) or bool(
            model_payload.get("enable_film")
        ):
            model_payload["e3mu_use_parity"] = True
        if bool(model_payload.get("enable_dmi")):
            model_payload["enable_spin"] = True
            model_payload["e3mu_use_parity"] = True
        payload["model"] = model_payload
    aliases = {
        "warmup_epochs": "warmup_freeze_epochs",
        "w_alpha_final": "w_polarizability_final",
    }
    for gui_name, config_name in aliases.items():
        if gui_name in values:
            payload[config_name] = _coerce_like_default(
                values[gui_name], getattr(train_defaults, config_name)
            )
    if selected_mode == "joint" and "lr" in payload:
        learning_rate = float(payload["lr"])
        if "lr_ground_scale" in values and "joint_lr_ground_scale" not in values:
            payload["joint_lr_ground_scale"] = float(values["lr_ground_scale"])
        if "lr_response_scale" in values:
            payload["lr_response"] = learning_rate * float(values["lr_response_scale"])
    return payload


def _quantum_auto_flags(name, info):
    """Older v6 panels persisted both reserved sockets as off with zero weight.

    Do not interpret those read-only placeholders as user choices. A new
    panel records explicit enable and weight overrides independently.
    """
    control = "k_path" if name == "band_hamiltonian" else "q_grid"
    legacy = (not info.get("enabled", True) and str(info.get("weight", "")) in ("0", "0.0")
              and set(info.get("controls", {})) <= {control} and "auto_enabled" not in info)
    return bool(info.get("auto_enabled", legacy)), bool(info.get("auto_weight", legacy)), legacy


_MODEL_RESPONSE_FLAGS = ("epc_sheet_dipoles", "deq_permanent_interactions")


def _model_response_flags(values: Dict[str, Any]) -> Dict[str, Any]:
    """Collect flat and nested field conventions before applying GUI overrides."""
    result = copy.deepcopy(values)
    for key in _MODEL_RESPONSE_FLAGS:
        candidates = [result.pop(key, None)]
        for name in ("model", "model_config"):
            group = result.get(name)
            if isinstance(group, dict) and key in group:
                candidates.append(group.pop(key))
        flags = {_coerce_config_bool(v) for v in candidates if v is not None}
        if len(flags) > 1:
            raise ValueError(f"Conflicting {key} values in the training configuration")
        if flags:
            target = "model_config" if "model_config" in result and "model" not in result else "model"
            result.setdefault(target, {})[key] = flags.pop()
    return result


def _extract_train_config_payload(values: Dict[str, Any]) -> Dict[str, Any]:
    """Accept canonical, modern GUI, and legacy Tk JSON configuration shapes."""
    if not isinstance(values, dict):
        raise TypeError("Training configuration must be a JSON object")
    if (isinstance(values.get("workflow"), dict) and values["workflow"].get("train_config_basis") == "resolved"
            and isinstance(values.get("train_config"), dict)):
        # v6 desktop snapshot contains the loss router's effective weights.
        return _model_response_flags(values["train_config"])
    if isinstance(values.get("sockets"), dict):
        values = copy.deepcopy(values)
        visible = values.setdefault("values", {})
        automatic = []
        for name, info in values["sockets"].items():
            if not isinstance(info, dict):
                continue
            for key, value in info.get("controls", {}).items():
                if key == "strain_tangent_weight":
                    key = "w_elastic_consistency"
                if key in (*_QUANTUM_MODEL_FIELDS, *_QUANTUM_TRAIN_FIELDS, "shg_energy_reference",
                            "deq_permanent_interactions", "w_elastic_consistency",
                            "optical_delta_mode", "optical_position_fit", "validation_task_scope", "w_optical_ipa_pretrain", "shg_resolution",
                            "stratify_force_weights", "learn_ipa_response"):
                    visible.setdefault(key, value)
            if name in ("band_hamiltonian", "epc_socket") and "weight" in info:
                key = "w_epc" if name == "epc_socket" else "w_band_hamiltonian"
                auto, weight_auto, legacy = _quantum_auto_flags(name, info)
                if auto:
                    automatic.append(name)
                if legacy:
                    visible["k_path" if name == "band_hamiltonian" else "q_grid"] = 1
                visible[key] = ((1. if weight_auto else info["weight"])
                                if auto or info.get("enabled", True) else 0.)
        if automatic:
            visible["auto_quantum_sockets"] = tuple(sorted(automatic))
        if isinstance(values.get("gui"), dict) and values["gui"].get("active_sockets"):
            visible.setdefault("active_sockets", values["gui"]["active_sockets"])
    if isinstance(values.get("train_config"), dict):
        canonical = _model_response_flags(values["train_config"])
        if "model_config" in canonical and "model" not in canonical:
            canonical["model"] = canonical.pop("model_config")
        if isinstance(values.get("values"), dict):
            # GUI values are the most recently visible/edited state. Overlay
            # them onto hidden TrainConfig fields while retaining the latter.
            gui_payload = _train_payload_from_gui_values(
                dict(values["values"]),
                str(values.get("training_mode", canonical.get("mode", "joint"))),
            )
            canonical = _deep_merge_config(canonical, gui_payload)
        return canonical
    if isinstance(values.get("values"), dict):
        return _train_payload_from_gui_values(
            dict(values["values"]), str(values.get("training_mode", "joint"))
        )
    raw_vars = values.get("vars")
    if isinstance(raw_vars, dict):
        return _train_payload_from_gui_values(
            _legacy_vars_to_gui_values(raw_vars),
            str(values.get("training_mode", "joint")),
        )
    return _model_response_flags(values)


def _extract_gui_values_from_config(values: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten any supported configuration shape into modern GUI keys."""
    payload = _extract_train_config_payload(values)
    flattened: Dict[str, Any] = {
        key: value
        for key, value in payload.items()
        if key in _GUI_TRAIN_DIRECT_FIELDS
    }
    model_values = payload.get("model", payload.get("model_config", {}))
    if isinstance(model_values, dict):
        flattened.update(
            (key, value)
            for key, value in model_values.items()
            if key in ModelConfig.__dataclass_fields__
        )
    if "warmup_freeze_epochs" in payload:
        flattened["warmup_epochs"] = payload["warmup_freeze_epochs"]
    for field_name, gui_key, initial in (
        ("w_dipole_final", "w_dipole_final", "w_dipole"),
        ("w_polarizability_final", "w_alpha_final", "w_polarizability"),
    ):
        if field_name in payload:
            final = payload[field_name]
            # Legacy null means that the initial loss weight stays constant.
            flattened[gui_key] = payload.get(initial, 0.) if final is None else final
    try:
        learning_rate = float(payload.get("lr", 0.0))
        if learning_rate != 0.0 and payload.get("lr_response") is not None:
            flattened["lr_response_scale"] = float(payload["lr_response"]) / learning_rate
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    raw_vars = values.get("vars")
    if isinstance(raw_vars, dict):
        flattened.update(_legacy_vars_to_gui_values(raw_vars))
    if isinstance(values.get("values"), dict):
        flattened.update(copy.deepcopy(dict(values["values"])))
    if "lr_ground" in flattened and flattened["lr_ground"] is None:
        flattened["lr_ground"] = ""
    if "lr_ground_scale" in flattened:
        flattened.setdefault("joint_lr_ground_scale", flattened.pop("lr_ground_scale"))
    for final, initial in (("w_dipole_final", "w_dipole"), ("w_alpha_final", "w_polarizability")):
        if final in flattened and flattened[final] is None:
            flattened[final] = payload.get(initial, 0.)
    for key in _MODEL_RESPONSE_FLAGS:
        if key in flattened and flattened[key] is not None:
            flattened[key] = _coerce_config_bool(flattened[key])
    if "gap_threshold_mode" in flattened:
        flattened["gap_threshold_mode"] = _gap_threshold_mode(flattened["gap_threshold_mode"])
    for tri_key in ("condition_charge", "stratify_force_weights"):
        if tri_key in flattened:
            tri_val = _ipa_reference_value(flattened[tri_key])
            flattened[tri_key] = "auto" if tri_val is None else ("on" if tri_val else "off")
    return flattened


def _migrate_gap_weights(values):
    if "strain_tangent_weight" in values:
        values.setdefault("w_elastic_consistency", values.pop("strain_tangent_weight"))
    legacy = values.pop("w_optical_prior", None)
    if legacy not in (None, ""):
        values.setdefault("w_gap_pos", legacy)
        values.setdefault("w_zero_gap", legacy)
        values.setdefault("w_optical_onset_consistency", .25 * float(legacy))
    if "gap_threshold_mode" in values:
        values["gap_threshold_mode"] = _gap_threshold_mode(values["gap_threshold_mode"])
    if "gap_fixed_threshold" in values:
        values["gap_fixed_threshold"] = _gap_threshold(values["gap_fixed_threshold"])
    return values


def train_config_from_dict(values: Dict[str, Any]) -> TrainConfig:
    """Load a TrainConfig with schema migration and unknown-field tolerance."""
    payload = _migrate_gap_weights(_extract_train_config_payload(values))
    if "model" not in payload and isinstance(payload.get("model_config"), dict):
        payload["model"] = payload.pop("model_config")
    payload.setdefault("mode", "joint")
    model_values = payload.pop("model", {})
    key_values = payload.pop("keys", {})

    model_defaults = ModelConfig()
    typed_model = {
        key: _coerce_like_default(value, getattr(model_defaults, key))
        for key, value in dict(model_values).items()
        if key in ModelConfig.__dataclass_fields__
    }
    model = ModelConfig(**typed_model)
    key_defaults = DatasetKeys()
    keys = DatasetKeys(
        **{
            key: _coerce_like_default(value, getattr(key_defaults, key))
            for key, value in dict(key_values).items()
            if key in DatasetKeys.__dataclass_fields__
        }
    )
    train_defaults = TrainConfig(mode=str(payload.get("mode", "joint")))
    allowed = {
        key: (
            _parse_cpu_threads(value)
            if key == "cpu_threads"
            else _coerce_train_field(key, value, getattr(train_defaults, key))
        )
        for key, value in payload.items()
        if key in TrainConfig.__dataclass_fields__ and key not in {"model", "keys"}
    }
    allowed["model"] = model
    allowed["keys"] = keys
    return TrainConfig(**allowed)


_INFERENCE_DTYPES = ("checkpoint", "float64")


def _checkpoint_device(model, device_name, inference_dtype="checkpoint"):
    """An explicit double precision request is a reference calculation."""
    if inference_dtype not in _INFERENCE_DTYPES:
        raise ValueError("Inference precision must be checkpoint or float64")
    dtype = getattr(getattr(model, "cfg", None), "dtype", None) or "float32"
    if inference_dtype == "float64":
        dtype = "float64"
        selected = str(device_name or "auto").strip().lower()
        if selected == "mps":
            raise ValueError("FP64 verification requires CPU, CUDA or MLX. Use checkpoint precision on MPS.")
        if selected == "auto" and _default_device_name() == "mps":
            device_name = "cpu"
    return resolve_device(device_name, dtype=str(dtype))


def checkpoint_model_mode(model: torch.nn.Module) -> Tuple[str, str]:
    """Infer the physically trained inference surface recorded by a checkpoint."""
    from collections.abc import Mapping

    metadata = getattr(model, "checkpoint_metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}

    explicit = str(metadata.get("recommended_inference_mode", "")).strip().lower()
    if explicit in ("full_coupled", "ground_only"):
        return explicit, "checkpoint recommended_inference_mode"

    training_mode = str(metadata.get("training_mode", "")).strip().lower()
    if training_mode == "base":
        return "ground_only", "checkpoint training_mode=base"
    if training_mode in ("response", "joint"):
        return "full_coupled", f"checkpoint training_mode={training_mode}"

    loss_weights = metadata.get("loss_weights")
    if isinstance(loss_weights, Mapping):
        found_response_weight = False
        active_response_weight = False
        for name in (
            "w_piezoelectric",
            "w_magnetoelastic",
            "w_dipole",
            "w_polarizability",
            "w_charges",
            "w_atomic_dipoles",
            "w_atomic_polarizability",
            "w_c6",
            "w_bec",
            "w_magnetic_moments",
            "w_effective_field",
            "w_j",
            "w_di",
            "w_dmi",
            "w_ipa", "w_rpa", "w_bse", "w_shg", "w_alpha_static",
            "w_ionic_dielectric", "w_relaxed_dielectric", "w_exciton_binding",
            "w_band_hamiltonian", "w_epc", "w_epc_gamma",
        ):
            if name not in loss_weights:
                continue
            try:
                value = float(loss_weights[name])
                if math.isfinite(value):
                    found_response_weight = True
                    active_response_weight |= value > 0.
            except (TypeError, ValueError):
                continue
        if active_response_weight:
            return "full_coupled", "checkpoint has response supervision"
        if found_response_weight:
            return "ground_only", "legacy checkpoint has no response supervision"

    checkpoint_path = str(getattr(model, "checkpoint_path", "") or "")
    stem = Path(checkpoint_path).stem.lower() if checkpoint_path else ""
    if re.search(r"(?:^|[\s_.-])base(?:$|[\s_.-])", stem):
        return "ground_only", "legacy base-checkpoint filename"

    return "full_coupled", "no stage metadata; preserving complete-model behavior"


def _inference_model(path, device_name, precision, threads, *, single=False):
    # Build new nonpersistent bases at the reference precision before the
    # state copy. Casting the final spectrum alone cannot resolve nearly
    # cancelling odd responses. Never rewrite the serialized model.
    if precision == "float64" or not single:
        torch.set_default_dtype(torch.float64)
    model = DualLayerFieldModel.load(path, map_location="cpu", allow_unsafe_legacy=single)
    saved = str(getattr(model.cfg, "dtype", None) or "float32")
    device, dtype = _checkpoint_device(model, device_name, precision)
    if threads is not None:
        # Limit only automatic host parallelism for single-frame inference and
        # accelerator staging. Explicit overrides and environment policy win.
        auto = _parse_cpu_threads(threads) == "auto"
        if (auto and not os.environ.get("E3MU_NUM_THREADS", "").strip()
                and (single or compute_engine() == "mlx")):
            threads = min(4, torch.get_num_threads())
        _configure_torch_cpu_threads(threads, device)
    set_default_dtype(dtype)
    model.cfg.dtype = dtype
    model.to(device=device, dtype=torch.get_default_dtype()).eval()
    execution = str(device)
    if compute_engine() == "mlx":
        execution = "gpu" if MLXEngine.device_for(getattr(mx, dtype)) == mx.gpu else "cpu"
    runtime = dict(checkpoint_dtype=saved, requested=precision, dtype=dtype, engine=compute_engine(),
                   device=execution, torch_device=str(device), cpu_threads=torch.get_num_threads())
    return model, device, runtime


def _add_inference_arguments(parser):
    parser.add_argument("--cpu-threads", default="auto",
                        help="PyTorch CPU threads for inference. Use auto or a positive integer.")
    parser.add_argument("--inference-dtype", choices=_INFERENCE_DTYPES, default="checkpoint",
                        help="Rebuild and solve in float64 to check weak or nearly cancelling signals. "
                             "MLX uses its CPU stream for float64.")
