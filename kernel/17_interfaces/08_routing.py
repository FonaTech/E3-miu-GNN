

class SocketRouter:
    """Bridge between a DatasetManifest and the socket registry.

    States follow three rules, evaluated in registry order:

    * UNAVAILABLE: the optional backend is not installed, the dataset has no
      lattice rank in ``spec.domains``, or a ``requires`` socket is not
      enabled. The reason names the cause.
    * AUTO_ACTIVE: compatible and supervised by at least one ``spec.targets``
      label of the manifest; ``pes_core`` is always active.
    * OPTIONAL_COMPAT: compatible without supervision, or a reserved socket.
      Reserved sockets stay locked off with the reason ``Reserved``.

    A user override may switch any compatible, non-reserved socket on or off.
    A dependency of an enabled socket is enabled automatically.
    """

    CORE_SOCKETS = ("pes_core",)

    def __init__(self, registry: Optional[SocketRegistry] = None) -> None:
        self.registry = registry if registry is not None else build_socket_ui_registry()

    def specs(self) -> Tuple[SocketUISpec, ...]:
        return self.registry.ui_specs()

    def spec(self, socket_id: str) -> SocketUISpec:
        return self.registry.get(socket_id).ui

    def is_reserved(self, socket_id: str) -> bool:
        return bool(getattr(self.registry.get(socket_id), "reserved", False))

    @staticmethod
    def _backend_ok(socket: PhysicsSocket) -> bool:
        probe = getattr(socket, "backend_available", None)
        return bool(probe()) if callable(probe) else bool(socket.available())

    def supervising_labels(self, socket_id: str, manifest: Optional[DatasetManifest]) -> Tuple[str, ...]:
        if manifest is None:
            return ()
        spec = self.spec(socket_id)
        return tuple(name for name in spec.targets if manifest.has_label(name))

    def resolve(self, manifest: Optional[DatasetManifest] = None,
                overrides: Optional[Dict[str, bool]] = None,
                weights: Optional[Dict[str, float]] = None) -> List[SocketState]:
        overrides = dict(overrides or {})
        weights = dict(weights or {})
        domains = set(manifest.domains) if manifest is not None and manifest.domains else None
        base: Dict[str, SocketState] = {}
        for socket_id in self.registry.ids():
            socket = self.registry.get(socket_id)
            spec = socket.ui
            weight = float(weights.get(socket_id, spec.default_weight))
            if self.is_reserved(socket_id):
                base[socket_id] = SocketState(socket_id, SOCKET_OPTIONAL, False, 0.0,
                                              "Reserved: interface stub without a trained head; "
                                              "never activated automatically")
                continue
            if socket_id == "d4_dispersion" and domains and 0 in domains and not HAS_TAD_DFTD4:
                base[socket_id] = SocketState(socket_id, SOCKET_UNAVAILABLE, False, weight,
                                              "Install tad-dftd4 for datasets with molecular structures")
                continue
            if not self._backend_ok(socket):
                base[socket_id] = SocketState(socket_id, SOCKET_UNAVAILABLE, False, weight,
                                              "Backend module missing (optional dependency "
                                              "not installed)")
                continue
            if domains is not None and not (domains & set(spec.domains)):
                wanted = "/".join(f"{rank}D" for rank in spec.domains)
                present = "/".join(f"{rank}D" for rank in sorted(domains))
                base[socket_id] = SocketState(socket_id, SOCKET_UNAVAILABLE, False, weight,
                                              f"Lattice rank incompatible: needs {wanted}, "
                                              f"dataset has {present}")
                continue
            supervised = self.supervising_labels(socket_id, manifest)
            if supervised and socket_id in ("band_hamiltonian", "epc_socket") and socket_id not in weights:
                # Registry defaults stay zero for a legacy dataset. Observed
                # rows receive unit weight unless the user specified a value.
                weight = 1.
            if socket_id in self.CORE_SOCKETS:
                state, reason = SOCKET_ACTIVE, "Core potential of every stage"
            elif supervised:
                state, reason = SOCKET_ACTIVE, "Supervised by " + ", ".join(supervised)
            else:
                state, reason = SOCKET_OPTIONAL, ("Compatible; no supervising label "
                                                  "(optional physics prior)")
            enabled = state == SOCKET_ACTIVE
            if socket_id in overrides and socket_id not in self.CORE_SOCKETS:
                enabled = bool(overrides[socket_id])
                if enabled != (state == SOCKET_ACTIVE):
                    reason += " · user override: " + ("on" if enabled else "off")
            base[socket_id] = SocketState(socket_id, state, enabled, weight, reason)
        # First propagate hard exclusions (device, rank or an explicit switch).
        # Only then expand every viable request to its transitive prerequisites.
        # A compatible optional node may still be idle on the first pass, e.g.
        # static_em for an isolated SHG observation. Order is immaterial.
        required = {key: self.spec(key).requires for key in base}
        blocked = {key for key, state in base.items() if state.state == SOCKET_UNAVAILABLE
                   or (key in overrides and not state.enabled)}
        while True:
            invalid = {k: [p for p in parents if p not in base or p in blocked]
                       for k, parents in required.items() if k not in blocked}
            invalid = {k: names for k, names in invalid.items() if names}
            if not invalid:
                break
            for key, names in invalid.items():
                base[key] = SocketState(key, SOCKET_UNAVAILABLE, False, base[key].weight,
                                        "Requires " + ", ".join(names) + " (inactive or unavailable)")
            blocked.update(invalid)
        pending = [key for key, state in base.items() if state.enabled]
        while pending:
            key = pending.pop()
            for dep in required[key]:
                if not base[dep].enabled:
                    base[dep].enabled = True
                    base[dep].reason += f" · enabled as a prerequisite of {key}"
                    pending.append(dep)
        return [base[socket_id] for socket_id in self.registry.ids()]

    @staticmethod
    def enabled_ids(states: Iterable[SocketState]) -> Tuple[str, ...]:
        return tuple(state.socket_id for state in states
                     if state.enabled and state.state != SOCKET_UNAVAILABLE)

    def owner_of(self, weight_field: str) -> Optional[str]:
        for spec in self.specs():
            if any(name == weight_field for _label, name in spec.loss_fields):
                return spec.socket_id
        return None

    def loss_field_labels(self, weight_field: str) -> Tuple[str, ...]:
        labels: List[str] = []
        for spec in self.specs():
            labels.extend(label for label, name in spec.loss_fields if name == weight_field)
        if weight_field in NON_SOCKET_LOSS_FIELDS:
            labels.extend(NON_SOCKET_LOSS_FIELDS[weight_field])
        return tuple(dict.fromkeys(labels))

    def _loss_owner(self, weight_field: str, lookup: Dict[str, SocketState]) -> Optional[str]:
        """Choose one active path for a mixed electric-field derivative.

        Permanent local dipoles and neutralized charges contribute to d(mu)/dR
        even with QEq off. Keep QEq's original weight when enabled (including
        an explicit zero). The same active owner gates the widget and supplies
        the multiplier. Neither branch may manufacture an absent label.
        """
        owner = self.owner_of(weight_field)
        if owner == "electrostatics_qeq" and weight_field in ("w_bec", "w_bec_sum_rule"):
            primary, local = lookup.get(owner), lookup.get("static_em")
            if (primary is None or not primary.enabled or primary.state == SOCKET_UNAVAILABLE):
                if local is not None and local.enabled and local.state != SOCKET_UNAVAILABLE:
                    return "static_em"
        return owner

    def loss_field_status(self, weight_field: str, manifest: Optional[DatasetManifest],
                          states: Sequence[SocketState]) -> Tuple[bool, str]:
        """Whether one weight field can act, and why not."""
        lookup = {state.socket_id: state for state in states}
        owner = self._loss_owner(weight_field, lookup)
        if owner is not None:
            state = lookup.get(owner)
            if state is None or state.state == SOCKET_UNAVAILABLE:
                return False, f"Socket {owner} is unavailable"
            if not state.enabled:
                return False, f"Socket {owner} is disabled"
        labels = self.loss_field_labels(weight_field)
        if manifest is not None and manifest.ready and labels:
            if not any(manifest.has_label(label) for label in labels):
                return False, "No training label: " + ", ".join(labels)
        return True, ""

    def loss_weights(self, manifest: Optional[DatasetManifest], states: Sequence[SocketState],
                     page_weights: Dict[str, float]) -> Dict[str, float]:
        """Effective TrainConfig weights: page weight x socket weight, or zero.

        A field is zeroed when its socket is disabled or unavailable, or when
        the manifest is ready and has none of the field's labels. Fields that
        no socket declares are passed through unchanged.
        """
        lookup = {state.socket_id: state for state in states}
        result: Dict[str, float] = {}
        for name, value in page_weights.items():
            weight = float(value)
            active, _reason = self.loss_field_status(name, manifest, states)
            owner = self._loss_owner(name, lookup)
            if not active:
                weight = 0.0
            elif owner is not None:
                weight *= float(lookup[owner].weight)
            result[name] = weight
        return result

    @staticmethod
    def pme_notice(manifest: Optional[DatasetManifest], auto_pad: bool) -> str:
        """The downgrade message when PME must default to off, else ''."""
        count = int(getattr(manifest, "zero_vacuum_sheet_count", 0) or 0)
        if count and not auto_pad:
            return ZERO_VACUUM_PME_NOTICE.format(count=count)
        return ""

    def preflight(self, manifest: Optional[DatasetManifest], cfg: "TrainConfig",
                  states: Optional[Sequence[SocketState]] = None) -> List[str]:
        """Blocking problems for one TrainConfig; an empty list means go."""
        errors: List[str] = []
        try:
            _ipa_training_mode(cfg)
        except ValueError as exc:
            errors.append(str(exc))
        count = int(getattr(manifest, "zero_vacuum_sheet_count", 0) or 0)
        pme = bool(getattr(cfg.model, "enable_pme", False))
        if pme and count and not bool(cfg.auto_pad_2d_vacuum):
            errors.append(ZERO_VACUUM_PME_BLOCK.format(count=count))
        if pme and not HAS_TORCHPME:
            errors.append("enable_pme=True requires torch-pme, which is not installed.")
        if bool(cfg.auto_pad_2d_vacuum):
            thickness = float(cfg.vacuum_padding_angstrom)
            if not (math.isfinite(thickness) and thickness > 0.0):
                errors.append("vacuum_padding_angstrom must be a positive length in Angstrom.")
        if states is not None:
            lookup = {state.socket_id: state for state in states}
            for socket_id in cfg.active_sockets:
                state = lookup.get(socket_id)
                if state is None or state.state == SOCKET_UNAVAILABLE:
                    errors.append(f"Socket {socket_id} is unavailable: "
                                  + (state.reason if state else "unknown socket"))
        return errors


# ---------------------------------------------------------------------------
# GUI configuration schema v6 and lossless migration
# ---------------------------------------------------------------------------
GUI_CONFIG_SCHEMA = "e3mu-gui-config-v6"
GUI_CONFIG_VERSION = 6
# The v6 legacy switch map derives from SOCKET_MODEL_FLAGS. Ordinary sockets
# need only a registry entry and appear through _socket_architecture_mirror_specs.
_LEGACY_SOCKET_SWITCHES = {flag: socket_id for socket_id, flag in SOCKET_MODEL_FLAGS.items()}


def _socket_architecture_mirror_specs(
    router: Optional[SocketRouter] = None,
) -> Tuple[Tuple[str, str, str], ...]:
    """Discover GUI mirrors and tooltips from registered socket specifications.

    Register a non-core, non-reserved socket to mirror it between the L2/L3
    architecture and Sockets panels. Its declared loss fields follow the router.
    Only sockets with their own ModelConfig flag need an explicit entry in
    SOCKET_MODEL_FLAGS and the legacy map derived from it.
    """
    router = router if router is not None else SocketRouter()
    mirrors = []
    for spec in router.specs():
        socket_id = spec.socket_id
        if socket_id in router.CORE_SOCKETS or router.is_reserved(socket_id) or socket_id in SOCKET_MODEL_FLAGS:
            continue
        key = f"{socket_id}_enabled"
        PARAMETER_INFO.setdefault(key, _p(
            spec.title, spec.summary, "Shares the switch in the Sockets panel.",
            "Declared loss weights follow the socket state and label coverage.",
            "Availability depends on the backend, lattice rank, and required sockets.",
        ))
        mirrors.append((key, socket_id, spec.title))
    return tuple(mirrors)


# Socket ControlSpec keys whose value lives in a ModelConfig or TrainConfig
# field of the same name (all non-reserved controls; audited by test_stage_c2).
def _socket_control_keys(router: Optional[SocketRouter] = None) -> Dict[str, str]:
    router = router or SocketRouter()
    return {control.key: spec.socket_id for spec in router.specs()
            for control in spec.controls}


# Mixed-2D GUI keys mapped onto unified fields.
_M2D_GUI_TO_UNIFIED: Dict[str, str] = {
    "m2d_continuous_chem": "enable_continuous_chem",
    "m2d_oscillators": "optics_poles",
    "m2d_force_loss": "force_loss",
    "m2d_force_huber_delta": "force_huber_delta",
    "m2d_sheet_huber_delta": "sheet_stress_huber_delta",
    "m2d_include_unsafe_train": "mixed2d_include_unsafe_train",
    "m2d_baseline": "mixed2d_baseline",
    "m2d_prototype_holdout": "mixed2d_prototype_holdout",
    "m2d_joint_mass_rows": "mixed2d_joint_mass_rows",
    "m2d_topology_cache": "graph_cache_dir",
}
# Mixed-2D settings with no unified counterpart; kept under
# workflow.legacy so a later export restores them, with one warning each.
_M2D_RETIRED_GUI_KEYS: Dict[str, str] = {
    "m2d_freeze_backbone": "Response mode always freezes the backbone",
    "m2d_workers": "the unified loader chooses its worker count",
    "m2d_sample_cap": "use subset_fraction instead",
    "m2d_balance_binding": "binding labels follow the shared batch sampler",
    "m2d_independent_rpa_edge": "the unified pole bank has one shared edge",
    "m2d_spectral_points": "spectra use the archive's photon grid",
    "m2d_base_partition": "the Base stage uses every L1 row of the archive",
}


def _v6_weight_for_native(name: str) -> Optional[str]:
    if name == "electronic":
        return "w_static_polarizability_reduced"
    return _NATIVE_TO_UNIFIED_WEIGHTS.get(name)


def migrate_legacy_gui_config(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Convert any historical GUI or TrainConfig JSON into schema v6.

    Pure function: the input is not modified. A v6 payload is returned as an
    equal deep copy with no warnings. Older payloads keep every value: GUI
    keys with a unified counterpart are renamed, legacy switches become
    explicit socket overrides, and settings without a counterpart are kept
    under ``workflow["legacy"]`` with one warning each.
    """
    if not isinstance(payload, dict):
        raise TypeError("Configuration must be a JSON object.")
    if str(payload.get("schema", "")) == GUI_CONFIG_SCHEMA:
        migrated = copy.deepcopy(payload)
        train = _migrate_gap_weights(migrated.get("train_config") or {})
        values = _migrate_gap_weights(migrated.setdefault("values", {}))
        if "lr_ground_scale" in values:
            values.setdefault("joint_lr_ground_scale", values.pop("lr_ground_scale"))
        elastic = migrated.get("sockets", {}).get("elastic_mechanics", {}).get("controls", {})
        for fields in (values, elastic):
            if "strain_tangent_weight" in fields:
                fields.setdefault("w_elastic_consistency", fields.pop("strain_tangent_weight"))
        for key in ("shg_energy_reference", *_QUANTUM_MODEL_FIELDS):
            value = (train.get("model") or {}).get(key)
            if value is not None:
                values.setdefault(key, value)
        for key in _QUANTUM_TRAIN_FIELDS:
            if train.get(key) is not None:
                values.setdefault(key, train[key])
        basis = (train.get("model") or {}).get("orbital_basis_spec")
        if basis:
            values.setdefault("orbital_basis", basis)
        for key in ("optical_delta_mode", "optical_position_fit", "validation_task_scope", *_OPTICAL_TRAIN_FIELDS, *_ELASTIC_TRAIN_FIELDS, "lr_ground", *_GAP_LOSS_FIELDS,
                    "gap_threshold_mode", "gap_fixed_threshold"):
            if key in train:
                values.setdefault(key, train[key])
        return migrated, []
    warnings: List[str] = []
    source = copy.deepcopy(payload)
    values = _extract_gui_values_from_config(source)
    train = _extract_train_config_payload(source) if any(
        isinstance(source.get(name), dict) for name in ("train_config", "values", "vars")
    ) or any(name in source for name in TrainConfig.__dataclass_fields__) else {}
    if not values and not train:
        raise TypeError("Configuration does not contain recognized GUI or TrainConfig values.")
    old_schema = str(source.get("schema", "") or ("e3mu-train-config" if train and not values else "unknown"))
    sockets: Dict[str, Dict[str, Any]] = {}
    legacy: Dict[str, Any] = {}

    def socket_entry(socket_id: str) -> Dict[str, Any]:
        return sockets.setdefault(socket_id, {"controls": {}})

    # 1. Mixed-2D architecture keys.
    symmetry = values.pop("m2d_l1_symmetry", None)
    if symmetry is not None:
        parity, rank3 = _M2D_L1_SYMMETRIES.get(str(symmetry), (True, True))
        values.setdefault("e3mu_use_parity", parity)
        values.setdefault("e3mu_use_l3", rank3)
    for old, new in _M2D_GUI_TO_UNIFIED.items():
        if old in values:
            value = values.pop(old)
            if old in ("m2d_force_huber_delta", "m2d_sheet_huber_delta"):
                try:
                    if float(value) <= 0.0:
                        continue          # 0 meant "automatic"; the unified default applies
                except (TypeError, ValueError):
                    continue
            if old == "m2d_joint_mass_rows":
                try:
                    value = None if int(value) < 0 else int(value)
                except (TypeError, ValueError):
                    value = None
            values.setdefault(new, value)
    # 2. Mixed-2D loss weights and target switches.
    for name in _M2D_TARGETS:
        weight_key, toggle_key = _M2D_WEIGHT_KEYS[name], _M2D_TOGGLE_KEYS[name]
        unified = _v6_weight_for_native(name)
        toggle = values.pop(toggle_key, None)
        weight = values.pop(weight_key, None)
        if unified is None:
            if weight not in (None, "") or toggle is not None:
                legacy[weight_key] = weight
                warnings.append(f"{weight_key}: the unified kernel has no head for '{name}'; "
                                "the value is kept under workflow.legacy.")
            continue
        if toggle is not None and not _coerce_config_bool(toggle):
            values[unified] = "0.0"
            continue
        if weight not in (None, ""):
            values.setdefault(unified, weight)
    _migrate_gap_weights(values)
    # 3. Settings without a unified counterpart.
    for key, reason in _M2D_RETIRED_GUI_KEYS.items():
        if key in values:
            legacy[key] = values.pop(key)
            if str(legacy[key]) not in ("", "0", "False", "false", "auto"):
                warnings.append(f"{key}: no unified setting ({reason}); kept under workflow.legacy.")
    stage_epochs = {key: values.pop(key) for key in list(_M2D_EPOCH_FIELDS) if key in values}
    export = {key: values.pop(key) for key in list(_M2D_EXPORT_FIELDS) if key in values}
    if export:
        legacy["optical_export"] = export
    # 4. Legacy architecture switches become explicit socket overrides.
    for flag, socket_id in _LEGACY_SOCKET_SWITCHES.items():
        if flag in values:
            socket_entry(socket_id)["enabled"] = _coerce_config_bool(values[flag])
        elif flag in (train.get("model") or {}):
            socket_entry(socket_id)["enabled"] = _coerce_config_bool(train["model"][flag])
    if _coerce_config_bool(values.get("enable_pme", (train.get("model") or {}).get("enable_pme", False))):
        socket_entry("electrostatics_qeq")["enabled"] = True
    # 5. Socket controls carry their current value.
    control_keys = _socket_control_keys()
    for key, socket_id in control_keys.items():
        if key in values:
            socket_entry(socket_id)["controls"][key] = values[key]
        elif key in train:
            socket_entry(socket_id)["controls"][key] = train[key]
        elif key in (train.get("model") or {}):
            socket_entry(socket_id)["controls"][key] = train["model"][key]
    # 6. Unified TrainConfig: re-derive from the migrated values over the
    # hidden fields of the stored train_config.
    mode = str(source.get("training_mode") or train.get("mode") or "joint").strip().lower()
    if mode not in ("base", "response", "joint", "full_chain", "pretrain"):
        warnings.append(f"training_mode {mode!r} is unknown; Joint is used.")
        mode = "joint"
    if mode == "pretrain":
        legacy["training_mode"] = "pretrain"
        warnings.append("training_mode 'pretrain' maps to Base on the archive's L1 rows.")
        mode = "base"
    train_mode = "joint" if mode == "full_chain" else mode
    regenerated = _train_payload_from_gui_values(values, train_mode)
    train_config = _deep_merge_config(train, regenerated)
    train_config["mode"] = train_mode
    # 7. Workflow.
    workflow: Dict[str, Any] = {"mode": mode}
    if stage_epochs:
        workflow["stage_epochs"] = {key: str(value) for key, value in stage_epochs.items()}
    if isinstance(source.get("training_modes_by_dataset"), dict):
        workflow["modes_by_dataset"] = {str(key): str(value) for key, value in
                                        source["training_modes_by_dataset"].items()}
    profiles = source.get("native_physics_by_dataset")
    if isinstance(profiles, dict) and profiles:
        legacy["native_physics_by_dataset"] = copy.deepcopy(profiles)
        disabled = sorted({key for settings in profiles.values() if isinstance(settings, dict)
                           for key, value in settings.items()
                           if key.startswith("m2d_use_") and not _coerce_config_bool(value)})
        if disabled:
            warnings.append("native_physics_by_dataset: per-dataset target switches "
                            + ", ".join(disabled) + " are kept under workflow.legacy; the v6 "
                            "socket panel holds one switch set.")
    for key in ("native_training_stages", "native_training_config",
                "native_search_stage_ranges", "native_search_stage_values"):
        if source.get(key):
            legacy[key] = copy.deepcopy(source[key])
    if source.get("native_training_stages") and not stage_epochs:
        try:
            workflow["stage_epochs"] = {
                str(item.get("title", index)): int(item.get("epochs", 0))
                for index, item in enumerate(source["native_training_stages"])}
        except (AttributeError, TypeError, ValueError):
            pass
    if legacy:
        workflow["legacy"] = legacy
    # 8. Assemble. Unknown top-level keys of the source pass through.
    managed_keys = {"schema", "version", "gui", "values", "train_config", "vars", "training_mode",
                    "training_modes_by_dataset", "native_physics_by_dataset",
                    "native_training_stages", "native_training_config",
                    "native_search_stage_ranges", "native_search_stage_values", "sockets",
                    "workflow"}
    result = {key: copy.deepcopy(value) for key, value in source.items()
              if key not in managed_keys and key not in TrainConfig.__dataclass_fields__}
    result.update({
        "schema": GUI_CONFIG_SCHEMA,
        "version": GUI_CONFIG_VERSION,
        "gui": str(source.get("gui", "pyqt6")),
        "migrated_from": old_schema,
        "sockets": sockets,
        "train_config": train_config,
        "workflow": workflow,
        "values": values,
    })
    return result, warnings
