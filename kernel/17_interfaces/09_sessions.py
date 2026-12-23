

# ============================================================================
# Shared controllers for the graphical interfaces
# ============================================================================

@dataclass(frozen=True)
class SocketFieldSpec:
    """Declaration of a GUI field that belongs to a socket."""
    key: str                      # unique identifier (e.g., "vacuum_padding_angstrom")
    label: str                    # display label
    kind: str                     # "float", "int", "bool", "choice"
    default: Any                  # default value as string (for GUI)
    socket_id: str                # owning socket id, or empty for global
    role: str                     # "control" or "weight"
    choices: Optional[List[str]] = None  # for kind="choice"
    rule: Optional[Dict[str, Any]] = None  # from GUI_NUMERIC_RULES
    help: Optional[str] = None    # tooltip text


def _socket_field_default(ctrl: "ControlSpec", value: Any) -> Any:
    """Normalize one socket control default to the type its UI widget needs."""
    if isinstance(value, str) and ctrl.kind != "choice":
        text = value.strip()
        if ctrl.kind == "bool":
            return text.lower() in ("1", "true", "yes", "on")
        if ctrl.kind == "int":
            try:
                return int(float(text))
            except ValueError:
                return int(ctrl.default)
        if ctrl.kind == "float":
            try:
                return float(text)
            except ValueError:
                return float(ctrl.default)
    if ctrl.kind == "bool" and not isinstance(value, bool):
        return bool(value)
    if ctrl.kind == "int" and not isinstance(value, int):
        return int(value)
    if ctrl.kind == "float" and not isinstance(value, float):
        return float(value)
    return value


class GuiFieldRegistry:
    """Builds the unified field registry from socket specifications."""

    _SOCKET_TIERS = (
        ("Ground & Mechanics", ("ground", "mechanics")),
        ("Electrostatics & Optics", ("electrostatics", "optics")),
        ("Spin, Coupling & Electronic", ("spin", "coupling", "electronic")),
    )

    SUPPLEMENT_WEIGHT_FIELDS = (
        "w_ipa",
        "w_ionic_dielectric",
        "w_relaxed_dielectric",
        "w_stiffness_sheet",
        "w_exciton_binding",
        "w_binding_energy_areal",
    )

    _SUPPLEMENT_WEIGHT_ALIASES = {
        "w_ionic_polarizability": "w_ionic_dielectric",
        "w_relaxed_polarizability": "w_relaxed_dielectric",
    }

    def __init__(self, router: Optional[SocketRouter] = None):
        self.router = router or SocketRouter()
        self.fields: Dict[str, SocketFieldSpec] = {}
        self.socket_to_fields: Dict[str, List[str]] = {}
        self._build_registry()

    def _build_registry(self):
        """Build field registry from socket specs and GUI defaults."""
        socket_specs = self.router.specs()

        for spec in socket_specs:
            socket_fields = []

            # Add socket controls
            for ctrl in spec.controls:
                default = _socket_field_default(ctrl, GUI_DEFAULTS.get(ctrl.key, ctrl.default))
                rule = GUI_NUMERIC_RULES.get(ctrl.key)
                field = SocketFieldSpec(
                    key=ctrl.key,
                    label=ctrl.label,
                    kind=ctrl.kind,
                    default=default,
                    socket_id=spec.socket_id,
                    role="control",
                    choices=ctrl.choices,
                    rule=rule,
                    help=ctrl.help,
                )
                self.fields[ctrl.key] = field
                socket_fields.append(ctrl.key)

            # Add socket weight field (from SocketUISpec.default_weight)
            weight_key = f"w_{spec.socket_id}"
            # Weight defaults come from spec.default_weight, NOT GUI_DEFAULTS
            default = float(spec.default_weight)
            field = SocketFieldSpec(
                key=weight_key,
                label=f"{spec.title} weight",
                kind="float",
                default=default,
                socket_id=spec.socket_id,
                role="weight",
                rule=GUI_NUMERIC_RULES.get(weight_key),
                help=f"Weight for {spec.title} loss terms",
            )
            self.fields[weight_key] = field
            socket_fields.append(weight_key)

            self.socket_to_fields[spec.socket_id] = socket_fields

        # Add supplement weight fields
        for weight_key in self.SUPPLEMENT_WEIGHT_FIELDS:
            if weight_key not in self.fields:
                try:
                    default = float(GUI_DEFAULTS.get(weight_key, "0.0"))
                except (TypeError, ValueError):
                    default = 0.0
                field = SocketFieldSpec(
                    key=weight_key,
                    label=weight_key.replace("_", " ").title(),
                    kind="float",
                    default=default,
                    socket_id="",
                    role="weight",
                    rule=GUI_NUMERIC_RULES.get(weight_key),
                    help=f"Supplemental weight field",
                )
                self.fields[weight_key] = field

        # Validate uniqueness
        assert len(self.fields) == len(set(f.key for f in self.fields.values()))

    def socket_ids(self) -> List[str]:
        """List all socket IDs in order."""
        return [spec.socket_id for spec in self.router.specs()]

    def fields_for(self, socket_id: str) -> List[str]:
        """Get field keys belonging to a socket."""
        return self.socket_to_fields.get(socket_id, [])

    def tiers(self) -> List[Tuple[str, Tuple[str, ...]]]:
        """Place every registered socket in a tier using its declared group."""
        tier_by_group = {group: title for title, groups in self._SOCKET_TIERS for group in groups}
        tiers = {title: [] for title, _ in self._SOCKET_TIERS}
        for spec in self.router.specs():
            tiers.setdefault(tier_by_group.get(spec.group, "Other Sockets"), []).append(spec.socket_id)
        return [(title, tuple(ids)) for title, ids in tiers.items() if ids]

    def field_keys(self) -> List[str]:
        """All field keys."""
        return list(self.fields.keys())

    def validate(self, values: Dict[str, Any]) -> List[str]:
        """Validate values against rules, return error messages."""
        errors = []
        for key, value in values.items():
            if key in self.fields:
                field = self.fields[key]
                if field.rule:
                    try:
                        _parse_gui_numeric_value(key, str(value), field.rule)
                    except ValueError as e:
                        errors.append(f"{field.label}: {e}")
        return errors

    def defaults(self) -> Dict[str, str]:
        """Default values for all fields."""
        return {key: field.default for key, field in self.fields.items()}


class GuiSessionController:
    """Session state and business logic shared by PyQt6 and Tkinter."""

    def __init__(self, registry: Optional[GuiFieldRegistry] = None):
        self.registry = registry or GuiFieldRegistry()
        self.values: Dict[str, Any] = dict(self.registry.defaults())
        self.overrides: Dict[str, Any] = {}
        self.socket_weights: Dict[str, float] = {}
        self.manifest: Optional[DatasetManifest] = None
        self.states: Optional[List[SocketState]] = None
        self.mode: str = "joint"
        self.passthrough: Dict[str, Any] = {}

    def set_dataset_manifest(self, manifest: Optional[DatasetManifest]) -> None:
        """Update the manifest and recompute every socket state."""
        self.manifest = manifest
        self.recompute()
        # A zero-vacuum import forbids Ewald until the user opts into padding.
        if manifest is not None and getattr(manifest, "zero_vacuum_sheet_count", 0) > 0:
            if not bool(self.values.get("auto_pad_2d_vacuum", False)):
                self.values["enable_pme"] = False

    def recompute(self) -> List[SocketState]:
        """Resolve socket states from the manifest, overrides and weights."""
        self.states = self.registry.router.resolve(self.manifest, self.overrides, self.socket_weights)
        return self.states

    def resolve(self) -> List[SocketState]:
        """Current socket states, resolving on first use."""
        if self.states is None:
            self.recompute()
        return self.states

    def set_socket_enabled(self, socket_id: str, enabled: bool) -> None:
        """Record a user override for one socket and propagate along requires.

        ``overrides`` is keyed by ``socket_id`` because that is what
        ``SocketRouter.resolve`` reads. Turning a socket on also turns on every
        active prerequisite it needs; turning a prerequisite off cascades to the
        sockets that depend on it, so the states can never hold a dangling
        dependency.
        """
        socket_id = str(socket_id)
        known = set(self.registry.socket_ids())
        if socket_id not in known:
            raise KeyError(f"Unknown socket id: {socket_id}")
        router = self.registry.router
        if router.is_reserved(socket_id):
            # Reserved sockets are locked off by construction.
            self.overrides[socket_id] = False
            self.values[f"{socket_id}_enabled"] = False
            self.recompute()
            return
        enabled = bool(enabled)
        self.overrides[socket_id] = enabled
        self.values[f"{socket_id}_enabled"] = enabled
        if enabled:
            for required in router.spec(socket_id).requires:
                if required in known and not router.is_reserved(required):
                    self.overrides[required] = True
                    self.values[f"{required}_enabled"] = True
        else:
            for other in known:
                if socket_id in router.spec(other).requires:
                    self.overrides[other] = False
                    self.values[f"{other}_enabled"] = False
        self.recompute()

    def apply_panel_state(self, state: Dict[str, Any]) -> None:
        """Adopt a whole panel snapshot ``{"sockets": {id: {enabled, weight}}}``.

        Only sockets whose flag differs from the resolved state are toggled,
        through ``set_socket_enabled`` so prerequisites follow. Disables run
        before enables, so the outcome never depends on dict order and an
        explicit "on" keeps its prerequisites on.
        """
        known = set(self.registry.socket_ids())
        turn_off: List[str] = []
        turn_on: List[str] = []
        for socket_id, sock in (state or {}).get("sockets", {}).items():
            if socket_id not in known or not isinstance(sock, dict):
                continue
            if "weight" in sock:
                try:
                    weight = float(sock["weight"])
                except (TypeError, ValueError):
                    weight = None
                if weight is not None and math.isfinite(weight) and weight >= 0.0:
                    if weight != self.socket_weight(socket_id):
                        self.socket_weights[socket_id] = weight
            if "enabled" in sock and bool(sock["enabled"]) != self.socket_enabled(socket_id):
                (turn_on if bool(sock["enabled"]) else turn_off).append(socket_id)
        for socket_id in turn_off:
            self.set_socket_enabled(socket_id, False)
        for socket_id in turn_on:
            self.set_socket_enabled(socket_id, True)
        controls = (state or {}).get("controls", {})
        for key, value in controls.items():
            if key == "strain_tangent_weight":
                key = "w_elastic_consistency"
            if key in self.registry.fields and self.registry.fields[key].role == "control":
                self.values[key] = value
        if self.registry.router.pme_notice(self.manifest, self.values.get("auto_pad_2d_vacuum", False)):
            self.values["enable_pme"] = False
        for socket_id in turn_off:
            dependent = _GUI_SOCKET_DEPENDENT_SWITCHES.get(socket_id)
            if dependent is not None:
                self.values[dependent] = False
        self.recompute()

    def socket_enabled(self, socket_id: str) -> bool:
        """Enabled flag for one socket from the current resolved states."""
        for state in self.resolve():
            if state.socket_id == socket_id:
                return bool(state.enabled)
        return False

    def socket_weight(self, socket_id: str) -> float:
        """Requested weight for one socket, defaulting to its declared value."""
        if socket_id in self.socket_weights:
            return float(self.socket_weights[socket_id])
        state = next((s for s in self.resolve() if s.socket_id == socket_id), None)
        return float(state.weight) if state is not None else 1.

    def set_socket_weight(self, socket_id: str, weight: Any) -> None:
        """Record a weight override for one socket."""
        try:
            value = float(weight)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value) or value < 0.0:
            return
        self.socket_weights[str(socket_id)] = value
        # Resolved states carry the weight, so a cached copy would be stale.
        self.recompute()

    def active_socket_ids(self) -> Tuple[str, ...]:
        """Socket ids that the router reports as enabled right now."""
        return self.registry.router.enabled_ids(self.resolve())

    def set_value(self, key: str, value: Any) -> None:
        """Set a field value with side effects."""
        if key == "strain_tangent_weight":
            key = "w_elastic_consistency"
        old_value = self.values.get(key)
        self.values[key] = value

        # Ewald safety check. Roll back before rejecting the update so a failed
        # edit cannot leave the controller with an unsafe value.
        if key == "enable_pme" and value is True:
            if self.manifest and self.manifest.zero_vacuum_sheet_count > 0:
                auto_pad = self.values.get("auto_pad_2d_vacuum", False)
                if not auto_pad:
                    self.values[key] = old_value
                    raise ValueError(
                        "Cannot enable Ewald with zero‑vacuum sheets unless "
                        "auto‑pad‑2D‑vacuum is also enabled."
                    )

        # QEq dependency. Keep overrides and resolved states synchronized.
        if key == "enable_pme" and value is True:
            self.set_socket_enabled("electrostatics_qeq", True)
        if key == "enable_dmi" and value is True:
            self.set_socket_enabled("spin_hamiltonian", True)

    def notices(self) -> List[str]:
        """Get user notices (warnings, info)."""
        notices = []
        if self.manifest and self.manifest.zero_vacuum_sheet_count > 0:
            auto_pad = self.values.get("auto_pad_2d_vacuum", False)
            if not auto_pad:
                notices.append(
                    f"Detected {self.manifest.zero_vacuum_sheet_count} zero‑vacuum "
                    f"2D sheet(s). Ewald is disabled by default; enable "
                    f"'Auto‑pad 2D vacuum' to use Ewald."
                )
        return notices

    def page_loss_weights(self) -> Dict[str, float]:
        """Loss weights exactly as the page holds them, before socket gating.

        Only real ``w_*`` TrainConfig fields qualify. ``socket_weights`` is
        keyed by socket id, never by loss field name, so it must not appear
        here; the router applies it after the gate.
        """
        train_fields = set(TrainConfig.__dataclass_fields__)
        weights: Dict[str, float] = {}
        # Seed every TrainConfig w_* field with the page default so core PES
        # weights (w_energy, w_forces, ...) are gated like socket weights.
        merged = {key: value for key, value in GUI_DEFAULTS.items()
                  if key.startswith("w_") and key in train_fields}
        merged.update(self.values)
        for key, value in merged.items():
            if not key.startswith("w_") or key not in train_fields or value in (None, ""):
                continue
            try:
                weights[key] = float(value)
            except (TypeError, ValueError):
                continue
        # There is no second page multiplier for the two quantum sockets.
        # In particular w_band_hamiltonian is also the widget name.
        weights.update(w_band_hamiltonian=1., w_epc=1.)
        return weights

    def effective_loss_weights(self) -> Dict[str, float]:
        """Loss weights after socket gating: page weight x socket weight, or 0.

        A weight is zeroed when its socket is disabled or unavailable, and when
        a ready manifest carries none of the field's supervising labels.
        """
        states = self.resolve()
        router = self.registry.router
        return router.loss_weights(self.manifest, states, self.page_loss_weights())

    def gate_train_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply socket gating to the w_* entries of front-end train kwargs.

        Both GUIs read their weights from widgets, not from ``self.values``;
        this routes those page weights through the same router gate that
        ``build_train_config`` uses, so a disabled socket trains at weight 0.
        """
        options = _gui_quantum_train_options(self.values)
        kwargs = {**options, **kwargs}
        page = {key: value for key, value in kwargs.items()
                if key.startswith("w_") and value is not None}
        for key in ("w_band_hamiltonian", "w_epc"):
            page.setdefault(key, 1.)
        gated = self.registry.router.loss_weights(self.manifest, self.resolve(), page)
        return {**kwargs, **gated}

    def export_v6(self) -> Dict[str, Any]:
        """Export as e3mu-gui-config-v6."""
        config = {
            "schema": GUI_CONFIG_SCHEMA,
            "version": GUI_CONFIG_VERSION,
            "gui": {
                "dataset": self.values.get("dataset", ""),
                "active_sockets": self.values.get("active_sockets", ""),
            },
            "sockets": {},
            "train_config": {},
            "workflow": {
                "mode": self.mode,
            },
            "values": dict(self.values),
        }

        # Socket states come from the resolver so an export always matches
        # what a run would actually use.
        serialized = {c.key: c.config_key for spec in self.registry.router.specs() for c in spec.controls}
        for socket_id in self.registry.socket_ids():
            controls = {}
            for field_key in self.registry.fields_for(socket_id):
                if self.registry.fields[field_key].role == "control":
                    controls[serialized.get(field_key, field_key)] = self.values.get(field_key)
            config["sockets"][socket_id] = {
                "enabled": self.socket_enabled(socket_id),
                "weight": self.socket_weight(socket_id),
                "auto_enabled": socket_id not in self.overrides,
                "auto_weight": socket_id not in self.socket_weights,
                "controls": controls,
            }
        config["gui"]["active_sockets"] = ",".join(self.active_socket_ids())
        config["values"]["active_sockets"] = self.active_socket_ids()
        for name, socket in (("w_band_hamiltonian", "band_hamiltonian"), ("w_epc", "epc_socket")):
            config["values"][name] = self.socket_weight(socket)
        return config

    def import_payload(self, payload: Dict[str, Any]) -> List[str]:
        """Import a v6 payload (or legacy, via migrate)."""
        migrated, warnings = migrate_legacy_gui_config(payload)

        # Import values
        if "values" in migrated:
            self.values.update(migrated["values"])
            for key, sid in (("w_epc", "epc_socket"), ("w_band_hamiltonian", "band_hamiltonian")):
                value = migrated["values"].get(key)
                if value is not None:
                    self.set_socket_weight(sid, value)

        # Import socket states through the same setters the panels use, so the
        # overrides dict stays keyed by socket id.
        if "sockets" in migrated:
            for socket_id, sock_data in migrated["sockets"].items():
                if socket_id not in set(self.registry.socket_ids()):
                    warnings.append(f"sockets.{socket_id}: unknown socket id; ignored.")
                    continue
                if isinstance(sock_data, dict):
                    if "weight" in sock_data:
                        self.set_socket_weight(socket_id, sock_data["weight"])
                    if "controls" in sock_data:
                        for key, value in sock_data["controls"].items():
                            self.values["w_elastic_consistency" if key == "strain_tangent_weight" else key] = value
                    if "enabled" in sock_data and not sock_data.get("auto_enabled"):
                        self.set_socket_enabled(socket_id, _coerce_config_bool(sock_data["enabled"]))

        self.values["independent_ipa"] = _ipa_reference_choice(self.values.get("independent_ipa"))
        for sid in self.registry.socket_ids():
            info = migrated.get("sockets", {}).get(sid)
            if not isinstance(info, dict):
                continue
            if sid in ("band_hamiltonian", "epc_socket"):
                auto, weight_auto, legacy = _quantum_auto_flags(sid, info)
            else:
                auto, weight_auto, legacy = info.get("auto_enabled"), info.get("auto_weight"), False
            if auto:
                self.overrides.pop(sid, None)
            if weight_auto:
                self.socket_weights.pop(sid, None)
            if legacy:
                self.values["k_path" if sid == "band_hamiltonian" else "q_grid"] = 1
        self.recompute()

        # Import workflow mode
        if "workflow" in migrated and "mode" in migrated["workflow"]:
            self.mode = migrated["workflow"]["mode"]

        self.passthrough = {
            k: v for k, v in migrated.items()
            if k not in {"schema", "version", "gui", "sockets", "train_config", "workflow", "values"}
        }

        return warnings

    def reset_factory(self) -> None:
        """Reset to factory defaults."""
        self.values = dict(self.registry.defaults())
        self.overrides.clear()
        self.socket_weights.clear()
        self.manifest = None
        self.states = None
        self.mode = "joint"
        self.passthrough.clear()

    def build_train_config(self, mode: str, **overrides) -> "TrainConfig":
        """Use the same resolved labels, types and weights as either desktop renderer."""
        values = {**GUI_DEFAULTS, **{k:v for k,v in self.values.items() if v is not None}}
        manifest = self.manifest
        capability = {"elements": getattr(manifest, "elements", ()),
                      "wavefunction_dim": getattr(manifest, "wavefunction_dim", 0)}
        base = self.values.get("_model_config")
        saved = {"model": asdict(base)} if isinstance(base, ModelConfig) else {}
        options = _desktop_train_kwargs(self, values, capability, saved, mode)
        for key in ("lr","epochs","base_ckpt","out_ckpt"):
            if key in values:
                options[key] = _coerce_train_field(key, values[key], getattr(TrainConfig(mode), key))
        for key, value in self.values.items():
            if (key in TrainConfig.__dataclass_fields__ and key not in options
                    and key not in ("mode", "training_stage", *_CHAIN_OVERRIDES) and value not in (None,"")):
                options[key] = _coerce_train_field(key, value, getattr(TrainConfig(mode), key))
        adjust = {k:overrides.pop(k) for k in tuple(overrides) if k in ModelConfig.__dataclass_fields__}
        if adjust:
            options["model"] = replace(options["model"], **adjust)
        options.update(overrides)
        config = TrainConfig(mode=mode, **options)
        errors = self.registry.router.preflight(manifest, config, self.resolve())
        if errors:
            raise ValueError(" · ".join(errors))
        return config


# ============================================================================
# Legacy dataclass follows
# ============================================================================

@dataclass(frozen=True)
class _NativeSearchParameter:
    level: int
    domain: tuple
    field: str
    targets: tuple = ()
    stages: tuple = ()
    loss_family: str = ""
    archive_condition: str = ""
    loss_target: str = ""

    def matches(self, level, config, labels):
        return (self.level <= level
                and (not self.stages or config.mode in self.stages)
                and (not self.targets or any(name in labels for name in self.targets))
                and (not self.loss_family or getattr(config, self.loss_family) == "huber")
                and (not self.archive_condition or bool(getattr(config, self.archive_condition)))
                and (self.field not in _M2D_ARCH_FIELDS.values() or not config.init_checkpoint)
                and (self.field != "r_max" or not config.topology_cache))

    def current(self, config, weights):
        if self.loss_target:
            return weights[self.loss_target]
        value = getattr(config, self.field)
        return 0. if value is None and self.loss_family else value


# Register a parameter with its numeric domain, first search level, and any
# validation/physics prerequisites. Loss weights inherit their observable IDs.
_M2D_SEARCH_PARAMETERS = {
    _M2D_WEIGHT_KEYS[name]: _NativeSearchParameter(
        1, ("log_uniform", spec.weight / 10, spec.weight * 10), "", (name,), loss_target=name)
    for name, spec in _M2D_TARGETS.items()
}
_M2D_SEARCH_PARAMETERS.update({
    "lr": _NativeSearchParameter(2, ("log_uniform", 1e-4, 5e-3), "lr"),
    "batch_size": _NativeSearchParameter(2, ("choice", [2, 4, 8, 16]), "batch_size"),
    "r_max": _NativeSearchParameter(2, ("choice", [4., 5., 6.]), "r_max"),
    "num_channels": _NativeSearchParameter(2, ("choice", [24, 32, 48, 64]), "channels"),
    "num_interactions": _NativeSearchParameter(2, ("choice", [1, 2, 3]), "interactions"),
    "num_radial_basis": _NativeSearchParameter(2, ("choice", [4, 8, 12, 16]), "radial_basis"),
    "lr_scheduler": _NativeSearchParameter(2, ("choice", ["flat", "cosine", "warmup-cosine"]), "lr_scheduler"),
    "force_loss": _NativeSearchParameter(2, ("choice", ["mse", "huber"]), "force_loss", ("forces",)),
    "stress_loss": _NativeSearchParameter(2, ("choice", ["mse", "huber"]), "stress_loss", ("stress_sheet", "stress_3d")),
    "force_huber_delta": _NativeSearchParameter(2, ("zero_log_uniform", .025, 2.), "force_huber_delta",
                                                ("forces",), loss_family="force_loss"),
    "stress_huber_delta": _NativeSearchParameter(2, ("zero_log_uniform", .005, .2), "stress_huber_delta",
                                                 ("stress_3d",), loss_family="stress_loss"),
    "m2d_sheet_huber_delta": _NativeSearchParameter(2, ("zero_log_uniform", .1, 10.), "sheet_huber_delta",
                                                    ("stress_sheet",), loss_family="stress_loss"),
    "m2d_joint_mass_rows": _NativeSearchParameter(3, ("choice", [0, 256, 1024, 8192]), "joint_mass_rows",
                                                  ("energy", "forces"), stages=("joint",),
                                                  archive_condition="joint_mass_rows"),
    "m2d_oscillators": _NativeSearchParameter(4, ("choice", [12, 24, 36]), "oscillators",
                                              tuple(sorted(_M2D_OSCILLATOR_OBSERVABLES))),
})
