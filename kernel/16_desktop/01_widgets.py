

def _rounded_polygon_points(
    x1: float, y1: float, x2: float, y2: float, radius: float
) -> List[float]:
    radius = max(0.0, min(float(radius), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    return [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1,
    ]


class _MacaronButton(tk.Canvas):
    """Small canvas-backed button with true rounded corners."""

    def __init__(
        self,
        master: Any,
        *,
        text: str,
        command: Optional[Callable[[], None]] = None,
        width: int = 92,
        height: int = 36,
        radius: int = 13,
        background: str = "#f8f6fc",
        fill: str = "#eee9f8",
        hover_fill: str = "#e2daf3",
        selected_fill: str = "#9b87d8",
        foreground: str = "#3e3a52",
        selected_foreground: str = "#ffffff",
        font: Any = None,
    ) -> None:
        super().__init__(
            master,
            width=width,
            height=height,
            background=background,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
            takefocus=1,
        )
        self._text = str(text)
        self._command = command
        self._radius = int(radius)
        self._fill = fill
        self._hover_fill = hover_fill
        self._selected_fill = selected_fill
        self._foreground = foreground
        self._selected_foreground = selected_foreground
        self._font = font or ("TkDefaultFont", 10, "bold")
        self._selected = False
        self._hovered = False
        self._enabled = True
        self.bind("<Configure>", lambda _event: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._invoke)
        self.bind("<Return>", self._invoke)
        self.bind("<space>", self._invoke)
        self._redraw()

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self._redraw()

    def set_enabled(self, enabled: bool, reason: str = "") -> None:
        self._enabled = bool(enabled)
        self._disabled_reason = "" if self._enabled else str(reason)
        self.configure(cursor="hand2" if self._enabled else "arrow")
        self._redraw()

    def _current_fill(self) -> str:
        if self._selected:
            return self._selected_fill
        return self._hover_fill if self._hovered else self._fill

    def _redraw(self) -> None:
        self.delete("all")
        width = max(2, int(self.winfo_width() or self.cget("width")))
        height = max(2, int(self.winfo_height() or self.cget("height")))
        points = _rounded_polygon_points(1, 1, width - 1, height - 1, self._radius)
        self.create_polygon(
            points,
            smooth=True,
            splinesteps=24,
            fill=self._current_fill(),
            outline="",
        )
        self.create_text(
            width / 2.0,
            height / 2.0,
            text=self._text,
            fill=(
                "#aaa4b4"
                if not self._enabled
                else self._selected_foreground if self._selected else self._foreground
            ),
            font=self._font,
        )

    def _on_enter(self, _event: Any) -> None:
        if not self._enabled:
            return
        self._hovered = True
        self._redraw()

    def _on_leave(self, _event: Any) -> None:
        self._hovered = False
        self._redraw()

    def _invoke(self, _event: Any = None) -> None:
        if self._enabled and self._command is not None:
            self._command()


class _MacaronToggle(_MacaronButton):
    """Rounded toggle chip synchronized with a Tk BooleanVar."""

    def __init__(self, master: Any, *, variable: tk.BooleanVar, **kwargs: Any) -> None:
        self._variable = variable
        super().__init__(master, command=self._toggle, **kwargs)
        self._trace_id = self._variable.trace_add("write", self._sync)
        self._sync()

    def _toggle(self) -> None:
        self._variable.set(not bool(self._variable.get()))

    def _sync(self, *_args: Any) -> None:
        self.set_selected(bool(self._variable.get()))


class _RoundedCard(tk.Canvas):
    """Rounded canvas surface containing a normal Tk frame for child widgets."""

    def __init__(
        self,
        master: Any,
        *,
        fill: str,
        background: str,
        radius: int = 20,
        padding: int = 14,
        shadow: str = "#e8e3ef",
        auto_height: bool = True,
        height: int = 90,
    ) -> None:
        super().__init__(
            master,
            background=background,
            highlightthickness=0,
            borderwidth=0,
            height=height,
        )
        self._fill = fill
        self._shadow = shadow
        self._radius = int(radius)
        self._padding = int(padding)
        self._auto_height = bool(auto_height)
        self.body = tk.Frame(self, background=fill, borderwidth=0, highlightthickness=0)
        self._window = self.create_window(
            self._padding,
            self._padding,
            anchor="nw",
            window=self.body,
        )
        self.bind("<Configure>", self._on_configure)
        self.body.bind("<Configure>", self._on_body_configure)

    def _on_body_configure(self, _event: Any) -> None:
        if not self._auto_height:
            return
        target = max(40, int(self.body.winfo_reqheight()) + 2 * self._padding)
        if abs(int(float(self.cget("height"))) - target) > 1:
            self.configure(height=target)

    def _on_configure(self, event: Any) -> None:
        width = max(4, int(event.width))
        height = max(4, int(event.height))
        self.delete("surface")
        shadow_points = _rounded_polygon_points(3, 4, width - 1, height - 1, self._radius)
        self.create_polygon(
            shadow_points,
            smooth=True,
            splinesteps=24,
            fill=self._shadow,
            outline="",
            tags="surface",
        )
        card_points = _rounded_polygon_points(1, 1, width - 3, height - 3, self._radius)
        self.create_polygon(
            card_points,
            smooth=True,
            splinesteps=24,
            fill=self._fill,
            outline="",
            tags="surface",
        )
        self.tag_lower("surface")
        self.itemconfigure(
            self._window,
            width=max(1, width - 2 * self._padding - 3),
        )
        if not self._auto_height:
            self.itemconfigure(
                self._window,
                height=max(1, height - 2 * self._padding - 3),
            )


# The panels use the original socket keys, whatever the active spectrum.
# A single section table keeps the two views and the launch path in sync.
_OPTICAL_GUI_SECTIONS = (
    ("Model and validation", "The active socket chooses the observables. The training mode chooses the source of supervision.",
     ("enable_band_optical_baseline","optical_delta_mode","optics_poles","validation_task_scope",
      "optical_pole_model","optical_mixing_rule","w_optical_ipa_pretrain",
      "ipa_pretrain_rpa_ev","ipa_pretrain_shg_ev")),
    ("Electronic structure", "Use live bands for electronic gradients, or reuse a compatible frozen frame.",
     ("independent_ipa","optical_band_inline","optical_frozen_frame","optical_axis_policy",
      "optical_population","optical_mesh_policy","optical_k_grid","optical_band_window_ev",
      "optical_eta_ipa_ev","optical_position_fit")),
    ("Optical response", "Kubo–Greenwood and Aversa–Sipe use the same electronic frame. Check how the reference treats screening.",
     ("optical_shg_quadrature","shg_virtual_moments","shg_normalize_multipoles","shg_bond_response","linear_normalize_multipoles",
      "optical_sum_budget","ipa_modal_screening","optical_local_dipoles","optical_local_fields","optical_microscopic_fields",
      "optical_field_model","optical_pair_model","optical_pair_span_ev")),
    ("Spectral loss", "Energy windows weight the observed intervals during training. The physical spectra and validation MAE keep their original units.",
     ("optical_log_mix","optical_peak_quadrature","enable_optical_phys_window",
      "w_win_rpa_edge","w_win_rpa_sub","w_win_metal_drude","w_win_bse_exc","w_win_bse_band",
      "w_win_bse_qp","w_win_shg_2p","w_win_shg_1p","w_win_shg_dc")),
    ("Band feedback", "Use supervised eigenvalues with live bands. The optional schedule starts after the warm-up.",
     ("optical_ipa_grad","enable_band_optical_grad","band_optical_warmup_epochs","band_optical_ramp_epochs",
      "band_optical_grad_scale","band_optical_grad_clip","detach_l1_from_band_optics")),
)


def _optical_control_groups(spec):
    by_key = {control.key: control for control in spec.controls}
    used = set()
    for title, summary, keys in _OPTICAL_GUI_SECTIONS:
        selected = tuple(by_key[k] for k in keys if k in by_key)
        if selected:
            yield title, summary, selected
            used.update(keys)
    extra = tuple(c for c in spec.controls if c.key not in used)
    if extra:
        yield "Other settings", "", extra


def _gui_socket_control_enabled(key, values, active):
    if key == "validation_task_scope":
        return True  # applies to all validation tasks, including Base
    if not active or not _gui_huber_status(key, values)[0]:
        return False
    if key.startswith("w_win_"):
        return _coerce_config_bool(values.get("enable_optical_phys_window", False))
    if key.startswith("band_optical_") or key == "detach_l1_from_band_optics":
        return _coerce_config_bool(values.get("enable_band_optical_grad", False))
    return True


def _optical_ui_hint(control):
    if control.help:
        return control.help
    info = PARAMETER_INFO.get(control.key)
    return info.purpose if info else control.label


_DESKTOP_RUN_FIELDS = ("mode", "epochs", "base_ckpt", "out_ckpt", "lr")
_CHAIN_OVERRIDES = ("warmup_freeze_epochs", "lr_response", "w_dipole_final", "w_polarizability_final")


def _desktop_model(values, capability, saved=None):
    """Both renderers use the same flags, aliases and environment checks."""
    base = ModelConfig()
    raw = {name: _coerce_like_default(values[name], getattr(base, name))
           for name in ModelConfig.__dataclass_fields__ if name in values and values[name] is not None
           and name not in _QUANTUM_MODEL_FIELDS}
    raw.update(_quantum_model_options(values))
    if saved:
        raw = {**{k:v for k,v in saved.items() if k in ModelConfig.__dataclass_fields__}, **raw}
    model = replace(base, **raw)
    model.spin_cutoff = _compatible_spin_cutoff(model.r_max, model.spin_cutoff)
    model.enable_dmi = model.enable_spin and model.enable_dmi
    model.enable_qeq = model.enable_qeq or model.enable_pme
    model.e3mu_use_parity |= model.e3mu_use_l3 or model.enable_film or model.enable_dmi
    if not model.e3mu_use_parity:
        model.rbf_type = "gaussian"
    if model.enable_waloss and not model.waloss_dim:
        model.waloss_dim = int(capability.get("wavefunction_dim", 0) or 0)
    if model.enable_pme and not HAS_TORCHPME:
        raise RuntimeError("PME requires torch-pme.")
    largest = max(map(int, capability.get("elements", ())), default=1)
    if model.enable_continuous_chem and model.chem_max_z < largest:
        raise ValueError(f"chem_max_z must cover dataset max Z={largest}.")
    model.optics_poles = _gui_optics_poles(model.optics_poles)
    model.shg_energy_reference = _shg_reference(model.shg_energy_reference)
    return model


def _desktop_train_kwargs(controller, values, capability, saved, mode):
    """Keep requested weights editable. Resolve them exactly once for a run."""
    defaults = TrainConfig(mode=mode)
    options = {}
    for key in _GUI_TRAIN_DIRECT_FIELDS:
        if (key in _DESKTOP_RUN_FIELDS or key in _QUANTUM_TRAIN_FIELDS or key not in values
                or key in ("active_sockets","auto_quantum_sockets","training_stage")):
            continue
        options[key] = (_parse_cpu_threads(values[key]) if key == "cpu_threads" else
                        _coerce_train_field(key, values[key], getattr(defaults, key)))
    for key in ("dataset","static_data","response_data","optical_position_fit"):
        options[key] = str(options.get(key) or "").strip()
    if options["dataset"] and not _is_hdf5_path(options["dataset"]):
        raise ValueError("Select a canonical HDF5 dataset or use the separate structure inputs.")
    options.update(_elastic_gui_options(values))
    options.update(_gui_quantum_train_options(values))
    for key in (*_OPTICAL_TRAIN_FIELDS, "lr_ground"):
        options[key] = _parse_gui_numeric_value(key, values.get(key, GUI_DEFAULTS[key]))
    options["gap_threshold_mode"] = _gap_threshold_mode(options["gap_threshold_mode"])
    options["gap_fixed_threshold"] = _gap_threshold(options["gap_fixed_threshold"])
    enabled = options["active_sockets"] = controller.active_socket_ids()
    flags = {flag: sid in enabled for sid, flag in SOCKET_MODEL_FLAGS.items()}
    flags.update({flag:False for sid, flag in _GUI_SOCKET_DEPENDENT_SWITCHES.items() if sid not in enabled})
    options["model"] = _desktop_model({**values, **flags}, capability, saved.get("model"))
    if saved:
        imported = train_config_from_dict(saved)
        for key in TrainConfig.__dataclass_fields__:
            # Their only multiplier belongs to the module. A saved effective weight
            # must never become another factor when this stage is reloaded.
            if key not in (*_DESKTOP_RUN_FIELDS, *_CHAIN_OVERRIDES, "training_stage", "auto_quantum_sockets",
                           "w_band_hamiltonian", "w_epc"):
                options.setdefault(key, getattr(imported, key))
    # Inactive automatic sockets must not be treated as manual overrides on a new dataset.
    options["auto_quantum_sockets"] = tuple(sorted(
        k for k in ("band_hamiltonian", "epc_socket") if k not in controller.overrides))
    options = controller.gate_train_kwargs(options)
    if mode == "base":
        # Gate the resolved run, keeping response preferences for the next
        # stage. Frequency windows are shape parameters, not task weights.
        options.update(dict.fromkeys(_GUI_RESPONSE_OBJECTIVES, 0.))
    return options


def _desktop_export(owner, managed, values, mode):
    """Keep v6 preferences distinct from the executable, already gated stage."""
    controller = owner._gui_controller
    saved = owner._imported_train_payload
    manifest = controller.manifest
    if (mode in ("base", "response", "joint") and manifest is not None and manifest.ready
            and not (getattr(owner, "_dataset_pending", False) or getattr(owner, "_dataset_scan_pending", False))):
        stage = asdict(_desktop_stage(owner, values, mode))
        managed["workflow"]["train_config_basis"] = "resolved"
    else:
        stage = _train_payload_from_gui_values(values, mode)
        managed["workflow"]["train_config_basis"] = "preferences"
    managed["train_config"] = _deep_merge_config(saved, stage)
    form=getattr(owner,"_optical_dialog",None)
    if form is not None and hasattr(form,"remember"):form.remember()
    managed["optical_prediction"] = dict(getattr(owner, "_optical_output_settings", {}))
    prep=getattr(owner,"_optical_prep_settings",{})
    if prep:managed["optical_preparation"]=dict(prep)
    return _deep_merge_config(owner._config_passthrough, managed)

def _module_views(registry):
    specs = tuple(registry.router.specs())
    optical = ("linear_optics_rpa", "exciton_bse", "nonlinear_shg")
    return [("All modules", tuple(s.socket_id for s in specs)),
            ("Optics · RPA, BSE and SHG", optical),
            *((s.title, (s.socket_id,)) for s in specs if s.socket_id not in optical)]


def _review_text(owner, mode):
    if getattr(owner, "_dataset_pending", False) or getattr(owner, "_dataset_scan_pending", False):
        return "Scanning the selected dataset. Review again when the scan finishes."
    try:
        return _desktop_review(owner, mode)
    except (ValueError, RuntimeError, TypeError, OSError) as error:
        return "Check your configuration. " + str(error)
