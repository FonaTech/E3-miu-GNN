

class App(tk.Tk):
    """Tkinter front end for dataset selection, training, and export workflows."""
    def __init__(self):
        super().__init__()
        self.tk.call("::msgcat::mclocale", "en")
        if self.tk.call("tk", "windowingsystem") in {"aqua", "win32"}:
            # Use Tk's portable dialogs so the OS cannot localize their controls.
            for command, target, args in (
                ("tk_getOpenFile", "::tk::dialog::file::", ("open",)),
                ("tk_getSaveFile", "::tk::dialog::file::", ("save",)),
                ("tk_messageBox", "::tk::MessageBox", ()),
            ):
                self.tk.call("interp", "alias", "", command, "", target, *args)
        self.title("E3-miu-GNN Trainer")
        self.geometry("1480x960")
        self.minsize(1080, 700)

        # Dataset and checkpoint paths.
        self.var_dataset = tk.StringVar()
        self.var_static = tk.StringVar()
        self.var_response = tk.StringVar()
        self.var_base_ckpt = tk.StringVar()
        self.var_out_ckpt = tk.StringVar(value="model.pt")

        # Core training hyperparameters.
        self.var_device = tk.StringVar(value="auto")
        self.var_cpu_threads = tk.StringVar(value="auto")
        self.var_dtype = tk.StringVar(value="float32")
        self.var_epochs = tk.StringVar(value="50")
        self.var_bs = tk.StringVar(value="4")
        self.var_lr = tk.StringVar(value="1e-3")
        self.var_val_fraction = tk.StringVar(value="0.1")
        self.var_seed = tk.StringVar(value="0")
        self.var_lr_scheduler = tk.StringVar(value=GUI_DEFAULTS["lr_scheduler"])
        self.var_force_loss = tk.StringVar(value=GUI_DEFAULTS["force_loss"])
        self.var_force_huber_delta = tk.StringVar(value=GUI_DEFAULTS["force_huber_delta"])
        self.var_stress_loss = tk.StringVar(value=GUI_DEFAULTS["stress_loss"])
        self.var_balance_force_stress_batches = tk.BooleanVar(value=GUI_DEFAULTS["balance_force_stress_batches"])
        self.var_fit_energy_reference_offsets = tk.BooleanVar(value=GUI_DEFAULTS["fit_energy_reference_offsets"])
        self.var_stress_huber_delta = tk.StringVar(value=GUI_DEFAULTS["stress_huber_delta"])
        self.var_rmax = tk.StringVar(value="5.0")
        self.var_channels = tk.StringVar(value="64")
        self.var_interactions = tk.StringVar(value="2")
        self.var_num_radial_basis = tk.StringVar(value="8")
        self.var_field_scale = tk.StringVar(value="1.0")

        self.var_we = tk.StringVar(value="1.0")
        self.var_wf = tk.StringVar(value=GUI_DEFAULTS["w_forces"])
        self.var_ws = tk.StringVar(value="0.0")
        self.var_w_piezoelectric = tk.StringVar(value="0.0")
        self.var_w_magnetoelastic = tk.StringVar(value="0.0")
        self.var_wmu = tk.StringVar(value="0.0")
        self.var_walpha = tk.StringVar(value="0.0")
        self.var_w_charges = tk.StringVar(value="0.0")
        self.var_w_atomic_dipoles = tk.StringVar(value="0.0")
        self.var_w_atomic_polarizability = tk.StringVar(value="0.0")
        self.var_w_c6 = tk.StringVar(value="0.0")
        self.var_w_bec = tk.StringVar(value="0.0")
        self.var_w_magnetic_moments = tk.StringVar(value="0.0")
        self.var_w_effective_field = tk.StringVar(value="0.0")
        self.var_w_j = tk.StringVar(value="0.0")
        self.var_w_di = tk.StringVar(value="0.0")
        self.var_w_dmi = tk.StringVar(value="0.0")
        self.var_w_waloss = tk.StringVar(value="0.0")
        self.var_waloss_diagonal_weight = tk.StringVar(value="1.0")
        self.var_waloss_off_diagonal_weight = tk.StringVar(value="1.0")
        self.var_w_bec_sum_rule = tk.StringVar(value="0.0")
        self.var_w_coupling_consistency = tk.StringVar(value="0.0")
        self.var_label_aware_coupling = tk.BooleanVar(value=True)
        # The five supplement weights, 2D vacuum policy, and socket controls.
        self.var_w_ionic_dielectric = tk.StringVar(value=GUI_DEFAULTS["w_ionic_dielectric"])
        self.var_w_relaxed_dielectric = tk.StringVar(value=GUI_DEFAULTS["w_relaxed_dielectric"])
        self.var_w_stiffness_sheet = tk.StringVar(value=GUI_DEFAULTS["w_stiffness_sheet"])
        self.var_w_exciton_binding = tk.StringVar(value=GUI_DEFAULTS["w_exciton_binding"])
        self.var_w_binding_energy_areal = tk.StringVar(value=GUI_DEFAULTS["w_binding_energy_areal"])
        self.var_w_ionic_polarizability = tk.StringVar(value=GUI_DEFAULTS["w_ionic_dielectric"])
        self.var_w_relaxed_polarizability = tk.StringVar(value=GUI_DEFAULTS["w_relaxed_dielectric"])
        self.var_w_ipa = tk.StringVar(value=GUI_DEFAULTS["w_ipa"])
        self.var_w_rpa = tk.StringVar(value=GUI_DEFAULTS["w_rpa"])
        self.var_w_bse = tk.StringVar(value=GUI_DEFAULTS["w_bse"])
        self.var_w_shg = tk.StringVar(value=GUI_DEFAULTS["w_shg"])
        self.var_w_alpha_static = tk.StringVar(value=GUI_DEFAULTS["w_alpha_static"])
        self.var_w_static_polarizability_reduced = tk.StringVar(value=GUI_DEFAULTS["w_static_polarizability_reduced"])
        for key in (*_GAP_LOSS_FIELDS, *_OPTICAL_TRAIN_FIELDS, *_ELASTIC_TRAIN_FIELDS,
                    "shg_energy_reference", "lr_ground", "gap_threshold_mode", "gap_fixed_threshold"):
            setattr(self, f"var_{key}", tk.StringVar(value=GUI_DEFAULTS[key]))
        self.var_w_stress_sheet = tk.StringVar(value=GUI_DEFAULTS["w_stress_sheet"])
        self.var_w_stress_wire = tk.StringVar(value=GUI_DEFAULTS["w_stress_wire"])
        self.var_sheet_stress_huber_delta = tk.StringVar(value=GUI_DEFAULTS["sheet_stress_huber_delta"])
        self.var_wire_stress_huber_delta = tk.StringVar(value=GUI_DEFAULTS["wire_stress_huber_delta"])
        self.var_energy_huber_delta = tk.StringVar(value=GUI_DEFAULTS["energy_huber_delta"])
        self.var_weight_decay = tk.StringVar(value=GUI_DEFAULTS["weight_decay"])
        self.var_ema_decay = tk.StringVar(value=GUI_DEFAULTS["ema_decay"])
        self.var_force_residual_scale = tk.StringVar(value=GUI_DEFAULTS["force_residual_scale"])
        self.var_stress_residual_scale = tk.StringVar(value=GUI_DEFAULTS["stress_residual_scale"])
        self.var_auto_pad_2d_vacuum = tk.BooleanVar(value=False)
        self.var_vacuum_padding_angstrom = tk.StringVar(value=GUI_DEFAULTS["vacuum_padding_angstrom"])
        self.var_qeq_ew3dc = tk.BooleanVar(value=True)
        self.var_optics_poles = tk.StringVar(value=GUI_DEFAULTS["optics_poles"])
        self.var_polarizability_unit = tk.StringVar(value=GUI_DEFAULTS["polarizability_unit"])
        self.var_q_grid = tk.StringVar(value=GUI_DEFAULTS["q_grid"])
        self.var_k_path = tk.StringVar(value=GUI_DEFAULTS["k_path"])
        self.var_training_stage = tk.StringVar(value=GUI_DEFAULTS["training_stage"])

        self.var_export_sevennet = tk.BooleanVar(value=True)
        self.var_save_epoch_artifacts = tk.BooleanVar(value=True)
        self.var_save_epoch_plots = tk.BooleanVar(value=True)
        self.var_stream_hdf5 = tk.BooleanVar(value=True)
        self.var_cache_neighbor_graphs = tk.BooleanVar(value=True)

        # Physics and architecture flags mirrored from ``ModelConfig``.
        self.var_e3mu_use_parity = tk.BooleanVar(value=True)
        self.var_e3mu_use_l3 = tk.BooleanVar(value=False)
        self.var_rbf_type = tk.StringVar(value="gaussian")
        self.var_enable_continuous_chem = tk.BooleanVar(value=False)
        self.var_chem_max_z = tk.StringVar(value="96")
        self.var_chem_aug_prob = tk.StringVar(value="0.0")
        self.var_chem_aug_noise_std = tk.StringVar(value="0.0")
        self.var_chem_aug_mix_max = tk.StringVar(value="0.0")
        self.var_enable_qeq = tk.BooleanVar(value=False)
        self.var_enable_pme = tk.BooleanVar(value=False)
        self.var_enable_deq = tk.BooleanVar(value=False)
        self.var_enable_d4 = tk.BooleanVar(value=False)
        self.var_enable_spin = tk.BooleanVar(value=False)
        self.var_enable_film = tk.BooleanVar(value=False)
        self.var_enable_dmi = tk.BooleanVar(value=False)
        self.var_enable_waloss = tk.BooleanVar(value=False)
        self.var_waloss_dim = tk.StringVar(value="0")

        self.var_qeq_smearing = tk.StringVar(value="0.35")
        self.var_qeq_hardness_min = tk.StringVar(value="0.25")
        self.var_qeq_pme_smearing = tk.StringVar(value="1.0")
        self.var_qeq_pme_lr_wavelength = tk.StringVar(value="0.8")
        self.var_qeq_stability_floor = tk.StringVar(value="0.1")
        self.var_deq_max_iter = tk.StringVar(value="50")
        self.var_deq_tol = tk.StringVar(value="1e-6")
        self.var_deq_damping = tk.StringVar(value="0.5")
        self.var_deq_alpha_max = tk.StringVar(value="100.0")
        self.var_d4_functional = tk.StringVar(value="pbe")
        self.var_spin_cutoff = tk.StringVar(value="5.0")
        self.var_coupling_iterations = tk.StringVar(value="2")
        self.var_coupling_tol = tk.StringVar(value="1e-5")

        # Full-chain fine-tuning options.
        self.var_joint_stages       = tk.StringVar(value="2")
        self.var_lr_response_scale  = tk.StringVar(value="0.20")   # lr_response = lr * scale
        self.var_warmup_epochs      = tk.StringVar(value="3")
        self.var_w_dipole_final     = tk.StringVar(value="0.0")
        self.var_w_alpha_final      = tk.StringVar(value="0.0")

        # AutoSearch controls.
        self.var_auto_level        = tk.StringVar(value="0: Disabled")
        self.var_auto_trials       = tk.StringVar(value="20")
        self.var_auto_trial_epochs = tk.StringVar(value="10")
        self.var_auto_subset       = tk.StringVar(value="1")   # percentage of each dataset per trial (1%)
        self.var_live_plot = tk.StringVar(value="Regression")
        self._dataset_capability_text_var = tk.StringVar(
            value="Dataset guard: select a dataset to evaluate architecture switches."
        )
        self._model_size_text_var = tk.StringVar(value="Model size: estimating current configuration...")
        self._auto_tree: Optional[ttk.Treeview] = None
        self._auto_best_params: Dict[str, Any] = {}
        self._auto_best_score: Optional[float] = None
        self._auto_best_level = 0
        self._selected_training_mode = "joint"
        self._custom_search_specs: Dict[str, tuple] = {}
        self._search_space_customized = False
        self._auto_apply_button: Optional[_MacaronButton] = None
        self._auto_best_text_var = tk.StringVar(value="No completed search result yet.")

        self._stop = False
        self._progress_q = queue.Queue()
        self._progress_text_var = tk.StringVar(value="")
        self._run_status_var = tk.StringVar(value="Ready")
        self._epoch_status_var = tk.StringVar(value="Epoch -- / --")
        self._score_status_var = tk.StringVar(value="Score --")
        self._live_metric_history: List[Dict[str, Any]] = []
        self._live_metric_names: List[str] = []
        self._live_artifact_dir: Optional[Path] = None
        self._live_figure = None
        self._live_canvas = None
        self._live_axes: List[Any] = []
        self._training_running = False
        self._training_buttons: List[_MacaronButton] = []
        self._architecture_toggles: Dict[str, _MacaronToggle] = {}
        self._architecture_disabled_reasons: Dict[str, str] = {}
        self._dataset_capability: Dict[str, Any] = {"ready": False}
        self._dataset_scan_after_id: Optional[str] = None
        self._dataset_scan_generation = 0
        self._dataset_signature = None
        self._dataset_selection_revision = 0
        self._dataset_scan_pending = False
        self._dataset_scan_error = ""
        self._dataset_capability_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._model_estimate_after_id: Optional[str] = None
        self._model_estimate_generation = 0
        self._model_estimate_cache: Dict[str, Dict[str, int]] = {}
        # Unified socket state, shared with the PyQt6 front end.
        self._gui_registry = GuiFieldRegistry()
        self._gui_controller = GuiSessionController(self._gui_registry)
        self._config_passthrough = {}
        self._imported_train_payload = {}
        mirrors = _socket_architecture_mirror_specs(self._gui_registry.router)
        self._socket_mirror_ids = {key: socket_id for key, socket_id, _ in mirrors}
        self._tk_socket_mirror_vars = {key: tk.BooleanVar(self) for key in self._socket_mirror_ids}
        self._dataset_manifest = None
        self._socket_sync_guard = False
        self._loss_preferences = {key: self._tk_gui_variable(key).get() for key, _ in _GUI_LOSS_FIELDS}
        self._field_editors: Dict[str, ttk.Widget] = {}

        self._build_ui()
        self.socket_panel.apply_socket_state({"controls": self._tk_page_values()}, notify=False)
        # Persist only the user-facing ``var_*`` settings.
        self._default_config_path = Path.home() / ".dual_layer_field_gui.defaults.json"
        self._factory_config: Dict[str, Any] = self._collect_config()
        self._maybe_load_default_config()
        self._install_dataset_capability_traces()
        self._install_model_parameter_traces()
        self._install_socket_traces()
        self._refresh_tk_parameter_state()
        self._schedule_dataset_capability_scan()
        self._schedule_model_parameter_estimate()
        self.after(100, self._pump)

    # Config import / export helpers for all ``self.var_*`` Tk variables.
    def _iter_config_vars(self):
        for name, obj in list(self.__dict__.items()):
            if name.startswith("var_") and isinstance(obj, tk.Variable):
                yield name, obj

    @staticmethod
    def _json_safe(x: Any) -> Any:
        if x is None or isinstance(x, (str, int, float, bool)):
            return x
        if isinstance(x, (list, tuple)):
            return [App._json_safe(v) for v in x]
        if isinstance(x, dict):
            return {str(k): App._json_safe(v) for k, v in x.items()}
        return str(x)

    def _collect_config(self) -> Dict[str, Any]:
        """Collect the Tk interface as the shared e3mu-gui-config-v6 payload."""
        vars_out: Dict[str, Any] = {}
        for name, var in self._iter_config_vars():
            try:
                vars_out[name] = self._json_safe(var.get())
            except Exception:
                continue
        values: Dict[str, Any] = {}
        for name, value in vars_out.items():
            key = name[4:] if name.startswith("var_") else name
            values[key] = value
        self._gui_controller.values.update(self._tk_page_values())
        for key, value in self._loss_preferences.items():
            vars_out[LEGACY_TK_VARIABLES[key]] = value
        mode = str(values.get("training_stage", self._gui_controller.mode) or "joint")
        if mode not in ("base", "response", "joint", "full_chain"):
            mode = "joint"
        self._gui_controller.mode = mode
        managed = self._gui_controller.export_v6()
        managed["values"].update(self._loss_preferences)
        managed["saved_at"] = _now()
        managed["gui"] = "tkinter"
        effective = self._merged_gui_values()
        managed["vars"] = vars_out
        return _desktop_export(self, managed, effective, mode)

    def _apply_config(self, cfg: Dict[str, Any]) -> None:
        if not isinstance(cfg, dict):
            raise TypeError("Config must be a dict.")
        # Normalize every historical schema through the shared migrator.
        try:
            cfg, migration_warnings = migrate_legacy_gui_config(cfg)
        except Exception as exc:
            raise TypeError(f"Config could not be migrated: {exc}") from exc
        self._config_passthrough = copy.deepcopy(cfg)
        self._imported_train_payload = _extract_train_config_payload(cfg)
        _close_optical_form(self,save=False)
        self._optical_output_settings = dict(cfg.get("optical_prediction") or {})
        self._optical_prep_settings = dict(cfg.get("optical_preparation") or {})
        declared_version = int(cfg.get("version", 6) or 6)
        vars_in = cfg.get("vars", None)
        if isinstance(vars_in, dict):
            var_map = dict(vars_in)
        else:
            var_map = {k: v for k, v in cfg.items() if str(k).startswith("var_")}
        # v6 carries the canonical values; the migrator does not keep a "vars"
        # block, so map values onto the Tk variables (values win over vars).
        values_in = _extract_gui_values_from_config(cfg)
        for key, value in values_in.items():
            name = LEGACY_TK_VARIABLES.get(key)
            if name and value is not None:
                var_map[name] = value

        if "var_out" in var_map and "var_out_ckpt" not in var_map:
            var_map["var_out_ckpt"] = var_map.get("var_out")

        self._socket_sync_guard = True
        try:
            for name, value in var_map.items():
                var = getattr(self, str(name), None)
                if not isinstance(var, tk.Variable):
                    continue
                try:
                    var.set(value)
                except Exception:
                    try:
                        cur = var.get()
                        if isinstance(cur, bool):
                            if isinstance(value, str):
                                var.set(value.strip().lower() in ("1", "true", "yes", "y", "on"))
                            else:
                                var.set(bool(value))
                        elif isinstance(cur, int):
                            var.set(int(value))
                        elif isinstance(cur, float):
                            var.set(float(value))
                        else:
                            var.set(str(value))
                    except Exception:
                        pass
            for key in self._loss_preferences:
                name = LEGACY_TK_VARIABLES[key]
                if name in var_map:
                    self._loss_preferences[key] = self._tk_gui_variable(key).get()
        finally:
            self._socket_sync_guard = False
        if declared_version < 2:
            self.var_e3mu_use_parity.set(True)
        try:
            self._gui_controller.import_payload({**cfg, "values": values_in})
            if hasattr(self, "socket_panel"):
                self.socket_panel.apply_socket_state({
                    "sockets": {
                        sid: {"enabled": self._gui_controller.socket_enabled(sid),
                              "weight": self._gui_controller.socket_weight(sid)}
                        for sid in self._gui_registry.socket_ids()
                    },
                    "controls": self._gui_controller.values,
                })
                self.socket_panel.apply_states(self._gui_controller.resolve())
        except (ValueError, TypeError, KeyError, tk.TclError) as error:
            raise ValueError(f"Invalid socket configuration — {error}") from error
        try:
            bounded_spin = _compatible_spin_cutoff(
                self.var_rmax.get(), self.var_spin_cutoff.get()
            )
            self.var_spin_cutoff.set(f"{bounded_spin:.12g}")
        except (tk.TclError, TypeError, ValueError):
            pass


    def _save_config_to_file(self, path: str) -> None:
        cfg = self._collect_config()
        Path(os.path.dirname(path) or ".").mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, sort_keys=True, ensure_ascii=True)

    def _load_config_from_file(self, path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError("Config file must contain a JSON object.")
        return cfg

    def _maybe_load_default_config(self) -> None:
        try:
            p = Path(self._default_config_path)
            if p.is_file():
                cfg = self._load_config_from_file(str(p))
                self._apply_config(cfg)
                self.logger.log(f"[{_now()}] Loaded default config: {p}")
        except Exception as e:
            self.logger.log(f"[{_now()}] WARN: failed to load default config: {e}")

    def _import_config(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            cfg = self._load_config_from_file(path)
            self._apply_config(cfg)
            self.logger.log(f"[{_now()}] Imported config: {path}")
        except Exception as e:
            messagebox.showerror("Import failed", str(e))

    def _export_config(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self._save_config_to_file(path)
            self.logger.log(f"[{_now()}] Exported config: {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def _save_default_config(self) -> None:
        try:
            self._save_config_to_file(str(self._default_config_path))
            self.logger.log(f"[{_now()}] Saved default config: {self._default_config_path}")
        except Exception as e:
            messagebox.showerror("Save default failed", str(e))

    def _reset_factory_config(self) -> None:
        try:
            self._apply_config(dict(self._factory_config))
            self.logger.log(f"[{_now()}] Reset to factory defaults.")
        except Exception as e:
            messagebox.showerror("Reset failed", str(e))

    def _configure_modern_theme(self) -> None:
        """Apply the shared typography and macaron palette."""
        self.configure(background="#f7f4fa")
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        family = "SF Pro Text" if sys.platform == "darwin" else "Segoe UI"
        available = set(tkfont.families(self))
        if family not in available:
            family = "Helvetica" if "Helvetica" in available else "TkDefaultFont"
        default_font = tkfont.nametofont("TkDefaultFont")
        default_font.configure(family=family, size=11)
        tkfont.nametofont("TkTextFont").configure(family=family, size=10)

        bg = "#f7f4fa"
        surface = "#fffdfd"
        text_color = "#3d3a50"
        muted = "#777287"
        border = "#e7e0eb"
        accent = "#9b87d8"
        accent_hover = "#8973ca"
        danger = "#c86b7c"
        style.configure(".", background=bg, foreground=text_color, font=(family, 11))
        style.configure("App.TFrame", background=bg)
        style.configure("Surface.TFrame", background=surface)
        style.configure("Header.TFrame", background="#675c86")
        style.configure("HeaderTitle.TLabel", background="#675c86", foreground="#fffdfd",
                        font=(family, 19, "bold"))
        style.configure("HeaderSub.TLabel", background="#675c86", foreground="#ebe4fa",
                        font=(family, 10))
        style.configure("Status.TLabel", background="#675c86", foreground="#fffdfd",
                        font=(family, 10, "bold"))
        style.configure("Card.TLabelframe", background=surface, bordercolor=border,
                        relief="solid", borderwidth=1)
        style.configure("Card.TLabelframe.Label", background=surface, foreground=text_color,
                        font=(family, 11, "bold"))
        style.configure("Card.TFrame", background=surface)
        style.configure("Card.TLabel", background=surface, foreground=text_color)
        style.configure("Muted.Card.TLabel", background=surface, foreground=muted,
                        font=(family, 9))
        style.configure("MetricName.TLabel", background=surface, foreground=muted,
                        font=(family, 9))
        style.configure("MetricValue.TLabel", background=surface, foreground=text_color,
                        font=(family, 14, "bold"))
        style.configure("TEntry", fieldbackground=surface, foreground=text_color,
                        bordercolor=border, lightcolor=border, darkcolor=border, padding=6)
        style.configure("TCombobox", fieldbackground=surface, foreground=text_color,
                        bordercolor=border, arrowcolor=text_color, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", surface)],
                  foreground=[("readonly", text_color)])
        style.configure("TCheckbutton", background=surface, foreground=text_color, padding=3)
        style.map("TCheckbutton", background=[("active", surface)])
        style.configure("TButton", padding=(11, 7), borderwidth=0,
                        background="#eee9f5", foreground=text_color)
        style.map("TButton", background=[("active", "#e5dcf1"), ("pressed", "#dbcfeb")])
        style.configure("Primary.TButton", background=accent, foreground="#ffffff",
                        font=(family, 10, "bold"), padding=(13, 8))
        style.map("Primary.TButton", background=[("active", accent_hover), ("pressed", "#7962ba")],
                  foreground=[("disabled", "#eee9f7")])
        style.configure("Danger.TButton", background="#f8e3e8", foreground=danger,
                        font=(family, 10, "bold"))
        style.map("Danger.TButton", background=[("active", "#f2d6de")])
        style.configure("Accent.Horizontal.TProgressbar", troughcolor="#e8e1ef",
                        background=accent, lightcolor=accent, darkcolor=accent, thickness=8)
        style.configure("Treeview", background=surface, fieldbackground=surface,
                        foreground=text_color, rowheight=27, bordercolor=border)
        style.configure("Treeview.Heading", background="#efeaf4", foreground=text_color,
                        font=(family, 9, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", "#e6ddf5")],
                  foreground=[("selected", text_color)])
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 8), background="#e7ecf4",
                        foreground=muted)
        style.map("TNotebook.Tab", background=[("selected", surface)],
                  foreground=[("selected", text_color)])

    @staticmethod
    def _artifact_dir_for_checkpoint(checkpoint_value: str) -> Path:
        checkpoint = Path(checkpoint_value or "model.pt").expanduser()
        if not checkpoint.is_absolute():
            checkpoint = Path(__file__).resolve().parent / checkpoint
        return checkpoint.parent / "train" / checkpoint.stem

    def _make_scrollable(self, parent: Any) -> ttk.Frame:
        host = ttk.Frame(parent, style="App.TFrame")
        host.pack(fill="both", expand=True)
        canvas = tk.Canvas(host, bd=0, highlightthickness=0, background="#f3f6fb")
        scrollbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        content = ttk.Frame(canvas, style="App.TFrame")
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))

        def _wheel(event: Any) -> None:
            delta = getattr(event, "delta", 0)
            if delta:
                units = -1 if delta > 0 else 1
                canvas.yview_scroll(units * max(1, abs(int(delta / 120))), "units")
            elif getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")

        canvas.bind("<MouseWheel>", _wheel)
        canvas.bind("<Button-4>", _wheel)
        canvas.bind("<Button-5>", _wheel)
        content.bind("<MouseWheel>", _wheel)
        return content

    def _make_page_scroll(self, parent: Any, background: str) -> tk.Frame:
        host = tk.Frame(parent, background=background)
        host.pack(fill="both", expand=True)
        canvas = tk.Canvas(host, background=background, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        content = tk.Frame(canvas, background=background)
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))

        def _wheel(event: Any) -> None:
            delta = getattr(event, "delta", 0)
            if delta:
                canvas.yview_scroll(-1 if delta > 0 else 1, "units")
            elif getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")

        canvas.bind("<MouseWheel>", _wheel)
        canvas.bind("<Button-4>", _wheel)
        canvas.bind("<Button-5>", _wheel)
        content.bind("<MouseWheel>", _wheel)
        return content

    def _make_settings_card(
        self,
        parent: Any,
        title: str,
        subtitle: str,
        fill: str,
        palette: Dict[str, str],
    ) -> tk.Frame:
        card = _RoundedCard(
            parent,
            fill=fill,
            background=palette["bg"],
            radius=22,
            padding=16,
            shadow="#e9e3ed",
        )
        card.pack(fill="x", padx=(0, 7), pady=(0, 12))
        tk.Label(
            card.body,
            text=title,
            background=fill,
            foreground=palette["text"],
            font=("TkDefaultFont", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            card.body,
            text=subtitle,
            background=fill,
            foreground=palette["muted"],
            font=("TkDefaultFont", 9),
            wraplength=490,
            justify="left",
        ).pack(anchor="w", fill="x", pady=(3, 12))
        return card.body

    def _make_labeled_field(
        self,
        parent: Any,
        label: str,
        variable: tk.Variable,
        kind: str,
        values: Optional[Sequence[str]],
        background: str,
    ) -> tk.Frame:
        field_frame = tk.Frame(parent, background=background)
        tk.Label(
            field_frame,
            text=label,
            background=background,
            foreground="#686276",
            font=("TkDefaultFont", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        if kind == "combo":
            widget = ttk.Combobox(
                field_frame,
                textvariable=variable,
                values=list(values or []),
                state="readonly",
            )
        else:
            widget = ttk.Entry(field_frame, textvariable=variable)
        widget.pack(fill="x")
        self._field_editors[str(variable)] = widget
        return field_frame

    def _build_field_grid(
        self,
        parent: tk.Frame,
        fields: Sequence[Tuple[str, tk.Variable, str, Optional[Sequence[str]]]],
    ) -> None:
        background = str(parent.cget("background"))
        grid = tk.Frame(parent, background=background)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="fields")
        for index, (label, variable, kind, values) in enumerate(fields):
            row, column = divmod(index, 2)
            field_frame = self._make_labeled_field(
                grid, label, variable, kind, values, background
            )
            field_frame.grid(
                row=row,
                column=column,
                sticky="ew",
                padx=(0 if column == 0 else 8, 8 if column == 0 else 0),
                pady=(0, 10),
            )

    def _browse_for_variable(self, variable: tk.StringVar, mode: str) -> None:
        if mode == "save":
            value = filedialog.asksaveasfilename(
                defaultextension=".pt",
                filetypes=[
                    ("PyTorch Checkpoint", "*.pt"),
                    ("PyTorch Model", "*.pth"),
                    ("All files", "*.*"),
                ],
            )
        else:
            value = filedialog.askopenfilename()
        if value:
            variable.set(value)

    def _build_file_field_grid(
        self,
        parent: tk.Frame,
        fields: Sequence[Tuple[str, tk.StringVar, str]],
        palette: Dict[str, str],
    ) -> None:
        background = str(parent.cget("background"))
        grid = tk.Frame(parent, background=background)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="files")
        for index, (label, variable, mode) in enumerate(fields):
            row, column = divmod(index, 2)
            cell = tk.Frame(grid, background=background)
            cell.grid(
                row=row,
                column=column,
                sticky="ew",
                padx=(0 if column == 0 else 8, 8 if column == 0 else 0),
                pady=(0, 11),
            )
            tk.Label(
                cell,
                text=label,
                background=background,
                foreground=palette["muted"],
                font=("TkDefaultFont", 9, "bold"),
            ).pack(anchor="w", pady=(0, 4))
            row_frame = tk.Frame(cell, background=background)
            row_frame.pack(fill="x")
            ttk.Entry(row_frame, textvariable=variable).pack(side="left", fill="x", expand=True)
            _MacaronButton(
                row_frame,
                text="Choose",
                command=lambda v=variable, m=mode: self._browse_for_variable(v, m),
                width=66,
                height=31,
                radius=11,
                background=background,
                fill="#f8fbff",
                hover_fill="#d7e6f7",
                selected_fill=palette["lavender_strong"],
                font=("TkDefaultFont", 8, "bold"),
            ).pack(side="right", padx=(6, 0))

    def _build_toggle_grid(
        self,
        parent: tk.Frame,
        flags: Sequence[Tuple[str, str, tk.BooleanVar]],
    ) -> Dict[str, _MacaronToggle]:
        background = str(parent.cget("background"))
        grid = tk.Frame(parent, background=background)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="toggles")
        toggles: Dict[str, _MacaronToggle] = {}
        for index, (key, label, variable) in enumerate(flags):
            row, column = divmod(index, 2)
            toggle = _MacaronToggle(
                grid,
                text=label,
                variable=variable,
                height=34,
                radius=12,
                background=background,
                fill="#fffafd",
                hover_fill="#f2dce7",
                selected_fill="#cf8fac",
                font=("TkDefaultFont", 9, "bold"),
            )
            toggle.grid(
                row=row,
                column=column,
                sticky="ew",
                padx=(0 if column == 0 else 5, 5 if column == 0 else 0),
                pady=4,
            )
            toggles[str(key)] = toggle
        return toggles

    def _install_dataset_capability_traces(self) -> None:
        for variable in (self.var_dataset, self.var_static, self.var_response):
            variable.trace_add(
                "write", lambda *_args: self._on_dataset_selection_changed()
            )

    def _toggle_inputs(self):
        panel = self._separate_panel
        if panel.winfo_manager():
            panel.pack_forget()
            self._separate_toggle.configure(text="Show separate inputs")
        else:
            panel.pack(fill="x", before=self._data_actions)
            self._separate_toggle.configure(text="Hide separate inputs")

    def _on_dataset_selection_changed(self) -> None:
        if (self.var_static.get().strip() or self.var_response.get().strip()) and not self._separate_panel.winfo_manager():
            self._toggle_inputs()
        self._dataset_selection_revision += 1
        self._auto_best_params = {}
        self._auto_best_score = None
        self._auto_best_text_var.set(
            "Dataset selection changed; run AutoSearch to obtain compatible best values."
        )
        if self._auto_apply_button is not None:
            self._auto_apply_button.set_enabled(False, "Dataset selection changed")
        self._schedule_dataset_capability_scan()

    def _install_model_parameter_traces(self) -> None:
        variables = (
            self.var_channels,
            self.var_interactions,
            self.var_num_radial_basis,
            self.var_e3mu_use_parity,
            self.var_e3mu_use_l3,
            self.var_rbf_type,
            self.var_enable_continuous_chem,
            self.var_enable_qeq,
            self.var_enable_pme,
            self.var_enable_deq,
            self.var_enable_d4,
            self.var_enable_spin,
            self.var_enable_film,
            self.var_enable_dmi,
            self.var_enable_waloss,
            self.var_waloss_dim,
        )
        for variable in variables:
            variable.trace_add(
                "write", lambda *_args: self._schedule_model_parameter_estimate()
            )

    def _schedule_model_parameter_estimate(self) -> None:
        if self._model_estimate_after_id is not None:
            try:
                self.after_cancel(self._model_estimate_after_id)
            except tk.TclError:
                pass
        self._model_estimate_after_id = self.after(
            180, self._start_model_parameter_estimate
        )

    def _start_model_parameter_estimate(self) -> None:
        self._model_estimate_after_id = None
        self._model_estimate_generation += 1
        generation = self._model_estimate_generation
        try:
            cfg = self._build_gui_model_config()
        except (ValueError, RuntimeError, tk.TclError) as exc:
            self._model_size_text_var.set(f"Model size: waiting for valid settings ({exc}).")
            return
        elements = list(self._dataset_capability.get("elements", [])) or [1]
        cache_key = json.dumps(
            {"model": asdict(cfg), "elements": sorted(int(value) for value in elements)},
            sort_keys=True,
        )
        cached = self._model_estimate_cache.get(cache_key)
        if cached is not None:
            self._apply_model_parameter_estimate(cached)
            return
        self._model_size_text_var.set("Model size: estimating current configuration...")

        def estimate() -> None:
            try:
                counts = estimate_model_parameter_count(cfg, elements)
                self._model_estimate_cache[cache_key] = counts
                self._progress_q.put(
                    {
                        "type": "model_parameter_estimate",
                        "generation": generation,
                        "counts": counts,
                    }
                )
            except Exception as exc:
                self._progress_q.put(
                    {
                        "type": "model_parameter_estimate",
                        "generation": generation,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        threading.Thread(target=estimate, daemon=True).start()

    @staticmethod
    def _human_parameter_count(value: int) -> str:
        number = float(value)
        if number >= 1_000_000:
            return f"{number / 1_000_000.0:.3g}M"
        if number >= 1_000:
            return f"{number / 1_000.0:.3g}K"
        return str(int(value))

    def _apply_model_parameter_estimate(
        self, counts: Dict[str, int], error: str = ""
    ) -> None:
        if error:
            self._model_size_text_var.set(f"Model size unavailable: {error}")
            return
        total = int(counts.get("total", 0))
        trainable = int(counts.get("trainable", 0))
        ground = int(counts.get("ground", 0))
        response = int(counts.get("response", 0))
        physics = int(counts.get("physics", 0))
        elements = int(counts.get("elements", 0))
        self._model_size_text_var.set(
            f"Exact parameters: {total:,} ({self._human_parameter_count(total)}) total / "
            f"{trainable:,} trainable  |  L1 {ground:,}  |  L2 {response:,}  |  "
            f"L3/physics {physics:,}  |  {elements} element types"
        )

    def _schedule_dataset_capability_scan(self) -> None:
        _refresh_ipa_status(self)
        selected = bool(
            self.var_dataset.get().strip()
            or self.var_static.get().strip()
            or self.var_response.get().strip()
        )
        self._dataset_scan_pending = selected
        self._dataset_scan_error = ""
        if self._dataset_scan_after_id is not None:
            try:
                self.after_cancel(self._dataset_scan_after_id)
            except tk.TclError:
                pass
        self._dataset_scan_after_id = self.after(300, self._start_dataset_capability_scan)

    def _selected_dataset_fields(self):
        return self.var_dataset.get().strip(), self.var_static.get().strip(), self.var_response.get().strip()

    def _current_dataset_signature(self):
        return _desktop_dataset_signature(self._selected_dataset_fields(), self._imported_train_payload.get("companion"))

    def _start_dataset_capability_scan(self) -> None:
        self._dataset_scan_after_id = None
        self._dataset_scan_generation += 1
        generation = self._dataset_scan_generation
        signature = self._current_dataset_signature()
        if not any(signature[:3]):
            self._apply_dataset_capability({"ready":False, "signature":signature})
            return
        self._dataset_scan_pending = True
        self._dataset_scan_error = ""
        self._dataset_capability_text_var.set("Checking data and training targets…")
        self._flow_hint.set("Checking data and training targets…")
        def receive(capability, error):
            self._progress_q.put(dict(type="dataset_capability", generation=generation,
                                      capability=capability, error=error))
        _desktop_scan(signature, self._dataset_capability_cache, receive)

    def _apply_dataset_capability(
        self, capability: Dict[str, Any], error: str = ""
    ) -> None:
        current = self._current_dataset_signature()
        # An in-memory manifest can be supplied before any file is chosen.
        # Disk scans must still match every input, including the companion.
        if ("signature" not in capability and not any(current[:4])
                and isinstance(capability.get("manifest"), DatasetManifest)):
            capability = {**capability, "signature": current}
        if capability.get("signature") != current:
            self._schedule_dataset_capability_scan()
            return
        self._dataset_signature = current
        self._dataset_scan_pending = False
        self._dataset_scan_error = str(error)
        self._dataset_capability = dict(capability)
        _refresh_ipa_status(self,capability)
        # Mirror the manifest into the shared controller and refresh the socket panel.
        manifest = capability.get("manifest")
        if not isinstance(manifest, DatasetManifest):
            manifest = None
        self._dataset_manifest = manifest
        self._gui_controller.set_dataset_manifest(manifest)
        if manifest is not None and manifest.ready:
            allowed = _desktop_modes(manifest, self._selected_dataset_fields())
            selected = self.var_training_stage.get()
            if not allowed.get(selected):
                selected = next((key for key in ("joint", "base", "response") if allowed[key]), "")
                if selected:
                    self.var_training_stage.set(selected)
            self._flow_hint.set(_desktop_coverage(manifest) + "\n" + _STAGE_HELP.get(selected, "Check dataset roles."))
        else:
            self._flow_hint.set(error or "Choose data, set the stage and review the run before starting.")
        self.socket_panel.apply_states(self._gui_controller.resolve())
        self._set_training_running(self._training_running)
        self._socket_sync_guard = True
        try:
            self._sync_tk_socket_flags()
            if self._gui_controller.registry.router.pme_notice(
                manifest, _coerce_config_bool(self._gui_controller.values.get("auto_pad_2d_vacuum", False))
            ):
                self.var_enable_pme.set(False)
                self.socket_panel.apply_socket_state({"controls": {"enable_pme": False}}, notify=False)
        finally:
            self._socket_sync_guard = False
        availability = architecture_switch_availability(capability)
        if manifest is not None and manifest.ready:
            for state in self._gui_controller.resolve():
                key = SOCKET_MODEL_FLAGS.get(state.socket_id)
                if key is not None:
                    availability[key] = (state.state != SOCKET_UNAVAILABLE, state.reason)
        disabled: List[str] = []
        display_names = {
            "e3mu_use_parity": "Reflection parity",
            "e3mu_use_l3": "L=3",
            "enable_continuous_chem": "Chem",
            "enable_qeq": "QEq",
            "enable_pme": "PME",
            "enable_deq": "DEQ",
            "enable_d4": "D4",
            "enable_spin": "Spin",
            "enable_film": "FiLM",
            "enable_dmi": "DMI",
        }
        self._architecture_disabled_reasons.clear()
        for key, toggle in self._architecture_toggles.items():
            if key in self._tk_socket_mirror_vars:
                continue
            allowed, reason = availability.get(key, (True, "Supported"))
            toggle.set_enabled(allowed, reason)
            if not allowed:
                variable = getattr(self, f"var_{key}", None)
                if isinstance(variable, tk.BooleanVar) and bool(variable.get()):
                    variable.set(False)
                self._architecture_disabled_reasons[key] = reason
                disabled.append(f"{display_names.get(key, key)}: {reason}")

        self._refresh_tk_parameter_state()
        if error:
            self._dataset_capability_text_var.set(
                f"Dataset guard could not inspect the selection ({error}); switches remain editable."
            )
            return
        if not bool(capability.get("ready")):
            self._dataset_capability_text_var.set(
                "Dataset guard: select a dataset to evaluate architecture switches."
            )
            return
        summary = _desktop_coverage(manifest)
        if disabled:
            summary += "\n" + "\n".join(disabled)
        self._dataset_capability_text_var.set(summary)
        self._model_size_text_var.set(
            "Model size: re-estimating with detected element types..."
        )
        self._schedule_model_parameter_estimate()

    def _tk_gui_variable(self, key: str) -> Optional[tk.Variable]:
        return getattr(self, LEGACY_TK_VARIABLES.get(key, f"var_{key}"), self._tk_socket_mirror_vars.get(key))

    def _tk_page_values(self) -> Dict[str, Any]:
        values = {}
        for key in LEGACY_TK_VARIABLES:
            if key in _TK_SOCKET_ONLY_FIELDS:
                continue
            variable = self._tk_gui_variable(key)
            if isinstance(variable, tk.Variable):
                values[key] = variable.get()
        return values

    def _merged_gui_values(self) -> Dict[str, Any]:
        return {**GUI_DEFAULTS,
                **{k: v for k, v in self._gui_controller.values.items() if v is not None},
                **self._tk_page_values()}

    def _install_socket_traces(self) -> None:
        keys = {*_socket_control_keys(self._gui_registry.router), *SOCKET_MODEL_FLAGS.values(),
                *ARCHITECTURE_SWITCH_PARAMETERS, *self._socket_mirror_ids,
                *self._loss_preferences, "force_loss", "stress_loss", "gap_threshold_mode"}
        for key in keys:
            variable = self._tk_gui_variable(key)
            if isinstance(variable, tk.Variable):
                variable.trace_add("write", lambda *_args, name=key: self._tk_main_field_changed(name))

    def _tk_main_field_changed(self, key: str) -> None:
        if self._socket_sync_guard:
            return
        self._socket_sync_guard = True
        try:
            value = self._tk_gui_variable(key).get()
            socket_id = self._socket_mirror_ids.get(key, _LEGACY_SOCKET_SWITCHES.get(key))
            if key in self._loss_preferences:
                self._loss_preferences[key] = value
                self._gui_controller.values[key] = value
            elif socket_id is not None:
                self._gui_controller.set_socket_enabled(socket_id, bool(value))
                dependent = _GUI_SOCKET_DEPENDENT_SWITCHES.get(socket_id)
                if not value and dependent is not None:
                    self._gui_controller.values[dependent] = False
                    self._tk_gui_variable(dependent).set(False)
                    self.socket_panel.apply_socket_state({"controls": {dependent: False}}, notify=False)
                self._sync_tk_socket_flags()
            elif key == "gap_threshold_mode":
                self._gui_controller.values[key] = _gap_threshold_mode(value)
            elif key in self.socket_panel._controls:
                try:
                    self._gui_controller.set_value(key, value)
                except ValueError:
                    value = self._gui_controller.values[key]
                    self._tk_gui_variable(key).set(value)
                self.socket_panel.apply_socket_state({"controls": {key: value}}, notify=False)
                self._sync_tk_socket_flags()
            self.socket_panel.apply_states(self._gui_controller.resolve())
            self._refresh_tk_parameter_state()
        finally:
            self._socket_sync_guard = False
        self._schedule_model_parameter_estimate()

    def _sync_tk_socket_flags(self) -> None:
        for socket_id, key in SOCKET_MODEL_FLAGS.items():
            variable = self._tk_gui_variable(key)
            enabled = self._gui_controller.socket_enabled(socket_id)
            self._gui_controller.values[key] = enabled
            if variable.get() != enabled:
                variable.set(enabled)

    def _on_socket_panel_changed(self) -> None:
        if self._socket_sync_guard:
            return
        self._socket_sync_guard = True
        try:
            state = self.socket_panel.collect_socket_state()
            self._gui_controller.apply_panel_state(state)
            for key in state["controls"]:
                value = self._gui_controller.values[key]
                variable = self._tk_gui_variable(key)
                if isinstance(variable, tk.Variable) and variable.get() != value:
                    variable.set(value)
            self.socket_panel.apply_socket_state({"controls": {
                key: self._gui_controller.values[key] for key in ("enable_pme", "enable_dmi")
            }}, notify=False)
            self._sync_tk_socket_flags()
            self.socket_panel.apply_states(self._gui_controller.resolve())
            self._refresh_tk_parameter_state()
        finally:
            self._socket_sync_guard = False
        self._schedule_model_parameter_estimate()

    def _refresh_tk_parameter_state(self) -> None:
        values = self._merged_gui_values()
        controller = self._gui_controller
        router = controller.registry.router
        states = controller.resolve()
        relevance = architecture_parameter_relevance(values)
        manifest = self._dataset_manifest
        fallback = dataset_loss_parameter_availability(self._dataset_capability) if manifest is None else {}
        blocked = self._socket_sync_guard
        self._socket_sync_guard = True
        try:
            state_by_id = {state.socket_id: state for state in states}
            for key, socket_id in self._socket_mirror_ids.items():
                state = state_by_id[socket_id]
                variable = self._tk_socket_mirror_vars[key]
                if variable.get() != state.enabled:
                    variable.set(state.enabled)
                available = state.state != SOCKET_UNAVAILABLE
                self._architecture_toggles[key].set_enabled(available, state.reason)
                if available:
                    self._architecture_disabled_reasons.pop(key, None)
                else:
                    self._architecture_disabled_reasons[key] = state.reason
            for key in dict.fromkeys((*self._loss_preferences, *relevance, *_GUI_HUBER_CONTROLS, "gap_fixed_threshold")):
                variable = self._tk_gui_variable(key)
                editor = self._field_editors.get(str(variable))
                if editor is None:
                    continue
                active, _ = relevance.get(key, (True, ""))
                active = active and _gui_huber_status(key, values)[0]
                if key == "gap_fixed_threshold":
                    active = _gap_threshold_mode(values["gap_threshold_mode"]) == "fixed"
                if key in self._loss_preferences:
                    active = (active and router.loss_field_status(key, manifest, states)[0]
                              and fallback.get(key, (True, ""))[0])
                    value = self._loss_preferences[key] if active else "0.0"
                    if variable.get() != value:
                        variable.set(value)
                    controller.values[key] = value
                editor.state(["!disabled" if active else "disabled"])
        finally:
            self._socket_sync_guard = blocked

    def _open_optical(self):
        self._show_settings_page("Data")
        self.socket_panel.show_modules(1)
        self.update_idletasks()
        top = self.socket_panel.module_view.winfo_rooty() - self._data_root.winfo_rooty()
        self._data_root.master.yview_moveto(max(0, top-8)/max(1,self._data_root.winfo_height()))

    def _review_run(self):
        dialog = tk.Toplevel(self)
        dialog.title("Review run")
        dialog.geometry("620x460")
        stage = ttk.Combobox(dialog, state="readonly", values=list(_STAGE_HELP))
        stage.pack(fill="x", padx=14, pady=10)
        selected = self.var_training_stage.get()
        stage.set(selected if selected in _STAGE_HELP else "joint")
        body = tk.Text(dialog, wrap="word", padx=16, pady=12)
        scroll = ttk.Scrollbar(dialog, command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        body.pack(fill="both", expand=True)
        def refresh(*_):
            if stage.get() in _STAGE_HELP:
                self.var_training_stage.set(stage.get())
            body.configure(state="normal")
            body.delete("1.0","end")
            body.insert("end",_review_text(self, stage.get()))
            body.configure(state="disabled")
        stage.bind("<<ComboboxSelected>>", refresh)
        refresh()
        return dialog

    def _show_settings_page(self, name: str) -> None:
        page = self._settings_pages.get(name)
        if page is None:
            return
        page.tkraise()
        for page_name, button in self._settings_nav_buttons.items():
            button.set_selected(page_name == name)
    def _predict_spectra(self, *, prepare=False):
        host=self.socket_panel.prep_host
        if getattr(self,"_optical_job",None) is not None:
            current=self._optical_dialog
            if current.prepare:self._open_optical()
            else:
                current.deiconify();current.lift()
            return current
        _close_optical_form(self)
        if prepare:
            self._open_optical()
            dialog=ttk.Frame(host)
            dialog.pack(fill="x")
            self.socket_panel.prep_toggle(True)
        else:
            dialog=tk.Toplevel(self)
            dialog.title("Predict spectra")
            dialog.geometry("645x500")
        self._optical_dialog=dialog
        dialog.prepare=prepare
        slot,groups,tip,defaults,watch,inactive_for=_optical_dialog_spec(self,prepare)
        tabs = ttk.Notebook(dialog)
        tabs.pack(expand=True, fill="both", padx=14, pady=14)
        fields, browse = {}, {}
        inputs = dialog.inputs = {k:tk.StringVar(dialog, value=v) for k,v in defaults.items()}
        view={k:{val:_prep_widget_caption(k,val) for val in kind} for k,(_,kind,_) in _PREPARE_OPTICS_FIELDS.items()
              if prepare and isinstance(kind,tuple)}
        get=lambda k,x: next((t for t,u in view.get(k,{}).items() if x==u),x)
        dialog.labels=view
        def choose(key):
            if key == "out":
                name = filedialog.asksaveasfilename(parent=dialog, defaultextension=".h5" if prepare else ".npz")
            else:
                name = filedialog.askopenfilename(parent=dialog)
            if name:
                inputs[key].set(name)
        for title, rows in groups:
            page = ttk.Frame(tabs, padding=12)
            page.columnconfigure(1, weight=1)
            tabs.add(page, text=title)
            for index, (key, label, kind, _) in enumerate(rows):
                ttk.Label(page, text=label).grid(row=index, column=0, sticky="w", padx=(0,12))
                if key in view:
                    kind=tuple(view[key].values())
                    inputs[key].set(view[key].get(defaults[key],kind[0]))
                choice = isinstance(kind, tuple)
                field = (ttk.Combobox(page, values=kind, state="readonly", textvariable=inputs[key])
                         if choice else ttk.Entry(page,textvariable=inputs[key]))
                fields[key] = field
                field.grid(row=index,column=1,sticky="ew",pady=5,columnspan=2 if prepare and choice else 1)
                if prepare:field.configure(width=16)
                if kind in ("open","save"):
                    button = ttk.Button(page, text="Browse", command=lambda k=key: choose(k))
                    button.grid(row=index, column=2, padx=(10,0))
                    browse[key] = button
        info = ttk.Label(dialog, text=tip, wraplength=580, justify="left")
        info.pack(fill="x", padx=18)
        if prepare:info.bind("<Configure>",lambda e:info.configure(wraplength=max(140,e.width-4)))
        if prepare:
            def hint(*args):
                if not getattr(self,"_optical_job",None) and not completed[0]:
                    info.configure(text=_preparation_hint(values(),tabs.index("current")))
            completed=[False]
            tabs.bind("<<NotebookTabChanged>>",hint)
        actions = ttk.Frame(dialog, padding=12)
        actions.pack(fill="x")
        values = lambda: {k:get(k,v.get()) for k,v in inputs.items()}
        def refresh(*_):
            inactive = inactive_for(values())
            if prepare:
                if values()["occupations"]=="all":inactive.add("shg_quadrature")
                hint()
            for key, field in fields.items():
                field.state(["disabled" if key in inactive else "!disabled"])
                if key in browse:
                    browse[key].state(["disabled" if key in inactive else "!disabled"])
        def switch():
            self._predict_spectra(prepare=not prepare)
        def status(text, busy):
            if prepare:completed[0]=not busy
            info.configure(text=text)
            run.state(["disabled" if busy else "!disabled"])
            change.state(["disabled" if busy else "!disabled"])
            if prepare:
                for button in (done,self.socket_panel.prepare):button.state(["disabled" if busy else "!disabled"])
                for field in (*fields.values(),*browse.values()):field.state(["disabled" if busy else "!disabled"])
                if not busy:refresh()
        def remember():
            if getattr(self,"_optical_job",None) is None:setattr(self,slot,values())
        dialog.remember=remember
        def close():
            if not prepare and getattr(self,"_optical_job",None) is not None:dialog.withdraw()
            else:_close_optical_form(self)
        def confirm(path):
            return messagebox.askyesno("Replace output?", path, parent=dialog)
        if not prepare:dialog.protocol("WM_DELETE_WINDOW", close)
        done=ttk.Button(actions, text="Done" if prepare else "Close", command=close)
        done.pack(side="left")
        change = dialog.change = ttk.Button(actions, text="Predict spectra…" if prepare else "Prepare inputs…",command=switch)
        change.pack(side="left",padx=7)
        run = dialog.run = ttk.Button(actions, text="Build archive" if prepare else "Predict and save", command=lambda:
                              _run_optical_export(self, values(), confirm, status, self.after, prepare=prepare))
        run.pack(side="right")
        for k in watch:
            inputs[k].trace_add("write",refresh)
        refresh()
        return dialog


    def _build_ui(self):
        self._configure_modern_theme()
        palette = {
            "bg": "#f7f4fa",
            "surface": "#fffdfd",
            "text": "#3d3a50",
            "muted": "#777287",
            "lavender": "#eee9f8",
            "lavender_strong": "#9b87d8",
            "mint": "#e3f3ec",
            "peach": "#fbe9df",
            "blue": "#e4eef9",
            "pink": "#f7e5ed",
            "yellow": "#f8f0d8",
            # Unified tokens mirrored from the module-level PALETTE.
            "ink": PALETTE["ink"],
            "line": PALETTE["line"],
            "danger": PALETTE["danger"],
            "badge_active": PALETTE["badge_active"],
            "badge_optional": PALETTE["badge_optional"],
            "badge_unavailable": PALETTE["badge_unavailable"],
            "badge_reserved": PALETTE["badge_reserved"],
        }
        shell = tk.Frame(self, background=palette["bg"])
        shell.pack(fill="both", expand=True)

        header = tk.Frame(shell, background="#675c86", padx=24, pady=15)
        header.pack(fill="x")
        brand = tk.Frame(header, background="#675c86")
        brand.pack(side="left", fill="x", expand=True)
        tk.Label(
            brand,
            text="E3-miu-GNN",
            background="#675c86",
            foreground="#fffdfd",
            font=("TkDefaultFont", 19, "bold"),
        ).pack(anchor="w")
        tk.Label(
            brand,
            text="L1 local chemistry  /  L2 electrostatic response  /  L3 spin Hamiltonian",
            background="#675c86",
            foreground="#ebe4fa",
            font=("TkDefaultFont", 10),
        ).pack(anchor="w", pady=(2, 0))
        header_state = tk.Frame(header, background="#675c86")
        header_state.pack(side="right")
        tk.Label(
            header_state,
            textvariable=self._run_status_var,
            background="#675c86",
            foreground="#fffdfd",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="e")
        tk.Label(
            header_state,
            textvariable=self._progress_text_var,
            background="#675c86",
            foreground="#ebe4fa",
            font=("TkDefaultFont", 9),
        ).pack(anchor="e", pady=(3, 0))

        body = tk.PanedWindow(
            shell,
            orient="horizontal",
            sashwidth=8,
            sashrelief="flat",
            background=palette["bg"],
            borderwidth=0,
            relief="flat",
        )
        body.pack(fill="both", expand=True, padx=16, pady=16)
        settings_panel = tk.Frame(body, background=palette["bg"], width=560)
        dashboard_panel = tk.Frame(body, background=palette["bg"], width=860)
        body.add(settings_panel, minsize=480, stretch="always")
        body.add(dashboard_panel, minsize=590, stretch="always")
        self._settings_paned = body

        utility = tk.Frame(settings_panel, background=palette["bg"])
        utility.pack(fill="x", pady=(0, 10))
        for text_value, command, fill in (
            ("Import", self._import_config, palette["blue"]),
            ("Export", self._export_config, palette["mint"]),
            ("Save Default", self._save_default_config, palette["yellow"]),
            ("Factory Reset", self._reset_factory_config, palette["pink"]),
        ):
            _MacaronButton(
                utility,
                text=text_value,
                command=command,
                width=100 if " " in text_value else 82,
                background=palette["bg"],
                fill=fill,
                hover_fill=palette["lavender"],
                selected_fill=palette["lavender_strong"],
            ).pack(side="left", padx=(0, 7))

        nav = tk.Frame(settings_panel, background=palette["bg"])
        nav.pack(fill="x", pady=(0, 10))
        page_host = tk.Frame(settings_panel, background=palette["bg"])
        page_host.pack(fill="both", expand=True)
        self._settings_pages: Dict[str, tk.Frame] = {}
        self._settings_nav_buttons: Dict[str, _MacaronButton] = {}
        page_specs = [
            ("Data", palette["blue"]),
            ("Training", palette["mint"]),
            ("Losses", palette["peach"]),
            ("Physics", palette["pink"]),
            ("Search", palette["yellow"]),
        ]
        for index, (name, fill) in enumerate(page_specs):
            nav.columnconfigure(index, weight=1, uniform="nav")
            button = _MacaronButton(
                nav,
                text=name,
                command=lambda page=name: self._show_settings_page(page),
                width=90,
                background=palette["bg"],
                fill=fill,
                hover_fill=palette["lavender"],
                selected_fill=palette["lavender_strong"],
            )
            button.grid(
                row=0,
                column=index,
                sticky="ew",
                padx=(0 if index == 0 else 3, 0 if index == 4 else 3),
            )
            self._settings_nav_buttons[name] = button
            page = tk.Frame(page_host, background=palette["bg"])
            page.grid(row=0, column=0, sticky="nsew")
            self._settings_pages[name] = page
        page_host.rowconfigure(0, weight=1)
        page_host.columnconfigure(0, weight=1)

        data_root = self._make_page_scroll(self._settings_pages["Data"], palette["bg"])
        data_card = self._make_settings_card(
            data_root,
            "1   Inputs and output", _FILE_TIP,
            palette["blue"],
            palette,
        )
        self._data_root = data_root
        def file_group(parent, spec):
            self._build_file_field_grid(parent, [(title, getattr(self, LEGACY_TK_VARIABLES[key]),
                                        "save" if kind == "save" else "open") for key,title,kind in spec], palette)
        file_group(data_card, _DESKTOP_PATHS[:3])
        self._separate_panel = tk.Frame(data_card,background=palette["blue"])
        file_group(self._separate_panel, _DESKTOP_PATHS[3:])
        self._separate_toggle = ttk.Button(data_card, text="Show separate inputs",command=self._toggle_inputs)
        self._separate_toggle.pack(fill="x", pady=(0,6))
        row = self._data_actions = tk.Frame(data_card, background=palette["blue"])
        row.pack(fill="x")
        for title, action in (("Review run", self._review_run), ("Optical settings", self._open_optical),
                              ("Predict spectra…", self._predict_spectra)):
            ttk.Button(row, text=title, command=action).pack(side="left", fill="x", expand=True)
        self._flow_hint = tk.StringVar(value="Choose data, set the stage and review the run before starting.")
        tk.Label(data_card,textvariable=self._flow_hint, background=palette["blue"], foreground=palette["text"],
                 wraplength=450, justify="left").pack(anchor="w", fill="x", pady=(8,0))

        socket_card = self._make_settings_card(
            data_root,
            "Physics modules", _MODULE_TIP,
            palette["lavender"],
            palette,
        )
        self.socket_panel = TkDynamicSocketPanel(
            socket_card, self._gui_registry, palette, on_change=self._on_socket_panel_changed
        )
        self.socket_panel.prepare.configure(command=lambda:_prep_toggle(self))
        _refresh_ipa_status(self,{})
        self.socket_panel.pack(fill="x", expand=True)
        # Seed the switches from the router, not from widget defaults, so the
        # panel shows exactly what a run would use before any dataset scan.
        self.socket_panel.apply_states(self._gui_controller.resolve())

        training_root = self._make_page_scroll(self._settings_pages["Training"], palette["bg"])
        train_card = self._make_settings_card(
            training_root,
            "2   Training budget and backbone", "Set the stage, optimizer and compute device.",
            palette["mint"],
            palette,
        )
        self._build_field_grid(train_card, _tk_form(self, _desktop_training_fields()))
        for key, label in (("stream_hdf5","Stream HDF5 batches"),("cache_neighbor_graphs","Disk graph cache")):
            ttk.Checkbutton(train_card, text=label, variable=getattr(self, LEGACY_TK_VARIABLES[key])).pack(anchor="w")
        ttk.Checkbutton(
            train_card, text="Fit HDF5 energy references",
            variable=self.var_fit_energy_reference_offsets,
        ).pack(anchor="w", pady=(0, 7))
        ttk.Checkbutton(
            train_card, text="Balance force and stress labels",
            variable=self.var_balance_force_stress_batches,
        ).pack(anchor="w", pady=(0, 7))
        tk.Label(
            train_card,
            textvariable=self._model_size_text_var,
            background=palette["mint"],
            foreground=palette["muted"],
            font=("TkDefaultFont", 9, "bold"),
            justify="left",
            anchor="w",
            wraplength=490,
        ).pack(fill="x", pady=(2, 7))
        train_toggles = tk.Frame(train_card, background=palette["mint"])
        train_toggles.pack(fill="x", pady=(4, 0))
        _MacaronToggle(
            train_toggles,
            text="SevenNet export",
            variable=self.var_export_sevennet,
            width=142,
            background=palette["mint"],
            fill="#f8fcfa",
            hover_fill="#d7ebe2",
            selected_fill="#73b99a",
        ).pack(side="left", padx=(0, 8))
        _MacaronToggle(
            train_toggles,
            text="Epoch files",
            variable=self.var_save_epoch_artifacts,
            width=118,
            background=palette["mint"],
            fill="#f8fcfa",
            hover_fill="#d7ebe2",
            selected_fill="#73b99a",
        ).pack(side="left", padx=(0, 8))
        _MacaronToggle(
            train_toggles,
            text="Plots",
            variable=self.var_save_epoch_plots,
            width=88,
            background=palette["mint"],
            fill="#f8fcfa",
            hover_fill="#d7ebe2",
            selected_fill="#73b99a",
        ).pack(side="left")
        for title, help_text, fields in _desktop_advanced_fields():
            section = self._make_settings_card(training_root, title, help_text, palette["mint"], palette)
            self._build_field_grid(section, _tk_form(self, fields))
        cascade_card = self._make_settings_card(
            training_root,
            "Joint and Full Chain", _JOINT_TIP,
            palette["lavender"],
            palette,
        )
        self._build_field_grid(cascade_card, _tk_form(self, _desktop_joint_fields()))

        losses_root = self._make_page_scroll(self._settings_pages["Losses"], palette["bg"])
        losses_card = self._make_settings_card(
            losses_root,
            "Multi-Task Loss Weights",
            "Zero disables a target; only active targets enter AutoSearch.",
            palette["peach"],
            palette,
        )
        self._build_field_grid(
            losses_card,
            [
                *((label, self._tk_gui_variable(key), "entry", None) for key, label in _GUI_LOSS_FIELDS),
                ("WALoss orbital energies", self.var_waloss_diagonal_weight, "entry", None),
                ("WALoss orbital couplings", self.var_waloss_off_diagonal_weight, "entry", None),
            ],
        )

        physics_root = self._make_page_scroll(self._settings_pages["Physics"], palette["bg"])
        flags_card = self._make_settings_card(
            physics_root,
            "Architecture Switches",
            "Socket switches share the state shown on the Data page.",
            palette["pink"],
            palette,
        )
        self._architecture_toggles = self._build_toggle_grid(
            flags_card,
            [
                ("e3mu_use_parity", "Reflection parity", self.var_e3mu_use_parity),
                ("e3mu_use_l3", "L=3 tensor", self.var_e3mu_use_l3),
                (
                    "enable_continuous_chem",
                    "Continuous chemistry",
                    self.var_enable_continuous_chem,
                ),
                ("enable_qeq", "QEq", self.var_enable_qeq),
                ("enable_pme", "PME / Ewald", self.var_enable_pme),
                ("enable_deq", "DEQ polarization", self.var_enable_deq),
                ("enable_d4", "D4 dispersion", self.var_enable_d4),
                ("enable_spin", "Spin J / Di / DMI", self.var_enable_spin),
                ("enable_film", "FiLM coupling", self.var_enable_film),
                ("enable_dmi", "DMI term", self.var_enable_dmi),
                ("enable_waloss", "Electronic WALoss head", self.var_enable_waloss),
                *((key, PARAMETER_INFO[key].title, variable)
                  for key, variable in self._tk_socket_mirror_vars.items()),
            ],
        )
        tk.Label(
            flags_card,
            textvariable=self._dataset_capability_text_var,
            background=palette["pink"],
            foreground=palette["muted"],
            font=("TkDefaultFont", 8),
            justify="left",
            anchor="w",
            wraplength=490,
        ).pack(fill="x", pady=(9, 0))
        radial_field = self._make_labeled_field(
            flags_card,
            "Radial basis family",
            self.var_rbf_type,
            "combo",
            ["gaussian", "trainable_gaussian", "bessel"],
            palette["pink"],
        )
        radial_field.pack(fill="x", pady=(10, 0))
        solver_card = self._make_settings_card(
            physics_root,
            "Physics Solver Parameters",
            "Long-range, stability, convergence, dispersion, spin, and coupling controls.",
            palette["lavender"],
            palette,
        )
        self._build_field_grid(
            solver_card,
            [
                ("QEq smearing", self.var_qeq_smearing, "entry", None),
                ("Hardness minimum", self.var_qeq_hardness_min, "entry", None),
                ("PME smearing", self.var_qeq_pme_smearing, "entry", None),
                ("PME wavelength", self.var_qeq_pme_lr_wavelength, "entry", None),
                ("QEq stability floor", self.var_qeq_stability_floor, "entry", None),
                ("DEQ max iterations", self.var_deq_max_iter, "entry", None),
                ("DEQ tolerance", self.var_deq_tol, "entry", None),
                ("DEQ damping", self.var_deq_damping, "entry", None),
                ("DEQ alpha max", self.var_deq_alpha_max, "entry", None),
                ("D4 functional", self.var_d4_functional, "entry", None),
                ("Spin cutoff", self.var_spin_cutoff, "entry", None),
                ("Aligned orbital dimension", self.var_waloss_dim, "entry", None),
                ("Coupling iterations", self.var_coupling_iterations, "entry", None),
                ("Coupling tolerance", self.var_coupling_tol, "entry", None),
            ],
        )
        search_root = self._make_page_scroll(self._settings_pages["Search"], palette["bg"])
        search_card = self._make_settings_card(
            search_root,
            "AutoSearch",
            "Candidates are ranked with normalized multi-task validation MAE.",
            palette["yellow"],
            palette,
        )
        self._build_field_grid(
            search_card,
            [
                ("Search level", self.var_auto_level, "combo", [
                    "0: Disabled", "1: Loss Weights", "2: All Hyperparams",
                    "3: HP + JFT", "4: HP + JFT + Architecture",
                ]),
                ("Trials", self.var_auto_trials, "entry", None),
                ("Trial epochs", self.var_auto_trial_epochs, "entry", None),
                ("Sample %", self.var_auto_subset, "entry", None),
            ],
        )
        auto_actions = tk.Frame(search_card, background=palette["yellow"])
        auto_actions.pack(fill="x", pady=(4, 0))
        auto_run_button = _MacaronButton(
            auto_actions,
            text="Run AutoSearch",
            command=self._run_auto_search,
            width=150,
            background=palette["yellow"],
            fill=palette["lavender_strong"],
            hover_fill="#8973ca",
            selected_fill="#7962ba",
            foreground="#ffffff",
        )
        auto_run_button.pack(side="left", padx=(0, 8))
        self._training_buttons.append(auto_run_button)
        self._auto_apply_button = _MacaronButton(
            auto_actions,
            text="Apply Best",
            command=self._apply_saved_auto_best,
            width=126,
            background=palette["yellow"],
            fill="#f3e5bd",
            hover_fill="#ead59a",
            selected_fill="#cfaa53",
            foreground=palette["text"],
        )
        self._auto_apply_button.pack(side="left")
        self._auto_apply_button.set_enabled(False, "Run AutoSearch first")
        tk.Label(
            search_card,
            textvariable=self._auto_best_text_var,
            background=palette["yellow"],
            foreground=palette["muted"],
            font=("TkDefaultFont", 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=490,
        ).pack(fill="x", pady=(8, 0))
        table_card = self._make_settings_card(
            search_root,
            "Search Trials",
            "Best and most recent values update as trials finish.",
            palette["surface"],
            palette,
        )
        columns = ("parameter", "best", "tried", "status")
        self._auto_tree = ttk.Treeview(table_card, columns=columns, show="headings", height=10)
        for name, title, width in (
            ("parameter", "Parameter", 170),
            ("best", "Best", 90),
            ("tried", "Last", 90),
            ("status", "Status", 70),
        ):
            self._auto_tree.heading(name, text=title)
            self._auto_tree.column(name, width=width, anchor="w" if name == "parameter" else "center")
        tree_scroll = ttk.Scrollbar(table_card, orient="vertical", command=self._auto_tree.yview)
        self._auto_tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")
        self._auto_tree.pack(side="left", fill="both", expand=True)
        self.var_auto_level.trace_add(
            "write",
            lambda *_args: self._reset_auto_tree(int(self.var_auto_level.get()[0])),
        )

        self._show_settings_page("Data")
        self._build_dashboard(dashboard_panel, palette)

    def _build_dashboard(
        self, parent: Any, palette: Optional[Dict[str, str]] = None
    ) -> None:
        """Build the persistent training controls, live plots, and log surface."""
        palette = palette or {
            "bg": "#f7f4fa",
            "surface": "#fffdfd",
            "text": "#3d3a50",
            "muted": "#777287",
            "lavender": "#eee9f8",
            "lavender_strong": "#9b87d8",
            "mint": "#e3f3ec",
            "peach": "#fbe9df",
            "blue": "#e4eef9",
            "pink": "#f7e5ed",
            "yellow": "#f8f0d8",
        }
        control_surface = _RoundedCard(
            parent,
            fill=palette["surface"],
            background=palette["bg"],
            radius=21,
            padding=13,
            shadow="#e8e2ec",
        )
        control_surface.pack(fill="x", pady=(0, 10))
        control_card = control_surface.body
        controls = tk.Frame(control_card, background=palette["surface"])
        controls.pack(fill="x")
        control_buttons = [
            ("Mixed Joint", lambda: self._start("joint"), palette["lavender_strong"], "#ffffff", 118),
            ("Base", lambda: self._start("base"), palette["mint"], palette["text"], 70),
            ("Response", lambda: self._start("response"), palette["blue"], palette["text"], 96),
            ("Full Chain", self._run_full_chain, palette["peach"], palette["text"], 98),
            ("Artifacts", self._open_artifacts, palette["yellow"], palette["text"], 86),
        ]
        for text_value, command, fill, foreground, width in control_buttons:
            button = _MacaronButton(
                controls,
                text=text_value,
                command=command,
                width=width,
                height=37,
                background=palette["surface"],
                fill=fill,
                hover_fill=palette["lavender"],
                selected_fill=palette["lavender_strong"],
                foreground=foreground,
            )
            button.pack(side="left", padx=(0, 7))
            button.stage_key = {"Mixed Joint":"joint","Base":"base","Response":"response",
                                "Full Chain":"full_chain"}.get(text_value)
            self._training_buttons.append(button)
        _MacaronButton(
            controls,
            text="Stop",
            command=self._stop_fn,
            width=70,
            height=37,
            background=palette["surface"],
            fill=palette["pink"],
            hover_fill="#efd2dd",
            selected_fill="#c86b7c",
            foreground="#a4495d",
        ).pack(side="right")
        self.progress = ttk.Progressbar(
            control_card, mode="determinate", style="Accent.Horizontal.TProgressbar"
        )
        self.progress.pack(fill="x", pady=(12, 0))

        metrics = tk.Frame(parent, background=palette["bg"])
        metrics.pack(fill="x", pady=(0, 10))
        metrics.columnconfigure((0, 1, 2), weight=1, uniform="metric")
        metric_specs = [
            ("STATE", self._run_status_var, palette["mint"]),
            ("PROGRESS", self._epoch_status_var, palette["blue"]),
            ("NORMALIZED VALIDATION", self._score_status_var, palette["peach"]),
        ]
        for column, (label, variable, fill) in enumerate(metric_specs):
            card_surface = _RoundedCard(
                metrics,
                fill=fill,
                background=palette["bg"],
                radius=18,
                padding=12,
                shadow="#e8e2ec",
                height=78,
            )
            card_surface.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 5, 0 if column == 2 else 5),
            )
            tk.Label(
                card_surface.body,
                text=label,
                background=fill,
                foreground=palette["muted"],
                font=("TkDefaultFont", 8, "bold"),
            ).pack(anchor="w")
            tk.Label(
                card_surface.body,
                textvariable=variable,
                background=fill,
                foreground=palette["text"],
                font=("TkDefaultFont", 13, "bold"),
            ).pack(anchor="w", pady=(4, 0))

        notebook = ttk.Notebook(parent)
        notebook.pack(fill="both", expand=True)
        live_tab = ttk.Frame(notebook, style="Surface.TFrame", padding=10)
        log_tab = ttk.Frame(notebook, style="Surface.TFrame", padding=10)
        notebook.add(live_tab, text="Live Analysis")
        notebook.add(log_tab, text="Training Log")

        live_toolbar = ttk.Frame(live_tab, style="Card.TFrame")
        live_toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(live_toolbar, text="View", style="Card.TLabel").pack(side="left")
        live_view = ttk.Combobox(
            live_toolbar,
            textvariable=self.var_live_plot,
            values=["Regression", "MAE History", "Physics Residuals"],
            state="readonly",
            width=20,
        )
        live_view.pack(side="left", padx=(7, 0))
        live_view.bind("<<ComboboxSelected>>", lambda _e: self._render_live_dashboard())
        ttk.Label(
            live_toolbar,
            text="Updates after each validation epoch",
            style="Muted.Card.TLabel",
        ).pack(side="right")

        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            self._live_figure = Figure(figsize=(11.0, 5.8), dpi=100, facecolor="#ffffff")
            self._live_canvas = FigureCanvasTkAgg(self._live_figure, master=live_tab)
            canvas_widget = self._live_canvas.get_tk_widget()
            canvas_widget.configure(background="#ffffff", highlightthickness=0)
            canvas_widget.pack(fill="both", expand=True)
            self._render_live_dashboard()
        except Exception as exc:
            self._live_figure = None
            self._live_canvas = None
            ttk.Label(
                live_tab,
                text=f"Live charts unavailable: {exc}",
                style="Muted.Card.TLabel",
            ).pack(expand=True)

        log_container = ttk.Frame(log_tab, style="Card.TFrame")
        log_container.pack(fill="both", expand=True)
        self.log_widget = tk.Text(
            log_container,
            height=10,
            wrap="word",
            relief="flat",
            borderwidth=0,
            background="#101827",
            foreground="#d8e2f0",
            insertbackground="#ffffff",
            selectbackground="#315c9f",
            padx=12,
            pady=10,
        )
        log_scroll = ttk.Scrollbar(log_container, orient="vertical", command=self.log_widget.yview)
        self.log_widget.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.log_widget.pack(side="left", fill="both", expand=True)
        self.logger = GuiLogger(self.log_widget)

    @staticmethod
    def _finite_history_values(history: Sequence[Dict[str, Any]], key: str) -> Tuple[List[int], List[float]]:
        epochs: List[int] = []
        values: List[float] = []
        for item in history:
            value = item.get(key)
            if value is None:
                continue
            number = float(value)
            if not math.isfinite(number):
                continue
            epochs.append(int(item.get("epoch", len(epochs) + 1)))
            values.append(number)
        return epochs, values

    def _style_live_axis(self, axis: Any, title: str, ylabel: str = "") -> None:
        axis.set_facecolor("#ffffff")
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#172033", pad=10)
        axis.set_xlabel("Epoch", color="#667085", fontsize=9)
        if ylabel:
            axis.set_ylabel(ylabel, color="#667085", fontsize=9)
        axis.grid(True, color="#e7ebf1", linewidth=0.8, alpha=0.9)
        axis.tick_params(colors="#667085", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#d8dee9")

    def _render_live_dashboard(self) -> None:
        """Redraw the selected analysis view from in-memory epoch metrics."""
        if self._live_figure is None or self._live_canvas is None:
            return
        figure = self._live_figure
        figure.clear()
        view = str(self.var_live_plot.get() or "Regression")
        if view == "Multi-Task":
            view = "MAE History"
        history = list(self._live_metric_history)

        if not history:
            _analysis_idle_figure(figure)
            self._live_canvas.draw_idle()
            return

        if view == "Regression":
            image_path = self._latest_regression_image()
            if image_path is not None:
                axis = figure.add_subplot(111)
                from matplotlib import image as mpl_image
                image_data = mpl_image.imread(str(image_path))
                axis.imshow(image_data)
                axis.set_axis_off()
                axis.set_title(
                    f"Latest validation parity  /  {image_path.name}", loc="left",
                    fontsize=11, fontweight="bold", color="#172033", pad=8,
                )
            else:
                view = "MAE History"

        combined_mae_legend_bottom = 0.0
        if view == "MAE History":
            loss_axis, axis = figure.subplots(
                1, 2, gridspec_kw={"width_ratios": (0.85, 1.35)}
            )
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            group_labels: Dict[str, str] = {}
            for item in history:
                stage_id = str(
                    item.get("stage_id")
                    or item.get("training_mode")
                    or "current"
                )
                grouped.setdefault(stage_id, []).append(item)
                group_labels.setdefault(
                    stage_id,
                    str(item.get("stage_label") or stage_id.replace("_", " ").title()),
                )
            all_loss_values: List[float] = []
            for stage_index, (stage_id, stage_history) in enumerate(grouped.items()):
                stage_label = group_labels[stage_id]
                stage_linestyle = MAE_STAGE_LINESTYLES[
                    stage_index % len(MAE_STAGE_LINESTYLES)
                ]
                for key, split_label, color, alpha in (
                    ("train_loss", "Train", "#667085", 0.76),
                    ("val_loss", "Validation", "#7a5af8", 1.0),
                ):
                    x, y = self._finite_history_values(stage_history, key)
                    if not y:
                        continue
                    all_loss_values.extend(y)
                    loss_axis.plot(
                        x, y, marker="o", markersize=3,
                        linewidth=1.6 if split_label == "Train" else 1.8,
                        linestyle=stage_linestyle, color=color, alpha=alpha,
                        label=split_label if stage_index == 0 else "_nolegend_",
                    )
            loss_axis.set_yscale("linear")
            self._style_live_axis(loss_axis, "Objective by training stage", "Loss")
            if loss_axis.lines:
                loss_axis.legend(frameon=False, fontsize=7)
            else:
                loss_axis.text(
                    0.5, 0.5, "No objective history",
                    ha="center", va="center", color="#667085",
                    transform=loss_axis.transAxes,
                )
            metric_names = _ordered_plottable_mae_metric_names({
                name for item in history for name in _event_all_mae(item)
            })
            metric_handles: Dict[str, Any] = {}
            all_mae_values: List[float] = []
            stage_labels: List[str] = []
            for stage_index, (stage_id, stage_history) in enumerate(grouped.items()):
                stage_label = group_labels[stage_id]
                stage_labels.append(stage_label)
                linestyle = MAE_STAGE_LINESTYLES[
                    stage_index % len(MAE_STAGE_LINESTYLES)
                ]
                for metric_index, name in enumerate(metric_names):
                    x: List[int] = []
                    y: List[float] = []
                    for item in stage_history:
                        value = _event_all_mae(item).get(name)
                        if value is not None and math.isfinite(float(value)):
                            x.append(int(item.get("epoch", len(x) + 1)))
                            unit = item.get("metric_units", {}).get(name)
                            scale = 1. if unit == "dimensionless (mixed ranks)" else _resolve_validation_mae_scale(name)
                            y.append(float(value) / scale)
                    if not y:
                        continue
                    all_mae_values.extend(y)
                    line = axis.plot(
                        x, y, marker="o", markersize=3, linewidth=1.7,
                        linestyle=linestyle,
                        color=MAE_PLOT_COLORS[metric_index % len(MAE_PLOT_COLORS)],
                    )[0]
                    metric_handles.setdefault(name, line)
            _set_combined_mae_axis_scale(axis, all_mae_values)
            self._style_live_axis(
                axis,
                "Validation MAE by training stage",
                "MAE / task scale (dimensionless)",
            )
            if metric_handles:
                combined_mae_legend_bottom = _add_combined_mae_legends(
                    axis, metric_handles, stage_labels, normalized=True
                )
            else:
                axis.text(
                    0.5, 0.5, "No labeled validation data",
                    ha="center", va="center", color="#667085",
                    transform=axis.transAxes,
                )

        elif view == "Physics Residuals":
            names = sorted({
                name for item in history for name in item.get("physics_residual_max", {})
            })
            axis = figure.add_subplot(111)
            palette = ["#159570", "#3167e3", "#e4872b", "#7a5af8", "#d14f69"]
            for index, name in enumerate(names):
                x: List[int] = []
                y: List[float] = []
                for item in history:
                    value = item.get("physics_residual_max", {}).get(name)
                    if value is not None and math.isfinite(float(value)):
                        x.append(int(item["epoch"]))
                        y.append(max(float(value), 1e-16))
                if y:
                    axis.semilogy(x, y, marker="o", markersize=3, linewidth=1.6,
                                  label=name, color=palette[index % len(palette)])
            self._style_live_axis(axis, "Physics solver diagnostics", "Validation maximum")
            if axis.lines:
                axis.legend(frameon=False, fontsize=8, ncol=min(3, max(1, len(names))))
            else:
                axis.text(0.5, 0.5, "No iterative physics solver is active", ha="center", va="center",
                          color="#667085", transform=axis.transAxes)

        if combined_mae_legend_bottom:
            figure.tight_layout(
                pad=1.1,
                rect=(0.0, combined_mae_legend_bottom, 1.0, 1.0),
            )
        else:
            figure.tight_layout(pad=1.5)
        self._live_canvas.draw_idle()

    def _latest_regression_image(self) -> Optional[Path]:
        artifact_dir = self._live_artifact_dir or self._artifact_dir_for_checkpoint(
            self.var_out_ckpt.get()
        )
        plots_dir = artifact_dir / "plots"
        candidates = sorted(plots_dir.glob("regression_full_epoch_*.png"))
        return candidates[-1] if candidates else None

    def _reset_live_dashboard(self, checkpoint_value: Optional[str] = None) -> None:
        self._live_metric_history.clear()
        self._live_artifact_dir = self._artifact_dir_for_checkpoint(
            checkpoint_value or self.var_out_ckpt.get()
        )
        self._run_status_var.set("Preparing")
        self._epoch_status_var.set("Epoch 0 / --")
        self._score_status_var.set("Score --")
        self._render_live_dashboard()

    def _consume_metric_event(self, event: Dict[str, Any]) -> None:
        self._live_metric_history.append(dict(event))
        artifact_value = event.get("artifact_dir")
        if artifact_value:
            self._live_artifact_dir = Path(str(artifact_value))
        epoch = int(event.get("epoch", 0))
        epochs = int(event.get("epochs", 0))
        score = float(event.get("validation_score", float("nan")))
        self._run_status_var.set("Training")
        self._epoch_status_var.set(f"Epoch {epoch} / {epochs}")
        self._score_status_var.set(
            f"Score {score:.4g}" if math.isfinite(score) else "Score --"
        )
        self._render_live_dashboard()

    def _set_training_running(self, running: bool) -> None:
        self._training_running = bool(running)
        allowed = _desktop_modes(getattr(self, "_dataset_manifest", None), self._selected_dataset_fields())
        for button in self._training_buttons:
            stage = getattr(button, "stage_key", None)
            if stage is None:
                button.set_enabled(not self._training_running)
            else:
                button.set_enabled(not (self._training_running or self._dataset_scan_pending or self._dataset_scan_error)
                                   and allowed[stage], _STAGE_HELP[stage] if allowed[stage] else
                                   "Choose data with training labels for this stage.")
        if self._auto_apply_button is not None:
            self._auto_apply_button.set_enabled(
                bool(self._auto_best_params) and not self._training_running,
                "Training is running" if self._training_running else "Run AutoSearch first",
            )

    def _fmt_eta(self, eta_s: float) -> str:
        if not math.isfinite(eta_s) or eta_s < 0:
            return "ETA ?"
        m, s = divmod(int(round(eta_s)), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"ETA {h:d}:{m:02d}:{s:02d}"
        return f"ETA {m:02d}:{s:02d}"

    def _stop_fn(self):
        self._stop = True
        self._run_status_var.set("Stopping")

    def _open_artifacts(self) -> None:
        artifact_dir = self._live_artifact_dir or self._artifact_dir_for_checkpoint(
            self.var_out_ckpt.get()
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(artifact_dir)])
            elif os.name == "nt":
                os.startfile(str(artifact_dir))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(artifact_dir)])
        except Exception as exc:
            messagebox.showerror("Open Artifacts", f"Could not open {artifact_dir}: {exc}")

    def _build_gui_model_config(self) -> ModelConfig:
        return _desktop_model(self._merged_gui_values(), self._dataset_capability, self._imported_train_payload.get("model"))

    def _gui_common_train_kwargs(self):
        return self._gui_train_kwargs_for_mode("joint")

    def _tk_active_socket_ids(self):
        return self._gui_controller.active_socket_ids()

    def _gui_train_kwargs_for_mode(self, mode):
        return _desktop_train_kwargs(self._gui_controller, self._merged_gui_values(), self._dataset_capability,
                                     self._imported_train_payload, mode)

    def _validate_gui_data_paths(self, mode: str) -> None:
        if self._dataset_scan_pending:
            raise ValueError("Dataset capability scan is still running; wait a moment and retry.")
        if self._dataset_scan_error:
            raise ValueError(
                f"Dataset capability scan failed: {self._dataset_scan_error}. "
                "Correct the selected data path before training."
            )
        if self._dataset_signature != self._current_dataset_signature():
            self._schedule_dataset_capability_scan()
            raise ValueError("Data changed on disk. Wait for the new label scan and review the updated weights.")
        if self.var_dataset.get().strip():
            return
        if mode in ("base", "joint") and not self.var_static.get().strip():
            raise ValueError("Select a canonical HDF5 dataset or a legacy static extXYZ dataset.")
        if mode in ("response", "joint") and not self.var_response.get().strip():
            raise ValueError("Select a canonical HDF5 dataset or a legacy response extXYZ dataset.")

    def _start(self, mode):
        self._stop = False
        if mode == "response" and not self.var_base_ckpt.get().strip():
            answer = messagebox.askyesnocancel(
                "No Base Checkpoint",
                "No base checkpoint selected.\n\n"
                "Run Base training first, then Response automatically?\n\n"
                "  Yes — chain: Base → Response (recommended)\n"
                "  No  — run Response directly from scratch\n"
                "  Cancel — do not start",
            )
            if answer is None:
                return
            if answer:
                # Offer the built-in two-step chain when no Base checkpoint is selected.
                self._run_chained()
                return
            self.logger.log(
                f"[{_now()}] No Base checkpoint: starting Response directly "
                "from scratch at user request; Layer 1 will remain frozen."
            )
        try:
            self._validate_gui_data_paths(mode)
            self.var_training_stage.set(mode)
            cfg = TrainConfig(
                mode=mode,
                base_ckpt=self.var_base_ckpt.get(), out_ckpt=self.var_out_ckpt.get(),
                epochs=int(self.var_epochs.get()), lr=float(self.var_lr.get()),
                **self._gui_train_kwargs_for_mode(mode),
            )
        except (ValueError, RuntimeError) as e:
            return messagebox.showerror("Error", str(e))

        self._reset_live_dashboard(cfg.out_ckpt)
        self._set_training_running(True)

        def run():
            try:
                train_dual_layer(cfg, self.logger.log, lambda d: self._progress_q.put(d), lambda: self._stop)
                self._progress_q.put({"type": "run_complete", "stopped": bool(self._stop)})
            except Exception as e:
                self._progress_q.put({"type": "run_error", "message": str(e)})
                self.logger.log(f"Error: {e}\n{traceback.format_exc()}")
        threading.Thread(target=run, daemon=True).start()

    def _run_chained(self):
        """Run Base training first, then Response training in the same worker thread."""
        try:
            self._validate_gui_data_paths("joint")
            out_ckpt = self.var_out_ckpt.get()
            # Save the Base checkpoint separately so the final output stays reserved for Response.
            base_out = str(Path(out_ckpt).with_name(Path(out_ckpt).stem + "_base.pt"))
            cfg_base = TrainConfig(
                mode="base", out_ckpt=base_out,
                epochs=int(self.var_epochs.get()), lr=float(self.var_lr.get()),
                **self._gui_train_kwargs_for_mode("base"),
            )
            cfg_resp = TrainConfig(
                mode="response", base_ckpt=base_out, out_ckpt=out_ckpt,
                epochs=int(self.var_epochs.get()), lr=float(self.var_lr.get()),
                **self._gui_train_kwargs_for_mode("response"),
            )
        except (ValueError, RuntimeError) as e:
            messagebox.showerror("Error", str(e))
            return

        self._reset_live_dashboard(base_out)
        self._set_training_running(True)

        def run():
            try:
                self.logger.log(f"[{_now()}] === Chain step 1/2: Training Base model → {base_out} ===")
                train_dual_layer(cfg_base, self.logger.log, lambda d: self._progress_q.put(d), lambda: self._stop)
                if self._stop:
                    self.logger.log(f"[{_now()}] Chain aborted after Base step.")
                    self._progress_q.put({"type": "run_complete", "stopped": True})
                    return
                self.logger.log(f"[{_now()}] === Chain step 2/2: Training Response model (base={base_out}) → {out_ckpt} ===")
                # Reflect the generated base checkpoint back into the GUI.
                self._progress_q.put({"type": "base_checkpoint", "path": base_out})
                train_dual_layer(cfg_resp, self.logger.log, lambda d: self._progress_q.put(d), lambda: self._stop)
                self.logger.log(f"[{_now()}] === Chain complete. Final model: {out_ckpt} ===")
                self._progress_q.put({"type": "run_complete", "stopped": bool(self._stop)})
            except Exception as e:
                self._progress_q.put({"type": "run_error", "message": str(e)})
                self.logger.log(f"Error: {e}\n{traceback.format_exc()}")
        threading.Thread(target=run, daemon=True).start()

    def _run_full_chain(self):
        """Run the full cascade: Base -> Response -> Joint fine-tuning stages."""
        self._stop = False
        try:
            lr        = float(self.var_lr.get())
            epochs    = int(self.var_epochs.get())
            n_stages  = max(1, int(self.var_joint_stages.get()))
            lr_r_sc   = float(self.var_lr_response_scale.get())
            warmup    = int(self.var_warmup_epochs.get())
            w_mu_f    = float(self.var_w_dipole_final.get())
            w_al_f    = float(self.var_w_alpha_final.get())
            out_ckpt  = self.var_out_ckpt.get()
            initial_checkpoint = self.var_base_ckpt.get().strip()
            if initial_checkpoint and not Path(initial_checkpoint).expanduser().is_file():
                raise FileNotFoundError(initial_checkpoint)

            self._validate_gui_data_paths("joint")
            self.var_training_stage.set("full_chain")
            stem = Path(out_ckpt).stem
            par  = Path(out_ckpt).parent
            base_out = str(par / f"{stem}_base.pt")
            resp_out = str(par / f"{stem}_resp.pt")

            cfg_base = TrainConfig(
                mode="base", base_ckpt=initial_checkpoint,
                out_ckpt=base_out, epochs=epochs, lr=lr,
                **self._gui_train_kwargs_for_mode("base"),
            )
            cfg_resp = TrainConfig(
                mode="response", out_ckpt=resp_out, base_ckpt=base_out,
                epochs=epochs, lr=lr, **self._gui_train_kwargs_for_mode("response"),
            )

            # Build the joint fine-tuning stages with geometrically decaying learning rates.
            joint_cfgs = []
            prev = resp_out
            for i in range(n_stages):
                j_lr     = lr * (0.2 ** (i + 1))           # lr/5, lr/25, ...
                j_epochs = max(2, epochs // (4 * (2 ** i))) # N/4, N/8, N/16, ...
                is_last  = (i == n_stages - 1)
                j_out    = out_ckpt if is_last else str(par / f"{stem}_jft{i+1}.pt")
                joint_common = self._gui_train_kwargs_for_mode("joint")
                joint_common["lr_scheduler"] = "cosine"
                joint_cfgs.append(TrainConfig(
                    mode="joint", base_ckpt=prev, out_ckpt=j_out,
                    epochs=j_epochs, lr=j_lr,
                    lr_response=j_lr * lr_r_sc,
                    warmup_freeze_epochs=warmup,
                    w_dipole_final=w_mu_f,
                    w_polarizability_final=w_al_f,
                    **joint_common,
                ))
                prev = j_out

        except (ValueError, RuntimeError) as e:
            messagebox.showerror("Error", str(e))
            return

        total = 2 + n_stages
        self._reset_live_dashboard(base_out)
        self._set_training_running(True)

        def run():
            try:
                _log = self.logger.log
                _pq  = lambda d: self._progress_q.put(d)
                _sf  = lambda: self._stop

                _log(f"[{_now()}] === Full Chain: {total} stages ===")
                _log(
                    f"[{_now()}] Stage 1/{total}: Base "
                    + (
                        f"(pretrained={initial_checkpoint}) "
                        if initial_checkpoint else "(from scratch) "
                    )
                    + f"→ {base_out}"
                )
                train_dual_layer(cfg_base, _log, _pq, _sf)
                if self._stop:
                    self._progress_q.put({"type": "run_complete", "stopped": True})
                    return
                self._progress_q.put({"type": "base_checkpoint", "path": base_out})

                _log(f"[{_now()}] Stage 2/{total}: Response (base={base_out}) → {resp_out}")
                train_dual_layer(cfg_resp, _log, _pq, _sf)
                if self._stop:
                    self._progress_q.put({"type": "run_complete", "stopped": True})
                    return

                for i, j_cfg in enumerate(joint_cfgs):
                    _log(f"[{_now()}] Stage {3+i}/{total}: Joint FT{i+1}  "
                         f"lr={j_cfg.lr:.2e}  lr_ground={_joint_ground_lr(j_cfg):.2e}  "
                         f"lr_response={j_cfg.lr_response:.2e}  "
                         f"epochs={j_cfg.epochs}  warmup={j_cfg.warmup_freeze_epochs} → {j_cfg.out_ckpt}")
                    train_dual_layer(j_cfg, _log, _pq, _sf)
                    if self._stop:
                        self._progress_q.put({"type": "run_complete", "stopped": True})
                        return

                _log(f"[{_now()}] === Full Chain complete. Final: {out_ckpt} ===")
                self._progress_q.put({"type": "run_complete", "stopped": bool(self._stop)})
            except Exception as e:
                self._progress_q.put({"type": "run_error", "message": str(e)})
                self.logger.log(f"Error: {e}\n{traceback.format_exc()}")
        threading.Thread(target=run, daemon=True).start()

    # AutoSearch helpers.

    # Map flat AutoSearch parameter keys to GUI variable names.
    _PARAM_TO_VAR: Dict[str, str] = {
        "w_energy":            "var_we",
        "w_forces":            "var_wf",
        "w_stress":            "var_ws",
        "w_piezoelectric":     "var_w_piezoelectric",
        "w_magnetoelastic":    "var_w_magnetoelastic",
        "force_loss":          "var_force_loss",
        "force_huber_delta":   "var_force_huber_delta",
        "stress_loss":         "var_stress_loss",
        "stress_huber_delta":  "var_stress_huber_delta",
        "w_dipole":            "var_wmu",
        "w_polarizability":    "var_walpha",
        "w_charges":           "var_w_charges",
        "w_atomic_dipoles":    "var_w_atomic_dipoles",
        "w_atomic_polarizability": "var_w_atomic_polarizability",
        "w_c6":                "var_w_c6",
        "w_bec":               "var_w_bec",
        "w_magnetic_moments":  "var_w_magnetic_moments",
        "w_effective_field":   "var_w_effective_field",
        "w_j":                 "var_w_j",
        "w_di":                "var_w_di",
        "w_dmi":               "var_w_dmi",
        "w_waloss":            "var_w_waloss",
        "w_bec_sum_rule":      "var_w_bec_sum_rule",
        "w_coupling_consistency": "var_w_coupling_consistency",
        "label_aware_coupling": "var_label_aware_coupling",
        "lr":                  "var_lr",
        "batch_size":          "var_bs",
        "r_max":               "var_rmax",
        "num_channels":        "var_channels",
        "num_interactions":    "var_interactions",
        "num_radial_basis":    "var_num_radial_basis",
        "field_scale":         "var_field_scale",
        "joint_stages":        "var_joint_stages",
        "lr_ground_scale":     "var_joint_lr_ground_scale",
        "lr_response_scale":   "var_lr_response_scale",
        "warmup_epochs":       "var_warmup_epochs",
        "w_dipole_final":      "var_w_dipole_final",
        "w_alpha_final":       "var_w_alpha_final",
        "e3mu_use_parity":     "var_e3mu_use_parity",
        "e3mu_use_l3":         "var_e3mu_use_l3",
        "rbf_type":            "var_rbf_type",
        "enable_continuous_chem": "var_enable_continuous_chem",
        "chem_aug_prob":       "var_chem_aug_prob",
        "chem_aug_noise_std":  "var_chem_aug_noise_std",
        "chem_aug_mix_max":    "var_chem_aug_mix_max",
        "enable_qeq":          "var_enable_qeq",
        "enable_pme":          "var_enable_pme",
        "enable_deq":          "var_enable_deq",
        "enable_d4":           "var_enable_d4",
        "enable_spin":         "var_enable_spin",
        "enable_film":         "var_enable_film",
        "enable_dmi":          "var_enable_dmi",
        "enable_waloss":       "var_enable_waloss",
        "qeq_smearing":        "var_qeq_smearing",
        "qeq_hardness_min":    "var_qeq_hardness_min",
        "qeq_pme_smearing":    "var_qeq_pme_smearing",
        "qeq_pme_lr_wavelength": "var_qeq_pme_lr_wavelength",
        "qeq_stability_floor": "var_qeq_stability_floor",
        "deq_damping":         "var_deq_damping",
        "deq_max_iter":        "var_deq_max_iter",
        "deq_tol":             "var_deq_tol",
        "deq_alpha_max":       "var_deq_alpha_max",
        "d4_functional":       "var_d4_functional",
        "spin_cutoff":         "var_spin_cutoff",
        "coupling_iterations": "var_coupling_iterations",
        "coupling_tol":        "var_coupling_tol",
    }

    def _reset_auto_tree(self, level: int) -> None:
        """Repopulate the auto-search treeview rows for the given level."""
        if self._auto_tree is None:
            return
        for row in self._auto_tree.get_children():
            self._auto_tree.delete(row)
        if level == 0:
            return
        excluded = self._auto_excluded_params()
        params = [
            name for name in AutoSearchEngine.LEVEL_PARAMS.get(level, [])
            if name not in excluded
        ]
        for p in params:
            # Seed the "best" column with the current GUI value.
            var_name = self._PARAM_TO_VAR.get(p)
            cur_val = ""
            if var_name:
                var = getattr(self, var_name, None)
                if var is not None:
                    try:
                        cur_val = _fmt_p(var.get())
                    except Exception:
                        cur_val = ""
            self._auto_tree.insert("", "end", values=(p, cur_val, "—", "—"))

    def _auto_excluded_params(self) -> set:
        architecture = {
            name: bool(getattr(self, f"var_{name}").get())
            for name in ARCHITECTURE_SWITCH_PARAMETERS
        }
        excluded = architecture_locked_search_exclusions(architecture, self._dataset_capability)
        for key in self._loss_preferences:
            editor = self._field_editors[str(self._tk_gui_variable(key))]
            if editor.instate(["disabled"]):
                excluded.add(key)
        if self._selected_training_mode == "base":
            excluded.update(set(self._loss_preferences) - _GUI_BASE_LOSSES)
        return excluded

    def _apply_auto_params(self, best_params: Dict[str, Any]) -> None:
        """Write the best AutoSearch parameters back into the GUI state."""
        for p, v in best_params.items():
            var_name = self._PARAM_TO_VAR.get(p)
            if not var_name:
                continue
            var = getattr(self, var_name, None)
            if var is None:
                continue
            try:
                var.set(v)
            except Exception:
                try:
                    var.set(str(v))
                except Exception:
                    pass

    def _store_auto_best(
        self, best_params: Dict[str, Any], best_score: float, level: int,
        *, confirmed: bool = True,
    ) -> None:
        if not confirmed:
            self._auto_best_params = {}
            self._auto_best_score = float(best_score)
            self._auto_best_level = int(level)
            self._auto_best_text_var.set(
                "No independently confirmed improvement; the current baseline was retained."
            )
            if self._auto_apply_button is not None:
                self._auto_apply_button.set_enabled(False, "No confirmed improvement")
            return
        self._auto_best_params = dict(best_params)
        self._auto_best_score = float(best_score)
        self._auto_best_level = int(level)
        self._auto_best_text_var.set(
            f"Best result ready: normalized score {best_score:.6g} / "
            f"level {level} / {len(best_params)} values. Review the table, then Apply Best."
        )
        if self._auto_apply_button is not None:
            self._auto_apply_button.set_enabled(not self._training_running)

    def _apply_saved_auto_best(self) -> None:
        if not self._auto_best_params:
            messagebox.showinfo("AutoSearch", "No completed best-parameter result is available.")
            return
        self._apply_auto_params(self._auto_best_params)
        self._reset_auto_tree(self._auto_best_level)
        score_text = (
            f"{self._auto_best_score:.6g}"
            if self._auto_best_score is not None
            else "unknown"
        )
        self._auto_best_text_var.set(
            f"Applied {len(self._auto_best_params)} best values to the GUI "
            f"(normalized score {score_text})."
        )
        self._schedule_model_parameter_estimate()
        self.logger.log(
            f"[{_now()}] Applied AutoSearch best parameters to GUI "
            f"(score={score_text}, level={self._auto_best_level})."
        )

    def _run_auto_search(self) -> None:
        """Launch AutoSearch and retain the winning parameters for explicit apply."""
        self._stop = False
        level_str = self.var_auto_level.get()
        try:
            level = int(level_str[0])
        except (ValueError, IndexError):
            level = 0
        if level == 0:
            messagebox.showinfo("Auto Search", "Level 0 = Disabled.\nSelect level 1–4 to enable search.")
            return

        try:
            n_trials       = max(1, int(self.var_auto_trials.get()))
            trial_epochs   = max(1, int(self.var_auto_trial_epochs.get()))
            _pct           = float(self.var_auto_subset.get())
            if not (0.0 < _pct <= 100.0):
                raise ValueError(f"Sample% must be in (0, 100], got {_pct}")
            subset_frac    = _pct / 100.0
            if not self.var_dataset.get().strip() and not self.var_static.get().strip():
                raise ValueError("Canonical HDF5 or legacy static dataset is required for Auto Search.")
            search_mode = "joint" if self.var_dataset.get().strip() or self.var_response.get().strip() else "base"
            self._validate_gui_data_paths(search_mode)
            base_cfg = TrainConfig(
                mode          = search_mode,
                out_ckpt      = self.var_out_ckpt.get(),
                epochs        = trial_epochs,   # overridden by engine anyway
                lr            = float(self.var_lr.get()),
                **self._gui_train_kwargs_for_mode(search_mode),
            )
            base_cfg.export_sevennet = False
            base_cfg.save_epoch_artifacts = False
            auto_cfg = AutoSearchConfig(
                level=level,
                n_trials=n_trials,
                trial_epochs=trial_epochs,
                subset_fraction=subset_frac,
                excluded_params=tuple(sorted(self._auto_excluded_params())),
                search_space_overrides=dynamic_architecture_search_space(
                    base_cfg.model, self._dataset_capability
                ),
                dataset_capability=dict(self._dataset_capability),
            )
        except (ValueError, RuntimeError) as e:
            messagebox.showerror("Auto Search Error", str(e))
            return

        self._run_status_var.set("AutoSearch")
        self._epoch_status_var.set("Baseline")
        self._score_status_var.set("Score --")
        self._set_training_running(True)
        search_dataset_revision = self._dataset_selection_revision
        self._auto_best_params = {}
        self._auto_best_score = None
        self._auto_best_level = level
        self._auto_best_text_var.set("Search in progress; best values will appear when complete.")
        if self._auto_apply_button is not None:
            self._auto_apply_button.set_enabled(False, "Search is still running")

        # Prepare the temporary checkpoint directory and the result table.
        tmp_dir = str(Path(self.var_out_ckpt.get()).parent / "_auto_trials")
        try:
            Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._set_training_running(False)
            self._run_status_var.set("Error")
            messagebox.showerror("Auto Search Error", f"Cannot create temp dir: {e}")
            return
        self._reset_auto_tree(level)

        def run() -> None:
            try:
                engine = AutoSearchEngine(base_cfg, auto_cfg, tmp_dir)
                best_params, best_loss = engine.run(
                    self.logger.log,
                    lambda d: self._progress_q.put(d),
                    lambda: self._stop,
                )
                if self._stop:
                    self._progress_q.put({"type": "run_complete", "stopped": True})
                    return
                self.logger.log(
                    f"[{_now()}] === Auto Search complete. "
                    f"Best normalized score={best_loss:.4f}  Level={level} ==="
                )
                applicable_params = {
                    name: best_params[name]
                    for name in engine._params
                    if name in best_params
                }
                self._progress_q.put({
                    "type": "auto_complete",
                    "params": applicable_params,
                    "score": float(best_loss),
                    "level": level,
                    "dataset_revision": search_dataset_revision,
                    "confirmed": bool(
                        dict(engine.last_report.get("confirmation", {})).get("confirmed", False)
                    ),
                })
                self._progress_q.put({"type": "run_complete", "stopped": bool(self._stop)})
            except Exception as e:
                self._progress_q.put({"type": "run_error", "message": str(e)})
                self.logger.log(f"Auto Search Error: {e}\n{traceback.format_exc()}")

        threading.Thread(target=run, daemon=True).start()

    def _pump(self):
        self.logger.pump()
        while not self._progress_q.empty():
            d = self._progress_q.get()
            typ = d.get("type", "")
            auto_prefix = ""
            if "auto_search_trial" in d:
                auto_trial = int(d.get("auto_search_trial", 0))
                auto_total = max(1, int(d.get("auto_search_n_trials", 1)))
                auto_phase = str(
                    d.get("auto_search_phase", "refinement")
                ).replace("_", " ").title()
                auto_label = (
                    "Baseline" if auto_trial == 0
                    else f"Trial {auto_trial}/{auto_total}"
                )
                auto_prefix = f"Auto Research {auto_phase} {auto_label}  "
            if typ == "train":
                frac = float(d.get("overall_frac", 0.0))
                self.progress["value"] = 100.0 * max(0.0, min(1.0, frac))
                ep = int(d.get("epoch", 0))
                eps = int(d.get("epochs", 0))
                st = int(d.get("step", 0))
                sts = int(d.get("steps", 0))
                eta_s = float(d.get("eta_s", float("nan")))
                self._progress_text_var.set(
                    f"{auto_prefix}Epoch {ep}/{eps}  Batch {st}/{sts}  "
                    f"{self._fmt_eta(eta_s)}"
                )
            elif typ == "prep":
                frac = float(d.get("overall_frac", 0.0))
                self.progress["value"] = 100.0 * max(0.0, min(1.0, frac))
                task = str(d.get("task", ""))
                cur = d.get("current", None)
                tot = d.get("total", None)
                stage = str(d.get("stage", ""))
                msg = task or "Preparing"
                if cur is not None and tot is not None:
                    msg = f"{msg}: {int(cur)}/{int(tot)}"
                if stage:
                    msg = f"{msg}  {stage}"
                self._progress_text_var.set(auto_prefix + msg)
            elif typ == "epoch":
                self.progress["value"] = (float(d.get("epoch", 0)) / float(max(1, d.get("epochs", 1)))) * 100.0
            elif typ == "metrics":
                self._consume_metric_event(d)
            elif typ == "artifacts":
                artifact_value = d.get("artifact_dir")
                if artifact_value:
                    self._live_artifact_dir = Path(str(artifact_value))
                self._render_live_dashboard()
            elif typ == "val":
                ep  = int(d.get("epoch", 0))
                eps = int(d.get("epochs", 0))
                st  = int(d.get("step", 0))
                sts = int(d.get("steps", 0))
                self._progress_text_var.set(
                    f"{auto_prefix}Epoch {ep}/{eps}  Validating {st}/{sts}"
                )
            elif typ == "auto_search":
                trial    = int(d.get("trial", 0))
                n        = int(d.get("n_trials", 1))
                b_loss   = float(d.get("best_loss", 0.0))
                t_loss   = float(d.get("trial_loss", 0.0))
                improved = bool(d.get("improved", False))
                self.progress["value"] = 100.0 * trial / max(1, n)
                self._progress_text_var.set(
                    f"Auto Search  Trial {trial}/{n}  "
                    f"Best score={b_loss:.4f}  Trial={t_loss:.4f}  "
                    f"{'✓ Improved' if improved else '—'}"
                )
                if self._auto_tree is not None:
                    best_p   = d.get("params", {})
                    trial_p  = d.get("trial_params", {})
                    for row_id in self._auto_tree.get_children():
                        pname = self._auto_tree.item(row_id, "values")[0]
                        bval  = _fmt_p(best_p.get(pname, ""))
                        tval  = _fmt_p(trial_p.get(pname, ""))
                        stat  = "✓" if (improved and pname in trial_p) else "—"
                        self._auto_tree.item(row_id, values=(pname, bval, tval, stat))
            elif typ == "auto_search_epoch":
                trial  = int(d.get("trial", 0))
                n      = int(d.get("n_trials", 1))
                epoch  = int(d.get("epoch", 0))
                epochs = int(d.get("epochs", 1))
                # Progress bar shows intra-trial epoch fraction
                self.progress["value"] = 100.0 * epoch / max(1, epochs)
                prefix = "Baseline" if trial == 0 else f"Trial {trial}/{n}"
                self._progress_text_var.set(
                    f"Auto Search  {prefix}  Epoch {epoch}/{epochs}"
                )
                self._epoch_status_var.set(f"{prefix}: {epoch} / {epochs}")
            elif typ == "run_complete":
                stopped = bool(d.get("stopped", False))
                self._set_training_running(False)
                self._run_status_var.set("Stopped" if stopped else "Complete")
                self._progress_text_var.set("Stopped by user" if stopped else "Training complete")
                if not stopped:
                    self.progress["value"] = 100.0
                self._render_live_dashboard()
            elif typ == "base_checkpoint":
                self.var_base_ckpt.set(str(d.get("path", "")))
            elif typ == "dataset_capability":
                if int(d.get("generation", -1)) == self._dataset_scan_generation:
                    self._apply_dataset_capability(
                        dict(d.get("capability", {"ready": False})),
                        str(d.get("error", "")),
                    )
            elif typ == "model_parameter_estimate":
                if int(d.get("generation", -1)) == self._model_estimate_generation:
                    self._apply_model_parameter_estimate(
                        dict(d.get("counts", {})), str(d.get("error", ""))
                    )
            elif typ == "auto_complete":
                if int(d.get("dataset_revision", -1)) == self._dataset_selection_revision:
                    self._store_auto_best(
                        dict(d.get("params", {})),
                        float(d.get("score", float("inf"))),
                        int(d.get("level", 0)),
                        confirmed=bool(d.get("confirmed", True)),
                    )
                else:
                    self._auto_best_text_var.set(
                        "Search result discarded because the dataset selection changed."
                    )
            elif typ == "run_error":
                self._set_training_running(False)
                self._run_status_var.set("Error")
                self._progress_text_var.set(str(d.get("message", "Training failed")))
        self.after(100, self._pump)
