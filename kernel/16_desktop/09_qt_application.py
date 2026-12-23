

class ModernE3MUGui(QtWidgets.QMainWindow):
    """PyQt6 front end backed by the existing model and training module."""

    PAGE_SPECS = (
        ("Data", "#D8E8F7"),
        ("Training", "#D8EEE5"),
        ("Losses", "#F7E1D5"),
        ("Physics", "#F3DCE7"),
        ("Search", "#F4EACB"),
    )

    def __init__(self, backend: Any) -> None:
        super().__init__()
        QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.Language.English))
        QtWidgets.QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
        self.backend = backend
        self.setWindowTitle("E3-miu-GNN Research Studio")
        self.resize(1510, 960)
        self.setMinimumSize(1080, 720)
        self.controls: Dict[str, QtWidgets.QWidget] = {}
        self.field_rows: Dict[str, QtWidgets.QWidget] = {}
        self.architecture_tiles: Dict[str, ToggleTile] = {}
        self._socket_mirror_tiles: Dict[str, ToggleTile] = {}
        self.loss_keys: List[str] = []
        self._capability: Dict[str, Any] = {"ready": False}
        self._architecture_disabled_reasons: Dict[str, str] = {}
        self._control_disabled_reasons: Dict[str, str] = {}
        self._dataset_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._dataset_generation = 0
        self._dataset_revision = 0
        self._estimate_generation = 0
        self._training_running = False
        self._auto_search_running = False
        self._stop_event = threading.Event()
        self._dataset_manifest = None
        self._socket_router = None
        self._dataset_pending = True
        self._dataset_error = ""
        self._dataset_signature = None
        # One controller routes both input formats.
        self._gui_registry = GuiFieldRegistry()
        self._gui_controller = GuiSessionController(self._gui_registry)
        mirrors = _socket_architecture_mirror_specs(self._gui_registry.router)
        self._socket_mirror_ids = {key: socket_id for key, socket_id, _ in mirrors}
        self._legacy_loss_preferences = {key: GUI_DEFAULTS[key] for key, _ in _GUI_LOSS_FIELDS}
        self._legacy_physics_preferences: Dict[str, Any] = {}
        self._socket_sync_guard = False
        self._selected_training_mode = "joint"
        self._dataset_profile = ""
        self._preferred_training_modes: Dict[str, Any] = {}
        self._imported_training_mode = ""
        self._search_profile = {}
        self._native_search_scope = None
        self._profile_search_values = {}
        self._search_context_revision = 0
        self._auto_best_params: Dict[str, Any] = {}
        self._auto_best_score: Optional[float] = None
        self._auto_best_level = 0
        self._auto_search_report: Dict[str, Any] = {}
        self._custom_search_specs: Dict[str, tuple] = {}
        self._search_space_customized = False
        self._metric_history: List[Dict[str, Any]] = []
        self._artifact_dir: Optional[Path] = None
        self._stage_histories: Dict[str, List[Dict[str, Any]]] = {}
        self._stage_artifacts: Dict[str, Path] = {}
        self._stage_latest_artifact_epoch: Dict[str, int] = {}
        self._analysis_snapshots = {}
        self._analysis_artifact_epochs = {}
        self._stage_info: Dict[str, Dict[str, Any]] = {}
        self._stage_order: List[str] = []
        self._active_stage_id = ""
        self._analysis_metric_preferences: Dict[str, bool] = {}
        self._analysis_metric_checkboxes: Dict[str, QtWidgets.QCheckBox] = {}
        self._analysis_metric_menu_names: Tuple[str, ...] = ()
        self._analysis_metric_menu_syncing = False
        self._last_live_export_signature: Optional[Tuple[Any, ...]] = None
        self._analysis_rendering = False
        self._analysis_rerender_requested = False
        self._analysis_layout_viewport_size: Tuple[int, int] = (0, 0)
        self._analysis_observed_viewport_size: Tuple[int, int] = (0, 0)
        self._analysis_viewport_widget: Optional[QtWidgets.QWidget] = None
        self._analysis_resize_timer = QtCore.QTimer(self)
        self._analysis_resize_timer.setSingleShot(True)
        self._analysis_resize_timer.setInterval(32)
        self._analysis_resize_timer.timeout.connect(self._render_live_dashboard)
        self._default_path = Path.home() / ".dual_layer_field_gui.defaults.json"
        self._factory_values = dict(GUI_DEFAULTS)
        self._config_passthrough: Dict[str, Any] = {}
        self._imported_train_payload: Dict[str, Any] = {}
        self._last_config_warnings: List[str] = []
        self._signal_guard = False
        self._tooltip_filter = ParameterToolTipFilter(self)

        self.bus = _SignalBus(self)
        self.bus.log.connect(self._append_log)
        self.bus.event.connect(self._handle_worker_event)
        self.bus.dataset_ready.connect(self._apply_dataset_result)
        self.bus.estimate_ready.connect(self._apply_estimate_result)

        self.dataset_timer = QtCore.QTimer(self)
        self.dataset_timer.setSingleShot(True)
        self.dataset_timer.setInterval(350)
        self.dataset_timer.timeout.connect(self._start_dataset_scan)
        self.estimate_timer = QtCore.QTimer(self)
        self.estimate_timer.setSingleShot(True)
        self.estimate_timer.setInterval(220)
        self.estimate_timer.timeout.connect(self._start_parameter_estimate)

        # set_value() reads this flag; it must exist before the default config
        # loads, or the silent load dies on AttributeError and is skipped.
        self._dataset_signals_ready = False
        self._apply_global_style()
        self._build_ui()
        self.socket_panel.apply_socket_state({"controls": self.current_values()}, notify=False)
        self._load_default(silent=True)
        self._connect_reactivity()
        self._dataset_signals_ready = True
        self._refresh_architecture_state()
        self._refresh_tooltips()
        self._schedule_dataset_scan()

    def _apply_global_style(self) -> None:
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget#root {{ background: {PALETTE['background']}; }}
            QWidget {{ color: {PALETTE['ink']}; font-size: 12px; }}
            QLabel {{ background: transparent; }}
            QLineEdit, QComboBox, QSpinBox, QToolButton#analysisMetricButton {{
                min-height: 36px; padding: 0 11px; background: #FFFDFE;
                border: 1px solid #CFC5D7; border-radius: 11px;
                selection-background-color: #B8A8E2;
            }}
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus,
            QToolButton#analysisMetricButton:focus,
            QToolButton#analysisMetricButton:pressed {{
                border: 1.5px solid {PALETTE['purple']}; background: #FFFFFF;
            }}
            QLineEdit[invalidInput="true"] {{
                color: #8C3048; background: #FCE9EE; border: 1.5px solid {PALETTE['danger']};
            }}
            QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled,
            QToolButton#analysisMetricButton:disabled {{
                color: #847D8B; background: #F1EDF3; border-color: #DDD6E2;
            }}
            QComboBox::drop-down {{ border: 0; width: 23px; }}
            QComboBox QAbstractItemView {{
                background: #FFFFFF; border: 1px solid #E2DCE7; border-radius: 9px;
                padding: 5px; selection-background-color: #EAE3F6;
            }}
            QToolButton#analysisMetricButton {{
                font-weight: 500; text-align: left; padding-right: 25px;
            }}
            QToolButton#analysisMetricButton::menu-indicator {{
                subcontrol-origin: padding; subcontrol-position: center right;
                right: 8px;
            }}
            QSpinBox {{ padding-right: 24px; }}
            QSpinBox::up-button, QSpinBox::down-button {{
                subcontrol-origin: border; width: 22px; border: 0;
                background: transparent;
            }}
            QSpinBox::up-button {{
                subcontrol-position: top right; border-top-right-radius: 10px;
            }}
            QSpinBox::down-button {{
                subcontrol-position: bottom right; border-bottom-right-radius: 10px;
            }}
            QMenu#analysisMetricMenu {{
                background: #FFFFFF; border: 1px solid #E2DCE7;
                border-radius: 9px; padding: 6px;
            }}
            QMenu#analysisMetricMenu::item {{
                min-height: 28px; padding: 3px 10px; border-radius: 6px;
            }}
            QMenu#analysisMetricMenu::item:selected {{ background: #EAE3F6; }}
            QMenu#analysisMetricMenu QCheckBox {{
                min-height: 28px; padding: 2px 10px; spacing: 8px;
            }}
            QPushButton {{
                min-height: 36px; padding: 0 16px; border: 1px solid #BEB0CC; border-radius: 12px;
                background: #FFFDFE; color: #443B54; font-weight: 600;
            }}
            QPushButton:hover {{ background: #EEE8F7; border-color: #8F7AC8; }}
            QPushButton:pressed {{ background: #DED3EE; border-color: #6C5A9E; }}
            QPushButton:disabled {{ color: #918A98; background: #EFEBF1; border-color: #D8D1DC; }}
            QPushButton[primary="true"]:enabled {{ background: {PALETTE['purple']}; color: #FFFFFF; border-color: #6C5A9E; }}
            QPushButton[primary="true"]:enabled:hover {{ background: #7E68B9; }}
            QPushButton[danger="true"] {{ background: #F8E9EE; color: {PALETTE['danger']}; border-color: #DDAEBB; }}
            QPushButton[nav="true"] {{ min-height: 38px; padding: 0 11px; }}
            QPushButton[nav="true"]:checked {{ background: {PALETTE['purple']}; color: #FFFFFF; }}
            QScrollArea {{ background: transparent; border: 0; }}
            QScrollBar:vertical {{ background: transparent; width: 8px; margin: 4px 0; }}
            QScrollBar::handle:vertical {{ background: #CFC6D8; border-radius: 4px; min-height: 35px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0 4px; }}
            QScrollBar::handle:horizontal {{ background: #CFC6D8; border-radius: 4px; min-width: 35px; }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
            QAbstractScrollArea::corner {{ background: #FFFDFE; border: 0; }}
            QSplitter::handle {{ background: transparent; width: 10px; }}
            QProgressBar {{
                min-height: 8px; max-height: 8px; border: 0; border-radius: 4px; background: #E7E0EA;
            }}
            QProgressBar::chunk {{ background: {PALETTE['purple']}; border-radius: 4px; }}
            QTabWidget::pane {{ border: 0; background: #FFFDFE; border-radius: 18px; top: -1px; }}
            QTabBar::tab {{
                background: #E9E5ED; color: #777080; padding: 10px 20px; margin-right: 5px;
                border-top-left-radius: 11px; border-top-right-radius: 11px; font-weight: 600;
            }}
            QTabBar::tab:selected {{ background: #FFFDFE; color: #40374F; }}
            QTableWidget {{
                background: #FFFDFE; alternate-background-color: #F7F3FA;
                border: 1px solid rgba(76,58,91,20); border-radius: 12px; gridline-color: #EEE9F1;
                selection-background-color: #E6DEF3;
            }}
            QHeaderView::section {{
                background: #EEE9F3; color: #5E5668; border: 0; padding: 8px; font-weight: 700;
            }}
            QToolTip {{
                background-color: #F4EFFB; color: #302C3C; border: 1px solid #8F7AC8;
                border-radius: 9px; padding: 9px;
            }}
            """
        )

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        shell = QtWidgets.QVBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        shell.addWidget(self._build_header())

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(10)
        self.splitter.addWidget(self._build_settings_panel())
        self.splitter.addWidget(self._build_dashboard())
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 6)
        self.splitter.setSizes([565, 895])
        shell.addWidget(self.splitter, 1)

    def _build_header(self) -> QtWidgets.QWidget:
        header = QtWidgets.QFrame()
        header.setObjectName("hero")
        header.setStyleSheet(
            "QFrame#hero { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, "
            "stop:0 #665782, stop:0.55 #7E6AA2, stop:1 #9A7EAE); }"
        )
        layout = QtWidgets.QHBoxLayout(header)
        layout.setContentsMargins(27, 17, 27, 17)
        layout.setSpacing(20)
        brand = QtWidgets.QVBoxLayout()
        brand.setSpacing(2)
        title = QtWidgets.QLabel("E3-miu-GNN")
        title.setStyleSheet("color:#FFFFFF; font-size:21px; font-weight:700;")
        subtitle = QtWidgets.QLabel(
            "Research Studio  /  L1 local chemistry  /  L2 electrostatics  /  L3 spin Hamiltonian"
        )
        subtitle.setStyleSheet("color:#EEE9F7; font-size:11px;")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        layout.addLayout(brand, 1)
        state = QtWidgets.QVBoxLayout()
        state.setSpacing(2)
        self.header_status = QtWidgets.QLabel("Ready")
        self.header_status.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.header_status.setStyleSheet("color:#FFFFFF; font-size:12px; font-weight:700;")
        self.header_progress = QtWidgets.QLabel("Select a dataset to begin")
        self.header_progress.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.header_progress.setStyleSheet("color:#EEE9F7; font-size:10px;")
        state.addWidget(self.header_status)
        state.addWidget(self.header_progress)
        layout.addLayout(state)
        return header

    def _build_settings_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setMinimumWidth(470)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(18, 17, 5, 18)
        layout.setSpacing(10)

        utility = QtWidgets.QHBoxLayout()
        utility.setSpacing(7)
        self.dataset_reset_buttons = []
        for text, slot, color in (
            ("Import", self._import_config, PALETTE["blue"]),
            ("Export", self._export_config, PALETTE["mint"]),
            ("Save Default", self._save_default, PALETTE["yellow"]),
            ("Factory Reset", self._factory_reset, PALETTE["pink"]),
        ):
            button = QtWidgets.QPushButton(text)
            button.setStyleSheet(
                f"QPushButton {{ background-color:#FFFDFE; border:2px solid {color}; }} "
                f"QPushButton:hover {{ background-color:{color}; border-color:#8F7AC8; }}"
            )
            button.clicked.connect(slot)
            if slot in (self._import_config, self._factory_reset):
                self.dataset_reset_buttons.append(button)
            utility.addWidget(button)
        layout.addLayout(utility)

        nav = QtWidgets.QHBoxLayout()
        nav.setSpacing(6)
        self.nav_group = QtWidgets.QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.page_stack = QtWidgets.QStackedWidget()
        for index, (name, color) in enumerate(self.PAGE_SPECS):
            button = QtWidgets.QPushButton(name)
            button.setCheckable(True)
            button.setProperty("nav", True)
            button.setStyleSheet(
                f"QPushButton {{ background-color:#FFFDFE; border:2px solid {color}; }}"
                f"QPushButton:hover {{ background-color:{color}; border-color:#8F7AC8; }}"
                f"QPushButton:checked {{ background-color:{PALETTE['purple']}; color:#FFFFFF; border-color:#6C5A9E; }}"
            )
            button.clicked.connect(lambda _checked, page=index: self.page_stack.setCurrentIndex(page))
            nav.addWidget(button, 1)
            self.nav_group.addButton(button, index)
            self.page_stack.addWidget(self._build_page(name))
            if index == 0:
                button.setChecked(True)
        layout.addLayout(nav)
        layout.addWidget(self.page_stack, 1)
        return panel

    def _build_page(self, name: str) -> QtWidgets.QScrollArea:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Reserve the same gutter on every tab, including tabs that fit vertically.
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.verticalScrollBar().setStyleSheet(
            "QScrollBar::handle:vertical:disabled { background: transparent; }"
        )
        content = QtWidgets.QWidget()
        content.setStyleSheet("background: transparent;")
        body = QtWidgets.QVBoxLayout(content)
        body.setContentsMargins(10, 3, 10, 18)
        body.setSpacing(13)
        if name == "Data":
            self._populate_data_page(body)
        elif name == "Training":
            self._populate_training_page(body)
        elif name == "Losses":
            self._populate_losses_page(body)
        elif name == "Physics":
            self._populate_physics_page(body)
        elif name == "Search":
            self._populate_search_page(body)
        body.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _predict_spectra(self, *, prepare=False):
        host=self.socket_panel.prep_host
        if getattr(self,"_optical_job",None) is not None:
            current=self._optical_dialog
            if current.prepare:self._open_optical()
            else:
                current.show();current.raise_()
            return current
        _close_optical_form(self)
        if prepare:
            self._open_optical()
            dialog=QtWidgets.QWidget(host)
            host.body_layout.addWidget(dialog)
            self.socket_panel.prep_toggle(True)
        else:
            dialog=QtWidgets.QDialog(self)
            dialog.setWindowTitle("Predict spectra")
            dialog.resize(650,530)
        self._optical_dialog=dialog
        dialog.prepare=prepare
        slot,groups,tip,defaults,watch,inactive_for=_optical_dialog_spec(self,prepare)
        layout = QtWidgets.QVBoxLayout(dialog)
        if prepare:layout.setContentsMargins(0,0,0,0)
        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)
        inputs, browse = {}, {}
        dialog.inputs = inputs
        view={k:{val:_prep_widget_caption(k,val) for val in kind} for k,(_,kind,_) in _PREPARE_OPTICS_FIELDS.items()
              if prepare and isinstance(kind,tuple)}
        get=lambda k,x: next((t for t,u in view.get(k,{}).items() if x==u),x)
        dialog.labels=view
        def choose(key):
            if key=="out" and prepare:
                name,_=QtWidgets.QFileDialog.getSaveFileName(dialog,"Build archive","frozen.h5","HDF5 (*.h5 *.hdf5)")
            elif key == "out":
                name, _ = QtWidgets.QFileDialog.getSaveFileName(dialog, "Save spectrum", "spectrum.npz",
                                                        "NumPy (*.npz);;JSON (*.json)")
            else:
                name, _ = QtWidgets.QFileDialog.getOpenFileName(dialog, "Select file")
            if name:
                inputs[key].setText(name)
        for title, rows in groups:
            page = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(page)
            grid.setColumnStretch(1, 1)
            tabs.addTab(page, title)
            for index, (key, label, kind, _) in enumerate(rows):
                grid.addWidget(QtWidgets.QLabel(label), index, 0)
                if isinstance(kind, tuple):
                    field = ScrollSafeComboBox()
                    field.addItems(tuple(view[key].values()) if key in view else kind)
                    field.setCurrentText(view.get(key,{}).get(defaults[key],defaults[key]))
                else:
                    field = QtWidgets.QLineEdit(defaults[key])
                inputs[key] = field
                grid.addWidget(field,index,1,1,2 if prepare and isinstance(kind,tuple) else 1)
                if prepare and isinstance(field,QtWidgets.QLineEdit):
                    field.setToolTip(field.text())
                    field.textChanged.connect(field.setToolTip)
                if kind in ("open","save"):
                    button = QtWidgets.QPushButton("Browse")
                    button.clicked.connect(lambda _, k=key: choose(k))
                    grid.addWidget(button, index, 2)
                    browse[key] = button
        info = QtWidgets.QLabel(tip)
        info.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        info.setWordWrap(True)
        layout.addWidget(info)
        if prepare:
            completed=[False]
            def hint(i):
                if not getattr(self,"_optical_job",None) and not completed[0]:
                    info.setText(_preparation_hint(values(),i))
            tabs.currentChanged.connect(hint)
        actions = QtWidgets.QHBoxLayout()
        close, run = QtWidgets.QPushButton("Done" if prepare else "Close"), QtWidgets.QPushButton("Build archive" if prepare else "Predict and save")
        dialog.run = run
        actions.addWidget(close)
        change=dialog.change=QtWidgets.QPushButton("Predict spectra…" if prepare else "Prepare inputs…")
        actions.addWidget(change)
        actions.addStretch(1)
        run.setProperty("primary", True)
        if prepare:
            run.setStyleSheet("QPushButton:enabled {color:white;background-color:#7354AA;border:1px solid #614591;}"
                              "QPushButton:hover {background-color:#624595;}"
                              "QPushButton:disabled {color:#6C627C;background-color:#EEEAF3;}")
        actions.addWidget(run)
        layout.addLayout(actions)
        def values():
            return {k: get(k,v.currentText()) if isinstance(v, QtWidgets.QComboBox) else v.text()
                    for k,v in inputs.items()}
        def refresh():
            inactive = inactive_for(values())
            if prepare:
                if values()["occupations"]=="all":inactive.add("shg_quadrature")
                hint(tabs.currentIndex())
            for key, widget in (*inputs.items(), *browse.items()):
                widget.setEnabled(key not in inactive)
        def switch():
            self._predict_spectra(prepare=not prepare)
        def status(text, busy):
            if prepare:completed[0]=not busy
            info.setText(text)
            run.setEnabled(not busy)
            if prepare:
                close.setEnabled(not busy)
                self.socket_panel.prepare.setEnabled(not busy)
            tabs.setEnabled(not busy)
            change.setEnabled(not busy)
        def confirm(path):
            b = QtWidgets.QMessageBox
            return b.question(dialog, "Replace output?", path) == b.StandardButton.Yes
        def remember():
            if getattr(self, "_optical_job", None) is None:
                setattr(self,slot,values())
        dialog.remember=remember
        if prepare:close.clicked.connect(lambda:_close_optical_form(self))
        else:
            dialog.finished.connect(remember)
            close.clicked.connect(dialog.reject)
        change.clicked.connect(switch)
        run.clicked.connect(lambda: _run_optical_export(self, values(), confirm, status, QtCore.QTimer.singleShot, prepare=prepare))
        for k in watch:
            obj=inputs[k]
            (obj.currentTextChanged if isinstance(obj,QtWidgets.QComboBox) else obj.textChanged).connect(refresh)
        refresh()
        dialog.show()
        return dialog

    def _populate_data_page(self, layout: QtWidgets.QVBoxLayout) -> None:
        card = Card(
            "1   Inputs and output", _FILE_TIP,
            PALETTE["blue"],
        )
        for key, title, mode in _DESKTOP_PATHS[:3]:
            card.body_layout.addWidget(self._make_file_field(key, title, mode))
        self._separate_toggle = QtWidgets.QPushButton("Show separate inputs")
        self._separate_toggle.setCheckable(True)
        card.body_layout.addWidget(self._separate_toggle)
        self._separate_panel = QtWidgets.QWidget()
        stack = QtWidgets.QVBoxLayout(self._separate_panel)
        stack.setContentsMargins(0,0,0,0)
        for key, title, mode in _DESKTOP_PATHS[3:]:
            stack.addWidget(self._make_file_field(key, title, mode))
        card.body_layout.addWidget(self._separate_panel)
        self._separate_panel.hide()
        self._separate_toggle.toggled.connect(self._separate_panel.setVisible)
        self._separate_toggle.toggled.connect(lambda v:self._separate_toggle.setText(
                "Hide separate inputs" if v else "Show separate inputs"))
        actions = QtWidgets.QHBoxLayout()
        for title, action in (("Review run", self._review_run), ("Optical settings", self._open_optical),
                              ("Predict spectra…", self._predict_spectra)):
            button = QtWidgets.QPushButton(title)
            button.setStyleSheet("QPushButton {padding-left:8px;padding-right:8px;}")
            button.clicked.connect(action)
            actions.addWidget(button)
        card.body_layout.addLayout(actions)
        layout.addWidget(card)

        guide = Card(
            "Data coverage", "Available tasks follow training labels, elements and periodicity.",
            PALETTE["surface"],
        )
        self.dataset_summary = QtWidgets.QLabel("Select a dataset to inspect its physical capabilities.")
        self.dataset_summary.setWordWrap(True)
        self.dataset_summary.setStyleSheet("color:#665E70;")
        guide.body_layout.addWidget(self.dataset_summary)
        layout.addWidget(guide)

        # Unified socket panel driven by the registry.
        # Placed directly in the outer scroll area — no nested QScrollArea.
        self.socket_panel = DynamicSocketPanel(self._gui_registry)
        self.socket_panel.prepare.clicked.connect(lambda:_prep_toggle(self))
        _refresh_ipa_status(self,{})
        self.socket_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Preferred)
        self.socket_panel.changed.connect(self._on_socket_panel_changed)
        # Seed from the router so the panel matches the controller at start-up.
        self.socket_panel.apply_states(self._gui_controller.resolve())
        layout.addWidget(self.socket_panel)

    def _open_optical(self):
        self.nav_group.button(0).click()
        self.socket_panel.show_modules(1)
        def reveal():
            picker = self.socket_panel.module_view
            page = self.page_stack.widget(0)
            page.verticalScrollBar().setValue(picker.mapTo(page.widget(), QtCore.QPoint()).y()-8)
        QtCore.QTimer.singleShot(0, reveal)

    def _review_run(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Review run")
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.resize(620,460)
        body = QtWidgets.QPlainTextEdit()
        body.setReadOnly(True)
        body.setPlainText(_review_text(self, self._selected_training_mode))
        QtWidgets.QVBoxLayout(dialog).addWidget(body)
        dialog.show()
        return dialog

    def _on_socket_panel_changed(self) -> None:
        if self._socket_sync_guard:
            return
        self._socket_sync_guard = True
        try:
            state = self.socket_panel.collect_socket_state()
            self._gui_controller.apply_panel_state(state)
            for key in state["controls"]:
                value = self._gui_controller.values[key]
                self._legacy_physics_preferences[key] = value
                if key in self.controls:
                    self.set_value(key, value, remember=False)
                    self._update_numeric_control_state(key)
            self.socket_panel.apply_socket_state({"controls": {
                key: self._gui_controller.values[key] for key in ("enable_pme", "enable_dmi")
            }}, notify=False)
            self._sync_socket_model_flags()
        finally:
            self._socket_sync_guard = False
        self._invalidate_auto_result("Socket settings changed")
        self._refresh_architecture_state()
        self._refresh_tooltips()
        self._refresh_search_table()
        self.estimate_timer.start()

    def _sync_socket_model_flags(self) -> None:
        for socket_id, key in SOCKET_MODEL_FLAGS.items():
            enabled = self._gui_controller.socket_enabled(socket_id)
            self._gui_controller.values[key] = enabled
            self._legacy_physics_preferences[key] = enabled
            self.set_value(key, enabled, remember=False)

    def _sync_main_socket_field(self, key: str) -> bool:
        if self._socket_sync_guard or not hasattr(self, "socket_panel"):
            return False
        socket_id = self._socket_mirror_ids.get(key, _LEGACY_SOCKET_SWITCHES.get(key))
        if socket_id is None and key not in self.socket_panel._controls:
            return False
        self._socket_sync_guard = True
        try:
            value = self.value(key)
            if socket_id is not None:
                self._gui_controller.set_socket_enabled(socket_id, bool(value))
                dependent = _GUI_SOCKET_DEPENDENT_SWITCHES.get(socket_id)
                if not value and dependent is not None:
                    self._gui_controller.values[dependent] = False
                    self.set_value(dependent, False, remember=False)
                    self.socket_panel.apply_socket_state({"controls": {dependent: False}}, notify=False)
            else:
                try:
                    self._gui_controller.set_value(key, value)
                except ValueError:
                    value = self._gui_controller.values[key]
                    self.set_value(key, value, remember=False)
                self.socket_panel.apply_socket_state({"controls": {key: value}}, notify=False)
            self._legacy_physics_preferences[key] = value
            self._sync_socket_model_flags()
            self.socket_panel.apply_states(self._gui_controller.resolve())
        finally:
            self._socket_sync_guard = False
        return True

    def _populate_training_page(self, layout: QtWidgets.QVBoxLayout) -> None:
        card = Card(
            "2   Training budget and backbone", "Set the stage, optimizer and compute device.",
            PALETTE["mint"],
        )
        self._optimizer_grid = self._add_field_grid(card, _desktop_training_fields())
        self._optimizer_fields = tuple(
            self._optimizer_grid.itemAt(index).widget() for index in range(self._optimizer_grid.count())
        )
        self.model_size_label = QtWidgets.QLabel("Model size: estimating current configuration...")
        self.model_size_label.setWordWrap(True)
        self.model_size_label.setStyleSheet("color:#4F6C60; font-weight:600;")
        card.body_layout.addWidget(self.model_size_label)
        self.thread_policy_label = QtWidgets.QLabel()
        self.thread_policy_label.setWordWrap(True)
        self.thread_policy_label.setStyleSheet("color:#4F6C60;")
        card.body_layout.addWidget(self.thread_policy_label)
        self._update_thread_policy_label()
        toggle_row = QtWidgets.QHBoxLayout()
        toggle_row.addWidget(self._make_toggle_tile("export_sevennet", "SevenNet export"))
        toggle_row.addWidget(self._make_toggle_tile("save_epoch_artifacts", "Epoch files"))
        toggle_row.addWidget(self._make_toggle_tile("save_epoch_plots", "Epoch plots"))
        card.body_layout.addLayout(toggle_row)
        streaming_row = QtWidgets.QHBoxLayout()
        streaming_row.addWidget(self._make_toggle_tile("stream_hdf5", "Stream HDF5 batches"))
        streaming_row.addWidget(self._make_toggle_tile("cache_neighbor_graphs", "Disk graph cache"))
        card.body_layout.addLayout(streaming_row)
        layout.addWidget(card)

        for title, help_text, fields in _desktop_advanced_fields():
            section = Card(title, help_text, PALETTE["mint"])
            self._add_field_grid(section, fields)
            layout.addWidget(section)
        residual_options = QtWidgets.QHBoxLayout()
        residual_options.addWidget(self._make_toggle_tile("fit_energy_reference_offsets", "Fit HDF5 energy references"))
        residual_options.addWidget(self._make_toggle_tile("balance_force_stress_batches", "Balance force and stress labels"))
        card.body_layout.addLayout(residual_options)
        cascade = Card("Joint and Full Chain", _JOINT_TIP, PALETTE["lavender"])
        self._add_field_grid(cascade, _desktop_joint_fields())
        layout.addWidget(cascade)
        self.legacy_cascade_summary = QtWidgets.QLabel()
        self.legacy_cascade_summary.setWordWrap(True)
        cascade.body_layout.addWidget(self.legacy_cascade_summary)

    def _populate_losses_page(self, layout: QtWidgets.QVBoxLayout) -> None:
        card = Card(
            "Multi-Task Loss Weights",
            "Zero disables a target. Missing labels and architecture-incompatible targets are locked.",
            PALETTE["peach"],
        )
        self.loss_keys = [key for key, _label in _GUI_LOSS_FIELDS]
        self._add_field_grid(card, (
            *((key, label, None) for key, label in _GUI_LOSS_FIELDS),
            ("waloss_diagonal_weight", "WALoss orbital energies", None),
            ("waloss_off_diagonal_weight", "WALoss orbital couplings", None),
        ))
        layout.addWidget(card)

    def _populate_physics_page(self, layout: QtWidgets.QVBoxLayout) -> None:
        switches = Card(
            "Universal L1 Architecture",
            "One potential-energy architecture for base training. Physical supervision follows the selected dataset and mode.",
            PALETTE["pink"],
        )
        self._add_field_grid(switches, (
            ("m2d_l1_symmetry", "L1 symmetry", tuple(_M2D_L1_SYMMETRIES)),
            ("rbf_type", "Radial basis family", ("gaussian", "trainable_gaussian", "bessel")),
        ))
        switches.body_layout.addWidget(self._make_toggle_tile("m2d_continuous_chem", "Continuous chemical descriptors"))
        self._add_field_grid(switches, (("chem_max_z", "Descriptor maximum atomic number", None),))
        self.l1_architecture_status = QtWidgets.QLabel()
        self.l1_architecture_status.setWordWrap(True)
        self.l1_architecture_status.setStyleSheet("color:#705D68; font-size:11px;")
        switches.body_layout.addWidget(self.l1_architecture_status)
        layout.addWidget(switches)

        legacy = Card("L2 and L3 Architecture",
                      "Socket switches share the state shown on the Data page.",
                      PALETTE["pink"])
        self._physics_switch_rows = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self._physics_switch_rows)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(9)
        specs = (
            ("e3mu_use_parity", "Reflection parity"),
            ("e3mu_use_l3", "L=3 tensor"),
            ("enable_continuous_chem", "Continuous chemistry"),
            ("enable_qeq", "QEq"),
            ("enable_pme", "Ewald"),
            ("enable_deq", "DEQ polarization"),
            ("enable_d4", "D4 dispersion"),
            ("enable_spin", "Spin J / Di / DMI"),
            ("enable_film", "FiLM coupling"),
            ("enable_dmi", "DMI term"),
            ("enable_waloss", "Electronic WALoss head"),
        )
        for index, (key, label) in enumerate(specs):
            tile = ToggleTile(label)
            tile.setChecked(bool(GUI_DEFAULTS[key]))
            tile.toggled.connect(lambda _checked, name=key: self._architecture_changed(name))
            self.controls[key] = tile
            self.field_rows[key] = tile
            self.architecture_tiles[key] = tile
            self._set_tooltip_targets(key, tile, tile.label, tile.status_tag, tile.switch)
            if index < 3:
                # Keep the released keys for imported settings and checkpoints.
                # The single shared L1 editor drives them in the legacy adapter.
                tile.setParent(self._physics_switch_rows)
                tile.hide()
            else:
                grid.addWidget(tile, (index - 3) // 2, (index - 3) % 2)
        for index, (key, socket_id) in enumerate(self._socket_mirror_ids.items(), start=len(specs) - 3):
            tile = ToggleTile(PARAMETER_INFO[key].title)
            tile.toggled.connect(lambda _checked, name=key: self._architecture_changed(name))
            self.controls[key] = tile
            self.field_rows[key] = tile
            self._socket_mirror_tiles[socket_id] = tile
            self._set_tooltip_targets(key, tile, tile.label, tile.status_tag, tile.switch)
            grid.addWidget(tile, index // 2, index % 2)
        legacy.body_layout.addWidget(self._physics_switch_rows)
        layout.addWidget(legacy)

        self.architecture_summary = QtWidgets.QLabel(
            "Select data to evaluate physical applicability."
        )
        self.architecture_summary.setWordWrap(True)
        self.architecture_summary.setStyleSheet("color:#705D68; font-size:11px;")
        switches.body_layout.addWidget(self.architecture_summary)
        chemistry = Card(
            "Continuous Chemistry",
            "Periodic-table descriptors and optional alchemical regularization.",
            PALETTE["mint"],
        )
        self._add_field_grid(
            chemistry,
            (
                ("chem_aug_prob", "Augmentation probability", None),
                ("chem_aug_noise_std", "Descriptor noise", None),
                ("chem_aug_mix_max", "Mixing limit", None),
            ),
        )
        layout.addWidget(chemistry)

        solver = Card(
            "Physics Solver Parameters",
            "Only controls used by the selected layers remain editable.",
            PALETTE["lavender"],
        )
        self._add_field_grid(
            solver,
            (
                ("qeq_smearing", "QEq smearing", None),
                ("qeq_hardness_min", "Hardness minimum", None),
                ("qeq_molecular_hardness_min", "Molecular hardness minimum (eV)", None),
                ("qeq_pme_smearing", "Ewald smearing", None),
                ("qeq_pme_lr_wavelength", "Ewald wavelength", None),
                ("qeq_stability_floor", "QEq stability floor", None),
                ("deq_damping", "DEQ damping", None),
                ("deq_alpha_max", "DEQ alpha max", None),
                ("d4_functional", "D4 functional", ("pbe", "pbe0", "b3lyp")),
                ("spin_cutoff", "Spin cutoff", None),
                ("waloss_dim", "Aligned orbital dimension (0=auto)", None),
                ("coupling_iterations", "Coupling iterations", None),
            ),
        )
        electric_options = QtWidgets.QHBoxLayout()
        electric_options.addWidget(self._make_toggle_tile("qeq_gaussian_molecular", "Gaussian molecular QEq"))
        electric_options.addWidget(self._make_toggle_tile("film_zero_field", "Zero-field reference"))
        solver.body_layout.addLayout(electric_options)
        solver.body_layout.addWidget(self._make_toggle_tile(
            "deq_permanent_interactions", "Permanent charge–dipole and dipole–dipole interactions"))
        layout.addWidget(solver)

    def _populate_search_page(self, layout: QtWidgets.QVBoxLayout) -> None:
        card = Card(
            "Auto Research / AutoSearch",
            "Each search stage uses its measured targets and a fixed baseline. Architecture settings inherited from a checkpoint stay locked.",
            PALETTE["yellow"],
        )
        self._add_field_grid(
            card,
            (
                (
                    "auto_level",
                    "Search level",
                    (
                        "0: Disabled",
                        "1: Active Loss Weights",
                        "2: + Optimizer & Backbone",
                        "3: + Joint Fine-Tuning",
                        "4: + Active Physics Solvers",
                    ),
                ),
                ("auto_trials", "Group refinement trials", None),
                ("auto_trial_epochs", "Trial epochs", None),
                ("auto_subset", "Sample %", None),
            ),
        )
        card.body_layout.addWidget(self._make_toggle_tile("auto_budget_screen", "Budget one-factor screening"))
        self.search_stage_row = QtWidgets.QWidget()
        stage_layout = QtWidgets.QHBoxLayout(self.search_stage_row)
        stage_layout.setContentsMargins(0, 0, 0, 0)
        stage_layout.addWidget(QtWidgets.QLabel("Search stage"))
        self.search_stage_selector = ScrollSafeComboBox()
        self.search_stage_selector.currentIndexChanged.connect(self._search_stage_changed)
        stage_layout.addWidget(self.search_stage_selector, 1)
        self.clear_search_stage_button = QtWidgets.QPushButton("Clear Stage Overrides")
        self.clear_search_stage_button.clicked.connect(self._clear_search_stage_overrides)
        stage_layout.addWidget(self.clear_search_stage_button)
        card.body_layout.addWidget(self.search_stage_row)
        self.search_stage_row.hide()
        actions = QtWidgets.QHBoxLayout()
        self.auto_run_button = QtWidgets.QPushButton("Run Auto Research")
        self.auto_run_button.setProperty("primary", True)
        self.auto_run_button.setStyleSheet(
            "QPushButton { background-color:#765FB0; color:#FFFFFF; "
            "border:2px solid #5F4B96; font-weight:700; } "
            "QPushButton:hover { background-color:#654E9F; border-color:#493875; } "
            "QPushButton:pressed { background-color:#58438D; } "
            "QPushButton:disabled { background-color:#D8D0E4; color:#847B91; "
            "border-color:#C7BDCF; }"
        )
        self.auto_run_button.clicked.connect(self._run_auto_search)
        self.auto_apply_button = QtWidgets.QPushButton("Apply Best")
        self.auto_apply_button.setStyleSheet(
            "QPushButton { background-color:#FFFDFE; color:#5F4B96; "
            "border:2px solid #765FB0; font-weight:700; } "
            "QPushButton:hover { background-color:#E8DFF4; border-color:#5F4B96; } "
            "QPushButton:pressed { background-color:#DCCFEC; } "
            "QPushButton:disabled { background-color:#F0ECF2; color:#98909F; "
            "border-color:#D2CBD7; }"
        )
        self.auto_apply_button.clicked.connect(self._apply_auto_best)
        self.auto_apply_button.setEnabled(False)
        actions.addWidget(self.auto_run_button, 1)
        actions.addWidget(self.auto_apply_button, 1)
        card.body_layout.addLayout(actions)
        self.auto_summary = QtWidgets.QLabel("No completed search result yet.")
        self.auto_summary.setWordWrap(True)
        self.auto_summary.setStyleSheet("color:#756640; font-weight:600;")
        card.body_layout.addWidget(self.auto_summary)
        layout.addWidget(card)

        table_card = Card(
            "Active Search Dimensions",
            "One-factor effects use a fixed baseline, calibrated target scales, and protected core PES objectives. Values remain provisional until paired confirmation.",
            PALETTE["surface"],
        )
        self.search_table = QtWidgets.QTableWidget(0, 8)
        self.search_table.setHorizontalHeaderLabels(
            (
                "Parameter", "Sampler", "Domain (JSON)", "Provisional best",
                "Last tried", "Status", "Independent effect", "Phase",
            )
        )
        search_header = self.search_table.horizontalHeader()
        search_header.setMinimumSectionSize(72)
        for column in range(8):
            search_header.setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeMode.Interactive
            )
        for column, width in enumerate((145, 105, 285, 115, 105, 105, 135, 125)):
            self.search_table.setColumnWidth(column, width)
        self.search_table.verticalHeader().setVisible(False)
        self.search_table.setAlternatingRowColors(True)
        self._search_edit_triggers = (
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.search_table.setEditTriggers(self._search_edit_triggers)
        self.search_table.setMinimumHeight(340)
        self.search_table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.search_table.setWordWrap(False)
        self.search_scroll_corner = QtWidgets.QWidget(self.search_table)
        self.search_scroll_corner.setStyleSheet(
            "background-color:#FFFDFE; border:0;"
        )
        self.search_table.setCornerWidget(self.search_scroll_corner)
        self.search_editor_delegate = AutoResearchEditorDelegate(self.search_table)
        self.search_table.setItemDelegateForColumn(1, self.search_editor_delegate)
        self.search_table.setItemDelegateForColumn(2, self.search_editor_delegate)
        search_viewport = self.search_table.viewport()
        search_viewport.setProperty("parameterTable", True)
        search_viewport.installEventFilter(self._tooltip_filter)
        table_card.body_layout.addWidget(self.search_table)
        editor_actions = QtWidgets.QGridLayout()
        editor_actions.setHorizontalSpacing(9)
        editor_actions.setVerticalSpacing(8)
        self.search_add_button = QtWidgets.QPushButton("Add Parameter")
        self.search_remove_button = QtWidgets.QPushButton("Remove Selected")
        self.search_reset_button = QtWidgets.QPushButton("Reset Suggested Ranges")
        self.search_add_button.clicked.connect(self._add_search_parameter)
        self.search_remove_button.clicked.connect(self._remove_search_parameters)
        self.search_reset_button.clicked.connect(self._reset_search_space_editor)
        self.search_table.itemChanged.connect(self._search_space_item_changed)
        for button in (self.search_add_button, self.search_remove_button):
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
        self.search_reset_button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        editor_actions.addWidget(self.search_add_button, 0, 0)
        editor_actions.addWidget(self.search_remove_button, 0, 1)
        editor_actions.addWidget(self.search_reset_button, 1, 0, 1, 2)
        editor_actions.setColumnStretch(0, 1)
        editor_actions.setColumnStretch(1, 1)
        table_card.body_layout.addLayout(editor_actions)
        range_help = QtWidgets.QLabel(
            "Double-click Sampler or Domain to edit. Domains are JSON lists: "
            "[min,max], [min,max,zero_probability], or [choice,...]."
        )
        range_help.setWordWrap(True)
        range_help.setStyleSheet("color:#7E7585;")
        table_card.body_layout.addWidget(range_help)
        layout.addWidget(table_card)

    def _build_dashboard(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setMinimumWidth(570)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(5, 17, 18, 18)
        layout.setSpacing(12)

        controls = Card(
            "Run Control", _RUN_ADVICE,
            PALETTE["surface"],
        )
        self.training_buttons: List[QtWidgets.QPushButton] = []
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.setSpacing(8)
        mode_label = QtWidgets.QLabel("Training mode")
        mode_label.setStyleSheet("color:#665E70; font-weight:700;")
        mode_row.addWidget(mode_label)
        self.training_mode_group = QtWidgets.QButtonGroup(self)
        self.training_mode_group.setExclusive(True)
        self.training_mode_buttons: Dict[str, QtWidgets.QPushButton] = {}
        self._legacy_mode_titles = {"base": "Base", "response": "Response", "joint": "Mixed Joint",
                                    "pretrain": "Mass Base", "full_chain": "Full Chain"}
        for mode, text in self._legacy_mode_titles.items():
            button = QtWidgets.QPushButton(text)
            button.setCheckable(True)
            button.setStyleSheet(
                "QPushButton { background-color:#FFFDFE; color:#403849; "
                "border:2px solid #CFC5D7; }"
                "QPushButton:hover { background-color:#EEE8F7; border-color:#8F7AC8; }"
                "QPushButton:checked { background-color:#8F7AC8; color:#FFFFFF; "
                "border-color:#6C5A9E; }"
                "QPushButton:disabled { background-color:#EFEBF1; color:#918A98; "
                "border-color:#D8D1DC; }"
            )
            button.setToolTip(f"Select {text} training workflow")
            button.toggled.connect(
                lambda checked, selected=mode: (
                    self._set_selected_training_mode(selected) if checked else None
                )
            )
            self.training_mode_group.addButton(button)
            self.training_mode_buttons[mode] = button
            self.training_buttons.append(button)
            mode_row.addWidget(button, 1)
        self.training_mode_buttons["joint"].setChecked(True)
        controls.body_layout.addLayout(mode_row)
        self._stage_help = QtWidgets.QLabel()
        self._stage_help.setWordWrap(True)
        self._stage_help.setStyleSheet("color:#50435F;")
        controls.body_layout.addWidget(self._stage_help)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.streaming_mode_button = QtWidgets.QPushButton()
        self.streaming_mode_button.setCheckable(True)
        self.streaming_mode_button.setStyleSheet(
            "QPushButton { background-color:#F9E7DD; color:#6D4E45; "
            "border:2px solid #E5BFAE; }"
            "QPushButton:hover { background-color:#F4D9CA; border-color:#C9957D; }"
            "QPushButton:checked { background-color:#DFF2EA; color:#376553; "
            "border-color:#86BDA8; }"
        )
        self.streaming_mode_button.setChecked(bool(self.value("stream_hdf5")))
        self.streaming_mode_button.toggled.connect(self._streaming_mode_toggled)
        self._update_streaming_mode_button()
        self._set_tooltip_targets("stream_hdf5", self.streaming_mode_button)
        self.training_buttons.append(self.streaming_mode_button)
        row.addWidget(self.streaming_mode_button)

        self.start_training_button = QtWidgets.QPushButton("Start Training")
        self.start_training_button.setProperty("primary", True)
        self.start_training_button.clicked.connect(self._start_selected_training)
        self.training_buttons.append(self.start_training_button)
        row.addWidget(self.start_training_button)

        artifacts = QtWidgets.QPushButton("Artifacts")
        artifacts.clicked.connect(self._open_artifacts)
        row.addWidget(artifacts)
        row.addStretch(1)
        stop = QtWidgets.QPushButton("Stop")
        stop.setProperty("danger", True)
        stop.clicked.connect(self._stop_current_run)
        row.addWidget(stop)
        controls.body_layout.addLayout(row)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        controls.body_layout.addWidget(self.progress_bar)
        self._last_stage_elapsed = None
        self.stage_timing_label = QtWidgets.QLabel()
        self.stage_timing_label.setWordWrap(True)
        self.stage_timing_label.setStyleSheet("color:#665F75; font-size:10px;")
        self.stage_timing_label.hide()
        controls.body_layout.addWidget(self.stage_timing_label)
        layout.addWidget(controls)

        metrics = QtWidgets.QHBoxLayout()
        metrics.setSpacing(9)
        self.state_value = self._metric_card(metrics, "STATE", "Ready", PALETTE["mint"])
        self.epoch_value = self._metric_card(metrics, "PROGRESS", "Epoch -- / --", PALETTE["blue"])
        self.score_value = self._metric_card(metrics, "NORMALIZED VALIDATION", "Score --", PALETTE["peach"])
        layout.addLayout(metrics)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        analysis = QtWidgets.QWidget()
        analysis_layout = QtWidgets.QVBoxLayout(analysis)
        analysis_layout.setContentsMargins(13, 13, 13, 13)
        live_view = self._make_combo(
            "live_plot",
            tuple(_LIVE_ANALYSIS_VIEWS),
        )
        live_view.setMaximumWidth(165)
        live_view.setFixedHeight(38)
        self.analysis_stage_selector = ScrollSafeComboBox()
        self.analysis_stage_selector.addItem("All Stages", "")
        self.analysis_stage_selector.setMinimumWidth(120)
        self.analysis_stage_selector.setMaximumWidth(180)
        self.analysis_stage_selector.setFixedHeight(38)
        self.analysis_stage_selector.currentIndexChanged.connect(
            self._analysis_stage_changed
        )
        self.analysis_metric_button = QtWidgets.QToolButton()
        self.analysis_metric_button.setObjectName("analysisMetricButton")
        self.analysis_metric_button.setIcon(
            self.style().standardIcon(
                QtWidgets.QStyle.StandardPixmap.SP_FileDialogDetailedView
            )
        )
        self.analysis_metric_button.setIconSize(QtCore.QSize(15, 15))
        self.analysis_metric_button.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.analysis_metric_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.analysis_metric_button.setMinimumWidth(118)
        self.analysis_metric_button.setMaximumWidth(180)
        self.analysis_metric_button.setFixedHeight(38)
        self.analysis_metric_menu = QtWidgets.QMenu(self.analysis_metric_button)
        self.analysis_metric_menu.setObjectName("analysisMetricMenu")
        self.analysis_metric_menu.setMinimumWidth(270)
        self.analysis_metric_button.setMenu(self.analysis_metric_menu)
        self.analysis_epoch_selector = ScrollSafeComboBox()
        self.analysis_epoch_selector.setObjectName("analysisEpochSelector")
        self.analysis_epoch_selector.addItem("Latest", 0)
        self.analysis_epoch_selector.setMaxVisibleItems(16)
        self.analysis_epoch_selector.setMinimumWidth(100)
        self.analysis_epoch_selector.setMaximumWidth(112)
        self.analysis_epoch_selector.setFixedHeight(38)
        self.analysis_epoch_selector.currentIndexChanged.connect(
            lambda _index: self._render_live_dashboard()
        )
        self._analysis_controls = tuple((QtWidgets.QLabel(label), widget) for label,widget in (
            ("View", live_view), ("Stage", self.analysis_stage_selector),
            ("Metrics", self.analysis_metric_button), ("Epoch", self.analysis_epoch_selector)))
        self._analysis_bar = QtWidgets.QGridLayout()
        self._analysis_bar.setHorizontalSpacing(8)
        analysis_layout.addLayout(self._analysis_bar)
        self._arrange_analysis_bar(0)
        self.analysis_stage_summary = QtWidgets.QLabel("Stage: current run")
        self.analysis_stage_summary.setWordWrap(True)
        self.analysis_stage_summary.setStyleSheet(
            "color:#665E70; background:#F5F0F8; border-radius:9px; "
            "padding:6px 9px; font-size:10px;"
        )
        analysis_layout.addWidget(self.analysis_stage_summary)
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            self.figure = Figure(figsize=(11.0, 5.6), dpi=100, facecolor="#FFFDFE")
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.canvas.setMinimumHeight(240)
            self.analysis_canvas_scroll = QtWidgets.QScrollArea()
            # The canvas is sized explicitly from the plot grid. Letting the
            # scroll area resize it at the same time creates a scrollbar-width
            # feedback loop that progressively narrows repeated redraws.
            self.analysis_canvas_scroll.setWidgetResizable(False)
            self.analysis_canvas_scroll.setFrameShape(
                QtWidgets.QFrame.Shape.NoFrame
            )
            self.analysis_canvas_scroll.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignTop
            )
            self.analysis_canvas_scroll.setHorizontalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            self.analysis_canvas_scroll.setVerticalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            self.analysis_canvas_scroll.setWidget(self.canvas)
            self._analysis_viewport_widget = self.analysis_canvas_scroll.viewport()
            self._analysis_viewport_widget.installEventFilter(self)
            analysis_layout.addWidget(self.analysis_canvas_scroll, 1)
        except Exception as exc:
            self.figure = None
            self.canvas = None
            unavailable = QtWidgets.QLabel(f"Live charts unavailable: {exc}")
            unavailable.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            analysis_layout.addWidget(unavailable, 1)
        self.tabs.addTab(analysis, "Live Analysis")

        log_page = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_page)
        log_layout.setContentsMargins(11, 11, 11, 11)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setObjectName("trainingLog")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.log_view.setStyleSheet(
            f"QPlainTextEdit#trainingLog {{ background-color: {PALETTE['terminal']}; "
            "color: #DDE4F0; border: none; border-radius: 13px; padding: 12px; "
            "font-family: Menlo; font-size: 11px; }"
        )
        log_layout.addWidget(self.log_view)
        self.tabs.addTab(log_page, "Training Log")
        layout.addWidget(self.tabs, 1)
        self._render_live_dashboard()
        return panel

    def _metric_card(
        self, layout: QtWidgets.QHBoxLayout, title: str, value: str, color: str
    ) -> QtWidgets.QLabel:
        frame = QtWidgets.QFrame()
        frame.setStyleSheet(f"QFrame {{ background:{color}; border-radius:17px; }}")
        box = QtWidgets.QVBoxLayout(frame)
        box.setContentsMargins(14, 11, 14, 12)
        box.setSpacing(3)
        name = QtWidgets.QLabel(title)
        name.setStyleSheet("color:#817989; font-size:9px; font-weight:700;")
        content = QtWidgets.QLabel(value)
        content.setStyleSheet("color:#3B3544; font-size:15px; font-weight:700;")
        box.addWidget(name)
        box.addWidget(content)
        layout.addWidget(frame, 1)
        return content

    def _make_file_field(self, key: str, title: str, mode: str) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget()
        row.setStyleSheet("background: transparent;")
        layout = QtWidgets.QGridLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)
        label = QtWidgets.QLabel(title)
        label.setStyleSheet("font-weight:600; color:#4E4659;")
        entry = QtWidgets.QLineEdit(str(GUI_DEFAULTS[key]))
        browse = QtWidgets.QPushButton("Browse")
        browse.setFixedWidth(78)
        browse.clicked.connect(lambda _checked=False, name=key, kind=mode: self._browse(name, kind))
        layout.addWidget(label, 0, 0, 1, 2)
        layout.addWidget(entry, 1, 0)
        layout.addWidget(browse, 1, 1)
        self.controls[key] = entry
        self.field_rows[key] = row
        self._set_tooltip_targets(key, row, label, entry, browse)
        return row

    def _add_field_grid(
        self,
        card: Card,
        specs: Sequence[Tuple[str, str, Optional[Sequence[str]]]],
    ) -> QtWidgets.QGridLayout:
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(11)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(0, 1)
        if len(specs) > 1:
            grid.setColumnStretch(1, 1)
        for index, (key, title, items) in enumerate(specs):
            row, column = divmod(index, 2)
            field = QtWidgets.QWidget()
            field.setStyleSheet("background: transparent;")
            box = QtWidgets.QVBoxLayout(field)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(5)
            label = QtWidgets.QLabel(title)
            label.setWordWrap(True)
            label.setStyleSheet("font-weight:600; color:#514958;")
            control = self._make_combo(key, items) if items is not None else self._make_line_edit(key)
            box.addWidget(label)
            box.addStretch(1)
            box.addWidget(control)
            grid.addWidget(field, row, column)
            self.field_rows[key] = field
            self._set_tooltip_targets(key, field, label, control)
        card.body_layout.addLayout(grid)
        return grid

    def _make_line_edit(self, key: str) -> QtWidgets.QLineEdit:
        control = QtWidgets.QLineEdit(str(GUI_DEFAULTS[key]))
        rule = GUI_NUMERIC_RULES.get(key)
        if rule is not None:
            if rule.kind == "int":
                lower = int(rule.minimum) if rule.minimum is not None else -2147483648
                upper = int(rule.maximum) if rule.maximum is not None else 2147483647
                validator: QtGui.QValidator = QtGui.QIntValidator(
                    lower, upper, control
                )
            else:
                validator = QtGui.QDoubleValidator(control)
                validator.setNotation(
                    QtGui.QDoubleValidator.Notation.ScientificNotation
                )
                # Range enforcement remains in the strict preflight so users
                # can naturally replace a value via intermediate text states.
            control.setValidator(validator)
            control.setProperty("numericParameter", True)
        self.controls[key] = control
        return control

    def _make_combo(self, key: str, items: Sequence[str]) -> QtWidgets.QComboBox:
        control = ScrollSafeComboBox()
        control.addItems([str(item) for item in items])
        configured = str(GUI_DEFAULTS[key])
        control.setCurrentText(configured if control.findText(configured) >= 0 else str(items[0]))
        self.controls[key] = control
        return control

    def _make_toggle_tile(self, key: str, title: str) -> ToggleTile:
        tile = ToggleTile(title)
        tile.setChecked(bool(GUI_DEFAULTS[key]))
        self.controls[key] = tile
        self.field_rows[key] = tile
        self._set_tooltip_targets(key, tile, tile.label, tile.status_tag, tile.switch)
        return tile

    def _set_tooltip_targets(self, key: str, *widgets: QtWidgets.QWidget) -> None:
        for widget in widgets:
            widget.setProperty("parameterKey", key)
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_AlwaysShowToolTips, True)
            widget.installEventFilter(self._tooltip_filter)

    def value(self, key: str) -> Any:
        control = self.controls[key]
        if isinstance(control, QtWidgets.QLineEdit):
            return control.text().strip()
        if isinstance(control, QtWidgets.QComboBox):
            return control.currentText()
        if isinstance(control, ToggleTile):
            return control.isChecked()
        raise TypeError(f"Unsupported GUI control for {key}: {type(control).__name__}")

    def set_value(self, key: str, value: Any, *, remember: bool = True) -> None:
        if self._auto_search_running and key != "live_plot":
            return
        control = self.controls.get(key)
        if control is None:
            return
        blocker = QtCore.QSignalBlocker(control)
        switch_blocker = None
        changed_text = False
        if isinstance(control, QtWidgets.QLineEdit):
            if remember and key in self._legacy_loss_preferences:
                self._legacy_loss_preferences[key] = str(value)
                if key in self._control_disabled_reasons and not self._signal_guard:
                    value = "0.0"
                self._gui_controller.values[key] = str(value)
            changed_text = control.text() != str(value)
            control.setText(str(value))
        elif isinstance(control, QtWidgets.QComboBox):
            text = str(value)
            if key == "live_plot" and text == "Multi-Task":
                text = "MAE History"
            index = control.findText(text)
            if index >= 0:
                control.setCurrentIndex(index)
            else:
                if key == "cpu_threads":
                    control.setCurrentText("auto")
                    raise ValueError(
                        f"requested {value!r} exceeds this machine's selectable "
                        f"range (1-{self.backend._available_cpu_threads()}); using auto"
                    )
                raise ValueError(
                    f"Unsupported value {value!r} for {key}; "
                    f"expected one of {[control.itemText(i) for i in range(control.count())]}"
                )
        elif isinstance(control, ToggleTile):
            switch_blocker = QtCore.QSignalBlocker(control.switch)
            checked = self.backend._coerce_config_bool(value)
            control.setChecked(checked)
            if remember and key in self._legacy_physics_preferences:
                self._legacy_physics_preferences[key] = checked
        blocker.unblock()
        if switch_blocker is not None:
            switch_blocker.unblock()
        if (changed_text and self._dataset_signals_ready and not self._signal_guard
                and key in {"dataset", "static_data", "response_data"}):
            self._dataset_selection_changed(key)
        if key == "stream_hdf5" and hasattr(self, "streaming_mode_button"):
            mode_blocker = QtCore.QSignalBlocker(self.streaming_mode_button)
            self.streaming_mode_button.setChecked(bool(value))
            mode_blocker.unblock()
            self._update_streaming_mode_button()
        if remember and not self._signal_guard and not self._socket_sync_guard:
            changed = self._sync_main_socket_field(key)
            if changed and (key in self._socket_mirror_ids or key in {"force_loss", "stress_loss"}):
                self._refresh_architecture_state()
                self._refresh_tooltips()
        if key == "live_plot" and getattr(self, "canvas", None) is not None:
            self._sync_analysis_metric_menu(force=True)
            self._sync_analysis_epoch_selector(reset_to_latest=False)
            self._render_live_dashboard()

    def _set_selected_training_mode(self, mode: str, *, refresh=True) -> None:
        selected = str(mode).strip().lower()
        if selected not in _M2D_MODES:
            raise ValueError(f"Unsupported GUI training mode: {mode!r}")
        changed = getattr(self, "_selected_training_mode", None) != selected
        self._selected_training_mode = selected
        button = getattr(self, "training_mode_buttons", {}).get(selected)
        if button is not None and not button.isChecked():
            blocker = QtCore.QSignalBlocker(button)
            button.setChecked(True)
            blocker.unblock()
        if refresh and self._dataset_profile is not None and not self._dataset_pending:
            # Imported pretrain profiles retain their data preference until an
            # explicit L1 source is selected.
            previous = self._preferred_training_modes.get(self._dataset_profile)
            if not (selected == "base" and previous == "pretrain" and self.value("m2d_base_partition") == "auto"):
                self._preferred_training_modes[self._dataset_profile] = selected
        if changed and refresh and hasattr(self, "start_training_button"):
            self._invalidate_auto_result("Training mode changed")
            self._refresh_architecture_state()
            self._refresh_search_table()
            self.estimate_timer.start()

    def _start_selected_training(self) -> None:
        if self._training_running or self._dataset_pending or self._dataset_error:
            return
        if self._dataset_signature != self._current_dataset_signature():
            self._schedule_dataset_scan()
            return
        if self._selected_training_mode == "full_chain":
            self._run_full_chain()
        else:
            self._start_training(self._selected_training_mode)

    def _update_streaming_mode_button(self) -> None:
        if not hasattr(self, "streaming_mode_button"):
            return
        streamed = self.streaming_mode_button.isChecked()
        self.streaming_mode_button.setText(
            "Streaming ON" if streamed else "Full Load"
        )
        self.streaming_mode_button.setAccessibleName(
            "Streaming training enabled" if streamed else "Full dataset loading enabled"
        )

    def _streaming_mode_toggled(self, checked: bool) -> None:
        self.set_value("stream_hdf5", bool(checked))
        self._update_streaming_mode_button()
        self._parameter_changed("stream_hdf5")

    def _streaming_setting_toggled(self, checked: bool) -> None:
        if not hasattr(self, "streaming_mode_button"):
            return
        blocker = QtCore.QSignalBlocker(self.streaming_mode_button)
        self.streaming_mode_button.setChecked(bool(checked))
        blocker.unblock()
        self._update_streaming_mode_button()

    def _enforce_spin_cutoff_bound(self) -> bool:
        """Clamp stale/imported magnetic cutoffs to the current local graph."""
        if "r_max" not in self.controls or "spin_cutoff" not in self.controls:
            return False
        try:
            local_cutoff = float(self.value("r_max"))
            magnetic_cutoff = float(self.value("spin_cutoff"))
            bounded = self.backend._compatible_spin_cutoff(
                local_cutoff, magnetic_cutoff
            )
        except (TypeError, ValueError):
            return False
        if math.isclose(bounded, magnetic_cutoff, rel_tol=0.0, abs_tol=1e-12):
            return False
        self.set_value("spin_cutoff", f"{bounded:.12g}")
        return True

    def _cutoff_editing_finished(self) -> None:
        if not self._enforce_spin_cutoff_bound():
            return
        self._refresh_tooltips()
        self._refresh_search_table()
        self.estimate_timer.start()

    def current_values(self) -> Dict[str, Any]:
        return {key: self.value(key) for key in self.controls}

    def _update_thread_policy_label(self) -> None:
        if not hasattr(self, "thread_policy_label"):
            return
        requested_device = str(self.value("device") or "auto").strip().lower()
        resolved_device = (
            self.backend._default_device_name()
            if requested_device == "auto"
            else requested_device
        )
        try:
            policy = self.backend._resolve_cpu_thread_policy(
                self.value("cpu_threads"), torch.device("cpu" if resolved_device == "mlx" else resolved_device)
            )
            suffix = (
                "all available CPU threads"
                if policy["source"] == "auto-cpu-all"
                else "bounded accelerator helper pool"
                if str(policy["source"]).endswith("-helper")
                else str(policy["source"])
            )
            self.thread_policy_label.setText(
                f"Runtime thread policy: {policy['effective']} / "
                f"{policy['available']} CPU threads ({suffix})."
            )
        except Exception as exc:
            self.thread_policy_label.setText(f"Runtime thread policy is invalid: {exc}")

    def _connect_reactivity(self) -> None:
        dataset_keys = {"dataset", "static_data", "response_data"}
        architecture_keys = self.architecture_tiles.keys() | self._socket_mirror_ids.keys()
        for key, control in self.controls.items():
            if isinstance(control, QtWidgets.QLineEdit):
                if key in dataset_keys:
                    control.textChanged.connect(lambda _text, name=key: self._dataset_selection_changed(name))
                else:
                    control.textChanged.connect(lambda _text, name=key: self._parameter_changed(name))
                if key in {"r_max", "spin_cutoff"}:
                    control.editingFinished.connect(self._cutoff_editing_finished)
            elif isinstance(control, QtWidgets.QComboBox):
                control.currentTextChanged.connect(lambda _text, name=key: self._parameter_changed(name))
            elif isinstance(control, ToggleTile) and key not in architecture_keys:
                control.toggled.connect(lambda _checked, name=key: self._parameter_changed(name))
                if key == "stream_hdf5":
                    control.toggled.connect(self._streaming_setting_toggled)

    def _parameter_changed(self, key: str) -> None:
        if self._signal_guard or (self._auto_search_running and key != "live_plot"):
            return
        self._update_numeric_control_state(key)
        # L1 architecture keys are shared by every dataset: mirror them into
        # the legacy preference holders used by imported settings.
        if key in _SHARED_L1_CONTROLS:
            if key == "m2d_l1_symmetry":
                parity, rank3 = _M2D_L1_SYMMETRIES[self.value(key)]
                self._legacy_physics_preferences.update(e3mu_use_parity=parity, e3mu_use_l3=rank3)
            else:
                self._legacy_physics_preferences["enable_continuous_chem"] = self.value(key)
            self._refresh_architecture_state()
            self._invalidate_auto_result("L1 architecture changed")
            self._refresh_tooltips()
            self._refresh_search_table()
            self.estimate_timer.start()
            return
        if key in {"epochs", "joint_stages", "lr"}:
            self._refresh_stage_epochs(False)
        if key in {"rbf_type", "chem_max_z"}:
            self._describe_l1_architecture()
        if key in self._legacy_loss_preferences:
            self._legacy_loss_preferences[key] = self.value(key)
            self._gui_controller.values[key] = self.value(key)
        if key == "gap_threshold_mode":
            self._gui_controller.values[key] = _gap_threshold_mode(self.value(key))
        if self._sync_main_socket_field(key) or key in {"force_loss", "stress_loss", "gap_threshold_mode"}:
            self._refresh_architecture_state()
            self._refresh_tooltips()
            self._refresh_search_table()
            self.estimate_timer.start()
        if key in {"base_ckpt", "auto_pad_2d_vacuum", "vacuum_padding_angstrom"}:
            self._refresh_unified_controls()
            self.estimate_timer.start()
        if key in {"device", "dtype", "cpu_threads"}:
            self._update_thread_policy_label()
        if key.startswith("auto_") or key.startswith("w_"):
            self._invalidate_auto_result("Training or search settings changed")
            self._refresh_search_table()

        try:
            if key in {"qeq_gaussian_molecular", "film_zero_field", "qeq_molecular_hardness_min", "deq_permanent_interactions",
                       "weight_decay", "ema_decay"}:
                self._invalidate_auto_result("Training or physics settings changed")
                self._refresh_architecture_state()
                self._refresh_tooltips()
                self._refresh_search_table()
            if key in {"device", "dtype", "cpu_threads"} and hasattr(self, "thread_policy_label"):
                self._update_thread_policy_label()
            if key in {
                "r_max", "num_channels", "num_interactions", "num_radial_basis",
                "dtype", "rbf_type", "field_scale", "spin_cutoff", "waloss_dim",
            }:
                self.estimate_timer.start()
            search_dependencies = {
                "r_max", "num_channels", "num_interactions", "num_radial_basis",
                "field_scale", "lr", "batch_size", "force_huber_delta", "stress_huber_delta",
                "qeq_smearing",
                "qeq_hardness_min", "qeq_pme_smearing",
                "qeq_pme_lr_wavelength", "qeq_stability_floor",
                "deq_alpha_max", "d4_functional", "spin_cutoff",
                "coupling_iterations", "chem_aug_prob",
                "chem_aug_noise_std", "chem_aug_mix_max", "auto_level",
                "auto_trials", "auto_trial_epochs", "auto_subset",
            }
            if key in search_dependencies or key.startswith("w_"):
                self._refresh_tooltips()
                self._refresh_search_table()
            if key == "live_plot":
                self._sync_analysis_metric_menu(force=True)
                self._sync_analysis_epoch_selector(reset_to_latest=False)
                self._render_live_dashboard()
        except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
            # TextChanged emits expected intermediate values such as "" and
            # "1e". Keep the editor responsive; action handlers remain strict.
            self._append_log(
                f"[{self.backend._now()}] Waiting for a valid {key} value: {exc}"
            )

    def _numeric_validation_errors(
        self, keys: Optional[Iterable[str]] = None
    ) -> Dict[str, str]:
        selected = set(GUI_NUMERIC_RULES if keys is None else keys)
        errors: Dict[str, str] = {}
        for name in GUI_NUMERIC_RULES:
            if name not in selected or name not in self.controls:
                continue
            control = self.controls[name]
            # Disabled architecture-dependent values cannot affect the run.
            if not control.isEnabled():
                continue
            try:
                value = self.value(name)
                if name not in _M2D_AUTO_WEIGHT_KEYS or value != "":
                    _parse_gui_numeric_value(name, value)
            except (TypeError, ValueError, OverflowError) as exc:
                errors[name] = str(exc)

        # This dependency is clearer as a field-level validation than as the
        # silent clamp retained solely for old imported configurations.
        if not ({"r_max", "spin_cutoff"} & set(errors)):
            try:
                if bool(self.value("enable_spin")):
                    local_cutoff = float(self.value("r_max"))
                    magnetic_cutoff = float(self.value("spin_cutoff"))
                    if magnetic_cutoff > local_cutoff:
                        errors["spin_cutoff"] = (
                            f"must be <= r_max ({local_cutoff:g})"
                        )
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        return errors

    def _update_numeric_control_state(self, key: str) -> None:
        control = self.controls.get(key)
        if key not in GUI_NUMERIC_RULES or not isinstance(
            control, QtWidgets.QLineEdit
        ):
            return
        invalid = False
        if control.text().strip():
            try:
                _parse_gui_numeric_value(key, control.text())
            except (TypeError, ValueError, OverflowError):
                invalid = True
        control.setProperty("invalidInput", invalid)
        control.style().unpolish(control)
        control.style().polish(control)

    def _validate_numeric_preflight(self, action: str) -> bool:
        errors = self._numeric_validation_errors()
        for name in GUI_NUMERIC_RULES:
            self._update_numeric_control_state(name)
        if not errors:
            return True
        first = next(iter(errors))
        control = self.controls.get(first)
        if control is not None:
            control.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        details = "\n".join(
            f"- {PARAMETER_INFO.get(name).title if name in PARAMETER_INFO else name}: {message}"
            for name, message in errors.items()
        )
        QtWidgets.QMessageBox.critical(
            self,
            f"{action} configuration",
            "Correct the following numeric fields before continuing:\n\n" + details,
        )
        return False

    def _architecture_changed(self, key: str) -> None:
        if self._signal_guard:
            return
        if getattr(self, "_socket_sync_guard", False):
            return
        self._legacy_physics_preferences[key] = bool(self.value(key))
        if key == "enable_pme" and bool(self.value(key)):
            self.set_value("enable_qeq", True)
        if key in {"e3mu_use_l3", "enable_film"} and bool(self.value(key)):
            self.set_value("e3mu_use_parity", True)
        if key == "enable_dmi" and bool(self.value(key)):
            self.set_value("enable_spin", True)
            self.set_value("e3mu_use_parity", True)
        if key == "enable_spin" and not bool(self.value(key)):
            self.set_value("enable_dmi", False)
        self._sync_main_socket_field(key)
        self._invalidate_auto_result("Architecture selection changed")
        self._refresh_architecture_state()
        self._refresh_tooltips()
        self._refresh_search_table()
        self.estimate_timer.start()

    def _schedule_dataset_scan(self) -> None:
        _refresh_ipa_status(self)
        if self.value("static_data") or self.value("response_data"):
            self._separate_toggle.setChecked(True)
        self._dataset_generation += 1
        self._dataset_revision += 1
        self._estimate_generation += 1
        self._dataset_pending = True
        self._dataset_error = ""
        message = "Scanning selected dataset metadata..."
        self.dataset_summary.setText(message)
        self.architecture_summary.setText(message)
        self.model_size_label.setText("Model size: waiting for dataset detection")
        if not self._training_running:
            self.header_progress.setText(message)
        self._invalidate_auto_result("Dataset selection changed")
        self._update_run_availability()
        self._refresh_search_table()
        self.dataset_timer.start()

    def _dataset_selection_changed(self, key: str) -> None:
        if self._signal_guard:
            return
        path, canonical = self.value(key), self.value("dataset")
        # Selecting a legacy input activates the pair. A matching native
        # ground/response companion continues to belong to the canonical input.
        if key != "dataset" and path and Path(path).expanduser().is_file():
            kind = _m2d_file_kind(path)
            first_kind = _m2d_file_kind(canonical)
            matching = ((first_kind == "ground" and key == "response_data" and kind == "response") or
                        (first_kind == "response" and key == "static_data" and kind == "ground"))
            self._signal_guard = True
            try:
                if kind in {"ground", "response", "joint", "mass"} and not matching:
                    self.set_value("dataset", path)
                    self.set_value(key, "")
                elif canonical and not matching:
                    self.set_value("dataset", "")
            finally:
                self._signal_guard = False
        self._schedule_dataset_scan()

    def _refresh_stage_epochs(self, native=False):
        """Summarize the joint fine-tuning cascade from the live epoch fields."""
        try:
            epochs = int(self.value("epochs"))
            schedule = _legacy_joint_cascade(epochs, float(self.value("lr")),
                                             max(1, int(self.value("joint_stages"))))
            stages = [f"L1 Base {epochs}", f"Response {epochs}"] + [
                f"Joint FT {index} · {total}" for index, (total, _) in enumerate(schedule, 1)]
            self.legacy_cascade_summary.setText("Epochs  " + " → ".join(stages))
        except (ValueError, AttributeError):
            if hasattr(self, "legacy_cascade_summary"):
                self.legacy_cascade_summary.clear()

    def _mode_availability(self):
        return _desktop_modes(self._dataset_manifest, self._selected_dataset_fields())

    def _resolved_training_mode(self, allowed):
        preferred = self._preferred_training_modes.get(self._dataset_profile)
        default = "joint"
        return next((mode for mode in (preferred, default, "base", "response", "pretrain")
                     if allowed.get(mode)), None)

    def _update_run_availability(self):
        if not hasattr(self, "start_training_button"):
            return
        pending = self._dataset_pending
        ready = bool(self._capability.get("ready")) and not (self._training_running or pending or self._dataset_error)
        allowed = self._mode_availability()
        resolved = None if pending or self._dataset_error else self._resolved_training_mode(allowed)
        if ready and resolved:
            self._set_selected_training_mode(resolved, refresh=False)
        for mode, button in self.training_mode_buttons.items():
            if mode not in _M2D_MODES:
                button.setVisible(False)
                continue
            button.setText(_M2D_MODES[mode].title)
            button.setVisible(mode != "pretrain")
            button.setEnabled(bool(ready and allowed.get(mode) and mode != "pretrain"))
            tooltip = "Waiting for dataset detection" if pending else (
                _STAGE_HELP.get(mode, "Select this training mode") if allowed.get(mode) else
                "The selected dataset lacks this workflow's required inputs.")
            button.setToolTip(tooltip)
        can_run = bool(ready and allowed.get(self._selected_training_mode))
        self._stage_help.setText(_STAGE_HELP.get(self._selected_training_mode, "") if can_run else
            "Check the input dataset and labels to see which stages are available.")
        self.start_training_button.setEnabled(can_run)
        self.auto_run_button.setEnabled(can_run)
        self.streaming_mode_button.setEnabled(ready)
        self._update_streaming_mode_button()
        for index, (page, _color) in enumerate(self.PAGE_SPECS):
            if page == "Data":
                continue
            editable = not (pending or self._dataset_error)
            if self._auto_search_running and page != "Search":
                editable = False
            self.page_stack.widget(index).widget().setEnabled(editable)


    def _refresh_unified_controls(self) -> None:
        """Unified refresh driven by the shared controller and manifest."""
        self._update_run_availability()
        manifest = self._dataset_manifest
        states = self._gui_controller.resolve()
        router = self._gui_controller.registry.router
        self.socket_panel.apply_states(states)
        self._gui_controller.values["active_sockets"] = ",".join(router.enabled_ids(states))
        if manifest is None:
            self._architecture_disabled_reasons.clear()
            self._control_disabled_reasons.clear()
            for key in _M2D_ARCH_FIELDS:
                if key in self.field_rows:
                    self.field_rows[key].setEnabled(True)
            return
        self._refresh_stage_epochs(False)
        self.field_rows["rbf_type"].setEnabled(True)
        self.field_rows["force_loss"].setEnabled(True)
        self.field_rows["force_huber_delta"].setEnabled(True)
        self.field_rows["stress_loss"].setEnabled(True)
        self.field_rows["static_data"].setVisible(True)
        self.field_rows["response_data"].setVisible(True)
        self._architecture_disabled_reasons.clear()
        self._control_disabled_reasons.clear()
        self.dataset_summary.setText(_desktop_coverage(manifest))
        self.dataset_summary.setToolTip("\n".join(manifest.summary_lines()))
        self.architecture_summary.setText("")

    def _set_l1_symmetry_availability(self, classic):
        combo = self.controls["m2d_l1_symmetry"]
        item = combo.model().item(combo.findText("so3"))
        if item is not None:
            item.setEnabled(classic)

    def _describe_l1_architecture(self, *, active=True):
        symmetry = self.value("m2d_l1_symmetry")
        if not active:
            self.l1_architecture_status.setText("This run trains L2. Full Chain can carry a frozen L1 into its response stage.")
            return
        radial = "gaussian" if symmetry == "so3" else self.value("rbf_type")
        chemistry = (f"periodic-table descriptors through Z={self.value('chem_max_z')}"
                     if symmetry != "so3" and self.value("m2d_continuous_chem") else "element embeddings")
        label = _L1_SYMMETRY_LABELS[symmetry]
        if symmetry == "so3":
            has_generic_parent = bool(self.value("base_ckpt"))
            label += " · follows checkpoint parity" if has_generic_parent else " with inversion averaging"
        self.l1_architecture_status.setText(f"L1 {label} · {radial} radial basis · {chemistry}")

    def _restore_native_architecture_values(self):
        """Retained hook: the unified adapter no longer restores native fields."""
        return


    def _sync_search_stage(self):
        """The unified adapter searches one stage; the selector stays hidden."""
        self.search_stage_row.hide()
        self.clear_search_stage_button.setVisible(False)
        self._native_search_scope = None
        return None

    def _clear_search_stage_overrides(self):
        self._invalidate_auto_result("Cleared search overrides")
        self._refresh_search_table()


    def _search_stage_changed(self, _index):
        if self._auto_search_running:
            return
        self._invalidate_auto_result("Search stage changed")
        self._refresh_search_table()

    def _architecture_values(self) -> Dict[str, Any]:
        values = self.current_values()
        for key in self.backend.ARCHITECTURE_SWITCH_PARAMETERS:
            values[key] = bool(values.get(key, False))
        return values

    def _refresh_architecture_state(self) -> None:
        self._refresh_unified_controls()
        availability = self.backend.architecture_switch_availability(self._capability)
        current = self.current_values()
        controller = self._gui_controller
        manifest = self._dataset_manifest
        router = controller.registry.router
        states = controller.resolve()
        state_by_id = {state.socket_id: state for state in states}
        if manifest is not None and manifest.ready:
            for socket_id, key in SOCKET_MODEL_FLAGS.items():
                state = state_by_id[socket_id]
                availability[key] = (state.state != SOCKET_UNAVAILABLE, state.reason)
                current[key] = state.enabled
        pme_notice = router.pme_notice(manifest, _coerce_config_bool(controller.values.get("auto_pad_2d_vacuum", False)))
        if pme_notice:
            availability["enable_pme"] = (False, pme_notice)
        if manifest is not None and not current["enable_qeq"]:
            availability["enable_pme"] = (False, "Ewald requires the charge equilibration socket.")
        values = {key: bool(current.get(key, False)) and availability.get(key, (True, ""))[0]
                  for key in self.backend.ARCHITECTURE_SWITCH_PARAMETERS}
        self._architecture_disabled_reasons.clear()
        for key, tile in self.architecture_tiles.items():
            allowed, reason = availability.get(key, (True, "Supported"))
            if key == "enable_dmi" and not values["enable_spin"]:
                allowed, reason = False, "DMI is part of the spin Hamiltonian and requires Spin."
            if key == "enable_film" and not any(values[name] for name in
                                               ("enable_qeq", "enable_pme", "enable_deq", "enable_d4", "enable_spin")):
                allowed, reason = False, "FiLM requires an active electric or spin domain."
            values[key] = values[key] and allowed
            self.set_value(key, values[key], remember=False)
            tile.setEnabled(allowed)
            if not allowed:
                self._architecture_disabled_reasons[key] = reason
            tile.set_status("enabled" if values[key] else "available" if allowed else "unavailable")

        # Hard physical dependencies remain selected and locked.
        forced: Dict[str, str] = {}
        if bool(values.get("enable_pme")):
            self.set_value("enable_qeq", True, remember=False)
            forced["enable_qeq"] = "Ewald solves long-range electrostatics inside QEq."
        if bool(values.get("e3mu_use_l3")) or bool(values.get("enable_film")):
            self.set_value("e3mu_use_parity", True, remember=False)
            forced["e3mu_use_parity"] = "L=3 and FiLM require the parity-aware backbone."
        if bool(values.get("enable_spin")) and bool(values.get("enable_dmi")):
            self.set_value("e3mu_use_parity", True, remember=False)
            forced["e3mu_use_parity"] = "Spin DMI requires polar/axial parity separation."
        for key, reason in forced.items():
            self.architecture_tiles[key].setEnabled(False)
            self._architecture_disabled_reasons[key] = reason
            self.architecture_tiles[key].set_status("required")

        for key, socket_id in self._socket_mirror_ids.items():
            state = state_by_id[socket_id]
            available = state.state != SOCKET_UNAVAILABLE
            tile = self._socket_mirror_tiles[socket_id]
            self.set_value(key, state.enabled, remember=False)
            tile.setEnabled(available)
            tile.set_status("enabled" if state.enabled else "available" if available else "unavailable")
            if not available:
                self._architecture_disabled_reasons[key] = state.reason

        values = self._architecture_values()
        parity = bool(values["e3mu_use_parity"])
        rank3 = bool(values["e3mu_use_l3"])
        if not parity:
            self.set_value("enable_continuous_chem", False, remember=False)
            values["enable_continuous_chem"] = False
        requires_o3 = values["enable_film"] or (values["enable_spin"] and values["enable_dmi"])
        self._set_l1_symmetry_availability(not requires_o3)
        symmetry = "o3-l3" if rank3 else "o3" if parity else "so3"
        self.set_value("m2d_l1_symmetry", symmetry, remember=False)
        self.set_value("m2d_continuous_chem", values["enable_continuous_chem"], remember=False)
        self.field_rows["m2d_continuous_chem"].setEnabled(parity and self.architecture_tiles["enable_continuous_chem"].isEnabled())
        self._describe_l1_architecture()
        relevance = self.backend.architecture_parameter_relevance(values)
        self._control_disabled_reasons.clear()
        fallback = self.backend.dataset_loss_parameter_availability(self._capability) if manifest is None else {}
        for key in dict.fromkeys((*relevance, *self.loss_keys, *_GUI_HUBER_CONTROLS, "gap_fixed_threshold")):
            row = self.field_rows.get(key)
            if row is None:
                continue
            relevant, reason = relevance.get(key, (True, ""))
            if relevant:
                relevant, reason = _gui_huber_status(key, values)
            if key == "gap_fixed_threshold":
                relevant = _gap_threshold_mode(current["gap_threshold_mode"]) == "fixed"
                reason = "" if relevant else "Available in fixed threshold mode."
            if key in self._legacy_loss_preferences:
                available, label_reason = router.loss_field_status(key, manifest, states)
                if available and manifest is None:
                    available, label_reason = fallback.get(key, (True, ""))
                if relevant:
                    relevant, reason = available, label_reason
                self.set_value(key, self._legacy_loss_preferences[key] if relevant else "0.0",
                               remember=False)
                controller.values[key] = self.value(key)
            row.setEnabled(relevant)
            if not relevant:
                self._control_disabled_reasons[key] = reason

        architecture_keys = (*self.backend.ARCHITECTURE_SWITCH_PARAMETERS, *self._socket_mirror_ids)
        active = [
            PARAMETER_INFO[key].title
            for key in architecture_keys
            if bool(values.get(key))
        ]
        locked = [
            PARAMETER_INFO[key].title
            for key in architecture_keys
            if key in self._architecture_disabled_reasons
        ]
        message = "Active architecture: " + (", ".join(active) if active else "basic L1/L2 backbone") + "."
        if locked:
            message += " Locked by data/dependencies: " + ", ".join(locked) + "."
        self.architecture_summary.setText(message)

    def _tooltip_html(self, key: str) -> str:
        info = PARAMETER_INFO.get(key)
        if info is None:
            return key
        try:
            ranges = self.backend.dynamic_parameter_reference_ranges(
                self.current_values(), self._capability
            )
        except (TypeError, ValueError, OverflowError, ArithmeticError):
            ranges = {}
        reference = ranges.get(key, info.reference)
        reason = self._control_disabled_reasons.get(
            key, self._architecture_disabled_reasons.get(key, "")
        )
        control = self.controls.get(key)
        if isinstance(control, ToggleTile):
            if key in self._architecture_disabled_reasons:
                status = control.status_tag.accessibleName() or "Unavailable"
            else:
                status = "Enabled" if control.isChecked() else "Available"
        else:
            status = "Unavailable" if reason else "Available"
        state_text = (
            f"<br><b style='color:#6C5A9E'>Status:</b> {status}"
            + (f" - {reason}" if reason else "")
        )
        return (
            f"<div style='width:390px; color:#302C3C; background-color:#F4EFFB'>"
            f"<b style='font-size:13px'>{info.title}</b><br>"
            f"<b>Purpose:</b> {info.purpose}<br>"
            f"<b>Physical principle:</b> {info.principle}<br>"
            f"<b>Recommended range:</b> {reference}<br>"
            f"<b>Dependencies:</b> {info.dependency}{state_text}</div>"
        )

    def _refresh_tooltips(self) -> None:
        for key, control in self.controls.items():
            tooltip = self._tooltip_html(key)
            control.setToolTip(tooltip)
            row = self.field_rows.get(key)
            if row is not None:
                row.setToolTip(tooltip)
            if isinstance(control, ToggleTile):
                control.label.setToolTip(tooltip)
                control.switch.setToolTip(tooltip)
                control.status_tag.setToolTip(tooltip)

    def _selected_dataset_fields(self):
        return tuple(str(self.value(k) or "").strip() for k in ("dataset", "static_data", "response_data"))

    def _current_dataset_signature(self):
        return _desktop_dataset_signature(self._selected_dataset_fields(), self._imported_train_payload.get("companion"))

    def _start_dataset_scan(self) -> None:
        self._dataset_generation += 1
        generation = self._dataset_generation
        signature = self._current_dataset_signature()
        if not any(signature[:3]):
            self._apply_dataset_result(generation, {"ready":False, "signature":signature}, "")
            return
        def receive(capability, error):
            self.bus.dataset_ready.emit(generation, capability, error)
        _desktop_scan(signature, self._dataset_cache, receive)

    @QtCore.pyqtSlot(int, object, str)
    def _apply_dataset_result(self, generation: int, capability: object, error: str) -> None:
        """Apply one dataset scan result through the shared manifest."""
        if generation != self._dataset_generation:
            return
        capability = dict(capability) if isinstance(capability, dict) else {"ready": False}
        if capability.get("signature") != self._current_dataset_signature():
            self._schedule_dataset_scan()
            return
        self._dataset_pending = False
        self._dataset_error = error
        self._capability = capability
        _refresh_ipa_status(self,capability)
        self._dataset_signature = capability["signature"]
        manifest = capability.get("manifest")
        if not isinstance(manifest, DatasetManifest):
            manifest = None
        self._dataset_manifest = manifest
        self._gui_controller.set_dataset_manifest(manifest)
        if self._gui_controller.registry.router.pme_notice(
            manifest, _coerce_config_bool(self._gui_controller.values.get("auto_pad_2d_vacuum", False))
        ):
            self.set_value("enable_pme", False, remember=False)
            self.socket_panel.apply_socket_state({"controls": {"enable_pme": False}}, notify=False)
        self._dataset_profile = (
            "manifest" if manifest is not None and manifest.ready else "")
        if self._dataset_profile:
            if self._imported_training_mode is not None:
                self._preferred_training_modes[self._dataset_profile] = self._imported_training_mode
                self._imported_training_mode = None
        self._refresh_architecture_state()
        if error:
            self.dataset_summary.setText(f"Dataset scan failed: {error}")
            self.architecture_summary.setText("Dataset detection failed. Check the selected inputs in Data.")
            self.model_size_label.setText("Model size unavailable until dataset detection succeeds")
            if not self._training_running:
                self.header_progress.setText("Dataset needs attention")
        elif not bool(self._capability.get("ready")):
            self.dataset_summary.setText("Select a dataset to inspect its physical capabilities.")
            self.model_size_label.setText("Model size: select a dataset")
            if not self._training_running:
                self.header_progress.setText("Select a dataset to begin")
        elif not self._training_running:
            self.header_progress.setText("Dataset ready · " + _M2D_MODES[self._selected_training_mode].title)
        self._refresh_tooltips()
        self._refresh_search_table()
        if self._capability.get("ready") and not error:
            self.estimate_timer.start()


    def _merged_gui_values(self) -> Dict[str, Any]:
        # Mirror tiles render resolved state. Keep the controller's requested
        # overrides intact when a dataset makes a socket unavailable.
        return {**GUI_DEFAULTS,
                **{k: v for k, v in self._gui_controller.values.items() if v is not None},
                **{k: v for k, v in self.current_values().items() if k not in self._socket_mirror_ids}}

    def _model_config(self) -> Any:
        return _desktop_model(self._merged_gui_values(), self._capability, self._imported_train_payload.get("model"))

    def _start_parameter_estimate(self) -> None:
        if self._training_running or self._dataset_pending or self._dataset_error or not self._capability.get("ready"):
            return
        self._estimate_generation += 1
        generation = self._estimate_generation
        try:
            cfg = self._model_config()
            elements = list(self._capability.get("elements", [])) or [1]
        except Exception as exc:
            self.model_size_label.setText(f"Model size waiting for valid settings: {exc}")
            return
        self.model_size_label.setText("Model size: estimating current configuration...")

        def estimate() -> None:
            try:
                result = self.backend.estimate_model_parameter_count(cfg, elements)
                self.bus.estimate_ready.emit(generation, result, "")
            except Exception as exc:
                self.bus.estimate_ready.emit(
                    generation, {}, f"{type(exc).__name__}: {exc}"
                )

        threading.Thread(target=estimate, daemon=True).start()


    @QtCore.pyqtSlot(int, object, str)
    def _apply_estimate_result(self, generation: int, counts: object, error: str) -> None:
        if generation != self._estimate_generation:
            return
        if error:
            self.model_size_label.setText(f"Model size unavailable: {error}")
            return
        values = dict(counts)
        total = int(values.get("total", 0))
        self.model_size_label.setText(
            f"Exact parameters: {total:,} ({_human_count(total)}) total / "
            f"{int(values.get('trainable', 0)):,} trainable  |  "
            f"L1 {int(values.get('ground', 0)):,}  |  "
            f"L2 {int(values.get('response', 0)):,}  |  "
            f"L3/physics {int(values.get('physics', 0)):,}  |  "
            f"{int(values.get('elements', 0))} element type{'s' if int(values.get('elements', 0)) != 1 else ''}"
        )

    def _active_socket_ids(self) -> Tuple[str, ...]:
        return self._gui_controller.active_socket_ids()

    def _common_train_kwargs(self) -> Dict[str, Any]:
        return self._train_kwargs_for_mode("joint")

    def _train_kwargs_for_mode(self, mode: str):
        return _desktop_train_kwargs(self._gui_controller, self._merged_gui_values(), self._capability,
                                     self._imported_train_payload, mode)

    def _validate_paths(self, mode: str) -> None:
        dataset = str(self.value("dataset")).strip()
        static = str(self.value("static_data")).strip()
        response = str(self.value("response_data")).strip()
        if dataset:
            if not Path(dataset).expanduser().is_file():
                raise FileNotFoundError(dataset)
            return
        if mode in {"base", "joint"} and not static:
            raise ValueError("Select canonical HDF5 or legacy static data.")
        if mode in {"response", "joint"} and not response:
            raise ValueError("Select canonical HDF5 or legacy response data.")
        for path in (static, response):
            if path and not Path(path).expanduser().is_file():
                raise FileNotFoundError(path)

    def _make_train_config(
        self,
        mode: str,
        *,
        out_ckpt: Optional[str] = None,
        base_ckpt: Optional[str] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> Any:
        values = self.current_values()
        generated = self.backend.TrainConfig(
            mode=mode,
            base_ckpt=str(values["base_ckpt"] if base_ckpt is None else base_ckpt),
            out_ckpt=str(values["out_ckpt"] if out_ckpt is None else out_ckpt),
            epochs=int(values["epochs"] if epochs is None else epochs),
            lr=float(values["lr"] if lr is None else lr),
            **self._train_kwargs_for_mode(mode),
        )
        return generated

    def _set_running(self, running: bool, label: str = "") -> None:
        self._training_running = bool(running)
        if not running:
            self._auto_search_running = False
        # Keep the results table interactive for scrolling and selection.
        search_editable = not self._auto_search_running
        for key in ("auto_level", "auto_trials", "auto_trial_epochs", "auto_subset", "auto_budget_screen"):
            self.field_rows[key].setEnabled(search_editable)
        for button in (self.search_add_button, self.search_remove_button, self.search_reset_button):
            button.setEnabled(search_editable)
        triggers = (self._search_edit_triggers if search_editable
                    else QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.search_table.setEditTriggers(triggers)
        if running:
            self.estimate_timer.stop()
            self._estimate_generation += 1
        for button in (*self.training_buttons, *self.dataset_reset_buttons):
            button.setEnabled(not running)
        for key in ("dataset", "static_data", "response_data", "base_ckpt", "out_ckpt"):
            self.field_rows[key].setEnabled(not running)
        self.auto_run_button.setEnabled(not running)
        confirmation = dict(self._auto_search_report.get("confirmation", {}))
        self.auto_apply_button.setEnabled(
            bool(self._auto_best_params)
            and (not self._auto_search_report or bool(confirmation.get("confirmed", False)))
            and not running
        )
        self._update_run_availability()
        self._sync_search_stage()
        if label:
            self.header_status.setText(label)
            self.state_value.setText(label)

    def _reset_dashboard(self, checkpoint: str, state: str = "Preparing") -> None:
        self._metric_history.clear()
        self._stage_histories.clear()
        self._stage_artifacts.clear()
        self._stage_latest_artifact_epoch.clear()
        self._analysis_snapshots.clear()
        self._analysis_artifact_epochs.clear()
        self._stage_info.clear()
        self._stage_order.clear()
        self._active_stage_id = ""
        self._analysis_metric_preferences.clear()
        self._analysis_metric_menu_names = ()
        self._analysis_metric_checkboxes.clear()
        self._last_live_export_signature = None
        selector = getattr(self, "analysis_stage_selector", None)
        if selector is not None:
            blocker = QtCore.QSignalBlocker(selector)
            selector.clear()
            selector.addItem("All Stages", "")
            blocker.unblock()
        self._artifact_dir = self._artifact_dir_for_checkpoint(checkpoint)
        self.progress_bar.setValue(0)
        self._last_stage_elapsed = None
        self.stage_timing_label.clear()
        self.stage_timing_label.hide()
        self.header_status.setText(state)
        self.header_progress.setText("Preparing data and model")
        self.state_value.setText(state)
        self.epoch_value.setText("Epoch 0 / --")
        self.score_value.setText("Score --")
        if hasattr(self, "analysis_stage_summary"):
            self.analysis_stage_summary.setText("Stage: current run")
        self._sync_analysis_metric_menu(force=True)
        self._sync_analysis_epoch_selector(reset_to_latest=True)
        self._render_live_dashboard()

    @staticmethod
    def _stage_progress_callback(
        callback: Callable[[Dict[str, Any]], None],
        *,
        stage_id: str,
        stage_label: str,
        stage_index: int,
        stage_total: int,
        checkpoint: str,
    ) -> Callable[[Dict[str, Any]], None]:
        """Attach stage identity and wall-clock time, including setup and finalization."""
        started = last_epoch_end = time.monotonic()
        estimate = None
        completed_epochs = 0
        def emit(payload: Dict[str, Any]) -> None:
            nonlocal estimate, last_epoch_end, completed_epochs
            event = dict(payload)
            now = time.monotonic()
            kind = event.get("type")
            elapsed = now - started
            event["stage_elapsed_s"] = elapsed
            if kind == "stage_complete":
                event.update(stage_remaining_s=0., stage_total_s=elapsed)
            elif event.get("native"):
                remaining = event.get("eta_s") if event.get("eta_scope") == "stage" else None
                if remaining is not None:
                    event.update(stage_remaining_s=remaining, stage_total_s=elapsed + remaining)
            else:
                # Traditional train ETA measures train steps only. Project the
                # whole stage from actual full epochs, including validation.
                epoch, epochs = int(event.get("epoch", 0)), int(event.get("epochs", 0))
                if kind == "epoch" and epoch > completed_epochs:
                    duration = (now - last_epoch_end) / (epoch - completed_epochs)
                    estimate = duration if estimate is None else .7 * estimate + .3 * duration
                    last_epoch_end, completed_epochs = now, epoch
                if estimate is not None and epochs:
                    remaining = max(0., estimate * (epochs - completed_epochs) - (now - last_epoch_end))
                    event.update(stage_remaining_s=remaining, stage_total_s=elapsed + remaining)
            event.update(
                {
                    "stage_id": str(stage_id),
                    "stage_label": str(stage_label),
                    "stage_index": int(stage_index),
                    "stage_total": int(stage_total),
                    "stage_checkpoint": str(checkpoint),
                }
            )
            callback(event)

        emit({"type": "stage_start"})
        return emit

    def _activate_stage(self, event: Dict[str, Any]) -> str:
        stage_id = str(event.get("stage_id", "")).strip()
        if not stage_id:
            return ""
        if stage_id not in self._stage_order:
            self._stage_order.append(stage_id)
            selector = getattr(self, "analysis_stage_selector", None)
            if selector is not None:
                label = str(event.get("stage_label", stage_id))
                index = int(event.get("stage_index", len(self._stage_order)))
                total = int(event.get("stage_total", len(self._stage_order)))
                blocker = QtCore.QSignalBlocker(selector)
                selector.addItem(f"{index}/{total} {label}", stage_id)
                blocker.unblock()
        info = self._stage_info.setdefault(stage_id, {})
        info.update(
            {
                key: event[key]
                for key in (
                    "stage_label", "stage_index", "stage_total", "stage_checkpoint"
                )
                if key in event
            }
        )
        self._stage_histories.setdefault(stage_id, [])
        self._active_stage_id = stage_id
        return stage_id

    def _selected_analysis_stage(self) -> str:
        selector = getattr(self, "analysis_stage_selector", None)
        if selector is None:
            return ""
        return str(selector.currentData() or "")

    def _analysis_histories_for_selection(self) -> List[List[Dict[str, Any]]]:
        selected_stage = self._selected_analysis_stage()
        if selected_stage:
            history = self._stage_histories.get(selected_stage, [])
            return [list(history)] if history else []
        histories = [
            list(self._stage_histories.get(stage_id, []))
            for stage_id in self._stage_order
            if self._stage_histories.get(stage_id)
        ]
        return histories or ([list(self._metric_history)] if self._metric_history else [])

    def _available_analysis_metrics(self) -> List[str]:
        view = self.value("live_plot")
        if view == "Optical Spectra":
            return [name for name in _M2D_SPECTRA if any(
                name in event.get("analysis_spectrum_targets", ())
                for history in self._analysis_histories_for_selection() for event in history)]
        return _ordered_plottable_mae_metric_names({
            name
            for history in self._analysis_histories_for_selection()
            for event in history
            for name in (_event_all_mae(event).keys() | event.get("training_mae", {}).keys()
                         if view == "Error & Coverage" else _event_all_mae(event))
        })

    def _update_analysis_metric_button(self) -> None:
        button = getattr(self, "analysis_metric_button", None)
        if button is None:
            return
        names = self._analysis_metric_menu_names
        selected = sum(
            bool(self._analysis_metric_preferences.get(name, True))
            for name in names
        )
        if not names:
            button.setText("No metrics")
            button.setEnabled(False)
        elif selected == len(names):
            button.setText(f"All ({len(names)})")
            button.setEnabled(True)
        else:
            button.setText(f"{selected} / {len(names)}")
            button.setEnabled(True)

    def _sync_analysis_metric_menu(self, *, force: bool = False) -> None:
        menu = getattr(self, "analysis_metric_menu", None)
        if menu is None:
            return
        names = tuple(self._available_analysis_metrics())
        for name in names:
            self._analysis_metric_preferences.setdefault(name, True)
        if not force and names == self._analysis_metric_menu_names:
            self._update_analysis_metric_button()
            return
        self._analysis_metric_menu_syncing = True
        try:
            menu.clear()
            self._analysis_metric_checkboxes.clear()
            self._analysis_metric_menu_names = names
            select_all = menu.addAction("Select all")
            select_all.triggered.connect(
                lambda: self._set_all_analysis_metrics(True)
            )
            clear_all = menu.addAction("Clear selection")
            clear_all.triggered.connect(
                lambda: self._set_all_analysis_metrics(False)
            )
            menu.addSeparator()
            for name in names:
                label = (_M2D_TARGETS[name].title if self.value("live_plot") == "Optical Spectra"
                         else _mae_metric_legend_label(name))
                checkbox = QtWidgets.QCheckBox(label, menu)
                checkbox.setChecked(
                    bool(self._analysis_metric_preferences.get(name, True))
                )
                checkbox.toggled.connect(
                    lambda checked, metric=name: self._analysis_metric_toggled(
                        metric, checked
                    )
                )
                widget_action = QtWidgets.QWidgetAction(menu)
                widget_action.setDefaultWidget(checkbox)
                menu.addAction(widget_action)
                self._analysis_metric_checkboxes[name] = checkbox
        finally:
            self._analysis_metric_menu_syncing = False
        self._update_analysis_metric_button()

    def _set_all_analysis_metrics(self, checked: bool) -> None:
        self._analysis_metric_menu_syncing = True
        try:
            for name in self._analysis_metric_menu_names:
                self._analysis_metric_preferences[name] = bool(checked)
                checkbox = self._analysis_metric_checkboxes.get(name)
                if checkbox is not None:
                    checkbox.setChecked(bool(checked))
        finally:
            self._analysis_metric_menu_syncing = False
        self._update_analysis_metric_button()
        self._render_live_dashboard()

    def _analysis_metric_toggled(self, name: str, checked: bool) -> None:
        self._analysis_metric_preferences[str(name)] = bool(checked)
        if self._analysis_metric_menu_syncing:
            return
        self._update_analysis_metric_button()
        self._render_live_dashboard()

    def _selected_analysis_metrics(
        self, available: Optional[Sequence[str]] = None
    ) -> List[str]:
        names = list(available) if available is not None else list(
            self._analysis_metric_menu_names
        )
        return [
            name for name in names
            if bool(self._analysis_metric_preferences.get(name, True))
        ]

    def _sync_analysis_epoch_selector(self, *, reset_to_latest: bool = False) -> None:
        selector = getattr(self, "analysis_epoch_selector", None)
        if selector is None:
            return
        selected_stage = self._selected_analysis_stage()
        kind, _ = _LIVE_ANALYSIS_VIEWS.get(self.value("live_plot"), (None, None))
        epochs = self._analysis_replay_epochs(selected_stage, kind) if selected_stage and kind else set()
        previous = int(selector.currentData() or 0)
        desired = previous if not reset_to_latest and previous in epochs else 0
        choices = (0, *sorted(epochs))
        if choices == tuple(selector.itemData(index) for index in range(selector.count())) and previous == desired:
            selector.setEnabled(bool(epochs))
            return
        blocker = QtCore.QSignalBlocker(selector)
        selector.clear()
        selector.addItem("Latest", 0)
        for epoch in choices[1:]:
            selector.addItem(f"Epoch {epoch}", epoch)
        selector.setCurrentIndex(selector.findData(desired))
        selector.setEnabled(bool(epochs))
        blocker.unblock()

    def _analysis_replay_epochs(self, stage_id, kind):
        key = (stage_id, kind)
        epochs = set(self._analysis_snapshots.get(key, {})) | self._analysis_artifact_epochs.get(key, set())
        history = self._stage_histories.get(stage_id, ())
        if kind == "regression" and history and not history[-1].get("native"):
            # Old producers predate the snapshot event and have disk replay.
            latest = self._stage_latest_artifact_epoch.get(stage_id, 0)
            epochs.update(range(1, latest + 1))
        return epochs

    def _analysis_replay(self, stage_id, kind, epoch=0):
        epoch = epoch or max(self._analysis_replay_epochs(stage_id, kind), default=0)
        if not epoch:
            return None
        cached = self._analysis_snapshots.get((stage_id, kind), {}).get(epoch)
        if cached is not None:
            return cached
        artifact = _LIVE_ANALYSIS_ARTIFACTS.get(kind)
        if artifact is None:
            return None
        filename, loader = artifact
        directory = self._stage_artifacts.get(stage_id)
        path = self._latest_regression_data(stage_id, epoch) if kind == "regression" else (
            directory / "plots" / filename.format(epoch=epoch) if directory else None)
        if path is not None and path.is_file():
            try:
                return loader(path)
            except (OSError, KeyError, ValueError) as exc:
                self._append_log(f"[{self.backend._now()}] WARN: cannot replay {path.name}: {exc}")
        return None

    def _selected_regression_epoch(self) -> int:
        selector = getattr(self, "analysis_epoch_selector", None)
        return int(selector.currentData() or 0) if selector is not None else 0

    def _analysis_stage_changed(self, _index: int) -> None:
        self._sync_analysis_metric_menu(force=True)
        self._sync_analysis_epoch_selector(reset_to_latest=True)
        self._render_live_dashboard()

    def _launch_worker(self, target: Any, state: str, *, auto_search: bool = False) -> None:
        if self._training_running:
            return
        self._stop_event.clear()
        self._auto_search_running = auto_search
        self._set_running(True, state)

        def wrapped() -> None:
            try:
                target()
            except Exception as exc:
                self.bus.log.emit(f"Error: {exc}\n{traceback.format_exc()}")
                self.bus.event.emit(
                    {"type": "run_error", "message": f"{type(exc).__name__}: {exc}"}
                )

        threading.Thread(target=wrapped, daemon=True).start()

    def _start_training(self, mode: str) -> None:
        if self._training_running:
            return
        if not self._validate_numeric_preflight("Training"):
            return
        state = "Training"
        response_from_scratch = False
        if mode == "response" and not str(self.value("base_ckpt")).strip():
            answer = QtWidgets.QMessageBox.question(
                self,
                "No Base Checkpoint",
                "No base checkpoint is selected.\n\n"
                "Yes: run Base -> Response automatically (recommended).\n"
                "No: run Response directly from scratch; Layer 1 will be "
                "randomly initialized and frozen.\n"
                "Cancel: do not start.",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Yes,
            )
            if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                self._run_chained()
                return
            if answer == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            response_from_scratch = True
            state = "Response from scratch"
        try:
            self._validate_paths(mode)
            cfg = self._make_train_config(
                mode,
                base_ckpt="" if response_from_scratch else None,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Training configuration", str(exc))
            return
        self._reset_dashboard(cfg.out_ckpt, state)
        if response_from_scratch:
            self.bus.log.emit(
                f"[{self.backend._now()}] No Base checkpoint: starting one-stage "
                "Response training from scratch at user request; Layer 1 will "
                "remain frozen."
            )

        def work() -> None:
            stage_label = ("Response From Scratch" if response_from_scratch else
                           "L1 Base" if mode == "base" else mode.title())
            progress = self._stage_progress_callback(
                self.bus.event.emit,
                stage_id=(
                    "single-response-from-scratch"
                    if response_from_scratch
                    else f"single-{mode}"
                ),
                stage_label=stage_label,
                stage_index=1,
                stage_total=1,
                checkpoint=cfg.out_ckpt,
            )
            self.backend.train_dual_layer(
                cfg,
                self.bus.log.emit,
                progress,
                self._stop_event.is_set,
            )
            if not self._stop_event.is_set():
                progress({"type": "stage_complete"})
            self.bus.event.emit(
                {"type": "run_complete", "stopped": self._stop_event.is_set()}
            )

        self._launch_worker(work, state)

    def _run_chained(self) -> None:
        if not self._validate_numeric_preflight("Chained training"):
            return
        try:
            self._validate_paths("joint")
            out_ckpt = str(self.value("out_ckpt"))
            path = Path(out_ckpt)
            base_out = str(path.with_name(path.stem + "_base.pt"))
            base_cfg = self._make_train_config("base", out_ckpt=base_out, base_ckpt="")
            response_cfg = self._make_train_config(
                "response", out_ckpt=out_ckpt, base_ckpt=base_out
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Chained training", str(exc))
            return
        self._reset_dashboard(base_out, "Chained")

        def work() -> None:
            self.bus.log.emit(
                f"[{self.backend._now()}] === Chain 1/2: Base -> {base_out} ==="
            )
            base_progress = self._stage_progress_callback(
                self.bus.event.emit,
                stage_id="chain-base",
                stage_label="L1 Base",
                stage_index=1,
                stage_total=2,
                checkpoint=base_cfg.out_ckpt,
            )
            self.backend.train_dual_layer(
                base_cfg, self.bus.log.emit, base_progress, self._stop_event.is_set
            )
            if self._stop_event.is_set():
                self.bus.event.emit({"type": "run_complete", "stopped": True})
                return
            base_progress({"type": "stage_complete"})
            self.bus.event.emit({"type": "base_checkpoint", "path": base_out})
            self.bus.log.emit(
                f"[{self.backend._now()}] === Chain 2/2: Response -> {out_ckpt} ==="
            )
            response_progress = self._stage_progress_callback(
                self.bus.event.emit,
                stage_id="chain-response",
                stage_label="Response",
                stage_index=2,
                stage_total=2,
                checkpoint=response_cfg.out_ckpt,
            )
            self.backend.train_dual_layer(
                response_cfg,
                self.bus.log.emit,
                response_progress,
                self._stop_event.is_set,
            )
            if not self._stop_event.is_set():
                response_progress({"type": "stage_complete"})
            self.bus.event.emit(
                {"type": "run_complete", "stopped": self._stop_event.is_set()}
            )

        self._launch_worker(work, "Chained")

    def _run_full_chain(self) -> None:
        if not self._validate_numeric_preflight("Full chain"):
            return
        try:
            self._validate_paths("joint")
            values = self.current_values()
            out_ckpt = str(values["out_ckpt"])
            path = Path(out_ckpt)
            base_out = str(path.with_name(path.stem + "_base.pt"))
            response_out = str(path.with_name(path.stem + "_resp.pt"))
            epochs = int(values["epochs"])
            lr = float(values["lr"])
            stages = max(1, int(values["joint_stages"]))
            initial_checkpoint = str(values["base_ckpt"]).strip()
            if initial_checkpoint and not Path(initial_checkpoint).expanduser().is_file():
                raise FileNotFoundError(initial_checkpoint)
            base_cfg = self._make_train_config(
                "base", out_ckpt=base_out, base_ckpt=initial_checkpoint,
                epochs=epochs, lr=lr
            )
            response_cfg = self._make_train_config(
                "response",
                out_ckpt=response_out,
                base_ckpt=base_out,
                epochs=epochs,
                lr=lr,
            )
            joint_cfgs: List[Any] = []
            previous = response_out
            for index, (stage_epochs, stage_lr) in enumerate(_legacy_joint_cascade(epochs, lr, stages)):
                last = index == stages - 1
                stage_out = (
                    out_ckpt
                    if last
                    else str(path.with_name(f"{path.stem}_jft{index + 1}.pt"))
                )
                cfg = self._make_train_config(
                    "joint",
                    out_ckpt=stage_out,
                    base_ckpt=previous,
                    epochs=stage_epochs,
                    lr=stage_lr,
                )
                cfg.lr_response = stage_lr * float(values["lr_response_scale"])
                cfg.lr_scheduler = "cosine"
                cfg.warmup_freeze_epochs = int(values["warmup_epochs"])
                cfg.w_dipole_final = float(values["w_dipole_final"])
                cfg.w_polarizability_final = float(values["w_alpha_final"])
                joint_cfgs.append(cfg)
                previous = stage_out
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Full chain configuration", str(exc))
            return

        self._reset_dashboard(base_out, "Full Chain")
        total = 2 + len(joint_cfgs)

        def work() -> None:
            configs = [base_cfg, response_cfg, *joint_cfgs]
            for index, cfg in enumerate(configs, start=1):
                if self._stop_event.is_set():
                    self.bus.event.emit({"type": "run_complete", "stopped": True})
                    return
                self.bus.log.emit(
                    f"[{self.backend._now()}] === Full Chain {index}/{total}: "
                    f"{cfg.mode}"
                    + (
                        f" (pretrained={initial_checkpoint})"
                        if index == 1 and initial_checkpoint else ""
                    )
                    + f" · {cfg.epochs} epochs · LR {cfg.lr:.6g} -> {cfg.out_ckpt} ==="
                )
                stage_label = (
                    "L1 Base" if index == 1
                    else "Response" if index == 2
                    else f"Joint FT {index - 2}"
                )
                stage_progress = self._stage_progress_callback(
                    self.bus.event.emit,
                    stage_id=f"full-chain-{index:02d}-{cfg.mode}",
                    stage_label=stage_label,
                    stage_index=index,
                    stage_total=total,
                    checkpoint=cfg.out_ckpt,
                )
                self.backend.train_dual_layer(
                    cfg,
                    self.bus.log.emit,
                    stage_progress,
                    self._stop_event.is_set,
                )
                if self._stop_event.is_set():
                    self.bus.event.emit({"type": "run_complete", "stopped": True})
                    return
                stage_progress({"type": "stage_complete"})
                if index == 1:
                    self.bus.event.emit(
                        {"type": "base_checkpoint", "path": base_out}
                    )
            self.bus.event.emit(
                {"type": "run_complete", "stopped": self._stop_event.is_set()}
            )

        self._launch_worker(work, "Full Chain")

    def _stop_current_run(self) -> None:
        if not self._training_running:
            return
        self._stop_event.set()
        self.header_status.setText("Stopping")
        self.state_value.setText("Stopping")

    def _active_search_preview(self) -> Tuple[Optional[Any], List[str], str]:
        self._sync_search_stage()
        try:
            level_text = str(self.value("auto_level"))
            level = int(level_text.split(":", 1)[0])
        except (ValueError, IndexError):
            level = 0
        if level <= 0:
            return None, [], "Select a search level to preview dimensions."
        if self._dataset_pending:
            return None, [], "Waiting for dataset capability scan."
        if self._dataset_error or not self._capability.get("ready"):
            return None, [], "Select a readable dataset to inspect search dimensions."
        try:
            mode = "joint" if self._selected_training_mode == "full_chain" else self._selected_training_mode
            base = self._make_train_config(mode, epochs=max(1, int(self.value("auto_trial_epochs"))))
            excluded = self.backend.architecture_locked_search_exclusions(
                base.model, self._capability
            )
            excluded.update(self._control_disabled_reasons)
            if mode == "base":
                excluded.update(set(self.loss_keys) - _GUI_BASE_LOSSES)
            suggested = self.backend.dynamic_architecture_search_space(
                self.current_values(), self._capability
            )
            default_params = list(self.backend.AutoSearchEngine.LEVEL_PARAMS.get(level, []))
            selected_params = (
                list(self._custom_search_specs)
                if self._search_space_customized
                else default_params
            )
            search_overrides = dict(suggested)
            search_overrides.update(self._custom_search_specs)
            auto_cfg = self.backend.AutoSearchConfig(
                level=level,
                n_trials=max(1, int(self.value("auto_trials"))),
                trial_epochs=max(1, int(self.value("auto_trial_epochs"))),
                subset_fraction=float(self.value("auto_subset")) / 100.0,
                budget_screening=self.value("auto_budget_screen"),
                excluded_params=tuple(sorted(excluded)),
                lock_selected_architecture=True,
                search_space_overrides=search_overrides,
                search_params=tuple(selected_params),
                dataset_capability=dict(self._capability),
            )
            tmp_dir = str(self._artifact_dir_for_checkpoint(str(self.value("out_ckpt"))) / "auto_trials")
            engine = self.backend.AutoSearchEngine(base, auto_cfg, tmp_dir)
            return engine, list(engine._params), ""
        except Exception as exc:
            return None, [], str(exc)

    def _refresh_search_table(self) -> None:
        if not hasattr(self, "search_table") or self._auto_search_running:
            return
        selected_rows = {
            self.search_table.item(row, 0).text()
            for row in range(self.search_table.rowCount())
            if self.search_table.item(row, 0) is not None
            and self.search_table.item(row, 0).isSelected()
        }
        _engine, params, error = self._active_search_preview()
        self.auto_run_button.setEnabled(bool(params and not self._training_running))
        blocker = QtCore.QSignalBlocker(self.search_table)
        self.search_table.clearSpans()
        self.search_table.clearContents()
        self.search_table.setRowCount(len(params) if params else (1 if error else 0))
        if error:
            item = QtWidgets.QTableWidgetItem(error)
            item.setForeground(QtGui.QColor(PALETTE["danger"]))
            self.search_table.setItem(0, 0, item)
            self.search_table.setSpan(0, 0, 1, 8)
            blocker.unblock()
            return
        self.search_table.clearSpans()
        for row, parameter in enumerate(params):
            gui_key = AUTOSEARCH_TO_GUI.get(parameter, parameter)
            try:
                current = (getattr(_engine, "current", {}) or {})[parameter]
            except (KeyError, TypeError):
                current = self.value(gui_key)
            sampler, search_domain = self.backend.search_space_spec_to_editor(
                _engine.search_space[parameter]
            )
            cells = (
                parameter, sampler, search_domain, str(current), "", "Pending",
                "Not screened", "Awaiting baseline",
            )
            for column, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if column not in (1, 2):
                    item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                if column == 5:
                    item.setForeground(QtGui.QColor("#8A7B54"))
                item.setData(QtCore.Qt.ItemDataRole.UserRole, gui_key)
                self.search_table.setItem(row, column, item)
            tooltip = self._tooltip_html(gui_key)
            for column in range(6):
                table_item = self.search_table.item(row, column)
                if table_item is not None:
                    table_item.setToolTip(tooltip)
            if parameter in selected_rows:
                self.search_table.selectRow(row)
        blocker.unblock()

    @staticmethod
    def _format_search_domain(spec: tuple) -> str:
        kind = str(spec[0])
        if kind == "choice":
            return "{" + ", ".join(str(value) for value in spec[1]) + "}"
        if kind == "bool":
            return "{off, on}"
        if kind in {"uniform", "log_uniform", "zero_log_uniform", "randint"}:
            scale = "log " if kind in {"log_uniform", "zero_log_uniform"} else ""
            return f"{scale}[{_fmt_p(spec[1])}, {_fmt_p(spec[2])}]"
        return str(spec)

    def _sync_search_space_editor(self, *, mark_custom: bool = True) -> None:
        if not hasattr(self, "search_table"):
            return
        parsed: Dict[str, tuple] = {}
        for row in range(self.search_table.rowCount()):
            parameter_item = self.search_table.item(row, 0)
            sampler_item = self.search_table.item(row, 1)
            domain_item = self.search_table.item(row, 2)
            if parameter_item is None or sampler_item is None or domain_item is None:
                continue
            parameter = parameter_item.text().strip()
            if not parameter:
                continue
            parsed[parameter] = self.backend.search_space_spec_from_editor(
                parameter, sampler_item.text(), domain_item.text()
            )
        self._custom_search_specs = parsed
        if mark_custom:
            self._search_space_customized = True

    def _search_space_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._signal_guard or self._auto_search_running or item.column() not in (1, 2):
            return
        try:
            self._sync_search_space_editor()
            item.setBackground(QtGui.QColor("#FFFDFE"))
            item.setToolTip("Editable Auto Research range")
            self._invalidate_auto_result("Search space changed")
        except Exception as exc:
            item.setBackground(QtGui.QColor("#FBE2E7"))
            item.setToolTip(str(exc))

    def _add_search_parameter(self) -> None:
        if self._auto_search_running:
            return
        active = {
            self.search_table.item(row, 0).text()
            for row in range(self.search_table.rowCount())
            if self.search_table.item(row, 0) is not None
        }
        offered = self.backend.AutoSearchEngine.SEARCH_SPACE
        candidates = [name for name in offered if name not in active]
        if not candidates:
            QtWidgets.QMessageBox.information(
                self, "Auto Research", "Every supported parameter is already present."
            )
            return
        parameter, accepted = QtWidgets.QInputDialog.getItem(
            self, "Add Search Parameter", "Parameter", candidates, 0, False
        )
        if not accepted or not parameter:
            return
        try:
            self._sync_search_space_editor()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Search range", str(exc))
            return
        suggested = self.backend.dynamic_architecture_search_space(
            self.current_values(), self._capability)
        self._custom_search_specs[parameter] = self.backend.normalize_search_space_spec(
            parameter, suggested.get(parameter, offered[parameter]))
        self._invalidate_auto_result("Search space changed")
        self._search_space_customized = True
        self._refresh_search_table()

    def _remove_search_parameters(self) -> None:
        if self._auto_search_running:
            return
        rows = sorted(
            {index.row() for index in self.search_table.selectedIndexes()}, reverse=True
        )
        if not rows:
            return
        try:
            self._sync_search_space_editor()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Search range", str(exc))
            return
        for row in rows:
            item = self.search_table.item(row, 0)
            if item is not None:
                self._custom_search_specs.pop(item.text().strip(), None)
        self._search_space_customized = True
        self._invalidate_auto_result("Search space changed")
        self._refresh_search_table()

    def _reset_search_space_editor(self) -> None:
        if self._auto_search_running:
            return
        self._custom_search_specs.clear()
        self._search_space_customized = False
        self._invalidate_auto_result("Search space changed")
        self._refresh_search_table()

    def _run_auto_search(self) -> None:
        if self._training_running or self._dataset_pending or self._dataset_error:
            return
        if self._dataset_signature != self._current_dataset_signature():
            self._schedule_dataset_scan()
            return
        # Commit a range editor that still has focus before taking the run snapshot.
        self.auto_run_button.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        if not self._validate_numeric_preflight("Auto Research"):
            return
        try:
            self._sync_search_space_editor(
                mark_custom=self._search_space_customized
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Search range", str(exc))
            return
        engine, params, error = self._active_search_preview()
        if engine is None or not params:
            QtWidgets.QMessageBox.information(
                self,
                "Auto Research",
                error or "No active search dimensions. Enable supported losses or physics layers.",
            )
            return
        try:
            self._validate_paths(engine.base_cfg.mode)
            Path(engine.tmp_dir).mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Auto Research", str(exc))
            return
        if bool(engine.subset_diagnostics.get("adjusted", False)):
            self._signal_guard = True
            try:
                self.set_value(
                    "auto_subset",
                    100.0 * float(engine.effective_subset_fraction),
                )
            finally:
                self._signal_guard = False
        revision = self._dataset_revision
        architecture_signature = self._architecture_signature()
        self._invalidate_auto_result("Search in progress")
        self._refresh_search_table()
        context_revision = self._search_context_revision
        counts = engine.planned_trial_counts()
        summary_text = (
            f"Fixed-baseline screen: {counts['sensitivity']} one-factor trials for "
            f"{len(params)} dimensions, then up to {counts['refinement']} group "
            f"refinements and a paired confirmation "
            f"({counts['baseline'] + counts['sensitivity'] + counts['refinement'] + counts['confirmation']} max runs). "
            f"Protected targets: {', '.join(engine.required_targets) or 'none'}."
        )
        if engine.subset_diagnostics.get("warnings"):
            summary_text += " Subset warning: " + "; ".join(
                engine.subset_diagnostics["warnings"]
            ) + "."
        if bool(engine.subset_diagnostics.get("adjusted", False)):
            summary_text += (
                f" Sample % will be raised from "
                f"{100.0 * float(engine.auto_cfg.subset_fraction):.3g}% to "
                f"{100.0 * float(engine.effective_subset_fraction):.3g}% before training."
            )
        if engine.subset_diagnostics.get("native_fixed_splits"):
            summary_text = f"{engine.search_stage} · " + summary_text
            summary_text += " Validation: " + ", ".join(_M2D_TARGETS[name].title for name in engine.validation_labels) + "."
            if engine.preparation_stages:
                summary_text += " Earlier stages prepare one shared starting checkpoint."
        self.auto_summary.setText(summary_text + " Settings are locked during this run.")
        self._reset_dashboard(str(self.value("out_ckpt")), "Auto Research")

        def work() -> None:
            best_params, best_score = engine.run(
                self.bus.log.emit, self.bus.event.emit, self._stop_event.is_set
            )
            if self._stop_event.is_set():
                self.bus.event.emit({"type": "run_complete", "stopped": True})
                return
            applicable = {
                name: best_params[name]
                for name in engine._params
                if name in best_params
            }
            self.bus.event.emit(
                {
                    "type": "auto_complete",
                    "params": applicable,
                    "score": float(best_score),
                    "level": int(engine.auto_cfg.level),
                    "dataset_revision": revision,
                    "architecture_signature": architecture_signature,
                    "context_revision": context_revision,
                    "report": {**engine.last_report,
                               "stage": getattr(engine.base_cfg, "phase_id", ""),
                               "stage_mode": engine.base_cfg.mode,
                               "validation_labels": list(getattr(engine, "validation_labels", ()))},
                }
            )
            self.bus.event.emit(
                {"type": "run_complete", "stopped": self._stop_event.is_set()}
            )

        self._launch_worker(work, "Auto Research", auto_search=True)

    def _architecture_signature(self) -> str:
        return json.dumps(
            {
                key: bool(self.value(key))
                for key in self.backend.ARCHITECTURE_SWITCH_PARAMETERS
            },
            sort_keys=True,
        )

    def _invalidate_auto_result(self, reason: str) -> None:
        if self._auto_search_running:
            return
        self._search_context_revision += 1
        self._auto_best_params.clear()
        self._auto_best_score = None
        self._auto_search_report = {}
        if hasattr(self, "auto_apply_button"):
            self.auto_apply_button.setEnabled(False)
        if hasattr(self, "auto_summary"):
            self.auto_summary.setText(f"{reason}; run Auto Research for compatible values.")

    def _store_auto_result(self, event: Dict[str, Any]) -> None:
        if (int(event.get("dataset_revision", -1)) != self._dataset_revision
                or int(event.get("context_revision", -1)) != self._search_context_revision):
            self.auto_summary.setText(
                "Search result discarded because the dataset selection changed."
            )
            return
        if str(event.get("architecture_signature", "")) != self._architecture_signature():
            self.auto_summary.setText(
                "Search result discarded because Architecture Switches changed."
            )
            return
        self._auto_best_params = dict(event.get("params", {}))
        self._auto_best_score = float(event.get("score", float("inf")))
        self._auto_best_level = int(event.get("level", 0))
        self._auto_search_report = dict(event.get("report", {}))
        confirmation = dict(self._auto_search_report.get("confirmation", {}))
        self.auto_apply_button.setEnabled(
            bool(self._auto_best_params)
            and (not self._auto_search_report or bool(confirmation.get("confirmed", False)))
            and not self._training_running
        )
        screen_trials = int(self._auto_search_report.get("sensitivity_trials", 0))
        group_trials = int(self._auto_search_report.get("refinement_executed", 0))
        outcome = (
            "Independently confirmed"
            if bool(confirmation.get("confirmed", False))
            else "No independently confirmed improvement; baseline retained"
        )
        allocation = self._auto_search_report.get("refinement_allocation", ())
        groups = " · ".join(f"{entry['group'].replace('_', ' ')} {entry['trials']} ({entry['seconds']:.1f} s)"
                             for entry in allocation)
        status = (f" {len(self._auto_best_params)} confirmed values can be applied."
                  if confirmation.get("confirmed") else "")
        diagnostics = self._auto_search_report.get("subset_diagnostics", {})
        sample_detail = ""
        if diagnostics.get("native_fixed_splits") and "exact_native_optimizer_updates_per_epoch" in diagnostics:
            sample_detail = (
                f"\nSample {diagnostics['requested_subset_fraction']:.3%} → "
                f"{diagnostics['effective_subset_fraction']:.3%} · "
                f"{diagnostics['exact_native_optimizer_updates_per_epoch']} planned updates per epoch."
            )
        self.auto_summary.setText(
            f"{outcome}. Score {self._auto_best_score:.6g}. "
            f"{screen_trials} one-factor and {group_trials} group trials."
            + (f"\n{groups}" if groups else "") + status + sample_detail
        )

    def _apply_auto_best(self) -> None:
        if self._auto_search_running or not self._auto_best_params:
            return
        changed_keys = []
        self._signal_guard = True
        try:
            for parameter, value in self._auto_best_params.items():
                key = AUTOSEARCH_TO_GUI.get(parameter)
                if key in self.controls:
                    self.set_value(key, value)
                    changed_keys.append(key)
        finally:
            self._signal_guard = False
        for key in changed_keys:
            self._sync_main_socket_field(key)
        self._enforce_spin_cutoff_bound()
        self.auto_summary.setText(
            f"Applied {len(self._auto_best_params)} best values "
            f"(score {self._auto_best_score:.6g})."
        )
        self._refresh_architecture_state()
        self._refresh_tooltips()
        self._refresh_search_table()
        self.estimate_timer.start()

    @QtCore.pyqtSlot(object)
    def _handle_worker_event(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        event = dict(payload)
        kind = str(event.get("type", ""))
        stage_id = self._activate_stage(event)
        if "stage_elapsed_s" in event:
            self._show_stage_timing(event)
        stage_prefix = ""
        if stage_id:
            label = str(self._stage_info[stage_id].get("stage_label", stage_id))
            stage_index = int(self._stage_info[stage_id].get("stage_index", 1))
            stage_count = int(self._stage_info[stage_id].get("stage_total", 1))
            stage_prefix = f"{label} ({stage_index}/{stage_count})  "
        if "auto_search_trial" in event:
            auto_trial = int(event.get("auto_search_trial", 0))
            auto_total = max(1, int(event.get("auto_search_n_trials", 1)))
            auto_phase = str(
                event.get("auto_search_phase", "refinement")
            ).replace("_", " ").title()
            auto_label = (
                "Baseline" if auto_trial == 0
                else f"Trial {auto_trial}/{auto_total}"
            )
            stage_prefix = (
                f"Auto Research {auto_phase} {auto_label}  " + stage_prefix
            )
        def progress_fraction(fraction):
            if "auto_search_trial" in event:
                return (auto_trial + fraction) / (auto_total + 1)
            if stage_id:
                return (stage_index - 1 + fraction) / max(1, stage_count)
            return fraction

        def update_progress(fraction):
            value = min(999, round(1000 * progress_fraction(max(0., min(1., fraction)))))
            self.progress_bar.setValue(max(self.progress_bar.value(), value) if stage_id else value)

        if kind == "stage_start":
            self.header_progress.setText(stage_prefix + "Preparing")
            self.epoch_value.setText(stage_prefix + "Preparing")
            update_progress(0.)
        elif kind == "stage_complete":
            update_progress(1.)
        elif kind == "train":
            update_progress(float(event.get("overall_frac", 0.0)))
            epoch = int(event.get("epoch", 0))
            epochs = int(event.get("epochs", 0))
            step = int(event.get("step", 0))
            steps = int(event.get("steps", 0))
            if event.get("native"):
                text = self._native_progress_text(event, stage_prefix)
            else:
                remaining = event.get("stage_remaining_s") if stage_id else event.get("eta_s")
                eta = self._format_eta(remaining)
                text = f"{stage_prefix}Epoch {epoch}/{epochs}  Batch {step}/{steps}  {eta}"
            self.header_progress.setText(text)
            self.epoch_value.setText(f"{stage_prefix}Epoch {epoch} / {epochs}")
        elif kind == "prep":
            task = str(event.get("task", "Preparing"))
            current = event.get("current")
            total = event.get("total")
            text = task
            if current is not None and total is not None:
                text += f"  {int(current)}/{int(total)}"
            self.header_progress.setText(stage_prefix + text)
            update_progress(float(event.get("overall_frac", 0.0)))
        elif kind == "val":
            epoch = int(event.get("epoch", 0))
            epochs = int(event.get("epochs", 0))
            step = int(event.get("step", 0))
            steps = int(event.get("steps", 0))
            if event.get("native"):
                self.header_progress.setText(self._native_progress_text(event, stage_prefix))
                update_progress(float(event["overall_frac"]))
            else:
                self.header_progress.setText(f"{stage_prefix}Epoch {epoch}/{epochs}  Validating {step}/{steps}")
        elif kind == "metrics":
            self._consume_metrics(event)
        elif kind == "artifacts":
            artifact = event.get("artifact_dir")
            if artifact:
                self._artifact_dir = Path(str(artifact))
                if stage_id:
                    self._stage_artifacts[stage_id] = self._artifact_dir
                    if bool(event.get("plots_updated", False)):
                        self._stage_latest_artifact_epoch[stage_id] = int(
                            event.get("epoch", 0)
                        )
            self._sync_analysis_epoch_selector(reset_to_latest=False)
            self._render_live_dashboard()
        elif kind == "epoch":
            epoch = int(event.get("epoch", 0))
            epochs = max(1, int(event.get("epochs", 1)))
            update_progress(epoch / epochs)
        elif kind == "auto_search_epoch":
            trial = int(event.get("trial", 0))
            trials = int(event.get("n_trials", 1))
            epoch = int(event.get("epoch", 0))
            epochs = int(event.get("epochs", 1))
            phase = str(event.get("phase", "refinement")).replace("_", " ").title()
            prefix = "Baseline" if trial == 0 else f"Trial {trial}/{trials}"
            self.header_progress.setText(
                f"Auto Research  {phase}  {prefix}  Epoch {epoch}/{epochs}"
            )
            self.epoch_value.setText(f"{prefix}: {epoch} / {epochs}")
            fraction = (trial + epoch / max(1, epochs)) / (trials + 1)
            self.progress_bar.setValue(min(999, round(1000 * fraction)))
        elif kind == "auto_search":
            self._consume_search_trial(event)
        elif kind == "auto_search_sensitivity":
            self._consume_search_sensitivity(event)
        elif kind == "auto_search_confirmation":
            self._consume_search_confirmation(event)
        elif kind == "auto_complete":
            self._store_auto_result(event)
        elif kind == "base_checkpoint":
            self.set_value("base_ckpt", str(event.get("path", "")))
        elif kind == "run_complete":
            stopped = bool(event.get("stopped", False))
            if stopped and self._auto_search_running:
                self.auto_summary.setText("Auto Research stopped. Completed trials are still visible.")
            if stopped and self._last_stage_elapsed is not None:
                duration = self._format_duration(self._last_stage_elapsed)
                self.stage_timing_label.setText(f"Stage elapsed at stop {duration}")
            self._set_running(False, "Stopped" if stopped else "Complete")
            self.header_progress.setText("Stopped by user" if stopped else "Run complete")
            if not stopped:
                self.progress_bar.setValue(1000)
            self._render_live_dashboard()
        elif kind == "run_error":
            if self._auto_search_running:
                self.auto_summary.setText("Auto Research ended with an error. Completed trials are still visible.")
            self._set_running(False, "Error")
            message = str(event.get("message", "Training failed"))
            self.header_progress.setText(message)
            QtWidgets.QMessageBox.critical(self, "Run error", message)

    def _consume_search_trial(self, event: Dict[str, Any]) -> None:
        trial = int(event.get("trial", 0))
        trials = max(1, int(event.get("n_trials", 1)))
        best_score = float(event.get("best_loss", float("nan")))
        trial_score = float(event.get("trial_loss", float("nan")))
        improved = bool(event.get("improved", False))
        phase = str(event.get("phase", "refinement"))
        source = str(event.get("source", ""))
        changed = {str(name) for name in event.get("changed_params", ())}
        self.progress_bar.setValue(min(999, round(1000 * (trial + 1) / (trials + 1))))
        self.header_progress.setText(
            f"Auto Research {phase.replace('_', ' ')} {trial}/{trials}  "
            f"provisional={best_score:.4g}  trial={trial_score:.4g}"
        )
        best = dict(event.get("params", {}))
        latest = dict(event.get("trial_params", {}))
        for row in range(self.search_table.rowCount()):
            first = self.search_table.item(row, 0)
            if first is None:
                continue
            parameter = first.text()
            if parameter in best:
                best_item = QtWidgets.QTableWidgetItem(
                    str(self.backend._fmt_p(best[parameter]))
                )
                best_item.setFlags(best_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.search_table.setItem(row, 3, best_item)
            if parameter in latest and parameter in changed:
                latest_item = QtWidgets.QTableWidgetItem(
                    str(self.backend._fmt_p(latest[parameter]))
                )
                latest_item.setFlags(
                    latest_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable
                )
                self.search_table.setItem(row, 4, latest_item)
                if not math.isfinite(trial_score):
                    status_text = "Failed"
                elif phase == "sensitivity":
                    status_text = "Improved" if improved else "Screened"
                elif phase == "group_refinement":
                    status_text = "Refined"
                elif phase == "confirmation":
                    status_text = "Confirmed" if improved else "Rejected"
                else:
                    status_text = "Tried"
                status = QtWidgets.QTableWidgetItem(status_text)
                status.setFlags(status.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                status.setForeground(
                    QtGui.QColor(
                        "#B6536A" if not math.isfinite(trial_score)
                        else "#3F8065" if improved else "#8A7B54"
                    )
                )
                self.search_table.setItem(row, 5, status)
                phase_item = QtWidgets.QTableWidgetItem(
                    f"{phase.replace('_', ' ').title()}"
                    + (f" / {source}" if source else "")
                )
                phase_item.setFlags(
                    phase_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable
                )
                self.search_table.setItem(row, 7, phase_item)

    def _consume_search_sensitivity(self, event: Dict[str, Any]) -> None:
        """Render one fixed-baseline parameter effect as it becomes available."""
        result = dict(event.get("sensitivity", {}))
        parameter = str(result.get("parameter", ""))
        if not parameter:
            return
        relative = float(result.get("relative_effect", float("nan")))
        failure_rate = float(result.get("failure_rate", 0.0))
        confidence = str(result.get("confidence", ""))
        status_text = str(result.get("status", "screened"))
        if math.isfinite(relative):
            effect_text = f"{_search_effect_percent(relative)} ({confidence})"
            effect_color = "#3F8065" if relative > 0.0 else "#B6536A" if relative < 0.0 else "#6B6476"
        else:
            effect_text = f"Unstable ({failure_rate:.0%} failed)"
            effect_color = "#B6536A"
        for row in range(self.search_table.rowCount()):
            item = self.search_table.item(row, 0)
            if item is None or item.text() != parameter:
                continue
            effect = QtWidgets.QTableWidgetItem(effect_text)
            effect.setFlags(effect.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            effect.setForeground(QtGui.QColor(effect_color))
            tooltip = (
                "One-factor effect on the fixed validation score. "
                f"Baseline {float(result.get('baseline_score', float('nan'))):.10g} · "
                f"trial {float(result.get('best_score', float('nan'))):.10g} · "
                f"absolute change {float(result.get('absolute_effect', float('nan'))):+.10g}. "
                f"Failure rate {failure_rate:.0%}, confidence {confidence}."
            )
            task_effect = result.get("target_effect")
            if task_effect:
                tooltip += (f"\n{task_effect['name']} validation MAE "
                            f"{task_effect['baseline']:.7g} → {task_effect['candidate']:.7g} "
                            f"({_search_effect_percent(task_effect['relative'])} improvement).")
            effect.setToolTip(tooltip)
            self.search_table.setItem(row, 6, effect)
            status = QtWidgets.QTableWidgetItem(status_text.replace("_", " ").title())
            status.setFlags(status.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            status.setForeground(QtGui.QColor(effect_color))
            self.search_table.setItem(row, 5, status)
            phase = QtWidgets.QTableWidgetItem(
                f"One-factor / {str(result.get('group', 'other'))}"
            )
            phase.setFlags(phase.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.search_table.setItem(row, 7, phase)
            break

    def _consume_search_confirmation(self, event: Dict[str, Any]) -> None:
        confirmation = dict(event.get("confirmation", {}))
        if not confirmation:
            return
        confirmed = bool(confirmation.get("confirmed", False))
        baseline = confirmation.get("baseline_aggregate")
        candidate = confirmation.get("candidate_aggregate")
        if baseline is not None and candidate is not None:
            self.header_progress.setText(
                "Auto Research confirmation "
                + ("accepted" if confirmed else "rejected")
                + f"  candidate={float(candidate):.4g}  baseline={float(baseline):.4g}"
            )

    @staticmethod
    def _format_duration(seconds):
        if seconds is None or not math.isfinite(seconds) or seconds < 0:
            return "—"
        minutes, second = divmod(int(round(seconds)), 60)
        hour, minute = divmod(minutes, 60)
        return f"{hour}:{minute:02d}:{second:02d}" if hour else f"{minute:02d}:{second:02d}"

    @classmethod
    def _format_eta(cls, seconds):
        return f"ETA {cls._format_duration(seconds)}"

    def _show_stage_timing(self, event):
        self._last_stage_elapsed = event["stage_elapsed_s"]
        elapsed = self._format_duration(self._last_stage_elapsed)
        if event.get("type") == "stage_complete":
            text = f"Stage duration {elapsed}"
        else:
            scope = "Trial" if "auto_search_trial" in event else "Stage"
            total = self._format_duration(event.get("stage_total_s"))
            remaining = self._format_duration(event.get("stage_remaining_s"))
            text = f"{scope} elapsed {elapsed}  ·  Estimated total {total}  ·  Remaining {remaining}"
        self.stage_timing_label.setText(text)
        self.stage_timing_label.show()

    def _native_eta_text(self, event):
        eta = event.get("eta_s")
        if eta is None:
            return "Estimating ETA"
        scope = {"train": "Train", "val": "Validation", "stage": "Stage"}.get(event.get("eta_scope"))
        if scope == "Stage" and "auto_search_trial" in event:
            scope = "Trial"
        return f"{scope} {self._format_eta(float(eta))}" if scope else self._format_eta(float(eta))

    def _native_progress_text(self, event, prefix):
        phase = "Train" if event["type"] == "train" else "Validation"
        segments = [f"{prefix}Epoch {event['epoch']}/{event['epochs']}",
                    f"{phase} batch {event['step']}/{event['steps']}"]
        if event.get("micro_step"):
            segments.append(f"micro {event['micro_step']}/{event['micro_steps']}")
        if event.get("finalizing_epoch"):
            segments.append("Finalizing epoch")
        else:
            segments.append(self._native_eta_text(event))
        return " · ".join(segments)

    @QtCore.pyqtSlot(str)
    def _append_log(self, text: str) -> None:
        self.log_view.appendPlainText(str(text))
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _consume_metrics(self, event: Dict[str, Any]) -> None:
        metric = dict(event)
        snapshots = metric.pop("analysis_snapshots", {})
        stage_id = self._activate_stage(metric)
        epoch_number = int(metric.get("epoch", 0))
        for kind, snapshot in snapshots.items():
            cache = self._analysis_snapshots.setdefault((stage_id, kind), {})
            cache[epoch_number] = snapshot
            while len(cache) > _LIVE_ANALYSIS_MEMORY_EPOCHS:
                del cache[next(iter(cache))]
        for kind in metric.get("analysis_artifacts", ()):
            self._analysis_artifact_epochs.setdefault((stage_id, kind), set()).add(epoch_number)
        self._metric_history.append(metric)
        if stage_id:
            self._stage_histories.setdefault(stage_id, []).append(metric)
        artifact = event.get("artifact_dir")
        if artifact:
            self._artifact_dir = Path(str(artifact))
            if stage_id:
                self._stage_artifacts[stage_id] = self._artifact_dir
        epoch = int(event.get("epoch", 0))
        epochs = int(event.get("epochs", 0))
        score = float(event.get("validation_score", float("nan")))
        self.header_status.setText("Training")
        self.state_value.setText("Training")
        stage_label = ""
        if stage_id:
            info = self._stage_info[stage_id]
            stage_label = str(info.get("stage_label", stage_id))
            stage_index = int(info.get("stage_index", 1))
            stage_total = int(info.get("stage_total", 1))
            self.epoch_value.setText(
                f"{stage_label} {stage_index}/{stage_total}  Epoch {epoch}/{epochs}"
            )
        else:
            self.epoch_value.setText(f"Epoch {epoch} / {epochs}")
        self.score_value.setText(
            f"Score {score:.4g}" if math.isfinite(score) else "Score --"
        )
        memory = event.get("memory")
        if isinstance(memory, dict):
            segments = ([stage_label] if stage_label else []) + [
                f"Epoch {epoch}/{epochs}", f"RSS {float(memory.get('rss_mib', 0.0)):.0f} MiB"]
            for field, label, capacity in (("mlx_active_mib", "MLX", "mlx_recommended_mib"),
                                           ("mps_driver_mib", "MPS", "mps_recommended_mib"),
                                           ("cuda_reserved_mib", "CUDA", "cuda_total_mib")):
                if memory.get(capacity, 0.) > 0:
                    segments.append(f"{label} {float(memory[field]):.0f} MiB")
            if event.get("native") and epoch < epochs:
                segments.append(self._native_eta_text(event))
            if event.get("memory_leak_warning"):
                segments.append("MEMORY GROWTH WARNING")
            self.header_progress.setText("  ".join(segments))
        self._sync_analysis_metric_menu(force=False)
        self._sync_analysis_epoch_selector(reset_to_latest=False)
        self._render_live_dashboard()

    @staticmethod
    def _finite_history(
        history: Sequence[Dict[str, Any]], key: str
    ) -> Tuple[List[int], List[float]]:
        x: List[int] = []
        y: List[float] = []
        for item in history:
            value = item.get(key)
            if value is None or not math.isfinite(float(value)):
                continue
            x.append(int(item.get("epoch", len(x) + 1)))
            y.append(float(value))
        return x, y

    @staticmethod
    def _style_axis(axis: Any, title: str, ylabel: str = "") -> None:
        axis.set_facecolor("#FFFDFE")
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#302C3C", pad=10)
        axis.set_xlabel("Epoch", color="#797386", fontsize=9)
        if ylabel:
            axis.set_ylabel(ylabel, color="#797386", fontsize=9)
        axis.grid(True, color="#E9E3ED", linewidth=0.8, alpha=0.9)
        axis.tick_params(colors="#797386", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#DED7E3")

    def _latest_regression_image(
        self,
        stage_id: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> Optional[Path]:
        selected_stage = str(stage_id or self._active_stage_id).strip()
        if selected_stage:
            directory = self._stage_artifacts.get(selected_stage)
            if directory is None:
                checkpoint = self._stage_info.get(selected_stage, {}).get(
                    "stage_checkpoint"
                )
                if checkpoint:
                    directory = self._artifact_dir_for_checkpoint(str(checkpoint))
            if directory is None:
                return None
            requested_epoch = int(epoch or 0)
            expected_epoch = (
                requested_epoch
                if requested_epoch > 0
                else self._stage_latest_artifact_epoch.get(selected_stage)
            )
            if expected_epoch is None:
                return None
            if expected_epoch > 0:
                candidate = (
                    directory
                    / "plots"
                    / f"regression_full_epoch_{expected_epoch:04d}.png"
                )
                return candidate if candidate.is_file() else None
            return None
        directory = self._artifact_dir or self._artifact_dir_for_checkpoint(
            str(self.value("out_ckpt"))
        )
        candidates = sorted((directory / "plots").glob("regression_full_epoch_*.png"))
        return candidates[-1] if candidates else None

    def _latest_regression_data(
        self,
        stage_id: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> Optional[Path]:
        selected_stage = str(stage_id or self._active_stage_id).strip()
        if not selected_stage:
            return None
        directory = self._stage_artifacts.get(selected_stage)
        if directory is None:
            checkpoint = self._stage_info.get(selected_stage, {}).get(
                "stage_checkpoint"
            )
            if checkpoint:
                directory = self._artifact_dir_for_checkpoint(str(checkpoint))
        if directory is None:
            return None
        requested_epoch = int(epoch or 0)
        expected_epoch = (
            requested_epoch
            if requested_epoch > 0
            else self._stage_latest_artifact_epoch.get(selected_stage)
        )
        if expected_epoch is None or int(expected_epoch) <= 0:
            return None
        candidate = (
            directory
            / "plots"
            / f"regression_data_epoch_{int(expected_epoch):04d}.npz"
        )
        return candidate if candidate.is_file() else None

    def _resize_analysis_canvas(self, desired_height: int) -> None:
        """Size the canvas from the current viewport, never from its prior frame."""
        width, viewport_height = self._raw_analysis_viewport_size()
        height = max(1, int(desired_height), viewport_height)
        self._analysis_layout_viewport_size = (width, viewport_height)
        # The old minimum-height clamp could leave a 240 px canvas inside a
        # smaller viewport with scrolling disabled.  Clear all inherited size
        # locks before applying this frame's absolute dimensions.
        self.canvas.setMinimumSize(0, 0)
        self.canvas.setMaximumSize(16777215, 16777215)
        if self.canvas.width() != width or self.canvas.height() != height:
            self.canvas.resize(width, height)

    def _set_analysis_vertical_scroll(self, enabled: bool) -> bool:
        scroll = getattr(self, "analysis_canvas_scroll", None)
        if scroll is None:
            return False
        policy = (
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn
            if enabled else QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        changed = scroll.verticalScrollBarPolicy() != policy
        if changed:
            scroll.setVerticalScrollBarPolicy(policy)
            scroll.updateGeometry()
            parent = scroll.parentWidget()
            if parent is not None and parent.layout() is not None:
                parent.layout().invalidate()
                parent.layout().activate()
        return changed

    def _raw_analysis_viewport_size(self) -> Tuple[int, int]:
        scroll = getattr(self, "analysis_canvas_scroll", None)
        viewport = scroll.viewport() if scroll is not None else None
        fallback_width = int(getattr(self, "canvas", self).width())
        fallback_height = int(getattr(self, "canvas", self).height())
        width = int(viewport.width()) if viewport is not None else fallback_width
        height = int(viewport.height()) if viewport is not None else fallback_height
        return max(1, width), max(1, height)

    def _analysis_viewport_size(self) -> Tuple[int, int]:
        return self._raw_analysis_viewport_size()

    def _schedule_analysis_reflow(self) -> None:
        """Throttle live resize work while preserving the final viewport event."""
        timer = getattr(self, "_analysis_resize_timer", None)
        if timer is None or getattr(self, "canvas", None) is None:
            return
        if self._analysis_rendering:
            self._analysis_rerender_requested = True
        elif not timer.isActive():
            timer.start()

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802
        if watched is getattr(self, "_analysis_viewport_widget", None) and event.type() == QtCore.QEvent.Type.Resize:
            self._arrange_analysis_bar(watched.width())
        viewport = getattr(self, "_analysis_viewport_widget", None)
        if (
            viewport is not None
            and watched is viewport
            and event.type() == QtCore.QEvent.Type.Resize
        ):
            size = event.size()
            observed = (max(1, int(size.width())), max(1, int(size.height())))
            if observed != self._analysis_observed_viewport_size:
                self._analysis_observed_viewport_size = observed
                self._schedule_analysis_reflow()
        return super().eventFilter(watched, event)

    def _arrange_analysis_bar(self, width):
        # QWidget minimum widths may force a splitter to overflow. Use the
        # measured viewport so resizing either pane also reflows the tools.
        columns = 4 if width >= 800 else 2
        if getattr(self, "_bar_columns", 0) == columns:
            return
        self._bar_columns = columns
        for i, (label, control) in enumerate(self._analysis_controls):
            row, col = divmod(i, columns)
            self._analysis_bar.addWidget(label, row, col*2)
            self._analysis_bar.addWidget(control, row, col*2+1)
        for i in range(8):
            self._analysis_bar.setColumnStretch(i, int(i%2 and i<2*columns))

    def resizeEvent(self, event: Any) -> None:
        if hasattr(self, "_analysis_controls"):
            self._arrange_analysis_bar(self.tabs.width()-30)
        """Request throttled chart reflow during interactive window resizing."""
        super().resizeEvent(event)
        self._schedule_analysis_reflow()

    def _render_live_dashboard(self) -> None:
        if getattr(self, "figure", None) is None or getattr(self, "canvas", None) is None:
            return
        if self._analysis_rendering:
            self._analysis_rerender_requested = True
            return
        timer = getattr(self, "_analysis_resize_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        self._analysis_rendering = True
        self._analysis_rerender_requested = False
        try:
            self._render_live_dashboard_impl()
        finally:
            self._analysis_rendering = False
            current_viewport = self._raw_analysis_viewport_size()
            rerender = (
                self._analysis_rerender_requested
                or current_viewport != self._analysis_layout_viewport_size
            )
            self._analysis_rerender_requested = False
            if rerender:
                self._schedule_analysis_reflow()

    def _render_live_dashboard_impl(self) -> None:
        if getattr(self, "figure", None) is None or getattr(self, "canvas", None) is None:
            return
        figure = self.figure
        figure.clear()
        selected_stage = self._selected_analysis_stage()
        history = list(
            self._stage_histories.get(selected_stage, [])
            if selected_stage
            else self._metric_history
        )
        stage_groups = [
            (stage_id, list(self._stage_histories.get(stage_id, [])))
            for stage_id in self._stage_order
            if self._stage_histories.get(stage_id)
            and (not selected_stage or stage_id == selected_stage)
        ]
        if not stage_groups and history:
            stage_groups = [("", history)]
        self._sync_analysis_metric_menu(force=False)
        self._sync_analysis_epoch_selector(reset_to_latest=False)
        stage_text = "All stages (independent epoch axes)"
        if selected_stage:
            info = self._stage_info.get(selected_stage, {})
            stage_text = (
                f"Stage {int(info.get('stage_index', 1))}/"
                f"{int(info.get('stage_total', 1))}: "
                f"{info.get('stage_label', selected_stage)}"
            )
        elif self._stage_order:
            labels = [
                str(self._stage_info.get(stage_id, {}).get("stage_label", stage_id))
                for stage_id in self._stage_order
            ]
            stage_text += " - " + " | ".join(labels)
        latest_metric_summaries: List[str] = []
        for stage_id, stage_history in stage_groups:
            if not stage_history:
                continue
            label = str(
                self._stage_info.get(stage_id, {}).get(
                    "stage_label", stage_id or "Current run"
                )
            )
            metric_summary = _metric_event_summary(stage_history[-1])
            if metric_summary:
                latest_metric_summaries.append(f"{label}: {metric_summary}")
        if latest_metric_summaries:
            stage_text += "\n" + "\n".join(latest_metric_summaries)
        view = str(self.value("live_plot")) if "live_plot" in self.controls else "Regression"
        replay_kind, renderer = _LIVE_ANALYSIS_VIEWS.get(view, (None, None))
        if selected_stage and replay_kind and self._selected_regression_epoch() > 0:
            stage_text += f"\n{view} · epoch {self._selected_regression_epoch()}"
        if hasattr(self, "analysis_stage_summary"):
            self.analysis_stage_summary.setText(stage_text)
            self.analysis_stage_summary.updateGeometry()
            summary_parent = self.analysis_stage_summary.parentWidget()
            if summary_parent is not None and summary_parent.layout() is not None:
                summary_parent.layout().invalidate()
                summary_parent.layout().activate()
        if view == "Multi-Task":
            view = "MAE History"
        if view not in {"Regression", "MAE History"}:
            self._set_analysis_vertical_scroll(False)
            self._resize_analysis_canvas(360)
        if not history:
            self._set_analysis_vertical_scroll(False)
            self._resize_analysis_canvas(1)
            _analysis_idle_figure(figure)
            self.canvas.draw_idle()
            return
        regression_export_panels: List[
            Tuple[str, int, str, Dict[str, Any]]
        ] = []
        if view == "Regression":
            regression_stages = (
                [selected_stage]
                if selected_stage
                else [
                    stage_id
                    for stage_id in self._stage_order
                    if self._stage_histories.get(stage_id)
                ]
            )
            requested_epoch = (
                self._selected_regression_epoch() if selected_stage else 0
            )
            replay_payloads: List[Tuple[str, Dict[str, Any]]] = []
            for stage_id in regression_stages:
                payload = self._analysis_replay(stage_id, "regression", requested_epoch)
                if payload is not None:
                    replay_payloads.append((stage_id, payload))
            selected_metrics = set(self._selected_analysis_metrics())
            metric_color_index = {
                name: index
                for index, name in enumerate(self._analysis_metric_menu_names)
            }
            replay_panels: List[Tuple[str, int, str, Dict[str, Any]]] = []
            for stage_id, payload in replay_payloads:
                metrics = dict(payload.get("metrics", {}))
                for metric_name in _ordered_plottable_mae_metric_names(metrics):
                    if metric_name in selected_metrics:
                        replay_panels.append(
                            (
                                stage_id,
                                int(payload.get("epoch", 0)),
                                metric_name,
                                metrics[metric_name],
                            )
                        )
            if replay_panels:
                self._set_analysis_vertical_scroll(len(replay_panels) > 2)
                available_width, available_height = self._analysis_viewport_size()
                # One metric uses one height-aligned slot; every other case uses
                # exactly two viewport-width columns. Additional metrics add
                # rows only, which keeps stage/epoch redraws spatially stable.
                columns = 1 if len(replay_panels) == 1 else 2
                rows = int(math.ceil(len(replay_panels) / columns))
                if len(replay_panels) <= 2:
                    # One or two metrics always occupy one viewport-height row.
                    # There is no vertical expansion or hidden placeholder row.
                    target_height = available_height
                else:
                    row_height = max(
                        260,
                        min(360, int(round(0.39 * available_width))),
                    )
                    row_gap_px = 32
                    outer_y_px = 24
                    target_height = max(
                        460,
                        row_height * rows
                        + row_gap_px * (rows - 1)
                        + 2 * outer_y_px,
                        available_height,
                    )
                self._resize_analysis_canvas(target_height)
                regression_export_panels = list(replay_panels)
                for index, (stage_id, replayed_epoch, metric_name, metric) in enumerate(
                    replay_panels
                ):
                    axis = figure.add_subplot(rows, columns, index + 1)
                    label = str(
                        self._stage_info.get(stage_id, {}).get(
                            "stage_label", stage_id or "Current run"
                        )
                    )
                    _draw_regression_replay_panel(
                        axis,
                        metric_name=metric_name,
                        metric=metric,
                        stage_label=f"{label} | epoch {replayed_epoch}",
                        color=MAE_PLOT_COLORS[
                            metric_color_index.get(metric_name, 0)
                            % len(MAE_PLOT_COLORS)
                        ],
                    )
            else:
                self._set_analysis_vertical_scroll(False)
                self._resize_analysis_canvas(360)
                legacy_images = [
                    (
                        stage_id,
                        self._latest_regression_image(stage_id, requested_epoch),
                    )
                    for stage_id in regression_stages
                ]
                legacy_images = [
                    (stage_id, path)
                    for stage_id, path in legacy_images
                    if path is not None
                ]
                if legacy_images and selected_metrics:
                    from matplotlib import image as mpl_image

                    columns = 2 if len(legacy_images) > 1 else 1
                    rows = int(math.ceil(len(legacy_images) / columns))
                    self._set_analysis_vertical_scroll(len(legacy_images) > 2)
                    self._resize_analysis_canvas(max(420, 350 * rows))
                    for index, (stage_id, image_path) in enumerate(legacy_images):
                        axis = figure.add_subplot(rows, columns, index + 1)
                        axis.imshow(mpl_image.imread(str(image_path)))
                        axis.set_axis_off()
                        label = str(
                            self._stage_info.get(stage_id, {}).get(
                                "stage_label", stage_id or "Current run"
                            )
                        )
                        epoch_value = requested_epoch or self._stage_latest_artifact_epoch.get(
                            stage_id, 0
                        )
                        axis.set_title(
                            f"{label} - epoch {epoch_value}", loc="left",
                            fontsize=10, fontweight="bold", color="#302C3C", pad=6,
                        )
                else:
                    axis = figure.add_subplot(111)
                    axis.set_axis_off()
                    message = (
                        "No Regression metrics selected"
                        if not selected_metrics
                        else "Waiting for regression replay data"
                    )
                    axis.text(
                        0.5, 0.5, message,
                        ha="center", va="center", fontsize=13,
                        fontweight="bold", color="#302C3C",
                        transform=axis.transAxes,
                    )
        combined_mae_legend_bottom = 0.0
        if view == "MAE History":
            self._set_analysis_vertical_scroll(False)
            available_metric_names = _ordered_plottable_mae_metric_names({
                name
                for _stage_id, stage_history in stage_groups
                for item in stage_history
                for name in _event_all_mae(item)
            })
            metric_names = self._selected_analysis_metrics(
                available_metric_names
            )
            legend_columns = 2 if self.canvas.width() < 1200 else 4
            metric_legend_rows = int(math.ceil(
                len(metric_names) / max(1, legend_columns)
            ))
            stage_legend_rows = (
                int(math.ceil(len(stage_groups) / 4.0))
                if len(stage_groups) > 1 else 0
            )
            _available_width, available_height = self._analysis_viewport_size()
            extra_legend_rows = max(
                0, metric_legend_rows + stage_legend_rows - 2
            )
            unscaled_height = 390 + 18 * extra_legend_rows
            self._resize_analysis_canvas(max(
                available_height,
                int(round(0.85 * unscaled_height)),
            ))
            loss_axis, axis = figure.subplots(
                1, 2, gridspec_kw={"width_ratios": (0.85, 1.35)}
            )
            all_loss_values: List[float] = []
            for stage_index, (stage_id, stage_history) in enumerate(stage_groups):
                stage_label = str(
                    self._stage_info.get(stage_id, {}).get(
                        "stage_label", stage_id or "Current run"
                    )
                )
                stage_color = MAE_PLOT_COLORS[
                    stage_index % len(MAE_PLOT_COLORS)
                ]
                for key, split_label, linestyle, alpha in (
                    ("train_loss", "Train", "-", 0.95),
                    ("val_loss", "Validation", "--", 0.82),
                ):
                    x, y = self._finite_history(stage_history, key)
                    if not y:
                        continue
                    all_loss_values.extend(y)
                    loss_axis.plot(
                        x, y, marker="o", markersize=3,
                        linewidth=1.6 if split_label == "Train" else 1.8,
                        linestyle=linestyle, color=stage_color, alpha=alpha,
                        label=f"{stage_label} {split_label.lower()}",
                    )
            loss_axis.set_yscale("linear")
            self._style_axis(loss_axis, "Objective by training stage", "Loss")
            if loss_axis.lines:
                loss_axis.legend(frameon=False, fontsize=7)
            else:
                loss_axis.text(
                    0.5, 0.5, "No objective history",
                    ha="center", va="center", color="#797386",
                    transform=loss_axis.transAxes,
                )
            metric_handles: Dict[str, Any] = {}
            all_mae_values: List[float] = []
            stage_labels: List[str] = []
            for stage_index, (stage_id, stage_history) in enumerate(stage_groups):
                stage_label = str(
                    self._stage_info.get(stage_id, {}).get(
                        "stage_label", stage_id or "Current run"
                    )
                )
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
            self._style_axis(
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
                    0.5, 0.5,
                    (
                        "No MAE metrics selected"
                        if available_metric_names
                        else "No labeled validation data"
                    ),
                    ha="center", va="center", color="#797386",
                    transform=axis.transAxes,
                )
        elif renderer:
            getattr(self, renderer)(figure, stage_groups, self._selected_regression_epoch())
        elif view == "Physics Residuals":
            axis = figure.add_subplot(111)
            colors = ("#4A9478", "#4A7FC1", "#D48851", "#8F7AC8", "#C35F79")
            line_index = 0
            for stage_id, stage_history in stage_groups:
                stage_label = str(
                    self._stage_info.get(stage_id, {}).get(
                        "stage_label", stage_id or "Current run"
                    )
                )
                names = sorted({
                    name for item in stage_history
                    for name in item.get("physics_residual_max", {})
                })
                for name in names:
                    x, y = [], []
                    for item in stage_history:
                        value = item.get("physics_residual_max", {}).get(name)
                        if value is not None and math.isfinite(float(value)):
                            x.append(int(item.get("epoch", len(x) + 1)))
                            y.append(float(value))
                    if y:
                        axis.plot(x, y, marker="o", markersize=3, linewidth=1.6,
                                      label=f"{stage_label}: {name}",
                                      color=colors[line_index % len(colors)])
                        line_index += 1
            axis.set_yscale("symlog", linthresh=1e-8)
            self._style_axis(axis, "Physics diagnostics by stage", "Validation maximum (units in legend)")
            if axis.lines:
                axis.legend(frameon=False, fontsize=8, ncol=min(3, max(1, line_index)))
            else:
                axis.text(0.5, 0.5, "No iterative physics solver is active", ha="center", va="center",
                          color="#797386", transform=axis.transAxes)
        elif view == "Memory":
            axis = figure.add_subplot(111)
            colors = ("#8F7AC8", "#4A7FC1", "#4A9478", "#D48851", "#C35F79", "#76869B")
            for index, (stage_id, stage_history) in enumerate(stage_groups):
                memory_history = [
                    item for item in stage_history
                    if isinstance(item.get("memory"), dict)
                ]
                if not memory_history:
                    continue
                stage_label = str(
                    self._stage_info.get(stage_id, {}).get(
                        "stage_label", stage_id or "Current run"
                    )
                )
                for key, label, style, capacity in (
                    ("rss_mib", "RSS", "-", None),
                    ("mlx_active_mib", "MLX active", "--", "mlx_recommended_mib"),
                    ("mlx_cache_mib", "MLX cache", ":", "mlx_recommended_mib"),
                    ("mps_driver_mib", "MPS driver", "--", "mps_recommended_mib"),
                    ("cuda_reserved_mib", "CUDA reserved", "--", "cuda_total_mib"),
                ):
                    samples = [(item["epoch"], item["memory"][key]) for item in memory_history
                               if key in item["memory"] and (capacity is None or item["memory"].get(capacity, 0) > 0)]
                    if samples:
                        axis.plot(*zip(*samples), marker="o", markersize=3, linestyle=style,
                                  linewidth=1.7, label=f"{stage_label} · {label}",
                                  color=colors[index % len(colors)])
            self._style_axis(axis, "Process and accelerator memory", "MiB")
            if axis.lines:
                axis.legend(frameon=False, fontsize=8)
            else:
                axis.text(
                    0.5, 0.5, "Memory telemetry starts after the first epoch",
                    ha="center", va="center", color="#797386", transform=axis.transAxes,
                )
        if view == "Regression" and regression_export_panels:
            visible_axes = [
                axis for axis in figure.axes if axis.get_visible()
            ]
            canvas_width = max(1.0, float(self.canvas.width()))
            canvas_height = max(1.0, float(self.canvas.height()))
            outer_x_px = min(32.0, 0.06 * canvas_width)
            column_gap_px = min(36.0, 0.08 * canvas_width)
            slot_width = max(
                1.0,
                (
                    canvas_width
                    - 2.0 * outer_x_px
                    - column_gap_px
                ) / 2.0,
            )
            label_allowance_px = min(
                56.0, max(42.0, 0.18 * slot_width)
            )
            if len(visible_axes) <= 2:
                # One and two panels share the same two-column width budget and
                # the current viewport height. Toggling the second metric can
                # only change horizontal placement, never plot height.
                top_px = min(58.0, max(36.0, 0.18 * canvas_height))
                bottom_px = min(50.0, max(34.0, 0.17 * canvas_height))
                side_px = max(32.0, min(
                    canvas_height - top_px - bottom_px,
                    slot_width - label_allowance_px,
                ))
                for axis_index, axis in enumerate(visible_axes):
                    center_x = (
                        0.5 * canvas_width
                        if len(visible_axes) == 1
                        else (
                            outer_x_px
                            + axis_index * (slot_width + column_gap_px)
                            + 0.5 * slot_width
                        )
                    )
                    x_px = max(0.0, center_x - 0.5 * side_px)
                    axis.set_position((
                        x_px / canvas_width,
                        bottom_px / canvas_height,
                        side_px / canvas_width,
                        side_px / canvas_height,
                    ))
            else:
                # Multi-row Regression is width-led: two deterministic column
                # slots are derived from the live viewport, while rows only
                # extend the canvas downward. No empty subplot is constructed
                # for an odd final row, and text measurements cannot move or
                # progressively shrink the axes between redraws.
                rows = int(math.ceil(len(visible_axes) / 2.0))
                outer_y_px = min(24.0, 0.04 * canvas_height)
                row_gap_px = min(32.0, 0.06 * canvas_height)
                slot_height = max(
                    1.0,
                    (
                        canvas_height
                        - 2.0 * outer_y_px
                        - row_gap_px * (rows - 1)
                    ) / max(1, rows),
                )
                top_px = min(48.0, max(38.0, 0.135 * slot_height))
                bottom_px = min(50.0, max(40.0, 0.14 * slot_height))
                side_px = max(32.0, min(
                    slot_width - label_allowance_px,
                    slot_height - top_px - bottom_px,
                ))
                vertical_slack = max(
                    0.0,
                    slot_height - top_px - bottom_px - side_px,
                )
                for axis_index, axis in enumerate(visible_axes):
                    row_index, column_index = divmod(axis_index, 2)
                    center_x = (
                        outer_x_px
                        + column_index * (slot_width + column_gap_px)
                        + 0.5 * slot_width
                    )
                    row_bottom = (
                        outer_y_px
                        + (rows - row_index - 1)
                        * (slot_height + row_gap_px)
                    )
                    x_px = max(0.0, center_x - 0.5 * side_px)
                    y_px = (
                        row_bottom + bottom_px + 0.5 * vertical_slack
                    )
                    axis.set_position((
                        x_px / canvas_width,
                        y_px / canvas_height,
                        side_px / canvas_width,
                        side_px / canvas_height,
                    ))
        elif combined_mae_legend_bottom:
            figure.tight_layout(
                pad=1.5,
                rect=(0.0, combined_mae_legend_bottom, 1.0, 1.0),
            )
        else:
            figure.tight_layout(pad=1.5)
        self._export_live_dashboard_figure(
            view,
            selected_stage,
            regression_panels=regression_export_panels,
        )
        self.canvas.draw_idle()

    def _analysis_panel_grid(self, figure, count):
        rows = max(1, math.ceil(count / 2))
        self._set_analysis_vertical_scroll(rows > 1)
        self._resize_analysis_canvas(max(self._analysis_viewport_size()[1], 248 * rows))
        return [figure.add_subplot(rows, 2 if count > 1 else 1, index + 1)
                for index in range(count)]

    def _render_error_coverage(self, figure, stage_groups, _epoch):
        names = self._selected_analysis_metrics()
        if not names:
            axis = figure.add_subplot(111)
            axis.set_axis_off()
            axis.text(.5, .5, "Select a validation metric", ha="center", va="center", transform=axis.transAxes)
            return
        for axis, name in zip(self._analysis_panel_grid(figure, len(names)), names):
            coverage = None
            unit = VALIDATION_METRIC_UNITS.get(name, "")
            title = _mae_metric_legend_label(name).split(" [", 1)[0].removesuffix(" MAE").removesuffix("-MAE")
            self._style_axis(axis, title, unit)
            for index, (stage_id, history) in enumerate(stage_groups):
                stage = self._stage_info.get(stage_id, {}).get("stage_label", stage_id or "Current run")
                color = MAE_PLOT_COLORS[index % len(MAE_PLOT_COLORS)]
                validation = any(name in _event_all_mae(event) for event in history)
                fields = [
                    (_event_all_mae, "Val. MAE", "-", False),
                    ("validation_rmse", "Val. RMSE", "--", False),
                    ("validation_counts", "Val. components", ":", True),
                ] if validation else [
                    ("training_mae", "Train MAE", "-", False),
                    ("training_rmse", "Train RMSE", "--", False),
                    ("training_counts", "Train components", ":", True),
                ]
                for field, metric_kind, style, is_count in fields:
                    series = [(event["epoch"], (field(event) if callable(field) else event.get(field, {})).get(name))
                              for event in history]
                    samples = [(epoch, value) for epoch, value in series if value is not None and math.isfinite(value)]
                    if not samples:
                        continue
                    target = axis
                    if is_count:
                        if coverage is None:
                            coverage = axis.twinx()
                            coverage.set_ylabel("Observed components", fontsize=8, color="#797386")
                            coverage.tick_params(labelsize=8, colors="#797386")
                        target = coverage
                    target.plot(*zip(*samples), color=color, linestyle=style, marker=".", label=f"{stage} · {metric_kind}")
            lines = axis.lines + (coverage.lines if coverage is not None else [])
            if lines:
                axis.legend(lines, [line.get_label() for line in lines], frameon=False, fontsize=7)

    def _render_optical_spectra(self, figure, stage_groups, epoch):
        selected = set(self._selected_analysis_metrics())
        panels = []
        for stage_id, _ in stage_groups:
            payload = self._analysis_replay(stage_id, "spectra", epoch)
            if payload:
                panels.extend((stage_id, payload["epoch"], name, series)
                              for name, series in payload["series"].items() if name in selected)
        if not panels:
            axis = figure.add_subplot(111)
            axis.set_axis_off()
            axis.text(.5, .5, "No selected spectra with validation measurements in this stage",
                      ha="center", va="center", transform=axis.transAxes)
            return
        for axis, (stage_id, epoch, name, series) in zip(self._analysis_panel_grid(figure, len(panels)), panels):
            stage = self._stage_info.get(stage_id, {}).get("stage_label", stage_id)
            self._style_axis(axis, f"{stage} · {_M2D_TARGETS[name].title} · epoch {epoch}",
                             VALIDATION_METRIC_UNITS[name])
            axis.set_xlabel("Photon energy (eV)", color="#797386", fontsize=9)
            for column, (part, color) in enumerate((("Re", "#4A7FC1"), ("Im", "#C35F79"))):
                for key, style, label in (("actual", "-", "reference"), ("predicted", "--", "model")):
                    values = np.asarray(series[key], dtype=float)[:, column]
                    if np.isfinite(values).any():
                        axis.plot(series["energy_ev"], values, color=color, linestyle=style, marker=".",
                                  markersize=2, label=f"{part} {label}")
            axis.text(.02, .97, f"{series['sample_id']} · {series['component']}",
                      fontsize=7, transform=axis.transAxes, va="top")
            axis.legend(frameon=False, fontsize=7, loc="lower right")

    def _export_live_dashboard_figure(
        self,
        view: str,
        selected_stage: str,
        *,
        regression_panels: Sequence[
            Tuple[str, int, str, Dict[str, Any]]
        ] = (),
    ) -> Optional[Path]:
        """Save the current GUI chart at a stable 16:9 production ratio."""
        if getattr(self, "figure", None) is None:
            return None
        target_stage = str(selected_stage or self._active_stage_id).strip()
        directory = self._stage_artifacts.get(target_stage) if target_stage else None
        if directory is None:
            directory = self._artifact_dir
        if directory is None or not Path(directory).exists():
            return None
        plots = Path(directory) / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        view_slug = re.sub(r"[^a-z0-9]+", "_", str(view).lower()).strip("_")
        scope_source = (
            self._stage_info.get(target_stage, {}).get("stage_label", target_stage)
            if selected_stage else "all_stages"
        )
        scope = re.sub(
            r"[^a-z0-9]+", "_", str(scope_source).lower()
        ).strip("_") or "current"
        selected_metrics = tuple(self._selected_analysis_metrics())
        latest_epochs = tuple(
            (stage_id, int(self._stage_latest_artifact_epoch.get(stage_id, 0)))
            for stage_id in self._stage_order
        )
        epoch_suffix = ""
        replay_epoch = 0
        if view in {"Regression", "Optical Spectra"}:
            replay_epoch = self._selected_regression_epoch() if selected_stage else 0
            effective_epoch = replay_epoch or int(
                self._stage_latest_artifact_epoch.get(target_stage, 0)
            )
            epoch_suffix = (
                f"_epoch_{effective_epoch:04d}" if effective_epoch > 0 else "_latest"
            )
        destination = plots / f"gui_{view_slug}_{scope}{epoch_suffix}.png"
        export_jobs: List[
            Tuple[Path, Sequence[Tuple[str, int, str, Dict[str, Any]]], str]
        ] = []
        if view == "Regression" and regression_panels:
            export_jobs.append((destination, regression_panels, str(scope_source)))
            if not selected_stage:
                panels_by_stage: Dict[
                    str, List[Tuple[str, int, str, Dict[str, Any]]]
                ] = {}
                for panel in regression_panels:
                    panels_by_stage.setdefault(str(panel[0]), []).append(panel)
                for stage_id, stage_panels in panels_by_stage.items():
                    stage_directory = self._stage_artifacts.get(stage_id)
                    if stage_directory is None:
                        continue
                    stage_label = str(
                        self._stage_info.get(stage_id, {}).get(
                            "stage_label", stage_id or "current"
                        )
                    )
                    stage_scope = re.sub(
                        r"[^a-z0-9]+", "_", stage_label.lower()
                    ).strip("_") or "current"
                    stage_epoch = max(int(panel[1]) for panel in stage_panels)
                    stage_destination = (
                        Path(stage_directory)
                        / "plots"
                        / f"gui_regression_{stage_scope}_epoch_{stage_epoch:04d}.png"
                    )
                    if stage_destination != destination:
                        export_jobs.append(
                            (stage_destination, stage_panels, stage_label)
                        )
        signature = (
            tuple(str(job[0]) for job in export_jobs) or (str(destination),),
            str(view), str(selected_stage), replay_epoch,
            selected_metrics, latest_epochs,
        )
        expected_destinations = [job[0] for job in export_jobs] or [destination]
        if (
            signature == self._last_live_export_signature
            and all(path.is_file() for path in expected_destinations)
        ):
            return destination
        if export_jobs:
            for export_path, panels, export_scope in export_jobs:
                export_path.parent.mkdir(parents=True, exist_ok=True)
                if not self._save_regression_dashboard_image(
                    panels, export_path, export_scope
                ):
                    return None
            self._last_live_export_signature = signature
            return destination
        # Render an independent copy at the production ratio. The GUI Figure
        # remains bound to the viewport and cannot inherit export dimensions.
        if not self._save_live_figure_image(destination):
            return None
        self._last_live_export_signature = signature
        return destination

    def _save_regression_dashboard_image(
        self,
        panels: Sequence[Tuple[str, int, str, Dict[str, Any]]],
        destination: Path,
        scope_label: str,
    ) -> bool:
        """Render replay panels on an independent fixed 1600x900 canvas."""
        if not panels:
            return False
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            figure = Figure(
                figsize=(16.0, 9.0), dpi=100, facecolor="#FFFDFE"
            )
            canvas = FigureCanvasAgg(figure)
            rows, columns = _automatic_panel_grid(
                len(panels), max_columns=4
            )
            color_index = {
                name: index
                for index, name in enumerate(self._analysis_metric_menu_names)
            }
            for index, (stage_id, epoch, metric_name, metric) in enumerate(panels):
                axis = figure.add_subplot(rows, columns, index + 1)
                stage_label = str(
                    self._stage_info.get(stage_id, {}).get(
                        "stage_label", stage_id or "Current run"
                    )
                )
                _draw_regression_replay_panel(
                    axis,
                    metric_name=metric_name,
                    metric=metric,
                    stage_label=f"{stage_label} | epoch {epoch}",
                    color=MAE_PLOT_COLORS[
                        color_index.get(metric_name, 0) % len(MAE_PLOT_COLORS)
                    ],
                )
            for index in range(len(panels), rows * columns):
                unused_axis = figure.add_subplot(rows, columns, index + 1)
                unused_axis.set_visible(False)
            figure.suptitle(
                f"Validation Regression - {scope_label}",
                fontsize=12,
                fontweight="bold",
                color="#302C3C",
            )
            figure.tight_layout(pad=1.25, rect=(0.01, 0.01, 0.99, 0.955))
            canvas.draw()
            canvas.print_png(str(destination))
            return True
        except Exception as exc:
            self._append_log(
                f"[{self.backend._now()}] WARN: failed to save {destination}: {exc}"
            )
            return False

    def _save_live_figure_image(
        self, destination: Path, *, width: int = 1600, height: int = 900
    ) -> bool:
        """Render the GUI figure at a fixed ratio without resizing its canvas."""
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            export_figure = copy.deepcopy(self.figure)
            export_figure.set_dpi(100)
            export_figure.set_size_inches(width / 100.0, height / 100.0)
            export_canvas = FigureCanvasAgg(export_figure)
            export_canvas.draw()
            export_canvas.print_png(str(destination))
            return True
        except Exception as exc:
            self._append_log(
                f"[{self.backend._now()}] WARN: failed to save {destination}: {exc}"
            )
            return False

    @staticmethod
    def _artifact_dir_for_checkpoint(checkpoint: str) -> Path:
        path = Path(checkpoint or "model.pt").expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        return path.parent / "train" / path.stem

    def _open_artifacts(self) -> None:
        directory = self._artifact_dir or self._artifact_dir_for_checkpoint(
            str(self.value("out_ckpt"))
        )
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(directory)])
            elif os.name == "nt":
                os.startfile(str(directory))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(directory)])
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Open artifacts", str(exc))

    def _collect_config(self) -> Dict[str, Any]:
        """Export through the shared controller as e3mu-gui-config-v6."""
        self._enforce_spin_cutoff_bound()
        effective = self._merged_gui_values()
        self._gui_controller.values.update(effective)
        self._gui_controller.mode = self._selected_training_mode
        managed = self._gui_controller.export_v6()
        managed["values"].update(self._legacy_loss_preferences)
        managed["saved_at"] = self.backend._now()
        managed["gui"] = "pyqt6"
        managed["training_modes_by_dataset"] = dict(self._preferred_training_modes)
        managed["auto_research_space"] = (
            {name: list(spec) for name, spec in self._custom_search_specs.items()}
            if self._search_space_customized else None)
        managed["vars"] = {
            LEGACY_TK_VARIABLES[key]: value
            for key, value in effective.items()
            if key in LEGACY_TK_VARIABLES
        }
        return _desktop_export(self, managed, effective, self._selected_training_mode)

    def _apply_config(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            raise TypeError("Configuration must be a JSON object.")
        # Normalize any legacy schema through the shared migrator first.
        try:
            migrated, migration_warnings = migrate_legacy_gui_config(payload)
        except Exception as exc:
            raise TypeError(f"Configuration could not be migrated: {exc}") from exc
        self._last_config_warnings = list(migration_warnings)
        values = self.backend._extract_gui_values_from_config(migrated)
        if not values and not any(
            isinstance(migrated.get(name), dict)
            for name in ("values", "vars", "train_config", "sockets")
        ):
            raise TypeError(
                "Configuration does not contain recognized GUI or TrainConfig values."
            )
        _close_optical_form(self,save=False)
        self._optical_output_settings = dict(migrated.get("optical_prediction") or {})
        self._optical_prep_settings = dict(migrated.get("optical_preparation") or {})
        self._config_passthrough = copy.deepcopy(migrated)
        self._imported_train_payload = self.backend._extract_train_config_payload(migrated)
        for field_name in ("weight_decay", "ema_decay", "qeq_molecular_hardness_min",
                           "qeq_gaussian_molecular", "film_zero_field", "deq_permanent_interactions"):
            values.setdefault(field_name, GUI_DEFAULTS[field_name])
        raw_search_space = migrated.get("auto_research_space")
        if raw_search_space is None:
            custom_search_space: Dict[str, tuple] = {}
            search_space_customized = False
        elif not isinstance(raw_search_space, dict):
            raise TypeError("auto_research_space must be an object or null")
        else:
            custom_search_space = {
                str(name): self.backend.normalize_search_space_spec(str(name), spec)
                for name, spec in raw_search_space.items()
            }
            search_space_customized = True
        self._restore_native_architecture_values()
        self._signal_guard = True
        try:
            for key, value in values.items():
                if key in self.controls:
                    try:
                        self.set_value(key, value)
                    except (TypeError, ValueError) as exc:
                        self._last_config_warnings.append(f"{key}: {exc}")
        finally:
            self._signal_guard = False
        self._enforce_spin_cutoff_bound()
        # Import socket states through the shared controller.
        try:
            warnings = self._gui_controller.import_payload({**migrated, "values": values})
            for warning in warnings:
                if warning not in self._last_config_warnings:
                    self._last_config_warnings.append(warning)
        except Exception as exc:
            self._last_config_warnings.append(f"sockets: {exc}")
        if hasattr(self, "socket_panel"):
            socket_state = {
                "sockets": {
                    sid: {"enabled": self._gui_controller.socket_enabled(sid),
                          "weight": self._gui_controller.socket_weight(sid)}
                    for sid in self._gui_registry.socket_ids()
                },
                "controls": {
                    key: self._gui_controller.values[key]
                    for key in self._gui_registry.field_keys()
                    if self._gui_registry.fields[key].role == "control"
                    and key in self._gui_controller.values
                },
            }
            self.socket_panel.apply_socket_state(socket_state)
            self.socket_panel.apply_states(self._gui_controller.resolve())
        imported_mode = migrated.get("training_mode")
        if imported_mode is None:
            workflow = migrated.get("workflow") or {}
            imported_mode = workflow.get("mode")
        if imported_mode is None:
            imported_mode = self._imported_train_payload.get(
                "mode", self._selected_training_mode
            )
        imported_mode = str(imported_mode).strip().lower()
        self._imported_training_mode = imported_mode if imported_mode in _M2D_MODES else None
        self._preferred_training_modes = {
            str(profile): str(mode) for profile, mode in (migrated.get("training_modes_by_dataset") or {}).items()
            if mode in _M2D_MODES
        }
        self._custom_search_specs = dict(custom_search_space)
        self._search_space_customized = search_space_customized
        self._schedule_dataset_scan()
        self._refresh_tooltips()
        self.estimate_timer.start()
        self._update_thread_policy_label()


    def _import_config(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import GUI configuration", str(Path.home()), "JSON (*.json);;All files (*)"
        )
        if not path:
            return
        try:
            self._apply_config(json.loads(Path(path).read_text(encoding="utf-8")))
            self._append_log(f"[{self.backend._now()}] Imported GUI config: {path}")
            if self._last_config_warnings:
                self._append_log(
                    f"[{self.backend._now()}] Config migration warnings: "
                    + "; ".join(self._last_config_warnings)
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Import configuration", str(exc))

    def _export_config(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export GUI configuration", "e3mu_gui_config.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(self._collect_config(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            self._append_log(f"[{self.backend._now()}] Exported GUI config: {path}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export configuration", str(exc))

    def _save_default(self) -> None:
        try:
            self._default_path.write_text(
                json.dumps(self._collect_config(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            self._append_log(
                f"[{self.backend._now()}] Saved default config: {self._default_path}"
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save default", str(exc))

    def _load_default(self, *, silent: bool) -> None:
        if not self._default_path.is_file():
            return
        try:
            self._apply_config(
                json.loads(self._default_path.read_text(encoding="utf-8"))
            )
            if not silent:
                self._append_log(
                    f"[{self.backend._now()}] Loaded default config: {self._default_path}"
                )
        except Exception as exc:
            if not silent:
                QtWidgets.QMessageBox.warning(self, "Default configuration", str(exc))

    def _factory_reset(self) -> None:
        result = QtWidgets.QMessageBox.question(
            self,
            "Factory reset",
            "Reset every visible setting to the PyQt6 factory defaults?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if result != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._apply_config({"values": self._factory_values})
        _close_optical_form(self,save=False)
        self._optical_output_settings = {}
        self._optical_prep_settings = {}
        self._config_passthrough.clear()
        self._imported_train_payload.clear()

    def _browse(self, key: str, mode: str) -> None:
        current = str(self.value(key)).strip()
        start = str(Path(current).expanduser().parent) if current else str(Path.cwd())
        if mode == "save":
            path, _filter = QtWidgets.QFileDialog.getSaveFileName(
                self, "Select output checkpoint", current or "model.pt", "PyTorch (*.pt *.pth);;All files (*)"
            )
        else:
            filters = {
                "dataset": "HDF5 (*.h5 *.hdf5);;All files (*)",
                "data": "Datasets (*.h5 *.hdf5 *.extxyz *.xyz *.gz);;All files (*)",
                "checkpoint": "PyTorch (*.pt *.pth);;All files (*)",
                "structure": "Structures (*.xyz *.extxyz *.cif *.vasp POSCAR);;All files (*)",
            }
            path, _filter = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select file", start, filters.get(mode, "All files (*)")
            )
        if path:
            changed = path != current
            self.set_value(key, path)
            if not changed and key in {"dataset", "static_data", "response_data"}:
                self._dataset_selection_changed(key)
            if key == "base_ckpt":
                self._parameter_changed(key)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._training_running:
            result = QtWidgets.QMessageBox.question(
                self,
                "Training is running",
                "Stop the worker and close the application?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if result != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._stop_event.set()
        event.accept()


def run_qt_gui(backend: Any, argv: Optional[Sequence[str]] = None) -> int:
    """Create or reuse QApplication and run the modern research studio."""
    if not HAS_PYQT6:
        raise RuntimeError("PyQt6>=6.7,<7 is required for the modern GUI")
    app = QtWidgets.QApplication.instance()
    owns_application = app is None
    if app is None:
        app = QtWidgets.QApplication(list(argv or []))
    app.setApplicationName("E3MU Research Studio")
    app.setOrganizationName("Fona Group")
    app.setStyle("Fusion")
    window = ModernE3MUGui(backend)
    window.show()
    if owns_application:
        return int(app.exec())
    return 0
