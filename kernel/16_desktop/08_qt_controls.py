

class ScrollSafeComboBox(QtWidgets.QComboBox):
    """Let the containing page receive wheel events when the menu is closed."""

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor("#6C6278" if self.isEnabled() else "#ADA6B3"), 1.5))
        x, y = self.width()-16, self.height()//2
        painter.drawPolyline(QtCore.QPoint(x-4,y-2),QtCore.QPoint(x,y+2),QtCore.QPoint(x+4,y-2))
        painter.end()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802
        if self.view().isVisible():
            super().wheelEvent(event)
            return
        scroll = self.parentWidget()
        while scroll is not None and not isinstance(scroll, QtWidgets.QScrollArea):
            scroll = scroll.parentWidget()
        if scroll is None:
            event.ignore()
            return
        viewport = scroll.viewport()
        wheel = QtGui.QWheelEvent(
            viewport.mapFromGlobal(event.globalPosition()), event.globalPosition(),
            event.pixelDelta(), event.angleDelta(), event.buttons(), event.modifiers(),
            event.phase(), event.inverted(), device=event.pointingDevice(),
        )
        QtWidgets.QApplication.sendEvent(viewport, wheel)
        event.setAccepted(wheel.isAccepted())


# Live views that use the shared stage selection and layout. A replay view
# declares the snapshot it consumes; other renderers read scalar epoch events.
_LIVE_ANALYSIS_VIEWS = {
    "Regression": ("regression", None),
    "MAE History": (None, None),
    "Error & Coverage": (None, "_render_error_coverage"),
    "Optical Spectra": ("spectra", "_render_optical_spectra"),
    "Physics Residuals": (None, None),
    "Memory": (None, None),
}
_LIVE_ANALYSIS_MEMORY_EPOCHS = 3
_LIVE_ANALYSIS_ARTIFACTS = {
    "regression": ("regression_data_epoch_{epoch:04d}.npz", _load_regression_plot_data),
    "spectra": ("optical_spectra_epoch_{epoch:04d}.json", lambda path: json.loads(path.read_text(encoding="utf-8"))),
}


class DynamicSocketPanel(QtWidgets.QWidget):
    """Declarative socket panel driven by GuiFieldRegistry and SocketRouter.

    Renders registered sockets by tier, with status badges, toggle switches,
    weight inputs, and socket-specific controls. Provides apply_states(),
    collect_socket_state(), and apply_socket_state() interfaces.
    """

    changed = QtCore.pyqtSignal()

    def __init__(self, registry: GuiFieldRegistry, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.registry = registry
        self._states: List[SocketState] = []
        self._enabled: Dict[str, bool] = {}
        self._weights: Dict[str, float] = {}
        self._controls: Dict[str, QtWidgets.QWidget] = {}
        self._switches: Dict[str, ModernSwitch] = {}
        self._weight_edits: Dict[str, QtWidgets.QLineEdit] = {}
        self._badges: Dict[str, QtWidgets.QLabel] = {}
        self._reason_labels: Dict[str, QtWidgets.QLabel] = {}
        self._signal_guard = False

        self._build_ui()

    def show_modules(self, index):
        if index < 0:
            return
        if index != self.module_view.currentIndex():
            self.module_view.setCurrentIndex(index)
            return
        visible = self._views[index][1]
        self.prep_host.setVisible(index==1)
        for panel, ids in self._groups:
            panel.setVisible(any(sid in visible for sid in ids))
            for sid in ids:
                self._module_cards[sid].setVisible(sid in visible)

    def _build_ui(self) -> None:
        """Build the panel with tier groups."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(13)

        self._views = _module_views(self.registry)
        self._module_cards, self._groups = {}, []
        self.module_view = ScrollSafeComboBox()
        self.module_view.addItems([title for title,_ in self._views])
        self.module_view.currentIndexChanged.connect(self.show_modules)
        self.module_view.setToolTip(_MODULE_TIP)
        layout.addWidget(self.module_view)
        self.prep_host=h=Card("RPA and SHG inputs","","#F8F6FC")
        bar=QtWidgets.QHBoxLayout()
        msg=QtWidgets.QLabel()
        msg.setWordWrap(True)
        self.prepare=QtWidgets.QPushButton("Prepare inputs")
        self.prep_note=msg.setText
        self.prep_toggle=lambda opened:self.prepare.setText("Hide inputs" if opened else "Prepare inputs")
        bar.addWidget(msg,1)
        bar.addWidget(self.prepare)
        h.body_layout.addLayout(bar)
        layout.addWidget(h)
        h.hide()
        for tier_name, socket_ids in self.registry.tiers():
            tier_card = self._build_tier(tier_name, socket_ids)
            layout.addWidget(tier_card)
            self._groups.append((tier_card, socket_ids))

    def _build_tier(self, tier_name: str, socket_ids: Tuple[str, ...]) -> Card:
        """Build a single tier group card."""
        tier_colors = {
            "Ground & Mechanics": PALETTE["tier1_bg"],
            "Electrostatics & Optics": PALETTE["tier2_bg"],
            "Spin, Coupling & Electronic": PALETTE["tier3_bg"],
        }
        color = tier_colors.get(tier_name, PALETTE["socket_card"])

        card = Card(tier_name, "", color)

        for socket_id in socket_ids:
            spec = self.registry.router.spec(socket_id)
            socket_widget = self._build_socket_card(spec)
            card.body_layout.addWidget(socket_widget)
            self._module_cards[socket_id] = socket_widget

        return card

    def _build_socket_card(self, spec: SocketUISpec) -> QtWidgets.QWidget:
        """Build a single socket card with toggle, weight, and controls."""
        frame = QtWidgets.QFrame()
        frame.setObjectName("socketCard")
        frame.setStyleSheet(
            f"QFrame#socketCard {{ background: {PALETTE['socket_card']}; "
            "border: 1px solid #E9E3ED; border-radius: 12px; }"
        )

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # Header row: title + badge + switch
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(8)

        title = QtWidgets.QLabel(spec.title)
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 13px; font-weight: 600; color: #302C3C;")
        header.addWidget(title)

        # Status badge
        badge = QtWidgets.QLabel("—")
        badge.setStyleSheet(
            f"background: {PALETTE['badge_optional']}; color: white; "
            "padding: 2px 8px; border-radius: 8px; font-size: 10px; font-weight: 600;"
        )
        header.addWidget(badge)
        self._badges[spec.socket_id] = badge

        header.addStretch(1)

        # Enable switch
        switch = ModernSwitch()
        switch.setChecked(spec.default_weight > 0)
        switch.toggled.connect(lambda checked, sid=spec.socket_id: self._on_socket_toggled(sid, checked))
        header.addWidget(switch)
        self._switches[spec.socket_id] = switch

        layout.addLayout(header)

        # Summary
        if spec.summary:
            summary = QtWidgets.QLabel(spec.summary)
            summary.setWordWrap(True)
            summary.setStyleSheet("color: #797386; font-size: 11px;")
            layout.addWidget(summary)

        # Reason label (for unavailable/reserved)
        reason = QtWidgets.QLabel("")
        reason.setWordWrap(True)
        reason.setStyleSheet("color: #B6536A; font-size: 10px; font-style: italic;")
        reason.setVisible(False)
        layout.addWidget(reason)
        self._reason_labels[spec.socket_id] = reason

        # Domains and targets
        domain_text = ", ".join(f"{d}D" for d in spec.domains) if spec.domains else "any"
        target_text = ", ".join(spec.targets[:4])
        if len(spec.targets) > 4:
            target_text += f" +{len(spec.targets) - 4}"
        info = QtWidgets.QLabel(f"Domains: {domain_text}  ·  Targets: {target_text}")
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {PALETTE['muted']}; font-size: 10px;")
        layout.addWidget(info)

        # Weight input
        weight_row = QtWidgets.QHBoxLayout()
        weight_row.setSpacing(6)
        weight_label = QtWidgets.QLabel("Weight:")
        weight_label.setStyleSheet("font-size: 11px; color: #665E70;")
        weight_row.addWidget(weight_label)

        weight_key = f"w_{spec.socket_id}"
        weight_edit = QtWidgets.QLineEdit(str(spec.default_weight))
        weight_edit.setFixedWidth(80)
        weight_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #DDD6E2; border-radius: 6px; "
            "padding: 3px 6px; font-size: 11px; }"
        )
        weight_edit.editingFinished.connect(
            lambda sid=spec.socket_id: self._on_weight_changed(sid)
        )
        weight_row.addWidget(weight_edit)
        self._weight_edits[weight_key] = weight_edit

        weight_row.addStretch(1)
        layout.addLayout(weight_row)
        self._weights[spec.socket_id] = spec.default_weight

        # Socket-specific controls
        controls_layout = QtWidgets.QVBoxLayout()
        controls_layout.setSpacing(4)

        if spec.socket_id == "linear_optics_rpa":
            self.optical_section = ScrollSafeComboBox()
            self.optical_pages = QtWidgets.QStackedWidget()
            for title, summary, fields in _optical_control_groups(spec):
                self.optical_section.addItem(title)
                page = QtWidgets.QWidget()
                group = QtWidgets.QVBoxLayout(page)
                group.setContentsMargins(0, 2, 0, 2)
                group.setSpacing(3)
                description = QtWidgets.QLabel(summary)
                description.setWordWrap(True)
                description.setStyleSheet("color:#665E70; font-size:11px;")
                group.addWidget(description)
                for ctrl in fields:
                    row = self._make_control(ctrl)
                    row.setToolTip(_optical_ui_hint(ctrl))
                    self._controls[ctrl.key].setToolTip(_optical_ui_hint(ctrl))
                    group.addWidget(row)
                group.addStretch(1)
                self.optical_pages.addWidget(page)
            self.optical_section.currentIndexChanged.connect(self.optical_pages.setCurrentIndex)
            controls_layout.addWidget(self.optical_section)
            controls_layout.addWidget(self.optical_pages)
        else:
            for ctrl in spec.controls:
                controls_layout.addWidget(self._make_control(ctrl))

        if controls_layout.count() > 0:
            layout.addLayout(controls_layout)

        return frame

    def _make_control(self, ctrl: ControlSpec) -> QtWidgets.QWidget:
        """Create a widget for a ControlSpec."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(6)

        label = QtWidgets.QLabel(ctrl.label + ":")
        label.setMinimumWidth(140)
        label.setMaximumWidth(200)
        label.setWordWrap(True)
        label.setStyleSheet("font-size: 11px; color: #665E70;")
        layout.addWidget(label)

        if ctrl.kind == "bool":
            widget = ModernSwitch()
            widget.setChecked(bool(ctrl.default))
            widget.toggled.connect(lambda checked, k=ctrl.key: self._on_control_changed(k, checked))
        elif ctrl.kind == "choice" and ctrl.choices:
            widget = ScrollSafeComboBox()
            widget.addItems([str(c) for c in ctrl.choices])
            if ctrl.default in ctrl.choices:
                widget.setCurrentText(str(ctrl.default))
            widget.setStyleSheet(
                "QComboBox { border: 1px solid #DDD6E2; border-radius: 6px; "
                "padding: 2px 6px; font-size: 11px; }"
            )
            widget.currentTextChanged.connect(lambda text, k=ctrl.key: self._on_control_changed(k, text))
        else:
            widget = QtWidgets.QLineEdit(str(ctrl.default))
            if ctrl.kind == "text":
                widget.setMinimumWidth(120)
                widget.setClearButtonEnabled(True)
            else:
                widget.setFixedWidth(94)
            widget.setStyleSheet(
                "QLineEdit { border: 1px solid #DDD6E2; border-radius: 6px; "
                "padding: 3px 6px; font-size: 11px; }"
            )
            widget.editingFinished.connect(lambda k=ctrl.key: self._on_control_finished(k))

        layout.addWidget(widget)
        if ctrl.key == "optical_position_fit":
            button = QtWidgets.QPushButton("…")
            button.setFixedWidth(30)
            def browse():
                value, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self,"Select a fitted position operator","","NumPy archive (*.npz)",
                    options=QtWidgets.QFileDialog.Option.DontUseNativeDialog)
                if value:
                    widget.setText(value)
                    self._on_control_finished(ctrl.key)
            button.clicked.connect(browse)
            layout.addWidget(button)
        else:
            layout.addStretch(1)

        self._controls[ctrl.key] = widget

        if ctrl.help:
            row.setToolTip(ctrl.help)
            label.setToolTip(ctrl.help)

        return row

    def _on_socket_toggled(self, socket_id: str, checked: bool) -> None:
        """Handle socket enable/disable."""
        if self._signal_guard:
            return
        self._enabled[socket_id] = checked
        self.changed.emit()

    def _on_weight_changed(self, socket_id: str) -> None:
        """Handle weight changes."""
        if self._signal_guard:
            return
        key = f"w_{socket_id}"
        edit = self._weight_edits.get(key)
        if edit:
            try:
                self._weights[socket_id] = float(edit.text())
                self.changed.emit()
            except ValueError:
                pass

    def _on_control_changed(self, key: str, value: Any) -> None:
        """Handle control changes."""
        if self._signal_guard:
            return
        self.changed.emit()

    def _on_control_finished(self, key: str) -> None:
        """Handle text control editing finished."""
        if self._signal_guard:
            return
        self.changed.emit()

    def apply_states(self, states: List[SocketState]) -> None:
        """Apply socket states to update badges and enabled status."""
        self._states = states
        control_values = self.collect_socket_state()["controls"]
        self._signal_guard = True
        try:
            for state in states:
                sid = state.socket_id

                # Update badge
                badge = self._badges.get(sid)
                if badge:
                    badge_colors = {
                        SOCKET_ACTIVE: PALETTE["badge_active"],
                        SOCKET_OPTIONAL: PALETTE["badge_optional"],
                        SOCKET_UNAVAILABLE: PALETTE["badge_unavailable"],
                    }
                    label = {
                        SOCKET_ACTIVE: "Active",
                        SOCKET_OPTIONAL: "Optional",
                        SOCKET_UNAVAILABLE: "Unavailable",
                    }.get(state.state, "Unknown")

                    # Check if reserved
                    if self.registry.router.is_reserved(sid):
                        label = "Reserved"
                        color = PALETTE["badge_reserved"]
                    else:
                        color = badge_colors.get(state.state, PALETTE["badge_unavailable"])

                    badge.setText(label)
                    badge.setStyleSheet(
                        f"background: {color}; color: white; "
                        "padding: 2px 8px; border-radius: 8px; "
                        "font-size: 10px; font-weight: 600;"
                    )

                # Update reason label
                reason = self._reason_labels.get(sid)
                if reason:
                    if state.reason:
                        reason.setText(state.reason)
                        reason.setVisible(True)
                    else:
                        reason.setVisible(False)

                # Update switch
                switch = self._switches.get(sid)
                is_locked = (state.state == SOCKET_UNAVAILABLE
                             or self.registry.router.is_reserved(sid))
                if switch:
                    switch.setChecked(state.enabled)
                    switch.setEnabled(not is_locked)

                # Update enabled tracking
                self._enabled[sid] = state.enabled
                self._weights[sid] = state.weight

                # Update weight edit
                weight_edit = self._weight_edits.get(f"w_{sid}")
                if weight_edit:
                    weight_edit.setText(str(state.weight))
                    read_only = not state.enabled or is_locked
                    weight_edit.setReadOnly(read_only)
                    if read_only:
                        weight_edit.setStyleSheet(
                            "QLineEdit { border: 1px solid #DDD6E2; border-radius: 6px; "
                            "padding: 3px 6px; font-size: 11px; "
                            "background: #F3F0F5; color: #9A92A6; }")
                    else:
                        weight_edit.setStyleSheet(
                            "QLineEdit { border: 1px solid #DDD6E2; border-radius: 6px; "
                            "padding: 3px 6px; font-size: 11px; }")

                # Disable controls for locked sockets
                for control in self.registry.router.spec(sid).controls:
                    widget = self._controls[control.key]
                    widget.setEnabled(_gui_socket_control_enabled(control.key, control_values, state.enabled and not is_locked))
        finally:
            self._signal_guard = False

    def collect_socket_state(self) -> Dict[str, Any]:
        """Collect current socket state as a dict."""
        result = {
            "sockets": {},
            "controls": {},
        }
        for socket_id in self.registry.socket_ids():
            result["sockets"][socket_id] = {
                "enabled": self._enabled.get(socket_id, False),
                "weight": self._weights.get(socket_id, 1.0),
            }

        for key, widget in self._controls.items():
            if isinstance(widget, ModernSwitch):
                result["controls"][key] = widget.isChecked()
            elif isinstance(widget, QtWidgets.QComboBox):
                result["controls"][key] = widget.currentText()
            elif isinstance(widget, QtWidgets.QLineEdit):
                result["controls"][key] = _gui_control_text(widget.text(), self.registry.fields[key])

        return result

    def apply_socket_state(self, data: Dict[str, Any], *, notify: bool = True) -> None:
        """Apply a collected state dict back to the panel."""
        self._signal_guard = True
        try:
            sockets = data.get("sockets", {})
            for socket_id, sock_data in sockets.items():
                if isinstance(sock_data, dict):
                    enabled = sock_data.get("enabled", False)
                    weight = sock_data.get("weight", 1.0)
                else:
                    enabled = bool(sock_data)
                    weight = 1.0

                switch = self._switches.get(socket_id)
                if switch:
                    switch.setChecked(enabled)
                self._enabled[socket_id] = enabled

                weight_edit = self._weight_edits.get(f"w_{socket_id}")
                if weight_edit:
                    weight_edit.setText(str(weight))
                self._weights[socket_id] = float(weight)

            controls = data.get("controls", {})
            for key, value in controls.items():
                widget = self._controls.get(key)
                if widget is None:
                    continue
                if isinstance(widget, ModernSwitch):
                    widget.setChecked(_coerce_config_bool(value))
                elif isinstance(widget, QtWidgets.QComboBox):
                    widget.setCurrentText(_ipa_reference_choice(value) if key == "independent_ipa" else str(value))
                elif isinstance(widget, QtWidgets.QLineEdit):
                    widget.setText(str(value))
        finally:
            self._signal_guard = False
        if notify:
            self.changed.emit()

    def socket_ids(self) -> List[str]:
        """Expose socket IDs for testing."""
        return self.registry.socket_ids()

    def field_keys(self) -> List[str]:
        """Expose field keys for testing."""
        return self.registry.field_keys()
