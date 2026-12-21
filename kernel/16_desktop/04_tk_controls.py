

class TkDynamicSocketPanel(tk.Frame):
    """Tkinter mirror of DynamicSocketPanel driven by the same registry.

    Renders registered sockets by tier with status badges, enable switches,
    weight entries and socket-specific controls. Exposes apply_states(),
    collect_socket_state() and apply_socket_state() for 1:1 parity with the
    PyQt6 panel.
    """

    def __init__(self, master, registry: "GuiFieldRegistry", palette: Dict[str, str], on_change=None):
        super().__init__(master, background=palette["surface"])
        self.registry = registry
        self.palette = palette
        self.on_change = on_change
        self._states: List[SocketState] = []
        self._enabled: Dict[str, bool] = {}
        self._weights: Dict[str, float] = {}
        self._controls: Dict[str, tk.Variable] = {}
        self._control_widgets: Dict[str, tk.Widget] = {}
        self._socket_checks: Dict[str, tk.Checkbutton] = {}
        self._weight_entries: Dict[str, tk.Entry] = {}
        self._switches: Dict[str, tk.BooleanVar] = {}
        self._weight_vars: Dict[str, tk.StringVar] = {}
        self._badges: Dict[str, tk.Label] = {}
        self._reason_labels: Dict[str, tk.Label] = {}
        self._signal_guard = False
        self._build_ui()

    def show_modules(self, index):
        if index < 0:
            return
        visible = self._views[index][1]
        self.module_view.current(index)
        self.prep_host.pack_forget()
        if index==1:self.prep_host.pack(fill="x",padx=4,pady=6)
        for panel, ids in self._groups:
            panel.pack_forget()
            if any(sid in visible for sid in ids):
                panel.pack(fill="x", padx=4, pady=6)
            for sid in ids:
                self._module_cards[sid].pack_forget()
                if sid in visible:
                    self._module_cards[sid].pack(fill="x", pady=4)

    def _build_ui(self) -> None:
        tier_fills = {
            "Ground & Mechanics": self.palette.get("lavender", "#EEE9F8"),
            "Electrostatics & Optics": self.palette.get("blue", "#E2EDF9"),
            "Spin, Coupling & Electronic": self.palette.get("peach", "#F9E7DD"),
        }
        self._views = _module_views(self.registry)
        self._module_cards, self._groups = {}, []
        self.module_view = ttk.Combobox(self, state="readonly", values=[title for title,_ in self._views])
        self.module_view.pack(fill="x", padx=4, pady=3)
        self.module_view.current(0)
        self.module_view.bind("<<ComboboxSelected>>", lambda e: self.show_modules(self.module_view.current()))
        self.prep_host=h=tk.LabelFrame(self,text="RPA and SHG inputs",bg=self.palette["surface"],
                fg=self.palette["ink"],font=("Helvetica",12,"bold"),padx=10,pady=8)
        bar=tk.Frame(h,bg=h.cget("bg"))
        bar.pack(fill="x")
        self.prepare=ttk.Button(bar,text="Prepare inputs")
        self.prepare.pack(side="right",padx=(10,0))
        msg=tk.Label(bar,anchor="w",justify="left",bg=h.cget("bg"),fg=self.palette["ink"],wraplength=400)
        msg.pack(side="left",expand=True,fill="x")
        msg.bind("<Configure>",lambda e:msg.configure(wraplength=max(140,e.width-4)))
        self.prep_note=lambda text:msg.configure(text=text)
        self.prep_toggle=lambda opened:self.prepare.configure(text="Hide inputs" if opened else "Prepare inputs")
        for tier_name, socket_ids in self.registry.tiers():
            group = tk.LabelFrame(
                self, text=tier_name, background=self.palette["surface"],
                foreground=self.palette["ink"], font=("Helvetica", 12, "bold"),
                padx=10, pady=8,
            )
            group.pack(fill="x", expand=False, padx=4, pady=6)
            self._groups.append((group, socket_ids))
            for socket_id in socket_ids:
                spec = self.registry.router.spec(socket_id)
                self._build_socket_card(group, spec, tier_fills.get(tier_name, self.palette["surface"]))

    def _build_socket_card(self, parent, spec: "SocketUISpec", fill: str) -> None:
        card = tk.Frame(parent, background=fill, highlightthickness=1,
                        highlightbackground=self.palette.get("line", "#E9E3ED"))
        card.pack(fill="x", pady=4)
        self._module_cards[spec.socket_id] = card

        header = tk.Frame(card, background=fill)
        header.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(header, text=spec.title, background=fill,
                 foreground=self.palette["ink"], font=("Helvetica", 11, "bold")).pack(side="left")
        badge = tk.Label(header, text="—", background=self.palette.get("badge_optional", "#2196F3"),
                         foreground="#FFFFFF", font=("Helvetica", 9, "bold"), padx=6)
        badge.pack(side="left", padx=6)
        self._badges[spec.socket_id] = badge

        var = tk.BooleanVar(value=spec.default_weight > 0)
        var.trace_add("write", lambda *_a, sid=spec.socket_id: self._on_socket_toggled(sid))
        chk = tk.Checkbutton(header, text="On", variable=var, background=fill, activebackground=fill)
        self._socket_checks[spec.socket_id] = chk
        chk.pack(side="right")
        self._switches[spec.socket_id] = var

        if spec.summary:
            tk.Label(card, text=spec.summary, background=fill, foreground=self.palette["muted"],
                     wraplength=520, justify="left", font=("Helvetica", 9)).pack(fill="x", padx=8)

        reason = tk.Label(card, text="", background=fill, foreground=self.palette.get("danger", "#B6536A"),
                          wraplength=520, justify="left", font=("Helvetica", 9, "italic"))
        self._reason_labels[spec.socket_id] = reason

        domains = ", ".join(f"{d}D" for d in spec.domains) if spec.domains else "any"
        targets = ", ".join(spec.targets[:4]) + (f" +{len(spec.targets) - 4}" if len(spec.targets) > 4 else "")
        tk.Label(card, text=f"Domains: {domains}  ·  Targets: {targets}", background=fill,
                 foreground=self.palette["muted"], font=("Helvetica", 8)).pack(fill="x", padx=8)

        weight_row = tk.Frame(card, background=fill)
        weight_row.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(weight_row, text="Weight:", background=fill, foreground=self.palette["muted"],
                 font=("Helvetica", 9)).pack(side="left")
        wvar = tk.StringVar(value=str(spec.default_weight))
        entry = tk.Entry(weight_row, textvariable=wvar, width=8)
        entry.pack(side="left", padx=4)
        entry.bind("<FocusOut>", lambda _e, sid=spec.socket_id: self._on_weight_changed(sid))
        self._weight_vars[spec.socket_id] = wvar
        self._weight_entries[spec.socket_id] = entry
        self._weights[spec.socket_id] = spec.default_weight

        if spec.socket_id == "linear_optics_rpa":
            sections = list(_optical_control_groups(spec))
            self.optical_section = ttk.Combobox(card, state="readonly",
                  values=[title for title, _, _ in sections])
            self.optical_section.pack(fill="x", padx=8, pady=(6, 2))
            self.optical_pages = []
            for title, summary, fields in sections:
                page = tk.Frame(card, background=fill)
                self.optical_pages.append(page)
                tk.Label(page, text=summary, background=fill, foreground=self.palette["muted"],
                         wraplength=354, justify="left", font=("Helvetica", 10)).pack(
                         fill="x", anchor="w", padx=8, pady=(1, 5))
                for ctrl in fields:
                    self._build_control(page, ctrl, fill)
                hint = tk.Label(page, background=fill, foreground=self.palette["ink"],
                                wraplength=354, justify="left", font=("Helvetica", 10))
                hint.pack(fill="x", padx=8, pady=3)
                for ctrl in fields:
                    show_help = lambda event, c=ctrl, label=hint: label.configure(text=_optical_ui_hint(c))
                    editor = self._control_widgets[ctrl.key]
                    for child in editor.master.winfo_children():
                        child.bind("<Enter>", show_help, add="+")
                    editor.bind("<FocusIn>", show_help, add="+")
            def select(event=None):
                for page in self.optical_pages:
                    page.pack_forget()
                self.optical_pages[self.optical_section.current()].pack(fill="x")
            self.optical_section.current(0)
            self.optical_section.bind("<<ComboboxSelected>>", select)
            select()
        else:
            for ctrl in spec.controls:
                self._build_control(card, ctrl, fill)

        self._enabled[spec.socket_id] = var.get()

    def _build_control(self, parent, ctrl, fill: str) -> None:
        row = tk.Frame(parent, background=fill)
        row.pack(fill="x", padx=8, pady=1)
        tk.Label(row, text=ctrl.label + ":", background=fill, foreground=self.palette["muted"],
                 width=24, wraplength=120, justify="left", anchor="w", font=("Helvetica", 9)).pack(side="left")
        if ctrl.kind == "bool":
            var = tk.BooleanVar(value=bool(ctrl.default))
            var.trace_add("write", lambda *_a: self._notify())
            widget = tk.Checkbutton(row, variable=var, background=fill, activebackground=fill)
        elif ctrl.kind == "choice" and ctrl.choices:
            var = tk.StringVar(value=str(ctrl.default))
            widget = ttk.Combobox(row, textvariable=var, values=[str(c) for c in ctrl.choices],
                                  state="readonly", width=18)
            widget.bind("<<ComboboxSelected>>", lambda _e: self._notify())
        else:
            var = tk.StringVar(value=str(ctrl.default))
            widget = tk.Entry(row, textvariable=var, width=20 if ctrl.kind == "text" else 12)
            widget.bind("<FocusOut>", lambda _e: self._notify())
            widget.bind("<Return>", lambda _e: self._notify())
        widget.pack(side="left")
        if ctrl.key == "optical_position_fit":
            def browse():
                value = filedialog.askopenfilename(parent=row, title="Select a fitted position operator",
                        filetypes=[("NumPy archive", "*.npz")])
                if value:
                    var.set(value)
                    self._notify()
            ttk.Button(row, text="…", width=2, command=browse).pack(side="left")
        self._controls[ctrl.key] = var
        self._control_widgets[ctrl.key] = widget

    def _notify(self) -> None:
        if not self._signal_guard and self.on_change is not None:
            self.on_change()

    def _on_socket_toggled(self, socket_id: str) -> None:
        var = self._switches.get(socket_id)
        if var is not None:
            self._enabled[socket_id] = bool(var.get())
        self._notify()

    def _on_weight_changed(self, socket_id: str) -> None:
        var = self._weight_vars.get(socket_id)
        if var is None:
            return
        try:
            self._weights[socket_id] = float(var.get())
        except (TypeError, ValueError):
            pass
        self._notify()

    def apply_states(self, states: List[SocketState]) -> None:
        self._states = states
        control_values = self.collect_socket_state()["controls"]
        self._signal_guard = True
        try:
            for state in states:
                sid = state.socket_id
                badge = self._badges.get(sid)
                if badge is not None:
                    if self.registry.router.is_reserved(sid):
                        label, color = "Reserved", self.palette.get("badge_reserved", "#FF9800")
                    else:
                        label = {SOCKET_ACTIVE: "Active", SOCKET_OPTIONAL: "Optional",
                                 SOCKET_UNAVAILABLE: "Unavailable"}.get(state.state, "Unknown")
                        color = {SOCKET_ACTIVE: self.palette.get("badge_active", "#4CAF50"),
                                 SOCKET_OPTIONAL: self.palette.get("badge_optional", "#2196F3"),
                                 SOCKET_UNAVAILABLE: self.palette.get("badge_unavailable", "#9E9E9E")
                                 }.get(state.state, "#9E9E9E")
                    badge.configure(text=label, background=color)
                var = self._switches.get(sid)
                if var is not None:
                    var.set(bool(state.enabled))
                wvar = self._weight_vars.get(sid)
                if wvar is not None:
                    wvar.set(str(state.weight))
                self._enabled[sid] = bool(state.enabled)
                self._weights[sid] = float(state.weight)
                locked = state.state == SOCKET_UNAVAILABLE or self.registry.router.is_reserved(sid)
                self._socket_checks[sid].configure(state="disabled" if locked else "normal")
                active = state.enabled and not locked
                self._weight_entries[sid].configure(state="normal" if active else "readonly")
                for control in self.registry.router.spec(sid).controls:
                    relevant = _gui_socket_control_enabled(control.key, control_values, active)
                    widget = self._control_widgets[control.key]
                    normal = "readonly" if isinstance(widget, ttk.Combobox) else "normal"
                    widget.configure(state=normal if relevant else "disabled")
                reason = self._reason_labels.get(sid)
                if reason is not None:
                    if state.reason:
                        reason.configure(text=state.reason)
                        if not reason.winfo_manager():
                            reason.pack(fill="x", padx=8, after=reason.master.winfo_children()[0])
                    else:
                        reason.pack_forget()
        finally:
            self._signal_guard = False

    def collect_socket_state(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"sockets": {}, "controls": {}}
        for socket_id in self.registry.socket_ids():
            result["sockets"][socket_id] = {
                "enabled": bool(self._enabled.get(socket_id, False)),
                "weight": float(self._weights.get(socket_id, 1.0)),
            }
        for key, var in self._controls.items():
            result["controls"][key] = _gui_control_text(var.get(), self.registry.fields[key])
        return result

    def apply_socket_state(self, data: Dict[str, Any], *, notify: bool = True) -> None:
        self._signal_guard = True
        try:
            for socket_id, sock in (data.get("sockets") or {}).items():
                enabled = bool(sock.get("enabled", False)) if isinstance(sock, dict) else bool(sock)
                weight = float(sock.get("weight", 1.0)) if isinstance(sock, dict) else 1.0
                var = self._switches.get(socket_id)
                if var is not None:
                    var.set(enabled)
                wvar = self._weight_vars.get(socket_id)
                if wvar is not None:
                    wvar.set(str(weight))
                self._enabled[socket_id] = enabled
                self._weights[socket_id] = weight
            for key, value in (data.get("controls") or {}).items():
                var = self._controls.get(key)
                if var is not None:
                    var.set(_ipa_reference_choice(value) if key == "independent_ipa" else value)
        finally:
            self._signal_guard = False
        if notify:
            self._notify()

    def socket_ids(self) -> List[str]:
        return self.registry.socket_ids()

    def field_keys(self) -> List[str]:
        return self.registry.field_keys()
