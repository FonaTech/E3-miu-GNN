

class MixedGranularityE3GNN(DualLayerFieldModel):
    """Atomic, domain, and spin layers coupled through scalar FiLM feedback."""

    def __init__(self, *, z_table: AtomicNumberTable, atomic_energies_1d: Any, cfg: ModelConfig):
        if cfg.enable_film and not cfg.e3mu_use_parity:
            raise ValueError("FiLM mixed-granularity mode requires the parity-aware backbone")
        if cfg.enable_spin and cfg.enable_dmi and not cfg.e3mu_use_parity:
            raise ValueError("DMI spin mode requires the parity-aware backbone")
        super().__init__(z_table=z_table, atomic_energies_1d=atomic_energies_1d, cfg=cfg)
        self.qeq = DifferentiableQEq(cfg) if (cfg.enable_qeq or cfg.enable_pme) else None
        self.polarization_solver = SelfConsistentPolarization(cfg) if cfg.enable_deq else None
        self.d4 = D4DispersionLayer(cfg, z_table.zs) if cfg.enable_d4 else None
        self.spin_layer = (
            TimeReversalSpinHamiltonian(
                hidden=int(cfg.num_channels),
                rbf_dim=int(cfg.num_radial_basis),
                spin_cutoff=float(cfg.spin_cutoff),
                enable_dmi=bool(cfg.enable_dmi),
                smooth_pairs=cfg.physics_revision >= 2, exchange_odd=cfg.dmi_exchange_odd,
                cutoff_c2=cfg.cutoff_c2,
            )
            if cfg.enable_spin else None
        )
        if self.spin_layer is not None and cfg.enable_film:
            # Spin norm and pair correlation enter the PES even when all Hamiltonian readouts vanish.
            with torch.no_grad():
                for layer in self.ground.core.film_layers:
                    layer.weight[:, 2:].zero_()
        # One native backbone state feeds every socket, including the response
        # heads. The edge readout exposes last-layer bond features once.
        self.edge_readout = EquivariantEdgeReadout(
            int(cfg.num_channels), int(cfg.num_radial_basis), bool(cfg.enable_parity_split))
        # One optical module feeds static_em, RPA, BSE and SHG. It is
        # evaluated only when one of those sockets is active, so Base batches
        # never build its graph.
        self.optical = UniversalOpticalKernel(
            int(cfg.num_channels), count=int(getattr(cfg, "optics_poles", 16)),
            enable_drude=bool(cfg.optics_enable_drude),
            shg_energy_reference=getattr(cfg, "shg_energy_reference", "ipa"),
            independent_ipa=bool(getattr(cfg, "independent_ipa", None)),
            learn_ipa_response=bool(getattr(cfg, "learn_ipa_response", False)),
            shg_virtual_moments=bool(getattr(cfg,"shg_virtual_moments",False)),
            ipa_modal_screening=bool(getattr(cfg,"ipa_modal_screening",False)),
            linear_normalize_multipoles=bool(getattr(cfg,"linear_normalize_multipoles",False)),
            optical_sum_budget=bool(getattr(cfg,"optical_sum_budget",False)),
            shg_normalize_multipoles=bool(getattr(cfg,"shg_normalize_multipoles",False)),
            shg_bond_response=bool(getattr(cfg,"shg_bond_response",False)),
            optical_mixing_rule=_ipa_mixing_rule(cfg),
            optical_field_model=_ipa_field_model(cfg),
            orbital_basis=getattr(cfg,"orbital_basis_spec",None) or getattr(cfg,"orbital_basis",None),
            optical_band_inline=bool(getattr(cfg,"optical_band_inline",False)),
            enable_band_optical_baseline=bool(getattr(cfg, "enable_band_optical_baseline", False)))
        if cfg.ionic_closure == "exact_delta":
            self.optical.ionic_delta_gate = torch.nn.Parameter(torch.zeros(()))
        if cfg.static_em_closure_mode == "coupled_delta":
            self.optical.static_delta_gate = torch.nn.Parameter(torch.zeros(()))
        registry = build_default_socket_registry(self)
        # Only parameter-owning sockets are registered as submodules; wrappers
        # around ground/qeq/d4/spin must not duplicate those modules.
        self.socket_modules = torch.nn.ModuleDict({
            "elastic_mechanics": registry.get("elastic_mechanics"),
            "static_em": registry.get("static_em"),
            "band_hamiltonian": registry.get("band_hamiltonian"),
            "epc_socket": registry.get("epc_socket"),
        })
        self.sockets = registry
        # Register static_em with the other response modules. The active
        # set expands when the requested observables require these modules.
        enabled = {"pes_core", "elastic_mechanics"}
        if self.qeq is not None:
            enabled.add("electrostatics_qeq")
        if self.d4 is not None:
            enabled.add("d4_dispersion")
        if self.spin_layer is not None:
            enabled.add("spin_hamiltonian")
        self.active_sockets = frozenset(enabled)
        # pes_core owns the bilayer binding readout: it is a ground-state
        # observable of the same backbone and needs no optional backend.
        # A forked generator keeps the initialization of every other module.
        with torch.random.fork_rng(devices=[]):
            self.binding_head = SheetBindingHead(int(cfg.num_channels))
        registry.get("pes_core").attach_binding_head(self.binding_head)

    def set_active_sockets(self, socket_ids: Iterable[str]) -> None:
        """Select the sockets that may build a graph on the next forward."""
        known = set(self.sockets.ids())
        socket_ids = set(socket_ids)
        implicit = bool(self.cfg.optical_band_inline and socket_ids.intersection(self._OPTICAL_SOCKETS)
                        and socket_ids.isdisjoint(("epc_socket","band_hamiltonian")))
        if ((_ipa_status(self) != "off" and not self.cfg.optical_frozen_frame or _requires_band_features(self.cfg))
                and socket_ids.intersection(self._OPTICAL_SOCKETS)):
            socket_ids.add("band_hamiltonian")
        if "epc_socket" in socket_ids:
            socket_ids.update(("band_hamiltonian", "static_em"))
        if "band_hamiltonian" in socket_ids:
            self.edge_readout.enable_split()
            self.cfg.enable_parity_split = True
        unknown = set(socket_ids) - known
        if unknown:
            raise ValueError(f"unknown sockets {sorted(unknown)}")
        self._implicit_inline_band = implicit
        self.active_sockets = frozenset(socket_ids)

    def socket_states(self, manifest: Any = None) -> List[SocketState]:
        return self.sockets.resolve_states(manifest, self.active_sockets)

    @staticmethod
    def socket_stage_sets() -> Dict[str, frozenset]:
        """Socket ids owned by each training stage.

        Base keeps the conservative L1 potential and its geometric
        derivatives. Response adds the static and optical L2 sockets, and
        Joint exposes everything. The sets are declarative: a socket that
        is absent from the registry is skipped by ``set_training_stage``.
        """
        base = frozenset({"pes_core", "electrostatics_qeq", "d4_dispersion",
                          "elastic_mechanics", "spin_hamiltonian"})
        response = frozenset({"static_em", "linear_optics_rpa",
                              "exciton_bse", "nonlinear_shg", "band_hamiltonian", "epc_socket"})
        return {"base": base, "response": base | response, "joint": frozenset()}

    def set_training_stage(self, stage: str) -> None:
        """Select the socket set for Base, Response or Joint training."""
        stage = str(stage).lower()
        # Accept the design-document stage letters alongside the routing names.
        stage = {"a": "base", "b": "response", "c": "joint"}.get(stage, stage)
        if stage not in ("base", "response", "joint"):
            raise ValueError(f"unknown training stage {stage!r}")
        if stage == "joint":
            self.set_active_sockets(self.sockets.ids())
            return
        wanted = self.socket_stage_sets()[stage]
        self.set_active_sockets([name for name in self.sockets.ids() if name in wanted])

    def ground_auxiliary_outputs(self):
        """Sheet readouts enabled on the local energy surface of this checkpoint."""
        if not getattr(self, "_ground_auxiliary_heads", False):
            return frozenset()
        enabled = getattr(self, "_ground_auxiliary_outputs", _SHEET_AUX_SOCKETS)
        return frozenset(name for name, socket in _SHEET_AUX_SOCKETS.items()
                         if name in enabled and socket in self.active_sockets)

    def ground_auxiliary(self, batch: Any) -> Dict[str, torch.Tensor]:
        """Sheet stiffness and bilayer binding from one ground backbone pass.

        Base-mode batches take the L1-only early return, which carries no
        ``BackboneState``. When a positive ``w_stiffness_sheet`` or
        ``w_binding_energy_areal`` asks for these two heads in Base mode, this
        pass evaluates only them: no QEq, Ewald, D4, spin or optical energy term
        is built, and the early-return branch stays unchanged. A head whose
        socket is inactive returns zeros.
        """
        active = set(getattr(self, "active_sockets", ()))
        num_graphs = _batch_num_graphs(batch)
        dtype, device = batch.positions.dtype, batch.positions.device
        state = self.ground.core.forward_state(batch, self.edge_readout)
        if "elastic_mechanics" in active:
            elastic = self.socket_modules["elastic_mechanics"].kernel(state)
            stiffness = elastic["stiffness_sheet"]
            tensor = elastic["elastic_tensor"]
        else:
            stiffness = torch.zeros((num_graphs, 3, 3), dtype=dtype, device=device)
            tensor = torch.zeros((num_graphs, 3, 3, 3, 3), dtype=dtype, device=device)
        if "pes_core" in active:
            binding = self.binding_head(state)
        else:
            binding = torch.zeros((num_graphs,), dtype=dtype, device=device)
        return {"stiffness_sheet": stiffness, "binding_energy_areal": binding, "elastic_tensor": tensor}

    _OPTICAL_SOCKETS = ("static_em", "linear_optics_rpa", "exciton_bse",
                        "nonlinear_shg")

    def _optical_terms(self, state: Optional[BackboneState], batch: Any,
                       grids: Optional[Dict[str, torch.Tensor]], *, electronic=None, capture_sum=False) -> Dict[str, torch.Tensor]:
        """Evaluate the optical sockets, or return their zero schema.

        A base-only batch reaches the early return without a response state;
        the zeros keep the output schema identical while no optical graph is
        built. Each spectrum is computed only when its own socket is active
        and a grid was supplied.
        """
        num_graphs = _batch_num_graphs(batch)
        dtype = batch.positions.dtype
        device = batch.positions.device
        grids = grids or {}
        lengths = {name: (int(grids[name].reshape(-1).numel()) if name in grids else 0)
                   for name in ("rpa", "bse", "shg")}

        def graph_zeros():
            return torch.zeros((num_graphs,), dtype=dtype, device=device)

        zero_schema = {
            "alpha_static": torch.zeros((num_graphs, 3, 3), dtype=dtype, device=device),
            "static_polarizability_reduced": torch.zeros(
                (num_graphs, 3, 3), dtype=dtype, device=device),
            "ionic_polarizability_reduced": torch.zeros(
                (num_graphs, 3, 3), dtype=dtype, device=device),
            "relaxed_polarizability_reduced": torch.zeros(
                (num_graphs, 3, 3), dtype=dtype, device=device),
            **{key: graph_zeros() for key in _GAP_OUTPUT_FIELDS},
            "optical_prior_egap": graph_zeros(),
            "optical_prior_metal": graph_zeros(),
            "optical_prior_exciton": graph_zeros(),
            "optical_binding": graph_zeros(),
            "rpa_spectrum": torch.zeros(
                (num_graphs, lengths["rpa"], 3, 3, 2), dtype=dtype, device=device),
            "bse_spectrum": torch.zeros(
                (num_graphs, lengths["bse"], 3, 3, 2), dtype=dtype, device=device),
            "shg_spectrum": torch.zeros(
                (num_graphs, lengths["shg"], 3, 3, 3, 2), dtype=dtype, device=device),
        }
        zero_schema["rpa_interband_spectrum"] = zero_schema["rpa_spectrum"]
        if "ipa" in grids:
            zero_schema["ipa_spectrum"] = torch.zeros(
                (num_graphs, grids["ipa"].numel(), 3, 3, 2), dtype=dtype, device=device)
        active = set(getattr(self, "active_sockets", ()))
        optical = getattr(self, "optical", None)
        if state is None or not (active & set(self._OPTICAL_SOCKETS)):
            return zero_schema
        if optical is None:
            if "static_em" in active:
                zero_schema["alpha_static"] = self.socket_modules["static_em"].standalone_alpha(state)
            return zero_schema
        requested=grids
        if self.cfg.optical_frozen_frame and _epc_guard_digits(batch.positions,torch):
            grids={k:w.to(batch.positions) for k,w in grids.items()}
        anchors = electronic[2].get("energy_axes") if electronic is not None else None
        chart = electronic[2].get("packets") if electronic is not None else None
        rank3 = "nonlinear_shg" in active and "shg" in grids and not _complete_multiplet(chart)
        optical_state = state
        if electronic is not None and self.cfg.cutoff_c2 and state.edge_r.dtype == torch.float32:
            optical_state = replace(state, cutoff=_optical_quintic(state.edge_r, self.cfg.r_max, torch))
        components = optical.components(optical_state, grids.get("rpa"), anchors=anchors, include_shg=rank3)
        if chart is not None:
            pack = _packet_linear(chart,components["rank2"],torch)
            if pack is not None:
                alpha_pack = _ipa_screen_alpha(pack["alpha"], components.get("reaction"), torch)
                components["alpha_static"] = _packet_select(pack,alpha_pack,components["alpha_static"],torch)
                components["packets"] = pack
        prior = components["prior"]
        static_reduced = optical.project(components["alpha_static"], state.geometry)
        ionic_reduced = optical.project_increment(optical.ionic_alpha(state), state.geometry)
        zero_schema.update({
            "alpha_static": components["alpha_static"],
            "static_polarizability_reduced": static_reduced,
            # relaxed = electronic + ionic in the same reduced measure
            # (eps_0 = eps_inf + d_eps_ionic in 3D).
            "ionic_polarizability_reduced": ionic_reduced,
            "relaxed_polarizability_reduced": static_reduced + ionic_reduced,
            **{key: prior[key] for key in _GAP_OUTPUT_FIELDS},
            "optical_prior_egap": prior["egap"],
            "optical_prior_metal": prior["p_metal"],
            "optical_prior_exciton": prior["e_exciton"],
            "optical_binding": prior["e_binding"],
        })
        if "linear_optics_rpa" in active:
            zero_schema.update(optical.linear_spectra(state, grids, components))
        if "linear_optics_rpa" in active or "static_em" in active:
            zero_schema.update(optical.linear_observations(state,grids if "linear_optics_rpa" in active else {},
                              components,zero_schema,batch,explicit=electronic is not None))
        if "exciton_bse" in active and "bse" in grids:
            eta = _bse_observation_width(batch)
            prediction = optical.spectrum(state, grids["bse"], "bse", components,
                bse_native_axis=getattr(batch, "bse_native_axis", None), bse_observation=eta,
                bse_frames=_bse_frames(batch))
            if eta is None:
                zero_schema["bse_spectrum"] = prediction
            else:
                zero_schema["bse_spectrum"], zero_schema["bse_observable_spectrum"] = prediction
        if "nonlinear_shg" in active and "shg" in grids:
            zero_schema.update(optical.shg_spectra(state,grids["shg"],batch,components,explicit=electronic is not None))
        if electronic is not None:
            band, plan, job, shells, soc = electronic
            job = dict(job, shifts=prior["_optical_shifts"], student=components.get("packets"))
            if requested is not grids:job["photon_axes"]=requested
            if optical.field_model=="transition":
                job["inline_context"]=state.band_inline
            geo = state.geometry
            pbc = geo.periodic_axes.detach().cpu().numpy().reshape(-1, 3)
            width = (.05+.25*torch.nn.functional.softplus(optical.drude_gamma(components["pooled"])[:, 0])
                     if optical.enable_drude and "rpa" in grids else None)
            return _ipa_fuse(zero_schema, band, plan, state.positions, geo.cell, pbc, geo.measure(),
                             geo.parallel, state.s, {k: getattr(optical, k) for k in _IPA_PARAMETERS},
                             grids, active, self.cfg, job, shells, soc, width, 0., torch,
                             components["pooled"], components["atom_count"], state.node_batch)
        if capture_sum and components["oscillator_capacity"] is not None:
            zero_schema["_closure_capacity"] = components["oscillator_capacity"]
            inter = _electronic_moment(components["centers"], components["widths"], components["pole_dc"],
                                       prior["egap"], prior.get("ipa_zero_gap_prob", prior["p_metal"]),
                                       components["rank2"], torch)
            strength = components["effective_drude"]
            zero_schema["_closure_interband"] = inter
            zero_schema["_closure_carrier"] = (torch.zeros_like(inter) if strength is None else
                                               strength[:, None, None]*state.geometry.parallel)
        return zero_schema

    def _ground_modules(self):
        elastic = self.socket_modules["elastic_mechanics"] if "elastic_mechanics" in self.socket_modules else None
        readout = self.edge_readout
        fixed = (readout.scalar, readout.gates) if readout.enable_parity_split else (readout,)
        return super()._ground_modules() + tuple(module for module in
            (*fixed, getattr(self, "binding_head", None), elastic) if module is not None)

    def freeze_ground(self) -> None:
        super().freeze_ground()
        for module in self._ground_modules()[1:]:
            module.eval().requires_grad_(False)
            module.zero_grad(set_to_none=True)

    def unfreeze_ground(self) -> None:
        _clear_phonon_cache(self)
        super().unfreeze_ground()
        for module in self._ground_modules()[1:]:
            module.train().requires_grad_(True)

    def _response_modules(self):
        ground = set(self._ground_modules())
        edge = self.edge_readout
        parity = (edge.anti_ctx, edge.anti_proj, edge.sym_gates) if edge.enable_parity_split else ()
        modules = (*super()._response_modules(), self.optical, self.spin_layer, *parity, *self.socket_modules.values())
        return tuple(dict.fromkeys(module for module in modules if module is not None and module not in ground))

    def bind_optical_position(self,operator):
        """Attach an independent TRAIN-only signed electric operator.

        The caller certifies the same AO gauge, including signs and radial
        copies, as the trained H blocks. An eigenvalue-only fit cannot
        establish this. Passing None explicitly restores the centre model.
        The checkpoint contains numbers, never a link to a local file.
        """
        if operator is None:
            self._position_fit=self._position_bytes=None
            return
        if isinstance(operator,(ProjectedBandOperator,MultipoleBandOperator)):
            stream=io.BytesIO()
            operator.save(stream)
            data=stream.getvalue()
        elif torch.is_tensor(operator):
            if operator.dtype!=torch.uint8 or operator.ndim!=1 or operator.numel()>1<<29:
                raise ValueError("Malformed electric operator payload")
            data=operator.detach().cpu().contiguous().numpy().tobytes()
        else:
            path=Path(operator).expanduser()
            if not path.is_file() or path.stat().st_size>1<<29:
                raise ValueError("Expected a local signed operator fit")
            data=path.read_bytes()
        fit=_read_position_fit(data)
        _position_fit_compatible(self,fit)
        self._position_fit,self._position_bytes=fit,data

    @property
    def optical_position_sha256(self):
        fit=getattr(self,"_position_fit",None)
        return None if fit is None else fit.fingerprint()

    def _save_to_state_dict(self,destination,prefix,keep_vars):
        super()._save_to_state_dict(destination,prefix,keep_vars)
        data=getattr(self,"_position_bytes",None)
        if data is not None:
            destination[prefix+_POSITION_FIT_KEY]=torch.from_numpy(np.frombuffer(data,np.uint8).copy())
            if hasattr(destination,"_metadata"):
                destination._metadata[prefix[:-1]]["electric_position"]=self.optical_position_sha256

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,*args):
        packed=state_dict.pop(prefix+_POSITION_FIT_KEY,None)
        expected=local_metadata.get("electric_position")
        if packed is None and (expected or getattr(self,"_position_fit",None) is not None):
            raise ValueError("Missing bound electric operator. Unbind explicitly to load a centre-only state.")
        if packed is not None:
            self.bind_optical_position(packed)
            if expected and expected!=self.optical_position_sha256:
                raise ValueError("Electric operator fingerprint mismatch")
        super()._load_from_state_dict(state_dict,prefix,local_metadata,*args)

    def save(self, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
        extra = self._saved_inference_mode(extra)
        checkpoint: Dict[str, Any] = {
            "format": "e3mu_mixed_granularity_v1",
            "schema_version": 1,
            "metadata": {
                "gap_calibration": _model_gap_calibration(self),
                "active_sockets": sorted(self.active_sockets),
                "ground_auxiliary_outputs": sorted(self.ground_auxiliary_outputs()),
                **({"electric_position":self.optical_position_sha256} if getattr(self,"_position_fit",None) is not None else {}),
            },
            "model_config": asdict(self.cfg),
            "z_table_zs": list(self.z_table_zs),
            "atomic_energies": self.ground.atomic_energies.detach().cpu(),
            "state_dict": self.state_dict(),
            # Kept so the existing ground-only TorchScript exporter remains usable.
            "ground_state_dict": self.ground.state_dict(),
            "response_state_dict": self.response.state_dict(),
        }
        if extra:
            checkpoint["extra"] = _checkpoint_safe(extra)
        torch.save(checkpoint, path)

    @classmethod
    def load(
        cls,
        path: str,
        map_location: str = "cpu",
        *,
        allow_unsafe_legacy: bool = False,
    ) -> "MixedGranularityE3GNN":
        model = DualLayerFieldModel.load(
            path,
            map_location=map_location,
            allow_unsafe_legacy=allow_unsafe_legacy,
        )
        if not isinstance(model, cls):
            raise ValueError("Checkpoint is a legacy dual-layer model, not a mixed-granularity model")
        return model

    @staticmethod
    def _neutralize(raw_q: torch.Tensor, batch: Any, total_charge: torch.Tensor) -> torch.Tensor:
        n_graphs = _batch_num_graphs(batch)
        count = scatter_sum(torch.ones_like(raw_q), batch.batch, dim_size=n_graphs)
        current = scatter_sum(raw_q, batch.batch, dim_size=n_graphs)
        return raw_q - ((current - total_charge) / count.clamp(min=1.0))[batch.batch]

    def _spin_pair_scalar(self, state: BackboneState) -> torch.Tensor:
        """Symmetric bond scalar used by the spin exchange head."""
        rbf = (state.edge_rbf if state.edge_rbf is not None and state.edge_rbf.shape[-1]
               else state.edge_s.new_zeros((state.edge_s.shape[0], 0)))
        return torch.cat((state.edge_s,
                          _spin_edge_norm(state.edge_v, torch), rbf), dim=-1)

    def _spin_condition(self, batch: Any, spins: torch.Tensor) -> torch.Tensor:
        src, dst = batch.edge_index[0], batch.edge_index[1]
        pair_dot = torch.sum(spins[src] * spins[dst], dim=-1)
        count = int(spins.shape[0])
        if not getattr(self.ground.core, "smooth_neighbors", False):
            return scatter_mean(pair_dot, src, dim_size=count)
        vector = batch.positions[dst] + batch.shifts - batch.positions[src]
        cutoff = self.ground.core.cutoff(_torch_bond_norm(vector))
        mass = scatter_sum(cutoff, src, dim_size=count)
        return scatter_sum(pair_dot * cutoff, src, dim_size=count) / torch.sqrt(1. + mass.square())

    def _domain_and_spin(
        self,
        *,
        batch: Any,
        components: Dict[str, torch.Tensor],
        field: torch.Tensor,
        total_charge: torch.Tensor,
        spins: torch.Tensor,
        use_domain: bool,
        use_spin: bool,
        domain_activity: Optional[torch.Tensor] = None,
        spin_activity: Optional[torch.Tensor] = None,
        state: Optional[BackboneState] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        n_graphs = _batch_num_graphs(batch)
        zero_graph = torch.zeros((n_graphs,), dtype=batch.positions.dtype, device=batch.positions.device)
        def solve_domain():
            if use_domain and self.qeq is not None:
                domain = self.qeq(
                    chi=components["chi"],
                    hardness=components["hardness"],
                    batch=batch,
                    total_charge=total_charge,
                    field=field,
                )
            else:
                q = self._neutralize(components["raw_charges"], batch, total_charge)
                domain = {
                    "charges": q,
                    "potential": torch.zeros_like(q),
                    "energy_local": zero_graph,
                    "energy_coulomb": zero_graph,
                    "residual": torch.abs(
                        scatter_sum(q, batch.batch, dim_size=n_graphs) - total_charge
                    ),
                    "stability_shift": zero_graph,
                }
            return domain

        def solve_spin():
            if use_spin and self.spin_layer is not None:
                spin_kwargs = {}
                if state is not None:
                    spin_kwargs = dict(
                        edge_pair_scalar=self._spin_pair_scalar(state),
                        edge_r=state.edge_r, edge_vec=state.edge_vec,
                    )
                spin = self.spin_layer(
                    batch=batch,
                    scalar_features=components["scalar_features"],
                    polar_features=components["polar_features"],
                    axial_features=components["axial_features"],
                    tensor_features=components["tensor_features"],
                    spins=spins,
                    **spin_kwargs,
                )
            else:
                spin = {
                    "energy": zero_graph,
                    "pair_index": torch.zeros((2, 0), dtype=torch.long, device=batch.positions.device),
                    "Jij": torch.zeros((0,), dtype=batch.positions.dtype, device=batch.positions.device),
                    "Di": torch.zeros((batch.positions.shape[0], 3, 3), dtype=batch.positions.dtype, device=batch.positions.device),
                    "DMIij": torch.zeros((0, 3), dtype=batch.positions.dtype, device=batch.positions.device),
                    "magnetic_moments": torch.zeros_like(spins),
                }
            return spin

        domain, spin = self.sockets.plan().energy_feedback(solve_domain, solve_spin)
        domain_graph = (
            torch.ones_like(zero_graph)
            if domain_activity is None
            else domain_activity.to(dtype=zero_graph.dtype, device=zero_graph.device)
        )
        spin_graph = (
            torch.ones_like(zero_graph)
            if spin_activity is None
            else spin_activity.to(dtype=zero_graph.dtype, device=zero_graph.device)
        )
        domain_atom = domain_graph[batch.batch]
        spin_atom = spin_graph[batch.batch]
        domain["charges"] = domain["charges"] * domain_atom
        domain["potential"] = domain["potential"] * domain_atom
        for name in ("energy_local", "energy_coulomb", "residual", "stability_shift"):
            domain[name] = domain[name] * domain_graph
        spin["energy"] = spin["energy"] * spin_graph
        spin["Di"] = spin["Di"] * spin_atom.view(-1, 1, 1)
        spin["magnetic_moments"] = spin["magnetic_moments"] * spin_atom.view(-1, 1)
        if spin["pair_index"].shape[1] > 0:
            pair_activity = spin_graph[batch.batch[spin["pair_index"][0]]]
            spin["Jij"] = spin["Jij"] * pair_activity
            spin["DMIij"] = spin["DMIij"] * pair_activity.view(-1, 1)
        return domain, spin

    def forward(
        self,
        batch: Any,
        *,
        training: Optional[bool] = None,
        compute_forces: bool = True,
        compute_stress: bool = False,
        compute_bec: bool = False,
        compute_piezoelectric: bool = False,
        compute_stress_components: bool = False,
        compute_magnetoelastic: bool = False,
        use_response_terms: bool = True,
        retain_graph: bool = False,
        use_response: Optional[bool] = None,
        use_domain_terms: Optional[bool] = None,
        use_polarization_terms: Optional[bool] = None,
        use_dispersion_terms: Optional[bool] = None,
        use_spin_terms: Optional[bool] = None,
        label_aware_coupling: bool = False,
        compute_dipole: bool = True,
        compute_polarizability: bool = True,
        compute_effective_field: bool = True,
        optics_grids: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        # Legacy configs may still pass label_aware_coupling. Targets and
        # supervision weights have no role in the physical forward pass.
        # ``optics_grids`` requests RPA/BSE/SHG spectra at the supplied photon
        # energies; omitting it leaves the optical sockets graph-free.
        # A loaded model may have a trained observation convention. Never
        # persist a model-specific default on a caller's reusable batch.
        if optics_grids:
            optics_grids=_request_photon_grids(optics_grids,batch.positions,self.cfg.optical_frozen_frame)
        if (optics_grids is not None and "bse" in optics_grids
                and getattr(batch, "_bse_train_eta", None) is None):
            meta = getattr(self, "checkpoint_metadata", None) or {}
            trained_width = _bse_eta(meta.get("bse_resonant_eta_ev", 0.))
            if trained_width > 0.:
                batch = copy.copy(batch)
                batch._bse_train_eta = trained_width
        if ("epc_socket" in self.active_sockets and _quantum_requested(batch, "epc_socket")
                and (use_response_terms if use_response is None else use_response)):
            # The training scheduler may omit the Jacobian for short-range
            # records or external Born tensors. A general prediction always
            # computes the missing electric derivative for polar rows.
            skip = bool(getattr(batch, "_epc_no_born", False))
            if skip and not getattr(batch, "_quantum_label_filter", False):
                flags = _mlx_numpy_of(batch.pbc).reshape(-1, 3)
                skip = all(not axes.any() or _epc_arrays(batch, "epc_born_input", i, 3) is not None
                           for i, axes in enumerate(flags))
            compute_bec = bool(compute_bec or not skip)
        selected = getattr(batch, "_ionic_anchor_rows", None)
        if ((use_response_terms if use_response is None else use_response)
                and (self.cfg.ionic_closure=="exact_delta" or
                     (self.cfg.ionic_closure=="distill" and selected is not None))
                and not getattr(batch,"_skip_material_readouts",False)
                and self.optical is not None and self.active_sockets.intersection(self._OPTICAL_SOCKETS)):
            batch = copy.copy(batch)
            batch._ionic_layout = _ionic_layout(self,batch,selected if self.cfg.ionic_closure=="distill" else None)
            compute_bec = True
        if ((use_response_terms if use_response is None else use_response)
                and self.cfg.static_em_closure_mode != "legacy" and self.optical is not None
                and self.active_sockets.intersection(self._OPTICAL_SOCKETS)):
            compute_polarizability = True
        options = dict(
            training=training,
            compute_forces=compute_forces,
            compute_stress=compute_stress,
            compute_bec=compute_bec,
            compute_piezoelectric=compute_piezoelectric,
            compute_stress_components=compute_stress_components,
            compute_magnetoelastic=compute_magnetoelastic,
            use_response_terms=use_response_terms,
            retain_graph=retain_graph,
            use_response=use_response,
            use_domain_terms=use_domain_terms,
            use_polarization_terms=use_polarization_terms,
            use_dispersion_terms=use_dispersion_terms,
            use_spin_terms=use_spin_terms,
            compute_dipole=compute_dipole,
            compute_polarizability=compute_polarizability,
            compute_effective_field=compute_effective_field,
            optics_grids=optics_grids,
        )
        if self.cfg.phonon_eval_mode=="coupled_exact" and "epc_socket" in self.active_sockets:
            batch = copy.copy(batch)
            batch._coupled_terms = {k:options[k] for k in ("use_domain_terms","use_polarization_terms",
                                      "use_spin_terms","use_dispersion_terms") if options[k] is not None}
        _engine_out = _mlx_forward(self, batch, options)
        if _engine_out is not None:
            return _exact_elastic_output(self,batch,_engine_out,options)
        if torch.is_grad_enabled():
            # Backpropagating a field Hessian through field-dependent FiLM
            # differentiates normalization statistics a third time.
            field_feedback = (self.cfg.enable_film and not self.cfg.film_zero_field
                              and self.qeq is not None)
            high_order = ((self.training if training is None else training)
                          and (getattr(batch, "_ionic_layout", None)
                               or compute_magnetoelastic
                               or (field_feedback and (compute_bec or compute_piezoelectric
                                                       or compute_polarizability))
                               or (self.cfg.static_em_closure_mode != "legacy" and compute_polarizability)))
            view = _exact_norm_view(self) if high_order else self
            return _exact_elastic_output(self,batch,view._forward_coupled_torch(batch, **options),options)
        with torch.enable_grad():
            result = _exact_elastic_output(self,batch,self._forward_coupled_torch(batch, **options),options)
            # band_teacher is a nested mapping whose tensors are detached at construction.
            return {k: v.detach() if torch.is_tensor(v) else v for k, v in result.items()}

    def _forward_coupled_torch(
        self, batch, *, training, compute_forces, compute_stress, compute_bec,
        compute_piezoelectric, compute_stress_components, compute_magnetoelastic,
        use_response_terms, retain_graph, use_response, use_domain_terms,
        use_polarization_terms, use_dispersion_terms, use_spin_terms,
        compute_dipole, compute_polarizability, compute_effective_field,
        optics_grids=None,
    ):
        if training is None:
            training = bool(self.training)
        if use_response is not None:
            use_response_terms = bool(use_response)
        if not use_response_terms:
            # L1-only foundation batches should not execute the response core
            # or attach gradients to sparse L2/L3 branches. The complete output
            # schema is retained so callers do not need mode-specific handling.
            result = super().forward(
                batch,
                training=bool(training),
                compute_forces=bool(compute_forces),
                compute_stress=bool(compute_stress),
                compute_bec=False,
                compute_piezoelectric=False,
                compute_stress_components=bool(compute_stress_components),
                compute_magnetoelastic=False,
                use_response_terms=False,
                retain_graph=bool(retain_graph),
            )
            graph_count = _batch_num_graphs(batch)
            atom_count = int(batch.positions.shape[0])
            dtype = batch.positions.dtype
            device = batch.positions.device
            zero_graph = torch.zeros((graph_count,), dtype=dtype, device=device)
            zero_atom = torch.zeros((atom_count,), dtype=dtype, device=device)
            zero_atom_vector = torch.zeros((atom_count, 3), dtype=dtype, device=device)
            zero_atom_tensor = torch.zeros(
                (atom_count, 3, 3), dtype=dtype, device=device
            )
            result.update({
                "energy_short": result["energy"],
                "energy_qeq": zero_graph,
                "energy_pme": zero_graph,
                "energy_d4": zero_graph,
                "energy_spin": zero_graph,
                "energy_response": zero_graph,
                "induced_dipoles": zero_atom_vector,
                "atomic_polarizability": zero_atom_tensor,
                "c6": zero_atom,
                "Jij": torch.zeros((0,), dtype=dtype, device=device),
                "Di": zero_atom_tensor,
                "DMIij": torch.zeros((0, 3), dtype=dtype, device=device),
                "spin_pair_index": torch.zeros(
                    (2, 0), dtype=torch.long, device=device
                ),
                "J_effective": zero_graph,
                "Di_effective": torch.zeros(
                    (graph_count, 3, 3), dtype=dtype, device=device
                ),
                "DMI_effective": torch.zeros(
                    (graph_count, 3), dtype=dtype, device=device
                ),
                "magnetic_moments": zero_atom_vector,
                "effective_field": zero_atom_vector,
                "qeq_residual": zero_graph,
                "qeq_stability_shift": zero_graph,
                "deq_residual": zero_graph,
                "deq_iterations": zero_graph,
                "deq_stability_shift": zero_graph,
                "coupling_residual": zero_graph,
                "coupling_residual_electric": zero_graph,
                "coupling_residual_spin": zero_graph,
                "domain_activity": zero_graph,
                "polarization_activity": zero_graph,
                "dispersion_activity": zero_graph,
                "spin_activity": zero_graph,
                "elastic_tensor": torch.zeros(
                    (graph_count, 3, 3, 3, 3), dtype=dtype, device=device),
                "elastic_voigt": torch.zeros(
                    (graph_count, 6, 6), dtype=dtype, device=device),
                "stiffness_sheet": torch.zeros(
                    (graph_count, 3, 3), dtype=dtype, device=device),
                "binding_energy_areal": zero_graph,
            })
            if getattr(self, "_ground_auxiliary_heads", False) or getattr(batch, "_elastic_probe", False):
                result.update(self.ground_auxiliary(batch))
                result["_ground_auxiliary_native"] = torch.tensor(True, device=device)
            result.update(self._optical_terms(None, batch, optics_grids))
            return result
        use_domain = bool(use_response_terms and (self.cfg.enable_qeq or self.cfg.enable_pme))
        use_polarization = bool(use_response_terms and self.cfg.enable_deq)
        use_dispersion = bool(use_response_terms and self.cfg.enable_d4)
        use_spin = bool(use_response_terms and self.cfg.enable_spin)
        if use_domain_terms is not None:
            use_domain = bool(use_domain and use_domain_terms)
        if use_polarization_terms is not None:
            use_polarization = bool(use_polarization and use_polarization_terms)
        if use_dispersion_terms is not None:
            use_dispersion = bool(use_dispersion and use_dispersion_terms)
        if use_spin_terms is not None:
            use_spin = bool(use_spin and use_spin_terms)
        # Lazy routing: a socket that is not active must not build a graph.
        active = getattr(self, "active_sockets", None)
        if active is not None:
            use_domain = bool(use_domain and "electrostatics_qeq" in active)
            use_dispersion = bool(use_dispersion and "d4_dispersion" in active)
            use_spin = bool(use_spin and "spin_hamiltonian" in active)

        geometry = _prepare_differentiable_geometry(
            batch,
            compute_forces=bool(compute_forces),
            compute_bec=bool(compute_bec or (training and getattr(batch, "epc_anchor", False))),
            compute_stress=bool(compute_stress),
            compute_piezoelectric=bool(compute_piezoelectric),
            compute_stress_components=bool(
                compute_stress_components or compute_magnetoelastic
            ),
            include_sheet=bool(compute_stress or compute_piezoelectric
                               or compute_stress_components or compute_magnetoelastic),
        )
        batch = geometry.batch

        n_graphs = _batch_num_graphs(batch)
        one_graph = torch.ones(
            (n_graphs,), dtype=batch.positions.dtype, device=batch.positions.device
        )
        domain_activity = one_graph
        polarization_activity = one_graph
        if not use_dispersion or self.d4 is None:
            dispersion_activity = torch.zeros_like(one_graph)
        elif self.d4.periodic:
            dispersion_activity = one_graph
        else:
            dispersion_activity = (~_batch_cell_pbc(batch, n_graphs)[1].any(dim=1)).to(one_graph)
        spin_activity = one_graph if use_spin else torch.zeros_like(one_graph)
        need_dipole = bool(compute_dipole or compute_polarizability or compute_bec or compute_piezoelectric)
        external_field = _batch_field(batch, n_graphs)
        if need_dipole and not external_field.requires_grad:
            external_field = external_field.detach().clone().requires_grad_(True)
        field = external_field * float(self.cfg.field_scale)
        field_static = bool(self.cfg.film_zero_field and use_domain and self.qeq is not None)
        reference_field = torch.zeros_like(field) if field_static else field
        total_charge = _batch_total_charge(batch, n_graphs, batch.positions.dtype)
        spin_value = getattr(batch, "spins", None)
        if spin_value is None:
            spins = torch.zeros_like(batch.positions, requires_grad=use_spin)
        else:
            spins = torch.as_tensor(spin_value, dtype=batch.positions.dtype, device=batch.positions.device)
            if use_spin and not spins.requires_grad:
                spins = spins.clone().requires_grad_(True)

        if self.cfg.enable_film:
            batch.film_condition = torch.zeros(
                (batch.positions.shape[0], 4), dtype=batch.positions.dtype, device=batch.positions.device
            )
            graph_activity = torch.maximum(domain_activity, spin_activity)
            batch.film_activity = graph_activity[batch.batch]
        precise = (_epc_guard_digits(batch.positions, torch) and "epc_socket" in self.active_sockets
                   and _quantum_requested(batch, "epc_socket")
                   and _epc_requested_outputs(batch) != ("phonon_freq_mev",))
        # Signed operator fits can resolve small splittings by cancellation
        # of large on-site matrix elements. Keep one backbone evaluation.
        # The energy-only Bloch solver remains available for band labels.
        electric_guard=(getattr(self,"_position_fit",None) is not None and _epc_guard_digits(batch.positions,torch)
                and bool(self.active_sockets.intersection(self._OPTICAL_SOCKETS))
                and (self.cfg.optical_band_inline or _ipa_status(self)!="off")
                and _ipa_band_needed("residual",batch) and use_response_terms)
        def shared_state():
            if precise or electric_guard:
                return build_backbone_state(self.ground.core, batch, self.edge_readout, epc_precision=True)
            return self.ground.core.forward_state(batch, self.edge_readout)
        context = SocketContext(self.cfg,field,total_charge,self.active_sockets)
        def read_local_energy(current):
            return self.sockets.execute_stage(1,current,batch,context,operations={
                "pes_core":lambda:self.ground(batch,state=current)["energy"]})["pes_core"]
        state = shared_state()
        e_pes = read_local_energy(state)
        components = self.response.forward_components(batch, state)
        domain, spin = self._domain_and_spin(
            batch=batch,
            components=components,
            field=reference_field,
            total_charge=total_charge,
            spins=spins,
            use_domain=use_domain,
            use_spin=use_spin,
            domain_activity=domain_activity,
            spin_activity=spin_activity,
            state=state,
        )

        coupling_residual = torch.zeros((n_graphs,), dtype=field.dtype, device=field.device)
        electric_coupling_residual = torch.zeros_like(coupling_residual)
        spin_coupling_residual = torch.zeros_like(coupling_residual)
        if self.cfg.enable_film and use_response_terms and (use_domain or use_spin):
            previous_q = domain["charges"]
            previous_potential = domain["potential"]
            previous_moments = spin["magnetic_moments"]
            # A spin-only iteration must not turn on charge feedback from the fallback charge head.
            domain_atom_activity = domain_activity[batch.batch] * float(use_domain)
            spin_atom_activity = spin_activity[batch.batch]
            n_steps = max(1, int(self.cfg.coupling_iterations))
            # A direct-head fit may truncate the parameter gradient. For
            # physical derivatives, preserve the entire field/geometry tape.
            derivative = bool(need_dipole or compute_forces or compute_stress
                              or compute_stress_components or compute_magnetoelastic
                              or compute_effective_field or getattr(batch, "_curvature_probe", False)
                              or getattr(batch, "epc_anchor", False)
                              or batch.positions.requires_grad or getattr(batch.cell, "requires_grad", False)
                              or external_field.requires_grad)
            phantom = bool(training and getattr(self, "_response_phantom_active", False)
                           and n_steps > 1 and not derivative)
            for _ in range(n_steps):
                if phantom:
                    previous_q = previous_q.detach()
                    previous_potential = previous_potential.detach()
                    previous_moments = previous_moments.detach()
                q_cond = torch.tanh(previous_q) * domain_atom_activity
                potential_cond = (
                    torch.tanh(previous_potential / 10.0) * domain_atom_activity
                )
                spin_norm2 = _smooth_scalar_bound(
                    torch.sum(spins * spins, dim=-1), max_abs=4.0
                ) * spin_atom_activity
                spin_pair = _smooth_scalar_bound(
                    self._spin_condition(batch, spins), max_abs=4.0
                ) * spin_atom_activity
                batch.film_condition = torch.stack(
                    [q_cond, potential_cond, spin_norm2, spin_pair], dim=-1
                )
                state = shared_state()
                e_pes = read_local_energy(state)
                components = self.response.forward_components(batch, state)
                domain, spin = self._domain_and_spin(
                    batch=batch,
                    components=components,
                    field=reference_field,
                    total_charge=total_charge,
                    spins=spins,
                    use_domain=use_domain,
                    use_spin=use_spin,
                    domain_activity=domain_activity,
                    spin_activity=spin_activity,
                    state=state,
                )
                q_delta = (
                    torch.abs(domain["charges"] - previous_q)
                    * domain_atom_activity
                )
                moment_delta = torch.linalg.vector_norm(
                    spin["magnetic_moments"] - previous_moments, dim=-1
                ) * spin_atom_activity
                electric_coupling_residual = scatter_mean(
                    q_delta, batch.batch, dim_size=n_graphs
                )
                spin_coupling_residual = scatter_mean(
                    moment_delta, batch.batch, dim_size=n_graphs
                )
                coupling_residual = torch.maximum(
                    electric_coupling_residual, spin_coupling_residual
                )
                # Only the inputs of the next feedback step are mixed.
                # The energy uses the response of the final pass.
                previous_q = 0.5 * previous_q + 0.5 * domain["charges"]
                potential = domain["potential"]
                previous_potential = .5 * (previous_potential + potential) if self.cfg.periodic_charge_flow else potential
                previous_moments = (
                    0.5 * previous_moments + 0.5 * spin["magnetic_moments"]
                )

        baseline_charges = domain["charges"]
        if field_static:
            domain, _ = self._domain_and_spin(
                batch=batch, components=components, field=field, total_charge=total_charge,
                spins=spins, use_domain=use_domain, use_spin=False,
                domain_activity=domain_activity, state=state,
            )

        # The mixed-granularity model uses the same auxiliary electronic head as
        # DualLayerFieldModel.  It remains separate from `spin`, whose Jij/Di/DMI
        # terms contribute to e_spin and have a different physical/data contract.
        if self.wavefunction_head is not None and use_response_terms:
            orbital_hamiltonian = self.wavefunction_head(
                components["scalar_features"], batch.batch, n_graphs
            )
        else:
            orbital_hamiltonian = torch.zeros(
                (
                    n_graphs,
                    int(getattr(self.cfg, "waloss_dim", 0)),
                    int(getattr(self.cfg, "waloss_dim", 0)),
                ),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
        charges = domain["charges"]
        atomic_dipoles = components["atomic_dipoles"]
        atomic_alpha = components["atomic_polarizability"]
        alpha = components["polarizability"]
        zero_graph = torch.zeros((n_graphs,), dtype=field.dtype, device=field.device)

        alpha_factor = (
            ALPHA_VOLUME_TO_EV_PER_FIELD2
            if str(getattr(self.cfg, "polarizability_unit", "angstrom3")).lower()
            == "angstrom3"
            else 1.0
        )
        polarization_atom_activity = polarization_activity[batch.batch]
        def solve_polarization():
            if use_polarization and self.polarization_solver is not None:
                polarization = self.polarization_solver(
                    atomic_alpha=atomic_alpha,
                    charges=baseline_charges,
                    permanent_dipoles=atomic_dipoles,
                    batch=batch,
                    field=field,
                )
                polarization["induced_dipoles"] = (
                    polarization["induced_dipoles"]
                    * polarization_atom_activity.view(-1, 1)
                )
                for name in ("energy", "residual", "iterations", "stability_shift"):
                    polarization[name] = polarization[name] * polarization_activity
            else:
                polarization = _induced_energy(atomic_alpha,alpha,field,batch.batch,polarization_activity,alpha_factor,torch)
            return polarization

        def solve_d4():
            if use_dispersion and self.d4 is not None:
                d4 = self.d4(
                    batch=batch,
                    charges=baseline_charges,
                    c6_scale=components.get("c6_scale"),
                )
                d4["energy"] = d4["energy"] * dispersion_activity
                dispersion_atom_activity = dispersion_activity[batch.batch]
                d4["atomic_c6"] = d4["atomic_c6"] * dispersion_atom_activity
                d4["atomic_polarizability"] = (
                    d4["atomic_polarizability"] * dispersion_atom_activity
                )
            else:
                d4 = {
                    "energy": zero_graph,
                    "atomic_c6": torch.zeros_like(charges),
                    "atomic_polarizability": torch.zeros_like(charges),
                }
            return d4

        polarization, d4 = self.sockets.plan().response_energy(solve_polarization, solve_d4)
        induced = polarization["induced_dipoles"]

        mu_permanent = scatter_sum(atomic_dipoles, batch.batch, dim_size=n_graphs)
        mu_charge = None
        if use_response_terms and (self.qeq is None or not use_domain):
            rel = _electric_charge_coordinates(batch, n_graphs, self.cfg.periodic_charge_displacement)
            mu_charge = scatter_sum(rel * charges.unsqueeze(-1), batch.batch, dim_size=n_graphs)
        e_response = zero_graph
        if use_response_terms:
            electric_activity = torch.maximum(
                domain_activity, polarization_activity
            )
            e_response = _permanent_field_energy(mu_permanent,field,electric_activity,polarization["energy"],torch,
                                                  mu_charge)

        e_qeq = domain["energy_local"] if use_domain else zero_graph
        e_pme = domain["energy_coulomb"] if use_domain else zero_graph
        e_spin = spin["energy"] if use_spin else zero_graph
        e_total = _hamiltonian_energy(e_pes,e_qeq,e_pme,d4["energy"],e_spin,e_response)
        mu = torch.zeros_like(external_field)
        total_alpha = torch.zeros_like(alpha)
        if need_dipole:
            field_gradient, = _l1_energy_gradients(
                e_total, (external_field,),
                create_graph=bool(training or compute_polarizability or compute_bec or compute_piezoelectric),
                retain_graph=True,
            )
            mu = -field_gradient
        if compute_polarizability and mu.requires_grad:
            rows = [
                _l1_energy_gradients(mu[:, component], (external_field,),
                                     create_graph=bool(training), retain_graph=True)[0]
                for component in range(3)
            ]
            tensor = torch.stack(rows, dim=1)
            total_alpha = (tensor + tensor.transpose(-1, -2)) * (.5 / alpha_factor)

        bec = torch.zeros(
            (batch.positions.shape[0], 3, 3),
            dtype=batch.positions.dtype,
            device=batch.positions.device,
        )
        if compute_bec and use_response_terms and mu.requires_grad:
            bec_rows: List[torch.Tensor] = []
            for component in range(3):
                derivative = torch.autograd.grad(
                    mu[:, component].sum(),
                    geometry.base_positions,
                    create_graph=bool(training),
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                bec_rows.append(
                    derivative
                    if derivative is not None
                    else torch.zeros_like(geometry.base_positions)
                )
            bec = torch.stack(bec_rows, dim=1)
        piezoelectric = (
            _piezoelectric_from_dipole(
                mu, geometry, training=bool(training)
            )
            if compute_piezoelectric and use_response_terms
            else torch.zeros(
                (n_graphs, 3, 3, 3),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
        )

        magnetoelastic_energy = zero_graph
        if compute_magnetoelastic and use_spin and self.spin_layer is not None:
            reference_value = getattr(batch, "reference_spins", None)
            if reference_value is None:
                raise ValueError(
                    "Magnetoelastic response requires same-geometry reference_spins"
                )
            reference_spins = torch.as_tensor(
                reference_value,
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            ).reshape_as(spins)
            magnetoelastic_activity = one_graph
            # Re-evaluate the complete coupled Hamiltonian at the reference
            # spin state. This retains spin-induced FiLM, charge,
            # polarization, and dispersion relaxation instead of attributing
            # the DFT stress difference to an isolated spin head.
            reference_batch = copy.copy(batch)
            reference_batch.spins = reference_spins
            reference_batch._curvature_probe = True
            reference_output = self.forward(
                reference_batch,
                training=bool(training),
                compute_forces=False,
                compute_stress=False,
                compute_bec=False,
                compute_piezoelectric=False,
                compute_stress_components=False,
                compute_magnetoelastic=False,
                use_response_terms=True,
                retain_graph=True,
                use_domain_terms=use_domain,
                use_polarization_terms=use_polarization,
                use_dispersion_terms=use_dispersion,
                use_spin_terms=True,
                compute_dipole=False,
                compute_polarizability=False,
                compute_effective_field=False,
            )
            reference_energy = reference_output["energy"] * magnetoelastic_activity
            magnetoelastic_energy = (
                e_total * magnetoelastic_activity - reference_energy
            )

        pair_index = spin["pair_index"]
        if pair_index.shape[1] > 0:
            pair_graph = batch.batch[pair_index[0]]
            j_effective = scatter_mean(spin["Jij"], pair_graph, dim_size=n_graphs)
            dmi_effective = scatter_mean(spin["DMIij"], pair_graph, dim_size=n_graphs)
        else:
            j_effective = zero_graph
            dmi_effective = torch.zeros((n_graphs, 3), dtype=field.dtype, device=field.device)
        di_effective = scatter_mean(spin["Di"], batch.batch, dim_size=n_graphs)

        if use_spin and compute_effective_field:
            spin_grad = torch.autograd.grad(
                e_total.sum(),
                spins,
                create_graph=bool(training),
                retain_graph=True,
                allow_unused=True,
            )[0]
            effective_field = -spin_grad if spin_grad is not None else torch.zeros_like(spins)
        else:
            effective_field = torch.zeros_like(spins)

        layout = getattr(batch, "_ionic_layout", None)
        if layout:
            ion_blocks = _gamma_blocks_torch(e_total,geometry.base_positions,layout,
                bool(training and self.cfg.ionic_closure=="exact_delta"))
        forces, stress, stress_sheet, stress_wire = _conservative_geometry_derivatives(
            e_total,
            geometry,
            training=bool(training),
            compute_forces=bool(compute_forces),
            compute_stress=bool(compute_stress),
            retain_graph=bool(
                retain_graph or compute_stress_components or compute_magnetoelastic
            ),
        )

        zero_stress = torch.zeros_like(stress)
        if compute_stress_components:
            stress_l1 = _stress_from_energy_component(
                e_pes, geometry, training=bool(training)
            )
            stress_l2 = _stress_from_energy_component(
                e_qeq + e_pme + e_response,
                geometry,
                training=bool(training),
            )
            stress_l3 = _stress_from_energy_component(
                e_spin, geometry, training=bool(training)
            )
            stress_dispersion = _stress_from_energy_component(
                d4["energy"], geometry, training=bool(training)
            )
        else:
            stress_l1 = zero_stress
            stress_l2 = zero_stress
            stress_l3 = zero_stress
            stress_dispersion = zero_stress
        magnetoelastic_stress = (
            _stress_from_energy_component(
                magnetoelastic_energy,
                geometry,
                training=bool(training),
            )
            if compute_magnetoelastic
            else zero_stress
        )

        def mechanics():
            if "elastic_mechanics" in getattr(self, "active_sockets", ()):
                elastic_out = self.socket_modules["elastic_mechanics"].kernel(state)
            else:
                elastic_out = {
                    "elastic_tensor": torch.zeros((n_graphs, 3, 3, 3, 3),
                                                  dtype=field.dtype, device=field.device),
                    "elastic_voigt": torch.zeros((n_graphs, 6, 6),
                                                 dtype=field.dtype, device=field.device),
                    "stiffness_sheet": torch.zeros((n_graphs, 3, 3),
                                                   dtype=field.dtype, device=field.device),
                }
            return elastic_out

        band, electronic = {}, None
        ipa_mode = _ipa_status(self)
        ipa = (_ipa_band_needed(ipa_mode, batch) and bool(self.active_sockets.intersection(self._OPTICAL_SOCKETS)))
        if ipa and self.cfg.optical_frozen_frame:
            job = _ipa_cached_job(batch, ipa_mode, training, self.cfg)
            electronic = None, None, job, (), self.cfg.enable_soc
            ipa = False
        source = _live_population_source(self,batch,self.cfg,ipa_mode)
        inline=(self.cfg.optical_band_inline and bool(self.active_sockets.intersection(self._OPTICAL_SOCKETS))
                and _ipa_band_needed("residual",batch))
        mesh = (source=="mesh" and bool(self.active_sockets.intersection(self._OPTICAL_SOCKETS))
                and _ipa_band_needed("residual",batch))
        if source=="none":
            state.band_edge_projection = None
        graph = blocks = plan = None
        route=getattr(batch,"_inline_route",None) if training and (ipa or inline) else None
        shield=route is not None and route.isolate
        def solve_bands():
            nonlocal band,graph,blocks,plan,electronic
            socket = self.socket_modules["band_hamiltonian"]
            precise_blocks = precise or electric_guard or (ipa and _epc_guard_digits(batch.positions, torch))
            graph = _build_band_graph(state, batch, self.ground.core, self.edge_readout, socket.radius,
                                      epc_precision=precise_blocks, multipole=hasattr(socket, "multicentre"))
            plan = _band_plan(batch, graph.edge_index, graph.edge_cell_offsets, socket.shells, socket.soc,
                              socket.k_path, orthogonal=socket.orthogonal)
            moments = spin["magnetic_moments"] if use_spin else None
            if plan and plan[0].snapshot is not None and plan[0].snapshot.get("capture_readout"):
                plan[0].snapshot["coefficients"] = (vars(graph), vars(graph), socket.basis.to(graph.s),
                                                    socket.basis3.to(graph.s), moments)
            paired = None
            if (socket.orthogonal and not socket.soc and "epc_socket" in self.active_sockets
                    and _quantum_requested(batch, "epc_socket")
                    and _epc_requested_outputs(batch) != ("phonon_freq_mev",)):
                epc = self.socket_modules["epc_socket"]
                paired = {n: getattr(epc, n) for n in _EPC_PAIR_PARAMETERS}
            blocks = socket.realspace(graph, moments, epc_precision=precise_blocks, paired=paired)
            spectral = _band_supervision_only(batch)
            with torch.no_grad() if spectral and not training else nullcontext():
                levels = (spectral and not training and _score_band_levels(
                    batch, source, self.active_sockets.intersection(self._OPTICAL_SOCKETS)))
                band = _band_observables(blocks[:4], plan, torch, epc_precision=precise,
                                         spectral=spectral, levels_only=levels)
            if source=="path" and not levels:
                # Legacy path prior has no BZ weights. Only the mesh uses the inline adjoint.
                state.band_edge_projection = _band_path_population(band, torch, detach=True)
            if mesh:
                state.band_edge_projection,probes = _optical_population_probes(
                    band,plan,_mlx_numpy_of(batch.pbc).reshape(-1,3),
                    not (self.cfg.enable_soc and moments is not None),torch,{})
            band["band_teacher"] = _band_teacher(band)
            band["band_block_index"] = _band_block_index(plan, state.s.device)
            view=_inline_torch_band(band,plan,route,socket,graph,moments,precise_blocks)
            if ipa or inline:
                view=_position_vertices(view,_position_layout(self,batch,plan),state.positions,state.geometry.cell,torch)
            active=route is not None and route.active and torch.is_grad_enabled()
            panels=[] if mesh and active else None
            if inline or panels is not None:
                state.band_inline=_inline_from_band(view,plan,state.positions,state.geometry.cell,
                    _mlx_numpy_of(state.geometry.periodic_axes).reshape(-1,3),
                    state.s.detach() if shield else state.s,socket.shells,socket.soc,
                    self.optical.ipa_local if self.cfg.optical_local_dipoles and ipa else None,
                    not (socket.soc and moments is not None),torch,adjoint=active,panels=panels,trace_only=not inline)
                if panels is not None:
                    state.band_edge_projection=_inline_population_tangent(state.band_edge_projection,panels,torch)
            if ipa:
                job = _ipa_job(batch, ipa_mode, training, self.optical.shg_energy_reference, len(plan))
                job["magnetic"] = moments is not None
                if mesh:
                    job["extrema"] = probes
                if route is not None:
                    job["route"]=route
                electronic = view, plan, job, socket.shells, socket.soc
            return band

        def solve_optics():
            # One fused evaluation of all requested spectral channels.
            readout=(replace(state.detach(),band_inline=state.band_inline,band_edge_projection=state.band_edge_projection)
                     if shield and state is not None else state)
            optical = self._optical_terms(readout, batch, optics_grids, electronic=electronic,
                capture_sum=compute_polarizability and self.cfg.static_em_closure_mode != "legacy")
            if "shg" in (optics_grids or {}) and "nonlinear_shg" in self.active_sockets:
                _equilibrium_shg(optical,_equilibrium_shg_space(batch),torch)
            if (compute_polarizability and self.cfg.static_em_closure_mode != "legacy" and self.optical is not None
                    and self.active_sockets.intersection(self._OPTICAL_SOCKETS)):
                grid = (optics_grids or {}).get("rpa") if "linear_optics_rpa" in self.active_sockets else None
                optical = _close_static(optical, total_alpha.detach() if shield else total_alpha,
                    alpha_factor, float(self.cfg.field_scale),
                    state.geometry.measure(), state.geometry.dimension, grid, torch,
                    getattr(self.optical, "static_delta_gate", None),
                    linear_eta=_linear_retarded_width(batch) if "linear_observable_dc" in optical else None)
            if layout:
                fixed={g:block.detach() for g,block in ion_blocks.items()} if shield else ion_blocks
                optical = _ionic_close(optical,bec.detach() if shield else bec,layout,fixed,self.cfg.ionic_soft_thz2,
                    float(self.cfg.field_scale),state.geometry.measure(),state.geometry.dimension,torch,
                    getattr(self.optical,"ionic_delta_gate",None),distill=self.cfg.ionic_closure=="distill")
            return optical

        jobs = {"elastic_mechanics":mechanics,"static_em":solve_optics}
        if "band_hamiltonian" in self.active_sockets and (ipa or mesh or inline or _quantum_requested(batch, "band_hamiltonian")):
            jobs["band_hamiltonian"] = solve_bands
        material = self.sockets.execute_stage(2,state,batch,context,operations=jobs,ready=("pes_core",))
        optical,elastic_out = material["static_em"],material["elastic_mechanics"]
        if band and "epc_socket" in self.active_sockets and _quantum_requested(batch,"epc_socket"):
            def solve_epc():
                rows = _epc_plan(self,batch,graph.geometry,plan,graph.edge_rev_index,training,"torch")
                if not compute_bec and any(row.dimension and not row.short_only and row.born_input is None
                                           for row in rows):
                    raise RuntimeError("Polar EPC needs a dipole-position Jacobian or explicit Born tensors")
                return self.socket_modules["epc_socket"](graph,batch,rows,{**band,**optical,"bec":bec},
                                                           paired=blocks[4:] or None)
            perturbation = self.sockets.execute_stage(3,state,batch,context,operations={"epc_socket":solve_epc},
                                                       ready=tuple(material))
            band.update(perturbation["epc_socket"])
        return {
            **band,
            "energy": e_total,
            "forces": forces,
            "stress": stress,
            "stress_sheet": stress_sheet,
            "stress_wire": stress_wire,
            "stress_l1": stress_l1,
            "stress_l2": stress_l2,
            "stress_l3": stress_l3,
            "stress_dispersion": stress_dispersion,
            "magnetoelastic_stress": magnetoelastic_stress,
            "energy_short": e_pes,
            "energy_qeq": e_qeq,
            "energy_pme": e_pme,
            "energy_d4": d4["energy"],
            "energy_spin": e_spin,
            "energy_response": e_response,
            "charges": charges,
            "dipole": mu if compute_dipole else torch.zeros_like(mu),
            "polarizability": total_alpha,
            "atomic_dipoles": atomic_dipoles,
            "induced_dipoles": induced,
            "atomic_polarizability": atomic_alpha,
            "c6": d4["atomic_c6"],
            "bec": bec,
            "piezoelectric": piezoelectric,
            "orbital_hamiltonian": orbital_hamiltonian,
            "Jij": spin["Jij"],
            "Di": spin["Di"],
            "DMIij": spin["DMIij"],
            "spin_pair_index": spin["pair_index"],
            "J_effective": j_effective,
            "Di_effective": di_effective,
            "DMI_effective": dmi_effective,
            "magnetic_moments": spin["magnetic_moments"],
            "effective_field": effective_field,
            "qeq_residual": domain["residual"],
            "qeq_stability_shift": domain["stability_shift"],
            "deq_residual": polarization["residual"],
            "deq_iterations": polarization["iterations"],
            "deq_stability_shift": polarization["stability_shift"],
            "coupling_residual": coupling_residual,
            "coupling_residual_electric": electric_coupling_residual,
            "coupling_residual_spin": spin_coupling_residual,
            "domain_activity": domain_activity,
            "polarization_activity": polarization_activity,
            "dispersion_activity": dispersion_activity,
            "spin_activity": spin_activity,
            "elastic_tensor": elastic_out["elastic_tensor"],
            "elastic_voigt": elastic_out["elastic_voigt"],
            "stiffness_sheet": elastic_out["stiffness_sheet"],
            "binding_energy_areal": (
                self.binding_head(state)
                if "pes_core" in getattr(self, "active_sockets", ())
                else torch.zeros((n_graphs,), dtype=field.dtype, device=field.device)
            ),
            # Optical sockets share one kernel call; an inactive set returns
            # the zero schema without building a graph.
            **optical,
        }
