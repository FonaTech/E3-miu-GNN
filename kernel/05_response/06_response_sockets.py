

class LinearOpticsRPASocket(PhysicsSocket):
    """RPA linear spectrum and the shared static electronic tensor."""

    socket_id = "linear_optics_rpa"

    def __init__(self, optical: UniversalOpticalKernel):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Linear optics (IPA / RPA)",
            summary="Shared optical settings for IPA, RPA, BSE and SHG. Choose a section below to edit the electronic frame, loss and gradients.",
            group="optics", targets=("ipa_spectrum", "optical_spectrum", "band_gap", *_TRANSITION_LABELS), domains=(0, 1, 2, 3),
            controls=(ControlSpec("optics_poles", "Pole-bank oscillators", "int", 16, minimum=2, maximum=64),
                      ControlSpec("enable_band_optical_baseline", "Kubo–Greenwood / Aversa–Sipe", "bool", False),
                      ControlSpec("independent_ipa", "Single-particle reference", "choice", "auto",
                                  choices=("auto","separate","shared"),
                                  help="Auto respects independent IPA labels and inherited reference heads. Shared requires the same electronic reference."),
                      ControlSpec("learn_ipa_response", "Paired bare-IPA to Dyson RPA", "bool", False,
                                  help="Enable paired bare independent-particle response and Dyson local-field screening."),
                      ControlSpec("linear_normalize_multipoles", "Normalize local linear multipoles", "bool", False),
                      ControlSpec("optical_sum_budget", "Bound the learned pole strengths", "bool", False),
                      ControlSpec("ipa_modal_screening", "Transition-dependent screening", "bool", False),
                      ControlSpec("optical_band_inline", "Live electronic features", "bool", False),
                      ControlSpec("validation_task_scope", "Validation tasks", "choice", "observed",
                                  choices=("observed","supervised")),
                      ControlSpec("optical_delta_mode", "Optical training mode", "choice", "residual", choices=_IPA_MODES),
                      ControlSpec("optical_position_fit", "Signed position fit (.npz)", "text", ""),
                      ControlSpec("optical_k_grid", "Optical k grid per axis", "int", 6, minimum=1, maximum=64),
                      ControlSpec("optical_band_window_ev", "Optical window (eV)", "float", 8., minimum=1.e-5),
                      ControlSpec("optical_eta_ipa_ev", "IPA damping (eV)", "float", .08, minimum=1.e-5),
                      ControlSpec("optical_ipa_grad", "Feedback into supervised bands", "bool", False),
                      ControlSpec("optical_local_fields", "Dipole local fields", "bool", False),
                      _closure_control("optical_pair_model"),
                      _closure_control("optical_pair_span_ev"),
                      _closure_control("optical_axis_policy"),
                      _closure_control("optical_mesh_policy"),
                      _closure_control("ipa_pretrain_rpa_ev"),
                      _closure_control("ipa_pretrain_shg_ev"),
                      _closure_control("optical_shg_quadrature"),
                      _closure_control("optical_mixing_rule"),
                      _closure_control("optical_pole_model"),
                      _closure_control("optical_population"),
                      _closure_control("optical_field_model"),
                      *(_closure_control(key) for key in _OPTICAL_TUNING),
                      ControlSpec("optical_microscopic_fields", "Microscopic local fields", "bool", False),
                      ControlSpec("optical_frozen_frame", "Frozen transition archive", "bool", False),
                      ControlSpec("optical_local_dipoles", "Atomic dipole matrix elements", "bool", False),
                      ControlSpec("w_optical_ipa_pretrain", "IPA pretraining weight", "float", 0., minimum=0.)),
            requires=("pes_core", "static_em"),
            loss_fields=(("optical_spectrum", "w_rpa"), ("ipa_spectrum", "w_ipa"),
                         *((name, "w_gap_pos") for name in ("band_gap", *_TRANSITION_LABELS)),
                         *((name, weight) for name in ("band_gap", "ipa_band_gap")
                           for weight in ("w_zero_gap", "w_optical_onset_consistency")))))
        object.__setattr__(self, "_optical_ref", optical)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        optical = self._optical_ref
        grid = context.cache.get("optics_grids", {}).get("rpa")
        components = optical.components(state, grid, include_shg=False)
        output = {"alpha_static": components["alpha_static"],
                  **{key: components["prior"][key] for key in _GAP_OUTPUT_FIELDS},
                  "optical_prior_egap": components["prior"]["egap"],
                  "optical_prior_metal": components["prior"]["p_metal"],
                  "optical_prior_exciton": components["prior"]["e_exciton"],
                  "optical_binding": components["prior"]["e_binding"]}
        output.update(optical.linear_spectra(state, context.cache.get("optics_grids", {}), components))
        if _linear_retarded_width(batch) is not None:
            view=dict(output,static_polarizability_reduced=optical.project(components["alpha_static"],state.geometry))
            output.update(optical.linear_observations(state,context.cache.get("optics_grids",{}),components,view,batch))
        return output


class ExcitonBSESocket(PhysicsSocket):
    """BSE spectrum anchored on the prior's exciton edge."""

    socket_id = "exciton_bse"

    def __init__(self, optical: UniversalOpticalKernel):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Exciton optics (BSE)",
            summary="Exciton binding relative to the direct quasiparticle transition.",
            group="optics", targets=("bse_spectrum", "exciton_binding"), domains=(0, 1, 2, 3),
            requires=("linear_optics_rpa",),
            loss_fields=(("bse_spectrum", "w_bse"), ("exciton_binding", "w_exciton_binding"))))
        object.__setattr__(self, "_optical_ref", optical)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        # E_b = E_QP,direct - E_exc before the numerical edge floor. It supervises the
        # archive's exciton binding energy with or without a photon grid.
        pooled = self._optical_ref.pool(state)
        output = {"optical_binding": self._optical_ref.prior(pooled)["e_binding"]}
        grid = context.cache.get("optics_grids", {}).get("bse")
        if grid is not None:
            eta = _bse_observation_width(batch)
            prediction = self._optical_ref.spectrum(state, grid, "bse",
                bse_native_axis=getattr(batch, "bse_native_axis", None), bse_observation=eta,
                bse_frames=_bse_frames(batch))
            if eta is None:
                output["bse_spectrum"] = prediction
            else:
                output["bse_spectrum"], output["bse_observable_spectrum"] = prediction
        return output


class NonlinearSHGSocket(PhysicsSocket):
    """Rank-three odd SHG with an exact static Kleinman limit."""

    socket_id = "nonlinear_shg"

    def __init__(self, optical: UniversalOpticalKernel):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Nonlinear optics (SHG)",
            summary="Two-channel odd rank-three residues above Eopt.",
            group="optics", targets=("shg",), domains=(0, 1, 2, 3),
            controls=(ControlSpec("shg_energy_reference", "SHG energy reference", "choice", "ipa", choices=("ipa", "bse")),
                      ControlSpec("shg_virtual_moments", "Resolve virtual transition energies", "bool", False),
                      ControlSpec("shg_normalize_multipoles", "Normalize local SHG multipoles", "bool", False),
                      ControlSpec("shg_bond_response", "Resolve SHG bond environments", "bool", False),
                      ControlSpec("shg_resolution", "Weak SHG normalization", "float", 0., minimum=0., maximum=1.)),
            requires=("linear_optics_rpa",),
            loss_fields=(("shg", "w_shg"),)))
        object.__setattr__(self, "_optical_ref", optical)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        grid = context.cache.get("optics_grids", {}).get("shg")
        if grid is None:
            return {"shg_spectrum": state.s.new_zeros(
                (state.num_graphs, 0, 3, 3, 3, 2))}
        return _equilibrium_shg(self._optical_ref.shg_spectra(state,grid,batch),_equilibrium_shg_space(batch),torch)


class SpinHamiltonianSocket(PhysicsSocket):
    """Heisenberg J, single-ion anisotropy Di, and DMI from shared features."""

    socket_id = "spin_hamiltonian"

    def __init__(self, layer: Optional[torch.nn.Module]):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Spin Hamiltonian",
            summary="Time-reversal-even J/Di/DMI evaluated on the shared bond state.",
            group="spin",
            targets=("magnetic_moment", "magnetic_forces", "J_effective", "Di_effective",
                     "DMI_effective", "magnetoelastic_stress"),
            controls=(ControlSpec("spin_cutoff", "Spin cutoff (A)", "float", 5.0,
                                  minimum=2.0, maximum=10.0),
                      ControlSpec("enable_dmi", "Dzyaloshinskii-Moriya term", "bool", False)),
            requires=("pes_core",),
            loss_fields=(("magnetic_moment", "w_magnetic_moments"),
                         ("magnetic_forces", "w_effective_field"),
                         ("J_effective", "w_j"), ("Di_effective", "w_di"),
                         ("DMI_effective", "w_dmi"),
                         ("magnetoelastic_stress", "w_magnetoelastic"))))
        self.layer = layer

    def available(self) -> bool:
        return self.layer is not None

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        spins = getattr(batch, "spins", None)
        if spins is None:
            spins = torch.zeros((state.num_nodes, 3), dtype=state.s.dtype,
                                device=state.s.device)
        pair_scalar = torch.cat(
            (state.edge_s,
             _spin_edge_norm(state.edge_v, torch),
             state.edge_rbf.to(state.edge_s) if state.edge_rbf is not None
             else state.edge_s.new_zeros((state.edge_s.shape[0], 0))), dim=-1)
        output = self.layer(
            batch=batch, scalar_features=state.s, polar_features=state.v,
            axial_features=state.a, tensor_features=state.t2,
            spins=spins.to(state.s), edge_pair_scalar=pair_scalar,
            edge_r=state.edge_r, edge_vec=state.edge_vec)
        return {"energy": output["energy"], "Jij": output["Jij"],
                "Di": output["Di"], "DMIij": output["DMIij"]}


_EPC_PAIR_PARAMETERS = ("onsite", "hopping", "bond_response", "bond_turn", "bond_contrast")


class ElectronPhononSocket(PhysicsSocket):
    """Short-range three-center response plus a screened dipole field."""

    socket_id = "epc_socket"
    reserved = False

    def __init__(self, hidden: int, cfg=None):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Electron-phonon coupling",
            summary="Image-resolved perturbations, screened polar modes and linewidths.",
            group="coupling", stages=("response", "joint"), requires=("band_hamiltonian", "static_em"),
            targets=("deformation_potential", "linewidth", *_EPC_TARGETS.values()),
            controls=(_closure_control("phonon_eval_mode"),
                      ControlSpec("q_grid", "q points per periodic axis", "int", 1, minimum=1, maximum=64),
                      ControlSpec("epc_ad_mode", "EPC derivatives", "choice", "head",
                                  choices=("head", "hybrid", "exact"), help="Exact is inference only. Hybrid trains the head."),
                      ControlSpec("epc_lab_frame", "Fixed electronic coordinates", "bool", False,
                                  help="Include the translational connection for laboratory-frame vertices. "
                                       "The epc_lab_frame value for each sample takes priority."),
                      ControlSpec("epc_sheet_dipoles", "Normal dipoles in a sheet", "bool", True,
                                  help="Include the leading open-circuit normal field in two dimensions."),
                      ControlSpec("frohlich_metal_gate", "Carrier screening", "bool", True),
                      ControlSpec("epc_ewald", "Ewald parameter (1/Å²)", "float", .12, minimum=1.e-5),
                      ControlSpec("epc_wire_radius", "Wire radius (Å)", "float", 1., minimum=1.e-5),
                      ControlSpec("epc_warmup_epochs", "Band warmup epochs", "int", 1, minimum=0),
                      ControlSpec("epc_q_samples", "q points per step (0 = all)", "int", 4, minimum=0),
                      ControlSpec("phonon_cache_mib", "Frozen PES phonon cache (MiB)", "int",
                                  _PHONON_CACHE_MIB, minimum=0,
                                  help="Cache the short-range dynamical matrix D(q) only while the PES is frozen. Set to zero to disable."),
                      ControlSpec("epc_anchor_interval", "Γ anchor interval (0 = off)", "int", 16, minimum=0),
                      ControlSpec("phonon_force_penalty", "Relaxed-cell force penalty", "float", 0., minimum=0.,
                                  help="Joint training only. Apply to tagged equilibrium structures that lack measured forces."),
                      ControlSpec("phonon_virial_penalty", "Zero-load virial penalty", "float", 0., minimum=0.,
                                  help="Use only for relaxed cells at zero external stress. Disable for fixed cells or applied loads."),
                      ControlSpec("w_epc_gamma", "Γ anchor weight", "float", 1., minimum=0.)),
            loss_fields=tuple((label, "w_epc") for label in _EPC_TARGETS.values()),
            default_weight=0.0))
        self.shells = _orbital_shells(getattr(cfg, "orbital_basis_spec", None) or getattr(cfg, "orbital_basis", None))
        self.soc = bool(getattr(cfg, "enable_soc", False))
        self.orthogonal = bool(getattr(cfg, "orthogonal_wannier", False))
        width = sum(v[2] for v in _orbital_cg(self.shells)[0])
        self.onsite = torch.nn.Parameter(torch.zeros(2, width, hidden))
        self.hopping = torch.nn.Parameter(torch.zeros(2, width, hidden))
        self.environment = torch.nn.Parameter(torch.zeros(hidden))
        # log(q_TF,0 / 1 Å⁻¹). Zero exactly recovers the original screening.
        self.log_q_tf = torch.nn.Parameter(torch.zeros(1))
        self.radius = _band_cutoff(getattr(cfg, "band_cutoff", None))
        self.bond_response = torch.nn.Parameter(torch.zeros(24, 2*_two_centre_tables(self.shells)[3].size))
        # Redistribution of the angular response between the material frame
        # and each translated bond. Zero preserves the old rotation stencil.
        self.bond_turn = torch.nn.Parameter(torch.zeros(self.bond_response.shape[0]))
        self.bond_contrast = torch.nn.Parameter(torch.zeros(hidden, self.bond_response.numel()))
        # Signed Hessian of a displacement probe about a fixed reference.
        # It is distinct from both the PES Hessian and the polar field.
        self.internal_stiffness = torch.nn.Parameter(torch.zeros(hidden+1, 7))
        self.shell_stiffness = torch.nn.Parameter(torch.zeros(_ENVIRONMENT_WIDTH, 7))
        # Version 7 used Cartesian addition of site and common work. Preserve
        # that chart for any fitted v7 state, including metadata-free exports.
        self.register_buffer("linear_work", torch.tensor(False))
        self._linear_work = False
        # At zero the connection contributes exactly nothing. Its first
        # derivative is linear, so a legacy checkpoint can learn it.
        generators = len(_epc_translation_basis(self.shells, self.soc))+1
        self.translation = torch.nn.Parameter(torch.zeros(hidden+1, len(_EPC_FRAME_RADII)*generators))
        if self.soc:
            self.soc_atomic = torch.nn.Parameter(torch.zeros(hidden))
            self.soc_axis = torch.nn.Parameter(torch.zeros(hidden))
        self.register_buffer("basis", _build_st_basis(torch.float64), persistent=False)
        self.register_buffer("basis3", _build_st3_basis(torch.float64), persistent=False)

    _version = 8

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        had_work = prefix+"internal_stiffness" in state_dict
        # Establish absence of the *whole* extension before adding any defaults.
        if not local_metadata.get("version") and not any(k.startswith(prefix) for k in state_dict):
            for name, parameter in self.named_parameters():
                state_dict[prefix+name] = torch.zeros_like(parameter)
        if local_metadata.get("version", 1) < 8:
            state_dict.setdefault(prefix+"linear_work", self.linear_work.new_tensor(had_work))
        if local_metadata.get("version", 1) < 2:
            state_dict.setdefault(prefix+"log_q_tf", torch.zeros_like(self.log_q_tf))
        if local_metadata.get("version", 1) < 3:
            state_dict.setdefault(prefix+"bond_response", torch.zeros_like(self.bond_response))
        if local_metadata.get("version", 1) < 4:
            state_dict.setdefault(prefix+"bond_turn", torch.zeros_like(self.bond_turn))
        if local_metadata.get("version", 1) < 5:
            state_dict.setdefault(prefix+"translation", torch.zeros_like(self.translation))
        if local_metadata.get("version", 1) < 6:
            state_dict.setdefault(prefix+"bond_contrast", torch.zeros_like(self.bond_contrast))
        if local_metadata.get("version", 1) < 7:
            state_dict.setdefault(prefix+"internal_stiffness", torch.zeros_like(self.internal_stiffness))
            state_dict.setdefault(prefix+"shell_stiffness", torch.zeros_like(self.shell_stiffness))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self._linear_work = bool(self.linear_work.item())

    def forward(self, state, batch, rows, outputs, *, quadrupole=None, paired=None):
        if quadrupole is not None:
            q = _validate_epc_quadrupole(quadrupole, len(batch.positions))
            rows = [replace(row, quadrupole=q[row.band.nodes]) for row in rows]
        short = _epc_short_blocks(dict(self.named_parameters()), vars(state), vars(state),
                                  self.basis.to(state.s), self.basis3.to(state.s),
                                  self.shells, self.soc, self.orthogonal, rows, torch, orbital=outputs,
                                  radius=self.radius, paired=paired, linear_work=self._linear_work)
        if rows[0].band.snapshot is not None:
            return short
        target = None
        if any(row.probe is not None for row in rows):
            projection = _epc_gamma_probe(outputs["H_realspace"], outputs["S_realspace"], rows, torch)
            target, = torch.autograd.grad(projection + 0.*batch.positions.sum(), batch.positions,
                                          retain_graph=True, create_graph=False)
        result = _epc_observables({**outputs, **short}, outputs["bec"], batch.positions, rows, torch, target=target)
        _attach_internal_work(result, rows)
        if not rows[0].compact:
            result.update({k: short[k] for k in _EPC_SHORT})
            result["epc_triplet_index"] = _epc_triplet_index(rows, state.s.device)
        return result

    def energy(self, state, batch, context):
        # The registry caller supplies the already assembled orbital graph,
        # BEC, optical response and eigenpairs. Never re-run the PES here.
        results = self(context.cache["band_state"], batch, context.cache["epc_layout"], context.cache)
        return dict(results, energy=state.s.new_zeros(state.num_graphs))
