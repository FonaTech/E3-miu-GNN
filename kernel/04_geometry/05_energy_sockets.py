

class PESCoreSocket(PhysicsSocket):
    """Short-range potential energy from the single native backbone."""

    socket_id = "pes_core"

    def __init__(self, potential: torch.nn.Module):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Short-range PES",
            summary="Local bonding energy from the shared atomistic backbone.",
            group="ground",
            targets=("energy", "forces", "stress", "stress_sheet", "stress_wire",
                     "binding_energy_areal"),
            controls=(ControlSpec("fit_energy_reference_offsets", "Fit energy-reference offsets",
                                  "bool", _train_config_default("fit_energy_reference_offsets")),
                      ControlSpec("condition_charge", "Condition PES on net charge (Q/N)",
                                  "choice", "auto", choices=("auto", "on", "off"),
                                  help="Inject intensive Q/N into initial backbone scalars. "
                                  "Auto enables whenever training data contain non-zero net charges."),
                      ControlSpec("pes_moment_cutoff", "Radial and angular PES cutoff (Å)", "float",
                                  0., minimum=0., help="Optional radial and angular energy terms. "
                                  "Set to zero to disable. Use with strain, force or force constant labels."),
                      ControlSpec("force_loss", "Force loss", "choice", _train_config_default("force_loss"),
                                  choices=("mse", "huber")),
                      ControlSpec("force_huber_delta", "Force Huber delta (eV/A)", "float",
                                  _train_config_default("force_huber_delta"), minimum=1e-6, maximum=100.0),
                      ControlSpec("stress_loss", "Stress loss", "choice", _train_config_default("stress_loss"),
                                  choices=("mse", "huber")),
                      ControlSpec("stress_huber_delta", "3D stress Huber delta (eV/A^3)",
                                  "float", _train_config_default("stress_huber_delta"), minimum=1e-6, maximum=10.0),
                      ControlSpec("sheet_stress_huber_delta", "Sheet stress Huber delta (N/m)",
                                  "float", _train_config_default("sheet_stress_huber_delta"), minimum=1e-6, maximum=100.0),
                      ControlSpec("wire_stress_huber_delta", "Wire stress Huber delta (eV/A)",
                                  "float", _train_config_default("wire_stress_huber_delta"), minimum=1e-6, maximum=100.0),
                      ControlSpec("balance_force_stress_batches", "Balance force and stress labels",
                                  "bool", _train_config_default("balance_force_stress_batches")),
                      ControlSpec("stratify_force_weights", "Stratify force loss weights",
                                  "choice", "auto", choices=("auto", "on", "off"),
                                  help="Decouple per-sample force-strata reweighting from balanced force/stress batching.")),
            loss_fields=(("energy", "w_energy"), ("forces", "w_forces"),
                         ("stress", "w_stress"), ("stress_sheet", "w_stress_sheet"),
                         ("stress_wire", "w_stress_wire"),
                         ("binding_energy_areal", "w_binding_energy_areal"))))
        self.potential = potential
        self._last: Optional[Dict[str, torch.Tensor]] = None
        # The model owns the binding head under ``binding_head.*``; keep only
        # a reference so its parameters appear once in the state dictionary.
        object.__setattr__(self, "_binding_ref", None)

    def attach_binding_head(self, head: Optional[torch.nn.Module]) -> None:
        object.__setattr__(self, "_binding_ref", head)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        output = self.potential(batch, state=state)
        self._last = output
        result = {"energy": output["energy"]}
        if self._binding_ref is not None:
            result["binding_energy_areal"] = self._binding_ref(state)
        return result


class ElectrostaticsQEqSocket(PhysicsSocket):
    """Constrained charge equilibration with the 2D slab correction."""

    socket_id = "electrostatics_qeq"

    def __init__(self, qeq: torch.nn.Module, hidden: int, *, ew3dc: bool = True):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Charge equilibration",
            summary="Neutral-space QEq with optional 2D Yeh-Berkowitz correction.",
            group="electrostatics",
            targets=("charges", "dipole", "born_effective_charges", "atomic_dipoles",
                     "piezoelectric"),
            controls=(_closure_control("periodic_response"),
                      ControlSpec("qeq_smearing", "Coulomb smearing (A)", "float",
                                  0.35, minimum=0.05, maximum=4.0),
                      ControlSpec("enable_pme", "Periodic Ewald summation", "bool", False,
                                  help="The periodic Ewald sum for a slab requires a "
                                       "nonzero vacuum row (see the padding option)."),
                      ControlSpec("qeq_ew3dc", "2D slab correction (EW3DC)", "bool", True),
                      ControlSpec("qeq_pme_smearing", "Ewald smearing (A)", "float", 1.0,
                                  minimum=0.05, maximum=10.0),
                      ControlSpec("auto_pad_2d_vacuum", ZERO_VACUUM_PAD_LABEL, "bool", False,
                                  help="Opt-in preprocessing for sheets with |det(cell)| <= "
                                       "1e-10: the non-periodic row becomes the unit normal "
                                       "of a1 x a2 times (slab span + padding)."),
                      ControlSpec("vacuum_padding_angstrom", "Vacuum padding (A)", "float",
                                  20.0, minimum=1.0, maximum=200.0),
                      ControlSpec("enable_deq", "Self-consistent polarization (DEQ)",
                                  "bool", False)),
            requires=("pes_core",),
            loss_fields=(("charges", "w_charges"), ("dipole", "w_dipole"),
                         ("born_effective_charges", "w_bec"),
                         ("born_effective_charges", "w_bec_sum_rule"),
                         ("atomic_dipoles", "w_atomic_dipoles"),
                         ("piezoelectric", "w_piezoelectric"))))
        # Keep the solver outside the module tree: it is owned by the model
        # under ``qeq.*`` and must not appear twice in a state dictionary.
        self._qeq_holder = [qeq]
        self.ew3dc = bool(ew3dc)
        self._last: Optional[Dict[str, torch.Tensor]] = None

    @property
    def qeq(self) -> torch.nn.Module:
        return self._qeq_holder[0]

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        # chi and hardness come from the response heads, which already emit an
        # atomic value per node. Reusing them keeps one chemical-potential
        # parameter set in the module tree.
        chi = context.cache.get("chi")
        hardness = context.cache.get("hardness")
        if chi is None or hardness is None:
            raise RuntimeError(
                "electrostatics_qeq needs response chi/hardness in the socket context")
        result = self.qeq(chi=chi, hardness=hardness, batch=batch,
                          total_charge=context.total_charge,
                          field=context.field)
        self._last = result
        context.cache["qeq_charges"] = result["charges"]
        context.cache["qeq_potential"] = result["potential"]
        return {"energy": result["energy_local"] + result["energy_coulomb"],
                "charges": result["charges"], "potential": result["potential"]}


class D4DispersionSocket(PhysicsSocket):
    """DFT-D4 dispersion driven by the same QEq charges."""

    socket_id = "d4_dispersion"

    def __init__(self, layer: Optional[torch.nn.Module]):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="D4 dispersion",
            summary="Molecular D4 and charge-dependent periodic two-body D4(BJ).",
            group="electrostatics", targets=("c6",),
            domains=(0, 1, 2, 3),
            controls=(_closure_control("d4_periodic_mode"),
                      ControlSpec("d4_functional", "Functional", "choice", "pbe",
                                  choices=("pbe", "pbe0", "b3lyp")),),
            requires=("electrostatics_qeq",),
            loss_fields=(("c6", "w_c6"),)))
        self.layer = layer

    def available(self) -> bool:
        return self.layer is not None

    def backend_available(self) -> bool:
        return bool(HAS_TAD_DFTD4 or _D4_BJ_DEFAULTS)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        charges = context.cache.get("qeq_charges")
        if charges is None:
            raise RuntimeError("d4_dispersion requires electrostatics_qeq in the same pass")
        output = self.layer(batch=batch, charges=charges, c6_scale=context.cache.get("c6_scale"))
        return {"energy": output["energy"], "atomic_c6": output["atomic_c6"]}


class ElasticMechanicsSocket(PhysicsSocket):
    """Full-dimensional elastic tensor from one backbone state."""

    socket_id = "elastic_mechanics"

    def __init__(self, hidden: int):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Elastic mechanics",
            summary="L=0 + L=2 + L=4 tensor mapped to 0D/1D/2D/3D by lattice rank.",
            group="mechanics", targets=("stiffness_sheet", "elastic_tensor"),
            # A molecule has no lattice strain: the 0D projection is empty.
            domains=(1, 2, 3),
            controls=(_closure_control("elastic_eval_mode"),
                      _closure_control("elastic_eval_ions"),
                      ControlSpec("w_elastic_consistency", "Strain tangent weight", "float",
                                  _train_config_default("w_elastic_consistency"), minimum=0.),),
            loss_fields=(("stiffness_sheet", "w_stiffness_sheet"),)))
        self.kernel = ElasticTensorKernel(hidden)

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        return self.kernel(state)


class StaticEMSocket(PhysicsSocket):
    """Zero-field dipole and static electronic polarizability.

    The polarizability is built as ``alpha = L L^T`` with
    ``L = a I + b P_perp + c T2``, where ``T2`` is a traceless symmetric
    second-rank tensor pooled from the equivariant node channel. Every term
    transforms as ``R L R^T``, so the result is positive semidefinite and
    satisfies ``R alpha R^T`` exactly for any rotation, including tilted
    sheets where the perpendicular projector is not axis aligned.
    """

    socket_id = "static_em"

    def __init__(self, hidden: int, optical: Optional["UniversalOpticalKernel"] = None):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Static electrostatics",
            summary="Dipole from equilibrated charges and an equivariant alpha(0).",
            group="electrostatics",
            targets=("polarizability", "alpha_static", "static_polarizability_reduced",
                     "ionic_polarizability_reduced", "relaxed_polarizability_reduced",
                     "atomic_polarizability"),
            controls=(_closure_control("static_em_closure_mode"),
                      _closure_control("ionic_closure"),
                      _closure_control("ionic_soft_thz2"),
                      _closure_control("w_ionic_anchor"),
                      _closure_control("ionic_anchor_interval"),
                      ControlSpec("polarizability_unit", "Alpha unit", "choice",
                                  "angstrom3", choices=("angstrom3", "atomic")),
                      ControlSpec("enable_film", "Zero-field FiLM conditioning", "bool",
                                  False)),
            loss_fields=(("polarizability", "w_polarizability"),
                         ("alpha_static", "w_alpha_static"),
                         ("static_polarizability_reduced", "w_static_polarizability_reduced"),
                         ("ionic_polarizability_reduced", "w_ionic_dielectric"),
                         ("relaxed_polarizability_reduced", "w_relaxed_dielectric"),
                         ("atomic_polarizability", "w_atomic_polarizability"))))
        self.scalar = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 2))
        self.tensor_scale = torch.nn.Linear(hidden, 1)
        self.l2_atom = torch.nn.Linear(hidden, 1)
        self.l2_mix = torch.nn.Parameter(torch.ones(hidden) / max(1, hidden))
        # The standalone fallback also forms alpha = F F^T. Break the F = 0
        # stationary point the same way as the shared rank-two residues: a
        # small random isotropic head plus a 0.1 isotropic bias.
        torch.nn.init.normal_(self.scalar[-1].weight, std=1e-2)
        torch.nn.init.zeros_(self.scalar[-1].bias)
        with torch.no_grad():
            self.scalar[-1].bias[0].fill_(0.1)
        # A finite gain lets the local L=2 weights receive a gradient on the
        # first anisotropic target while their zero start keeps alpha isotropic
        # within each geometric subspace.
        torch.nn.init.zeros_(self.tensor_scale.weight)
        torch.nn.init.constant_(self.tensor_scale.bias, .25)
        torch.nn.init.zeros_(self.l2_atom.weight)
        torch.nn.init.zeros_(self.l2_atom.bias)
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()),
                             persistent=False)
        # Static response shares the optical rank-two residues. The legacy head above
        # remains for checkpoints that predate the unified kernel.
        object.__setattr__(self, "_optical_ref", optical)

    _version = 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # Repair the old double-zero state only. Its tensor contribution was
        # identically zero, so activating the gain preserves the old output.
        keys = [prefix + head + "." + part for head in ("tensor_scale", "l2_atom")
                for part in ("weight", "bias")]
        if (local_metadata.get("version", 1) < 2
                and all(key in state_dict and not torch.any(state_dict[key]) for key in keys)):
            state_dict[keys[1]] = torch.full_like(state_dict[keys[1]], .25)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def standalone_alpha(self, state: BackboneState) -> torch.Tensor:
        pooled = state.pooled_scalars()
        weight = torch.tanh(self.l2_atom(state.s))
        local = torch.einsum("nhk,h->nk", state.t2, self.l2_mix)
        coeff = scatter_mean(weight * local, state.node_batch, dim_size=state.num_graphs)
        return self._gram(self.scalar(pooled), torch.tanh(self.tensor_scale(pooled)), coeff,
                          self.st_basis.to(coeff), state.geometry.perpendicular,
                          _pg_eye(coeff.dtype, coeff.device), torch)

    @staticmethod
    def _gram(scalars, gain, coeff, basis, perpendicular, eye, xp):
        tensor = (coeff @ basis.reshape(5, 9)).reshape(-1, 3, 3)
        factor = (scalars[:, 0, None, None] * eye + scalars[:, 1, None, None] * perpendicular
                  + gain[:, :, None] * tensor)
        return factor @ xp.swapaxes(factor, -1, -2) + 1e-6 * eye

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        output: Dict[str, torch.Tensor] = {}
        if self._optical_ref is not None:
            # One static source: Re alpha_RPA(0) and the reported alpha(0)
            # are the same contraction of the shared rank-two residues.
            alpha = self._optical_ref.static_alpha(state)
            static_reduced = self._optical_ref.project(alpha, state.geometry)
            ionic_reduced = self._optical_ref.project_increment(
                self._optical_ref.ionic_alpha(state), state.geometry)
            output.update({
                "static_polarizability_reduced": static_reduced,
                "ionic_polarizability_reduced": ionic_reduced,
                "relaxed_polarizability_reduced": static_reduced + ionic_reduced,
            })
        else:
            alpha = self.standalone_alpha(state)
        charges = context.cache.get("qeq_charges")
        rel = None if charges is None else _electric_charge_coordinates(batch, state.num_graphs, False, qeq=True)
        dipole = state.s.new_zeros((state.num_graphs, 3)) if rel is None else state.graph_sum(rel * charges[:, None])
        output.update({"alpha_static": alpha, "dipole": dipole})
        return output
