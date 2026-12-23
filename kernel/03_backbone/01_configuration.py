

@dataclass
class ModelConfig:
    """Model hyperparameters controlling geometry, channels, and physics options."""
    r_max: float = 5.0
    num_radial_basis: int = 8
    num_interactions: int = 2
    num_channels: int = 64
    field_scale: float = 1.0
    dtype: str = "float32"

    # Options for reflection parity in the E(3) backbone.
    # Enables explicit polar / axial separation, which is required for physically
    # correct cross-product handling in centrosymmetric systems.
    e3mu_use_parity: bool = True
    # Adds optional L=3 symmetric-traceless channels.
    # This implicitly requires parity-aware mode.
    e3mu_use_l3: bool = False
    # Revision 2 uses continuous neighbor weights and physically coupled sheet readouts.
    # Missing revision fields in released checkpoints mean revision 1.
    # Revision 3 resolves oblique and tied periodic charge images in the lattice metric.
    physics_revision: int = 3
    m2d_optics_revision: int = 6
    # Number of oscillators in each of the RPA, BSE and SHG pole banks.
    optics_poles: int = 16
    # Fractional atomic charges do not define a periodic polarization branch.
    # Saved pre-revision models explicitly retain their historical convention.
    periodic_charge_displacement: bool = False
    # Under-relax the feedback potential and mask dipole targets without a branch.
    periodic_charge_flow: bool = True
    cutoff_c2: bool = True
    dmi_exchange_odd: bool = True
    scp_tensor: bool = True

    # Radial basis function family.
    # "gaussian"           : fixed Gaussian basis
    # "trainable_gaussian" : learnable centers and widths
    # "bessel"             : spherical Bessel basis with stronger orthogonality
    rbf_type: str = "gaussian"

    # Continuous chemical-space embedding options.
    # When enabled, one-hot element IDs are replaced by learned periodic-table
    # descriptors with optional alchemical augmentation.
    enable_continuous_chem: bool = False
    chem_max_z: int = 96
    chem_aug_prob: float = 0.0        # alchemical augmentation probability per atom
    chem_aug_noise_std: float = 0.0   # Gaussian noise added to element descriptors
    chem_aug_mix_max: float = 0.0     # max mix fraction with random other element

    # Mixed-granularity physics layers.
    enable_qeq: bool = False
    enable_pme: bool = False
    enable_deq: bool = False
    enable_d4: bool = False
    enable_spin: bool = False
    enable_film: bool = False
    # Optional graph-level electronic Hamiltonian auxiliary head.  It belongs to
    # the WALoss Response supervision path and is deliberately independent of
    # the classical-spin J/Di/DMI Hamiltonian.  It does not enter E_total, force,
    # or stress assembly; its gradient regularizes the shared Response features.
    #
    # waloss_dim is the fixed K of one already aligned orbital/Wannier subspace.
    # Zero means "infer K from paired dataset labels before model construction".
    # A positive value must match every labeled row.  Fixed K is a batching and
    # readout contract, not a claim that arbitrary materials have equal bands.
    enable_waloss: bool = False
    waloss_dim: int = 0
    qeq_smearing: float = 0.35
    qeq_hardness_min: float = 0.25
    # Zero selects one hardness floor across isolated and periodic geometries.
    qeq_molecular_hardness_min: float = 0.0
    deq_permanent_interactions: bool = True
    qeq_gaussian_molecular: bool = True
    film_zero_field: bool = True
    qeq_pme_smearing: float = 1.0
    qeq_gaussian_pme: bool = True       # finite Gaussian charges on periodic axes
    response_phantom_gradient: bool = True
    energy_reference_offsets: Dict[str, Dict[str, float]] = field(default_factory=dict)
    qeq_pme_lr_wavelength: float = 0.8
    qeq_stability_floor: float = 0.1
    # Slab electrostatics: the rank-one Yeh-Berkowitz term removes the
    # spurious normal-field coupling between periodic sheet images. It is
    # active only when a graph has exactly two periodic directions.
    qeq_ew3dc: bool = True
    deq_max_iter: int = 50
    deq_tol: float = 1e-6
    deq_damping: float = 0.5
    deq_alpha_max: float = 100.0
    d4_functional: str = "pbe"
    spin_cutoff: float = 5.0
    # DMI remains opt-in because it requires SOC/DMI supervision; MPtrj
    # collinear magnetic moments alone do not identify this interaction.
    enable_dmi: bool = False
    coupling_iterations: int = 2
    coupling_tol: float = 1e-5
    polarizability_unit: str = "angstrom3"
    optics_enable_drude: bool = True
    shg_energy_reference: str = "ipa"
    enable_parity_split: Optional[bool] = None
    band_environment: str = "legacy"
    band_cutoff: Optional[float] = None
    orbital_basis_spec: Optional[str] = None
    orbital_basis: Optional[str] = None
    enable_soc: Optional[bool] = None
    orthogonal_wannier: Optional[bool] = None
    k_path: Optional[int] = None
    q_grid: Optional[int] = None
    epc_ad_mode: Optional[str] = None
    frohlich_metal_gate: Optional[bool] = None
    epc_ewald: Optional[float] = None
    epc_wire_radius: Optional[float] = None
    epc_lab_frame: Optional[bool] = None
    epc_sheet_dipoles: bool = True
    pes_moment_cutoff: Optional[float] = None
    independent_ipa: Optional[bool] = None
    learn_ipa_response: bool = False
    condition_charge: Optional[bool] = None
    enable_band_optical_baseline: bool = False
    optical_band_inline: bool = False
    optical_k_grid: int = 6
    optical_band_window_ev: float = 8.
    optical_eta_ipa_ev: float = .08
    optical_ipa_grad: bool = False
    optical_local_dipoles: bool = False
    optical_frozen_frame: bool = False
    optical_local_fields: bool = False
    optical_microscopic_fields: bool = False
    optical_shg_quadrature: str = "auto"
    optical_mixing_rule: str = "additive"
    optical_pole_model: str = "continuum"
    optical_population: str = "auto"
    optical_field_model: str = "legacy"
    optical_mesh_policy: str = "fixed"
    optical_axis_policy: str = "prior"
    optical_pair_model: str = "none"
    optical_pair_span_ev: float = .1

    d4_periodic_mode: str = "auto"
    elastic_eval_mode: str = "head"
    phonon_eval_mode: str = "short_polar"
    legacy_wf_head: Optional[bool] = None
    elastic_eval_ions: str = "clamped"
    periodic_response: str = "auto"
    static_em_closure_mode: str = "legacy"
    ionic_closure: str = "legacy"
    ionic_soft_thz2: float = 1.e-3
    shg_virtual_moments: bool = False
    ipa_modal_screening: bool = False
    shg_normalize_multipoles: bool = False
    linear_normalize_multipoles: bool = False
    optical_sum_budget: bool = False
    shg_bond_response: bool = False

    def __post_init__(self) -> None:
        self.deq_permanent_interactions = _coerce_config_bool(self.deq_permanent_interactions)
        if self.optical_sum_budget and self.optical_pole_model!="continuum":
            raise ValueError("The electronic oscillator sum applies to continuum poles only")
        if (self.shg_virtual_moments or self.ipa_modal_screening) and self.optical_pole_model!="continuum":
            raise ValueError("Virtual SHG moments and modal screening require continuum poles")
        if self.ipa_modal_screening:
            self.learn_ipa_response=True
        if self.ionic_closure not in ("legacy","distill","exact_delta"):
            raise ValueError("ionic_closure requires legacy, distill or exact_delta")
        if (not math.isfinite(self.ionic_soft_thz2) or self.ionic_soft_thz2<=0.
                or (self.ionic_closure!="legacy" and (self.field_scale<=0. or not math.isfinite(self.field_scale)))):
            raise ValueError("Ionic response needs positive ionic_soft_thz2 and field_scale")
        if self.static_em_closure_mode not in ("legacy", "coupled_exact", "coupled_delta"):
            raise ValueError("static_em_closure_mode requires legacy, coupled_exact or coupled_delta")
        if self.static_em_closure_mode != "legacy" and (not math.isfinite(self.field_scale) or self.field_scale <= 0.):
            raise ValueError("Static field closure requires a finite positive field_scale")
        if self.phonon_eval_mode not in ("short_polar","coupled_exact"):
            raise ValueError("phonon_eval_mode must be short_polar or coupled_exact")
        if self.legacy_wf_head is not None:
            if self.enable_waloss and not self.legacy_wf_head:
                raise ValueError("Aligned-matrix WALoss cannot be enabled with legacy_wf_head=False")
            self.enable_waloss = bool(self.legacy_wf_head)
        if self.periodic_response not in ("auto","gaussian_open","legacy"):
            raise ValueError("periodic_response must be auto, gaussian_open or legacy")
        if self.elastic_eval_mode not in ("head","exact_hessian") or self.elastic_eval_ions not in ("clamped","relaxed"):
            raise ValueError("Select elastic head/exact_hessian and clamped/relaxed ions")
        if self.d4_periodic_mode not in ("auto", "legacy", "bj2"):
            raise ValueError("d4_periodic_mode must be auto, legacy or bj2")
        self.shg_energy_reference = _shg_reference(self.shg_energy_reference)
        for name, value in _quantum_model_options(vars(self)).items():
            setattr(self, name, value)
        # Keep old JSON/checkpoint configurations usable when they contain the
        # former 6 Angstrom magnetic default with the 5 Angstrom local cutoff.
        self.r_max = float(self.r_max)
        self.spin_cutoff = _compatible_spin_cutoff(self.r_max, self.spin_cutoff)
        self.waloss_dim = int(self.waloss_dim)
        if self.waloss_dim < 0:
            raise ValueError("waloss_dim cannot be negative")
