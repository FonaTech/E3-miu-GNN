
# ══════════════════════════════════════════════════════════════════════════
# SECTION: Training, Search, and GUI
# Training entry points, automatic parameter search, and the Tkinter front end.
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class TrainConfig:
    """Training configuration shared by base, response, and joint modes."""
    mode: str
    device: str = "auto"
    # ``auto`` uses all available CPU threads for CPU training and a bounded
    # four-thread helper pool for MPS/CUDA. A positive integer is honored exactly.
    cpu_threads: Any = "auto"
    dataset: str = ""
    static_data: str = ""
    response_data: str = ""
    base_ckpt: str = ""
    out_ckpt: str = "model.pt"
    keys: DatasetKeys = field(default_factory=DatasetKeys)
    model: ModelConfig = field(default_factory=ModelConfig)
    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 4
    val_fraction: float = 0.1
    seed: int = 0
    w_energy: float = 1.0
    w_forces: float = 25.0
    w_stress: float = 0.0
    # Reduced-dimension stress weights. ``w_stress`` supervises only fully
    # periodic 3D graphs; 2D sheets and 1D wires carry their own labels and
    # units, so they are weighted independently.
    w_stress_sheet: float = 0.0
    w_stress_wire: float = 0.0
    w_piezoelectric: float = 0.0
    w_magnetoelastic: float = 0.0
    force_loss: str = "huber"              # "mse" | "huber"
    force_huber_delta: float = 0.05       # eV/Angstrom; used only by Huber
    force_residual_scale: float = 1.0   # eV/Angstrom; loss normalization
    stress_loss: str = "huber"           # "mse" | "huber"
    stress_huber_delta: float = 0.05     # eV/Angstrom^3; used only by Huber
    stress_residual_scale: float = 1.0   # eV/Angstrom^3; loss normalization
    sheet_stress_huber_delta: float = 0.05  # N/m; sheet stress Huber threshold
    wire_stress_huber_delta: float = 0.05   # eV/Angstrom; wire stress Huber threshold
    energy_huber_delta: float = 0.0      # eV/atom; zero retains the MSE objective
    weight_decay: float = 1e-4
    ema_decay: float = .98              # zero uses the live weights for validation
    dipole_huber_delta: float = 0.0      # e·Å
    polarizability_huber_delta: float = 0.0  # Å³
    fit_energy_reference_offsets: bool = True
    balance_force_stress_batches: bool = True
    stratify_force_weights: Optional[bool] = None
    w_dipole: float = 0.0
    w_polarizability: float = 0.0
    w_charges: float = 0.0
    w_atomic_dipoles: float = 0.0
    w_atomic_polarizability: float = 0.0
    w_c6: float = 0.0
    w_bec: float = 0.0
    w_magnetic_moments: float = 0.0
    w_effective_field: float = 0.0
    w_j: float = 0.0
    w_di: float = 0.0
    w_dmi: float = 0.0
    # WALoss has two weighting levels.  w_waloss balances the complete aligned
    # electronic objective against energy/force/response tasks.  The diagonal
    # and off-diagonal weights balance orbital-energy shifts against residual
    # orbital mixing *inside* WALoss after each population is independently
    # normalized.  They are not duplicate global loss coefficients.
    #
    # Base mode rejects w_waloss > 0.  Response mode trains the head with a
    # frozen ground branch; Joint/Full Chain can also propagate the auxiliary
    # gradient through the shared Response representation.
    w_waloss: float = 0.0
    waloss_diagonal_weight: float = 1.0
    waloss_off_diagonal_weight: float = 1.0
    w_bec_sum_rule: float = 0.0
    w_coupling_consistency: float = 0.0
    # The training configuration activates optical losses by weight.
    # A zero weight omits the corresponding contribution to the loss.
    w_rpa: float = 0.0
    w_bse: float = 0.0
    w_shg: float = 0.0
    w_alpha_static: float = 0.0
    # None means unit weight on labelled rows, with no cost on legacy data.
    w_band_hamiltonian: Optional[float] = None
    w_epc: Optional[float] = None
    w_epc_gamma: Optional[float] = None
    w_band_distillation: Optional[float] = None
    band_k_samples: Optional[int] = None
    band_prior_template: Optional[Union[str,Dict[str,float]]] = None
    epc_warmup_epochs: Optional[int] = None
    epc_q_samples: Optional[int] = None
    phonon_cache_mib: Optional[int] = None
    epc_anchor_interval: Optional[int] = None
    w_optical_prior: Optional[float] = None  # legacy alias
    w_gap_pos: float = 0.60
    w_zero_gap: float = 0.80
    w_optical_onset_consistency: float = 0.20
    gap_threshold_mode: str = "calibrated"
    gap_fixed_threshold: float = 0.50
    polarizability_asinh_scales: Optional[Dict[str, Dict[int, float]]] = None
    joint_pes_anchor_multiplier: float = 2.5
    spectral_peak_loss_weight: float = .25
    w_optical_ipa_pretrain: float = 0.
    optical_delta_mode: str = "residual"
    optical_position_fit: str = ""
    validation_task_scope: str = "observed"
    optical_sample_loss_cap: float = 20.
    bse_resonant_eta_ev: float = -1.  # auto on TRAIN only, 0 for full K, positive for K+
    # Supplementary readouts with independent loss weights.
    # ionic and relaxed static dielectric (reduced measure), the 2D Mandel
    # sheet stiffness (N/m), the exciton binding energy (eV) and the bilayer
    # binding energy per area (meV/A^2).
    w_ionic_dielectric: float = 0.0
    w_ionic_anchor: float = .1
    ipa_pretrain_rpa_ev: float = 10.
    ipa_pretrain_shg_ev: float = 5.
    ionic_anchor_interval: int = 16
    w_relaxed_dielectric: float = 0.0
    w_stiffness_sheet: float = 0.0
    w_exciton_binding: float = 0.0
    w_binding_energy_areal: float = 0.0
    training_stage: Optional[str] = None
    # Compatibility key for presets. It only controls the legacy dual-layer
    # fast path. A mixed model always evaluates its configured Hamiltonian.
    label_aware_coupling: bool = True
    grad_clip_norm: float = 100.0
    export_sevennet: bool = True

    # Joint fine-tuning / cascade options.
    # An explicit per-branch learning rate overrides the Joint default.
    lr_ground: Optional[float] = None
    joint_lr_ground_scale: float = .1
    lr_response: Optional[float] = None
    # Scheduler used within a single ``train_dual_layer`` call.
    lr_scheduler: str = "flat"          # flat, cosine or warmup-cosine
    # Number of warmup epochs with the ground branch frozen.
    warmup_freeze_epochs: int = 0
    # Final target weights for the linear loss ramp. ``None`` disables the ramp.
    w_dipole_final: Optional[float] = None
    w_polarizability_final: Optional[float] = None
    # Optional per-dataset subsampling before the train/val split.
    # ``1.0`` keeps all frames, ``0.2`` keeps 20 percent of each dataset.
    subset_fraction: float = 1.0
    # Canonical HDF5 datasets keep only their split/mask index in RAM. Structures
    # and labels are read for the current batch; legacy extXYZ remains materialized.
    stream_hdf5: bool = True
    # Persist exact neighbor topology on disk so streaming does not rebuild the
    # same graph every epoch. Geometry and labels remain in canonical HDF5.
    cache_neighbor_graphs: bool = True
    graph_cache_dir: str = ""
    # Internal comparison control used by Auto Research. ``None`` preserves the
    # regular device-aware policy; a positive value freezes the MPS topology
    # budget so changing a loss weight cannot also change batches/step counts.
    mps_edge_budget_override: Optional[int] = None
    # Composite Joint epochs use every response record and a rotating,
    # deterministic foundation window. This prevents rare L2/L3 labels from
    # being diluted by tens of millions of OMat24 L1 structures.
    composite_joint_foundation_ratio: float = 4.0
    # Write per-epoch .pt checkpoints + scatter/MAE plots to ./train/.
    # Set to False during AutoSearch trials to avoid I/O overhead.
    save_epoch_artifacts: bool = True
    # Keep restart checkpoints and metric histories while allowing long
    # unattended runs to disable memory-intensive matplotlib rendering.
    save_epoch_plots: bool = True
    # Stop after this many validation epochs without a material improvement.
    # Zero disables early stopping.
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    # Recover from a rare finite-update/next-forward overflow by restoring the
    # last fully validated epoch, clearing Adam moments, and reducing every LR.
    # This retries the same batch; no structure or label is silently discarded.
    nonfinite_recovery_attempts: int = 3
    nonfinite_lr_decay: float = 0.25
    # Isolate structures that reproducibly produce non-finite values instead
    # of terminating a long production run. The failing batch is restored to
    # the latest finite model state and retried structure by structure.
    skip_bad_samples: bool = True
    max_bad_samples: int = 1000
    max_bad_sample_fraction: float = 0.01
    # Auto Research fixes this target set across baseline and candidates so a
    # zero loss weight cannot improve the score merely by hiding its own metric.
    validation_targets: Tuple[str, ...] = ()
    # Socket routing. A non-empty tuple selects the unified
    # MixedGranularityE3GNN and restricts each stage to these socket ids
    # (intersected with the Base/Response stage sets). Empty keeps the
    # historical weight-driven routing unchanged.
    active_sockets: Tuple[str, ...] = ()
    auto_quantum_sockets: Optional[Tuple[str, ...]] = None
    # Independent weight for the intensive static_polarizability_reduced
    # label. ``None`` keeps the historical behaviour, in which w_alpha_static
    # weights both static labels; a number weights the reduced label alone
    # and w_alpha_static then weights only the extensive alpha_static label.
    w_static_polarizability_reduced: Optional[float] = None
    # Zero-vacuum 2D sheets (pbc.sum() == 2, |det(cell)| <= 1e-10) give 3D
    # Ewald/EW3DC a zero cell volume. Padding is opt-in and acts only in data
    # preprocessing: the missing non-periodic row becomes the unit normal of
    # a1 x a2 scaled to (slab normal span + vacuum_padding_angstrom).
    auto_pad_2d_vacuum: bool = False
    vacuum_padding_angstrom: float = 20.0
    # Mixed-2D archive selection. These were previously attached with
    # setattr; they are declared so GUI and JSON configs round-trip them.
    mixed2d_include_unsafe_train: bool = False
    mixed2d_baseline: bool = False
    mixed2d_prototype_holdout: bool = False
    mixed2d_joint_mass_rows: Optional[int] = None
    companion: Optional[str] = None

    # One stochastic Green-strain direction per selected structure.
    # Appended to preserve positional callers. No new model parameters.
    w_elastic_consistency: float = .05
    elastic_consistency_interval: int = 32
    elastic_sample_fraction: float = .10
    elastic_consistency_ramp_epochs: int = 10
    elastic_consistency_warmup_epochs: int = 1
    elastic_strain_step: float = .005
    elastic_ion_mode: str = "auto"  # graph metadata, then label convention
    elastic_relax_max_atoms: int = 4   # Legacy key: dense/iterative crossover, never an exclusion.
    elastic_cg_max_iter: int = 16
    elastic_cg_rtol: float = .01
    elastic_time_budget: float = .08  # Extra time / ordinary training time. Zero fixes the schedule.
    phonon_force_penalty: Optional[float] = None
    phonon_virial_penalty: Optional[float] = None
    elastic_relax_radius: float = 0.   # Å. Opt in to stationary continuation around a reference geometry.
    elastic_validation_samples: int = 0  # Per rank. Zero retains diagnostic-only probing.
    w_dynamical_matrix: float = 0.    # Optional dipole-subtracted force constants in Base/Joint.
    dynamical_sample_fraction: float = .1
    dynamical_probes: int = 0          # Positive: stochastic Hessian-vector products for large structures.
    w_phonon_trace: float = 0.         # Optional Base/Joint bound from full signed phonon spectra.
    shg_resolution: float = 0.          # Interpolate weak-tensor conditioning in log scale.
    enable_optical_phys_window: bool = False
    shg_irrep_loss: bool = False
    optical_peak_quadrature: bool = False
    w_win_rpa_edge: float = 2.2
    w_win_rpa_sub: float = .65
    w_win_bse_exc: float = 2.6
    w_win_bse_qp: float = 1.4
    w_win_bse_band: float = .9
    w_win_shg_2p: float = 2.8
    w_win_shg_1p: float = 2.
    w_win_shg_dc: float = 1.2
    w_win_metal_drude: float = 1.
    optical_log_mix: float = 0.
    enable_band_optical_grad: bool = False
    band_optical_grad_scale: float = .25
    band_optical_warmup_epochs: int = 2
    band_optical_ramp_epochs: int = 5
    band_optical_grad_clip: float = 5.
    detach_l1_from_band_optics: bool = True
    w_ipa: float = 0.0     # Separate independent-particle interband data, no free carriers.


_ELASTIC_TRAIN_FIELDS = tuple(key for key in TrainConfig.__dataclass_fields__
                              if key.startswith(("elastic_", "dynamical_")) or key in (
                                  "w_elastic_consistency", "w_dynamical_matrix", "w_phonon_trace"))
_ELASTIC_NUMERIC_FIELDS = tuple(key for key in _ELASTIC_TRAIN_FIELDS if key != "elastic_ion_mode")


def _train_config_default(name: str) -> Any:
    return TrainConfig.__dataclass_fields__[name].default


_HIGHER_ORDER_LABEL_WEIGHTS = {
    **{name: f"w_{name}" for name in _STRESS_BALANCE_LABELS},
    "bec": "w_bec",
    "piezoelectric": "w_piezoelectric",
    "magnetoelastic_stress": "w_magnetoelastic",
}


def _derivative_edge_budget(cfg: TrainConfig, validation_targets: Iterable[str]) -> int:
    try:
        override = int(cfg.mps_edge_budget_override)
    except (TypeError, ValueError, OverflowError):
        override = 0
    if override > 0:
        return override
    derivative_targets = _HIGHER_ORDER_LABEL_WEIGHTS.keys()
    needs_derivatives = (
        not derivative_targets.isdisjoint(validation_targets)
        or any(getattr(cfg, weight) > 0.0 for weight in _HIGHER_ORDER_LABEL_WEIGHTS.values())
        or bool(getattr(cfg, "phonon_force_penalty", None) or getattr(cfg, "phonon_virial_penalty", None))
    )
    return 12_000 if needs_derivatives else 30_000


# Characteristic scales make the AutoSearch score dimensionless without letting
# a candidate win merely by shrinking its own loss weights.
VALIDATION_MAE_SCALES: Dict[str, float] = {
    "band_eigenvalues_ev": .05, "band_gap_ev": .10, "band_direct_gap_ev": .10,
    "hamiltonian_realspace_ev": .02, "overlap_realspace": .02,
    "epc_g_mev": 5., "electron_linewidth_mev": 2., "phonon_freq_mev": 2.,
    "dynamical_relative": .2, "elastic_pes_discrepancy": .1,
    "equilibrium_force_rms": .05, "equilibrium_virial_rms": .05,
    "energy": 0.05,
    "forces": 0.05,
    "stress": 0.1,
    "stress_sheet": 0.1,
    "stress_wire": 0.10,
    "stiffness_sheet": 5.0,
    "binding_energy_areal": 5.0,
    "ionic_polarizability_reduced": 1.0,
    "relaxed_polarizability_reduced": 1.0,
    "band_gap": 0.5,
    "ipa_spectrum_mae": .50, "rpa_spectrum_mae": .50, "bse_spectrum_mae": 1., "shg_spectrum_mae": .25,
    "gap_pos_mae": 0.5,
    "zero_gap_fnr": 0.15,
    "pos_gap_fpr": 0.15,
    "gap_brier": 0.10,
    # HDF5 fields with units also have declared scales for external reporters.
    "energy_base": 0.05,
    "energy_dispersion": 0.05,
    "forces_base": 0.05,
    "forces_dispersion": 0.05,
    "cell": 0.1,
    "positions": 0.1,
    "field": 0.1,
    "spins": 0.1,
    "reference_spins": 0.1,
    "spin_mapping_rmse": 0.01,
    "strain": 0.01,
    "optical_binding": 0.25,
    "static_polarizability_reduced": 1.0,
    "orbital_hamiltonian": 0.1,
    "orbital_eigenvectors": 0.1,
    # Dimensionless storage flags and IDs are not validation objectives.
    "atomic_numbers": 1.0,
    "pbc": 1.0,
    "spin_variant": 1.0,
    "soc": 1.0,
    "stress_volume_normalized": 1.0,
    "piezoelectric": 0.5,
    "magnetoelastic_stress": 0.02,
    "dipole": 1.0,
    "polarizability": 1.0,
    "charges": 0.1,
    "total_charge": 0.1,
    "atomic_dipoles": 0.1,
    "atomic_polarizability": 0.1,
    "c6": 10.0,
    "bec": 0.1,
    "bec_sum_rule": 0.1,
    "magnetic_moments": 1.0,
    "effective_field": 0.01,
    "J_effective": 0.01,
    "Di_effective": 0.01,
    "Di": 0.01,
    "DMI_effective": 0.01,
    # These are MAEs of the aligned diagonal and strict upper triangle.  They
    # are not raw H-matrix MAEs and do not invoke an eigensolver at validation.
    # A fixed 0.1 eV scale keeps checkpoint ranking independent of w_waloss.
    "orbital_energies": 0.1,
    "orbital_couplings": 0.1,
    "coupling_consistency": 0.01,
}

CORE_VALIDATION_TARGETS: Tuple[str, ...] = ("energy", "forces", "stress")
RESPONSE_VALIDATION_TARGETS: Tuple[str, ...] = (
    "total_charge", "dipole", "polarizability", "charges", "atomic_dipoles",
    "atomic_polarizability", "c6", "bec", "piezoelectric",
    "magnetoelastic_stress", "magnetic_moments", "effective_field",
    "J_effective", "Di", "Di_effective", "DMI_effective",
    "orbital_energies", "orbital_couplings",
    "ipa_spectrum_mae", "rpa_spectrum_mae", "bse_spectrum_mae", "shg_spectrum_mae", *_QUANTUM_LABELS,
)
_BAND_SHAPE_METRICS = {
    "band_offset_ev": "Absolute mean energy shift per structure",
    "band_shape_mae_ev": "Band MAE after removing one common shift",
    "band_dispersion_mae_ev": "Band MAE after removing each column's k mean",
    "band_fermi_mae_ev": "Band MAE within 2 eV of the reported Fermi energy",
}
_DISPERSION_DIAGNOSTICS = {
    **{f"{kind}_dispersion_beats_flat": (f"{kind.capitalize()} fraction beating the reference-mean flat profile (MSE)",
                                         "dimensionless") for kind in ("band", "phonon")},
    **{f"{kind}_dispersion_beats_flat_mae": (f"{kind.capitalize()} fraction beating the reference-mean flat profile (MAE)",
                                             "dimensionless") for kind in ("band", "phonon")},
    "band_signed_path_mae_ev": ("Signed CBM minus VBM error on sampled k points (MAE)", "eV"),
    "band_flat_reference_mae_ev": ("Band MAE of each column's reference mean", "eV"),
    "phonon_flat_reference_mae_mev": ("Phonon MAE of each column's reference mean", "meV"),
    "phonon_dispersion_mae_mev": ("Phonon MAE after removing each column's q mean", "meV"),
    **{f"{kind}_dispersion_cosine": (f"{kind.capitalize()} centered cosine", "dimensionless")
       for kind in ("band", "phonon")},
    "phonon_star_coverage": ("Fraction with geometric symmetry audit", "dimensionless"),
    "phonon_non_gamma_stars": ("Distinct measured non-Gamma stars per structure", "stars"),
    "phonon_multiple_stars": ("Fraction with multiple non-Gamma stars", "dimensionless"),
    "phonon_intra_star_rms": ("Reference variation within geometric stars", "meV"),
    "phonon_inter_star_rms": ("Centered non-Gamma error between geometric stars", "meV"),
    "phonon_ref_inter_star_rms": ("Reference variation between non-Gamma stars", "meV"),
}
_DISPERSION_DIAGNOSTICS.update({
    f"{kind}_dispersion_{item}": (f"{kind.capitalize()} centered {axis} {label}", unit)
    for kind, axis, energy in (("band", "k", "eV"), ("phonon", "q", "meV"))
    for item, label, unit in (("pred_rms", "prediction RMS", energy),
                              ("ref_rms", "reference RMS", energy),
                              ("agreement", "agreement vs. permutations", "dimensionless"))
})
VALIDATION_METRIC_UNITS: Dict[str, str] = {
    **{k: u for k, (_, u) in _DISPERSION_DIAGNOSTICS.items()},
    **dict.fromkeys(_BAND_SHAPE_METRICS, "eV"),
    **dict.fromkeys(_BAND_TARGETS.values(), "eV"), "overlap_realspace": "dimensionless",
    **dict.fromkeys(_EPC_TARGETS.values(), "meV"),
    **{name: str(unit) for name, unit in HDF5_UNITS.items()},
    "ipa_spectrum_mae": "angstrom", "rpa_spectrum_mae": "angstrom", "bse_spectrum_mae": "angstrom", "shg_spectrum_mae": "nm^2/V",
    "energy": "eV/atom",
    "forces": "eV/angstrom",
    "stress": "eV/angstrom^3",
    "stress_sheet": "N/m",
    "stress_wire": "eV/angstrom",
    "bec_sum_rule": "e",
    "coupling_consistency": "dimensionless",
    "elastic_pes_discrepancy": "dimensionless", "pes_stiffness_sheet_mae": "N/m",
    "dynamical_relative": "dimensionless", "dynamical_response_relative": "dimensionless",
    "epc_purity_mae": "dimensionless", "band_rms_ev": "eV",
    "phonon_sign_mismatch": "fraction", "phonon_unresolved": "fraction",
    "phonon_trace_floor_mev": "meV", "pes_trace_floor_mev": "meV",
    "phonon_moment_floor_mev": "meV", "pes_spectral_floor_mev": "meV",
    "phonon_response_precision": "dimensionless",
    "equilibrium_force_rms": "eV/angstrom", "equilibrium_virial_rms": "eV/atom",
    "orbital_energies": "eV",
    "orbital_couplings": "eV",
    "static_polarizability_reduced": "reduced_polarizability",
    "static_polarizability_reduced_mae": "reduced_polarizability",
}
VALIDATION_METRIC_LABELS: Dict[str, str] = {
    **_BAND_SHAPE_METRICS,
    **{k: title for k, (title, _) in _DISPERSION_DIAGNOSTICS.items()},
    "band_eigenvalues_ev": "Band energy MAE", "band_gap_ev": "Band gap MAE on supplied k points",
    "band_direct_gap_ev": "Direct gap MAE on supplied k points", "hamiltonian_realspace_ev": "Hamiltonian MAE",
    "overlap_realspace": "Overlap MAE", "epc_g_mev": "EPC magnitude MAE",
    "electron_linewidth_mev": "Electron linewidth MAE", "phonon_freq_mev": "Phonon energy MAE",
    "dynamical_relative": "Relative short-range dynamical matrix error",
    "dynamical_response_relative": "Relative short-range response matrix error",
    "epc_purity_mae": "EPC phase invariant MAE", "band_rms_ev": "Mean per-cell band RMS error",
    "phonon_sign_mismatch": "Opposite signs beyond 1 meV (fraction of matched modes)",
    "phonon_unresolved": "Nonzero reference predicted within 1 meV of zero (fraction of matched modes)",
    "phonon_response_precision": "Relative precision of frozen-PES response observations",
    "phonon_moment_floor_mev": "Phonon RMS error bound from the first two curvature moments",
    "pes_spectral_floor_mev": "PES spectral lower bound",
    "phonon_trace_floor_mev": "Phonon RMS error floor from short-range curvature",
    "pes_trace_floor_mev": "PES trace constraint violation",
    "elastic_pes_discrepancy": "Elastic curvature discrepancy",
    "equilibrium_force_rms": "Mean per-cell RMS residual force",
    "equilibrium_virial_rms": "Mean per-cell RMS residual virial per atom",
    "pes_stiffness_sheet_mae": "PES sheet stiffness MAE",
    "energy": "E-MAE",
    "forces": "F-MAE",
    "stress": "Stress-MAE",
    "stress_sheet": "Sheet-stress MAE",
    "stress_wire": "Wire-stress MAE",
    "total_charge": "Charge-conservation MAE",
    "orbital_energies": "Orbital-energy MAE",
    "orbital_couplings": "Orbital-coupling MAE",
    "ipa_spectrum_mae": "IPA Spectrum MAE", "rpa_spectrum_mae": "RPA Spectrum MAE", "bse_spectrum_mae": "BSE Spectrum MAE",
    "shg_spectrum_mae": "SHG Spectrum MAE",
    "gap_pos_mae": "Positive band-gap MAE",
    "zero_gap_fnr": "Zero-gap false-negative rate",
    "pos_gap_fpr": "Positive-gap false-positive rate",
    "gap_brier": "Gap Brier score",
}
# Charge conservation is enforced explicitly by the response model, so its
# residual is useful as a diagnostic but is not an independent learned target.
# Keep computing and serializing it while excluding it from model selection and
# user-facing MAE/regression plots. Removing a name here restores normal use.
_GAP_SCORE_TARGETS = ("gap_pos_mae", "zero_gap_fnr", "pos_gap_fpr", "gap_brier")
_GAP_REPORT_ONLY = frozenset({
    "gap_roc_auc", "zero_gap_recall", "pos_gap_specificity", "gap_threshold",
    "gap_zero_mae", "gap_near_zero_mae", "gap_wide_mae", "gap_3_8_ev_mae", "band_gap_mae",
})
# Projecting a cell tensor changes its units with periodic rank. The SHG
# readout uses the archived sheet convention and measures lengths in angstrom.
_SPECTRUM_SOCKETS = {"rpa": "linear_optics_rpa", "bse": "exciton_bse", "shg": "nonlinear_shg"}
_FIT_SPECTRUM_SOCKETS = {**_SPECTRUM_SOCKETS, "ipa": "linear_optics_rpa"}


def _spectrum_sockets(model):
    return (_FIT_SPECTRUM_SOCKETS if getattr(getattr(model, "optical", None), "ipa_reaction", None) is not None
            else _SPECTRUM_SOCKETS)

_SPECTRUM_RANK_UNITS = {
    **{ch: ("angstrom^3", "angstrom^2", "angstrom", "dimensionless") for ch in ("ipa", "rpa", "bse")},
    "shg": ("nm^2 angstrom^2/V", "nm^2 angstrom/V", "nm^2/V", "nm^2/(angstrom V)"),
}
_SPECTRUM_RANK_KEYS = {
    f"{ch}_spectrum_mae": tuple(f"{ch}_{rank}d_spectrum_mae" for rank in range(4))
    for ch in _SPECTRUM_RANK_UNITS
}
for _channel, _units in _SPECTRUM_RANK_UNITS.items():
    VALIDATION_METRIC_UNITS.update(zip(_SPECTRUM_RANK_KEYS[_channel + "_spectrum_mae"], _units))
_SPECTRUM_DETAIL_METRICS = frozenset(k for keys in _SPECTRUM_RANK_KEYS.values() for k in keys)
_STATIC_REDUCED_MAE_KEYS = tuple(f"static_polarizability_reduced_{d}d_mae" for d in range(4))
_IONIC_REDUCED_MAE_KEYS = tuple(f"ionic_polarizability_reduced_{d}d_mae" for d in range(4))
_RELAXED_REDUCED_MAE_KEYS = tuple(f"relaxed_polarizability_reduced_{d}d_mae" for d in range(4))
_POLARIZABILITY_REDUCED_RANK_KEYS = {
    "static_polarizability_reduced": _STATIC_REDUCED_MAE_KEYS,
    "static_polarizability_reduced_mae": _STATIC_REDUCED_MAE_KEYS,
    "ionic_polarizability_reduced": _IONIC_REDUCED_MAE_KEYS,
    "ionic_polarizability_reduced_mae": _IONIC_REDUCED_MAE_KEYS,
    "relaxed_polarizability_reduced": _RELAXED_REDUCED_MAE_KEYS,
    "relaxed_polarizability_reduced_mae": _RELAXED_REDUCED_MAE_KEYS,
}
for _rank_keys, _desc in (
    (_STATIC_REDUCED_MAE_KEYS, "static electronic response"),
    (_IONIC_REDUCED_MAE_KEYS, "ionic response"),
    (_RELAXED_REDUCED_MAE_KEYS, "relaxed response"),
):
    VALIDATION_METRIC_UNITS.update(zip(_rank_keys, _SPECTRUM_RANK_UNITS["rpa"]))
    VALIDATION_METRIC_LABELS.update({key: f"{d}D {_desc} MAE" for d, key in enumerate(_rank_keys)})
DIAGNOSTIC_ONLY_MAE_TARGETS = (
    frozenset({"total_charge", *_STATIC_REDUCED_MAE_KEYS, *_IONIC_REDUCED_MAE_KEYS, *_RELAXED_REDUCED_MAE_KEYS})
    | _GAP_REPORT_ONLY | _SPECTRUM_DETAIL_METRICS
)


def _finalize_spectrum_metrics(totals):
    """Keep raw rank-specific MAEs. Combine different dimensions only after normalization."""
    units = {}
    for name, keys in _SPECTRUM_RANK_KEYS.items():
        present = [k for k in keys if k in totals and totals[k][1] > 0]
        if len(present) == 1:
            units[name] = VALIDATION_METRIC_UNITS[present[0]]
        elif present:
            scale = VALIDATION_MAE_SCALES[name]  # in each rank's native unit
            totals[name] = [sum(totals[k][0] / scale for k in present), sum(totals[k][1] for k in present)]
            units[name] = "dimensionless (mixed ranks)"
    for name, keys in _POLARIZABILITY_REDUCED_RANK_KEYS.items():
        present = [k for k in keys if k in totals and totals[k][1] > 0]
        if len(present) == 1:
            units[name] = VALIDATION_METRIC_UNITS[present[0]]
        elif present:
            units[name] = "reduced_polarizability (mixed ranks)"
    return units


def _is_diagnostic_metric(metric_name: str) -> bool:
    return (metric_name in _BAND_SHAPE_METRICS or metric_name in _DISPERSION_DIAGNOSTICS
            or metric_name in DIAGNOSTIC_ONLY_MAE_TARGETS or metric_name in (
            "epc_purity_mae", "pes_stiffness_sheet_mae", "band_rms_ev", "phonon_sign_mismatch",
            "phonon_unresolved", "phonon_trace_floor_mev", "pes_trace_floor_mev", "phonon_response_precision",
            "phonon_moment_floor_mev", "pes_spectral_floor_mev", "dynamical_response_relative")
            or metric_name.startswith(("objective_", "optical_")))


def _resolve_validation_mae_scale(metric_name: str) -> float:
    scale = VALIDATION_MAE_SCALES.get(metric_name)
    if scale is None and metric_name.endswith("_mae"):
        scale = VALIDATION_MAE_SCALES.get(metric_name.removesuffix("_mae"))
    return float(scale) if scale is not None else 1.0


_ROBUST_SELECTION_METRICS = {
    **{f"{ch}_spectrum_mae": f"optical_{ch}" for ch in _FIT_SPECTRUM_SOCKETS},
    **{f"{label}_mae": f"optical_{label}" for label in
       ("ionic_polarizability_reduced", "relaxed_polarizability_reduced")},
}


def _validation_score_terms(metrics):
    """One dimensionless contribution per observable, with a raw-MAE fallback for older logs."""
    terms = {}
    replaced = set()
    for raw, robust in _ROBUST_SELECTION_METRICS.items():
        selection = robust if robust in metrics else robust.replace("optical_", "optical_selection_", 1)
        if selection in metrics and math.isfinite(metrics[selection]):
            terms[selection] = metrics[selection]
            replaced.update((raw, raw.removesuffix("_mae")))
    # Keep rank-specific raw units separate. The masked, compressed
    # electronic term previously had no vote even with direct supervision.
    static = "optical_static_polarizability_reduced"
    if (static in metrics and math.isfinite(metrics[static]) and
            any(key in metrics for key in _STATIC_REDUCED_MAE_KEYS)):
        terms[static] = metrics[static]/VALIDATION_MAE_SCALES["static_polarizability_reduced"]
        replaced.update(("static_polarizability_reduced", "static_polarizability_reduced_mae"))
    # One curvature vote only when it is actually trained and no full
    # frequency MAE is present. Never score a user-chosen loss multiplier.
    bound = "pes_spectral_floor_mev"
    if ("objective_phonon_trace" in metrics and "phonon_freq_mev" not in metrics and
            bound in metrics and math.isfinite(metrics[bound])):
        terms[bound] = metrics[bound]/VALIDATION_MAE_SCALES["phonon_freq_mev"]
    for name, value in metrics.items():
        if name in replaced or _is_diagnostic_metric(name):
            continue
        mixed = sum(k in metrics for k in _SPECTRUM_RANK_KEYS.get(name, ())) > 1
        terms[name] = value if mixed else value / _resolve_validation_mae_scale(name)
    return terms


def _training_score_terms(metrics, cfg):
    """Select exactly the quantities trained in this stage if requested.

    Keep the historical cross-task score and all measured errors available.
    Zero-weight diagnostic targets must not move the optimum of a controlled
    ablation. Do not multiply the validation errors by training weights.
    """
    terms = _validation_score_terms(metrics)
    scope = getattr(cfg, "validation_task_scope", "observed")
    if scope == "observed":
        return terms
    if scope != "supervised":
        raise ValueError("Expected validation_task_scope observed or supervised")
    gap, classifier, _ = _gap_loss_weights(cfg)
    reduced = cfg.w_static_polarizability_reduced
    tasks = {"static_polarizability_reduced": cfg.w_alpha_static if reduced is None else reduced,
             "alpha_static_extensive": cfg.w_alpha_static, "gap_pos": gap,
             "zero_gap_fnr": classifier, "pos_gap_fpr": classifier, "gap_brier": classifier,
             "dynamical_relative": cfg.w_dynamical_matrix, "pes_spectral_floor_mev": cfg.w_phonon_trace,
             "wa_loss": cfg.w_waloss,
             **{name: getattr(cfg, field.weight) for name,field in _SUPPLEMENT_TARGETS.items()}}
    for name in ("band_eigenvalues_ev", "band_gap_ev", "band_direct_gap_ev", "hamiltonian_realspace_ev", "overlap_realspace"):
        tasks[name] = _quantum_weight(cfg, "w_band_hamiltonian")
    for name in ("epc_g_mev", "electron_linewidth_mev", "phonon_freq_mev"):
        tasks[name] = _quantum_weight(cfg, "w_epc")
    def enabled(key):
        label = key.removesuffix("_mae").removeprefix("optical_").removeprefix("selection_").removesuffix("_spectrum")
        value = tasks.get(label, getattr(cfg, "w_"+label, None))
        return value is not None and float(value)>0.
    return {k: v for k,v in terms.items() if enabled(k)}


MAE_PLOT_COLORS: Tuple[str, ...] = (
    "#3167e3", "#e4872b", "#159570", "#7a5af8", "#d14f69",
    "#70859f", "#b7791f", "#00838f", "#9c4dcc", "#4f772d",
    "#c2416c", "#526d82", "#ad5d17", "#177e89", "#6b5b95",
    "#2f855a", "#b83280", "#5c6ac4", "#9f580a", "#287271",
)
MAE_STAGE_LINESTYLES: Tuple[str, ...] = ("-", "--", "-.", ":")


class _RegressionPairReservoir:
    """Bound actual/predicted scatter storage without biasing metric values."""

    def __init__(self, max_points: int, seed: int) -> None:
        self.max_points = max(1, int(max_points))
        self._rng = np.random.default_rng(int(seed))
        self.actual = np.empty((0,), dtype=np.float64)
        self.predicted = np.empty((0,), dtype=np.float64)
        self._priority = np.empty((0,), dtype=np.float64)

    def add(self, actual: Any, predicted: Any) -> None:
        actual_values = np.asarray(actual, dtype=np.float64).reshape(-1)
        predicted_values = np.asarray(predicted, dtype=np.float64).reshape(-1)
        if actual_values.size != predicted_values.size:
            raise ValueError("Regression actual/predicted arrays have different sizes")
        finite = np.isfinite(actual_values) & np.isfinite(predicted_values)
        if not bool(np.any(finite)):
            return
        actual_values = actual_values[finite]
        predicted_values = predicted_values[finite]
        priorities = self._rng.random(actual_values.size)
        combined_actual = np.concatenate((self.actual, actual_values))
        combined_predicted = np.concatenate((self.predicted, predicted_values))
        combined_priority = np.concatenate((self._priority, priorities))
        if combined_priority.size > self.max_points:
            keep = np.argpartition(
                combined_priority, -self.max_points
            )[-self.max_points:]
            keep = keep[np.argsort(combined_priority[keep], kind="stable")]
            combined_actual = combined_actual[keep]
            combined_predicted = combined_predicted[keep]
            combined_priority = combined_priority[keep]
        self.actual = combined_actual
        self.predicted = combined_predicted
        self._priority = combined_priority


REGRESSION_PLOT_DATA_SCHEMA = "e3mu-regression-plot-v1"


def _write_regression_plot_data(
    path: Path,
    *,
    epoch: int,
    training_mode: str,
    metric_names: Sequence[str],
    pairs: Dict[str, _RegressionPairReservoir],
    mae_values: Dict[str, float],
) -> None:
    """Persist bounded scatter samples for GUI filtering and epoch replay."""
    selected = [str(name) for name in metric_names if str(name) in pairs]
    payload: Dict[str, Any] = {
        "schema": np.asarray(REGRESSION_PLOT_DATA_SCHEMA),
        "epoch": np.asarray(int(epoch), dtype=np.int64),
        "training_mode": np.asarray(str(training_mode)),
        "metric_names": np.asarray(selected, dtype=np.str_),
        "metric_units": np.asarray(
            [VALIDATION_METRIC_UNITS.get(name, "native unit") for name in selected],
            dtype=np.str_,
        ),
        "mae_values": np.asarray(
            [float(mae_values.get(name, float("nan"))) for name in selected],
            dtype=np.float64,
        ),
    }
    for index, name in enumerate(selected):
        reservoir = pairs[name]
        payload[f"actual_{index:03d}"] = np.asarray(
            reservoir.actual, dtype=np.float32
        )
        payload[f"predicted_{index:03d}"] = np.asarray(
            reservoir.predicted, dtype=np.float32
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_regression_plot_data(path: Path) -> Dict[str, Any]:
    """Load one trusted, non-pickle regression replay artifact."""
    with np.load(Path(path), allow_pickle=False) as payload:
        schema = str(np.asarray(payload["schema"]).reshape(()).item())
        if schema != REGRESSION_PLOT_DATA_SCHEMA:
            raise ValueError(
                f"Unsupported regression plot schema {schema!r} in {path}"
            )
        names = [str(value) for value in np.asarray(payload["metric_names"]).tolist()]
        units = [str(value) for value in np.asarray(payload["metric_units"]).tolist()]
        mae_values = np.asarray(payload["mae_values"], dtype=np.float64).reshape(-1)
        if len(names) != len(units) or len(names) != int(mae_values.size):
            raise ValueError(f"Inconsistent regression metadata in {path}")
        metrics: Dict[str, Dict[str, Any]] = {}
        for index, (name, unit, mae) in enumerate(zip(names, units, mae_values)):
            actual = np.asarray(
                payload[f"actual_{index:03d}"], dtype=np.float64
            ).reshape(-1)
            predicted = np.asarray(
                payload[f"predicted_{index:03d}"], dtype=np.float64
            ).reshape(-1)
            if actual.size != predicted.size:
                raise ValueError(
                    f"Regression arrays for {name!r} have different sizes in {path}"
                )
            finite = np.isfinite(actual) & np.isfinite(predicted)
            metrics[name] = {
                "actual": actual[finite],
                "predicted": predicted[finite],
                "mae": float(mae),
                "unit": unit,
            }
        return {
            "schema": schema,
            "epoch": int(np.asarray(payload["epoch"]).reshape(()).item()),
            "training_mode": str(
                np.asarray(payload["training_mode"]).reshape(()).item()
            ),
            "metric_names": names,
            "metrics": metrics,
        }


def _draw_regression_replay_panel(
    axis: Any,
    *,
    metric_name: str,
    metric: Dict[str, Any],
    stage_label: str,
    color: str,
) -> None:
    """Draw one replayable actual-vs-predicted panel on an existing axis."""
    actual = np.asarray(metric.get("actual", ()), dtype=np.float64).reshape(-1)
    predicted = np.asarray(
        metric.get("predicted", ()), dtype=np.float64
    ).reshape(-1)
    unit = str(metric.get("unit") or VALIDATION_METRIC_UNITS.get(
        metric_name, "native unit"
    ))
    mae = float(metric.get("mae", float("nan")))
    label = VALIDATION_METRIC_LABELS.get(
        metric_name, f"{metric_name.replace('_', ' ')}-MAE"
    )
    if actual.size and predicted.size:
        lo = float(min(np.min(actual), np.min(predicted)))
        hi = float(max(np.max(actual), np.max(predicted)))
        if not math.isfinite(lo) or not math.isfinite(hi):
            lo, hi = -1.0, 1.0
        elif hi <= lo:
            padding = max(1e-6, abs(lo) * 0.05 + 1e-6)
            lo, hi = lo - padding, hi + padding
        else:
            padding = 0.03 * (hi - lo)
            lo, hi = lo - padding, hi + padding
        axis.scatter(
            actual, predicted, s=7.0, alpha=0.36,
            color=color, edgecolors="none",
        )
        axis.plot([lo, hi], [lo, hi], "--", color="#26222B", linewidth=1.0)
        axis.set_xlim(lo, hi)
        axis.set_ylim(lo, hi)
    else:
        axis.text(
            0.5, 0.5, "No validation pairs",
            ha="center", va="center", transform=axis.transAxes,
        )
    display_unit = unit.replace("angstrom", "Å")
    mae_text = (
        f"{mae:.4g} {display_unit}" if math.isfinite(mae) else "n/a"
    )
    metric_title = re.sub(r"[- ]MAE$", "", label)
    title_lines = [textwrap.fill(stage_label, width=27)]
    metric_line = f"{metric_title}-MAE = {mae_text}"
    if len(metric_line) <= 30:
        title_lines.append(metric_line)
    else:
        title_lines.extend((
            textwrap.fill(metric_title, width=23),
            f"MAE = {mae_text}",
        ))
    axis.set_title(
        "\n".join(title_lines),
        loc="left", fontsize=8, fontweight="bold", pad=4,
    )
    # The metric is already named in the two-line title. Keeping the axis labels
    # compact leaves enough room for a stable three-column GUI layout.
    axis.set_xlabel(f"Actual [{display_unit}]", fontsize=8)
    axis.set_ylabel(f"Predicted [{display_unit}]", fontsize=8)
    axis.tick_params(labelsize=7)
    axis.grid(True, color="#E9E3ED", linewidth=0.7, alpha=0.85)
    try:
        axis.set_aspect("equal", adjustable="box")
    except Exception:
        pass


def _event_core_mae(event: Dict[str, Any]) -> Dict[str, float]:
    values = dict(event.get("core_mae", {}))
    fallback = {
        "energy": event.get("energy_mae"),
        "forces": event.get("force_mae"),
        "stress": event.get("stress_mae"),
    }
    for name, value in fallback.items():
        if name not in values and value is not None:
            values[name] = value
    return {
        str(name): float(value)
        for name, value in values.items()
        if value is not None and math.isfinite(float(value))
    }


def _event_response_mae(event: Dict[str, Any]) -> Dict[str, float]:
    raw = event.get("response_mae")
    values = dict(raw) if isinstance(raw, dict) else {
        name: value
        for name, value in dict(event.get("multitask_mae", {})).items()
        if name in RESPONSE_VALIDATION_TARGETS
    }
    return {
        str(name): float(value)
        for name, value in values.items()
        if value is not None and math.isfinite(float(value))
    }


def _event_all_mae(event: Dict[str, Any]) -> Dict[str, float]:
    """Return every validation MAE carried by one progress event."""
    values = _event_core_mae(event)
    values.update(_event_response_mae(event))
    values.update({name: float(value) for name, value in event.get("multitask_mae", {}).items()
                   if value is not None and math.isfinite(float(value))})
    return {name: value for name, value in values.items() if not _is_diagnostic_metric(name)}


def _ordered_mae_metric_names(names: Iterable[str]) -> List[str]:
    """Keep physical metric order stable across epochs, stages, and UIs."""
    available = {str(name) for name in names}
    preferred = CORE_VALIDATION_TARGETS + _DIMENSIONAL_STRESS_TARGETS + RESPONSE_VALIDATION_TARGETS
    ordered = [name for name in preferred if name in available]
    ordered.extend(sorted(available.difference(ordered)))
    return ordered


def _ordered_plottable_mae_metric_names(names: Iterable[str]) -> List[str]:
    """Return validation metrics intended for user-facing plots."""
    return [
        name for name in _ordered_mae_metric_names(names)
        if not _is_diagnostic_metric(name)
    ]


def _mae_metric_legend_label(name: str, unit: Optional[str] = None) -> str:
    label = VALIDATION_METRIC_LABELS.get(
        str(name), f"{str(name).removesuffix('_mae').replace('_', ' ')}-MAE"
    )
    resolved_unit = str(
        unit or VALIDATION_METRIC_UNITS.get(str(name), "")
    ).strip()
    return f"{label} [{resolved_unit}]" if resolved_unit else label


def _set_combined_mae_axis_scale(axis: Any, values: Iterable[float]) -> str:
    """Select a readable scale without changing any reported MAE value."""
    finite = np.asarray(
        [float(value) for value in values if math.isfinite(float(value))],
        dtype=float,
    )
    if finite.size == 0:
        return "linear"
    positive = finite[finite > 0.0]
    if positive.size == 0:
        return "linear"
    dynamic_range = float(np.max(positive) / max(np.min(positive), 1e-300))
    if dynamic_range < 20.0:
        return "linear"
    if bool(np.any(finite <= 0.0)):
        axis.set_yscale(
            "symlog", linthresh=max(float(np.min(positive)) * 0.1, 1e-12)
        )
        return "symlog"
    axis.set_yscale("log")
    return "log"


def _automatic_panel_grid(
    panel_count: int, *, max_columns: int = 4
) -> Tuple[int, int]:
    """Choose a compact grid while keeping the overall figure landscape-like."""
    count = max(0, int(panel_count))
    if count == 0:
        return 0, 0
    candidates: List[Tuple[float, int, int]] = []
    for columns in range(1, min(max(1, int(max_columns)), count) + 1):
        rows = int(math.ceil(count / columns))
        blanks = rows * columns - count
        aspect = columns / max(1.0, float(rows))
        score = 0.5 * blanks + abs(math.log(max(aspect, 1e-12) / 1.5))
        candidates.append((score, -columns, rows))
    _score, negative_columns, rows = min(candidates)
    return rows, -negative_columns


def _add_combined_mae_legends(
    axis: Any,
    metric_handles: Dict[str, Any],
    stage_labels: Sequence[str] = (),
    *,
    normalized: bool = False,
) -> float:
    """Add responsive figure-level legends and return required bottom margin."""
    if not metric_handles:
        return 0.0
    figure = axis.figure
    metric_labels = [
        (_M2D_TARGETS[name].title if normalized and name in _M2D_TARGETS else _mae_metric_legend_label(name))
        for name in metric_handles
    ]
    figure_width_px = max(320.0, float(figure.get_figwidth() * figure.dpi))
    figure_height_px = max(240.0, float(figure.get_figheight() * figure.dpi))

    def responsive_columns(labels: Sequence[str], maximum: int) -> int:
        if not labels:
            return 1
        longest = max(len(str(label)) for label in labels)
        # Matplotlib's 8 pt legend font averages roughly 5.5 px per character;
        # reserve additional space for the line handle and column padding.
        column_width_px = min(390.0, max(145.0, 5.5 * longest + 52.0))
        return max(
            1,
            min(int(maximum), len(labels), int(figure_width_px // column_width_px)),
        )

    def add_measured_legend(
        handles: Sequence[Any],
        labels: Sequence[str],
        *,
        columns: int,
        bottom_fraction: float,
        title: str,
    ) -> Tuple[Any, Any, int]:
        selected_columns = max(1, int(columns))
        while True:
            legend = figure.legend(
                list(handles),
                list(labels),
                loc="lower center",
                bbox_to_anchor=(0.5, float(bottom_fraction)),
                ncol=selected_columns,
                fontsize=8,
                frameon=False,
                title=title,
                title_fontsize=8,
            )
            figure.canvas.draw()
            bounds = legend.get_window_extent(
                renderer=figure.canvas.get_renderer()
            )
            if (
                selected_columns <= 1
                or (bounds.x0 >= 4.0 and bounds.x1 <= figure_width_px - 4.0)
            ):
                return legend, bounds, selected_columns
            legend.remove()
            selected_columns -= 1

    metric_legend, metric_bounds, _metric_columns = add_measured_legend(
        list(metric_handles.values()),
        metric_labels,
        columns=responsive_columns(metric_labels, 4),
        bottom_fraction=0.012,
        title="Validation metrics",
    )
    unique_stages = list(dict.fromkeys(str(label) for label in stage_labels))
    top_px = float(metric_bounds.y1)
    if len(unique_stages) > 1:
        from matplotlib.lines import Line2D

        stage_handles = [
            Line2D(
                [0], [0], color="#596273", linewidth=1.8,
                linestyle=MAE_STAGE_LINESTYLES[index % len(MAE_STAGE_LINESTYLES)],
            )
            for index, _label in enumerate(unique_stages)
        ]
        stage_legend, stage_bounds, _stage_columns = add_measured_legend(
            stage_handles,
            unique_stages,
            columns=responsive_columns(unique_stages, 4),
            bottom_fraction=(float(metric_bounds.y1) + 7.0) / figure_height_px,
            title="Training stage (line style)",
        )
        top_px = max(top_px, float(stage_bounds.y1))
    # Keep the legend artists in the exported bounding box. The returned margin
    # places every axis above their measured top edge plus a small visual gap.
    metric_legend.set_in_layout(True)
    if len(unique_stages) > 1:
        stage_legend.set_in_layout(True)
    return min(0.68, max(0.14, (top_px + 9.0) / figure_height_px))


def _metric_event_summary(event: Dict[str, Any]) -> str:
    units = dict(event.get("metric_units", {}))
    if event.get("native"):
        metrics = dict(event.get("multitask_mae", {}))
        objective = f"Training objective {float(event.get('training_objective', float('nan'))):.4g}"
        return objective + " | " + ", ".join(
            f"{_M2D_TARGETS[name].title} {value:.4g} {_M2D_TARGETS[name].unit}"
            for name, value in metrics.items() if name in _M2D_TARGETS and not _is_diagnostic_metric(name))
    metrics = _event_all_mae(event)
    metrics.update({name: value for name, value in event.get("multitask_mae", {}).items()
                    if name in _GAP_REPORT_ONLY})
    core = {name: metrics[name] for name in CORE_VALIDATION_TARGETS + _DIMENSIONAL_STRESS_TARGETS
            if name in metrics}
    visible_response = {name: value for name, value in metrics.items() if name not in core}
    sections: List[str] = []
    if core:
        sections.append("Base: " + ", ".join(
            f"{VALIDATION_METRIC_LABELS.get(name, name)} {value:.4g} "
            f"{units.get(name, VALIDATION_METRIC_UNITS.get(name, ''))}"
            for name, value in core.items()
        ))
    if visible_response:
        sections.append("Response: " + ", ".join(
            f"{name} {value:.4g} "
            f"{units.get(name, VALIDATION_METRIC_UNITS.get(name, ''))}"
            for name, value in sorted(visible_response.items())
        ))
    return " | ".join(sections)


def _hdf5_available_validation_labels(
    plan: HDF5StreamPlan, indices: Sequence[int]
) -> set[str]:
    """Return labels with at least one active record in a selected split."""
    selected = np.asarray(indices, dtype=np.int64)
    if selected.size == 0:
        return set()
    return {
        str(name)
        for name, mask in plan.label_masks.items()
        if np.any(np.asarray(mask, dtype=np.bool_)[selected])
    }


def _supported_response_validation_targets(model_cfg: ModelConfig) -> set[str]:
    """Return response observables produced by the selected physical model."""
    supported = {
        "total_charge", "dipole", "polarizability", "charges", "atomic_dipoles",
        "atomic_polarizability", "bec", "piezoelectric", *_SPECTRUM_RANK_KEYS, *_QUANTUM_LABELS,
    }
    if bool(getattr(model_cfg, "enable_d4", False)):
        supported.add("c6")
    if bool(getattr(model_cfg, "enable_spin", False)):
        supported.update({
            "magnetoelastic_stress", "magnetic_moments", "effective_field",
            "J_effective", "Di", "Di_effective",
        })
        if bool(getattr(model_cfg, "enable_dmi", False)):
            supported.add("DMI_effective")
    if bool(getattr(model_cfg, "enable_waloss", False)):
        supported.update({"orbital_energies", "orbital_couplings"})
    return supported


def _stage_default_validation_targets(
    mode: str,
    model_cfg: ModelConfig,
    available_labels: Iterable[str],
) -> Tuple[str, ...]:
    """Build a stable, stage-aware metric contract from available labels."""
    selected_mode = str(mode or "joint").strip().lower()
    available = {str(name) for name in available_labels}
    available.update(k for k in _SPECTRUM_RANK_KEYS if k.removesuffix("_mae") in available)
    requested: set[str] = set()
    if selected_mode in {"base", "joint"}:
        requested.update(CORE_VALIDATION_TARGETS)
        requested.update(_DIMENSIONAL_STRESS_TARGETS)
    if selected_mode in {"response", "joint"}:
        requested.update(_supported_response_validation_targets(model_cfg))
    waloss_available = set(HDF5_WAVEFUNCTION_LABELS) <= available
    if "magnetoelastic_stress" in requested and "reference_spins" not in available:
        requested.discard("magnetoelastic_stress")
    return tuple(
        name
        for name in (CORE_VALIDATION_TARGETS + _DIMENSIONAL_STRESS_TARGETS
                     + RESPONSE_VALIDATION_TARGETS)
        if name in requested
        and (
            name in available
            or (name in {"orbital_energies", "orbital_couplings"} and waloss_available)
        )
    )
