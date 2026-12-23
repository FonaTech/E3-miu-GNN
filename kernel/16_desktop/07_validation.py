

GUI_DEFAULTS = {
    "dataset": "",
    "static_data": "",
    "response_data": "",
    "base_ckpt": "",
    "out_ckpt": "model.pt",
    "device": "auto",
    "cpu_threads": "auto",
    "dtype": "float32",
    "epochs": "50",
    "batch_size": "4",
    "lr": "1e-3",
    "lr_scheduler": "warmup-cosine",
    "r_max": "5.0",
    "num_channels": "64",
    "num_interactions": "2",
    "num_radial_basis": "8",
    "field_scale": "1.0",
    "val_fraction": "0.1",
    "seed": "0",
    "export_sevennet": True,
    "save_epoch_artifacts": True,
    "save_epoch_plots": True,
    "stream_hdf5": True,
    "cache_neighbor_graphs": True,
    "joint_stages": "2",
    "warmup_epochs": "3",
    **{key: str(_train_config_default(key)) for key in (*_OPTICAL_TRAIN_FIELDS, *_ELASTIC_TRAIN_FIELDS)},
    "shg_energy_reference": "ipa",
    **{name:ModelConfig.__dataclass_fields__[name].default for name in _CLOSURE_MODEL_FIELDS},
    **{name:_train_config_default(name) for name in _CLOSURE_TRAIN_FIELDS},
    "independent_ipa": "auto",
    "optical_delta_mode": "residual",
    "optical_position_fit": "",
    "validation_task_scope": "observed",
    **{name: ModelConfig.__dataclass_fields__[name].default for name in _IPA_MODEL_FIELDS},
    "lr_ground": "",
    "lr_response_scale": "0.20",
    "w_dipole_final": "0.0",
    "w_alpha_final": "0.0",
    "w_energy": "1.0",
    "w_forces": str(_train_config_default("w_forces")),
    "w_stress": str(_train_config_default("w_stress")),
    "w_piezoelectric": "0.0",
    "w_magnetoelastic": "0.0",
    "force_loss": str(_train_config_default("force_loss")),
    "force_huber_delta": str(_train_config_default("force_huber_delta")),
    "stress_loss": str(_train_config_default("stress_loss")),
    "stress_huber_delta": str(_train_config_default("stress_huber_delta")),
    "energy_huber_delta": "0.0",
    "weight_decay": str(TrainConfig.__dataclass_fields__["weight_decay"].default),
    "ema_decay": str(TrainConfig.__dataclass_fields__["ema_decay"].default),
    "force_residual_scale": "1.0",
    "stress_residual_scale": "1.0",
    "fit_energy_reference_offsets": _train_config_default("fit_energy_reference_offsets"),
    "balance_force_stress_batches": _train_config_default("balance_force_stress_batches"),
    "w_dipole": "0.0",
    "w_polarizability": "0.0",
    "w_charges": "0.0",
    "w_atomic_dipoles": "0.0",
    "w_atomic_polarizability": "0.0",
    "w_c6": "0.0",
    "w_bec": "0.0",
    "w_bec_sum_rule": "0.0",
    "w_coupling_consistency": "0.0",
    "label_aware_coupling": True,
    "w_magnetic_moments": "0.0",
    "w_effective_field": "0.0",
    "w_j": "0.0",
    "w_di": "0.0",
    "w_dmi": "0.0",
    "w_waloss": "0.0",
    "waloss_diagonal_weight": "1.0",
    "waloss_off_diagonal_weight": "1.0",
    "e3mu_use_parity": True,
    "e3mu_use_l3": False,
    "rbf_type": "gaussian",
    "enable_continuous_chem": False,
    "chem_max_z": "96",
    "chem_aug_prob": "0.0",
    "chem_aug_noise_std": "0.0",
    "chem_aug_mix_max": "0.0",
    "enable_qeq": False,
    "enable_pme": False,
    "enable_deq": False,
    "enable_d4": False,
    "enable_spin": False,
    "enable_film": False,
    "enable_dmi": False,
    "enable_waloss": False,
    "waloss_dim": "0",
    "qeq_smearing": "0.35",
    "qeq_hardness_min": "0.25",
    "qeq_molecular_hardness_min": str(ModelConfig.qeq_molecular_hardness_min),
    "deq_permanent_interactions": ModelConfig.deq_permanent_interactions,
    "qeq_gaussian_molecular": ModelConfig.qeq_gaussian_molecular,
    "film_zero_field": ModelConfig.film_zero_field,
    "qeq_pme_smearing": "1.0",
    "qeq_pme_lr_wavelength": "0.8",
    "qeq_stability_floor": "0.1",
    "deq_max_iter": "50",
    "deq_tol": "1e-6",
    "deq_damping": "0.5",
    "deq_alpha_max": "100.0",
    "d4_functional": "pbe",
    "spin_cutoff": "5.0",
    "coupling_iterations": "2",
    "coupling_tol": "1e-5",
    "auto_level": "0: Disabled",
    "auto_trials": "20",
    "auto_budget_screen": True,
    "auto_trial_epochs": "10",
    "auto_subset": "1",
    "live_plot": "Regression",
    "w_stress_sheet": str(_train_config_default("w_stress_sheet")),
    "w_stress_wire": str(_train_config_default("w_stress_wire")),
    "sheet_stress_huber_delta": str(_train_config_default("sheet_stress_huber_delta")),
    "wire_stress_huber_delta": str(_train_config_default("wire_stress_huber_delta")),
    "w_ipa": "0",
    "w_rpa": "0.5",
    "w_bse": "0.5",
    "w_shg": "0.5",
    "w_alpha_static": "1.0",
    "w_static_polarizability_reduced": "1.0",
    **{key: str(_train_config_default(key)) for key in _GAP_LOSS_FIELDS},
    "w_optical_prior": "",
    "gap_threshold_mode": _train_config_default("gap_threshold_mode"),
    "gap_fixed_threshold": str(_train_config_default("gap_fixed_threshold")),
    "w_ionic_dielectric": "0.5",
    "w_relaxed_dielectric": "0.5",
    "w_stiffness_sheet": "0.001",
    "w_exciton_binding": "1.0",
    "w_binding_energy_areal": "0.5",
    "active_sockets": "",
    "training_stage": "joint",
    "auto_pad_2d_vacuum": False,
    "vacuum_padding_angstrom": "20.0",
    "mixed2d_include_unsafe_train": False,
    "mixed2d_baseline": False,
    "mixed2d_prototype_holdout": False,
    "mixed2d_joint_mass_rows": "",
    "optics_poles": "16",
    "qeq_ew3dc": True,
    # Socket-specific controls from SocketUISpec
    "polarizability_unit": "angstrom3",
    "q_grid": "1",
    "k_path": "1",
}


@dataclass(frozen=True)
class GUINumericRule:
    """Strict action-time rule paired with a permissive live Qt editor."""

    kind: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True


def _int_rule(
    minimum: Optional[int] = None, maximum: Optional[int] = None
) -> GUINumericRule:
    return GUINumericRule("int", minimum, maximum)


def _float_rule(
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    *,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> GUINumericRule:
    return GUINumericRule(
        "float", minimum, maximum, minimum_inclusive, maximum_inclusive
    )


# QLineEdit validators prevent accidental suffixes such as ``48s``. These
# rules are also checked independently before an action, because setText(),
# imported JSON, and old defaults can bypass a Qt validator.
GUI_NUMERIC_RULES: Dict[str, GUINumericRule] = {
    "ionic_soft_thz2": _float_rule(0.,minimum_inclusive=False),
    "k_path": _int_rule(1, 4096), "q_grid": _int_rule(1, 64),
    "pes_moment_cutoff": _float_rule(0.),
    **{name: _float_rule(0., minimum_inclusive=False) for name in ("band_cutoff", "epc_ewald", "epc_wire_radius")},
    **{name: _float_rule(0.) for name in _QUANTUM_TRAIN_FIELDS if name not in _OPTICAL_TUNING_FLAGS},
    **{name: _float_rule(0.,v[1]) for name,v in _OPTICAL_TUNING.items()
       if name not in _OPTICAL_TUNING_FLAGS},
    **{name: (_int_rule(0,_OPTICAL_TUNING[name][1])if name in _OPTICAL_TUNING else _int_rule(0))
       for name in _QUANTUM_INTEGER_FIELDS},
    "ipa_pretrain_rpa_ev": _float_rule(.01),
    "ipa_pretrain_shg_ev": _float_rule(.01),
    "ionic_anchor_interval": _int_rule(1),
    "epochs": _int_rule(1),
    "batch_size": _int_rule(1),
    "lr": _float_rule(0.0, minimum_inclusive=False),
    "force_huber_delta": _float_rule(0.0, minimum_inclusive=False),
    "stress_huber_delta": _float_rule(0.0, minimum_inclusive=False),
    "energy_huber_delta": _float_rule(0.0),
    "weight_decay": _float_rule(0.0),
    "ema_decay": _float_rule(0.0, 1.0, maximum_inclusive=False),
    "force_residual_scale": _float_rule(0.0, minimum_inclusive=False),
    "stress_residual_scale": _float_rule(0.0, minimum_inclusive=False),
    "r_max": _float_rule(0.0, minimum_inclusive=False),
    "num_channels": _int_rule(1),
    "num_interactions": _int_rule(1),
    "num_radial_basis": _int_rule(1),
    "field_scale": _float_rule(0.0),
    "val_fraction": _float_rule(
        0.0, 1.0, minimum_inclusive=False, maximum_inclusive=False
    ),
    "seed": _int_rule(0),
    "joint_stages": _int_rule(1),
    "warmup_epochs": _int_rule(0),
    "w_elastic_consistency": _float_rule(0.),
    "w_dynamical_matrix": _float_rule(0.),
    "w_phonon_trace": _float_rule(0.),
    "dynamical_sample_fraction": _float_rule(0., 1., minimum_inclusive=False),
    "dynamical_probes": _int_rule(0),
    "elastic_validation_samples": _int_rule(0),
    "elastic_consistency_interval": _int_rule(1),
    "elastic_sample_fraction": _float_rule(0., 1., minimum_inclusive=False),
    "elastic_consistency_warmup_epochs": _int_rule(0),
    "elastic_consistency_ramp_epochs": _int_rule(1),
    "elastic_strain_step": _float_rule(0., .05, minimum_inclusive=False),
    "elastic_relax_max_atoms": _int_rule(1),
    "elastic_cg_max_iter": _int_rule(1),
    "elastic_time_budget": _float_rule(0.),
    "elastic_relax_radius": _float_rule(0.),
    "elastic_cg_rtol": _float_rule(0., 1., minimum_inclusive=False, maximum_inclusive=False),
    "joint_lr_ground_scale": _float_rule(0.), "lr_ground": _float_rule(0.),
    "spectral_peak_loss_weight": _float_rule(0.), "optical_sample_loss_cap": _float_rule(),
    "shg_resolution": _float_rule(0., 1.),
    "w_optical_ipa_pretrain": _float_rule(0.), "optical_k_grid": _int_rule(1, 64),
    "optical_band_window_ev": _float_rule(0., minimum_inclusive=False),
    "optical_eta_ipa_ev": _float_rule(1.e-5),
    "optical_pair_span_ev": _float_rule(1.e-6),
    "bse_resonant_eta_ev": _float_rule(-1.),
    "joint_pes_anchor_multiplier": _float_rule(0., minimum_inclusive=False),
    "lr_response_scale": _float_rule(0.0),
    "w_dipole_final": _float_rule(0.0),
    "w_alpha_final": _float_rule(0.0),
    "w_energy": _float_rule(0.0),
    "w_forces": _float_rule(0.0),
    "w_stress": _float_rule(0.0),
    "w_piezoelectric": _float_rule(0.0),
    "w_magnetoelastic": _float_rule(0.0),
    "w_dipole": _float_rule(0.0),
    "w_polarizability": _float_rule(0.0),
    "w_charges": _float_rule(0.0),
    "w_atomic_dipoles": _float_rule(0.0),
    "w_atomic_polarizability": _float_rule(0.0),
    "w_c6": _float_rule(0.0),
    "w_bec": _float_rule(0.0),
    "w_bec_sum_rule": _float_rule(0.0),
    "w_coupling_consistency": _float_rule(0.0),
    "w_magnetic_moments": _float_rule(0.0),
    "w_effective_field": _float_rule(0.0),
    "w_j": _float_rule(0.0),
    "w_di": _float_rule(0.0),
    "w_dmi": _float_rule(0.0),
    "w_waloss": _float_rule(0.0),
    "waloss_diagonal_weight": _float_rule(0.0),
    "waloss_off_diagonal_weight": _float_rule(0.0),
    "waloss_dim": _int_rule(0),
    "chem_max_z": _int_rule(1, 118),
    "chem_aug_prob": _float_rule(0.0, 1.0),
    "chem_aug_noise_std": _float_rule(0.0),
    "chem_aug_mix_max": _float_rule(0.0, 1.0),
    "qeq_smearing": _float_rule(0.0, minimum_inclusive=False),
    "qeq_hardness_min": _float_rule(0.0, minimum_inclusive=False),
    "qeq_molecular_hardness_min": _float_rule(0.0, minimum_inclusive=True),
    "qeq_pme_smearing": _float_rule(0.0, minimum_inclusive=False),
    "qeq_pme_lr_wavelength": _float_rule(0.0, minimum_inclusive=False),
    "qeq_stability_floor": _float_rule(0.0),
    "deq_max_iter": _int_rule(1),
    "deq_tol": _float_rule(0.0, minimum_inclusive=False),
    "deq_damping": _float_rule(0.0, minimum_inclusive=False),
    "deq_alpha_max": _float_rule(0.0, minimum_inclusive=False),
    "spin_cutoff": _float_rule(0.0, minimum_inclusive=False),
    "coupling_iterations": _int_rule(1),
    "coupling_tol": _float_rule(0.0, minimum_inclusive=False),
    "auto_trials": _int_rule(1),
    "auto_trial_epochs": _int_rule(1),
    "auto_subset": _float_rule(
        0.0, 100.0, minimum_inclusive=False, maximum_inclusive=True
    ),
    "sheet_stress_huber_delta": _float_rule(0.0, minimum_inclusive=False),
    "wire_stress_huber_delta": _float_rule(0.0, minimum_inclusive=False),
    "w_stress_sheet": _float_rule(0.0),
    "w_stress_wire": _float_rule(0.0),
    "w_ipa": _float_rule(0.0),
    "w_rpa": _float_rule(0.0),
    "w_bse": _float_rule(0.0),
    "w_shg": _float_rule(0.0),
    "w_alpha_static": _float_rule(0.0),
    "w_static_polarizability_reduced": _float_rule(0.0),
    **{key: _float_rule(0.0) for key in _GAP_LOSS_FIELDS},
    "gap_fixed_threshold": _float_rule(0.0, 1.0),
    "w_ionic_dielectric": _float_rule(0.0),
    "w_relaxed_dielectric": _float_rule(0.0),
    "w_stiffness_sheet": _float_rule(0.0),
    "w_exciton_binding": _float_rule(0.0),
    "w_binding_energy_areal": _float_rule(0.0),
    "vacuum_padding_angstrom": _float_rule(1.0, 200.0),
    "optics_poles": _int_rule(2, 64),
    "mixed2d_joint_mass_rows": _int_rule(-1),
}


def _parse_gui_numeric_value(
    name: str, value: Any, rule: Optional[GUINumericRule] = None
) -> Any:
    """Parse one GUI number exactly and reject empty, malformed, or non-finite input."""
    selected = rule or GUI_NUMERIC_RULES[name]
    if name == "bse_resonant_eta_ev":
        return _bse_eta(value)
    if name == "lr_ground" and (value is None or not str(value).strip()):
        return None
    text = str(value).strip()
    if not text:
        raise ValueError("a value is required")
    try:
        parsed: Any = int(text, 10) if selected.kind == "int" else float(text)
    except (TypeError, ValueError, OverflowError) as exc:
        expected = "an integer" if selected.kind == "int" else "a number"
        raise ValueError(f"expected {expected}, got {text!r}") from exc
    if isinstance(parsed, float) and not math.isfinite(parsed):
        raise ValueError("NaN and infinity are not allowed")
    if selected.minimum is not None:
        below = parsed < selected.minimum
        on_excluded_minimum = (
            not selected.minimum_inclusive and parsed == selected.minimum
        )
        if below or on_excluded_minimum:
            relation = ">=" if selected.minimum_inclusive else ">"
            raise ValueError(f"must be {relation} {selected.minimum:g}")
    if selected.maximum is not None:
        above = parsed > selected.maximum
        on_excluded_maximum = (
            not selected.maximum_inclusive and parsed == selected.maximum
        )
        if above or on_excluded_maximum:
            relation = "<=" if selected.maximum_inclusive else "<"
            raise ValueError(f"must be {relation} {selected.maximum:g}")
    return parsed


LEGACY_TK_VARIABLES = {
    **{key: f"var_{key}" for key in (*_QUANTUM_TRAIN_FIELDS,*_QUANTUM_MODEL_FIELDS,
                                      "optical_position_fit","optical_delta_mode","validation_task_scope")},
    "dataset": "var_dataset",
    "static_data": "var_static",
    "response_data": "var_response",
    "base_ckpt": "var_base_ckpt",
    "out_ckpt": "var_out_ckpt",
    "device": "var_device",
    "cpu_threads": "var_cpu_threads",
    "dtype": "var_dtype",
    "epochs": "var_epochs",
    "batch_size": "var_bs",
    "lr": "var_lr",
    "lr_scheduler": "var_lr_scheduler",
    "r_max": "var_rmax",
    "num_channels": "var_channels",
    "num_interactions": "var_interactions",
    "num_radial_basis": "var_num_radial_basis",
    "field_scale": "var_field_scale",
    "val_fraction": "var_val_fraction",
    "seed": "var_seed",
    "export_sevennet": "var_export_sevennet",
    "save_epoch_artifacts": "var_save_epoch_artifacts",
    "save_epoch_plots": "var_save_epoch_plots",
    "stream_hdf5": "var_stream_hdf5",
    "cache_neighbor_graphs": "var_cache_neighbor_graphs",
    "joint_stages": "var_joint_stages",
    "warmup_epochs": "var_warmup_epochs",
    **{key: f"var_{key}" for key in (*_OPTICAL_TRAIN_FIELDS, *_ELASTIC_TRAIN_FIELDS, "lr_ground", "shg_energy_reference")},
    "lr_response_scale": "var_lr_response_scale",
    "w_dipole_final": "var_w_dipole_final",
    "w_alpha_final": "var_w_alpha_final",
    "w_energy": "var_we",
    "w_forces": "var_wf",
    "w_stress": "var_ws",
    "w_piezoelectric": "var_w_piezoelectric",
    "w_magnetoelastic": "var_w_magnetoelastic",
    "force_loss": "var_force_loss",
    "force_huber_delta": "var_force_huber_delta",
    "fit_energy_reference_offsets": "var_fit_energy_reference_offsets",
    "balance_force_stress_batches": "var_balance_force_stress_batches",
    "stress_loss": "var_stress_loss",
    "stress_huber_delta": "var_stress_huber_delta",
    "w_dipole": "var_wmu",
    "w_polarizability": "var_walpha",
    "w_charges": "var_w_charges",
    "w_atomic_dipoles": "var_w_atomic_dipoles",
    "w_atomic_polarizability": "var_w_atomic_polarizability",
    "w_c6": "var_w_c6",
    "w_bec": "var_w_bec",
    "w_magnetic_moments": "var_w_magnetic_moments",
    "w_effective_field": "var_w_effective_field",
    "w_j": "var_w_j",
    "w_di": "var_w_di",
    "w_dmi": "var_w_dmi",
    "w_waloss": "var_w_waloss",
    "waloss_diagonal_weight": "var_waloss_diagonal_weight",
    "waloss_off_diagonal_weight": "var_waloss_off_diagonal_weight",
    "w_bec_sum_rule": "var_w_bec_sum_rule",
    "w_coupling_consistency": "var_w_coupling_consistency",
    "label_aware_coupling": "var_label_aware_coupling",
    "e3mu_use_parity": "var_e3mu_use_parity",
    "e3mu_use_l3": "var_e3mu_use_l3",
    "rbf_type": "var_rbf_type",
    "enable_continuous_chem": "var_enable_continuous_chem",
    "chem_max_z": "var_chem_max_z",
    "chem_aug_prob": "var_chem_aug_prob",
    "chem_aug_noise_std": "var_chem_aug_noise_std",
    "chem_aug_mix_max": "var_chem_aug_mix_max",
    "enable_qeq": "var_enable_qeq",
    "enable_pme": "var_enable_pme",
    "enable_deq": "var_enable_deq",
    "enable_d4": "var_enable_d4",
    "enable_spin": "var_enable_spin",
    "enable_film": "var_enable_film",
    "enable_dmi": "var_enable_dmi",
    "enable_waloss": "var_enable_waloss",
    "waloss_dim": "var_waloss_dim",
    "qeq_smearing": "var_qeq_smearing",
    "qeq_hardness_min": "var_qeq_hardness_min",
    "qeq_pme_smearing": "var_qeq_pme_smearing",
    "qeq_pme_lr_wavelength": "var_qeq_pme_lr_wavelength",
    "qeq_stability_floor": "var_qeq_stability_floor",
    "deq_max_iter": "var_deq_max_iter",
    "deq_tol": "var_deq_tol",
    "deq_damping": "var_deq_damping",
    "deq_alpha_max": "var_deq_alpha_max",
    "d4_functional": "var_d4_functional",
    "spin_cutoff": "var_spin_cutoff",
    "coupling_iterations": "var_coupling_iterations",
    "coupling_tol": "var_coupling_tol",
    "auto_level": "var_auto_level",
    "auto_trials": "var_auto_trials",
    "auto_trial_epochs": "var_auto_trial_epochs",
    "auto_subset": "var_auto_subset",
    "live_plot": "var_live_plot",
    # Map aliases for the supplementary losses to the shared field names.
    "w_ionic_dielectric": "var_w_ionic_dielectric",
    "w_relaxed_dielectric": "var_w_relaxed_dielectric",
    "w_stiffness_sheet": "var_w_stiffness_sheet",
    "w_exciton_binding": "var_w_exciton_binding",
    "w_binding_energy_areal": "var_w_binding_energy_areal",
    "w_ipa": "var_w_ipa",
    "w_rpa": "var_w_rpa",
    "w_bse": "var_w_bse",
    "w_shg": "var_w_shg",
    "w_alpha_static": "var_w_alpha_static",
    "w_static_polarizability_reduced": "var_w_static_polarizability_reduced",
    "w_optical_prior": "var_w_optical_prior",  # migration from old Tk presets
    **{key: f"var_{key}" for key in _GAP_LOSS_FIELDS + ("gap_threshold_mode", "gap_fixed_threshold")},
    "w_stress_sheet": "var_w_stress_sheet",
    "w_stress_wire": "var_w_stress_wire",
    "sheet_stress_huber_delta": "var_sheet_stress_huber_delta",
    "wire_stress_huber_delta": "var_wire_stress_huber_delta",
    "energy_huber_delta": "var_energy_huber_delta",
    "weight_decay": "var_weight_decay",
    "ema_decay": "var_ema_decay",
    "force_residual_scale": "var_force_residual_scale",
    "stress_residual_scale": "var_stress_residual_scale",
    "auto_pad_2d_vacuum": "var_auto_pad_2d_vacuum",
    "vacuum_padding_angstrom": "var_vacuum_padding_angstrom",
    "qeq_ew3dc": "var_qeq_ew3dc",
    "optics_poles": "var_optics_poles",
    "polarizability_unit": "var_polarizability_unit",
    "q_grid": "var_q_grid",
    "k_path": "var_k_path",
    "training_stage": "var_training_stage",
}


# Per-objective weights. The two final loss ramps are edited in Training.
_GUI_LOSS_FIELDS = (
    ("w_energy", "Energy"),
    ("w_forces", "Forces"),
    ("w_stress", "Stress"),
    ("w_stress_sheet", "Sheet stress"),
    ("w_stress_wire", "Wire stress"),
    ("w_stiffness_sheet", "Sheet stiffness"),
    ("w_binding_energy_areal", "Binding energy per area"),
    ("w_piezoelectric", "Piezoelectric"),
    ("w_magnetoelastic", "Magnetoelastic"),
    ("w_dipole", "Dipole"),
    ("w_polarizability", "Polarizability"),
    ("w_charges", "Charges"),
    ("w_atomic_dipoles", "Atomic dipoles"),
    ("w_atomic_polarizability", "Atomic polarizability"),
    ("w_c6", "C6"),
    ("w_bec", "BEC"),
    ("w_bec_sum_rule", "BEC sum rule"),
    ("w_coupling_consistency", "Coupling consistency"),
    ("w_magnetic_moments", "Magnetic moments"),
    ("w_effective_field", "Effective spin field"),
    ("w_j", "J effective"),
    ("w_di", "Di"),
    ("w_dmi", "DMI"),
    ("w_waloss", "Wavefunction alignment"),
    ("w_ipa", "IPA interband spectrum"),
    ("w_rpa", "RPA spectrum"),
    ("w_bse", "BSE spectrum"),
    ("w_shg", "Second harmonic spectrum"),
    ("w_alpha_static", "Static optical polarizability"),
    ("w_static_polarizability_reduced", "Reduced static polarizability"),
    ("w_gap_pos", "Positive band gap (linear and log1p)"),
    ("w_zero_gap", "Zero-gap / metal classification"),
    ("w_optical_onset_consistency", "Optical onset consistency"),
    ("w_ionic_dielectric", "Ionic dielectric"),
    ("w_relaxed_dielectric", "Relaxed dielectric"),
    ("w_exciton_binding", "Exciton binding energy"),
)
_ELASTIC_GUI_FIELDS = tuple(
    (key, PARAMETER_INFO[key].title,
     ("auto", "clamped", "relaxed") if key == "elastic_ion_mode" else None)
    for key in _ELASTIC_TRAIN_FIELDS
) + (("shg_energy_reference", "SHG energy reference", ("ipa", "bse")),)


def _elastic_gui_options(values):
    mode = str(values.get("elastic_ion_mode", "auto")).lower().strip()
    if mode not in ("auto", "clamped", "relaxed"):
        raise ValueError("Invalid elastic ion convention")
    return {"elastic_ion_mode": mode,
            **{key: _parse_gui_numeric_value(key, values.get(key, GUI_DEFAULTS[key]))
               for key in _ELASTIC_NUMERIC_FIELDS}}


_GUI_BASE_LOSSES = frozenset((
    "w_energy", "w_forces", "w_stress", "w_stress_sheet", "w_stress_wire",
    "w_stiffness_sheet", "w_binding_energy_areal",
))
_GUI_RESPONSE_OBJECTIVES = tuple(k for k, _ in _GUI_LOSS_FIELDS if k not in _GUI_BASE_LOSSES) + (
    "w_band_hamiltonian", "w_epc", "w_epc_gamma", "w_band_distillation",
    "w_optical_ipa_pretrain", "w_ionic_anchor",
)
_TK_SOCKET_ONLY_FIELDS = {
    "qeq_ew3dc", "optics_poles", "polarizability_unit", "auto_pad_2d_vacuum",
    "vacuum_padding_angstrom", "q_grid", "k_path",
}
_GUI_HUBER_CONTROLS = {
    "force_huber_delta": "force_loss",
    "stress_huber_delta": "stress_loss",
    "sheet_stress_huber_delta": "stress_loss",
    "wire_stress_huber_delta": "stress_loss",
}


def _gui_huber_status(key: str, values: Dict[str, Any]) -> Tuple[bool, str]:
    loss = _GUI_HUBER_CONTROLS.get(key)
    if loss is not None and str(values[loss]).lower() != "huber":
        return False, f"Used only when {loss.removesuffix('_loss')} loss is Huber."
    return True, ""


def _gui_optics_poles(value: Any) -> int:
    return _parse_gui_numeric_value("optics_poles", str(value), GUI_NUMERIC_RULES["optics_poles"])


AUTOSEARCH_TO_GUI = {
    "w_energy": "w_energy",
    "w_forces": "w_forces",
    "w_stress": "w_stress",
    "w_piezoelectric": "w_piezoelectric",
    "w_magnetoelastic": "w_magnetoelastic",
    "w_dipole": "w_dipole",
    "w_polarizability": "w_polarizability",
    "w_charges": "w_charges",
    "w_atomic_dipoles": "w_atomic_dipoles",
    "w_atomic_polarizability": "w_atomic_polarizability",
    "w_c6": "w_c6",
    "w_bec": "w_bec",
    "w_magnetic_moments": "w_magnetic_moments",
    "w_effective_field": "w_effective_field",
    "w_j": "w_j",
    "w_di": "w_di",
    "w_dmi": "w_dmi",
    "w_waloss": "w_waloss",
    "lr": "lr",
    "batch_size": "batch_size",
    "force_loss": "force_loss",
    "force_huber_delta": "force_huber_delta",
    "stress_loss": "stress_loss",
    "stress_huber_delta": "stress_huber_delta",
    "r_max": "r_max",
    "num_channels": "num_channels",
    "num_interactions": "num_interactions",
    "num_radial_basis": "num_radial_basis",
    "field_scale": "field_scale",
    "joint_stages": "joint_stages",
    "lr_ground_scale": "joint_lr_ground_scale",
    "lr_response_scale": "lr_response_scale",
    "warmup_epochs": "warmup_epochs",
    "w_dipole_final": "w_dipole_final",
    "w_alpha_final": "w_alpha_final",
    "rbf_type": "rbf_type",
    "qeq_smearing": "qeq_smearing",
    "qeq_hardness_min": "qeq_hardness_min",
    "qeq_pme_smearing": "qeq_pme_smearing",
    "qeq_pme_lr_wavelength": "qeq_pme_lr_wavelength",
    "qeq_stability_floor": "qeq_stability_floor",
    "deq_damping": "deq_damping",
    "deq_max_iter": "deq_max_iter",
    "deq_tol": "deq_tol",
    "deq_alpha_max": "deq_alpha_max",
    "d4_functional": "d4_functional",
    "spin_cutoff": "spin_cutoff",
    "coupling_iterations": "coupling_iterations",
    "coupling_tol": "coupling_tol",
    "chem_aug_prob": "chem_aug_prob",
    "chem_aug_noise_std": "chem_aug_noise_std",
    "chem_aug_mix_max": "chem_aug_mix_max",
}


PALETTE = {
    "background": "#F7F5FA",
    "surface": "#FFFDFE",
    "ink": "#302C3C",
    "muted": "#797386",
    "line": "#E9E3ED",
    "purple": "#8F7AC8",
    "purple_dark": "#6C5A9E",
    "lavender": "#EEE9F8",
    "mint": "#DFF2EA",
    "blue": "#E2EDF9",
    "peach": "#F9E7DD",
    "pink": "#F6E3EC",
    "yellow": "#F7EFD5",
    "danger": "#B6536A",
    "terminal": "#151421",
    # Socket state and group colours
    "badge_active": "#4CAF50",      # green for AUTO_ACTIVE
    "badge_optional": "#2196F3",    # blue for OPTIONAL_COMPAT
    "badge_unavailable": "#9E9E9E", # gray for UNAVAILABLE
    "badge_reserved": "#FF9800",    # orange for reserved sockets
    "badge_warning": "#F44336",     # red for warnings
    "tier1_bg": "#F3F0FF",          # light purple for Ground & Mechanics
    "tier2_bg": "#F0F7FF",          # light blue for Electrostatics & Optics
    "tier3_bg": "#FFF5F0",          # light peach for Spin, Coupling & Electronic
    "socket_card": "#FFFFFF",       # white for socket cards
    "socket_header": "#F8F6FF",     # very light purple for card headers
    "font_title": "13px/1.3 'Segoe UI', sans-serif",
    "font_body": "12px/1.4 'Segoe UI', sans-serif",
    "font_mono": "12px/1.3 'Consolas', monospace",
    "spacing_card": "12px",
    "spacing_control": "8px",
    "border_radius": "8px",
    "shadow_card": "0 2px 6px rgba(0,0,0,0.05)",
    "shadow_hover": "0 4px 12px rgba(0,0,0,0.08)",
}


def _human_count(value: int) -> str:
    number = float(value)
    if number >= 1_000_000:
        return f"{number / 1_000_000.0:.3g}M"
    if number >= 1_000:
        return f"{number / 1_000.0:.3g}K"
    return str(int(value))


class _SignalBus(QtCore.QObject):
    log = QtCore.pyqtSignal(str)
    event = QtCore.pyqtSignal(object)
    dataset_ready = QtCore.pyqtSignal(int, object, str)
    estimate_ready = QtCore.pyqtSignal(int, object, str)


class ModernSwitch(QtWidgets.QAbstractButton):
    """Compact animated switch rendered consistently on macOS and Linux."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(46, 26)
        self._position = 0.0
        self._animation = QtCore.QPropertyAnimation(self, b"position", self)
        self._animation.setDuration(135)
        self._animation.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    @QtCore.pyqtProperty(float)
    def position(self) -> float:
        return self._position

    @position.setter
    def position(self, value: float) -> None:
        self._position = float(value)
        self.update()

    def _animate(self, checked: bool) -> None:
        self._animation.stop()
        self._animation.setStartValue(self._position)
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        super().setChecked(checked)
        self._position = 1.0 if checked else 0.0
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect = QtCore.QRectF(1.0, 2.0, 44.0, 22.0)
        if not self.isEnabled():
            track = QtGui.QColor("#E5E0E8")
            knob = QtGui.QColor("#BEB8C4")
        elif self.isChecked():
            track = QtGui.QColor(PALETTE["purple"])
            knob = QtGui.QColor("#FFFFFF")
        else:
            track = QtGui.QColor("#DAD4DE")
            knob = QtGui.QColor("#FFFFFF")
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(rect, 11.0, 11.0)
        knob_x = 4.0 + self._position * 20.0
        painter.setBrush(knob)
        painter.drawEllipse(QtCore.QRectF(knob_x, 5.0, 16.0, 16.0))


class ToggleTile(QtWidgets.QFrame):
    """Rounded label and switch tile used for architecture choices."""

    toggled = QtCore.pyqtSignal(bool)

    def __init__(self, text: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._available = True
        self.setObjectName("toggleTile")
        self.setProperty("locked", False)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(13, 9, 10, 9)
        layout.setSpacing(8)
        self.label = QtWidgets.QLabel(text)
        self.label.setObjectName("toggleLabel")
        self.label.setWordWrap(True)
        self.switch = ModernSwitch()
        self.status_tag = QtWidgets.QLabel()
        self.status_tag.setObjectName("statusTag")
        self.status_tag.setFixedSize(9, 9)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.status_tag, 0)
        layout.addWidget(self.switch, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self.switch.toggled.connect(self.toggled)
        self.setStyleSheet(
            "QFrame#toggleTile { background-color: #FFFDFE; "
            "border: 1px solid #D6CDE0; border-radius: 14px; }"
            "QFrame#toggleTile:hover { background-color: #F4EFFB; "
            "border-color: #8F7AC8; }"
            "QLabel#toggleLabel { color: #3A3445; font-weight: 600; background: transparent; }"
            "QLabel#statusTag { background-color: #5AA47D; border-radius: 4px; }"
            "QFrame#toggleTile[locked=\"true\"] { background-color: #F8F5FA; border-color: #DDD6E2; }"
            "QFrame#toggleTile[locked=\"true\"] QLabel#toggleLabel { color: #7F7887; }"
        )

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if self.isEnabled() and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.switch.toggle()
        super().mouseReleaseEvent(event)

    def isChecked(self) -> bool:  # noqa: N802
        return self.switch.isChecked()

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        self.switch.setChecked(bool(checked))

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        self._available = bool(enabled)
        # Keep the tile hoverable so unavailable features still expose help.
        super().setEnabled(True)
        self.switch.setEnabled(self._available)
        self.setProperty("locked", not self._available)
        self.style().unpolish(self)
        self.style().polish(self)

    def isEnabled(self) -> bool:  # noqa: N802
        return self._available

    def set_status(self, status: str) -> None:
        colors = {
            "enabled": "#8F7AC8",
            "available": "#5AA47D",
            "unavailable": "#C8667C",
            "required": "#D5A43B",
        }
        normalized = status.lower()
        self.status_tag.setStyleSheet(
            f"background-color:{colors.get(normalized, colors['available'])}; "
            "border-radius:4px;"
        )
        self.status_tag.setAccessibleName(normalized.title())


class Card(QtWidgets.QFrame):
    """Styled PyQt6 framed section card used inside ``ModernE3MUGui``."""
    def __init__(
        self,
        title: str,
        subtitle: str,
        color: str,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.setStyleSheet(
            f"QFrame#card {{ background: {color}; border: 1px solid rgba(76,58,91,15); "
            "border-radius: 21px; }"
        )
        shadow = QtWidgets.QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24.0)
        shadow.setOffset(0.0, 5.0)
        shadow.setColor(QtGui.QColor(63, 45, 77, 24))
        self.setGraphicsEffect(shadow)
        self.body_layout = QtWidgets.QVBoxLayout(self)
        self.body_layout.setContentsMargins(18, 17, 18, 18)
        self.body_layout.setSpacing(11)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("cardTitle")
        heading.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #342F40; background: transparent;"
        )
        self.body_layout.addWidget(heading)
        if subtitle:
            detail = QtWidgets.QLabel(subtitle)
            detail.setObjectName("cardSubtitle")
            detail.setWordWrap(True)
            detail.setStyleSheet(
                "font-size: 11px; color: #777080; background: transparent;"
            )
            self.body_layout.addWidget(detail)


class OpaqueToolTip(QtWidgets.QFrame):
    """In-window tooltip that avoids the native translucent window shell."""

    def __init__(self, owner: QtWidgets.QWidget) -> None:
        # A child overlay has no native macOS tooltip frame or translucent
        # shadow. The whole visible surface is therefore painted by Qt CSS.
        super().__init__(owner)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setObjectName("opaqueToolTip")
        self.setStyleSheet(
            "QFrame#opaqueToolTip { background-color:#F4EFFB; border:2px solid #C5B4DC; "
            "border-radius:11px; } "
            "QLabel#opaqueToolTipText { color:#302C3C; background-color:#F4EFFB; "
            "border:none; padding:0; }"
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("opaqueToolTipText")
        self.label.setWordWrap(True)
        self.label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.label.setFixedWidth(390)
        layout.addWidget(self.label)
        self.hide()

    def show_html(self, html: str, global_position: QtCore.QPoint) -> None:
        self.label.setText(html)
        self.adjustSize()
        owner = self.parentWidget()
        point = owner.mapFromGlobal(global_position) + QtCore.QPoint(14, 18)
        bounds = owner.rect().adjusted(8, 8, -8, -8)
        max_x = max(bounds.left(), bounds.right() - self.width() + 1)
        max_y = max(bounds.top(), bounds.bottom() - self.height() + 1)
        point.setX(max(bounds.left(), min(point.x(), max_x)))
        point.setY(max(bounds.top(), min(point.y(), max_y)))
        self.move(point)
        self.show()
        self.raise_()


class ParameterToolTipFilter(QtCore.QObject):
    """PyQt6 event filter displaying contextual physics help tooltips on parameter widgets."""
    def __init__(self, owner: "ModernE3MUGui") -> None:
        super().__init__(owner)
        self.owner = owner
        self.popup = OpaqueToolTip(owner)

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802
        event_type = event.type()
        if event_type == QtCore.QEvent.Type.ToolTip:
            key = str(watched.property("parameterKey") or "")
            if not key and bool(watched.property("parameterTable")):
                table = watched.parentWidget()
                while table is not None and not isinstance(
                    table, QtWidgets.QTableWidget
                ):
                    table = table.parentWidget()
                item = table.itemAt(event.pos()) if table is not None else None
                if item is not None:
                    key = str(
                        item.data(QtCore.Qt.ItemDataRole.UserRole) or ""
                    )
            if key:
                global_position = event.globalPos()
                self.popup.show_html(self.owner._tooltip_html(key), global_position)
                return True
        elif event_type in (
            QtCore.QEvent.Type.Leave,
            QtCore.QEvent.Type.Hide,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QEvent.Type.Wheel,
        ):
            self.popup.hide()
        return False


class AutoResearchEditorDelegate(QtWidgets.QStyledItemDelegate):
    """Opaque, full-cell editor for Auto Research sampler specifications."""

    def createEditor(
        self,
        parent: QtWidgets.QWidget,
        _option: QtWidgets.QStyleOptionViewItem,
        _index: QtCore.QModelIndex,
    ) -> QtWidgets.QLineEdit:
        editor = QtWidgets.QLineEdit(parent)
        editor.setObjectName("autoResearchEditor")
        editor.setAutoFillBackground(True)
        editor.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        palette = editor.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#FFFDFE"))
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#FFFDFE"))
        palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#302C3C"))
        editor.setPalette(palette)
        editor.setStyleSheet(
            "QLineEdit#autoResearchEditor { background-color:#FFFDFE; color:#302C3C; "
            "border:2px solid #8F7AC8; border-radius:8px; padding:3px 8px; "
            "selection-background-color:#DCCFEC; }"
        )
        return editor

    def setEditorData(
        self, editor: QtWidgets.QLineEdit, index: QtCore.QModelIndex
    ) -> None:
        editor.setText(str(index.data(QtCore.Qt.ItemDataRole.EditRole) or ""))
        editor.selectAll()

    def setModelData(
        self,
        editor: QtWidgets.QLineEdit,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex,
    ) -> None:
        model.setData(index, editor.text(), QtCore.Qt.ItemDataRole.EditRole)

    def updateEditorGeometry(
        self,
        editor: QtWidgets.QLineEdit,
        option: QtWidgets.QStyleOptionViewItem,
        _index: QtCore.QModelIndex,
    ) -> None:
        editor.setGeometry(option.rect.adjusted(1, 1, -1, -1))
