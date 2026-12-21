

class AutoSearchEngine:
    """Sensitivity-aware Auto Research engine for mixed-granularity models.

    A single high-dimensional surrogate cannot identify independent effects
    from a handful of short, noisy mixed-physics training runs. This engine
    therefore uses a staged experimental design:

    1. establish a deterministic baseline;
    2. perturb one active parameter at a time against that unchanged baseline;
    3. combine only sensitivity-supported dimensions inside small physical
       groups and optimize each group locally; and
    4. repeat the winning candidate and baseline with a separate deterministic
       subset/initialization before allowing the GUI to apply it.

    Bayesian expected improvement is retained only inside those low-dimensional
    group refinements. It is never used as the sole evidence that a parameter
    mattered independently.
    """

    # Keep coupled quantities together during the conditional local phase. The
    # group order is intentionally physical rather than alphabetical: receptive
    # field / backbone choices are resolved before domain solvers whose signal
    # depends on those local features, and loss balance is tuned before cascade
    # scheduling.
    PARAMETER_GROUPS: Dict[str, Tuple[str, ...]] = {
        "backbone_optimizer": (
            "lr", "batch_size", "r_max", "num_channels", "num_interactions",
            "num_radial_basis", "field_scale", "force_loss", "force_huber_delta",
            "stress_loss", "stress_huber_delta",
        ),
        "objective_balance": (
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6",
            "w_bec", "w_magnetic_moments", "w_effective_field", "w_j", "w_di",
            "w_dmi", "w_waloss",
        ),
        "qeq_pme": (
            "qeq_smearing", "qeq_hardness_min", "qeq_pme_smearing",
            "qeq_pme_lr_wavelength", "qeq_stability_floor",
        ),
        "deq_polarization": ("deq_damping", "deq_max_iter", "deq_tol", "deq_alpha_max"),
        "d4_dispersion": ("d4_functional",),
        "spin": ("spin_cutoff",),
        "film_coupling": ("coupling_iterations",),
        "continuous_chemistry": (
            "chem_aug_prob", "chem_aug_noise_std", "chem_aug_mix_max",
        ),
        "joint_schedule": (
            "joint_stages", "lr_ground_scale", "lr_response_scale", "warmup_epochs",
            "w_dipole_final", "w_alpha_final",
        ),
        "architecture": (
            "e3mu_use_parity", "e3mu_use_l3", "rbf_type", "enable_continuous_chem",
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4", "enable_spin",
            "enable_film", "enable_dmi", "enable_waloss",
        ),
    }
    GROUP_ORDER: Tuple[str, ...] = tuple(PARAMETER_GROUPS)

    # Search space: param_name → (sampler_type, *args)
    SEARCH_SPACE: Dict[str, tuple] = {
        # ── Level 1: loss weights ─────────────────────────────────────────────
        # A real zero is a meaningful model-selection choice for every optional
        # objective. ``zero_log_uniform`` samples it explicitly instead of using
        # an invalid logarithmic interval with lower bound zero.
        "w_energy":               ("zero_log_uniform", 0.1,   10.0, 0.10),
        "w_forces":               ("zero_log_uniform", 1.0,   100.0, 0.10),
        "w_stress":               ("zero_log_uniform", 0.1,   100.0, 0.20),
        "w_piezoelectric":        ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_magnetoelastic":       ("zero_log_uniform", 0.1,   100.0, 0.20),
        "w_dipole":               ("zero_log_uniform", 0.001, 1.0, 0.20),
        "w_polarizability":       ("zero_log_uniform", 0.001, 1.0, 0.20),
        "w_charges":               ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_atomic_dipoles":        ("zero_log_uniform", 0.001, 1.0, 0.20),
        "w_atomic_polarizability": ("zero_log_uniform", 0.001, 1.0, 0.20),
        "w_c6":                    ("zero_log_uniform", 1e-6, 0.1, 0.20),
        "w_bec":                   ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_magnetic_moments":      ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_effective_field":       ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_j":                     ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_di":                    ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_dmi":                   ("zero_log_uniform", 0.001, 10.0, 0.20),
        "w_waloss":                ("zero_log_uniform", 0.001, 10.0, 0.20),
        # ── Level 2: training hyperparams ────────────────────────────────────
        "lr":                     ("log_uniform", 1e-4,  5e-3),
        "batch_size":             ("choice",      [2, 4, 8, 16]),
        "force_loss":             ("choice",      ["mse", "huber"]),
        "force_huber_delta":      ("log_uniform", 0.02, 1.0),
        "stress_loss":            ("choice",      ["mse", "huber"]),
        "stress_huber_delta":     ("log_uniform", 0.005, 0.2),
        "r_max":                  ("choice",      [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        "num_channels":           ("choice",      [32, 48, 64, 96, 128]),
        "num_interactions":       ("choice",      [1, 2, 3, 4]),
        "num_radial_basis":       ("choice",      [4, 6, 8, 12, 16]),
        "field_scale":            ("uniform",     0.5,   2.0),
        # ── Level 3: JFT cascade params ──────────────────────────────────────
        "joint_stages":           ("randint",     1,     4),
        "lr_ground_scale":        ("log_uniform", 0.01,  0.5),
        "lr_response_scale":      ("log_uniform", 0.05,  0.5),
        "warmup_epochs":          ("randint",     0,     10),
        "w_dipole_final":         ("log_uniform", 1e-4,  0.1),
        "w_alpha_final":          ("log_uniform", 1e-4,  0.1),
        # ── Level 4: architecture flags ───────────────────────────────────────
        "e3mu_use_parity":        ("bool",),
        "e3mu_use_l3":            ("bool",),
        "rbf_type":               ("choice",      ["gaussian", "trainable_gaussian", "bessel"]),
        "enable_continuous_chem": ("bool",),
        "enable_qeq":             ("bool",),
        "enable_pme":             ("bool",),
        "enable_deq":             ("bool",),
        "enable_d4":              ("bool",),
        "enable_spin":            ("bool",),
        "enable_film":            ("bool",),
        "enable_dmi":             ("bool",),
        "enable_waloss":          ("bool",),
        "qeq_smearing":           ("uniform", 0.15, 0.8),
        "qeq_hardness_min":       ("log_uniform", 0.05, 2.0),
        "qeq_pme_smearing":       ("uniform", 0.5, 2.0),
        "qeq_pme_lr_wavelength":  ("uniform", 0.4, 1.5),
        "qeq_stability_floor":    ("log_uniform", 0.01, 1.0),
        "deq_damping":            ("uniform", 0.1, 0.9),
        "deq_max_iter":           ("choice", [20, 35, 50, 75, 100]),
        "deq_tol":                ("log_uniform", 1e-7, 1e-4),
        "deq_alpha_max":          ("log_uniform", 10.0, 300.0),
        "d4_functional":          ("choice", ["pbe", "pbe0", "b3lyp"]),
        "spin_cutoff":            ("choice", [3.0, 4.0, 5.0]),
        "coupling_iterations":    ("randint", 1, 4),
        "chem_aug_prob":          ("choice", [0.0, 0.025, 0.05, 0.10, 0.20, 0.30]),
        "chem_aug_noise_std":     ("choice", [0.0, 0.005, 0.01, 0.025, 0.05, 0.10]),
        "chem_aug_mix_max":       ("choice", [0.0, 0.025, 0.05, 0.10, 0.20, 0.30]),
    }

    # Parameters searched at each level (cumulative)
    LEVEL_PARAMS: Dict[int, List[str]] = {
        1: [
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6",
            "w_bec", "w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss",
        ],
        2: [
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6",
            "w_bec", "w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss",
            "lr", "batch_size", "r_max", "num_channels",
            "num_interactions", "num_radial_basis", "field_scale",
            "force_loss", "force_huber_delta", "stress_loss", "stress_huber_delta",
        ],
        3: [
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6",
            "w_bec", "w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss",
            "lr", "batch_size", "r_max", "num_channels",
            "num_interactions", "num_radial_basis", "field_scale",
            "force_loss", "force_huber_delta", "stress_loss", "stress_huber_delta",
            "joint_stages", "lr_ground_scale", "lr_response_scale",
            "warmup_epochs", "w_dipole_final", "w_alpha_final",
        ],
        4: [
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability",
            "w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6",
            "w_bec", "w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss",
            "lr", "batch_size", "r_max", "num_channels",
            "num_interactions", "num_radial_basis", "field_scale",
            "force_loss", "force_huber_delta", "stress_loss", "stress_huber_delta",
            "joint_stages", "lr_ground_scale", "lr_response_scale",
            "warmup_epochs", "w_dipole_final", "w_alpha_final",
            "e3mu_use_parity", "e3mu_use_l3", "rbf_type", "enable_continuous_chem",
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4", "enable_spin",
            "enable_film", "enable_dmi", "enable_waloss", "qeq_smearing", "qeq_hardness_min",
            "qeq_pme_smearing", "qeq_pme_lr_wavelength", "qeq_stability_floor",
            "deq_damping", "deq_alpha_max",
            "d4_functional", "spin_cutoff", "coupling_iterations", "coupling_tol",
            "chem_aug_prob", "chem_aug_noise_std", "chem_aug_mix_max",
        ],
    }

    LOSS_PARAM_TO_ATTR: Dict[str, str] = {
        name: name for name in (
            "w_energy", "w_forces", "w_stress", "w_piezoelectric",
            "w_magnetoelastic", "w_dipole", "w_polarizability", "w_charges",
            "w_atomic_dipoles", "w_atomic_polarizability", "w_c6", "w_bec",
            "w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss",
        )
    }
    LOSS_PARAM_TO_TARGET: Dict[str, str] = {
        "w_energy": "energy",
        "w_forces": "forces",
        "w_stress": "stress",
        "w_ipa": "ipa_spectrum_mae", "w_rpa": "rpa_spectrum_mae", "w_bse": "bse_spectrum_mae", "w_shg": "shg_spectrum_mae",
        "w_stress_sheet": "stress_sheet",
        "w_stress_wire": "stress_wire",
        "w_ionic_dielectric": "ionic_polarizability_reduced",
        "w_relaxed_dielectric": "relaxed_polarizability_reduced",
        "w_stiffness_sheet": "stiffness_sheet",
        "w_exciton_binding": "exciton_binding",
        "w_binding_energy_areal": "binding_energy_areal",
        "w_piezoelectric": "piezoelectric",
        "w_magnetoelastic": "magnetoelastic_stress",
        "w_dipole": "dipole",
        "w_polarizability": "polarizability",
        "w_charges": "charges",
        "w_atomic_dipoles": "atomic_dipoles",
        "w_atomic_polarizability": "atomic_polarizability",
        "w_c6": "c6",
        "w_bec": "bec",
        "w_magnetic_moments": "magnetic_moments",
        "w_effective_field": "effective_field",
        "w_j": "J_effective",
        "w_di": "Di_effective",
        "w_dmi": "DMI_effective",
        "w_waloss": "orbital_energies",
    }

    @staticmethod
    def _positive_loss_sampler(name: str, spec: tuple) -> tuple:
        """Remove the explicit zero atom from a required loss dimension."""
        kind = str(spec[0])
        if kind == "zero_log_uniform":
            return ("log_uniform", float(spec[1]), float(spec[2]))
        if kind == "choice":
            values = [
                value for value in spec[1]
                if not isinstance(value, (int, float, np.integer, np.floating))
                or float(value) > 0.0
            ]
            if not values:
                raise ValueError(
                    f"Required Auto Research target {name!r} has no positive search values"
                )
            return ("choice", values)
        if kind == "uniform":
            low, high = float(spec[1]), float(spec[2])
            if high <= 0.0:
                raise ValueError(
                    f"Required Auto Research target {name!r} has no positive search interval"
                )
            return ("uniform", max(np.finfo(float).tiny, low), high)
        return spec

    @staticmethod
    def _target_label_names(target):
        if target in _SPECTRUM_RANK_KEYS:
            return (target, target.removesuffix("_mae"))
        return (target, "Di") if target == "Di_effective" else (target,)

    def _subset_diagnostics(self) -> Dict[str, Any]:
        """Choose a transparent minimum subset for chemistry/label coverage."""
        capability = dict(getattr(self.auto_cfg, "dataset_capability", {}) or {})
        try:
            structures = max(0, int(capability.get("structures", 0)))
        except (TypeError, ValueError, OverflowError):
            structures = 0
        if structures <= 0:
            requested = min(1.0, max(0.0, float(self.auto_cfg.subset_fraction)))
            return {
                "available": False,
                "requested_subset_fraction": requested,
                "effective_subset_fraction": requested,
                "adjusted": False,
                "warnings": [],
            }
        elements: set = set()
        for value in capability.get("elements", []):
            try:
                elements.add(int(value))
            except (TypeError, ValueError, OverflowError):
                continue
        requested_fraction = min(
            1.0, max(0.0, float(self.auto_cfg.subset_fraction))
        )
        validation_fraction = min(
            1.0, max(1e-6, float(self.base_cfg.val_fraction))
        )
        recommended_sampled = max(100, 5 * len(elements))
        recommended_validation = max(16, min(64, max(1, len(elements) // 2)))
        recommended_fraction = max(
            recommended_sampled / float(structures),
            recommended_validation / float(structures * validation_fraction),
        )
        labels = {
            str(name): max(0, int(count))
            for name, count in dict(capability.get("labels", {})).items()
        }
        minimum_required_labels = max(
            8,
            4 * max(
                1, int(getattr(self.auto_cfg, "min_validation_observations", 2))
            ),
        )
        required_label_fractions: Dict[str, float] = {}
        unavailable_required_targets: List[str] = []
        for target in self.required_targets:
            if target in {"orbital_energies", "orbital_couplings"}:
                label_count = min(
                    (labels.get(name, 0) for name in HDF5_WAVEFUNCTION_LABELS),
                    default=0,
                )
            else:
                aliases = self._target_label_names(target)
                label_count = max(
                    (labels.get(name, 0) for name in aliases), default=0
                )
            if label_count <= 0:
                unavailable_required_targets.append(target)
                continue
            required_label_fractions[target] = min(
                1.0,
                minimum_required_labels
                / float(label_count * validation_fraction),
            )
        if required_label_fractions:
            recommended_fraction = max(
                recommended_fraction, max(required_label_fractions.values())
            )
        recommended_fraction = min(1.0, recommended_fraction)
        auto_raise = bool(getattr(
            self.auto_cfg, "auto_raise_low_confidence_subset", True
        ))
        effective_fraction = (
            max(requested_fraction, recommended_fraction)
            if auto_raise else requested_fraction
        )
        sampled = max(1, int(math.ceil(structures * effective_fraction)))
        validation = max(1, int(round(sampled * validation_fraction)))
        adjusted = bool(effective_fraction > requested_fraction + 1e-12)
        warnings: List[str] = []
        if sampled < recommended_sampled:
            warnings.append(
                f"sampled structures {sampled} < recommended {recommended_sampled} "
                f"for {len(elements)} elements"
            )
        if validation < recommended_validation:
            warnings.append(
                f"estimated validation structures {validation} < recommended "
                f"{recommended_validation}"
            )
        if unavailable_required_targets:
            warnings.append(
                "dataset metadata has no labels for required targets "
                + ", ".join(sorted(unavailable_required_targets))
            )
        return {
            "available": True,
            "structures": structures,
            "elements": len(elements),
            "requested_subset_fraction": requested_fraction,
            "effective_subset_fraction": effective_fraction,
            "recommended_subset_fraction": recommended_fraction,
            "adjusted": adjusted,
            "estimated_sampled_structures": sampled,
            "estimated_validation_structures": validation,
            "recommended_sampled_structures": recommended_sampled,
            "recommended_validation_structures": recommended_validation,
            "required_label_fraction_minima": required_label_fractions,
            "unavailable_required_targets": unavailable_required_targets,
            "warnings": warnings,
        }

    def _ensure_exact_required_validation_coverage(
        self,
        data_cache: Dict[str, Any],
    ) -> None:
        """Verify canonical HDF5 masks before spending epochs on a baseline."""
        dataset = str(getattr(self.base_cfg, "dataset", "") or "").strip()
        if (
            not dataset
            or not bool(getattr(self.base_cfg, "stream_hdf5", True))
            or not _is_hdf5_path(dataset)
            or _is_composite_hdf5_path(dataset)
        ):
            return
        minimum = max(
            1, int(getattr(self.auto_cfg, "min_validation_observations", 2))
        )
        fraction = min(1.0, max(1e-12, float(self.effective_subset_fraction)))
        selected_mode = "joint" if dataset or str(
            getattr(self.base_cfg, "response_data", "") or ""
        ).strip() else "base"
        final_plan: Optional[HDF5StreamPlan] = None
        final_counts: Dict[str, int] = {}
        for _attempt in range(10):
            raw_plan = prepare_hdf5_stream_plan(
                dataset,
                val_fraction=float(self.base_cfg.val_fraction),
                seed=int(self.base_cfg.seed),
                sample_fraction=fraction,
                sample_seed=int(self.base_cfg.seed),
            )
            plan = _filter_hdf5_stream_plan_for_mode(raw_plan, selected_mode)
            counts: Dict[str, int] = {}
            for target in self.validation_targets:
                if target in _GAP_SCORE_TARGETS and raw_plan.gap_classes is not None:
                    classes = raw_plan.gap_classes
                    if target == "zero_gap_fnr":
                        mask = classes == 1
                    elif target == "gap_brier":
                        mask = classes > 0
                    else:
                        mask = classes == 2
                elif target in {"orbital_energies", "orbital_couplings"}:
                    wavefunction_masks = [
                        np.asarray(raw_plan.label_masks[name], dtype=np.bool_)
                        for name in HDF5_WAVEFUNCTION_LABELS
                        if name in raw_plan.label_masks
                    ]
                    mask = (
                        np.logical_and.reduce(wavefunction_masks)
                        if len(wavefunction_masks) == len(HDF5_WAVEFUNCTION_LABELS)
                        else None
                    )
                else:
                    aliases = self._target_label_names(target)
                    mask = next(
                        (
                            raw_plan.label_masks[name]
                            for name in aliases
                            if name in raw_plan.label_masks
                        ),
                        None,
                    )
                counts[target] = (
                    int(np.count_nonzero(mask[plan.val_indices]))
                    if mask is not None else 0
                )
            final_plan, final_counts = raw_plan, counts
            deficient = {
                target: counts.get(target, 0) for target in self.required_targets
                if counts.get(target, 0) < minimum
            }
            if not deficient:
                break
            if not bool(getattr(
                self.auto_cfg, "auto_raise_low_confidence_subset", True
            )) or fraction >= 1.0 - 1e-12:
                raise ValueError(
                    "Auto Research validation split lacks required labels before "
                    f"training: counts={counts}, minimum={minimum}. Increase Sample %."
                )
            worst_ratio = max(
                minimum / float(max(1, count)) for count in deficient.values()
            )
            fraction = min(1.0, max(fraction * 1.5, fraction * 1.25 * worst_ratio))
        else:
            raise ValueError(
                "Auto Research could not construct a required-label validation split"
            )
        if any(final_counts.get(target, 0) < minimum for target in self.required_targets):
            raise ValueError(
                "Auto Research validation split lacks required labels before "
                f"training: counts="
                f"{{{', '.join(f'{target!r}: {final_counts.get(target, 0)}' for target in self.required_targets)}}}, "
                f"minimum={minimum}."
            )
        self.preflight_dropped_targets = sorted(
            target for target, count in final_counts.items()
            if target not in self.required_targets and count < minimum
        )
        self.preflight_skipped_loss_params = sorted(
            parameter
            for parameter in self._params
            if parameter in self.LOSS_PARAM_TO_TARGET
            and self.LOSS_PARAM_TO_TARGET[parameter] in self.preflight_dropped_targets
        )
        if self.preflight_skipped_loss_params:
            skipped = set(self.preflight_skipped_loss_params)
            self._params = [
                parameter for parameter in self._params if parameter not in skipped
            ]
        previous = float(self.effective_subset_fraction)
        self.effective_subset_fraction = float(fraction)
        requested = float(self.auto_cfg.subset_fraction)
        self.subset_diagnostics.update({
            "effective_subset_fraction": float(fraction),
            "adjusted": bool(fraction > requested + 1e-12),
            "exact_train_structures": int(len(
                _filter_hdf5_stream_plan_for_mode(final_plan, selected_mode).train_indices
            )),
            "exact_validation_structures": int(len(
                _filter_hdf5_stream_plan_for_mode(final_plan, selected_mode).val_indices
            )),
            "exact_validation_counts": dict(final_counts),
            "exact_required_validation_counts": {
                target: int(final_counts.get(target, 0))
                for target in self.required_targets
            },
            "preflight_dropped_targets": list(self.preflight_dropped_targets),
            "preflight_skipped_loss_params": list(
                self.preflight_skipped_loss_params
            ),
            "exact_preflight": True,
            "coverage_adjusted_fraction": bool(fraction > previous + 1e-12),
        })
        plan_key = _stream_key(dataset, self.base_cfg, fraction)
        data_cache[plan_key] = final_plan

    def __init__(self, base_cfg: "TrainConfig", auto_cfg: AutoSearchConfig, tmp_dir: str) -> None:
        self.base_cfg  = base_cfg
        self.auto_cfg  = auto_cfg
        self.tmp_dir   = tmp_dir
        requested = (
            list(auto_cfg.search_params)
            if auto_cfg.search_params is not None
            else list(self.LEVEL_PARAMS.get(auto_cfg.level, []))
        )
        excluded = set(auto_cfg.excluded_params)
        if bool(auto_cfg.lock_selected_architecture):
            excluded.update(architecture_locked_search_exclusions(base_cfg.model))
        unknown = sorted(set(requested) - set(self.SEARCH_SPACE))
        if unknown:
            raise ValueError(f"Unknown Auto Research parameter(s): {unknown}")
        self.search_space = {
            name: normalize_search_space_spec(name, spec)
            for name, spec in self.SEARCH_SPACE.items()
        }
        for name, spec in dict(auto_cfg.search_space_overrides).items():
            if name not in self.SEARCH_SPACE:
                raise ValueError(f"Unknown Auto Research override parameter: {name!r}")
            self.search_space[name] = normalize_search_space_spec(name, spec)
        # Dataset masks and architecture relevance determine availability. Zero
        # remains searchable for optional objectives, while required targets are
        # explicitly restricted to positive loss weights above.
        self._params = list(dict.fromkeys(
            name for name in requested if name not in excluded
        ))
        valid_targets = set(self.LOSS_PARAM_TO_TARGET.values()) | {"Di"}
        explicit_required = tuple(
            str(value) for value in getattr(auto_cfg, "required_targets", ())
            if str(value).strip()
        )
        unknown_required = sorted(set(explicit_required) - valid_targets)
        if unknown_required:
            raise ValueError(
                f"Unknown required Auto Research target(s): {unknown_required}"
            )
        if explicit_required:
            required_targets = explicit_required
        elif bool(getattr(auto_cfg, "protect_active_core_targets", True)):
            required_targets = tuple(
                target
                for parameter, target in (
                    ("w_energy", "energy"),
                    ("w_forces", "forces"),
                    ("w_stress", "stress"),
                    ("w_stress_sheet", "stress_sheet"),
                    ("w_stress_wire", "stress_wire"),
                )
                if float(getattr(base_cfg, parameter)) > 0.0
            )
        else:
            required_targets = ()
        self.required_targets = tuple(dict.fromkeys(required_targets))
        self.required_loss_params = {
            parameter
            for parameter, target in self.LOSS_PARAM_TO_TARGET.items()
            if target in self.required_targets
        }
        for parameter in self.required_loss_params & self.search_space.keys():
            self.search_space[parameter] = self._positive_loss_sampler(
                parameter, self.search_space[parameter]
            )
        fixed_loss_params = {
            name
            for name in self.LOSS_PARAM_TO_TARGET
            if float(getattr(base_cfg, name, 0.0)) > 0.0 or name in self._params
        }
        self.validation_targets = tuple(
            dict.fromkeys((
                *(target for name, target in self.LOSS_PARAM_TO_TARGET.items()
                  if name in fixed_loss_params),
                *self.required_targets,
                *(_SPECTRUM_RANK_KEYS if base_cfg.mode in ("response", "joint") else ()),
                *(name for name in base_cfg.validation_targets if not _is_diagnostic_metric(name)),
                *(_GAP_SCORE_TARGETS if base_cfg.mode != "base" and any(_gap_loss_weights(base_cfg))
                  and (not base_cfg.active_sockets or "linear_optics_rpa" in base_cfg.active_sockets)
                  else ()),
            ))
        )
        if "w_waloss" in fixed_loss_params:
            self.validation_targets = tuple(
                dict.fromkeys(self.validation_targets + ("orbital_couplings",))
            )
        self.score_targets: Tuple[str, ...] = self.validation_targets
        self.score_scales: Dict[str, float] = {}
        self.score_coverage: Dict[str, int] = {}
        self.required_target_references: Dict[str, float] = {}
        self.required_target_limits: Dict[str, float] = {}
        self.metric_calibration_available: bool = False
        self.preflight_dropped_targets: List[str] = []
        self.preflight_skipped_loss_params: List[str] = []
        self.subset_diagnostics = self._subset_diagnostics()
        self.effective_subset_fraction = float(
            self.subset_diagnostics.get(
                "effective_subset_fraction", self.auto_cfg.subset_fraction
            )
        )
        unavailable_required = list(
            self.subset_diagnostics.get("unavailable_required_targets", [])
        )
        if unavailable_required:
            raise ValueError(
                "Dataset has no labels for required Auto Research target(s): "
                + ", ".join(sorted(str(value) for value in unavailable_required))
            )
        # The old global BO is intentionally not constructed. Sparse observations
        # across all mixed-physics dimensions made its proposal direction mostly
        # indistinguishable from random sampling. Local BO instances are created
        # only after sensitivity screening selects a small physical group.
        self._bo = None
        self.sensitivity_results: Dict[str, Dict[str, Any]] = {}
        self.last_report: Dict[str, Any] = {}

    @staticmethod
    def _values_equal(left: Any, right: Any) -> bool:
        """Compare candidate values without treating booleans as numbers."""
        if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
            return bool(left) is bool(right)
        if isinstance(left, (int, float, np.integer, np.floating)) and isinstance(
            right, (int, float, np.integer, np.floating)
        ):
            return bool(math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12))
        return left == right

    @staticmethod
    def _plain_value(value: Any) -> Any:
        """Convert NumPy scalar candidates into progress-event friendly values."""
        return value.item() if isinstance(value, np.generic) else value

    @classmethod
    def parameter_group(cls, name: str) -> str:
        """Return the physical group owning an Auto Research dimension."""
        for group, members in cls.PARAMETER_GROUPS.items():
            if name in members:
                return group
        return "other"

    # Helper methods.

    @staticmethod
    def _extract_current(cfg: "TrainConfig") -> Dict[str, Any]:
        """Flatten TrainConfig + ModelConfig into a single param dict."""
        mc = cfg.model
        return {
            "w_energy":            float(cfg.w_energy),
            "w_forces":            float(cfg.w_forces),
            "w_stress":            float(cfg.w_stress),
            "w_piezoelectric":     float(cfg.w_piezoelectric),
            "w_magnetoelastic":    float(cfg.w_magnetoelastic),
            "w_dipole":            float(cfg.w_dipole),
            "w_polarizability":    float(cfg.w_polarizability),
            "w_charges":            float(cfg.w_charges),
            "w_atomic_dipoles":     float(cfg.w_atomic_dipoles),
            "w_atomic_polarizability": float(cfg.w_atomic_polarizability),
            "w_c6":                 float(cfg.w_c6),
            "w_bec":                float(cfg.w_bec),
            "w_magnetic_moments":   float(cfg.w_magnetic_moments),
            "w_effective_field":    float(cfg.w_effective_field),
            "w_j":                  float(cfg.w_j),
            "w_di":                 float(cfg.w_di),
            "w_dmi":                float(cfg.w_dmi),
            "w_waloss":             float(cfg.w_waloss),
            "lr":                  float(cfg.lr),
            "batch_size":          int(cfg.batch_size),
            "force_loss":          str(getattr(cfg, "force_loss", _train_config_default("force_loss"))),
            "force_huber_delta":   float(getattr(cfg, "force_huber_delta", _train_config_default("force_huber_delta"))),
            "stress_loss":         str(getattr(cfg, "stress_loss", _train_config_default("stress_loss"))),
            "stress_huber_delta":  float(
                getattr(cfg, "stress_huber_delta", _train_config_default("stress_huber_delta"))
            ),
            "r_max":               float(mc.r_max),
            "num_channels":        int(mc.num_channels),
            "num_interactions":    int(mc.num_interactions),
            "num_radial_basis":    int(mc.num_radial_basis),
            "field_scale":         float(mc.field_scale),
            # Joint fine-tuning defaults used by the GUI-driven cascade.
            "joint_stages":        2,   # GUI default; not stored directly in TrainConfig.
            "lr_ground_scale":     cfg.joint_lr_ground_scale,
            "lr_response_scale":   0.20,
            "warmup_epochs":       int(getattr(cfg, "warmup_freeze_epochs", 0)),
            "w_dipole_final":      float(cfg.w_dipole_final) if cfg.w_dipole_final is not None else 1e-4,
            "w_alpha_final":       float(cfg.w_polarizability_final) if cfg.w_polarizability_final is not None else 1e-4,
            # Architecture flags mirrored from ``ModelConfig``.
            "e3mu_use_parity":     bool(getattr(mc, "e3mu_use_parity", False)),
            "e3mu_use_l3":         bool(getattr(mc, "e3mu_use_l3", False)),
            "rbf_type":            str(getattr(mc, "rbf_type", "gaussian")),
            "enable_continuous_chem": bool(getattr(mc, "enable_continuous_chem", False)),
            "enable_qeq":          bool(mc.enable_qeq),
            "enable_pme":          bool(mc.enable_pme),
            "enable_deq":          bool(mc.enable_deq),
            "enable_d4":           bool(mc.enable_d4),
            "enable_spin":         bool(mc.enable_spin),
            "enable_film":         bool(mc.enable_film),
            "enable_dmi":          bool(mc.enable_dmi),
            "enable_waloss":       bool(mc.enable_waloss),
            "qeq_smearing":        float(mc.qeq_smearing),
            "qeq_hardness_min":    float(mc.qeq_hardness_min),
            "qeq_pme_smearing":    float(mc.qeq_pme_smearing),
            "qeq_pme_lr_wavelength": float(mc.qeq_pme_lr_wavelength),
            "qeq_stability_floor": float(mc.qeq_stability_floor),
            "deq_damping":         float(mc.deq_damping),
            "deq_max_iter":        int(mc.deq_max_iter),
            "deq_tol":             float(mc.deq_tol),
            "deq_alpha_max":       float(mc.deq_alpha_max),
            "d4_functional":       str(mc.d4_functional),
            "spin_cutoff":         float(mc.spin_cutoff),
            "coupling_iterations": int(mc.coupling_iterations),
            "coupling_tol":        float(mc.coupling_tol),
            "chem_aug_prob":       float(mc.chem_aug_prob),
            "chem_aug_noise_std":  float(mc.chem_aug_noise_std),
            "chem_aug_mix_max":    float(mc.chem_aug_mix_max),
        }

    @classmethod
    def _distinct_values(cls, values: Sequence[Any]) -> List[Any]:
        """Preserve order while removing equivalent candidate values."""
        unique: List[Any] = []
        for value in values:
            if not any(cls._values_equal(value, seen) for seen in unique):
                unique.append(cls._plain_value(value))
        return unique

    @staticmethod
    def _sample_value(spec: tuple, rng: "np.random.Generator") -> Any:
        """Draw one value from a normalized editable sampler specification."""
        kind = str(spec[0])
        if kind == "zero_log_uniform":
            lo, hi, zero_probability = float(spec[1]), float(spec[2]), float(spec[3])
            return (
                0.0
                if float(rng.random()) < zero_probability
                else float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            )
        if kind == "log_uniform":
            lo, hi = float(spec[1]), float(spec[2])
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if kind == "uniform":
            return float(rng.uniform(float(spec[1]), float(spec[2])))
        if kind == "choice":
            options = list(spec[1])
            return options[int(rng.integers(0, len(options)))]
        if kind == "randint":
            return int(rng.integers(int(spec[1]), int(spec[2]) + 1))
        if kind == "bool":
            return bool(rng.integers(0, 2))
        raise ValueError(f"Unknown sampler type: {kind}")

    def _sample_from_space(
        self,
        names: Sequence[str],
        space: Dict[str, tuple],
        rng: "np.random.Generator",
    ) -> Dict[str, Any]:
        return {
            name: self._plain_value(self._sample_value(space[name], rng))
            for name in names
        }

    def _screening_values(self, name: str, reference: Any) -> List[Any]:
        """Return deterministic one-factor anchors for one editable domain.

        Continuous domains receive low/high anchors (and the explicit zero atom
        for optional objectives). Discrete choices are screened exhaustively so
        a category cannot win only because random search happened to sample it.
        """
        spec = self.search_space[name]
        kind = str(spec[0])
        points = max(1, min(3, int(getattr(self.auto_cfg, "sensitivity_points", 2))))
        values: List[Any]
        if kind == "bool":
            values = [not bool(reference)]
        elif kind == "choice":
            values = list(spec[1])
        elif kind == "randint":
            lo, hi = int(spec[1]), int(spec[2])
            midpoint = int(round(0.5 * (lo + hi)))
            values = [lo, hi, midpoint]
            values = values[:max(points, 2)]
        elif kind == "uniform":
            lo, hi = float(spec[1]), float(spec[2])
            values = [lo, hi, 0.5 * (lo + hi)][:max(points, 2)]
        elif kind == "log_uniform":
            lo, hi = float(spec[1]), float(spec[2])
            values = [lo, hi, math.sqrt(lo * hi)][:max(points, 2)]
        elif kind == "zero_log_uniform":
            lo, hi = float(spec[1]), float(spec[2])
            midpoint = math.sqrt(lo * hi)
            # Zero is a separate model-selection hypothesis, not merely the
            # lower tail of a log distribution, so it is always tested.
            values = [0.0, lo, hi]
            if points >= 3:
                values.append(midpoint)
        else:  # normalize_search_space_spec makes this unreachable.
            raise ValueError(f"Unknown sampler type: {kind}")
        return [
            value for value in self._distinct_values(values)
            if not self._values_equal(value, reference)
        ]

    def _sensitivity_plan(self, current: Dict[str, Any]) -> List[Tuple[str, Any]]:
        """Build the fixed-baseline one-factor experiment list.

        The effective value is checked after conditional constraints, preventing
        redundant tests such as a spin cutoff that is clamped back to its current
        local cutoff.
        """
        plan: List[Tuple[str, Any]] = []
        seen: Dict[str, List[Any]] = {}
        for name in self._params:
            reference = current[name]
            for proposed in self._screening_values(name, reference):
                candidate = self._constrain_cutoff_pair({**current, name: proposed})
                effective = self._plain_value(candidate.get(name, proposed))
                if self._values_equal(effective, reference):
                    continue
                previous = seen.setdefault(name, [])
                if any(self._values_equal(effective, value) for value in previous):
                    continue
                previous.append(effective)
                plan.append((name, effective))
        budget = max(0, int(self.auto_cfg.n_trials))
        if not budget or not self.auto_cfg.budget_screening:
            return plan
        limit = max(len(seen), 2 * budget)
        if len(plan) <= limit:
            return plan
        # Guarantee one probe per parameter before spending on extra anchors.
        # Alternate which side of the reference is tried first.
        by_name = collections.defaultdict(list)
        for name, value in plan:
            by_name[name].append(value)
        for index, values in enumerate(by_name.values()):
            if index % 2:
                values.reverse()
        ordered = [(name, values[i]) for i in range(max(map(len, by_name.values())))
                   for name, values in by_name.items() if i < len(values)]
        return ordered[:limit]

    def planned_trial_counts(self) -> Dict[str, int]:
        """Return a transparent upper-bound on the staged Auto Research cost."""
        current = self._constrain_cutoff_pair(self._extract_current(self.base_cfg))
        return {
            "baseline": 1,
            "sensitivity": len(self._sensitivity_plan(current)),
            "refinement": max(0, int(self.auto_cfg.n_trials)),
            # The pair is skipped only when screening/refinement finds no
            # distinct candidate worth checking; showing it here is safer for
            # an up-front runtime estimate.
            "confirmation": 2,
        }

    def _selected_refinement_groups(self, baseline_score: float) -> List[Tuple[str, List[str]]]:
        """Retain feasible dimensions, including weak main effects that may interact."""
        limit = max(1, int(self.auto_cfg.max_group_dimensions))
        denominator = _search_effect_scale(baseline_score)
        grouped = collections.defaultdict(list)
        for name in self._params:
            score = float(self.sensitivity_results.get(name, {}).get("best_score", float("inf")))
            if math.isfinite(score):
                grouped[self.parameter_group(name)].append(((baseline_score - score) / denominator, name))
        groups = []
        for group, ranked in grouped.items():
            ranked.sort(key=lambda entry: -entry[0])
            for start in range(0, len(ranked), limit):
                chunk = ranked[start:start + limit]
                label = group if start == 0 else f"{group}/{1 + start // limit}"
                groups.append((label, [name for _, name in chunk], chunk[0][0]))
        groups.sort(key=lambda entry: -entry[2])
        return [(label, names) for label, names, _ in groups]

    def _sample_candidate(self, rng: "np.random.Generator") -> Dict[str, Any]:
        """Sample one random candidate over all level params."""
        return self._sample_from_space(self._params, self.search_space, rng)

    def _constrain_cutoff_pair(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the conditional spin/local cutoff constraint to a flat trial."""
        constrained = dict(params)
        local_cutoff = constrained.get("r_max", self.base_cfg.model.r_max)
        magnetic_cutoff = constrained.get(
            "spin_cutoff", self.base_cfg.model.spin_cutoff
        )
        constrained["spin_cutoff"] = _compatible_spin_cutoff(
            local_cutoff, magnetic_cutoff
        )
        return constrained

    def _build_trial_cfg(
        self,
        params: Dict[str, Any],
        trial_idx: int,
        *,
        seed: Optional[int] = None,
        epochs: Optional[int] = None,
        suffix: str = "",
    ) -> "TrainConfig":
        """Build a TrainConfig for a single staged trial from flat parameters."""
        for parameter in self.required_loss_params:
            value = float(params.get(parameter, getattr(self.base_cfg, parameter)))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{parameter} controls required target "
                    f"{self.LOSS_PARAM_TO_TARGET[parameter]!r} and must remain positive"
                )
        model_values = asdict(self.base_cfg.model)
        for name in ModelConfig.__dataclass_fields__:
            if name in params:
                model_values[name] = params[name]

        spin_supervised = any(
            float(params.get(name, getattr(self.base_cfg, name))) > 0.0
            for name in ("w_magnetic_moments", "w_effective_field", "w_j", "w_di", "w_dmi")
        )
        extended_electric = any(
            float(params.get(name, getattr(self.base_cfg, name))) > 0.0
            for name in ("w_charges", "w_atomic_dipoles", "w_atomic_polarizability", "w_c6")
        )
        if spin_supervised:
            model_values["enable_spin"] = True
        if float(params.get("w_dmi", self.base_cfg.w_dmi)) > 0.0:
            model_values["enable_dmi"] = True
        if float(params.get("w_waloss", self.base_cfg.w_waloss)) > 0.0:
            model_values["enable_waloss"] = True
        if extended_electric:
            model_values["enable_qeq"] = True
        if float(params.get("w_c6", self.base_cfg.w_c6)) > 0.0:
            model_values["enable_d4"] = True
        if bool(model_values.get("enable_pme")):
            model_values["enable_qeq"] = True
        if (
            bool(model_values.get("enable_film"))
            or bool(model_values.get("e3mu_use_l3"))
            or (bool(model_values.get("enable_spin")) and bool(model_values.get("enable_dmi")))
        ):
            model_values["e3mu_use_parity"] = True
        if bool(model_values.get("enable_spin")):
            model_values["spin_cutoff"] = min(
                float(model_values["spin_cutoff"]), float(model_values["r_max"])
            )
        mc = ModelConfig(**model_values)
        tmp_path = str(Path(self.tmp_dir) / f"trial_{trial_idx:04d}{suffix}.tmp.pt")

        # Keep the selected legacy workflow when constructing each trial.
        # A response-only input has no static data for a joint trial.
        _mode = self.base_cfg.mode
        _has_resp = _mode in {"joint", "response"}

        # Subsetting already reduces the number of optimization steps. Scaling
        # batch size by the same fraction turns batch=32 into batch=1 at 1%,
        # causing excessive MPSGraph shape compilation and memory caching.
        _bs_raw = int(params.get("batch_size", self.base_cfg.batch_size))
        _bs     = max(1, _bs_raw)
        _fixed_edge_budget = _derivative_edge_budget(self.base_cfg, self.validation_targets)

        # Preserve unsampled options such as reduced stress, optical and
        # supplement weights, label balancing, residual scales and sockets.
        return replace(
            self.base_cfg,
            mode                   = _mode,
            device                 = self.base_cfg.device,
            cpu_threads            = self.base_cfg.cpu_threads,
            dataset                = self.base_cfg.dataset,
            static_data            = self.base_cfg.static_data,
            response_data          = self.base_cfg.response_data if _has_resp else "",
            base_ckpt              = "",   # Search trials always start from scratch.
            out_ckpt               = tmp_path,
            model                  = mc,
            epochs                 = int(
                self.auto_cfg.trial_epochs if epochs is None else epochs
            ),
            lr                     = float(params.get("lr",            self.base_cfg.lr)),
            joint_lr_ground_scale   = float(params.get("lr_ground_scale", self.base_cfg.joint_lr_ground_scale)),
            batch_size             = _bs,
            val_fraction           = self.base_cfg.val_fraction,
            # One-factor and local candidates share a deterministic split and
            # initialization. Confirmation overrides this seed for a paired,
            # independent check of both baseline and candidate.
            seed                   = int(self.base_cfg.seed if seed is None else seed),
            w_energy               = float(params.get("w_energy",      self.base_cfg.w_energy)),
            w_forces               = float(params.get("w_forces",      self.base_cfg.w_forces)),
            w_stress               = float(params.get("w_stress",      self.base_cfg.w_stress)),
            w_piezoelectric        = float(params.get(
                "w_piezoelectric", self.base_cfg.w_piezoelectric
            )),
            w_magnetoelastic       = float(params.get(
                "w_magnetoelastic", self.base_cfg.w_magnetoelastic
            )),
            force_loss             = str(params.get("force_loss", self.base_cfg.force_loss)),
            force_huber_delta      = float(params.get(
                "force_huber_delta", self.base_cfg.force_huber_delta
            )),
            stress_loss            = str(params.get("stress_loss", self.base_cfg.stress_loss)),
            stress_huber_delta     = float(params.get(
                "stress_huber_delta", self.base_cfg.stress_huber_delta
            )),
            w_dipole               = float(params.get("w_dipole",      self.base_cfg.w_dipole)),
            w_polarizability       = float(params.get("w_polarizability", self.base_cfg.w_polarizability)),
            w_charges              = float(params.get("w_charges", self.base_cfg.w_charges)),
            w_atomic_dipoles       = float(params.get("w_atomic_dipoles", self.base_cfg.w_atomic_dipoles)),
            w_atomic_polarizability = float(params.get("w_atomic_polarizability", self.base_cfg.w_atomic_polarizability)),
            w_c6                   = float(params.get("w_c6", self.base_cfg.w_c6)),
            w_bec                  = float(params.get("w_bec", self.base_cfg.w_bec)),
            w_magnetic_moments     = float(params.get("w_magnetic_moments", self.base_cfg.w_magnetic_moments)),
            w_effective_field      = float(params.get("w_effective_field", self.base_cfg.w_effective_field)),
            w_j                    = float(params.get("w_j", self.base_cfg.w_j)),
            w_di                   = float(params.get("w_di", self.base_cfg.w_di)),
            w_dmi                  = float(params.get("w_dmi", self.base_cfg.w_dmi)),
            w_waloss               = float(params.get("w_waloss", self.base_cfg.w_waloss)),
            waloss_diagonal_weight = float(self.base_cfg.waloss_diagonal_weight),
            waloss_off_diagonal_weight = float(
                self.base_cfg.waloss_off_diagonal_weight
            ),
            w_bec_sum_rule         = float(self.base_cfg.w_bec_sum_rule),
            w_coupling_consistency = float(self.base_cfg.w_coupling_consistency),
            label_aware_coupling   = bool(self.base_cfg.label_aware_coupling),
            grad_clip_norm         = self.base_cfg.grad_clip_norm,
            export_sevennet        = False,    # Skip TorchScript export during search trials.
            save_epoch_artifacts   = False,    # Skip per-epoch checkpoints and plots during search.
            subset_fraction        = float(self.effective_subset_fraction),
            stream_hdf5            = bool(self.base_cfg.stream_hdf5),
            cache_neighbor_graphs  = bool(self.base_cfg.cache_neighbor_graphs),
            graph_cache_dir        = str(self.base_cfg.graph_cache_dir),
            mps_edge_budget_override = int(_fixed_edge_budget),
            validation_targets     = self.validation_targets,
        )

    # Auto Research metric calibration and robust scoring.

    @staticmethod
    def _metric_snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
        values: Dict[str, float] = {}
        counts: Dict[str, int] = {}

        def add(name: str, value: Any) -> None:
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                return
            if math.isfinite(numeric) and not _is_diagnostic_metric(name):
                if name in _SPECTRUM_RANK_KEYS and payload.get("metric_units", {}).get(name) == "dimensionless (mixed ranks)":
                    numeric *= VALIDATION_MAE_SCALES[name]  # fixed-scale search normalizes this value once
                values[str(name)] = numeric

        for name, legacy_key in (("energy", "energy_mae"), ("forces", "force_mae"), ("stress", "stress_mae")):
            add(name, payload.get(legacy_key))
        for key in ("core_mae", "response_mae", "multitask_mae"):
            for name, value in dict(payload.get(key) or {}).items():
                add(str(name), value)
        for name, value in dict(payload.get("validation_counts", {})).items():
            if _is_diagnostic_metric(name):
                continue
            try:
                counts[str(name)] = max(0, int(value))
            except (TypeError, ValueError, OverflowError):
                continue
        memory = dict(payload.get("memory", {}))
        try:
            memory_growth = float(memory.get("rss_growth_mib", 0.0))
        except (TypeError, ValueError, OverflowError):
            memory_growth = 0.0
        return {
            "epoch": int(payload.get("epoch", 0)),
            "values": values,
            "counts": counts,
            "memory": memory,
            "memory_growth_mib": memory_growth,
            "memory_leak_warning": bool(payload.get("memory_leak_warning", False)),
        }

    @staticmethod
    def _target_value(snapshot: Dict[str, Any], target: str) -> Optional[float]:
        values = dict(snapshot.get("values", {}))
        aliases = (target, "Di") if target == "Di_effective" else (target, f"{target}_mae")
        for name in aliases:
            if name in values and math.isfinite(float(values[name])):
                return float(values[name])
        return None

    @staticmethod
    def _target_count(snapshot: Dict[str, Any], target: str) -> int:
        counts = dict(snapshot.get("counts", {}))
        aliases = (target, "Di") if target == "Di_effective" else (target, f"{target}_mae")
        return max((int(counts.get(name, 0)) for name in aliases), default=0)

    def _score_metric_history(
        self,
        history: Sequence[Dict[str, Any]],
        *,
        scales: Dict[str, float],
        coverage: Dict[str, int],
        required_limits: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, Optional[Dict[str, Any]]]:
        """Score the same final epoch window for every arm of a comparison."""
        scales = {name: scale for name, scale in scales.items() if not _is_diagnostic_metric(name)}
        if not history or not scales:
            return float("inf"), None
        window = max(1, int(self.auto_cfg.score_smoothing_window))
        chunk = history[-window:]
        coverage_fraction = min(1.0, max(0.0, float(self.auto_cfg.min_validation_coverage_fraction)))
        limits = required_limits or {}
        means = {}
        for target in scales:
            required_count = math.ceil(coverage_fraction * max(0, int(coverage.get(target, 0))))
            values = [self._target_value(snapshot, target) for snapshot in chunk]
            if any(value is None or self._target_count(snapshot, target) < required_count
                   for snapshot, value in zip(chunk, values)):
                return float("inf"), None
            means[target] = float(np.mean(values))
            if means[target] > limits.get(target, float("inf")):
                return float("inf"), None
        score = float(np.mean([value / scales[target] for target, value in means.items()]))
        if not math.isfinite(score):
            return float("inf"), None
        return score, {"epoch_start": int(chunk[0]["epoch"]), "epoch_end": int(chunk[-1]["epoch"]),
                       "values": means, "score": score}

    def _calibrate_from_baseline(
        self,
        history: Sequence[Dict[str, Any]],
    ) -> Tuple[float, Dict[str, Any], List[str]]:
        """Freeze score targets/scales/coverage from one baseline trajectory."""
        minimum = max(
            1, int(getattr(self.auto_cfg, "min_validation_observations", 2))
        )
        scales: Dict[str, float] = {}
        coverage: Dict[str, int] = {}
        dropped: List[str] = []
        for target in self.validation_targets:
            if _is_diagnostic_metric(target):
                continue
            observations = [
                value
                for snapshot in history
                for value in [self._target_value(snapshot, target)]
                if value is not None and math.isfinite(value)
            ]
            max_count = max(
                (self._target_count(snapshot, target) for snapshot in history),
                default=0,
            )
            if not observations or max_count < minimum:
                if target in self.required_targets:
                    raise ValueError(
                        f"Required Auto Research target {target!r} has only "
                        f"{max_count} validation observations; at least {minimum} are required"
                    )
                dropped.append(target)
                continue
            if bool(getattr(self.auto_cfg, "calibrate_validation_scales", True)):
                reference = float(np.median(np.asarray(observations, dtype=float)))
                physical_floor = _resolve_validation_mae_scale(target) * 1e-6
                scales[target] = max(reference, physical_floor, np.finfo(float).tiny)
            else:
                scales[target] = _resolve_validation_mae_scale(target)
            coverage[target] = int(max_count)
        if not scales:
            raise ValueError(
                "Auto Research baseline has no sufficiently covered validation targets"
            )
        self.score_targets = tuple(scales)
        self.score_scales = dict(scales)
        self.score_coverage = dict(coverage)
        baseline_score, final_window = self._score_metric_history(
            history, scales=scales, coverage=coverage
        )
        if final_window is None or not math.isfinite(baseline_score):
            raise FloatingPointError(
                "Auto Research could not form a finite smoothed baseline score"
            )
        self.required_target_references, self.required_target_limits = self._reference_target_limits(
            history, coverage
        )
        return baseline_score, final_window, dropped

    def _reference_target_limits(self, history, coverage):
        tolerance = max(0.0, float(self.auto_cfg.max_required_target_regression))
        scales = {target: self.score_scales[target] for target in self.required_targets
                  if target in self.score_scales}
        _, window = self._score_metric_history(history, scales=scales, coverage=coverage)
        references = window["values"] if window is not None else {}
        if scales and window is None:
            raise FloatingPointError("Protected targets lack observations in the final paired window")
        limits = {
            target: reference + tolerance * max(reference, self.score_scales[target])
            for target, reference in references.items()
        }
        return references, limits

    def _paired_validation_reference(self, history):
        # Retain the original scales so scores can be compared across seeds.
        # Counts and protected errors refer to the exact paired validation split.
        coverage = {target: max((self._target_count(snapshot, target) for snapshot in history), default=0)
                    for target in self.score_targets}
        minimum = max(1, int(self.auto_cfg.min_validation_observations))
        missing = [name for name, count in coverage.items() if count < minimum]
        if missing:
            raise FloatingPointError(f"paired validation has insufficient observations for {', '.join(missing)}")
        references, limits = self._reference_target_limits(history, coverage)
        return {"coverage": coverage, "required_references": references, "required_limits": limits}

    # Main search loop.

    @staticmethod
    def _cross_trial_memory_assessment(
        records: Sequence[Dict[str, Any]],
        auto_cfg: AutoSearchConfig,
    ) -> Dict[str, Any]:
        """Classify retained memory across cleaned trials without stopping search.

        RSS alone is deliberately weak evidence. A host-side classification
        requires the configured (at least three) consecutive cleaned boundaries
        to retain hundreds of MiB each. Sustained MPS/CUDA growth is classified
        more strongly, but remains a warning until a real pressure threshold is
        reached.
        """
        def finite_number(value: Any, default: float = 0.0) -> float:
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                return float(default)
            return numeric if math.isfinite(numeric) else float(default)

        window = max(
            3, int(getattr(auto_cfg, "cross_trial_leak_window", 3))
        )
        rss_threshold = max(
            0.0,
            finite_number(
                getattr(auto_cfg, "cross_trial_rss_growth_mib", 256.0), 256.0
            ),
        )
        accelerator_threshold = max(
            0.0,
            finite_number(
                getattr(
                    auto_cfg, "cross_trial_accelerator_growth_mib", 64.0
                ),
                64.0,
            ),
        )
        recent = [dict(item) for item in records[-window:]]

        def delta(
            item: Dict[str, Any], primary: str, fallback: str
        ) -> float:
            key = primary if primary in item else fallback
            return finite_number(item.get(key, 0.0))

        rss_deltas = [
            delta(item, "cleaned_rss_growth_mib", "retained_rss_delta_mib")
            for item in recent
        ]
        mps_active_deltas = [
            delta(
                item,
                "cleaned_mps_active_growth_mib",
                "retained_mps_active_delta_mib",
            )
            for item in recent
        ]
        mps_driver_deltas = [
            delta(
                item,
                "cleaned_mps_driver_growth_mib",
                "retained_mps_driver_delta_mib",
            )
            for item in recent
        ]
        cuda_active_deltas = [
            delta(
                item,
                "cleaned_cuda_active_growth_mib",
                "retained_cuda_active_delta_mib",
            )
            for item in recent
        ]
        cuda_reserved_deltas = [
            delta(
                item,
                "cleaned_cuda_reserved_growth_mib",
                "retained_cuda_reserved_delta_mib",
            )
            for item in recent
        ]
        enough_history = len(recent) >= window
        rss_sustained = bool(
            enough_history
            and rss_threshold > 0.0
            and all(value >= rss_threshold for value in rss_deltas)
        )
        sustained_channels = {
            "mps_active": bool(
                enough_history
                and accelerator_threshold > 0.0
                and all(value >= accelerator_threshold for value in mps_active_deltas)
            ),
            "mps_driver": bool(
                enough_history
                and accelerator_threshold > 0.0
                and all(value >= accelerator_threshold for value in mps_driver_deltas)
            ),
            "cuda_active": bool(
                enough_history
                and accelerator_threshold > 0.0
                and all(value >= accelerator_threshold for value in cuda_active_deltas)
            ),
            "cuda_reserved": bool(
                enough_history
                and accelerator_threshold > 0.0
                and all(value >= accelerator_threshold for value in cuda_reserved_deltas)
            ),
        }
        accelerator_sustained = any(sustained_channels.values())
        if accelerator_sustained:
            classification = "probable_accelerator_leak"
        elif rss_sustained:
            classification = "possible_host_retention"
        else:
            classification = "none"
        return {
            "classification": classification,
            "warning": classification != "none",
            "hard_stop": False,
            "window": int(window),
            "observed_trials": int(len(recent)),
            "trial_indices": [int(item.get("trial", -1)) for item in recent],
            "rss_threshold_mib": float(rss_threshold),
            "accelerator_threshold_mib": float(accelerator_threshold),
            "rss_sustained": bool(rss_sustained),
            "accelerator_sustained": bool(accelerator_sustained),
            "sustained_accelerator_channels": [
                name for name, sustained in sustained_channels.items() if sustained
            ],
            "rss_growth_mib": rss_deltas,
            "mps_active_growth_mib": mps_active_deltas,
            "mps_driver_growth_mib": mps_driver_deltas,
            "cuda_active_growth_mib": cuda_active_deltas,
            "cuda_reserved_growth_mib": cuda_reserved_deltas,
        }

    @staticmethod
    def _make_progress(
        pq_put: Callable,
        trial_idx: int,
        n_trials: int,
        phase: str = "refinement",
        *,
        metrics_sink: Optional[List[Dict[str, Any]]] = None,
        trial_state: Optional[Dict[str, Any]] = None,
        auto_cfg: Optional[AutoSearchConfig] = None,
    ) -> Callable:
        """Return a progress callback that records metrics and emits epochs."""
        def _cb(d: Dict[str, Any]) -> None:
            if d.get("type") == "metrics":
                snapshot = AutoSearchEngine._metric_snapshot(d)
                if metrics_sink is not None:
                    metrics_sink.append(snapshot)
                if trial_state is not None and auto_cfg is not None:
                    leaking = bool(snapshot.get("memory_leak_warning", False))
                    if leaking:
                        trial_state["memory_warning_count"] = int(
                            trial_state.get("memory_warning_count", 0)
                        ) + 1
                    trial_state["max_memory_growth_mib"] = max(
                        float(trial_state.get("max_memory_growth_mib", 0.0)),
                        float(snapshot.get("memory_growth_mib", 0.0)),
                    )
                    pressure_reason = _memory_pressure_reason(
                        dict(snapshot.get("memory", {})),
                        min_system_available_fraction=float(getattr(
                            auto_cfg, "memory_min_available_fraction", 0.08
                        )),
                        max_process_rss_fraction=float(getattr(
                            auto_cfg, "memory_max_process_fraction", 0.80
                        )),
                        max_accelerator_fraction=float(getattr(
                            auto_cfg, "memory_max_accelerator_fraction", 0.90
                        )),
                    )
                    if pressure_reason is None:
                        trial_state["memory_pressure_consecutive"] = 0
                        trial_state.pop("current_memory_pressure_reason", None)
                    else:
                        consecutive = int(
                            trial_state.get("memory_pressure_consecutive", 0)
                        ) + 1
                        trial_state["memory_pressure_consecutive"] = consecutive
                        trial_state["memory_pressure_observations"] = int(
                            trial_state.get("memory_pressure_observations", 0)
                        ) + 1
                        trial_state["current_memory_pressure_reason"] = pressure_reason
                        required_checks = max(1, int(getattr(
                            auto_cfg, "memory_pressure_consecutive_checks", 2
                        )))
                        if bool(getattr(
                            auto_cfg, "hard_stop_on_memory_pressure", True
                        )) and consecutive >= required_checks:
                            trial_state["memory_pressure_reason"] = pressure_reason
                            trial_state["abort_reason"] = (
                                "sustained memory pressure after "
                                f"{consecutive} consecutive checks: {pressure_reason}"
                            )
                            trial_state["stop"] = True
            if d.get("type") == "epoch":
                pq_put({
                    "type":     "auto_search_epoch",
                    "trial":    trial_idx,
                    "n_trials": n_trials,
                    "epoch":    int(d.get("epoch", 0)),
                    "epochs":   int(d.get("epochs", 1)),
                    "phase":    str(phase),
                })
            elif d.get("type") in {"prep", "train", "val"}:
                # Auto Research trials can take minutes once chemistry/label
                # coverage raises the subset. Forward preparation and batch
                # progress so the GUI never looks idle before an epoch ends.
                event = dict(d)
                event.update({
                    "auto_search_trial": int(trial_idx),
                    "auto_search_n_trials": int(n_trials),
                    "auto_search_phase": str(phase),
                })
                pq_put(event)
        return _cb

    def _train_candidate(self, cfg, log, progress, stop, data_cache):
        return train_dual_layer(cfg, log, progress, stop, _cache=data_cache)

    def run(
        self,
        log: Callable,
        pq_put: Callable,
        stop_flag: Callable,
    ) -> "Tuple[Dict[str, Any], float]":
        """Run staged Auto Research and return a independently confirmed result.

        The baseline, every one-factor perturbation, and all local refinements
        use the same seed and parsed-data cache. That common-random-number setup
        removes split and initialization noise from the sensitivity comparison.
        Only the final confirmation changes the seed, and it changes it for both
        baseline and candidate as a paired validation experiment.
        """
        rng = np.random.default_rng(self.auto_cfg.seed)
        current = self._constrain_cutoff_pair(self._extract_current(self.base_cfg))
        sensitivity_plan = self._sensitivity_plan(current)
        refinement_budget = max(0, int(self.auto_cfg.n_trials))
        # This is an upper bound until the baseline establishes which selected
        # targets actually occur in the sampled validation split.
        planned_total = len(sensitivity_plan) + refinement_budget + 2
        self.sensitivity_results = {}
        self.last_report = {}

        memory_device, _memory_dtype = resolve_device(
            getattr(self.base_cfg, "device", "auto"),
            dtype=getattr(self.base_cfg.model, "dtype", "float32"),
        )

        # Cache parsed datasets and graph topology within one seed. A
        # confirmation seed intentionally receives a distinct cached split.
        data_cache: Dict[str, Any] = {}
        self._ensure_exact_required_validation_coverage(data_cache)
        sensitivity_plan = self._sensitivity_plan(current)
        planned_total = len(sensitivity_plan) + refinement_budget + 2

        def cleanup_trial(path: str) -> Dict[str, float]:
            if str(path).strip():
                try:
                    os.remove(path)
                except OSError:
                    pass
            gc.collect()
            if compute_engine() == "mlx":
                _mlx_clear_cache()
            if memory_device.type == "mps" and _mps_is_available():
                torch.mps.synchronize()
                torch.mps.empty_cache()
                torch.mps.synchronize()
            elif memory_device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(memory_device)
                torch.cuda.empty_cache()
                torch.cuda.synchronize(memory_device)
            return _memory_snapshot(memory_device)

        def pressure_reason(snapshot: Dict[str, Any]) -> Optional[str]:
            return _memory_pressure_reason(
                snapshot,
                min_system_available_fraction=float(getattr(
                    self.auto_cfg, "memory_min_available_fraction", 0.08
                )),
                max_process_rss_fraction=float(getattr(
                    self.auto_cfg, "memory_max_process_fraction", 0.80
                )),
                max_accelerator_fraction=float(getattr(
                    self.auto_cfg, "memory_max_accelerator_fraction", 0.90
                )),
            )

        trial_memory_records: List[Dict[str, Any]] = []
        previous_cleaned_snapshot = cleanup_trial("")
        cross_trial_memory = self._cross_trial_memory_assessment(
            trial_memory_records, self.auto_cfg
        )

        def record_trial_memory(
            *,
            path: str,
            pre_trial: Dict[str, Any],
            trial: int,
            phase: str,
            source: str,
        ) -> Dict[str, float]:
            """Clean a completed trial, record retained memory, and guard pressure."""
            nonlocal previous_cleaned_snapshot, cross_trial_memory

            post_cleanup = cleanup_trial(path)

            def difference(
                current_snapshot: Dict[str, Any],
                reference_snapshot: Dict[str, Any],
                key: str,
            ) -> float:
                try:
                    current_value = float(current_snapshot.get(key, 0.0))
                    reference_value = float(reference_snapshot.get(key, 0.0))
                except (TypeError, ValueError, OverflowError):
                    return 0.0
                if not math.isfinite(current_value) or not math.isfinite(reference_value):
                    return 0.0
                return current_value - reference_value

            record: Dict[str, Any] = {
                "trial": int(trial),
                "phase": str(phase),
                "source": str(source),
                "pre_trial": dict(pre_trial),
                "post_cleanup": dict(post_cleanup),
            }
            channels = {
                "rss": "rss_mib",
                "mps_active": "mps_active_mib",
                "mps_driver": "mps_driver_mib",
                "cuda_active": "cuda_active_mib",
                "cuda_reserved": "cuda_reserved_mib",
            }
            for label, key in channels.items():
                record[f"retained_{label}_delta_mib"] = difference(
                    post_cleanup, pre_trial, key
                )
                record[f"cleaned_{label}_growth_mib"] = difference(
                    post_cleanup, previous_cleaned_snapshot, key
                )
            cleanup_pressure = pressure_reason(post_cleanup)
            record["cleanup_pressure_reason"] = cleanup_pressure
            trial_memory_records.append(record)
            cross_trial_memory = self._cross_trial_memory_assessment(
                trial_memory_records, self.auto_cfg
            )
            record["cross_trial_classification"] = str(
                cross_trial_memory["classification"]
            )
            previous_cleaned_snapshot = dict(post_cleanup)

            accelerator_text = ""
            if memory_device.type == "mps":
                accelerator_text = (
                    f"; MPS active={post_cleanup['mps_active_mib']:.1f} MiB "
                    f"(retained={record['retained_mps_active_delta_mib']:+.1f}), "
                    f"driver={post_cleanup['mps_driver_mib']:.1f} MiB "
                    f"(retained={record['retained_mps_driver_delta_mib']:+.1f})"
                )
            elif compute_engine() == "mlx":
                accelerator_text = (f"; MLX active={post_cleanup.get('mlx_active_mib', 0.):.1f} MiB "
                                    f"cache={post_cleanup.get('mlx_cache_mib', 0.):.1f} MiB")
            elif memory_device.type == "cuda":
                accelerator_text = (
                    f"; CUDA active={post_cleanup['cuda_active_mib']:.1f} MiB "
                    f"(retained={record['retained_cuda_active_delta_mib']:+.1f}), "
                    f"reserved={post_cleanup['cuda_reserved_mib']:.1f} MiB "
                    f"(retained={record['retained_cuda_reserved_delta_mib']:+.1f})"
                )
            log(
                f"[{_now()}] Auto Research memory cleanup [{phase}/{source}]: "
                f"RSS={post_cleanup['rss_mib']:.1f} MiB "
                f"(retained={record['retained_rss_delta_mib']:+.1f}, "
                f"cleaned-step={record['cleaned_rss_growth_mib']:+.1f})"
                + accelerator_text
                + "."
            )
            if bool(cross_trial_memory.get("warning", False)):
                channels_text = ", ".join(
                    cross_trial_memory.get("sustained_accelerator_channels", [])
                ) or "RSS only"
                log(
                    f"[{_now()}] WARN: Auto Research post-cleanup memory trend "
                    f"classified as {cross_trial_memory['classification']} across "
                    f"{cross_trial_memory['window']} consecutive trials "
                    f"({channels_text}); monitoring continues because retained "
                    "growth alone is not a hard-stop condition."
                )
            if cleanup_pressure is not None and bool(getattr(
                self.auto_cfg, "hard_stop_on_memory_pressure", True
            )):
                raise _AutoSearchMemoryPressureError(
                    "Auto Research hard-stopped after trial cleanup because "
                    f"{cleanup_pressure}. RSS trend alone did not trigger this stop."
                )
            return post_cleanup

        initial_pressure = pressure_reason(previous_cleaned_snapshot)
        if initial_pressure is not None and bool(getattr(
            self.auto_cfg, "hard_stop_on_memory_pressure", True
        )):
            raise _AutoSearchMemoryPressureError(
                "Auto Research cannot safely start because "
                f"{initial_pressure}. RSS trend alone did not trigger this stop."
            )

        trial_counter = 0

        def evaluate(
            parameters: Dict[str, Any],
            *,
            phase: str,
            source: str,
            changed: Sequence[str],
            group: str = "",
            seed: Optional[int] = None,
            epochs: Optional[int] = None,
            suffix: str = "",
            enforce_required_targets: bool = True,
            comparison_reference: Optional[dict] = None,
            establish_reference: bool = False,
            capture_window: Optional[dict] = None,
        ) -> "Optional[float]":
            """Run one short trial and convert failures into an explicit score."""
            nonlocal trial_counter
            trial_counter += 1
            cfg = self._build_trial_cfg(
                parameters,
                trial_counter,
                seed=seed,
                epochs=epochs,
                suffix=suffix,
            )
            changed_text = ", ".join(
                f"{name}={_fmt_p(parameters[name])}"
                for name in changed if name in parameters
            ) or "fixed baseline"
            log(
                f"[{_now()}] Auto Research {phase} {trial_counter}/{planned_total} "
                f"[{source}{'/' + group if group else ''}]: {changed_text}"
            )
            metric_history: List[Dict[str, Any]] = []
            trial_state: Dict[str, Any] = {"stop": False}
            progress = self._make_progress(
                pq_put,
                trial_counter,
                planned_total,
                phase,
                metrics_sink=metric_history,
                trial_state=trial_state,
                auto_cfg=self.auto_cfg,
            )
            pre_trial_snapshot = _memory_snapshot(memory_device)
            pre_trial_pressure = pressure_reason(pre_trial_snapshot)
            if pre_trial_pressure is not None and bool(getattr(
                self.auto_cfg, "hard_stop_on_memory_pressure", True
            )):
                raise _AutoSearchMemoryPressureError(
                    f"Auto Research cannot start {phase} trial {trial_counter} "
                    f"because {pre_trial_pressure}."
                )
            cancelled = False
            try:
                _checkpoint, raw_score = self._train_candidate(
                    cfg,
                    log,
                    progress,
                    lambda: bool(stop_flag() or trial_state.get("stop", False)),
                    data_cache,
                )
                if trial_state.get("memory_pressure_reason"):
                    raise _AutoSearchMemoryPressureError(
                        "Auto Research hard-stopped because "
                        f"{trial_state.get('abort_reason')}"
                    )
                if stop_flag():
                    cancelled = True
                if trial_state.get("abort_reason"):
                    raise FloatingPointError(
                        f"trial rejected: {trial_state['abort_reason']}"
                    )
                if not cancelled:
                    raw_score = float(raw_score)
                    if not math.isfinite(raw_score):
                        raise FloatingPointError(
                            "trial returned a non-finite validation score"
                        )
                    if int(trial_state.get("memory_warning_count", 0)) > 0:
                        log(
                            f"[{_now()}] WARN: Auto Research {phase} trial "
                            f"recorded {trial_state['memory_warning_count']} RSS "
                            f"trend warning(s); peak delta="
                            f"{float(trial_state.get('max_memory_growth_mib', 0.0)):.1f} MiB "
                            "(diagnostic only; RSS growth does not reject trials)."
                        )
                    if self.metric_calibration_available:
                        if establish_reference and comparison_reference is not None:
                            comparison_reference.update(self._paired_validation_reference(metric_history))
                        calibration = comparison_reference or {
                            "coverage": self.score_coverage, "required_limits": self.required_target_limits,
                        }
                        score, selected_window = self._score_metric_history(
                            metric_history, scales=self.score_scales, coverage=calibration["coverage"],
                            required_limits=calibration["required_limits"] if enforce_required_targets else None,
                        )
                        if selected_window is None or not math.isfinite(score):
                            guard = "required-target guard or validation coverage"
                            raise FloatingPointError(
                                f"trial has no finite calibrated score after {guard}"
                            )
                        if capture_window is not None:
                            capture_window.update(selected_window)
                        log(
                            f"[{_now()}] Auto Research {phase} calibrated score={score:.9g} "
                            f"over epochs {selected_window['epoch_start']}-"
                            f"{selected_window['epoch_end']} (trainer score={raw_score:.6g})."
                        )
                    else:
                        score = raw_score
            except _AutoSearchMemoryPressureError:
                raise
            except Exception as exc:
                score = float("inf")
                log(
                    f"[{_now()}] Auto Research {phase} {trial_counter}: FAILED "
                    f"[{source}] {type(exc).__name__}: {exc}."
                )
            finally:
                record_trial_memory(
                    path=cfg.out_ckpt,
                    pre_trial=pre_trial_snapshot,
                    trial=trial_counter,
                    phase=phase,
                    source=source,
                )
            if cancelled:
                return None
            return score

        # Baseline trial using the current GUI parameters.
        log(
            f"[{_now()}] Auto Research: baseline + {len(sensitivity_plan)} "
            f"one-factor trials + up to {refinement_budget} group refinements "
            "(pre-coverage upper bound); "
            f"subset={self.effective_subset_fraction:.2%}"
            + (
                f" (requested {float(self.auto_cfg.subset_fraction):.2%}, auto-raised)"
                if bool(self.subset_diagnostics.get("adjusted", False)) else ""
            )
            + ", "
            f"epochs={self.auto_cfg.trial_epochs}."
        )
        log(
            f"[{_now()}] Auto Research memory policy: epoch RSS trends are "
            "warning-only; every trial is measured after GC/cache cleanup; "
            f"hard stop requires system available <"
            f"{100.0 * float(getattr(self.auto_cfg, 'memory_min_available_fraction', 0.08)):.1f}%, "
            f"process RSS >"
            f"{100.0 * float(getattr(self.auto_cfg, 'memory_max_process_fraction', 0.80)):.1f}% "
            f"of physical memory, or accelerator memory >"
            f"{100.0 * float(getattr(self.auto_cfg, 'memory_max_accelerator_fraction', 0.90)):.1f}% "
            "of its recommended/device capacity."
        )
        if bool(self.subset_diagnostics.get("adjusted", False)):
            log(
                f"[{_now()}] Auto Research raised Sample % before training: "
                f"{100.0 * float(self.auto_cfg.subset_fraction):.3g}% -> "
                f"{100.0 * self.effective_subset_fraction:.3g}% "
                f"({self.subset_diagnostics.get('estimated_sampled_structures', 0)} "
                "estimated sampled structures)."
            )
        if bool(self.subset_diagnostics.get("exact_preflight", False)):
            log(
                f"[{_now()}] Auto Research exact validation preflight: "
                f"train={self.subset_diagnostics.get('exact_train_structures', 0)} "
                f"val={self.subset_diagnostics.get('exact_validation_structures', 0)} "
                f"required_labels={json.dumps(self.subset_diagnostics.get('exact_required_validation_counts', {}), sort_keys=True)} "
                f"skipped_dimensions={self.subset_diagnostics.get('preflight_skipped_loss_params', [])}."
            )
        if self.subset_diagnostics.get("native_fixed_splits"):
            log(
                f"[{_now()}] Auto Research native sample: "
                f"optimizer updates/epoch {self.subset_diagnostics['requested_optimizer_updates_per_epoch']} "
                f"→ {self.subset_diagnostics['exact_native_optimizer_updates_per_epoch']}; "
                f"labelled validation structures "
                f"{self.subset_diagnostics['exact_native_labelled_structures']['val']}."
            )
        if self.subset_diagnostics.get("warnings"):
            log(
                f"[{_now()}] WARN: Auto Research subset confidence is limited: "
                + "; ".join(self.subset_diagnostics["warnings"])
                + ". Increase Sample % before treating small score differences as physical."
            )
        baseline_cfg = self._build_trial_cfg(current, trial_idx=0)
        baseline_history: List[Dict[str, Any]] = []
        baseline_state: Dict[str, Any] = {"stop": False}
        baseline_progress = self._make_progress(
            pq_put,
            0,
            planned_total,
            "baseline",
            metrics_sink=baseline_history,
            trial_state=baseline_state,
            auto_cfg=self.auto_cfg,
        )
        baseline_pre_snapshot = _memory_snapshot(memory_device)
        baseline_pre_pressure = pressure_reason(baseline_pre_snapshot)
        if baseline_pre_pressure is not None and bool(getattr(
            self.auto_cfg, "hard_stop_on_memory_pressure", True
        )):
            raise _AutoSearchMemoryPressureError(
                "Auto Research cannot start the baseline because "
                f"{baseline_pre_pressure}."
            )
        try:
            try:
                _checkpoint, raw_baseline_score = self._train_candidate(
                    baseline_cfg,
                    log,
                    baseline_progress,
                    lambda: bool(stop_flag() or baseline_state.get("stop", False)),
                    data_cache,
                )
                if baseline_state.get("memory_pressure_reason"):
                    raise _AutoSearchMemoryPressureError(
                        "Auto Research hard-stopped because "
                        f"{baseline_state.get('abort_reason')}"
                    )
            except _AutoSearchMemoryPressureError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    "AutoSearch baseline failed with the currently selected "
                    f"architecture and parameters: {type(exc).__name__}: {exc}"
                ) from exc
        finally:
            record_trial_memory(
                path=baseline_cfg.out_ckpt,
                pre_trial=baseline_pre_snapshot,
                trial=0,
                phase="baseline",
                source="paired-reference",
            )
        if stop_flag():
            log(f"[{_now()}] Auto Research: stopped during baseline trial.")
            return dict(current), float("inf")
        if baseline_state.get("abort_reason"):
            raise FloatingPointError(
                "AutoSearch baseline is not safe for repeated trials: "
                f"{baseline_state['abort_reason']}"
            )
        raw_baseline_score = float(raw_baseline_score)
        if not math.isfinite(raw_baseline_score):
            raise FloatingPointError(
                "AutoSearch baseline returned a non-finite validation score."
            )
        if int(baseline_state.get("memory_warning_count", 0)) > 0:
            log(
                f"[{_now()}] WARN: Auto Research baseline retained after "
                f"{baseline_state['memory_warning_count']} RSS trend warning(s); "
                f"peak delta={float(baseline_state.get('max_memory_growth_mib', 0.0)):.1f} MiB "
                "(diagnostic only; RSS growth does not reject trials)."
            )
        dropped_targets: List[str] = []
        if baseline_history:
            baseline_score, baseline_window, dropped_targets = (
                self._calibrate_from_baseline(baseline_history)
            )
            self.metric_calibration_available = True
        else:
            # Keep the engine testable with external/custom training callables
            # that predate metrics progress events. Real ``train_dual_layer``
            # always emits those events and therefore takes the calibrated path.
            baseline_score = raw_baseline_score
            baseline_window = {"epoch_start": 0, "epoch_end": 0, "values": {}}
            self.score_targets = tuple(name for name in self.validation_targets
                                       if not _is_diagnostic_metric(name))
            self.score_scales = {
                target: _resolve_validation_mae_scale(target)
                for target in self.score_targets
            }
            self.score_coverage = {}
            self.required_target_references = {}
            self.required_target_limits = {}
            self.metric_calibration_available = False
            log(
                f"[{_now()}] Auto Research did not receive validation metrics; "
                "using legacy scalar trial scores without target calibration."
            )
        unsupported_loss_params = {
            parameter
            for parameter in self._params
            if parameter in self.LOSS_PARAM_TO_TARGET
            and self.metric_calibration_available
            and self.LOSS_PARAM_TO_TARGET[parameter] not in self.score_targets
        }
        unsupported_loss_params.update(self.preflight_skipped_loss_params)
        if unsupported_loss_params:
            self._params = [
                parameter for parameter in self._params
                if parameter not in unsupported_loss_params
            ]
        sensitivity_plan = self._sensitivity_plan(current)
        planned_total = len(sensitivity_plan) + refinement_budget + 2
        if self.metric_calibration_available:
            log(
                f"[{_now()}] Auto Research baseline calibrated score={baseline_score:.6g} "
                f"over epochs {baseline_window['epoch_start']}-{baseline_window['epoch_end']} "
                f"(trainer score={raw_baseline_score:.6g}); targets={list(self.score_targets)}."
            )
            log(
                f"[{_now()}] Auto Research frozen calibration: "
                f"scales={json.dumps({name: round(value, 6) for name, value in self.score_scales.items()}, sort_keys=True)} "
                f"coverage={json.dumps(self.score_coverage, sort_keys=True)} "
                f"required_references={json.dumps({name: round(value, 6) for name, value in self.required_target_references.items()}, sort_keys=True)} "
                f"required_limits={json.dumps({name: round(value, 6) for name, value in self.required_target_limits.items()}, sort_keys=True)}."
            )
        else:
            log(
                f"[{_now()}] Auto Research baseline legacy scalar score={baseline_score:.6g}."
            )
        if dropped_targets or unsupported_loss_params:
            log(
                f"[{_now()}] Auto Research excluded insufficiently covered targets="
                f"{sorted(set(dropped_targets))}; skipped dimensions="
                f"{sorted(unsupported_loss_params)}."
            )
        log(
            f"[{_now()}] Auto Research effective plan: {len(sensitivity_plan)} "
            f"one-factor trials + up to {refinement_budget} group refinements + "
            "paired confirmation."
        )

        best_observed_params = dict(current)
        best_observed_score = float(baseline_score)
        score_resolution = max(0., float(self.auto_cfg.min_relative_effect)) * _search_effect_scale(baseline_score)
        measured = [(dict(current), best_observed_score)]
        _auto_emit(
            pq_put, 0, planned_total, best_observed_score, baseline_score,
            best_observed_params, current, improved=False,
            phase="baseline", source="paired-reference",
        )

        def consider(parameters: Dict[str, Any], score: float) -> bool:
            nonlocal best_observed_params, best_observed_score
            if math.isfinite(score) and score < best_observed_score:
                best_observed_params = dict(parameters)
                best_observed_score = float(score)
                return True
            return False

        # Phase 1: one-factor sensitivity screen. Each experiment starts from
        # ``current`` instead of the last winner, so its delta is independently
        # attributable to one editable parameter under the selected mixed model.
        for name, value in sensitivity_plan:
            if stop_flag():
                log(f"[{_now()}] Auto Research: stopped during sensitivity screening.")
                return dict(current), float("inf")
            candidate = self._constrain_cutoff_pair({**current, name: value})
            candidate_window = {}
            score = evaluate(
                candidate,
                phase="sensitivity",
                source="one-factor",
                changed=(name,),
                group=self.parameter_group(name),
                capture_window=candidate_window,
            )
            if score is None:
                return dict(current), float("inf")
            measured.append((dict(candidate), float(score)))
            record = self.sensitivity_results.setdefault(
                name,
                {
                    "parameter": name,
                    "group": self.parameter_group(name),
                    "reference": self._plain_value(current[name]),
                    "trials": [],
                },
            )
            task = self.LOSS_PARAM_TO_TARGET.get(name)
            record["trials"].append(
                {
                    "value": self._plain_value(candidate[name]),
                    "score": float(score) if math.isfinite(score) else None,
                    "target_mae": candidate_window.get("values", {}).get(task),
                }
            )
            finite_trials = [
                entry for entry in record["trials"]
                if entry["score"] is not None and math.isfinite(float(entry["score"]))
            ]
            failures = len(record["trials"]) - len(finite_trials)
            if finite_trials:
                best_trial = min(finite_trials, key=lambda entry: float(entry["score"]))
                parameter_best_score = float(best_trial["score"])
                record["best_value"] = self._plain_value(best_trial["value"])
                record["best_score"] = parameter_best_score
                absolute_effect = float(baseline_score) - parameter_best_score
                record["absolute_effect"] = absolute_effect
                record["baseline_score"] = float(baseline_score)
                record["relative_effect"] = absolute_effect / _search_effect_scale(baseline_score)
                task_reference = baseline_window.get("values", {}).get(task)
                task_candidate = best_trial["target_mae"]
                if task_reference is not None and task_candidate is not None:
                    record["target_effect"] = {
                        "name": task, "baseline": task_reference, "candidate": task_candidate,
                        "relative": (task_reference - task_candidate) / _search_effect_scale(task_reference),
                    }
            else:
                record["best_value"] = self._plain_value(current[name])
                record["best_score"] = float("inf")
                record["absolute_effect"] = float("-inf")
                record["relative_effect"] = float("-inf")
            record["failure_rate"] = failures / float(max(1, len(record["trials"])))
            effect = float(record["absolute_effect"])
            resolved = bool(finite_trials and abs(effect) > score_resolution)
            record["confidence"] = ("screened" if resolved else "below resolution" if finite_trials else "failed")
            record["status"] = (
                "beneficial" if resolved and effect > 0.0
                else "neutral_or_adverse" if finite_trials else "unstable"
            )
            improved = consider(candidate, score)
            _auto_emit(
                pq_put, trial_counter, planned_total, best_observed_score, score,
                best_observed_params, candidate, improved,
                phase="sensitivity", source="one-factor", changed_params=(name,),
                group=self.parameter_group(name), sensitivity=copy.deepcopy(record),
            )

        groups = self._selected_refinement_groups(baseline_score)
        selected_groups = [
            {"group": group, "parameters": list(parameters)}
            for group, parameters in groups
        ]
        if groups:
            log(
                f"[{_now()}] Auto Research sensitivity selected "
                + "; ".join(
                    f"{group}({', '.join(parameters)})"
                    for group, parameters in groups
                )
                + "."
            )
        else:
            log(f"[{_now()}] Auto Research sensitivity found no refinable dimensions.")

        # Phase 2: cover distinct groups before adaptive spending. A local GP
        # stays on the baseline slice, so one-factor observations are valid
        # initial data and never cost a second training run.
        refinement_remaining = refinement_budget
        states = []
        for label, names in groups:
            space = {name: self.search_space[name] for name in names}
            local = _BayesianCore(names, space)
            outside = tuple(name for name in current if name not in names)
            matching = [(candidate, score) for candidate, score in measured if math.isfinite(score)
                        and all(self._values_equal(candidate[name], current[name]) for name in outside)]
            for candidate, score in matching:
                local.add_observation(candidate, score)
            states.append({"group": label, "names": names, "bo": local,
                           "reused_observations": len(matching), "trials": 0, "seconds": 0.,
                           "lbfgsb_attempts": 0, "best_score": min((score for _, score in matching), default=baseline_score),
                           "sources": collections.Counter()})

        mix_names = list(dict.fromkeys(name for _, names in groups for name in names))
        mix_quota = max(1, refinement_budget // 3) if refinement_budget >= 3 and len(mix_names) >= 2 else 0
        mixed = {"group": "mixed_subspaces", "names": mix_names, "trials": 0, "seconds": 0.,
                 "reused_observations": 0, "lbfgsb_attempts": 0, "subspaces": [],
                 "best_score": baseline_score, "sources": collections.Counter()}
        exposure = collections.Counter()
        used_subspaces = collections.Counter()
        exhausted = set()

        def distinct(candidate):
            return not any(all(self._values_equal(candidate[name], existing[name]) for name in self._params)
                           for existing, _ in measured)

        def priority(state):
            # Gain and uncertainty are both in baseline-normalized units.
            # Give expensive trials a soft penalty after their measured cost
            # is available. It cannot displace first-pass group coverage.
            scale = max(1., abs(float(baseline_score)))
            gain = max(0., (baseline_score - state["best_score"]) / scale)
            trials = state["trials"]
            mean_cost = state["seconds"] / max(1, trials)
            typical = np.median([item["seconds"] / item["trials"] for item in states if item["trials"]]) if trials else 1.
            cost = max(.5, mean_cost / max(float(typical), 1e-9)) if trials else 1.
            return (gain + .025 / math.sqrt(1. + trials)) / math.sqrt(cost)

        while refinement_remaining > 0 and not stop_flag():
            available = [state for state in states if state["group"] not in exhausted]
            can_mix = mix_quota > 0 and mixed["group"] not in exhausted
            spent = refinement_budget - refinement_remaining
            due = (spent + 1) * mix_quota // max(1, refinement_budget)
            prefer_mix = can_mix and (not available or mixed["trials"] < due)
            subspace = None
            if prefer_mix:
                state = mixed
                proposal = None
                # Vary arity and membership independently of the physical groups.
                # Balance marginal coverage and favor previously unseen combinations.
                width = min(len(mix_names), max(2, int(self.auto_cfg.max_group_dimensions)))
                for _ in range(8):
                    draws = []
                    for _draw in range(16):
                        tie_order = rng.permutation(len(mix_names))
                        pool = [mix_names[int(i)] for i in tie_order]
                        size = int(rng.integers(2, width + 1))
                        picked = sorted(pool, key=exposure.__getitem__)[:size]
                        draws.append(tuple(sorted(picked)))
                    subspace = min(draws, key=lambda names: (used_subspaces[names],
                                                           np.mean([exposure[name] for name in names])))
                    used_subspaces[subspace] += 1
                    center = best_observed_params if mixed["trials"] % 2 else current
                    local = _BayesianCore(list(subspace), {name: self.search_space[name] for name in subspace})
                    outside = [name for name in self._params if name not in subspace]
                    for params, score in measured:
                        if all(self._values_equal(params[name], center[name]) for name in outside):
                            local.add_observation(params, score)
                    def valid_mix(draw):
                        candidate = self._constrain_cutoff_pair({**center, **draw})
                        changes = sum(not self._values_equal(candidate[name], center[name]) for name in subspace)
                        return changes >= 2 and distinct(candidate)

                    partial, source = local.suggest(
                        rng, min_score_span=score_resolution, explore=mixed["trials"] % 3 == 0,
                        accepts=valid_mix,
                    )
                    if partial is not None:
                        proposal = self._constrain_cutoff_pair({**center, **partial})
                        state["lbfgsb_attempts"] += local.last_lbfgsb_attempts
                        state["reused_observations"] += len(local._y)
                        source = "mixed-" + source
                        break
            elif available:
                initial = [state for state in available if not state["trials"]]
                cap = max(1, math.ceil((refinement_budget - mix_quota) / 2))
                active = [state for state in available if state["trials"] < cap] or available
                state = initial[0] if initial else max(active, key=priority)
                names = state["names"]
                anchor = self._constrain_cutoff_pair({
                    **current, **{name: self.sensitivity_results[name]["best_value"] for name in names}})
                if not state["trials"] and distinct(anchor):
                    proposal, source = anchor, "group-anchor"
                else:
                    partial, source = state["bo"].suggest(
                        rng, min_score_span=score_resolution, explore=state["trials"] % 3 == 0,
                        accepts=lambda draw: distinct(self._constrain_cutoff_pair({**current, **draw})))
                    state["lbfgsb_attempts"] += state["bo"].last_lbfgsb_attempts
                    proposal = self._constrain_cutoff_pair({**current, **partial}) if partial is not None else None
            else:
                break
            if proposal is None:
                exhausted.add(state["group"])
                continue
            if state is mixed:
                exposure.update(subspace)
                state["subspaces"].append(list(subspace))
                log(f"[{_now()}] Auto Research mixed subspace " + ", ".join(subspace))
            changed = tuple(name for name in self._params if not self._values_equal(proposal[name], current[name]))
            start = time.monotonic()
            score = evaluate(proposal, phase="group_refinement", source=source, changed=changed, group=state["group"])
            state["seconds"] += time.monotonic() - start
            refinement_remaining -= 1
            state["trials"] += 1
            state["sources"][source] += 1
            if score is None:
                return dict(current), float("inf")
            measured.append((dict(proposal), float(score)))
            if math.isfinite(score):
                state["best_score"] = min(state["best_score"], score)
                if state is not mixed:
                    state["bo"].add_observation(proposal, score)
            improved = consider(proposal, score)
            _auto_emit(pq_put, trial_counter, planned_total, best_observed_score, score,
                       best_observed_params, proposal, improved, phase="group_refinement",
                       source=source, changed_params=changed, group=state["group"])

        refinement_allocation = [
            {key: state[key] for key in ("group", "names", "trials", "seconds", "best_score",
                                        "reused_observations", "sources", "lbfgsb_attempts")}
            for state in states + ([mixed] if mix_quota else [])]
        if mix_quota:
            refinement_allocation[-1]["subspaces"] = mixed["subspaces"]
        if refinement_allocation:
            log(f"[{_now()}] Auto Research refinement allocation: " + ", ".join(
                f"{state['group']} {state['trials']} trials/{state['seconds']:.1f}s"
                for state in refinement_allocation))

        # Phase 3: a candidate cannot become the GUI's "best" value until the
        # same short protocol reproduces its advantage on a different deterministic
        # subset and initialization. Both arms use exactly the same confirmation
        # seed, so the comparison remains paired.
        candidate_changed = any(
            not self._values_equal(best_observed_params.get(name), current.get(name))
            for name in self._params
        )
        confirmation: Dict[str, Any] = {
            "attempted": bool(candidate_changed),
            "confirmed": False,
            "baseline_score": None,
            "candidate_score": None,
            "baseline_aggregate": float(baseline_score),
            "candidate_aggregate": None,
        }
        final_params = dict(current)
        final_score = float(baseline_score)
        if candidate_changed and not stop_flag():
            confirmation_seed = int(self.base_cfg.seed) + int(
                getattr(self.auto_cfg, "confirmation_seed_offset", 104_729)
            )
            confirmation_epochs = max(
                int(self.auto_cfg.trial_epochs),
                int(math.ceil(
                    float(self.auto_cfg.trial_epochs)
                    * max(1.0, float(getattr(
                        self.auto_cfg, "confirmation_epoch_multiplier", 1.5
                    )))
                )),
            )
            log(
                f"[{_now()}] Auto Research confirmation: paired seed="
                f"{confirmation_seed}, epochs={confirmation_epochs}."
            )
            paired_reference = {}
            baseline_confirmation = evaluate(
                current,
                phase="confirmation",
                source="baseline",
                changed=(),
                seed=confirmation_seed,
                epochs=confirmation_epochs,
                suffix="_confirm_baseline",
                enforce_required_targets=False,
                comparison_reference=paired_reference,
                establish_reference=True,
            )
            if baseline_confirmation is None:
                return dict(current), float("inf")
            confirmation["paired_reference"] = dict(paired_reference)
            if paired_reference:
                log(f"[{_now()}] Auto Research paired protected targets: "
                    + json.dumps(paired_reference["required_limits"], sort_keys=True))
            candidate_confirmation = float("inf")
            if math.isfinite(baseline_confirmation):
                candidate_confirmation = evaluate(
                    best_observed_params,
                    phase="confirmation",
                    source="candidate",
                    changed=tuple(
                        name for name in self._params
                        if not self._values_equal(best_observed_params.get(name), current.get(name))
                    ),
                    seed=confirmation_seed,
                    epochs=confirmation_epochs,
                    suffix="_confirm_candidate",
                    comparison_reference=paired_reference,
                )
            if candidate_confirmation is None:
                return dict(current), float("inf")
            confirmation["baseline_score"] = (
                float(baseline_confirmation) if math.isfinite(baseline_confirmation) else None
            )
            confirmation["candidate_score"] = (
                float(candidate_confirmation) if math.isfinite(candidate_confirmation) else None
            )
            if math.isfinite(baseline_confirmation) and math.isfinite(candidate_confirmation):
                baseline_aggregate = 0.5 * (float(baseline_score) + float(baseline_confirmation))
                candidate_aggregate = 0.5 * (
                    float(best_observed_score) + float(candidate_confirmation)
                )
                confirmation["baseline_aggregate"] = baseline_aggregate
                confirmation["candidate_aggregate"] = candidate_aggregate
                minimum_relative_gain = max(
                    0.0, float(self.auto_cfg.min_relative_effect)
                )
                initial_required_gain = paired_required_gain = 0.0
                aggregate_required_gain = minimum_relative_gain * _search_effect_scale(baseline_aggregate)
                initial_pass = (
                    float(best_observed_score)
                    < float(baseline_score) - initial_required_gain
                )
                paired_pass = (
                    float(candidate_confirmation)
                    < float(baseline_confirmation) - paired_required_gain
                )
                aggregate_pass = (
                    candidate_aggregate
                    < baseline_aggregate - aggregate_required_gain
                )
                confirmation.update({
                    "initial_delta": float(baseline_score) - float(best_observed_score),
                    "paired_delta": float(baseline_confirmation) - float(candidate_confirmation),
                    "aggregate_delta": baseline_aggregate - candidate_aggregate,
                    "initial_required_gain": initial_required_gain,
                    "paired_required_gain": paired_required_gain,
                    "aggregate_required_gain": aggregate_required_gain,
                    "initial_pass": initial_pass,
                    "paired_pass": paired_pass,
                    "aggregate_pass": aggregate_pass,
                })
                log(
                    f"[{_now()}] Auto Research comparison gains "
                    f"screen={_search_effect_percent(confirmation['initial_delta'] / _search_effect_scale(baseline_score))}, "
                    f"paired={_search_effect_percent(confirmation['paired_delta'] / _search_effect_scale(baseline_confirmation))}, "
                    f"mean={_search_effect_percent(confirmation['aggregate_delta'] / _search_effect_scale(baseline_aggregate))} "
                    f"(required mean gain {minimum_relative_gain:.4%})."
                )
                if initial_pass and paired_pass and aggregate_pass:
                    final_params = dict(best_observed_params)
                    final_score = float(candidate_aggregate)
                    confirmation["confirmed"] = True
                    log(
                        f"[{_now()}] Auto Research confirmation accepted candidate: "
                        f"{candidate_aggregate:.6g} vs baseline {baseline_aggregate:.6g}."
                    )
                else:
                    final_score = float(baseline_aggregate)
                    log(
                        f"[{_now()}] Auto Research confirmation rejected the provisional "
                        "winner; retaining the baseline configuration "
                        f"(initial_pass={initial_pass}, paired_pass={paired_pass}, "
                        f"aggregate_pass={aggregate_pass})."
                    )
            else:
                log(
                    f"[{_now()}] Auto Research confirmation was non-finite; "
                    "retaining the baseline configuration."
                )
            _auto_emit(
                pq_put, trial_counter, planned_total, final_score,
                float(candidate_confirmation), final_params, best_observed_params,
                improved=bool(confirmation["confirmed"]), phase="confirmation",
                source="paired-holdout", changed_params=tuple(
                    name for name in self._params
                    if not self._values_equal(best_observed_params.get(name), current.get(name))
                ), confirmation=confirmation,
            )

        self.last_report = {
            "strategy": "budgeted_screen_then_physical_and_randomized_subspaces",
            "refinement_allocation": refinement_allocation,
            "mixed_parameter_exposure": dict(exposure),
            "score_policy": (
                "baseline_calibrated_terminal_window_pareto_guard"
                if self.metric_calibration_available
                else "legacy_scalar_fallback"
            ),
            "metric_calibration_available": bool(self.metric_calibration_available),
            "score_targets": list(self.score_targets),
            "score_scales": dict(self.score_scales),
            "score_coverage": dict(self.score_coverage),
            "required_targets": list(self.required_targets),
            "required_target_references": dict(self.required_target_references),
            "required_target_limits": dict(self.required_target_limits),
            "dropped_targets": list(dropped_targets),
            "skipped_loss_dimensions": sorted(unsupported_loss_params),
            "score_smoothing_window": int(getattr(
                self.auto_cfg, "score_smoothing_window", 3
            )),
            "subset_diagnostics": dict(self.subset_diagnostics),
            "baseline_memory": {
                "trend_warnings": int(baseline_state.get("memory_warning_count", 0)),
                "peak_growth_mib": float(
                    baseline_state.get("max_memory_growth_mib", 0.0)
                ),
                "rss_policy": "warn_only",
                "hard_limit_mib": None,
                "legacy_rss_limit_mib": float(getattr(
                    self.auto_cfg, "max_trial_memory_growth_mib", 1024.0
                )),
                "legacy_rss_rejection_ignored": True,
                "pressure_observations": int(
                    baseline_state.get("memory_pressure_observations", 0)
                ),
            },
            "memory_policy": {
                "rss_delta_action": "warn_only",
                "hard_stop_on_pressure": bool(getattr(
                    self.auto_cfg, "hard_stop_on_memory_pressure", True
                )),
                "minimum_system_available_fraction": float(getattr(
                    self.auto_cfg, "memory_min_available_fraction", 0.08
                )),
                "maximum_process_rss_fraction": float(getattr(
                    self.auto_cfg, "memory_max_process_fraction", 0.80
                )),
                "maximum_accelerator_fraction": float(getattr(
                    self.auto_cfg, "memory_max_accelerator_fraction", 0.90
                )),
                "epoch_pressure_consecutive_checks": max(1, int(getattr(
                    self.auto_cfg, "memory_pressure_consecutive_checks", 2
                ))),
                "cross_trial_action": "warn_only",
            },
            "trial_memory_records": copy.deepcopy(trial_memory_records),
            "cross_trial_memory_assessment": copy.deepcopy(cross_trial_memory),
            "baseline_score": float(baseline_score),
            "planned_trials": int(planned_total),
            "executed_trials": int(trial_counter),
            "sensitivity_trials": int(len(sensitivity_plan)),
            "budget_screening": bool(self.auto_cfg.budget_screening),
            "refinement_budget": int(refinement_budget),
            "refinement_executed": int(refinement_budget - refinement_remaining),
            "selected_groups": selected_groups,
            "sensitivity": copy.deepcopy(self.sensitivity_results),
            "confirmation": dict(confirmation),
            "final_score": float(final_score),
            "final_confirmed": bool(confirmation["confirmed"]),
        }
        log(
            f"[{_now()}] Auto Research complete. "
            f"{'Confirmed' if confirmation['confirmed'] else 'Baseline retained'} "
            f"normalized score={final_score:.6g}"
        )
        log(f"[{_now()}] Best params: {final_params}")
        return final_params, final_score
