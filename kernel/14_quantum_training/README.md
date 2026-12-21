# Fitting electronic and vibrational observables

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_models.py`](01_band_models.py) | 58817–59777 | Orbital initialization, basis selection and band fitting |
| [`02_lattice_models.py`](02_lattice_models.py) | 59778–60234 | Electronic fitting and harmonic force constants |
| [`03_moments.py`](03_moments.py) | 60235–61149 | Moment constraints and fitting of phonon spectra |
| [`04_phonon_losses.py`](04_phonon_losses.py) | 61150–61790 | Dynamical matrices, band dispersion and spectral objectives |
| [`05_vertex_fit.py`](05_vertex_fit.py) | 61791–62483 | Scattering amplitudes and coupling to lattice distortions |
| [`06_symmetry_sectors.py`](06_symmetry_sectors.py) | 62484–63062 | Symmetry-resolved fitting and band ensembles |
| [`07_integration.py`](07_integration.py) | 63063–63811 | Symmetry stars, optical integration rules and error estimates |
| [`08_dispersion.py`](08_dispersion.py) | 63812–64893 | Orbital parameters, band dispersion and quantum losses |
| [`09_transitions.py`](09_transitions.py) | 64894–65423 | Optical supervision, diagnostics and grid preparation |

## Orbital initialization, basis selection and band fitting

<details>
<summary>Definitions in 01_band_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_block`](01_band_models.py#L6) | 58822 |
| [`_band_ligand_trial`](01_band_models.py#L22) | 58838 |
| [`_band_isolated_manifold`](01_band_models.py#L85) | 58901 |
| [`_band_shell_trial`](01_band_models.py#L166) | 58982 |
| [`_band_elemental_trial`](01_band_models.py#L231) | 59047 |
| [`_band_sd_trial`](01_band_models.py#L282) | 59098 |
| [`_band_extended_trial`](01_band_models.py#L323) | 59139 |
| [`_band_atomic_observation`](01_band_models.py#L373) | 59189 |
| [`_band_closed_subshell_trial`](01_band_models.py#L422) | 59238 |
| [`_band_rank_transport`](01_band_models.py#L464) | 59280 |
| [`_band_deep_shells`](01_band_models.py#L480) | 59296 |
| [`_band_multiplet_order`](01_band_models.py#L519) | 59335 |
| [`_band_integrated_counts`](01_band_models.py#L566) | 59382 |
| [`_band_atomic_centres`](01_band_models.py#L627) | 59443 |
| [`_band_radial_trial`](01_band_models.py#L684) | 59500 |
| [`_band_training_trial`](01_band_models.py#L720) | 59536 |
| [`_band_prior_template`](01_band_models.py#L812) | 59628 |
| [`_apply_band_training_trial`](01_band_models.py#L829) | 59645 |
| [`_band_bond_trial`](01_band_models.py#L847) | 59663 |
| [`_epc_stretch_trial`](01_band_models.py#L942) | 59758 |

</details>

## Electronic fitting and harmonic force constants

<details>
<summary>Definitions in 02_lattice_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_quantum_first_trial`](02_lattice_models.py#L4) | 59781 |
| [`_epc_schedule`](02_lattice_models.py#L54) | 59831 |
| [`_band_training_view`](02_lattice_models.py#L71) | 59848 |
| [`_dynamical_objective`](02_lattice_models.py#L150) | 59927 |
| [`_attach_internal_work`](02_lattice_models.py#L189) | 59966 |
| [`_internal_work_columns`](02_lattice_models.py#L198) | 59975 |
| [`_moment_edge_jet`](02_lattice_models.py#L214) | 59991 |
| [`_moment_force_blocks`](02_lattice_models.py#L246) | 60023 |
| [`_collect_ifc`](02_lattice_models.py#L295) | 60072 |
| [`HarmonicForceConstants`](02_lattice_models.py#L332) | 60109 |
| [`HarmonicForceConstants.iter_dynamical`](02_lattice_models.py#L345) | 60122 |
| [`HarmonicForceConstants.dynamical_matrix`](02_lattice_models.py#L390) | 60167 |
| [`generate_force_constants`](02_lattice_models.py#L396) | 60173 |

</details>

## Moment constraints and fitting of phonon spectra

<details>
<summary>Definitions in 03_moments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_moment_response_design`](03_moments.py#L3) | 60237 |
| [`_moment_constrained_update`](03_moments.py#L77) | 60311 |
| [`_moment_observables`](03_moments.py#L120) | 60354 |
| [`_moment_acoustic_metric`](03_moments.py#L138) | 60372 |
| [`refine_dynamical_readout`](03_moments.py#L189) | 60423 |
| [`_phonon_grid_rows`](03_moments.py#L281) | 60515 |
| [`_phonon_reference_charge`](03_moments.py#L301) | 60535 |
| [`_phonon_reference_screening`](03_moments.py#L325) | 60559 |
| [`_polar_screening_floor`](03_moments.py#L365) | 60599 |
| [`_phonon_polar_ceiling`](03_moments.py#L376) | 60610 |
| [`_phonon_bound_keys`](03_moments.py#L421) | 60655 |
| [`_phonon_source_rank`](03_moments.py#L435) | 60669 |
| [`_phonon_trace_ceilings`](03_moments.py#L448) | 60682 |
| [`_phonon_trace_defect`](03_moments.py#L514) | 60748 |
| [`_phonon_moment_floor`](03_moments.py#L530) | 60764 |
| [`_phonon_internal_order`](03_moments.py#L555) | 60789 |
| [`_phonon_soft_frequency`](03_moments.py#L562) | 60796 |
| [`_phonon_envelope_loss`](03_moments.py#L567) | 60801 |
| [`_phonon_spectral_residual`](03_moments.py#L622) | 60856 |
| [`_phonon_frequency_term`](03_moments.py#L675) | 60909 |
| [`_TraceColumns`](03_moments.py#L719) | 60953 |
| [`_TraceColumns.__len__`](03_moments.py#L726) | 60960 |
| [`_TraceColumns.__getitem__`](03_moments.py#L729) | 60963 |
| [`_pes_trace_mean`](03_moments.py#L738) | 60972 |
| [`_phonon_envelope_budget`](03_moments.py#L785) | 61019 |
| [`_phonon_dense_probe`](03_moments.py#L808) | 61042 |
| [`_phonon_trace_training_term`](03_moments.py#L814) | 61048 |

</details>

## Dynamical matrices, band dispersion and spectral objectives

<details>
<summary>Definitions in 04_phonon_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dynamical_training_term`](04_phonon_losses.py#L3) | 61152 |
| [`_phonon_stationary_masks`](04_phonon_losses.py#L90) | 61239 |
| [`_phonon_stationarity`](04_phonon_losses.py#L121) | 61270 |
| [`_equilibrium_metrics`](04_phonon_losses.py#L158) | 61307 |
| [`_stratified_q_indices`](04_phonon_losses.py#L171) | 61320 |
| [`_epc_training_view`](04_phonon_losses.py#L204) | 61353 |
| [`_quantum_weight`](04_phonon_losses.py#L319) | 61468 |
| [`_quantum_select_columns`](04_phonon_losses.py#L328) | 61477 |
| [`_quantum_block_rows`](04_phonon_losses.py#L343) | 61492 |
| [`_band_resolvent_measure`](04_phonon_losses.py#L364) | 61513 |
| [`_band_resolvent_term`](04_phonon_losses.py#L386) | 61535 |
| [`_band_spectral_distance`](04_phonon_losses.py#L391) | 61540 |
| [`_dispersion_profiles`](04_phonon_losses.py#L414) | 61563 |
| [`_dispersion_moments`](04_phonon_losses.py#L453) | 61602 |
| [`_band_dispersion_alignment`](04_phonon_losses.py#L458) | 61607 |
| [`_band_centered_term`](04_phonon_losses.py#L475) | 61624 |
| [`_band_mesh_edges`](04_phonon_losses.py#L489) | 61638 |
| [`_band_change_plan`](04_phonon_losses.py#L530) | 61679 |
| [`_band_change_term`](04_phonon_losses.py#L575) | 61724 |
| [`_frontier_shape`](04_phonon_losses.py#L583) | 61732 |
| [`_band_edge_balance`](04_phonon_losses.py#L607) | 61756 |
| [`_band_fermi_reference`](04_phonon_losses.py#L613) | 61762 |
| [`_band_fermi_penalty`](04_phonon_losses.py#L638) | 61787 |

</details>

## Scattering amplitudes and coupling to lattice distortions

<details>
<summary>Definitions in 05_vertex_fit.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_EPCStretchChart`](05_vertex_fit.py#L3) | 61793 |
| [`_EPCStretchChart.__init__`](05_vertex_fit.py#L11) | 61801 |
| [`_EPCStretchChart.lift`](05_vertex_fit.py#L92) | 61882 |
| [`_EPCStretchChart.incident`](05_vertex_fit.py#L100) | 61890 |
| [`_EPCStretchChart.directions`](05_vertex_fit.py#L109) | 61899 |
| [`_epc_trace_axis`](05_vertex_fit.py#L127) | 61917 |
| [`_epc_training_tiles`](05_vertex_fit.py#L146) | 61936 |
| [`_epc_trace_factors`](05_vertex_fit.py#L233) | 62023 |
| [`_epc_trace_objective`](05_vertex_fit.py#L271) | 62061 |
| [`_FrozenVertexFit`](05_vertex_fit.py#L290) | 62080 |
| [`_FrozenVertexFit.__init__`](05_vertex_fit.py#L292) | 62082 |
| [`_FrozenVertexFit.objective`](05_vertex_fit.py#L337) | 62127 |
| [`_FrozenVertexFit.solve`](05_vertex_fit.py#L344) | 62134 |
| [`_FrozenVertexFit.accept`](05_vertex_fit.py#L379) | 62169 |
| [`refine_epc_readout`](05_vertex_fit.py#L394) | 62184 |
| [`_fixed_band_objective`](05_vertex_fit.py#L428) | 62218 |
| [`_band_calibration_snapshot`](05_vertex_fit.py#L528) | 62318 |
| [`_band_calibration_map`](05_vertex_fit.py#L544) | 62334 |

</details>

## Symmetry-resolved fitting and band ensembles

<details>
<summary>Definitions in 06_symmetry_sectors.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_signed_sectors`](06_symmetry_sectors.py#L4) | 62487 |
| [`_signed_feature_frame`](06_symmetry_sectors.py#L40) | 62523 |
| [`_signed_multipoles`](06_symmetry_sectors.py#L84) | 62567 |
| [`_signed_local_design`](06_symmetry_sectors.py#L110) | 62593 |
| [`_signed_bond_design`](06_symmetry_sectors.py#L159) | 62642 |
| [`_signed_accumulate`](06_symmetry_sectors.py#L178) | 62661 |
| [`_signed_chart`](06_symmetry_sectors.py#L189) | 62672 |
| [`_signed_least_squares`](06_symmetry_sectors.py#L213) | 62696 |
| [`_band_sector_fit`](06_symmetry_sectors.py#L317) | 62800 |
| [`_band_ensemble_optimize`](06_symmetry_sectors.py#L401) | 62884 |
| [`refine_band_ensemble`](06_symmetry_sectors.py#L500) | 62983 |

</details>

## Symmetry stars, optical integration rules and error estimates

<details>
<summary>Definitions in 07_integration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`OpticalMeshAudit`](07_integration.py#L4) | 63066 |
| [`OpticalMeshAudit.__post_init__`](07_integration.py#L19) | 63081 |
| [`OpticalMeshAudit._difference`](07_integration.py#L26) | 63088 |
| [`OpticalMeshAudit._run`](07_integration.py#L36) | 63098 |
| [`_ipa_star_panels`](07_integration.py#L78) | 63140 |
| [`_ipa_star_moments`](07_integration.py#L116) | 63178 |
| [`_ipa_positive_measure`](07_integration.py#L153) | 63215 |
| [`_optical_star_geometry`](07_integration.py#L232) | 63294 |
| [`_optical_star_plan`](07_integration.py#L253) | 63315 |
| [`_ipa_star_project`](07_integration.py#L273) | 63335 |
| [`_ipa_star_output`](07_integration.py#L294) | 63356 |
| [`_ipa_k_layout`](07_integration.py#L309) | 63371 |
| [`_ipa_k_bound`](07_integration.py#L320) | 63382 |
| [`OpticalKRule`](07_integration.py#L329) | 63391 |
| [`OpticalKRule.verify`](07_integration.py#L359) | 63421 |
| [`OpticalKRule.digest`](07_integration.py#L387) | 63449 |
| [`OpticalKRule.write`](07_integration.py#L397) | 63459 |
| [`OpticalKRule.read`](07_integration.py#L407) | 63469 |
| [`OpticalKRule.check`](07_integration.py#L416) | 63478 |
| [`OpticalKRule.isolated`](07_integration.py#L426) | 63488 |
| [`OpticalCubature`](07_integration.py#L455) | 63517 |
| [`OpticalCubature.__post_init__`](07_integration.py#L467) | 63529 |
| [`OpticalCubature.build`](07_integration.py#L472) | 63534 |
| [`freeze_band_optics`](07_integration.py#L537) | 63599 |

</details>

## Orbital parameters, band dispersion and quantum losses

<details>
<summary>Definitions in 08_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_couplings`](08_dispersion.py#L3) | 63814 |
| [`expand_band_basis`](08_dispersion.py#L15) | 63826 |
| [`_band_affine_coordinates`](08_dispersion.py#L124) | 63935 |
| [`_fit_band_coordinates`](08_dispersion.py#L257) | 64068 |
| [`_band_multiplet_proposals`](08_dispersion.py#L319) | 64130 |
| [`_band_multiplet_restarts`](08_dispersion.py#L386) | 64197 |
| [`refine_band_readout`](08_dispersion.py#L427) | 64238 |
| [`_band_dispersion_term`](08_dispersion.py#L567) | 64378 |
| [`_epc_reference_groups`](08_dispersion.py#L582) | 64393 |
| [`_epc_force_pair`](08_dispersion.py#L621) | 64432 |
| [`_epc_amplitude_pair`](08_dispersion.py#L663) | 64474 |
| [`_geometric_q_actions`](08_dispersion.py#L680) | 64491 |
| [`_geometric_q_orbits`](08_dispersion.py#L751) | 64562 |
| [`_phonon_star_diagnostics`](08_dispersion.py#L780) | 64591 |
| [`_dispersion_diagnostics`](08_dispersion.py#L824) | 64635 |
| [`_band_shape_diagnostics`](08_dispersion.py#L859) | 64670 |
| [`_quantum_loss`](08_dispersion.py#L892) | 64703 |

</details>

## Optical supervision, diagnostics and grid preparation

<details>
<summary>Definitions in 09_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_transition_observation`](09_transitions.py#L3) | 64896 |
| [`_optical_signal_diagnostics`](09_transitions.py#L34) | 64927 |
| [`_ipa_training_mode`](09_transitions.py#L69) | 64962 |
| [`_ipa_prepare_grids`](09_transitions.py#L115) | 65008 |
| [`_ipa_pretrain`](09_transitions.py#L138) | 65031 |
| [`_ipa_require_teacher`](09_transitions.py#L174) | 65067 |
| [`_ipa_freeze_teacher`](09_transitions.py#L201) | 65094 |
| [`_stage_b_optical_loss`](09_transitions.py#L221) | 65114 |

</details>
