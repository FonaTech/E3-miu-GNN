# Fitting electronic and vibrational observables

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_models.py`](01_band_models.py) | 59236–60196 | Orbital initialization, basis selection and band fitting |
| [`02_lattice_models.py`](02_lattice_models.py) | 60197–60653 | Electronic fitting and harmonic force constants |
| [`03_moments.py`](03_moments.py) | 60654–61612 | Moment constraints and fitting of phonon spectra |
| [`04_phonon_losses.py`](04_phonon_losses.py) | 61613–62253 | Dynamical matrices, band dispersion and spectral objectives |
| [`05_vertex_fit.py`](05_vertex_fit.py) | 62254–62946 | Scattering amplitudes and coupling to lattice distortions |
| [`06_symmetry_sectors.py`](06_symmetry_sectors.py) | 62947–63525 | Symmetry-resolved fitting and band ensembles |
| [`07_integration.py`](07_integration.py) | 63526–64274 | Symmetry stars, optical integration rules and error estimates |
| [`08_dispersion.py`](08_dispersion.py) | 64275–65356 | Orbital parameters, band dispersion and quantum losses |
| [`09_transitions.py`](09_transitions.py) | 65357–65886 | Optical supervision, diagnostics and grid preparation |

## Orbital initialization, basis selection and band fitting

<details>
<summary>Definitions in 01_band_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_block`](01_band_models.py#L6) | 59241 |
| [`_band_ligand_trial`](01_band_models.py#L22) | 59257 |
| [`_band_isolated_manifold`](01_band_models.py#L85) | 59320 |
| [`_band_shell_trial`](01_band_models.py#L166) | 59401 |
| [`_band_elemental_trial`](01_band_models.py#L231) | 59466 |
| [`_band_sd_trial`](01_band_models.py#L282) | 59517 |
| [`_band_extended_trial`](01_band_models.py#L323) | 59558 |
| [`_band_atomic_observation`](01_band_models.py#L373) | 59608 |
| [`_band_closed_subshell_trial`](01_band_models.py#L422) | 59657 |
| [`_band_rank_transport`](01_band_models.py#L464) | 59699 |
| [`_band_deep_shells`](01_band_models.py#L480) | 59715 |
| [`_band_multiplet_order`](01_band_models.py#L519) | 59754 |
| [`_band_integrated_counts`](01_band_models.py#L566) | 59801 |
| [`_band_atomic_centres`](01_band_models.py#L627) | 59862 |
| [`_band_radial_trial`](01_band_models.py#L684) | 59919 |
| [`_band_training_trial`](01_band_models.py#L720) | 59955 |
| [`_band_prior_template`](01_band_models.py#L812) | 60047 |
| [`_apply_band_training_trial`](01_band_models.py#L829) | 60064 |
| [`_band_bond_trial`](01_band_models.py#L847) | 60082 |
| [`_epc_stretch_trial`](01_band_models.py#L942) | 60177 |

</details>

## Electronic fitting and harmonic force constants

<details>
<summary>Definitions in 02_lattice_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_quantum_first_trial`](02_lattice_models.py#L4) | 60200 |
| [`_epc_schedule`](02_lattice_models.py#L54) | 60250 |
| [`_band_training_view`](02_lattice_models.py#L71) | 60267 |
| [`_dynamical_objective`](02_lattice_models.py#L150) | 60346 |
| [`_attach_internal_work`](02_lattice_models.py#L189) | 60385 |
| [`_internal_work_columns`](02_lattice_models.py#L198) | 60394 |
| [`_moment_edge_jet`](02_lattice_models.py#L214) | 60410 |
| [`_moment_force_blocks`](02_lattice_models.py#L246) | 60442 |
| [`_collect_ifc`](02_lattice_models.py#L295) | 60491 |
| [`HarmonicForceConstants`](02_lattice_models.py#L332) | 60528 |
| [`HarmonicForceConstants.iter_dynamical`](02_lattice_models.py#L345) | 60541 |
| [`HarmonicForceConstants.dynamical_matrix`](02_lattice_models.py#L390) | 60586 |
| [`generate_force_constants`](02_lattice_models.py#L396) | 60592 |

</details>

## Moment constraints and fitting of phonon spectra

<details>
<summary>Definitions in 03_moments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_moment_response_design`](03_moments.py#L3) | 60656 |
| [`_moment_constrained_update`](03_moments.py#L77) | 60730 |
| [`_moment_observables`](03_moments.py#L120) | 60773 |
| [`_moment_acoustic_metric`](03_moments.py#L138) | 60791 |
| [`refine_dynamical_readout`](03_moments.py#L189) | 60842 |
| [`_phonon_grid_rows`](03_moments.py#L281) | 60934 |
| [`_phonon_reference_charge`](03_moments.py#L301) | 60954 |
| [`_phonon_reference_screening`](03_moments.py#L325) | 60978 |
| [`_polar_screening_floor`](03_moments.py#L365) | 61018 |
| [`_phonon_polar_ceiling`](03_moments.py#L376) | 61029 |
| [`_phonon_bound_keys`](03_moments.py#L437) | 61090 |
| [`_phonon_source_rank`](03_moments.py#L451) | 61104 |
| [`_phonon_trace_ceilings`](03_moments.py#L464) | 61117 |
| [`_phonon_trace_defect`](03_moments.py#L534) | 61187 |
| [`_phonon_moment_floor`](03_moments.py#L550) | 61203 |
| [`_phonon_internal_order`](03_moments.py#L575) | 61228 |
| [`_phonon_soft_frequency`](03_moments.py#L582) | 61235 |
| [`_phonon_envelope_loss`](03_moments.py#L587) | 61240 |
| [`_phonon_spectral_residual`](03_moments.py#L642) | 61295 |
| [`_phonon_frequency_term`](03_moments.py#L695) | 61348 |
| [`_TraceColumns`](03_moments.py#L749) | 61402 |
| [`_TraceColumns.__len__`](03_moments.py#L756) | 61409 |
| [`_TraceColumns.__getitem__`](03_moments.py#L759) | 61412 |
| [`_pes_trace_mean`](03_moments.py#L768) | 61421 |
| [`_phonon_envelope_budget`](03_moments.py#L815) | 61468 |
| [`_phonon_dense_probe`](03_moments.py#L838) | 61491 |
| [`_phonon_trace_training_term`](03_moments.py#L844) | 61497 |

</details>

## Dynamical matrices, band dispersion and spectral objectives

<details>
<summary>Definitions in 04_phonon_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dynamical_training_term`](04_phonon_losses.py#L3) | 61615 |
| [`_phonon_stationary_masks`](04_phonon_losses.py#L90) | 61702 |
| [`_phonon_stationarity`](04_phonon_losses.py#L121) | 61733 |
| [`_equilibrium_metrics`](04_phonon_losses.py#L158) | 61770 |
| [`_stratified_q_indices`](04_phonon_losses.py#L171) | 61783 |
| [`_epc_training_view`](04_phonon_losses.py#L204) | 61816 |
| [`_quantum_weight`](04_phonon_losses.py#L319) | 61931 |
| [`_quantum_select_columns`](04_phonon_losses.py#L328) | 61940 |
| [`_quantum_block_rows`](04_phonon_losses.py#L343) | 61955 |
| [`_band_resolvent_measure`](04_phonon_losses.py#L364) | 61976 |
| [`_band_resolvent_term`](04_phonon_losses.py#L386) | 61998 |
| [`_band_spectral_distance`](04_phonon_losses.py#L391) | 62003 |
| [`_dispersion_profiles`](04_phonon_losses.py#L414) | 62026 |
| [`_dispersion_moments`](04_phonon_losses.py#L453) | 62065 |
| [`_band_dispersion_alignment`](04_phonon_losses.py#L458) | 62070 |
| [`_band_centered_term`](04_phonon_losses.py#L475) | 62087 |
| [`_band_mesh_edges`](04_phonon_losses.py#L489) | 62101 |
| [`_band_change_plan`](04_phonon_losses.py#L530) | 62142 |
| [`_band_change_term`](04_phonon_losses.py#L575) | 62187 |
| [`_frontier_shape`](04_phonon_losses.py#L583) | 62195 |
| [`_band_edge_balance`](04_phonon_losses.py#L607) | 62219 |
| [`_band_fermi_reference`](04_phonon_losses.py#L613) | 62225 |
| [`_band_fermi_penalty`](04_phonon_losses.py#L638) | 62250 |

</details>

## Scattering amplitudes and coupling to lattice distortions

<details>
<summary>Definitions in 05_vertex_fit.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_EPCStretchChart`](05_vertex_fit.py#L3) | 62256 |
| [`_EPCStretchChart.__init__`](05_vertex_fit.py#L11) | 62264 |
| [`_EPCStretchChart.lift`](05_vertex_fit.py#L92) | 62345 |
| [`_EPCStretchChart.incident`](05_vertex_fit.py#L100) | 62353 |
| [`_EPCStretchChart.directions`](05_vertex_fit.py#L109) | 62362 |
| [`_epc_trace_axis`](05_vertex_fit.py#L127) | 62380 |
| [`_epc_training_tiles`](05_vertex_fit.py#L146) | 62399 |
| [`_epc_trace_factors`](05_vertex_fit.py#L233) | 62486 |
| [`_epc_trace_objective`](05_vertex_fit.py#L271) | 62524 |
| [`_FrozenVertexFit`](05_vertex_fit.py#L290) | 62543 |
| [`_FrozenVertexFit.__init__`](05_vertex_fit.py#L292) | 62545 |
| [`_FrozenVertexFit.objective`](05_vertex_fit.py#L337) | 62590 |
| [`_FrozenVertexFit.solve`](05_vertex_fit.py#L344) | 62597 |
| [`_FrozenVertexFit.accept`](05_vertex_fit.py#L379) | 62632 |
| [`refine_epc_readout`](05_vertex_fit.py#L394) | 62647 |
| [`_fixed_band_objective`](05_vertex_fit.py#L428) | 62681 |
| [`_band_calibration_snapshot`](05_vertex_fit.py#L528) | 62781 |
| [`_band_calibration_map`](05_vertex_fit.py#L544) | 62797 |

</details>

## Symmetry-resolved fitting and band ensembles

<details>
<summary>Definitions in 06_symmetry_sectors.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_signed_sectors`](06_symmetry_sectors.py#L4) | 62950 |
| [`_signed_feature_frame`](06_symmetry_sectors.py#L40) | 62986 |
| [`_signed_multipoles`](06_symmetry_sectors.py#L84) | 63030 |
| [`_signed_local_design`](06_symmetry_sectors.py#L110) | 63056 |
| [`_signed_bond_design`](06_symmetry_sectors.py#L159) | 63105 |
| [`_signed_accumulate`](06_symmetry_sectors.py#L178) | 63124 |
| [`_signed_chart`](06_symmetry_sectors.py#L189) | 63135 |
| [`_signed_least_squares`](06_symmetry_sectors.py#L213) | 63159 |
| [`_band_sector_fit`](06_symmetry_sectors.py#L317) | 63263 |
| [`_band_ensemble_optimize`](06_symmetry_sectors.py#L401) | 63347 |
| [`refine_band_ensemble`](06_symmetry_sectors.py#L500) | 63446 |

</details>

## Symmetry stars, optical integration rules and error estimates

<details>
<summary>Definitions in 07_integration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`OpticalMeshAudit`](07_integration.py#L4) | 63529 |
| [`OpticalMeshAudit.__post_init__`](07_integration.py#L19) | 63544 |
| [`OpticalMeshAudit._difference`](07_integration.py#L26) | 63551 |
| [`OpticalMeshAudit._run`](07_integration.py#L36) | 63561 |
| [`_ipa_star_panels`](07_integration.py#L78) | 63603 |
| [`_ipa_star_moments`](07_integration.py#L116) | 63641 |
| [`_ipa_positive_measure`](07_integration.py#L153) | 63678 |
| [`_optical_star_geometry`](07_integration.py#L232) | 63757 |
| [`_optical_star_plan`](07_integration.py#L253) | 63778 |
| [`_ipa_star_project`](07_integration.py#L273) | 63798 |
| [`_ipa_star_output`](07_integration.py#L294) | 63819 |
| [`_ipa_k_layout`](07_integration.py#L309) | 63834 |
| [`_ipa_k_bound`](07_integration.py#L320) | 63845 |
| [`OpticalKRule`](07_integration.py#L329) | 63854 |
| [`OpticalKRule.verify`](07_integration.py#L359) | 63884 |
| [`OpticalKRule.digest`](07_integration.py#L387) | 63912 |
| [`OpticalKRule.write`](07_integration.py#L397) | 63922 |
| [`OpticalKRule.read`](07_integration.py#L407) | 63932 |
| [`OpticalKRule.check`](07_integration.py#L416) | 63941 |
| [`OpticalKRule.isolated`](07_integration.py#L426) | 63951 |
| [`OpticalCubature`](07_integration.py#L455) | 63980 |
| [`OpticalCubature.__post_init__`](07_integration.py#L467) | 63992 |
| [`OpticalCubature.build`](07_integration.py#L472) | 63997 |
| [`freeze_band_optics`](07_integration.py#L537) | 64062 |

</details>

## Orbital parameters, band dispersion and quantum losses

<details>
<summary>Definitions in 08_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_couplings`](08_dispersion.py#L3) | 64277 |
| [`expand_band_basis`](08_dispersion.py#L15) | 64289 |
| [`_band_affine_coordinates`](08_dispersion.py#L124) | 64398 |
| [`_fit_band_coordinates`](08_dispersion.py#L257) | 64531 |
| [`_band_multiplet_proposals`](08_dispersion.py#L319) | 64593 |
| [`_band_multiplet_restarts`](08_dispersion.py#L386) | 64660 |
| [`refine_band_readout`](08_dispersion.py#L427) | 64701 |
| [`_band_dispersion_term`](08_dispersion.py#L567) | 64841 |
| [`_epc_reference_groups`](08_dispersion.py#L582) | 64856 |
| [`_epc_force_pair`](08_dispersion.py#L621) | 64895 |
| [`_epc_amplitude_pair`](08_dispersion.py#L663) | 64937 |
| [`_geometric_q_actions`](08_dispersion.py#L680) | 64954 |
| [`_geometric_q_orbits`](08_dispersion.py#L751) | 65025 |
| [`_phonon_star_diagnostics`](08_dispersion.py#L780) | 65054 |
| [`_dispersion_diagnostics`](08_dispersion.py#L824) | 65098 |
| [`_band_shape_diagnostics`](08_dispersion.py#L859) | 65133 |
| [`_quantum_loss`](08_dispersion.py#L892) | 65166 |

</details>

## Optical supervision, diagnostics and grid preparation

<details>
<summary>Definitions in 09_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_transition_observation`](09_transitions.py#L3) | 65359 |
| [`_optical_signal_diagnostics`](09_transitions.py#L34) | 65390 |
| [`_ipa_training_mode`](09_transitions.py#L69) | 65425 |
| [`_ipa_prepare_grids`](09_transitions.py#L115) | 65471 |
| [`_ipa_pretrain`](09_transitions.py#L138) | 65494 |
| [`_ipa_require_teacher`](09_transitions.py#L174) | 65530 |
| [`_ipa_freeze_teacher`](09_transitions.py#L201) | 65557 |
| [`_stage_b_optical_loss`](09_transitions.py#L221) | 65577 |

</details>
