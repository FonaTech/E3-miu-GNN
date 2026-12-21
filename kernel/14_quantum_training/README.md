# Fitting electronic and vibrational observables

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_models.py`](01_band_models.py) | 58728–59688 | Orbital initialization, basis selection and band fitting |
| [`02_lattice_models.py`](02_lattice_models.py) | 59689–60145 | Electronic fitting and harmonic force constants |
| [`03_moments.py`](03_moments.py) | 60146–61060 | Moment constraints and fitting of phonon spectra |
| [`04_phonon_losses.py`](04_phonon_losses.py) | 61061–61701 | Dynamical matrices, band dispersion and spectral objectives |
| [`05_vertex_fit.py`](05_vertex_fit.py) | 61702–62394 | Scattering amplitudes and coupling to lattice distortions |
| [`06_symmetry_sectors.py`](06_symmetry_sectors.py) | 62395–62973 | Symmetry-resolved fitting and band ensembles |
| [`07_integration.py`](07_integration.py) | 62974–63722 | Symmetry stars, optical integration rules and error estimates |
| [`08_dispersion.py`](08_dispersion.py) | 63723–64804 | Orbital parameters, band dispersion and quantum losses |
| [`09_transitions.py`](09_transitions.py) | 64805–65334 | Optical supervision, diagnostics and grid preparation |

## Orbital initialization, basis selection and band fitting

<details>
<summary>Definitions in 01_band_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_block`](01_band_models.py#L6) | 58733 |
| [`_band_ligand_trial`](01_band_models.py#L22) | 58749 |
| [`_band_isolated_manifold`](01_band_models.py#L85) | 58812 |
| [`_band_shell_trial`](01_band_models.py#L166) | 58893 |
| [`_band_elemental_trial`](01_band_models.py#L231) | 58958 |
| [`_band_sd_trial`](01_band_models.py#L282) | 59009 |
| [`_band_extended_trial`](01_band_models.py#L323) | 59050 |
| [`_band_atomic_observation`](01_band_models.py#L373) | 59100 |
| [`_band_closed_subshell_trial`](01_band_models.py#L422) | 59149 |
| [`_band_rank_transport`](01_band_models.py#L464) | 59191 |
| [`_band_deep_shells`](01_band_models.py#L480) | 59207 |
| [`_band_multiplet_order`](01_band_models.py#L519) | 59246 |
| [`_band_integrated_counts`](01_band_models.py#L566) | 59293 |
| [`_band_atomic_centres`](01_band_models.py#L627) | 59354 |
| [`_band_radial_trial`](01_band_models.py#L684) | 59411 |
| [`_band_training_trial`](01_band_models.py#L720) | 59447 |
| [`_band_prior_template`](01_band_models.py#L812) | 59539 |
| [`_apply_band_training_trial`](01_band_models.py#L829) | 59556 |
| [`_band_bond_trial`](01_band_models.py#L847) | 59574 |
| [`_epc_stretch_trial`](01_band_models.py#L942) | 59669 |

</details>

## Electronic fitting and harmonic force constants

<details>
<summary>Definitions in 02_lattice_models.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_quantum_first_trial`](02_lattice_models.py#L4) | 59692 |
| [`_epc_schedule`](02_lattice_models.py#L54) | 59742 |
| [`_band_training_view`](02_lattice_models.py#L71) | 59759 |
| [`_dynamical_objective`](02_lattice_models.py#L150) | 59838 |
| [`_attach_internal_work`](02_lattice_models.py#L189) | 59877 |
| [`_internal_work_columns`](02_lattice_models.py#L198) | 59886 |
| [`_moment_edge_jet`](02_lattice_models.py#L214) | 59902 |
| [`_moment_force_blocks`](02_lattice_models.py#L246) | 59934 |
| [`_collect_ifc`](02_lattice_models.py#L295) | 59983 |
| [`HarmonicForceConstants`](02_lattice_models.py#L332) | 60020 |
| [`HarmonicForceConstants.iter_dynamical`](02_lattice_models.py#L345) | 60033 |
| [`HarmonicForceConstants.dynamical_matrix`](02_lattice_models.py#L390) | 60078 |
| [`generate_force_constants`](02_lattice_models.py#L396) | 60084 |

</details>

## Moment constraints and fitting of phonon spectra

<details>
<summary>Definitions in 03_moments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_moment_response_design`](03_moments.py#L3) | 60148 |
| [`_moment_constrained_update`](03_moments.py#L77) | 60222 |
| [`_moment_observables`](03_moments.py#L120) | 60265 |
| [`_moment_acoustic_metric`](03_moments.py#L138) | 60283 |
| [`refine_dynamical_readout`](03_moments.py#L189) | 60334 |
| [`_phonon_grid_rows`](03_moments.py#L281) | 60426 |
| [`_phonon_reference_charge`](03_moments.py#L301) | 60446 |
| [`_phonon_reference_screening`](03_moments.py#L325) | 60470 |
| [`_polar_screening_floor`](03_moments.py#L365) | 60510 |
| [`_phonon_polar_ceiling`](03_moments.py#L376) | 60521 |
| [`_phonon_bound_keys`](03_moments.py#L421) | 60566 |
| [`_phonon_source_rank`](03_moments.py#L435) | 60580 |
| [`_phonon_trace_ceilings`](03_moments.py#L448) | 60593 |
| [`_phonon_trace_defect`](03_moments.py#L514) | 60659 |
| [`_phonon_moment_floor`](03_moments.py#L530) | 60675 |
| [`_phonon_internal_order`](03_moments.py#L555) | 60700 |
| [`_phonon_soft_frequency`](03_moments.py#L562) | 60707 |
| [`_phonon_envelope_loss`](03_moments.py#L567) | 60712 |
| [`_phonon_spectral_residual`](03_moments.py#L622) | 60767 |
| [`_phonon_frequency_term`](03_moments.py#L675) | 60820 |
| [`_TraceColumns`](03_moments.py#L719) | 60864 |
| [`_TraceColumns.__len__`](03_moments.py#L726) | 60871 |
| [`_TraceColumns.__getitem__`](03_moments.py#L729) | 60874 |
| [`_pes_trace_mean`](03_moments.py#L738) | 60883 |
| [`_phonon_envelope_budget`](03_moments.py#L785) | 60930 |
| [`_phonon_dense_probe`](03_moments.py#L808) | 60953 |
| [`_phonon_trace_training_term`](03_moments.py#L814) | 60959 |

</details>

## Dynamical matrices, band dispersion and spectral objectives

<details>
<summary>Definitions in 04_phonon_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dynamical_training_term`](04_phonon_losses.py#L3) | 61063 |
| [`_phonon_stationary_masks`](04_phonon_losses.py#L90) | 61150 |
| [`_phonon_stationarity`](04_phonon_losses.py#L121) | 61181 |
| [`_equilibrium_metrics`](04_phonon_losses.py#L158) | 61218 |
| [`_stratified_q_indices`](04_phonon_losses.py#L171) | 61231 |
| [`_epc_training_view`](04_phonon_losses.py#L204) | 61264 |
| [`_quantum_weight`](04_phonon_losses.py#L319) | 61379 |
| [`_quantum_select_columns`](04_phonon_losses.py#L328) | 61388 |
| [`_quantum_block_rows`](04_phonon_losses.py#L343) | 61403 |
| [`_band_resolvent_measure`](04_phonon_losses.py#L364) | 61424 |
| [`_band_resolvent_term`](04_phonon_losses.py#L386) | 61446 |
| [`_band_spectral_distance`](04_phonon_losses.py#L391) | 61451 |
| [`_dispersion_profiles`](04_phonon_losses.py#L414) | 61474 |
| [`_dispersion_moments`](04_phonon_losses.py#L453) | 61513 |
| [`_band_dispersion_alignment`](04_phonon_losses.py#L458) | 61518 |
| [`_band_centered_term`](04_phonon_losses.py#L475) | 61535 |
| [`_band_mesh_edges`](04_phonon_losses.py#L489) | 61549 |
| [`_band_change_plan`](04_phonon_losses.py#L530) | 61590 |
| [`_band_change_term`](04_phonon_losses.py#L575) | 61635 |
| [`_frontier_shape`](04_phonon_losses.py#L583) | 61643 |
| [`_band_edge_balance`](04_phonon_losses.py#L607) | 61667 |
| [`_band_fermi_reference`](04_phonon_losses.py#L613) | 61673 |
| [`_band_fermi_penalty`](04_phonon_losses.py#L638) | 61698 |

</details>

## Scattering amplitudes and coupling to lattice distortions

<details>
<summary>Definitions in 05_vertex_fit.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_EPCStretchChart`](05_vertex_fit.py#L3) | 61704 |
| [`_EPCStretchChart.__init__`](05_vertex_fit.py#L11) | 61712 |
| [`_EPCStretchChart.lift`](05_vertex_fit.py#L92) | 61793 |
| [`_EPCStretchChart.incident`](05_vertex_fit.py#L100) | 61801 |
| [`_EPCStretchChart.directions`](05_vertex_fit.py#L109) | 61810 |
| [`_epc_trace_axis`](05_vertex_fit.py#L127) | 61828 |
| [`_epc_training_tiles`](05_vertex_fit.py#L146) | 61847 |
| [`_epc_trace_factors`](05_vertex_fit.py#L233) | 61934 |
| [`_epc_trace_objective`](05_vertex_fit.py#L271) | 61972 |
| [`_FrozenVertexFit`](05_vertex_fit.py#L290) | 61991 |
| [`_FrozenVertexFit.__init__`](05_vertex_fit.py#L292) | 61993 |
| [`_FrozenVertexFit.objective`](05_vertex_fit.py#L337) | 62038 |
| [`_FrozenVertexFit.solve`](05_vertex_fit.py#L344) | 62045 |
| [`_FrozenVertexFit.accept`](05_vertex_fit.py#L379) | 62080 |
| [`refine_epc_readout`](05_vertex_fit.py#L394) | 62095 |
| [`_fixed_band_objective`](05_vertex_fit.py#L428) | 62129 |
| [`_band_calibration_snapshot`](05_vertex_fit.py#L528) | 62229 |
| [`_band_calibration_map`](05_vertex_fit.py#L544) | 62245 |

</details>

## Symmetry-resolved fitting and band ensembles

<details>
<summary>Definitions in 06_symmetry_sectors.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_signed_sectors`](06_symmetry_sectors.py#L4) | 62398 |
| [`_signed_feature_frame`](06_symmetry_sectors.py#L40) | 62434 |
| [`_signed_multipoles`](06_symmetry_sectors.py#L84) | 62478 |
| [`_signed_local_design`](06_symmetry_sectors.py#L110) | 62504 |
| [`_signed_bond_design`](06_symmetry_sectors.py#L159) | 62553 |
| [`_signed_accumulate`](06_symmetry_sectors.py#L178) | 62572 |
| [`_signed_chart`](06_symmetry_sectors.py#L189) | 62583 |
| [`_signed_least_squares`](06_symmetry_sectors.py#L213) | 62607 |
| [`_band_sector_fit`](06_symmetry_sectors.py#L317) | 62711 |
| [`_band_ensemble_optimize`](06_symmetry_sectors.py#L401) | 62795 |
| [`refine_band_ensemble`](06_symmetry_sectors.py#L500) | 62894 |

</details>

## Symmetry stars, optical integration rules and error estimates

<details>
<summary>Definitions in 07_integration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`OpticalMeshAudit`](07_integration.py#L4) | 62977 |
| [`OpticalMeshAudit.__post_init__`](07_integration.py#L19) | 62992 |
| [`OpticalMeshAudit._difference`](07_integration.py#L26) | 62999 |
| [`OpticalMeshAudit._run`](07_integration.py#L36) | 63009 |
| [`_ipa_star_panels`](07_integration.py#L78) | 63051 |
| [`_ipa_star_moments`](07_integration.py#L116) | 63089 |
| [`_ipa_positive_measure`](07_integration.py#L153) | 63126 |
| [`_optical_star_geometry`](07_integration.py#L232) | 63205 |
| [`_optical_star_plan`](07_integration.py#L253) | 63226 |
| [`_ipa_star_project`](07_integration.py#L273) | 63246 |
| [`_ipa_star_output`](07_integration.py#L294) | 63267 |
| [`_ipa_k_layout`](07_integration.py#L309) | 63282 |
| [`_ipa_k_bound`](07_integration.py#L320) | 63293 |
| [`OpticalKRule`](07_integration.py#L329) | 63302 |
| [`OpticalKRule.verify`](07_integration.py#L359) | 63332 |
| [`OpticalKRule.digest`](07_integration.py#L387) | 63360 |
| [`OpticalKRule.write`](07_integration.py#L397) | 63370 |
| [`OpticalKRule.read`](07_integration.py#L407) | 63380 |
| [`OpticalKRule.check`](07_integration.py#L416) | 63389 |
| [`OpticalKRule.isolated`](07_integration.py#L426) | 63399 |
| [`OpticalCubature`](07_integration.py#L455) | 63428 |
| [`OpticalCubature.__post_init__`](07_integration.py#L467) | 63440 |
| [`OpticalCubature.build`](07_integration.py#L472) | 63445 |
| [`freeze_band_optics`](07_integration.py#L537) | 63510 |

</details>

## Orbital parameters, band dispersion and quantum losses

<details>
<summary>Definitions in 08_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_couplings`](08_dispersion.py#L3) | 63725 |
| [`expand_band_basis`](08_dispersion.py#L15) | 63737 |
| [`_band_affine_coordinates`](08_dispersion.py#L124) | 63846 |
| [`_fit_band_coordinates`](08_dispersion.py#L257) | 63979 |
| [`_band_multiplet_proposals`](08_dispersion.py#L319) | 64041 |
| [`_band_multiplet_restarts`](08_dispersion.py#L386) | 64108 |
| [`refine_band_readout`](08_dispersion.py#L427) | 64149 |
| [`_band_dispersion_term`](08_dispersion.py#L567) | 64289 |
| [`_epc_reference_groups`](08_dispersion.py#L582) | 64304 |
| [`_epc_force_pair`](08_dispersion.py#L621) | 64343 |
| [`_epc_amplitude_pair`](08_dispersion.py#L663) | 64385 |
| [`_geometric_q_actions`](08_dispersion.py#L680) | 64402 |
| [`_geometric_q_orbits`](08_dispersion.py#L751) | 64473 |
| [`_phonon_star_diagnostics`](08_dispersion.py#L780) | 64502 |
| [`_dispersion_diagnostics`](08_dispersion.py#L824) | 64546 |
| [`_band_shape_diagnostics`](08_dispersion.py#L859) | 64581 |
| [`_quantum_loss`](08_dispersion.py#L892) | 64614 |

</details>

## Optical supervision, diagnostics and grid preparation

<details>
<summary>Definitions in 09_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_transition_observation`](09_transitions.py#L3) | 64807 |
| [`_optical_signal_diagnostics`](09_transitions.py#L34) | 64838 |
| [`_ipa_training_mode`](09_transitions.py#L69) | 64873 |
| [`_ipa_prepare_grids`](09_transitions.py#L115) | 64919 |
| [`_ipa_pretrain`](09_transitions.py#L138) | 64942 |
| [`_ipa_require_teacher`](09_transitions.py#L174) | 64978 |
| [`_ipa_freeze_teacher`](09_transitions.py#L201) | 65005 |
| [`_stage_b_optical_loss`](09_transitions.py#L221) | 65025 |

</details>
