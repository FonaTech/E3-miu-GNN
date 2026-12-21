# Optimization and model selection

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 51238–52364 | Training parameters and validation metrics |
| [`02_losses.py`](02_losses.py) | 52365–53326 | Weighted objectives, moment fitting and tensor losses |
| [`03_search_space.py`](03_search_space.py) | 53327–53773 | Search parameters, sampling and Bayesian updates |
| [`04_search.py`](04_search.py) | 53774–56206 | Model selection and optimization trials |
| [`05_force_weights.py`](05_force_weights.py) | 56207–56612 | Force strata, observation masks and class weights |
| [`06_elastic_systems.py`](06_elastic_systems.py) | 56613–57424 | Linear solves and relaxation constraints for elastic targets |
| [`07_elastic_losses.py`](07_elastic_losses.py) | 57425–58123 | Elastic objectives and mechanical validation |
| [`08_optical_losses.py`](08_optical_losses.py) | 58124–58727 | Energy gaps, absorption, optical objectives and validation |

## Training parameters and validation metrics

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TrainConfig`](01_configuration.py#L8) | 51245 |
| [`_train_config_default`](01_configuration.py#L260) | 51497 |
| [`_derivative_edge_budget`](01_configuration.py#L272) | 51509 |
| [`_spectrum_sockets`](01_configuration.py#L476) | 51713 |
| [`_finalize_spectrum_metrics`](01_configuration.py#L515) | 51752 |
| [`_is_diagnostic_metric`](01_configuration.py#L535) | 51772 |
| [`_resolve_validation_mae_scale`](01_configuration.py#L544) | 51781 |
| [`_validation_score_terms`](01_configuration.py#L558) | 51795 |
| [`_training_score_terms`](01_configuration.py#L588) | 51825 |
| [`_RegressionPairReservoir`](01_configuration.py#L629) | 51866 |
| [`_RegressionPairReservoir.__init__`](01_configuration.py#L632) | 51869 |
| [`_RegressionPairReservoir.add`](01_configuration.py#L639) | 51876 |
| [`_write_regression_plot_data`](01_configuration.py#L669) | 51906 |
| [`_load_regression_plot_data`](01_configuration.py#L714) | 51951 |
| [`_draw_regression_replay_panel`](01_configuration.py#L757) | 51994 |
| [`_event_core_mae`](01_configuration.py#L830) | 52067 |
| [`_event_response_mae`](01_configuration.py#L847) | 52084 |
| [`_event_all_mae`](01_configuration.py#L861) | 52098 |
| [`_ordered_mae_metric_names`](01_configuration.py#L870) | 52107 |
| [`_ordered_plottable_mae_metric_names`](01_configuration.py#L879) | 52116 |
| [`_mae_metric_legend_label`](01_configuration.py#L887) | 52124 |
| [`_set_combined_mae_axis_scale`](01_configuration.py#L897) | 52134 |
| [`_automatic_panel_grid`](01_configuration.py#L920) | 52157 |
| [`_add_combined_mae_legends`](01_configuration.py#L938) | 52175 |
| [`_metric_event_summary`](01_configuration.py#L1036) | 52273 |
| [`_hdf5_available_validation_labels`](01_configuration.py#L1066) | 52303 |
| [`_supported_response_validation_targets`](01_configuration.py#L1080) | 52317 |
| [`_stage_default_validation_targets`](01_configuration.py#L1100) | 52337 |

</details>

## Weighted objectives, moment fitting and tensor losses

<details>
<summary>Definitions in 02_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_expanded_property_weight`](02_losses.py#L3) | 52367 |
| [`_absolute_dipole_weights`](02_losses.py#L43) | 52407 |
| [`_batch_has_label`](02_losses.py#L51) | 52415 |
| [`_graph_label_activity`](02_losses.py#L71) | 52435 |
| [`_workflow_uses_response_terms`](02_losses.py#L130) | 52494 |
| [`_masked_mae_statistics`](02_losses.py#L135) | 52499 |
| [`_batch_structure_summary`](02_losses.py#L152) | 52516 |
| [`_batch_structure_ids`](02_losses.py#L173) | 52537 |
| [`_BadSampleError`](02_losses.py#L187) | 52551 |
| [`_BadSampleError.__init__`](02_losses.py#L190) | 52554 |
| [`_is_isolatable_numerical_exception`](02_losses.py#L196) | 52560 |
| [`_split_graph_batch`](02_losses.py#L209) | 52573 |
| [`_atomic_data_is_finite`](02_losses.py#L218) | 52582 |
| [`_collate_response_graphs`](02_losses.py#L246) | 52610 |
| [`_collate_valid_atomic_data`](02_losses.py#L282) | 52646 |
| [`_nonfinite_gradient_parameters`](02_losses.py#L299) | 52663 |
| [`_host_reductions`](02_losses.py#L319) | 52683 |
| [`_max_magnitudes`](02_losses.py#L339) | 52703 |
| [`_nonfinite_state_entries`](02_losses.py#L353) | 52717 |
| [`_nonfinite_model_state_names`](02_losses.py#L360) | 52724 |
| [`_nonfinite_optimizer_state_names`](02_losses.py#L369) | 52733 |
| [`_moment_work_metric`](02_losses.py#L387) | 52751 |
| [`_moment_radial_operator`](02_losses.py#L433) | 52797 |
| [`_moment_radial_step`](02_losses.py#L465) | 52829 |
| [`_moment_affine_rows`](02_losses.py#L482) | 52846 |
| [`_moment_affine_prox_`](02_losses.py#L516) | 52880 |
| [`_moment_common_direction_`](02_losses.py#L552) | 52916 |
| [`_clip_grad_norm_stable`](02_losses.py#L565) | 52929 |
| [`_fit_forward`](02_losses.py#L609) | 52973 |
| [`_fit_energy_error`](02_losses.py#L647) | 53011 |
| [`_fit_energy_pair`](02_losses.py#L659) | 53023 |
| [`_validation_values`](02_losses.py#L667) | 53031 |
| [`_nonfinite_output_names`](02_losses.py#L685) | 53049 |
| [`_waloss_terms_for_batch`](02_losses.py#L696) | 53060 |
| [`_born_tensor_loss`](02_losses.py#L745) | 53109 |
| [`_additional_physics_loss`](02_losses.py#L774) | 53138 |
| [`_AutoSearchMemoryPressureError`](02_losses.py#L954) | 53318 |
| [`_search_effect_scale`](02_losses.py#L957) | 53321 |
| [`_search_effect_percent`](02_losses.py#L961) | 53325 |

</details>

## Search parameters, sampling and Bayesian updates

<details>
<summary>Definitions in 03_search_space.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchConfig`](03_search_space.py#L4) | 53330 |
| [`normalize_search_space_spec`](03_search_space.py#L91) | 53417 |
| [`search_space_spec_to_editor`](03_search_space.py#L136) | 53462 |
| [`search_space_spec_from_editor`](03_search_space.py#L149) | 53475 |
| [`_auto_emit`](03_search_space.py#L165) | 53491 |
| [`_TinyTorchGP`](03_search_space.py#L207) | 53533 |
| [`_TinyTorchGP.__init__`](03_search_space.py#L213) | 53539 |
| [`_TinyTorchGP._factor`](03_search_space.py#L234) | 53560 |
| [`_TinyTorchGP.predict`](03_search_space.py#L240) | 53566 |
| [`_BayesianCore`](03_search_space.py#L250) | 53576 |
| [`_BayesianCore.__init__`](03_search_space.py#L252) | 53578 |
| [`_BayesianCore._encode`](03_search_space.py#L260) | 53586 |
| [`_BayesianCore._decode`](03_search_space.py#L300) | 53626 |
| [`_BayesianCore.add_observation`](03_search_space.py#L336) | 53662 |
| [`_BayesianCore.ready`](03_search_space.py#L344) | 53670 |
| [`_BayesianCore.design`](03_search_space.py#L347) | 53673 |
| [`_BayesianCore.suggest`](03_search_space.py#L367) | 53693 |

</details>

## Model selection and optimization trials

<details>
<summary>Definitions in 04_search.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchEngine`](04_search.py#L3) | 53776 |
| [`AutoSearchEngine._positive_loss_sampler`](04_search.py#L222) | 53995 |
| [`AutoSearchEngine._target_label_names`](04_search.py#L248) | 54021 |
| [`AutoSearchEngine._subset_diagnostics`](04_search.py#L253) | 54026 |
| [`AutoSearchEngine._ensure_exact_required_validation_coverage`](04_search.py#L366) | 54139 |
| [`AutoSearchEngine.__init__`](04_search.py#L503) | 54276 |
| [`AutoSearchEngine._values_equal`](04_search.py#L620) | 54393 |
| [`AutoSearchEngine._plain_value`](04_search.py#L631) | 54404 |
| [`AutoSearchEngine.parameter_group`](04_search.py#L636) | 54409 |
| [`AutoSearchEngine._extract_current`](04_search.py#L646) | 54419 |
| [`AutoSearchEngine._distinct_values`](04_search.py#L720) | 54493 |
| [`AutoSearchEngine._sample_value`](04_search.py#L729) | 54502 |
| [`AutoSearchEngine._sample_from_space`](04_search.py#L753) | 54526 |
| [`AutoSearchEngine._screening_values`](04_search.py#L764) | 54537 |
| [`AutoSearchEngine._sensitivity_plan`](04_search.py#L805) | 54578 |
| [`AutoSearchEngine.planned_trial_counts`](04_search.py#L844) | 54617 |
| [`AutoSearchEngine._selected_refinement_groups`](04_search.py#L857) | 54630 |
| [`AutoSearchEngine._sample_candidate`](04_search.py#L876) | 54649 |
| [`AutoSearchEngine._constrain_cutoff_pair`](04_search.py#L880) | 54653 |
| [`AutoSearchEngine._build_trial_cfg`](04_search.py#L892) | 54665 |
| [`AutoSearchEngine._metric_snapshot`](04_search.py#L1034) | 54807 |
| [`AutoSearchEngine._target_value`](04_search.py#L1075) | 54848 |
| [`AutoSearchEngine._target_count`](04_search.py#L1084) | 54857 |
| [`AutoSearchEngine._score_metric_history`](04_search.py#L1089) | 54862 |
| [`AutoSearchEngine._calibrate_from_baseline`](04_search.py#L1121) | 54894 |
| [`AutoSearchEngine._reference_target_limits`](04_search.py#L1179) | 54952 |
| [`AutoSearchEngine._paired_validation_reference`](04_search.py#L1193) | 54966 |
| [`AutoSearchEngine._cross_trial_memory_assessment`](04_search.py#L1208) | 54981 |
| [`AutoSearchEngine._make_progress`](04_search.py#L1346) | 55119 |
| [`AutoSearchEngine._train_candidate`](04_search.py#L1430) | 55203 |
| [`AutoSearchEngine.run`](04_search.py#L1433) | 55206 |

</details>

## Force strata, observation masks and class weights

<details>
<summary>Definitions in 05_force_weights.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_force_stratum`](05_force_weights.py#L8) | 56214 |
| [`_stream_force_strata`](05_force_weights.py#L16) | 56222 |
| [`_stratified_force_weights`](05_force_weights.py#L45) | 56251 |
| [`_mechanical_balance_codes`](05_force_weights.py#L68) | 56274 |
| [`_drop_training_remainder`](05_force_weights.py#L109) | 56315 |
| [`_SupplementTarget`](05_force_weights.py#L117) | 56323 |
| [`_optical_loss_dimensions`](05_force_weights.py#L151) | 56357 |
| [`_gap_ground_truth`](05_force_weights.py#L158) | 56364 |
| [`_gap_observed`](05_force_weights.py#L173) | 56379 |
| [`_gap_classes_tensor`](05_force_weights.py#L181) | 56387 |
| [`_gap_loss_weights`](05_force_weights.py#L188) | 56394 |
| [`_configuration_kind`](05_force_weights.py#L199) | 56405 |
| [`_internal_displacements`](05_force_weights.py#L213) | 56419 |
| [`_periodic_mandel_basis`](05_force_weights.py#L218) | 56424 |
| [`_green_deformation`](05_force_weights.py#L228) | 56434 |
| [`_elastic_neighbor_cache`](05_force_weights.py#L233) | 56439 |
| [`_strain_sample`](05_force_weights.py#L256) | 56462 |
| [`_relaxed_stiffness`](05_force_weights.py#L272) | 56478 |
| [`_ElasticWorkBudget`](05_force_weights.py#L288) | 56494 |
| [`_ElasticWorkBudget.ready`](05_force_weights.py#L295) | 56501 |
| [`_ElasticWorkBudget.charge`](05_force_weights.py#L298) | 56504 |
| [`_require_curvature_cutoff`](05_force_weights.py#L309) | 56515 |
| [`_elastic_training_weight`](05_force_weights.py#L314) | 56520 |
| [`_elastic_ion_convention`](05_force_weights.py#L326) | 56532 |
| [`_elastic_schur`](05_force_weights.py#L341) | 56547 |
| [`_elastic_project`](05_force_weights.py#L353) | 56559 |
| [`_elastic_frame_seed`](05_force_weights.py#L359) | 56565 |
| [`_elastic_stability_probe`](05_force_weights.py#L376) | 56582 |

</details>

## Linear solves and relaxation constraints for elastic targets

<details>
<summary>Definitions in 06_elastic_systems.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cg`](06_elastic_systems.py#L3) | 56615 |
| [`_elastic_force_tangent`](06_elastic_systems.py#L54) | 56666 |
| [`_elastic_hvp_points`](06_elastic_systems.py#L61) | 56673 |
| [`_elastic_relaxed_hvp`](06_elastic_systems.py#L72) | 56684 |
| [`_elastic_precision_view`](06_elastic_systems.py#L150) | 56762 |
| [`_elastic_probe_step`](06_elastic_systems.py#L177) | 56789 |
| [`_elastic_tangent_units`](06_elastic_systems.py#L186) | 56798 |
| [`_elastic_internal_minima`](06_elastic_systems.py#L203) | 56815 |
| [`_elastic_stationary_tangent`](06_elastic_systems.py#L304) | 56916 |
| [`_elastic_principal_direction`](06_elastic_systems.py#L373) | 56985 |
| [`_elastic_variational_work`](06_elastic_systems.py#L384) | 56996 |
| [`_elastic_gamma_evidence`](06_elastic_systems.py#L417) | 57029 |
| [`_elastic_signed_work`](06_elastic_systems.py#L440) | 57052 |
| [`_stiffness_label_is_stable`](06_elastic_systems.py#L500) | 57112 |
| [`_elastic_directional_loss`](06_elastic_systems.py#L525) | 57137 |
| [`_elastic_sample_indices`](06_elastic_systems.py#L799) | 57411 |

</details>

## Elastic objectives and mechanical validation

<details>
<summary>Definitions in 07_elastic_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_training_term`](07_elastic_losses.py#L3) | 57427 |
| [`_StrainTopologyCache`](07_elastic_losses.py#L106) | 57530 |
| [`_StrainTopologyCache.__init__`](07_elastic_losses.py#L115) | 57539 |
| [`_StrainTopologyCache.lookup`](07_elastic_losses.py#L120) | 57544 |
| [`_strain_probe`](07_elastic_losses.py#L141) | 57565 |
| [`_MechanicalValidation`](07_elastic_losses.py#L347) | 57771 |
| [`_MechanicalValidation.__init__`](07_elastic_losses.py#L350) | 57774 |
| [`_MechanicalValidation.curvature_metrics`](07_elastic_losses.py#L359) | 57783 |
| [`_MechanicalValidation._score_curvature`](07_elastic_losses.py#L373) | 57797 |
| [`_MechanicalValidation.probe`](07_elastic_losses.py#L402) | 57826 |
| [`_MechanicalValidation.observe`](07_elastic_losses.py#L438) | 57862 |
| [`_MechanicalValidation._add`](07_elastic_losses.py#L500) | 57924 |
| [`_MechanicalValidation._record`](07_elastic_losses.py#L523) | 57947 |
| [`_MechanicalValidation.report`](07_elastic_losses.py#L536) | 57960 |
| [`_compare_base_mechanics`](07_elastic_losses.py#L556) | 57980 |
| [`_collect_gap_validation`](07_elastic_losses.py#L583) | 58007 |
| [`_gap_validation_report`](07_elastic_losses.py#L606) | 58030 |
| [`_gap_bin_report`](07_elastic_losses.py#L643) | 58067 |
| [`_model_gap_calibration`](07_elastic_losses.py#L655) | 58079 |
| [`_set_model_gap_calibration`](07_elastic_losses.py#L663) | 58087 |
| [`_MLXOpticalObjective`](07_elastic_losses.py#L674) | 58098 |
| [`_MLXOpticalObjective.forward`](07_elastic_losses.py#L678) | 58102 |
| [`_MLXOpticalObjective.backward`](07_elastic_losses.py#L698) | 58122 |

</details>

## Energy gaps, absorption, optical objectives and validation

<details>
<summary>Definitions in 08_optical_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_huber_elements`](08_optical_losses.py#L3) | 58126 |
| [`_optical_sample_cap`](08_optical_losses.py#L9) | 58132 |
| [`_optical_smooth_l1`](08_optical_losses.py#L13) | 58136 |
| [`_carrier_log_score`](08_optical_losses.py#L28) | 58151 |
| [`_gap_supervision`](08_optical_losses.py#L66) | 58189 |
| [`_subgap_interband_absorption_loss`](08_optical_losses.py#L112) | 58235 |
| [`_interband_onset_term`](08_optical_losses.py#L192) | 58315 |
| [`_masked_optical_huber`](08_optical_losses.py#L214) | 58337 |
| [`_supplement_target_loss`](08_optical_losses.py#L266) | 58389 |
| [`_combine_gap_bce_statistics`](08_optical_losses.py#L330) | 58453 |
| [`_weighted_optical_terms`](08_optical_losses.py#L341) | 58464 |
| [`_epoch_optical_objective`](08_optical_losses.py#L359) | 58482 |
| [`_BandPathAudit`](08_optical_losses.py#L364) | 58487 |
| [`_BandPathAudit.__init__`](08_optical_losses.py#L372) | 58495 |
| [`_BandPathAudit.observe`](08_optical_losses.py#L376) | 58499 |
| [`_BandPathAudit.report`](08_optical_losses.py#L414) | 58537 |
| [`_OpticalValidation`](08_optical_losses.py#L420) | 58543 |
| [`_OpticalValidation.__init__`](08_optical_losses.py#L423) | 58546 |
| [`_OpticalValidation.observe_shg_dc`](08_optical_losses.py#L432) | 58555 |
| [`_OpticalValidation.observed_components`](08_optical_losses.py#L451) | 58574 |
| [`_OpticalValidation.observe_rpa_dc`](08_optical_losses.py#L461) | 58584 |
| [`_OpticalValidation.observe_static`](08_optical_losses.py#L481) | 58604 |
| [`_OpticalValidation.observe_spectrum`](08_optical_losses.py#L506) | 58629 |
| [`_OpticalValidation.report`](08_optical_losses.py#L561) | 58684 |

</details>
