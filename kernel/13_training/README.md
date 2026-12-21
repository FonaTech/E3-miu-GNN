# Optimization and model selection

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 51327–52453 | Training parameters and validation metrics |
| [`02_losses.py`](02_losses.py) | 52454–53415 | Weighted objectives, moment fitting and tensor losses |
| [`03_search_space.py`](03_search_space.py) | 53416–53862 | Search parameters, sampling and Bayesian updates |
| [`04_search.py`](04_search.py) | 53863–56295 | Model selection and optimization trials |
| [`05_force_weights.py`](05_force_weights.py) | 56296–56701 | Force strata, observation masks and class weights |
| [`06_elastic_systems.py`](06_elastic_systems.py) | 56702–57513 | Linear solves and relaxation constraints for elastic targets |
| [`07_elastic_losses.py`](07_elastic_losses.py) | 57514–58212 | Elastic objectives and mechanical validation |
| [`08_optical_losses.py`](08_optical_losses.py) | 58213–58816 | Energy gaps, absorption, optical objectives and validation |

## Training parameters and validation metrics

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TrainConfig`](01_configuration.py#L8) | 51334 |
| [`_train_config_default`](01_configuration.py#L260) | 51586 |
| [`_derivative_edge_budget`](01_configuration.py#L272) | 51598 |
| [`_spectrum_sockets`](01_configuration.py#L476) | 51802 |
| [`_finalize_spectrum_metrics`](01_configuration.py#L515) | 51841 |
| [`_is_diagnostic_metric`](01_configuration.py#L535) | 51861 |
| [`_resolve_validation_mae_scale`](01_configuration.py#L544) | 51870 |
| [`_validation_score_terms`](01_configuration.py#L558) | 51884 |
| [`_training_score_terms`](01_configuration.py#L588) | 51914 |
| [`_RegressionPairReservoir`](01_configuration.py#L629) | 51955 |
| [`_RegressionPairReservoir.__init__`](01_configuration.py#L632) | 51958 |
| [`_RegressionPairReservoir.add`](01_configuration.py#L639) | 51965 |
| [`_write_regression_plot_data`](01_configuration.py#L669) | 51995 |
| [`_load_regression_plot_data`](01_configuration.py#L714) | 52040 |
| [`_draw_regression_replay_panel`](01_configuration.py#L757) | 52083 |
| [`_event_core_mae`](01_configuration.py#L830) | 52156 |
| [`_event_response_mae`](01_configuration.py#L847) | 52173 |
| [`_event_all_mae`](01_configuration.py#L861) | 52187 |
| [`_ordered_mae_metric_names`](01_configuration.py#L870) | 52196 |
| [`_ordered_plottable_mae_metric_names`](01_configuration.py#L879) | 52205 |
| [`_mae_metric_legend_label`](01_configuration.py#L887) | 52213 |
| [`_set_combined_mae_axis_scale`](01_configuration.py#L897) | 52223 |
| [`_automatic_panel_grid`](01_configuration.py#L920) | 52246 |
| [`_add_combined_mae_legends`](01_configuration.py#L938) | 52264 |
| [`_metric_event_summary`](01_configuration.py#L1036) | 52362 |
| [`_hdf5_available_validation_labels`](01_configuration.py#L1066) | 52392 |
| [`_supported_response_validation_targets`](01_configuration.py#L1080) | 52406 |
| [`_stage_default_validation_targets`](01_configuration.py#L1100) | 52426 |

</details>

## Weighted objectives, moment fitting and tensor losses

<details>
<summary>Definitions in 02_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_expanded_property_weight`](02_losses.py#L3) | 52456 |
| [`_absolute_dipole_weights`](02_losses.py#L43) | 52496 |
| [`_batch_has_label`](02_losses.py#L51) | 52504 |
| [`_graph_label_activity`](02_losses.py#L71) | 52524 |
| [`_workflow_uses_response_terms`](02_losses.py#L130) | 52583 |
| [`_masked_mae_statistics`](02_losses.py#L135) | 52588 |
| [`_batch_structure_summary`](02_losses.py#L152) | 52605 |
| [`_batch_structure_ids`](02_losses.py#L173) | 52626 |
| [`_BadSampleError`](02_losses.py#L187) | 52640 |
| [`_BadSampleError.__init__`](02_losses.py#L190) | 52643 |
| [`_is_isolatable_numerical_exception`](02_losses.py#L196) | 52649 |
| [`_split_graph_batch`](02_losses.py#L209) | 52662 |
| [`_atomic_data_is_finite`](02_losses.py#L218) | 52671 |
| [`_collate_response_graphs`](02_losses.py#L246) | 52699 |
| [`_collate_valid_atomic_data`](02_losses.py#L282) | 52735 |
| [`_nonfinite_gradient_parameters`](02_losses.py#L299) | 52752 |
| [`_host_reductions`](02_losses.py#L319) | 52772 |
| [`_max_magnitudes`](02_losses.py#L339) | 52792 |
| [`_nonfinite_state_entries`](02_losses.py#L353) | 52806 |
| [`_nonfinite_model_state_names`](02_losses.py#L360) | 52813 |
| [`_nonfinite_optimizer_state_names`](02_losses.py#L369) | 52822 |
| [`_moment_work_metric`](02_losses.py#L387) | 52840 |
| [`_moment_radial_operator`](02_losses.py#L433) | 52886 |
| [`_moment_radial_step`](02_losses.py#L465) | 52918 |
| [`_moment_affine_rows`](02_losses.py#L482) | 52935 |
| [`_moment_affine_prox_`](02_losses.py#L516) | 52969 |
| [`_moment_common_direction_`](02_losses.py#L552) | 53005 |
| [`_clip_grad_norm_stable`](02_losses.py#L565) | 53018 |
| [`_fit_forward`](02_losses.py#L609) | 53062 |
| [`_fit_energy_error`](02_losses.py#L647) | 53100 |
| [`_fit_energy_pair`](02_losses.py#L659) | 53112 |
| [`_validation_values`](02_losses.py#L667) | 53120 |
| [`_nonfinite_output_names`](02_losses.py#L685) | 53138 |
| [`_waloss_terms_for_batch`](02_losses.py#L696) | 53149 |
| [`_born_tensor_loss`](02_losses.py#L745) | 53198 |
| [`_additional_physics_loss`](02_losses.py#L774) | 53227 |
| [`_AutoSearchMemoryPressureError`](02_losses.py#L954) | 53407 |
| [`_search_effect_scale`](02_losses.py#L957) | 53410 |
| [`_search_effect_percent`](02_losses.py#L961) | 53414 |

</details>

## Search parameters, sampling and Bayesian updates

<details>
<summary>Definitions in 03_search_space.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchConfig`](03_search_space.py#L4) | 53419 |
| [`normalize_search_space_spec`](03_search_space.py#L91) | 53506 |
| [`search_space_spec_to_editor`](03_search_space.py#L136) | 53551 |
| [`search_space_spec_from_editor`](03_search_space.py#L149) | 53564 |
| [`_auto_emit`](03_search_space.py#L165) | 53580 |
| [`_TinyTorchGP`](03_search_space.py#L207) | 53622 |
| [`_TinyTorchGP.__init__`](03_search_space.py#L213) | 53628 |
| [`_TinyTorchGP._factor`](03_search_space.py#L234) | 53649 |
| [`_TinyTorchGP.predict`](03_search_space.py#L240) | 53655 |
| [`_BayesianCore`](03_search_space.py#L250) | 53665 |
| [`_BayesianCore.__init__`](03_search_space.py#L252) | 53667 |
| [`_BayesianCore._encode`](03_search_space.py#L260) | 53675 |
| [`_BayesianCore._decode`](03_search_space.py#L300) | 53715 |
| [`_BayesianCore.add_observation`](03_search_space.py#L336) | 53751 |
| [`_BayesianCore.ready`](03_search_space.py#L344) | 53759 |
| [`_BayesianCore.design`](03_search_space.py#L347) | 53762 |
| [`_BayesianCore.suggest`](03_search_space.py#L367) | 53782 |

</details>

## Model selection and optimization trials

<details>
<summary>Definitions in 04_search.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchEngine`](04_search.py#L3) | 53865 |
| [`AutoSearchEngine._positive_loss_sampler`](04_search.py#L222) | 54084 |
| [`AutoSearchEngine._target_label_names`](04_search.py#L248) | 54110 |
| [`AutoSearchEngine._subset_diagnostics`](04_search.py#L253) | 54115 |
| [`AutoSearchEngine._ensure_exact_required_validation_coverage`](04_search.py#L366) | 54228 |
| [`AutoSearchEngine.__init__`](04_search.py#L503) | 54365 |
| [`AutoSearchEngine._values_equal`](04_search.py#L620) | 54482 |
| [`AutoSearchEngine._plain_value`](04_search.py#L631) | 54493 |
| [`AutoSearchEngine.parameter_group`](04_search.py#L636) | 54498 |
| [`AutoSearchEngine._extract_current`](04_search.py#L646) | 54508 |
| [`AutoSearchEngine._distinct_values`](04_search.py#L720) | 54582 |
| [`AutoSearchEngine._sample_value`](04_search.py#L729) | 54591 |
| [`AutoSearchEngine._sample_from_space`](04_search.py#L753) | 54615 |
| [`AutoSearchEngine._screening_values`](04_search.py#L764) | 54626 |
| [`AutoSearchEngine._sensitivity_plan`](04_search.py#L805) | 54667 |
| [`AutoSearchEngine.planned_trial_counts`](04_search.py#L844) | 54706 |
| [`AutoSearchEngine._selected_refinement_groups`](04_search.py#L857) | 54719 |
| [`AutoSearchEngine._sample_candidate`](04_search.py#L876) | 54738 |
| [`AutoSearchEngine._constrain_cutoff_pair`](04_search.py#L880) | 54742 |
| [`AutoSearchEngine._build_trial_cfg`](04_search.py#L892) | 54754 |
| [`AutoSearchEngine._metric_snapshot`](04_search.py#L1034) | 54896 |
| [`AutoSearchEngine._target_value`](04_search.py#L1075) | 54937 |
| [`AutoSearchEngine._target_count`](04_search.py#L1084) | 54946 |
| [`AutoSearchEngine._score_metric_history`](04_search.py#L1089) | 54951 |
| [`AutoSearchEngine._calibrate_from_baseline`](04_search.py#L1121) | 54983 |
| [`AutoSearchEngine._reference_target_limits`](04_search.py#L1179) | 55041 |
| [`AutoSearchEngine._paired_validation_reference`](04_search.py#L1193) | 55055 |
| [`AutoSearchEngine._cross_trial_memory_assessment`](04_search.py#L1208) | 55070 |
| [`AutoSearchEngine._make_progress`](04_search.py#L1346) | 55208 |
| [`AutoSearchEngine._train_candidate`](04_search.py#L1430) | 55292 |
| [`AutoSearchEngine.run`](04_search.py#L1433) | 55295 |

</details>

## Force strata, observation masks and class weights

<details>
<summary>Definitions in 05_force_weights.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_force_stratum`](05_force_weights.py#L8) | 56303 |
| [`_stream_force_strata`](05_force_weights.py#L16) | 56311 |
| [`_stratified_force_weights`](05_force_weights.py#L45) | 56340 |
| [`_mechanical_balance_codes`](05_force_weights.py#L68) | 56363 |
| [`_drop_training_remainder`](05_force_weights.py#L109) | 56404 |
| [`_SupplementTarget`](05_force_weights.py#L117) | 56412 |
| [`_optical_loss_dimensions`](05_force_weights.py#L151) | 56446 |
| [`_gap_ground_truth`](05_force_weights.py#L158) | 56453 |
| [`_gap_observed`](05_force_weights.py#L173) | 56468 |
| [`_gap_classes_tensor`](05_force_weights.py#L181) | 56476 |
| [`_gap_loss_weights`](05_force_weights.py#L188) | 56483 |
| [`_configuration_kind`](05_force_weights.py#L199) | 56494 |
| [`_internal_displacements`](05_force_weights.py#L213) | 56508 |
| [`_periodic_mandel_basis`](05_force_weights.py#L218) | 56513 |
| [`_green_deformation`](05_force_weights.py#L228) | 56523 |
| [`_elastic_neighbor_cache`](05_force_weights.py#L233) | 56528 |
| [`_strain_sample`](05_force_weights.py#L256) | 56551 |
| [`_relaxed_stiffness`](05_force_weights.py#L272) | 56567 |
| [`_ElasticWorkBudget`](05_force_weights.py#L288) | 56583 |
| [`_ElasticWorkBudget.ready`](05_force_weights.py#L295) | 56590 |
| [`_ElasticWorkBudget.charge`](05_force_weights.py#L298) | 56593 |
| [`_require_curvature_cutoff`](05_force_weights.py#L309) | 56604 |
| [`_elastic_training_weight`](05_force_weights.py#L314) | 56609 |
| [`_elastic_ion_convention`](05_force_weights.py#L326) | 56621 |
| [`_elastic_schur`](05_force_weights.py#L341) | 56636 |
| [`_elastic_project`](05_force_weights.py#L353) | 56648 |
| [`_elastic_frame_seed`](05_force_weights.py#L359) | 56654 |
| [`_elastic_stability_probe`](05_force_weights.py#L376) | 56671 |

</details>

## Linear solves and relaxation constraints for elastic targets

<details>
<summary>Definitions in 06_elastic_systems.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cg`](06_elastic_systems.py#L3) | 56704 |
| [`_elastic_force_tangent`](06_elastic_systems.py#L54) | 56755 |
| [`_elastic_hvp_points`](06_elastic_systems.py#L61) | 56762 |
| [`_elastic_relaxed_hvp`](06_elastic_systems.py#L72) | 56773 |
| [`_elastic_precision_view`](06_elastic_systems.py#L150) | 56851 |
| [`_elastic_probe_step`](06_elastic_systems.py#L177) | 56878 |
| [`_elastic_tangent_units`](06_elastic_systems.py#L186) | 56887 |
| [`_elastic_internal_minima`](06_elastic_systems.py#L203) | 56904 |
| [`_elastic_stationary_tangent`](06_elastic_systems.py#L304) | 57005 |
| [`_elastic_principal_direction`](06_elastic_systems.py#L373) | 57074 |
| [`_elastic_variational_work`](06_elastic_systems.py#L384) | 57085 |
| [`_elastic_gamma_evidence`](06_elastic_systems.py#L417) | 57118 |
| [`_elastic_signed_work`](06_elastic_systems.py#L440) | 57141 |
| [`_stiffness_label_is_stable`](06_elastic_systems.py#L500) | 57201 |
| [`_elastic_directional_loss`](06_elastic_systems.py#L525) | 57226 |
| [`_elastic_sample_indices`](06_elastic_systems.py#L799) | 57500 |

</details>

## Elastic objectives and mechanical validation

<details>
<summary>Definitions in 07_elastic_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_training_term`](07_elastic_losses.py#L3) | 57516 |
| [`_StrainTopologyCache`](07_elastic_losses.py#L106) | 57619 |
| [`_StrainTopologyCache.__init__`](07_elastic_losses.py#L115) | 57628 |
| [`_StrainTopologyCache.lookup`](07_elastic_losses.py#L120) | 57633 |
| [`_strain_probe`](07_elastic_losses.py#L141) | 57654 |
| [`_MechanicalValidation`](07_elastic_losses.py#L347) | 57860 |
| [`_MechanicalValidation.__init__`](07_elastic_losses.py#L350) | 57863 |
| [`_MechanicalValidation.curvature_metrics`](07_elastic_losses.py#L359) | 57872 |
| [`_MechanicalValidation._score_curvature`](07_elastic_losses.py#L373) | 57886 |
| [`_MechanicalValidation.probe`](07_elastic_losses.py#L402) | 57915 |
| [`_MechanicalValidation.observe`](07_elastic_losses.py#L438) | 57951 |
| [`_MechanicalValidation._add`](07_elastic_losses.py#L500) | 58013 |
| [`_MechanicalValidation._record`](07_elastic_losses.py#L523) | 58036 |
| [`_MechanicalValidation.report`](07_elastic_losses.py#L536) | 58049 |
| [`_compare_base_mechanics`](07_elastic_losses.py#L556) | 58069 |
| [`_collect_gap_validation`](07_elastic_losses.py#L583) | 58096 |
| [`_gap_validation_report`](07_elastic_losses.py#L606) | 58119 |
| [`_gap_bin_report`](07_elastic_losses.py#L643) | 58156 |
| [`_model_gap_calibration`](07_elastic_losses.py#L655) | 58168 |
| [`_set_model_gap_calibration`](07_elastic_losses.py#L663) | 58176 |
| [`_MLXOpticalObjective`](07_elastic_losses.py#L674) | 58187 |
| [`_MLXOpticalObjective.forward`](07_elastic_losses.py#L678) | 58191 |
| [`_MLXOpticalObjective.backward`](07_elastic_losses.py#L698) | 58211 |

</details>

## Energy gaps, absorption, optical objectives and validation

<details>
<summary>Definitions in 08_optical_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_huber_elements`](08_optical_losses.py#L3) | 58215 |
| [`_optical_sample_cap`](08_optical_losses.py#L9) | 58221 |
| [`_optical_smooth_l1`](08_optical_losses.py#L13) | 58225 |
| [`_carrier_log_score`](08_optical_losses.py#L28) | 58240 |
| [`_gap_supervision`](08_optical_losses.py#L66) | 58278 |
| [`_subgap_interband_absorption_loss`](08_optical_losses.py#L112) | 58324 |
| [`_interband_onset_term`](08_optical_losses.py#L192) | 58404 |
| [`_masked_optical_huber`](08_optical_losses.py#L214) | 58426 |
| [`_supplement_target_loss`](08_optical_losses.py#L266) | 58478 |
| [`_combine_gap_bce_statistics`](08_optical_losses.py#L330) | 58542 |
| [`_weighted_optical_terms`](08_optical_losses.py#L341) | 58553 |
| [`_epoch_optical_objective`](08_optical_losses.py#L359) | 58571 |
| [`_BandPathAudit`](08_optical_losses.py#L364) | 58576 |
| [`_BandPathAudit.__init__`](08_optical_losses.py#L372) | 58584 |
| [`_BandPathAudit.observe`](08_optical_losses.py#L376) | 58588 |
| [`_BandPathAudit.report`](08_optical_losses.py#L414) | 58626 |
| [`_OpticalValidation`](08_optical_losses.py#L420) | 58632 |
| [`_OpticalValidation.__init__`](08_optical_losses.py#L423) | 58635 |
| [`_OpticalValidation.observe_shg_dc`](08_optical_losses.py#L432) | 58644 |
| [`_OpticalValidation.observed_components`](08_optical_losses.py#L451) | 58663 |
| [`_OpticalValidation.observe_rpa_dc`](08_optical_losses.py#L461) | 58673 |
| [`_OpticalValidation.observe_static`](08_optical_losses.py#L481) | 58693 |
| [`_OpticalValidation.observe_spectrum`](08_optical_losses.py#L506) | 58718 |
| [`_OpticalValidation.report`](08_optical_losses.py#L561) | 58773 |

</details>
