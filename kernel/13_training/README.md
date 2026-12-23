# Optimization and model selection

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 51709–52835 | Training parameters and validation metrics |
| [`02_losses.py`](02_losses.py) | 52836–53809 | Weighted objectives, moment fitting and tensor losses |
| [`03_search_space.py`](03_search_space.py) | 53810–54256 | Search parameters, sampling and Bayesian updates |
| [`04_search.py`](04_search.py) | 54257–56687 | Model selection and optimization trials |
| [`05_force_weights.py`](05_force_weights.py) | 56688–57110 | Force strata, observation masks and class weights |
| [`06_elastic_systems.py`](06_elastic_systems.py) | 57111–57927 | Linear solves and relaxation constraints for elastic targets |
| [`07_elastic_losses.py`](07_elastic_losses.py) | 57928–58631 | Elastic objectives and mechanical validation |
| [`08_optical_losses.py`](08_optical_losses.py) | 58632–59235 | Energy gaps, absorption, optical objectives and validation |

## Training parameters and validation metrics

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TrainConfig`](01_configuration.py#L8) | 51716 |
| [`_train_config_default`](01_configuration.py#L260) | 51968 |
| [`_derivative_edge_budget`](01_configuration.py#L272) | 51980 |
| [`_spectrum_sockets`](01_configuration.py#L476) | 52184 |
| [`_finalize_spectrum_metrics`](01_configuration.py#L515) | 52223 |
| [`_is_diagnostic_metric`](01_configuration.py#L535) | 52243 |
| [`_resolve_validation_mae_scale`](01_configuration.py#L544) | 52252 |
| [`_validation_score_terms`](01_configuration.py#L558) | 52266 |
| [`_training_score_terms`](01_configuration.py#L588) | 52296 |
| [`_RegressionPairReservoir`](01_configuration.py#L629) | 52337 |
| [`_RegressionPairReservoir.__init__`](01_configuration.py#L632) | 52340 |
| [`_RegressionPairReservoir.add`](01_configuration.py#L639) | 52347 |
| [`_write_regression_plot_data`](01_configuration.py#L669) | 52377 |
| [`_load_regression_plot_data`](01_configuration.py#L714) | 52422 |
| [`_draw_regression_replay_panel`](01_configuration.py#L757) | 52465 |
| [`_event_core_mae`](01_configuration.py#L830) | 52538 |
| [`_event_response_mae`](01_configuration.py#L847) | 52555 |
| [`_event_all_mae`](01_configuration.py#L861) | 52569 |
| [`_ordered_mae_metric_names`](01_configuration.py#L870) | 52578 |
| [`_ordered_plottable_mae_metric_names`](01_configuration.py#L879) | 52587 |
| [`_mae_metric_legend_label`](01_configuration.py#L887) | 52595 |
| [`_set_combined_mae_axis_scale`](01_configuration.py#L897) | 52605 |
| [`_automatic_panel_grid`](01_configuration.py#L920) | 52628 |
| [`_add_combined_mae_legends`](01_configuration.py#L938) | 52646 |
| [`_metric_event_summary`](01_configuration.py#L1036) | 52744 |
| [`_hdf5_available_validation_labels`](01_configuration.py#L1066) | 52774 |
| [`_supported_response_validation_targets`](01_configuration.py#L1080) | 52788 |
| [`_stage_default_validation_targets`](01_configuration.py#L1100) | 52808 |

</details>

## Weighted objectives, moment fitting and tensor losses

<details>
<summary>Definitions in 02_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_expanded_property_weight`](02_losses.py#L3) | 52838 |
| [`_absolute_dipole_weights`](02_losses.py#L43) | 52878 |
| [`_batch_has_label`](02_losses.py#L55) | 52890 |
| [`_graph_label_activity`](02_losses.py#L75) | 52910 |
| [`_workflow_uses_response_terms`](02_losses.py#L134) | 52969 |
| [`_masked_mae_statistics`](02_losses.py#L139) | 52974 |
| [`_batch_structure_summary`](02_losses.py#L156) | 52991 |
| [`_batch_structure_ids`](02_losses.py#L177) | 53012 |
| [`_BadSampleError`](02_losses.py#L191) | 53026 |
| [`_BadSampleError.__init__`](02_losses.py#L194) | 53029 |
| [`_is_isolatable_numerical_exception`](02_losses.py#L200) | 53035 |
| [`_split_graph_batch`](02_losses.py#L213) | 53048 |
| [`_atomic_data_is_finite`](02_losses.py#L222) | 53057 |
| [`_collate_response_graphs`](02_losses.py#L250) | 53085 |
| [`_collate_valid_atomic_data`](02_losses.py#L286) | 53121 |
| [`_nonfinite_gradient_parameters`](02_losses.py#L303) | 53138 |
| [`_host_reductions`](02_losses.py#L323) | 53158 |
| [`_max_magnitudes`](02_losses.py#L343) | 53178 |
| [`_nonfinite_state_entries`](02_losses.py#L357) | 53192 |
| [`_nonfinite_model_state_names`](02_losses.py#L364) | 53199 |
| [`_nonfinite_optimizer_state_names`](02_losses.py#L373) | 53208 |
| [`_moment_work_metric`](02_losses.py#L391) | 53226 |
| [`_moment_radial_operator`](02_losses.py#L437) | 53272 |
| [`_moment_radial_step`](02_losses.py#L469) | 53304 |
| [`_moment_affine_rows`](02_losses.py#L486) | 53321 |
| [`_moment_affine_prox_`](02_losses.py#L520) | 53355 |
| [`_moment_common_direction_`](02_losses.py#L556) | 53391 |
| [`_clip_grad_norm_stable`](02_losses.py#L569) | 53404 |
| [`_fit_forward`](02_losses.py#L613) | 53448 |
| [`_fit_energy_error`](02_losses.py#L651) | 53486 |
| [`_fit_energy_pair`](02_losses.py#L663) | 53498 |
| [`_validation_values`](02_losses.py#L671) | 53506 |
| [`_nonfinite_output_names`](02_losses.py#L689) | 53524 |
| [`_waloss_terms_for_batch`](02_losses.py#L700) | 53535 |
| [`_born_tensor_loss`](02_losses.py#L749) | 53584 |
| [`_additional_physics_loss`](02_losses.py#L778) | 53613 |
| [`_AutoSearchMemoryPressureError`](02_losses.py#L966) | 53801 |
| [`_search_effect_scale`](02_losses.py#L969) | 53804 |
| [`_search_effect_percent`](02_losses.py#L973) | 53808 |

</details>

## Search parameters, sampling and Bayesian updates

<details>
<summary>Definitions in 03_search_space.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchConfig`](03_search_space.py#L4) | 53813 |
| [`normalize_search_space_spec`](03_search_space.py#L91) | 53900 |
| [`search_space_spec_to_editor`](03_search_space.py#L136) | 53945 |
| [`search_space_spec_from_editor`](03_search_space.py#L149) | 53958 |
| [`_auto_emit`](03_search_space.py#L165) | 53974 |
| [`_TinyTorchGP`](03_search_space.py#L207) | 54016 |
| [`_TinyTorchGP.__init__`](03_search_space.py#L213) | 54022 |
| [`_TinyTorchGP._factor`](03_search_space.py#L234) | 54043 |
| [`_TinyTorchGP.predict`](03_search_space.py#L240) | 54049 |
| [`_BayesianCore`](03_search_space.py#L250) | 54059 |
| [`_BayesianCore.__init__`](03_search_space.py#L252) | 54061 |
| [`_BayesianCore._encode`](03_search_space.py#L260) | 54069 |
| [`_BayesianCore._decode`](03_search_space.py#L300) | 54109 |
| [`_BayesianCore.add_observation`](03_search_space.py#L336) | 54145 |
| [`_BayesianCore.ready`](03_search_space.py#L344) | 54153 |
| [`_BayesianCore.design`](03_search_space.py#L347) | 54156 |
| [`_BayesianCore.suggest`](03_search_space.py#L367) | 54176 |

</details>

## Model selection and optimization trials

<details>
<summary>Definitions in 04_search.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AutoSearchEngine`](04_search.py#L3) | 54259 |
| [`AutoSearchEngine._positive_loss_sampler`](04_search.py#L220) | 54476 |
| [`AutoSearchEngine._target_label_names`](04_search.py#L246) | 54502 |
| [`AutoSearchEngine._subset_diagnostics`](04_search.py#L251) | 54507 |
| [`AutoSearchEngine._ensure_exact_required_validation_coverage`](04_search.py#L364) | 54620 |
| [`AutoSearchEngine.__init__`](04_search.py#L501) | 54757 |
| [`AutoSearchEngine._values_equal`](04_search.py#L618) | 54874 |
| [`AutoSearchEngine._plain_value`](04_search.py#L629) | 54885 |
| [`AutoSearchEngine.parameter_group`](04_search.py#L634) | 54890 |
| [`AutoSearchEngine._extract_current`](04_search.py#L644) | 54900 |
| [`AutoSearchEngine._distinct_values`](04_search.py#L718) | 54974 |
| [`AutoSearchEngine._sample_value`](04_search.py#L727) | 54983 |
| [`AutoSearchEngine._sample_from_space`](04_search.py#L751) | 55007 |
| [`AutoSearchEngine._screening_values`](04_search.py#L762) | 55018 |
| [`AutoSearchEngine._sensitivity_plan`](04_search.py#L803) | 55059 |
| [`AutoSearchEngine.planned_trial_counts`](04_search.py#L842) | 55098 |
| [`AutoSearchEngine._selected_refinement_groups`](04_search.py#L855) | 55111 |
| [`AutoSearchEngine._sample_candidate`](04_search.py#L874) | 55130 |
| [`AutoSearchEngine._constrain_cutoff_pair`](04_search.py#L878) | 55134 |
| [`AutoSearchEngine._build_trial_cfg`](04_search.py#L890) | 55146 |
| [`AutoSearchEngine._metric_snapshot`](04_search.py#L1032) | 55288 |
| [`AutoSearchEngine._target_value`](04_search.py#L1073) | 55329 |
| [`AutoSearchEngine._target_count`](04_search.py#L1082) | 55338 |
| [`AutoSearchEngine._score_metric_history`](04_search.py#L1087) | 55343 |
| [`AutoSearchEngine._calibrate_from_baseline`](04_search.py#L1119) | 55375 |
| [`AutoSearchEngine._reference_target_limits`](04_search.py#L1177) | 55433 |
| [`AutoSearchEngine._paired_validation_reference`](04_search.py#L1191) | 55447 |
| [`AutoSearchEngine._cross_trial_memory_assessment`](04_search.py#L1206) | 55462 |
| [`AutoSearchEngine._make_progress`](04_search.py#L1344) | 55600 |
| [`AutoSearchEngine._train_candidate`](04_search.py#L1428) | 55684 |
| [`AutoSearchEngine.run`](04_search.py#L1431) | 55687 |

</details>

## Force strata, observation masks and class weights

<details>
<summary>Definitions in 05_force_weights.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_force_stratum`](05_force_weights.py#L8) | 56695 |
| [`_stream_force_strata`](05_force_weights.py#L16) | 56703 |
| [`_stratified_force_weights`](05_force_weights.py#L45) | 56732 |
| [`_mechanical_balance_codes`](05_force_weights.py#L68) | 56755 |
| [`_drop_training_remainder`](05_force_weights.py#L109) | 56796 |
| [`_SupplementTarget`](05_force_weights.py#L117) | 56804 |
| [`_optical_loss_dimensions`](05_force_weights.py#L151) | 56838 |
| [`_gap_ground_truth`](05_force_weights.py#L158) | 56845 |
| [`_gap_observed`](05_force_weights.py#L173) | 56860 |
| [`_gap_classes_tensor`](05_force_weights.py#L181) | 56868 |
| [`_gap_loss_weights`](05_force_weights.py#L188) | 56875 |
| [`_configuration_kind`](05_force_weights.py#L199) | 56886 |
| [`_wire_rotation`](05_force_weights.py#L213) | 56900 |
| [`_internal_displacements`](05_force_weights.py#L223) | 56910 |
| [`_periodic_mandel_basis`](05_force_weights.py#L230) | 56917 |
| [`_green_deformation`](05_force_weights.py#L240) | 56927 |
| [`_elastic_neighbor_cache`](05_force_weights.py#L245) | 56932 |
| [`_strain_sample`](05_force_weights.py#L268) | 56955 |
| [`_relaxed_stiffness`](05_force_weights.py#L284) | 56971 |
| [`_ElasticWorkBudget`](05_force_weights.py#L300) | 56987 |
| [`_ElasticWorkBudget.ready`](05_force_weights.py#L307) | 56994 |
| [`_ElasticWorkBudget.charge`](05_force_weights.py#L310) | 56997 |
| [`_require_curvature_cutoff`](05_force_weights.py#L321) | 57008 |
| [`_elastic_training_weight`](05_force_weights.py#L326) | 57013 |
| [`_elastic_ion_convention`](05_force_weights.py#L338) | 57025 |
| [`_elastic_schur`](05_force_weights.py#L353) | 57040 |
| [`_elastic_project`](05_force_weights.py#L365) | 57052 |
| [`_elastic_frame_seed`](05_force_weights.py#L375) | 57062 |
| [`_elastic_stability_probe`](05_force_weights.py#L392) | 57079 |

</details>

## Linear solves and relaxation constraints for elastic targets

<details>
<summary>Definitions in 06_elastic_systems.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cg`](06_elastic_systems.py#L3) | 57113 |
| [`_elastic_force_tangent`](06_elastic_systems.py#L56) | 57166 |
| [`_elastic_hvp_points`](06_elastic_systems.py#L63) | 57173 |
| [`_elastic_relaxed_hvp`](06_elastic_systems.py#L74) | 57184 |
| [`_elastic_precision_view`](06_elastic_systems.py#L153) | 57263 |
| [`_elastic_probe_step`](06_elastic_systems.py#L180) | 57290 |
| [`_elastic_tangent_units`](06_elastic_systems.py#L189) | 57299 |
| [`_elastic_internal_minima`](06_elastic_systems.py#L206) | 57316 |
| [`_elastic_stationary_tangent`](06_elastic_systems.py#L309) | 57419 |
| [`_elastic_principal_direction`](06_elastic_systems.py#L378) | 57488 |
| [`_elastic_variational_work`](06_elastic_systems.py#L389) | 57499 |
| [`_elastic_gamma_evidence`](06_elastic_systems.py#L422) | 57532 |
| [`_elastic_signed_work`](06_elastic_systems.py#L445) | 57555 |
| [`_stiffness_label_is_stable`](06_elastic_systems.py#L505) | 57615 |
| [`_elastic_directional_loss`](06_elastic_systems.py#L530) | 57640 |
| [`_elastic_sample_indices`](06_elastic_systems.py#L804) | 57914 |

</details>

## Elastic objectives and mechanical validation

<details>
<summary>Definitions in 07_elastic_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_training_term`](07_elastic_losses.py#L3) | 57930 |
| [`_StrainTopologyCache`](07_elastic_losses.py#L106) | 58033 |
| [`_StrainTopologyCache.__init__`](07_elastic_losses.py#L115) | 58042 |
| [`_StrainTopologyCache.lookup`](07_elastic_losses.py#L120) | 58047 |
| [`_strain_probe`](07_elastic_losses.py#L141) | 58068 |
| [`_MechanicalValidation`](07_elastic_losses.py#L348) | 58275 |
| [`_MechanicalValidation.__init__`](07_elastic_losses.py#L351) | 58278 |
| [`_MechanicalValidation.curvature_metrics`](07_elastic_losses.py#L360) | 58287 |
| [`_MechanicalValidation._score_curvature`](07_elastic_losses.py#L374) | 58301 |
| [`_MechanicalValidation.probe`](07_elastic_losses.py#L403) | 58330 |
| [`_MechanicalValidation.observe`](07_elastic_losses.py#L439) | 58366 |
| [`_MechanicalValidation._add`](07_elastic_losses.py#L501) | 58428 |
| [`_MechanicalValidation._record`](07_elastic_losses.py#L524) | 58451 |
| [`_MechanicalValidation.report`](07_elastic_losses.py#L537) | 58464 |
| [`_compare_base_mechanics`](07_elastic_losses.py#L557) | 58484 |
| [`_collect_gap_validation`](07_elastic_losses.py#L584) | 58511 |
| [`_gap_validation_report`](07_elastic_losses.py#L607) | 58534 |
| [`_gap_bin_report`](07_elastic_losses.py#L648) | 58575 |
| [`_model_gap_calibration`](07_elastic_losses.py#L660) | 58587 |
| [`_set_model_gap_calibration`](07_elastic_losses.py#L668) | 58595 |
| [`_MLXOpticalObjective`](07_elastic_losses.py#L679) | 58606 |
| [`_MLXOpticalObjective.forward`](07_elastic_losses.py#L683) | 58610 |
| [`_MLXOpticalObjective.backward`](07_elastic_losses.py#L703) | 58630 |

</details>

## Energy gaps, absorption, optical objectives and validation

<details>
<summary>Definitions in 08_optical_losses.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_huber_elements`](08_optical_losses.py#L3) | 58634 |
| [`_optical_sample_cap`](08_optical_losses.py#L9) | 58640 |
| [`_optical_smooth_l1`](08_optical_losses.py#L13) | 58644 |
| [`_carrier_log_score`](08_optical_losses.py#L28) | 58659 |
| [`_gap_supervision`](08_optical_losses.py#L66) | 58697 |
| [`_subgap_interband_absorption_loss`](08_optical_losses.py#L112) | 58743 |
| [`_interband_onset_term`](08_optical_losses.py#L192) | 58823 |
| [`_masked_optical_huber`](08_optical_losses.py#L214) | 58845 |
| [`_supplement_target_loss`](08_optical_losses.py#L266) | 58897 |
| [`_combine_gap_bce_statistics`](08_optical_losses.py#L330) | 58961 |
| [`_weighted_optical_terms`](08_optical_losses.py#L341) | 58972 |
| [`_epoch_optical_objective`](08_optical_losses.py#L359) | 58990 |
| [`_BandPathAudit`](08_optical_losses.py#L364) | 58995 |
| [`_BandPathAudit.__init__`](08_optical_losses.py#L372) | 59003 |
| [`_BandPathAudit.observe`](08_optical_losses.py#L376) | 59007 |
| [`_BandPathAudit.report`](08_optical_losses.py#L414) | 59045 |
| [`_OpticalValidation`](08_optical_losses.py#L420) | 59051 |
| [`_OpticalValidation.__init__`](08_optical_losses.py#L423) | 59054 |
| [`_OpticalValidation.observe_shg_dc`](08_optical_losses.py#L432) | 59063 |
| [`_OpticalValidation.observed_components`](08_optical_losses.py#L451) | 59082 |
| [`_OpticalValidation.observe_rpa_dc`](08_optical_losses.py#L461) | 59092 |
| [`_OpticalValidation.observe_static`](08_optical_losses.py#L481) | 59112 |
| [`_OpticalValidation.observe_spectrum`](08_optical_losses.py#L506) | 59137 |
| [`_OpticalValidation.report`](08_optical_losses.py#L561) | 59192 |

</details>
