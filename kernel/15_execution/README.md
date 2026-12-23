# Training, evaluation and physical tests

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_training_entry.py`](01_training_entry.py) | 65887–66215 | Parameter averaging, training entry points and checkpoint weights |
| [`02_sampling.py`](02_sampling.py) | 66216–66825 | Grouped batches and composite dataset sampling |
| [`03_training_loop.py`](03_training_loop.py) | 66826–70600 | Training epochs, loss assembly, gradients and validation |
| [`04_loading.py`](04_loading.py) | 70601–71121 | Configuration parsing and inference models |
| [`05_evaluation.py`](05_evaluation.py) | 71122–71786 | Checkpoint evaluation and error aggregation |
| [`06_self_tests.py`](06_self_tests.py) | 71787–72056 | Symmetry checks, derivatives and the regression entry point |

## Parameter averaging, training entry points and checkpoint weights

<details>
<summary>Definitions in 01_training_entry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ParameterEMA`](01_training_entry.py#L3) | 65889 |
| [`_ParameterEMA.__init__`](01_training_entry.py#L6) | 65892 |
| [`_ParameterEMA.update`](01_training_entry.py#L13) | 65899 |
| [`_ParameterEMA.apply`](01_training_entry.py#L25) | 65911 |
| [`train_dual_layer`](01_training_entry.py#L44) | 65930 |
| [`_pristine_transition_start`](01_training_entry.py#L56) | 65942 |
| [`_oscillator_training_start`](01_training_entry.py#L78) | 65964 |
| [`_elastic_scalar_axes`](01_training_entry.py#L130) | 66016 |
| [`_elastic_scalar_pullback_`](01_training_entry.py#L147) | 66033 |
| [`_elastic_scalar_step`](01_training_entry.py#L157) | 66043 |
| [`_optical_axis_parameters`](01_training_entry.py#L176) | 66062 |
| [`_optical_axis_gradients_`](01_training_entry.py#L206) | 66092 |
| [`_optical_axis_step`](01_training_entry.py#L228) | 66114 |
| [`_band_adam_groups`](01_training_entry.py#L253) | 66139 |
| [`_joint_ground_lr`](01_training_entry.py#L300) | 66186 |
| [`_migrate_checkpoint_loss_weights`](01_training_entry.py#L314) | 66200 |

</details>

## Grouped batches and composite dataset sampling

<details>
<summary>Definitions in 02_sampling.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_FixedGraphBatchSampler`](02_sampling.py#L3) | 66218 |
| [`_FixedGraphBatchSampler.__init__`](02_sampling.py#L9) | 66224 |
| [`_FixedGraphBatchSampler._epoch_batches`](02_sampling.py#L139) | 66354 |
| [`_FixedGraphBatchSampler._count_epoch`](02_sampling.py#L165) | 66380 |
| [`_FixedGraphBatchSampler.__iter__`](02_sampling.py#L173) | 66388 |
| [`_FixedGraphBatchSampler.__len__`](02_sampling.py#L186) | 66401 |
| [`_CompositeCurriculumBatchSampler`](02_sampling.py#L192) | 66407 |
| [`_CompositeCurriculumBatchSampler.__init__`](02_sampling.py#L199) | 66414 |
| [`_CompositeCurriculumBatchSampler._omat_epoch_indices`](02_sampling.py#L266) | 66481 |
| [`_CompositeCurriculumBatchSampler._role_batches`](02_sampling.py#L300) | 66515 |
| [`_CompositeCurriculumBatchSampler._estimate_role_steps`](02_sampling.py#L331) | 66546 |
| [`_CompositeCurriculumBatchSampler._count_role_indices`](02_sampling.py#L358) | 66573 |
| [`_CompositeCurriculumBatchSampler._prepare_epoch`](02_sampling.py#L376) | 66591 |
| [`_CompositeCurriculumBatchSampler._iter_role_batches`](02_sampling.py#L426) | 66641 |
| [`_CompositeCurriculumBatchSampler._interleave_batches`](02_sampling.py#L462) | 66677 |
| [`_CompositeCurriculumBatchSampler._update_batch_stats`](02_sampling.py#L482) | 66697 |
| [`_CompositeCurriculumBatchSampler.__iter__`](02_sampling.py#L500) | 66715 |
| [`_CompositeCurriculumBatchSampler.__len__`](02_sampling.py#L534) | 66749 |
| [`_loader_worker_init`](02_sampling.py#L552) | 66767 |
| [`_collate_training_payload`](02_sampling.py#L557) | 66772 |
| [`_consume_training_payload`](02_sampling.py#L567) | 66782 |
| [`_training_loaders`](02_sampling.py#L576) | 66791 |

</details>

## Training epochs, loss assembly, gradients and validation

<details>
<summary>Definitions in 03_training_loop.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_train_dual_layer_impl`](03_training_loop.py#L3) | 66828 |

</details>

## Configuration parsing and inference models

<details>
<summary>Definitions in 04_loading.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_coerce_config_bool`](04_loading.py#L3) | 70603 |
| [`_coerce_like_default`](04_loading.py#L15) | 70615 |
| [`_deep_merge_config`](04_loading.py#L29) | 70629 |
| [`_coerce_train_field`](04_loading.py#L84) | 70684 |
| [`_gui_quantum_train_options`](04_loading.py#L99) | 70699 |
| [`_gui_control_text`](04_loading.py#L118) | 70718 |
| [`_legacy_vars_to_gui_values`](04_loading.py#L131) | 70731 |
| [`_train_payload_from_gui_values`](04_loading.py#L143) | 70743 |
| [`_quantum_auto_flags`](04_loading.py#L203) | 70803 |
| [`_model_response_flags`](04_loading.py#L218) | 70818 |
| [`_extract_train_config_payload`](04_loading.py#L236) | 70836 |
| [`_extract_gui_values_from_config`](04_loading.py#L298) | 70898 |
| [`_migrate_gap_weights`](04_loading.py#L353) | 70953 |
| [`train_config_from_dict`](04_loading.py#L368) | 70968 |
| [`_checkpoint_device`](04_loading.py#L410) | 71010 |
| [`checkpoint_model_mode`](04_loading.py#L425) | 71025 |
| [`_inference_model`](04_loading.py#L488) | 71088 |
| [`_add_inference_arguments`](04_loading.py#L516) | 71116 |

</details>

## Checkpoint evaluation and error aggregation

<details>
<summary>Definitions in 05_evaluation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`evaluate_checkpoint`](05_evaluation.py#L3) | 71124 |
| [`_label_driven_sockets`](05_evaluation.py#L67) | 71188 |
| [`_with_evaluation_dtype`](05_evaluation.py#L114) | 71235 |
| [`_ground_evaluation`](05_evaluation.py#L124) | 71245 |
| [`_evaluate_loaded_checkpoint`](05_evaluation.py#L131) | 71252 |

</details>

## Symmetry checks, derivatives and the regression entry point

<details>
<summary>Definitions in 06_self_tests.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_load_regression_suite`](06_self_tests.py#L3) | 71789 |
| [`run_physics_self_tests`](06_self_tests.py#L16) | 71802 |
| [`_fmt_p`](06_self_tests.py#L254) | 72040 |
| [`GuiLogger`](06_self_tests.py#L261) | 72047 |
| [`GuiLogger.__init__`](06_self_tests.py#L263) | 72049 |
| [`GuiLogger.log`](06_self_tests.py#L264) | 72050 |
| [`GuiLogger.pump`](06_self_tests.py#L265) | 72051 |

</details>
