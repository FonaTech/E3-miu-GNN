# Training, evaluation and physical tests

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_training_entry.py`](01_training_entry.py) | 65335–65663 | Parameter averaging, training entry points and checkpoint weights |
| [`02_sampling.py`](02_sampling.py) | 65664–66273 | Grouped batches and composite dataset sampling |
| [`03_training_loop.py`](03_training_loop.py) | 66274–70052 | Training epochs, loss assembly, gradients and validation |
| [`04_loading.py`](04_loading.py) | 70053–70483 | Configuration parsing and inference models |
| [`05_evaluation.py`](05_evaluation.py) | 70484–71107 | Checkpoint evaluation and error aggregation |
| [`06_self_tests.py`](06_self_tests.py) | 71108–71370 | Symmetry checks, derivatives and the regression entry point |

## Parameter averaging, training entry points and checkpoint weights

<details>
<summary>Definitions in 01_training_entry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ParameterEMA`](01_training_entry.py#L3) | 65337 |
| [`_ParameterEMA.__init__`](01_training_entry.py#L6) | 65340 |
| [`_ParameterEMA.update`](01_training_entry.py#L13) | 65347 |
| [`_ParameterEMA.apply`](01_training_entry.py#L25) | 65359 |
| [`train_dual_layer`](01_training_entry.py#L44) | 65378 |
| [`_pristine_transition_start`](01_training_entry.py#L56) | 65390 |
| [`_oscillator_training_start`](01_training_entry.py#L78) | 65412 |
| [`_elastic_scalar_axes`](01_training_entry.py#L130) | 65464 |
| [`_elastic_scalar_pullback_`](01_training_entry.py#L147) | 65481 |
| [`_elastic_scalar_step`](01_training_entry.py#L157) | 65491 |
| [`_optical_axis_parameters`](01_training_entry.py#L176) | 65510 |
| [`_optical_axis_gradients_`](01_training_entry.py#L206) | 65540 |
| [`_optical_axis_step`](01_training_entry.py#L228) | 65562 |
| [`_band_adam_groups`](01_training_entry.py#L253) | 65587 |
| [`_joint_ground_lr`](01_training_entry.py#L300) | 65634 |
| [`_migrate_checkpoint_loss_weights`](01_training_entry.py#L314) | 65648 |

</details>

## Grouped batches and composite dataset sampling

<details>
<summary>Definitions in 02_sampling.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_FixedGraphBatchSampler`](02_sampling.py#L3) | 65666 |
| [`_FixedGraphBatchSampler.__init__`](02_sampling.py#L9) | 65672 |
| [`_FixedGraphBatchSampler._epoch_batches`](02_sampling.py#L139) | 65802 |
| [`_FixedGraphBatchSampler._count_epoch`](02_sampling.py#L165) | 65828 |
| [`_FixedGraphBatchSampler.__iter__`](02_sampling.py#L173) | 65836 |
| [`_FixedGraphBatchSampler.__len__`](02_sampling.py#L186) | 65849 |
| [`_CompositeCurriculumBatchSampler`](02_sampling.py#L192) | 65855 |
| [`_CompositeCurriculumBatchSampler.__init__`](02_sampling.py#L199) | 65862 |
| [`_CompositeCurriculumBatchSampler._omat_epoch_indices`](02_sampling.py#L266) | 65929 |
| [`_CompositeCurriculumBatchSampler._role_batches`](02_sampling.py#L300) | 65963 |
| [`_CompositeCurriculumBatchSampler._estimate_role_steps`](02_sampling.py#L331) | 65994 |
| [`_CompositeCurriculumBatchSampler._count_role_indices`](02_sampling.py#L358) | 66021 |
| [`_CompositeCurriculumBatchSampler._prepare_epoch`](02_sampling.py#L376) | 66039 |
| [`_CompositeCurriculumBatchSampler._iter_role_batches`](02_sampling.py#L426) | 66089 |
| [`_CompositeCurriculumBatchSampler._interleave_batches`](02_sampling.py#L462) | 66125 |
| [`_CompositeCurriculumBatchSampler._update_batch_stats`](02_sampling.py#L482) | 66145 |
| [`_CompositeCurriculumBatchSampler.__iter__`](02_sampling.py#L500) | 66163 |
| [`_CompositeCurriculumBatchSampler.__len__`](02_sampling.py#L534) | 66197 |
| [`_loader_worker_init`](02_sampling.py#L552) | 66215 |
| [`_collate_training_payload`](02_sampling.py#L557) | 66220 |
| [`_consume_training_payload`](02_sampling.py#L567) | 66230 |
| [`_training_loaders`](02_sampling.py#L576) | 66239 |

</details>

## Training epochs, loss assembly, gradients and validation

<details>
<summary>Definitions in 03_training_loop.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_train_dual_layer_impl`](03_training_loop.py#L3) | 66276 |

</details>

## Configuration parsing and inference models

<details>
<summary>Definitions in 04_loading.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_coerce_config_bool`](04_loading.py#L3) | 70055 |
| [`_coerce_like_default`](04_loading.py#L15) | 70067 |
| [`_deep_merge_config`](04_loading.py#L29) | 70081 |
| [`_coerce_train_field`](04_loading.py#L84) | 70136 |
| [`_gui_quantum_train_options`](04_loading.py#L99) | 70151 |
| [`_gui_control_text`](04_loading.py#L118) | 70170 |
| [`_legacy_vars_to_gui_values`](04_loading.py#L131) | 70183 |
| [`_train_payload_from_gui_values`](04_loading.py#L143) | 70195 |
| [`_quantum_auto_flags`](04_loading.py#L203) | 70255 |
| [`_extract_train_config_payload`](04_loading.py#L215) | 70267 |
| [`_extract_gui_values_from_config`](04_loading.py#L274) | 70326 |
| [`_migrate_gap_weights`](04_loading.py#L326) | 70378 |
| [`train_config_from_dict`](04_loading.py#L341) | 70393 |
| [`_checkpoint_device`](04_loading.py#L383) | 70435 |
| [`_inference_model`](04_loading.py#L398) | 70450 |
| [`_add_inference_arguments`](04_loading.py#L426) | 70478 |

</details>

## Checkpoint evaluation and error aggregation

<details>
<summary>Definitions in 05_evaluation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`evaluate_checkpoint`](05_evaluation.py#L3) | 70486 |
| [`_label_driven_sockets`](05_evaluation.py#L65) | 70548 |
| [`_with_evaluation_dtype`](05_evaluation.py#L112) | 70595 |
| [`_evaluate_loaded_checkpoint`](05_evaluation.py#L123) | 70606 |

</details>

## Symmetry checks, derivatives and the regression entry point

<details>
<summary>Definitions in 06_self_tests.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_load_regression_suite`](06_self_tests.py#L3) | 71110 |
| [`run_physics_self_tests`](06_self_tests.py#L16) | 71123 |
| [`_fmt_p`](06_self_tests.py#L247) | 71354 |
| [`GuiLogger`](06_self_tests.py#L254) | 71361 |
| [`GuiLogger.__init__`](06_self_tests.py#L256) | 71363 |
| [`GuiLogger.log`](06_self_tests.py#L257) | 71364 |
| [`GuiLogger.pump`](06_self_tests.py#L258) | 71365 |

</details>
