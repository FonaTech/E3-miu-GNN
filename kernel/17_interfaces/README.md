# Two-dimensional materials and public entry points

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_sheet_options.py`](01_sheet_options.py) | 83718–84070 | Sheet observables, training stages and symmetry presets |
| [`02_sheet_data.py`](02_sheet_data.py) | 84071–84739 | Two-dimensional reference archives and graph construction |
| [`03_sheet_training.py`](03_sheet_training.py) | 84740–85044 | Training and evaluation on mixed sheet data |
| [`04_prediction.py`](04_prediction.py) | 85045–85532 | Structure inputs and prediction output |
| [`05_arguments.py`](05_arguments.py) | 85533–85875 | Command-line options for optical and mechanical response |
| [`06_manifest.py`](06_manifest.py) | 85876–86305 | Dataset metadata and record selection |
| [`07_adapters.py`](07_adapters.py) | 86306–86564 | Structure readers and dataset conversion |
| [`08_routing.py`](08_routing.py) | 86565–87050 | Target selection, dependencies and compatibility checks |
| [`09_sessions.py`](09_sessions.py) | 87051–87649 | Shared controls and interface state |
| [`10_cli.py`](10_cli.py) | 87650–87940 | Command parser and program entry point |

## Sheet observables, training stages and symmetry presets

<details>
<summary>Definitions in 01_sheet_options.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_Mixed2DTarget`](01_sheet_options.py#L12) | 83729 |
| [`_Mixed2DMode`](01_sheet_options.py#L73) | 83790 |
| [`_NativeTrainingStage`](01_sheet_options.py#L86) | 83803 |
| [`_legacy_joint_cascade`](01_sheet_options.py#L109) | 83826 |
| [`_Mixed2DSource`](01_sheet_options.py#L213) | 83930 |
| [`_m2d_file_kind`](01_sheet_options.py#L222) | 83939 |
| [`_m2d_source`](01_sheet_options.py#L238) | 83955 |
| [`_m2d_mask_rows`](01_sheet_options.py#L274) | 83991 |
| [`_m2d_electronic_axes`](01_sheet_options.py#L296) | 84013 |
| [`_m2d_support`](01_sheet_options.py#L316) | 84033 |
| [`_m2d_require_units`](01_sheet_options.py#L346) | 84063 |

</details>

## Two-dimensional reference archives and graph construction

<details>
<summary>Definitions in 02_sheet_data.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`Mixed2DArchive`](02_sheet_data.py#L3) | 84073 |
| [`Mixed2DArchive.__init__`](02_sheet_data.py#L6) | 84076 |
| [`Mixed2DArchive._index_responses`](02_sheet_data.py#L127) | 84197 |
| [`Mixed2DArchive.indices_for`](02_sheet_data.py#L222) | 84292 |
| [`Mixed2DGraphDataset`](02_sheet_data.py#L281) | 84351 |
| [`Mixed2DGraphDataset.__init__`](02_sheet_data.py#L284) | 84354 |
| [`Mixed2DGraphDataset.close`](02_sheet_data.py#L292) | 84362 |
| [`Mixed2DGraphDataset.__getstate__`](02_sheet_data.py#L301) | 84371 |
| [`Mixed2DGraphDataset._attach`](02_sheet_data.py#L308) | 84378 |
| [`Mixed2DGraphDataset._attach_unified`](02_sheet_data.py#L314) | 84384 |
| [`Mixed2DGraphDataset._diagonal_full`](02_sheet_data.py#L326) | 84396 |
| [`Mixed2DGraphDataset.__getitems__`](02_sheet_data.py#L336) | 84406 |
| [`Mixed2DGraphDataset._attach_sheet_stress`](02_sheet_data.py#L375) | 84445 |
| [`Mixed2DGraphDataset._attach_responses`](02_sheet_data.py#L398) | 84468 |
| [`Mixed2DGraphDataset._attach_stage_b`](02_sheet_data.py#L439) | 84509 |
| [`Mixed2DGraphDataset._dielectric_targets`](02_sheet_data.py#L486) | 84556 |
| [`Mixed2DGraphDataset._bse_spectrum`](02_sheet_data.py#L509) | 84579 |
| [`_mixed2d_archive_for_config`](02_sheet_data.py#L533) | 84603 |
| [`_mixed2d_dataset_indices`](02_sheet_data.py#L561) | 84631 |

</details>

## Training and evaluation on mixed sheet data

<details>
<summary>Definitions in 03_sheet_training.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_dtype`](03_sheet_training.py#L4) | 84743 |
| [`_m2d_sheet_force_profile`](03_sheet_training.py#L23) | 84762 |
| [`_m2d_default_weights`](03_sheet_training.py#L49) | 84788 |
| [`_joint_label_balanced_epoch_order`](03_sheet_training.py#L56) | 84795 |
| [`_label_balanced_epoch_order`](03_sheet_training.py#L80) | 84819 |
| [`_unified_model_settings`](03_sheet_training.py#L118) | 84857 |
| [`_legacy_namespace_to_train_config`](03_sheet_training.py#L140) | 84879 |
| [`train_mixed_2d`](03_sheet_training.py#L248) | 84987 |
| [`_kai2_training_scheduler`](03_sheet_training.py#L274) | 85013 |
| [`evaluate_mixed_2d`](03_sheet_training.py#L290) | 85029 |

</details>

## Structure inputs and prediction output

<details>
<summary>Definitions in 04_prediction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_input_structure`](04_prediction.py#L3) | 85047 |
| [`_prediction_json_value`](04_prediction.py#L91) | 85135 |
| [`_m2d_export`](04_prediction.py#L103) | 85147 |
| [`_prediction_quantum_inputs`](04_prediction.py#L132) | 85176 |
| [`_prediction_quantum_export`](04_prediction.py#L209) | 85253 |
| [`_predict_optical_grids`](04_prediction.py#L239) | 85283 |
| [`_predict_optical_export`](04_prediction.py#L274) | 85318 |
| [`predict_structures`](04_prediction.py#L338) | 85382 |
| [`predict_mixed_2d`](04_prediction.py#L393) | 85437 |
| [`_add_quantum_arguments`](04_prediction.py#L399) | 85443 |
| [`_add_elastic_train_arguments`](04_prediction.py#L438) | 85482 |
| [`_add_desktop_options`](04_prediction.py#L467) | 85511 |

</details>

## Command-line options for optical and mechanical response

<details>
<summary>Definitions in 05_arguments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_add_optical_train_arguments`](05_arguments.py#L3) | 85535 |
| [`_add_gap_threshold_arguments`](05_arguments.py#L20) | 85552 |
| [`_m2d_add_cli`](05_arguments.py#L25) | 85557 |
| [`_m2d_archive_report`](05_arguments.py#L147) | 85679 |
| [`LabelSupport`](05_arguments.py#L321) | 85853 |
| [`LabelSupport.merge`](05_arguments.py#L331) | 85863 |
| [`LabelSupport.supervised`](05_arguments.py#L335) | 85867 |
| [`LabelSupport.to_dict`](05_arguments.py#L338) | 85870 |
| [`_empty_label_table`](05_arguments.py#L342) | 85874 |

</details>

## Dataset metadata and record selection

<details>
<summary>Definitions in 06_manifest.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetManifest`](06_manifest.py#L4) | 85879 |
| [`DatasetManifest.label_count`](06_manifest.py#L28) | 85903 |
| [`DatasetManifest.has_label`](06_manifest.py#L32) | 85907 |
| [`DatasetManifest.supervised_labels`](06_manifest.py#L36) | 85911 |
| [`DatasetManifest.ready`](06_manifest.py#L40) | 85915 |
| [`DatasetManifest.to_dict`](06_manifest.py#L43) | 85918 |
| [`DatasetManifest.capability`](06_manifest.py#L62) | 85937 |
| [`DatasetManifest.summary_lines`](06_manifest.py#L82) | 85957 |
| [`DatasetManifest.inspect`](06_manifest.py#L105) | 85980 |
| [`DatasetManifest._inspect_single`](06_manifest.py#L131) | 86006 |
| [`DatasetManifest._split_name`](06_manifest.py#L139) | 86014 |
| [`DatasetManifest._finish`](06_manifest.py#L152) | 86027 |
| [`DatasetManifest._inspect_unified_hdf5`](06_manifest.py#L169) | 86044 |
| [`DatasetManifest._structure_mask`](06_manifest.py#L226) | 86101 |
| [`DatasetManifest._inspect_composite`](06_manifest.py#L247) | 86122 |
| [`DatasetManifest._inspect_extxyz`](06_manifest.py#L266) | 86141 |
| [`DatasetManifest._inspect_archive`](06_manifest.py#L288) | 86163 |
| [`DatasetManifest._merge`](06_manifest.py#L383) | 86258 |
| [`_composite_selection`](06_manifest.py#L415) | 86290 |

</details>

## Structure readers and dataset conversion

<details>
<summary>Definitions in 07_adapters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetAdapter`](07_adapters.py#L4) | 86309 |
| [`DatasetAdapter.can_handle`](07_adapters.py#L17) | 86322 |
| [`DatasetAdapter.archive`](07_adapters.py#L20) | 86325 |
| [`DatasetAdapter.target_manifest`](07_adapters.py#L23) | 86328 |
| [`DatasetAdapter.recommended_sockets`](07_adapters.py#L50) | 86355 |
| [`DatasetAdapter.iter_records`](07_adapters.py#L54) | 86359 |
| [`_iter_reference_trajectory`](07_adapters.py#L96) | 86401 |
| [`_iter_reference_parquet`](07_adapters.py#L128) | 86433 |
| [`register_dataset_adapter`](07_adapters.py#L164) | 86469 |
| [`dataset_adapter`](07_adapters.py#L173) | 86478 |
| [`inspect_dataset_manifest`](07_adapters.py#L194) | 86499 |
| [`build_socket_ui_registry`](07_adapters.py#L243) | 86548 |

</details>

## Target selection, dependencies and compatibility checks

<details>
<summary>Definitions in 08_routing.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketRouter`](08_routing.py#L3) | 86567 |
| [`SocketRouter.__init__`](08_routing.py#L22) | 86586 |
| [`SocketRouter.specs`](08_routing.py#L25) | 86589 |
| [`SocketRouter.spec`](08_routing.py#L28) | 86592 |
| [`SocketRouter.is_reserved`](08_routing.py#L31) | 86595 |
| [`SocketRouter._backend_ok`](08_routing.py#L35) | 86599 |
| [`SocketRouter.supervising_labels`](08_routing.py#L39) | 86603 |
| [`SocketRouter.resolve`](08_routing.py#L45) | 86609 |
| [`SocketRouter.enabled_ids`](08_routing.py#L123) | 86687 |
| [`SocketRouter.owner_of`](08_routing.py#L127) | 86691 |
| [`SocketRouter.loss_field_labels`](08_routing.py#L133) | 86697 |
| [`SocketRouter._loss_owner`](08_routing.py#L141) | 86705 |
| [`SocketRouter.loss_field_status`](08_routing.py#L157) | 86721 |
| [`SocketRouter.loss_weights`](08_routing.py#L174) | 86738 |
| [`SocketRouter.pme_notice`](08_routing.py#L196) | 86760 |
| [`SocketRouter.preflight`](08_routing.py#L203) | 86767 |
| [`_socket_architecture_mirror_specs`](08_routing.py#L241) | 86805 |
| [`_socket_control_keys`](08_routing.py#L269) | 86833 |
| [`_v6_weight_for_native`](08_routing.py#L301) | 86865 |
| [`migrate_legacy_gui_config`](08_routing.py#L307) | 86871 |

</details>

## Shared controls and interface state

<details>
<summary>Definitions in 09_sessions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketFieldSpec`](09_sessions.py#L8) | 87058 |
| [`_socket_field_default`](09_sessions.py#L21) | 87071 |
| [`GuiFieldRegistry`](09_sessions.py#L46) | 87096 |
| [`GuiFieldRegistry.__init__`](09_sessions.py#L69) | 87119 |
| [`GuiFieldRegistry._build_registry`](09_sessions.py#L75) | 87125 |
| [`GuiFieldRegistry.socket_ids`](09_sessions.py#L141) | 87191 |
| [`GuiFieldRegistry.fields_for`](09_sessions.py#L145) | 87195 |
| [`GuiFieldRegistry.tiers`](09_sessions.py#L149) | 87199 |
| [`GuiFieldRegistry.field_keys`](09_sessions.py#L157) | 87207 |
| [`GuiFieldRegistry.validate`](09_sessions.py#L161) | 87211 |
| [`GuiFieldRegistry.defaults`](09_sessions.py#L174) | 87224 |
| [`GuiSessionController`](09_sessions.py#L179) | 87229 |
| [`GuiSessionController.__init__`](09_sessions.py#L182) | 87232 |
| [`GuiSessionController.set_dataset_manifest`](09_sessions.py#L192) | 87242 |
| [`GuiSessionController.recompute`](09_sessions.py#L201) | 87251 |
| [`GuiSessionController.resolve`](09_sessions.py#L206) | 87256 |
| [`GuiSessionController.set_socket_enabled`](09_sessions.py#L212) | 87262 |
| [`GuiSessionController.apply_panel_state`](09_sessions.py#L247) | 87297 |
| [`GuiSessionController.socket_enabled`](09_sessions.py#L289) | 87339 |
| [`GuiSessionController.socket_weight`](09_sessions.py#L296) | 87346 |
| [`GuiSessionController.set_socket_weight`](09_sessions.py#L303) | 87353 |
| [`GuiSessionController.active_socket_ids`](09_sessions.py#L315) | 87365 |
| [`GuiSessionController.set_value`](09_sessions.py#L319) | 87369 |
| [`GuiSessionController.notices`](09_sessions.py#L344) | 87394 |
| [`GuiSessionController.page_loss_weights`](09_sessions.py#L357) | 87407 |
| [`GuiSessionController.effective_loss_weights`](09_sessions.py#L383) | 87433 |
| [`GuiSessionController.gate_train_kwargs`](09_sessions.py#L393) | 87443 |
| [`GuiSessionController.export_v6`](09_sessions.py#L409) | 87459 |
| [`GuiSessionController.import_payload`](09_sessions.py#L447) | 87497 |
| [`GuiSessionController.reset_factory`](09_sessions.py#L503) | 87553 |
| [`GuiSessionController.build_train_config`](09_sessions.py#L513) | 87563 |
| [`_NativeSearchParameter`](09_sessions.py#L545) | 87595 |
| [`_NativeSearchParameter.matches`](09_sessions.py#L555) | 87605 |
| [`_NativeSearchParameter.current`](09_sessions.py#L564) | 87614 |

</details>

## Command parser and program entry point

<details>
<summary>Definitions in 10_cli.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_cli_parser`](10_cli.py#L3) | 87652 |
| [`_cli_train`](10_cli.py#L147) | 87796 |
| [`main`](10_cli.py#L193) | 87842 |

</details>
