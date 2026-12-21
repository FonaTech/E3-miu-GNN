# Two-dimensional materials and public entry points

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_sheet_options.py`](01_sheet_options.py) | 83629–83981 | Sheet observables, training stages and symmetry presets |
| [`02_sheet_data.py`](02_sheet_data.py) | 83982–84650 | Two-dimensional reference archives and graph construction |
| [`03_sheet_training.py`](03_sheet_training.py) | 84651–84955 | Training and evaluation on mixed sheet data |
| [`04_prediction.py`](04_prediction.py) | 84956–85443 | Structure inputs and prediction output |
| [`05_arguments.py`](05_arguments.py) | 85444–85786 | Command-line options for optical and mechanical response |
| [`06_manifest.py`](06_manifest.py) | 85787–86221 | Dataset metadata and record selection |
| [`07_adapters.py`](07_adapters.py) | 86222–86480 | Structure readers and dataset conversion |
| [`08_routing.py`](08_routing.py) | 86481–86966 | Target selection, dependencies and compatibility checks |
| [`09_sessions.py`](09_sessions.py) | 86967–87565 | Shared controls and interface state |
| [`10_cli.py`](10_cli.py) | 87566–87856 | Command parser and program entry point |

## Sheet observables, training stages and symmetry presets

<details>
<summary>Definitions in 01_sheet_options.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_Mixed2DTarget`](01_sheet_options.py#L12) | 83640 |
| [`_Mixed2DMode`](01_sheet_options.py#L73) | 83701 |
| [`_NativeTrainingStage`](01_sheet_options.py#L86) | 83714 |
| [`_legacy_joint_cascade`](01_sheet_options.py#L109) | 83737 |
| [`_Mixed2DSource`](01_sheet_options.py#L213) | 83841 |
| [`_m2d_file_kind`](01_sheet_options.py#L222) | 83850 |
| [`_m2d_source`](01_sheet_options.py#L238) | 83866 |
| [`_m2d_mask_rows`](01_sheet_options.py#L274) | 83902 |
| [`_m2d_electronic_axes`](01_sheet_options.py#L296) | 83924 |
| [`_m2d_support`](01_sheet_options.py#L316) | 83944 |
| [`_m2d_require_units`](01_sheet_options.py#L346) | 83974 |

</details>

## Two-dimensional reference archives and graph construction

<details>
<summary>Definitions in 02_sheet_data.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`Mixed2DArchive`](02_sheet_data.py#L3) | 83984 |
| [`Mixed2DArchive.__init__`](02_sheet_data.py#L6) | 83987 |
| [`Mixed2DArchive._index_responses`](02_sheet_data.py#L127) | 84108 |
| [`Mixed2DArchive.indices_for`](02_sheet_data.py#L222) | 84203 |
| [`Mixed2DGraphDataset`](02_sheet_data.py#L281) | 84262 |
| [`Mixed2DGraphDataset.__init__`](02_sheet_data.py#L284) | 84265 |
| [`Mixed2DGraphDataset.close`](02_sheet_data.py#L292) | 84273 |
| [`Mixed2DGraphDataset.__getstate__`](02_sheet_data.py#L301) | 84282 |
| [`Mixed2DGraphDataset._attach`](02_sheet_data.py#L308) | 84289 |
| [`Mixed2DGraphDataset._attach_unified`](02_sheet_data.py#L314) | 84295 |
| [`Mixed2DGraphDataset._diagonal_full`](02_sheet_data.py#L326) | 84307 |
| [`Mixed2DGraphDataset.__getitems__`](02_sheet_data.py#L336) | 84317 |
| [`Mixed2DGraphDataset._attach_sheet_stress`](02_sheet_data.py#L375) | 84356 |
| [`Mixed2DGraphDataset._attach_responses`](02_sheet_data.py#L398) | 84379 |
| [`Mixed2DGraphDataset._attach_stage_b`](02_sheet_data.py#L439) | 84420 |
| [`Mixed2DGraphDataset._dielectric_targets`](02_sheet_data.py#L486) | 84467 |
| [`Mixed2DGraphDataset._bse_spectrum`](02_sheet_data.py#L509) | 84490 |
| [`_mixed2d_archive_for_config`](02_sheet_data.py#L533) | 84514 |
| [`_mixed2d_dataset_indices`](02_sheet_data.py#L561) | 84542 |

</details>

## Training and evaluation on mixed sheet data

<details>
<summary>Definitions in 03_sheet_training.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_dtype`](03_sheet_training.py#L4) | 84654 |
| [`_m2d_sheet_force_profile`](03_sheet_training.py#L23) | 84673 |
| [`_m2d_default_weights`](03_sheet_training.py#L49) | 84699 |
| [`_joint_label_balanced_epoch_order`](03_sheet_training.py#L56) | 84706 |
| [`_label_balanced_epoch_order`](03_sheet_training.py#L80) | 84730 |
| [`_unified_model_settings`](03_sheet_training.py#L118) | 84768 |
| [`_legacy_namespace_to_train_config`](03_sheet_training.py#L140) | 84790 |
| [`train_mixed_2d`](03_sheet_training.py#L248) | 84898 |
| [`_kai2_training_scheduler`](03_sheet_training.py#L274) | 84924 |
| [`evaluate_mixed_2d`](03_sheet_training.py#L290) | 84940 |

</details>

## Structure inputs and prediction output

<details>
<summary>Definitions in 04_prediction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_input_structure`](04_prediction.py#L3) | 84958 |
| [`_prediction_json_value`](04_prediction.py#L91) | 85046 |
| [`_m2d_export`](04_prediction.py#L103) | 85058 |
| [`_prediction_quantum_inputs`](04_prediction.py#L132) | 85087 |
| [`_prediction_quantum_export`](04_prediction.py#L209) | 85164 |
| [`_predict_optical_grids`](04_prediction.py#L239) | 85194 |
| [`_predict_optical_export`](04_prediction.py#L274) | 85229 |
| [`predict_structures`](04_prediction.py#L338) | 85293 |
| [`predict_mixed_2d`](04_prediction.py#L393) | 85348 |
| [`_add_quantum_arguments`](04_prediction.py#L399) | 85354 |
| [`_add_elastic_train_arguments`](04_prediction.py#L438) | 85393 |
| [`_add_desktop_options`](04_prediction.py#L467) | 85422 |

</details>

## Command-line options for optical and mechanical response

<details>
<summary>Definitions in 05_arguments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_add_optical_train_arguments`](05_arguments.py#L3) | 85446 |
| [`_add_gap_threshold_arguments`](05_arguments.py#L20) | 85463 |
| [`_m2d_add_cli`](05_arguments.py#L25) | 85468 |
| [`_m2d_archive_report`](05_arguments.py#L147) | 85590 |
| [`LabelSupport`](05_arguments.py#L321) | 85764 |
| [`LabelSupport.merge`](05_arguments.py#L331) | 85774 |
| [`LabelSupport.supervised`](05_arguments.py#L335) | 85778 |
| [`LabelSupport.to_dict`](05_arguments.py#L338) | 85781 |
| [`_empty_label_table`](05_arguments.py#L342) | 85785 |

</details>

## Dataset metadata and record selection

<details>
<summary>Definitions in 06_manifest.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetManifest`](06_manifest.py#L4) | 85790 |
| [`DatasetManifest.label_count`](06_manifest.py#L28) | 85814 |
| [`DatasetManifest.has_label`](06_manifest.py#L32) | 85818 |
| [`DatasetManifest.supervised_labels`](06_manifest.py#L36) | 85822 |
| [`DatasetManifest.ready`](06_manifest.py#L40) | 85826 |
| [`DatasetManifest.to_dict`](06_manifest.py#L43) | 85829 |
| [`DatasetManifest.capability`](06_manifest.py#L62) | 85848 |
| [`DatasetManifest.summary_lines`](06_manifest.py#L82) | 85868 |
| [`DatasetManifest.inspect`](06_manifest.py#L105) | 85891 |
| [`DatasetManifest._inspect_single`](06_manifest.py#L131) | 85917 |
| [`DatasetManifest._split_name`](06_manifest.py#L139) | 85925 |
| [`DatasetManifest._finish`](06_manifest.py#L152) | 85938 |
| [`DatasetManifest._inspect_unified_hdf5`](06_manifest.py#L169) | 85955 |
| [`DatasetManifest._structure_mask`](06_manifest.py#L231) | 86017 |
| [`DatasetManifest._inspect_composite`](06_manifest.py#L252) | 86038 |
| [`DatasetManifest._inspect_extxyz`](06_manifest.py#L271) | 86057 |
| [`DatasetManifest._inspect_archive`](06_manifest.py#L293) | 86079 |
| [`DatasetManifest._merge`](06_manifest.py#L388) | 86174 |
| [`_composite_selection`](06_manifest.py#L420) | 86206 |

</details>

## Structure readers and dataset conversion

<details>
<summary>Definitions in 07_adapters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetAdapter`](07_adapters.py#L4) | 86225 |
| [`DatasetAdapter.can_handle`](07_adapters.py#L17) | 86238 |
| [`DatasetAdapter.archive`](07_adapters.py#L20) | 86241 |
| [`DatasetAdapter.target_manifest`](07_adapters.py#L23) | 86244 |
| [`DatasetAdapter.recommended_sockets`](07_adapters.py#L50) | 86271 |
| [`DatasetAdapter.iter_records`](07_adapters.py#L54) | 86275 |
| [`_iter_reference_trajectory`](07_adapters.py#L96) | 86317 |
| [`_iter_reference_parquet`](07_adapters.py#L128) | 86349 |
| [`register_dataset_adapter`](07_adapters.py#L164) | 86385 |
| [`dataset_adapter`](07_adapters.py#L173) | 86394 |
| [`inspect_dataset_manifest`](07_adapters.py#L194) | 86415 |
| [`build_socket_ui_registry`](07_adapters.py#L243) | 86464 |

</details>

## Target selection, dependencies and compatibility checks

<details>
<summary>Definitions in 08_routing.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketRouter`](08_routing.py#L3) | 86483 |
| [`SocketRouter.__init__`](08_routing.py#L22) | 86502 |
| [`SocketRouter.specs`](08_routing.py#L25) | 86505 |
| [`SocketRouter.spec`](08_routing.py#L28) | 86508 |
| [`SocketRouter.is_reserved`](08_routing.py#L31) | 86511 |
| [`SocketRouter._backend_ok`](08_routing.py#L35) | 86515 |
| [`SocketRouter.supervising_labels`](08_routing.py#L39) | 86519 |
| [`SocketRouter.resolve`](08_routing.py#L45) | 86525 |
| [`SocketRouter.enabled_ids`](08_routing.py#L123) | 86603 |
| [`SocketRouter.owner_of`](08_routing.py#L127) | 86607 |
| [`SocketRouter.loss_field_labels`](08_routing.py#L133) | 86613 |
| [`SocketRouter._loss_owner`](08_routing.py#L141) | 86621 |
| [`SocketRouter.loss_field_status`](08_routing.py#L157) | 86637 |
| [`SocketRouter.loss_weights`](08_routing.py#L174) | 86654 |
| [`SocketRouter.pme_notice`](08_routing.py#L196) | 86676 |
| [`SocketRouter.preflight`](08_routing.py#L203) | 86683 |
| [`_socket_architecture_mirror_specs`](08_routing.py#L241) | 86721 |
| [`_socket_control_keys`](08_routing.py#L269) | 86749 |
| [`_v6_weight_for_native`](08_routing.py#L301) | 86781 |
| [`migrate_legacy_gui_config`](08_routing.py#L307) | 86787 |

</details>

## Shared controls and interface state

<details>
<summary>Definitions in 09_sessions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketFieldSpec`](09_sessions.py#L8) | 86974 |
| [`_socket_field_default`](09_sessions.py#L21) | 86987 |
| [`GuiFieldRegistry`](09_sessions.py#L46) | 87012 |
| [`GuiFieldRegistry.__init__`](09_sessions.py#L69) | 87035 |
| [`GuiFieldRegistry._build_registry`](09_sessions.py#L75) | 87041 |
| [`GuiFieldRegistry.socket_ids`](09_sessions.py#L141) | 87107 |
| [`GuiFieldRegistry.fields_for`](09_sessions.py#L145) | 87111 |
| [`GuiFieldRegistry.tiers`](09_sessions.py#L149) | 87115 |
| [`GuiFieldRegistry.field_keys`](09_sessions.py#L157) | 87123 |
| [`GuiFieldRegistry.validate`](09_sessions.py#L161) | 87127 |
| [`GuiFieldRegistry.defaults`](09_sessions.py#L174) | 87140 |
| [`GuiSessionController`](09_sessions.py#L179) | 87145 |
| [`GuiSessionController.__init__`](09_sessions.py#L182) | 87148 |
| [`GuiSessionController.set_dataset_manifest`](09_sessions.py#L192) | 87158 |
| [`GuiSessionController.recompute`](09_sessions.py#L201) | 87167 |
| [`GuiSessionController.resolve`](09_sessions.py#L206) | 87172 |
| [`GuiSessionController.set_socket_enabled`](09_sessions.py#L212) | 87178 |
| [`GuiSessionController.apply_panel_state`](09_sessions.py#L247) | 87213 |
| [`GuiSessionController.socket_enabled`](09_sessions.py#L289) | 87255 |
| [`GuiSessionController.socket_weight`](09_sessions.py#L296) | 87262 |
| [`GuiSessionController.set_socket_weight`](09_sessions.py#L303) | 87269 |
| [`GuiSessionController.active_socket_ids`](09_sessions.py#L315) | 87281 |
| [`GuiSessionController.set_value`](09_sessions.py#L319) | 87285 |
| [`GuiSessionController.notices`](09_sessions.py#L344) | 87310 |
| [`GuiSessionController.page_loss_weights`](09_sessions.py#L357) | 87323 |
| [`GuiSessionController.effective_loss_weights`](09_sessions.py#L383) | 87349 |
| [`GuiSessionController.gate_train_kwargs`](09_sessions.py#L393) | 87359 |
| [`GuiSessionController.export_v6`](09_sessions.py#L409) | 87375 |
| [`GuiSessionController.import_payload`](09_sessions.py#L447) | 87413 |
| [`GuiSessionController.reset_factory`](09_sessions.py#L503) | 87469 |
| [`GuiSessionController.build_train_config`](09_sessions.py#L513) | 87479 |
| [`_NativeSearchParameter`](09_sessions.py#L545) | 87511 |
| [`_NativeSearchParameter.matches`](09_sessions.py#L555) | 87521 |
| [`_NativeSearchParameter.current`](09_sessions.py#L564) | 87530 |

</details>

## Command parser and program entry point

<details>
<summary>Definitions in 10_cli.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_cli_parser`](10_cli.py#L3) | 87568 |
| [`_cli_train`](10_cli.py#L147) | 87712 |
| [`main`](10_cli.py#L193) | 87758 |

</details>
