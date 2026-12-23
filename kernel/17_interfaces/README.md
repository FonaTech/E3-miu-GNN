# Two-dimensional materials and public entry points

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_sheet_options.py`](01_sheet_options.py) | 84315–84667 | Sheet observables, training stages and symmetry presets |
| [`02_sheet_data.py`](02_sheet_data.py) | 84668–85336 | Two-dimensional reference archives and graph construction |
| [`03_sheet_training.py`](03_sheet_training.py) | 85337–85641 | Training and evaluation on mixed sheet data |
| [`04_prediction.py`](04_prediction.py) | 85642–86207 | Structure inputs and prediction output |
| [`05_arguments.py`](05_arguments.py) | 86208–86554 | Command-line options for optical and mechanical response |
| [`06_manifest.py`](06_manifest.py) | 86555–86984 | Dataset metadata and record selection |
| [`07_adapters.py`](07_adapters.py) | 86985–87243 | Structure readers and dataset conversion |
| [`08_routing.py`](08_routing.py) | 87244–87727 | Target selection, dependencies and compatibility checks |
| [`09_sessions.py`](09_sessions.py) | 87728–88326 | Shared controls and interface state |
| [`10_cli.py`](10_cli.py) | 88327–88617 | Command parser and program entry point |

## Sheet observables, training stages and symmetry presets

<details>
<summary>Definitions in 01_sheet_options.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_Mixed2DTarget`](01_sheet_options.py#L12) | 84326 |
| [`_Mixed2DMode`](01_sheet_options.py#L73) | 84387 |
| [`_NativeTrainingStage`](01_sheet_options.py#L86) | 84400 |
| [`_legacy_joint_cascade`](01_sheet_options.py#L109) | 84423 |
| [`_Mixed2DSource`](01_sheet_options.py#L213) | 84527 |
| [`_m2d_file_kind`](01_sheet_options.py#L222) | 84536 |
| [`_m2d_source`](01_sheet_options.py#L238) | 84552 |
| [`_m2d_mask_rows`](01_sheet_options.py#L274) | 84588 |
| [`_m2d_electronic_axes`](01_sheet_options.py#L296) | 84610 |
| [`_m2d_support`](01_sheet_options.py#L316) | 84630 |
| [`_m2d_require_units`](01_sheet_options.py#L346) | 84660 |

</details>

## Two-dimensional reference archives and graph construction

<details>
<summary>Definitions in 02_sheet_data.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`Mixed2DArchive`](02_sheet_data.py#L3) | 84670 |
| [`Mixed2DArchive.__init__`](02_sheet_data.py#L6) | 84673 |
| [`Mixed2DArchive._index_responses`](02_sheet_data.py#L127) | 84794 |
| [`Mixed2DArchive.indices_for`](02_sheet_data.py#L222) | 84889 |
| [`Mixed2DGraphDataset`](02_sheet_data.py#L281) | 84948 |
| [`Mixed2DGraphDataset.__init__`](02_sheet_data.py#L284) | 84951 |
| [`Mixed2DGraphDataset.close`](02_sheet_data.py#L292) | 84959 |
| [`Mixed2DGraphDataset.__getstate__`](02_sheet_data.py#L301) | 84968 |
| [`Mixed2DGraphDataset._attach`](02_sheet_data.py#L308) | 84975 |
| [`Mixed2DGraphDataset._attach_unified`](02_sheet_data.py#L314) | 84981 |
| [`Mixed2DGraphDataset._diagonal_full`](02_sheet_data.py#L326) | 84993 |
| [`Mixed2DGraphDataset.__getitems__`](02_sheet_data.py#L336) | 85003 |
| [`Mixed2DGraphDataset._attach_sheet_stress`](02_sheet_data.py#L375) | 85042 |
| [`Mixed2DGraphDataset._attach_responses`](02_sheet_data.py#L398) | 85065 |
| [`Mixed2DGraphDataset._attach_stage_b`](02_sheet_data.py#L439) | 85106 |
| [`Mixed2DGraphDataset._dielectric_targets`](02_sheet_data.py#L486) | 85153 |
| [`Mixed2DGraphDataset._bse_spectrum`](02_sheet_data.py#L509) | 85176 |
| [`_mixed2d_archive_for_config`](02_sheet_data.py#L533) | 85200 |
| [`_mixed2d_dataset_indices`](02_sheet_data.py#L561) | 85228 |

</details>

## Training and evaluation on mixed sheet data

<details>
<summary>Definitions in 03_sheet_training.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_dtype`](03_sheet_training.py#L4) | 85340 |
| [`_m2d_sheet_force_profile`](03_sheet_training.py#L23) | 85359 |
| [`_m2d_default_weights`](03_sheet_training.py#L49) | 85385 |
| [`_joint_label_balanced_epoch_order`](03_sheet_training.py#L56) | 85392 |
| [`_label_balanced_epoch_order`](03_sheet_training.py#L80) | 85416 |
| [`_unified_model_settings`](03_sheet_training.py#L118) | 85454 |
| [`_legacy_namespace_to_train_config`](03_sheet_training.py#L140) | 85476 |
| [`train_mixed_2d`](03_sheet_training.py#L248) | 85584 |
| [`_kai2_training_scheduler`](03_sheet_training.py#L274) | 85610 |
| [`evaluate_mixed_2d`](03_sheet_training.py#L290) | 85626 |

</details>

## Structure inputs and prediction output

<details>
<summary>Definitions in 04_prediction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_m2d_input_structure`](04_prediction.py#L3) | 85644 |
| [`_prediction_json_value`](04_prediction.py#L93) | 85734 |
| [`_m2d_export`](04_prediction.py#L105) | 85746 |
| [`_prediction_quantum_inputs`](04_prediction.py#L134) | 85775 |
| [`_prediction_quantum_export`](04_prediction.py#L211) | 85852 |
| [`_predict_optical_grids`](04_prediction.py#L241) | 85882 |
| [`_predict_optical_export`](04_prediction.py#L280) | 85921 |
| [`_prediction_sheet_targets`](04_prediction.py#L352) | 85993 |
| [`_prediction_export_names`](04_prediction.py#L365) | 86006 |
| [`predict_structures`](04_prediction.py#L387) | 86028 |
| [`predict_mixed_2d`](04_prediction.py#L467) | 86108 |
| [`_add_quantum_arguments`](04_prediction.py#L473) | 86114 |
| [`_add_elastic_train_arguments`](04_prediction.py#L514) | 86155 |
| [`_add_desktop_options`](04_prediction.py#L543) | 86184 |

</details>

## Command-line options for optical and mechanical response

<details>
<summary>Definitions in 05_arguments.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_add_optical_train_arguments`](05_arguments.py#L3) | 86210 |
| [`_add_gap_threshold_arguments`](05_arguments.py#L20) | 86227 |
| [`_m2d_add_cli`](05_arguments.py#L25) | 86232 |
| [`_m2d_archive_report`](05_arguments.py#L151) | 86358 |
| [`LabelSupport`](05_arguments.py#L325) | 86532 |
| [`LabelSupport.merge`](05_arguments.py#L335) | 86542 |
| [`LabelSupport.supervised`](05_arguments.py#L339) | 86546 |
| [`LabelSupport.to_dict`](05_arguments.py#L342) | 86549 |
| [`_empty_label_table`](05_arguments.py#L346) | 86553 |

</details>

## Dataset metadata and record selection

<details>
<summary>Definitions in 06_manifest.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetManifest`](06_manifest.py#L4) | 86558 |
| [`DatasetManifest.label_count`](06_manifest.py#L28) | 86582 |
| [`DatasetManifest.has_label`](06_manifest.py#L32) | 86586 |
| [`DatasetManifest.supervised_labels`](06_manifest.py#L36) | 86590 |
| [`DatasetManifest.ready`](06_manifest.py#L40) | 86594 |
| [`DatasetManifest.to_dict`](06_manifest.py#L43) | 86597 |
| [`DatasetManifest.capability`](06_manifest.py#L62) | 86616 |
| [`DatasetManifest.summary_lines`](06_manifest.py#L82) | 86636 |
| [`DatasetManifest.inspect`](06_manifest.py#L105) | 86659 |
| [`DatasetManifest._inspect_single`](06_manifest.py#L131) | 86685 |
| [`DatasetManifest._split_name`](06_manifest.py#L139) | 86693 |
| [`DatasetManifest._finish`](06_manifest.py#L152) | 86706 |
| [`DatasetManifest._inspect_unified_hdf5`](06_manifest.py#L169) | 86723 |
| [`DatasetManifest._structure_mask`](06_manifest.py#L226) | 86780 |
| [`DatasetManifest._inspect_composite`](06_manifest.py#L247) | 86801 |
| [`DatasetManifest._inspect_extxyz`](06_manifest.py#L266) | 86820 |
| [`DatasetManifest._inspect_archive`](06_manifest.py#L288) | 86842 |
| [`DatasetManifest._merge`](06_manifest.py#L383) | 86937 |
| [`_composite_selection`](06_manifest.py#L415) | 86969 |

</details>

## Structure readers and dataset conversion

<details>
<summary>Definitions in 07_adapters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetAdapter`](07_adapters.py#L4) | 86988 |
| [`DatasetAdapter.can_handle`](07_adapters.py#L17) | 87001 |
| [`DatasetAdapter.archive`](07_adapters.py#L20) | 87004 |
| [`DatasetAdapter.target_manifest`](07_adapters.py#L23) | 87007 |
| [`DatasetAdapter.recommended_sockets`](07_adapters.py#L50) | 87034 |
| [`DatasetAdapter.iter_records`](07_adapters.py#L54) | 87038 |
| [`_iter_reference_trajectory`](07_adapters.py#L96) | 87080 |
| [`_iter_reference_parquet`](07_adapters.py#L128) | 87112 |
| [`register_dataset_adapter`](07_adapters.py#L164) | 87148 |
| [`dataset_adapter`](07_adapters.py#L173) | 87157 |
| [`inspect_dataset_manifest`](07_adapters.py#L194) | 87178 |
| [`build_socket_ui_registry`](07_adapters.py#L243) | 87227 |

</details>

## Target selection, dependencies and compatibility checks

<details>
<summary>Definitions in 08_routing.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketRouter`](08_routing.py#L3) | 87246 |
| [`SocketRouter.__init__`](08_routing.py#L22) | 87265 |
| [`SocketRouter.specs`](08_routing.py#L25) | 87268 |
| [`SocketRouter.spec`](08_routing.py#L28) | 87271 |
| [`SocketRouter.is_reserved`](08_routing.py#L31) | 87274 |
| [`SocketRouter._backend_ok`](08_routing.py#L35) | 87278 |
| [`SocketRouter.supervising_labels`](08_routing.py#L39) | 87282 |
| [`SocketRouter.resolve`](08_routing.py#L45) | 87288 |
| [`SocketRouter.enabled_ids`](08_routing.py#L123) | 87366 |
| [`SocketRouter.owner_of`](08_routing.py#L127) | 87370 |
| [`SocketRouter.loss_field_labels`](08_routing.py#L133) | 87376 |
| [`SocketRouter._loss_owner`](08_routing.py#L141) | 87384 |
| [`SocketRouter.loss_field_status`](08_routing.py#L157) | 87400 |
| [`SocketRouter.loss_weights`](08_routing.py#L174) | 87417 |
| [`SocketRouter.pme_notice`](08_routing.py#L196) | 87439 |
| [`SocketRouter.preflight`](08_routing.py#L203) | 87446 |
| [`_socket_architecture_mirror_specs`](08_routing.py#L239) | 87482 |
| [`_socket_control_keys`](08_routing.py#L267) | 87510 |
| [`_v6_weight_for_native`](08_routing.py#L299) | 87542 |
| [`migrate_legacy_gui_config`](08_routing.py#L305) | 87548 |

</details>

## Shared controls and interface state

<details>
<summary>Definitions in 09_sessions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SocketFieldSpec`](09_sessions.py#L8) | 87735 |
| [`_socket_field_default`](09_sessions.py#L21) | 87748 |
| [`GuiFieldRegistry`](09_sessions.py#L46) | 87773 |
| [`GuiFieldRegistry.__init__`](09_sessions.py#L69) | 87796 |
| [`GuiFieldRegistry._build_registry`](09_sessions.py#L75) | 87802 |
| [`GuiFieldRegistry.socket_ids`](09_sessions.py#L141) | 87868 |
| [`GuiFieldRegistry.fields_for`](09_sessions.py#L145) | 87872 |
| [`GuiFieldRegistry.tiers`](09_sessions.py#L149) | 87876 |
| [`GuiFieldRegistry.field_keys`](09_sessions.py#L157) | 87884 |
| [`GuiFieldRegistry.validate`](09_sessions.py#L161) | 87888 |
| [`GuiFieldRegistry.defaults`](09_sessions.py#L174) | 87901 |
| [`GuiSessionController`](09_sessions.py#L179) | 87906 |
| [`GuiSessionController.__init__`](09_sessions.py#L182) | 87909 |
| [`GuiSessionController.set_dataset_manifest`](09_sessions.py#L192) | 87919 |
| [`GuiSessionController.recompute`](09_sessions.py#L201) | 87928 |
| [`GuiSessionController.resolve`](09_sessions.py#L206) | 87933 |
| [`GuiSessionController.set_socket_enabled`](09_sessions.py#L212) | 87939 |
| [`GuiSessionController.apply_panel_state`](09_sessions.py#L247) | 87974 |
| [`GuiSessionController.socket_enabled`](09_sessions.py#L289) | 88016 |
| [`GuiSessionController.socket_weight`](09_sessions.py#L296) | 88023 |
| [`GuiSessionController.set_socket_weight`](09_sessions.py#L303) | 88030 |
| [`GuiSessionController.active_socket_ids`](09_sessions.py#L315) | 88042 |
| [`GuiSessionController.set_value`](09_sessions.py#L319) | 88046 |
| [`GuiSessionController.notices`](09_sessions.py#L344) | 88071 |
| [`GuiSessionController.page_loss_weights`](09_sessions.py#L357) | 88084 |
| [`GuiSessionController.effective_loss_weights`](09_sessions.py#L383) | 88110 |
| [`GuiSessionController.gate_train_kwargs`](09_sessions.py#L393) | 88120 |
| [`GuiSessionController.export_v6`](09_sessions.py#L409) | 88136 |
| [`GuiSessionController.import_payload`](09_sessions.py#L447) | 88174 |
| [`GuiSessionController.reset_factory`](09_sessions.py#L503) | 88230 |
| [`GuiSessionController.build_train_config`](09_sessions.py#L513) | 88240 |
| [`_NativeSearchParameter`](09_sessions.py#L545) | 88272 |
| [`_NativeSearchParameter.matches`](09_sessions.py#L555) | 88282 |
| [`_NativeSearchParameter.current`](09_sessions.py#L564) | 88291 |

</details>

## Command parser and program entry point

<details>
<summary>Definitions in 10_cli.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_cli_parser`](10_cli.py#L3) | 88329 |
| [`_cli_train`](10_cli.py#L147) | 88473 |
| [`main`](10_cli.py#L193) | 88519 |

</details>
