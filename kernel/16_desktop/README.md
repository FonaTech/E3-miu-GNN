# Desktop applications and optical archives

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_widgets.py`](01_widgets.py) | 71371–71757 | Desktop controls and model settings |
| [`02_optical_export.py`](02_optical_export.py) | 71758–72539 | Export options and optical reference states |
| [`03_optical_grid.py`](03_optical_grid.py) | 72540–73277 | Momentum grids, optical metadata and import |
| [`04_tk_controls.py`](04_tk_controls.py) | 73278–73578 | Tkinter socket controls |
| [`05_tk_application.py`](05_tk_application.py) | 73579–76360 | Tkinter training and evaluation application |
| [`06_parameters.py`](06_parameters.py) | 76361–77345 | Parameter descriptions and default values |
| [`07_validation.py`](07_validation.py) | 77346–78315 | Numeric bounds, option dependencies and interface validation |
| [`08_qt_controls.py`](08_qt_controls.py) | 78316–78826 | PyQt6 controls and dynamic socket panels |
| [`09_qt_application.py`](09_qt_application.py) | 78827–83628 | PyQt6 training, monitoring and evaluation application |

## Desktop controls and model settings

<details>
<summary>Definitions in 01_widgets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_rounded_polygon_points`](01_widgets.py#L3) | 71373 |
| [`_MacaronButton`](01_widgets.py#L23) | 71393 |
| [`_MacaronButton.__init__`](01_widgets.py#L26) | 71396 |
| [`_MacaronButton.set_selected`](01_widgets.py#L73) | 71443 |
| [`_MacaronButton.set_enabled`](01_widgets.py#L77) | 71447 |
| [`_MacaronButton._current_fill`](01_widgets.py#L83) | 71453 |
| [`_MacaronButton._redraw`](01_widgets.py#L88) | 71458 |
| [`_MacaronButton._on_enter`](01_widgets.py#L112) | 71482 |
| [`_MacaronButton._on_leave`](01_widgets.py#L118) | 71488 |
| [`_MacaronButton._invoke`](01_widgets.py#L122) | 71492 |
| [`_MacaronToggle`](01_widgets.py#L127) | 71497 |
| [`_MacaronToggle.__init__`](01_widgets.py#L130) | 71500 |
| [`_MacaronToggle._toggle`](01_widgets.py#L136) | 71506 |
| [`_MacaronToggle._sync`](01_widgets.py#L139) | 71509 |
| [`_RoundedCard`](01_widgets.py#L143) | 71513 |
| [`_RoundedCard.__init__`](01_widgets.py#L146) | 71516 |
| [`_RoundedCard._on_body_configure`](01_widgets.py#L180) | 71550 |
| [`_RoundedCard._on_configure`](01_widgets.py#L187) | 71557 |
| [`_optical_control_groups`](01_widgets.py#L246) | 71616 |
| [`_gui_socket_control_enabled`](01_widgets.py#L259) | 71629 |
| [`_optical_ui_hint`](01_widgets.py#L271) | 71641 |
| [`_desktop_model`](01_widgets.py#L282) | 71652 |
| [`_desktop_train_kwargs`](01_widgets.py#L310) | 71680 |
| [`_desktop_export`](01_widgets.py#L353) | 71723 |
| [`_module_views`](01_widgets.py#L373) | 71743 |
| [`_review_text`](01_widgets.py#L381) | 71751 |

</details>

## Export options and optical reference states

<details>
<summary>Definitions in 02_optical_export.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_export_defaults`](02_optical_export.py#L45) | 71802 |
| [`_optical_export_inactive`](02_optical_export.py#L59) | 71816 |
| [`_optical_export_arguments`](02_optical_export.py#L72) | 71829 |
| [`_prep_widget_caption`](02_optical_export.py#L177) | 71934 |
| [`_prepare_optics_parser`](02_optical_export.py#L208) | 71965 |
| [`_vertex_advice`](02_optical_export.py#L221) | 71978 |
| [`_preparation_advice`](02_optical_export.py#L228) | 71985 |
| [`_preparation_hint`](02_optical_export.py#L237) | 71994 |
| [`_prepare_optics_inactive`](02_optical_export.py#L259) | 72016 |
| [`_prepare_optics_options`](02_optical_export.py#L269) | 72026 |
| [`_velocity_grid_hash`](02_optical_export.py#L313) | 72070 |
| [`optical_velocity_fingerprint`](02_optical_export.py#L340) | 72097 |
| [`_orbital_hermitian`](02_optical_export.py#L345) | 72102 |
| [`_orbital_metric_dot`](02_optical_export.py#L353) | 72110 |
| [`_orbital_layout`](02_optical_export.py#L357) | 72114 |
| [`OpticalOrbitalStep`](02_optical_export.py#L370) | 72127 |
| [`OpticalOrbitalStep.solve`](02_optical_export.py#L389) | 72146 |
| [`OpticalOrbitalStep.converge`](02_optical_export.py#L450) | 72207 |
| [`OpticalOrbitalStep._defect_bounds`](02_optical_export.py#L497) | 72254 |
| [`OpticalOrbitalStep._finish_defect`](02_optical_export.py#L505) | 72262 |
| [`OpticalOrbitalStep.diagnostics`](02_optical_export.py#L514) | 72271 |
| [`OpticalOrbitalStep._validate`](02_optical_export.py#L521) | 72278 |
| [`OpticalOrbitalStep._residuals`](02_optical_export.py#L526) | 72283 |
| [`OpticalOrbitalStep.write`](02_optical_export.py#L544) | 72301 |
| [`OpticalOrbitalStep._seal`](02_optical_export.py#L589) | 72346 |
| [`OpticalOrbitalStep._read`](02_optical_export.py#L600) | 72357 |
| [`_correction_digest`](02_optical_export.py#L637) | 72394 |
| [`_optical_correction_origin`](02_optical_export.py#L641) | 72398 |
| [`_optical_operator_update`](02_optical_export.py#L646) | 72403 |
| [`_optical_operator_grid`](02_optical_export.py#L702) | 72459 |
| [`_optical_dc_diagnostic`](02_optical_export.py#L764) | 72521 |
| [`_ipa_checked_edges`](02_optical_export.py#L775) | 72532 |

</details>

## Momentum grids, optical metadata and import

<details>
<summary>Definitions in 03_optical_grid.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_LocalizedOpticalGrid`](03_optical_grid.py#L3) | 72542 |
| [`_LocalizedOpticalGrid.__init__`](03_optical_grid.py#L13) | 72552 |
| [`_LocalizedOpticalGrid._planes`](03_optical_grid.py#L69) | 72608 |
| [`_LocalizedOpticalGrid._jets`](03_optical_grid.py#L89) | 72628 |
| [`_LocalizedOpticalGrid.frames`](03_optical_grid.py#L123) | 72662 |
| [`_LocalizedOpticalGrid.prepare`](03_optical_grid.py#L137) | 72676 |
| [`_compile_velocity_row`](03_optical_grid.py#L170) | 72709 |
| [`_prepare_optical_inputs`](03_optical_grid.py#L235) | 72774 |
| [`_OpticalExportJob`](03_optical_grid.py#L369) | 72908 |
| [`_OpticalExportJob.__init__`](03_optical_grid.py#L371) | 72910 |
| [`_OpticalExportJob.poll`](03_optical_grid.py#L381) | 72920 |
| [`_optical_input_summary`](03_optical_grid.py#L397) | 72936 |
| [`_refresh_ipa_status`](03_optical_grid.py#L417) | 72956 |
| [`_close_optical_form`](03_optical_grid.py#L436) | 72975 |
| [`_prep_toggle`](03_optical_grid.py#L449) | 72988 |
| [`_optical_dialog_spec`](03_optical_grid.py#L456) | 72995 |
| [`_run_optical_export`](03_optical_grid.py#L480) | 73019 |
| [`_desktop_training_fields`](03_optical_grid.py#L533) | 73072 |
| [`_desktop_advanced_fields`](03_optical_grid.py#L547) | 73086 |
| [`_desktop_joint_fields`](03_optical_grid.py#L571) | 73110 |
| [`_tk_form`](03_optical_grid.py#L582) | 73121 |
| [`_desktop_dataset_signature`](03_optical_grid.py#L587) | 73126 |
| [`_scan_training_data`](03_optical_grid.py#L611) | 73150 |
| [`_desktop_scan`](03_optical_grid.py#L631) | 73170 |
| [`_desktop_modes`](03_optical_grid.py#L642) | 73181 |
| [`_desktop_coverage`](03_optical_grid.py#L658) | 73197 |
| [`_desktop_review`](03_optical_grid.py#L669) | 73208 |
| [`_desktop_stage`](03_optical_grid.py#L720) | 73259 |
| [`_analysis_idle_figure`](03_optical_grid.py#L727) | 73266 |

</details>

## Tkinter socket controls

<details>
<summary>Definitions in 04_tk_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TkDynamicSocketPanel`](04_tk_controls.py#L3) | 73280 |
| [`TkDynamicSocketPanel.__init__`](04_tk_controls.py#L12) | 73289 |
| [`TkDynamicSocketPanel.show_modules`](04_tk_controls.py#L31) | 73308 |
| [`TkDynamicSocketPanel._build_ui`](04_tk_controls.py#L47) | 73324 |
| [`TkDynamicSocketPanel._build_socket_card`](04_tk_controls.py#L82) | 73359 |
| [`TkDynamicSocketPanel._build_control`](04_tk_controls.py#L165) | 73442 |
| [`TkDynamicSocketPanel._notify`](04_tk_controls.py#L196) | 73473 |
| [`TkDynamicSocketPanel._on_socket_toggled`](04_tk_controls.py#L200) | 73477 |
| [`TkDynamicSocketPanel._on_weight_changed`](04_tk_controls.py#L206) | 73483 |
| [`TkDynamicSocketPanel.apply_states`](04_tk_controls.py#L216) | 73493 |
| [`TkDynamicSocketPanel.collect_socket_state`](04_tk_controls.py#L263) | 73540 |
| [`TkDynamicSocketPanel.apply_socket_state`](04_tk_controls.py#L274) | 73551 |
| [`TkDynamicSocketPanel.socket_ids`](04_tk_controls.py#L297) | 73574 |
| [`TkDynamicSocketPanel.field_keys`](04_tk_controls.py#L300) | 73577 |

</details>

## Tkinter training and evaluation application

<details>
<summary>Definitions in 05_tk_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`App`](05_tk_application.py#L3) | 73581 |
| [`App.__init__`](05_tk_application.py#L5) | 73583 |
| [`App._iter_config_vars`](05_tk_application.py#L228) | 73806 |
| [`App._json_safe`](05_tk_application.py#L234) | 73812 |
| [`App._collect_config`](05_tk_application.py#L243) | 73821 |
| [`App._apply_config`](05_tk_application.py#L270) | 73848 |
| [`App._save_config_to_file`](05_tk_application.py#L355) | 73933 |
| [`App._load_config_from_file`](05_tk_application.py#L361) | 73939 |
| [`App._maybe_load_default_config`](05_tk_application.py#L368) | 73946 |
| [`App._import_config`](05_tk_application.py#L378) | 73956 |
| [`App._export_config`](05_tk_application.py#L389) | 73967 |
| [`App._save_default_config`](05_tk_application.py#L399) | 73977 |
| [`App._reset_factory_config`](05_tk_application.py#L406) | 73984 |
| [`App._configure_modern_theme`](05_tk_application.py#L413) | 73991 |
| [`App._artifact_dir_for_checkpoint`](05_tk_application.py#L493) | 74071 |
| [`App._make_scrollable`](05_tk_application.py#L499) | 74077 |
| [`App._make_page_scroll`](05_tk_application.py#L528) | 74106 |
| [`App._make_settings_card`](05_tk_application.py#L556) | 74134 |
| [`App._make_labeled_field`](05_tk_application.py#L591) | 74169 |
| [`App._build_field_grid`](05_tk_application.py#L621) | 74199 |
| [`App._browse_for_variable`](05_tk_application.py#L643) | 74221 |
| [`App._build_file_field_grid`](05_tk_application.py#L658) | 74236 |
| [`App._build_toggle_grid`](05_tk_application.py#L702) | 74280 |
| [`App._install_dataset_capability_traces`](05_tk_application.py#L736) | 74314 |
| [`App._toggle_inputs`](05_tk_application.py#L742) | 74320 |
| [`App._on_dataset_selection_changed`](05_tk_application.py#L751) | 74329 |
| [`App._install_model_parameter_traces`](05_tk_application.py#L764) | 74342 |
| [`App._schedule_model_parameter_estimate`](05_tk_application.py#L788) | 74366 |
| [`App._start_model_parameter_estimate`](05_tk_application.py#L798) | 74376 |
| [`App._human_parameter_count`](05_tk_application.py#L841) | 74419 |
| [`App._apply_model_parameter_estimate`](05_tk_application.py#L849) | 74427 |
| [`App._schedule_dataset_capability_scan`](05_tk_application.py#L867) | 74445 |
| [`App._selected_dataset_fields`](05_tk_application.py#L883) | 74461 |
| [`App._current_dataset_signature`](05_tk_application.py#L886) | 74464 |
| [`App._start_dataset_capability_scan`](05_tk_application.py#L889) | 74467 |
| [`App._apply_dataset_capability`](05_tk_application.py#L906) | 74484 |
| [`App._tk_gui_variable`](05_tk_application.py#L1003) | 74581 |
| [`App._tk_page_values`](05_tk_application.py#L1006) | 74584 |
| [`App._merged_gui_values`](05_tk_application.py#L1016) | 74594 |
| [`App._install_socket_traces`](05_tk_application.py#L1021) | 74599 |
| [`App._tk_main_field_changed`](05_tk_application.py#L1030) | 74608 |
| [`App._sync_tk_socket_flags`](05_tk_application.py#L1064) | 74642 |
| [`App._on_socket_panel_changed`](05_tk_application.py#L1072) | 74650 |
| [`App._refresh_tk_parameter_state`](05_tk_application.py#L1094) | 74672 |
| [`App._open_optical`](05_tk_application.py#L1137) | 74715 |
| [`App._review_run`](05_tk_application.py#L1144) | 74722 |
| [`App._show_settings_page`](05_tk_application.py#L1168) | 74746 |
| [`App._predict_spectra`](05_tk_application.py#L1175) | 74753 |
| [`App._build_ui`](05_tk_application.py#L1284) | 74862 |
| [`App._build_dashboard`](05_tk_application.py#L1709) | 75287 |
| [`App._finite_history_values`](05_tk_application.py#L1884) | 75462 |
| [`App._style_live_axis`](05_tk_application.py#L1898) | 75476 |
| [`App._render_live_dashboard`](05_tk_application.py#L1909) | 75487 |
| [`App._latest_regression_image`](05_tk_application.py#L2069) | 75647 |
| [`App._reset_live_dashboard`](05_tk_application.py#L2077) | 75655 |
| [`App._consume_metric_event`](05_tk_application.py#L2087) | 75665 |
| [`App._set_training_running`](05_tk_application.py#L2102) | 75680 |
| [`App._fmt_eta`](05_tk_application.py#L2119) | 75697 |
| [`App._stop_fn`](05_tk_application.py#L2128) | 75706 |
| [`App._open_artifacts`](05_tk_application.py#L2132) | 75710 |
| [`App._build_gui_model_config`](05_tk_application.py#L2147) | 75725 |
| [`App._gui_common_train_kwargs`](05_tk_application.py#L2150) | 75728 |
| [`App._tk_active_socket_ids`](05_tk_application.py#L2153) | 75731 |
| [`App._gui_train_kwargs_for_mode`](05_tk_application.py#L2156) | 75734 |
| [`App._validate_gui_data_paths`](05_tk_application.py#L2160) | 75738 |
| [`App._start`](05_tk_application.py#L2178) | 75756 |
| [`App._run_chained`](05_tk_application.py#L2223) | 75801 |
| [`App._run_full_chain`](05_tk_application.py#L2266) | 75844 |
| [`App._reset_auto_tree`](05_tk_application.py#L2444) | 76022 |
| [`App._auto_excluded_params`](05_tk_application.py#L2470) | 76048 |
| [`App._apply_auto_params`](05_tk_application.py#L2484) | 76062 |
| [`App._store_auto_best`](05_tk_application.py#L2501) | 76079 |
| [`App._apply_saved_auto_best`](05_tk_application.py#L2525) | 76103 |
| [`App._run_auto_search`](05_tk_application.py#L2546) | 76124 |
| [`App._pump`](05_tk_application.py#L2653) | 76231 |

</details>

## Parameter descriptions and default values

<details>
<summary>Definitions in 06_parameters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ParameterInfo`](06_parameters.py#L11) | 76371 |
| [`_p`](06_parameters.py#L20) | 76380 |

</details>

## Numeric bounds, option dependencies and interface validation

<details>
<summary>Definitions in 07_validation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`GUINumericRule`](07_validation.py#L153) | 77498 |
| [`_int_rule`](07_validation.py#L163) | 77508 |
| [`_float_rule`](07_validation.py#L169) | 77514 |
| [`_parse_gui_numeric_value`](07_validation.py#L314) | 77659 |
| [`_elastic_gui_options`](07_validation.py#L529) | 77874 |
| [`_gui_huber_status`](07_validation.py#L558) | 77903 |
| [`_gui_optics_poles`](07_validation.py#L565) | 77910 |
| [`_human_count`](07_validation.py#L663) | 78008 |
| [`_SignalBus`](07_validation.py#L672) | 78017 |
| [`ModernSwitch`](07_validation.py#L679) | 78024 |
| [`ModernSwitch.__init__`](07_validation.py#L682) | 78027 |
| [`ModernSwitch.position`](07_validation.py#L694) | 78039 |
| [`ModernSwitch.position`](07_validation.py#L698) | 78043 |
| [`ModernSwitch._animate`](07_validation.py#L702) | 78047 |
| [`ModernSwitch.setChecked`](07_validation.py#L708) | 78053 |
| [`ModernSwitch.paintEvent`](07_validation.py#L713) | 78058 |
| [`ToggleTile`](07_validation.py#L734) | 78079 |
| [`ToggleTile.__init__`](07_validation.py#L739) | 78084 |
| [`ToggleTile.mouseReleaseEvent`](07_validation.py#L770) | 78115 |
| [`ToggleTile.isChecked`](07_validation.py#L775) | 78120 |
| [`ToggleTile.setChecked`](07_validation.py#L778) | 78123 |
| [`ToggleTile.setEnabled`](07_validation.py#L781) | 78126 |
| [`ToggleTile.isEnabled`](07_validation.py#L790) | 78135 |
| [`ToggleTile.set_status`](07_validation.py#L793) | 78138 |
| [`Card`](07_validation.py#L808) | 78153 |
| [`Card.__init__`](07_validation.py#L810) | 78155 |
| [`OpaqueToolTip`](07_validation.py#L847) | 78192 |
| [`OpaqueToolTip.__init__`](07_validation.py#L850) | 78195 |
| [`OpaqueToolTip.show_html`](07_validation.py#L874) | 78219 |
| [`ParameterToolTipFilter`](07_validation.py#L889) | 78234 |
| [`ParameterToolTipFilter.__init__`](07_validation.py#L891) | 78236 |
| [`ParameterToolTipFilter.eventFilter`](07_validation.py#L896) | 78241 |
| [`AutoResearchEditorDelegate`](07_validation.py#L925) | 78270 |
| [`AutoResearchEditorDelegate.createEditor`](07_validation.py#L928) | 78273 |
| [`AutoResearchEditorDelegate.setEditorData`](07_validation.py#L950) | 78295 |
| [`AutoResearchEditorDelegate.setModelData`](07_validation.py#L956) | 78301 |
| [`AutoResearchEditorDelegate.updateEditorGeometry`](07_validation.py#L964) | 78309 |

</details>

## PyQt6 controls and dynamic socket panels

<details>
<summary>Definitions in 08_qt_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScrollSafeComboBox`](08_qt_controls.py#L3) | 78318 |
| [`ScrollSafeComboBox.paintEvent`](08_qt_controls.py#L6) | 78321 |
| [`ScrollSafeComboBox.wheelEvent`](08_qt_controls.py#L15) | 78330 |
| [`DynamicSocketPanel`](08_qt_controls.py#L52) | 78367 |
| [`DynamicSocketPanel.__init__`](08_qt_controls.py#L62) | 78377 |
| [`DynamicSocketPanel.show_modules`](08_qt_controls.py#L77) | 78392 |
| [`DynamicSocketPanel._build_ui`](08_qt_controls.py#L90) | 78405 |
| [`DynamicSocketPanel._build_tier`](08_qt_controls.py#L120) | 78435 |
| [`DynamicSocketPanel._build_socket_card`](08_qt_controls.py#L139) | 78454 |
| [`DynamicSocketPanel._make_control`](08_qt_controls.py#L266) | 78581 |
| [`DynamicSocketPanel._on_socket_toggled`](08_qt_controls.py#L331) | 78646 |
| [`DynamicSocketPanel._on_weight_changed`](08_qt_controls.py#L338) | 78653 |
| [`DynamicSocketPanel._on_control_changed`](08_qt_controls.py#L351) | 78666 |
| [`DynamicSocketPanel._on_control_finished`](08_qt_controls.py#L357) | 78672 |
| [`DynamicSocketPanel.apply_states`](08_qt_controls.py#L363) | 78678 |
| [`DynamicSocketPanel.collect_socket_state`](08_qt_controls.py#L444) | 78759 |
| [`DynamicSocketPanel.apply_socket_state`](08_qt_controls.py#L466) | 78781 |
| [`DynamicSocketPanel.socket_ids`](08_qt_controls.py#L505) | 78820 |
| [`DynamicSocketPanel.field_keys`](08_qt_controls.py#L509) | 78824 |

</details>

## PyQt6 training, monitoring and evaluation application

<details>
<summary>Definitions in 09_qt_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModernE3MUGui`](09_qt_application.py#L3) | 78829 |
| [`ModernE3MUGui.__init__`](09_qt_application.py#L14) | 78840 |
| [`ModernE3MUGui._apply_global_style`](09_qt_application.py#L124) | 78950 |
| [`ModernE3MUGui._build_ui`](09_qt_application.py#L228) | 79054 |
| [`ModernE3MUGui._build_header`](09_qt_application.py#L247) | 79073 |
| [`ModernE3MUGui._build_settings_panel`](09_qt_application.py#L281) | 79107 |
| [`ModernE3MUGui._build_page`](09_qt_application.py#L332) | 79158 |
| [`ModernE3MUGui._predict_spectra`](09_qt_application.py#L360) | 79186 |
| [`ModernE3MUGui._populate_data_page`](09_qt_application.py#L489) | 79315 |
| [`ModernE3MUGui._open_optical`](09_qt_application.py#L542) | 79368 |
| [`ModernE3MUGui._review_run`](09_qt_application.py#L551) | 79377 |
| [`ModernE3MUGui._on_socket_panel_changed`](09_qt_application.py#L563) | 79389 |
| [`ModernE3MUGui._sync_socket_model_flags`](09_qt_application.py#L588) | 79414 |
| [`ModernE3MUGui._sync_main_socket_field`](09_qt_application.py#L595) | 79421 |
| [`ModernE3MUGui._populate_training_page`](09_qt_application.py#L625) | 79451 |
| [`ModernE3MUGui._populate_losses_page`](09_qt_application.py#L669) | 79495 |
| [`ModernE3MUGui._populate_physics_page`](09_qt_application.py#L683) | 79509 |
| [`ModernE3MUGui._populate_search_page`](09_qt_application.py#L800) | 79626 |
| [`ModernE3MUGui._build_dashboard`](09_qt_application.py#L948) | 79774 |
| [`ModernE3MUGui._metric_card`](09_qt_application.py#L1171) | 79997 |
| [`ModernE3MUGui._make_file_field`](09_qt_application.py#L1188) | 80014 |
| [`ModernE3MUGui._add_field_grid`](09_qt_application.py#L1209) | 80035 |
| [`ModernE3MUGui._make_line_edit`](09_qt_application.py#L1240) | 80066 |
| [`ModernE3MUGui._make_combo`](09_qt_application.py#L1262) | 80088 |
| [`ModernE3MUGui._make_toggle_tile`](09_qt_application.py#L1270) | 80096 |
| [`ModernE3MUGui._set_tooltip_targets`](09_qt_application.py#L1278) | 80104 |
| [`ModernE3MUGui.value`](09_qt_application.py#L1284) | 80110 |
| [`ModernE3MUGui.set_value`](09_qt_application.py#L1294) | 80120 |
| [`ModernE3MUGui._set_selected_training_mode`](09_qt_application.py#L1356) | 80182 |
| [`ModernE3MUGui._start_selected_training`](09_qt_application.py#L1379) | 80205 |
| [`ModernE3MUGui._update_streaming_mode_button`](09_qt_application.py#L1390) | 80216 |
| [`ModernE3MUGui._streaming_mode_toggled`](09_qt_application.py#L1401) | 80227 |
| [`ModernE3MUGui._streaming_setting_toggled`](09_qt_application.py#L1406) | 80232 |
| [`ModernE3MUGui._enforce_spin_cutoff_bound`](09_qt_application.py#L1414) | 80240 |
| [`ModernE3MUGui._cutoff_editing_finished`](09_qt_application.py#L1431) | 80257 |
| [`ModernE3MUGui.current_values`](09_qt_application.py#L1438) | 80264 |
| [`ModernE3MUGui._update_thread_policy_label`](09_qt_application.py#L1441) | 80267 |
| [`ModernE3MUGui._connect_reactivity`](09_qt_application.py#L1468) | 80294 |
| [`ModernE3MUGui._parameter_changed`](09_qt_application.py#L1486) | 80312 |
| [`ModernE3MUGui._numeric_validation_errors`](09_qt_application.py#L1566) | 80392 |
| [`ModernE3MUGui._update_numeric_control_state`](09_qt_application.py#L1600) | 80426 |
| [`ModernE3MUGui._validate_numeric_preflight`](09_qt_application.py#L1616) | 80442 |
| [`ModernE3MUGui._architecture_changed`](09_qt_application.py#L1637) | 80463 |
| [`ModernE3MUGui._schedule_dataset_scan`](09_qt_application.py#L1659) | 80485 |
| [`ModernE3MUGui._dataset_selection_changed`](09_qt_application.py#L1679) | 80505 |
| [`ModernE3MUGui._refresh_stage_epochs`](09_qt_application.py#L1701) | 80527 |
| [`ModernE3MUGui._mode_availability`](09_qt_application.py#L1714) | 80540 |
| [`ModernE3MUGui._resolved_training_mode`](09_qt_application.py#L1717) | 80543 |
| [`ModernE3MUGui._update_run_availability`](09_qt_application.py#L1723) | 80549 |
| [`ModernE3MUGui._refresh_unified_controls`](09_qt_application.py#L1759) | 80585 |
| [`ModernE3MUGui._set_l1_symmetry_availability`](09_qt_application.py#L1787) | 80613 |
| [`ModernE3MUGui._describe_l1_architecture`](09_qt_application.py#L1793) | 80619 |
| [`ModernE3MUGui._restore_native_architecture_values`](09_qt_application.py#L1807) | 80633 |
| [`ModernE3MUGui._sync_search_stage`](09_qt_application.py#L1812) | 80638 |
| [`ModernE3MUGui._clear_search_stage_overrides`](09_qt_application.py#L1819) | 80645 |
| [`ModernE3MUGui._search_stage_changed`](09_qt_application.py#L1824) | 80650 |
| [`ModernE3MUGui._architecture_values`](09_qt_application.py#L1830) | 80656 |
| [`ModernE3MUGui._refresh_architecture_state`](09_qt_application.py#L1836) | 80662 |
| [`ModernE3MUGui._tooltip_html`](09_qt_application.py#L1953) | 80779 |
| [`ModernE3MUGui._refresh_tooltips`](09_qt_application.py#L1988) | 80814 |
| [`ModernE3MUGui._selected_dataset_fields`](09_qt_application.py#L2000) | 80826 |
| [`ModernE3MUGui._current_dataset_signature`](09_qt_application.py#L2003) | 80829 |
| [`ModernE3MUGui._start_dataset_scan`](09_qt_application.py#L2006) | 80832 |
| [`ModernE3MUGui._apply_dataset_result`](09_qt_application.py#L2018) | 80844 |
| [`ModernE3MUGui._merged_gui_values`](09_qt_application.py#L2067) | 80893 |
| [`ModernE3MUGui._model_config`](09_qt_application.py#L2074) | 80900 |
| [`ModernE3MUGui._start_parameter_estimate`](09_qt_application.py#L2077) | 80903 |
| [`ModernE3MUGui._apply_estimate_result`](09_qt_application.py#L2103) | 80929 |
| [`ModernE3MUGui._active_socket_ids`](09_qt_application.py#L2120) | 80946 |
| [`ModernE3MUGui._common_train_kwargs`](09_qt_application.py#L2123) | 80949 |
| [`ModernE3MUGui._train_kwargs_for_mode`](09_qt_application.py#L2126) | 80952 |
| [`ModernE3MUGui._validate_paths`](09_qt_application.py#L2130) | 80956 |
| [`ModernE3MUGui._make_train_config`](09_qt_application.py#L2146) | 80972 |
| [`ModernE3MUGui._set_running`](09_qt_application.py#L2166) | 80992 |
| [`ModernE3MUGui._reset_dashboard`](09_qt_application.py#L2199) | 81025 |
| [`ModernE3MUGui._stage_progress_callback`](09_qt_application.py#L2236) | 81062 |
| [`ModernE3MUGui._activate_stage`](09_qt_application.py#L2287) | 81113 |
| [`ModernE3MUGui._selected_analysis_stage`](09_qt_application.py#L2315) | 81141 |
| [`ModernE3MUGui._analysis_histories_for_selection`](09_qt_application.py#L2321) | 81147 |
| [`ModernE3MUGui._available_analysis_metrics`](09_qt_application.py#L2333) | 81159 |
| [`ModernE3MUGui._update_analysis_metric_button`](09_qt_application.py#L2347) | 81173 |
| [`ModernE3MUGui._sync_analysis_metric_menu`](09_qt_application.py#L2366) | 81192 |
| [`ModernE3MUGui._set_all_analysis_metrics`](09_qt_application.py#L2410) | 81236 |
| [`ModernE3MUGui._analysis_metric_toggled`](09_qt_application.py#L2423) | 81249 |
| [`ModernE3MUGui._selected_analysis_metrics`](09_qt_application.py#L2430) | 81256 |
| [`ModernE3MUGui._sync_analysis_epoch_selector`](09_qt_application.py#L2441) | 81267 |
| [`ModernE3MUGui._analysis_replay_epochs`](09_qt_application.py#L2463) | 81289 |
| [`ModernE3MUGui._analysis_replay`](09_qt_application.py#L2473) | 81299 |
| [`ModernE3MUGui._selected_regression_epoch`](09_qt_application.py#L2494) | 81320 |
| [`ModernE3MUGui._analysis_stage_changed`](09_qt_application.py#L2498) | 81324 |
| [`ModernE3MUGui._launch_worker`](09_qt_application.py#L2503) | 81329 |
| [`ModernE3MUGui._start_training`](09_qt_application.py#L2521) | 81347 |
| [`ModernE3MUGui._run_chained`](09_qt_application.py#L2595) | 81421 |
| [`ModernE3MUGui._run_full_chain`](09_qt_application.py#L2657) | 81483 |
| [`ModernE3MUGui._stop_current_run`](09_qt_application.py#L2762) | 81588 |
| [`ModernE3MUGui._active_search_preview`](09_qt_application.py#L2769) | 81595 |
| [`ModernE3MUGui._refresh_search_table`](09_qt_application.py#L2820) | 81646 |
| [`ModernE3MUGui._format_search_domain`](09_qt_application.py#L2874) | 81700 |
| [`ModernE3MUGui._sync_search_space_editor`](09_qt_application.py#L2885) | 81711 |
| [`ModernE3MUGui._search_space_item_changed`](09_qt_application.py#L2905) | 81731 |
| [`ModernE3MUGui._add_search_parameter`](09_qt_application.py#L2917) | 81743 |
| [`ModernE3MUGui._remove_search_parameters`](09_qt_application.py#L2950) | 81776 |
| [`ModernE3MUGui._reset_search_space_editor`](09_qt_application.py#L2971) | 81797 |
| [`ModernE3MUGui._run_auto_search`](09_qt_application.py#L2979) | 81805 |
| [`ModernE3MUGui._architecture_signature`](09_qt_application.py#L3083) | 81909 |
| [`ModernE3MUGui._invalidate_auto_result`](09_qt_application.py#L3092) | 81918 |
| [`ModernE3MUGui._store_auto_result`](09_qt_application.py#L3104) | 81930 |
| [`ModernE3MUGui._apply_auto_best`](09_qt_application.py#L3152) | 81978 |
| [`ModernE3MUGui._handle_worker_event`](09_qt_application.py#L3178) | 82004 |
| [`ModernE3MUGui._consume_search_trial`](09_qt_application.py#L3316) | 82142 |
| [`ModernE3MUGui._consume_search_sensitivity`](09_qt_application.py#L3379) | 82205 |
| [`ModernE3MUGui._consume_search_confirmation`](09_qt_application.py#L3427) | 82253 |
| [`ModernE3MUGui._format_duration`](09_qt_application.py#L3442) | 82268 |
| [`ModernE3MUGui._format_eta`](09_qt_application.py#L3450) | 82276 |
| [`ModernE3MUGui._show_stage_timing`](09_qt_application.py#L3453) | 82279 |
| [`ModernE3MUGui._native_eta_text`](09_qt_application.py#L3466) | 82292 |
| [`ModernE3MUGui._native_progress_text`](09_qt_application.py#L3475) | 82301 |
| [`ModernE3MUGui._append_log`](09_qt_application.py#L3488) | 82314 |
| [`ModernE3MUGui._consume_metrics`](09_qt_application.py#L3493) | 82319 |
| [`ModernE3MUGui._finite_history`](09_qt_application.py#L3551) | 82377 |
| [`ModernE3MUGui._style_axis`](09_qt_application.py#L3565) | 82391 |
| [`ModernE3MUGui._latest_regression_image`](09_qt_application.py#L3576) | 82402 |
| [`ModernE3MUGui._latest_regression_data`](09_qt_application.py#L3614) | 82440 |
| [`ModernE3MUGui._resize_analysis_canvas`](09_qt_application.py#L3646) | 82472 |
| [`ModernE3MUGui._set_analysis_vertical_scroll`](09_qt_application.py#L3659) | 82485 |
| [`ModernE3MUGui._raw_analysis_viewport_size`](09_qt_application.py#L3677) | 82503 |
| [`ModernE3MUGui._analysis_viewport_size`](09_qt_application.py#L3686) | 82512 |
| [`ModernE3MUGui._schedule_analysis_reflow`](09_qt_application.py#L3689) | 82515 |
| [`ModernE3MUGui.eventFilter`](09_qt_application.py#L3699) | 82525 |
| [`ModernE3MUGui._arrange_analysis_bar`](09_qt_application.py#L3715) | 82541 |
| [`ModernE3MUGui.resizeEvent`](09_qt_application.py#L3729) | 82555 |
| [`ModernE3MUGui._render_live_dashboard`](09_qt_application.py#L3736) | 82562 |
| [`ModernE3MUGui._render_live_dashboard_impl`](09_qt_application.py#L3760) | 82586 |
| [`ModernE3MUGui._analysis_panel_grid`](09_qt_application.py#L4268) | 83094 |
| [`ModernE3MUGui._render_error_coverage`](09_qt_application.py#L4275) | 83101 |
| [`ModernE3MUGui._render_optical_spectra`](09_qt_application.py#L4318) | 83144 |
| [`ModernE3MUGui._export_live_dashboard_figure`](09_qt_application.py#L4347) | 83173 |
| [`ModernE3MUGui._save_regression_dashboard_image`](09_qt_application.py#L4451) | 83277 |
| [`ModernE3MUGui._save_live_figure_image`](09_qt_application.py#L4510) | 83336 |
| [`ModernE3MUGui._artifact_dir_for_checkpoint`](09_qt_application.py#L4531) | 83357 |
| [`ModernE3MUGui._open_artifacts`](09_qt_application.py#L4537) | 83363 |
| [`ModernE3MUGui._collect_config`](09_qt_application.py#L4552) | 83378 |
| [`ModernE3MUGui._apply_config`](09_qt_application.py#L4573) | 83399 |
| [`ModernE3MUGui._import_config`](09_qt_application.py#L4668) | 83494 |
| [`ModernE3MUGui._export_config`](09_qt_application.py#L4685) | 83511 |
| [`ModernE3MUGui._save_default`](09_qt_application.py#L4700) | 83526 |
| [`ModernE3MUGui._load_default`](09_qt_application.py#L4712) | 83538 |
| [`ModernE3MUGui._factory_reset`](09_qt_application.py#L4727) | 83553 |
| [`ModernE3MUGui._browse`](09_qt_application.py#L4745) | 83571 |
| [`ModernE3MUGui.closeEvent`](09_qt_application.py#L4770) | 83596 |
| [`run_qt_gui`](09_qt_application.py#L4787) | 83613 |

</details>
