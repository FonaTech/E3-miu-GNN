# Desktop applications and optical archives

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_widgets.py`](01_widgets.py) | 71460–71846 | Desktop controls and model settings |
| [`02_optical_export.py`](02_optical_export.py) | 71847–72628 | Export options and optical reference states |
| [`03_optical_grid.py`](03_optical_grid.py) | 72629–73366 | Momentum grids, optical metadata and import |
| [`04_tk_controls.py`](04_tk_controls.py) | 73367–73667 | Tkinter socket controls |
| [`05_tk_application.py`](05_tk_application.py) | 73668–76449 | Tkinter training and evaluation application |
| [`06_parameters.py`](06_parameters.py) | 76450–77434 | Parameter descriptions and default values |
| [`07_validation.py`](07_validation.py) | 77435–78404 | Numeric bounds, option dependencies and interface validation |
| [`08_qt_controls.py`](08_qt_controls.py) | 78405–78915 | PyQt6 controls and dynamic socket panels |
| [`09_qt_application.py`](09_qt_application.py) | 78916–83717 | PyQt6 training, monitoring and evaluation application |

## Desktop controls and model settings

<details>
<summary>Definitions in 01_widgets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_rounded_polygon_points`](01_widgets.py#L3) | 71462 |
| [`_MacaronButton`](01_widgets.py#L23) | 71482 |
| [`_MacaronButton.__init__`](01_widgets.py#L26) | 71485 |
| [`_MacaronButton.set_selected`](01_widgets.py#L73) | 71532 |
| [`_MacaronButton.set_enabled`](01_widgets.py#L77) | 71536 |
| [`_MacaronButton._current_fill`](01_widgets.py#L83) | 71542 |
| [`_MacaronButton._redraw`](01_widgets.py#L88) | 71547 |
| [`_MacaronButton._on_enter`](01_widgets.py#L112) | 71571 |
| [`_MacaronButton._on_leave`](01_widgets.py#L118) | 71577 |
| [`_MacaronButton._invoke`](01_widgets.py#L122) | 71581 |
| [`_MacaronToggle`](01_widgets.py#L127) | 71586 |
| [`_MacaronToggle.__init__`](01_widgets.py#L130) | 71589 |
| [`_MacaronToggle._toggle`](01_widgets.py#L136) | 71595 |
| [`_MacaronToggle._sync`](01_widgets.py#L139) | 71598 |
| [`_RoundedCard`](01_widgets.py#L143) | 71602 |
| [`_RoundedCard.__init__`](01_widgets.py#L146) | 71605 |
| [`_RoundedCard._on_body_configure`](01_widgets.py#L180) | 71639 |
| [`_RoundedCard._on_configure`](01_widgets.py#L187) | 71646 |
| [`_optical_control_groups`](01_widgets.py#L246) | 71705 |
| [`_gui_socket_control_enabled`](01_widgets.py#L259) | 71718 |
| [`_optical_ui_hint`](01_widgets.py#L271) | 71730 |
| [`_desktop_model`](01_widgets.py#L282) | 71741 |
| [`_desktop_train_kwargs`](01_widgets.py#L310) | 71769 |
| [`_desktop_export`](01_widgets.py#L353) | 71812 |
| [`_module_views`](01_widgets.py#L373) | 71832 |
| [`_review_text`](01_widgets.py#L381) | 71840 |

</details>

## Export options and optical reference states

<details>
<summary>Definitions in 02_optical_export.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_export_defaults`](02_optical_export.py#L45) | 71891 |
| [`_optical_export_inactive`](02_optical_export.py#L59) | 71905 |
| [`_optical_export_arguments`](02_optical_export.py#L72) | 71918 |
| [`_prep_widget_caption`](02_optical_export.py#L177) | 72023 |
| [`_prepare_optics_parser`](02_optical_export.py#L208) | 72054 |
| [`_vertex_advice`](02_optical_export.py#L221) | 72067 |
| [`_preparation_advice`](02_optical_export.py#L228) | 72074 |
| [`_preparation_hint`](02_optical_export.py#L237) | 72083 |
| [`_prepare_optics_inactive`](02_optical_export.py#L259) | 72105 |
| [`_prepare_optics_options`](02_optical_export.py#L269) | 72115 |
| [`_velocity_grid_hash`](02_optical_export.py#L313) | 72159 |
| [`optical_velocity_fingerprint`](02_optical_export.py#L340) | 72186 |
| [`_orbital_hermitian`](02_optical_export.py#L345) | 72191 |
| [`_orbital_metric_dot`](02_optical_export.py#L353) | 72199 |
| [`_orbital_layout`](02_optical_export.py#L357) | 72203 |
| [`OpticalOrbitalStep`](02_optical_export.py#L370) | 72216 |
| [`OpticalOrbitalStep.solve`](02_optical_export.py#L389) | 72235 |
| [`OpticalOrbitalStep.converge`](02_optical_export.py#L450) | 72296 |
| [`OpticalOrbitalStep._defect_bounds`](02_optical_export.py#L497) | 72343 |
| [`OpticalOrbitalStep._finish_defect`](02_optical_export.py#L505) | 72351 |
| [`OpticalOrbitalStep.diagnostics`](02_optical_export.py#L514) | 72360 |
| [`OpticalOrbitalStep._validate`](02_optical_export.py#L521) | 72367 |
| [`OpticalOrbitalStep._residuals`](02_optical_export.py#L526) | 72372 |
| [`OpticalOrbitalStep.write`](02_optical_export.py#L544) | 72390 |
| [`OpticalOrbitalStep._seal`](02_optical_export.py#L589) | 72435 |
| [`OpticalOrbitalStep._read`](02_optical_export.py#L600) | 72446 |
| [`_correction_digest`](02_optical_export.py#L637) | 72483 |
| [`_optical_correction_origin`](02_optical_export.py#L641) | 72487 |
| [`_optical_operator_update`](02_optical_export.py#L646) | 72492 |
| [`_optical_operator_grid`](02_optical_export.py#L702) | 72548 |
| [`_optical_dc_diagnostic`](02_optical_export.py#L764) | 72610 |
| [`_ipa_checked_edges`](02_optical_export.py#L775) | 72621 |

</details>

## Momentum grids, optical metadata and import

<details>
<summary>Definitions in 03_optical_grid.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_LocalizedOpticalGrid`](03_optical_grid.py#L3) | 72631 |
| [`_LocalizedOpticalGrid.__init__`](03_optical_grid.py#L13) | 72641 |
| [`_LocalizedOpticalGrid._planes`](03_optical_grid.py#L69) | 72697 |
| [`_LocalizedOpticalGrid._jets`](03_optical_grid.py#L89) | 72717 |
| [`_LocalizedOpticalGrid.frames`](03_optical_grid.py#L123) | 72751 |
| [`_LocalizedOpticalGrid.prepare`](03_optical_grid.py#L137) | 72765 |
| [`_compile_velocity_row`](03_optical_grid.py#L170) | 72798 |
| [`_prepare_optical_inputs`](03_optical_grid.py#L235) | 72863 |
| [`_OpticalExportJob`](03_optical_grid.py#L369) | 72997 |
| [`_OpticalExportJob.__init__`](03_optical_grid.py#L371) | 72999 |
| [`_OpticalExportJob.poll`](03_optical_grid.py#L381) | 73009 |
| [`_optical_input_summary`](03_optical_grid.py#L397) | 73025 |
| [`_refresh_ipa_status`](03_optical_grid.py#L417) | 73045 |
| [`_close_optical_form`](03_optical_grid.py#L436) | 73064 |
| [`_prep_toggle`](03_optical_grid.py#L449) | 73077 |
| [`_optical_dialog_spec`](03_optical_grid.py#L456) | 73084 |
| [`_run_optical_export`](03_optical_grid.py#L480) | 73108 |
| [`_desktop_training_fields`](03_optical_grid.py#L533) | 73161 |
| [`_desktop_advanced_fields`](03_optical_grid.py#L547) | 73175 |
| [`_desktop_joint_fields`](03_optical_grid.py#L571) | 73199 |
| [`_tk_form`](03_optical_grid.py#L582) | 73210 |
| [`_desktop_dataset_signature`](03_optical_grid.py#L587) | 73215 |
| [`_scan_training_data`](03_optical_grid.py#L611) | 73239 |
| [`_desktop_scan`](03_optical_grid.py#L631) | 73259 |
| [`_desktop_modes`](03_optical_grid.py#L642) | 73270 |
| [`_desktop_coverage`](03_optical_grid.py#L658) | 73286 |
| [`_desktop_review`](03_optical_grid.py#L669) | 73297 |
| [`_desktop_stage`](03_optical_grid.py#L720) | 73348 |
| [`_analysis_idle_figure`](03_optical_grid.py#L727) | 73355 |

</details>

## Tkinter socket controls

<details>
<summary>Definitions in 04_tk_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TkDynamicSocketPanel`](04_tk_controls.py#L3) | 73369 |
| [`TkDynamicSocketPanel.__init__`](04_tk_controls.py#L12) | 73378 |
| [`TkDynamicSocketPanel.show_modules`](04_tk_controls.py#L31) | 73397 |
| [`TkDynamicSocketPanel._build_ui`](04_tk_controls.py#L47) | 73413 |
| [`TkDynamicSocketPanel._build_socket_card`](04_tk_controls.py#L82) | 73448 |
| [`TkDynamicSocketPanel._build_control`](04_tk_controls.py#L165) | 73531 |
| [`TkDynamicSocketPanel._notify`](04_tk_controls.py#L196) | 73562 |
| [`TkDynamicSocketPanel._on_socket_toggled`](04_tk_controls.py#L200) | 73566 |
| [`TkDynamicSocketPanel._on_weight_changed`](04_tk_controls.py#L206) | 73572 |
| [`TkDynamicSocketPanel.apply_states`](04_tk_controls.py#L216) | 73582 |
| [`TkDynamicSocketPanel.collect_socket_state`](04_tk_controls.py#L263) | 73629 |
| [`TkDynamicSocketPanel.apply_socket_state`](04_tk_controls.py#L274) | 73640 |
| [`TkDynamicSocketPanel.socket_ids`](04_tk_controls.py#L297) | 73663 |
| [`TkDynamicSocketPanel.field_keys`](04_tk_controls.py#L300) | 73666 |

</details>

## Tkinter training and evaluation application

<details>
<summary>Definitions in 05_tk_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`App`](05_tk_application.py#L3) | 73670 |
| [`App.__init__`](05_tk_application.py#L5) | 73672 |
| [`App._iter_config_vars`](05_tk_application.py#L228) | 73895 |
| [`App._json_safe`](05_tk_application.py#L234) | 73901 |
| [`App._collect_config`](05_tk_application.py#L243) | 73910 |
| [`App._apply_config`](05_tk_application.py#L270) | 73937 |
| [`App._save_config_to_file`](05_tk_application.py#L355) | 74022 |
| [`App._load_config_from_file`](05_tk_application.py#L361) | 74028 |
| [`App._maybe_load_default_config`](05_tk_application.py#L368) | 74035 |
| [`App._import_config`](05_tk_application.py#L378) | 74045 |
| [`App._export_config`](05_tk_application.py#L389) | 74056 |
| [`App._save_default_config`](05_tk_application.py#L399) | 74066 |
| [`App._reset_factory_config`](05_tk_application.py#L406) | 74073 |
| [`App._configure_modern_theme`](05_tk_application.py#L413) | 74080 |
| [`App._artifact_dir_for_checkpoint`](05_tk_application.py#L493) | 74160 |
| [`App._make_scrollable`](05_tk_application.py#L499) | 74166 |
| [`App._make_page_scroll`](05_tk_application.py#L528) | 74195 |
| [`App._make_settings_card`](05_tk_application.py#L556) | 74223 |
| [`App._make_labeled_field`](05_tk_application.py#L591) | 74258 |
| [`App._build_field_grid`](05_tk_application.py#L621) | 74288 |
| [`App._browse_for_variable`](05_tk_application.py#L643) | 74310 |
| [`App._build_file_field_grid`](05_tk_application.py#L658) | 74325 |
| [`App._build_toggle_grid`](05_tk_application.py#L702) | 74369 |
| [`App._install_dataset_capability_traces`](05_tk_application.py#L736) | 74403 |
| [`App._toggle_inputs`](05_tk_application.py#L742) | 74409 |
| [`App._on_dataset_selection_changed`](05_tk_application.py#L751) | 74418 |
| [`App._install_model_parameter_traces`](05_tk_application.py#L764) | 74431 |
| [`App._schedule_model_parameter_estimate`](05_tk_application.py#L788) | 74455 |
| [`App._start_model_parameter_estimate`](05_tk_application.py#L798) | 74465 |
| [`App._human_parameter_count`](05_tk_application.py#L841) | 74508 |
| [`App._apply_model_parameter_estimate`](05_tk_application.py#L849) | 74516 |
| [`App._schedule_dataset_capability_scan`](05_tk_application.py#L867) | 74534 |
| [`App._selected_dataset_fields`](05_tk_application.py#L883) | 74550 |
| [`App._current_dataset_signature`](05_tk_application.py#L886) | 74553 |
| [`App._start_dataset_capability_scan`](05_tk_application.py#L889) | 74556 |
| [`App._apply_dataset_capability`](05_tk_application.py#L906) | 74573 |
| [`App._tk_gui_variable`](05_tk_application.py#L1003) | 74670 |
| [`App._tk_page_values`](05_tk_application.py#L1006) | 74673 |
| [`App._merged_gui_values`](05_tk_application.py#L1016) | 74683 |
| [`App._install_socket_traces`](05_tk_application.py#L1021) | 74688 |
| [`App._tk_main_field_changed`](05_tk_application.py#L1030) | 74697 |
| [`App._sync_tk_socket_flags`](05_tk_application.py#L1064) | 74731 |
| [`App._on_socket_panel_changed`](05_tk_application.py#L1072) | 74739 |
| [`App._refresh_tk_parameter_state`](05_tk_application.py#L1094) | 74761 |
| [`App._open_optical`](05_tk_application.py#L1137) | 74804 |
| [`App._review_run`](05_tk_application.py#L1144) | 74811 |
| [`App._show_settings_page`](05_tk_application.py#L1168) | 74835 |
| [`App._predict_spectra`](05_tk_application.py#L1175) | 74842 |
| [`App._build_ui`](05_tk_application.py#L1284) | 74951 |
| [`App._build_dashboard`](05_tk_application.py#L1709) | 75376 |
| [`App._finite_history_values`](05_tk_application.py#L1884) | 75551 |
| [`App._style_live_axis`](05_tk_application.py#L1898) | 75565 |
| [`App._render_live_dashboard`](05_tk_application.py#L1909) | 75576 |
| [`App._latest_regression_image`](05_tk_application.py#L2069) | 75736 |
| [`App._reset_live_dashboard`](05_tk_application.py#L2077) | 75744 |
| [`App._consume_metric_event`](05_tk_application.py#L2087) | 75754 |
| [`App._set_training_running`](05_tk_application.py#L2102) | 75769 |
| [`App._fmt_eta`](05_tk_application.py#L2119) | 75786 |
| [`App._stop_fn`](05_tk_application.py#L2128) | 75795 |
| [`App._open_artifacts`](05_tk_application.py#L2132) | 75799 |
| [`App._build_gui_model_config`](05_tk_application.py#L2147) | 75814 |
| [`App._gui_common_train_kwargs`](05_tk_application.py#L2150) | 75817 |
| [`App._tk_active_socket_ids`](05_tk_application.py#L2153) | 75820 |
| [`App._gui_train_kwargs_for_mode`](05_tk_application.py#L2156) | 75823 |
| [`App._validate_gui_data_paths`](05_tk_application.py#L2160) | 75827 |
| [`App._start`](05_tk_application.py#L2178) | 75845 |
| [`App._run_chained`](05_tk_application.py#L2223) | 75890 |
| [`App._run_full_chain`](05_tk_application.py#L2266) | 75933 |
| [`App._reset_auto_tree`](05_tk_application.py#L2444) | 76111 |
| [`App._auto_excluded_params`](05_tk_application.py#L2470) | 76137 |
| [`App._apply_auto_params`](05_tk_application.py#L2484) | 76151 |
| [`App._store_auto_best`](05_tk_application.py#L2501) | 76168 |
| [`App._apply_saved_auto_best`](05_tk_application.py#L2525) | 76192 |
| [`App._run_auto_search`](05_tk_application.py#L2546) | 76213 |
| [`App._pump`](05_tk_application.py#L2653) | 76320 |

</details>

## Parameter descriptions and default values

<details>
<summary>Definitions in 06_parameters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ParameterInfo`](06_parameters.py#L11) | 76460 |
| [`_p`](06_parameters.py#L20) | 76469 |

</details>

## Numeric bounds, option dependencies and interface validation

<details>
<summary>Definitions in 07_validation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`GUINumericRule`](07_validation.py#L153) | 77587 |
| [`_int_rule`](07_validation.py#L163) | 77597 |
| [`_float_rule`](07_validation.py#L169) | 77603 |
| [`_parse_gui_numeric_value`](07_validation.py#L314) | 77748 |
| [`_elastic_gui_options`](07_validation.py#L529) | 77963 |
| [`_gui_huber_status`](07_validation.py#L558) | 77992 |
| [`_gui_optics_poles`](07_validation.py#L565) | 77999 |
| [`_human_count`](07_validation.py#L663) | 78097 |
| [`_SignalBus`](07_validation.py#L672) | 78106 |
| [`ModernSwitch`](07_validation.py#L679) | 78113 |
| [`ModernSwitch.__init__`](07_validation.py#L682) | 78116 |
| [`ModernSwitch.position`](07_validation.py#L694) | 78128 |
| [`ModernSwitch.position`](07_validation.py#L698) | 78132 |
| [`ModernSwitch._animate`](07_validation.py#L702) | 78136 |
| [`ModernSwitch.setChecked`](07_validation.py#L708) | 78142 |
| [`ModernSwitch.paintEvent`](07_validation.py#L713) | 78147 |
| [`ToggleTile`](07_validation.py#L734) | 78168 |
| [`ToggleTile.__init__`](07_validation.py#L739) | 78173 |
| [`ToggleTile.mouseReleaseEvent`](07_validation.py#L770) | 78204 |
| [`ToggleTile.isChecked`](07_validation.py#L775) | 78209 |
| [`ToggleTile.setChecked`](07_validation.py#L778) | 78212 |
| [`ToggleTile.setEnabled`](07_validation.py#L781) | 78215 |
| [`ToggleTile.isEnabled`](07_validation.py#L790) | 78224 |
| [`ToggleTile.set_status`](07_validation.py#L793) | 78227 |
| [`Card`](07_validation.py#L808) | 78242 |
| [`Card.__init__`](07_validation.py#L810) | 78244 |
| [`OpaqueToolTip`](07_validation.py#L847) | 78281 |
| [`OpaqueToolTip.__init__`](07_validation.py#L850) | 78284 |
| [`OpaqueToolTip.show_html`](07_validation.py#L874) | 78308 |
| [`ParameterToolTipFilter`](07_validation.py#L889) | 78323 |
| [`ParameterToolTipFilter.__init__`](07_validation.py#L891) | 78325 |
| [`ParameterToolTipFilter.eventFilter`](07_validation.py#L896) | 78330 |
| [`AutoResearchEditorDelegate`](07_validation.py#L925) | 78359 |
| [`AutoResearchEditorDelegate.createEditor`](07_validation.py#L928) | 78362 |
| [`AutoResearchEditorDelegate.setEditorData`](07_validation.py#L950) | 78384 |
| [`AutoResearchEditorDelegate.setModelData`](07_validation.py#L956) | 78390 |
| [`AutoResearchEditorDelegate.updateEditorGeometry`](07_validation.py#L964) | 78398 |

</details>

## PyQt6 controls and dynamic socket panels

<details>
<summary>Definitions in 08_qt_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScrollSafeComboBox`](08_qt_controls.py#L3) | 78407 |
| [`ScrollSafeComboBox.paintEvent`](08_qt_controls.py#L6) | 78410 |
| [`ScrollSafeComboBox.wheelEvent`](08_qt_controls.py#L15) | 78419 |
| [`DynamicSocketPanel`](08_qt_controls.py#L52) | 78456 |
| [`DynamicSocketPanel.__init__`](08_qt_controls.py#L62) | 78466 |
| [`DynamicSocketPanel.show_modules`](08_qt_controls.py#L77) | 78481 |
| [`DynamicSocketPanel._build_ui`](08_qt_controls.py#L90) | 78494 |
| [`DynamicSocketPanel._build_tier`](08_qt_controls.py#L120) | 78524 |
| [`DynamicSocketPanel._build_socket_card`](08_qt_controls.py#L139) | 78543 |
| [`DynamicSocketPanel._make_control`](08_qt_controls.py#L266) | 78670 |
| [`DynamicSocketPanel._on_socket_toggled`](08_qt_controls.py#L331) | 78735 |
| [`DynamicSocketPanel._on_weight_changed`](08_qt_controls.py#L338) | 78742 |
| [`DynamicSocketPanel._on_control_changed`](08_qt_controls.py#L351) | 78755 |
| [`DynamicSocketPanel._on_control_finished`](08_qt_controls.py#L357) | 78761 |
| [`DynamicSocketPanel.apply_states`](08_qt_controls.py#L363) | 78767 |
| [`DynamicSocketPanel.collect_socket_state`](08_qt_controls.py#L444) | 78848 |
| [`DynamicSocketPanel.apply_socket_state`](08_qt_controls.py#L466) | 78870 |
| [`DynamicSocketPanel.socket_ids`](08_qt_controls.py#L505) | 78909 |
| [`DynamicSocketPanel.field_keys`](08_qt_controls.py#L509) | 78913 |

</details>

## PyQt6 training, monitoring and evaluation application

<details>
<summary>Definitions in 09_qt_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModernE3MUGui`](09_qt_application.py#L3) | 78918 |
| [`ModernE3MUGui.__init__`](09_qt_application.py#L14) | 78929 |
| [`ModernE3MUGui._apply_global_style`](09_qt_application.py#L124) | 79039 |
| [`ModernE3MUGui._build_ui`](09_qt_application.py#L228) | 79143 |
| [`ModernE3MUGui._build_header`](09_qt_application.py#L247) | 79162 |
| [`ModernE3MUGui._build_settings_panel`](09_qt_application.py#L281) | 79196 |
| [`ModernE3MUGui._build_page`](09_qt_application.py#L332) | 79247 |
| [`ModernE3MUGui._predict_spectra`](09_qt_application.py#L360) | 79275 |
| [`ModernE3MUGui._populate_data_page`](09_qt_application.py#L489) | 79404 |
| [`ModernE3MUGui._open_optical`](09_qt_application.py#L542) | 79457 |
| [`ModernE3MUGui._review_run`](09_qt_application.py#L551) | 79466 |
| [`ModernE3MUGui._on_socket_panel_changed`](09_qt_application.py#L563) | 79478 |
| [`ModernE3MUGui._sync_socket_model_flags`](09_qt_application.py#L588) | 79503 |
| [`ModernE3MUGui._sync_main_socket_field`](09_qt_application.py#L595) | 79510 |
| [`ModernE3MUGui._populate_training_page`](09_qt_application.py#L625) | 79540 |
| [`ModernE3MUGui._populate_losses_page`](09_qt_application.py#L669) | 79584 |
| [`ModernE3MUGui._populate_physics_page`](09_qt_application.py#L683) | 79598 |
| [`ModernE3MUGui._populate_search_page`](09_qt_application.py#L800) | 79715 |
| [`ModernE3MUGui._build_dashboard`](09_qt_application.py#L948) | 79863 |
| [`ModernE3MUGui._metric_card`](09_qt_application.py#L1171) | 80086 |
| [`ModernE3MUGui._make_file_field`](09_qt_application.py#L1188) | 80103 |
| [`ModernE3MUGui._add_field_grid`](09_qt_application.py#L1209) | 80124 |
| [`ModernE3MUGui._make_line_edit`](09_qt_application.py#L1240) | 80155 |
| [`ModernE3MUGui._make_combo`](09_qt_application.py#L1262) | 80177 |
| [`ModernE3MUGui._make_toggle_tile`](09_qt_application.py#L1270) | 80185 |
| [`ModernE3MUGui._set_tooltip_targets`](09_qt_application.py#L1278) | 80193 |
| [`ModernE3MUGui.value`](09_qt_application.py#L1284) | 80199 |
| [`ModernE3MUGui.set_value`](09_qt_application.py#L1294) | 80209 |
| [`ModernE3MUGui._set_selected_training_mode`](09_qt_application.py#L1356) | 80271 |
| [`ModernE3MUGui._start_selected_training`](09_qt_application.py#L1379) | 80294 |
| [`ModernE3MUGui._update_streaming_mode_button`](09_qt_application.py#L1390) | 80305 |
| [`ModernE3MUGui._streaming_mode_toggled`](09_qt_application.py#L1401) | 80316 |
| [`ModernE3MUGui._streaming_setting_toggled`](09_qt_application.py#L1406) | 80321 |
| [`ModernE3MUGui._enforce_spin_cutoff_bound`](09_qt_application.py#L1414) | 80329 |
| [`ModernE3MUGui._cutoff_editing_finished`](09_qt_application.py#L1431) | 80346 |
| [`ModernE3MUGui.current_values`](09_qt_application.py#L1438) | 80353 |
| [`ModernE3MUGui._update_thread_policy_label`](09_qt_application.py#L1441) | 80356 |
| [`ModernE3MUGui._connect_reactivity`](09_qt_application.py#L1468) | 80383 |
| [`ModernE3MUGui._parameter_changed`](09_qt_application.py#L1486) | 80401 |
| [`ModernE3MUGui._numeric_validation_errors`](09_qt_application.py#L1566) | 80481 |
| [`ModernE3MUGui._update_numeric_control_state`](09_qt_application.py#L1600) | 80515 |
| [`ModernE3MUGui._validate_numeric_preflight`](09_qt_application.py#L1616) | 80531 |
| [`ModernE3MUGui._architecture_changed`](09_qt_application.py#L1637) | 80552 |
| [`ModernE3MUGui._schedule_dataset_scan`](09_qt_application.py#L1659) | 80574 |
| [`ModernE3MUGui._dataset_selection_changed`](09_qt_application.py#L1679) | 80594 |
| [`ModernE3MUGui._refresh_stage_epochs`](09_qt_application.py#L1701) | 80616 |
| [`ModernE3MUGui._mode_availability`](09_qt_application.py#L1714) | 80629 |
| [`ModernE3MUGui._resolved_training_mode`](09_qt_application.py#L1717) | 80632 |
| [`ModernE3MUGui._update_run_availability`](09_qt_application.py#L1723) | 80638 |
| [`ModernE3MUGui._refresh_unified_controls`](09_qt_application.py#L1759) | 80674 |
| [`ModernE3MUGui._set_l1_symmetry_availability`](09_qt_application.py#L1787) | 80702 |
| [`ModernE3MUGui._describe_l1_architecture`](09_qt_application.py#L1793) | 80708 |
| [`ModernE3MUGui._restore_native_architecture_values`](09_qt_application.py#L1807) | 80722 |
| [`ModernE3MUGui._sync_search_stage`](09_qt_application.py#L1812) | 80727 |
| [`ModernE3MUGui._clear_search_stage_overrides`](09_qt_application.py#L1819) | 80734 |
| [`ModernE3MUGui._search_stage_changed`](09_qt_application.py#L1824) | 80739 |
| [`ModernE3MUGui._architecture_values`](09_qt_application.py#L1830) | 80745 |
| [`ModernE3MUGui._refresh_architecture_state`](09_qt_application.py#L1836) | 80751 |
| [`ModernE3MUGui._tooltip_html`](09_qt_application.py#L1953) | 80868 |
| [`ModernE3MUGui._refresh_tooltips`](09_qt_application.py#L1988) | 80903 |
| [`ModernE3MUGui._selected_dataset_fields`](09_qt_application.py#L2000) | 80915 |
| [`ModernE3MUGui._current_dataset_signature`](09_qt_application.py#L2003) | 80918 |
| [`ModernE3MUGui._start_dataset_scan`](09_qt_application.py#L2006) | 80921 |
| [`ModernE3MUGui._apply_dataset_result`](09_qt_application.py#L2018) | 80933 |
| [`ModernE3MUGui._merged_gui_values`](09_qt_application.py#L2067) | 80982 |
| [`ModernE3MUGui._model_config`](09_qt_application.py#L2074) | 80989 |
| [`ModernE3MUGui._start_parameter_estimate`](09_qt_application.py#L2077) | 80992 |
| [`ModernE3MUGui._apply_estimate_result`](09_qt_application.py#L2103) | 81018 |
| [`ModernE3MUGui._active_socket_ids`](09_qt_application.py#L2120) | 81035 |
| [`ModernE3MUGui._common_train_kwargs`](09_qt_application.py#L2123) | 81038 |
| [`ModernE3MUGui._train_kwargs_for_mode`](09_qt_application.py#L2126) | 81041 |
| [`ModernE3MUGui._validate_paths`](09_qt_application.py#L2130) | 81045 |
| [`ModernE3MUGui._make_train_config`](09_qt_application.py#L2146) | 81061 |
| [`ModernE3MUGui._set_running`](09_qt_application.py#L2166) | 81081 |
| [`ModernE3MUGui._reset_dashboard`](09_qt_application.py#L2199) | 81114 |
| [`ModernE3MUGui._stage_progress_callback`](09_qt_application.py#L2236) | 81151 |
| [`ModernE3MUGui._activate_stage`](09_qt_application.py#L2287) | 81202 |
| [`ModernE3MUGui._selected_analysis_stage`](09_qt_application.py#L2315) | 81230 |
| [`ModernE3MUGui._analysis_histories_for_selection`](09_qt_application.py#L2321) | 81236 |
| [`ModernE3MUGui._available_analysis_metrics`](09_qt_application.py#L2333) | 81248 |
| [`ModernE3MUGui._update_analysis_metric_button`](09_qt_application.py#L2347) | 81262 |
| [`ModernE3MUGui._sync_analysis_metric_menu`](09_qt_application.py#L2366) | 81281 |
| [`ModernE3MUGui._set_all_analysis_metrics`](09_qt_application.py#L2410) | 81325 |
| [`ModernE3MUGui._analysis_metric_toggled`](09_qt_application.py#L2423) | 81338 |
| [`ModernE3MUGui._selected_analysis_metrics`](09_qt_application.py#L2430) | 81345 |
| [`ModernE3MUGui._sync_analysis_epoch_selector`](09_qt_application.py#L2441) | 81356 |
| [`ModernE3MUGui._analysis_replay_epochs`](09_qt_application.py#L2463) | 81378 |
| [`ModernE3MUGui._analysis_replay`](09_qt_application.py#L2473) | 81388 |
| [`ModernE3MUGui._selected_regression_epoch`](09_qt_application.py#L2494) | 81409 |
| [`ModernE3MUGui._analysis_stage_changed`](09_qt_application.py#L2498) | 81413 |
| [`ModernE3MUGui._launch_worker`](09_qt_application.py#L2503) | 81418 |
| [`ModernE3MUGui._start_training`](09_qt_application.py#L2521) | 81436 |
| [`ModernE3MUGui._run_chained`](09_qt_application.py#L2595) | 81510 |
| [`ModernE3MUGui._run_full_chain`](09_qt_application.py#L2657) | 81572 |
| [`ModernE3MUGui._stop_current_run`](09_qt_application.py#L2762) | 81677 |
| [`ModernE3MUGui._active_search_preview`](09_qt_application.py#L2769) | 81684 |
| [`ModernE3MUGui._refresh_search_table`](09_qt_application.py#L2820) | 81735 |
| [`ModernE3MUGui._format_search_domain`](09_qt_application.py#L2874) | 81789 |
| [`ModernE3MUGui._sync_search_space_editor`](09_qt_application.py#L2885) | 81800 |
| [`ModernE3MUGui._search_space_item_changed`](09_qt_application.py#L2905) | 81820 |
| [`ModernE3MUGui._add_search_parameter`](09_qt_application.py#L2917) | 81832 |
| [`ModernE3MUGui._remove_search_parameters`](09_qt_application.py#L2950) | 81865 |
| [`ModernE3MUGui._reset_search_space_editor`](09_qt_application.py#L2971) | 81886 |
| [`ModernE3MUGui._run_auto_search`](09_qt_application.py#L2979) | 81894 |
| [`ModernE3MUGui._architecture_signature`](09_qt_application.py#L3083) | 81998 |
| [`ModernE3MUGui._invalidate_auto_result`](09_qt_application.py#L3092) | 82007 |
| [`ModernE3MUGui._store_auto_result`](09_qt_application.py#L3104) | 82019 |
| [`ModernE3MUGui._apply_auto_best`](09_qt_application.py#L3152) | 82067 |
| [`ModernE3MUGui._handle_worker_event`](09_qt_application.py#L3178) | 82093 |
| [`ModernE3MUGui._consume_search_trial`](09_qt_application.py#L3316) | 82231 |
| [`ModernE3MUGui._consume_search_sensitivity`](09_qt_application.py#L3379) | 82294 |
| [`ModernE3MUGui._consume_search_confirmation`](09_qt_application.py#L3427) | 82342 |
| [`ModernE3MUGui._format_duration`](09_qt_application.py#L3442) | 82357 |
| [`ModernE3MUGui._format_eta`](09_qt_application.py#L3450) | 82365 |
| [`ModernE3MUGui._show_stage_timing`](09_qt_application.py#L3453) | 82368 |
| [`ModernE3MUGui._native_eta_text`](09_qt_application.py#L3466) | 82381 |
| [`ModernE3MUGui._native_progress_text`](09_qt_application.py#L3475) | 82390 |
| [`ModernE3MUGui._append_log`](09_qt_application.py#L3488) | 82403 |
| [`ModernE3MUGui._consume_metrics`](09_qt_application.py#L3493) | 82408 |
| [`ModernE3MUGui._finite_history`](09_qt_application.py#L3551) | 82466 |
| [`ModernE3MUGui._style_axis`](09_qt_application.py#L3565) | 82480 |
| [`ModernE3MUGui._latest_regression_image`](09_qt_application.py#L3576) | 82491 |
| [`ModernE3MUGui._latest_regression_data`](09_qt_application.py#L3614) | 82529 |
| [`ModernE3MUGui._resize_analysis_canvas`](09_qt_application.py#L3646) | 82561 |
| [`ModernE3MUGui._set_analysis_vertical_scroll`](09_qt_application.py#L3659) | 82574 |
| [`ModernE3MUGui._raw_analysis_viewport_size`](09_qt_application.py#L3677) | 82592 |
| [`ModernE3MUGui._analysis_viewport_size`](09_qt_application.py#L3686) | 82601 |
| [`ModernE3MUGui._schedule_analysis_reflow`](09_qt_application.py#L3689) | 82604 |
| [`ModernE3MUGui.eventFilter`](09_qt_application.py#L3699) | 82614 |
| [`ModernE3MUGui._arrange_analysis_bar`](09_qt_application.py#L3715) | 82630 |
| [`ModernE3MUGui.resizeEvent`](09_qt_application.py#L3729) | 82644 |
| [`ModernE3MUGui._render_live_dashboard`](09_qt_application.py#L3736) | 82651 |
| [`ModernE3MUGui._render_live_dashboard_impl`](09_qt_application.py#L3760) | 82675 |
| [`ModernE3MUGui._analysis_panel_grid`](09_qt_application.py#L4268) | 83183 |
| [`ModernE3MUGui._render_error_coverage`](09_qt_application.py#L4275) | 83190 |
| [`ModernE3MUGui._render_optical_spectra`](09_qt_application.py#L4318) | 83233 |
| [`ModernE3MUGui._export_live_dashboard_figure`](09_qt_application.py#L4347) | 83262 |
| [`ModernE3MUGui._save_regression_dashboard_image`](09_qt_application.py#L4451) | 83366 |
| [`ModernE3MUGui._save_live_figure_image`](09_qt_application.py#L4510) | 83425 |
| [`ModernE3MUGui._artifact_dir_for_checkpoint`](09_qt_application.py#L4531) | 83446 |
| [`ModernE3MUGui._open_artifacts`](09_qt_application.py#L4537) | 83452 |
| [`ModernE3MUGui._collect_config`](09_qt_application.py#L4552) | 83467 |
| [`ModernE3MUGui._apply_config`](09_qt_application.py#L4573) | 83488 |
| [`ModernE3MUGui._import_config`](09_qt_application.py#L4668) | 83583 |
| [`ModernE3MUGui._export_config`](09_qt_application.py#L4685) | 83600 |
| [`ModernE3MUGui._save_default`](09_qt_application.py#L4700) | 83615 |
| [`ModernE3MUGui._load_default`](09_qt_application.py#L4712) | 83627 |
| [`ModernE3MUGui._factory_reset`](09_qt_application.py#L4727) | 83642 |
| [`ModernE3MUGui._browse`](09_qt_application.py#L4745) | 83660 |
| [`ModernE3MUGui.closeEvent`](09_qt_application.py#L4770) | 83685 |
| [`run_qt_gui`](09_qt_application.py#L4787) | 83702 |

</details>
