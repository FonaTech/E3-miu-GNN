# Desktop applications and optical archives

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_widgets.py`](01_widgets.py) | 72057–72441 | Desktop controls and model settings |
| [`02_optical_export.py`](02_optical_export.py) | 72442–73223 | Export options and optical reference states |
| [`03_optical_grid.py`](03_optical_grid.py) | 73224–73966 | Momentum grids, optical metadata and import |
| [`04_tk_controls.py`](04_tk_controls.py) | 73967–74267 | Tkinter socket controls |
| [`05_tk_application.py`](05_tk_application.py) | 74268–77046 | Tkinter training and evaluation application |
| [`06_parameters.py`](06_parameters.py) | 77047–78031 | Parameter descriptions and default values |
| [`07_validation.py`](07_validation.py) | 78032–79002 | Numeric bounds, option dependencies and interface validation |
| [`08_qt_controls.py`](08_qt_controls.py) | 79003–79513 | PyQt6 controls and dynamic socket panels |
| [`09_qt_application.py`](09_qt_application.py) | 79514–84314 | PyQt6 training, monitoring and evaluation application |

## Desktop controls and model settings

<details>
<summary>Definitions in 01_widgets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_rounded_polygon_points`](01_widgets.py#L3) | 72059 |
| [`_MacaronButton`](01_widgets.py#L23) | 72079 |
| [`_MacaronButton.__init__`](01_widgets.py#L26) | 72082 |
| [`_MacaronButton.set_selected`](01_widgets.py#L73) | 72129 |
| [`_MacaronButton.set_enabled`](01_widgets.py#L77) | 72133 |
| [`_MacaronButton._current_fill`](01_widgets.py#L83) | 72139 |
| [`_MacaronButton._redraw`](01_widgets.py#L88) | 72144 |
| [`_MacaronButton._on_enter`](01_widgets.py#L112) | 72168 |
| [`_MacaronButton._on_leave`](01_widgets.py#L118) | 72174 |
| [`_MacaronButton._invoke`](01_widgets.py#L122) | 72178 |
| [`_MacaronToggle`](01_widgets.py#L127) | 72183 |
| [`_MacaronToggle.__init__`](01_widgets.py#L130) | 72186 |
| [`_MacaronToggle._toggle`](01_widgets.py#L136) | 72192 |
| [`_MacaronToggle._sync`](01_widgets.py#L139) | 72195 |
| [`_RoundedCard`](01_widgets.py#L143) | 72199 |
| [`_RoundedCard.__init__`](01_widgets.py#L146) | 72202 |
| [`_RoundedCard._on_body_configure`](01_widgets.py#L180) | 72236 |
| [`_RoundedCard._on_configure`](01_widgets.py#L187) | 72243 |
| [`_optical_control_groups`](01_widgets.py#L246) | 72302 |
| [`_gui_socket_control_enabled`](01_widgets.py#L259) | 72315 |
| [`_optical_ui_hint`](01_widgets.py#L271) | 72327 |
| [`_desktop_model`](01_widgets.py#L282) | 72338 |
| [`_desktop_train_kwargs`](01_widgets.py#L308) | 72364 |
| [`_desktop_export`](01_widgets.py#L351) | 72407 |
| [`_module_views`](01_widgets.py#L371) | 72427 |
| [`_review_text`](01_widgets.py#L379) | 72435 |

</details>

## Export options and optical reference states

<details>
<summary>Definitions in 02_optical_export.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_export_defaults`](02_optical_export.py#L45) | 72486 |
| [`_optical_export_inactive`](02_optical_export.py#L59) | 72500 |
| [`_optical_export_arguments`](02_optical_export.py#L72) | 72513 |
| [`_prep_widget_caption`](02_optical_export.py#L177) | 72618 |
| [`_prepare_optics_parser`](02_optical_export.py#L208) | 72649 |
| [`_vertex_advice`](02_optical_export.py#L221) | 72662 |
| [`_preparation_advice`](02_optical_export.py#L228) | 72669 |
| [`_preparation_hint`](02_optical_export.py#L237) | 72678 |
| [`_prepare_optics_inactive`](02_optical_export.py#L259) | 72700 |
| [`_prepare_optics_options`](02_optical_export.py#L269) | 72710 |
| [`_velocity_grid_hash`](02_optical_export.py#L313) | 72754 |
| [`optical_velocity_fingerprint`](02_optical_export.py#L340) | 72781 |
| [`_orbital_hermitian`](02_optical_export.py#L345) | 72786 |
| [`_orbital_metric_dot`](02_optical_export.py#L353) | 72794 |
| [`_orbital_layout`](02_optical_export.py#L357) | 72798 |
| [`OpticalOrbitalStep`](02_optical_export.py#L370) | 72811 |
| [`OpticalOrbitalStep.solve`](02_optical_export.py#L389) | 72830 |
| [`OpticalOrbitalStep.converge`](02_optical_export.py#L450) | 72891 |
| [`OpticalOrbitalStep._defect_bounds`](02_optical_export.py#L497) | 72938 |
| [`OpticalOrbitalStep._finish_defect`](02_optical_export.py#L505) | 72946 |
| [`OpticalOrbitalStep.diagnostics`](02_optical_export.py#L514) | 72955 |
| [`OpticalOrbitalStep._validate`](02_optical_export.py#L521) | 72962 |
| [`OpticalOrbitalStep._residuals`](02_optical_export.py#L526) | 72967 |
| [`OpticalOrbitalStep.write`](02_optical_export.py#L544) | 72985 |
| [`OpticalOrbitalStep._seal`](02_optical_export.py#L589) | 73030 |
| [`OpticalOrbitalStep._read`](02_optical_export.py#L600) | 73041 |
| [`_correction_digest`](02_optical_export.py#L637) | 73078 |
| [`_optical_correction_origin`](02_optical_export.py#L641) | 73082 |
| [`_optical_operator_update`](02_optical_export.py#L646) | 73087 |
| [`_optical_operator_grid`](02_optical_export.py#L702) | 73143 |
| [`_optical_dc_diagnostic`](02_optical_export.py#L764) | 73205 |
| [`_ipa_checked_edges`](02_optical_export.py#L775) | 73216 |

</details>

## Momentum grids, optical metadata and import

<details>
<summary>Definitions in 03_optical_grid.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_LocalizedOpticalGrid`](03_optical_grid.py#L3) | 73226 |
| [`_LocalizedOpticalGrid.__init__`](03_optical_grid.py#L13) | 73236 |
| [`_LocalizedOpticalGrid._planes`](03_optical_grid.py#L69) | 73292 |
| [`_LocalizedOpticalGrid._jets`](03_optical_grid.py#L89) | 73312 |
| [`_LocalizedOpticalGrid.frames`](03_optical_grid.py#L123) | 73346 |
| [`_LocalizedOpticalGrid.prepare`](03_optical_grid.py#L137) | 73360 |
| [`_compile_velocity_row`](03_optical_grid.py#L170) | 73393 |
| [`_prepare_optical_inputs`](03_optical_grid.py#L235) | 73458 |
| [`_OpticalExportJob`](03_optical_grid.py#L369) | 73592 |
| [`_OpticalExportJob.__init__`](03_optical_grid.py#L371) | 73594 |
| [`_OpticalExportJob.poll`](03_optical_grid.py#L381) | 73604 |
| [`_optical_input_summary`](03_optical_grid.py#L397) | 73620 |
| [`_refresh_ipa_status`](03_optical_grid.py#L417) | 73640 |
| [`_close_optical_form`](03_optical_grid.py#L436) | 73659 |
| [`_prep_toggle`](03_optical_grid.py#L449) | 73672 |
| [`_optical_dialog_spec`](03_optical_grid.py#L456) | 73679 |
| [`_run_optical_export`](03_optical_grid.py#L480) | 73703 |
| [`_desktop_training_fields`](03_optical_grid.py#L533) | 73756 |
| [`_desktop_advanced_fields`](03_optical_grid.py#L547) | 73770 |
| [`_desktop_joint_fields`](03_optical_grid.py#L571) | 73794 |
| [`_tk_form`](03_optical_grid.py#L582) | 73805 |
| [`_desktop_dataset_signature`](03_optical_grid.py#L587) | 73810 |
| [`_scan_training_data`](03_optical_grid.py#L611) | 73834 |
| [`_desktop_scan`](03_optical_grid.py#L631) | 73854 |
| [`_desktop_modes`](03_optical_grid.py#L642) | 73865 |
| [`_desktop_coverage`](03_optical_grid.py#L658) | 73881 |
| [`_desktop_review`](03_optical_grid.py#L674) | 73897 |
| [`_desktop_stage`](03_optical_grid.py#L725) | 73948 |
| [`_analysis_idle_figure`](03_optical_grid.py#L732) | 73955 |

</details>

## Tkinter socket controls

<details>
<summary>Definitions in 04_tk_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`TkDynamicSocketPanel`](04_tk_controls.py#L3) | 73969 |
| [`TkDynamicSocketPanel.__init__`](04_tk_controls.py#L12) | 73978 |
| [`TkDynamicSocketPanel.show_modules`](04_tk_controls.py#L31) | 73997 |
| [`TkDynamicSocketPanel._build_ui`](04_tk_controls.py#L47) | 74013 |
| [`TkDynamicSocketPanel._build_socket_card`](04_tk_controls.py#L82) | 74048 |
| [`TkDynamicSocketPanel._build_control`](04_tk_controls.py#L165) | 74131 |
| [`TkDynamicSocketPanel._notify`](04_tk_controls.py#L196) | 74162 |
| [`TkDynamicSocketPanel._on_socket_toggled`](04_tk_controls.py#L200) | 74166 |
| [`TkDynamicSocketPanel._on_weight_changed`](04_tk_controls.py#L206) | 74172 |
| [`TkDynamicSocketPanel.apply_states`](04_tk_controls.py#L216) | 74182 |
| [`TkDynamicSocketPanel.collect_socket_state`](04_tk_controls.py#L263) | 74229 |
| [`TkDynamicSocketPanel.apply_socket_state`](04_tk_controls.py#L274) | 74240 |
| [`TkDynamicSocketPanel.socket_ids`](04_tk_controls.py#L297) | 74263 |
| [`TkDynamicSocketPanel.field_keys`](04_tk_controls.py#L300) | 74266 |

</details>

## Tkinter training and evaluation application

<details>
<summary>Definitions in 05_tk_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`App`](05_tk_application.py#L3) | 74270 |
| [`App.__init__`](05_tk_application.py#L5) | 74272 |
| [`App._iter_config_vars`](05_tk_application.py#L228) | 74495 |
| [`App._json_safe`](05_tk_application.py#L234) | 74501 |
| [`App._collect_config`](05_tk_application.py#L243) | 74510 |
| [`App._apply_config`](05_tk_application.py#L270) | 74537 |
| [`App._save_config_to_file`](05_tk_application.py#L355) | 74622 |
| [`App._load_config_from_file`](05_tk_application.py#L361) | 74628 |
| [`App._maybe_load_default_config`](05_tk_application.py#L368) | 74635 |
| [`App._import_config`](05_tk_application.py#L378) | 74645 |
| [`App._export_config`](05_tk_application.py#L389) | 74656 |
| [`App._save_default_config`](05_tk_application.py#L399) | 74666 |
| [`App._reset_factory_config`](05_tk_application.py#L406) | 74673 |
| [`App._configure_modern_theme`](05_tk_application.py#L413) | 74680 |
| [`App._artifact_dir_for_checkpoint`](05_tk_application.py#L493) | 74760 |
| [`App._make_scrollable`](05_tk_application.py#L499) | 74766 |
| [`App._make_page_scroll`](05_tk_application.py#L528) | 74795 |
| [`App._make_settings_card`](05_tk_application.py#L556) | 74823 |
| [`App._make_labeled_field`](05_tk_application.py#L591) | 74858 |
| [`App._build_field_grid`](05_tk_application.py#L621) | 74888 |
| [`App._browse_for_variable`](05_tk_application.py#L643) | 74910 |
| [`App._build_file_field_grid`](05_tk_application.py#L658) | 74925 |
| [`App._build_toggle_grid`](05_tk_application.py#L702) | 74969 |
| [`App._install_dataset_capability_traces`](05_tk_application.py#L736) | 75003 |
| [`App._toggle_inputs`](05_tk_application.py#L742) | 75009 |
| [`App._on_dataset_selection_changed`](05_tk_application.py#L751) | 75018 |
| [`App._install_model_parameter_traces`](05_tk_application.py#L764) | 75031 |
| [`App._schedule_model_parameter_estimate`](05_tk_application.py#L788) | 75055 |
| [`App._start_model_parameter_estimate`](05_tk_application.py#L798) | 75065 |
| [`App._human_parameter_count`](05_tk_application.py#L841) | 75108 |
| [`App._apply_model_parameter_estimate`](05_tk_application.py#L849) | 75116 |
| [`App._schedule_dataset_capability_scan`](05_tk_application.py#L867) | 75134 |
| [`App._selected_dataset_fields`](05_tk_application.py#L883) | 75150 |
| [`App._current_dataset_signature`](05_tk_application.py#L886) | 75153 |
| [`App._start_dataset_capability_scan`](05_tk_application.py#L889) | 75156 |
| [`App._apply_dataset_capability`](05_tk_application.py#L906) | 75173 |
| [`App._tk_gui_variable`](05_tk_application.py#L1003) | 75270 |
| [`App._tk_page_values`](05_tk_application.py#L1006) | 75273 |
| [`App._merged_gui_values`](05_tk_application.py#L1016) | 75283 |
| [`App._install_socket_traces`](05_tk_application.py#L1021) | 75288 |
| [`App._tk_main_field_changed`](05_tk_application.py#L1030) | 75297 |
| [`App._sync_tk_socket_flags`](05_tk_application.py#L1064) | 75331 |
| [`App._on_socket_panel_changed`](05_tk_application.py#L1072) | 75339 |
| [`App._refresh_tk_parameter_state`](05_tk_application.py#L1094) | 75361 |
| [`App._open_optical`](05_tk_application.py#L1137) | 75404 |
| [`App._review_run`](05_tk_application.py#L1144) | 75411 |
| [`App._show_settings_page`](05_tk_application.py#L1168) | 75435 |
| [`App._predict_spectra`](05_tk_application.py#L1175) | 75442 |
| [`App._build_ui`](05_tk_application.py#L1284) | 75551 |
| [`App._build_dashboard`](05_tk_application.py#L1706) | 75973 |
| [`App._finite_history_values`](05_tk_application.py#L1881) | 76148 |
| [`App._style_live_axis`](05_tk_application.py#L1895) | 76162 |
| [`App._render_live_dashboard`](05_tk_application.py#L1906) | 76173 |
| [`App._latest_regression_image`](05_tk_application.py#L2066) | 76333 |
| [`App._reset_live_dashboard`](05_tk_application.py#L2074) | 76341 |
| [`App._consume_metric_event`](05_tk_application.py#L2084) | 76351 |
| [`App._set_training_running`](05_tk_application.py#L2099) | 76366 |
| [`App._fmt_eta`](05_tk_application.py#L2116) | 76383 |
| [`App._stop_fn`](05_tk_application.py#L2125) | 76392 |
| [`App._open_artifacts`](05_tk_application.py#L2129) | 76396 |
| [`App._build_gui_model_config`](05_tk_application.py#L2144) | 76411 |
| [`App._gui_common_train_kwargs`](05_tk_application.py#L2147) | 76414 |
| [`App._tk_active_socket_ids`](05_tk_application.py#L2150) | 76417 |
| [`App._gui_train_kwargs_for_mode`](05_tk_application.py#L2153) | 76420 |
| [`App._validate_gui_data_paths`](05_tk_application.py#L2157) | 76424 |
| [`App._start`](05_tk_application.py#L2175) | 76442 |
| [`App._run_chained`](05_tk_application.py#L2220) | 76487 |
| [`App._run_full_chain`](05_tk_application.py#L2263) | 76530 |
| [`App._reset_auto_tree`](05_tk_application.py#L2441) | 76708 |
| [`App._auto_excluded_params`](05_tk_application.py#L2467) | 76734 |
| [`App._apply_auto_params`](05_tk_application.py#L2481) | 76748 |
| [`App._store_auto_best`](05_tk_application.py#L2498) | 76765 |
| [`App._apply_saved_auto_best`](05_tk_application.py#L2522) | 76789 |
| [`App._run_auto_search`](05_tk_application.py#L2543) | 76810 |
| [`App._pump`](05_tk_application.py#L2650) | 76917 |

</details>

## Parameter descriptions and default values

<details>
<summary>Definitions in 06_parameters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ParameterInfo`](06_parameters.py#L11) | 77057 |
| [`_p`](06_parameters.py#L20) | 77066 |

</details>

## Numeric bounds, option dependencies and interface validation

<details>
<summary>Definitions in 07_validation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`GUINumericRule`](07_validation.py#L154) | 78185 |
| [`_int_rule`](07_validation.py#L164) | 78195 |
| [`_float_rule`](07_validation.py#L170) | 78201 |
| [`_parse_gui_numeric_value`](07_validation.py#L315) | 78346 |
| [`_elastic_gui_options`](07_validation.py#L530) | 78561 |
| [`_gui_huber_status`](07_validation.py#L559) | 78590 |
| [`_gui_optics_poles`](07_validation.py#L566) | 78597 |
| [`_human_count`](07_validation.py#L664) | 78695 |
| [`_SignalBus`](07_validation.py#L673) | 78704 |
| [`ModernSwitch`](07_validation.py#L680) | 78711 |
| [`ModernSwitch.__init__`](07_validation.py#L683) | 78714 |
| [`ModernSwitch.position`](07_validation.py#L695) | 78726 |
| [`ModernSwitch.position`](07_validation.py#L699) | 78730 |
| [`ModernSwitch._animate`](07_validation.py#L703) | 78734 |
| [`ModernSwitch.setChecked`](07_validation.py#L709) | 78740 |
| [`ModernSwitch.paintEvent`](07_validation.py#L714) | 78745 |
| [`ToggleTile`](07_validation.py#L735) | 78766 |
| [`ToggleTile.__init__`](07_validation.py#L740) | 78771 |
| [`ToggleTile.mouseReleaseEvent`](07_validation.py#L771) | 78802 |
| [`ToggleTile.isChecked`](07_validation.py#L776) | 78807 |
| [`ToggleTile.setChecked`](07_validation.py#L779) | 78810 |
| [`ToggleTile.setEnabled`](07_validation.py#L782) | 78813 |
| [`ToggleTile.isEnabled`](07_validation.py#L791) | 78822 |
| [`ToggleTile.set_status`](07_validation.py#L794) | 78825 |
| [`Card`](07_validation.py#L809) | 78840 |
| [`Card.__init__`](07_validation.py#L811) | 78842 |
| [`OpaqueToolTip`](07_validation.py#L848) | 78879 |
| [`OpaqueToolTip.__init__`](07_validation.py#L851) | 78882 |
| [`OpaqueToolTip.show_html`](07_validation.py#L875) | 78906 |
| [`ParameterToolTipFilter`](07_validation.py#L890) | 78921 |
| [`ParameterToolTipFilter.__init__`](07_validation.py#L892) | 78923 |
| [`ParameterToolTipFilter.eventFilter`](07_validation.py#L897) | 78928 |
| [`AutoResearchEditorDelegate`](07_validation.py#L926) | 78957 |
| [`AutoResearchEditorDelegate.createEditor`](07_validation.py#L929) | 78960 |
| [`AutoResearchEditorDelegate.setEditorData`](07_validation.py#L951) | 78982 |
| [`AutoResearchEditorDelegate.setModelData`](07_validation.py#L957) | 78988 |
| [`AutoResearchEditorDelegate.updateEditorGeometry`](07_validation.py#L965) | 78996 |

</details>

## PyQt6 controls and dynamic socket panels

<details>
<summary>Definitions in 08_qt_controls.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScrollSafeComboBox`](08_qt_controls.py#L3) | 79005 |
| [`ScrollSafeComboBox.paintEvent`](08_qt_controls.py#L6) | 79008 |
| [`ScrollSafeComboBox.wheelEvent`](08_qt_controls.py#L15) | 79017 |
| [`DynamicSocketPanel`](08_qt_controls.py#L52) | 79054 |
| [`DynamicSocketPanel.__init__`](08_qt_controls.py#L62) | 79064 |
| [`DynamicSocketPanel.show_modules`](08_qt_controls.py#L77) | 79079 |
| [`DynamicSocketPanel._build_ui`](08_qt_controls.py#L90) | 79092 |
| [`DynamicSocketPanel._build_tier`](08_qt_controls.py#L120) | 79122 |
| [`DynamicSocketPanel._build_socket_card`](08_qt_controls.py#L139) | 79141 |
| [`DynamicSocketPanel._make_control`](08_qt_controls.py#L266) | 79268 |
| [`DynamicSocketPanel._on_socket_toggled`](08_qt_controls.py#L331) | 79333 |
| [`DynamicSocketPanel._on_weight_changed`](08_qt_controls.py#L338) | 79340 |
| [`DynamicSocketPanel._on_control_changed`](08_qt_controls.py#L351) | 79353 |
| [`DynamicSocketPanel._on_control_finished`](08_qt_controls.py#L357) | 79359 |
| [`DynamicSocketPanel.apply_states`](08_qt_controls.py#L363) | 79365 |
| [`DynamicSocketPanel.collect_socket_state`](08_qt_controls.py#L444) | 79446 |
| [`DynamicSocketPanel.apply_socket_state`](08_qt_controls.py#L466) | 79468 |
| [`DynamicSocketPanel.socket_ids`](08_qt_controls.py#L505) | 79507 |
| [`DynamicSocketPanel.field_keys`](08_qt_controls.py#L509) | 79511 |

</details>

## PyQt6 training, monitoring and evaluation application

<details>
<summary>Definitions in 09_qt_application.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModernE3MUGui`](09_qt_application.py#L3) | 79516 |
| [`ModernE3MUGui.__init__`](09_qt_application.py#L14) | 79527 |
| [`ModernE3MUGui._apply_global_style`](09_qt_application.py#L124) | 79637 |
| [`ModernE3MUGui._build_ui`](09_qt_application.py#L228) | 79741 |
| [`ModernE3MUGui._build_header`](09_qt_application.py#L247) | 79760 |
| [`ModernE3MUGui._build_settings_panel`](09_qt_application.py#L281) | 79794 |
| [`ModernE3MUGui._build_page`](09_qt_application.py#L332) | 79845 |
| [`ModernE3MUGui._predict_spectra`](09_qt_application.py#L360) | 79873 |
| [`ModernE3MUGui._populate_data_page`](09_qt_application.py#L489) | 80002 |
| [`ModernE3MUGui._open_optical`](09_qt_application.py#L542) | 80055 |
| [`ModernE3MUGui._review_run`](09_qt_application.py#L551) | 80064 |
| [`ModernE3MUGui._on_socket_panel_changed`](09_qt_application.py#L563) | 80076 |
| [`ModernE3MUGui._sync_socket_model_flags`](09_qt_application.py#L588) | 80101 |
| [`ModernE3MUGui._sync_main_socket_field`](09_qt_application.py#L595) | 80108 |
| [`ModernE3MUGui._populate_training_page`](09_qt_application.py#L625) | 80138 |
| [`ModernE3MUGui._populate_losses_page`](09_qt_application.py#L669) | 80182 |
| [`ModernE3MUGui._populate_physics_page`](09_qt_application.py#L683) | 80196 |
| [`ModernE3MUGui._populate_search_page`](09_qt_application.py#L799) | 80312 |
| [`ModernE3MUGui._build_dashboard`](09_qt_application.py#L947) | 80460 |
| [`ModernE3MUGui._metric_card`](09_qt_application.py#L1170) | 80683 |
| [`ModernE3MUGui._make_file_field`](09_qt_application.py#L1187) | 80700 |
| [`ModernE3MUGui._add_field_grid`](09_qt_application.py#L1208) | 80721 |
| [`ModernE3MUGui._make_line_edit`](09_qt_application.py#L1239) | 80752 |
| [`ModernE3MUGui._make_combo`](09_qt_application.py#L1261) | 80774 |
| [`ModernE3MUGui._make_toggle_tile`](09_qt_application.py#L1269) | 80782 |
| [`ModernE3MUGui._set_tooltip_targets`](09_qt_application.py#L1277) | 80790 |
| [`ModernE3MUGui.value`](09_qt_application.py#L1283) | 80796 |
| [`ModernE3MUGui.set_value`](09_qt_application.py#L1293) | 80806 |
| [`ModernE3MUGui._set_selected_training_mode`](09_qt_application.py#L1355) | 80868 |
| [`ModernE3MUGui._start_selected_training`](09_qt_application.py#L1378) | 80891 |
| [`ModernE3MUGui._update_streaming_mode_button`](09_qt_application.py#L1389) | 80902 |
| [`ModernE3MUGui._streaming_mode_toggled`](09_qt_application.py#L1400) | 80913 |
| [`ModernE3MUGui._streaming_setting_toggled`](09_qt_application.py#L1405) | 80918 |
| [`ModernE3MUGui._enforce_spin_cutoff_bound`](09_qt_application.py#L1413) | 80926 |
| [`ModernE3MUGui._cutoff_editing_finished`](09_qt_application.py#L1430) | 80943 |
| [`ModernE3MUGui.current_values`](09_qt_application.py#L1437) | 80950 |
| [`ModernE3MUGui._update_thread_policy_label`](09_qt_application.py#L1440) | 80953 |
| [`ModernE3MUGui._connect_reactivity`](09_qt_application.py#L1467) | 80980 |
| [`ModernE3MUGui._parameter_changed`](09_qt_application.py#L1485) | 80998 |
| [`ModernE3MUGui._numeric_validation_errors`](09_qt_application.py#L1565) | 81078 |
| [`ModernE3MUGui._update_numeric_control_state`](09_qt_application.py#L1599) | 81112 |
| [`ModernE3MUGui._validate_numeric_preflight`](09_qt_application.py#L1615) | 81128 |
| [`ModernE3MUGui._architecture_changed`](09_qt_application.py#L1636) | 81149 |
| [`ModernE3MUGui._schedule_dataset_scan`](09_qt_application.py#L1658) | 81171 |
| [`ModernE3MUGui._dataset_selection_changed`](09_qt_application.py#L1678) | 81191 |
| [`ModernE3MUGui._refresh_stage_epochs`](09_qt_application.py#L1700) | 81213 |
| [`ModernE3MUGui._mode_availability`](09_qt_application.py#L1713) | 81226 |
| [`ModernE3MUGui._resolved_training_mode`](09_qt_application.py#L1716) | 81229 |
| [`ModernE3MUGui._update_run_availability`](09_qt_application.py#L1722) | 81235 |
| [`ModernE3MUGui._refresh_unified_controls`](09_qt_application.py#L1758) | 81271 |
| [`ModernE3MUGui._set_l1_symmetry_availability`](09_qt_application.py#L1786) | 81299 |
| [`ModernE3MUGui._describe_l1_architecture`](09_qt_application.py#L1792) | 81305 |
| [`ModernE3MUGui._restore_native_architecture_values`](09_qt_application.py#L1806) | 81319 |
| [`ModernE3MUGui._sync_search_stage`](09_qt_application.py#L1811) | 81324 |
| [`ModernE3MUGui._clear_search_stage_overrides`](09_qt_application.py#L1818) | 81331 |
| [`ModernE3MUGui._search_stage_changed`](09_qt_application.py#L1823) | 81336 |
| [`ModernE3MUGui._architecture_values`](09_qt_application.py#L1829) | 81342 |
| [`ModernE3MUGui._refresh_architecture_state`](09_qt_application.py#L1835) | 81348 |
| [`ModernE3MUGui._tooltip_html`](09_qt_application.py#L1952) | 81465 |
| [`ModernE3MUGui._refresh_tooltips`](09_qt_application.py#L1987) | 81500 |
| [`ModernE3MUGui._selected_dataset_fields`](09_qt_application.py#L1999) | 81512 |
| [`ModernE3MUGui._current_dataset_signature`](09_qt_application.py#L2002) | 81515 |
| [`ModernE3MUGui._start_dataset_scan`](09_qt_application.py#L2005) | 81518 |
| [`ModernE3MUGui._apply_dataset_result`](09_qt_application.py#L2017) | 81530 |
| [`ModernE3MUGui._merged_gui_values`](09_qt_application.py#L2066) | 81579 |
| [`ModernE3MUGui._model_config`](09_qt_application.py#L2073) | 81586 |
| [`ModernE3MUGui._start_parameter_estimate`](09_qt_application.py#L2076) | 81589 |
| [`ModernE3MUGui._apply_estimate_result`](09_qt_application.py#L2102) | 81615 |
| [`ModernE3MUGui._active_socket_ids`](09_qt_application.py#L2119) | 81632 |
| [`ModernE3MUGui._common_train_kwargs`](09_qt_application.py#L2122) | 81635 |
| [`ModernE3MUGui._train_kwargs_for_mode`](09_qt_application.py#L2125) | 81638 |
| [`ModernE3MUGui._validate_paths`](09_qt_application.py#L2129) | 81642 |
| [`ModernE3MUGui._make_train_config`](09_qt_application.py#L2145) | 81658 |
| [`ModernE3MUGui._set_running`](09_qt_application.py#L2165) | 81678 |
| [`ModernE3MUGui._reset_dashboard`](09_qt_application.py#L2198) | 81711 |
| [`ModernE3MUGui._stage_progress_callback`](09_qt_application.py#L2235) | 81748 |
| [`ModernE3MUGui._activate_stage`](09_qt_application.py#L2286) | 81799 |
| [`ModernE3MUGui._selected_analysis_stage`](09_qt_application.py#L2314) | 81827 |
| [`ModernE3MUGui._analysis_histories_for_selection`](09_qt_application.py#L2320) | 81833 |
| [`ModernE3MUGui._available_analysis_metrics`](09_qt_application.py#L2332) | 81845 |
| [`ModernE3MUGui._update_analysis_metric_button`](09_qt_application.py#L2346) | 81859 |
| [`ModernE3MUGui._sync_analysis_metric_menu`](09_qt_application.py#L2365) | 81878 |
| [`ModernE3MUGui._set_all_analysis_metrics`](09_qt_application.py#L2409) | 81922 |
| [`ModernE3MUGui._analysis_metric_toggled`](09_qt_application.py#L2422) | 81935 |
| [`ModernE3MUGui._selected_analysis_metrics`](09_qt_application.py#L2429) | 81942 |
| [`ModernE3MUGui._sync_analysis_epoch_selector`](09_qt_application.py#L2440) | 81953 |
| [`ModernE3MUGui._analysis_replay_epochs`](09_qt_application.py#L2462) | 81975 |
| [`ModernE3MUGui._analysis_replay`](09_qt_application.py#L2472) | 81985 |
| [`ModernE3MUGui._selected_regression_epoch`](09_qt_application.py#L2493) | 82006 |
| [`ModernE3MUGui._analysis_stage_changed`](09_qt_application.py#L2497) | 82010 |
| [`ModernE3MUGui._launch_worker`](09_qt_application.py#L2502) | 82015 |
| [`ModernE3MUGui._start_training`](09_qt_application.py#L2520) | 82033 |
| [`ModernE3MUGui._run_chained`](09_qt_application.py#L2594) | 82107 |
| [`ModernE3MUGui._run_full_chain`](09_qt_application.py#L2656) | 82169 |
| [`ModernE3MUGui._stop_current_run`](09_qt_application.py#L2761) | 82274 |
| [`ModernE3MUGui._active_search_preview`](09_qt_application.py#L2768) | 82281 |
| [`ModernE3MUGui._refresh_search_table`](09_qt_application.py#L2819) | 82332 |
| [`ModernE3MUGui._format_search_domain`](09_qt_application.py#L2873) | 82386 |
| [`ModernE3MUGui._sync_search_space_editor`](09_qt_application.py#L2884) | 82397 |
| [`ModernE3MUGui._search_space_item_changed`](09_qt_application.py#L2904) | 82417 |
| [`ModernE3MUGui._add_search_parameter`](09_qt_application.py#L2916) | 82429 |
| [`ModernE3MUGui._remove_search_parameters`](09_qt_application.py#L2949) | 82462 |
| [`ModernE3MUGui._reset_search_space_editor`](09_qt_application.py#L2970) | 82483 |
| [`ModernE3MUGui._run_auto_search`](09_qt_application.py#L2978) | 82491 |
| [`ModernE3MUGui._architecture_signature`](09_qt_application.py#L3082) | 82595 |
| [`ModernE3MUGui._invalidate_auto_result`](09_qt_application.py#L3091) | 82604 |
| [`ModernE3MUGui._store_auto_result`](09_qt_application.py#L3103) | 82616 |
| [`ModernE3MUGui._apply_auto_best`](09_qt_application.py#L3151) | 82664 |
| [`ModernE3MUGui._handle_worker_event`](09_qt_application.py#L3177) | 82690 |
| [`ModernE3MUGui._consume_search_trial`](09_qt_application.py#L3315) | 82828 |
| [`ModernE3MUGui._consume_search_sensitivity`](09_qt_application.py#L3378) | 82891 |
| [`ModernE3MUGui._consume_search_confirmation`](09_qt_application.py#L3426) | 82939 |
| [`ModernE3MUGui._format_duration`](09_qt_application.py#L3441) | 82954 |
| [`ModernE3MUGui._format_eta`](09_qt_application.py#L3449) | 82962 |
| [`ModernE3MUGui._show_stage_timing`](09_qt_application.py#L3452) | 82965 |
| [`ModernE3MUGui._native_eta_text`](09_qt_application.py#L3465) | 82978 |
| [`ModernE3MUGui._native_progress_text`](09_qt_application.py#L3474) | 82987 |
| [`ModernE3MUGui._append_log`](09_qt_application.py#L3487) | 83000 |
| [`ModernE3MUGui._consume_metrics`](09_qt_application.py#L3492) | 83005 |
| [`ModernE3MUGui._finite_history`](09_qt_application.py#L3550) | 83063 |
| [`ModernE3MUGui._style_axis`](09_qt_application.py#L3564) | 83077 |
| [`ModernE3MUGui._latest_regression_image`](09_qt_application.py#L3575) | 83088 |
| [`ModernE3MUGui._latest_regression_data`](09_qt_application.py#L3613) | 83126 |
| [`ModernE3MUGui._resize_analysis_canvas`](09_qt_application.py#L3645) | 83158 |
| [`ModernE3MUGui._set_analysis_vertical_scroll`](09_qt_application.py#L3658) | 83171 |
| [`ModernE3MUGui._raw_analysis_viewport_size`](09_qt_application.py#L3676) | 83189 |
| [`ModernE3MUGui._analysis_viewport_size`](09_qt_application.py#L3685) | 83198 |
| [`ModernE3MUGui._schedule_analysis_reflow`](09_qt_application.py#L3688) | 83201 |
| [`ModernE3MUGui.eventFilter`](09_qt_application.py#L3698) | 83211 |
| [`ModernE3MUGui._arrange_analysis_bar`](09_qt_application.py#L3714) | 83227 |
| [`ModernE3MUGui.resizeEvent`](09_qt_application.py#L3728) | 83241 |
| [`ModernE3MUGui._render_live_dashboard`](09_qt_application.py#L3735) | 83248 |
| [`ModernE3MUGui._render_live_dashboard_impl`](09_qt_application.py#L3759) | 83272 |
| [`ModernE3MUGui._analysis_panel_grid`](09_qt_application.py#L4267) | 83780 |
| [`ModernE3MUGui._render_error_coverage`](09_qt_application.py#L4274) | 83787 |
| [`ModernE3MUGui._render_optical_spectra`](09_qt_application.py#L4317) | 83830 |
| [`ModernE3MUGui._export_live_dashboard_figure`](09_qt_application.py#L4346) | 83859 |
| [`ModernE3MUGui._save_regression_dashboard_image`](09_qt_application.py#L4450) | 83963 |
| [`ModernE3MUGui._save_live_figure_image`](09_qt_application.py#L4509) | 84022 |
| [`ModernE3MUGui._artifact_dir_for_checkpoint`](09_qt_application.py#L4530) | 84043 |
| [`ModernE3MUGui._open_artifacts`](09_qt_application.py#L4536) | 84049 |
| [`ModernE3MUGui._collect_config`](09_qt_application.py#L4551) | 84064 |
| [`ModernE3MUGui._apply_config`](09_qt_application.py#L4572) | 84085 |
| [`ModernE3MUGui._import_config`](09_qt_application.py#L4667) | 84180 |
| [`ModernE3MUGui._export_config`](09_qt_application.py#L4684) | 84197 |
| [`ModernE3MUGui._save_default`](09_qt_application.py#L4699) | 84212 |
| [`ModernE3MUGui._load_default`](09_qt_application.py#L4711) | 84224 |
| [`ModernE3MUGui._factory_reset`](09_qt_application.py#L4726) | 84239 |
| [`ModernE3MUGui._browse`](09_qt_application.py#L4744) | 84257 |
| [`ModernE3MUGui.closeEvent`](09_qt_application.py#L4769) | 84282 |
| [`run_qt_gui`](09_qt_application.py#L4786) | 84299 |

</details>
