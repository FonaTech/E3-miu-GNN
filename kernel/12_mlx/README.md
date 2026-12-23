# Apple MLX execution and portable export

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_runtime.py`](01_runtime.py) | 45572–46222 | MLX availability, device capabilities and numerical primitives |
| [`02_linear_algebra.py`](02_linear_algebra.py) | 46223–46871 | Curvature, array indexing and differentiable linear algebra |
| [`03_graph_inputs.py`](03_graph_inputs.py) | 46872–47571 | Atomic graphs, spin pairs and static model specifications |
| [`04_propagation.py`](04_propagation.py) | 47572–48102 | MLX message passing and local energy evaluation |
| [`05_electrostatics.py`](05_electrostatics.py) | 48103–48799 | Periodic images, electrostatic solvers and spin conditioning |
| [`06_response.py`](06_response.py) | 48800–49322 | Elastic, optical and spectral observables |
| [`07_energy.py`](07_energy.py) | 49323–49839 | Coupled energy terms, augmented inputs and dispersion |
| [`08_evaluation.py`](08_evaluation.py) | 49840–50267 | Evaluation of observables and their derivatives |
| [`09_pullback.py`](09_pullback.py) | 50268–50526 | Vector–Jacobian products and the PyTorch gradient interface |
| [`10_engine.py`](10_engine.py) | 50527–51283 | Engine binding, execution and parameter synchronization |
| [`11_torchscript.py`](11_torchscript.py) | 51284–51708 | TorchScript ground-state blocks and SevenNet export |

## MLX availability, device capabilities and numerical primitives

<details>
<summary>Definitions in 01_runtime.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_import`](01_runtime.py#L23) | 45594 |
| [`_MLXCustomFunction`](01_runtime.py#L54) | 45625 |
| [`_MLXCustomFunction.__init__`](01_runtime.py#L57) | 45628 |
| [`_MLXCustomFunction.vmap`](01_runtime.py#L66) | 45637 |
| [`_MLXCustomFunction.jvp`](01_runtime.py#L71) | 45642 |
| [`_MLXCustomFunction.vjp`](01_runtime.py#L76) | 45647 |
| [`_MLXCustomFunction.__call__`](01_runtime.py#L81) | 45652 |
| [`_mlx_custom_function`](01_runtime.py#L94) | 45665 |
| [`_mlx_reaction_inverse`](01_runtime.py#L99) | 45670 |
| [`_mlx_reaction_inverse_vjp`](01_runtime.py#L104) | 45675 |
| [`_mlx_ipa_cauchy`](01_runtime.py#L110) | 45681 |
| [`_mlx_ipa_cauchy_vjp`](01_runtime.py#L115) | 45686 |
| [`_mlx_guarded_epc_frame`](01_runtime.py#L121) | 45692 |
| [`_mlx_guarded_epc_frame_vjp`](01_runtime.py#L127) | 45698 |
| [`_mlx_real_epc_frame`](01_runtime.py#L137) | 45708 |
| [`_mlx_band_eigh`](01_runtime.py#L147) | 45718 |
| [`_mlx_band_eigh_vjp`](01_runtime.py#L152) | 45723 |
| [`_mlx_orthogonal_eigh`](01_runtime.py#L160) | 45731 |
| [`_mlx_orthogonal_eigh_vjp`](01_runtime.py#L165) | 45736 |
| [`_mlx_band_trace_frame`](01_runtime.py#L175) | 45746 |
| [`_mlx_trace_factor`](01_runtime.py#L188) | 45759 |
| [`_mlx_band_trace_adjoint`](01_runtime.py#L212) | 45783 |
| [`_mlx_trace_density`](01_runtime.py#L227) | 45798 |
| [`_mlx_band_trace`](01_runtime.py#L248) | 45819 |
| [`_mlx_band_trace_vjp`](01_runtime.py#L253) | 45824 |
| [`_mlx_orthogonal_trace`](01_runtime.py#L260) | 45831 |
| [`_mlx_orthogonal_trace_vjp`](01_runtime.py#L265) | 45836 |
| [`_mlx_replay_trace`](01_runtime.py#L270) | 45841 |
| [`_mlx_replay_trace_vjp`](01_runtime.py#L275) | 45846 |
| [`_mlx_replay_values`](01_runtime.py#L286) | 45857 |
| [`_mlx_replay_values_vjp`](01_runtime.py#L291) | 45862 |
| [`_mlx_replay_eigh`](01_runtime.py#L298) | 45869 |
| [`_mlx_replay_eigh_vjp`](01_runtime.py#L304) | 45875 |
| [`_mlx_epc_replay`](01_runtime.py#L310) | 45881 |
| [`_mlx_epc_replay_vjp`](01_runtime.py#L315) | 45886 |
| [`_mlx_epc_fixed_metric`](01_runtime.py#L323) | 45894 |
| [`_mlx_epc_fixed_metric_vjp`](01_runtime.py#L329) | 45900 |
| [`_mlx_epc_intensity`](01_runtime.py#L335) | 45906 |
| [`_mlx_epc_intensity_vjp`](01_runtime.py#L342) | 45913 |
| [`_mlx_parse_version`](01_runtime.py#L346) | 45917 |
| [`_mlx_quiet_call`](01_runtime.py#L353) | 45924 |
| [`_mlx_device_info`](01_runtime.py#L367) | 45938 |
| [`_mlx_gpu_generation`](01_runtime.py#L380) | 45951 |
| [`MLXCapabilities`](01_runtime.py#L387) | 45958 |
| [`MLXCapabilities.supported`](01_runtime.py#L407) | 45978 |
| [`MLXCapabilities.is_latest_generation`](01_runtime.py#L411) | 45982 |
| [`MLXCapabilities.describe`](01_runtime.py#L414) | 45985 |
| [`_mlx_detect`](01_runtime.py#L422) | 45993 |
| [`_mlx_caps`](01_runtime.py#L461) | 46032 |
| [`_mlx_require`](01_runtime.py#L468) | 46039 |
| [`_mlx_env_flag`](01_runtime.py#L484) | 46055 |
| [`_mlx_configure_memory`](01_runtime.py#L491) | 46062 |
| [`_mlx_clear_cache`](01_runtime.py#L512) | 46083 |
| [`_mlx_matmul_precision`](01_runtime.py#L518) | 46089 |
| [`_mlx_segment_kernel`](01_runtime.py#L571) | 46142 |
| [`_mlx_launch_segment_sum`](01_runtime.py#L589) | 46160 |
| [`_mlx_csr_segment_sum`](01_runtime.py#L607) | 46178 |
| [`_mlx_csr_segment_sum_vjp`](01_runtime.py#L612) | 46183 |
| [`_mlx_csr_expand`](01_runtime.py#L618) | 46189 |
| [`_mlx_csr_expand_vjp`](01_runtime.py#L623) | 46194 |
| [`_mlx_csr_expand_jvp`](01_runtime.py#L631) | 46202 |
| [`_mlx_csr_segment_jvp`](01_runtime.py#L636) | 46207 |
| [`_mlx_uses_kernel`](01_runtime.py#L640) | 46211 |

</details>

## Curvature, array indexing and differentiable linear algebra

<details>
<summary>Definitions in 02_linear_algebra.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_curvature_map`](02_linear_algebra.py#L3) | 46225 |
| [`_MLXSegments`](02_linear_algebra.py#L22) | 46244 |
| [`_MLXSegments.__init__`](02_linear_algebra.py#L27) | 46249 |
| [`_MLXSegments.sum`](02_linear_algebra.py#L34) | 46256 |
| [`_MLXSegments.mean`](02_linear_algebra.py#L51) | 46273 |
| [`_MLXSegments.expand`](02_linear_algebra.py#L57) | 46279 |
| [`_MLXForwardSegments`](02_linear_algebra.py#L67) | 46289 |
| [`_MLXForwardSegments.__init__`](02_linear_algebra.py#L73) | 46295 |
| [`_MLXForwardSegments.sum`](02_linear_algebra.py#L87) | 46309 |
| [`_MLXForwardSegments.mean`](02_linear_algebra.py#L93) | 46315 |
| [`_mlx_ordered_take`](02_linear_algebra.py#L97) | 46319 |
| [`_mlx_owned_take`](02_linear_algebra.py#L142) | 46364 |
| [`_mlx_kernel_self_check`](02_linear_algebra.py#L149) | 46371 |
| [`_mlx_is_f64`](02_linear_algebra.py#L188) | 46410 |
| [`_mlx_first`](02_linear_algebra.py#L192) | 46414 |
| [`_mlx_exp64`](02_linear_algebra.py#L197) | 46419 |
| [`_mlx_exp64_jvp`](02_linear_algebra.py#L205) | 46427 |
| [`_mlx_exp64_vjp`](02_linear_algebra.py#L210) | 46432 |
| [`_mlx_exp`](02_linear_algebra.py#L215) | 46437 |
| [`_mlx_sigmoid`](02_linear_algebra.py#L219) | 46441 |
| [`_mlx_silu`](02_linear_algebra.py#L225) | 46447 |
| [`_mlx_tanh`](02_linear_algebra.py#L231) | 46453 |
| [`_mlx_softplus`](02_linear_algebra.py#L235) | 46457 |
| [`_mlx_tan_half`](02_linear_algebra.py#L240) | 46462 |
| [`_mlx_cos64`](02_linear_algebra.py#L246) | 46468 |
| [`_mlx_sin64`](02_linear_algebra.py#L252) | 46474 |
| [`_mlx_cos64_jvp`](02_linear_algebra.py#L258) | 46480 |
| [`_mlx_sin64_jvp`](02_linear_algebra.py#L263) | 46485 |
| [`_mlx_cos64_vjp`](02_linear_algebra.py#L268) | 46490 |
| [`_mlx_sin64_vjp`](02_linear_algebra.py#L273) | 46495 |
| [`_mlx_cos`](02_linear_algebra.py#L277) | 46499 |
| [`_mlx_sin`](02_linear_algebra.py#L281) | 46503 |
| [`_mlx_clamp`](02_linear_algebra.py#L285) | 46507 |
| [`_mlx_fast_layer_norm`](02_linear_algebra.py#L295) | 46517 |
| [`_mlx_smooth_scalar_bound`](02_linear_algebra.py#L304) | 46526 |
| [`_mlx_smooth_equivariant_bound`](02_linear_algebra.py#L309) | 46531 |
| [`_mlx_xcross`](02_linear_algebra.py#L315) | 46537 |
| [`_mlx_erfc_tail_scale`](02_linear_algebra.py#L346) | 46568 |
| [`_mlx_erf64_value`](02_linear_algebra.py#L352) | 46574 |
| [`_mlx_erf64`](02_linear_algebra.py#L387) | 46609 |
| [`_mlx_erf64_vjp`](02_linear_algebra.py#L392) | 46614 |
| [`_mlx_erf64_jvp`](02_linear_algebra.py#L398) | 46620 |
| [`_mlx_elementwise_map`](02_linear_algebra.py#L403) | 46625 |
| [`_mlx_erf`](02_linear_algebra.py#L420) | 46642 |
| [`_mlx_det3`](02_linear_algebra.py#L424) | 46646 |
| [`_mlx_inv3`](02_linear_algebra.py#L433) | 46655 |
| [`_mlx_cholesky_solve`](02_linear_algebra.py#L450) | 46672 |
| [`_mlx_ionic_quadratic`](02_linear_algebra.py#L459) | 46681 |
| [`_mlx_ionic_quadratic_vjp`](02_linear_algebra.py#L464) | 46686 |
| [`_mlx_ionic_quadratic_jvp`](02_linear_algebra.py#L479) | 46701 |
| [`_mlx_spd_solve`](02_linear_algebra.py#L492) | 46714 |
| [`_mlx_spd_solve_vjp`](02_linear_algebra.py#L498) | 46720 |
| [`_mlx_spd_solve_jvp`](02_linear_algebra.py#L507) | 46729 |
| [`_mlx_spd_columns`](02_linear_algebra.py#L517) | 46739 |
| [`_mlx_spd_columns_vjp`](02_linear_algebra.py#L525) | 46747 |
| [`_mlx_spd_solve_map`](02_linear_algebra.py#L533) | 46755 |
| [`_mlx_gershgorin_upper`](02_linear_algebra.py#L550) | 46772 |
| [`_mlx_numpy_of`](02_linear_algebra.py#L572) | 46794 |
| [`_mlx_array_from_numpy`](02_linear_algebra.py#L585) | 46807 |
| [`_mlx_owned_rows`](02_linear_algebra.py#L589) | 46811 |
| [`_mlx_segments`](02_linear_algebra.py#L598) | 46820 |
| [`_MLXDenseLayout`](02_linear_algebra.py#L612) | 46834 |
| [`_mlx_helmert`](02_linear_algebra.py#L628) | 46850 |
| [`_mlx_torch_helmert`](02_linear_algebra.py#L637) | 46859 |

</details>

## Atomic graphs, spin pairs and static model specifications

<details>
<summary>Definitions in 03_graph_inputs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXGraphInputs`](03_graph_inputs.py#L4) | 46875 |
| [`_mlx_build_inputs`](03_graph_inputs.py#L62) | 46933 |
| [`_mlx_build_spin_candidates`](03_graph_inputs.py#L246) | 47117 |
| [`_mlx_attach_pair_images`](03_graph_inputs.py#L272) | 47143 |
| [`_mlx_torch_center_images`](03_graph_inputs.py#L283) | 47154 |
| [`_mlx_torch_pair_images`](03_graph_inputs.py#L298) | 47169 |
| [`_mlx_build_dense_layout`](03_graph_inputs.py#L324) | 47195 |
| [`_mlx_to_dense`](03_graph_inputs.py#L369) | 47240 |
| [`_mlx_from_dense`](03_graph_inputs.py#L377) | 47248 |
| [`_mlx_linear`](03_graph_inputs.py#L403) | 47274 |
| [`_mlx_mlp`](03_graph_inputs.py#L413) | 47284 |
| [`_mlx_layer_norm`](03_graph_inputs.py#L418) | 47289 |
| [`_mlx_channel_linear`](03_graph_inputs.py#L422) | 47293 |
| [`_MLXCoreSpec`](03_graph_inputs.py#L431) | 47302 |
| [`_MLXModelSpec`](03_graph_inputs.py#L447) | 47318 |
| [`_mlx_core_spec`](03_graph_inputs.py#L535) | 47406 |
| [`_live_band_geometry`](03_graph_inputs.py#L566) | 47437 |
| [`_uses_linear_work`](03_graph_inputs.py#L578) | 47449 |
| [`_mlx_spec_from_torch`](03_graph_inputs.py#L583) | 47454 |

</details>

## MLX message passing and local energy evaluation

<details>
<summary>Definitions in 04_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXCtx`](04_propagation.py#L7) | 47578 |
| [`_mlx_axis_ratio`](04_propagation.py#L22) | 47593 |
| [`_MLXGeometry`](04_propagation.py#L35) | 47606 |
| [`_MLXGeometry.readout_axis`](04_propagation.py#L51) | 47622 |
| [`_mlx_make_geometry`](04_propagation.py#L64) | 47635 |
| [`_mlx_core_cutoff`](04_propagation.py#L89) | 47660 |
| [`_mlx_radial_basis`](04_propagation.py#L103) | 47674 |
| [`_mlx_gate`](04_propagation.py#L121) | 47692 |
| [`_mlx_block_so3`](04_propagation.py#L125) | 47696 |
| [`_mlx_block_o3`](04_propagation.py#L161) | 47732 |
| [`_mlx_o3_update_sites`](04_propagation.py#L247) | 47818 |
| [`_mlx_element_encoder`](04_propagation.py#L279) | 47850 |
| [`_mlx_core_embedding`](04_propagation.py#L300) | 47871 |
| [`_mlx_core_rbf`](04_propagation.py#L331) | 47902 |
| [`_mlx_ground_bonds`](04_propagation.py#L342) | 47913 |
| [`_mlx_run_core`](04_propagation.py#L354) | 47925 |
| [`_mlx_l1_read_energy`](04_propagation.py#L400) | 47971 |
| [`_mlx_l1_state`](04_propagation.py#L415) | 47986 |
| [`_mlx_ground_forward`](04_propagation.py#L432) | 48003 |
| [`_mlx_adapt_features`](04_propagation.py#L446) | 48017 |
| [`_mlx_response_components`](04_propagation.py#L461) | 48032 |
| [`_mlx_wavefunction_forward`](04_propagation.py#L498) | 48069 |
| [`_mlx_cell_fill`](04_propagation.py#L507) | 48078 |
| [`_mlx_minimal_image_rel`](04_propagation.py#L517) | 48088 |

</details>

## Periodic images, electrostatic solvers and spin conditioning

<details>
<summary>Definitions in 05_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_metric_images`](05_electrostatics.py#L6) | 48108 |
| [`_mlx_pair_moments`](05_electrostatics.py#L27) | 48129 |
| [`_mlx_dense_pair_vectors`](05_electrostatics.py#L37) | 48139 |
| [`_mlx_ewald_plans`](05_electrostatics.py#L53) | 48155 |
| [`_mlx_ewald_kernel`](05_electrostatics.py#L66) | 48168 |
| [`_mlx_qeq_gaussian_widths`](05_electrostatics.py#L83) | 48185 |
| [`_mlx_sheet_geometry`](05_electrostatics.py#L94) | 48196 |
| [`_mlx_gaussian_qeq_kernel`](05_electrostatics.py#L122) | 48224 |
| [`_mlx_ew3dc_rank1`](05_electrostatics.py#L148) | 48250 |
| [`_mlx_wire_ewald_kernel`](05_electrostatics.py#L186) | 48288 |
| [`_mlx_electric_charge_coordinates`](05_electrostatics.py#L209) | 48311 |
| [`_mlx_qeq_forward`](05_electrostatics.py#L220) | 48322 |
| [`_mlx_polarization_forward`](05_electrostatics.py#L351) | 48453 |
| [`_mlx_edge_readout`](05_electrostatics.py#L428) | 48530 |
| [`_mlx_band_graph`](05_electrostatics.py#L478) | 48580 |
| [`_mlx_edge_indices`](05_electrostatics.py#L494) | 48596 |
| [`_mlx_spin_forward`](05_electrostatics.py#L499) | 48601 |
| [`_mlx_spin_condition`](05_electrostatics.py#L563) | 48665 |
| [`_mlx_deform`](05_electrostatics.py#L576) | 48678 |
| [`_mlx_dual_layer_terms`](05_electrostatics.py#L595) | 48697 |
| [`_mlx_binding`](05_electrostatics.py#L642) | 48744 |
| [`_mlx_ground_auxiliary_heads`](05_electrostatics.py#L650) | 48752 |
| [`_MLXMixedFlags`](05_electrostatics.py#L675) | 48777 |
| [`_mlx_periodic_geometry`](05_electrostatics.py#L684) | 48786 |
| [`_mlx_harmonic_l4`](05_electrostatics.py#L696) | 48798 |

</details>

## Elastic, optical and spectral observables

<details>
<summary>Definitions in 06_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_elastic_forward`](06_response.py#L3) | 48802 |
| [`_mlx_domain_and_spin`](06_response.py#L45) | 48844 |
| [`_mlx_symmetrize_rank3`](06_response.py#L92) | 48891 |
| [`_mlx_optical_terms`](06_response.py#L102) | 48901 |
| [`_mlx_spectral_readouts`](06_response.py#L465) | 49264 |

</details>

## Coupled energy terms, augmented inputs and dispersion

<details>
<summary>Definitions in 07_energy.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_mixed_terms`](07_energy.py#L3) | 49325 |
| [`_MLXRequest`](07_energy.py#L267) | 49589 |
| [`_mlx_np_dtype`](07_energy.py#L281) | 49603 |
| [`_mlx_to_mx`](07_energy.py#L285) | 49607 |
| [`_mlx_to_torch`](07_energy.py#L306) | 49628 |
| [`_MLXAugmentationTape`](07_energy.py#L319) | 49641 |
| [`_MLXAugmentationTape.__init__`](07_energy.py#L327) | 49649 |
| [`_MLXAugmentationTape.begin`](07_energy.py#L334) | 49656 |
| [`_MLXAugmentationTape.__call__`](07_energy.py#L338) | 49660 |
| [`_MLXD4Bridge`](07_energy.py#L365) | 49687 |
| [`_MLXD4Bridge.__init__`](07_energy.py#L375) | 49697 |
| [`_MLXD4Bridge._numbers`](07_energy.py#L379) | 49701 |
| [`_MLXD4Bridge.__call__`](07_energy.py#L386) | 49708 |
| [`_mlx_tree_arrays`](07_energy.py#L494) | 49816 |
| [`_mlx_stress_from_gradient`](07_energy.py#L508) | 49830 |
| [`_mlx_sheet_stress_from_gradient`](07_energy.py#L512) | 49834 |
| [`_mlx_wire_stress_from_gradient`](07_energy.py#L516) | 49838 |

</details>

## Evaluation of observables and their derivatives

<details>
<summary>Definitions in 08_evaluation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXEvaluation`](08_evaluation.py#L5) | 49844 |
| [`_MLXEvaluation.__init__`](08_evaluation.py#L8) | 49847 |
| [`_MLXEvaluation._terms`](08_evaluation.py#L22) | 49861 |
| [`_MLXEvaluation._aug_hook`](08_evaluation.py#L43) | 49882 |
| [`_MLXEvaluation.jobs`](08_evaluation.py#L54) | 49893 |
| [`_MLXEvaluation._magneto_active`](08_evaluation.py#L80) | 49919 |
| [`_MLXEvaluation._magneto_activity`](08_evaluation.py#L84) | 49923 |
| [`_MLXEvaluation.run_job`](08_evaluation.py#L87) | 49926 |
| [`_MLXEvaluation.finalize`](08_evaluation.py#L231) | 50070 |
| [`_MLXEvaluation.job_outputs`](08_evaluation.py#L285) | 50124 |
| [`_MLXEvaluation.compute`](08_evaluation.py#L304) | 50143 |
| [`_MLXEvaluation.fused_rows`](08_evaluation.py#L334) | 50173 |
| [`_MLXEvaluation._run_fused`](08_evaluation.py#L351) | 50190 |

</details>

## Vector–Jacobian products and the PyTorch gradient interface

<details>
<summary>Definitions in 09_pullback.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXBridgeFunction`](09_pullback.py#L6) | 50273 |
| [`_MLXBridgeFunction.forward`](09_pullback.py#L8) | 50275 |
| [`_MLXBridgeFunction.backward`](09_pullback.py#L15) | 50282 |
| [`_MLXTrainingCall`](09_pullback.py#L28) | 50295 |
| [`_MLXTrainingCall.__init__`](09_pullback.py#L29) | 50296 |
| [`_MLXTrainingCall._P`](09_pullback.py#L45) | 50312 |
| [`_MLXTrainingCall._trainable_values`](09_pullback.py#L50) | 50317 |
| [`_MLXTrainingCall.forward_tensors`](09_pullback.py#L53) | 50320 |
| [`_MLXTrainingCall.backward_tensors`](09_pullback.py#L80) | 50347 |
| [`_mlx_unbound_engine`](09_pullback.py#L241) | 50508 |
| [`_MLXFrontend`](09_pullback.py#L245) | 50512 |
| [`_MLXFrontend.__getattr__`](09_pullback.py#L255) | 50522 |

</details>

## Engine binding, execution and parameter synchronization

<details>
<summary>Definitions in 10_engine.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MLXEngine`](10_engine.py#L3) | 50529 |
| [`MLXEngine.__init__`](10_engine.py#L6) | 50532 |
| [`MLXEngine.__deepcopy__`](10_engine.py#L56) | 50582 |
| [`MLXEngine.__reduce__`](10_engine.py#L59) | 50585 |
| [`MLXEngine.sync_weights`](10_engine.py#L65) | 50591 |
| [`MLXEngine.device_for`](10_engine.py#L93) | 50619 |
| [`MLXEngine._device_scope`](10_engine.py#L113) | 50639 |
| [`MLXEngine.fusion_enabled`](10_engine.py#L116) | 50642 |
| [`MLXEngine._options`](10_engine.py#L136) | 50662 |
| [`MLXEngine._plan`](10_engine.py#L156) | 50682 |
| [`MLXEngine._prepare_inputs`](10_engine.py#L198) | 50724 |
| [`MLXEngine._flatten`](10_engine.py#L358) | 50884 |
| [`MLXEngine._eval_grad_keys`](10_engine.py#L372) | 50898 |
| [`MLXEngine.forward`](10_engine.py#L429) | 50955 |
| [`MLXEngine._forward`](10_engine.py#L433) | 50959 |
| [`MLXEngine._assemble`](10_engine.py#L503) | 51029 |
| [`mlx_model_fingerprint`](10_engine.py#L705) | 51231 |
| [`mlx_bind_engine`](10_engine.py#L742) | 51268 |
| [`mlx_unbind_engine`](10_engine.py#L749) | 51275 |
| [`mlx_engine_of`](10_engine.py#L755) | 51281 |

</details>

## TorchScript ground-state blocks and SevenNet export

<details>
<summary>Definitions in 11_torchscript.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PortableBlock`](11_torchscript.py#L14) | 51297 |
| [`_PortableBlockO3`](11_torchscript.py#L18) | 51301 |
| [`_FastEquivariantCoreTS`](11_torchscript.py#L22) | 51305 |
| [`_FastEquivariantCoreTS.__init__`](11_torchscript.py#L23) | 51306 |
| [`_FastEquivariantCoreTS._rbf`](11_torchscript.py#L45) | 51328 |
| [`_FastEquivariantCoreTS.forward`](11_torchscript.py#L52) | 51335 |
| [`_FastEquivariantCoreO3TS`](11_torchscript.py#L70) | 51353 |
| [`_FastEquivariantCoreO3TS.__init__`](11_torchscript.py#L71) | 51354 |
| [`_FastEquivariantCoreO3TS._rbf`](11_torchscript.py#L117) | 51400 |
| [`_FastEquivariantCoreO3TS.forward`](11_torchscript.py#L124) | 51407 |
| [`_E3MUGroundModelSO3TS`](11_torchscript.py#L151) | 51434 |
| [`_E3MUGroundModelSO3TS.__init__`](11_torchscript.py#L152) | 51435 |
| [`_E3MUGroundModelSO3TS.forward`](11_torchscript.py#L177) | 51460 |
| [`_E3MUGroundModelO3TS`](11_torchscript.py#L201) | 51484 |
| [`_E3MUGroundModelO3TS.__init__`](11_torchscript.py#L202) | 51485 |
| [`_E3MUGroundModelO3TS.forward`](11_torchscript.py#L232) | 51515 |
| [`E3MUAsSevenNetTorchScriptModel`](11_torchscript.py#L252) | 51535 |
| [`E3MUAsSevenNetTorchScriptModel.__init__`](11_torchscript.py#L254) | 51537 |
| [`E3MUAsSevenNetTorchScriptModel.forward`](11_torchscript.py#L258) | 51541 |
| [`E3MUAsSevenNetTorchScriptModelO3`](11_torchscript.py#L286) | 51569 |
| [`E3MUAsSevenNetTorchScriptModelO3.__init__`](11_torchscript.py#L288) | 51571 |
| [`E3MUAsSevenNetTorchScriptModelO3.forward`](11_torchscript.py#L292) | 51575 |
| [`export_sevennet_torchscript`](11_torchscript.py#L320) | 51603 |

</details>
