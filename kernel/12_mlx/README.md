# Apple MLX execution and portable export

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_runtime.py`](01_runtime.py) | 44945–45595 | MLX availability, device capabilities and numerical primitives |
| [`02_linear_algebra.py`](02_linear_algebra.py) | 45596–46244 | Curvature, array indexing and differentiable linear algebra |
| [`03_graph_inputs.py`](03_graph_inputs.py) | 46245–46943 | Atomic graphs, spin pairs and static model specifications |
| [`04_propagation.py`](04_propagation.py) | 46944–47474 | MLX message passing and local energy evaluation |
| [`05_electrostatics.py`](05_electrostatics.py) | 47475–48269 | Periodic images, electrostatic solvers and spin conditioning |
| [`06_response.py`](06_response.py) | 48270–48784 | Elastic, optical and spectral observables |
| [`07_energy.py`](07_energy.py) | 48785–49307 | Coupled energy terms, augmented inputs and dispersion |
| [`08_evaluation.py`](08_evaluation.py) | 49308–49818 | Evaluation of observables and their derivatives |
| [`09_pullback.py`](09_pullback.py) | 49819–50077 | Vector–Jacobian products and the PyTorch gradient interface |
| [`10_engine.py`](10_engine.py) | 50078–50820 | Engine binding, execution and parameter synchronization |
| [`11_torchscript.py`](11_torchscript.py) | 50821–51237 | TorchScript ground-state blocks and SevenNet export |

## MLX availability, device capabilities and numerical primitives

<details>
<summary>Definitions in 01_runtime.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_import`](01_runtime.py#L23) | 44967 |
| [`_MLXCustomFunction`](01_runtime.py#L54) | 44998 |
| [`_MLXCustomFunction.__init__`](01_runtime.py#L57) | 45001 |
| [`_MLXCustomFunction.vmap`](01_runtime.py#L66) | 45010 |
| [`_MLXCustomFunction.jvp`](01_runtime.py#L71) | 45015 |
| [`_MLXCustomFunction.vjp`](01_runtime.py#L76) | 45020 |
| [`_MLXCustomFunction.__call__`](01_runtime.py#L81) | 45025 |
| [`_mlx_custom_function`](01_runtime.py#L94) | 45038 |
| [`_mlx_reaction_inverse`](01_runtime.py#L99) | 45043 |
| [`_mlx_reaction_inverse_vjp`](01_runtime.py#L104) | 45048 |
| [`_mlx_ipa_cauchy`](01_runtime.py#L110) | 45054 |
| [`_mlx_ipa_cauchy_vjp`](01_runtime.py#L115) | 45059 |
| [`_mlx_guarded_epc_frame`](01_runtime.py#L121) | 45065 |
| [`_mlx_guarded_epc_frame_vjp`](01_runtime.py#L127) | 45071 |
| [`_mlx_real_epc_frame`](01_runtime.py#L137) | 45081 |
| [`_mlx_band_eigh`](01_runtime.py#L147) | 45091 |
| [`_mlx_band_eigh_vjp`](01_runtime.py#L152) | 45096 |
| [`_mlx_orthogonal_eigh`](01_runtime.py#L160) | 45104 |
| [`_mlx_orthogonal_eigh_vjp`](01_runtime.py#L165) | 45109 |
| [`_mlx_band_trace_frame`](01_runtime.py#L175) | 45119 |
| [`_mlx_trace_factor`](01_runtime.py#L188) | 45132 |
| [`_mlx_band_trace_adjoint`](01_runtime.py#L212) | 45156 |
| [`_mlx_trace_density`](01_runtime.py#L227) | 45171 |
| [`_mlx_band_trace`](01_runtime.py#L248) | 45192 |
| [`_mlx_band_trace_vjp`](01_runtime.py#L253) | 45197 |
| [`_mlx_orthogonal_trace`](01_runtime.py#L260) | 45204 |
| [`_mlx_orthogonal_trace_vjp`](01_runtime.py#L265) | 45209 |
| [`_mlx_replay_trace`](01_runtime.py#L270) | 45214 |
| [`_mlx_replay_trace_vjp`](01_runtime.py#L275) | 45219 |
| [`_mlx_replay_values`](01_runtime.py#L286) | 45230 |
| [`_mlx_replay_values_vjp`](01_runtime.py#L291) | 45235 |
| [`_mlx_replay_eigh`](01_runtime.py#L298) | 45242 |
| [`_mlx_replay_eigh_vjp`](01_runtime.py#L304) | 45248 |
| [`_mlx_epc_replay`](01_runtime.py#L310) | 45254 |
| [`_mlx_epc_replay_vjp`](01_runtime.py#L315) | 45259 |
| [`_mlx_epc_fixed_metric`](01_runtime.py#L323) | 45267 |
| [`_mlx_epc_fixed_metric_vjp`](01_runtime.py#L329) | 45273 |
| [`_mlx_epc_intensity`](01_runtime.py#L335) | 45279 |
| [`_mlx_epc_intensity_vjp`](01_runtime.py#L342) | 45286 |
| [`_mlx_parse_version`](01_runtime.py#L346) | 45290 |
| [`_mlx_quiet_call`](01_runtime.py#L353) | 45297 |
| [`_mlx_device_info`](01_runtime.py#L367) | 45311 |
| [`_mlx_gpu_generation`](01_runtime.py#L380) | 45324 |
| [`MLXCapabilities`](01_runtime.py#L387) | 45331 |
| [`MLXCapabilities.supported`](01_runtime.py#L407) | 45351 |
| [`MLXCapabilities.is_latest_generation`](01_runtime.py#L411) | 45355 |
| [`MLXCapabilities.describe`](01_runtime.py#L414) | 45358 |
| [`_mlx_detect`](01_runtime.py#L422) | 45366 |
| [`_mlx_caps`](01_runtime.py#L461) | 45405 |
| [`_mlx_require`](01_runtime.py#L468) | 45412 |
| [`_mlx_env_flag`](01_runtime.py#L484) | 45428 |
| [`_mlx_configure_memory`](01_runtime.py#L491) | 45435 |
| [`_mlx_clear_cache`](01_runtime.py#L512) | 45456 |
| [`_mlx_matmul_precision`](01_runtime.py#L518) | 45462 |
| [`_mlx_segment_kernel`](01_runtime.py#L571) | 45515 |
| [`_mlx_launch_segment_sum`](01_runtime.py#L589) | 45533 |
| [`_mlx_csr_segment_sum`](01_runtime.py#L607) | 45551 |
| [`_mlx_csr_segment_sum_vjp`](01_runtime.py#L612) | 45556 |
| [`_mlx_csr_expand`](01_runtime.py#L618) | 45562 |
| [`_mlx_csr_expand_vjp`](01_runtime.py#L623) | 45567 |
| [`_mlx_csr_expand_jvp`](01_runtime.py#L631) | 45575 |
| [`_mlx_csr_segment_jvp`](01_runtime.py#L636) | 45580 |
| [`_mlx_uses_kernel`](01_runtime.py#L640) | 45584 |

</details>

## Curvature, array indexing and differentiable linear algebra

<details>
<summary>Definitions in 02_linear_algebra.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_curvature_map`](02_linear_algebra.py#L3) | 45598 |
| [`_MLXSegments`](02_linear_algebra.py#L22) | 45617 |
| [`_MLXSegments.__init__`](02_linear_algebra.py#L27) | 45622 |
| [`_MLXSegments.sum`](02_linear_algebra.py#L34) | 45629 |
| [`_MLXSegments.mean`](02_linear_algebra.py#L51) | 45646 |
| [`_MLXSegments.expand`](02_linear_algebra.py#L57) | 45652 |
| [`_MLXForwardSegments`](02_linear_algebra.py#L67) | 45662 |
| [`_MLXForwardSegments.__init__`](02_linear_algebra.py#L73) | 45668 |
| [`_MLXForwardSegments.sum`](02_linear_algebra.py#L87) | 45682 |
| [`_MLXForwardSegments.mean`](02_linear_algebra.py#L93) | 45688 |
| [`_mlx_ordered_take`](02_linear_algebra.py#L97) | 45692 |
| [`_mlx_owned_take`](02_linear_algebra.py#L142) | 45737 |
| [`_mlx_kernel_self_check`](02_linear_algebra.py#L149) | 45744 |
| [`_mlx_is_f64`](02_linear_algebra.py#L188) | 45783 |
| [`_mlx_first`](02_linear_algebra.py#L192) | 45787 |
| [`_mlx_exp64`](02_linear_algebra.py#L197) | 45792 |
| [`_mlx_exp64_jvp`](02_linear_algebra.py#L205) | 45800 |
| [`_mlx_exp64_vjp`](02_linear_algebra.py#L210) | 45805 |
| [`_mlx_exp`](02_linear_algebra.py#L215) | 45810 |
| [`_mlx_sigmoid`](02_linear_algebra.py#L219) | 45814 |
| [`_mlx_silu`](02_linear_algebra.py#L225) | 45820 |
| [`_mlx_tanh`](02_linear_algebra.py#L231) | 45826 |
| [`_mlx_softplus`](02_linear_algebra.py#L235) | 45830 |
| [`_mlx_tan_half`](02_linear_algebra.py#L240) | 45835 |
| [`_mlx_cos64`](02_linear_algebra.py#L246) | 45841 |
| [`_mlx_sin64`](02_linear_algebra.py#L252) | 45847 |
| [`_mlx_cos64_jvp`](02_linear_algebra.py#L258) | 45853 |
| [`_mlx_sin64_jvp`](02_linear_algebra.py#L263) | 45858 |
| [`_mlx_cos64_vjp`](02_linear_algebra.py#L268) | 45863 |
| [`_mlx_sin64_vjp`](02_linear_algebra.py#L273) | 45868 |
| [`_mlx_cos`](02_linear_algebra.py#L277) | 45872 |
| [`_mlx_sin`](02_linear_algebra.py#L281) | 45876 |
| [`_mlx_clamp`](02_linear_algebra.py#L285) | 45880 |
| [`_mlx_fast_layer_norm`](02_linear_algebra.py#L295) | 45890 |
| [`_mlx_smooth_scalar_bound`](02_linear_algebra.py#L304) | 45899 |
| [`_mlx_smooth_equivariant_bound`](02_linear_algebra.py#L309) | 45904 |
| [`_mlx_xcross`](02_linear_algebra.py#L315) | 45910 |
| [`_mlx_erfc_tail_scale`](02_linear_algebra.py#L346) | 45941 |
| [`_mlx_erf64_value`](02_linear_algebra.py#L352) | 45947 |
| [`_mlx_erf64`](02_linear_algebra.py#L387) | 45982 |
| [`_mlx_erf64_vjp`](02_linear_algebra.py#L392) | 45987 |
| [`_mlx_erf64_jvp`](02_linear_algebra.py#L398) | 45993 |
| [`_mlx_elementwise_map`](02_linear_algebra.py#L403) | 45998 |
| [`_mlx_erf`](02_linear_algebra.py#L420) | 46015 |
| [`_mlx_det3`](02_linear_algebra.py#L424) | 46019 |
| [`_mlx_inv3`](02_linear_algebra.py#L433) | 46028 |
| [`_mlx_cholesky_solve`](02_linear_algebra.py#L450) | 46045 |
| [`_mlx_ionic_quadratic`](02_linear_algebra.py#L459) | 46054 |
| [`_mlx_ionic_quadratic_vjp`](02_linear_algebra.py#L464) | 46059 |
| [`_mlx_ionic_quadratic_jvp`](02_linear_algebra.py#L479) | 46074 |
| [`_mlx_spd_solve`](02_linear_algebra.py#L492) | 46087 |
| [`_mlx_spd_solve_vjp`](02_linear_algebra.py#L498) | 46093 |
| [`_mlx_spd_solve_jvp`](02_linear_algebra.py#L507) | 46102 |
| [`_mlx_spd_columns`](02_linear_algebra.py#L517) | 46112 |
| [`_mlx_spd_columns_vjp`](02_linear_algebra.py#L525) | 46120 |
| [`_mlx_spd_solve_map`](02_linear_algebra.py#L533) | 46128 |
| [`_mlx_gershgorin_upper`](02_linear_algebra.py#L550) | 46145 |
| [`_mlx_numpy_of`](02_linear_algebra.py#L572) | 46167 |
| [`_mlx_array_from_numpy`](02_linear_algebra.py#L585) | 46180 |
| [`_mlx_owned_rows`](02_linear_algebra.py#L589) | 46184 |
| [`_mlx_segments`](02_linear_algebra.py#L598) | 46193 |
| [`_MLXDenseLayout`](02_linear_algebra.py#L612) | 46207 |
| [`_mlx_helmert`](02_linear_algebra.py#L628) | 46223 |
| [`_mlx_torch_helmert`](02_linear_algebra.py#L637) | 46232 |

</details>

## Atomic graphs, spin pairs and static model specifications

<details>
<summary>Definitions in 03_graph_inputs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXGraphInputs`](03_graph_inputs.py#L4) | 46248 |
| [`_mlx_build_inputs`](03_graph_inputs.py#L62) | 46306 |
| [`_mlx_build_spin_candidates`](03_graph_inputs.py#L246) | 46490 |
| [`_mlx_attach_pair_images`](03_graph_inputs.py#L272) | 46516 |
| [`_mlx_torch_center_images`](03_graph_inputs.py#L283) | 46527 |
| [`_mlx_torch_pair_images`](03_graph_inputs.py#L298) | 46542 |
| [`_mlx_build_dense_layout`](03_graph_inputs.py#L324) | 46568 |
| [`_mlx_to_dense`](03_graph_inputs.py#L369) | 46613 |
| [`_mlx_from_dense`](03_graph_inputs.py#L377) | 46621 |
| [`_mlx_linear`](03_graph_inputs.py#L403) | 46647 |
| [`_mlx_mlp`](03_graph_inputs.py#L413) | 46657 |
| [`_mlx_layer_norm`](03_graph_inputs.py#L418) | 46662 |
| [`_mlx_channel_linear`](03_graph_inputs.py#L422) | 46666 |
| [`_MLXCoreSpec`](03_graph_inputs.py#L431) | 46675 |
| [`_MLXModelSpec`](03_graph_inputs.py#L447) | 46691 |
| [`_mlx_core_spec`](03_graph_inputs.py#L535) | 46779 |
| [`_live_band_geometry`](03_graph_inputs.py#L566) | 46810 |
| [`_uses_linear_work`](03_graph_inputs.py#L578) | 46822 |
| [`_mlx_spec_from_torch`](03_graph_inputs.py#L583) | 46827 |

</details>

## MLX message passing and local energy evaluation

<details>
<summary>Definitions in 04_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXCtx`](04_propagation.py#L7) | 46950 |
| [`_mlx_axis_ratio`](04_propagation.py#L22) | 46965 |
| [`_MLXGeometry`](04_propagation.py#L35) | 46978 |
| [`_MLXGeometry.readout_axis`](04_propagation.py#L51) | 46994 |
| [`_mlx_make_geometry`](04_propagation.py#L64) | 47007 |
| [`_mlx_core_cutoff`](04_propagation.py#L89) | 47032 |
| [`_mlx_radial_basis`](04_propagation.py#L103) | 47046 |
| [`_mlx_gate`](04_propagation.py#L121) | 47064 |
| [`_mlx_block_so3`](04_propagation.py#L125) | 47068 |
| [`_mlx_block_o3`](04_propagation.py#L161) | 47104 |
| [`_mlx_o3_update_sites`](04_propagation.py#L247) | 47190 |
| [`_mlx_element_encoder`](04_propagation.py#L279) | 47222 |
| [`_mlx_core_embedding`](04_propagation.py#L300) | 47243 |
| [`_mlx_core_rbf`](04_propagation.py#L331) | 47274 |
| [`_mlx_ground_bonds`](04_propagation.py#L342) | 47285 |
| [`_mlx_run_core`](04_propagation.py#L354) | 47297 |
| [`_mlx_l1_read_energy`](04_propagation.py#L400) | 47343 |
| [`_mlx_l1_state`](04_propagation.py#L415) | 47358 |
| [`_mlx_ground_forward`](04_propagation.py#L432) | 47375 |
| [`_mlx_adapt_features`](04_propagation.py#L446) | 47389 |
| [`_mlx_response_components`](04_propagation.py#L461) | 47404 |
| [`_mlx_wavefunction_forward`](04_propagation.py#L498) | 47441 |
| [`_mlx_cell_fill`](04_propagation.py#L507) | 47450 |
| [`_mlx_minimal_image_rel`](04_propagation.py#L517) | 47460 |

</details>

## Periodic images, electrostatic solvers and spin conditioning

<details>
<summary>Definitions in 05_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_metric_images`](05_electrostatics.py#L6) | 47480 |
| [`_mlx_pair_moments`](05_electrostatics.py#L27) | 47501 |
| [`_mlx_dense_pair_vectors`](05_electrostatics.py#L37) | 47511 |
| [`_mlx_ewald_tables`](05_electrostatics.py#L53) | 47527 |
| [`_mlx_ewald_kernel`](05_electrostatics.py#L104) | 47578 |
| [`_mlx_qeq_gaussian_widths`](05_electrostatics.py#L171) | 47645 |
| [`_mlx_sheet_geometry`](05_electrostatics.py#L182) | 47656 |
| [`_mlx_gaussian_qeq_kernel`](05_electrostatics.py#L210) | 47684 |
| [`_mlx_ew3dc_rank1`](05_electrostatics.py#L236) | 47710 |
| [`_mlx_wire_ewald_kernel`](05_electrostatics.py#L280) | 47754 |
| [`_mlx_qeq_forward`](05_electrostatics.py#L303) | 47777 |
| [`_mlx_polarization_forward`](05_electrostatics.py#L453) | 47927 |
| [`_mlx_edge_readout`](05_electrostatics.py#L527) | 48001 |
| [`_mlx_band_graph`](05_electrostatics.py#L577) | 48051 |
| [`_mlx_edge_indices`](05_electrostatics.py#L593) | 48067 |
| [`_mlx_spin_forward`](05_electrostatics.py#L598) | 48072 |
| [`_mlx_spin_condition`](05_electrostatics.py#L658) | 48132 |
| [`_mlx_deform`](05_electrostatics.py#L671) | 48145 |
| [`_mlx_dual_layer_terms`](05_electrostatics.py#L690) | 48164 |
| [`_mlx_binding`](05_electrostatics.py#L740) | 48214 |
| [`_mlx_ground_auxiliary_heads`](05_electrostatics.py#L748) | 48222 |
| [`_MLXMixedFlags`](05_electrostatics.py#L773) | 48247 |
| [`_mlx_periodic_geometry`](05_electrostatics.py#L782) | 48256 |
| [`_mlx_harmonic_l4`](05_electrostatics.py#L794) | 48268 |

</details>

## Elastic, optical and spectral observables

<details>
<summary>Definitions in 06_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_elastic_forward`](06_response.py#L3) | 48272 |
| [`_mlx_domain_and_spin`](06_response.py#L45) | 48314 |
| [`_mlx_symmetrize_rank3`](06_response.py#L92) | 48361 |
| [`_mlx_optical_terms`](06_response.py#L102) | 48371 |
| [`_mlx_spectral_readouts`](06_response.py#L457) | 48726 |

</details>

## Coupled energy terms, augmented inputs and dispersion

<details>
<summary>Definitions in 07_energy.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_mixed_terms`](07_energy.py#L3) | 48787 |
| [`_MLXRequest`](07_energy.py#L262) | 49046 |
| [`_mlx_np_dtype`](07_energy.py#L276) | 49060 |
| [`_mlx_to_mx`](07_energy.py#L280) | 49064 |
| [`_mlx_to_torch`](07_energy.py#L301) | 49085 |
| [`_MLXAugmentationTape`](07_energy.py#L314) | 49098 |
| [`_MLXAugmentationTape.__init__`](07_energy.py#L322) | 49106 |
| [`_MLXAugmentationTape.begin`](07_energy.py#L329) | 49113 |
| [`_MLXAugmentationTape.__call__`](07_energy.py#L333) | 49117 |
| [`_MLXD4Bridge`](07_energy.py#L360) | 49144 |
| [`_MLXD4Bridge.__init__`](07_energy.py#L370) | 49154 |
| [`_MLXD4Bridge._numbers`](07_energy.py#L374) | 49158 |
| [`_MLXD4Bridge.__call__`](07_energy.py#L381) | 49165 |
| [`_mlx_tree_arrays`](07_energy.py#L497) | 49281 |
| [`_mlx_stress_from_gradient`](07_energy.py#L511) | 49295 |
| [`_mlx_sheet_stress_from_gradient`](07_energy.py#L515) | 49299 |
| [`_mlx_wire_stress_from_gradient`](07_energy.py#L519) | 49303 |

</details>

## Evaluation of observables and their derivatives

<details>
<summary>Definitions in 08_evaluation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXEvaluation`](08_evaluation.py#L3) | 49310 |
| [`_MLXEvaluation.__init__`](08_evaluation.py#L6) | 49313 |
| [`_MLXEvaluation._terms`](08_evaluation.py#L20) | 49327 |
| [`_MLXEvaluation._aug_hook`](08_evaluation.py#L41) | 49348 |
| [`_MLXEvaluation.jobs`](08_evaluation.py#L52) | 49359 |
| [`_MLXEvaluation._magneto_active`](08_evaluation.py#L84) | 49391 |
| [`_MLXEvaluation._magneto_activity`](08_evaluation.py#L88) | 49395 |
| [`_MLXEvaluation.run_job`](08_evaluation.py#L91) | 49398 |
| [`_MLXEvaluation.finalize`](08_evaluation.py#L312) | 49619 |
| [`_MLXEvaluation.job_outputs`](08_evaluation.py#L368) | 49675 |
| [`_MLXEvaluation.compute`](08_evaluation.py#L387) | 49694 |
| [`_MLXEvaluation.fused_rows`](08_evaluation.py#L417) | 49724 |
| [`_MLXEvaluation._run_fused`](08_evaluation.py#L434) | 49741 |

</details>

## Vector–Jacobian products and the PyTorch gradient interface

<details>
<summary>Definitions in 09_pullback.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXBridgeFunction`](09_pullback.py#L6) | 49824 |
| [`_MLXBridgeFunction.forward`](09_pullback.py#L8) | 49826 |
| [`_MLXBridgeFunction.backward`](09_pullback.py#L15) | 49833 |
| [`_MLXTrainingCall`](09_pullback.py#L28) | 49846 |
| [`_MLXTrainingCall.__init__`](09_pullback.py#L29) | 49847 |
| [`_MLXTrainingCall._P`](09_pullback.py#L45) | 49863 |
| [`_MLXTrainingCall._trainable_values`](09_pullback.py#L50) | 49868 |
| [`_MLXTrainingCall.forward_tensors`](09_pullback.py#L53) | 49871 |
| [`_MLXTrainingCall.backward_tensors`](09_pullback.py#L80) | 49898 |
| [`_mlx_unbound_engine`](09_pullback.py#L241) | 50059 |
| [`_MLXFrontend`](09_pullback.py#L245) | 50063 |
| [`_MLXFrontend.__getattr__`](09_pullback.py#L255) | 50073 |

</details>

## Engine binding, execution and parameter synchronization

<details>
<summary>Definitions in 10_engine.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MLXEngine`](10_engine.py#L3) | 50080 |
| [`MLXEngine.__init__`](10_engine.py#L6) | 50083 |
| [`MLXEngine.__deepcopy__`](10_engine.py#L56) | 50133 |
| [`MLXEngine.__reduce__`](10_engine.py#L59) | 50136 |
| [`MLXEngine.sync_weights`](10_engine.py#L65) | 50142 |
| [`MLXEngine.device_for`](10_engine.py#L93) | 50170 |
| [`MLXEngine._device_scope`](10_engine.py#L113) | 50190 |
| [`MLXEngine.fusion_enabled`](10_engine.py#L116) | 50193 |
| [`MLXEngine._options`](10_engine.py#L136) | 50213 |
| [`MLXEngine._plan`](10_engine.py#L156) | 50233 |
| [`MLXEngine._prepare_inputs`](10_engine.py#L198) | 50275 |
| [`MLXEngine._flatten`](10_engine.py#L345) | 50422 |
| [`MLXEngine._eval_grad_keys`](10_engine.py#L359) | 50436 |
| [`MLXEngine.forward`](10_engine.py#L416) | 50493 |
| [`MLXEngine._forward`](10_engine.py#L420) | 50497 |
| [`MLXEngine._assemble`](10_engine.py#L489) | 50566 |
| [`mlx_model_fingerprint`](10_engine.py#L691) | 50768 |
| [`mlx_bind_engine`](10_engine.py#L728) | 50805 |
| [`mlx_unbind_engine`](10_engine.py#L735) | 50812 |
| [`mlx_engine_of`](10_engine.py#L741) | 50818 |

</details>

## TorchScript ground-state blocks and SevenNet export

<details>
<summary>Definitions in 11_torchscript.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PortableBlock`](11_torchscript.py#L14) | 50834 |
| [`_PortableBlockO3`](11_torchscript.py#L18) | 50838 |
| [`_FastEquivariantCoreTS`](11_torchscript.py#L22) | 50842 |
| [`_FastEquivariantCoreTS.__init__`](11_torchscript.py#L23) | 50843 |
| [`_FastEquivariantCoreTS._rbf`](11_torchscript.py#L45) | 50865 |
| [`_FastEquivariantCoreTS.forward`](11_torchscript.py#L52) | 50872 |
| [`_FastEquivariantCoreO3TS`](11_torchscript.py#L70) | 50890 |
| [`_FastEquivariantCoreO3TS.__init__`](11_torchscript.py#L71) | 50891 |
| [`_FastEquivariantCoreO3TS._rbf`](11_torchscript.py#L117) | 50937 |
| [`_FastEquivariantCoreO3TS.forward`](11_torchscript.py#L124) | 50944 |
| [`_E3MUGroundModelSO3TS`](11_torchscript.py#L151) | 50971 |
| [`_E3MUGroundModelSO3TS.__init__`](11_torchscript.py#L152) | 50972 |
| [`_E3MUGroundModelSO3TS.forward`](11_torchscript.py#L177) | 50997 |
| [`_E3MUGroundModelO3TS`](11_torchscript.py#L201) | 51021 |
| [`_E3MUGroundModelO3TS.__init__`](11_torchscript.py#L202) | 51022 |
| [`_E3MUGroundModelO3TS.forward`](11_torchscript.py#L232) | 51052 |
| [`E3MUAsSevenNetTorchScriptModel`](11_torchscript.py#L252) | 51072 |
| [`E3MUAsSevenNetTorchScriptModel.__init__`](11_torchscript.py#L254) | 51074 |
| [`E3MUAsSevenNetTorchScriptModel.forward`](11_torchscript.py#L258) | 51078 |
| [`E3MUAsSevenNetTorchScriptModelO3`](11_torchscript.py#L286) | 51106 |
| [`E3MUAsSevenNetTorchScriptModelO3.__init__`](11_torchscript.py#L288) | 51108 |
| [`E3MUAsSevenNetTorchScriptModelO3.forward`](11_torchscript.py#L292) | 51112 |
| [`export_sevennet_torchscript`](11_torchscript.py#L320) | 51140 |

</details>
