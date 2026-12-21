# Apple MLX execution and portable export

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_runtime.py`](01_runtime.py) | 45034–45684 | MLX availability, device capabilities and numerical primitives |
| [`02_linear_algebra.py`](02_linear_algebra.py) | 45685–46333 | Curvature, array indexing and differentiable linear algebra |
| [`03_graph_inputs.py`](03_graph_inputs.py) | 46334–47032 | Atomic graphs, spin pairs and static model specifications |
| [`04_propagation.py`](04_propagation.py) | 47033–47563 | MLX message passing and local energy evaluation |
| [`05_electrostatics.py`](05_electrostatics.py) | 47564–48358 | Periodic images, electrostatic solvers and spin conditioning |
| [`06_response.py`](06_response.py) | 48359–48873 | Elastic, optical and spectral observables |
| [`07_energy.py`](07_energy.py) | 48874–49396 | Coupled energy terms, augmented inputs and dispersion |
| [`08_evaluation.py`](08_evaluation.py) | 49397–49907 | Evaluation of observables and their derivatives |
| [`09_pullback.py`](09_pullback.py) | 49908–50166 | Vector–Jacobian products and the PyTorch gradient interface |
| [`10_engine.py`](10_engine.py) | 50167–50909 | Engine binding, execution and parameter synchronization |
| [`11_torchscript.py`](11_torchscript.py) | 50910–51326 | TorchScript ground-state blocks and SevenNet export |

## MLX availability, device capabilities and numerical primitives

<details>
<summary>Definitions in 01_runtime.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_import`](01_runtime.py#L23) | 45056 |
| [`_MLXCustomFunction`](01_runtime.py#L54) | 45087 |
| [`_MLXCustomFunction.__init__`](01_runtime.py#L57) | 45090 |
| [`_MLXCustomFunction.vmap`](01_runtime.py#L66) | 45099 |
| [`_MLXCustomFunction.jvp`](01_runtime.py#L71) | 45104 |
| [`_MLXCustomFunction.vjp`](01_runtime.py#L76) | 45109 |
| [`_MLXCustomFunction.__call__`](01_runtime.py#L81) | 45114 |
| [`_mlx_custom_function`](01_runtime.py#L94) | 45127 |
| [`_mlx_reaction_inverse`](01_runtime.py#L99) | 45132 |
| [`_mlx_reaction_inverse_vjp`](01_runtime.py#L104) | 45137 |
| [`_mlx_ipa_cauchy`](01_runtime.py#L110) | 45143 |
| [`_mlx_ipa_cauchy_vjp`](01_runtime.py#L115) | 45148 |
| [`_mlx_guarded_epc_frame`](01_runtime.py#L121) | 45154 |
| [`_mlx_guarded_epc_frame_vjp`](01_runtime.py#L127) | 45160 |
| [`_mlx_real_epc_frame`](01_runtime.py#L137) | 45170 |
| [`_mlx_band_eigh`](01_runtime.py#L147) | 45180 |
| [`_mlx_band_eigh_vjp`](01_runtime.py#L152) | 45185 |
| [`_mlx_orthogonal_eigh`](01_runtime.py#L160) | 45193 |
| [`_mlx_orthogonal_eigh_vjp`](01_runtime.py#L165) | 45198 |
| [`_mlx_band_trace_frame`](01_runtime.py#L175) | 45208 |
| [`_mlx_trace_factor`](01_runtime.py#L188) | 45221 |
| [`_mlx_band_trace_adjoint`](01_runtime.py#L212) | 45245 |
| [`_mlx_trace_density`](01_runtime.py#L227) | 45260 |
| [`_mlx_band_trace`](01_runtime.py#L248) | 45281 |
| [`_mlx_band_trace_vjp`](01_runtime.py#L253) | 45286 |
| [`_mlx_orthogonal_trace`](01_runtime.py#L260) | 45293 |
| [`_mlx_orthogonal_trace_vjp`](01_runtime.py#L265) | 45298 |
| [`_mlx_replay_trace`](01_runtime.py#L270) | 45303 |
| [`_mlx_replay_trace_vjp`](01_runtime.py#L275) | 45308 |
| [`_mlx_replay_values`](01_runtime.py#L286) | 45319 |
| [`_mlx_replay_values_vjp`](01_runtime.py#L291) | 45324 |
| [`_mlx_replay_eigh`](01_runtime.py#L298) | 45331 |
| [`_mlx_replay_eigh_vjp`](01_runtime.py#L304) | 45337 |
| [`_mlx_epc_replay`](01_runtime.py#L310) | 45343 |
| [`_mlx_epc_replay_vjp`](01_runtime.py#L315) | 45348 |
| [`_mlx_epc_fixed_metric`](01_runtime.py#L323) | 45356 |
| [`_mlx_epc_fixed_metric_vjp`](01_runtime.py#L329) | 45362 |
| [`_mlx_epc_intensity`](01_runtime.py#L335) | 45368 |
| [`_mlx_epc_intensity_vjp`](01_runtime.py#L342) | 45375 |
| [`_mlx_parse_version`](01_runtime.py#L346) | 45379 |
| [`_mlx_quiet_call`](01_runtime.py#L353) | 45386 |
| [`_mlx_device_info`](01_runtime.py#L367) | 45400 |
| [`_mlx_gpu_generation`](01_runtime.py#L380) | 45413 |
| [`MLXCapabilities`](01_runtime.py#L387) | 45420 |
| [`MLXCapabilities.supported`](01_runtime.py#L407) | 45440 |
| [`MLXCapabilities.is_latest_generation`](01_runtime.py#L411) | 45444 |
| [`MLXCapabilities.describe`](01_runtime.py#L414) | 45447 |
| [`_mlx_detect`](01_runtime.py#L422) | 45455 |
| [`_mlx_caps`](01_runtime.py#L461) | 45494 |
| [`_mlx_require`](01_runtime.py#L468) | 45501 |
| [`_mlx_env_flag`](01_runtime.py#L484) | 45517 |
| [`_mlx_configure_memory`](01_runtime.py#L491) | 45524 |
| [`_mlx_clear_cache`](01_runtime.py#L512) | 45545 |
| [`_mlx_matmul_precision`](01_runtime.py#L518) | 45551 |
| [`_mlx_segment_kernel`](01_runtime.py#L571) | 45604 |
| [`_mlx_launch_segment_sum`](01_runtime.py#L589) | 45622 |
| [`_mlx_csr_segment_sum`](01_runtime.py#L607) | 45640 |
| [`_mlx_csr_segment_sum_vjp`](01_runtime.py#L612) | 45645 |
| [`_mlx_csr_expand`](01_runtime.py#L618) | 45651 |
| [`_mlx_csr_expand_vjp`](01_runtime.py#L623) | 45656 |
| [`_mlx_csr_expand_jvp`](01_runtime.py#L631) | 45664 |
| [`_mlx_csr_segment_jvp`](01_runtime.py#L636) | 45669 |
| [`_mlx_uses_kernel`](01_runtime.py#L640) | 45673 |

</details>

## Curvature, array indexing and differentiable linear algebra

<details>
<summary>Definitions in 02_linear_algebra.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_curvature_map`](02_linear_algebra.py#L3) | 45687 |
| [`_MLXSegments`](02_linear_algebra.py#L22) | 45706 |
| [`_MLXSegments.__init__`](02_linear_algebra.py#L27) | 45711 |
| [`_MLXSegments.sum`](02_linear_algebra.py#L34) | 45718 |
| [`_MLXSegments.mean`](02_linear_algebra.py#L51) | 45735 |
| [`_MLXSegments.expand`](02_linear_algebra.py#L57) | 45741 |
| [`_MLXForwardSegments`](02_linear_algebra.py#L67) | 45751 |
| [`_MLXForwardSegments.__init__`](02_linear_algebra.py#L73) | 45757 |
| [`_MLXForwardSegments.sum`](02_linear_algebra.py#L87) | 45771 |
| [`_MLXForwardSegments.mean`](02_linear_algebra.py#L93) | 45777 |
| [`_mlx_ordered_take`](02_linear_algebra.py#L97) | 45781 |
| [`_mlx_owned_take`](02_linear_algebra.py#L142) | 45826 |
| [`_mlx_kernel_self_check`](02_linear_algebra.py#L149) | 45833 |
| [`_mlx_is_f64`](02_linear_algebra.py#L188) | 45872 |
| [`_mlx_first`](02_linear_algebra.py#L192) | 45876 |
| [`_mlx_exp64`](02_linear_algebra.py#L197) | 45881 |
| [`_mlx_exp64_jvp`](02_linear_algebra.py#L205) | 45889 |
| [`_mlx_exp64_vjp`](02_linear_algebra.py#L210) | 45894 |
| [`_mlx_exp`](02_linear_algebra.py#L215) | 45899 |
| [`_mlx_sigmoid`](02_linear_algebra.py#L219) | 45903 |
| [`_mlx_silu`](02_linear_algebra.py#L225) | 45909 |
| [`_mlx_tanh`](02_linear_algebra.py#L231) | 45915 |
| [`_mlx_softplus`](02_linear_algebra.py#L235) | 45919 |
| [`_mlx_tan_half`](02_linear_algebra.py#L240) | 45924 |
| [`_mlx_cos64`](02_linear_algebra.py#L246) | 45930 |
| [`_mlx_sin64`](02_linear_algebra.py#L252) | 45936 |
| [`_mlx_cos64_jvp`](02_linear_algebra.py#L258) | 45942 |
| [`_mlx_sin64_jvp`](02_linear_algebra.py#L263) | 45947 |
| [`_mlx_cos64_vjp`](02_linear_algebra.py#L268) | 45952 |
| [`_mlx_sin64_vjp`](02_linear_algebra.py#L273) | 45957 |
| [`_mlx_cos`](02_linear_algebra.py#L277) | 45961 |
| [`_mlx_sin`](02_linear_algebra.py#L281) | 45965 |
| [`_mlx_clamp`](02_linear_algebra.py#L285) | 45969 |
| [`_mlx_fast_layer_norm`](02_linear_algebra.py#L295) | 45979 |
| [`_mlx_smooth_scalar_bound`](02_linear_algebra.py#L304) | 45988 |
| [`_mlx_smooth_equivariant_bound`](02_linear_algebra.py#L309) | 45993 |
| [`_mlx_xcross`](02_linear_algebra.py#L315) | 45999 |
| [`_mlx_erfc_tail_scale`](02_linear_algebra.py#L346) | 46030 |
| [`_mlx_erf64_value`](02_linear_algebra.py#L352) | 46036 |
| [`_mlx_erf64`](02_linear_algebra.py#L387) | 46071 |
| [`_mlx_erf64_vjp`](02_linear_algebra.py#L392) | 46076 |
| [`_mlx_erf64_jvp`](02_linear_algebra.py#L398) | 46082 |
| [`_mlx_elementwise_map`](02_linear_algebra.py#L403) | 46087 |
| [`_mlx_erf`](02_linear_algebra.py#L420) | 46104 |
| [`_mlx_det3`](02_linear_algebra.py#L424) | 46108 |
| [`_mlx_inv3`](02_linear_algebra.py#L433) | 46117 |
| [`_mlx_cholesky_solve`](02_linear_algebra.py#L450) | 46134 |
| [`_mlx_ionic_quadratic`](02_linear_algebra.py#L459) | 46143 |
| [`_mlx_ionic_quadratic_vjp`](02_linear_algebra.py#L464) | 46148 |
| [`_mlx_ionic_quadratic_jvp`](02_linear_algebra.py#L479) | 46163 |
| [`_mlx_spd_solve`](02_linear_algebra.py#L492) | 46176 |
| [`_mlx_spd_solve_vjp`](02_linear_algebra.py#L498) | 46182 |
| [`_mlx_spd_solve_jvp`](02_linear_algebra.py#L507) | 46191 |
| [`_mlx_spd_columns`](02_linear_algebra.py#L517) | 46201 |
| [`_mlx_spd_columns_vjp`](02_linear_algebra.py#L525) | 46209 |
| [`_mlx_spd_solve_map`](02_linear_algebra.py#L533) | 46217 |
| [`_mlx_gershgorin_upper`](02_linear_algebra.py#L550) | 46234 |
| [`_mlx_numpy_of`](02_linear_algebra.py#L572) | 46256 |
| [`_mlx_array_from_numpy`](02_linear_algebra.py#L585) | 46269 |
| [`_mlx_owned_rows`](02_linear_algebra.py#L589) | 46273 |
| [`_mlx_segments`](02_linear_algebra.py#L598) | 46282 |
| [`_MLXDenseLayout`](02_linear_algebra.py#L612) | 46296 |
| [`_mlx_helmert`](02_linear_algebra.py#L628) | 46312 |
| [`_mlx_torch_helmert`](02_linear_algebra.py#L637) | 46321 |

</details>

## Atomic graphs, spin pairs and static model specifications

<details>
<summary>Definitions in 03_graph_inputs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXGraphInputs`](03_graph_inputs.py#L4) | 46337 |
| [`_mlx_build_inputs`](03_graph_inputs.py#L62) | 46395 |
| [`_mlx_build_spin_candidates`](03_graph_inputs.py#L246) | 46579 |
| [`_mlx_attach_pair_images`](03_graph_inputs.py#L272) | 46605 |
| [`_mlx_torch_center_images`](03_graph_inputs.py#L283) | 46616 |
| [`_mlx_torch_pair_images`](03_graph_inputs.py#L298) | 46631 |
| [`_mlx_build_dense_layout`](03_graph_inputs.py#L324) | 46657 |
| [`_mlx_to_dense`](03_graph_inputs.py#L369) | 46702 |
| [`_mlx_from_dense`](03_graph_inputs.py#L377) | 46710 |
| [`_mlx_linear`](03_graph_inputs.py#L403) | 46736 |
| [`_mlx_mlp`](03_graph_inputs.py#L413) | 46746 |
| [`_mlx_layer_norm`](03_graph_inputs.py#L418) | 46751 |
| [`_mlx_channel_linear`](03_graph_inputs.py#L422) | 46755 |
| [`_MLXCoreSpec`](03_graph_inputs.py#L431) | 46764 |
| [`_MLXModelSpec`](03_graph_inputs.py#L447) | 46780 |
| [`_mlx_core_spec`](03_graph_inputs.py#L535) | 46868 |
| [`_live_band_geometry`](03_graph_inputs.py#L566) | 46899 |
| [`_uses_linear_work`](03_graph_inputs.py#L578) | 46911 |
| [`_mlx_spec_from_torch`](03_graph_inputs.py#L583) | 46916 |

</details>

## MLX message passing and local energy evaluation

<details>
<summary>Definitions in 04_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXCtx`](04_propagation.py#L7) | 47039 |
| [`_mlx_axis_ratio`](04_propagation.py#L22) | 47054 |
| [`_MLXGeometry`](04_propagation.py#L35) | 47067 |
| [`_MLXGeometry.readout_axis`](04_propagation.py#L51) | 47083 |
| [`_mlx_make_geometry`](04_propagation.py#L64) | 47096 |
| [`_mlx_core_cutoff`](04_propagation.py#L89) | 47121 |
| [`_mlx_radial_basis`](04_propagation.py#L103) | 47135 |
| [`_mlx_gate`](04_propagation.py#L121) | 47153 |
| [`_mlx_block_so3`](04_propagation.py#L125) | 47157 |
| [`_mlx_block_o3`](04_propagation.py#L161) | 47193 |
| [`_mlx_o3_update_sites`](04_propagation.py#L247) | 47279 |
| [`_mlx_element_encoder`](04_propagation.py#L279) | 47311 |
| [`_mlx_core_embedding`](04_propagation.py#L300) | 47332 |
| [`_mlx_core_rbf`](04_propagation.py#L331) | 47363 |
| [`_mlx_ground_bonds`](04_propagation.py#L342) | 47374 |
| [`_mlx_run_core`](04_propagation.py#L354) | 47386 |
| [`_mlx_l1_read_energy`](04_propagation.py#L400) | 47432 |
| [`_mlx_l1_state`](04_propagation.py#L415) | 47447 |
| [`_mlx_ground_forward`](04_propagation.py#L432) | 47464 |
| [`_mlx_adapt_features`](04_propagation.py#L446) | 47478 |
| [`_mlx_response_components`](04_propagation.py#L461) | 47493 |
| [`_mlx_wavefunction_forward`](04_propagation.py#L498) | 47530 |
| [`_mlx_cell_fill`](04_propagation.py#L507) | 47539 |
| [`_mlx_minimal_image_rel`](04_propagation.py#L517) | 47549 |

</details>

## Periodic images, electrostatic solvers and spin conditioning

<details>
<summary>Definitions in 05_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_metric_images`](05_electrostatics.py#L6) | 47569 |
| [`_mlx_pair_moments`](05_electrostatics.py#L27) | 47590 |
| [`_mlx_dense_pair_vectors`](05_electrostatics.py#L37) | 47600 |
| [`_mlx_ewald_tables`](05_electrostatics.py#L53) | 47616 |
| [`_mlx_ewald_kernel`](05_electrostatics.py#L104) | 47667 |
| [`_mlx_qeq_gaussian_widths`](05_electrostatics.py#L171) | 47734 |
| [`_mlx_sheet_geometry`](05_electrostatics.py#L182) | 47745 |
| [`_mlx_gaussian_qeq_kernel`](05_electrostatics.py#L210) | 47773 |
| [`_mlx_ew3dc_rank1`](05_electrostatics.py#L236) | 47799 |
| [`_mlx_wire_ewald_kernel`](05_electrostatics.py#L280) | 47843 |
| [`_mlx_qeq_forward`](05_electrostatics.py#L303) | 47866 |
| [`_mlx_polarization_forward`](05_electrostatics.py#L453) | 48016 |
| [`_mlx_edge_readout`](05_electrostatics.py#L527) | 48090 |
| [`_mlx_band_graph`](05_electrostatics.py#L577) | 48140 |
| [`_mlx_edge_indices`](05_electrostatics.py#L593) | 48156 |
| [`_mlx_spin_forward`](05_electrostatics.py#L598) | 48161 |
| [`_mlx_spin_condition`](05_electrostatics.py#L658) | 48221 |
| [`_mlx_deform`](05_electrostatics.py#L671) | 48234 |
| [`_mlx_dual_layer_terms`](05_electrostatics.py#L690) | 48253 |
| [`_mlx_binding`](05_electrostatics.py#L740) | 48303 |
| [`_mlx_ground_auxiliary_heads`](05_electrostatics.py#L748) | 48311 |
| [`_MLXMixedFlags`](05_electrostatics.py#L773) | 48336 |
| [`_mlx_periodic_geometry`](05_electrostatics.py#L782) | 48345 |
| [`_mlx_harmonic_l4`](05_electrostatics.py#L794) | 48357 |

</details>

## Elastic, optical and spectral observables

<details>
<summary>Definitions in 06_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_elastic_forward`](06_response.py#L3) | 48361 |
| [`_mlx_domain_and_spin`](06_response.py#L45) | 48403 |
| [`_mlx_symmetrize_rank3`](06_response.py#L92) | 48450 |
| [`_mlx_optical_terms`](06_response.py#L102) | 48460 |
| [`_mlx_spectral_readouts`](06_response.py#L457) | 48815 |

</details>

## Coupled energy terms, augmented inputs and dispersion

<details>
<summary>Definitions in 07_energy.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_mixed_terms`](07_energy.py#L3) | 48876 |
| [`_MLXRequest`](07_energy.py#L262) | 49135 |
| [`_mlx_np_dtype`](07_energy.py#L276) | 49149 |
| [`_mlx_to_mx`](07_energy.py#L280) | 49153 |
| [`_mlx_to_torch`](07_energy.py#L301) | 49174 |
| [`_MLXAugmentationTape`](07_energy.py#L314) | 49187 |
| [`_MLXAugmentationTape.__init__`](07_energy.py#L322) | 49195 |
| [`_MLXAugmentationTape.begin`](07_energy.py#L329) | 49202 |
| [`_MLXAugmentationTape.__call__`](07_energy.py#L333) | 49206 |
| [`_MLXD4Bridge`](07_energy.py#L360) | 49233 |
| [`_MLXD4Bridge.__init__`](07_energy.py#L370) | 49243 |
| [`_MLXD4Bridge._numbers`](07_energy.py#L374) | 49247 |
| [`_MLXD4Bridge.__call__`](07_energy.py#L381) | 49254 |
| [`_mlx_tree_arrays`](07_energy.py#L497) | 49370 |
| [`_mlx_stress_from_gradient`](07_energy.py#L511) | 49384 |
| [`_mlx_sheet_stress_from_gradient`](07_energy.py#L515) | 49388 |
| [`_mlx_wire_stress_from_gradient`](07_energy.py#L519) | 49392 |

</details>

## Evaluation of observables and their derivatives

<details>
<summary>Definitions in 08_evaluation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXEvaluation`](08_evaluation.py#L3) | 49399 |
| [`_MLXEvaluation.__init__`](08_evaluation.py#L6) | 49402 |
| [`_MLXEvaluation._terms`](08_evaluation.py#L20) | 49416 |
| [`_MLXEvaluation._aug_hook`](08_evaluation.py#L41) | 49437 |
| [`_MLXEvaluation.jobs`](08_evaluation.py#L52) | 49448 |
| [`_MLXEvaluation._magneto_active`](08_evaluation.py#L84) | 49480 |
| [`_MLXEvaluation._magneto_activity`](08_evaluation.py#L88) | 49484 |
| [`_MLXEvaluation.run_job`](08_evaluation.py#L91) | 49487 |
| [`_MLXEvaluation.finalize`](08_evaluation.py#L312) | 49708 |
| [`_MLXEvaluation.job_outputs`](08_evaluation.py#L368) | 49764 |
| [`_MLXEvaluation.compute`](08_evaluation.py#L387) | 49783 |
| [`_MLXEvaluation.fused_rows`](08_evaluation.py#L417) | 49813 |
| [`_MLXEvaluation._run_fused`](08_evaluation.py#L434) | 49830 |

</details>

## Vector–Jacobian products and the PyTorch gradient interface

<details>
<summary>Definitions in 09_pullback.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_MLXBridgeFunction`](09_pullback.py#L6) | 49913 |
| [`_MLXBridgeFunction.forward`](09_pullback.py#L8) | 49915 |
| [`_MLXBridgeFunction.backward`](09_pullback.py#L15) | 49922 |
| [`_MLXTrainingCall`](09_pullback.py#L28) | 49935 |
| [`_MLXTrainingCall.__init__`](09_pullback.py#L29) | 49936 |
| [`_MLXTrainingCall._P`](09_pullback.py#L45) | 49952 |
| [`_MLXTrainingCall._trainable_values`](09_pullback.py#L50) | 49957 |
| [`_MLXTrainingCall.forward_tensors`](09_pullback.py#L53) | 49960 |
| [`_MLXTrainingCall.backward_tensors`](09_pullback.py#L80) | 49987 |
| [`_mlx_unbound_engine`](09_pullback.py#L241) | 50148 |
| [`_MLXFrontend`](09_pullback.py#L245) | 50152 |
| [`_MLXFrontend.__getattr__`](09_pullback.py#L255) | 50162 |

</details>

## Engine binding, execution and parameter synchronization

<details>
<summary>Definitions in 10_engine.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MLXEngine`](10_engine.py#L3) | 50169 |
| [`MLXEngine.__init__`](10_engine.py#L6) | 50172 |
| [`MLXEngine.__deepcopy__`](10_engine.py#L56) | 50222 |
| [`MLXEngine.__reduce__`](10_engine.py#L59) | 50225 |
| [`MLXEngine.sync_weights`](10_engine.py#L65) | 50231 |
| [`MLXEngine.device_for`](10_engine.py#L93) | 50259 |
| [`MLXEngine._device_scope`](10_engine.py#L113) | 50279 |
| [`MLXEngine.fusion_enabled`](10_engine.py#L116) | 50282 |
| [`MLXEngine._options`](10_engine.py#L136) | 50302 |
| [`MLXEngine._plan`](10_engine.py#L156) | 50322 |
| [`MLXEngine._prepare_inputs`](10_engine.py#L198) | 50364 |
| [`MLXEngine._flatten`](10_engine.py#L345) | 50511 |
| [`MLXEngine._eval_grad_keys`](10_engine.py#L359) | 50525 |
| [`MLXEngine.forward`](10_engine.py#L416) | 50582 |
| [`MLXEngine._forward`](10_engine.py#L420) | 50586 |
| [`MLXEngine._assemble`](10_engine.py#L489) | 50655 |
| [`mlx_model_fingerprint`](10_engine.py#L691) | 50857 |
| [`mlx_bind_engine`](10_engine.py#L728) | 50894 |
| [`mlx_unbind_engine`](10_engine.py#L735) | 50901 |
| [`mlx_engine_of`](10_engine.py#L741) | 50907 |

</details>

## TorchScript ground-state blocks and SevenNet export

<details>
<summary>Definitions in 11_torchscript.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PortableBlock`](11_torchscript.py#L14) | 50923 |
| [`_PortableBlockO3`](11_torchscript.py#L18) | 50927 |
| [`_FastEquivariantCoreTS`](11_torchscript.py#L22) | 50931 |
| [`_FastEquivariantCoreTS.__init__`](11_torchscript.py#L23) | 50932 |
| [`_FastEquivariantCoreTS._rbf`](11_torchscript.py#L45) | 50954 |
| [`_FastEquivariantCoreTS.forward`](11_torchscript.py#L52) | 50961 |
| [`_FastEquivariantCoreO3TS`](11_torchscript.py#L70) | 50979 |
| [`_FastEquivariantCoreO3TS.__init__`](11_torchscript.py#L71) | 50980 |
| [`_FastEquivariantCoreO3TS._rbf`](11_torchscript.py#L117) | 51026 |
| [`_FastEquivariantCoreO3TS.forward`](11_torchscript.py#L124) | 51033 |
| [`_E3MUGroundModelSO3TS`](11_torchscript.py#L151) | 51060 |
| [`_E3MUGroundModelSO3TS.__init__`](11_torchscript.py#L152) | 51061 |
| [`_E3MUGroundModelSO3TS.forward`](11_torchscript.py#L177) | 51086 |
| [`_E3MUGroundModelO3TS`](11_torchscript.py#L201) | 51110 |
| [`_E3MUGroundModelO3TS.__init__`](11_torchscript.py#L202) | 51111 |
| [`_E3MUGroundModelO3TS.forward`](11_torchscript.py#L232) | 51141 |
| [`E3MUAsSevenNetTorchScriptModel`](11_torchscript.py#L252) | 51161 |
| [`E3MUAsSevenNetTorchScriptModel.__init__`](11_torchscript.py#L254) | 51163 |
| [`E3MUAsSevenNetTorchScriptModel.forward`](11_torchscript.py#L258) | 51167 |
| [`E3MUAsSevenNetTorchScriptModelO3`](11_torchscript.py#L286) | 51195 |
| [`E3MUAsSevenNetTorchScriptModelO3.__init__`](11_torchscript.py#L288) | 51197 |
| [`E3MUAsSevenNetTorchScriptModelO3.forward`](11_torchscript.py#L292) | 51201 |
| [`export_sevennet_torchscript`](11_torchscript.py#L320) | 51229 |

</details>
