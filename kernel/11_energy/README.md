# Coupled energy, forces and fields

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_potential.py`](01_potential.py) | 39156–39674 | Socket registration, atomic energies and response adapters |
| [`02_derivatives.py`](02_derivatives.py) | 39675–40389 | Electric fields, differentiable geometry, forces and stresses |
| [`03_electrostatics.py`](03_electrostatics.py) | 40390–41086 | Coulomb kernels, constrained charges and numerical stability |
| [`04_polarization.py`](04_polarization.py) | 41087–41278 | Induced dipoles and self-consistent polarization |
| [`05_dispersion_data.py`](05_dispersion_data.py) | 41279–41879 | Embedded reference coefficients for D4 dispersion |
| [`06_dispersion.py`](06_dispersion.py) | 41880–42139 | Molecular and periodic dispersion energies |
| [`07_magnetism.py`](07_magnetism.py) | 42140–42428 | Exchange, anisotropy and spin–orbit interactions |
| [`08_field_model.py`](08_field_model.py) | 42429–43254 | Electric response and energy derivatives in the two-layer model |
| [`09_checkpoints.py`](09_checkpoints.py) | 43255–43610 | Checkpoint loading, configuration migration and parameter transfer |
| [`10_coupled_model.py`](10_coupled_model.py) | 43611–44944 | Charge and spin feedback, the total energy and its derivatives |

## Socket registration, atomic energies and response adapters

<details>
<summary>Definitions in 01_potential.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_default_socket_registry`](01_potential.py#L3) | 39158 |
| [`unified_state_mapping`](01_potential.py#L22) | 39177 |
| [`_moment_topology`](01_potential.py#L57) | 39212 |
| [`_moment_edge_torch`](01_potential.py#L67) | 39222 |
| [`_moment_torch`](01_potential.py#L85) | 39240 |
| [`_moment_invariants_torch`](01_potential.py#L91) | 39246 |
| [`_moment_edge_mlx`](01_potential.py#L103) | 39258 |
| [`_moment_basis`](01_potential.py#L119) | 39274 |
| [`_moment_invariants_mlx`](01_potential.py#L126) | 39281 |
| [`_moment_layout`](01_potential.py#L137) | 39292 |
| [`_moment_energy`](01_potential.py#L168) | 39323 |
| [`UniversalL1Potential`](01_potential.py#L186) | 39341 |
| [`UniversalL1Potential.__init__`](01_potential.py#L196) | 39351 |
| [`UniversalL1Potential._load_from_state_dict`](01_potential.py#L229) | 39384 |
| [`UniversalL1Potential._features`](01_potential.py#L234) | 39389 |
| [`UniversalL1Potential.reference_energy_delta`](01_potential.py#L246) | 39401 |
| [`UniversalL1Potential.read_energy`](01_potential.py#L263) | 39418 |
| [`UniversalL1Potential.forward`](01_potential.py#L286) | 39441 |
| [`BackupGroundModel`](01_potential.py#L370) | 39525 |
| [`BackupGroundModel.__init__`](01_potential.py#L373) | 39528 |
| [`EquivariantAdapter`](01_potential.py#L378) | 39533 |
| [`EquivariantAdapter.__init__`](01_potential.py#L389) | 39544 |
| [`EquivariantAdapter.forward`](01_potential.py#L402) | 39557 |
| [`_bounded_atomic_alpha`](01_potential.py#L417) | 39572 |
| [`BackupResponseModel`](01_potential.py#L436) | 39591 |
| [`BackupResponseModel.__init__`](01_potential.py#L444) | 39599 |
| [`BackupResponseModel.forward_components`](01_potential.py#L466) | 39621 |
| [`BackupResponseModel.forward`](01_potential.py#L513) | 39668 |

</details>

## Electric fields, differentiable geometry, forces and stresses

<details>
<summary>Definitions in 02_derivatives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_batch_num_graphs`](02_derivatives.py#L3) | 39677 |
| [`_batch_field`](02_derivatives.py#L9) | 39683 |
| [`_batch_total_charge`](02_derivatives.py#L22) | 39696 |
| [`_batch_atomic_numbers`](02_derivatives.py#L34) | 39708 |
| [`_orthogonal_cell_fill`](02_derivatives.py#L43) | 39717 |
| [`_complete_nonperiodic_cell`](02_derivatives.py#L90) | 39764 |
| [`_image_partition`](02_derivatives.py#L99) | 39773 |
| [`_metric_image_plan`](02_derivatives.py#L117) | 39791 |
| [`_metric_image_bytes`](02_derivatives.py#L131) | 39805 |
| [`_charge_flow_frames`](02_derivatives.py#L198) | 39872 |
| [`_metric_pair_moments`](02_derivatives.py#L223) | 39897 |
| [`_torch_pair_moments`](02_derivatives.py#L247) | 39921 |
| [`_charge_branch_images`](02_derivatives.py#L257) | 39931 |
| [`_charge_displacements`](02_derivatives.py#L264) | 39938 |
| [`_minimum_image_pair_matrix`](02_derivatives.py#L268) | 39942 |
| [`_batch_cell_pbc`](02_derivatives.py#L287) | 39961 |
| [`_graph_cell_pbc`](02_derivatives.py#L299) | 39973 |
| [`_DifferentiableGeometryState`](02_derivatives.py#L305) | 39979 |
| [`_DifferentiableGeometryState.restore`](02_derivatives.py#L318) | 39992 |
| [`_prepare_differentiable_geometry`](02_derivatives.py#L325) | 39999 |
| [`_l1_sheet_geometry`](02_derivatives.py#L425) | 40099 |
| [`_l1_sheet_frame`](02_derivatives.py#L435) | 40109 |
| [`_l1_wire_geometry`](02_derivatives.py#L445) | 40119 |
| [`_l1_wire_stress`](02_derivatives.py#L461) | 40135 |
| [`_l1_periodic_geometry`](02_derivatives.py#L468) | 40142 |
| [`_l1_volume_stress`](02_derivatives.py#L475) | 40149 |
| [`_l1_sheet_stress`](02_derivatives.py#L481) | 40155 |
| [`_l1_energy_gradients`](02_derivatives.py#L487) | 40161 |
| [`_stress_from_energy_component`](02_derivatives.py#L497) | 40171 |
| [`_charge_tangents_torch`](02_derivatives.py#L517) | 40191 |
| [`_periodic_charge_flow_torch`](02_derivatives.py#L567) | 40241 |
| [`_piezoelectric_from_dipole`](02_derivatives.py#L618) | 40292 |
| [`_conservative_geometry_derivatives`](02_derivatives.py#L661) | 40335 |

</details>

## Coulomb kernels, constrained charges and numerical stability

<details>
<summary>Definitions in 03_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_smooth_stability_shift`](03_electrostatics.py#L3) | 40392 |
| [`_wire_rule`](03_electrostatics.py#L67) | 40456 |
| [`_wire_ewald`](03_electrostatics.py#L72) | 40461 |
| [`_gaussian_qeq_widths`](03_electrostatics.py#L138) | 40527 |
| [`_gaussian_qeq_modes`](03_electrostatics.py#L143) | 40532 |
| [`_gaussian_qeq_gram`](03_electrostatics.py#L159) | 40548 |
| [`_gaussian_qeq_molecular`](03_electrostatics.py#L183) | 40572 |
| [`_open_green_enabled`](03_electrostatics.py#L196) | 40585 |
| [`_mixed_reciprocal_plan`](03_electrostatics.py#L203) | 40592 |
| [`_open_reciprocal_frame`](03_electrostatics.py#L219) | 40608 |
| [`_open_transverse`](03_electrostatics.py#L247) | 40636 |
| [`_gaussian_open_green`](03_electrostatics.py#L285) | 40674 |
| [`_torch_open_green`](03_electrostatics.py#L356) | 40745 |
| [`_mlx_open_green`](03_electrostatics.py#L362) | 40751 |
| [`DifferentiableQEq`](03_electrostatics.py#L383) | 40772 |
| [`DifferentiableQEq.__init__`](03_electrostatics.py#L386) | 40775 |
| [`DifferentiableQEq._half_pairs`](03_electrostatics.py#L404) | 40793 |
| [`DifferentiableQEq._neutral_helmert_basis`](03_electrostatics.py#L411) | 40800 |
| [`DifferentiableQEq._kernel`](03_electrostatics.py#L428) | 40817 |
| [`DifferentiableQEq._wire_ewald_kernel`](03_electrostatics.py#L446) | 40835 |
| [`DifferentiableQEq._ew3dc_rank1`](03_electrostatics.py#L473) | 40862 |
| [`DifferentiableQEq._base_kernel`](03_electrostatics.py#L507) | 40896 |
| [`DifferentiableQEq.forward`](03_electrostatics.py#L559) | 40948 |
| [`_scp_atomic_factor`](03_electrostatics.py#L671) | 41060 |

</details>

## Induced dipoles and self-consistent polarization

<details>
<summary>Definitions in 04_polarization.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SelfConsistentPolarization`](04_polarization.py#L3) | 41089 |
| [`SelfConsistentPolarization.__init__`](04_polarization.py#L6) | 41092 |
| [`SelfConsistentPolarization._interaction_tensor`](04_polarization.py#L22) | 41108 |
| [`SelfConsistentPolarization._fields`](04_polarization.py#L64) | 41150 |
| [`SelfConsistentPolarization.forward`](04_polarization.py#L79) | 41165 |

</details>

## Molecular and periodic dispersion energies

<details>
<summary>Definitions in 06_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_d4_builtin`](06_dispersion.py#L4) | 41883 |
| [`_d4_parameters`](06_dispersion.py#L13) | 41892 |
| [`_require_molecular_d4`](06_dispersion.py#L21) | 41900 |
| [`_d4_element_reference`](06_dispersion.py#L28) | 41907 |
| [`_d4_quadrature`](06_dispersion.py#L54) | 41933 |
| [`_d4_periodic_layout`](06_dispersion.py#L65) | 41944 |
| [`_periodic_d4_energy`](06_dispersion.py#L99) | 41978 |
| [`D4DispersionLayer`](06_dispersion.py#L160) | 42039 |
| [`D4DispersionLayer._load_from_state_dict`](06_dispersion.py#L165) | 42044 |
| [`D4DispersionLayer._save_to_state_dict`](06_dispersion.py#L170) | 42049 |
| [`D4DispersionLayer.__init__`](06_dispersion.py#L178) | 42057 |
| [`D4DispersionLayer.forward`](06_dispersion.py#L186) | 42065 |

</details>

## Exchange, anisotropy and spin–orbit interactions

<details>
<summary>Definitions in 07_magnetism.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_spin_bond_representatives`](07_magnetism.py#L7) | 42146 |
| [`TimeReversalSpinHamiltonian`](07_magnetism.py#L19) | 42158 |
| [`TimeReversalSpinHamiltonian.__init__`](07_magnetism.py#L22) | 42161 |
| [`TimeReversalSpinHamiltonian.forward`](07_magnetism.py#L56) | 42195 |
| [`WavefunctionHamiltonianHead`](07_magnetism.py#L136) | 42275 |
| [`WavefunctionHamiltonianHead.__init__`](07_magnetism.py#L164) | 42303 |
| [`WavefunctionHamiltonianHead.forward`](07_magnetism.py#L197) | 42336 |
| [`_restore_whole_response_extensions`](07_magnetism.py#L216) | 42355 |
| [`_refresh_harmonic_bases`](07_magnetism.py#L260) | 42399 |

</details>

## Electric response and energy derivatives in the two-layer model

<details>
<summary>Definitions in 08_field_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DualLayerFieldModel`](08_field_model.py#L3) | 42431 |
| [`DualLayerFieldModel.__init__`](08_field_model.py#L10) | 42438 |
| [`DualLayerFieldModel._restore_electrostatic_convention`](08_field_model.py#L37) | 42465 |
| [`DualLayerFieldModel._apply`](08_field_model.py#L45) | 42473 |
| [`DualLayerFieldModel._load_from_state_dict`](08_field_model.py#L55) | 42483 |
| [`DualLayerFieldModel._ground_modules`](08_field_model.py#L71) | 42499 |
| [`DualLayerFieldModel.train`](08_field_model.py#L74) | 42502 |
| [`DualLayerFieldModel.freeze_ground`](08_field_model.py#L84) | 42512 |
| [`DualLayerFieldModel.unfreeze_ground`](08_field_model.py#L89) | 42517 |
| [`DualLayerFieldModel._response_modules`](08_field_model.py#L93) | 42521 |
| [`DualLayerFieldModel.freeze_response`](08_field_model.py#L96) | 42524 |
| [`DualLayerFieldModel.unfreeze_response`](08_field_model.py#L102) | 42530 |
| [`DualLayerFieldModel.save`](08_field_model.py#L107) | 42535 |
| [`DualLayerFieldModel.load`](08_field_model.py#L134) | 42562 |
| [`DualLayerFieldModel.forward`](08_field_model.py#L573) | 43001 |

</details>

## Checkpoint loading, configuration migration and parameter transfer

<details>
<summary>Definitions in 09_checkpoints.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_checkpoint_safe`](09_checkpoints.py#L3) | 43257 |
| [`_model_uses_mixed_granularity`](09_checkpoints.py#L17) | 43271 |
| [`_check_quantum_checkpoint`](09_checkpoints.py#L33) | 43287 |
| [`_copy_matching_pretrained_weights`](09_checkpoints.py#L83) | 43337 |
| [`_initialize_model_from_checkpoint`](09_checkpoints.py#L254) | 43508 |

</details>

## Charge and spin feedback, the total energy and its derivatives

<details>
<summary>Definitions in 10_coupled_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MixedGranularityE3GNN`](10_coupled_model.py#L3) | 43613 |
| [`MixedGranularityE3GNN.__init__`](10_coupled_model.py#L6) | 43616 |
| [`MixedGranularityE3GNN.set_active_sockets`](10_coupled_model.py#L86) | 43696 |
| [`MixedGranularityE3GNN.socket_states`](10_coupled_model.py#L106) | 43716 |
| [`MixedGranularityE3GNN.socket_stage_sets`](10_coupled_model.py#L110) | 43720 |
| [`MixedGranularityE3GNN.set_training_stage`](10_coupled_model.py#L124) | 43734 |
| [`MixedGranularityE3GNN.ground_auxiliary`](10_coupled_model.py#L137) | 43747 |
| [`MixedGranularityE3GNN._optical_terms`](10_coupled_model.py#L167) | 43777 |
| [`MixedGranularityE3GNN._ground_modules`](10_coupled_model.py#L282) | 43892 |
| [`MixedGranularityE3GNN.freeze_ground`](10_coupled_model.py#L289) | 43899 |
| [`MixedGranularityE3GNN.unfreeze_ground`](10_coupled_model.py#L295) | 43905 |
| [`MixedGranularityE3GNN._response_modules`](10_coupled_model.py#L301) | 43911 |
| [`MixedGranularityE3GNN.bind_optical_position`](10_coupled_model.py#L308) | 43918 |
| [`MixedGranularityE3GNN.optical_position_sha256`](10_coupled_model.py#L337) | 43947 |
| [`MixedGranularityE3GNN._save_to_state_dict`](10_coupled_model.py#L341) | 43951 |
| [`MixedGranularityE3GNN._load_from_state_dict`](10_coupled_model.py#L349) | 43959 |
| [`MixedGranularityE3GNN.save`](10_coupled_model.py#L360) | 43970 |
| [`MixedGranularityE3GNN.load`](10_coupled_model.py#L382) | 43992 |
| [`MixedGranularityE3GNN._neutralize`](10_coupled_model.py#L399) | 44009 |
| [`MixedGranularityE3GNN._spin_pair_scalar`](10_coupled_model.py#L405) | 44015 |
| [`MixedGranularityE3GNN._spin_condition`](10_coupled_model.py#L412) | 44022 |
| [`MixedGranularityE3GNN._domain_and_spin`](10_coupled_model.py#L423) | 44033 |
| [`MixedGranularityE3GNN.forward`](10_coupled_model.py#L516) | 44126 |
| [`MixedGranularityE3GNN._forward_coupled_torch`](10_coupled_model.py#L609) | 44219 |

</details>
