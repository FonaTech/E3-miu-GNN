# Coupled energy, forces and fields

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_potential.py`](01_potential.py) | 39245–39763 | Socket registration, atomic energies and response adapters |
| [`02_derivatives.py`](02_derivatives.py) | 39764–40478 | Electric fields, differentiable geometry, forces and stresses |
| [`03_electrostatics.py`](03_electrostatics.py) | 40479–41175 | Coulomb kernels, constrained charges and numerical stability |
| [`04_polarization.py`](04_polarization.py) | 41176–41367 | Induced dipoles and self-consistent polarization |
| [`05_dispersion_data.py`](05_dispersion_data.py) | 41368–41968 | Embedded reference coefficients for D4 dispersion |
| [`06_dispersion.py`](06_dispersion.py) | 41969–42228 | Molecular and periodic dispersion energies |
| [`07_magnetism.py`](07_magnetism.py) | 42229–42517 | Exchange, anisotropy and spin–orbit interactions |
| [`08_field_model.py`](08_field_model.py) | 42518–43343 | Electric response and energy derivatives in the two-layer model |
| [`09_checkpoints.py`](09_checkpoints.py) | 43344–43699 | Checkpoint loading, configuration migration and parameter transfer |
| [`10_coupled_model.py`](10_coupled_model.py) | 43700–45033 | Charge and spin feedback, the total energy and its derivatives |

## Socket registration, atomic energies and response adapters

<details>
<summary>Definitions in 01_potential.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_default_socket_registry`](01_potential.py#L3) | 39247 |
| [`unified_state_mapping`](01_potential.py#L22) | 39266 |
| [`_moment_topology`](01_potential.py#L57) | 39301 |
| [`_moment_edge_torch`](01_potential.py#L67) | 39311 |
| [`_moment_torch`](01_potential.py#L85) | 39329 |
| [`_moment_invariants_torch`](01_potential.py#L91) | 39335 |
| [`_moment_edge_mlx`](01_potential.py#L103) | 39347 |
| [`_moment_basis`](01_potential.py#L119) | 39363 |
| [`_moment_invariants_mlx`](01_potential.py#L126) | 39370 |
| [`_moment_layout`](01_potential.py#L137) | 39381 |
| [`_moment_energy`](01_potential.py#L168) | 39412 |
| [`UniversalL1Potential`](01_potential.py#L186) | 39430 |
| [`UniversalL1Potential.__init__`](01_potential.py#L196) | 39440 |
| [`UniversalL1Potential._load_from_state_dict`](01_potential.py#L229) | 39473 |
| [`UniversalL1Potential._features`](01_potential.py#L234) | 39478 |
| [`UniversalL1Potential.reference_energy_delta`](01_potential.py#L246) | 39490 |
| [`UniversalL1Potential.read_energy`](01_potential.py#L263) | 39507 |
| [`UniversalL1Potential.forward`](01_potential.py#L286) | 39530 |
| [`BackupGroundModel`](01_potential.py#L370) | 39614 |
| [`BackupGroundModel.__init__`](01_potential.py#L373) | 39617 |
| [`EquivariantAdapter`](01_potential.py#L378) | 39622 |
| [`EquivariantAdapter.__init__`](01_potential.py#L389) | 39633 |
| [`EquivariantAdapter.forward`](01_potential.py#L402) | 39646 |
| [`_bounded_atomic_alpha`](01_potential.py#L417) | 39661 |
| [`BackupResponseModel`](01_potential.py#L436) | 39680 |
| [`BackupResponseModel.__init__`](01_potential.py#L444) | 39688 |
| [`BackupResponseModel.forward_components`](01_potential.py#L466) | 39710 |
| [`BackupResponseModel.forward`](01_potential.py#L513) | 39757 |

</details>

## Electric fields, differentiable geometry, forces and stresses

<details>
<summary>Definitions in 02_derivatives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_batch_num_graphs`](02_derivatives.py#L3) | 39766 |
| [`_batch_field`](02_derivatives.py#L9) | 39772 |
| [`_batch_total_charge`](02_derivatives.py#L22) | 39785 |
| [`_batch_atomic_numbers`](02_derivatives.py#L34) | 39797 |
| [`_orthogonal_cell_fill`](02_derivatives.py#L43) | 39806 |
| [`_complete_nonperiodic_cell`](02_derivatives.py#L90) | 39853 |
| [`_image_partition`](02_derivatives.py#L99) | 39862 |
| [`_metric_image_plan`](02_derivatives.py#L117) | 39880 |
| [`_metric_image_bytes`](02_derivatives.py#L131) | 39894 |
| [`_charge_flow_frames`](02_derivatives.py#L198) | 39961 |
| [`_metric_pair_moments`](02_derivatives.py#L223) | 39986 |
| [`_torch_pair_moments`](02_derivatives.py#L247) | 40010 |
| [`_charge_branch_images`](02_derivatives.py#L257) | 40020 |
| [`_charge_displacements`](02_derivatives.py#L264) | 40027 |
| [`_minimum_image_pair_matrix`](02_derivatives.py#L268) | 40031 |
| [`_batch_cell_pbc`](02_derivatives.py#L287) | 40050 |
| [`_graph_cell_pbc`](02_derivatives.py#L299) | 40062 |
| [`_DifferentiableGeometryState`](02_derivatives.py#L305) | 40068 |
| [`_DifferentiableGeometryState.restore`](02_derivatives.py#L318) | 40081 |
| [`_prepare_differentiable_geometry`](02_derivatives.py#L325) | 40088 |
| [`_l1_sheet_geometry`](02_derivatives.py#L425) | 40188 |
| [`_l1_sheet_frame`](02_derivatives.py#L435) | 40198 |
| [`_l1_wire_geometry`](02_derivatives.py#L445) | 40208 |
| [`_l1_wire_stress`](02_derivatives.py#L461) | 40224 |
| [`_l1_periodic_geometry`](02_derivatives.py#L468) | 40231 |
| [`_l1_volume_stress`](02_derivatives.py#L475) | 40238 |
| [`_l1_sheet_stress`](02_derivatives.py#L481) | 40244 |
| [`_l1_energy_gradients`](02_derivatives.py#L487) | 40250 |
| [`_stress_from_energy_component`](02_derivatives.py#L497) | 40260 |
| [`_charge_tangents_torch`](02_derivatives.py#L517) | 40280 |
| [`_periodic_charge_flow_torch`](02_derivatives.py#L567) | 40330 |
| [`_piezoelectric_from_dipole`](02_derivatives.py#L618) | 40381 |
| [`_conservative_geometry_derivatives`](02_derivatives.py#L661) | 40424 |

</details>

## Coulomb kernels, constrained charges and numerical stability

<details>
<summary>Definitions in 03_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_smooth_stability_shift`](03_electrostatics.py#L3) | 40481 |
| [`_wire_rule`](03_electrostatics.py#L67) | 40545 |
| [`_wire_ewald`](03_electrostatics.py#L72) | 40550 |
| [`_gaussian_qeq_widths`](03_electrostatics.py#L138) | 40616 |
| [`_gaussian_qeq_modes`](03_electrostatics.py#L143) | 40621 |
| [`_gaussian_qeq_gram`](03_electrostatics.py#L159) | 40637 |
| [`_gaussian_qeq_molecular`](03_electrostatics.py#L183) | 40661 |
| [`_open_green_enabled`](03_electrostatics.py#L196) | 40674 |
| [`_mixed_reciprocal_plan`](03_electrostatics.py#L203) | 40681 |
| [`_open_reciprocal_frame`](03_electrostatics.py#L219) | 40697 |
| [`_open_transverse`](03_electrostatics.py#L247) | 40725 |
| [`_gaussian_open_green`](03_electrostatics.py#L285) | 40763 |
| [`_torch_open_green`](03_electrostatics.py#L356) | 40834 |
| [`_mlx_open_green`](03_electrostatics.py#L362) | 40840 |
| [`DifferentiableQEq`](03_electrostatics.py#L383) | 40861 |
| [`DifferentiableQEq.__init__`](03_electrostatics.py#L386) | 40864 |
| [`DifferentiableQEq._half_pairs`](03_electrostatics.py#L404) | 40882 |
| [`DifferentiableQEq._neutral_helmert_basis`](03_electrostatics.py#L411) | 40889 |
| [`DifferentiableQEq._kernel`](03_electrostatics.py#L428) | 40906 |
| [`DifferentiableQEq._wire_ewald_kernel`](03_electrostatics.py#L446) | 40924 |
| [`DifferentiableQEq._ew3dc_rank1`](03_electrostatics.py#L473) | 40951 |
| [`DifferentiableQEq._base_kernel`](03_electrostatics.py#L507) | 40985 |
| [`DifferentiableQEq.forward`](03_electrostatics.py#L559) | 41037 |
| [`_scp_atomic_factor`](03_electrostatics.py#L671) | 41149 |

</details>

## Induced dipoles and self-consistent polarization

<details>
<summary>Definitions in 04_polarization.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SelfConsistentPolarization`](04_polarization.py#L3) | 41178 |
| [`SelfConsistentPolarization.__init__`](04_polarization.py#L6) | 41181 |
| [`SelfConsistentPolarization._interaction_tensor`](04_polarization.py#L22) | 41197 |
| [`SelfConsistentPolarization._fields`](04_polarization.py#L64) | 41239 |
| [`SelfConsistentPolarization.forward`](04_polarization.py#L79) | 41254 |

</details>

## Molecular and periodic dispersion energies

<details>
<summary>Definitions in 06_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_d4_builtin`](06_dispersion.py#L4) | 41972 |
| [`_d4_parameters`](06_dispersion.py#L13) | 41981 |
| [`_require_molecular_d4`](06_dispersion.py#L21) | 41989 |
| [`_d4_element_reference`](06_dispersion.py#L28) | 41996 |
| [`_d4_quadrature`](06_dispersion.py#L54) | 42022 |
| [`_d4_periodic_layout`](06_dispersion.py#L65) | 42033 |
| [`_periodic_d4_energy`](06_dispersion.py#L99) | 42067 |
| [`D4DispersionLayer`](06_dispersion.py#L160) | 42128 |
| [`D4DispersionLayer._load_from_state_dict`](06_dispersion.py#L165) | 42133 |
| [`D4DispersionLayer._save_to_state_dict`](06_dispersion.py#L170) | 42138 |
| [`D4DispersionLayer.__init__`](06_dispersion.py#L178) | 42146 |
| [`D4DispersionLayer.forward`](06_dispersion.py#L186) | 42154 |

</details>

## Exchange, anisotropy and spin–orbit interactions

<details>
<summary>Definitions in 07_magnetism.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_spin_bond_representatives`](07_magnetism.py#L7) | 42235 |
| [`TimeReversalSpinHamiltonian`](07_magnetism.py#L19) | 42247 |
| [`TimeReversalSpinHamiltonian.__init__`](07_magnetism.py#L22) | 42250 |
| [`TimeReversalSpinHamiltonian.forward`](07_magnetism.py#L56) | 42284 |
| [`WavefunctionHamiltonianHead`](07_magnetism.py#L136) | 42364 |
| [`WavefunctionHamiltonianHead.__init__`](07_magnetism.py#L164) | 42392 |
| [`WavefunctionHamiltonianHead.forward`](07_magnetism.py#L197) | 42425 |
| [`_restore_whole_response_extensions`](07_magnetism.py#L216) | 42444 |
| [`_refresh_harmonic_bases`](07_magnetism.py#L260) | 42488 |

</details>

## Electric response and energy derivatives in the two-layer model

<details>
<summary>Definitions in 08_field_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DualLayerFieldModel`](08_field_model.py#L3) | 42520 |
| [`DualLayerFieldModel.__init__`](08_field_model.py#L10) | 42527 |
| [`DualLayerFieldModel._restore_electrostatic_convention`](08_field_model.py#L37) | 42554 |
| [`DualLayerFieldModel._apply`](08_field_model.py#L45) | 42562 |
| [`DualLayerFieldModel._load_from_state_dict`](08_field_model.py#L55) | 42572 |
| [`DualLayerFieldModel._ground_modules`](08_field_model.py#L71) | 42588 |
| [`DualLayerFieldModel.train`](08_field_model.py#L74) | 42591 |
| [`DualLayerFieldModel.freeze_ground`](08_field_model.py#L84) | 42601 |
| [`DualLayerFieldModel.unfreeze_ground`](08_field_model.py#L89) | 42606 |
| [`DualLayerFieldModel._response_modules`](08_field_model.py#L93) | 42610 |
| [`DualLayerFieldModel.freeze_response`](08_field_model.py#L96) | 42613 |
| [`DualLayerFieldModel.unfreeze_response`](08_field_model.py#L102) | 42619 |
| [`DualLayerFieldModel.save`](08_field_model.py#L107) | 42624 |
| [`DualLayerFieldModel.load`](08_field_model.py#L134) | 42651 |
| [`DualLayerFieldModel.forward`](08_field_model.py#L573) | 43090 |

</details>

## Checkpoint loading, configuration migration and parameter transfer

<details>
<summary>Definitions in 09_checkpoints.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_checkpoint_safe`](09_checkpoints.py#L3) | 43346 |
| [`_model_uses_mixed_granularity`](09_checkpoints.py#L17) | 43360 |
| [`_check_quantum_checkpoint`](09_checkpoints.py#L33) | 43376 |
| [`_copy_matching_pretrained_weights`](09_checkpoints.py#L83) | 43426 |
| [`_initialize_model_from_checkpoint`](09_checkpoints.py#L254) | 43597 |

</details>

## Charge and spin feedback, the total energy and its derivatives

<details>
<summary>Definitions in 10_coupled_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MixedGranularityE3GNN`](10_coupled_model.py#L3) | 43702 |
| [`MixedGranularityE3GNN.__init__`](10_coupled_model.py#L6) | 43705 |
| [`MixedGranularityE3GNN.set_active_sockets`](10_coupled_model.py#L86) | 43785 |
| [`MixedGranularityE3GNN.socket_states`](10_coupled_model.py#L106) | 43805 |
| [`MixedGranularityE3GNN.socket_stage_sets`](10_coupled_model.py#L110) | 43809 |
| [`MixedGranularityE3GNN.set_training_stage`](10_coupled_model.py#L124) | 43823 |
| [`MixedGranularityE3GNN.ground_auxiliary`](10_coupled_model.py#L137) | 43836 |
| [`MixedGranularityE3GNN._optical_terms`](10_coupled_model.py#L167) | 43866 |
| [`MixedGranularityE3GNN._ground_modules`](10_coupled_model.py#L282) | 43981 |
| [`MixedGranularityE3GNN.freeze_ground`](10_coupled_model.py#L289) | 43988 |
| [`MixedGranularityE3GNN.unfreeze_ground`](10_coupled_model.py#L295) | 43994 |
| [`MixedGranularityE3GNN._response_modules`](10_coupled_model.py#L301) | 44000 |
| [`MixedGranularityE3GNN.bind_optical_position`](10_coupled_model.py#L308) | 44007 |
| [`MixedGranularityE3GNN.optical_position_sha256`](10_coupled_model.py#L337) | 44036 |
| [`MixedGranularityE3GNN._save_to_state_dict`](10_coupled_model.py#L341) | 44040 |
| [`MixedGranularityE3GNN._load_from_state_dict`](10_coupled_model.py#L349) | 44048 |
| [`MixedGranularityE3GNN.save`](10_coupled_model.py#L360) | 44059 |
| [`MixedGranularityE3GNN.load`](10_coupled_model.py#L382) | 44081 |
| [`MixedGranularityE3GNN._neutralize`](10_coupled_model.py#L399) | 44098 |
| [`MixedGranularityE3GNN._spin_pair_scalar`](10_coupled_model.py#L405) | 44104 |
| [`MixedGranularityE3GNN._spin_condition`](10_coupled_model.py#L412) | 44111 |
| [`MixedGranularityE3GNN._domain_and_spin`](10_coupled_model.py#L423) | 44122 |
| [`MixedGranularityE3GNN.forward`](10_coupled_model.py#L516) | 44215 |
| [`MixedGranularityE3GNN._forward_coupled_torch`](10_coupled_model.py#L609) | 44308 |

</details>
