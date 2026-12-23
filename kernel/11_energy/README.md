# Coupled energy, forces and fields

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_potential.py`](01_potential.py) | 39639–40157 | Socket registration, atomic energies and response adapters |
| [`02_derivatives.py`](02_derivatives.py) | 40158–40842 | Electric fields, differentiable geometry, forces and stresses |
| [`03_electrostatics.py`](03_electrostatics.py) | 40843–41645 | Coulomb kernels, constrained charges and numerical stability |
| [`04_polarization.py`](04_polarization.py) | 41646–41840 | Induced dipoles and self-consistent polarization |
| [`05_dispersion_data.py`](05_dispersion_data.py) | 41841–42441 | Embedded reference coefficients for D4 dispersion |
| [`06_dispersion.py`](06_dispersion.py) | 42442–42694 | Molecular and periodic dispersion energies |
| [`07_magnetism.py`](07_magnetism.py) | 42695–43025 | Exchange, anisotropy and spin–orbit interactions |
| [`08_field_model.py`](08_field_model.py) | 43026–43852 | Electric response and energy derivatives in the two-layer model |
| [`09_checkpoints.py`](09_checkpoints.py) | 43853–44211 | Checkpoint loading, configuration migration and parameter transfer |
| [`10_coupled_model.py`](10_coupled_model.py) | 44212–45571 | Charge and spin feedback, the total energy and its derivatives |

## Socket registration, atomic energies and response adapters

<details>
<summary>Definitions in 01_potential.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_default_socket_registry`](01_potential.py#L3) | 39641 |
| [`unified_state_mapping`](01_potential.py#L22) | 39660 |
| [`_moment_topology`](01_potential.py#L57) | 39695 |
| [`_moment_edge_torch`](01_potential.py#L67) | 39705 |
| [`_moment_torch`](01_potential.py#L85) | 39723 |
| [`_moment_invariants_torch`](01_potential.py#L91) | 39729 |
| [`_moment_edge_mlx`](01_potential.py#L103) | 39741 |
| [`_moment_basis`](01_potential.py#L119) | 39757 |
| [`_moment_invariants_mlx`](01_potential.py#L126) | 39764 |
| [`_moment_layout`](01_potential.py#L137) | 39775 |
| [`_moment_energy`](01_potential.py#L168) | 39806 |
| [`UniversalL1Potential`](01_potential.py#L186) | 39824 |
| [`UniversalL1Potential.__init__`](01_potential.py#L196) | 39834 |
| [`UniversalL1Potential._load_from_state_dict`](01_potential.py#L229) | 39867 |
| [`UniversalL1Potential._features`](01_potential.py#L234) | 39872 |
| [`UniversalL1Potential.reference_energy_delta`](01_potential.py#L246) | 39884 |
| [`UniversalL1Potential.read_energy`](01_potential.py#L263) | 39901 |
| [`UniversalL1Potential.forward`](01_potential.py#L286) | 39924 |
| [`BackupGroundModel`](01_potential.py#L370) | 40008 |
| [`BackupGroundModel.__init__`](01_potential.py#L373) | 40011 |
| [`EquivariantAdapter`](01_potential.py#L378) | 40016 |
| [`EquivariantAdapter.__init__`](01_potential.py#L389) | 40027 |
| [`EquivariantAdapter.forward`](01_potential.py#L402) | 40040 |
| [`_bounded_atomic_alpha`](01_potential.py#L417) | 40055 |
| [`BackupResponseModel`](01_potential.py#L436) | 40074 |
| [`BackupResponseModel.__init__`](01_potential.py#L444) | 40082 |
| [`BackupResponseModel.forward_components`](01_potential.py#L466) | 40104 |
| [`BackupResponseModel.forward`](01_potential.py#L513) | 40151 |

</details>

## Electric fields, differentiable geometry, forces and stresses

<details>
<summary>Definitions in 02_derivatives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_batch_num_graphs`](02_derivatives.py#L3) | 40160 |
| [`_batch_field`](02_derivatives.py#L9) | 40166 |
| [`_batch_total_charge`](02_derivatives.py#L22) | 40179 |
| [`_batch_atomic_numbers`](02_derivatives.py#L34) | 40191 |
| [`_orthogonal_cell_fill`](02_derivatives.py#L43) | 40200 |
| [`_complete_nonperiodic_cell`](02_derivatives.py#L90) | 40247 |
| [`_image_partition`](02_derivatives.py#L99) | 40256 |
| [`_metric_image_plan`](02_derivatives.py#L117) | 40274 |
| [`_metric_image_bytes`](02_derivatives.py#L131) | 40288 |
| [`_metric_pair_moments`](02_derivatives.py#L198) | 40355 |
| [`_torch_pair_moments`](02_derivatives.py#L222) | 40379 |
| [`_charge_branch_images`](02_derivatives.py#L232) | 40389 |
| [`_charge_displacements`](02_derivatives.py#L239) | 40396 |
| [`_polarization_inputs`](02_derivatives.py#L243) | 40400 |
| [`_charge_coordinates`](02_derivatives.py#L275) | 40432 |
| [`_electric_charge_coordinates`](02_derivatives.py#L302) | 40459 |
| [`_minimum_image_pair_matrix`](02_derivatives.py#L324) | 40481 |
| [`_batch_cell_pbc`](02_derivatives.py#L343) | 40500 |
| [`_graph_cell_pbc`](02_derivatives.py#L355) | 40512 |
| [`_DifferentiableGeometryState`](02_derivatives.py#L361) | 40518 |
| [`_DifferentiableGeometryState.restore`](02_derivatives.py#L374) | 40531 |
| [`_prepare_differentiable_geometry`](02_derivatives.py#L381) | 40538 |
| [`_l1_sheet_geometry`](02_derivatives.py#L481) | 40638 |
| [`_l1_sheet_frame`](02_derivatives.py#L491) | 40648 |
| [`_l1_wire_geometry`](02_derivatives.py#L501) | 40658 |
| [`_l1_wire_stress`](02_derivatives.py#L517) | 40674 |
| [`_l1_periodic_geometry`](02_derivatives.py#L524) | 40681 |
| [`_l1_volume_stress`](02_derivatives.py#L531) | 40688 |
| [`_l1_sheet_stress`](02_derivatives.py#L537) | 40694 |
| [`_l1_energy_gradients`](02_derivatives.py#L543) | 40700 |
| [`_stress_from_energy_component`](02_derivatives.py#L553) | 40710 |
| [`_piezoelectric_from_dipole`](02_derivatives.py#L573) | 40730 |
| [`proper_piezoelectric`](02_derivatives.py#L614) | 40771 |
| [`_conservative_geometry_derivatives`](02_derivatives.py#L631) | 40788 |

</details>

## Coulomb kernels, constrained charges and numerical stability

<details>
<summary>Definitions in 03_electrostatics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_stability_loading`](03_electrostatics.py#L6) | 40848 |
| [`_gaussian_stability_shift`](03_electrostatics.py#L16) | 40858 |
| [`_smooth_stability_shift`](03_electrostatics.py#L41) | 40883 |
| [`_wire_rule`](03_electrostatics.py#L134) | 40976 |
| [`_wire_ewald`](03_electrostatics.py#L139) | 40981 |
| [`_gaussian_qeq_widths`](03_electrostatics.py#L208) | 41050 |
| [`_gaussian_qeq_modes`](03_electrostatics.py#L213) | 41055 |
| [`_point_ewald_plan`](03_electrostatics.py#L228) | 41070 |
| [`_point_ewald_matrix`](03_electrostatics.py#L250) | 41092 |
| [`_gaussian_qeq_gram`](03_electrostatics.py#L294) | 41136 |
| [`_gaussian_qeq_molecular`](03_electrostatics.py#L318) | 41160 |
| [`_open_green_enabled`](03_electrostatics.py#L331) | 41173 |
| [`_mixed_reciprocal_plan`](03_electrostatics.py#L338) | 41180 |
| [`_open_reciprocal_frame`](03_electrostatics.py#L354) | 41196 |
| [`_open_transverse`](03_electrostatics.py#L382) | 41224 |
| [`_gaussian_open_green`](03_electrostatics.py#L420) | 41262 |
| [`_torch_open_green`](03_electrostatics.py#L491) | 41333 |
| [`_mlx_open_green`](03_electrostatics.py#L497) | 41339 |
| [`_ew3dc_surface`](03_electrostatics.py#L518) | 41360 |
| [`DifferentiableQEq`](03_electrostatics.py#L530) | 41372 |
| [`DifferentiableQEq.__init__`](03_electrostatics.py#L533) | 41375 |
| [`DifferentiableQEq._neutral_helmert_basis`](03_electrostatics.py#L551) | 41393 |
| [`DifferentiableQEq._kernel`](03_electrostatics.py#L568) | 41410 |
| [`DifferentiableQEq._wire_ewald_kernel`](03_electrostatics.py#L586) | 41428 |
| [`DifferentiableQEq._ew3dc_rank1`](03_electrostatics.py#L613) | 41455 |
| [`DifferentiableQEq._base_kernel`](03_electrostatics.py#L647) | 41489 |
| [`DifferentiableQEq.forward`](03_electrostatics.py#L670) | 41512 |
| [`_scp_atomic_factor`](03_electrostatics.py#L777) | 41619 |

</details>

## Induced dipoles and self-consistent polarization

<details>
<summary>Definitions in 04_polarization.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`SelfConsistentPolarization`](04_polarization.py#L3) | 41648 |
| [`SelfConsistentPolarization.__init__`](04_polarization.py#L6) | 41651 |
| [`SelfConsistentPolarization._interaction_tensor`](04_polarization.py#L23) | 41668 |
| [`SelfConsistentPolarization._fields`](04_polarization.py#L65) | 41710 |
| [`SelfConsistentPolarization.forward`](04_polarization.py#L80) | 41725 |

</details>

## Molecular and periodic dispersion energies

<details>
<summary>Definitions in 06_dispersion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_d4_builtin`](06_dispersion.py#L4) | 42445 |
| [`_d4_parameters`](06_dispersion.py#L13) | 42454 |
| [`_require_molecular_d4`](06_dispersion.py#L21) | 42462 |
| [`_d4_element_reference`](06_dispersion.py#L28) | 42469 |
| [`_d4_quadrature`](06_dispersion.py#L54) | 42495 |
| [`_d4_periodic_layout`](06_dispersion.py#L65) | 42506 |
| [`_periodic_d4_energy`](06_dispersion.py#L99) | 42540 |
| [`_molecular_d4_values`](06_dispersion.py#L160) | 42601 |
| [`D4DispersionLayer`](06_dispersion.py#L185) | 42626 |
| [`D4DispersionLayer._load_from_state_dict`](06_dispersion.py#L190) | 42631 |
| [`D4DispersionLayer._save_to_state_dict`](06_dispersion.py#L195) | 42636 |
| [`D4DispersionLayer.__init__`](06_dispersion.py#L203) | 42644 |
| [`D4DispersionLayer.forward`](06_dispersion.py#L211) | 42652 |

</details>

## Exchange, anisotropy and spin–orbit interactions

<details>
<summary>Definitions in 07_magnetism.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_spin_bond_representatives`](07_magnetism.py#L7) | 42701 |
| [`TimeReversalSpinHamiltonian`](07_magnetism.py#L19) | 42713 |
| [`TimeReversalSpinHamiltonian.__init__`](07_magnetism.py#L24) | 42718 |
| [`TimeReversalSpinHamiltonian._load_from_state_dict`](07_magnetism.py#L60) | 42754 |
| [`TimeReversalSpinHamiltonian.forward`](07_magnetism.py#L66) | 42760 |
| [`WavefunctionHamiltonianHead`](07_magnetism.py#L152) | 42846 |
| [`WavefunctionHamiltonianHead.__init__`](07_magnetism.py#L180) | 42874 |
| [`WavefunctionHamiltonianHead.forward`](07_magnetism.py#L213) | 42907 |
| [`_restore_whole_interactions`](07_magnetism.py#L232) | 42926 |
| [`_restore_whole_response_extensions`](07_magnetism.py#L258) | 42952 |
| [`_refresh_harmonic_bases`](07_magnetism.py#L302) | 42996 |

</details>

## Electric response and energy derivatives in the two-layer model

<details>
<summary>Definitions in 08_field_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DualLayerFieldModel`](08_field_model.py#L3) | 43028 |
| [`DualLayerFieldModel.__init__`](08_field_model.py#L10) | 43035 |
| [`DualLayerFieldModel._restore_electrostatic_convention`](08_field_model.py#L37) | 43062 |
| [`DualLayerFieldModel._apply`](08_field_model.py#L45) | 43070 |
| [`DualLayerFieldModel._load_from_state_dict`](08_field_model.py#L55) | 43080 |
| [`DualLayerFieldModel._ground_modules`](08_field_model.py#L71) | 43096 |
| [`DualLayerFieldModel.train`](08_field_model.py#L74) | 43099 |
| [`DualLayerFieldModel.freeze_ground`](08_field_model.py#L84) | 43109 |
| [`DualLayerFieldModel.unfreeze_ground`](08_field_model.py#L89) | 43114 |
| [`DualLayerFieldModel._response_modules`](08_field_model.py#L93) | 43118 |
| [`DualLayerFieldModel.freeze_response`](08_field_model.py#L96) | 43121 |
| [`DualLayerFieldModel.unfreeze_response`](08_field_model.py#L102) | 43127 |
| [`DualLayerFieldModel._saved_inference_mode`](08_field_model.py#L107) | 43132 |
| [`DualLayerFieldModel.save`](08_field_model.py#L119) | 43144 |
| [`DualLayerFieldModel.load`](08_field_model.py#L147) | 43172 |
| [`DualLayerFieldModel.forward`](08_field_model.py#L600) | 43625 |

</details>

## Checkpoint loading, configuration migration and parameter transfer

<details>
<summary>Definitions in 09_checkpoints.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_checkpoint_safe`](09_checkpoints.py#L3) | 43855 |
| [`_model_uses_mixed_granularity`](09_checkpoints.py#L17) | 43869 |
| [`_check_quantum_checkpoint`](09_checkpoints.py#L33) | 43885 |
| [`_copy_matching_pretrained_weights`](09_checkpoints.py#L83) | 43935 |
| [`_initialize_model_from_checkpoint`](09_checkpoints.py#L254) | 44106 |

</details>

## Charge and spin feedback, the total energy and its derivatives

<details>
<summary>Definitions in 10_coupled_model.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`MixedGranularityE3GNN`](10_coupled_model.py#L3) | 44214 |
| [`MixedGranularityE3GNN.__init__`](10_coupled_model.py#L6) | 44217 |
| [`MixedGranularityE3GNN.set_active_sockets`](10_coupled_model.py#L86) | 44297 |
| [`MixedGranularityE3GNN.socket_states`](10_coupled_model.py#L106) | 44317 |
| [`MixedGranularityE3GNN.socket_stage_sets`](10_coupled_model.py#L110) | 44321 |
| [`MixedGranularityE3GNN.set_training_stage`](10_coupled_model.py#L124) | 44335 |
| [`MixedGranularityE3GNN.ground_auxiliary_outputs`](10_coupled_model.py#L137) | 44348 |
| [`MixedGranularityE3GNN.ground_auxiliary`](10_coupled_model.py#L145) | 44356 |
| [`MixedGranularityE3GNN._optical_terms`](10_coupled_model.py#L175) | 44386 |
| [`MixedGranularityE3GNN._ground_modules`](10_coupled_model.py#L299) | 44510 |
| [`MixedGranularityE3GNN.freeze_ground`](10_coupled_model.py#L306) | 44517 |
| [`MixedGranularityE3GNN.unfreeze_ground`](10_coupled_model.py#L312) | 44523 |
| [`MixedGranularityE3GNN._response_modules`](10_coupled_model.py#L318) | 44529 |
| [`MixedGranularityE3GNN.bind_optical_position`](10_coupled_model.py#L325) | 44536 |
| [`MixedGranularityE3GNN.optical_position_sha256`](10_coupled_model.py#L354) | 44565 |
| [`MixedGranularityE3GNN._save_to_state_dict`](10_coupled_model.py#L358) | 44569 |
| [`MixedGranularityE3GNN._load_from_state_dict`](10_coupled_model.py#L366) | 44577 |
| [`MixedGranularityE3GNN.save`](10_coupled_model.py#L377) | 44588 |
| [`MixedGranularityE3GNN.load`](10_coupled_model.py#L401) | 44612 |
| [`MixedGranularityE3GNN._neutralize`](10_coupled_model.py#L418) | 44629 |
| [`MixedGranularityE3GNN._spin_pair_scalar`](10_coupled_model.py#L424) | 44635 |
| [`MixedGranularityE3GNN._spin_condition`](10_coupled_model.py#L431) | 44642 |
| [`MixedGranularityE3GNN._domain_and_spin`](10_coupled_model.py#L442) | 44653 |
| [`MixedGranularityE3GNN.forward`](10_coupled_model.py#L535) | 44746 |
| [`MixedGranularityE3GNN._forward_coupled_torch`](10_coupled_model.py#L643) | 44854 |

</details>
