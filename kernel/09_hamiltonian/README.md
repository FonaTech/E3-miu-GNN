# Projected operators and lattice dynamics

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_projected_blocks.py`](01_projected_blocks.py) | 30476–30992 | Orbital subspaces and projected matrix elements |
| [`02_band_operators.py`](02_band_operators.py) | 30993–31660 | Projected and multipole band operators |
| [`03_band_socket.py`](03_band_socket.py) | 31661–31966 | Electronic Hamiltonian, overlap, spin and requested band outputs |
| [`04_supercells.py`](04_supercells.py) | 31967–32679 | Commensurate images, supercells and displacement patterns |
| [`05_force_constants.py`](05_force_constants.py) | 32680–33043 | Energy curvature, force constants and dynamical matrices |
| [`06_differentiation.py`](06_differentiation.py) | 33044–33580 | Supercell force constants from automatic differentiation |

## Orbital subspaces and projected matrix elements

<details>
<summary>Definitions in 01_projected_blocks.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_restrict_projected_blocks`](01_projected_blocks.py#L3) | 30478 |
| [`_paobonds`](01_projected_blocks.py#L103) | 30578 |
| [`_pao_frame`](01_projected_blocks.py#L120) | 30595 |
| [`_bond_orbital_rotation`](01_projected_blocks.py#L161) | 30636 |
| [`_pao_rotate`](01_projected_blocks.py#L184) | 30659 |
| [`_pao_spherical`](01_projected_blocks.py#L193) | 30668 |
| [`_pao_design`](01_projected_blocks.py#L210) | 30685 |
| [`_projected_frame_fields`](01_projected_blocks.py#L218) | 30693 |
| [`_projected_frame`](01_projected_blocks.py#L238) | 30713 |
| [`_projected_real`](01_projected_blocks.py#L257) | 30732 |
| [`_expand_environment`](01_projected_blocks.py#L279) | 30754 |
| [`_pao_training`](01_projected_blocks.py#L295) | 30770 |
| [`_PAOStars`](01_projected_blocks.py#L360) | 30835 |
| [`_PAOStars.resolve`](01_projected_blocks.py#L374) | 30849 |
| [`_PAOStars.project`](01_projected_blocks.py#L428) | 30903 |
| [`_ProjectedOpticalTeacher`](01_projected_blocks.py#L448) | 30923 |
| [`_ProjectedOpticalTeacher.predict`](01_projected_blocks.py#L450) | 30925 |

</details>

## Projected and multipole band operators

<details>
<summary>Definitions in 02_band_operators.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ProjectedBandOperator`](02_band_operators.py#L4) | 30996 |
| [`ProjectedBandOperator.fit`](02_band_operators.py#L23) | 31015 |
| [`ProjectedBandOperator.fingerprint`](02_band_operators.py#L92) | 31084 |
| [`ProjectedBandOperator.save`](02_band_operators.py#L98) | 31090 |
| [`ProjectedBandOperator.load`](02_band_operators.py#L103) | 31095 |
| [`ProjectedBandOperator.blocks`](02_band_operators.py#L126) | 31118 |
| [`_pao_paths`](02_band_operators.py#L145) | 31137 |
| [`_pao_channels`](02_band_operators.py#L160) | 31152 |
| [`_pao_rotations`](02_band_operators.py#L239) | 31231 |
| [`_pao_angular_basis`](02_band_operators.py#L264) | 31256 |
| [`_pao_site_sources`](02_band_operators.py#L306) | 31298 |
| [`_pao_regress`](02_band_operators.py#L358) | 31350 |
| [`MultipoleBandOperator`](02_band_operators.py#L425) | 31417 |
| [`MultipoleBandOperator.fit`](02_band_operators.py#L441) | 31433 |
| [`MultipoleBandOperator._numbers`](02_band_operators.py#L467) | 31459 |
| [`MultipoleBandOperator.fingerprint`](02_band_operators.py#L476) | 31468 |
| [`MultipoleBandOperator.save`](02_band_operators.py#L483) | 31475 |
| [`MultipoleBandOperator.load`](02_band_operators.py#L488) | 31480 |
| [`MultipoleBandOperator.blocks`](02_band_operators.py#L517) | 31509 |
| [`_read_position_fit`](02_band_operators.py#L565) | 31557 |
| [`_position_fit_compatible`](02_band_operators.py#L590) | 31582 |
| [`_position_layout`](02_band_operators.py#L599) | 31591 |
| [`_position_vertices`](02_band_operators.py#L642) | 31634 |

</details>

## Electronic Hamiltonian, overlap, spin and requested band outputs

<details>
<summary>Definitions in 03_band_socket.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandHamiltonianSocket`](03_band_socket.py#L3) | 31663 |
| [`BandHamiltonianSocket.restrict_operator`](03_band_socket.py#L9) | 31669 |
| [`BandHamiltonianSocket.fit_projected_operator`](03_band_socket.py#L18) | 31678 |
| [`BandHamiltonianSocket.distillation_loss`](03_band_socket.py#L34) | 31694 |
| [`BandHamiltonianSocket.__init__`](03_band_socket.py#L73) | 31733 |
| [`BandHamiltonianSocket._load_from_state_dict`](03_band_socket.py#L137) | 31797 |
| [`BandHamiltonianSocket.realspace`](03_band_socket.py#L161) | 31821 |
| [`BandHamiltonianSocket.forward`](03_band_socket.py#L172) | 31832 |
| [`BandHamiltonianSocket.energy`](03_band_socket.py#L180) | 31840 |
| [`UnfoldedSupercellGraph`](03_band_socket.py#L190) | 31850 |
| [`build_local_unfolded_graph`](03_band_socket.py#L202) | 31862 |
| [`_phonon_translation_group`](03_band_socket.py#L273) | 31933 |

</details>

## Commensurate images, supercells and displacement patterns

<details>
<summary>Definitions in 04_supercells.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_image_graph`](04_supercells.py#L3) | 31969 |
| [`_commensurate_image_graph`](04_supercells.py#L49) | 32015 |
| [`_harmonic_image_graph`](04_supercells.py#L128) | 32094 |
| [`_harmonic_transfer`](04_supercells.py#L166) | 32132 |
| [`LocalSupercellUnfolder`](04_supercells.py#L177) | 32143 |
| [`LocalSupercellUnfolder.__init__`](04_supercells.py#L179) | 32145 |
| [`_mode_displacements`](04_supercells.py#L238) | 32204 |
| [`_ExactLayerNorm`](04_supercells.py#L255) | 32221 |
| [`_ExactLayerNorm.forward`](04_supercells.py#L257) | 32223 |
| [`_exact_norm_view`](04_supercells.py#L266) | 32232 |
| [`_complex_numpy`](04_supercells.py#L282) | 32248 |
| [`_exact_precision_scope`](04_supercells.py#L291) | 32257 |
| [`_mass_translations`](04_supercells.py#L306) | 32272 |
| [`_internal_ion_map`](04_supercells.py#L316) | 32282 |
| [`_ionic_layout`](04_supercells.py#L336) | 32302 |
| [`_ionic_inverse_weights`](04_supercells.py#L356) | 32322 |
| [`_ionic_quadratic`](04_supercells.py#L380) | 32346 |
| [`_ionic_tangent`](04_supercells.py#L391) | 32357 |
| [`_symmetric_filter`](04_supercells.py#L396) | 32362 |
| [`_ionic_susceptibility`](04_supercells.py#L462) | 32428 |
| [`_ionic_close`](04_supercells.py#L492) | 32458 |
| [`_gamma_row_layout`](04_supercells.py#L528) | 32494 |
| [`_gamma_unpack`](04_supercells.py#L538) | 32504 |
| [`_gamma_blocks_torch`](04_supercells.py#L550) | 32516 |
| [`_gamma_blocks_mlx`](04_supercells.py#L566) | 32532 |
| [`_ionic_anchor_rows`](04_supercells.py#L586) | 32552 |
| [`_ionic_anchor_loss`](04_supercells.py#L595) | 32561 |
| [`_bloch_quotient`](04_supercells.py#L615) | 32581 |
| [`_coupled_image`](04_supercells.py#L676) | 32642 |
| [`_coupled_view`](04_supercells.py#L703) | 32669 |

</details>

## Energy curvature, force constants and dynamical matrices

<details>
<summary>Definitions in 05_force_constants.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_CoupledCurvature`](05_force_constants.py#L3) | 32682 |
| [`_CoupledCurvature.__init__`](05_force_constants.py#L12) | 32691 |
| [`_CoupledCurvature.energy`](05_force_constants.py#L46) | 32725 |
| [`_CoupledCurvature.gradient`](05_force_constants.py#L70) | 32749 |
| [`_CoupledCurvature.hvp`](05_force_constants.py#L78) | 32757 |
| [`_CoupledCurvature.columns`](05_force_constants.py#L97) | 32776 |
| [`_CoupledCurvature.matvec`](05_force_constants.py#L107) | 32786 |
| [`_longitudinal_gamma`](05_force_constants.py#L127) | 32806 |
| [`CoupledForceConstants`](05_force_constants.py#L148) | 32827 |
| [`CoupledForceConstants.__init__`](05_force_constants.py#L158) | 32837 |
| [`CoupledForceConstants._state`](05_force_constants.py#L183) | 32862 |
| [`CoupledForceConstants._cell`](05_force_constants.py#L186) | 32865 |
| [`CoupledForceConstants._mass`](05_force_constants.py#L198) | 32877 |
| [`CoupledForceConstants.dynamical_matvec`](05_force_constants.py#L206) | 32885 |
| [`CoupledForceConstants.dynamical_matrix`](05_force_constants.py#L225) | 32904 |
| [`CoupledForceConstants.volume`](05_force_constants.py#L270) | 32949 |
| [`CoupledForceConstants.elasticity`](05_force_constants.py#L276) | 32955 |
| [`_internal_schur`](05_force_constants.py#L308) | 32987 |
| [`_exact_elastic_output`](05_force_constants.py#L343) | 33022 |

</details>

## Supercell force constants from automatic differentiation

<details>
<summary>Definitions in 06_differentiation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ExactADSupercellEngine`](06_differentiation.py#L3) | 33046 |
| [`ExactADSupercellEngine.__init__`](06_differentiation.py#L12) | 33055 |
| [`ExactADSupercellEngine._moment_sum`](06_differentiation.py#L122) | 33165 |
| [`ExactADSupercellEngine._read`](06_differentiation.py#L137) | 33180 |
| [`ExactADSupercellEngine._check_q`](06_differentiation.py#L260) | 33303 |
| [`ExactADSupercellEngine.compute_bloch_gS_jvp`](06_differentiation.py#L271) | 33314 |
| [`ExactADSupercellEngine.extract_realspace_gS`](06_differentiation.py#L289) | 33332 |
| [`ExactADSupercellEngine.coupled`](06_differentiation.py#L317) | 33360 |
| [`ExactADSupercellEngine.total_dynamical_matrix`](06_differentiation.py#L321) | 33364 |
| [`ExactADSupercellEngine.dynamical_matvec`](06_differentiation.py#L327) | 33370 |
| [`ExactADSupercellEngine.partial_modes`](06_differentiation.py#L356) | 33399 |
| [`ExactADSupercellEngine.stability_probe`](06_differentiation.py#L488) | 33531 |

</details>
