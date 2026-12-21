# Projected operators and lattice dynamics

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_projected_blocks.py`](01_projected_blocks.py) | 30229–30745 | Orbital subspaces and projected matrix elements |
| [`02_band_operators.py`](02_band_operators.py) | 30746–31413 | Projected and multipole band operators |
| [`03_band_socket.py`](03_band_socket.py) | 31414–31719 | Electronic Hamiltonian, overlap, spin and requested band outputs |
| [`04_supercells.py`](04_supercells.py) | 31720–32427 | Commensurate images, supercells and displacement patterns |
| [`05_force_constants.py`](05_force_constants.py) | 32428–32799 | Energy curvature, force constants and dynamical matrices |
| [`06_differentiation.py`](06_differentiation.py) | 32800–33336 | Supercell force constants from automatic differentiation |

## Orbital subspaces and projected matrix elements

<details>
<summary>Definitions in 01_projected_blocks.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_restrict_projected_blocks`](01_projected_blocks.py#L3) | 30231 |
| [`_paobonds`](01_projected_blocks.py#L103) | 30331 |
| [`_pao_frame`](01_projected_blocks.py#L120) | 30348 |
| [`_bond_orbital_rotation`](01_projected_blocks.py#L161) | 30389 |
| [`_pao_rotate`](01_projected_blocks.py#L184) | 30412 |
| [`_pao_spherical`](01_projected_blocks.py#L193) | 30421 |
| [`_pao_design`](01_projected_blocks.py#L210) | 30438 |
| [`_projected_frame_fields`](01_projected_blocks.py#L218) | 30446 |
| [`_projected_frame`](01_projected_blocks.py#L238) | 30466 |
| [`_projected_real`](01_projected_blocks.py#L257) | 30485 |
| [`_expand_environment`](01_projected_blocks.py#L279) | 30507 |
| [`_pao_training`](01_projected_blocks.py#L295) | 30523 |
| [`_PAOStars`](01_projected_blocks.py#L360) | 30588 |
| [`_PAOStars.resolve`](01_projected_blocks.py#L374) | 30602 |
| [`_PAOStars.project`](01_projected_blocks.py#L428) | 30656 |
| [`_ProjectedOpticalTeacher`](01_projected_blocks.py#L448) | 30676 |
| [`_ProjectedOpticalTeacher.predict`](01_projected_blocks.py#L450) | 30678 |

</details>

## Projected and multipole band operators

<details>
<summary>Definitions in 02_band_operators.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ProjectedBandOperator`](02_band_operators.py#L4) | 30749 |
| [`ProjectedBandOperator.fit`](02_band_operators.py#L23) | 30768 |
| [`ProjectedBandOperator.fingerprint`](02_band_operators.py#L92) | 30837 |
| [`ProjectedBandOperator.save`](02_band_operators.py#L98) | 30843 |
| [`ProjectedBandOperator.load`](02_band_operators.py#L103) | 30848 |
| [`ProjectedBandOperator.blocks`](02_band_operators.py#L126) | 30871 |
| [`_pao_paths`](02_band_operators.py#L145) | 30890 |
| [`_pao_channels`](02_band_operators.py#L160) | 30905 |
| [`_pao_rotations`](02_band_operators.py#L239) | 30984 |
| [`_pao_angular_basis`](02_band_operators.py#L264) | 31009 |
| [`_pao_site_sources`](02_band_operators.py#L306) | 31051 |
| [`_pao_regress`](02_band_operators.py#L358) | 31103 |
| [`MultipoleBandOperator`](02_band_operators.py#L425) | 31170 |
| [`MultipoleBandOperator.fit`](02_band_operators.py#L441) | 31186 |
| [`MultipoleBandOperator._numbers`](02_band_operators.py#L467) | 31212 |
| [`MultipoleBandOperator.fingerprint`](02_band_operators.py#L476) | 31221 |
| [`MultipoleBandOperator.save`](02_band_operators.py#L483) | 31228 |
| [`MultipoleBandOperator.load`](02_band_operators.py#L488) | 31233 |
| [`MultipoleBandOperator.blocks`](02_band_operators.py#L517) | 31262 |
| [`_read_position_fit`](02_band_operators.py#L565) | 31310 |
| [`_position_fit_compatible`](02_band_operators.py#L590) | 31335 |
| [`_position_layout`](02_band_operators.py#L599) | 31344 |
| [`_position_vertices`](02_band_operators.py#L642) | 31387 |

</details>

## Electronic Hamiltonian, overlap, spin and requested band outputs

<details>
<summary>Definitions in 03_band_socket.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandHamiltonianSocket`](03_band_socket.py#L3) | 31416 |
| [`BandHamiltonianSocket.restrict_operator`](03_band_socket.py#L9) | 31422 |
| [`BandHamiltonianSocket.fit_projected_operator`](03_band_socket.py#L18) | 31431 |
| [`BandHamiltonianSocket.distillation_loss`](03_band_socket.py#L34) | 31447 |
| [`BandHamiltonianSocket.__init__`](03_band_socket.py#L73) | 31486 |
| [`BandHamiltonianSocket._load_from_state_dict`](03_band_socket.py#L137) | 31550 |
| [`BandHamiltonianSocket.realspace`](03_band_socket.py#L161) | 31574 |
| [`BandHamiltonianSocket.forward`](03_band_socket.py#L172) | 31585 |
| [`BandHamiltonianSocket.energy`](03_band_socket.py#L180) | 31593 |
| [`UnfoldedSupercellGraph`](03_band_socket.py#L190) | 31603 |
| [`build_local_unfolded_graph`](03_band_socket.py#L202) | 31615 |
| [`_phonon_translation_group`](03_band_socket.py#L273) | 31686 |

</details>

## Commensurate images, supercells and displacement patterns

<details>
<summary>Definitions in 04_supercells.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_image_graph`](04_supercells.py#L3) | 31722 |
| [`_commensurate_image_graph`](04_supercells.py#L49) | 31768 |
| [`_harmonic_image_graph`](04_supercells.py#L128) | 31847 |
| [`_harmonic_transfer`](04_supercells.py#L166) | 31885 |
| [`LocalSupercellUnfolder`](04_supercells.py#L177) | 31896 |
| [`LocalSupercellUnfolder.__init__`](04_supercells.py#L179) | 31898 |
| [`_mode_displacements`](04_supercells.py#L238) | 31957 |
| [`_ExactLayerNorm`](04_supercells.py#L255) | 31974 |
| [`_ExactLayerNorm.forward`](04_supercells.py#L257) | 31976 |
| [`_exact_norm_view`](04_supercells.py#L266) | 31985 |
| [`_complex_numpy`](04_supercells.py#L282) | 32001 |
| [`_exact_precision_scope`](04_supercells.py#L291) | 32010 |
| [`_mass_translations`](04_supercells.py#L306) | 32025 |
| [`_internal_ion_map`](04_supercells.py#L316) | 32035 |
| [`_ionic_layout`](04_supercells.py#L336) | 32055 |
| [`_ionic_inverse_weights`](04_supercells.py#L356) | 32075 |
| [`_ionic_quadratic`](04_supercells.py#L380) | 32099 |
| [`_ionic_tangent`](04_supercells.py#L391) | 32110 |
| [`_symmetric_filter`](04_supercells.py#L396) | 32115 |
| [`_ionic_susceptibility`](04_supercells.py#L462) | 32181 |
| [`_ionic_close`](04_supercells.py#L492) | 32211 |
| [`_gamma_row_layout`](04_supercells.py#L528) | 32247 |
| [`_gamma_unpack`](04_supercells.py#L538) | 32257 |
| [`_gamma_blocks_torch`](04_supercells.py#L550) | 32269 |
| [`_gamma_blocks_mlx`](04_supercells.py#L566) | 32285 |
| [`_ionic_anchor_rows`](04_supercells.py#L586) | 32305 |
| [`_ionic_anchor_loss`](04_supercells.py#L595) | 32314 |
| [`_bloch_quotient`](04_supercells.py#L615) | 32334 |
| [`_coupled_image`](04_supercells.py#L676) | 32395 |
| [`_coupled_view`](04_supercells.py#L698) | 32417 |

</details>

## Energy curvature, force constants and dynamical matrices

<details>
<summary>Definitions in 05_force_constants.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_CoupledCurvature`](05_force_constants.py#L3) | 32430 |
| [`_CoupledCurvature.__init__`](05_force_constants.py#L12) | 32439 |
| [`_CoupledCurvature.energy`](05_force_constants.py#L46) | 32473 |
| [`_CoupledCurvature.gradient`](05_force_constants.py#L70) | 32497 |
| [`_CoupledCurvature.hvp`](05_force_constants.py#L78) | 32505 |
| [`_CoupledCurvature.columns`](05_force_constants.py#L97) | 32524 |
| [`_CoupledCurvature.matvec`](05_force_constants.py#L107) | 32534 |
| [`_longitudinal_gamma`](05_force_constants.py#L127) | 32554 |
| [`CoupledForceConstants`](05_force_constants.py#L148) | 32575 |
| [`CoupledForceConstants.__init__`](05_force_constants.py#L158) | 32585 |
| [`CoupledForceConstants._state`](05_force_constants.py#L183) | 32610 |
| [`CoupledForceConstants._cell`](05_force_constants.py#L186) | 32613 |
| [`CoupledForceConstants._mass`](05_force_constants.py#L198) | 32625 |
| [`CoupledForceConstants.dynamical_matvec`](05_force_constants.py#L206) | 32633 |
| [`CoupledForceConstants.dynamical_matrix`](05_force_constants.py#L225) | 32652 |
| [`CoupledForceConstants.volume`](05_force_constants.py#L270) | 32697 |
| [`CoupledForceConstants.elasticity`](05_force_constants.py#L276) | 32703 |
| [`_internal_schur`](05_force_constants.py#L308) | 32735 |
| [`_exact_elastic_output`](05_force_constants.py#L351) | 32778 |

</details>

## Supercell force constants from automatic differentiation

<details>
<summary>Definitions in 06_differentiation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ExactADSupercellEngine`](06_differentiation.py#L3) | 32802 |
| [`ExactADSupercellEngine.__init__`](06_differentiation.py#L12) | 32811 |
| [`ExactADSupercellEngine._moment_sum`](06_differentiation.py#L122) | 32921 |
| [`ExactADSupercellEngine._read`](06_differentiation.py#L137) | 32936 |
| [`ExactADSupercellEngine._check_q`](06_differentiation.py#L260) | 33059 |
| [`ExactADSupercellEngine.compute_bloch_gS_jvp`](06_differentiation.py#L271) | 33070 |
| [`ExactADSupercellEngine.extract_realspace_gS`](06_differentiation.py#L289) | 33088 |
| [`ExactADSupercellEngine.coupled`](06_differentiation.py#L317) | 33116 |
| [`ExactADSupercellEngine.total_dynamical_matrix`](06_differentiation.py#L321) | 33120 |
| [`ExactADSupercellEngine.dynamical_matvec`](06_differentiation.py#L327) | 33126 |
| [`ExactADSupercellEngine.partial_modes`](06_differentiation.py#L356) | 33155 |
| [`ExactADSupercellEngine.stability_probe`](06_differentiation.py#L488) | 33287 |

</details>
