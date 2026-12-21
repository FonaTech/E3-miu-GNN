# Projected operators and lattice dynamics

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_projected_blocks.py`](01_projected_blocks.py) | 30140–30656 | Orbital subspaces and projected matrix elements |
| [`02_band_operators.py`](02_band_operators.py) | 30657–31324 | Projected and multipole band operators |
| [`03_band_socket.py`](03_band_socket.py) | 31325–31630 | Electronic Hamiltonian, overlap, spin and requested band outputs |
| [`04_supercells.py`](04_supercells.py) | 31631–32338 | Commensurate images, supercells and displacement patterns |
| [`05_force_constants.py`](05_force_constants.py) | 32339–32710 | Energy curvature, force constants and dynamical matrices |
| [`06_differentiation.py`](06_differentiation.py) | 32711–33247 | Supercell force constants from automatic differentiation |

## Orbital subspaces and projected matrix elements

<details>
<summary>Definitions in 01_projected_blocks.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_restrict_projected_blocks`](01_projected_blocks.py#L3) | 30142 |
| [`_paobonds`](01_projected_blocks.py#L103) | 30242 |
| [`_pao_frame`](01_projected_blocks.py#L120) | 30259 |
| [`_bond_orbital_rotation`](01_projected_blocks.py#L161) | 30300 |
| [`_pao_rotate`](01_projected_blocks.py#L184) | 30323 |
| [`_pao_spherical`](01_projected_blocks.py#L193) | 30332 |
| [`_pao_design`](01_projected_blocks.py#L210) | 30349 |
| [`_projected_frame_fields`](01_projected_blocks.py#L218) | 30357 |
| [`_projected_frame`](01_projected_blocks.py#L238) | 30377 |
| [`_projected_real`](01_projected_blocks.py#L257) | 30396 |
| [`_expand_environment`](01_projected_blocks.py#L279) | 30418 |
| [`_pao_training`](01_projected_blocks.py#L295) | 30434 |
| [`_PAOStars`](01_projected_blocks.py#L360) | 30499 |
| [`_PAOStars.resolve`](01_projected_blocks.py#L374) | 30513 |
| [`_PAOStars.project`](01_projected_blocks.py#L428) | 30567 |
| [`_ProjectedOpticalTeacher`](01_projected_blocks.py#L448) | 30587 |
| [`_ProjectedOpticalTeacher.predict`](01_projected_blocks.py#L450) | 30589 |

</details>

## Projected and multipole band operators

<details>
<summary>Definitions in 02_band_operators.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ProjectedBandOperator`](02_band_operators.py#L4) | 30660 |
| [`ProjectedBandOperator.fit`](02_band_operators.py#L23) | 30679 |
| [`ProjectedBandOperator.fingerprint`](02_band_operators.py#L92) | 30748 |
| [`ProjectedBandOperator.save`](02_band_operators.py#L98) | 30754 |
| [`ProjectedBandOperator.load`](02_band_operators.py#L103) | 30759 |
| [`ProjectedBandOperator.blocks`](02_band_operators.py#L126) | 30782 |
| [`_pao_paths`](02_band_operators.py#L145) | 30801 |
| [`_pao_channels`](02_band_operators.py#L160) | 30816 |
| [`_pao_rotations`](02_band_operators.py#L239) | 30895 |
| [`_pao_angular_basis`](02_band_operators.py#L264) | 30920 |
| [`_pao_site_sources`](02_band_operators.py#L306) | 30962 |
| [`_pao_regress`](02_band_operators.py#L358) | 31014 |
| [`MultipoleBandOperator`](02_band_operators.py#L425) | 31081 |
| [`MultipoleBandOperator.fit`](02_band_operators.py#L441) | 31097 |
| [`MultipoleBandOperator._numbers`](02_band_operators.py#L467) | 31123 |
| [`MultipoleBandOperator.fingerprint`](02_band_operators.py#L476) | 31132 |
| [`MultipoleBandOperator.save`](02_band_operators.py#L483) | 31139 |
| [`MultipoleBandOperator.load`](02_band_operators.py#L488) | 31144 |
| [`MultipoleBandOperator.blocks`](02_band_operators.py#L517) | 31173 |
| [`_read_position_fit`](02_band_operators.py#L565) | 31221 |
| [`_position_fit_compatible`](02_band_operators.py#L590) | 31246 |
| [`_position_layout`](02_band_operators.py#L599) | 31255 |
| [`_position_vertices`](02_band_operators.py#L642) | 31298 |

</details>

## Electronic Hamiltonian, overlap, spin and requested band outputs

<details>
<summary>Definitions in 03_band_socket.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandHamiltonianSocket`](03_band_socket.py#L3) | 31327 |
| [`BandHamiltonianSocket.restrict_operator`](03_band_socket.py#L9) | 31333 |
| [`BandHamiltonianSocket.fit_projected_operator`](03_band_socket.py#L18) | 31342 |
| [`BandHamiltonianSocket.distillation_loss`](03_band_socket.py#L34) | 31358 |
| [`BandHamiltonianSocket.__init__`](03_band_socket.py#L73) | 31397 |
| [`BandHamiltonianSocket._load_from_state_dict`](03_band_socket.py#L137) | 31461 |
| [`BandHamiltonianSocket.realspace`](03_band_socket.py#L161) | 31485 |
| [`BandHamiltonianSocket.forward`](03_band_socket.py#L172) | 31496 |
| [`BandHamiltonianSocket.energy`](03_band_socket.py#L180) | 31504 |
| [`UnfoldedSupercellGraph`](03_band_socket.py#L190) | 31514 |
| [`build_local_unfolded_graph`](03_band_socket.py#L202) | 31526 |
| [`_phonon_translation_group`](03_band_socket.py#L273) | 31597 |

</details>

## Commensurate images, supercells and displacement patterns

<details>
<summary>Definitions in 04_supercells.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_image_graph`](04_supercells.py#L3) | 31633 |
| [`_commensurate_image_graph`](04_supercells.py#L49) | 31679 |
| [`_harmonic_image_graph`](04_supercells.py#L128) | 31758 |
| [`_harmonic_transfer`](04_supercells.py#L166) | 31796 |
| [`LocalSupercellUnfolder`](04_supercells.py#L177) | 31807 |
| [`LocalSupercellUnfolder.__init__`](04_supercells.py#L179) | 31809 |
| [`_mode_displacements`](04_supercells.py#L238) | 31868 |
| [`_ExactLayerNorm`](04_supercells.py#L255) | 31885 |
| [`_ExactLayerNorm.forward`](04_supercells.py#L257) | 31887 |
| [`_exact_norm_view`](04_supercells.py#L266) | 31896 |
| [`_complex_numpy`](04_supercells.py#L282) | 31912 |
| [`_exact_precision_scope`](04_supercells.py#L291) | 31921 |
| [`_mass_translations`](04_supercells.py#L306) | 31936 |
| [`_internal_ion_map`](04_supercells.py#L316) | 31946 |
| [`_ionic_layout`](04_supercells.py#L336) | 31966 |
| [`_ionic_inverse_weights`](04_supercells.py#L356) | 31986 |
| [`_ionic_quadratic`](04_supercells.py#L380) | 32010 |
| [`_ionic_tangent`](04_supercells.py#L391) | 32021 |
| [`_symmetric_filter`](04_supercells.py#L396) | 32026 |
| [`_ionic_susceptibility`](04_supercells.py#L462) | 32092 |
| [`_ionic_close`](04_supercells.py#L492) | 32122 |
| [`_gamma_row_layout`](04_supercells.py#L528) | 32158 |
| [`_gamma_unpack`](04_supercells.py#L538) | 32168 |
| [`_gamma_blocks_torch`](04_supercells.py#L550) | 32180 |
| [`_gamma_blocks_mlx`](04_supercells.py#L566) | 32196 |
| [`_ionic_anchor_rows`](04_supercells.py#L586) | 32216 |
| [`_ionic_anchor_loss`](04_supercells.py#L595) | 32225 |
| [`_bloch_quotient`](04_supercells.py#L615) | 32245 |
| [`_coupled_image`](04_supercells.py#L676) | 32306 |
| [`_coupled_view`](04_supercells.py#L698) | 32328 |

</details>

## Energy curvature, force constants and dynamical matrices

<details>
<summary>Definitions in 05_force_constants.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_CoupledCurvature`](05_force_constants.py#L3) | 32341 |
| [`_CoupledCurvature.__init__`](05_force_constants.py#L12) | 32350 |
| [`_CoupledCurvature.energy`](05_force_constants.py#L46) | 32384 |
| [`_CoupledCurvature.gradient`](05_force_constants.py#L70) | 32408 |
| [`_CoupledCurvature.hvp`](05_force_constants.py#L78) | 32416 |
| [`_CoupledCurvature.columns`](05_force_constants.py#L97) | 32435 |
| [`_CoupledCurvature.matvec`](05_force_constants.py#L107) | 32445 |
| [`_longitudinal_gamma`](05_force_constants.py#L127) | 32465 |
| [`CoupledForceConstants`](05_force_constants.py#L148) | 32486 |
| [`CoupledForceConstants.__init__`](05_force_constants.py#L158) | 32496 |
| [`CoupledForceConstants._state`](05_force_constants.py#L183) | 32521 |
| [`CoupledForceConstants._cell`](05_force_constants.py#L186) | 32524 |
| [`CoupledForceConstants._mass`](05_force_constants.py#L198) | 32536 |
| [`CoupledForceConstants.dynamical_matvec`](05_force_constants.py#L206) | 32544 |
| [`CoupledForceConstants.dynamical_matrix`](05_force_constants.py#L225) | 32563 |
| [`CoupledForceConstants.volume`](05_force_constants.py#L270) | 32608 |
| [`CoupledForceConstants.elasticity`](05_force_constants.py#L276) | 32614 |
| [`_internal_schur`](05_force_constants.py#L308) | 32646 |
| [`_exact_elastic_output`](05_force_constants.py#L351) | 32689 |

</details>

## Supercell force constants from automatic differentiation

<details>
<summary>Definitions in 06_differentiation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ExactADSupercellEngine`](06_differentiation.py#L3) | 32713 |
| [`ExactADSupercellEngine.__init__`](06_differentiation.py#L12) | 32722 |
| [`ExactADSupercellEngine._moment_sum`](06_differentiation.py#L122) | 32832 |
| [`ExactADSupercellEngine._read`](06_differentiation.py#L137) | 32847 |
| [`ExactADSupercellEngine._check_q`](06_differentiation.py#L260) | 32970 |
| [`ExactADSupercellEngine.compute_bloch_gS_jvp`](06_differentiation.py#L271) | 32981 |
| [`ExactADSupercellEngine.extract_realspace_gS`](06_differentiation.py#L289) | 32999 |
| [`ExactADSupercellEngine.coupled`](06_differentiation.py#L317) | 33027 |
| [`ExactADSupercellEngine.total_dynamical_matrix`](06_differentiation.py#L321) | 33031 |
| [`ExactADSupercellEngine.dynamical_matvec`](06_differentiation.py#L327) | 33037 |
| [`ExactADSupercellEngine.partial_modes`](06_differentiation.py#L356) | 33066 |
| [`ExactADSupercellEngine.stability_probe`](06_differentiation.py#L488) | 33198 |

</details>
