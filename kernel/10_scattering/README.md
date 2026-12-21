# Phonons and electron–phonon coupling

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_polar_response.py`](01_polar_response.py) | 33248–33872 | Band derivatives, polar fields and mode conventions |
| [`02_strain.py`](02_strain.py) | 33873–34454 | Metric projection, elastic relaxation and internal strain |
| [`03_short_range.py`](03_short_range.py) | 34455–35232 | Three-centre derivatives, local scattering and basis motion |
| [`04_image_sums.py`](04_image_sums.py) | 35233–35902 | Periodic folding, displaced bonds and phonon messages |
| [`05_phonon_mesh.py`](05_phonon_mesh.py) | 35903–36707 | Primitive meshes, dynamical matrices and cached modes |
| [`06_scattering_plan.py`](06_scattering_plan.py) | 36708–37364 | Scattering grids, acoustic sum rules and phonon frequencies |
| [`07_scattering_matrix.py`](07_scattering_matrix.py) | 37365–37628 | Electron–phonon matrix elements, linewidths and spectral weights |
| [`08_transport.py`](08_transport.py) | 37629–38269 | Bloch windows, band derivatives and transport factors |
| [`09_quantum_window.py`](09_quantum_window.py) | 38270–39155 | Joint electronic and vibrational calculations |

## Band derivatives, polar fields and mode conventions

<details>
<summary>Definitions in 01_polar_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_epc_readout_guard`](01_polar_response.py#L3) | 33250 |
| [`_mlx_epc_wide`](01_polar_response.py#L8) | 33255 |
| [`_mlx_epc_features`](01_polar_response.py#L12) | 33259 |
| [`_mlx_epc_context`](01_polar_response.py#L17) | 33264 |
| [`_mlx_shared_features`](01_polar_response.py#L23) | 33270 |
| [`_band_packet_ranges`](01_polar_response.py#L40) | 33287 |
| [`_mlx_orbital_bases`](01_polar_response.py#L61) | 33308 |
| [`_mlx_band_terms`](01_polar_response.py#L77) | 33324 |
| [`_mlx_band_packet`](01_polar_response.py#L137) | 33384 |
| [`_epc_mode`](01_polar_response.py#L232) | 33479 |
| [`_epc_neutral_born`](01_polar_response.py#L239) | 33486 |
| [`_epc_reciprocal`](01_polar_response.py#L243) | 33490 |
| [`_epc_wave_grid`](01_polar_response.py#L252) | 33499 |
| [`_epc_waves`](01_polar_response.py#L267) | 33514 |
| [`_epc_k0`](01_polar_response.py#L277) | 33524 |
| [`_epc_carriers`](01_polar_response.py#L282) | 33529 |
| [`_epc_coulomb`](01_polar_response.py#L310) | 33557 |
| [`_epc_comoving_sources`](01_polar_response.py#L345) | 33592 |
| [`_validate_epc_quadrupole`](01_polar_response.py#L370) | 33617 |
| [`_epc_polar_fields`](01_polar_response.py#L379) | 33626 |
| [`_epc_nonanalytic`](01_polar_response.py#L445) | 33692 |
| [`_epc_long_range`](01_polar_response.py#L452) | 33699 |
| [`_epc_averager`](01_polar_response.py#L486) | 33733 |
| [`_epc_mm`](01_polar_response.py#L499) | 33746 |
| [`_epc_amplitudes`](01_polar_response.py#L506) | 33753 |
| [`_epc_purities`](01_polar_response.py#L514) | 33761 |
| [`_epc_phase_reference`](01_polar_response.py#L535) | 33782 |
| [`_epc_phase_moments`](01_polar_response.py#L554) | 33801 |
| [`_epc_phase_contraction`](01_polar_response.py#L560) | 33807 |
| [`_epc_rotation_offset`](01_polar_response.py#L575) | 33822 |
| [`_epc_intensity_adjoint`](01_polar_response.py#L589) | 33836 |

</details>

## Metric projection, elastic relaxation and internal strain

<details>
<summary>Definitions in 02_strain.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_fixed_metric_projection`](02_strain.py#L3) | 33875 |
| [`_epc_fixed_metric_adjoint`](02_strain.py#L7) | 33879 |
| [`_EPCFixedMetric`](02_strain.py#L34) | 33906 |
| [`_EPCFixedMetric.forward`](02_strain.py#L36) | 33908 |
| [`_EPCFixedMetric.backward`](02_strain.py#L42) | 33914 |
| [`_EPCIntensity`](02_strain.py#L46) | 33918 |
| [`_EPCIntensity.forward`](02_strain.py#L48) | 33920 |
| [`_EPCIntensity.backward`](02_strain.py#L54) | 33926 |
| [`_epc_band_intensity`](02_strain.py#L58) | 33930 |
| [`_epc_scattering`](02_strain.py#L88) | 33960 |
| [`_EPCRow`](02_strain.py#L182) | 34054 |
| [`_InternalStrain`](02_strain.py#L241) | 34113 |
| [`_InternalStrain.gram`](02_strain.py#L262) | 34134 |
| [`_InternalStrain.cached`](02_strain.py#L305) | 34177 |
| [`_InternalStrain.contract`](02_strain.py#L324) | 34196 |
| [`_InternalStrain.at`](02_strain.py#L344) | 34216 |
| [`_InternalStrain.action`](02_strain.py#L377) | 34249 |
| [`_InternalStrain.matrix`](02_strain.py#L433) | 34305 |
| [`_work_dilation`](02_strain.py#L451) | 34323 |
| [`_internal_stiffness`](02_strain.py#L459) | 34331 |
| [`_epc_site_stiffness`](02_strain.py#L489) | 34361 |
| [`_harmonic_increment`](02_strain.py#L531) | 34403 |
| [`_epc_requested_outputs`](02_strain.py#L537) | 34409 |
| [`_epc_triples`](02_strain.py#L555) | 34427 |
| [`_epc_incidence_cache`](02_strain.py#L579) | 34451 |

</details>

## Three-centre derivatives, local scattering and basis motion

<details>
<summary>Definitions in 03_short_range.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_incidence_layout`](03_short_range.py#L3) | 34457 |
| [`_epc_triplet_index`](03_short_range.py#L33) | 34487 |
| [`_epc_rotation_stencil`](03_short_range.py#L41) | 34495 |
| [`_epc_generators`](03_short_range.py#L66) | 34520 |
| [`_epc_rotation_blocks`](03_short_range.py#L77) | 34531 |
| [`_epc_stretch_scale`](03_short_range.py#L94) | 34548 |
| [`_epc_species_features`](03_short_range.py#L99) | 34553 |
| [`_epc_bond_radial`](03_short_range.py#L105) | 34559 |
| [`_epc_bond_blocks`](03_short_range.py#L124) | 34578 |
| [`_epc_stretch_pairs`](03_short_range.py#L151) | 34605 |
| [`_epc_strain_wave`](03_short_range.py#L169) | 34623 |
| [`_epc_strain_fold`](03_short_range.py#L189) | 34643 |
| [`_epc_bond_triplets`](03_short_range.py#L198) | 34652 |
| [`_epc_bond_frame`](03_short_range.py#L225) | 34679 |
| [`_epc_translation_basis`](03_short_range.py#L249) | 34703 |
| [`_epc_lab_features`](03_short_range.py#L268) | 34722 |
| [`_epc_translation_tile`](03_short_range.py#L289) | 34743 |
| [`_epc_incident_action`](03_short_range.py#L362) | 34816 |
| [`_epc_incident_tile`](03_short_range.py#L423) | 34877 |
| [`_epc_lab_amplitude`](03_short_range.py#L476) | 34930 |
| [`_epc_short_blocks`](03_short_range.py#L576) | 35030 |
| [`_epc_gamma_probe`](03_short_range.py#L704) | 35158 |
| [`_epc_gamma_error`](03_short_range.py#L716) | 35170 |
| [`_epc_triplet_projection`](03_short_range.py#L746) | 35200 |
| [`_epc_image_layout`](03_short_range.py#L766) | 35220 |

</details>

## Periodic folding, displaced bonds and phonon messages

<details>
<summary>Definitions in 04_image_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_image_fold`](04_image_sums.py#L3) | 35235 |
| [`_epc_fold`](04_image_sums.py#L52) | 35284 |
| [`_epc_arrays`](04_image_sums.py#L111) | 35343 |
| [`_dynamical_ranges`](04_image_sums.py#L131) | 35363 |
| [`_harmonic_hvp`](04_image_sums.py#L150) | 35382 |
| [`_central_pes_gradient`](04_image_sums.py#L173) | 35405 |
| [`_phonon_cell_columns`](04_image_sums.py#L179) | 35411 |
| [`_fold_phonon_columns`](04_image_sums.py#L206) | 35438 |
| [`_dynamical_columns`](04_image_sums.py#L218) | 35450 |
| [`_epc_dynamical_matrix`](04_image_sums.py#L282) | 35514 |
| [`_phonon_jet_tile`](04_image_sums.py#L302) | 35534 |
| [`_phonon_zeros`](04_image_sums.py#L344) | 35576 |
| [`_phonon_permute`](04_image_sums.py#L348) | 35580 |
| [`_PhononBlochPullback`](04_image_sums.py#L352) | 35584 |
| [`_PhononBlochPullback.__init__`](04_image_sums.py#L362) | 35594 |
| [`_PhononBlochPullback.multiply`](04_image_sums.py#L388) | 35620 |
| [`_PhononBlochPullback.dagger`](04_image_sums.py#L398) | 35630 |
| [`_PhononBlochPullback.columns`](04_image_sums.py#L402) | 35634 |
| [`_PhononBlochPullback.bonds`](04_image_sums.py#L408) | 35640 |
| [`_PhononBlochPullback.site`](04_image_sums.py#L413) | 35645 |
| [`_PhononBlochPullback.auxiliary`](04_image_sums.py#L421) | 35653 |
| [`_PhononBlochPullback.finish`](04_image_sums.py#L428) | 35660 |
| [`_phonon_bond_seeds`](04_image_sums.py#L435) | 35667 |
| [`_phonon_variable`](04_image_sums.py#L439) | 35671 |
| [`_phonon_pull`](04_image_sums.py#L446) | 35678 |
| [`_phonon_local_jet`](04_image_sums.py#L454) | 35686 |
| [`_phonon_irreps`](04_image_sums.py#L488) | 35720 |
| [`_phonon_film`](04_image_sums.py#L497) | 35729 |
| [`_phonon_pack`](04_image_sums.py#L520) | 35752 |
| [`_phonon_site`](04_image_sums.py#L525) | 35757 |
| [`_phonon_message`](04_image_sums.py#L566) | 35798 |
| [`_phonon_transfer`](04_image_sums.py#L634) | 35866 |

</details>

## Primitive meshes, dynamical matrices and cached modes

<details>
<summary>Definitions in 05_phonon_mesh.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_embedding`](05_phonon_mesh.py#L3) | 35905 |
| [`_phonon_spin_maps`](05_phonon_mesh.py#L21) | 35923 |
| [`_phonon_moment_pullback`](05_phonon_mesh.py#L55) | 35957 |
| [`_phonon_primitive_tape`](05_phonon_mesh.py#L83) | 35985 |
| [`_phonon_primitive_tile`](05_phonon_mesh.py#L132) | 36034 |
| [`_phonon_primitive_mesh`](05_phonon_mesh.py#L192) | 36094 |
| [`_mlx_track_leaf`](05_phonon_mesh.py#L205) | 36107 |
| [`_mlx_optional_grad`](05_phonon_mesh.py#L225) | 36127 |
| [`_mlx_sum_partials`](05_phonon_mesh.py#L233) | 36135 |
| [`_phonon_primitive_adjoint`](05_phonon_mesh.py#L241) | 36143 |
| [`_phonon_parameters`](05_phonon_mesh.py#L279) | 36181 |
| [`_PhononMatrixAdjoint`](05_phonon_mesh.py#L287) | 36189 |
| [`_PhononMatrixAdjoint.forward`](05_phonon_mesh.py#L290) | 36192 |
| [`_PhononMatrixAdjoint.backward`](05_phonon_mesh.py#L311) | 36213 |
| [`_mlx_phonon_adjoint`](05_phonon_mesh.py#L341) | 36243 |
| [`_mesh_weights`](05_phonon_mesh.py#L366) | 36268 |
| [`_phonon_site_masses`](05_phonon_mesh.py#L375) | 36277 |
| [`_epc_metric_tensor`](05_phonon_mesh.py#L406) | 36308 |
| [`_epc_range_parameters`](05_phonon_mesh.py#L414) | 36316 |
| [`_require_dynamical_range`](05_phonon_mesh.py#L428) | 36330 |
| [`_phonon_cache_limit`](05_phonon_mesh.py#L462) | 36364 |
| [`_clear_phonon_cache`](05_phonon_mesh.py#L470) | 36372 |
| [`_phonon_cache_stats`](05_phonon_mesh.py#L475) | 36377 |
| [`_FrozenDynamicalCache`](05_phonon_mesh.py#L483) | 36385 |
| [`_FrozenDynamicalCache.__init__`](05_phonon_mesh.py#L490) | 36392 |
| [`_FrozenDynamicalCache.gram_for`](05_phonon_mesh.py#L496) | 36398 |
| [`_FrozenDynamicalCache._trim_grams`](05_phonon_mesh.py#L513) | 36415 |
| [`_FrozenDynamicalCache.for_batch`](05_phonon_mesh.py#L518) | 36420 |
| [`_FrozenDynamicalCache.geometry_keys`](05_phonon_mesh.py#L543) | 36445 |
| [`_FrozenDynamicalCache.lookup`](05_phonon_mesh.py#L585) | 36487 |
| [`_FrozenDynamicalCache.insert`](05_phonon_mesh.py#L605) | 36507 |
| [`_short_phonon_engine`](05_phonon_mesh.py#L624) | 36526 |
| [`_disjoint_force_graph`](05_phonon_mesh.py#L637) | 36539 |
| [`_disjoint_frozen_hessians`](05_phonon_mesh.py#L673) | 36575 |
| [`_fill_frozen_meshes`](05_phonon_mesh.py#L710) | 36612 |
| [`_short_dynamical_mesh`](05_phonon_mesh.py#L787) | 36689 |

</details>

## Scattering grids, acoustic sum rules and phonon frequencies

<details>
<summary>Definitions in 06_scattering_plan.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_plan`](06_scattering_plan.py#L3) | 36710 |
| [`_mlx_from_double`](06_scattering_plan.py#L276) | 36983 |
| [`_phonon_project_asr`](06_scattering_plan.py#L281) | 36988 |
| [`_phonon_short_mean`](06_scattering_plan.py#L295) | 37002 |
| [`_phonon_spread_from_scatter`](06_scattering_plan.py#L312) | 37019 |
| [`_phonon_short_moments`](06_scattering_plan.py#L319) | 37026 |
| [`_epc_diagonalize_modes`](06_scattering_plan.py#L342) | 37049 |
| [`_epc_frequency_tiles`](06_scattering_plan.py#L384) | 37091 |
| [`_epc_solve_modes`](06_scattering_plan.py#L425) | 37132 |
| [`_epc_exact_fold`](06_scattering_plan.py#L436) | 37143 |
| [`_epc_shift_indices`](06_scattering_plan.py#L444) | 37151 |
| [`_EPCShiftTape`](06_scattering_plan.py#L463) | 37170 |
| [`_EPCShiftTape.__init__`](06_scattering_plan.py#L465) | 37172 |
| [`_EPCShiftTape.save`](06_scattering_plan.py#L469) | 37176 |
| [`_epc_shifted_states`](06_scattering_plan.py#L476) | 37183 |
| [`_epc_zero_point`](06_scattering_plan.py#L528) | 37235 |
| [`_epc_project_tile`](06_scattering_plan.py#L538) | 37245 |
| [`_epc_fold_tile`](06_scattering_plan.py#L563) | 37270 |
| [`_epc_wide_tile`](06_scattering_plan.py#L602) | 37309 |
| [`_epc_vertex_window`](06_scattering_plan.py#L625) | 37332 |
| [`_epc_observables`](06_scattering_plan.py#L640) | 37347 |

</details>

## Electron–phonon matrix elements, linewidths and spectral weights

<details>
<summary>Definitions in 07_scattering_matrix.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_contract`](07_scattering_matrix.py#L3) | 37367 |

</details>

## Bloch windows, band derivatives and transport factors

<details>
<summary>Definitions in 08_transport.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_window_population`](08_transport.py#L9) | 37637 |
| [`_window_array`](08_transport.py#L38) | 37666 |
| [`_window_metric_ritz`](08_transport.py#L43) | 37671 |
| [`_SparseBlochPencil`](08_transport.py#L52) | 37680 |
| [`_SparseBlochPencil.__init__`](08_transport.py#L59) | 37687 |
| [`_SparseBlochPencil._apply`](08_transport.py#L78) | 37706 |
| [`_SparseBlochPencil.action`](08_transport.py#L88) | 37716 |
| [`_SparseBlochPencil.solve_metric`](08_transport.py#L93) | 37721 |
| [`_SparseBlochPencil.preconditioner`](08_transport.py#L119) | 37747 |
| [`_SparseBlochPencil.local_inverse`](08_transport.py#L142) | 37770 |
| [`_SparseBlochPencil.solve`](08_transport.py#L178) | 37806 |
| [`_transport_mesh`](08_transport.py#L280) | 37908 |
| [`_fermi_pair`](08_transport.py#L310) | 37938 |
| [`_fermi_fixed_count`](08_transport.py#L318) | 37946 |
| [`_transport_statistics`](08_transport.py#L356) | 37984 |
| [`_transport_star_group`](08_transport.py#L387) | 38015 |
| [`_transport_multiplets`](08_transport.py#L412) | 38040 |
| [`_transport_factors`](08_transport.py#L426) | 38054 |
| [`_transport_integrate`](08_transport.py#L447) | 38075 |
| [`_multiplet_pairs`](08_transport.py#L484) | 38112 |
| [`_average_band_groups`](08_transport.py#L496) | 38124 |
| [`_complete_band_interval`](08_transport.py#L504) | 38132 |
| [`_epc_window_fields`](08_transport.py#L513) | 38141 |
| [`_epc_window_frames`](08_transport.py#L567) | 38195 |
| [`_epc_window_output`](08_transport.py#L591) | 38219 |

</details>

## Joint electronic and vibrational calculations

<details>
<summary>Definitions in 09_quantum_window.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`QuantumWindowEngine`](09_quantum_window.py#L3) | 38272 |
| [`QuantumWindowEngine.__init__`](09_quantum_window.py#L14) | 38283 |
| [`QuantumWindowEngine._scope`](09_quantum_window.py#L82) | 38351 |
| [`QuantumWindowEngine._directions`](09_quantum_window.py#L87) | 38356 |
| [`QuantumWindowEngine._dense`](09_quantum_window.py#L93) | 38362 |
| [`QuantumWindowEngine._band_tiles`](09_quantum_window.py#L101) | 38370 |
| [`QuantumWindowEngine.fermi_level`](09_quantum_window.py#L121) | 38390 |
| [`QuantumWindowEngine.bands`](09_quantum_window.py#L165) | 38434 |
| [`QuantumWindowEngine._current_snapshot`](09_quantum_window.py#L197) | 38466 |
| [`QuantumWindowEngine.prepare_force_constants`](09_quantum_window.py#L202) | 38471 |
| [`QuantumWindowEngine._ad`](09_quantum_window.py#L214) | 38483 |
| [`QuantumWindowEngine._fields`](09_quantum_window.py#L223) | 38492 |
| [`QuantumWindowEngine.harmonic_response`](09_quantum_window.py#L233) | 38502 |
| [`QuantumWindowEngine._displacement_action`](09_quantum_window.py#L278) | 38547 |
| [`QuantumWindowEngine.phonons`](09_quantum_window.py#L289) | 38558 |
| [`QuantumWindowEngine._modes`](09_quantum_window.py#L303) | 38572 |
| [`QuantumWindowEngine._select`](09_quantum_window.py#L325) | 38594 |
| [`QuantumWindowEngine._projected_vertex`](09_quantum_window.py#L336) | 38605 |
| [`QuantumWindowEngine._coupling_tile`](09_quantum_window.py#L424) | 38693 |
| [`QuantumWindowEngine.couplings`](09_quantum_window.py#L453) | 38722 |
| [`QuantumWindowEngine._velocity_tile`](09_quantum_window.py#L596) | 38865 |
| [`QuantumWindowEngine._velocity_block`](09_quantum_window.py#L643) | 38912 |
| [`QuantumWindowEngine.velocities`](09_quantum_window.py#L698) | 38967 |
| [`QuantumWindowEngine.linewidths`](09_quantum_window.py#L721) | 38990 |
| [`QuantumWindowEngine.transport`](09_quantum_window.py#L755) | 39024 |

</details>
