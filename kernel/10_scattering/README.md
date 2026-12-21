# Phonons and electron–phonon coupling

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_polar_response.py`](01_polar_response.py) | 33337–33961 | Band derivatives, polar fields and mode conventions |
| [`02_strain.py`](02_strain.py) | 33962–34543 | Metric projection, elastic relaxation and internal strain |
| [`03_short_range.py`](03_short_range.py) | 34544–35321 | Three-centre derivatives, local scattering and basis motion |
| [`04_image_sums.py`](04_image_sums.py) | 35322–35991 | Periodic folding, displaced bonds and phonon messages |
| [`05_phonon_mesh.py`](05_phonon_mesh.py) | 35992–36796 | Primitive meshes, dynamical matrices and cached modes |
| [`06_scattering_plan.py`](06_scattering_plan.py) | 36797–37453 | Scattering grids, acoustic sum rules and phonon frequencies |
| [`07_scattering_matrix.py`](07_scattering_matrix.py) | 37454–37717 | Electron–phonon matrix elements, linewidths and spectral weights |
| [`08_transport.py`](08_transport.py) | 37718–38358 | Bloch windows, band derivatives and transport factors |
| [`09_quantum_window.py`](09_quantum_window.py) | 38359–39244 | Joint electronic and vibrational calculations |

## Band derivatives, polar fields and mode conventions

<details>
<summary>Definitions in 01_polar_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_epc_readout_guard`](01_polar_response.py#L3) | 33339 |
| [`_mlx_epc_wide`](01_polar_response.py#L8) | 33344 |
| [`_mlx_epc_features`](01_polar_response.py#L12) | 33348 |
| [`_mlx_epc_context`](01_polar_response.py#L17) | 33353 |
| [`_mlx_shared_features`](01_polar_response.py#L23) | 33359 |
| [`_band_packet_ranges`](01_polar_response.py#L40) | 33376 |
| [`_mlx_orbital_bases`](01_polar_response.py#L61) | 33397 |
| [`_mlx_band_terms`](01_polar_response.py#L77) | 33413 |
| [`_mlx_band_packet`](01_polar_response.py#L137) | 33473 |
| [`_epc_mode`](01_polar_response.py#L232) | 33568 |
| [`_epc_neutral_born`](01_polar_response.py#L239) | 33575 |
| [`_epc_reciprocal`](01_polar_response.py#L243) | 33579 |
| [`_epc_wave_grid`](01_polar_response.py#L252) | 33588 |
| [`_epc_waves`](01_polar_response.py#L267) | 33603 |
| [`_epc_k0`](01_polar_response.py#L277) | 33613 |
| [`_epc_carriers`](01_polar_response.py#L282) | 33618 |
| [`_epc_coulomb`](01_polar_response.py#L310) | 33646 |
| [`_epc_comoving_sources`](01_polar_response.py#L345) | 33681 |
| [`_validate_epc_quadrupole`](01_polar_response.py#L370) | 33706 |
| [`_epc_polar_fields`](01_polar_response.py#L379) | 33715 |
| [`_epc_nonanalytic`](01_polar_response.py#L445) | 33781 |
| [`_epc_long_range`](01_polar_response.py#L452) | 33788 |
| [`_epc_averager`](01_polar_response.py#L486) | 33822 |
| [`_epc_mm`](01_polar_response.py#L499) | 33835 |
| [`_epc_amplitudes`](01_polar_response.py#L506) | 33842 |
| [`_epc_purities`](01_polar_response.py#L514) | 33850 |
| [`_epc_phase_reference`](01_polar_response.py#L535) | 33871 |
| [`_epc_phase_moments`](01_polar_response.py#L554) | 33890 |
| [`_epc_phase_contraction`](01_polar_response.py#L560) | 33896 |
| [`_epc_rotation_offset`](01_polar_response.py#L575) | 33911 |
| [`_epc_intensity_adjoint`](01_polar_response.py#L589) | 33925 |

</details>

## Metric projection, elastic relaxation and internal strain

<details>
<summary>Definitions in 02_strain.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_fixed_metric_projection`](02_strain.py#L3) | 33964 |
| [`_epc_fixed_metric_adjoint`](02_strain.py#L7) | 33968 |
| [`_EPCFixedMetric`](02_strain.py#L34) | 33995 |
| [`_EPCFixedMetric.forward`](02_strain.py#L36) | 33997 |
| [`_EPCFixedMetric.backward`](02_strain.py#L42) | 34003 |
| [`_EPCIntensity`](02_strain.py#L46) | 34007 |
| [`_EPCIntensity.forward`](02_strain.py#L48) | 34009 |
| [`_EPCIntensity.backward`](02_strain.py#L54) | 34015 |
| [`_epc_band_intensity`](02_strain.py#L58) | 34019 |
| [`_epc_scattering`](02_strain.py#L88) | 34049 |
| [`_EPCRow`](02_strain.py#L182) | 34143 |
| [`_InternalStrain`](02_strain.py#L241) | 34202 |
| [`_InternalStrain.gram`](02_strain.py#L262) | 34223 |
| [`_InternalStrain.cached`](02_strain.py#L305) | 34266 |
| [`_InternalStrain.contract`](02_strain.py#L324) | 34285 |
| [`_InternalStrain.at`](02_strain.py#L344) | 34305 |
| [`_InternalStrain.action`](02_strain.py#L377) | 34338 |
| [`_InternalStrain.matrix`](02_strain.py#L433) | 34394 |
| [`_work_dilation`](02_strain.py#L451) | 34412 |
| [`_internal_stiffness`](02_strain.py#L459) | 34420 |
| [`_epc_site_stiffness`](02_strain.py#L489) | 34450 |
| [`_harmonic_increment`](02_strain.py#L531) | 34492 |
| [`_epc_requested_outputs`](02_strain.py#L537) | 34498 |
| [`_epc_triples`](02_strain.py#L555) | 34516 |
| [`_epc_incidence_cache`](02_strain.py#L579) | 34540 |

</details>

## Three-centre derivatives, local scattering and basis motion

<details>
<summary>Definitions in 03_short_range.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_incidence_layout`](03_short_range.py#L3) | 34546 |
| [`_epc_triplet_index`](03_short_range.py#L33) | 34576 |
| [`_epc_rotation_stencil`](03_short_range.py#L41) | 34584 |
| [`_epc_generators`](03_short_range.py#L66) | 34609 |
| [`_epc_rotation_blocks`](03_short_range.py#L77) | 34620 |
| [`_epc_stretch_scale`](03_short_range.py#L94) | 34637 |
| [`_epc_species_features`](03_short_range.py#L99) | 34642 |
| [`_epc_bond_radial`](03_short_range.py#L105) | 34648 |
| [`_epc_bond_blocks`](03_short_range.py#L124) | 34667 |
| [`_epc_stretch_pairs`](03_short_range.py#L151) | 34694 |
| [`_epc_strain_wave`](03_short_range.py#L169) | 34712 |
| [`_epc_strain_fold`](03_short_range.py#L189) | 34732 |
| [`_epc_bond_triplets`](03_short_range.py#L198) | 34741 |
| [`_epc_bond_frame`](03_short_range.py#L225) | 34768 |
| [`_epc_translation_basis`](03_short_range.py#L249) | 34792 |
| [`_epc_lab_features`](03_short_range.py#L268) | 34811 |
| [`_epc_translation_tile`](03_short_range.py#L289) | 34832 |
| [`_epc_incident_action`](03_short_range.py#L362) | 34905 |
| [`_epc_incident_tile`](03_short_range.py#L423) | 34966 |
| [`_epc_lab_amplitude`](03_short_range.py#L476) | 35019 |
| [`_epc_short_blocks`](03_short_range.py#L576) | 35119 |
| [`_epc_gamma_probe`](03_short_range.py#L704) | 35247 |
| [`_epc_gamma_error`](03_short_range.py#L716) | 35259 |
| [`_epc_triplet_projection`](03_short_range.py#L746) | 35289 |
| [`_epc_image_layout`](03_short_range.py#L766) | 35309 |

</details>

## Periodic folding, displaced bonds and phonon messages

<details>
<summary>Definitions in 04_image_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_image_fold`](04_image_sums.py#L3) | 35324 |
| [`_epc_fold`](04_image_sums.py#L52) | 35373 |
| [`_epc_arrays`](04_image_sums.py#L111) | 35432 |
| [`_dynamical_ranges`](04_image_sums.py#L131) | 35452 |
| [`_harmonic_hvp`](04_image_sums.py#L150) | 35471 |
| [`_central_pes_gradient`](04_image_sums.py#L173) | 35494 |
| [`_phonon_cell_columns`](04_image_sums.py#L179) | 35500 |
| [`_fold_phonon_columns`](04_image_sums.py#L206) | 35527 |
| [`_dynamical_columns`](04_image_sums.py#L218) | 35539 |
| [`_epc_dynamical_matrix`](04_image_sums.py#L282) | 35603 |
| [`_phonon_jet_tile`](04_image_sums.py#L302) | 35623 |
| [`_phonon_zeros`](04_image_sums.py#L344) | 35665 |
| [`_phonon_permute`](04_image_sums.py#L348) | 35669 |
| [`_PhononBlochPullback`](04_image_sums.py#L352) | 35673 |
| [`_PhononBlochPullback.__init__`](04_image_sums.py#L362) | 35683 |
| [`_PhononBlochPullback.multiply`](04_image_sums.py#L388) | 35709 |
| [`_PhononBlochPullback.dagger`](04_image_sums.py#L398) | 35719 |
| [`_PhononBlochPullback.columns`](04_image_sums.py#L402) | 35723 |
| [`_PhononBlochPullback.bonds`](04_image_sums.py#L408) | 35729 |
| [`_PhononBlochPullback.site`](04_image_sums.py#L413) | 35734 |
| [`_PhononBlochPullback.auxiliary`](04_image_sums.py#L421) | 35742 |
| [`_PhononBlochPullback.finish`](04_image_sums.py#L428) | 35749 |
| [`_phonon_bond_seeds`](04_image_sums.py#L435) | 35756 |
| [`_phonon_variable`](04_image_sums.py#L439) | 35760 |
| [`_phonon_pull`](04_image_sums.py#L446) | 35767 |
| [`_phonon_local_jet`](04_image_sums.py#L454) | 35775 |
| [`_phonon_irreps`](04_image_sums.py#L488) | 35809 |
| [`_phonon_film`](04_image_sums.py#L497) | 35818 |
| [`_phonon_pack`](04_image_sums.py#L520) | 35841 |
| [`_phonon_site`](04_image_sums.py#L525) | 35846 |
| [`_phonon_message`](04_image_sums.py#L566) | 35887 |
| [`_phonon_transfer`](04_image_sums.py#L634) | 35955 |

</details>

## Primitive meshes, dynamical matrices and cached modes

<details>
<summary>Definitions in 05_phonon_mesh.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_embedding`](05_phonon_mesh.py#L3) | 35994 |
| [`_phonon_spin_maps`](05_phonon_mesh.py#L21) | 36012 |
| [`_phonon_moment_pullback`](05_phonon_mesh.py#L55) | 36046 |
| [`_phonon_primitive_tape`](05_phonon_mesh.py#L83) | 36074 |
| [`_phonon_primitive_tile`](05_phonon_mesh.py#L132) | 36123 |
| [`_phonon_primitive_mesh`](05_phonon_mesh.py#L192) | 36183 |
| [`_mlx_track_leaf`](05_phonon_mesh.py#L205) | 36196 |
| [`_mlx_optional_grad`](05_phonon_mesh.py#L225) | 36216 |
| [`_mlx_sum_partials`](05_phonon_mesh.py#L233) | 36224 |
| [`_phonon_primitive_adjoint`](05_phonon_mesh.py#L241) | 36232 |
| [`_phonon_parameters`](05_phonon_mesh.py#L279) | 36270 |
| [`_PhononMatrixAdjoint`](05_phonon_mesh.py#L287) | 36278 |
| [`_PhononMatrixAdjoint.forward`](05_phonon_mesh.py#L290) | 36281 |
| [`_PhononMatrixAdjoint.backward`](05_phonon_mesh.py#L311) | 36302 |
| [`_mlx_phonon_adjoint`](05_phonon_mesh.py#L341) | 36332 |
| [`_mesh_weights`](05_phonon_mesh.py#L366) | 36357 |
| [`_phonon_site_masses`](05_phonon_mesh.py#L375) | 36366 |
| [`_epc_metric_tensor`](05_phonon_mesh.py#L406) | 36397 |
| [`_epc_range_parameters`](05_phonon_mesh.py#L414) | 36405 |
| [`_require_dynamical_range`](05_phonon_mesh.py#L428) | 36419 |
| [`_phonon_cache_limit`](05_phonon_mesh.py#L462) | 36453 |
| [`_clear_phonon_cache`](05_phonon_mesh.py#L470) | 36461 |
| [`_phonon_cache_stats`](05_phonon_mesh.py#L475) | 36466 |
| [`_FrozenDynamicalCache`](05_phonon_mesh.py#L483) | 36474 |
| [`_FrozenDynamicalCache.__init__`](05_phonon_mesh.py#L490) | 36481 |
| [`_FrozenDynamicalCache.gram_for`](05_phonon_mesh.py#L496) | 36487 |
| [`_FrozenDynamicalCache._trim_grams`](05_phonon_mesh.py#L513) | 36504 |
| [`_FrozenDynamicalCache.for_batch`](05_phonon_mesh.py#L518) | 36509 |
| [`_FrozenDynamicalCache.geometry_keys`](05_phonon_mesh.py#L543) | 36534 |
| [`_FrozenDynamicalCache.lookup`](05_phonon_mesh.py#L585) | 36576 |
| [`_FrozenDynamicalCache.insert`](05_phonon_mesh.py#L605) | 36596 |
| [`_short_phonon_engine`](05_phonon_mesh.py#L624) | 36615 |
| [`_disjoint_force_graph`](05_phonon_mesh.py#L637) | 36628 |
| [`_disjoint_frozen_hessians`](05_phonon_mesh.py#L673) | 36664 |
| [`_fill_frozen_meshes`](05_phonon_mesh.py#L710) | 36701 |
| [`_short_dynamical_mesh`](05_phonon_mesh.py#L787) | 36778 |

</details>

## Scattering grids, acoustic sum rules and phonon frequencies

<details>
<summary>Definitions in 06_scattering_plan.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_plan`](06_scattering_plan.py#L3) | 36799 |
| [`_mlx_from_double`](06_scattering_plan.py#L276) | 37072 |
| [`_phonon_project_asr`](06_scattering_plan.py#L281) | 37077 |
| [`_phonon_short_mean`](06_scattering_plan.py#L295) | 37091 |
| [`_phonon_spread_from_scatter`](06_scattering_plan.py#L312) | 37108 |
| [`_phonon_short_moments`](06_scattering_plan.py#L319) | 37115 |
| [`_epc_diagonalize_modes`](06_scattering_plan.py#L342) | 37138 |
| [`_epc_frequency_tiles`](06_scattering_plan.py#L384) | 37180 |
| [`_epc_solve_modes`](06_scattering_plan.py#L425) | 37221 |
| [`_epc_exact_fold`](06_scattering_plan.py#L436) | 37232 |
| [`_epc_shift_indices`](06_scattering_plan.py#L444) | 37240 |
| [`_EPCShiftTape`](06_scattering_plan.py#L463) | 37259 |
| [`_EPCShiftTape.__init__`](06_scattering_plan.py#L465) | 37261 |
| [`_EPCShiftTape.save`](06_scattering_plan.py#L469) | 37265 |
| [`_epc_shifted_states`](06_scattering_plan.py#L476) | 37272 |
| [`_epc_zero_point`](06_scattering_plan.py#L528) | 37324 |
| [`_epc_project_tile`](06_scattering_plan.py#L538) | 37334 |
| [`_epc_fold_tile`](06_scattering_plan.py#L563) | 37359 |
| [`_epc_wide_tile`](06_scattering_plan.py#L602) | 37398 |
| [`_epc_vertex_window`](06_scattering_plan.py#L625) | 37421 |
| [`_epc_observables`](06_scattering_plan.py#L640) | 37436 |

</details>

## Electron–phonon matrix elements, linewidths and spectral weights

<details>
<summary>Definitions in 07_scattering_matrix.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_contract`](07_scattering_matrix.py#L3) | 37456 |

</details>

## Bloch windows, band derivatives and transport factors

<details>
<summary>Definitions in 08_transport.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_window_population`](08_transport.py#L9) | 37726 |
| [`_window_array`](08_transport.py#L38) | 37755 |
| [`_window_metric_ritz`](08_transport.py#L43) | 37760 |
| [`_SparseBlochPencil`](08_transport.py#L52) | 37769 |
| [`_SparseBlochPencil.__init__`](08_transport.py#L59) | 37776 |
| [`_SparseBlochPencil._apply`](08_transport.py#L78) | 37795 |
| [`_SparseBlochPencil.action`](08_transport.py#L88) | 37805 |
| [`_SparseBlochPencil.solve_metric`](08_transport.py#L93) | 37810 |
| [`_SparseBlochPencil.preconditioner`](08_transport.py#L119) | 37836 |
| [`_SparseBlochPencil.local_inverse`](08_transport.py#L142) | 37859 |
| [`_SparseBlochPencil.solve`](08_transport.py#L178) | 37895 |
| [`_transport_mesh`](08_transport.py#L280) | 37997 |
| [`_fermi_pair`](08_transport.py#L310) | 38027 |
| [`_fermi_fixed_count`](08_transport.py#L318) | 38035 |
| [`_transport_statistics`](08_transport.py#L356) | 38073 |
| [`_transport_star_group`](08_transport.py#L387) | 38104 |
| [`_transport_multiplets`](08_transport.py#L412) | 38129 |
| [`_transport_factors`](08_transport.py#L426) | 38143 |
| [`_transport_integrate`](08_transport.py#L447) | 38164 |
| [`_multiplet_pairs`](08_transport.py#L484) | 38201 |
| [`_average_band_groups`](08_transport.py#L496) | 38213 |
| [`_complete_band_interval`](08_transport.py#L504) | 38221 |
| [`_epc_window_fields`](08_transport.py#L513) | 38230 |
| [`_epc_window_frames`](08_transport.py#L567) | 38284 |
| [`_epc_window_output`](08_transport.py#L591) | 38308 |

</details>

## Joint electronic and vibrational calculations

<details>
<summary>Definitions in 09_quantum_window.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`QuantumWindowEngine`](09_quantum_window.py#L3) | 38361 |
| [`QuantumWindowEngine.__init__`](09_quantum_window.py#L14) | 38372 |
| [`QuantumWindowEngine._scope`](09_quantum_window.py#L82) | 38440 |
| [`QuantumWindowEngine._directions`](09_quantum_window.py#L87) | 38445 |
| [`QuantumWindowEngine._dense`](09_quantum_window.py#L93) | 38451 |
| [`QuantumWindowEngine._band_tiles`](09_quantum_window.py#L101) | 38459 |
| [`QuantumWindowEngine.fermi_level`](09_quantum_window.py#L121) | 38479 |
| [`QuantumWindowEngine.bands`](09_quantum_window.py#L165) | 38523 |
| [`QuantumWindowEngine._current_snapshot`](09_quantum_window.py#L197) | 38555 |
| [`QuantumWindowEngine.prepare_force_constants`](09_quantum_window.py#L202) | 38560 |
| [`QuantumWindowEngine._ad`](09_quantum_window.py#L214) | 38572 |
| [`QuantumWindowEngine._fields`](09_quantum_window.py#L223) | 38581 |
| [`QuantumWindowEngine.harmonic_response`](09_quantum_window.py#L233) | 38591 |
| [`QuantumWindowEngine._displacement_action`](09_quantum_window.py#L278) | 38636 |
| [`QuantumWindowEngine.phonons`](09_quantum_window.py#L289) | 38647 |
| [`QuantumWindowEngine._modes`](09_quantum_window.py#L303) | 38661 |
| [`QuantumWindowEngine._select`](09_quantum_window.py#L325) | 38683 |
| [`QuantumWindowEngine._projected_vertex`](09_quantum_window.py#L336) | 38694 |
| [`QuantumWindowEngine._coupling_tile`](09_quantum_window.py#L424) | 38782 |
| [`QuantumWindowEngine.couplings`](09_quantum_window.py#L453) | 38811 |
| [`QuantumWindowEngine._velocity_tile`](09_quantum_window.py#L596) | 38954 |
| [`QuantumWindowEngine._velocity_block`](09_quantum_window.py#L643) | 39001 |
| [`QuantumWindowEngine.velocities`](09_quantum_window.py#L698) | 39056 |
| [`QuantumWindowEngine.linewidths`](09_quantum_window.py#L721) | 39079 |
| [`QuantumWindowEngine.transport`](09_quantum_window.py#L755) | 39113 |

</details>
