# Phonons and electron–phonon coupling

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_polar_response.py`](01_polar_response.py) | 33581–34334 | Band derivatives, polar fields and mode conventions |
| [`02_strain.py`](02_strain.py) | 34335–34918 | Metric projection, elastic relaxation and internal strain |
| [`03_short_range.py`](03_short_range.py) | 34919–35696 | Three-center derivatives, local scattering and basis motion |
| [`04_image_sums.py`](04_image_sums.py) | 35697–36366 | Periodic folding, displaced bonds and phonon messages |
| [`05_phonon_mesh.py`](05_phonon_mesh.py) | 36367–37171 | Primitive meshes, dynamical matrices and cached modes |
| [`06_scattering_plan.py`](06_scattering_plan.py) | 37172–37833 | Scattering grids, acoustic sum rules and phonon frequencies |
| [`07_scattering_matrix.py`](07_scattering_matrix.py) | 37834–38096 | Electron–phonon matrix elements, linewidths and spectral weights |
| [`08_transport.py`](08_transport.py) | 38097–38757 | Bloch windows, band derivatives and transport factors |
| [`09_quantum_window.py`](09_quantum_window.py) | 38758–39638 | Joint electronic and vibrational calculations |

## Band derivatives, polar fields and mode conventions

<details>
<summary>Definitions in 01_polar_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_mlx_epc_readout_guard`](01_polar_response.py#L3) | 33583 |
| [`_mlx_epc_wide`](01_polar_response.py#L8) | 33588 |
| [`_mlx_epc_features`](01_polar_response.py#L12) | 33592 |
| [`_mlx_epc_context`](01_polar_response.py#L17) | 33597 |
| [`_mlx_shared_features`](01_polar_response.py#L23) | 33603 |
| [`_band_packet_ranges`](01_polar_response.py#L40) | 33620 |
| [`_mlx_orbital_bases`](01_polar_response.py#L61) | 33641 |
| [`_mlx_band_terms`](01_polar_response.py#L77) | 33657 |
| [`_mlx_band_packet`](01_polar_response.py#L137) | 33717 |
| [`_epc_mode`](01_polar_response.py#L232) | 33812 |
| [`_epc_neutral_born`](01_polar_response.py#L239) | 33819 |
| [`_epc_physical_born`](01_polar_response.py#L243) | 33823 |
| [`_epc_reciprocal`](01_polar_response.py#L262) | 33842 |
| [`_epc_wave_grid`](01_polar_response.py#L271) | 33851 |
| [`_epc_waves`](01_polar_response.py#L285) | 33865 |
| [`_epc_k0`](01_polar_response.py#L295) | 33875 |
| [`_epc_carriers`](01_polar_response.py#L300) | 33880 |
| [`_epc_coulomb`](01_polar_response.py#L328) | 33908 |
| [`_epc_carrier_fit`](01_polar_response.py#L364) | 33944 |
| [`_epc_comoving_sources`](01_polar_response.py#L398) | 33978 |
| [`_validate_epc_quadrupole`](01_polar_response.py#L441) | 34021 |
| [`_epc_sheet_axis`](01_polar_response.py#L450) | 34030 |
| [`_epc_odd_sheet`](01_polar_response.py#L461) | 34041 |
| [`_epc_polar_fields`](01_polar_response.py#L492) | 34072 |
| [`_epc_nonanalytic`](01_polar_response.py#L574) | 34154 |
| [`_epc_long_range`](01_polar_response.py#L581) | 34161 |
| [`_epc_averager`](01_polar_response.py#L615) | 34195 |
| [`_epc_mm`](01_polar_response.py#L628) | 34208 |
| [`_epc_amplitudes`](01_polar_response.py#L635) | 34215 |
| [`_epc_purities`](01_polar_response.py#L643) | 34223 |
| [`_epc_phase_reference`](01_polar_response.py#L664) | 34244 |
| [`_epc_phase_moments`](01_polar_response.py#L683) | 34263 |
| [`_epc_phase_contraction`](01_polar_response.py#L689) | 34269 |
| [`_epc_rotation_offset`](01_polar_response.py#L704) | 34284 |
| [`_epc_intensity_adjoint`](01_polar_response.py#L718) | 34298 |

</details>

## Metric projection, elastic relaxation and internal strain

<details>
<summary>Definitions in 02_strain.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_fixed_metric_projection`](02_strain.py#L3) | 34337 |
| [`_epc_fixed_metric_adjoint`](02_strain.py#L7) | 34341 |
| [`_EPCFixedMetric`](02_strain.py#L34) | 34368 |
| [`_EPCFixedMetric.forward`](02_strain.py#L36) | 34370 |
| [`_EPCFixedMetric.backward`](02_strain.py#L42) | 34376 |
| [`_EPCIntensity`](02_strain.py#L46) | 34380 |
| [`_EPCIntensity.forward`](02_strain.py#L48) | 34382 |
| [`_EPCIntensity.backward`](02_strain.py#L54) | 34388 |
| [`_epc_band_intensity`](02_strain.py#L58) | 34392 |
| [`_epc_scattering`](02_strain.py#L88) | 34422 |
| [`_EPCRow`](02_strain.py#L182) | 34516 |
| [`_InternalStrain`](02_strain.py#L243) | 34577 |
| [`_InternalStrain.gram`](02_strain.py#L264) | 34598 |
| [`_InternalStrain.cached`](02_strain.py#L307) | 34641 |
| [`_InternalStrain.contract`](02_strain.py#L326) | 34660 |
| [`_InternalStrain.at`](02_strain.py#L346) | 34680 |
| [`_InternalStrain.action`](02_strain.py#L379) | 34713 |
| [`_InternalStrain.matrix`](02_strain.py#L435) | 34769 |
| [`_work_dilation`](02_strain.py#L453) | 34787 |
| [`_internal_stiffness`](02_strain.py#L461) | 34795 |
| [`_epc_site_stiffness`](02_strain.py#L491) | 34825 |
| [`_harmonic_increment`](02_strain.py#L533) | 34867 |
| [`_epc_requested_outputs`](02_strain.py#L539) | 34873 |
| [`_epc_triples`](02_strain.py#L557) | 34891 |
| [`_epc_incidence_cache`](02_strain.py#L581) | 34915 |

</details>

## Three-center derivatives, local scattering and basis motion

<details>
<summary>Definitions in 03_short_range.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_incidence_layout`](03_short_range.py#L3) | 34921 |
| [`_epc_triplet_index`](03_short_range.py#L33) | 34951 |
| [`_epc_rotation_stencil`](03_short_range.py#L41) | 34959 |
| [`_epc_generators`](03_short_range.py#L66) | 34984 |
| [`_epc_rotation_blocks`](03_short_range.py#L77) | 34995 |
| [`_epc_stretch_scale`](03_short_range.py#L94) | 35012 |
| [`_epc_species_features`](03_short_range.py#L99) | 35017 |
| [`_epc_bond_radial`](03_short_range.py#L105) | 35023 |
| [`_epc_bond_blocks`](03_short_range.py#L124) | 35042 |
| [`_epc_stretch_pairs`](03_short_range.py#L151) | 35069 |
| [`_epc_strain_wave`](03_short_range.py#L169) | 35087 |
| [`_epc_strain_fold`](03_short_range.py#L189) | 35107 |
| [`_epc_bond_triplets`](03_short_range.py#L198) | 35116 |
| [`_epc_bond_frame`](03_short_range.py#L225) | 35143 |
| [`_epc_translation_basis`](03_short_range.py#L249) | 35167 |
| [`_epc_lab_features`](03_short_range.py#L268) | 35186 |
| [`_epc_translation_tile`](03_short_range.py#L289) | 35207 |
| [`_epc_incident_action`](03_short_range.py#L362) | 35280 |
| [`_epc_incident_tile`](03_short_range.py#L423) | 35341 |
| [`_epc_lab_amplitude`](03_short_range.py#L476) | 35394 |
| [`_epc_short_blocks`](03_short_range.py#L576) | 35494 |
| [`_epc_gamma_probe`](03_short_range.py#L704) | 35622 |
| [`_epc_gamma_error`](03_short_range.py#L716) | 35634 |
| [`_epc_triplet_projection`](03_short_range.py#L746) | 35664 |
| [`_epc_image_layout`](03_short_range.py#L766) | 35684 |

</details>

## Periodic folding, displaced bonds and phonon messages

<details>
<summary>Definitions in 04_image_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_image_fold`](04_image_sums.py#L3) | 35699 |
| [`_epc_fold`](04_image_sums.py#L52) | 35748 |
| [`_epc_arrays`](04_image_sums.py#L111) | 35807 |
| [`_dynamical_ranges`](04_image_sums.py#L131) | 35827 |
| [`_harmonic_hvp`](04_image_sums.py#L150) | 35846 |
| [`_central_pes_gradient`](04_image_sums.py#L173) | 35869 |
| [`_phonon_cell_columns`](04_image_sums.py#L179) | 35875 |
| [`_fold_phonon_columns`](04_image_sums.py#L206) | 35902 |
| [`_dynamical_columns`](04_image_sums.py#L218) | 35914 |
| [`_epc_dynamical_matrix`](04_image_sums.py#L282) | 35978 |
| [`_phonon_jet_tile`](04_image_sums.py#L302) | 35998 |
| [`_phonon_zeros`](04_image_sums.py#L344) | 36040 |
| [`_phonon_permute`](04_image_sums.py#L348) | 36044 |
| [`_PhononBlochPullback`](04_image_sums.py#L352) | 36048 |
| [`_PhononBlochPullback.__init__`](04_image_sums.py#L362) | 36058 |
| [`_PhononBlochPullback.multiply`](04_image_sums.py#L388) | 36084 |
| [`_PhononBlochPullback.dagger`](04_image_sums.py#L398) | 36094 |
| [`_PhononBlochPullback.columns`](04_image_sums.py#L402) | 36098 |
| [`_PhononBlochPullback.bonds`](04_image_sums.py#L408) | 36104 |
| [`_PhononBlochPullback.site`](04_image_sums.py#L413) | 36109 |
| [`_PhononBlochPullback.auxiliary`](04_image_sums.py#L421) | 36117 |
| [`_PhononBlochPullback.finish`](04_image_sums.py#L428) | 36124 |
| [`_phonon_bond_seeds`](04_image_sums.py#L435) | 36131 |
| [`_phonon_variable`](04_image_sums.py#L439) | 36135 |
| [`_phonon_pull`](04_image_sums.py#L446) | 36142 |
| [`_phonon_local_jet`](04_image_sums.py#L454) | 36150 |
| [`_phonon_irreps`](04_image_sums.py#L488) | 36184 |
| [`_phonon_film`](04_image_sums.py#L497) | 36193 |
| [`_phonon_pack`](04_image_sums.py#L520) | 36216 |
| [`_phonon_site`](04_image_sums.py#L525) | 36221 |
| [`_phonon_message`](04_image_sums.py#L566) | 36262 |
| [`_phonon_transfer`](04_image_sums.py#L634) | 36330 |

</details>

## Primitive meshes, dynamical matrices and cached modes

<details>
<summary>Definitions in 05_phonon_mesh.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_phonon_embedding`](05_phonon_mesh.py#L3) | 36369 |
| [`_phonon_spin_maps`](05_phonon_mesh.py#L21) | 36387 |
| [`_phonon_moment_pullback`](05_phonon_mesh.py#L55) | 36421 |
| [`_phonon_primitive_tape`](05_phonon_mesh.py#L83) | 36449 |
| [`_phonon_primitive_tile`](05_phonon_mesh.py#L132) | 36498 |
| [`_phonon_primitive_mesh`](05_phonon_mesh.py#L192) | 36558 |
| [`_mlx_track_leaf`](05_phonon_mesh.py#L205) | 36571 |
| [`_mlx_optional_grad`](05_phonon_mesh.py#L225) | 36591 |
| [`_mlx_sum_partials`](05_phonon_mesh.py#L233) | 36599 |
| [`_phonon_primitive_adjoint`](05_phonon_mesh.py#L241) | 36607 |
| [`_phonon_parameters`](05_phonon_mesh.py#L279) | 36645 |
| [`_PhononMatrixAdjoint`](05_phonon_mesh.py#L287) | 36653 |
| [`_PhononMatrixAdjoint.forward`](05_phonon_mesh.py#L290) | 36656 |
| [`_PhononMatrixAdjoint.backward`](05_phonon_mesh.py#L311) | 36677 |
| [`_mlx_phonon_adjoint`](05_phonon_mesh.py#L341) | 36707 |
| [`_mesh_weights`](05_phonon_mesh.py#L366) | 36732 |
| [`_phonon_site_masses`](05_phonon_mesh.py#L375) | 36741 |
| [`_epc_metric_tensor`](05_phonon_mesh.py#L406) | 36772 |
| [`_epc_range_parameters`](05_phonon_mesh.py#L414) | 36780 |
| [`_require_dynamical_range`](05_phonon_mesh.py#L428) | 36794 |
| [`_phonon_cache_limit`](05_phonon_mesh.py#L462) | 36828 |
| [`_clear_phonon_cache`](05_phonon_mesh.py#L470) | 36836 |
| [`_phonon_cache_stats`](05_phonon_mesh.py#L475) | 36841 |
| [`_FrozenDynamicalCache`](05_phonon_mesh.py#L483) | 36849 |
| [`_FrozenDynamicalCache.__init__`](05_phonon_mesh.py#L490) | 36856 |
| [`_FrozenDynamicalCache.gram_for`](05_phonon_mesh.py#L496) | 36862 |
| [`_FrozenDynamicalCache._trim_grams`](05_phonon_mesh.py#L513) | 36879 |
| [`_FrozenDynamicalCache.for_batch`](05_phonon_mesh.py#L518) | 36884 |
| [`_FrozenDynamicalCache.geometry_keys`](05_phonon_mesh.py#L543) | 36909 |
| [`_FrozenDynamicalCache.lookup`](05_phonon_mesh.py#L585) | 36951 |
| [`_FrozenDynamicalCache.insert`](05_phonon_mesh.py#L605) | 36971 |
| [`_short_phonon_engine`](05_phonon_mesh.py#L624) | 36990 |
| [`_disjoint_force_graph`](05_phonon_mesh.py#L637) | 37003 |
| [`_disjoint_frozen_hessians`](05_phonon_mesh.py#L673) | 37039 |
| [`_fill_frozen_meshes`](05_phonon_mesh.py#L710) | 37076 |
| [`_short_dynamical_mesh`](05_phonon_mesh.py#L787) | 37153 |

</details>

## Scattering grids, acoustic sum rules and phonon frequencies

<details>
<summary>Definitions in 06_scattering_plan.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_plan`](06_scattering_plan.py#L3) | 37174 |
| [`_mlx_from_double`](06_scattering_plan.py#L281) | 37452 |
| [`_phonon_project_asr`](06_scattering_plan.py#L286) | 37457 |
| [`_phonon_short_mean`](06_scattering_plan.py#L300) | 37471 |
| [`_phonon_spread_from_scatter`](06_scattering_plan.py#L317) | 37488 |
| [`_phonon_short_moments`](06_scattering_plan.py#L324) | 37495 |
| [`_epc_diagonalize_modes`](06_scattering_plan.py#L347) | 37518 |
| [`_epc_frequency_tiles`](06_scattering_plan.py#L389) | 37560 |
| [`_epc_solve_modes`](06_scattering_plan.py#L430) | 37601 |
| [`_epc_exact_fold`](06_scattering_plan.py#L441) | 37612 |
| [`_epc_shift_indices`](06_scattering_plan.py#L449) | 37620 |
| [`_EPCShiftTape`](06_scattering_plan.py#L468) | 37639 |
| [`_EPCShiftTape.__init__`](06_scattering_plan.py#L470) | 37641 |
| [`_EPCShiftTape.save`](06_scattering_plan.py#L474) | 37645 |
| [`_epc_shifted_states`](06_scattering_plan.py#L481) | 37652 |
| [`_epc_zero_point`](06_scattering_plan.py#L533) | 37704 |
| [`_epc_project_tile`](06_scattering_plan.py#L543) | 37714 |
| [`_epc_fold_tile`](06_scattering_plan.py#L568) | 37739 |
| [`_epc_wide_tile`](06_scattering_plan.py#L607) | 37778 |
| [`_epc_vertex_window`](06_scattering_plan.py#L630) | 37801 |
| [`_epc_observables`](06_scattering_plan.py#L645) | 37816 |

</details>

## Electron–phonon matrix elements, linewidths and spectral weights

<details>
<summary>Definitions in 07_scattering_matrix.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_epc_contract`](07_scattering_matrix.py#L3) | 37836 |

</details>

## Bloch windows, band derivatives and transport factors

<details>
<summary>Definitions in 08_transport.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_window_population`](08_transport.py#L9) | 38105 |
| [`_window_array`](08_transport.py#L38) | 38134 |
| [`_window_metric_ritz`](08_transport.py#L43) | 38139 |
| [`_SparseBlochPencil`](08_transport.py#L52) | 38148 |
| [`_SparseBlochPencil.__init__`](08_transport.py#L59) | 38155 |
| [`_SparseBlochPencil._apply`](08_transport.py#L78) | 38174 |
| [`_SparseBlochPencil.action`](08_transport.py#L88) | 38184 |
| [`_SparseBlochPencil.solve_metric`](08_transport.py#L93) | 38189 |
| [`_SparseBlochPencil.preconditioner`](08_transport.py#L119) | 38215 |
| [`_SparseBlochPencil.local_inverse`](08_transport.py#L142) | 38238 |
| [`_SparseBlochPencil.solve`](08_transport.py#L178) | 38274 |
| [`_transport_mesh`](08_transport.py#L280) | 38376 |
| [`_fermi_pair`](08_transport.py#L310) | 38406 |
| [`_fermi_fixed_count`](08_transport.py#L318) | 38414 |
| [`_transport_statistics`](08_transport.py#L356) | 38452 |
| [`_transport_star_group`](08_transport.py#L387) | 38483 |
| [`_transport_multiplets`](08_transport.py#L412) | 38508 |
| [`_transport_factors`](08_transport.py#L426) | 38522 |
| [`_transport_integrate`](08_transport.py#L447) | 38543 |
| [`_multiplet_pairs`](08_transport.py#L484) | 38580 |
| [`_average_band_groups`](08_transport.py#L496) | 38592 |
| [`_complete_band_interval`](08_transport.py#L504) | 38600 |
| [`_epc_window_fields`](08_transport.py#L513) | 38609 |
| [`_epc_window_frames`](08_transport.py#L587) | 38683 |
| [`_epc_window_output`](08_transport.py#L611) | 38707 |

</details>

## Joint electronic and vibrational calculations

<details>
<summary>Definitions in 09_quantum_window.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`QuantumWindowEngine`](09_quantum_window.py#L3) | 38760 |
| [`QuantumWindowEngine.__init__`](09_quantum_window.py#L14) | 38771 |
| [`QuantumWindowEngine._scope`](09_quantum_window.py#L77) | 38834 |
| [`QuantumWindowEngine._directions`](09_quantum_window.py#L82) | 38839 |
| [`QuantumWindowEngine._dense`](09_quantum_window.py#L88) | 38845 |
| [`QuantumWindowEngine._band_tiles`](09_quantum_window.py#L96) | 38853 |
| [`QuantumWindowEngine.fermi_level`](09_quantum_window.py#L116) | 38873 |
| [`QuantumWindowEngine.bands`](09_quantum_window.py#L160) | 38917 |
| [`QuantumWindowEngine._current_snapshot`](09_quantum_window.py#L192) | 38949 |
| [`QuantumWindowEngine.prepare_force_constants`](09_quantum_window.py#L197) | 38954 |
| [`QuantumWindowEngine._ad`](09_quantum_window.py#L209) | 38966 |
| [`QuantumWindowEngine._fields`](09_quantum_window.py#L218) | 38975 |
| [`QuantumWindowEngine.harmonic_response`](09_quantum_window.py#L228) | 38985 |
| [`QuantumWindowEngine._displacement_action`](09_quantum_window.py#L273) | 39030 |
| [`QuantumWindowEngine.phonons`](09_quantum_window.py#L284) | 39041 |
| [`QuantumWindowEngine._modes`](09_quantum_window.py#L298) | 39055 |
| [`QuantumWindowEngine._select`](09_quantum_window.py#L320) | 39077 |
| [`QuantumWindowEngine._projected_vertex`](09_quantum_window.py#L331) | 39088 |
| [`QuantumWindowEngine._coupling_tile`](09_quantum_window.py#L419) | 39176 |
| [`QuantumWindowEngine.couplings`](09_quantum_window.py#L448) | 39205 |
| [`QuantumWindowEngine._velocity_tile`](09_quantum_window.py#L591) | 39348 |
| [`QuantumWindowEngine._velocity_block`](09_quantum_window.py#L638) | 39395 |
| [`QuantumWindowEngine.velocities`](09_quantum_window.py#L693) | 39450 |
| [`QuantumWindowEngine.linewidths`](09_quantum_window.py#L716) | 39473 |
| [`QuantumWindowEngine.transport`](09_quantum_window.py#L750) | 39507 |

</details>
