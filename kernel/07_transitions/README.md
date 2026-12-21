# Electronic transitions and optical matrix elements

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_edges.py`](01_band_edges.py) | 19860–20590 | Band edges, transition amplitudes and optical derivatives |
| [`02_transition_sums.py`](02_transition_sums.py) | 20591–21769 | Transition sums and spectral integration grids |
| [`03_collective_residues.py`](03_collective_residues.py) | 21770–22338 | Collective transition modes and oscillator strengths |
| [`04_quadrature.py`](04_quadrature.py) | 22339–23146 | Mesh symmetry, interpolation and local band expansions |
| [`05_thermal_response.py`](05_thermal_response.py) | 23147–23580 | Fermi occupations and temperature-dependent nonlinear response |
| [`06_frozen_transitions.py`](06_frozen_transitions.py) | 23581–24544 | Transition archives, interpolation and orbital frames |
| [`07_pair_frames.py`](07_pair_frames.py) | 24545–25107 | Pair frames and indexed transition matrices |

## Band edges, transition amplitudes and optical derivatives

<details>
<summary>Definitions in 01_band_edges.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandInlineContext`](01_band_edges.py#L9) | 19868 |
| [`BandInlineContext.map`](01_band_edges.py#L24) | 19883 |
| [`BandInlineContext.detach`](01_band_edges.py#L27) | 19886 |
| [`_inline_root`](01_band_edges.py#L31) | 19890 |
| [`_inline_chart`](01_band_edges.py#L48) | 19907 |
| [`_inline_velocity`](01_band_edges.py#L96) | 19955 |
| [`_inline_distributions`](01_band_edges.py#L117) | 19976 |
| [`_inline_populations`](01_band_edges.py#L144) | 20003 |
| [`_inline_absorption`](01_band_edges.py#L160) | 20019 |
| [`_inline_edge_extrema`](01_band_edges.py#L227) | 20086 |
| [`_inline_mulliken`](01_band_edges.py#L258) | 20117 |
| [`_inline_population_tangent`](01_band_edges.py#L285) | 20144 |
| [`_inline_features`](01_band_edges.py#L291) | 20150 |
| [`_ipa_permute`](01_band_edges.py#L308) | 20167 |
| [`_ipa_conj`](01_band_edges.py#L312) | 20171 |
| [`_ipa_i`](01_band_edges.py#L316) | 20175 |
| [`_ipa_mm`](01_band_edges.py#L320) | 20179 |
| [`_ipa_sum_pairs`](01_band_edges.py#L327) | 20186 |
| [`_ipa_green`](01_band_edges.py#L332) | 20191 |
| [`_ipa_jet`](01_band_edges.py#L339) | 20198 |
| [`_ipa_radial_pairs`](01_band_edges.py#L366) | 20225 |
| [`_ipa_site_basis`](01_band_edges.py#L384) | 20243 |
| [`_ipa_site_matrix`](01_band_edges.py#L409) | 20268 |
| [`_ipa_position_jet`](01_band_edges.py#L419) | 20278 |
| [`_ipa_connect`](01_band_edges.py#L439) | 20298 |
| [`_ipa_connection_bracket`](01_band_edges.py#L474) | 20333 |
| [`_ipa_metric_curvature`](01_band_edges.py#L480) | 20339 |
| [`_ipa_feedback_active`](01_band_edges.py#L486) | 20345 |
| [`_ipa_orthogonal_matchings`](01_band_edges.py#L495) | 20354 |
| [`_ipa_spectral_planes`](01_band_edges.py#L507) | 20366 |
| [`_ipa_pencil_frames`](01_band_edges.py#L524) | 20383 |
| [`_ipa_jet_frames`](01_band_edges.py#L568) | 20427 |
| [`_ipa_rotate_jet`](01_band_edges.py#L586) | 20445 |
| [`_ipa_in_frame`](01_band_edges.py#L598) | 20457 |
| [`_ipa_liouville`](01_band_edges.py#L628) | 20487 |
| [`_ipa_transitions`](01_band_edges.py#L636) | 20495 |
| [`_ipa_as_mixed`](01_band_edges.py#L655) | 20514 |
| [`_ipa_as_contract`](01_band_edges.py#L662) | 20521 |
| [`_ipa_as_direct`](01_band_edges.py#L671) | 20530 |
| [`_ipa_resolvent_weights`](01_band_edges.py#L714) | 20573 |

</details>

## Transition sums and spectral integration grids

<details>
<summary>Definitions in 02_transition_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_as_residues`](02_transition_sums.py#L3) | 20593 |
| [`_ipa_ward_defect`](02_transition_sums.py#L132) | 20722 |
| [`_ipa_ward_pair`](02_transition_sums.py#L151) | 20741 |
| [`_ipa_ward_normalize`](02_transition_sums.py#L164) | 20754 |
| [`_ipa_ward_archive`](02_transition_sums.py#L168) | 20758 |
| [`_ipa_ward_tile`](02_transition_sums.py#L183) | 20773 |
| [`_ipa_ward_sum`](02_transition_sums.py#L205) | 20795 |
| [`_ipa_shg_rule`](02_transition_sums.py#L210) | 20800 |
| [`_ipa_cauchy_tile`](02_transition_sums.py#L217) | 20807 |
| [`_ipa_cauchy`](02_transition_sums.py#L300) | 20890 |
| [`_IPACauchy`](02_transition_sums.py#L322) | 20912 |
| [`_IPACauchy.forward`](02_transition_sums.py#L324) | 20914 |
| [`_IPACauchy.backward`](02_transition_sums.py#L329) | 20919 |
| [`_ipa_poles`](02_transition_sums.py#L333) | 20923 |
| [`_ipa_mask_ids`](02_transition_sums.py#L350) | 20940 |
| [`_ipa_far_grid`](02_transition_sums.py#L359) | 20949 |
| [`_ipa_quadrature_split`](02_transition_sums.py#L377) | 20967 |
| [`_ipa_integral`](02_transition_sums.py#L404) | 20994 |
| [`_ipa_projected_as`](02_transition_sums.py#L416) | 21006 |
| [`_ipa_quadrature`](02_transition_sums.py#L432) | 21022 |
| [`_ipa_mesh`](02_transition_sums.py#L439) | 21029 |
| [`_ipa_edge_probes`](02_transition_sums.py#L451) | 21041 |
| [`_mlx_ipa_adjoint_buffers`](02_transition_sums.py#L468) | 21058 |
| [`_mlx_ipa_tile_sum`](02_transition_sums.py#L481) | 21071 |
| [`_ipa_stream_pullback`](02_transition_sums.py#L538) | 21128 |
| [`_OpticalScanLevels`](02_transition_sums.py#L579) | 21169 |
| [`_OpticalScanLevels.forward`](02_transition_sums.py#L581) | 21171 |
| [`_OpticalScanLevels.backward`](02_transition_sums.py#L587) | 21177 |
| [`_ipa_stream_levels`](02_transition_sums.py#L591) | 21181 |
| [`_ipa_extrema`](02_transition_sums.py#L618) | 21208 |
| [`_ipa_union`](02_transition_sums.py#L623) | 21213 |
| [`_ipa_edge_witness`](02_transition_sums.py#L637) | 21227 |
| [`_ipa_edge_guard`](02_transition_sums.py#L660) | 21250 |
| [`_ipa_hopping_guard`](02_transition_sums.py#L723) | 21313 |
| [`_ipa_chemical_potential`](02_transition_sums.py#L739) | 21329 |
| [`_ipa_metal`](02_transition_sums.py#L809) | 21399 |
| [`_ipa_dipole_jet`](02_transition_sums.py#L835) | 21425 |
| [`_ipa_position_frame`](02_transition_sums.py#L851) | 21441 |
| [`_ipa_kg_stream`](02_transition_sums.py#L859) | 21449 |
| [`_ipa_as_stream`](02_transition_sums.py#L875) | 21465 |
| [`_ipa_fixed_tile`](02_transition_sums.py#L885) | 21475 |
| [`_ipa_fixed_grid`](02_transition_sums.py#L931) | 21521 |
| [`_ipa_fixed_integral`](02_transition_sums.py#L950) | 21540 |
| [`_field_subspace`](02_transition_sums.py#L1002) | 21592 |
| [`_field_project`](02_transition_sums.py#L1042) | 21632 |
| [`_field_residues`](02_transition_sums.py#L1069) | 21659 |
| [`_passive_residues`](02_transition_sums.py#L1152) | 21742 |
| [`_hash_optical_arrays`](02_transition_sums.py#L1163) | 21753 |
| [`_optical_offset`](02_transition_sums.py#L1171) | 21761 |

</details>

## Collective transition modes and oscillator strengths

<details>
<summary>Definitions in 03_collective_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CollectiveOpticalResidues`](03_collective_residues.py#L4) | 21773 |
| [`CollectiveOpticalResidues.required_edge`](03_collective_residues.py#L24) | 21793 |
| [`CollectiveOpticalResidues.check_window`](03_collective_residues.py#L37) | 21806 |
| [`CollectiveOpticalResidues._hash_window`](03_collective_residues.py#L47) | 21816 |
| [`CollectiveOpticalResidues.from_modes`](03_collective_residues.py#L52) | 21821 |
| [`CollectiveOpticalResidues.from_orbitals`](03_collective_residues.py#L110) | 21879 |
| [`CollectiveOpticalResidues._localized_frame`](03_collective_residues.py#L182) | 21951 |
| [`CollectiveOpticalResidues.from_hessians`](03_collective_residues.py#L199) | 21968 |
| [`CollectiveOpticalResidues._localized_response`](03_collective_residues.py#L247) | 22016 |
| [`CollectiveOpticalResidues.verify`](03_collective_residues.py#L285) | 22054 |
| [`CollectiveOpticalResidues._digest`](03_collective_residues.py#L313) | 22082 |
| [`CollectiveOpticalResidues._write`](03_collective_residues.py#L320) | 22089 |
| [`CollectiveOpticalResidues._read`](03_collective_residues.py#L329) | 22098 |
| [`CollectiveOpticalResidues.write_velocity`](03_collective_residues.py#L341) | 22110 |
| [`CollectiveOpticalResidues._from_velocity`](03_collective_residues.py#L357) | 22126 |
| [`CollectiveOpticalResidues.from_bloch`](03_collective_residues.py#L368) | 22137 |

</details>

## Mesh symmetry, interpolation and local band expansions

<details>
<summary>Definitions in 04_quadrature.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_mesh_key`](04_quadrature.py#L3) | 22341 |
| [`_ipa_mesh_shape`](04_quadrature.py#L11) | 22349 |
| [`_ipa_velocity_stars`](04_quadrature.py#L21) | 22359 |
| [`_electric_dipole_space`](04_quadrature.py#L119) | 22457 |
| [`_EquilibriumSHG`](04_quadrature.py#L134) | 22472 |
| [`_EquilibriumSHG.digest`](04_quadrature.py#L144) | 22482 |
| [`_EquilibriumSHG.verify`](04_quadrature.py#L149) | 22487 |
| [`_EquilibriumSHG.write`](04_quadrature.py#L158) | 22496 |
| [`_EquilibriumSHG.read`](04_quadrature.py#L166) | 22504 |
| [`_fixed_optical_records`](04_quadrature.py#L181) | 22519 |
| [`_equilibrium_shg_space`](04_quadrature.py#L212) | 22550 |
| [`_equilibrium_shg`](04_quadrature.py#L221) | 22559 |
| [`_OpticalJetPlan`](04_quadrature.py#L234) | 22572 |
| [`_OpticalJetPlan.build`](04_quadrature.py#L254) | 22592 |
| [`_kp_displace`](04_quadrature.py#L352) | 22690 |
| [`_ipa_order_bound`](04_quadrature.py#L404) | 22742 |
| [`_ipa_projector_ratio`](04_quadrature.py#L444) | 22782 |
| [`_ipa_patch_edges`](04_quadrature.py#L485) | 22823 |
| [`_ipa_jet_cells`](04_quadrature.py#L582) | 22920 |
| [`_kp_compile`](04_quadrature.py#L646) | 22984 |
| [`_kp_path`](04_quadrature.py#L734) | 23072 |
| [`_optical_fermi_level`](04_quadrature.py#L767) | 23105 |
| [`_fermi_vertices`](04_quadrature.py#L782) | 23120 |
| [`_verify_optical_curvature`](04_quadrature.py#L793) | 23131 |

</details>

## Fermi occupations and temperature-dependent nonlinear response

<details>
<summary>Definitions in 05_thermal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_FermiMoments`](05_thermal_response.py#L3) | 23149 |
| [`_FermiMoments.__init__`](05_thermal_response.py#L20) | 23166 |
| [`_FermiMoments.symm`](05_thermal_response.py#L29) | 23175 |
| [`_FermiMoments.fold`](05_thermal_response.py#L32) | 23178 |
| [`_FermiMoments.put`](05_thermal_response.py#L36) | 23182 |
| [`_FermiMoments.add`](05_thermal_response.py#L50) | 23196 |
| [`_FermiMoments.deriv`](05_thermal_response.py#L62) | 23208 |
| [`_FermiMoments.near`](05_thermal_response.py#L73) | 23219 |
| [`_FermiMoments.collect`](05_thermal_response.py#L106) | 23252 |
| [`_FermiMoments._pivot`](05_thermal_response.py#L116) | 23262 |
| [`_FermiMoments.export`](05_thermal_response.py#L201) | 23347 |
| [`_ThermalSHG`](05_thermal_response.py#L213) | 23359 |
| [`_ThermalSHG.verify`](05_thermal_response.py#L221) | 23367 |
| [`_ThermalSHG.digest`](05_thermal_response.py#L230) | 23376 |
| [`_ThermalSHG.write`](05_thermal_response.py#L236) | 23382 |
| [`_ThermalSHG.read`](05_thermal_response.py#L244) | 23390 |
| [`_ThermalSHG.response`](05_thermal_response.py#L252) | 23398 |
| [`_thermal_exterior`](05_thermal_response.py#L305) | 23451 |
| [`_thermal_m2l`](05_thermal_response.py#L343) | 23489 |

</details>

## Transition archives, interpolation and orbital frames

<details>
<summary>Definitions in 06_frozen_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FrozenOpticalTransitions`](06_frozen_transitions.py#L4) | 23584 |
| [`FrozenOpticalTransitions.geometry`](06_frozen_transitions.py#L32) | 23612 |
| [`FrozenOpticalTransitions.verify`](06_frozen_transitions.py#L40) | 23620 |
| [`FrozenOpticalTransitions.digest`](06_frozen_transitions.py#L77) | 23657 |
| [`FrozenOpticalTransitions.lossless_static`](06_frozen_transitions.py#L94) | 23674 |
| [`FrozenOpticalTransitions.write`](06_frozen_transitions.py#L125) | 23705 |
| [`FrozenOpticalTransitions.read`](06_frozen_transitions.py#L149) | 23729 |
| [`FrozenOpticalTransitions.from_velocity_grid`](06_frozen_transitions.py#L167) | 23747 |
| [`FrozenOpticalTransitions.compile`](06_frozen_transitions.py#L267) | 23847 |
| [`FrozenOpticalTransitions.response`](06_frozen_transitions.py#L432) | 24012 |
| [`_ipa_pole_jets`](06_frozen_transitions.py#L530) | 24110 |
| [`_ipa_index_signature`](06_frozen_transitions.py#L630) | 24210 |
| [`_ipa_archive_signature`](06_frozen_transitions.py#L643) | 24223 |
| [`_ipa_write_index`](06_frozen_transitions.py#L678) | 24258 |
| [`_ipa_mapped_bytes`](06_frozen_transitions.py#L717) | 24297 |
| [`_ipa_mapped_block`](06_frozen_transitions.py#L730) | 24310 |
| [`_ipa_line_bounds`](06_frozen_transitions.py#L735) | 24315 |
| [`_eh_batch_bounds`](06_frozen_transitions.py#L763) | 24343 |
| [`_ipa_ordinate`](06_frozen_transitions.py#L786) | 24366 |
| [`_ipa_strip_basis`](06_frozen_transitions.py#L793) | 24373 |
| [`_ipa_strip_contract`](06_frozen_transitions.py#L812) | 24392 |
| [`_IPAIndexed`](06_frozen_transitions.py#L876) | 24456 |
| [`_IPAIndexed.forward`](06_frozen_transitions.py#L878) | 24458 |
| [`_IPAIndexed.backward`](06_frozen_transitions.py#L885) | 24465 |
| [`_ipa_strip_state`](06_frozen_transitions.py#L896) | 24476 |
| [`_ipa_lookup_jets`](06_frozen_transitions.py#L907) | 24487 |
| [`_ipa_jet_pullback`](06_frozen_transitions.py#L935) | 24515 |
| [`_ipa_dense_strip`](06_frozen_transitions.py#L941) | 24521 |
| [`_pair_source_bytes`](06_frozen_transitions.py#L960) | 24540 |

</details>

## Pair frames and indexed transition matrices

<details>
<summary>Definitions in 07_pair_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairFrameMap`](07_pair_frames.py#L4) | 24548 |
| [`_PairFrameMap.pack`](07_pair_frames.py#L19) | 24563 |
| [`_PairFrameMap.resolve`](07_pair_frames.py#L39) | 24583 |
| [`_ipa_archive_frame`](07_pair_frames.py#L68) | 24612 |
| [`_ipa_process_frames`](07_pair_frames.py#L127) | 24671 |
| [`_thermal_replay`](07_pair_frames.py#L133) | 24677 |
| [`_ipa_table_key`](07_pair_frames.py#L191) | 24735 |
| [`_IndexedOpticalFrame`](07_pair_frames.py#L205) | 24749 |
| [`_IndexedOpticalFrame.open`](07_pair_frames.py#L231) | 24775 |
| [`_IndexedOpticalFrame._checked`](07_pair_frames.py#L241) | 24785 |
| [`_IndexedOpticalFrame.lossless_static`](07_pair_frames.py#L282) | 24826 |
| [`_IndexedOpticalFrame.response`](07_pair_frames.py#L289) | 24833 |
| [`_eh_coefficients`](07_pair_frames.py#L389) | 24933 |
| [`_eh_seal`](07_pair_frames.py#L394) | 24938 |
| [`_eh_write_jets`](07_pair_frames.py#L401) | 24945 |
| [`_screened_write_jets`](07_pair_frames.py#L423) | 24967 |
| [`_PairCauchyIndex`](07_pair_frames.py#L438) | 24982 |
| [`_PairCauchyIndex.open`](07_pair_frames.py#L446) | 24990 |
| [`_PairCauchyIndex.evaluate`](07_pair_frames.py#L471) | 25015 |
| [`_orbital_rows`](07_pair_frames.py#L513) | 25057 |
| [`_orbital_site_response`](07_pair_frames.py#L529) | 25073 |

</details>
