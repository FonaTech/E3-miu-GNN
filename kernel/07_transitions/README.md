# Electronic transitions and optical matrix elements

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_edges.py`](01_band_edges.py) | 19771–20501 | Band edges, transition amplitudes and optical derivatives |
| [`02_transition_sums.py`](02_transition_sums.py) | 20502–21680 | Transition sums and spectral integration grids |
| [`03_collective_residues.py`](03_collective_residues.py) | 21681–22249 | Collective transition modes and oscillator strengths |
| [`04_quadrature.py`](04_quadrature.py) | 22250–23057 | Mesh symmetry, interpolation and local band expansions |
| [`05_thermal_response.py`](05_thermal_response.py) | 23058–23491 | Fermi occupations and temperature-dependent nonlinear response |
| [`06_frozen_transitions.py`](06_frozen_transitions.py) | 23492–24455 | Transition archives, interpolation and orbital frames |
| [`07_pair_frames.py`](07_pair_frames.py) | 24456–25018 | Pair frames and indexed transition matrices |

## Band edges, transition amplitudes and optical derivatives

<details>
<summary>Definitions in 01_band_edges.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandInlineContext`](01_band_edges.py#L9) | 19779 |
| [`BandInlineContext.map`](01_band_edges.py#L24) | 19794 |
| [`BandInlineContext.detach`](01_band_edges.py#L27) | 19797 |
| [`_inline_root`](01_band_edges.py#L31) | 19801 |
| [`_inline_chart`](01_band_edges.py#L48) | 19818 |
| [`_inline_velocity`](01_band_edges.py#L96) | 19866 |
| [`_inline_distributions`](01_band_edges.py#L117) | 19887 |
| [`_inline_populations`](01_band_edges.py#L144) | 19914 |
| [`_inline_absorption`](01_band_edges.py#L160) | 19930 |
| [`_inline_edge_extrema`](01_band_edges.py#L227) | 19997 |
| [`_inline_mulliken`](01_band_edges.py#L258) | 20028 |
| [`_inline_population_tangent`](01_band_edges.py#L285) | 20055 |
| [`_inline_features`](01_band_edges.py#L291) | 20061 |
| [`_ipa_permute`](01_band_edges.py#L308) | 20078 |
| [`_ipa_conj`](01_band_edges.py#L312) | 20082 |
| [`_ipa_i`](01_band_edges.py#L316) | 20086 |
| [`_ipa_mm`](01_band_edges.py#L320) | 20090 |
| [`_ipa_sum_pairs`](01_band_edges.py#L327) | 20097 |
| [`_ipa_green`](01_band_edges.py#L332) | 20102 |
| [`_ipa_jet`](01_band_edges.py#L339) | 20109 |
| [`_ipa_radial_pairs`](01_band_edges.py#L366) | 20136 |
| [`_ipa_site_basis`](01_band_edges.py#L384) | 20154 |
| [`_ipa_site_matrix`](01_band_edges.py#L409) | 20179 |
| [`_ipa_position_jet`](01_band_edges.py#L419) | 20189 |
| [`_ipa_connect`](01_band_edges.py#L439) | 20209 |
| [`_ipa_connection_bracket`](01_band_edges.py#L474) | 20244 |
| [`_ipa_metric_curvature`](01_band_edges.py#L480) | 20250 |
| [`_ipa_feedback_active`](01_band_edges.py#L486) | 20256 |
| [`_ipa_orthogonal_matchings`](01_band_edges.py#L495) | 20265 |
| [`_ipa_spectral_planes`](01_band_edges.py#L507) | 20277 |
| [`_ipa_pencil_frames`](01_band_edges.py#L524) | 20294 |
| [`_ipa_jet_frames`](01_band_edges.py#L568) | 20338 |
| [`_ipa_rotate_jet`](01_band_edges.py#L586) | 20356 |
| [`_ipa_in_frame`](01_band_edges.py#L598) | 20368 |
| [`_ipa_liouville`](01_band_edges.py#L628) | 20398 |
| [`_ipa_transitions`](01_band_edges.py#L636) | 20406 |
| [`_ipa_as_mixed`](01_band_edges.py#L655) | 20425 |
| [`_ipa_as_contract`](01_band_edges.py#L662) | 20432 |
| [`_ipa_as_direct`](01_band_edges.py#L671) | 20441 |
| [`_ipa_resolvent_weights`](01_band_edges.py#L714) | 20484 |

</details>

## Transition sums and spectral integration grids

<details>
<summary>Definitions in 02_transition_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_as_residues`](02_transition_sums.py#L3) | 20504 |
| [`_ipa_ward_defect`](02_transition_sums.py#L132) | 20633 |
| [`_ipa_ward_pair`](02_transition_sums.py#L151) | 20652 |
| [`_ipa_ward_normalize`](02_transition_sums.py#L164) | 20665 |
| [`_ipa_ward_archive`](02_transition_sums.py#L168) | 20669 |
| [`_ipa_ward_tile`](02_transition_sums.py#L183) | 20684 |
| [`_ipa_ward_sum`](02_transition_sums.py#L205) | 20706 |
| [`_ipa_shg_rule`](02_transition_sums.py#L210) | 20711 |
| [`_ipa_cauchy_tile`](02_transition_sums.py#L217) | 20718 |
| [`_ipa_cauchy`](02_transition_sums.py#L300) | 20801 |
| [`_IPACauchy`](02_transition_sums.py#L322) | 20823 |
| [`_IPACauchy.forward`](02_transition_sums.py#L324) | 20825 |
| [`_IPACauchy.backward`](02_transition_sums.py#L329) | 20830 |
| [`_ipa_poles`](02_transition_sums.py#L333) | 20834 |
| [`_ipa_mask_ids`](02_transition_sums.py#L350) | 20851 |
| [`_ipa_far_grid`](02_transition_sums.py#L359) | 20860 |
| [`_ipa_quadrature_split`](02_transition_sums.py#L377) | 20878 |
| [`_ipa_integral`](02_transition_sums.py#L404) | 20905 |
| [`_ipa_projected_as`](02_transition_sums.py#L416) | 20917 |
| [`_ipa_quadrature`](02_transition_sums.py#L432) | 20933 |
| [`_ipa_mesh`](02_transition_sums.py#L439) | 20940 |
| [`_ipa_edge_probes`](02_transition_sums.py#L451) | 20952 |
| [`_mlx_ipa_adjoint_buffers`](02_transition_sums.py#L468) | 20969 |
| [`_mlx_ipa_tile_sum`](02_transition_sums.py#L481) | 20982 |
| [`_ipa_stream_pullback`](02_transition_sums.py#L538) | 21039 |
| [`_OpticalScanLevels`](02_transition_sums.py#L579) | 21080 |
| [`_OpticalScanLevels.forward`](02_transition_sums.py#L581) | 21082 |
| [`_OpticalScanLevels.backward`](02_transition_sums.py#L587) | 21088 |
| [`_ipa_stream_levels`](02_transition_sums.py#L591) | 21092 |
| [`_ipa_extrema`](02_transition_sums.py#L618) | 21119 |
| [`_ipa_union`](02_transition_sums.py#L623) | 21124 |
| [`_ipa_edge_witness`](02_transition_sums.py#L637) | 21138 |
| [`_ipa_edge_guard`](02_transition_sums.py#L660) | 21161 |
| [`_ipa_hopping_guard`](02_transition_sums.py#L723) | 21224 |
| [`_ipa_chemical_potential`](02_transition_sums.py#L739) | 21240 |
| [`_ipa_metal`](02_transition_sums.py#L809) | 21310 |
| [`_ipa_dipole_jet`](02_transition_sums.py#L835) | 21336 |
| [`_ipa_position_frame`](02_transition_sums.py#L851) | 21352 |
| [`_ipa_kg_stream`](02_transition_sums.py#L859) | 21360 |
| [`_ipa_as_stream`](02_transition_sums.py#L875) | 21376 |
| [`_ipa_fixed_tile`](02_transition_sums.py#L885) | 21386 |
| [`_ipa_fixed_grid`](02_transition_sums.py#L931) | 21432 |
| [`_ipa_fixed_integral`](02_transition_sums.py#L950) | 21451 |
| [`_field_subspace`](02_transition_sums.py#L1002) | 21503 |
| [`_field_project`](02_transition_sums.py#L1042) | 21543 |
| [`_field_residues`](02_transition_sums.py#L1069) | 21570 |
| [`_passive_residues`](02_transition_sums.py#L1152) | 21653 |
| [`_hash_optical_arrays`](02_transition_sums.py#L1163) | 21664 |
| [`_optical_offset`](02_transition_sums.py#L1171) | 21672 |

</details>

## Collective transition modes and oscillator strengths

<details>
<summary>Definitions in 03_collective_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CollectiveOpticalResidues`](03_collective_residues.py#L4) | 21684 |
| [`CollectiveOpticalResidues.required_edge`](03_collective_residues.py#L24) | 21704 |
| [`CollectiveOpticalResidues.check_window`](03_collective_residues.py#L37) | 21717 |
| [`CollectiveOpticalResidues._hash_window`](03_collective_residues.py#L47) | 21727 |
| [`CollectiveOpticalResidues.from_modes`](03_collective_residues.py#L52) | 21732 |
| [`CollectiveOpticalResidues.from_orbitals`](03_collective_residues.py#L110) | 21790 |
| [`CollectiveOpticalResidues._localized_frame`](03_collective_residues.py#L182) | 21862 |
| [`CollectiveOpticalResidues.from_hessians`](03_collective_residues.py#L199) | 21879 |
| [`CollectiveOpticalResidues._localized_response`](03_collective_residues.py#L247) | 21927 |
| [`CollectiveOpticalResidues.verify`](03_collective_residues.py#L285) | 21965 |
| [`CollectiveOpticalResidues._digest`](03_collective_residues.py#L313) | 21993 |
| [`CollectiveOpticalResidues._write`](03_collective_residues.py#L320) | 22000 |
| [`CollectiveOpticalResidues._read`](03_collective_residues.py#L329) | 22009 |
| [`CollectiveOpticalResidues.write_velocity`](03_collective_residues.py#L341) | 22021 |
| [`CollectiveOpticalResidues._from_velocity`](03_collective_residues.py#L357) | 22037 |
| [`CollectiveOpticalResidues.from_bloch`](03_collective_residues.py#L368) | 22048 |

</details>

## Mesh symmetry, interpolation and local band expansions

<details>
<summary>Definitions in 04_quadrature.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_mesh_key`](04_quadrature.py#L3) | 22252 |
| [`_ipa_mesh_shape`](04_quadrature.py#L11) | 22260 |
| [`_ipa_velocity_stars`](04_quadrature.py#L21) | 22270 |
| [`_electric_dipole_space`](04_quadrature.py#L119) | 22368 |
| [`_EquilibriumSHG`](04_quadrature.py#L134) | 22383 |
| [`_EquilibriumSHG.digest`](04_quadrature.py#L144) | 22393 |
| [`_EquilibriumSHG.verify`](04_quadrature.py#L149) | 22398 |
| [`_EquilibriumSHG.write`](04_quadrature.py#L158) | 22407 |
| [`_EquilibriumSHG.read`](04_quadrature.py#L166) | 22415 |
| [`_fixed_optical_records`](04_quadrature.py#L181) | 22430 |
| [`_equilibrium_shg_space`](04_quadrature.py#L212) | 22461 |
| [`_equilibrium_shg`](04_quadrature.py#L221) | 22470 |
| [`_OpticalJetPlan`](04_quadrature.py#L234) | 22483 |
| [`_OpticalJetPlan.build`](04_quadrature.py#L254) | 22503 |
| [`_kp_displace`](04_quadrature.py#L352) | 22601 |
| [`_ipa_order_bound`](04_quadrature.py#L404) | 22653 |
| [`_ipa_projector_ratio`](04_quadrature.py#L444) | 22693 |
| [`_ipa_patch_edges`](04_quadrature.py#L485) | 22734 |
| [`_ipa_jet_cells`](04_quadrature.py#L582) | 22831 |
| [`_kp_compile`](04_quadrature.py#L646) | 22895 |
| [`_kp_path`](04_quadrature.py#L734) | 22983 |
| [`_optical_fermi_level`](04_quadrature.py#L767) | 23016 |
| [`_fermi_vertices`](04_quadrature.py#L782) | 23031 |
| [`_verify_optical_curvature`](04_quadrature.py#L793) | 23042 |

</details>

## Fermi occupations and temperature-dependent nonlinear response

<details>
<summary>Definitions in 05_thermal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_FermiMoments`](05_thermal_response.py#L3) | 23060 |
| [`_FermiMoments.__init__`](05_thermal_response.py#L20) | 23077 |
| [`_FermiMoments.symm`](05_thermal_response.py#L29) | 23086 |
| [`_FermiMoments.fold`](05_thermal_response.py#L32) | 23089 |
| [`_FermiMoments.put`](05_thermal_response.py#L36) | 23093 |
| [`_FermiMoments.add`](05_thermal_response.py#L50) | 23107 |
| [`_FermiMoments.deriv`](05_thermal_response.py#L62) | 23119 |
| [`_FermiMoments.near`](05_thermal_response.py#L73) | 23130 |
| [`_FermiMoments.collect`](05_thermal_response.py#L106) | 23163 |
| [`_FermiMoments._pivot`](05_thermal_response.py#L116) | 23173 |
| [`_FermiMoments.export`](05_thermal_response.py#L201) | 23258 |
| [`_ThermalSHG`](05_thermal_response.py#L213) | 23270 |
| [`_ThermalSHG.verify`](05_thermal_response.py#L221) | 23278 |
| [`_ThermalSHG.digest`](05_thermal_response.py#L230) | 23287 |
| [`_ThermalSHG.write`](05_thermal_response.py#L236) | 23293 |
| [`_ThermalSHG.read`](05_thermal_response.py#L244) | 23301 |
| [`_ThermalSHG.response`](05_thermal_response.py#L252) | 23309 |
| [`_thermal_exterior`](05_thermal_response.py#L305) | 23362 |
| [`_thermal_m2l`](05_thermal_response.py#L343) | 23400 |

</details>

## Transition archives, interpolation and orbital frames

<details>
<summary>Definitions in 06_frozen_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FrozenOpticalTransitions`](06_frozen_transitions.py#L4) | 23495 |
| [`FrozenOpticalTransitions.geometry`](06_frozen_transitions.py#L32) | 23523 |
| [`FrozenOpticalTransitions.verify`](06_frozen_transitions.py#L40) | 23531 |
| [`FrozenOpticalTransitions.digest`](06_frozen_transitions.py#L77) | 23568 |
| [`FrozenOpticalTransitions.lossless_static`](06_frozen_transitions.py#L94) | 23585 |
| [`FrozenOpticalTransitions.write`](06_frozen_transitions.py#L125) | 23616 |
| [`FrozenOpticalTransitions.read`](06_frozen_transitions.py#L149) | 23640 |
| [`FrozenOpticalTransitions.from_velocity_grid`](06_frozen_transitions.py#L167) | 23658 |
| [`FrozenOpticalTransitions.compile`](06_frozen_transitions.py#L267) | 23758 |
| [`FrozenOpticalTransitions.response`](06_frozen_transitions.py#L432) | 23923 |
| [`_ipa_pole_jets`](06_frozen_transitions.py#L530) | 24021 |
| [`_ipa_index_signature`](06_frozen_transitions.py#L630) | 24121 |
| [`_ipa_archive_signature`](06_frozen_transitions.py#L643) | 24134 |
| [`_ipa_write_index`](06_frozen_transitions.py#L678) | 24169 |
| [`_ipa_mapped_bytes`](06_frozen_transitions.py#L717) | 24208 |
| [`_ipa_mapped_block`](06_frozen_transitions.py#L730) | 24221 |
| [`_ipa_line_bounds`](06_frozen_transitions.py#L735) | 24226 |
| [`_eh_batch_bounds`](06_frozen_transitions.py#L763) | 24254 |
| [`_ipa_ordinate`](06_frozen_transitions.py#L786) | 24277 |
| [`_ipa_strip_basis`](06_frozen_transitions.py#L793) | 24284 |
| [`_ipa_strip_contract`](06_frozen_transitions.py#L812) | 24303 |
| [`_IPAIndexed`](06_frozen_transitions.py#L876) | 24367 |
| [`_IPAIndexed.forward`](06_frozen_transitions.py#L878) | 24369 |
| [`_IPAIndexed.backward`](06_frozen_transitions.py#L885) | 24376 |
| [`_ipa_strip_state`](06_frozen_transitions.py#L896) | 24387 |
| [`_ipa_lookup_jets`](06_frozen_transitions.py#L907) | 24398 |
| [`_ipa_jet_pullback`](06_frozen_transitions.py#L935) | 24426 |
| [`_ipa_dense_strip`](06_frozen_transitions.py#L941) | 24432 |
| [`_pair_source_bytes`](06_frozen_transitions.py#L960) | 24451 |

</details>

## Pair frames and indexed transition matrices

<details>
<summary>Definitions in 07_pair_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairFrameMap`](07_pair_frames.py#L4) | 24459 |
| [`_PairFrameMap.pack`](07_pair_frames.py#L19) | 24474 |
| [`_PairFrameMap.resolve`](07_pair_frames.py#L39) | 24494 |
| [`_ipa_archive_frame`](07_pair_frames.py#L68) | 24523 |
| [`_ipa_process_frames`](07_pair_frames.py#L127) | 24582 |
| [`_thermal_replay`](07_pair_frames.py#L133) | 24588 |
| [`_ipa_table_key`](07_pair_frames.py#L191) | 24646 |
| [`_IndexedOpticalFrame`](07_pair_frames.py#L205) | 24660 |
| [`_IndexedOpticalFrame.open`](07_pair_frames.py#L231) | 24686 |
| [`_IndexedOpticalFrame._checked`](07_pair_frames.py#L241) | 24696 |
| [`_IndexedOpticalFrame.lossless_static`](07_pair_frames.py#L282) | 24737 |
| [`_IndexedOpticalFrame.response`](07_pair_frames.py#L289) | 24744 |
| [`_eh_coefficients`](07_pair_frames.py#L389) | 24844 |
| [`_eh_seal`](07_pair_frames.py#L394) | 24849 |
| [`_eh_write_jets`](07_pair_frames.py#L401) | 24856 |
| [`_screened_write_jets`](07_pair_frames.py#L423) | 24878 |
| [`_PairCauchyIndex`](07_pair_frames.py#L438) | 24893 |
| [`_PairCauchyIndex.open`](07_pair_frames.py#L446) | 24901 |
| [`_PairCauchyIndex.evaluate`](07_pair_frames.py#L471) | 24926 |
| [`_orbital_rows`](07_pair_frames.py#L513) | 24968 |
| [`_orbital_site_response`](07_pair_frames.py#L529) | 24984 |

</details>
