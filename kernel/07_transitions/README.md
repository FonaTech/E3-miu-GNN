# Electronic transitions and optical matrix elements

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_band_edges.py`](01_band_edges.py) | 20107–20837 | Band edges, transition amplitudes and optical derivatives |
| [`02_transition_sums.py`](02_transition_sums.py) | 20838–22016 | Transition sums and spectral integration grids |
| [`03_collective_residues.py`](03_collective_residues.py) | 22017–22585 | Collective transition modes and oscillator strengths |
| [`04_quadrature.py`](04_quadrature.py) | 22586–23393 | Mesh symmetry, interpolation and local band expansions |
| [`05_thermal_response.py`](05_thermal_response.py) | 23394–23827 | Fermi occupations and temperature-dependent nonlinear response |
| [`06_frozen_transitions.py`](06_frozen_transitions.py) | 23828–24791 | Transition archives, interpolation and orbital frames |
| [`07_pair_frames.py`](07_pair_frames.py) | 24792–25354 | Pair frames and indexed transition matrices |

## Band edges, transition amplitudes and optical derivatives

<details>
<summary>Definitions in 01_band_edges.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandInlineContext`](01_band_edges.py#L9) | 20115 |
| [`BandInlineContext.map`](01_band_edges.py#L24) | 20130 |
| [`BandInlineContext.detach`](01_band_edges.py#L27) | 20133 |
| [`_inline_root`](01_band_edges.py#L31) | 20137 |
| [`_inline_chart`](01_band_edges.py#L48) | 20154 |
| [`_inline_velocity`](01_band_edges.py#L96) | 20202 |
| [`_inline_distributions`](01_band_edges.py#L117) | 20223 |
| [`_inline_populations`](01_band_edges.py#L144) | 20250 |
| [`_inline_absorption`](01_band_edges.py#L160) | 20266 |
| [`_inline_edge_extrema`](01_band_edges.py#L227) | 20333 |
| [`_inline_mulliken`](01_band_edges.py#L258) | 20364 |
| [`_inline_population_tangent`](01_band_edges.py#L285) | 20391 |
| [`_inline_features`](01_band_edges.py#L291) | 20397 |
| [`_ipa_permute`](01_band_edges.py#L308) | 20414 |
| [`_ipa_conj`](01_band_edges.py#L312) | 20418 |
| [`_ipa_i`](01_band_edges.py#L316) | 20422 |
| [`_ipa_mm`](01_band_edges.py#L320) | 20426 |
| [`_ipa_sum_pairs`](01_band_edges.py#L327) | 20433 |
| [`_ipa_green`](01_band_edges.py#L332) | 20438 |
| [`_ipa_jet`](01_band_edges.py#L339) | 20445 |
| [`_ipa_radial_pairs`](01_band_edges.py#L366) | 20472 |
| [`_ipa_site_basis`](01_band_edges.py#L384) | 20490 |
| [`_ipa_site_matrix`](01_band_edges.py#L409) | 20515 |
| [`_ipa_position_jet`](01_band_edges.py#L419) | 20525 |
| [`_ipa_connect`](01_band_edges.py#L439) | 20545 |
| [`_ipa_connection_bracket`](01_band_edges.py#L474) | 20580 |
| [`_ipa_metric_curvature`](01_band_edges.py#L480) | 20586 |
| [`_ipa_feedback_active`](01_band_edges.py#L486) | 20592 |
| [`_ipa_orthogonal_matchings`](01_band_edges.py#L495) | 20601 |
| [`_ipa_spectral_planes`](01_band_edges.py#L507) | 20613 |
| [`_ipa_pencil_frames`](01_band_edges.py#L524) | 20630 |
| [`_ipa_jet_frames`](01_band_edges.py#L568) | 20674 |
| [`_ipa_rotate_jet`](01_band_edges.py#L586) | 20692 |
| [`_ipa_in_frame`](01_band_edges.py#L598) | 20704 |
| [`_ipa_liouville`](01_band_edges.py#L628) | 20734 |
| [`_ipa_transitions`](01_band_edges.py#L636) | 20742 |
| [`_ipa_as_mixed`](01_band_edges.py#L655) | 20761 |
| [`_ipa_as_contract`](01_band_edges.py#L662) | 20768 |
| [`_ipa_as_direct`](01_band_edges.py#L671) | 20777 |
| [`_ipa_resolvent_weights`](01_band_edges.py#L714) | 20820 |

</details>

## Transition sums and spectral integration grids

<details>
<summary>Definitions in 02_transition_sums.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_as_residues`](02_transition_sums.py#L3) | 20840 |
| [`_ipa_ward_defect`](02_transition_sums.py#L132) | 20969 |
| [`_ipa_ward_pair`](02_transition_sums.py#L151) | 20988 |
| [`_ipa_ward_normalize`](02_transition_sums.py#L164) | 21001 |
| [`_ipa_ward_archive`](02_transition_sums.py#L168) | 21005 |
| [`_ipa_ward_tile`](02_transition_sums.py#L183) | 21020 |
| [`_ipa_ward_sum`](02_transition_sums.py#L205) | 21042 |
| [`_ipa_shg_rule`](02_transition_sums.py#L210) | 21047 |
| [`_ipa_cauchy_tile`](02_transition_sums.py#L217) | 21054 |
| [`_ipa_cauchy`](02_transition_sums.py#L300) | 21137 |
| [`_IPACauchy`](02_transition_sums.py#L322) | 21159 |
| [`_IPACauchy.forward`](02_transition_sums.py#L324) | 21161 |
| [`_IPACauchy.backward`](02_transition_sums.py#L329) | 21166 |
| [`_ipa_poles`](02_transition_sums.py#L333) | 21170 |
| [`_ipa_mask_ids`](02_transition_sums.py#L350) | 21187 |
| [`_ipa_far_grid`](02_transition_sums.py#L359) | 21196 |
| [`_ipa_quadrature_split`](02_transition_sums.py#L377) | 21214 |
| [`_ipa_integral`](02_transition_sums.py#L404) | 21241 |
| [`_ipa_projected_as`](02_transition_sums.py#L416) | 21253 |
| [`_ipa_quadrature`](02_transition_sums.py#L432) | 21269 |
| [`_ipa_mesh`](02_transition_sums.py#L439) | 21276 |
| [`_ipa_edge_probes`](02_transition_sums.py#L451) | 21288 |
| [`_mlx_ipa_adjoint_buffers`](02_transition_sums.py#L468) | 21305 |
| [`_mlx_ipa_tile_sum`](02_transition_sums.py#L481) | 21318 |
| [`_ipa_stream_pullback`](02_transition_sums.py#L538) | 21375 |
| [`_OpticalScanLevels`](02_transition_sums.py#L579) | 21416 |
| [`_OpticalScanLevels.forward`](02_transition_sums.py#L581) | 21418 |
| [`_OpticalScanLevels.backward`](02_transition_sums.py#L587) | 21424 |
| [`_ipa_stream_levels`](02_transition_sums.py#L591) | 21428 |
| [`_ipa_extrema`](02_transition_sums.py#L618) | 21455 |
| [`_ipa_union`](02_transition_sums.py#L623) | 21460 |
| [`_ipa_edge_witness`](02_transition_sums.py#L637) | 21474 |
| [`_ipa_edge_guard`](02_transition_sums.py#L660) | 21497 |
| [`_ipa_hopping_guard`](02_transition_sums.py#L723) | 21560 |
| [`_ipa_chemical_potential`](02_transition_sums.py#L739) | 21576 |
| [`_ipa_metal`](02_transition_sums.py#L809) | 21646 |
| [`_ipa_dipole_jet`](02_transition_sums.py#L835) | 21672 |
| [`_ipa_position_frame`](02_transition_sums.py#L851) | 21688 |
| [`_ipa_kg_stream`](02_transition_sums.py#L859) | 21696 |
| [`_ipa_as_stream`](02_transition_sums.py#L875) | 21712 |
| [`_ipa_fixed_tile`](02_transition_sums.py#L885) | 21722 |
| [`_ipa_fixed_grid`](02_transition_sums.py#L931) | 21768 |
| [`_ipa_fixed_integral`](02_transition_sums.py#L950) | 21787 |
| [`_field_subspace`](02_transition_sums.py#L1002) | 21839 |
| [`_field_project`](02_transition_sums.py#L1042) | 21879 |
| [`_field_residues`](02_transition_sums.py#L1069) | 21906 |
| [`_passive_residues`](02_transition_sums.py#L1152) | 21989 |
| [`_hash_optical_arrays`](02_transition_sums.py#L1163) | 22000 |
| [`_optical_offset`](02_transition_sums.py#L1171) | 22008 |

</details>

## Collective transition modes and oscillator strengths

<details>
<summary>Definitions in 03_collective_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CollectiveOpticalResidues`](03_collective_residues.py#L4) | 22020 |
| [`CollectiveOpticalResidues.required_edge`](03_collective_residues.py#L24) | 22040 |
| [`CollectiveOpticalResidues.check_window`](03_collective_residues.py#L37) | 22053 |
| [`CollectiveOpticalResidues._hash_window`](03_collective_residues.py#L47) | 22063 |
| [`CollectiveOpticalResidues.from_modes`](03_collective_residues.py#L52) | 22068 |
| [`CollectiveOpticalResidues.from_orbitals`](03_collective_residues.py#L110) | 22126 |
| [`CollectiveOpticalResidues._localized_frame`](03_collective_residues.py#L182) | 22198 |
| [`CollectiveOpticalResidues.from_hessians`](03_collective_residues.py#L199) | 22215 |
| [`CollectiveOpticalResidues._localized_response`](03_collective_residues.py#L247) | 22263 |
| [`CollectiveOpticalResidues.verify`](03_collective_residues.py#L285) | 22301 |
| [`CollectiveOpticalResidues._digest`](03_collective_residues.py#L313) | 22329 |
| [`CollectiveOpticalResidues._write`](03_collective_residues.py#L320) | 22336 |
| [`CollectiveOpticalResidues._read`](03_collective_residues.py#L329) | 22345 |
| [`CollectiveOpticalResidues.write_velocity`](03_collective_residues.py#L341) | 22357 |
| [`CollectiveOpticalResidues._from_velocity`](03_collective_residues.py#L357) | 22373 |
| [`CollectiveOpticalResidues.from_bloch`](03_collective_residues.py#L368) | 22384 |

</details>

## Mesh symmetry, interpolation and local band expansions

<details>
<summary>Definitions in 04_quadrature.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_mesh_key`](04_quadrature.py#L3) | 22588 |
| [`_ipa_mesh_shape`](04_quadrature.py#L11) | 22596 |
| [`_ipa_velocity_stars`](04_quadrature.py#L21) | 22606 |
| [`_electric_dipole_space`](04_quadrature.py#L119) | 22704 |
| [`_EquilibriumSHG`](04_quadrature.py#L134) | 22719 |
| [`_EquilibriumSHG.digest`](04_quadrature.py#L144) | 22729 |
| [`_EquilibriumSHG.verify`](04_quadrature.py#L149) | 22734 |
| [`_EquilibriumSHG.write`](04_quadrature.py#L158) | 22743 |
| [`_EquilibriumSHG.read`](04_quadrature.py#L166) | 22751 |
| [`_fixed_optical_records`](04_quadrature.py#L181) | 22766 |
| [`_equilibrium_shg_space`](04_quadrature.py#L212) | 22797 |
| [`_equilibrium_shg`](04_quadrature.py#L221) | 22806 |
| [`_OpticalJetPlan`](04_quadrature.py#L234) | 22819 |
| [`_OpticalJetPlan.build`](04_quadrature.py#L254) | 22839 |
| [`_kp_displace`](04_quadrature.py#L352) | 22937 |
| [`_ipa_order_bound`](04_quadrature.py#L404) | 22989 |
| [`_ipa_projector_ratio`](04_quadrature.py#L444) | 23029 |
| [`_ipa_patch_edges`](04_quadrature.py#L485) | 23070 |
| [`_ipa_jet_cells`](04_quadrature.py#L582) | 23167 |
| [`_kp_compile`](04_quadrature.py#L646) | 23231 |
| [`_kp_path`](04_quadrature.py#L734) | 23319 |
| [`_optical_fermi_level`](04_quadrature.py#L767) | 23352 |
| [`_fermi_vertices`](04_quadrature.py#L782) | 23367 |
| [`_verify_optical_curvature`](04_quadrature.py#L793) | 23378 |

</details>

## Fermi occupations and temperature-dependent nonlinear response

<details>
<summary>Definitions in 05_thermal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_FermiMoments`](05_thermal_response.py#L3) | 23396 |
| [`_FermiMoments.__init__`](05_thermal_response.py#L20) | 23413 |
| [`_FermiMoments.symm`](05_thermal_response.py#L29) | 23422 |
| [`_FermiMoments.fold`](05_thermal_response.py#L32) | 23425 |
| [`_FermiMoments.put`](05_thermal_response.py#L36) | 23429 |
| [`_FermiMoments.add`](05_thermal_response.py#L50) | 23443 |
| [`_FermiMoments.deriv`](05_thermal_response.py#L62) | 23455 |
| [`_FermiMoments.near`](05_thermal_response.py#L73) | 23466 |
| [`_FermiMoments.collect`](05_thermal_response.py#L106) | 23499 |
| [`_FermiMoments._pivot`](05_thermal_response.py#L116) | 23509 |
| [`_FermiMoments.export`](05_thermal_response.py#L201) | 23594 |
| [`_ThermalSHG`](05_thermal_response.py#L213) | 23606 |
| [`_ThermalSHG.verify`](05_thermal_response.py#L221) | 23614 |
| [`_ThermalSHG.digest`](05_thermal_response.py#L230) | 23623 |
| [`_ThermalSHG.write`](05_thermal_response.py#L236) | 23629 |
| [`_ThermalSHG.read`](05_thermal_response.py#L244) | 23637 |
| [`_ThermalSHG.response`](05_thermal_response.py#L252) | 23645 |
| [`_thermal_exterior`](05_thermal_response.py#L305) | 23698 |
| [`_thermal_m2l`](05_thermal_response.py#L343) | 23736 |

</details>

## Transition archives, interpolation and orbital frames

<details>
<summary>Definitions in 06_frozen_transitions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FrozenOpticalTransitions`](06_frozen_transitions.py#L4) | 23831 |
| [`FrozenOpticalTransitions.geometry`](06_frozen_transitions.py#L32) | 23859 |
| [`FrozenOpticalTransitions.verify`](06_frozen_transitions.py#L40) | 23867 |
| [`FrozenOpticalTransitions.digest`](06_frozen_transitions.py#L77) | 23904 |
| [`FrozenOpticalTransitions.lossless_static`](06_frozen_transitions.py#L94) | 23921 |
| [`FrozenOpticalTransitions.write`](06_frozen_transitions.py#L125) | 23952 |
| [`FrozenOpticalTransitions.read`](06_frozen_transitions.py#L149) | 23976 |
| [`FrozenOpticalTransitions.from_velocity_grid`](06_frozen_transitions.py#L167) | 23994 |
| [`FrozenOpticalTransitions.compile`](06_frozen_transitions.py#L267) | 24094 |
| [`FrozenOpticalTransitions.response`](06_frozen_transitions.py#L432) | 24259 |
| [`_ipa_pole_jets`](06_frozen_transitions.py#L530) | 24357 |
| [`_ipa_index_signature`](06_frozen_transitions.py#L630) | 24457 |
| [`_ipa_archive_signature`](06_frozen_transitions.py#L643) | 24470 |
| [`_ipa_write_index`](06_frozen_transitions.py#L678) | 24505 |
| [`_ipa_mapped_bytes`](06_frozen_transitions.py#L717) | 24544 |
| [`_ipa_mapped_block`](06_frozen_transitions.py#L730) | 24557 |
| [`_ipa_line_bounds`](06_frozen_transitions.py#L735) | 24562 |
| [`_eh_batch_bounds`](06_frozen_transitions.py#L763) | 24590 |
| [`_ipa_ordinate`](06_frozen_transitions.py#L786) | 24613 |
| [`_ipa_strip_basis`](06_frozen_transitions.py#L793) | 24620 |
| [`_ipa_strip_contract`](06_frozen_transitions.py#L812) | 24639 |
| [`_IPAIndexed`](06_frozen_transitions.py#L876) | 24703 |
| [`_IPAIndexed.forward`](06_frozen_transitions.py#L878) | 24705 |
| [`_IPAIndexed.backward`](06_frozen_transitions.py#L885) | 24712 |
| [`_ipa_strip_state`](06_frozen_transitions.py#L896) | 24723 |
| [`_ipa_lookup_jets`](06_frozen_transitions.py#L907) | 24734 |
| [`_ipa_jet_pullback`](06_frozen_transitions.py#L935) | 24762 |
| [`_ipa_dense_strip`](06_frozen_transitions.py#L941) | 24768 |
| [`_pair_source_bytes`](06_frozen_transitions.py#L960) | 24787 |

</details>

## Pair frames and indexed transition matrices

<details>
<summary>Definitions in 07_pair_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairFrameMap`](07_pair_frames.py#L4) | 24795 |
| [`_PairFrameMap.pack`](07_pair_frames.py#L19) | 24810 |
| [`_PairFrameMap.resolve`](07_pair_frames.py#L39) | 24830 |
| [`_ipa_archive_frame`](07_pair_frames.py#L68) | 24859 |
| [`_ipa_process_frames`](07_pair_frames.py#L127) | 24918 |
| [`_thermal_replay`](07_pair_frames.py#L133) | 24924 |
| [`_ipa_table_key`](07_pair_frames.py#L191) | 24982 |
| [`_IndexedOpticalFrame`](07_pair_frames.py#L205) | 24996 |
| [`_IndexedOpticalFrame.open`](07_pair_frames.py#L231) | 25022 |
| [`_IndexedOpticalFrame._checked`](07_pair_frames.py#L241) | 25032 |
| [`_IndexedOpticalFrame.lossless_static`](07_pair_frames.py#L282) | 25073 |
| [`_IndexedOpticalFrame.response`](07_pair_frames.py#L289) | 25080 |
| [`_eh_coefficients`](07_pair_frames.py#L389) | 25180 |
| [`_eh_seal`](07_pair_frames.py#L394) | 25185 |
| [`_eh_write_jets`](07_pair_frames.py#L401) | 25192 |
| [`_screened_write_jets`](07_pair_frames.py#L423) | 25214 |
| [`_PairCauchyIndex`](07_pair_frames.py#L438) | 25229 |
| [`_PairCauchyIndex.open`](07_pair_frames.py#L446) | 25237 |
| [`_PairCauchyIndex.evaluate`](07_pair_frames.py#L471) | 25262 |
| [`_orbital_rows`](07_pair_frames.py#L513) | 25304 |
| [`_orbital_site_response`](07_pair_frames.py#L529) | 25320 |

</details>
