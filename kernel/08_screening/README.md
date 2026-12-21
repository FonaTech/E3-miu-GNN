# Screening and the optical baseline

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_local_fields.py`](01_local_fields.py) | 25019–25456 | Local charge distributions and orbital mixing |
| [`02_interaction_metrics.py`](02_interaction_metrics.py) | 25457–26098 | Cell integrals, multipoles and screened interaction metrics |
| [`03_electron_hole_pairs.py`](03_electron_hole_pairs.py) | 26099–26705 | Screened pair operators and electron–hole transitions |
| [`04_excitons.py`](04_excitons.py) | 26706–27454 | Variational excitations, spectral weights and retarded response |
| [`05_optical_basis.py`](05_optical_basis.py) | 27455–28296 | Basis compilation, optical packets and integration cells |
| [`06_baseline.py`](06_baseline.py) | 28297–28808 | Optical spectra from the band Hamiltonian |
| [`07_coupling_modes.py`](07_coupling_modes.py) | 28809–29527 | Spectral mixing, screening and derivatives of the optical baseline |
| [`08_inline_bands.py`](08_inline_bands.py) | 29528–30139 | Differentiable band calculations and optical mixing |

## Local charge distributions and orbital mixing

<details>
<summary>Definitions in 01_local_fields.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_local_clouds`](01_local_fields.py#L3) | 25021 |
| [`_orbital_open_blocks`](01_local_fields.py#L36) | 25054 |
| [`_orbital_local_harmonic`](01_local_fields.py#L100) | 25118 |
| [`_orbital_local_transfer`](01_local_fields.py#L124) | 25142 |
| [`_orbital_transfer`](01_local_fields.py#L200) | 25218 |
| [`_orbital_cell_faces`](01_local_fields.py#L315) | 25333 |
| [`_ipa_simplex_volume`](01_local_fields.py#L358) | 25376 |
| [`_orbital_cell_quadrature`](01_local_fields.py#L365) | 25383 |
| [`_orbital_mixing`](01_local_fields.py#L418) | 25436 |

</details>

## Cell integrals, multipoles and screened interaction metrics

<details>
<summary>Definitions in 02_interaction_metrics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairCellGalerkin`](02_interaction_metrics.py#L3) | 25459 |
| [`_PairCellGalerkin.indicators`](02_interaction_metrics.py#L25) | 25481 |
| [`_PairCellGalerkin.build`](02_interaction_metrics.py#L37) | 25493 |
| [`_PairCellGalerkin.restrict`](02_interaction_metrics.py#L97) | 25553 |
| [`_PairCellGalerkin.prolong`](02_interaction_metrics.py#L112) | 25568 |
| [`_orbital_direct`](02_interaction_metrics.py#L122) | 25578 |
| [`_open_multipole_metric`](02_interaction_metrics.py#L189) | 25645 |
| [`_crystal_multipole_metric`](02_interaction_metrics.py#L246) | 25702 |
| [`_neutral_multipole_metric`](02_interaction_metrics.py#L374) | 25830 |
| [`_transition_exchange`](02_interaction_metrics.py#L398) | 25854 |
| [`_open_exchange_action`](02_interaction_metrics.py#L457) | 25913 |
| [`_OpticalResolventMonitor`](02_interaction_metrics.py#L500) | 25956 |
| [`_OpticalResolventMonitor.__init__`](02_interaction_metrics.py#L509) | 25965 |
| [`_OpticalResolventMonitor.advance`](02_interaction_metrics.py#L517) | 25973 |
| [`_orbital_probes`](02_interaction_metrics.py#L532) | 25988 |
| [`_real_dipole_dyad`](02_interaction_metrics.py#L542) | 25998 |
| [`_orbital_krylov`](02_interaction_metrics.py#L553) | 26009 |

</details>

## Screened pair operators and electron–hole transitions

<details>
<summary>Definitions in 03_electron_hole_pairs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScreenedPairOperator`](03_electron_hole_pairs.py#L4) | 26102 |
| [`ScreenedPairOperator.check`](03_electron_hole_pairs.py#L27) | 26125 |
| [`ScreenedPairOperator.digest`](03_electron_hole_pairs.py#L48) | 26146 |
| [`ScreenedPairOperator.write`](03_electron_hole_pairs.py#L58) | 26156 |
| [`ScreenedPairOperator.read`](03_electron_hole_pairs.py#L69) | 26167 |
| [`ScreenedPairOperator.response`](03_electron_hole_pairs.py#L82) | 26180 |
| [`_orbital_screening_source`](03_electron_hole_pairs.py#L111) | 26209 |
| [`_pair_bare_alpha`](03_electron_hole_pairs.py#L120) | 26218 |
| [`_orbital_screening_check`](03_electron_hole_pairs.py#L127) | 26225 |
| [`_orbital_passive_edge`](03_electron_hole_pairs.py#L151) | 26249 |
| [`_orbital_edges`](03_electron_hole_pairs.py#L155) | 26253 |
| [`_orbital_dressed_response`](03_electron_hole_pairs.py#L174) | 26272 |
| [`ElectronHoleTransitions`](03_electron_hole_pairs.py#L205) | 26303 |
| [`ElectronHoleTransitions.__reduce_ex__`](03_electron_hole_pairs.py#L227) | 26325 |
| [`ElectronHoleTransitions.from_orbitals`](03_electron_hole_pairs.py#L236) | 26334 |
| [`ElectronHoleTransitions.from_dipoles`](03_electron_hole_pairs.py#L368) | 26466 |
| [`ElectronHoleTransitions.verify`](03_electron_hole_pairs.py#L391) | 26489 |
| [`ElectronHoleTransitions.digest`](03_electron_hole_pairs.py#L408) | 26506 |
| [`ElectronHoleTransitions.write`](03_electron_hole_pairs.py#L414) | 26512 |
| [`ElectronHoleTransitions.read`](03_electron_hole_pairs.py#L431) | 26529 |
| [`ElectronHoleTransitions.oscillator_metric`](03_electron_hole_pairs.py#L436) | 26534 |
| [`ElectronHoleTransitions._decode`](03_electron_hole_pairs.py#L442) | 26540 |
| [`ElectronHoleTransitions.moments`](03_electron_hole_pairs.py#L458) | 26556 |
| [`_eh_radial_screening`](03_electron_hole_pairs.py#L525) | 26623 |
| [`_eh_variational_scale`](03_electron_hole_pairs.py#L593) | 26691 |

</details>

## Variational excitations, spectral weights and retarded response

<details>
<summary>Definitions in 04_excitons.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_eh_read_variational`](04_excitons.py#L4) | 26709 |
| [`_eh_variational_reference`](04_excitons.py#L13) | 26718 |
| [`_eh_conditioned_energies`](04_excitons.py#L48) | 26753 |
| [`_eh_forward_scattering`](04_excitons.py#L97) | 26802 |
| [`_eh_strength`](04_excitons.py#L110) | 26815 |
| [`_eh_contract`](04_excitons.py#L132) | 26837 |
| [`_eh_spectra`](04_excitons.py#L171) | 26876 |
| [`_eh_override`](04_excitons.py#L182) | 26887 |
| [`_dyad_grid`](04_excitons.py#L313) | 27018 |
| [`_dyad_deposit`](04_excitons.py#L329) | 27034 |
| [`_retarded_stencil`](04_excitons.py#L343) | 27048 |
| [`_retarded_deposit`](04_excitons.py#L379) | 27084 |
| [`_retarded_wing`](04_excitons.py#L410) | 27115 |
| [`_retarded_linear`](04_excitons.py#L468) | 27173 |
| [`_retarded_extra`](04_excitons.py#L480) | 27185 |
| [`_lagrange_denominator`](04_excitons.py#L495) | 27200 |
| [`_lagrange_numerator`](04_excitons.py#L504) | 27209 |
| [`_odd_origin_stencil`](04_excitons.py#L513) | 27218 |
| [`_retarded_odd`](04_excitons.py#L536) | 27241 |
| [`_odd_deposit`](04_excitons.py#L580) | 27285 |
| [`_retarded_loops`](04_excitons.py#L609) | 27314 |
| [`_retarded_confluent`](04_excitons.py#L628) | 27333 |
| [`_quantized_multiplet`](04_excitons.py#L639) | 27344 |
| [`_multiplet_limits`](04_excitons.py#L675) | 27380 |
| [`_multiplet_signature`](04_excitons.py#L685) | 27390 |
| [`_multiplet_data_seal`](04_excitons.py#L700) | 27405 |
| [`_index_multiplet`](04_excitons.py#L709) | 27414 |

</details>

## Basis compilation, optical packets and integration cells

<details>
<summary>Definitions in 05_optical_basis.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`compile_optical_basis`](05_optical_basis.py#L3) | 27457 |
| [`_indexed_multiplet`](05_optical_basis.py#L14) | 27468 |
| [`_multiplet_frame`](05_optical_basis.py#L53) | 27507 |
| [`_multiplet_dc`](05_optical_basis.py#L69) | 27523 |
| [`_multiplet_origin`](05_optical_basis.py#L78) | 27532 |
| [`_complete_multiplet`](05_optical_basis.py#L86) | 27540 |
| [`_multiplet_job`](05_optical_basis.py#L91) | 27545 |
| [`_multiplet_raw`](05_optical_basis.py#L121) | 27575 |
| [`_photon_slot`](05_optical_basis.py#L131) | 27585 |
| [`_multiplet_batch`](05_optical_basis.py#L141) | 27595 |
| [`_multiplet_reduced`](05_optical_basis.py#L197) | 27651 |
| [`_multiplet_linear`](05_optical_basis.py#L232) | 27686 |
| [`_multiplet_rpa`](05_optical_basis.py#L250) | 27704 |
| [`_multiplet_shg`](05_optical_basis.py#L256) | 27710 |
| [`_optical_krylov_packets`](05_optical_basis.py#L273) | 27727 |
| [`_optical_stieltjes`](05_optical_basis.py#L325) | 27779 |
| [`_optical_stieltjes_view`](05_optical_basis.py#L367) | 27821 |
| [`_optical_packet_job`](05_optical_basis.py#L375) | 27829 |
| [`_packet_linear`](05_optical_basis.py#L410) | 27864 |
| [`_packet_kernel`](05_optical_basis.py#L437) | 27891 |
| [`_packet_rpa`](05_optical_basis.py#L446) | 27900 |
| [`_packet_select`](05_optical_basis.py#L457) | 27911 |
| [`_packet_shg`](05_optical_basis.py#L463) | 27917 |
| [`_observed_photon_grid`](05_optical_basis.py#L518) | 27972 |
| [`_request_photon_grids`](05_optical_basis.py#L542) | 27996 |
| [`_ipa_cached_job`](05_optical_basis.py#L549) | 28003 |
| [`_ipa_box_quadrature`](05_optical_basis.py#L604) | 28058 |
| [`_ipa_active_cells`](05_optical_basis.py#L699) | 28153 |
| [`_ipa_subcells`](05_optical_basis.py#L800) | 28254 |

</details>

## Optical spectra from the band Hamiltonian

<details>
<summary>Definitions in 06_baseline.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandOpticalBaselineSolver`](06_baseline.py#L3) | 28299 |
| [`BandOpticalBaselineSolver.__init__`](06_baseline.py#L10) | 28306 |
| [`BandOpticalBaselineSolver.covariant_operators`](06_baseline.py#L54) | 28350 |
| [`BandOpticalBaselineSolver.neutral_fermi_level`](06_baseline.py#L88) | 28384 |
| [`BandOpticalBaselineSolver.energy`](06_baseline.py#L99) | 28395 |
| [`BandOpticalBaselineSolver.compute_velocities`](06_baseline.py#L103) | 28399 |
| [`BandOpticalBaselineSolver.kubo_greenwood`](06_baseline.py#L122) | 28418 |
| [`BandOpticalBaselineSolver.aversa_sipe`](06_baseline.py#L127) | 28423 |
| [`BandOpticalBaselineSolver.from_position_matrices`](06_baseline.py#L139) | 28435 |
| [`BandOpticalBaselineSolver.lossless_static`](06_baseline.py#L149) | 28445 |
| [`BandOpticalBaselineSolver.forward`](06_baseline.py#L161) | 28457 |
| [`BandOpticalBaselineSolver._integrate`](06_baseline.py#L351) | 28647 |

</details>

## Spectral mixing, screening and derivatives of the optical baseline

<details>
<summary>Definitions in 07_coupling_modes.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_gate`](07_coupling_modes.py#L13) | 28821 |
| [`_ipa_complex_inverse3`](07_coupling_modes.py#L17) | 28825 |
| [`_ipa_depolarization`](07_coupling_modes.py#L34) | 28842 |
| [`_transition_field`](07_coupling_modes.py#L56) | 28864 |
| [`_ipa_shape_rule`](07_coupling_modes.py#L108) | 28916 |
| [`_ipa_cloud_moment`](07_coupling_modes.py#L119) | 28927 |
| [`_ipa_cloud_field`](07_coupling_modes.py#L130) | 28938 |
| [`_ipa_site_pair_blocks`](07_coupling_modes.py#L166) | 28974 |
| [`_ipa_small_site_pairs`](07_coupling_modes.py#L199) | 29007 |
| [`_site_dipole_coefficients`](07_coupling_modes.py#L203) | 29011 |
| [`_ipa_site_field`](07_coupling_modes.py#L232) | 29040 |
| [`_ipa_feedback`](07_coupling_modes.py#L281) | 29089 |
| [`_ipa_pair_exchange`](07_coupling_modes.py#L312) | 29120 |
| [`_ipa_cloud_context`](07_coupling_modes.py#L335) | 29143 |
| [`_ipa_reciprocal_scale`](07_coupling_modes.py#L354) | 29162 |
| [`_ipa_mixing_rule`](07_coupling_modes.py#L390) | 29198 |
| [`_ipa_field_model`](07_coupling_modes.py#L397) | 29205 |
| [`_ipa_inverse_pullback`](07_coupling_modes.py#L412) | 29220 |
| [`_IPAReactionInverse`](07_coupling_modes.py#L424) | 29232 |
| [`_IPAReactionInverse.forward`](07_coupling_modes.py#L428) | 29236 |
| [`_IPAReactionInverse.setup_context`](07_coupling_modes.py#L432) | 29240 |
| [`_IPAReactionInverse.backward`](07_coupling_modes.py#L437) | 29245 |
| [`_IPAReactionInverse.jvp`](07_coupling_modes.py#L441) | 29249 |
| [`_ipa_reaction`](07_coupling_modes.py#L446) | 29254 |
| [`_ipa_screen_alpha`](07_coupling_modes.py#L455) | 29263 |
| [`_ipa_screen_shg`](07_coupling_modes.py#L462) | 29270 |
| [`_ipa_strength`](07_coupling_modes.py#L473) | 29281 |
| [`_ipa_amplitudes`](07_coupling_modes.py#L533) | 29341 |
| [`_ipa_status`](07_coupling_modes.py#L542) | 29350 |
| [`_population_training_view`](07_coupling_modes.py#L549) | 29357 |
| [`_requires_band_features`](07_coupling_modes.py#L563) | 29371 |
| [`_optical_population_source`](07_coupling_modes.py#L567) | 29375 |
| [`_live_population_source`](07_coupling_modes.py#L586) | 29394 |
| [`_optical_population_rule`](07_coupling_modes.py#L601) | 29409 |
| [`_BandOpticalRoute`](07_coupling_modes.py#L625) | 29433 |
| [`_BandOpticalRoute.active`](07_coupling_modes.py#L632) | 29440 |
| [`_inline_schedule`](07_coupling_modes.py#L636) | 29444 |
| [`_inline_route`](07_coupling_modes.py#L644) | 29452 |
| [`_inline_plain_blocks`](07_coupling_modes.py#L657) | 29465 |
| [`_inline_cotangent`](07_coupling_modes.py#L668) | 29476 |

</details>

## Differentiable band calculations and optical mixing

<details>
<summary>Definitions in 08_inline_bands.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_BandGradGate`](08_inline_bands.py#L3) | 29530 |
| [`_BandGradGate.forward`](08_inline_bands.py#L6) | 29533 |
| [`_BandGradGate.backward`](08_inline_bands.py#L12) | 29539 |
| [`_inline_torch_band`](08_inline_bands.py#L25) | 29552 |
| [`_inline_mlx_band`](08_inline_bands.py#L45) | 29572 |
| [`_inline_panels`](08_inline_bands.py#L59) | 29586 |
| [`_inline_packet`](08_inline_bands.py#L83) | 29610 |
| [`_inline_from_band`](08_inline_bands.py#L122) | 29649 |
| [`_optical_population_probes`](08_inline_bands.py#L186) | 29713 |
| [`_ipa_band_needed`](08_inline_bands.py#L226) | 29753 |
| [`_ipa_job`](08_inline_bands.py#L231) | 29758 |
| [`_mlx_ipa_row_replay`](08_inline_bands.py#L262) | 29789 |
| [`_ipa_row_data`](08_inline_bands.py#L289) | 29816 |
| [`_ipa_fuse`](08_inline_bands.py#L383) | 29910 |
| [`_ipa_blend`](08_inline_bands.py#L467) | 29994 |

</details>
