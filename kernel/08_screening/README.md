# Screening and the optical baseline

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_local_fields.py`](01_local_fields.py) | 25355–25792 | Local charge distributions and orbital mixing |
| [`02_interaction_metrics.py`](02_interaction_metrics.py) | 25793–26434 | Cell integrals, multipoles and screened interaction metrics |
| [`03_electron_hole_pairs.py`](03_electron_hole_pairs.py) | 26435–27041 | Screened pair operators and electron–hole transitions |
| [`04_excitons.py`](04_excitons.py) | 27042–27790 | Variational excitations, spectral weights and retarded response |
| [`05_optical_basis.py`](05_optical_basis.py) | 27791–28632 | Basis compilation, optical packets and integration cells |
| [`06_baseline.py`](06_baseline.py) | 28633–29144 | Optical spectra from the band Hamiltonian |
| [`07_coupling_modes.py`](07_coupling_modes.py) | 29145–29863 | Spectral mixing, screening and derivatives of the optical baseline |
| [`08_inline_bands.py`](08_inline_bands.py) | 29864–30475 | Differentiable band calculations and optical mixing |

## Local charge distributions and orbital mixing

<details>
<summary>Definitions in 01_local_fields.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_local_clouds`](01_local_fields.py#L3) | 25357 |
| [`_orbital_open_blocks`](01_local_fields.py#L36) | 25390 |
| [`_orbital_local_harmonic`](01_local_fields.py#L100) | 25454 |
| [`_orbital_local_transfer`](01_local_fields.py#L124) | 25478 |
| [`_orbital_transfer`](01_local_fields.py#L200) | 25554 |
| [`_orbital_cell_faces`](01_local_fields.py#L315) | 25669 |
| [`_ipa_simplex_volume`](01_local_fields.py#L358) | 25712 |
| [`_orbital_cell_quadrature`](01_local_fields.py#L365) | 25719 |
| [`_orbital_mixing`](01_local_fields.py#L418) | 25772 |

</details>

## Cell integrals, multipoles and screened interaction metrics

<details>
<summary>Definitions in 02_interaction_metrics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairCellGalerkin`](02_interaction_metrics.py#L3) | 25795 |
| [`_PairCellGalerkin.indicators`](02_interaction_metrics.py#L25) | 25817 |
| [`_PairCellGalerkin.build`](02_interaction_metrics.py#L37) | 25829 |
| [`_PairCellGalerkin.restrict`](02_interaction_metrics.py#L97) | 25889 |
| [`_PairCellGalerkin.prolong`](02_interaction_metrics.py#L112) | 25904 |
| [`_orbital_direct`](02_interaction_metrics.py#L122) | 25914 |
| [`_open_multipole_metric`](02_interaction_metrics.py#L189) | 25981 |
| [`_crystal_multipole_metric`](02_interaction_metrics.py#L246) | 26038 |
| [`_neutral_multipole_metric`](02_interaction_metrics.py#L374) | 26166 |
| [`_transition_exchange`](02_interaction_metrics.py#L398) | 26190 |
| [`_open_exchange_action`](02_interaction_metrics.py#L457) | 26249 |
| [`_OpticalResolventMonitor`](02_interaction_metrics.py#L500) | 26292 |
| [`_OpticalResolventMonitor.__init__`](02_interaction_metrics.py#L509) | 26301 |
| [`_OpticalResolventMonitor.advance`](02_interaction_metrics.py#L517) | 26309 |
| [`_orbital_probes`](02_interaction_metrics.py#L532) | 26324 |
| [`_real_dipole_dyad`](02_interaction_metrics.py#L542) | 26334 |
| [`_orbital_krylov`](02_interaction_metrics.py#L553) | 26345 |

</details>

## Screened pair operators and electron–hole transitions

<details>
<summary>Definitions in 03_electron_hole_pairs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScreenedPairOperator`](03_electron_hole_pairs.py#L4) | 26438 |
| [`ScreenedPairOperator.check`](03_electron_hole_pairs.py#L27) | 26461 |
| [`ScreenedPairOperator.digest`](03_electron_hole_pairs.py#L48) | 26482 |
| [`ScreenedPairOperator.write`](03_electron_hole_pairs.py#L58) | 26492 |
| [`ScreenedPairOperator.read`](03_electron_hole_pairs.py#L69) | 26503 |
| [`ScreenedPairOperator.response`](03_electron_hole_pairs.py#L82) | 26516 |
| [`_orbital_screening_source`](03_electron_hole_pairs.py#L111) | 26545 |
| [`_pair_bare_alpha`](03_electron_hole_pairs.py#L120) | 26554 |
| [`_orbital_screening_check`](03_electron_hole_pairs.py#L127) | 26561 |
| [`_orbital_passive_edge`](03_electron_hole_pairs.py#L151) | 26585 |
| [`_orbital_edges`](03_electron_hole_pairs.py#L155) | 26589 |
| [`_orbital_dressed_response`](03_electron_hole_pairs.py#L174) | 26608 |
| [`ElectronHoleTransitions`](03_electron_hole_pairs.py#L205) | 26639 |
| [`ElectronHoleTransitions.__reduce_ex__`](03_electron_hole_pairs.py#L227) | 26661 |
| [`ElectronHoleTransitions.from_orbitals`](03_electron_hole_pairs.py#L236) | 26670 |
| [`ElectronHoleTransitions.from_dipoles`](03_electron_hole_pairs.py#L368) | 26802 |
| [`ElectronHoleTransitions.verify`](03_electron_hole_pairs.py#L391) | 26825 |
| [`ElectronHoleTransitions.digest`](03_electron_hole_pairs.py#L408) | 26842 |
| [`ElectronHoleTransitions.write`](03_electron_hole_pairs.py#L414) | 26848 |
| [`ElectronHoleTransitions.read`](03_electron_hole_pairs.py#L431) | 26865 |
| [`ElectronHoleTransitions.oscillator_metric`](03_electron_hole_pairs.py#L436) | 26870 |
| [`ElectronHoleTransitions._decode`](03_electron_hole_pairs.py#L442) | 26876 |
| [`ElectronHoleTransitions.moments`](03_electron_hole_pairs.py#L458) | 26892 |
| [`_eh_radial_screening`](03_electron_hole_pairs.py#L525) | 26959 |
| [`_eh_variational_scale`](03_electron_hole_pairs.py#L593) | 27027 |

</details>

## Variational excitations, spectral weights and retarded response

<details>
<summary>Definitions in 04_excitons.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_eh_read_variational`](04_excitons.py#L4) | 27045 |
| [`_eh_variational_reference`](04_excitons.py#L13) | 27054 |
| [`_eh_conditioned_energies`](04_excitons.py#L48) | 27089 |
| [`_eh_forward_scattering`](04_excitons.py#L97) | 27138 |
| [`_eh_strength`](04_excitons.py#L110) | 27151 |
| [`_eh_contract`](04_excitons.py#L132) | 27173 |
| [`_eh_spectra`](04_excitons.py#L171) | 27212 |
| [`_eh_override`](04_excitons.py#L182) | 27223 |
| [`_dyad_grid`](04_excitons.py#L313) | 27354 |
| [`_dyad_deposit`](04_excitons.py#L329) | 27370 |
| [`_retarded_stencil`](04_excitons.py#L343) | 27384 |
| [`_retarded_deposit`](04_excitons.py#L379) | 27420 |
| [`_retarded_wing`](04_excitons.py#L410) | 27451 |
| [`_retarded_linear`](04_excitons.py#L468) | 27509 |
| [`_retarded_extra`](04_excitons.py#L480) | 27521 |
| [`_lagrange_denominator`](04_excitons.py#L495) | 27536 |
| [`_lagrange_numerator`](04_excitons.py#L504) | 27545 |
| [`_odd_origin_stencil`](04_excitons.py#L513) | 27554 |
| [`_retarded_odd`](04_excitons.py#L536) | 27577 |
| [`_odd_deposit`](04_excitons.py#L580) | 27621 |
| [`_retarded_loops`](04_excitons.py#L609) | 27650 |
| [`_retarded_confluent`](04_excitons.py#L628) | 27669 |
| [`_quantized_multiplet`](04_excitons.py#L639) | 27680 |
| [`_multiplet_limits`](04_excitons.py#L675) | 27716 |
| [`_multiplet_signature`](04_excitons.py#L685) | 27726 |
| [`_multiplet_data_seal`](04_excitons.py#L700) | 27741 |
| [`_index_multiplet`](04_excitons.py#L709) | 27750 |

</details>

## Basis compilation, optical packets and integration cells

<details>
<summary>Definitions in 05_optical_basis.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`compile_optical_basis`](05_optical_basis.py#L3) | 27793 |
| [`_indexed_multiplet`](05_optical_basis.py#L14) | 27804 |
| [`_multiplet_frame`](05_optical_basis.py#L53) | 27843 |
| [`_multiplet_dc`](05_optical_basis.py#L69) | 27859 |
| [`_multiplet_origin`](05_optical_basis.py#L78) | 27868 |
| [`_complete_multiplet`](05_optical_basis.py#L86) | 27876 |
| [`_multiplet_job`](05_optical_basis.py#L91) | 27881 |
| [`_multiplet_raw`](05_optical_basis.py#L121) | 27911 |
| [`_photon_slot`](05_optical_basis.py#L131) | 27921 |
| [`_multiplet_batch`](05_optical_basis.py#L141) | 27931 |
| [`_multiplet_reduced`](05_optical_basis.py#L197) | 27987 |
| [`_multiplet_linear`](05_optical_basis.py#L232) | 28022 |
| [`_multiplet_rpa`](05_optical_basis.py#L250) | 28040 |
| [`_multiplet_shg`](05_optical_basis.py#L256) | 28046 |
| [`_optical_krylov_packets`](05_optical_basis.py#L273) | 28063 |
| [`_optical_stieltjes`](05_optical_basis.py#L325) | 28115 |
| [`_optical_stieltjes_view`](05_optical_basis.py#L367) | 28157 |
| [`_optical_packet_job`](05_optical_basis.py#L375) | 28165 |
| [`_packet_linear`](05_optical_basis.py#L410) | 28200 |
| [`_packet_kernel`](05_optical_basis.py#L437) | 28227 |
| [`_packet_rpa`](05_optical_basis.py#L446) | 28236 |
| [`_packet_select`](05_optical_basis.py#L457) | 28247 |
| [`_packet_shg`](05_optical_basis.py#L463) | 28253 |
| [`_observed_photon_grid`](05_optical_basis.py#L518) | 28308 |
| [`_request_photon_grids`](05_optical_basis.py#L542) | 28332 |
| [`_ipa_cached_job`](05_optical_basis.py#L549) | 28339 |
| [`_ipa_box_quadrature`](05_optical_basis.py#L604) | 28394 |
| [`_ipa_active_cells`](05_optical_basis.py#L699) | 28489 |
| [`_ipa_subcells`](05_optical_basis.py#L800) | 28590 |

</details>

## Optical spectra from the band Hamiltonian

<details>
<summary>Definitions in 06_baseline.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandOpticalBaselineSolver`](06_baseline.py#L3) | 28635 |
| [`BandOpticalBaselineSolver.__init__`](06_baseline.py#L10) | 28642 |
| [`BandOpticalBaselineSolver.covariant_operators`](06_baseline.py#L54) | 28686 |
| [`BandOpticalBaselineSolver.neutral_fermi_level`](06_baseline.py#L88) | 28720 |
| [`BandOpticalBaselineSolver.energy`](06_baseline.py#L99) | 28731 |
| [`BandOpticalBaselineSolver.compute_velocities`](06_baseline.py#L103) | 28735 |
| [`BandOpticalBaselineSolver.kubo_greenwood`](06_baseline.py#L122) | 28754 |
| [`BandOpticalBaselineSolver.aversa_sipe`](06_baseline.py#L127) | 28759 |
| [`BandOpticalBaselineSolver.from_position_matrices`](06_baseline.py#L139) | 28771 |
| [`BandOpticalBaselineSolver.lossless_static`](06_baseline.py#L149) | 28781 |
| [`BandOpticalBaselineSolver.forward`](06_baseline.py#L161) | 28793 |
| [`BandOpticalBaselineSolver._integrate`](06_baseline.py#L351) | 28983 |

</details>

## Spectral mixing, screening and derivatives of the optical baseline

<details>
<summary>Definitions in 07_coupling_modes.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_gate`](07_coupling_modes.py#L13) | 29157 |
| [`_ipa_complex_inverse3`](07_coupling_modes.py#L17) | 29161 |
| [`_ipa_depolarization`](07_coupling_modes.py#L34) | 29178 |
| [`_transition_field`](07_coupling_modes.py#L56) | 29200 |
| [`_ipa_shape_rule`](07_coupling_modes.py#L108) | 29252 |
| [`_ipa_cloud_moment`](07_coupling_modes.py#L119) | 29263 |
| [`_ipa_cloud_field`](07_coupling_modes.py#L130) | 29274 |
| [`_ipa_site_pair_blocks`](07_coupling_modes.py#L166) | 29310 |
| [`_ipa_small_site_pairs`](07_coupling_modes.py#L199) | 29343 |
| [`_site_dipole_coefficients`](07_coupling_modes.py#L203) | 29347 |
| [`_ipa_site_field`](07_coupling_modes.py#L232) | 29376 |
| [`_ipa_feedback`](07_coupling_modes.py#L281) | 29425 |
| [`_ipa_pair_exchange`](07_coupling_modes.py#L312) | 29456 |
| [`_ipa_cloud_context`](07_coupling_modes.py#L335) | 29479 |
| [`_ipa_reciprocal_scale`](07_coupling_modes.py#L354) | 29498 |
| [`_ipa_mixing_rule`](07_coupling_modes.py#L390) | 29534 |
| [`_ipa_field_model`](07_coupling_modes.py#L397) | 29541 |
| [`_ipa_inverse_pullback`](07_coupling_modes.py#L412) | 29556 |
| [`_IPAReactionInverse`](07_coupling_modes.py#L424) | 29568 |
| [`_IPAReactionInverse.forward`](07_coupling_modes.py#L428) | 29572 |
| [`_IPAReactionInverse.setup_context`](07_coupling_modes.py#L432) | 29576 |
| [`_IPAReactionInverse.backward`](07_coupling_modes.py#L437) | 29581 |
| [`_IPAReactionInverse.jvp`](07_coupling_modes.py#L441) | 29585 |
| [`_ipa_reaction`](07_coupling_modes.py#L446) | 29590 |
| [`_ipa_screen_alpha`](07_coupling_modes.py#L455) | 29599 |
| [`_ipa_screen_shg`](07_coupling_modes.py#L462) | 29606 |
| [`_ipa_strength`](07_coupling_modes.py#L473) | 29617 |
| [`_ipa_amplitudes`](07_coupling_modes.py#L533) | 29677 |
| [`_ipa_status`](07_coupling_modes.py#L542) | 29686 |
| [`_population_training_view`](07_coupling_modes.py#L549) | 29693 |
| [`_requires_band_features`](07_coupling_modes.py#L563) | 29707 |
| [`_optical_population_source`](07_coupling_modes.py#L567) | 29711 |
| [`_live_population_source`](07_coupling_modes.py#L586) | 29730 |
| [`_optical_population_rule`](07_coupling_modes.py#L601) | 29745 |
| [`_BandOpticalRoute`](07_coupling_modes.py#L625) | 29769 |
| [`_BandOpticalRoute.active`](07_coupling_modes.py#L632) | 29776 |
| [`_inline_schedule`](07_coupling_modes.py#L636) | 29780 |
| [`_inline_route`](07_coupling_modes.py#L644) | 29788 |
| [`_inline_plain_blocks`](07_coupling_modes.py#L657) | 29801 |
| [`_inline_cotangent`](07_coupling_modes.py#L668) | 29812 |

</details>

## Differentiable band calculations and optical mixing

<details>
<summary>Definitions in 08_inline_bands.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_BandGradGate`](08_inline_bands.py#L3) | 29866 |
| [`_BandGradGate.forward`](08_inline_bands.py#L6) | 29869 |
| [`_BandGradGate.backward`](08_inline_bands.py#L12) | 29875 |
| [`_inline_torch_band`](08_inline_bands.py#L25) | 29888 |
| [`_inline_mlx_band`](08_inline_bands.py#L45) | 29908 |
| [`_inline_panels`](08_inline_bands.py#L59) | 29922 |
| [`_inline_packet`](08_inline_bands.py#L83) | 29946 |
| [`_inline_from_band`](08_inline_bands.py#L122) | 29985 |
| [`_optical_population_probes`](08_inline_bands.py#L186) | 30049 |
| [`_ipa_band_needed`](08_inline_bands.py#L226) | 30089 |
| [`_ipa_job`](08_inline_bands.py#L231) | 30094 |
| [`_mlx_ipa_row_replay`](08_inline_bands.py#L262) | 30125 |
| [`_ipa_row_data`](08_inline_bands.py#L289) | 30152 |
| [`_ipa_fuse`](08_inline_bands.py#L383) | 30246 |
| [`_ipa_blend`](08_inline_bands.py#L467) | 30330 |

</details>
