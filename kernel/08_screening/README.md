# Screening and the optical baseline

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_local_fields.py`](01_local_fields.py) | 25108–25545 | Local charge distributions and orbital mixing |
| [`02_interaction_metrics.py`](02_interaction_metrics.py) | 25546–26187 | Cell integrals, multipoles and screened interaction metrics |
| [`03_electron_hole_pairs.py`](03_electron_hole_pairs.py) | 26188–26794 | Screened pair operators and electron–hole transitions |
| [`04_excitons.py`](04_excitons.py) | 26795–27543 | Variational excitations, spectral weights and retarded response |
| [`05_optical_basis.py`](05_optical_basis.py) | 27544–28385 | Basis compilation, optical packets and integration cells |
| [`06_baseline.py`](06_baseline.py) | 28386–28897 | Optical spectra from the band Hamiltonian |
| [`07_coupling_modes.py`](07_coupling_modes.py) | 28898–29616 | Spectral mixing, screening and derivatives of the optical baseline |
| [`08_inline_bands.py`](08_inline_bands.py) | 29617–30228 | Differentiable band calculations and optical mixing |

## Local charge distributions and orbital mixing

<details>
<summary>Definitions in 01_local_fields.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_local_clouds`](01_local_fields.py#L3) | 25110 |
| [`_orbital_open_blocks`](01_local_fields.py#L36) | 25143 |
| [`_orbital_local_harmonic`](01_local_fields.py#L100) | 25207 |
| [`_orbital_local_transfer`](01_local_fields.py#L124) | 25231 |
| [`_orbital_transfer`](01_local_fields.py#L200) | 25307 |
| [`_orbital_cell_faces`](01_local_fields.py#L315) | 25422 |
| [`_ipa_simplex_volume`](01_local_fields.py#L358) | 25465 |
| [`_orbital_cell_quadrature`](01_local_fields.py#L365) | 25472 |
| [`_orbital_mixing`](01_local_fields.py#L418) | 25525 |

</details>

## Cell integrals, multipoles and screened interaction metrics

<details>
<summary>Definitions in 02_interaction_metrics.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_PairCellGalerkin`](02_interaction_metrics.py#L3) | 25548 |
| [`_PairCellGalerkin.indicators`](02_interaction_metrics.py#L25) | 25570 |
| [`_PairCellGalerkin.build`](02_interaction_metrics.py#L37) | 25582 |
| [`_PairCellGalerkin.restrict`](02_interaction_metrics.py#L97) | 25642 |
| [`_PairCellGalerkin.prolong`](02_interaction_metrics.py#L112) | 25657 |
| [`_orbital_direct`](02_interaction_metrics.py#L122) | 25667 |
| [`_open_multipole_metric`](02_interaction_metrics.py#L189) | 25734 |
| [`_crystal_multipole_metric`](02_interaction_metrics.py#L246) | 25791 |
| [`_neutral_multipole_metric`](02_interaction_metrics.py#L374) | 25919 |
| [`_transition_exchange`](02_interaction_metrics.py#L398) | 25943 |
| [`_open_exchange_action`](02_interaction_metrics.py#L457) | 26002 |
| [`_OpticalResolventMonitor`](02_interaction_metrics.py#L500) | 26045 |
| [`_OpticalResolventMonitor.__init__`](02_interaction_metrics.py#L509) | 26054 |
| [`_OpticalResolventMonitor.advance`](02_interaction_metrics.py#L517) | 26062 |
| [`_orbital_probes`](02_interaction_metrics.py#L532) | 26077 |
| [`_real_dipole_dyad`](02_interaction_metrics.py#L542) | 26087 |
| [`_orbital_krylov`](02_interaction_metrics.py#L553) | 26098 |

</details>

## Screened pair operators and electron–hole transitions

<details>
<summary>Definitions in 03_electron_hole_pairs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ScreenedPairOperator`](03_electron_hole_pairs.py#L4) | 26191 |
| [`ScreenedPairOperator.check`](03_electron_hole_pairs.py#L27) | 26214 |
| [`ScreenedPairOperator.digest`](03_electron_hole_pairs.py#L48) | 26235 |
| [`ScreenedPairOperator.write`](03_electron_hole_pairs.py#L58) | 26245 |
| [`ScreenedPairOperator.read`](03_electron_hole_pairs.py#L69) | 26256 |
| [`ScreenedPairOperator.response`](03_electron_hole_pairs.py#L82) | 26269 |
| [`_orbital_screening_source`](03_electron_hole_pairs.py#L111) | 26298 |
| [`_pair_bare_alpha`](03_electron_hole_pairs.py#L120) | 26307 |
| [`_orbital_screening_check`](03_electron_hole_pairs.py#L127) | 26314 |
| [`_orbital_passive_edge`](03_electron_hole_pairs.py#L151) | 26338 |
| [`_orbital_edges`](03_electron_hole_pairs.py#L155) | 26342 |
| [`_orbital_dressed_response`](03_electron_hole_pairs.py#L174) | 26361 |
| [`ElectronHoleTransitions`](03_electron_hole_pairs.py#L205) | 26392 |
| [`ElectronHoleTransitions.__reduce_ex__`](03_electron_hole_pairs.py#L227) | 26414 |
| [`ElectronHoleTransitions.from_orbitals`](03_electron_hole_pairs.py#L236) | 26423 |
| [`ElectronHoleTransitions.from_dipoles`](03_electron_hole_pairs.py#L368) | 26555 |
| [`ElectronHoleTransitions.verify`](03_electron_hole_pairs.py#L391) | 26578 |
| [`ElectronHoleTransitions.digest`](03_electron_hole_pairs.py#L408) | 26595 |
| [`ElectronHoleTransitions.write`](03_electron_hole_pairs.py#L414) | 26601 |
| [`ElectronHoleTransitions.read`](03_electron_hole_pairs.py#L431) | 26618 |
| [`ElectronHoleTransitions.oscillator_metric`](03_electron_hole_pairs.py#L436) | 26623 |
| [`ElectronHoleTransitions._decode`](03_electron_hole_pairs.py#L442) | 26629 |
| [`ElectronHoleTransitions.moments`](03_electron_hole_pairs.py#L458) | 26645 |
| [`_eh_radial_screening`](03_electron_hole_pairs.py#L525) | 26712 |
| [`_eh_variational_scale`](03_electron_hole_pairs.py#L593) | 26780 |

</details>

## Variational excitations, spectral weights and retarded response

<details>
<summary>Definitions in 04_excitons.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_eh_read_variational`](04_excitons.py#L4) | 26798 |
| [`_eh_variational_reference`](04_excitons.py#L13) | 26807 |
| [`_eh_conditioned_energies`](04_excitons.py#L48) | 26842 |
| [`_eh_forward_scattering`](04_excitons.py#L97) | 26891 |
| [`_eh_strength`](04_excitons.py#L110) | 26904 |
| [`_eh_contract`](04_excitons.py#L132) | 26926 |
| [`_eh_spectra`](04_excitons.py#L171) | 26965 |
| [`_eh_override`](04_excitons.py#L182) | 26976 |
| [`_dyad_grid`](04_excitons.py#L313) | 27107 |
| [`_dyad_deposit`](04_excitons.py#L329) | 27123 |
| [`_retarded_stencil`](04_excitons.py#L343) | 27137 |
| [`_retarded_deposit`](04_excitons.py#L379) | 27173 |
| [`_retarded_wing`](04_excitons.py#L410) | 27204 |
| [`_retarded_linear`](04_excitons.py#L468) | 27262 |
| [`_retarded_extra`](04_excitons.py#L480) | 27274 |
| [`_lagrange_denominator`](04_excitons.py#L495) | 27289 |
| [`_lagrange_numerator`](04_excitons.py#L504) | 27298 |
| [`_odd_origin_stencil`](04_excitons.py#L513) | 27307 |
| [`_retarded_odd`](04_excitons.py#L536) | 27330 |
| [`_odd_deposit`](04_excitons.py#L580) | 27374 |
| [`_retarded_loops`](04_excitons.py#L609) | 27403 |
| [`_retarded_confluent`](04_excitons.py#L628) | 27422 |
| [`_quantized_multiplet`](04_excitons.py#L639) | 27433 |
| [`_multiplet_limits`](04_excitons.py#L675) | 27469 |
| [`_multiplet_signature`](04_excitons.py#L685) | 27479 |
| [`_multiplet_data_seal`](04_excitons.py#L700) | 27494 |
| [`_index_multiplet`](04_excitons.py#L709) | 27503 |

</details>

## Basis compilation, optical packets and integration cells

<details>
<summary>Definitions in 05_optical_basis.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`compile_optical_basis`](05_optical_basis.py#L3) | 27546 |
| [`_indexed_multiplet`](05_optical_basis.py#L14) | 27557 |
| [`_multiplet_frame`](05_optical_basis.py#L53) | 27596 |
| [`_multiplet_dc`](05_optical_basis.py#L69) | 27612 |
| [`_multiplet_origin`](05_optical_basis.py#L78) | 27621 |
| [`_complete_multiplet`](05_optical_basis.py#L86) | 27629 |
| [`_multiplet_job`](05_optical_basis.py#L91) | 27634 |
| [`_multiplet_raw`](05_optical_basis.py#L121) | 27664 |
| [`_photon_slot`](05_optical_basis.py#L131) | 27674 |
| [`_multiplet_batch`](05_optical_basis.py#L141) | 27684 |
| [`_multiplet_reduced`](05_optical_basis.py#L197) | 27740 |
| [`_multiplet_linear`](05_optical_basis.py#L232) | 27775 |
| [`_multiplet_rpa`](05_optical_basis.py#L250) | 27793 |
| [`_multiplet_shg`](05_optical_basis.py#L256) | 27799 |
| [`_optical_krylov_packets`](05_optical_basis.py#L273) | 27816 |
| [`_optical_stieltjes`](05_optical_basis.py#L325) | 27868 |
| [`_optical_stieltjes_view`](05_optical_basis.py#L367) | 27910 |
| [`_optical_packet_job`](05_optical_basis.py#L375) | 27918 |
| [`_packet_linear`](05_optical_basis.py#L410) | 27953 |
| [`_packet_kernel`](05_optical_basis.py#L437) | 27980 |
| [`_packet_rpa`](05_optical_basis.py#L446) | 27989 |
| [`_packet_select`](05_optical_basis.py#L457) | 28000 |
| [`_packet_shg`](05_optical_basis.py#L463) | 28006 |
| [`_observed_photon_grid`](05_optical_basis.py#L518) | 28061 |
| [`_request_photon_grids`](05_optical_basis.py#L542) | 28085 |
| [`_ipa_cached_job`](05_optical_basis.py#L549) | 28092 |
| [`_ipa_box_quadrature`](05_optical_basis.py#L604) | 28147 |
| [`_ipa_active_cells`](05_optical_basis.py#L699) | 28242 |
| [`_ipa_subcells`](05_optical_basis.py#L800) | 28343 |

</details>

## Optical spectra from the band Hamiltonian

<details>
<summary>Definitions in 06_baseline.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BandOpticalBaselineSolver`](06_baseline.py#L3) | 28388 |
| [`BandOpticalBaselineSolver.__init__`](06_baseline.py#L10) | 28395 |
| [`BandOpticalBaselineSolver.covariant_operators`](06_baseline.py#L54) | 28439 |
| [`BandOpticalBaselineSolver.neutral_fermi_level`](06_baseline.py#L88) | 28473 |
| [`BandOpticalBaselineSolver.energy`](06_baseline.py#L99) | 28484 |
| [`BandOpticalBaselineSolver.compute_velocities`](06_baseline.py#L103) | 28488 |
| [`BandOpticalBaselineSolver.kubo_greenwood`](06_baseline.py#L122) | 28507 |
| [`BandOpticalBaselineSolver.aversa_sipe`](06_baseline.py#L127) | 28512 |
| [`BandOpticalBaselineSolver.from_position_matrices`](06_baseline.py#L139) | 28524 |
| [`BandOpticalBaselineSolver.lossless_static`](06_baseline.py#L149) | 28534 |
| [`BandOpticalBaselineSolver.forward`](06_baseline.py#L161) | 28546 |
| [`BandOpticalBaselineSolver._integrate`](06_baseline.py#L351) | 28736 |

</details>

## Spectral mixing, screening and derivatives of the optical baseline

<details>
<summary>Definitions in 07_coupling_modes.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_ipa_gate`](07_coupling_modes.py#L13) | 28910 |
| [`_ipa_complex_inverse3`](07_coupling_modes.py#L17) | 28914 |
| [`_ipa_depolarization`](07_coupling_modes.py#L34) | 28931 |
| [`_transition_field`](07_coupling_modes.py#L56) | 28953 |
| [`_ipa_shape_rule`](07_coupling_modes.py#L108) | 29005 |
| [`_ipa_cloud_moment`](07_coupling_modes.py#L119) | 29016 |
| [`_ipa_cloud_field`](07_coupling_modes.py#L130) | 29027 |
| [`_ipa_site_pair_blocks`](07_coupling_modes.py#L166) | 29063 |
| [`_ipa_small_site_pairs`](07_coupling_modes.py#L199) | 29096 |
| [`_site_dipole_coefficients`](07_coupling_modes.py#L203) | 29100 |
| [`_ipa_site_field`](07_coupling_modes.py#L232) | 29129 |
| [`_ipa_feedback`](07_coupling_modes.py#L281) | 29178 |
| [`_ipa_pair_exchange`](07_coupling_modes.py#L312) | 29209 |
| [`_ipa_cloud_context`](07_coupling_modes.py#L335) | 29232 |
| [`_ipa_reciprocal_scale`](07_coupling_modes.py#L354) | 29251 |
| [`_ipa_mixing_rule`](07_coupling_modes.py#L390) | 29287 |
| [`_ipa_field_model`](07_coupling_modes.py#L397) | 29294 |
| [`_ipa_inverse_pullback`](07_coupling_modes.py#L412) | 29309 |
| [`_IPAReactionInverse`](07_coupling_modes.py#L424) | 29321 |
| [`_IPAReactionInverse.forward`](07_coupling_modes.py#L428) | 29325 |
| [`_IPAReactionInverse.setup_context`](07_coupling_modes.py#L432) | 29329 |
| [`_IPAReactionInverse.backward`](07_coupling_modes.py#L437) | 29334 |
| [`_IPAReactionInverse.jvp`](07_coupling_modes.py#L441) | 29338 |
| [`_ipa_reaction`](07_coupling_modes.py#L446) | 29343 |
| [`_ipa_screen_alpha`](07_coupling_modes.py#L455) | 29352 |
| [`_ipa_screen_shg`](07_coupling_modes.py#L462) | 29359 |
| [`_ipa_strength`](07_coupling_modes.py#L473) | 29370 |
| [`_ipa_amplitudes`](07_coupling_modes.py#L533) | 29430 |
| [`_ipa_status`](07_coupling_modes.py#L542) | 29439 |
| [`_population_training_view`](07_coupling_modes.py#L549) | 29446 |
| [`_requires_band_features`](07_coupling_modes.py#L563) | 29460 |
| [`_optical_population_source`](07_coupling_modes.py#L567) | 29464 |
| [`_live_population_source`](07_coupling_modes.py#L586) | 29483 |
| [`_optical_population_rule`](07_coupling_modes.py#L601) | 29498 |
| [`_BandOpticalRoute`](07_coupling_modes.py#L625) | 29522 |
| [`_BandOpticalRoute.active`](07_coupling_modes.py#L632) | 29529 |
| [`_inline_schedule`](07_coupling_modes.py#L636) | 29533 |
| [`_inline_route`](07_coupling_modes.py#L644) | 29541 |
| [`_inline_plain_blocks`](07_coupling_modes.py#L657) | 29554 |
| [`_inline_cotangent`](07_coupling_modes.py#L668) | 29565 |

</details>

## Differentiable band calculations and optical mixing

<details>
<summary>Definitions in 08_inline_bands.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_BandGradGate`](08_inline_bands.py#L3) | 29619 |
| [`_BandGradGate.forward`](08_inline_bands.py#L6) | 29622 |
| [`_BandGradGate.backward`](08_inline_bands.py#L12) | 29628 |
| [`_inline_torch_band`](08_inline_bands.py#L25) | 29641 |
| [`_inline_mlx_band`](08_inline_bands.py#L45) | 29661 |
| [`_inline_panels`](08_inline_bands.py#L59) | 29675 |
| [`_inline_packet`](08_inline_bands.py#L83) | 29699 |
| [`_inline_from_band`](08_inline_bands.py#L122) | 29738 |
| [`_optical_population_probes`](08_inline_bands.py#L186) | 29802 |
| [`_ipa_band_needed`](08_inline_bands.py#L226) | 29842 |
| [`_ipa_job`](08_inline_bands.py#L231) | 29847 |
| [`_mlx_ipa_row_replay`](08_inline_bands.py#L262) | 29878 |
| [`_ipa_row_data`](08_inline_bands.py#L289) | 29905 |
| [`_ipa_fuse`](08_inline_bands.py#L383) | 29999 |
| [`_ipa_blend`](08_inline_bands.py#L467) | 30083 |

</details>
