# Optical response and physical observables

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_electronic_prior.py`](01_electronic_prior.py) | 12671–13267 | Transition thresholds, electronic priors and continuum poles |
| [`02_residues.py`](02_residues.py) | 13268–13734 | Tensor residues, symmetry and ionic polarizability |
| [`03_causal_response.py`](03_causal_response.py) | 13735–14694 | Retarded kernels, frequency products and optical vertices |
| [`04_optical_kernel.py`](04_optical_kernel.py) | 14695–15273 | Linear response, excitons and second-harmonic generation |
| [`05_objectives.py`](05_objectives.py) | 15274–16356 | Spectral integration, line shapes and comparison of complex tensors |
| [`06_response_sockets.py`](06_response_sockets.py) | 16357–16662 | Optical, magnetic and electron–phonon interfaces |

## Transition thresholds, electronic priors and continuum poles

<details>
<summary>Definitions in 01_electronic_prior.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_gap_threshold_mode`](01_electronic_prior.py#L31) | 12701 |
| [`_gap_threshold`](01_electronic_prior.py#L40) | 12710 |
| [`_OpticalMLP`](01_electronic_prior.py#L47) | 12717 |
| [`_OpticalMLP.migrate_linear`](01_electronic_prior.py#L50) | 12720 |
| [`_OpticalMLP._load_from_state_dict`](01_electronic_prior.py#L62) | 12732 |
| [`_optical_mlp`](01_electronic_prior.py#L67) | 12737 |
| [`_vertical_parameter`](01_electronic_prior.py#L78) | 12748 |
| [`_ordered_vertical`](01_electronic_prior.py#L93) | 12763 |
| [`_ordered_transition_axis`](01_electronic_prior.py#L99) | 12769 |
| [`_ipa_energy_axes`](01_electronic_prior.py#L118) | 12788 |
| [`_referenced_energies`](01_electronic_prior.py#L142) | 12812 |
| [`_electronic_references`](01_electronic_prior.py#L199) | 12869 |
| [`UnifiedElectronicPrior`](01_electronic_prior.py#L252) | 12922 |
| [`UnifiedElectronicPrior.__init__`](01_electronic_prior.py#L257) | 12927 |
| [`UnifiedElectronicPrior.set_calibration`](01_electronic_prior.py#L290) | 12960 |
| [`UnifiedElectronicPrior.migrate_legacy`](01_electronic_prior.py#L299) | 12969 |
| [`UnifiedElectronicPrior._migrate_transitions`](01_electronic_prior.py#L312) | 12982 |
| [`UnifiedElectronicPrior._load_from_state_dict`](01_electronic_prior.py#L326) | 12996 |
| [`UnifiedElectronicPrior.forward`](01_electronic_prior.py#L343) | 13013 |
| [`UnifiedElectronicPrior.anchor_loss`](01_electronic_prior.py#L371) | 13041 |
| [`ScaleInvariantPoleBank`](01_electronic_prior.py#L393) | 13063 |
| [`ScaleInvariantPoleBank.__init__`](01_electronic_prior.py#L407) | 13077 |
| [`ScaleInvariantPoleBank.geometry`](01_electronic_prior.py#L418) | 13088 |
| [`ScaleInvariantPoleBank.geometry_and_dc`](01_electronic_prior.py#L422) | 13092 |
| [`ScaleInvariantPoleBank.kernel`](01_electronic_prior.py#L433) | 13103 |
| [`ScaleInvariantPoleBank.dc_weight`](01_electronic_prior.py#L445) | 13115 |
| [`UniversalRank2Residue`](01_electronic_prior.py#L451) | 13121 |
| [`UniversalRank2Residue.__init__`](01_electronic_prior.py#L462) | 13132 |
| [`UniversalRank2Residue.forward`](01_electronic_prior.py#L482) | 13152 |
| [`_symmetrize_rank3`](01_electronic_prior.py#L499) | 13169 |
| [`_shg_polar_traces`](01_electronic_prior.py#L509) | 13179 |
| [`_shg_radial_multiplets`](01_electronic_prior.py#L530) | 13200 |

</details>

## Tensor residues, symmetry and ionic polarizability

<details>
<summary>Definitions in 02_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_local_frame`](02_residues.py#L3) | 13270 |
| [`_shg_exterior_indices`](02_residues.py#L18) | 13285 |
| [`_shg_bond_coordinates`](02_residues.py#L23) | 13290 |
| [`_shg_bond_response`](02_residues.py#L37) | 13304 |
| [`UniversalRank3Residue`](02_residues.py#L76) | 13343 |
| [`UniversalRank3Residue.__init__`](02_residues.py#L90) | 13357 |
| [`UniversalRank3Residue._load_from_state_dict`](02_residues.py#L122) | 13389 |
| [`UniversalRank3Residue.forward`](02_residues.py#L137) | 13404 |
| [`_optical_multiply`](02_residues.py#L188) | 13455 |
| [`_ionic_rotation_projector`](02_residues.py#L194) | 13461 |
| [`_ionic_internal_gram`](02_residues.py#L232) | 13499 |
| [`IonicPolarizabilityHead`](02_residues.py#L263) | 13530 |
| [`IonicPolarizabilityHead.__init__`](02_residues.py#L284) | 13551 |
| [`IonicPolarizabilityHead._load_from_state_dict`](02_residues.py#L305) | 13572 |
| [`IonicPolarizabilityHead.forward`](02_residues.py#L311) | 13578 |
| [`_sheet_binding_density`](02_residues.py#L346) | 13613 |
| [`SheetBindingHead`](02_residues.py#L351) | 13618 |
| [`SheetBindingHead.__init__`](02_residues.py#L359) | 13626 |
| [`SheetBindingHead.forward`](02_residues.py#L367) | 13634 |
| [`_averaged_sqrt_edge`](02_residues.py#L375) | 13642 |
| [`_interband_coefficients`](02_residues.py#L390) | 13657 |
| [`_electronic_moment`](02_residues.py#L416) | 13683 |
| [`_oscillator_factor`](02_residues.py#L422) | 13689 |
| [`_electron_capacity`](02_residues.py#L461) | 13728 |

</details>

## Retarded kernels, frequency products and optical vertices

<details>
<summary>Definitions in 03_causal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_retarded_threshold`](03_causal_response.py#L3) | 13737 |
| [`_causal_interband_kernel`](03_causal_response.py#L29) | 13763 |
| [`_linear_eta`](03_causal_response.py#L58) | 13792 |
| [`_shg_pump_eta`](03_causal_response.py#L62) | 13796 |
| [`_retarded_eta`](03_causal_response.py#L66) | 13800 |
| [`_observation_gain`](03_causal_response.py#L76) | 13810 |
| [`_SHGSampling`](03_causal_response.py#L84) | 13818 |
| [`_SHGSampling.pose`](03_causal_response.py#L101) | 13835 |
| [`_SHGSampling._factor`](03_causal_response.py#L104) | 13838 |
| [`_SHGSampling.resolve`](03_causal_response.py#L115) | 13849 |
| [`_SHGSampling.digest`](03_causal_response.py#L122) | 13856 |
| [`_SHGSampling.write`](03_causal_response.py#L128) | 13862 |
| [`_SHGSampling.read`](03_causal_response.py#L143) | 13877 |
| [`_sampled_shg_spectrum`](03_causal_response.py#L155) | 13889 |
| [`shg_observation`](03_causal_response.py#L172) | 13906 |
| [`_bse_reference`](03_causal_response.py#L192) | 13926 |
| [`_bse_frames`](03_causal_response.py#L199) | 13933 |
| [`_bse_resonant_grid`](03_causal_response.py#L208) | 13942 |
| [`_bse_eta`](03_causal_response.py#L225) | 13959 |
| [`_bse_observation_width`](03_causal_response.py#L232) | 13966 |
| [`_bse_observed_kernel`](03_causal_response.py#L250) | 13984 |
| [`_exciton_channel`](03_causal_response.py#L259) | 13993 |
| [`_bse_witness`](03_causal_response.py#L314) | 14048 |
| [`_bse_width_estimate`](03_causal_response.py#L347) | 14081 |
| [`_bse_training_width`](03_causal_response.py#L359) | 14093 |
| [`_resonant_nodes`](03_causal_response.py#L409) | 14143 |
| [`_resonant_projection`](03_causal_response.py#L418) | 14152 |
| [`_shg_frequency_products`](03_causal_response.py#L481) | 14215 |
| [`_shg_retarded_width`](03_causal_response.py#L541) | 14275 |
| [`_linear_retarded_width`](03_causal_response.py#L545) | 14279 |
| [`_retarded_width`](03_causal_response.py#L549) | 14283 |
| [`_linear_observation_views`](03_causal_response.py#L567) | 14301 |
| [`_static_label_response`](03_causal_response.py#L620) | 14354 |
| [`_shg_pole_response`](03_causal_response.py#L629) | 14363 |
| [`_shg_sensor_view`](03_causal_response.py#L649) | 14383 |
| [`_shg_gap_scale`](03_causal_response.py#L661) | 14395 |
| [`_retarded_drude`](03_causal_response.py#L668) | 14402 |
| [`_bse_residues`](03_causal_response.py#L692) | 14426 |
| [`_site_population`](03_causal_response.py#L702) | 14436 |
| [`_band_edge_projection`](03_causal_response.py#L720) | 14454 |
| [`_neutral_shell_table`](03_causal_response.py#L739) | 14473 |
| [`_optical_quintic`](03_causal_response.py#L765) | 14499 |
| [`_shell_environment`](03_causal_response.py#L781) | 14515 |
| [`_optical_contact`](03_causal_response.py#L812) | 14546 |
| [`_optical_attention`](03_causal_response.py#L825) | 14559 |
| [`_inline_pool`](03_causal_response.py#L846) | 14580 |
| [`_inline_offsets`](03_causal_response.py#L856) | 14590 |
| [`_inline_congruence`](03_causal_response.py#L867) | 14601 |
| [`_inline_ladder`](03_causal_response.py#L881) | 14615 |
| [`_ipa_material_field`](03_causal_response.py#L887) | 14621 |
| [`_ipa_modal_vertices`](03_causal_response.py#L911) | 14645 |
| [`_ipa_modal_static`](03_causal_response.py#L926) | 14660 |
| [`_ipa_material_screen`](03_causal_response.py#L934) | 14668 |
| [`_matching_linear_grids`](03_causal_response.py#L957) | 14691 |

</details>

## Linear response, excitons and second-harmonic generation

<details>
<summary>Definitions in 04_optical_kernel.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`UniversalOpticalKernel`](04_optical_kernel.py#L3) | 14697 |
| [`UniversalOpticalKernel.__init__`](04_optical_kernel.py#L13) | 14707 |
| [`UniversalOpticalKernel.set_ipa_mode`](04_optical_kernel.py#L105) | 14799 |
| [`UniversalOpticalKernel._local_state`](04_optical_kernel.py#L111) | 14805 |
| [`UniversalOpticalKernel.pool`](04_optical_kernel.py#L120) | 14814 |
| [`UniversalOpticalKernel._pool_local`](04_optical_kernel.py#L123) | 14817 |
| [`UniversalOpticalKernel._upgrade_legacy_state`](04_optical_kernel.py#L136) | 14830 |
| [`UniversalOpticalKernel._load_from_state_dict`](04_optical_kernel.py#L216) | 14910 |
| [`UniversalOpticalKernel.ionic_alpha`](04_optical_kernel.py#L228) | 14922 |
| [`UniversalOpticalKernel.project_increment`](04_optical_kernel.py#L233) | 14927 |
| [`UniversalOpticalKernel.components`](04_optical_kernel.py#L249) | 14943 |
| [`UniversalOpticalKernel.project`](04_optical_kernel.py#L300) | 14994 |
| [`UniversalOpticalKernel.project_spectrum`](04_optical_kernel.py#L317) | 15011 |
| [`UniversalOpticalKernel.shg_spectra`](04_optical_kernel.py#L340) | 15034 |
| [`UniversalOpticalKernel.linear_observations`](04_optical_kernel.py#L348) | 15042 |
| [`UniversalOpticalKernel.linear_spectra`](04_optical_kernel.py#L374) | 15068 |
| [`UniversalOpticalKernel.spectrum`](04_optical_kernel.py#L387) | 15081 |
| [`UniversalOpticalKernel._ipa_rows`](04_optical_kernel.py#L546) | 15240 |
| [`UniversalOpticalKernel.static_alpha`](04_optical_kernel.py#L552) | 15246 |

</details>

## Spectral integration, line shapes and comparison of complex tensors

<details>
<summary>Definitions in 05_objectives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_frequency_weights`](05_objectives.py#L11) | 15284 |
| [`_resolved_optical_dc`](05_objectives.py#L16) | 15289 |
| [`_shg_observed_symmetric`](05_objectives.py#L29) | 15302 |
| [`_observed_dc_shg`](05_objectives.py#L39) | 15312 |
| [`_finite_window_kk`](05_objectives.py#L58) | 15331 |
| [`_complex_tensor_direction`](05_objectives.py#L92) | 15365 |
| [`_absorption_shape`](05_objectives.py#L117) | 15390 |
| [`_coherent_resolution`](05_objectives.py#L154) | 15427 |
| [`_coherent_tensor_error`](05_objectives.py#L166) | 15439 |
| [`_spectral_window_probes`](05_objectives.py#L185) | 15458 |
| [`_observed_imaginary_axis`](05_objectives.py#L216) | 15489 |
| [`_spectral_anchors`](05_objectives.py#L249) | 15522 |
| [`_spectral_window_packet`](05_objectives.py#L367) | 15640 |
| [`_physical_window_weights`](05_objectives.py#L413) | 15686 |
| [`_spectral_measure`](05_objectives.py#L445) | 15718 |
| [`_complex_log_coordinates`](05_objectives.py#L453) | 15726 |
| [`_coherent_power`](05_objectives.py#L462) | 15735 |
| [`_interval_peak_center`](05_objectives.py#L475) | 15748 |
| [`_shg_sector_basis`](05_objectives.py#L523) | 15796 |
| [`_shg_sector_view`](05_objectives.py#L545) | 15818 |
| [`_spectral_terms`](05_objectives.py#L551) | 15824 |
| [`_spectral_mass_quantile`](05_objectives.py#L678) | 15951 |
| [`_spectral_interval_scale`](05_objectives.py#L707) | 15980 |
| [`_spectral_chord_quantile`](05_objectives.py#L751) | 16024 |
| [`_spectral_objective_inputs`](05_objectives.py#L803) | 16076 |
| [`_mlx_spectral_program`](05_objectives.py#L903) | 16176 |
| [`_MLXSpectralPullback`](05_objectives.py#L914) | 16187 |
| [`_MLXSpectralPullback.forward`](05_objectives.py#L916) | 16189 |
| [`_MLXSpectralPullback.backward`](05_objectives.py#L924) | 16197 |
| [`_mlx_spectral_objective`](05_objectives.py#L928) | 16201 |
| [`_tensor_resolution`](05_objectives.py#L955) | 16228 |
| [`universal_spectral_loss`](05_objectives.py#L994) | 16267 |
| [`UniversalSpectralObjective`](05_objectives.py#L1062) | 16335 |
| [`UniversalSpectralObjective.__init__`](05_objectives.py#L1065) | 16338 |
| [`UniversalSpectralObjective.forward`](05_objectives.py#L1076) | 16349 |

</details>

## Optical, magnetic and electron–phonon interfaces

<details>
<summary>Definitions in 06_response_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`LinearOpticsRPASocket`](06_response_sockets.py#L3) | 16359 |
| [`LinearOpticsRPASocket.__init__`](06_response_sockets.py#L8) | 16364 |
| [`LinearOpticsRPASocket.energy`](06_response_sockets.py#L56) | 16412 |
| [`ExcitonBSESocket`](06_response_sockets.py#L74) | 16430 |
| [`ExcitonBSESocket.__init__`](06_response_sockets.py#L79) | 16435 |
| [`ExcitonBSESocket.energy`](06_response_sockets.py#L88) | 16444 |
| [`NonlinearSHGSocket`](06_response_sockets.py#L107) | 16463 |
| [`NonlinearSHGSocket.__init__`](06_response_sockets.py#L112) | 16468 |
| [`NonlinearSHGSocket.energy`](06_response_sockets.py#L126) | 16482 |
| [`SpinHamiltonianSocket`](06_response_sockets.py#L135) | 16491 |
| [`SpinHamiltonianSocket.__init__`](06_response_sockets.py#L140) | 16496 |
| [`SpinHamiltonianSocket.available`](06_response_sockets.py#L158) | 16514 |
| [`SpinHamiltonianSocket.energy`](06_response_sockets.py#L161) | 16517 |
| [`ElectronPhononSocket`](06_response_sockets.py#L184) | 16540 |
| [`ElectronPhononSocket.__init__`](06_response_sockets.py#L190) | 16546 |
| [`ElectronPhononSocket._load_from_state_dict`](06_response_sockets.py#L256) | 16612 |
| [`ElectronPhononSocket.forward`](06_response_sockets.py#L280) | 16636 |
| [`ElectronPhononSocket.energy`](06_response_sockets.py#L302) | 16658 |

</details>
