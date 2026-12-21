# Optical response and physical observables

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_electronic_prior.py`](01_electronic_prior.py) | 12550–13146 | Transition thresholds, electronic priors and continuum poles |
| [`02_residues.py`](02_residues.py) | 13147–13589 | Tensor residues, symmetry and ionic polarizability |
| [`03_causal_response.py`](03_causal_response.py) | 13590–14481 | Retarded kernels, frequency products and optical vertices |
| [`04_optical_kernel.py`](04_optical_kernel.py) | 14482–15062 | Linear response, excitons and second-harmonic generation |
| [`05_objectives.py`](05_objectives.py) | 15063–16145 | Spectral integration, line shapes and comparison of complex tensors |
| [`06_response_sockets.py`](06_response_sockets.py) | 16146–16449 | Optical, magnetic and electron–phonon interfaces |

## Transition thresholds, electronic priors and continuum poles

<details>
<summary>Definitions in 01_electronic_prior.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_gap_threshold_mode`](01_electronic_prior.py#L31) | 12580 |
| [`_gap_threshold`](01_electronic_prior.py#L40) | 12589 |
| [`_OpticalMLP`](01_electronic_prior.py#L47) | 12596 |
| [`_OpticalMLP.migrate_linear`](01_electronic_prior.py#L50) | 12599 |
| [`_OpticalMLP._load_from_state_dict`](01_electronic_prior.py#L62) | 12611 |
| [`_optical_mlp`](01_electronic_prior.py#L67) | 12616 |
| [`_vertical_parameter`](01_electronic_prior.py#L78) | 12627 |
| [`_ordered_vertical`](01_electronic_prior.py#L93) | 12642 |
| [`_ordered_transition_axis`](01_electronic_prior.py#L99) | 12648 |
| [`_ipa_energy_axes`](01_electronic_prior.py#L118) | 12667 |
| [`_referenced_energies`](01_electronic_prior.py#L142) | 12691 |
| [`_electronic_references`](01_electronic_prior.py#L199) | 12748 |
| [`UnifiedElectronicPrior`](01_electronic_prior.py#L252) | 12801 |
| [`UnifiedElectronicPrior.__init__`](01_electronic_prior.py#L257) | 12806 |
| [`UnifiedElectronicPrior.set_calibration`](01_electronic_prior.py#L290) | 12839 |
| [`UnifiedElectronicPrior.migrate_legacy`](01_electronic_prior.py#L299) | 12848 |
| [`UnifiedElectronicPrior._migrate_transitions`](01_electronic_prior.py#L312) | 12861 |
| [`UnifiedElectronicPrior._load_from_state_dict`](01_electronic_prior.py#L326) | 12875 |
| [`UnifiedElectronicPrior.forward`](01_electronic_prior.py#L343) | 12892 |
| [`UnifiedElectronicPrior.anchor_loss`](01_electronic_prior.py#L371) | 12920 |
| [`ScaleInvariantPoleBank`](01_electronic_prior.py#L393) | 12942 |
| [`ScaleInvariantPoleBank.__init__`](01_electronic_prior.py#L407) | 12956 |
| [`ScaleInvariantPoleBank.geometry`](01_electronic_prior.py#L418) | 12967 |
| [`ScaleInvariantPoleBank.geometry_and_dc`](01_electronic_prior.py#L422) | 12971 |
| [`ScaleInvariantPoleBank.kernel`](01_electronic_prior.py#L433) | 12982 |
| [`ScaleInvariantPoleBank.dc_weight`](01_electronic_prior.py#L445) | 12994 |
| [`UniversalRank2Residue`](01_electronic_prior.py#L451) | 13000 |
| [`UniversalRank2Residue.__init__`](01_electronic_prior.py#L462) | 13011 |
| [`UniversalRank2Residue.forward`](01_electronic_prior.py#L482) | 13031 |
| [`_symmetrize_rank3`](01_electronic_prior.py#L499) | 13048 |
| [`_shg_polar_traces`](01_electronic_prior.py#L509) | 13058 |
| [`_shg_radial_multiplets`](01_electronic_prior.py#L530) | 13079 |

</details>

## Tensor residues, symmetry and ionic polarizability

<details>
<summary>Definitions in 02_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_local_frame`](02_residues.py#L3) | 13149 |
| [`_shg_exterior_indices`](02_residues.py#L18) | 13164 |
| [`_shg_bond_coordinates`](02_residues.py#L23) | 13169 |
| [`_shg_bond_response`](02_residues.py#L37) | 13183 |
| [`UniversalRank3Residue`](02_residues.py#L76) | 13222 |
| [`UniversalRank3Residue.__init__`](02_residues.py#L90) | 13236 |
| [`UniversalRank3Residue._load_from_state_dict`](02_residues.py#L122) | 13268 |
| [`UniversalRank3Residue.forward`](02_residues.py#L137) | 13283 |
| [`_optical_multiply`](02_residues.py#L188) | 13334 |
| [`_ionic_rotation_projector`](02_residues.py#L194) | 13340 |
| [`_ionic_internal_gram`](02_residues.py#L232) | 13378 |
| [`IonicPolarizabilityHead`](02_residues.py#L263) | 13409 |
| [`IonicPolarizabilityHead.__init__`](02_residues.py#L284) | 13430 |
| [`IonicPolarizabilityHead._load_from_state_dict`](02_residues.py#L305) | 13451 |
| [`IonicPolarizabilityHead.forward`](02_residues.py#L311) | 13457 |
| [`_sheet_binding_density`](02_residues.py#L346) | 13492 |
| [`SheetBindingHead`](02_residues.py#L351) | 13497 |
| [`SheetBindingHead.__init__`](02_residues.py#L359) | 13505 |
| [`SheetBindingHead.forward`](02_residues.py#L367) | 13513 |
| [`_averaged_sqrt_edge`](02_residues.py#L375) | 13521 |
| [`_interband_coefficients`](02_residues.py#L390) | 13536 |
| [`_electronic_moment`](02_residues.py#L409) | 13555 |
| [`_oscillator_factor`](02_residues.py#L415) | 13561 |
| [`_electron_capacity`](02_residues.py#L437) | 13583 |

</details>

## Retarded kernels, frequency products and optical vertices

<details>
<summary>Definitions in 03_causal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_retarded_threshold`](03_causal_response.py#L3) | 13592 |
| [`_causal_interband_kernel`](03_causal_response.py#L27) | 13616 |
| [`_linear_eta`](03_causal_response.py#L56) | 13645 |
| [`_shg_pump_eta`](03_causal_response.py#L60) | 13649 |
| [`_retarded_eta`](03_causal_response.py#L64) | 13653 |
| [`_observation_gain`](03_causal_response.py#L74) | 13663 |
| [`_SHGSampling`](03_causal_response.py#L82) | 13671 |
| [`_SHGSampling.pose`](03_causal_response.py#L99) | 13688 |
| [`_SHGSampling._factor`](03_causal_response.py#L102) | 13691 |
| [`_SHGSampling.resolve`](03_causal_response.py#L113) | 13702 |
| [`_SHGSampling.digest`](03_causal_response.py#L120) | 13709 |
| [`_SHGSampling.write`](03_causal_response.py#L126) | 13715 |
| [`_SHGSampling.read`](03_causal_response.py#L141) | 13730 |
| [`_sampled_shg_spectrum`](03_causal_response.py#L153) | 13742 |
| [`shg_observation`](03_causal_response.py#L170) | 13759 |
| [`_bse_reference`](03_causal_response.py#L190) | 13779 |
| [`_bse_frames`](03_causal_response.py#L197) | 13786 |
| [`_bse_resonant_grid`](03_causal_response.py#L206) | 13795 |
| [`_bse_eta`](03_causal_response.py#L223) | 13812 |
| [`_bse_observation_width`](03_causal_response.py#L230) | 13819 |
| [`_bse_observed_kernel`](03_causal_response.py#L248) | 13837 |
| [`_bse_witness`](03_causal_response.py#L257) | 13846 |
| [`_bse_width_estimate`](03_causal_response.py#L290) | 13879 |
| [`_bse_training_width`](03_causal_response.py#L302) | 13891 |
| [`_resonant_nodes`](03_causal_response.py#L352) | 13941 |
| [`_resonant_projection`](03_causal_response.py#L361) | 13950 |
| [`_shg_frequency_products`](03_causal_response.py#L424) | 14013 |
| [`_shg_retarded_width`](03_causal_response.py#L484) | 14073 |
| [`_linear_retarded_width`](03_causal_response.py#L488) | 14077 |
| [`_retarded_width`](03_causal_response.py#L492) | 14081 |
| [`_linear_observation_views`](03_causal_response.py#L510) | 14099 |
| [`_static_label_response`](03_causal_response.py#L563) | 14152 |
| [`_shg_pole_response`](03_causal_response.py#L572) | 14161 |
| [`_shg_sensor_view`](03_causal_response.py#L592) | 14181 |
| [`_shg_gap_scale`](03_causal_response.py#L604) | 14193 |
| [`_retarded_drude`](03_causal_response.py#L611) | 14200 |
| [`_bse_residues`](03_causal_response.py#L624) | 14213 |
| [`_site_population`](03_causal_response.py#L634) | 14223 |
| [`_band_edge_projection`](03_causal_response.py#L652) | 14241 |
| [`_neutral_shell_table`](03_causal_response.py#L671) | 14260 |
| [`_optical_quintic`](03_causal_response.py#L697) | 14286 |
| [`_shell_environment`](03_causal_response.py#L713) | 14302 |
| [`_optical_contact`](03_causal_response.py#L744) | 14333 |
| [`_optical_attention`](03_causal_response.py#L757) | 14346 |
| [`_inline_pool`](03_causal_response.py#L778) | 14367 |
| [`_inline_offsets`](03_causal_response.py#L788) | 14377 |
| [`_inline_congruence`](03_causal_response.py#L799) | 14388 |
| [`_inline_ladder`](03_causal_response.py#L813) | 14402 |
| [`_ipa_material_field`](03_causal_response.py#L819) | 14408 |
| [`_ipa_modal_vertices`](03_causal_response.py#L843) | 14432 |
| [`_ipa_modal_static`](03_causal_response.py#L858) | 14447 |
| [`_ipa_material_screen`](03_causal_response.py#L866) | 14455 |
| [`_matching_linear_grids`](03_causal_response.py#L889) | 14478 |

</details>

## Linear response, excitons and second-harmonic generation

<details>
<summary>Definitions in 04_optical_kernel.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`UniversalOpticalKernel`](04_optical_kernel.py#L3) | 14484 |
| [`UniversalOpticalKernel.__init__`](04_optical_kernel.py#L13) | 14494 |
| [`UniversalOpticalKernel.set_ipa_mode`](04_optical_kernel.py#L105) | 14586 |
| [`UniversalOpticalKernel._local_state`](04_optical_kernel.py#L111) | 14592 |
| [`UniversalOpticalKernel.pool`](04_optical_kernel.py#L120) | 14601 |
| [`UniversalOpticalKernel._pool_local`](04_optical_kernel.py#L123) | 14604 |
| [`UniversalOpticalKernel._upgrade_legacy_state`](04_optical_kernel.py#L136) | 14617 |
| [`UniversalOpticalKernel._load_from_state_dict`](04_optical_kernel.py#L216) | 14697 |
| [`UniversalOpticalKernel.ionic_alpha`](04_optical_kernel.py#L228) | 14709 |
| [`UniversalOpticalKernel.project_increment`](04_optical_kernel.py#L233) | 14714 |
| [`UniversalOpticalKernel.components`](04_optical_kernel.py#L249) | 14730 |
| [`UniversalOpticalKernel.project`](04_optical_kernel.py#L300) | 14781 |
| [`UniversalOpticalKernel.project_spectrum`](04_optical_kernel.py#L317) | 14798 |
| [`UniversalOpticalKernel.shg_spectra`](04_optical_kernel.py#L340) | 14821 |
| [`UniversalOpticalKernel.linear_observations`](04_optical_kernel.py#L348) | 14829 |
| [`UniversalOpticalKernel.linear_spectra`](04_optical_kernel.py#L374) | 14855 |
| [`UniversalOpticalKernel.spectrum`](04_optical_kernel.py#L387) | 14868 |
| [`UniversalOpticalKernel._ipa_rows`](04_optical_kernel.py#L548) | 15029 |
| [`UniversalOpticalKernel.static_alpha`](04_optical_kernel.py#L554) | 15035 |

</details>

## Spectral integration, line shapes and comparison of complex tensors

<details>
<summary>Definitions in 05_objectives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_frequency_weights`](05_objectives.py#L11) | 15073 |
| [`_resolved_optical_dc`](05_objectives.py#L16) | 15078 |
| [`_shg_observed_symmetric`](05_objectives.py#L29) | 15091 |
| [`_observed_dc_shg`](05_objectives.py#L39) | 15101 |
| [`_finite_window_kk`](05_objectives.py#L58) | 15120 |
| [`_complex_tensor_direction`](05_objectives.py#L92) | 15154 |
| [`_absorption_shape`](05_objectives.py#L117) | 15179 |
| [`_coherent_resolution`](05_objectives.py#L154) | 15216 |
| [`_coherent_tensor_error`](05_objectives.py#L166) | 15228 |
| [`_spectral_window_probes`](05_objectives.py#L185) | 15247 |
| [`_observed_imaginary_axis`](05_objectives.py#L216) | 15278 |
| [`_spectral_anchors`](05_objectives.py#L249) | 15311 |
| [`_spectral_window_packet`](05_objectives.py#L367) | 15429 |
| [`_physical_window_weights`](05_objectives.py#L413) | 15475 |
| [`_spectral_measure`](05_objectives.py#L445) | 15507 |
| [`_complex_log_coordinates`](05_objectives.py#L453) | 15515 |
| [`_coherent_power`](05_objectives.py#L462) | 15524 |
| [`_interval_peak_center`](05_objectives.py#L475) | 15537 |
| [`_shg_sector_basis`](05_objectives.py#L523) | 15585 |
| [`_shg_sector_view`](05_objectives.py#L545) | 15607 |
| [`_spectral_terms`](05_objectives.py#L551) | 15613 |
| [`_spectral_mass_quantile`](05_objectives.py#L678) | 15740 |
| [`_spectral_interval_scale`](05_objectives.py#L707) | 15769 |
| [`_spectral_chord_quantile`](05_objectives.py#L751) | 15813 |
| [`_spectral_objective_inputs`](05_objectives.py#L803) | 15865 |
| [`_mlx_spectral_program`](05_objectives.py#L903) | 15965 |
| [`_MLXSpectralPullback`](05_objectives.py#L914) | 15976 |
| [`_MLXSpectralPullback.forward`](05_objectives.py#L916) | 15978 |
| [`_MLXSpectralPullback.backward`](05_objectives.py#L924) | 15986 |
| [`_mlx_spectral_objective`](05_objectives.py#L928) | 15990 |
| [`_tensor_resolution`](05_objectives.py#L955) | 16017 |
| [`universal_spectral_loss`](05_objectives.py#L994) | 16056 |
| [`UniversalSpectralObjective`](05_objectives.py#L1062) | 16124 |
| [`UniversalSpectralObjective.__init__`](05_objectives.py#L1065) | 16127 |
| [`UniversalSpectralObjective.forward`](05_objectives.py#L1076) | 16138 |

</details>

## Optical, magnetic and electron–phonon interfaces

<details>
<summary>Definitions in 06_response_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`LinearOpticsRPASocket`](06_response_sockets.py#L3) | 16148 |
| [`LinearOpticsRPASocket.__init__`](06_response_sockets.py#L8) | 16153 |
| [`LinearOpticsRPASocket.energy`](06_response_sockets.py#L56) | 16201 |
| [`ExcitonBSESocket`](06_response_sockets.py#L74) | 16219 |
| [`ExcitonBSESocket.__init__`](06_response_sockets.py#L79) | 16224 |
| [`ExcitonBSESocket.energy`](06_response_sockets.py#L88) | 16233 |
| [`NonlinearSHGSocket`](06_response_sockets.py#L107) | 16252 |
| [`NonlinearSHGSocket.__init__`](06_response_sockets.py#L112) | 16257 |
| [`NonlinearSHGSocket.energy`](06_response_sockets.py#L126) | 16271 |
| [`SpinHamiltonianSocket`](06_response_sockets.py#L135) | 16280 |
| [`SpinHamiltonianSocket.__init__`](06_response_sockets.py#L140) | 16285 |
| [`SpinHamiltonianSocket.available`](06_response_sockets.py#L158) | 16303 |
| [`SpinHamiltonianSocket.energy`](06_response_sockets.py#L161) | 16306 |
| [`ElectronPhononSocket`](06_response_sockets.py#L184) | 16329 |
| [`ElectronPhononSocket.__init__`](06_response_sockets.py#L190) | 16335 |
| [`ElectronPhononSocket._load_from_state_dict`](06_response_sockets.py#L254) | 16399 |
| [`ElectronPhononSocket.forward`](06_response_sockets.py#L278) | 16423 |
| [`ElectronPhononSocket.energy`](06_response_sockets.py#L300) | 16445 |

</details>
