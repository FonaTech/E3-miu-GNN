# Optical response and physical observables

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_electronic_prior.py`](01_electronic_prior.py) | 12461–13057 | Transition thresholds, electronic priors and continuum poles |
| [`02_residues.py`](02_residues.py) | 13058–13500 | Tensor residues, symmetry and ionic polarizability |
| [`03_causal_response.py`](03_causal_response.py) | 13501–14392 | Retarded kernels, frequency products and optical vertices |
| [`04_optical_kernel.py`](04_optical_kernel.py) | 14393–14973 | Linear response, excitons and second-harmonic generation |
| [`05_objectives.py`](05_objectives.py) | 14974–16056 | Spectral integration, line shapes and comparison of complex tensors |
| [`06_response_sockets.py`](06_response_sockets.py) | 16057–16360 | Optical, magnetic and electron–phonon interfaces |

## Transition thresholds, electronic priors and continuum poles

<details>
<summary>Definitions in 01_electronic_prior.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_gap_threshold_mode`](01_electronic_prior.py#L31) | 12491 |
| [`_gap_threshold`](01_electronic_prior.py#L40) | 12500 |
| [`_OpticalMLP`](01_electronic_prior.py#L47) | 12507 |
| [`_OpticalMLP.migrate_linear`](01_electronic_prior.py#L50) | 12510 |
| [`_OpticalMLP._load_from_state_dict`](01_electronic_prior.py#L62) | 12522 |
| [`_optical_mlp`](01_electronic_prior.py#L67) | 12527 |
| [`_vertical_parameter`](01_electronic_prior.py#L78) | 12538 |
| [`_ordered_vertical`](01_electronic_prior.py#L93) | 12553 |
| [`_ordered_transition_axis`](01_electronic_prior.py#L99) | 12559 |
| [`_ipa_energy_axes`](01_electronic_prior.py#L118) | 12578 |
| [`_referenced_energies`](01_electronic_prior.py#L142) | 12602 |
| [`_electronic_references`](01_electronic_prior.py#L199) | 12659 |
| [`UnifiedElectronicPrior`](01_electronic_prior.py#L252) | 12712 |
| [`UnifiedElectronicPrior.__init__`](01_electronic_prior.py#L257) | 12717 |
| [`UnifiedElectronicPrior.set_calibration`](01_electronic_prior.py#L290) | 12750 |
| [`UnifiedElectronicPrior.migrate_legacy`](01_electronic_prior.py#L299) | 12759 |
| [`UnifiedElectronicPrior._migrate_transitions`](01_electronic_prior.py#L312) | 12772 |
| [`UnifiedElectronicPrior._load_from_state_dict`](01_electronic_prior.py#L326) | 12786 |
| [`UnifiedElectronicPrior.forward`](01_electronic_prior.py#L343) | 12803 |
| [`UnifiedElectronicPrior.anchor_loss`](01_electronic_prior.py#L371) | 12831 |
| [`ScaleInvariantPoleBank`](01_electronic_prior.py#L393) | 12853 |
| [`ScaleInvariantPoleBank.__init__`](01_electronic_prior.py#L407) | 12867 |
| [`ScaleInvariantPoleBank.geometry`](01_electronic_prior.py#L418) | 12878 |
| [`ScaleInvariantPoleBank.geometry_and_dc`](01_electronic_prior.py#L422) | 12882 |
| [`ScaleInvariantPoleBank.kernel`](01_electronic_prior.py#L433) | 12893 |
| [`ScaleInvariantPoleBank.dc_weight`](01_electronic_prior.py#L445) | 12905 |
| [`UniversalRank2Residue`](01_electronic_prior.py#L451) | 12911 |
| [`UniversalRank2Residue.__init__`](01_electronic_prior.py#L462) | 12922 |
| [`UniversalRank2Residue.forward`](01_electronic_prior.py#L482) | 12942 |
| [`_symmetrize_rank3`](01_electronic_prior.py#L499) | 12959 |
| [`_shg_polar_traces`](01_electronic_prior.py#L509) | 12969 |
| [`_shg_radial_multiplets`](01_electronic_prior.py#L530) | 12990 |

</details>

## Tensor residues, symmetry and ionic polarizability

<details>
<summary>Definitions in 02_residues.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_optical_local_frame`](02_residues.py#L3) | 13060 |
| [`_shg_exterior_indices`](02_residues.py#L18) | 13075 |
| [`_shg_bond_coordinates`](02_residues.py#L23) | 13080 |
| [`_shg_bond_response`](02_residues.py#L37) | 13094 |
| [`UniversalRank3Residue`](02_residues.py#L76) | 13133 |
| [`UniversalRank3Residue.__init__`](02_residues.py#L90) | 13147 |
| [`UniversalRank3Residue._load_from_state_dict`](02_residues.py#L122) | 13179 |
| [`UniversalRank3Residue.forward`](02_residues.py#L137) | 13194 |
| [`_optical_multiply`](02_residues.py#L188) | 13245 |
| [`_ionic_rotation_projector`](02_residues.py#L194) | 13251 |
| [`_ionic_internal_gram`](02_residues.py#L232) | 13289 |
| [`IonicPolarizabilityHead`](02_residues.py#L263) | 13320 |
| [`IonicPolarizabilityHead.__init__`](02_residues.py#L284) | 13341 |
| [`IonicPolarizabilityHead._load_from_state_dict`](02_residues.py#L305) | 13362 |
| [`IonicPolarizabilityHead.forward`](02_residues.py#L311) | 13368 |
| [`_sheet_binding_density`](02_residues.py#L346) | 13403 |
| [`SheetBindingHead`](02_residues.py#L351) | 13408 |
| [`SheetBindingHead.__init__`](02_residues.py#L359) | 13416 |
| [`SheetBindingHead.forward`](02_residues.py#L367) | 13424 |
| [`_averaged_sqrt_edge`](02_residues.py#L375) | 13432 |
| [`_interband_coefficients`](02_residues.py#L390) | 13447 |
| [`_electronic_moment`](02_residues.py#L409) | 13466 |
| [`_oscillator_factor`](02_residues.py#L415) | 13472 |
| [`_electron_capacity`](02_residues.py#L437) | 13494 |

</details>

## Retarded kernels, frequency products and optical vertices

<details>
<summary>Definitions in 03_causal_response.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_retarded_threshold`](03_causal_response.py#L3) | 13503 |
| [`_causal_interband_kernel`](03_causal_response.py#L27) | 13527 |
| [`_linear_eta`](03_causal_response.py#L56) | 13556 |
| [`_shg_pump_eta`](03_causal_response.py#L60) | 13560 |
| [`_retarded_eta`](03_causal_response.py#L64) | 13564 |
| [`_observation_gain`](03_causal_response.py#L74) | 13574 |
| [`_SHGSampling`](03_causal_response.py#L82) | 13582 |
| [`_SHGSampling.pose`](03_causal_response.py#L99) | 13599 |
| [`_SHGSampling._factor`](03_causal_response.py#L102) | 13602 |
| [`_SHGSampling.resolve`](03_causal_response.py#L113) | 13613 |
| [`_SHGSampling.digest`](03_causal_response.py#L120) | 13620 |
| [`_SHGSampling.write`](03_causal_response.py#L126) | 13626 |
| [`_SHGSampling.read`](03_causal_response.py#L141) | 13641 |
| [`_sampled_shg_spectrum`](03_causal_response.py#L153) | 13653 |
| [`shg_observation`](03_causal_response.py#L170) | 13670 |
| [`_bse_reference`](03_causal_response.py#L190) | 13690 |
| [`_bse_frames`](03_causal_response.py#L197) | 13697 |
| [`_bse_resonant_grid`](03_causal_response.py#L206) | 13706 |
| [`_bse_eta`](03_causal_response.py#L223) | 13723 |
| [`_bse_observation_width`](03_causal_response.py#L230) | 13730 |
| [`_bse_observed_kernel`](03_causal_response.py#L248) | 13748 |
| [`_bse_witness`](03_causal_response.py#L257) | 13757 |
| [`_bse_width_estimate`](03_causal_response.py#L290) | 13790 |
| [`_bse_training_width`](03_causal_response.py#L302) | 13802 |
| [`_resonant_nodes`](03_causal_response.py#L352) | 13852 |
| [`_resonant_projection`](03_causal_response.py#L361) | 13861 |
| [`_shg_frequency_products`](03_causal_response.py#L424) | 13924 |
| [`_shg_retarded_width`](03_causal_response.py#L484) | 13984 |
| [`_linear_retarded_width`](03_causal_response.py#L488) | 13988 |
| [`_retarded_width`](03_causal_response.py#L492) | 13992 |
| [`_linear_observation_views`](03_causal_response.py#L510) | 14010 |
| [`_static_label_response`](03_causal_response.py#L563) | 14063 |
| [`_shg_pole_response`](03_causal_response.py#L572) | 14072 |
| [`_shg_sensor_view`](03_causal_response.py#L592) | 14092 |
| [`_shg_gap_scale`](03_causal_response.py#L604) | 14104 |
| [`_retarded_drude`](03_causal_response.py#L611) | 14111 |
| [`_bse_residues`](03_causal_response.py#L624) | 14124 |
| [`_site_population`](03_causal_response.py#L634) | 14134 |
| [`_band_edge_projection`](03_causal_response.py#L652) | 14152 |
| [`_neutral_shell_table`](03_causal_response.py#L671) | 14171 |
| [`_optical_quintic`](03_causal_response.py#L697) | 14197 |
| [`_shell_environment`](03_causal_response.py#L713) | 14213 |
| [`_optical_contact`](03_causal_response.py#L744) | 14244 |
| [`_optical_attention`](03_causal_response.py#L757) | 14257 |
| [`_inline_pool`](03_causal_response.py#L778) | 14278 |
| [`_inline_offsets`](03_causal_response.py#L788) | 14288 |
| [`_inline_congruence`](03_causal_response.py#L799) | 14299 |
| [`_inline_ladder`](03_causal_response.py#L813) | 14313 |
| [`_ipa_material_field`](03_causal_response.py#L819) | 14319 |
| [`_ipa_modal_vertices`](03_causal_response.py#L843) | 14343 |
| [`_ipa_modal_static`](03_causal_response.py#L858) | 14358 |
| [`_ipa_material_screen`](03_causal_response.py#L866) | 14366 |
| [`_matching_linear_grids`](03_causal_response.py#L889) | 14389 |

</details>

## Linear response, excitons and second-harmonic generation

<details>
<summary>Definitions in 04_optical_kernel.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`UniversalOpticalKernel`](04_optical_kernel.py#L3) | 14395 |
| [`UniversalOpticalKernel.__init__`](04_optical_kernel.py#L13) | 14405 |
| [`UniversalOpticalKernel.set_ipa_mode`](04_optical_kernel.py#L105) | 14497 |
| [`UniversalOpticalKernel._local_state`](04_optical_kernel.py#L111) | 14503 |
| [`UniversalOpticalKernel.pool`](04_optical_kernel.py#L120) | 14512 |
| [`UniversalOpticalKernel._pool_local`](04_optical_kernel.py#L123) | 14515 |
| [`UniversalOpticalKernel._upgrade_legacy_state`](04_optical_kernel.py#L136) | 14528 |
| [`UniversalOpticalKernel._load_from_state_dict`](04_optical_kernel.py#L216) | 14608 |
| [`UniversalOpticalKernel.ionic_alpha`](04_optical_kernel.py#L228) | 14620 |
| [`UniversalOpticalKernel.project_increment`](04_optical_kernel.py#L233) | 14625 |
| [`UniversalOpticalKernel.components`](04_optical_kernel.py#L249) | 14641 |
| [`UniversalOpticalKernel.project`](04_optical_kernel.py#L300) | 14692 |
| [`UniversalOpticalKernel.project_spectrum`](04_optical_kernel.py#L317) | 14709 |
| [`UniversalOpticalKernel.shg_spectra`](04_optical_kernel.py#L340) | 14732 |
| [`UniversalOpticalKernel.linear_observations`](04_optical_kernel.py#L348) | 14740 |
| [`UniversalOpticalKernel.linear_spectra`](04_optical_kernel.py#L374) | 14766 |
| [`UniversalOpticalKernel.spectrum`](04_optical_kernel.py#L387) | 14779 |
| [`UniversalOpticalKernel._ipa_rows`](04_optical_kernel.py#L548) | 14940 |
| [`UniversalOpticalKernel.static_alpha`](04_optical_kernel.py#L554) | 14946 |

</details>

## Spectral integration, line shapes and comparison of complex tensors

<details>
<summary>Definitions in 05_objectives.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_frequency_weights`](05_objectives.py#L11) | 14984 |
| [`_resolved_optical_dc`](05_objectives.py#L16) | 14989 |
| [`_shg_observed_symmetric`](05_objectives.py#L29) | 15002 |
| [`_observed_dc_shg`](05_objectives.py#L39) | 15012 |
| [`_finite_window_kk`](05_objectives.py#L58) | 15031 |
| [`_complex_tensor_direction`](05_objectives.py#L92) | 15065 |
| [`_absorption_shape`](05_objectives.py#L117) | 15090 |
| [`_coherent_resolution`](05_objectives.py#L154) | 15127 |
| [`_coherent_tensor_error`](05_objectives.py#L166) | 15139 |
| [`_spectral_window_probes`](05_objectives.py#L185) | 15158 |
| [`_observed_imaginary_axis`](05_objectives.py#L216) | 15189 |
| [`_spectral_anchors`](05_objectives.py#L249) | 15222 |
| [`_spectral_window_packet`](05_objectives.py#L367) | 15340 |
| [`_physical_window_weights`](05_objectives.py#L413) | 15386 |
| [`_spectral_measure`](05_objectives.py#L445) | 15418 |
| [`_complex_log_coordinates`](05_objectives.py#L453) | 15426 |
| [`_coherent_power`](05_objectives.py#L462) | 15435 |
| [`_interval_peak_center`](05_objectives.py#L475) | 15448 |
| [`_shg_sector_basis`](05_objectives.py#L523) | 15496 |
| [`_shg_sector_view`](05_objectives.py#L545) | 15518 |
| [`_spectral_terms`](05_objectives.py#L551) | 15524 |
| [`_spectral_mass_quantile`](05_objectives.py#L678) | 15651 |
| [`_spectral_interval_scale`](05_objectives.py#L707) | 15680 |
| [`_spectral_chord_quantile`](05_objectives.py#L751) | 15724 |
| [`_spectral_objective_inputs`](05_objectives.py#L803) | 15776 |
| [`_mlx_spectral_program`](05_objectives.py#L903) | 15876 |
| [`_MLXSpectralPullback`](05_objectives.py#L914) | 15887 |
| [`_MLXSpectralPullback.forward`](05_objectives.py#L916) | 15889 |
| [`_MLXSpectralPullback.backward`](05_objectives.py#L924) | 15897 |
| [`_mlx_spectral_objective`](05_objectives.py#L928) | 15901 |
| [`_tensor_resolution`](05_objectives.py#L955) | 15928 |
| [`universal_spectral_loss`](05_objectives.py#L994) | 15967 |
| [`UniversalSpectralObjective`](05_objectives.py#L1062) | 16035 |
| [`UniversalSpectralObjective.__init__`](05_objectives.py#L1065) | 16038 |
| [`UniversalSpectralObjective.forward`](05_objectives.py#L1076) | 16049 |

</details>

## Optical, magnetic and electron–phonon interfaces

<details>
<summary>Definitions in 06_response_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`LinearOpticsRPASocket`](06_response_sockets.py#L3) | 16059 |
| [`LinearOpticsRPASocket.__init__`](06_response_sockets.py#L8) | 16064 |
| [`LinearOpticsRPASocket.energy`](06_response_sockets.py#L56) | 16112 |
| [`ExcitonBSESocket`](06_response_sockets.py#L74) | 16130 |
| [`ExcitonBSESocket.__init__`](06_response_sockets.py#L79) | 16135 |
| [`ExcitonBSESocket.energy`](06_response_sockets.py#L88) | 16144 |
| [`NonlinearSHGSocket`](06_response_sockets.py#L107) | 16163 |
| [`NonlinearSHGSocket.__init__`](06_response_sockets.py#L112) | 16168 |
| [`NonlinearSHGSocket.energy`](06_response_sockets.py#L126) | 16182 |
| [`SpinHamiltonianSocket`](06_response_sockets.py#L135) | 16191 |
| [`SpinHamiltonianSocket.__init__`](06_response_sockets.py#L140) | 16196 |
| [`SpinHamiltonianSocket.available`](06_response_sockets.py#L158) | 16214 |
| [`SpinHamiltonianSocket.energy`](06_response_sockets.py#L161) | 16217 |
| [`ElectronPhononSocket`](06_response_sockets.py#L184) | 16240 |
| [`ElectronPhononSocket.__init__`](06_response_sockets.py#L190) | 16246 |
| [`ElectronPhononSocket._load_from_state_dict`](06_response_sockets.py#L254) | 16310 |
| [`ElectronPhononSocket.forward`](06_response_sockets.py#L278) | 16334 |
| [`ElectronPhononSocket.energy`](06_response_sockets.py#L300) | 16356 |

</details>
