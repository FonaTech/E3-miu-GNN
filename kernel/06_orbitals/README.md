# Orbital couplings and Bloch spectra

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_angular_couplings.py`](01_angular_couplings.py) | 16361–16798 | Orbital labels, real Clebsch–Gordan coefficients and array operations |
| [`02_hopping.py`](02_hopping.py) | 16799–17393 | Radial tables, local environments and real-space matrix elements |
| [`03_bloch_frames.py`](03_bloch_frames.py) | 17394–18010 | Orbital support, Bloch transformations and eigensystem derivatives |
| [`04_eigensolvers.py`](04_eigensolvers.py) | 18011–18756 | Metric factorization and precision control for the Bloch problem |
| [`05_populations.py`](05_populations.py) | 18757–19770 | Band projections, occupations and paths through reciprocal space |

## Orbital labels, real Clebsch–Gordan coefficients and array operations

<details>
<summary>Definitions in 01_angular_couplings.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_name`](01_angular_couplings.py#L14) | 16374 |
| [`_orbital_shells`](01_angular_couplings.py#L18) | 16378 |
| [`_orbital_harmonics`](01_angular_couplings.py#L28) | 16388 |
| [`_orbital_cg`](01_angular_couplings.py#L52) | 16412 |
| [`_ArrayOps`](01_angular_couplings.py#L92) | 16452 |
| [`_ArrayOps.__init__`](01_angular_couplings.py#L96) | 16456 |
| [`_ArrayOps.const`](01_angular_couplings.py#L99) | 16459 |
| [`_ArrayOps.index`](01_angular_couplings.py#L102) | 16462 |
| [`_ArrayOps.exp`](01_angular_couplings.py#L105) | 16465 |
| [`_ArrayOps.erf`](01_angular_couplings.py#L108) | 16468 |
| [`_ArrayOps.erfc`](01_angular_couplings.py#L111) | 16471 |
| [`_ArrayOps.cos`](01_angular_couplings.py#L114) | 16474 |
| [`_ArrayOps.arange`](01_angular_couplings.py#L117) | 16477 |
| [`_ArrayOps.stop`](01_angular_couplings.py#L122) | 16482 |
| [`_ArrayOps.sum`](01_angular_couplings.py#L125) | 16485 |
| [`_ArrayOps.clip`](01_angular_couplings.py#L128) | 16488 |
| [`_ArrayOps.floor`](01_angular_couplings.py#L131) | 16491 |
| [`_ArrayOps.T`](01_angular_couplings.py#L134) | 16494 |
| [`_ArrayOps.sym`](01_angular_couplings.py#L137) | 16497 |
| [`_ArrayOps.stack`](01_angular_couplings.py#L140) | 16500 |
| [`_ArrayOps.concat`](01_angular_couplings.py#L143) | 16503 |
| [`_ArrayOps.scatter`](01_angular_couplings.py#L146) | 16506 |
| [`_ArrayOps.eye`](01_angular_couplings.py#L149) | 16509 |
| [`_ArrayOps.cross3`](01_angular_couplings.py#L154) | 16514 |
| [`_ArrayOps.norm3`](01_angular_couplings.py#L157) | 16517 |
| [`_ArrayOps.dot3`](01_angular_couplings.py#L162) | 16522 |
| [`_ArrayOps.det3`](01_angular_couplings.py#L168) | 16528 |
| [`_inv3_xp`](01_angular_couplings.py#L174) | 16534 |
| [`_static_transition_map`](01_angular_couplings.py#L193) | 16553 |
| [`_close_static`](01_angular_couplings.py#L215) | 16575 |
| [`_barray`](01_angular_couplings.py#L284) | 16644 |
| [`_bindex`](01_angular_couplings.py#L290) | 16650 |
| [`_bsum`](01_angular_couplings.py#L296) | 16656 |
| [`_bcat`](01_angular_couplings.py#L300) | 16660 |
| [`_bstack`](01_angular_couplings.py#L304) | 16664 |
| [`_bt`](01_angular_couplings.py#L308) | 16668 |
| [`_bmax`](01_angular_couplings.py#L312) | 16672 |
| [`_bmin`](01_angular_couplings.py#L316) | 16676 |
| [`_bscatter`](01_angular_couplings.py#L320) | 16680 |
| [`_bpair`](01_angular_couplings.py#L327) | 16687 |
| [`_bblock`](01_angular_couplings.py#L331) | 16691 |
| [`_bcomplex`](01_angular_couplings.py#L336) | 16696 |
| [`_bdagger`](01_angular_couplings.py#L341) | 16701 |
| [`_bmul`](01_angular_couplings.py#L345) | 16705 |
| [`_orbital_blocks`](01_angular_couplings.py#L350) | 16710 |
| [`_spinor_expand`](01_angular_couplings.py#L418) | 16778 |

</details>

## Radial tables, local environments and real-space matrix elements

<details>
<summary>Definitions in 02_hopping.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_two_centre_tables`](02_hopping.py#L10) | 16808 |
| [`_bond_radial_basis`](02_hopping.py#L64) | 16862 |
| [`_epc_guard_digits`](02_hopping.py#L74) | 16872 |
| [`_epc_real_blocks`](02_hopping.py#L79) | 16877 |
| [`_band_ligand_axes`](02_hopping.py#L107) | 16905 |
| [`_band_ligand_matrix`](02_hopping.py#L139) | 16937 |
| [`_chemical_hopping`](02_hopping.py#L150) | 16948 |
| [`_environment_table`](02_hopping.py#L169) | 16967 |
| [`_multicentre_moments`](02_hopping.py#L188) | 16986 |
| [`_multicentre_design`](02_hopping.py#L222) | 17020 |
| [`_site_triangle_basis`](02_hopping.py#L292) | 17090 |
| [`_site_triangle_channels`](02_hopping.py#L314) | 17112 |
| [`_site_triangle_width`](02_hopping.py#L339) | 17137 |
| [`_site_triangle_blocks`](02_hopping.py#L343) | 17141 |
| [`_multicentre_hopping`](02_hopping.py#L358) | 17156 |
| [`_two_centre_hopping`](02_hopping.py#L374) | 17172 |
| [`_band_metric_seed_size`](02_hopping.py#L486) | 17284 |
| [`_band_real_blocks`](02_hopping.py#L491) | 17289 |

</details>

## Orbital support, Bloch transformations and eigensystem derivatives

<details>
<summary>Definitions in 03_bloch_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_OrbitalSupport`](03_bloch_frames.py#L4) | 17397 |
| [`_OrbitalSupport.shells`](03_bloch_frames.py#L18) | 17411 |
| [`_OrbitalSupport.indices`](03_bloch_frames.py#L32) | 17425 |
| [`_OrbitalSupport.project`](03_bloch_frames.py#L39) | 17432 |
| [`_OrbitalSupport.lift`](03_bloch_frames.py#L50) | 17443 |
| [`_OrbitalSupport.site_sum`](03_bloch_frames.py#L55) | 17448 |
| [`_OrbitalSupport.valid_blocks`](03_bloch_frames.py#L59) | 17452 |
| [`_orbital_record`](03_bloch_frames.py#L64) | 17457 |
| [`_band_support`](03_bloch_frames.py#L104) | 17497 |
| [`_physical_bands`](03_bloch_frames.py#L108) | 17501 |
| [`_physical_bloch`](03_bloch_frames.py#L113) | 17506 |
| [`_BandRow`](03_bloch_frames.py#L119) | 17512 |
| [`_band_block_index`](03_bloch_frames.py#L139) | 17532 |
| [`_default_band_path`](03_bloch_frames.py#L152) | 17545 |
| [`_default_phonon_grid`](03_bloch_frames.py#L161) | 17554 |
| [`_band_population_measure`](03_bloch_frames.py#L166) | 17559 |
| [`_band_plan`](03_bloch_frames.py#L189) | 17582 |
| [`_band_phase`](03_bloch_frames.py#L262) | 17655 |
| [`_bloch_image_layout`](03_bloch_frames.py#L269) | 17662 |
| [`_bloch_image_cache`](03_bloch_frames.py#L290) | 17683 |
| [`_bloch_blocks`](03_bloch_frames.py#L295) | 17688 |
| [`_band_overlap_scale`](03_bloch_frames.py#L349) | 17742 |
| [`_band_frame_group`](03_bloch_frames.py#L377) | 17770 |
| [`_band_frame`](03_bloch_frames.py#L407) | 17800 |
| [`_band_multiplet_cotangent`](03_bloch_frames.py#L458) | 17851 |
| [`_band_spectral_adjoint`](03_bloch_frames.py#L482) | 17875 |
| [`_band_eigh_adjoint`](03_bloch_frames.py#L500) | 17893 |
| [`_retry_band_eigh`](03_bloch_frames.py#L524) | 17917 |
| [`_spatial_metric`](03_bloch_frames.py#L567) | 17960 |
| [`_public_metric`](03_bloch_frames.py#L575) | 17968 |
| [`_metric_left`](03_bloch_frames.py#L583) | 17976 |
| [`_spin_metric_bar`](03_bloch_frames.py#L592) | 17985 |
| [`_band_reduced_torch`](03_bloch_frames.py#L599) | 17992 |

</details>

## Metric factorization and precision control for the Bloch problem

<details>
<summary>Definitions in 04_eigensolvers.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_cpu_inner_teams`](04_eigensolvers.py#L7) | 18017 |
| [`_cpu_worker_start`](04_eigensolvers.py#L21) | 18031 |
| [`_cpu_map_ordered`](04_eigensolvers.py#L29) | 18039 |
| [`_cpu_matrix_lanes`](04_eigensolvers.py#L38) | 18048 |
| [`_torch_band_solve`](04_eigensolvers.py#L44) | 18054 |
| [`_BandHermitianEigh`](04_eigensolvers.py#L78) | 18088 |
| [`_BandHermitianEigh.forward`](04_eigensolvers.py#L80) | 18090 |
| [`_BandHermitianEigh.backward`](04_eigensolvers.py#L89) | 18099 |
| [`_band_eigh`](04_eigensolvers.py#L100) | 18110 |
| [`_mlx_metric_inverse`](04_eigensolvers.py#L110) | 18120 |
| [`_band_reduced_mlx`](04_eigensolvers.py#L131) | 18141 |
| [`_mlx_ds_kernels`](04_eigensolvers.py#L440) | 18450 |
| [`_mlx_ds_reduce`](04_eigensolvers.py#L449) | 18459 |
| [`_mlx_ds_real_frame`](04_eigensolvers.py#L470) | 18480 |
| [`_mlx_ds_verified_frame`](04_eigensolvers.py#L482) | 18492 |
| [`_mlx_ds_tile`](04_eigensolvers.py#L515) | 18525 |
| [`_mlx_ds_supported`](04_eigensolvers.py#L559) | 18569 |
| [`_mlx_ds_eligible`](04_eigensolvers.py#L566) | 18576 |
| [`_mlx_ds_solve`](04_eigensolvers.py#L580) | 18590 |
| [`_band_inference_frame`](04_eigensolvers.py#L619) | 18629 |
| [`_band_values`](04_eigensolvers.py#L627) | 18637 |
| [`_mlx_cpu_lanes`](04_eigensolvers.py#L647) | 18657 |
| [`_mlx_linalg_lane`](04_eigensolvers.py#L657) | 18667 |
| [`_mlx_band_parts`](04_eigensolvers.py#L662) | 18672 |
| [`_band_metric_slice`](04_eigensolvers.py#L673) | 18683 |
| [`_mlx_band_eigh_forward`](04_eigensolvers.py#L677) | 18687 |
| [`_mlx_band_eigh_tile`](04_eigensolvers.py#L693) | 18703 |
| [`_band_population_block`](04_eigensolvers.py#L717) | 18727 |

</details>

## Band projections, occupations and paths through reciprocal space

<details>
<summary>Definitions in 05_populations.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_band_project`](05_populations.py#L3) | 18759 |
| [`_band_pad_stack`](05_populations.py#L26) | 18782 |
| [`_GuardedEPCFrame`](05_populations.py#L38) | 18794 |
| [`_GuardedEPCFrame.forward`](05_populations.py#L41) | 18797 |
| [`_GuardedEPCFrame.backward`](05_populations.py#L50) | 18806 |
| [`_epc_bloch_frame`](05_populations.py#L57) | 18813 |
| [`_band_supervision_only`](05_populations.py#L84) | 18840 |
| [`_score_band_levels`](05_populations.py#L94) | 18850 |
| [`_band_population_trace`](05_populations.py#L106) | 18862 |
| [`_mlx_band_populations`](05_populations.py#L120) | 18876 |
| [`_band_partition`](05_populations.py#L129) | 18885 |
| [`_mlx_val_kernels`](05_populations.py#L293) | 19049 |
| [`_mlx_val_roots`](05_populations.py#L303) | 19059 |
| [`_mlx_val_levels`](05_populations.py#L336) | 19092 |
| [`_mlx_val_vectors`](05_populations.py#L354) | 19110 |
| [`_mlx_val_density`](05_populations.py#L389) | 19145 |
| [`_val_population_span`](05_populations.py#L454) | 19210 |
| [`_val_population_stable`](05_populations.py#L469) | 19225 |
| [`_mlx_val_path`](05_populations.py#L476) | 19232 |
| [`_val_record_work`](05_populations.py#L537) | 19293 |
| [`_mlx_validation_spectrum`](05_populations.py#L547) | 19303 |
| [`_mlx_trace_panel`](05_populations.py#L569) | 19325 |
| [`_mlx_band_panels`](05_populations.py#L584) | 19340 |
| [`_mlx_panel_blocks`](05_populations.py#L609) | 19365 |
| [`_mlx_panel_frames`](05_populations.py#L622) | 19378 |
| [`_mlx_merged_spectra`](05_populations.py#L646) | 19402 |
| [`_band_spectral_tiles`](05_populations.py#L677) | 19433 |
| [`_band_observables`](05_populations.py#L746) | 19502 |
| [`_band_path_population`](05_populations.py#L866) | 19622 |
| [`_band_teacher`](05_populations.py#L874) | 19630 |
| [`_frozen_band_teacher`](05_populations.py#L880) | 19636 |
| [`_band_training_teacher`](05_populations.py#L915) | 19671 |
| [`_band_clusters`](05_populations.py#L978) | 19734 |
| [`block_wavefunction_alignment_loss`](05_populations.py#L985) | 19741 |

</details>
