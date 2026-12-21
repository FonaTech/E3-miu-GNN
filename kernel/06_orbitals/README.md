# Orbital couplings and Bloch spectra

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_angular_couplings.py`](01_angular_couplings.py) | 16450–16887 | Orbital labels, real Clebsch–Gordan coefficients and array operations |
| [`02_hopping.py`](02_hopping.py) | 16888–17482 | Radial tables, local environments and real-space matrix elements |
| [`03_bloch_frames.py`](03_bloch_frames.py) | 17483–18099 | Orbital support, Bloch transformations and eigensystem derivatives |
| [`04_eigensolvers.py`](04_eigensolvers.py) | 18100–18845 | Metric factorization and precision control for the Bloch problem |
| [`05_populations.py`](05_populations.py) | 18846–19859 | Band projections, occupations and paths through reciprocal space |

## Orbital labels, real Clebsch–Gordan coefficients and array operations

<details>
<summary>Definitions in 01_angular_couplings.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_name`](01_angular_couplings.py#L14) | 16463 |
| [`_orbital_shells`](01_angular_couplings.py#L18) | 16467 |
| [`_orbital_harmonics`](01_angular_couplings.py#L28) | 16477 |
| [`_orbital_cg`](01_angular_couplings.py#L52) | 16501 |
| [`_ArrayOps`](01_angular_couplings.py#L92) | 16541 |
| [`_ArrayOps.__init__`](01_angular_couplings.py#L96) | 16545 |
| [`_ArrayOps.const`](01_angular_couplings.py#L99) | 16548 |
| [`_ArrayOps.index`](01_angular_couplings.py#L102) | 16551 |
| [`_ArrayOps.exp`](01_angular_couplings.py#L105) | 16554 |
| [`_ArrayOps.erf`](01_angular_couplings.py#L108) | 16557 |
| [`_ArrayOps.erfc`](01_angular_couplings.py#L111) | 16560 |
| [`_ArrayOps.cos`](01_angular_couplings.py#L114) | 16563 |
| [`_ArrayOps.arange`](01_angular_couplings.py#L117) | 16566 |
| [`_ArrayOps.stop`](01_angular_couplings.py#L122) | 16571 |
| [`_ArrayOps.sum`](01_angular_couplings.py#L125) | 16574 |
| [`_ArrayOps.clip`](01_angular_couplings.py#L128) | 16577 |
| [`_ArrayOps.floor`](01_angular_couplings.py#L131) | 16580 |
| [`_ArrayOps.T`](01_angular_couplings.py#L134) | 16583 |
| [`_ArrayOps.sym`](01_angular_couplings.py#L137) | 16586 |
| [`_ArrayOps.stack`](01_angular_couplings.py#L140) | 16589 |
| [`_ArrayOps.concat`](01_angular_couplings.py#L143) | 16592 |
| [`_ArrayOps.scatter`](01_angular_couplings.py#L146) | 16595 |
| [`_ArrayOps.eye`](01_angular_couplings.py#L149) | 16598 |
| [`_ArrayOps.cross3`](01_angular_couplings.py#L154) | 16603 |
| [`_ArrayOps.norm3`](01_angular_couplings.py#L157) | 16606 |
| [`_ArrayOps.dot3`](01_angular_couplings.py#L162) | 16611 |
| [`_ArrayOps.det3`](01_angular_couplings.py#L168) | 16617 |
| [`_inv3_xp`](01_angular_couplings.py#L174) | 16623 |
| [`_static_transition_map`](01_angular_couplings.py#L193) | 16642 |
| [`_close_static`](01_angular_couplings.py#L215) | 16664 |
| [`_barray`](01_angular_couplings.py#L284) | 16733 |
| [`_bindex`](01_angular_couplings.py#L290) | 16739 |
| [`_bsum`](01_angular_couplings.py#L296) | 16745 |
| [`_bcat`](01_angular_couplings.py#L300) | 16749 |
| [`_bstack`](01_angular_couplings.py#L304) | 16753 |
| [`_bt`](01_angular_couplings.py#L308) | 16757 |
| [`_bmax`](01_angular_couplings.py#L312) | 16761 |
| [`_bmin`](01_angular_couplings.py#L316) | 16765 |
| [`_bscatter`](01_angular_couplings.py#L320) | 16769 |
| [`_bpair`](01_angular_couplings.py#L327) | 16776 |
| [`_bblock`](01_angular_couplings.py#L331) | 16780 |
| [`_bcomplex`](01_angular_couplings.py#L336) | 16785 |
| [`_bdagger`](01_angular_couplings.py#L341) | 16790 |
| [`_bmul`](01_angular_couplings.py#L345) | 16794 |
| [`_orbital_blocks`](01_angular_couplings.py#L350) | 16799 |
| [`_spinor_expand`](01_angular_couplings.py#L418) | 16867 |

</details>

## Radial tables, local environments and real-space matrix elements

<details>
<summary>Definitions in 02_hopping.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_two_centre_tables`](02_hopping.py#L10) | 16897 |
| [`_bond_radial_basis`](02_hopping.py#L64) | 16951 |
| [`_epc_guard_digits`](02_hopping.py#L74) | 16961 |
| [`_epc_real_blocks`](02_hopping.py#L79) | 16966 |
| [`_band_ligand_axes`](02_hopping.py#L107) | 16994 |
| [`_band_ligand_matrix`](02_hopping.py#L139) | 17026 |
| [`_chemical_hopping`](02_hopping.py#L150) | 17037 |
| [`_environment_table`](02_hopping.py#L169) | 17056 |
| [`_multicentre_moments`](02_hopping.py#L188) | 17075 |
| [`_multicentre_design`](02_hopping.py#L222) | 17109 |
| [`_site_triangle_basis`](02_hopping.py#L292) | 17179 |
| [`_site_triangle_channels`](02_hopping.py#L314) | 17201 |
| [`_site_triangle_width`](02_hopping.py#L339) | 17226 |
| [`_site_triangle_blocks`](02_hopping.py#L343) | 17230 |
| [`_multicentre_hopping`](02_hopping.py#L358) | 17245 |
| [`_two_centre_hopping`](02_hopping.py#L374) | 17261 |
| [`_band_metric_seed_size`](02_hopping.py#L486) | 17373 |
| [`_band_real_blocks`](02_hopping.py#L491) | 17378 |

</details>

## Orbital support, Bloch transformations and eigensystem derivatives

<details>
<summary>Definitions in 03_bloch_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_OrbitalSupport`](03_bloch_frames.py#L4) | 17486 |
| [`_OrbitalSupport.shells`](03_bloch_frames.py#L18) | 17500 |
| [`_OrbitalSupport.indices`](03_bloch_frames.py#L32) | 17514 |
| [`_OrbitalSupport.project`](03_bloch_frames.py#L39) | 17521 |
| [`_OrbitalSupport.lift`](03_bloch_frames.py#L50) | 17532 |
| [`_OrbitalSupport.site_sum`](03_bloch_frames.py#L55) | 17537 |
| [`_OrbitalSupport.valid_blocks`](03_bloch_frames.py#L59) | 17541 |
| [`_orbital_record`](03_bloch_frames.py#L64) | 17546 |
| [`_band_support`](03_bloch_frames.py#L104) | 17586 |
| [`_physical_bands`](03_bloch_frames.py#L108) | 17590 |
| [`_physical_bloch`](03_bloch_frames.py#L113) | 17595 |
| [`_BandRow`](03_bloch_frames.py#L119) | 17601 |
| [`_band_block_index`](03_bloch_frames.py#L139) | 17621 |
| [`_default_band_path`](03_bloch_frames.py#L152) | 17634 |
| [`_default_phonon_grid`](03_bloch_frames.py#L161) | 17643 |
| [`_band_population_measure`](03_bloch_frames.py#L166) | 17648 |
| [`_band_plan`](03_bloch_frames.py#L189) | 17671 |
| [`_band_phase`](03_bloch_frames.py#L262) | 17744 |
| [`_bloch_image_layout`](03_bloch_frames.py#L269) | 17751 |
| [`_bloch_image_cache`](03_bloch_frames.py#L290) | 17772 |
| [`_bloch_blocks`](03_bloch_frames.py#L295) | 17777 |
| [`_band_overlap_scale`](03_bloch_frames.py#L349) | 17831 |
| [`_band_frame_group`](03_bloch_frames.py#L377) | 17859 |
| [`_band_frame`](03_bloch_frames.py#L407) | 17889 |
| [`_band_multiplet_cotangent`](03_bloch_frames.py#L458) | 17940 |
| [`_band_spectral_adjoint`](03_bloch_frames.py#L482) | 17964 |
| [`_band_eigh_adjoint`](03_bloch_frames.py#L500) | 17982 |
| [`_retry_band_eigh`](03_bloch_frames.py#L524) | 18006 |
| [`_spatial_metric`](03_bloch_frames.py#L567) | 18049 |
| [`_public_metric`](03_bloch_frames.py#L575) | 18057 |
| [`_metric_left`](03_bloch_frames.py#L583) | 18065 |
| [`_spin_metric_bar`](03_bloch_frames.py#L592) | 18074 |
| [`_band_reduced_torch`](03_bloch_frames.py#L599) | 18081 |

</details>

## Metric factorization and precision control for the Bloch problem

<details>
<summary>Definitions in 04_eigensolvers.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_cpu_inner_teams`](04_eigensolvers.py#L7) | 18106 |
| [`_cpu_worker_start`](04_eigensolvers.py#L21) | 18120 |
| [`_cpu_map_ordered`](04_eigensolvers.py#L29) | 18128 |
| [`_cpu_matrix_lanes`](04_eigensolvers.py#L38) | 18137 |
| [`_torch_band_solve`](04_eigensolvers.py#L44) | 18143 |
| [`_BandHermitianEigh`](04_eigensolvers.py#L78) | 18177 |
| [`_BandHermitianEigh.forward`](04_eigensolvers.py#L80) | 18179 |
| [`_BandHermitianEigh.backward`](04_eigensolvers.py#L89) | 18188 |
| [`_band_eigh`](04_eigensolvers.py#L100) | 18199 |
| [`_mlx_metric_inverse`](04_eigensolvers.py#L110) | 18209 |
| [`_band_reduced_mlx`](04_eigensolvers.py#L131) | 18230 |
| [`_mlx_ds_kernels`](04_eigensolvers.py#L440) | 18539 |
| [`_mlx_ds_reduce`](04_eigensolvers.py#L449) | 18548 |
| [`_mlx_ds_real_frame`](04_eigensolvers.py#L470) | 18569 |
| [`_mlx_ds_verified_frame`](04_eigensolvers.py#L482) | 18581 |
| [`_mlx_ds_tile`](04_eigensolvers.py#L515) | 18614 |
| [`_mlx_ds_supported`](04_eigensolvers.py#L559) | 18658 |
| [`_mlx_ds_eligible`](04_eigensolvers.py#L566) | 18665 |
| [`_mlx_ds_solve`](04_eigensolvers.py#L580) | 18679 |
| [`_band_inference_frame`](04_eigensolvers.py#L619) | 18718 |
| [`_band_values`](04_eigensolvers.py#L627) | 18726 |
| [`_mlx_cpu_lanes`](04_eigensolvers.py#L647) | 18746 |
| [`_mlx_linalg_lane`](04_eigensolvers.py#L657) | 18756 |
| [`_mlx_band_parts`](04_eigensolvers.py#L662) | 18761 |
| [`_band_metric_slice`](04_eigensolvers.py#L673) | 18772 |
| [`_mlx_band_eigh_forward`](04_eigensolvers.py#L677) | 18776 |
| [`_mlx_band_eigh_tile`](04_eigensolvers.py#L693) | 18792 |
| [`_band_population_block`](04_eigensolvers.py#L717) | 18816 |

</details>

## Band projections, occupations and paths through reciprocal space

<details>
<summary>Definitions in 05_populations.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_band_project`](05_populations.py#L3) | 18848 |
| [`_band_pad_stack`](05_populations.py#L26) | 18871 |
| [`_GuardedEPCFrame`](05_populations.py#L38) | 18883 |
| [`_GuardedEPCFrame.forward`](05_populations.py#L41) | 18886 |
| [`_GuardedEPCFrame.backward`](05_populations.py#L50) | 18895 |
| [`_epc_bloch_frame`](05_populations.py#L57) | 18902 |
| [`_band_supervision_only`](05_populations.py#L84) | 18929 |
| [`_score_band_levels`](05_populations.py#L94) | 18939 |
| [`_band_population_trace`](05_populations.py#L106) | 18951 |
| [`_mlx_band_populations`](05_populations.py#L120) | 18965 |
| [`_band_partition`](05_populations.py#L129) | 18974 |
| [`_mlx_val_kernels`](05_populations.py#L293) | 19138 |
| [`_mlx_val_roots`](05_populations.py#L303) | 19148 |
| [`_mlx_val_levels`](05_populations.py#L336) | 19181 |
| [`_mlx_val_vectors`](05_populations.py#L354) | 19199 |
| [`_mlx_val_density`](05_populations.py#L389) | 19234 |
| [`_val_population_span`](05_populations.py#L454) | 19299 |
| [`_val_population_stable`](05_populations.py#L469) | 19314 |
| [`_mlx_val_path`](05_populations.py#L476) | 19321 |
| [`_val_record_work`](05_populations.py#L537) | 19382 |
| [`_mlx_validation_spectrum`](05_populations.py#L547) | 19392 |
| [`_mlx_trace_panel`](05_populations.py#L569) | 19414 |
| [`_mlx_band_panels`](05_populations.py#L584) | 19429 |
| [`_mlx_panel_blocks`](05_populations.py#L609) | 19454 |
| [`_mlx_panel_frames`](05_populations.py#L622) | 19467 |
| [`_mlx_merged_spectra`](05_populations.py#L646) | 19491 |
| [`_band_spectral_tiles`](05_populations.py#L677) | 19522 |
| [`_band_observables`](05_populations.py#L746) | 19591 |
| [`_band_path_population`](05_populations.py#L866) | 19711 |
| [`_band_teacher`](05_populations.py#L874) | 19719 |
| [`_frozen_band_teacher`](05_populations.py#L880) | 19725 |
| [`_band_training_teacher`](05_populations.py#L915) | 19760 |
| [`_band_clusters`](05_populations.py#L978) | 19823 |
| [`block_wavefunction_alignment_loss`](05_populations.py#L985) | 19830 |

</details>
