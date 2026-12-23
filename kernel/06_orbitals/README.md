# Orbital couplings and Bloch spectra

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_angular_couplings.py`](01_angular_couplings.py) | 16663–17134 | Orbital labels, real Clebsch–Gordan coefficients and array operations |
| [`02_hopping.py`](02_hopping.py) | 17135–17729 | Radial tables, local environments and real-space matrix elements |
| [`03_bloch_frames.py`](03_bloch_frames.py) | 17730–18346 | Orbital support, Bloch transformations and eigensystem derivatives |
| [`04_eigensolvers.py`](04_eigensolvers.py) | 18347–19092 | Metric factorization and precision control for the Bloch problem |
| [`05_populations.py`](05_populations.py) | 19093–20106 | Band projections, occupations and paths through reciprocal space |

## Orbital labels, real Clebsch–Gordan coefficients and array operations

<details>
<summary>Definitions in 01_angular_couplings.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_orbital_name`](01_angular_couplings.py#L14) | 16676 |
| [`_orbital_shells`](01_angular_couplings.py#L18) | 16680 |
| [`_orbital_harmonics`](01_angular_couplings.py#L28) | 16690 |
| [`_orbital_cg`](01_angular_couplings.py#L52) | 16714 |
| [`_ArrayOps`](01_angular_couplings.py#L92) | 16754 |
| [`_ArrayOps.__init__`](01_angular_couplings.py#L96) | 16758 |
| [`_ArrayOps.const`](01_angular_couplings.py#L99) | 16761 |
| [`_ArrayOps.index`](01_angular_couplings.py#L102) | 16764 |
| [`_ArrayOps.exp`](01_angular_couplings.py#L105) | 16767 |
| [`_ArrayOps.erf`](01_angular_couplings.py#L108) | 16770 |
| [`_ArrayOps.erfc`](01_angular_couplings.py#L111) | 16773 |
| [`_ArrayOps.cos`](01_angular_couplings.py#L114) | 16776 |
| [`_ArrayOps.arange`](01_angular_couplings.py#L117) | 16779 |
| [`_ArrayOps.stop`](01_angular_couplings.py#L122) | 16784 |
| [`_ArrayOps.sum`](01_angular_couplings.py#L125) | 16787 |
| [`_ArrayOps.clip`](01_angular_couplings.py#L128) | 16790 |
| [`_ArrayOps.floor`](01_angular_couplings.py#L131) | 16793 |
| [`_ArrayOps.T`](01_angular_couplings.py#L134) | 16796 |
| [`_ArrayOps.sym`](01_angular_couplings.py#L137) | 16799 |
| [`_ArrayOps.stack`](01_angular_couplings.py#L140) | 16802 |
| [`_ArrayOps.concat`](01_angular_couplings.py#L143) | 16805 |
| [`_ArrayOps.scatter`](01_angular_couplings.py#L146) | 16808 |
| [`_ArrayOps.eye`](01_angular_couplings.py#L149) | 16811 |
| [`_ArrayOps.cross3`](01_angular_couplings.py#L154) | 16816 |
| [`_ArrayOps.norm3`](01_angular_couplings.py#L157) | 16819 |
| [`_ArrayOps.dot3`](01_angular_couplings.py#L162) | 16824 |
| [`_ArrayOps.det3`](01_angular_couplings.py#L168) | 16830 |
| [`_inv3_xp`](01_angular_couplings.py#L174) | 16836 |
| [`_static_transition_map`](01_angular_couplings.py#L193) | 16855 |
| [`_check_closure_slack`](01_angular_couplings.py#L215) | 16877 |
| [`_close_static`](01_angular_couplings.py#L231) | 16893 |
| [`_barray`](01_angular_couplings.py#L318) | 16980 |
| [`_bindex`](01_angular_couplings.py#L324) | 16986 |
| [`_bsum`](01_angular_couplings.py#L330) | 16992 |
| [`_bcat`](01_angular_couplings.py#L334) | 16996 |
| [`_bstack`](01_angular_couplings.py#L338) | 17000 |
| [`_bt`](01_angular_couplings.py#L342) | 17004 |
| [`_bmax`](01_angular_couplings.py#L346) | 17008 |
| [`_bmin`](01_angular_couplings.py#L350) | 17012 |
| [`_bscatter`](01_angular_couplings.py#L354) | 17016 |
| [`_bpair`](01_angular_couplings.py#L361) | 17023 |
| [`_bblock`](01_angular_couplings.py#L365) | 17027 |
| [`_bcomplex`](01_angular_couplings.py#L370) | 17032 |
| [`_bdagger`](01_angular_couplings.py#L375) | 17037 |
| [`_bmul`](01_angular_couplings.py#L379) | 17041 |
| [`_orbital_blocks`](01_angular_couplings.py#L384) | 17046 |
| [`_spinor_expand`](01_angular_couplings.py#L452) | 17114 |

</details>

## Radial tables, local environments and real-space matrix elements

<details>
<summary>Definitions in 02_hopping.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_two_centre_tables`](02_hopping.py#L10) | 17144 |
| [`_bond_radial_basis`](02_hopping.py#L64) | 17198 |
| [`_epc_guard_digits`](02_hopping.py#L74) | 17208 |
| [`_epc_real_blocks`](02_hopping.py#L79) | 17213 |
| [`_band_ligand_axes`](02_hopping.py#L107) | 17241 |
| [`_band_ligand_matrix`](02_hopping.py#L139) | 17273 |
| [`_chemical_hopping`](02_hopping.py#L150) | 17284 |
| [`_environment_table`](02_hopping.py#L169) | 17303 |
| [`_multicentre_moments`](02_hopping.py#L188) | 17322 |
| [`_multicentre_design`](02_hopping.py#L222) | 17356 |
| [`_site_triangle_basis`](02_hopping.py#L292) | 17426 |
| [`_site_triangle_channels`](02_hopping.py#L314) | 17448 |
| [`_site_triangle_width`](02_hopping.py#L339) | 17473 |
| [`_site_triangle_blocks`](02_hopping.py#L343) | 17477 |
| [`_multicentre_hopping`](02_hopping.py#L358) | 17492 |
| [`_two_centre_hopping`](02_hopping.py#L374) | 17508 |
| [`_band_metric_seed_size`](02_hopping.py#L486) | 17620 |
| [`_band_real_blocks`](02_hopping.py#L491) | 17625 |

</details>

## Orbital support, Bloch transformations and eigensystem derivatives

<details>
<summary>Definitions in 03_bloch_frames.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_OrbitalSupport`](03_bloch_frames.py#L4) | 17733 |
| [`_OrbitalSupport.shells`](03_bloch_frames.py#L18) | 17747 |
| [`_OrbitalSupport.indices`](03_bloch_frames.py#L32) | 17761 |
| [`_OrbitalSupport.project`](03_bloch_frames.py#L39) | 17768 |
| [`_OrbitalSupport.lift`](03_bloch_frames.py#L50) | 17779 |
| [`_OrbitalSupport.site_sum`](03_bloch_frames.py#L55) | 17784 |
| [`_OrbitalSupport.valid_blocks`](03_bloch_frames.py#L59) | 17788 |
| [`_orbital_record`](03_bloch_frames.py#L64) | 17793 |
| [`_band_support`](03_bloch_frames.py#L104) | 17833 |
| [`_physical_bands`](03_bloch_frames.py#L108) | 17837 |
| [`_physical_bloch`](03_bloch_frames.py#L113) | 17842 |
| [`_BandRow`](03_bloch_frames.py#L119) | 17848 |
| [`_band_block_index`](03_bloch_frames.py#L139) | 17868 |
| [`_default_band_path`](03_bloch_frames.py#L152) | 17881 |
| [`_default_phonon_grid`](03_bloch_frames.py#L161) | 17890 |
| [`_band_population_measure`](03_bloch_frames.py#L166) | 17895 |
| [`_band_plan`](03_bloch_frames.py#L189) | 17918 |
| [`_band_phase`](03_bloch_frames.py#L262) | 17991 |
| [`_bloch_image_layout`](03_bloch_frames.py#L269) | 17998 |
| [`_bloch_image_cache`](03_bloch_frames.py#L290) | 18019 |
| [`_bloch_blocks`](03_bloch_frames.py#L295) | 18024 |
| [`_band_overlap_scale`](03_bloch_frames.py#L349) | 18078 |
| [`_band_frame_group`](03_bloch_frames.py#L377) | 18106 |
| [`_band_frame`](03_bloch_frames.py#L407) | 18136 |
| [`_band_multiplet_cotangent`](03_bloch_frames.py#L458) | 18187 |
| [`_band_spectral_adjoint`](03_bloch_frames.py#L482) | 18211 |
| [`_band_eigh_adjoint`](03_bloch_frames.py#L500) | 18229 |
| [`_retry_band_eigh`](03_bloch_frames.py#L524) | 18253 |
| [`_spatial_metric`](03_bloch_frames.py#L567) | 18296 |
| [`_public_metric`](03_bloch_frames.py#L575) | 18304 |
| [`_metric_left`](03_bloch_frames.py#L583) | 18312 |
| [`_spin_metric_bar`](03_bloch_frames.py#L592) | 18321 |
| [`_band_reduced_torch`](03_bloch_frames.py#L599) | 18328 |

</details>

## Metric factorization and precision control for the Bloch problem

<details>
<summary>Definitions in 04_eigensolvers.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_cpu_inner_teams`](04_eigensolvers.py#L7) | 18353 |
| [`_cpu_worker_start`](04_eigensolvers.py#L21) | 18367 |
| [`_cpu_map_ordered`](04_eigensolvers.py#L29) | 18375 |
| [`_cpu_matrix_lanes`](04_eigensolvers.py#L38) | 18384 |
| [`_torch_band_solve`](04_eigensolvers.py#L44) | 18390 |
| [`_BandHermitianEigh`](04_eigensolvers.py#L78) | 18424 |
| [`_BandHermitianEigh.forward`](04_eigensolvers.py#L80) | 18426 |
| [`_BandHermitianEigh.backward`](04_eigensolvers.py#L89) | 18435 |
| [`_band_eigh`](04_eigensolvers.py#L100) | 18446 |
| [`_mlx_metric_inverse`](04_eigensolvers.py#L110) | 18456 |
| [`_band_reduced_mlx`](04_eigensolvers.py#L131) | 18477 |
| [`_mlx_ds_kernels`](04_eigensolvers.py#L440) | 18786 |
| [`_mlx_ds_reduce`](04_eigensolvers.py#L449) | 18795 |
| [`_mlx_ds_real_frame`](04_eigensolvers.py#L470) | 18816 |
| [`_mlx_ds_verified_frame`](04_eigensolvers.py#L482) | 18828 |
| [`_mlx_ds_tile`](04_eigensolvers.py#L515) | 18861 |
| [`_mlx_ds_supported`](04_eigensolvers.py#L559) | 18905 |
| [`_mlx_ds_eligible`](04_eigensolvers.py#L566) | 18912 |
| [`_mlx_ds_solve`](04_eigensolvers.py#L580) | 18926 |
| [`_band_inference_frame`](04_eigensolvers.py#L619) | 18965 |
| [`_band_values`](04_eigensolvers.py#L627) | 18973 |
| [`_mlx_cpu_lanes`](04_eigensolvers.py#L647) | 18993 |
| [`_mlx_linalg_lane`](04_eigensolvers.py#L657) | 19003 |
| [`_mlx_band_parts`](04_eigensolvers.py#L662) | 19008 |
| [`_band_metric_slice`](04_eigensolvers.py#L673) | 19019 |
| [`_mlx_band_eigh_forward`](04_eigensolvers.py#L677) | 19023 |
| [`_mlx_band_eigh_tile`](04_eigensolvers.py#L693) | 19039 |
| [`_band_population_block`](04_eigensolvers.py#L717) | 19063 |

</details>

## Band projections, occupations and paths through reciprocal space

<details>
<summary>Definitions in 05_populations.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_band_project`](05_populations.py#L3) | 19095 |
| [`_band_pad_stack`](05_populations.py#L26) | 19118 |
| [`_GuardedEPCFrame`](05_populations.py#L38) | 19130 |
| [`_GuardedEPCFrame.forward`](05_populations.py#L41) | 19133 |
| [`_GuardedEPCFrame.backward`](05_populations.py#L50) | 19142 |
| [`_epc_bloch_frame`](05_populations.py#L57) | 19149 |
| [`_band_supervision_only`](05_populations.py#L84) | 19176 |
| [`_score_band_levels`](05_populations.py#L94) | 19186 |
| [`_band_population_trace`](05_populations.py#L106) | 19198 |
| [`_mlx_band_populations`](05_populations.py#L120) | 19212 |
| [`_band_partition`](05_populations.py#L129) | 19221 |
| [`_mlx_val_kernels`](05_populations.py#L293) | 19385 |
| [`_mlx_val_roots`](05_populations.py#L303) | 19395 |
| [`_mlx_val_levels`](05_populations.py#L336) | 19428 |
| [`_mlx_val_vectors`](05_populations.py#L354) | 19446 |
| [`_mlx_val_density`](05_populations.py#L389) | 19481 |
| [`_val_population_span`](05_populations.py#L454) | 19546 |
| [`_val_population_stable`](05_populations.py#L469) | 19561 |
| [`_mlx_val_path`](05_populations.py#L476) | 19568 |
| [`_val_record_work`](05_populations.py#L537) | 19629 |
| [`_mlx_validation_spectrum`](05_populations.py#L547) | 19639 |
| [`_mlx_trace_panel`](05_populations.py#L569) | 19661 |
| [`_mlx_band_panels`](05_populations.py#L584) | 19676 |
| [`_mlx_panel_blocks`](05_populations.py#L609) | 19701 |
| [`_mlx_panel_frames`](05_populations.py#L622) | 19714 |
| [`_mlx_merged_spectra`](05_populations.py#L646) | 19738 |
| [`_band_spectral_tiles`](05_populations.py#L677) | 19769 |
| [`_band_observables`](05_populations.py#L746) | 19838 |
| [`_band_path_population`](05_populations.py#L866) | 19958 |
| [`_band_teacher`](05_populations.py#L874) | 19966 |
| [`_frozen_band_teacher`](05_populations.py#L880) | 19972 |
| [`_band_training_teacher`](05_populations.py#L915) | 20007 |
| [`_band_clusters`](05_populations.py#L978) | 20070 |
| [`block_wavefunction_alignment_loss`](05_populations.py#L985) | 20077 |

</details>
