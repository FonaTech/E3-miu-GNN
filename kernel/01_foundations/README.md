# Runtime and atomic data

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_imports.py`](01_imports.py) | 1–366 | Imports, numerical context and optional dependencies |
| [`02_runtime.py`](02_runtime.py) | 367–959 | Device selection, units, runtime settings and utilities |
| [`03_structures.py`](03_structures.py) | 960–1366 | Dataset keys, extended XYZ frames and labels |
| [`04_graphs.py`](04_graphs.py) | 1367–2228 | Atomic configurations, neighbor lists and graph construction |
| [`05_schema.py`](05_schema.py) | 2229–2831 | Structure and atom labels, physical units and split identifiers |
| [`06_hdf5.py`](06_hdf5.py) | 2832–3523 | HDF5 iteration, streaming plans and subset selection |
| [`07_quantum_records.py`](07_quantum_records.py) | 3524–4716 | Orbital, spectral and electron–phonon reference records |

## Imports, numerical context and optional dependencies

<details>
<summary>Definitions in 01_imports.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_isolated_torch_runtime`](01_imports.py#L323) | 323 |
| [`_temporary_default_dtype`](01_imports.py#L339) | 339 |

</details>

## Device selection, units, runtime settings and utilities

<details>
<summary>Definitions in 02_runtime.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_now`](02_runtime.py#L9) | 375 |
| [`set_default_dtype`](02_runtime.py#L14) | 380 |
| [`_mps_is_available`](02_runtime.py#L26) | 392 |
| [`_default_device_name`](02_runtime.py#L33) | 399 |
| [`_mlx_is_available`](02_runtime.py#L48) | 414 |
| [`set_compute_engine`](02_runtime.py#L52) | 418 |
| [`compute_engine`](02_runtime.py#L63) | 429 |
| [`compute_engine_scope`](02_runtime.py#L69) | 435 |
| [`_engine_note`](02_runtime.py#L83) | 449 |
| [`_mlx_forward`](02_runtime.py#L89) | 455 |
| [`_process_rss_bytes`](02_runtime.py#L105) | 471 |
| [`_process_footprint_bytes`](02_runtime.py#L117) | 483 |
| [`_memory_summary`](02_runtime.py#L148) | 514 |
| [`_memory_snapshot`](02_runtime.py#L162) | 528 |
| [`_memory_pressure_reason`](02_runtime.py#L242) | 608 |
| [`resolve_device`](02_runtime.py#L300) | 666 |
| [`_available_cpu_threads`](02_runtime.py#L328) | 694 |
| [`_parse_cpu_threads`](02_runtime.py#L341) | 707 |
| [`_resolve_cpu_thread_policy`](02_runtime.py#L368) | 734 |
| [`_configure_torch_cpu_threads`](02_runtime.py#L400) | 766 |
| [`parse_vector3`](02_runtime.py#L417) | 783 |
| [`parse_matrix3x3`](02_runtime.py#L451) | 817 |
| [`parse_square_matrix`](02_runtime.py#L495) | 861 |
| [`_parse_pbc`](02_runtime.py#L524) | 890 |
| [`_open_text`](02_runtime.py#L555) | 921 |
| [`_parse_properties_spec`](02_runtime.py#L570) | 936 |

</details>

## Dataset keys, extended XYZ frames and labels

<details>
<summary>Definitions in 03_structures.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetKeys`](03_structures.py#L10) | 969 |
| [`ExtXYZFrame`](03_structures.py#L58) | 1017 |
| [`_extxyz_lattice`](03_structures.py#L120) | 1079 |
| [`load_extxyz_frames`](03_structures.py#L133) | 1092 |

</details>

## Atomic configurations, neighbor lists and graph construction

<details>
<summary>Definitions in 04_graphs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AtomicNumberTable`](04_graphs.py#L8) | 1374 |
| [`AtomicNumberTable.__init__`](04_graphs.py#L19) | 1385 |
| [`AtomicNumberTable.__len__`](04_graphs.py#L22) | 1388 |
| [`_fast_nonperiodic_neighborhood`](04_graphs.py#L26) | 1392 |
| [`Configuration`](04_graphs.py#L79) | 1445 |
| [`_sheet_mandel_basis`](04_graphs.py#L108) | 1474 |
| [`_sheet_label_frame`](04_graphs.py#L114) | 1480 |
| [`_stiffness_sheet_to_model_frame`](04_graphs.py#L122) | 1488 |
| [`_clean_masked_label`](04_graphs.py#L226) | 1592 |
| [`_set_energy_label`](04_graphs.py#L244) | 1610 |
| [`_validate_polarization_origins`](04_graphs.py#L252) | 1618 |
| [`_set_polarization_origins`](04_graphs.py#L263) | 1629 |
| [`AtomicData`](04_graphs.py#L274) | 1640 |
| [`AtomicData.from_config`](04_graphs.py#L286) | 1652 |
| [`_configuration_neighbor_topology`](04_graphs.py#L605) | 1971 |
| [`load_extxyz_configurations`](04_graphs.py#L649) | 2015 |
| [`fit_atomic_energies_from_configs`](04_graphs.py#L773) | 2139 |
| [`_prepare_legacy_dataset_role`](04_graphs.py#L822) | 2188 |
| [`_field_graph`](04_graphs.py#L846) | 2212 |
| [`configs_to_atomicdata_list`](04_graphs.py#L852) | 2218 |

</details>

## Structure and atom labels, physical units and split identifiers

<details>
<summary>Definitions in 05_schema.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_validate_reference_eigensystem_numpy`](05_schema.py#L209) | 2437 |
| [`_wavefunction_dimension_from_hdf5_labels`](05_schema.py#L282) | 2510 |
| [`_wavefunction_dimension_from_configurations`](05_schema.py#L303) | 2531 |
| [`_propagate_wavefunction_dimension`](05_schema.py#L348) | 2576 |
| [`sha256_file`](05_schema.py#L359) | 2587 |
| [`stable_split`](05_schema.py#L371) | 2599 |
| [`_load_dataset_preparation_module`](05_schema.py#L434) | 2662 |
| [`__getattr__`](05_schema.py#L461) | 2689 |
| [`_hdf5_structure_index`](05_schema.py#L478) | 2706 |
| [`_hdf5_label_weights`](05_schema.py#L532) | 2760 |
| [`_apply_hdf5_weights`](05_schema.py#L547) | 2775 |
| [`_read_polarization_origins`](05_schema.py#L553) | 2781 |
| [`_normalize_spin_derivative`](05_schema.py#L592) | 2820 |

</details>

## HDF5 iteration, streaming plans and subset selection

<details>
<summary>Definitions in 06_hdf5.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`iter_hdf5_configurations`](06_hdf5.py#L3) | 2834 |
| [`load_hdf5_configurations`](06_hdf5.py#L129) | 2960 |
| [`_stat_identity`](06_hdf5.py#L149) | 2980 |
| [`_source_identity`](06_hdf5.py#L153) | 2984 |
| [`_source_key`](06_hdf5.py#L157) | 2988 |
| [`_stream_key`](06_hdf5.py#L162) | 2993 |
| [`_frame_key`](06_hdf5.py#L166) | 2997 |
| [`_graph_key`](06_hdf5.py#L173) | 3004 |
| [`_compact_unsigned_dtype_for_upper_bound`](06_hdf5.py#L184) | 3015 |
| [`_encode_bitwise_shift_dictionary`](06_hdf5.py#L198) | 3029 |
| [`HDF5StreamPlan`](06_hdf5.py#L229) | 3060 |
| [`HDF5StreamPlan.selected_indices`](06_hdf5.py#L253) | 3084 |
| [`_curriculum_role_matches`](06_hdf5.py#L261) | 3092 |
| [`_filter_hdf5_stream_plan_for_mode`](06_hdf5.py#L282) | 3113 |
| [`_group_stratified_hdf5_sample_indices`](06_hdf5.py#L362) | 3193 |
| [`_gap_classes_numpy`](06_hdf5.py#L405) | 3236 |
| [`_shared_gap_axis`](06_hdf5.py#L415) | 3246 |
| [`_count_gap_axes`](06_hdf5.py#L425) | 3256 |
| [`_training_gap_counts`](06_hdf5.py#L433) | 3264 |
| [`_hdf5_optical_grids`](06_hdf5.py#L447) | 3278 |
| [`prepare_hdf5_stream_plan`](06_hdf5.py#L471) | 3302 |
| [`_hdf5_elements_for_indices`](06_hdf5.py#L663) | 3494 |

</details>

## Orbital, spectral and electron–phonon reference records

<details>
<summary>Definitions in 07_quantum_records.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_QuantumRecord`](07_quantum_records.py#L35) | 3558 |
| [`_QuantumRecord.epc`](07_quantum_records.py#L55) | 3578 |
| [`_quantum_groups`](07_quantum_records.py#L59) | 3582 |
| [`_quantum_field`](07_quantum_records.py#L69) | 3592 |
| [`_quantum_layout`](07_quantum_records.py#L127) | 3650 |
| [`_quantum_selection`](07_quantum_records.py#L144) | 3667 |
| [`_quantum_support`](07_quantum_records.py#L156) | 3679 |
| [`_quantum_csr_index`](07_quantum_records.py#L191) | 3714 |
| [`_band_occupation_count`](07_quantum_records.py#L212) | 3735 |
| [`_quantum_axis_indices`](07_quantum_records.py#L222) | 3745 |
| [`_local_orbital_order`](07_quantum_records.py#L232) | 3755 |
| [`_quantum_frame`](07_quantum_records.py#L237) | 3760 |
| [`_align_quantum_reference`](07_quantum_records.py#L397) | 3920 |
| [`_short_dynamical_reference`](07_quantum_records.py#L488) | 4011 |
| [`_electronic_optical_inputs`](07_quantum_records.py#L536) | 4059 |
| [`_optical_observation_metadata`](07_quantum_records.py#L562) | 4085 |
| [`_merge_linear_metadata`](07_quantum_records.py#L607) | 4130 |
| [`_read_quantum_record`](07_quantum_records.py#L614) | 4137 |
| [`_quantum_records`](07_quantum_records.py#L857) | 4380 |
| [`_quantum_requested`](07_quantum_records.py#L862) | 4385 |
| [`_quantum_sockets`](07_quantum_records.py#L873) | 4396 |
| [`_observed_rows`](07_quantum_records.py#L880) | 4403 |
| [`_component_observations`](07_quantum_records.py#L895) | 4418 |
| [`_hdf5_observation_counts`](07_quantum_records.py#L912) | 4435 |
| [`_hdf5_component_axes`](07_quantum_records.py#L920) | 4443 |
| [`_read_hdf5_electronic_labels`](07_quantum_records.py#L948) | 4471 |
| [`_read_hdf5_configuration_at`](07_quantum_records.py#L1006) | 4529 |
| [`_read_hdf5_configurations_at`](07_quantum_records.py#L1066) | 4589 |

</details>
