# Runtime and atomic data

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_imports.py`](01_imports.py) | 1–373 | Imports, numerical context and optional dependencies |
| [`02_runtime.py`](02_runtime.py) | 374–966 | Device selection, units, runtime settings and utilities |
| [`03_structures.py`](03_structures.py) | 967–1368 | Dataset keys, extended XYZ frames and labels |
| [`04_graphs.py`](04_graphs.py) | 1369–2207 | Atomic configurations, neighbour lists and graph construction |
| [`05_schema.py`](05_schema.py) | 2208–2676 | Structure and atom labels, physical units and split identifiers |
| [`06_hdf5.py`](06_hdf5.py) | 2677–3378 | HDF5 iteration, streaming plans and subset selection |
| [`07_quantum_records.py`](07_quantum_records.py) | 3379–4540 | Orbital, spectral and electron–phonon reference records |

## Imports, numerical context and optional dependencies

<details>
<summary>Definitions in 01_imports.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_isolated_torch_runtime`](01_imports.py#L330) | 330 |
| [`_temporary_default_dtype`](01_imports.py#L346) | 346 |

</details>

## Device selection, units, runtime settings and utilities

<details>
<summary>Definitions in 02_runtime.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_now`](02_runtime.py#L9) | 382 |
| [`set_default_dtype`](02_runtime.py#L14) | 387 |
| [`_mps_is_available`](02_runtime.py#L26) | 399 |
| [`_default_device_name`](02_runtime.py#L33) | 406 |
| [`_mlx_is_available`](02_runtime.py#L48) | 421 |
| [`set_compute_engine`](02_runtime.py#L52) | 425 |
| [`compute_engine`](02_runtime.py#L63) | 436 |
| [`compute_engine_scope`](02_runtime.py#L69) | 442 |
| [`_engine_note`](02_runtime.py#L83) | 456 |
| [`_mlx_forward`](02_runtime.py#L89) | 462 |
| [`_process_rss_bytes`](02_runtime.py#L105) | 478 |
| [`_process_footprint_bytes`](02_runtime.py#L117) | 490 |
| [`_memory_summary`](02_runtime.py#L148) | 521 |
| [`_memory_snapshot`](02_runtime.py#L162) | 535 |
| [`_memory_pressure_reason`](02_runtime.py#L242) | 615 |
| [`resolve_device`](02_runtime.py#L300) | 673 |
| [`_available_cpu_threads`](02_runtime.py#L328) | 701 |
| [`_parse_cpu_threads`](02_runtime.py#L341) | 714 |
| [`_resolve_cpu_thread_policy`](02_runtime.py#L368) | 741 |
| [`_configure_torch_cpu_threads`](02_runtime.py#L400) | 773 |
| [`parse_vector3`](02_runtime.py#L417) | 790 |
| [`parse_matrix3x3`](02_runtime.py#L451) | 824 |
| [`parse_square_matrix`](02_runtime.py#L495) | 868 |
| [`_parse_pbc`](02_runtime.py#L524) | 897 |
| [`_open_text`](02_runtime.py#L555) | 928 |
| [`_parse_properties_spec`](02_runtime.py#L570) | 943 |

</details>

## Dataset keys, extended XYZ frames and labels

<details>
<summary>Definitions in 03_structures.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`DatasetKeys`](03_structures.py#L10) | 976 |
| [`ExtXYZFrame`](03_structures.py#L58) | 1024 |
| [`_extxyz_lattice`](03_structures.py#L120) | 1086 |
| [`load_extxyz_frames`](03_structures.py#L133) | 1099 |

</details>

## Atomic configurations, neighbour lists and graph construction

<details>
<summary>Definitions in 04_graphs.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`AtomicNumberTable`](04_graphs.py#L8) | 1376 |
| [`AtomicNumberTable.__init__`](04_graphs.py#L19) | 1387 |
| [`AtomicNumberTable.__len__`](04_graphs.py#L22) | 1390 |
| [`_fast_nonperiodic_neighborhood`](04_graphs.py#L26) | 1394 |
| [`Configuration`](04_graphs.py#L79) | 1447 |
| [`_sheet_mandel_basis`](04_graphs.py#L108) | 1476 |
| [`_sheet_label_frame`](04_graphs.py#L114) | 1482 |
| [`_stiffness_sheet_to_model_frame`](04_graphs.py#L122) | 1490 |
| [`_clean_masked_label`](04_graphs.py#L226) | 1594 |
| [`_set_energy_label`](04_graphs.py#L244) | 1612 |
| [`AtomicData`](04_graphs.py#L252) | 1620 |
| [`AtomicData.from_config`](04_graphs.py#L264) | 1632 |
| [`_configuration_neighbor_topology`](04_graphs.py#L582) | 1950 |
| [`load_extxyz_configurations`](04_graphs.py#L626) | 1994 |
| [`fit_atomic_energies_from_configs`](04_graphs.py#L750) | 2118 |
| [`_prepare_legacy_dataset_role`](04_graphs.py#L799) | 2167 |
| [`_field_graph`](04_graphs.py#L823) | 2191 |
| [`configs_to_atomicdata_list`](04_graphs.py#L829) | 2197 |

</details>

## Structure and atom labels, physical units and split identifiers

<details>
<summary>Definitions in 05_schema.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_validate_reference_eigensystem_numpy`](05_schema.py#L209) | 2416 |
| [`_wavefunction_dimension_from_hdf5_labels`](05_schema.py#L282) | 2489 |
| [`_wavefunction_dimension_from_configurations`](05_schema.py#L303) | 2510 |
| [`_propagate_wavefunction_dimension`](05_schema.py#L348) | 2555 |
| [`sha256_file`](05_schema.py#L359) | 2566 |
| [`stable_split`](05_schema.py#L371) | 2578 |
| [`_load_dataset_preparation_module`](05_schema.py#L434) | 2641 |
| [`__getattr__`](05_schema.py#L461) | 2668 |

</details>

## HDF5 iteration, streaming plans and subset selection

<details>
<summary>Definitions in 06_hdf5.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`iter_hdf5_configurations`](06_hdf5.py#L3) | 2679 |
| [`load_hdf5_configurations`](06_hdf5.py#L136) | 2812 |
| [`_stat_identity`](06_hdf5.py#L156) | 2832 |
| [`_source_identity`](06_hdf5.py#L160) | 2836 |
| [`_source_key`](06_hdf5.py#L164) | 2840 |
| [`_stream_key`](06_hdf5.py#L169) | 2845 |
| [`_frame_key`](06_hdf5.py#L173) | 2849 |
| [`_graph_key`](06_hdf5.py#L180) | 2856 |
| [`_compact_unsigned_dtype_for_upper_bound`](06_hdf5.py#L191) | 2867 |
| [`_encode_bitwise_shift_dictionary`](06_hdf5.py#L205) | 2881 |
| [`HDF5StreamPlan`](06_hdf5.py#L236) | 2912 |
| [`HDF5StreamPlan.selected_indices`](06_hdf5.py#L259) | 2935 |
| [`_curriculum_role_matches`](06_hdf5.py#L267) | 2943 |
| [`_filter_hdf5_stream_plan_for_mode`](06_hdf5.py#L288) | 2964 |
| [`_group_stratified_hdf5_sample_indices`](06_hdf5.py#L368) | 3044 |
| [`_gap_classes_numpy`](06_hdf5.py#L411) | 3087 |
| [`_shared_gap_axis`](06_hdf5.py#L421) | 3097 |
| [`_count_gap_axes`](06_hdf5.py#L431) | 3107 |
| [`_training_gap_counts`](06_hdf5.py#L439) | 3115 |
| [`_hdf5_optical_grids`](06_hdf5.py#L453) | 3129 |
| [`prepare_hdf5_stream_plan`](06_hdf5.py#L477) | 3153 |
| [`_hdf5_elements_for_indices`](06_hdf5.py#L673) | 3349 |

</details>

## Orbital, spectral and electron–phonon reference records

<details>
<summary>Definitions in 07_quantum_records.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_QuantumRecord`](07_quantum_records.py#L35) | 3413 |
| [`_QuantumRecord.epc`](07_quantum_records.py#L55) | 3433 |
| [`_quantum_groups`](07_quantum_records.py#L59) | 3437 |
| [`_quantum_field`](07_quantum_records.py#L69) | 3447 |
| [`_quantum_layout`](07_quantum_records.py#L127) | 3505 |
| [`_quantum_selection`](07_quantum_records.py#L144) | 3522 |
| [`_quantum_support`](07_quantum_records.py#L156) | 3534 |
| [`_quantum_csr_index`](07_quantum_records.py#L191) | 3569 |
| [`_band_occupation_count`](07_quantum_records.py#L212) | 3590 |
| [`_quantum_axis_indices`](07_quantum_records.py#L222) | 3600 |
| [`_local_orbital_order`](07_quantum_records.py#L232) | 3610 |
| [`_quantum_frame`](07_quantum_records.py#L237) | 3615 |
| [`_align_quantum_reference`](07_quantum_records.py#L397) | 3775 |
| [`_short_dynamical_reference`](07_quantum_records.py#L488) | 3866 |
| [`_electronic_optical_inputs`](07_quantum_records.py#L536) | 3914 |
| [`_optical_observation_metadata`](07_quantum_records.py#L562) | 3940 |
| [`_merge_linear_metadata`](07_quantum_records.py#L607) | 3985 |
| [`_read_quantum_record`](07_quantum_records.py#L614) | 3992 |
| [`_quantum_records`](07_quantum_records.py#L857) | 4235 |
| [`_quantum_requested`](07_quantum_records.py#L862) | 4240 |
| [`_quantum_sockets`](07_quantum_records.py#L873) | 4251 |
| [`_observed_rows`](07_quantum_records.py#L880) | 4258 |
| [`_component_observations`](07_quantum_records.py#L895) | 4273 |
| [`_hdf5_component_axes`](07_quantum_records.py#L912) | 4290 |
| [`_read_hdf5_electronic_labels`](07_quantum_records.py#L940) | 4318 |
| [`_read_hdf5_configuration_at`](07_quantum_records.py#L991) | 4369 |
| [`_read_hdf5_configurations_at`](07_quantum_records.py#L1048) | 4426 |

</details>
