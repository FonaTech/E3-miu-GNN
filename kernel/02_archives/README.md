# Dataset preparation and sampling

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_energy_references.py`](01_energy_references.py) | 4717–4977 | Elemental energies and source-specific energy offsets |
| [`02_topology.py`](02_topology.py) | 4978–6048 | Neighbor caches and composite index maps |
| [`03_datasets.py`](03_datasets.py) | 6049–6433 | Composite topology construction and graph datasets |
| [`04_streams.py`](04_streams.py) | 6434–7298 | Byte streams, composite archives and indexing |
| [`05_ingestion.py`](05_ingestion.py) | 7299–7911 | Prefetching, record validation and OMat24 ingestion |
| [`06_capabilities.py`](06_capabilities.py) | 7912–8631 | Available labels, training options and batch sizing |
| [`07_model_selection.py`](07_model_selection.py) | 8632–9073 | Architecture options, parameter counts and in-memory graphs |
| [`08_reductions.py`](08_reductions.py) | 9074–9614 | Segment reductions, weights and robust losses |
| [`09_stress_targets.py`](09_stress_targets.py) | 9615–9893 | Dimensional stress components and spectral controls |

## Elemental energies and source-specific energy offsets

<details>
<summary>Definitions in 01_energy_references.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_hdf5_plan`](01_energy_references.py#L3) | 4719 |
| [`_hdf5_element_count_blocks`](01_energy_references.py#L56) | 4772 |
| [`_solve_reference_offset_table`](01_energy_references.py#L77) | 4793 |
| [`_fit_hdf5_reference_offsets`](01_energy_references.py#L122) | 4838 |
| [`_fit_config_reference_offsets`](01_energy_references.py#L191) | 4907 |
| [`_topology_cache_spec`](01_energy_references.py#L239) | 4955 |

</details>

## Neighbor caches and composite index maps

<details>
<summary>Definitions in 02_topology.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_default_topology_cache_directory`](02_topology.py#L3) | 4980 |
| [`build_hdf5_topology_cache`](02_topology.py#L12) | 4989 |
| [`_CompositeGlobalIdSequence`](02_topology.py#L371) | 5348 |
| [`_CompositeGlobalIdSequence.__init__`](02_topology.py#L374) | 5351 |
| [`_CompositeGlobalIdSequence.__len__`](02_topology.py#L387) | 5364 |
| [`_CompositeGlobalIdSequence.__getitem__`](02_topology.py#L390) | 5367 |
| [`_TopologyCacheRowMapping`](02_topology.py#L442) | 5419 |
| [`_TopologyCacheRowMapping.__init__`](02_topology.py#L448) | 5425 |
| [`_TopologyCacheRowMapping.__len__`](02_topology.py#L468) | 5445 |
| [`_TopologyCacheRowMapping._validate_position`](02_topology.py#L471) | 5448 |
| [`_TopologyCacheRowMapping._resolve_block`](02_topology.py#L477) | 5454 |
| [`_TopologyCacheRowMapping.__getitem__`](02_topology.py#L512) | 5489 |
| [`_TopologyEdgeCountView`](02_topology.py#L543) | 5520 |
| [`_TopologyEdgeCountView.__init__`](02_topology.py#L546) | 5523 |
| [`_TopologyEdgeCountView.__len__`](02_topology.py#L552) | 5529 |
| [`_TopologyEdgeCountView.__getitem__`](02_topology.py#L555) | 5532 |
| [`_TopologyEdgeCountView.__iter__`](02_topology.py#L562) | 5539 |
| [`_TopologyEdgeCountView.sum`](02_topology.py#L568) | 5545 |
| [`_TopologyCacheView`](02_topology.py#L596) | 5573 |
| [`_TopologyCacheView.__init__`](02_topology.py#L607) | 5584 |
| [`_TopologyCacheView._register_dataset`](02_topology.py#L665) | 5642 |
| [`_TopologyCacheView._ensure`](02_topology.py#L678) | 5655 |
| [`_TopologyCacheView._value`](02_topology.py#L708) | 5685 |
| [`_TopologyCacheView._slice`](02_topology.py#L714) | 5691 |
| [`_TopologyCacheView._indexed`](02_topology.py#L720) | 5697 |
| [`_TopologyCacheView._has_dataset`](02_topology.py#L735) | 5712 |
| [`_TopologyCacheView._resolved_cache_rows`](02_topology.py#L743) | 5720 |
| [`_TopologyCacheView.topology`](02_topology.py#L754) | 5731 |
| [`_TopologyCacheView.topologies`](02_topology.py#L759) | 5736 |
| [`_TopologyCacheView._topology_from_row`](02_topology.py#L770) | 5747 |
| [`_TopologyCacheView.close`](02_topology.py#L805) | 5782 |
| [`_TopologyCacheView.__del__`](02_topology.py#L829) | 5806 |
| [`_composite_global_ids`](02_topology.py#L833) | 5810 |
| [`_topology_cache_valid`](02_topology.py#L846) | 5823 |
| [`_build_topology_cache_from_getter`](02_topology.py#L888) | 5865 |

</details>

## Composite topology construction and graph datasets

<details>
<summary>Definitions in 03_datasets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_composite_topology_cache`](03_datasets.py#L3) | 6051 |
| [`_zero_vacuum_sheet_mask`](03_datasets.py#L92) | 6140 |
| [`_is_zero_vacuum_sheet`](03_datasets.py#L102) | 6150 |
| [`_padded_sheet_cell`](03_datasets.py#L108) | 6156 |
| [`_pad_zero_vacuum_graph`](03_datasets.py#L122) | 6170 |
| [`_apply_vacuum_policy`](03_datasets.py#L135) | 6183 |
| [`_pad_zero_vacuum_graph_list`](03_datasets.py#L151) | 6199 |
| [`_count_zero_vacuum_sheets_hdf5`](03_datasets.py#L157) | 6205 |
| [`_zero_vacuum_preflight`](03_datasets.py#L178) | 6226 |
| [`HDF5AtomicDataDataset`](03_datasets.py#L216) | 6264 |
| [`HDF5AtomicDataDataset.__init__`](03_datasets.py#L219) | 6267 |
| [`HDF5AtomicDataDataset.__len__`](03_datasets.py#L254) | 6302 |
| [`HDF5AtomicDataDataset._attach_topology_view`](03_datasets.py#L257) | 6305 |
| [`HDF5AtomicDataDataset._sync_topology_compatibility_attributes`](03_datasets.py#L267) | 6315 |
| [`HDF5AtomicDataDataset._ensure_handles`](03_datasets.py#L284) | 6332 |
| [`HDF5AtomicDataDataset.__getitem__`](03_datasets.py#L315) | 6363 |
| [`HDF5AtomicDataDataset.__getitems__`](03_datasets.py#L318) | 6366 |
| [`HDF5AtomicDataDataset.close`](03_datasets.py#L343) | 6391 |
| [`HDF5AtomicDataDataset.__getstate__`](03_datasets.py#L369) | 6417 |
| [`HDF5AtomicDataDataset.__del__`](03_datasets.py#L384) | 6432 |

</details>

## Byte streams, composite archives and indexing

<details>
<summary>Definitions in 04_streams.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CompositeStreamPlan`](04_streams.py#L4) | 6437 |
| [`_HDF5ByteStream`](04_streams.py#L29) | 6462 |
| [`_HDF5ByteStream.__init__`](04_streams.py#L32) | 6465 |
| [`_HDF5ByteStream.readable`](04_streams.py#L38) | 6471 |
| [`_HDF5ByteStream.seekable`](04_streams.py#L41) | 6474 |
| [`_HDF5ByteStream.tell`](04_streams.py#L44) | 6477 |
| [`_HDF5ByteStream.seek`](04_streams.py#L47) | 6480 |
| [`_HDF5ByteStream.read`](04_streams.py#L58) | 6491 |
| [`_HDF5ByteStream.readinto`](04_streams.py#L70) | 6503 |
| [`_deterministic_subsample_indices`](04_streams.py#L76) | 6509 |
| [`_flatnonzero_uint32`](04_streams.py#L94) | 6527 |
| [`prepare_composite_stream_plan`](04_streams.py#L110) | 6543 |
| [`_CompositeAtomCountView`](04_streams.py#L259) | 6692 |
| [`_CompositeAtomCountView.__init__`](04_streams.py#L262) | 6695 |
| [`_CompositeAtomCountView.__len__`](04_streams.py#L279) | 6712 |
| [`_CompositeAtomCountView.__getitem__`](04_streams.py#L282) | 6715 |
| [`_CompositeAtomCountView.sum`](04_streams.py#L335) | 6768 |
| [`_CompositeRoleSequence`](04_streams.py#L369) | 6802 |
| [`_CompositeRoleSequence.__init__`](04_streams.py#L372) | 6805 |
| [`_CompositeRoleSequence.__len__`](04_streams.py#L378) | 6811 |
| [`_CompositeRoleSequence.__getitem__`](04_streams.py#L381) | 6814 |
| [`CompositeAtomicDataDataset`](04_streams.py#L402) | 6835 |
| [`CompositeAtomicDataDataset.__init__`](04_streams.py#L405) | 6838 |
| [`CompositeAtomicDataDataset.__len__`](04_streams.py#L444) | 6877 |
| [`CompositeAtomicDataDataset._ensure_handles`](04_streams.py#L447) | 6880 |
| [`CompositeAtomicDataDataset.attach_topology_cache`](04_streams.py#L457) | 6890 |
| [`CompositeAtomicDataDataset._parquet_file`](04_streams.py#L478) | 6911 |
| [`CompositeAtomicDataDataset._parquet_row`](04_streams.py#L497) | 6930 |
| [`CompositeAtomicDataDataset._configuration_at`](04_streams.py#L595) | 7028 |
| [`CompositeAtomicDataDataset._packed_configurations_at`](04_streams.py#L673) | 7106 |
| [`CompositeAtomicDataDataset.__getitem__`](04_streams.py#L792) | 7225 |
| [`CompositeAtomicDataDataset.__getitems__`](04_streams.py#L806) | 7239 |
| [`CompositeAtomicDataDataset._close_source_handles`](04_streams.py#L831) | 7264 |
| [`CompositeAtomicDataDataset.close`](04_streams.py#L845) | 7278 |
| [`CompositeAtomicDataDataset.__getstate__`](04_streams.py#L853) | 7286 |
| [`CompositeAtomicDataDataset.__del__`](04_streams.py#L864) | 7297 |

</details>

## Prefetching, record validation and OMat24 ingestion

<details>
<summary>Definitions in 05_ingestion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_composite_plan`](05_ingestion.py#L3) | 7301 |
| [`_ThreadPrefetchLoader`](05_ingestion.py#L36) | 7334 |
| [`_ThreadPrefetchLoader.__init__`](05_ingestion.py#L39) | 7337 |
| [`_ThreadPrefetchLoader.__len__`](05_ingestion.py#L43) | 7341 |
| [`_ThreadPrefetchLoader.__getattr__`](05_ingestion.py#L46) | 7344 |
| [`_ThreadPrefetchLoader.__iter__`](05_ingestion.py#L49) | 7347 |
| [`_validate_configuration`](05_ingestion.py#L92) | 7390 |
| [`_omat24_material_id`](05_ingestion.py#L216) | 7514 |
| [`_omat24_corpus_name_from_path`](05_ingestion.py#L223) | 7521 |
| [`_omat24_configuration_from_row`](05_ingestion.py#L229) | 7527 |
| [`_large_curriculum_role`](05_ingestion.py#L291) | 7589 |
| [`_resolve_composite_source`](05_ingestion.py#L318) | 7616 |
| [`inspect_composite_dataset`](05_ingestion.py#L323) | 7621 |

</details>

## Available labels, training options and batch sizing

<details>
<summary>Definitions in 06_capabilities.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`inspect_dataset_capabilities`](06_capabilities.py#L36) | 7947 |
| [`architecture_switch_availability`](06_capabilities.py#L192) | 8103 |
| [`_architecture_value`](06_capabilities.py#L346) | 8257 |
| [`_parameter_value`](06_capabilities.py#L352) | 8263 |
| [`_live_numeric_parameter`](06_capabilities.py#L358) | 8269 |
| [`_plan_structure_batches`](06_capabilities.py#L382) | 8293 |
| [`_count_ordered_structure_batch_chunks`](06_capabilities.py#L412) | 8323 |
| [`architecture_parameter_relevance`](06_capabilities.py#L442) | 8353 |
| [`dataset_loss_parameter_availability`](06_capabilities.py#L580) | 8491 |
| [`architecture_locked_search_exclusions`](06_capabilities.py#L610) | 8521 |
| [`dynamic_parameter_reference_ranges`](06_capabilities.py#L635) | 8546 |

</details>

## Architecture options, parameter counts and in-memory graphs

<details>
<summary>Definitions in 07_model_selection.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`dynamic_architecture_search_space`](07_model_selection.py#L3) | 8634 |
| [`estimate_model_parameter_count`](07_model_selection.py#L79) | 8710 |
| [`get_neighborhood`](07_model_selection.py#L125) | 8756 |
| [`avg_num_neighbors_from_configs`](07_model_selection.py#L151) | 8782 |
| [`fit_atomic_energies`](07_model_selection.py#L164) | 8795 |
| [`split_train_val`](07_model_selection.py#L179) | 8810 |
| [`_is_hdf5_path`](07_model_selection.py#L190) | 8821 |
| [`_hdf5_schema`](07_model_selection.py#L194) | 8825 |
| [`_is_composite_hdf5_path`](07_model_selection.py#L204) | 8835 |
| [`load_configurations_auto`](07_model_selection.py#L208) | 8839 |
| [`subsample_configurations_grouped`](07_model_selection.py#L253) | 8884 |
| [`split_configurations_grouped`](07_model_selection.py#L281) | 8912 |
| [`AtomicDataDataset`](07_model_selection.py#L349) | 8980 |
| [`AtomicDataDataset.__init__`](07_model_selection.py#L355) | 8986 |
| [`AtomicDataDataset.__len__`](07_model_selection.py#L360) | 8991 |
| [`AtomicDataDataset.__getitem__`](07_model_selection.py#L363) | 8994 |
| [`_as_bool_tensor`](07_model_selection.py#L401) | 9032 |
| [`scatter_sum`](07_model_selection.py#L412) | 9043 |

</details>

## Segment reductions, weights and robust losses

<details>
<summary>Definitions in 08_reductions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`scatter_mean`](08_reductions.py#L3) | 9076 |
| [`_reshape_batched_cell`](08_reductions.py#L30) | 9103 |
| [`minimal_image_relative_positions`](08_reductions.py#L50) | 9123 |
| [`_weighted_mse`](08_reductions.py#L95) | 9168 |
| [`wavefunction_alignment_loss`](08_reductions.py#L114) | 9187 |
| [`_weighted_huber`](08_reductions.py#L373) | 9446 |
| [`_configured_huber_or_mse`](08_reductions.py#L411) | 9484 |
| [`_configured_energy_loss`](08_reductions.py#L420) | 9493 |
| [`_mechanical_norm_loss`](08_reductions.py#L424) | 9497 |
| [`_configured_force_loss`](08_reductions.py#L455) | 9528 |
| [`_symmetric_tensor_components`](08_reductions.py#L476) | 9549 |
| [`_configured_stress_loss`](08_reductions.py#L492) | 9565 |
| [`_volume_stress_mask`](08_reductions.py#L531) | 9604 |

</details>

## Dimensional stress components and spectral controls

<details>
<summary>Definitions in 09_stress_targets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dimensional_stress_components`](09_stress_targets.py#L3) | 9617 |
| [`_dimensional_stress_loss`](09_stress_targets.py#L27) | 9641 |
| [`_needs_dimensional_stress`](09_stress_targets.py#L72) | 9686 |
| [`_check_optical_tuning`](09_stress_targets.py#L133) | 9747 |
| [`_closure_control`](09_stress_targets.py#L173) | 9787 |
| [`_ipa_reference_value`](09_stress_targets.py#L200) | 9814 |
| [`_ipa_reference_choice`](09_stress_targets.py#L208) | 9822 |
| [`_quantum_model_options`](09_stress_targets.py#L213) | 9827 |
| [`_shg_reference`](09_stress_targets.py#L254) | 9868 |
| [`_shg_axis_flags`](09_stress_targets.py#L262) | 9876 |
| [`_compatible_spin_cutoff`](09_stress_targets.py#L271) | 9885 |

</details>
