# Dataset preparation and sampling

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_energy_references.py`](01_energy_references.py) | 4541–4801 | Elemental energies and source-specific energy offsets |
| [`02_topology.py`](02_topology.py) | 4802–5872 | Neighbour caches and composite index maps |
| [`03_datasets.py`](03_datasets.py) | 5873–6257 | Composite topology construction and graph datasets |
| [`04_streams.py`](04_streams.py) | 6258–7122 | Byte streams, composite archives and indexing |
| [`05_ingestion.py`](05_ingestion.py) | 7123–7724 | Prefetching, record validation and OMat24 ingestion |
| [`06_capabilities.py`](06_capabilities.py) | 7725–8447 | Available labels, training options and batch sizing |
| [`07_model_selection.py`](07_model_selection.py) | 8448–8891 | Architecture options, parameter counts and in-memory graphs |
| [`08_reductions.py`](08_reductions.py) | 8892–9432 | Segment reductions, weights and robust losses |
| [`09_stress_targets.py`](09_stress_targets.py) | 9433–9711 | Dimensional stress components and spectral controls |

## Elemental energies and source-specific energy offsets

<details>
<summary>Definitions in 01_energy_references.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_hdf5_plan`](01_energy_references.py#L3) | 4543 |
| [`_hdf5_element_count_blocks`](01_energy_references.py#L56) | 4596 |
| [`_solve_reference_offset_table`](01_energy_references.py#L77) | 4617 |
| [`_fit_hdf5_reference_offsets`](01_energy_references.py#L122) | 4662 |
| [`_fit_config_reference_offsets`](01_energy_references.py#L191) | 4731 |
| [`_topology_cache_spec`](01_energy_references.py#L239) | 4779 |

</details>

## Neighbour caches and composite index maps

<details>
<summary>Definitions in 02_topology.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_default_topology_cache_directory`](02_topology.py#L3) | 4804 |
| [`build_hdf5_topology_cache`](02_topology.py#L12) | 4813 |
| [`_CompositeGlobalIdSequence`](02_topology.py#L371) | 5172 |
| [`_CompositeGlobalIdSequence.__init__`](02_topology.py#L374) | 5175 |
| [`_CompositeGlobalIdSequence.__len__`](02_topology.py#L387) | 5188 |
| [`_CompositeGlobalIdSequence.__getitem__`](02_topology.py#L390) | 5191 |
| [`_TopologyCacheRowMapping`](02_topology.py#L442) | 5243 |
| [`_TopologyCacheRowMapping.__init__`](02_topology.py#L448) | 5249 |
| [`_TopologyCacheRowMapping.__len__`](02_topology.py#L468) | 5269 |
| [`_TopologyCacheRowMapping._validate_position`](02_topology.py#L471) | 5272 |
| [`_TopologyCacheRowMapping._resolve_block`](02_topology.py#L477) | 5278 |
| [`_TopologyCacheRowMapping.__getitem__`](02_topology.py#L512) | 5313 |
| [`_TopologyEdgeCountView`](02_topology.py#L543) | 5344 |
| [`_TopologyEdgeCountView.__init__`](02_topology.py#L546) | 5347 |
| [`_TopologyEdgeCountView.__len__`](02_topology.py#L552) | 5353 |
| [`_TopologyEdgeCountView.__getitem__`](02_topology.py#L555) | 5356 |
| [`_TopologyEdgeCountView.__iter__`](02_topology.py#L562) | 5363 |
| [`_TopologyEdgeCountView.sum`](02_topology.py#L568) | 5369 |
| [`_TopologyCacheView`](02_topology.py#L596) | 5397 |
| [`_TopologyCacheView.__init__`](02_topology.py#L607) | 5408 |
| [`_TopologyCacheView._register_dataset`](02_topology.py#L665) | 5466 |
| [`_TopologyCacheView._ensure`](02_topology.py#L678) | 5479 |
| [`_TopologyCacheView._value`](02_topology.py#L708) | 5509 |
| [`_TopologyCacheView._slice`](02_topology.py#L714) | 5515 |
| [`_TopologyCacheView._indexed`](02_topology.py#L720) | 5521 |
| [`_TopologyCacheView._has_dataset`](02_topology.py#L735) | 5536 |
| [`_TopologyCacheView._resolved_cache_rows`](02_topology.py#L743) | 5544 |
| [`_TopologyCacheView.topology`](02_topology.py#L754) | 5555 |
| [`_TopologyCacheView.topologies`](02_topology.py#L759) | 5560 |
| [`_TopologyCacheView._topology_from_row`](02_topology.py#L770) | 5571 |
| [`_TopologyCacheView.close`](02_topology.py#L805) | 5606 |
| [`_TopologyCacheView.__del__`](02_topology.py#L829) | 5630 |
| [`_composite_global_ids`](02_topology.py#L833) | 5634 |
| [`_topology_cache_valid`](02_topology.py#L846) | 5647 |
| [`_build_topology_cache_from_getter`](02_topology.py#L888) | 5689 |

</details>

## Composite topology construction and graph datasets

<details>
<summary>Definitions in 03_datasets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_composite_topology_cache`](03_datasets.py#L3) | 5875 |
| [`_zero_vacuum_sheet_mask`](03_datasets.py#L92) | 5964 |
| [`_is_zero_vacuum_sheet`](03_datasets.py#L102) | 5974 |
| [`_padded_sheet_cell`](03_datasets.py#L108) | 5980 |
| [`_pad_zero_vacuum_graph`](03_datasets.py#L122) | 5994 |
| [`_apply_vacuum_policy`](03_datasets.py#L135) | 6007 |
| [`_pad_zero_vacuum_graph_list`](03_datasets.py#L151) | 6023 |
| [`_count_zero_vacuum_sheets_hdf5`](03_datasets.py#L157) | 6029 |
| [`_zero_vacuum_preflight`](03_datasets.py#L178) | 6050 |
| [`HDF5AtomicDataDataset`](03_datasets.py#L216) | 6088 |
| [`HDF5AtomicDataDataset.__init__`](03_datasets.py#L219) | 6091 |
| [`HDF5AtomicDataDataset.__len__`](03_datasets.py#L254) | 6126 |
| [`HDF5AtomicDataDataset._attach_topology_view`](03_datasets.py#L257) | 6129 |
| [`HDF5AtomicDataDataset._sync_topology_compatibility_attributes`](03_datasets.py#L267) | 6139 |
| [`HDF5AtomicDataDataset._ensure_handles`](03_datasets.py#L284) | 6156 |
| [`HDF5AtomicDataDataset.__getitem__`](03_datasets.py#L315) | 6187 |
| [`HDF5AtomicDataDataset.__getitems__`](03_datasets.py#L318) | 6190 |
| [`HDF5AtomicDataDataset.close`](03_datasets.py#L343) | 6215 |
| [`HDF5AtomicDataDataset.__getstate__`](03_datasets.py#L369) | 6241 |
| [`HDF5AtomicDataDataset.__del__`](03_datasets.py#L384) | 6256 |

</details>

## Byte streams, composite archives and indexing

<details>
<summary>Definitions in 04_streams.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CompositeStreamPlan`](04_streams.py#L4) | 6261 |
| [`_HDF5ByteStream`](04_streams.py#L29) | 6286 |
| [`_HDF5ByteStream.__init__`](04_streams.py#L32) | 6289 |
| [`_HDF5ByteStream.readable`](04_streams.py#L38) | 6295 |
| [`_HDF5ByteStream.seekable`](04_streams.py#L41) | 6298 |
| [`_HDF5ByteStream.tell`](04_streams.py#L44) | 6301 |
| [`_HDF5ByteStream.seek`](04_streams.py#L47) | 6304 |
| [`_HDF5ByteStream.read`](04_streams.py#L58) | 6315 |
| [`_HDF5ByteStream.readinto`](04_streams.py#L70) | 6327 |
| [`_deterministic_subsample_indices`](04_streams.py#L76) | 6333 |
| [`_flatnonzero_uint32`](04_streams.py#L94) | 6351 |
| [`prepare_composite_stream_plan`](04_streams.py#L110) | 6367 |
| [`_CompositeAtomCountView`](04_streams.py#L259) | 6516 |
| [`_CompositeAtomCountView.__init__`](04_streams.py#L262) | 6519 |
| [`_CompositeAtomCountView.__len__`](04_streams.py#L279) | 6536 |
| [`_CompositeAtomCountView.__getitem__`](04_streams.py#L282) | 6539 |
| [`_CompositeAtomCountView.sum`](04_streams.py#L335) | 6592 |
| [`_CompositeRoleSequence`](04_streams.py#L369) | 6626 |
| [`_CompositeRoleSequence.__init__`](04_streams.py#L372) | 6629 |
| [`_CompositeRoleSequence.__len__`](04_streams.py#L378) | 6635 |
| [`_CompositeRoleSequence.__getitem__`](04_streams.py#L381) | 6638 |
| [`CompositeAtomicDataDataset`](04_streams.py#L402) | 6659 |
| [`CompositeAtomicDataDataset.__init__`](04_streams.py#L405) | 6662 |
| [`CompositeAtomicDataDataset.__len__`](04_streams.py#L444) | 6701 |
| [`CompositeAtomicDataDataset._ensure_handles`](04_streams.py#L447) | 6704 |
| [`CompositeAtomicDataDataset.attach_topology_cache`](04_streams.py#L457) | 6714 |
| [`CompositeAtomicDataDataset._parquet_file`](04_streams.py#L478) | 6735 |
| [`CompositeAtomicDataDataset._parquet_row`](04_streams.py#L497) | 6754 |
| [`CompositeAtomicDataDataset._configuration_at`](04_streams.py#L595) | 6852 |
| [`CompositeAtomicDataDataset._packed_configurations_at`](04_streams.py#L673) | 6930 |
| [`CompositeAtomicDataDataset.__getitem__`](04_streams.py#L792) | 7049 |
| [`CompositeAtomicDataDataset.__getitems__`](04_streams.py#L806) | 7063 |
| [`CompositeAtomicDataDataset._close_source_handles`](04_streams.py#L831) | 7088 |
| [`CompositeAtomicDataDataset.close`](04_streams.py#L845) | 7102 |
| [`CompositeAtomicDataDataset.__getstate__`](04_streams.py#L853) | 7110 |
| [`CompositeAtomicDataDataset.__del__`](04_streams.py#L864) | 7121 |

</details>

## Prefetching, record validation and OMat24 ingestion

<details>
<summary>Definitions in 05_ingestion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_composite_plan`](05_ingestion.py#L3) | 7125 |
| [`_ThreadPrefetchLoader`](05_ingestion.py#L36) | 7158 |
| [`_ThreadPrefetchLoader.__init__`](05_ingestion.py#L39) | 7161 |
| [`_ThreadPrefetchLoader.__len__`](05_ingestion.py#L43) | 7165 |
| [`_ThreadPrefetchLoader.__getattr__`](05_ingestion.py#L46) | 7168 |
| [`_ThreadPrefetchLoader.__iter__`](05_ingestion.py#L49) | 7171 |
| [`_validate_configuration`](05_ingestion.py#L92) | 7214 |
| [`_omat24_material_id`](05_ingestion.py#L214) | 7336 |
| [`_omat24_corpus_name_from_path`](05_ingestion.py#L221) | 7343 |
| [`_omat24_configuration_from_row`](05_ingestion.py#L227) | 7349 |
| [`_large_curriculum_role`](05_ingestion.py#L289) | 7411 |
| [`_resolve_composite_source`](05_ingestion.py#L316) | 7438 |
| [`inspect_composite_dataset`](05_ingestion.py#L321) | 7443 |

</details>

## Available labels, training options and batch sizing

<details>
<summary>Definitions in 06_capabilities.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`inspect_dataset_capabilities`](06_capabilities.py#L36) | 7760 |
| [`architecture_switch_availability`](06_capabilities.py#L193) | 7917 |
| [`_architecture_value`](06_capabilities.py#L349) | 8073 |
| [`_parameter_value`](06_capabilities.py#L355) | 8079 |
| [`_live_numeric_parameter`](06_capabilities.py#L361) | 8085 |
| [`_plan_structure_batches`](06_capabilities.py#L385) | 8109 |
| [`_count_ordered_structure_batch_chunks`](06_capabilities.py#L415) | 8139 |
| [`architecture_parameter_relevance`](06_capabilities.py#L445) | 8169 |
| [`dataset_loss_parameter_availability`](06_capabilities.py#L579) | 8303 |
| [`architecture_locked_search_exclusions`](06_capabilities.py#L609) | 8333 |
| [`dynamic_parameter_reference_ranges`](06_capabilities.py#L634) | 8358 |

</details>

## Architecture options, parameter counts and in-memory graphs

<details>
<summary>Definitions in 07_model_selection.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`dynamic_architecture_search_space`](07_model_selection.py#L3) | 8450 |
| [`estimate_model_parameter_count`](07_model_selection.py#L82) | 8529 |
| [`get_neighborhood`](07_model_selection.py#L128) | 8575 |
| [`avg_num_neighbors_from_configs`](07_model_selection.py#L154) | 8601 |
| [`fit_atomic_energies`](07_model_selection.py#L167) | 8614 |
| [`split_train_val`](07_model_selection.py#L182) | 8629 |
| [`_is_hdf5_path`](07_model_selection.py#L193) | 8640 |
| [`_hdf5_schema`](07_model_selection.py#L197) | 8644 |
| [`_is_composite_hdf5_path`](07_model_selection.py#L207) | 8654 |
| [`load_configurations_auto`](07_model_selection.py#L211) | 8658 |
| [`subsample_configurations_grouped`](07_model_selection.py#L256) | 8703 |
| [`split_configurations_grouped`](07_model_selection.py#L284) | 8731 |
| [`AtomicDataDataset`](07_model_selection.py#L352) | 8799 |
| [`AtomicDataDataset.__init__`](07_model_selection.py#L358) | 8805 |
| [`AtomicDataDataset.__len__`](07_model_selection.py#L363) | 8810 |
| [`AtomicDataDataset.__getitem__`](07_model_selection.py#L366) | 8813 |
| [`_as_bool_tensor`](07_model_selection.py#L403) | 8850 |
| [`scatter_sum`](07_model_selection.py#L414) | 8861 |

</details>

## Segment reductions, weights and robust losses

<details>
<summary>Definitions in 08_reductions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`scatter_mean`](08_reductions.py#L3) | 8894 |
| [`_reshape_batched_cell`](08_reductions.py#L30) | 8921 |
| [`minimal_image_relative_positions`](08_reductions.py#L50) | 8941 |
| [`_weighted_mse`](08_reductions.py#L95) | 8986 |
| [`wavefunction_alignment_loss`](08_reductions.py#L114) | 9005 |
| [`_weighted_huber`](08_reductions.py#L373) | 9264 |
| [`_configured_huber_or_mse`](08_reductions.py#L411) | 9302 |
| [`_configured_energy_loss`](08_reductions.py#L420) | 9311 |
| [`_mechanical_norm_loss`](08_reductions.py#L424) | 9315 |
| [`_configured_force_loss`](08_reductions.py#L455) | 9346 |
| [`_symmetric_tensor_components`](08_reductions.py#L476) | 9367 |
| [`_configured_stress_loss`](08_reductions.py#L492) | 9383 |
| [`_volume_stress_mask`](08_reductions.py#L531) | 9422 |

</details>

## Dimensional stress components and spectral controls

<details>
<summary>Definitions in 09_stress_targets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dimensional_stress_components`](09_stress_targets.py#L3) | 9435 |
| [`_dimensional_stress_loss`](09_stress_targets.py#L27) | 9459 |
| [`_needs_dimensional_stress`](09_stress_targets.py#L72) | 9504 |
| [`_check_optical_tuning`](09_stress_targets.py#L133) | 9565 |
| [`_closure_control`](09_stress_targets.py#L173) | 9605 |
| [`_ipa_reference_value`](09_stress_targets.py#L200) | 9632 |
| [`_ipa_reference_choice`](09_stress_targets.py#L208) | 9640 |
| [`_quantum_model_options`](09_stress_targets.py#L213) | 9645 |
| [`_shg_reference`](09_stress_targets.py#L254) | 9686 |
| [`_shg_axis_flags`](09_stress_targets.py#L262) | 9694 |
| [`_compatible_spin_cutoff`](09_stress_targets.py#L271) | 9703 |

</details>
