# Dataset preparation and sampling

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_energy_references.py`](01_energy_references.py) | 4622–4882 | Elemental energies and source-specific energy offsets |
| [`02_topology.py`](02_topology.py) | 4883–5953 | Neighbour caches and composite index maps |
| [`03_datasets.py`](03_datasets.py) | 5954–6338 | Composite topology construction and graph datasets |
| [`04_streams.py`](04_streams.py) | 6339–7203 | Byte streams, composite archives and indexing |
| [`05_ingestion.py`](05_ingestion.py) | 7204–7814 | Prefetching, record validation and OMat24 ingestion |
| [`06_capabilities.py`](06_capabilities.py) | 7815–8536 | Available labels, training options and batch sizing |
| [`07_model_selection.py`](07_model_selection.py) | 8537–8980 | Architecture options, parameter counts and in-memory graphs |
| [`08_reductions.py`](08_reductions.py) | 8981–9521 | Segment reductions, weights and robust losses |
| [`09_stress_targets.py`](09_stress_targets.py) | 9522–9800 | Dimensional stress components and spectral controls |

## Elemental energies and source-specific energy offsets

<details>
<summary>Definitions in 01_energy_references.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_hdf5_plan`](01_energy_references.py#L3) | 4624 |
| [`_hdf5_element_count_blocks`](01_energy_references.py#L56) | 4677 |
| [`_solve_reference_offset_table`](01_energy_references.py#L77) | 4698 |
| [`_fit_hdf5_reference_offsets`](01_energy_references.py#L122) | 4743 |
| [`_fit_config_reference_offsets`](01_energy_references.py#L191) | 4812 |
| [`_topology_cache_spec`](01_energy_references.py#L239) | 4860 |

</details>

## Neighbour caches and composite index maps

<details>
<summary>Definitions in 02_topology.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_default_topology_cache_directory`](02_topology.py#L3) | 4885 |
| [`build_hdf5_topology_cache`](02_topology.py#L12) | 4894 |
| [`_CompositeGlobalIdSequence`](02_topology.py#L371) | 5253 |
| [`_CompositeGlobalIdSequence.__init__`](02_topology.py#L374) | 5256 |
| [`_CompositeGlobalIdSequence.__len__`](02_topology.py#L387) | 5269 |
| [`_CompositeGlobalIdSequence.__getitem__`](02_topology.py#L390) | 5272 |
| [`_TopologyCacheRowMapping`](02_topology.py#L442) | 5324 |
| [`_TopologyCacheRowMapping.__init__`](02_topology.py#L448) | 5330 |
| [`_TopologyCacheRowMapping.__len__`](02_topology.py#L468) | 5350 |
| [`_TopologyCacheRowMapping._validate_position`](02_topology.py#L471) | 5353 |
| [`_TopologyCacheRowMapping._resolve_block`](02_topology.py#L477) | 5359 |
| [`_TopologyCacheRowMapping.__getitem__`](02_topology.py#L512) | 5394 |
| [`_TopologyEdgeCountView`](02_topology.py#L543) | 5425 |
| [`_TopologyEdgeCountView.__init__`](02_topology.py#L546) | 5428 |
| [`_TopologyEdgeCountView.__len__`](02_topology.py#L552) | 5434 |
| [`_TopologyEdgeCountView.__getitem__`](02_topology.py#L555) | 5437 |
| [`_TopologyEdgeCountView.__iter__`](02_topology.py#L562) | 5444 |
| [`_TopologyEdgeCountView.sum`](02_topology.py#L568) | 5450 |
| [`_TopologyCacheView`](02_topology.py#L596) | 5478 |
| [`_TopologyCacheView.__init__`](02_topology.py#L607) | 5489 |
| [`_TopologyCacheView._register_dataset`](02_topology.py#L665) | 5547 |
| [`_TopologyCacheView._ensure`](02_topology.py#L678) | 5560 |
| [`_TopologyCacheView._value`](02_topology.py#L708) | 5590 |
| [`_TopologyCacheView._slice`](02_topology.py#L714) | 5596 |
| [`_TopologyCacheView._indexed`](02_topology.py#L720) | 5602 |
| [`_TopologyCacheView._has_dataset`](02_topology.py#L735) | 5617 |
| [`_TopologyCacheView._resolved_cache_rows`](02_topology.py#L743) | 5625 |
| [`_TopologyCacheView.topology`](02_topology.py#L754) | 5636 |
| [`_TopologyCacheView.topologies`](02_topology.py#L759) | 5641 |
| [`_TopologyCacheView._topology_from_row`](02_topology.py#L770) | 5652 |
| [`_TopologyCacheView.close`](02_topology.py#L805) | 5687 |
| [`_TopologyCacheView.__del__`](02_topology.py#L829) | 5711 |
| [`_composite_global_ids`](02_topology.py#L833) | 5715 |
| [`_topology_cache_valid`](02_topology.py#L846) | 5728 |
| [`_build_topology_cache_from_getter`](02_topology.py#L888) | 5770 |

</details>

## Composite topology construction and graph datasets

<details>
<summary>Definitions in 03_datasets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`build_composite_topology_cache`](03_datasets.py#L3) | 5956 |
| [`_zero_vacuum_sheet_mask`](03_datasets.py#L92) | 6045 |
| [`_is_zero_vacuum_sheet`](03_datasets.py#L102) | 6055 |
| [`_padded_sheet_cell`](03_datasets.py#L108) | 6061 |
| [`_pad_zero_vacuum_graph`](03_datasets.py#L122) | 6075 |
| [`_apply_vacuum_policy`](03_datasets.py#L135) | 6088 |
| [`_pad_zero_vacuum_graph_list`](03_datasets.py#L151) | 6104 |
| [`_count_zero_vacuum_sheets_hdf5`](03_datasets.py#L157) | 6110 |
| [`_zero_vacuum_preflight`](03_datasets.py#L178) | 6131 |
| [`HDF5AtomicDataDataset`](03_datasets.py#L216) | 6169 |
| [`HDF5AtomicDataDataset.__init__`](03_datasets.py#L219) | 6172 |
| [`HDF5AtomicDataDataset.__len__`](03_datasets.py#L254) | 6207 |
| [`HDF5AtomicDataDataset._attach_topology_view`](03_datasets.py#L257) | 6210 |
| [`HDF5AtomicDataDataset._sync_topology_compatibility_attributes`](03_datasets.py#L267) | 6220 |
| [`HDF5AtomicDataDataset._ensure_handles`](03_datasets.py#L284) | 6237 |
| [`HDF5AtomicDataDataset.__getitem__`](03_datasets.py#L315) | 6268 |
| [`HDF5AtomicDataDataset.__getitems__`](03_datasets.py#L318) | 6271 |
| [`HDF5AtomicDataDataset.close`](03_datasets.py#L343) | 6296 |
| [`HDF5AtomicDataDataset.__getstate__`](03_datasets.py#L369) | 6322 |
| [`HDF5AtomicDataDataset.__del__`](03_datasets.py#L384) | 6337 |

</details>

## Byte streams, composite archives and indexing

<details>
<summary>Definitions in 04_streams.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CompositeStreamPlan`](04_streams.py#L4) | 6342 |
| [`_HDF5ByteStream`](04_streams.py#L29) | 6367 |
| [`_HDF5ByteStream.__init__`](04_streams.py#L32) | 6370 |
| [`_HDF5ByteStream.readable`](04_streams.py#L38) | 6376 |
| [`_HDF5ByteStream.seekable`](04_streams.py#L41) | 6379 |
| [`_HDF5ByteStream.tell`](04_streams.py#L44) | 6382 |
| [`_HDF5ByteStream.seek`](04_streams.py#L47) | 6385 |
| [`_HDF5ByteStream.read`](04_streams.py#L58) | 6396 |
| [`_HDF5ByteStream.readinto`](04_streams.py#L70) | 6408 |
| [`_deterministic_subsample_indices`](04_streams.py#L76) | 6414 |
| [`_flatnonzero_uint32`](04_streams.py#L94) | 6432 |
| [`prepare_composite_stream_plan`](04_streams.py#L110) | 6448 |
| [`_CompositeAtomCountView`](04_streams.py#L259) | 6597 |
| [`_CompositeAtomCountView.__init__`](04_streams.py#L262) | 6600 |
| [`_CompositeAtomCountView.__len__`](04_streams.py#L279) | 6617 |
| [`_CompositeAtomCountView.__getitem__`](04_streams.py#L282) | 6620 |
| [`_CompositeAtomCountView.sum`](04_streams.py#L335) | 6673 |
| [`_CompositeRoleSequence`](04_streams.py#L369) | 6707 |
| [`_CompositeRoleSequence.__init__`](04_streams.py#L372) | 6710 |
| [`_CompositeRoleSequence.__len__`](04_streams.py#L378) | 6716 |
| [`_CompositeRoleSequence.__getitem__`](04_streams.py#L381) | 6719 |
| [`CompositeAtomicDataDataset`](04_streams.py#L402) | 6740 |
| [`CompositeAtomicDataDataset.__init__`](04_streams.py#L405) | 6743 |
| [`CompositeAtomicDataDataset.__len__`](04_streams.py#L444) | 6782 |
| [`CompositeAtomicDataDataset._ensure_handles`](04_streams.py#L447) | 6785 |
| [`CompositeAtomicDataDataset.attach_topology_cache`](04_streams.py#L457) | 6795 |
| [`CompositeAtomicDataDataset._parquet_file`](04_streams.py#L478) | 6816 |
| [`CompositeAtomicDataDataset._parquet_row`](04_streams.py#L497) | 6835 |
| [`CompositeAtomicDataDataset._configuration_at`](04_streams.py#L595) | 6933 |
| [`CompositeAtomicDataDataset._packed_configurations_at`](04_streams.py#L673) | 7011 |
| [`CompositeAtomicDataDataset.__getitem__`](04_streams.py#L792) | 7130 |
| [`CompositeAtomicDataDataset.__getitems__`](04_streams.py#L806) | 7144 |
| [`CompositeAtomicDataDataset._close_source_handles`](04_streams.py#L831) | 7169 |
| [`CompositeAtomicDataDataset.close`](04_streams.py#L845) | 7183 |
| [`CompositeAtomicDataDataset.__getstate__`](04_streams.py#L853) | 7191 |
| [`CompositeAtomicDataDataset.__del__`](04_streams.py#L864) | 7202 |

</details>

## Prefetching, record validation and OMat24 ingestion

<details>
<summary>Definitions in 05_ingestion.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`fit_atomic_energies_from_composite_plan`](05_ingestion.py#L3) | 7206 |
| [`_ThreadPrefetchLoader`](05_ingestion.py#L36) | 7239 |
| [`_ThreadPrefetchLoader.__init__`](05_ingestion.py#L39) | 7242 |
| [`_ThreadPrefetchLoader.__len__`](05_ingestion.py#L43) | 7246 |
| [`_ThreadPrefetchLoader.__getattr__`](05_ingestion.py#L46) | 7249 |
| [`_ThreadPrefetchLoader.__iter__`](05_ingestion.py#L49) | 7252 |
| [`_validate_configuration`](05_ingestion.py#L92) | 7295 |
| [`_omat24_material_id`](05_ingestion.py#L214) | 7417 |
| [`_omat24_corpus_name_from_path`](05_ingestion.py#L221) | 7424 |
| [`_omat24_configuration_from_row`](05_ingestion.py#L227) | 7430 |
| [`_large_curriculum_role`](05_ingestion.py#L289) | 7492 |
| [`_resolve_composite_source`](05_ingestion.py#L316) | 7519 |
| [`inspect_composite_dataset`](05_ingestion.py#L321) | 7524 |

</details>

## Available labels, training options and batch sizing

<details>
<summary>Definitions in 06_capabilities.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`inspect_dataset_capabilities`](06_capabilities.py#L36) | 7850 |
| [`architecture_switch_availability`](06_capabilities.py#L192) | 8006 |
| [`_architecture_value`](06_capabilities.py#L348) | 8162 |
| [`_parameter_value`](06_capabilities.py#L354) | 8168 |
| [`_live_numeric_parameter`](06_capabilities.py#L360) | 8174 |
| [`_plan_structure_batches`](06_capabilities.py#L384) | 8198 |
| [`_count_ordered_structure_batch_chunks`](06_capabilities.py#L414) | 8228 |
| [`architecture_parameter_relevance`](06_capabilities.py#L444) | 8258 |
| [`dataset_loss_parameter_availability`](06_capabilities.py#L578) | 8392 |
| [`architecture_locked_search_exclusions`](06_capabilities.py#L608) | 8422 |
| [`dynamic_parameter_reference_ranges`](06_capabilities.py#L633) | 8447 |

</details>

## Architecture options, parameter counts and in-memory graphs

<details>
<summary>Definitions in 07_model_selection.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`dynamic_architecture_search_space`](07_model_selection.py#L3) | 8539 |
| [`estimate_model_parameter_count`](07_model_selection.py#L82) | 8618 |
| [`get_neighborhood`](07_model_selection.py#L128) | 8664 |
| [`avg_num_neighbors_from_configs`](07_model_selection.py#L154) | 8690 |
| [`fit_atomic_energies`](07_model_selection.py#L167) | 8703 |
| [`split_train_val`](07_model_selection.py#L182) | 8718 |
| [`_is_hdf5_path`](07_model_selection.py#L193) | 8729 |
| [`_hdf5_schema`](07_model_selection.py#L197) | 8733 |
| [`_is_composite_hdf5_path`](07_model_selection.py#L207) | 8743 |
| [`load_configurations_auto`](07_model_selection.py#L211) | 8747 |
| [`subsample_configurations_grouped`](07_model_selection.py#L256) | 8792 |
| [`split_configurations_grouped`](07_model_selection.py#L284) | 8820 |
| [`AtomicDataDataset`](07_model_selection.py#L352) | 8888 |
| [`AtomicDataDataset.__init__`](07_model_selection.py#L358) | 8894 |
| [`AtomicDataDataset.__len__`](07_model_selection.py#L363) | 8899 |
| [`AtomicDataDataset.__getitem__`](07_model_selection.py#L366) | 8902 |
| [`_as_bool_tensor`](07_model_selection.py#L403) | 8939 |
| [`scatter_sum`](07_model_selection.py#L414) | 8950 |

</details>

## Segment reductions, weights and robust losses

<details>
<summary>Definitions in 08_reductions.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`scatter_mean`](08_reductions.py#L3) | 8983 |
| [`_reshape_batched_cell`](08_reductions.py#L30) | 9010 |
| [`minimal_image_relative_positions`](08_reductions.py#L50) | 9030 |
| [`_weighted_mse`](08_reductions.py#L95) | 9075 |
| [`wavefunction_alignment_loss`](08_reductions.py#L114) | 9094 |
| [`_weighted_huber`](08_reductions.py#L373) | 9353 |
| [`_configured_huber_or_mse`](08_reductions.py#L411) | 9391 |
| [`_configured_energy_loss`](08_reductions.py#L420) | 9400 |
| [`_mechanical_norm_loss`](08_reductions.py#L424) | 9404 |
| [`_configured_force_loss`](08_reductions.py#L455) | 9435 |
| [`_symmetric_tensor_components`](08_reductions.py#L476) | 9456 |
| [`_configured_stress_loss`](08_reductions.py#L492) | 9472 |
| [`_volume_stress_mask`](08_reductions.py#L531) | 9511 |

</details>

## Dimensional stress components and spectral controls

<details>
<summary>Definitions in 09_stress_targets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_dimensional_stress_components`](09_stress_targets.py#L3) | 9524 |
| [`_dimensional_stress_loss`](09_stress_targets.py#L27) | 9548 |
| [`_needs_dimensional_stress`](09_stress_targets.py#L72) | 9593 |
| [`_check_optical_tuning`](09_stress_targets.py#L133) | 9654 |
| [`_closure_control`](09_stress_targets.py#L173) | 9694 |
| [`_ipa_reference_value`](09_stress_targets.py#L200) | 9721 |
| [`_ipa_reference_choice`](09_stress_targets.py#L208) | 9729 |
| [`_quantum_model_options`](09_stress_targets.py#L213) | 9734 |
| [`_shg_reference`](09_stress_targets.py#L254) | 9775 |
| [`_shg_axis_flags`](09_stress_targets.py#L262) | 9783 |
| [`_compatible_spin_cutoff`](09_stress_targets.py#L271) | 9792 |

</details>
