# Periodicity and physics sockets

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_geometry.py`](01_geometry.py) | 11139–11308 | Periodic subspaces, invariant measures and cell projectors |
| [`02_state.py`](02_state.py) | 11309–11707 | Shared node tensors, directed edges and bond features |
| [`03_registry.py`](03_registry.py) | 11708–12037 | Socket specifications, dependencies and the total energy |
| [`04_elasticity.py`](04_elasticity.py) | 12038–12252 | Elastic stiffness, spin exchange and shared tensor contractions |
| [`05_energy_sockets.py`](05_energy_sockets.py) | 12253–12549 | Energy, electrostatics, dispersion, elasticity and static response |

## Periodic subspaces, invariant measures and cell projectors

<details>
<summary>Definitions in 01_geometry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_pg_eye`](01_geometry.py#L17) | 11155 |
| [`_lattice_frames`](01_geometry.py#L21) | 11159 |
| [`PeriodicGeometry`](01_geometry.py#L83) | 11221 |
| [`PeriodicGeometry.from_batch`](01_geometry.py#L109) | 11247 |
| [`PeriodicGeometry.astype`](01_geometry.py#L132) | 11270 |
| [`PeriodicGeometry.measure`](01_geometry.py#L146) | 11284 |
| [`PeriodicGeometry.project_stress`](01_geometry.py#L157) | 11295 |
| [`PeriodicGeometry.project_tensor`](01_geometry.py#L161) | 11299 |
| [`PeriodicGeometry.is_dimension`](01_geometry.py#L165) | 11303 |
| [`PeriodicGeometry.summary`](01_geometry.py#L168) | 11306 |

</details>

## Shared node tensors, directed edges and bond features

<details>
<summary>Definitions in 02_state.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BackboneState`](02_state.py#L4) | 11312 |
| [`BackboneState.num_nodes`](02_state.py#L50) | 11358 |
| [`BackboneState.detach`](02_state.py#L53) | 11361 |
| [`BackboneState.pooled_scalars`](02_state.py#L63) | 11371 |
| [`BackboneState.graph_sum`](02_state.py#L66) | 11374 |
| [`EquivariantEdgeReadout`](02_state.py#L70) | 11378 |
| [`EquivariantEdgeReadout.__init__`](02_state.py#L78) | 11386 |
| [`EquivariantEdgeReadout.enable_split`](02_state.py#L101) | 11409 |
| [`EquivariantEdgeReadout._load_from_state_dict`](02_state.py#L119) | 11427 |
| [`EquivariantEdgeReadout.forward`](02_state.py#L128) | 11436 |
| [`_resolve_edge_topology`](02_state.py#L169) | 11477 |
| [`_band_image_pairs`](02_state.py#L214) | 11522 |
| [`_band_image_cache`](02_state.py#L245) | 11553 |
| [`_band_edge_indices`](02_state.py#L253) | 11561 |
| [`_band_cutoff`](02_state.py#L279) | 11587 |
| [`_hopping_envelope`](02_state.py#L286) | 11594 |
| [`_epc_readout_call`](02_state.py#L296) | 11604 |
| [`_epc_core_output`](02_state.py#L303) | 11611 |
| [`_build_band_graph`](02_state.py#L315) | 11623 |
| [`build_backbone_state`](02_state.py#L354) | 11662 |

</details>

## Socket specifications, dependencies and the total energy

<details>
<summary>Definitions in 03_registry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ControlSpec`](03_registry.py#L4) | 11711 |
| [`ControlSpec.config_key`](03_registry.py#L17) | 11724 |
| [`ControlSpec.to_dict`](03_registry.py#L21) | 11728 |
| [`SocketUISpec`](03_registry.py#L29) | 11736 |
| [`SocketUISpec.to_dict`](03_registry.py#L47) | 11754 |
| [`SocketState`](03_registry.py#L59) | 11766 |
| [`SocketState.active`](03_registry.py#L69) | 11776 |
| [`SocketState.to_dict`](03_registry.py#L72) | 11779 |
| [`SocketContext`](03_registry.py#L79) | 11786 |
| [`PhysicsSocket`](03_registry.py#L89) | 11796 |
| [`PhysicsSocket.__init__`](03_registry.py#L99) | 11806 |
| [`PhysicsSocket.available`](03_registry.py#L103) | 11810 |
| [`PhysicsSocket.backend_available`](03_registry.py#L106) | 11813 |
| [`PhysicsSocket.energy`](03_registry.py#L115) | 11822 |
| [`PhysicsSocket.forward_socket`](03_registry.py#L119) | 11826 |
| [`PhysicsSocket.describe`](03_registry.py#L122) | 11829 |
| [`_socket_order`](03_registry.py#L128) | 11835 |
| [`_SocketPlan`](03_registry.py#L174) | 11881 |
| [`_SocketPlan.run`](03_registry.py#L178) | 11885 |
| [`_SocketPlan.energy_feedback`](03_registry.py#L186) | 11893 |
| [`_SocketPlan.response_energy`](03_registry.py#L190) | 11897 |
| [`_hamiltonian_energy`](03_registry.py#L196) | 11903 |
| [`_permanent_field_energy`](03_registry.py#L201) | 11908 |
| [`_induced_energy`](03_registry.py#L208) | 11915 |
| [`SocketRegistry`](03_registry.py#L216) | 11923 |
| [`SocketRegistry.__init__`](03_registry.py#L219) | 11926 |
| [`SocketRegistry.register`](03_registry.py#L225) | 11932 |
| [`SocketRegistry.__contains__`](03_registry.py#L233) | 11940 |
| [`SocketRegistry.get`](03_registry.py#L236) | 11943 |
| [`SocketRegistry.ids`](03_registry.py#L239) | 11946 |
| [`SocketRegistry.ui_specs`](03_registry.py#L242) | 11949 |
| [`SocketRegistry.plan`](03_registry.py#L245) | 11952 |
| [`SocketRegistry.execute_stage`](03_registry.py#L258) | 11965 |
| [`SocketRegistry.resolve_states`](03_registry.py#L278) | 11985 |
| [`SocketRegistry.energy`](03_registry.py#L321) | 12028 |

</details>

## Elastic stiffness, spin exchange and shared tensor contractions

<details>
<summary>Definitions in 04_elasticity.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cartesian`](04_elasticity.py#L3) | 12040 |
| [`_bond_axis`](04_elasticity.py#L30) | 12067 |
| [`_spin_edge_norm`](04_elasticity.py#L34) | 12071 |
| [`_spin_site`](04_elasticity.py#L49) | 12086 |
| [`_spin_exchange`](04_elasticity.py#L60) | 12097 |
| [`_pole_parameters`](04_elasticity.py#L74) | 12111 |
| [`_optical_gram`](04_elasticity.py#L87) | 12124 |
| [`_thole_response`](04_elasticity.py#L93) | 12130 |
| [`_traceless_fourth`](04_elasticity.py#L104) | 12141 |
| [`_elastic_irreps`](04_elasticity.py#L121) | 12158 |
| [`ElasticTensorKernel`](04_elasticity.py#L135) | 12172 |
| [`ElasticTensorKernel.__init__`](04_elasticity.py#L147) | 12184 |
| [`ElasticTensorKernel._load_from_state_dict`](04_elasticity.py#L173) | 12210 |
| [`ElasticTensorKernel._harmonic_l4`](04_elasticity.py#L182) | 12219 |
| [`ElasticTensorKernel.forward`](04_elasticity.py#L186) | 12223 |
| [`_elastic_voigt`](04_elasticity.py#L207) | 12244 |

</details>

## Energy, electrostatics, dispersion, elasticity and static response

<details>
<summary>Definitions in 05_energy_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`PESCoreSocket`](05_energy_sockets.py#L3) | 12255 |
| [`PESCoreSocket.__init__`](05_energy_sockets.py#L8) | 12260 |
| [`PESCoreSocket.attach_binding_head`](05_energy_sockets.py#L51) | 12303 |
| [`PESCoreSocket.energy`](05_energy_sockets.py#L54) | 12306 |
| [`ElectrostaticsQEqSocket`](05_energy_sockets.py#L64) | 12316 |
| [`ElectrostaticsQEqSocket.__init__`](05_energy_sockets.py#L69) | 12321 |
| [`ElectrostaticsQEqSocket.qeq`](05_energy_sockets.py#L106) | 12358 |
| [`ElectrostaticsQEqSocket.energy`](05_energy_sockets.py#L109) | 12361 |
| [`D4DispersionSocket`](05_energy_sockets.py#L129) | 12381 |
| [`D4DispersionSocket.__init__`](05_energy_sockets.py#L134) | 12386 |
| [`D4DispersionSocket.available`](05_energy_sockets.py#L147) | 12399 |
| [`D4DispersionSocket.backend_available`](05_energy_sockets.py#L150) | 12402 |
| [`D4DispersionSocket.energy`](05_energy_sockets.py#L153) | 12405 |
| [`ElasticMechanicsSocket`](05_energy_sockets.py#L162) | 12414 |
| [`ElasticMechanicsSocket.__init__`](05_energy_sockets.py#L167) | 12419 |
| [`ElasticMechanicsSocket.energy`](05_energy_sockets.py#L181) | 12433 |
| [`StaticEMSocket`](05_energy_sockets.py#L186) | 12438 |
| [`StaticEMSocket.__init__`](05_energy_sockets.py#L199) | 12451 |
| [`StaticEMSocket._load_from_state_dict`](05_energy_sockets.py#L250) | 12502 |
| [`StaticEMSocket.standalone_alpha`](05_energy_sockets.py#L260) | 12512 |
| [`StaticEMSocket._gram`](05_energy_sockets.py#L270) | 12522 |
| [`StaticEMSocket.energy`](05_energy_sockets.py#L276) | 12528 |

</details>
