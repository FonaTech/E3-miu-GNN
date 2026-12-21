# Periodicity and physics sockets

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_geometry.py`](01_geometry.py) | 11050–11219 | Periodic subspaces, invariant measures and cell projectors |
| [`02_state.py`](02_state.py) | 11220–11618 | Shared node tensors, directed edges and bond features |
| [`03_registry.py`](03_registry.py) | 11619–11948 | Socket specifications, dependencies and the total energy |
| [`04_elasticity.py`](04_elasticity.py) | 11949–12163 | Elastic stiffness, spin exchange and shared tensor contractions |
| [`05_energy_sockets.py`](05_energy_sockets.py) | 12164–12460 | Energy, electrostatics, dispersion, elasticity and static response |

## Periodic subspaces, invariant measures and cell projectors

<details>
<summary>Definitions in 01_geometry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_pg_eye`](01_geometry.py#L17) | 11066 |
| [`_lattice_frames`](01_geometry.py#L21) | 11070 |
| [`PeriodicGeometry`](01_geometry.py#L83) | 11132 |
| [`PeriodicGeometry.from_batch`](01_geometry.py#L109) | 11158 |
| [`PeriodicGeometry.astype`](01_geometry.py#L132) | 11181 |
| [`PeriodicGeometry.measure`](01_geometry.py#L146) | 11195 |
| [`PeriodicGeometry.project_stress`](01_geometry.py#L157) | 11206 |
| [`PeriodicGeometry.project_tensor`](01_geometry.py#L161) | 11210 |
| [`PeriodicGeometry.is_dimension`](01_geometry.py#L165) | 11214 |
| [`PeriodicGeometry.summary`](01_geometry.py#L168) | 11217 |

</details>

## Shared node tensors, directed edges and bond features

<details>
<summary>Definitions in 02_state.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BackboneState`](02_state.py#L4) | 11223 |
| [`BackboneState.num_nodes`](02_state.py#L50) | 11269 |
| [`BackboneState.detach`](02_state.py#L53) | 11272 |
| [`BackboneState.pooled_scalars`](02_state.py#L63) | 11282 |
| [`BackboneState.graph_sum`](02_state.py#L66) | 11285 |
| [`EquivariantEdgeReadout`](02_state.py#L70) | 11289 |
| [`EquivariantEdgeReadout.__init__`](02_state.py#L78) | 11297 |
| [`EquivariantEdgeReadout.enable_split`](02_state.py#L101) | 11320 |
| [`EquivariantEdgeReadout._load_from_state_dict`](02_state.py#L119) | 11338 |
| [`EquivariantEdgeReadout.forward`](02_state.py#L128) | 11347 |
| [`_resolve_edge_topology`](02_state.py#L169) | 11388 |
| [`_band_image_pairs`](02_state.py#L214) | 11433 |
| [`_band_image_cache`](02_state.py#L245) | 11464 |
| [`_band_edge_indices`](02_state.py#L253) | 11472 |
| [`_band_cutoff`](02_state.py#L279) | 11498 |
| [`_hopping_envelope`](02_state.py#L286) | 11505 |
| [`_epc_readout_call`](02_state.py#L296) | 11515 |
| [`_epc_core_output`](02_state.py#L303) | 11522 |
| [`_build_band_graph`](02_state.py#L315) | 11534 |
| [`build_backbone_state`](02_state.py#L354) | 11573 |

</details>

## Socket specifications, dependencies and the total energy

<details>
<summary>Definitions in 03_registry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ControlSpec`](03_registry.py#L4) | 11622 |
| [`ControlSpec.config_key`](03_registry.py#L17) | 11635 |
| [`ControlSpec.to_dict`](03_registry.py#L21) | 11639 |
| [`SocketUISpec`](03_registry.py#L29) | 11647 |
| [`SocketUISpec.to_dict`](03_registry.py#L47) | 11665 |
| [`SocketState`](03_registry.py#L59) | 11677 |
| [`SocketState.active`](03_registry.py#L69) | 11687 |
| [`SocketState.to_dict`](03_registry.py#L72) | 11690 |
| [`SocketContext`](03_registry.py#L79) | 11697 |
| [`PhysicsSocket`](03_registry.py#L89) | 11707 |
| [`PhysicsSocket.__init__`](03_registry.py#L99) | 11717 |
| [`PhysicsSocket.available`](03_registry.py#L103) | 11721 |
| [`PhysicsSocket.backend_available`](03_registry.py#L106) | 11724 |
| [`PhysicsSocket.energy`](03_registry.py#L115) | 11733 |
| [`PhysicsSocket.forward_socket`](03_registry.py#L119) | 11737 |
| [`PhysicsSocket.describe`](03_registry.py#L122) | 11740 |
| [`_socket_order`](03_registry.py#L128) | 11746 |
| [`_SocketPlan`](03_registry.py#L174) | 11792 |
| [`_SocketPlan.run`](03_registry.py#L178) | 11796 |
| [`_SocketPlan.energy_feedback`](03_registry.py#L186) | 11804 |
| [`_SocketPlan.response_energy`](03_registry.py#L190) | 11808 |
| [`_hamiltonian_energy`](03_registry.py#L196) | 11814 |
| [`_permanent_field_energy`](03_registry.py#L201) | 11819 |
| [`_induced_energy`](03_registry.py#L208) | 11826 |
| [`SocketRegistry`](03_registry.py#L216) | 11834 |
| [`SocketRegistry.__init__`](03_registry.py#L219) | 11837 |
| [`SocketRegistry.register`](03_registry.py#L225) | 11843 |
| [`SocketRegistry.__contains__`](03_registry.py#L233) | 11851 |
| [`SocketRegistry.get`](03_registry.py#L236) | 11854 |
| [`SocketRegistry.ids`](03_registry.py#L239) | 11857 |
| [`SocketRegistry.ui_specs`](03_registry.py#L242) | 11860 |
| [`SocketRegistry.plan`](03_registry.py#L245) | 11863 |
| [`SocketRegistry.execute_stage`](03_registry.py#L258) | 11876 |
| [`SocketRegistry.resolve_states`](03_registry.py#L278) | 11896 |
| [`SocketRegistry.energy`](03_registry.py#L321) | 11939 |

</details>

## Elastic stiffness, spin exchange and shared tensor contractions

<details>
<summary>Definitions in 04_elasticity.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cartesian`](04_elasticity.py#L3) | 11951 |
| [`_bond_axis`](04_elasticity.py#L30) | 11978 |
| [`_spin_edge_norm`](04_elasticity.py#L34) | 11982 |
| [`_spin_site`](04_elasticity.py#L49) | 11997 |
| [`_spin_exchange`](04_elasticity.py#L60) | 12008 |
| [`_pole_parameters`](04_elasticity.py#L74) | 12022 |
| [`_optical_gram`](04_elasticity.py#L87) | 12035 |
| [`_thole_response`](04_elasticity.py#L93) | 12041 |
| [`_traceless_fourth`](04_elasticity.py#L104) | 12052 |
| [`_elastic_irreps`](04_elasticity.py#L121) | 12069 |
| [`ElasticTensorKernel`](04_elasticity.py#L135) | 12083 |
| [`ElasticTensorKernel.__init__`](04_elasticity.py#L147) | 12095 |
| [`ElasticTensorKernel._load_from_state_dict`](04_elasticity.py#L173) | 12121 |
| [`ElasticTensorKernel._harmonic_l4`](04_elasticity.py#L182) | 12130 |
| [`ElasticTensorKernel.forward`](04_elasticity.py#L186) | 12134 |
| [`_elastic_voigt`](04_elasticity.py#L207) | 12155 |

</details>

## Energy, electrostatics, dispersion, elasticity and static response

<details>
<summary>Definitions in 05_energy_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`PESCoreSocket`](05_energy_sockets.py#L3) | 12166 |
| [`PESCoreSocket.__init__`](05_energy_sockets.py#L8) | 12171 |
| [`PESCoreSocket.attach_binding_head`](05_energy_sockets.py#L51) | 12214 |
| [`PESCoreSocket.energy`](05_energy_sockets.py#L54) | 12217 |
| [`ElectrostaticsQEqSocket`](05_energy_sockets.py#L64) | 12227 |
| [`ElectrostaticsQEqSocket.__init__`](05_energy_sockets.py#L69) | 12232 |
| [`ElectrostaticsQEqSocket.qeq`](05_energy_sockets.py#L106) | 12269 |
| [`ElectrostaticsQEqSocket.energy`](05_energy_sockets.py#L109) | 12272 |
| [`D4DispersionSocket`](05_energy_sockets.py#L129) | 12292 |
| [`D4DispersionSocket.__init__`](05_energy_sockets.py#L134) | 12297 |
| [`D4DispersionSocket.available`](05_energy_sockets.py#L147) | 12310 |
| [`D4DispersionSocket.backend_available`](05_energy_sockets.py#L150) | 12313 |
| [`D4DispersionSocket.energy`](05_energy_sockets.py#L153) | 12316 |
| [`ElasticMechanicsSocket`](05_energy_sockets.py#L162) | 12325 |
| [`ElasticMechanicsSocket.__init__`](05_energy_sockets.py#L167) | 12330 |
| [`ElasticMechanicsSocket.energy`](05_energy_sockets.py#L181) | 12344 |
| [`StaticEMSocket`](05_energy_sockets.py#L186) | 12349 |
| [`StaticEMSocket.__init__`](05_energy_sockets.py#L199) | 12362 |
| [`StaticEMSocket._load_from_state_dict`](05_energy_sockets.py#L250) | 12413 |
| [`StaticEMSocket.standalone_alpha`](05_energy_sockets.py#L260) | 12423 |
| [`StaticEMSocket._gram`](05_energy_sockets.py#L270) | 12433 |
| [`StaticEMSocket.energy`](05_energy_sockets.py#L276) | 12439 |

</details>
