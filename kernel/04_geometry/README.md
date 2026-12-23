# Periodicity and physics sockets

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_geometry.py`](01_geometry.py) | 11236–11405 | Periodic subspaces, invariant measures and cell projectors |
| [`02_state.py`](02_state.py) | 11406–11804 | Shared node tensors, directed edges and bond features |
| [`03_registry.py`](03_registry.py) | 11805–12134 | Socket specifications, dependencies and the total energy |
| [`04_elasticity.py`](04_elasticity.py) | 12135–12373 | Elastic stiffness, spin exchange and shared tensor contractions |
| [`05_energy_sockets.py`](05_energy_sockets.py) | 12374–12670 | Energy, electrostatics, dispersion, elasticity and static response |

## Periodic subspaces, invariant measures and cell projectors

<details>
<summary>Definitions in 01_geometry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_pg_eye`](01_geometry.py#L17) | 11252 |
| [`_lattice_frames`](01_geometry.py#L21) | 11256 |
| [`PeriodicGeometry`](01_geometry.py#L83) | 11318 |
| [`PeriodicGeometry.from_batch`](01_geometry.py#L109) | 11344 |
| [`PeriodicGeometry.astype`](01_geometry.py#L132) | 11367 |
| [`PeriodicGeometry.measure`](01_geometry.py#L146) | 11381 |
| [`PeriodicGeometry.project_stress`](01_geometry.py#L157) | 11392 |
| [`PeriodicGeometry.project_tensor`](01_geometry.py#L161) | 11396 |
| [`PeriodicGeometry.is_dimension`](01_geometry.py#L165) | 11400 |
| [`PeriodicGeometry.summary`](01_geometry.py#L168) | 11403 |

</details>

## Shared node tensors, directed edges and bond features

<details>
<summary>Definitions in 02_state.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`BackboneState`](02_state.py#L4) | 11409 |
| [`BackboneState.num_nodes`](02_state.py#L50) | 11455 |
| [`BackboneState.detach`](02_state.py#L53) | 11458 |
| [`BackboneState.pooled_scalars`](02_state.py#L63) | 11468 |
| [`BackboneState.graph_sum`](02_state.py#L66) | 11471 |
| [`EquivariantEdgeReadout`](02_state.py#L70) | 11475 |
| [`EquivariantEdgeReadout.__init__`](02_state.py#L78) | 11483 |
| [`EquivariantEdgeReadout.enable_split`](02_state.py#L101) | 11506 |
| [`EquivariantEdgeReadout._load_from_state_dict`](02_state.py#L119) | 11524 |
| [`EquivariantEdgeReadout.forward`](02_state.py#L128) | 11533 |
| [`_resolve_edge_topology`](02_state.py#L169) | 11574 |
| [`_band_image_pairs`](02_state.py#L214) | 11619 |
| [`_band_image_cache`](02_state.py#L245) | 11650 |
| [`_band_edge_indices`](02_state.py#L253) | 11658 |
| [`_band_cutoff`](02_state.py#L279) | 11684 |
| [`_hopping_envelope`](02_state.py#L286) | 11691 |
| [`_epc_readout_call`](02_state.py#L296) | 11701 |
| [`_epc_core_output`](02_state.py#L303) | 11708 |
| [`_build_band_graph`](02_state.py#L315) | 11720 |
| [`build_backbone_state`](02_state.py#L354) | 11759 |

</details>

## Socket specifications, dependencies and the total energy

<details>
<summary>Definitions in 03_registry.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ControlSpec`](03_registry.py#L4) | 11808 |
| [`ControlSpec.config_key`](03_registry.py#L17) | 11821 |
| [`ControlSpec.to_dict`](03_registry.py#L21) | 11825 |
| [`SocketUISpec`](03_registry.py#L29) | 11833 |
| [`SocketUISpec.to_dict`](03_registry.py#L47) | 11851 |
| [`SocketState`](03_registry.py#L59) | 11863 |
| [`SocketState.active`](03_registry.py#L69) | 11873 |
| [`SocketState.to_dict`](03_registry.py#L72) | 11876 |
| [`SocketContext`](03_registry.py#L79) | 11883 |
| [`PhysicsSocket`](03_registry.py#L89) | 11893 |
| [`PhysicsSocket.__init__`](03_registry.py#L99) | 11903 |
| [`PhysicsSocket.available`](03_registry.py#L103) | 11907 |
| [`PhysicsSocket.backend_available`](03_registry.py#L106) | 11910 |
| [`PhysicsSocket.energy`](03_registry.py#L115) | 11919 |
| [`PhysicsSocket.forward_socket`](03_registry.py#L119) | 11923 |
| [`PhysicsSocket.describe`](03_registry.py#L122) | 11926 |
| [`_socket_order`](03_registry.py#L128) | 11932 |
| [`_SocketPlan`](03_registry.py#L174) | 11978 |
| [`_SocketPlan.run`](03_registry.py#L178) | 11982 |
| [`_SocketPlan.energy_feedback`](03_registry.py#L186) | 11990 |
| [`_SocketPlan.response_energy`](03_registry.py#L190) | 11994 |
| [`_hamiltonian_energy`](03_registry.py#L196) | 12000 |
| [`_permanent_field_energy`](03_registry.py#L201) | 12005 |
| [`_induced_energy`](03_registry.py#L208) | 12012 |
| [`SocketRegistry`](03_registry.py#L216) | 12020 |
| [`SocketRegistry.__init__`](03_registry.py#L219) | 12023 |
| [`SocketRegistry.register`](03_registry.py#L225) | 12029 |
| [`SocketRegistry.__contains__`](03_registry.py#L233) | 12037 |
| [`SocketRegistry.get`](03_registry.py#L236) | 12040 |
| [`SocketRegistry.ids`](03_registry.py#L239) | 12043 |
| [`SocketRegistry.ui_specs`](03_registry.py#L242) | 12046 |
| [`SocketRegistry.plan`](03_registry.py#L245) | 12049 |
| [`SocketRegistry.execute_stage`](03_registry.py#L258) | 12062 |
| [`SocketRegistry.resolve_states`](03_registry.py#L278) | 12082 |
| [`SocketRegistry.energy`](03_registry.py#L321) | 12125 |

</details>

## Elastic stiffness, spin exchange and shared tensor contractions

<details>
<summary>Definitions in 04_elasticity.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_elastic_cartesian`](04_elasticity.py#L3) | 12137 |
| [`_bond_axis`](04_elasticity.py#L30) | 12164 |
| [`_spin_edge_norm`](04_elasticity.py#L34) | 12168 |
| [`_spin_site`](04_elasticity.py#L49) | 12183 |
| [`_bond_dmi`](04_elasticity.py#L60) | 12194 |
| [`_spin_exchange`](04_elasticity.py#L66) | 12200 |
| [`_pole_parameters`](04_elasticity.py#L82) | 12216 |
| [`_optical_gram`](04_elasticity.py#L95) | 12229 |
| [`_thole_damping`](04_elasticity.py#L101) | 12235 |
| [`_thole_response`](04_elasticity.py#L117) | 12251 |
| [`_traceless_fourth`](04_elasticity.py#L128) | 12262 |
| [`_elastic_irreps`](04_elasticity.py#L145) | 12279 |
| [`ElasticTensorKernel`](04_elasticity.py#L159) | 12293 |
| [`ElasticTensorKernel.__init__`](04_elasticity.py#L171) | 12305 |
| [`ElasticTensorKernel._load_from_state_dict`](04_elasticity.py#L197) | 12331 |
| [`ElasticTensorKernel._harmonic_l4`](04_elasticity.py#L206) | 12340 |
| [`ElasticTensorKernel.forward`](04_elasticity.py#L210) | 12344 |
| [`_elastic_voigt`](04_elasticity.py#L231) | 12365 |

</details>

## Energy, electrostatics, dispersion, elasticity and static response

<details>
<summary>Definitions in 05_energy_sockets.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`PESCoreSocket`](05_energy_sockets.py#L3) | 12376 |
| [`PESCoreSocket.__init__`](05_energy_sockets.py#L8) | 12381 |
| [`PESCoreSocket.attach_binding_head`](05_energy_sockets.py#L51) | 12424 |
| [`PESCoreSocket.energy`](05_energy_sockets.py#L54) | 12427 |
| [`ElectrostaticsQEqSocket`](05_energy_sockets.py#L64) | 12437 |
| [`ElectrostaticsQEqSocket.__init__`](05_energy_sockets.py#L69) | 12442 |
| [`ElectrostaticsQEqSocket.qeq`](05_energy_sockets.py#L106) | 12479 |
| [`ElectrostaticsQEqSocket.energy`](05_energy_sockets.py#L109) | 12482 |
| [`D4DispersionSocket`](05_energy_sockets.py#L129) | 12502 |
| [`D4DispersionSocket.__init__`](05_energy_sockets.py#L134) | 12507 |
| [`D4DispersionSocket.available`](05_energy_sockets.py#L147) | 12520 |
| [`D4DispersionSocket.backend_available`](05_energy_sockets.py#L150) | 12523 |
| [`D4DispersionSocket.energy`](05_energy_sockets.py#L153) | 12526 |
| [`ElasticMechanicsSocket`](05_energy_sockets.py#L162) | 12535 |
| [`ElasticMechanicsSocket.__init__`](05_energy_sockets.py#L167) | 12540 |
| [`ElasticMechanicsSocket.energy`](05_energy_sockets.py#L181) | 12554 |
| [`StaticEMSocket`](05_energy_sockets.py#L186) | 12559 |
| [`StaticEMSocket.__init__`](05_energy_sockets.py#L199) | 12572 |
| [`StaticEMSocket._load_from_state_dict`](05_energy_sockets.py#L250) | 12623 |
| [`StaticEMSocket.standalone_alpha`](05_energy_sockets.py#L260) | 12633 |
| [`StaticEMSocket._gram`](05_energy_sockets.py#L270) | 12643 |
| [`StaticEMSocket.energy`](05_energy_sockets.py#L276) | 12649 |

</details>
