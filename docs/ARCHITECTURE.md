# Architecture of E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

A molecule and a periodic crystal can share the same local bonding geometry. Their long-range electrostatic interactions differ because the crystal repeats in space. E3-miu-GNN separates these two pieces of information. Its graph encodes a neighbourhood in three-dimensional space, and its cell geometry specifies the periodic images and the normalization of physical observables.

[Source map](SOURCE_MAP.md) · [Kernel by physical process](../kernel/README.md) · [Derivation of E(3) equivariance](WHY_E3_MIU_GNN.md)

![Four atomic environments enter a shared backbone that supplies energy, response and electron–phonon calculations.](assets/proposal/socket-v6-unified-backbone.png)

*Shared representation across dimensions.* The four planes show the scalar, polar vector, axial vector and second-rank tensor features at the same sites. The gold loop carries information from charge and spin calculations back to the atomic graph.

## Atomic representation

[AtomicData](../kernel/01_foundations/04_graphs.py) stores the species and coordinates of each atom, together with the neighbour indices and periodic translation of each edge. [PeriodicGeometry](../kernel/04_geometry/01_geometry.py) constructs the subspace spanned by the periodic lattice vectors. The rank of this subspace determines the physical measure.

| Structure | Periodic directions | Mechanical normalization |
| --- | ---: | --- |
| Molecule | 0 | Atomic forces |
| Wire | 1 | Energy derivative per repeat length |
| Sheet | 2 | Energy derivative per in-plane area |
| Crystal | 3 | Energy derivative per cell volume |

The [default backbone](../kernel/03_backbone/README.md) uses relative displacements, including lattice translations, and separates features by angular order and inversion parity. Each interaction combines a radial function with selected contractions of the neighbouring tensors. Shared scalar gates preserve the orientation of each tensor under a change of frame.

[BackboneState](../kernel/04_geometry/02_state.py) holds the node features and bond geometry of one evaluation. The base configuration carries `s`, `v`, `a` and `t2`. The two-dimensional training preset also carries `t3`. Modules that use the same state can read these features without constructing a separate atomic representation.

Spatial inversion transforms the entire specimen. The setting `e3mu_use_parity` separates features with opposite inversion parity. Reversing a directed edge exchanges the two endpoints of the same physical bond. The setting `enable_parity_split` resolves the symmetric and antisymmetric parts used by two-centre orbital matrices and exchange-odd magnetic interactions.

## Execution by physical dependency

The [registry](../kernel/11_energy/01_potential.py) binds eleven physics modules, called sockets, to a common model. The [execution plan](../kernel/04_geometry/03_registry.py) orders the active calculations. It adds an induced-polarization step, `polarization_deq`, which shares the static response interface.

| Stage | Socket | Physical operation | Implementation |
| --- | --- | --- | --- |
| Energy | `pes_core` | Local bonding energy, stress and areal binding | [PESCoreSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `electrostatics_qeq` | Constrained charge distribution and electrostatic energy | [ElectrostaticsQEqSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `d4_dispersion` | Charge-dependent dispersion for isolated and periodic systems | [D4DispersionSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `spin_hamiltonian` | Exchange, single-ion anisotropy and spin–orbit interactions | [SpinHamiltonianSocket](../kernel/05_response/06_response_sockets.py) |
| Response | `elastic_mechanics` | Elastic stiffness and internal relaxation | [ElasticMechanicsSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Response | `static_em` | Dipole and static electronic and ionic response | [StaticEMSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Response | `band_hamiltonian` | Hamiltonian and overlap blocks, Bloch bands and transition amplitudes | [BandHamiltonianSocket](../kernel/09_hamiltonian/03_band_socket.py) |
| Response | `linear_optics_rpa` | Independent-particle and screened optical spectra | [LinearOpticsRPASocket](../kernel/05_response/06_response_sockets.py) |
| Response | `exciton_bse` | Bound electron–hole excitations | [ExcitonBSESocket](../kernel/05_response/06_response_sockets.py) |
| Response | `nonlinear_shg` | Second-harmonic generation | [NonlinearSHGSocket](../kernel/05_response/06_response_sockets.py) |
| Scattering | `epc_socket` | Electron–phonon matrix elements and linewidths | [ElectronPhononSocket](../kernel/05_response/06_response_sockets.py) |

The stages specify a calculation order. The atomic, electric and magnetic branches in the [coupling diagram](COUPLING.md) all contribute to the first stage. The second stage supplies the electronic states and dielectric response used in the third.

## A single energy for forces and effective fields

The [energy function](../kernel/04_geometry/03_registry.py) adds the active contributions from short-range bonding, local charging, Coulomb interactions, dispersion, magnetism and electric response,

```math
E_{\mathrm{tot}}=
E_{\mathrm{short}}+E_{\mathrm{charge,local}}+E_{\mathrm{Coulomb}}
+E_{\mathrm{disp}}+E_{\mathrm{spin}}+E_{\mathrm{field}}.
```

With charge conditioning enabled, the [local readout](../kernel/11_energy/01_potential.py) adds a projection of $`(Q/N,1)`$ to the scalar features before evaluating the atomic energy. A second path updates the atomic graph using [site-resolved charge, potential and spin information](COUPLING.md). The model differentiates the final energy with respect to positions and spins.

## Electronic and vibrational states

The real-space Hamiltonian and overlap matrices encode the orbital environment. Their Bloch sums determine the electronic states. On a parallel path, derivatives of the energy in a supercell give real-space force constants. The [scattering calculation](QUANTUM_BAND_AND_EPC.md) combines both sets of states with a change in the electronic Hamiltonian along a vibrational mode.

![A bond representation supplies electronic bands and supercell phonons that meet at a scattering vertex.](assets/proposal/quantum-band-epc-supercell.png)

*Electronic and vibrational states.* The upper path follows orbital blocks to electronic bands and optical transitions. The lower path follows displacements to phonon modes. The normalized honeycomb model illustrates the two dispersions. The polar interaction represents a separate material response.

## Source organization and execution

The executable [kernel](../E3_miu_GNN.py) and its [source excerpts](SOURCE_MAP.md#kernel-directory-tree) contain the same definitions in the same order. The [PyTorch and MLX implementations](MLX_BACKEND_AND_PARITY.md) share checkpoint parameters. The ground-state TorchScript export uses the parity setting stored in the checkpoint.

![Source lines in each topic and direct dependencies read from the execution plan.](assets/generated/kernel-architecture-scale.png)

*Source organization and calculation routes.* The bars count source lines in the seventeen sections of the [kernel index](../kernel/README.md). Each matrix row names an operation and its stage. Teal cells identify required predecessors. Gold cells impose an order when both operations are active. For example, the dispersion calculation requires the charge solution and follows induced polarization when present. Shared backbone inputs are implicit. The [numerical comparison](MLX_BACKEND_AND_PARITY.md) reports forward and gradient differences for individual calculations.
