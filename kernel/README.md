# Kernel source by physical process

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

The [single-file implementation](../E3_miu_GNN.py) runs the model. This directory presents the same source in smaller files for reading on GitHub. The numbered folders follow the original source order.

[Repository tree and full file index](../docs/SOURCE_MAP.md) · [Model architecture](../docs/ARCHITECTURE.md) · [Equivariance and mixed-granularity coupling](../docs/WHY_E3_MIU_GNN.md)

## Reading paths

Each link opens a function, class or method at its definition.

**From a structure to atomic features**

[Build the graph](01_foundations/04_graphs.py#L264) → [Propagate messages](03_backbone/06_propagation.py#L123) → [Update tensor channels](03_backbone/05_interaction.py#L64) → [Assemble the shared state](04_geometry/02_state.py#L354)

**From charge and spin to force**

[Solve the charges](11_energy/03_electrostatics.py#L383) → [Evaluate magnetic exchange](04_geometry/04_elasticity.py#L60) → [Compute spin alignment](11_energy/10_coupled_model.py#L412) → [Update the coupled model](11_energy/10_coupled_model.py#L516) → [Add the energy terms](04_geometry/03_registry.py#L196) → [Differentiate the energy](11_energy/02_derivatives.py#L661)

**From strain to stiffness**

[Resolve periodic directions](04_geometry/01_geometry.py#L83) → [Form the fourth-order harmonic](03_backbone/07_readout.py#L44) → [Construct the elastic tensor](04_geometry/04_elasticity.py#L135)

**From electronic transitions to spectra**

[Set transition thresholds](05_response/01_electronic_prior.py#L252) → [Construct optical poles](05_response/01_electronic_prior.py#L393) → [Evaluate the optical response](05_response/04_optical_kernel.py#L3) → [Resolve collective transitions](07_transitions/03_collective_residues.py#L4)

**From orbitals to phonon scattering**

[Couple angular channels](06_orbitals/01_angular_couplings.py#L52) → [Build the Hamiltonian](09_hamiltonian/03_band_socket.py#L3) → [Differentiate a supercell](09_hamiltonian/06_differentiation.py#L3) → [Form the dynamical matrix](09_hamiltonian/05_force_constants.py#L225) → [Couple electrons and phonons](05_response/06_response_sockets.py#L184)

**From a dataset to an evaluated checkpoint**

[Inspect input labels](17_interfaces/07_adapters.py#L4) → [Select observables](17_interfaces/08_routing.py#L3) → [Read training options](13_training/01_configuration.py#L8) → [Fit parameters](15_execution/03_training_loop.py#L3) → [Evaluate predictions](15_execution/05_evaluation.py#L3)

**Execution and numerical tests**

[Parse commands](17_interfaces/10_cli.py#L3) → [Select the device](01_foundations/02_runtime.py#L300) → [Run MLX](12_mlx/10_engine.py#L3) → [Return gradients](12_mlx/09_pullback.py#L6) → [Export a ground model](12_mlx/11_torchscript.py#L286) → [Run physical checks](15_execution/06_self_tests.py#L16)

## Source order

Open a topic for its file list and index of functions, classes and methods.

| Topic | Original lines | Files |
| --- | ---: | ---: |
| [Runtime and atomic data](01_foundations/README.md) | 1–4540 | 7 |
| [Dataset preparation and sampling](02_archives/README.md) | 4541–9711 | 9 |
| [Euclidean symmetry and atomic messages](03_backbone/README.md) | 9712–11049 | 7 |
| [Periodicity and physics sockets](04_geometry/README.md) | 11050–12460 | 5 |
| [Optical response and physical observables](05_response/README.md) | 12461–16360 | 6 |
| [Orbital couplings and Bloch spectra](06_orbitals/README.md) | 16361–19770 | 5 |
| [Electronic transitions and optical matrix elements](07_transitions/README.md) | 19771–25018 | 7 |
| [Screening and the optical baseline](08_screening/README.md) | 25019–30139 | 8 |
| [Projected operators and lattice dynamics](09_hamiltonian/README.md) | 30140–33247 | 6 |
| [Phonons and electron–phonon coupling](10_scattering/README.md) | 33248–39155 | 9 |
| [Coupled energy, forces and fields](11_energy/README.md) | 39156–44944 | 10 |
| [Apple MLX execution and portable export](12_mlx/README.md) | 44945–51237 | 11 |
| [Optimization and model selection](13_training/README.md) | 51238–58727 | 8 |
| [Fitting electronic and vibrational observables](14_quantum_training/README.md) | 58728–65334 | 9 |
| [Training, evaluation and physical tests](15_execution/README.md) | 65335–71370 | 6 |
| [Desktop applications and optical archives](16_desktop/README.md) | 71371–83628 | 9 |
| [Two-dimensional materials and public entry points](17_interfaces/README.md) | 83629–87856 | 10 |

## Source correspondence

The files preserve all 87,856 lines, including comments and decorators. The program loads `E3_miu_GNN.py` from the repository root. The individual excerpts share imports and definitions in that file.

After a source change, run `python3 tools/split_kernel.py --write` from the repository root. The command `python3 tools/split_kernel.py --check` compares the assembled bytes and verifies the indexes.
