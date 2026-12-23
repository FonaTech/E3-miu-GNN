# Repository and kernel source map

[Research documentation](README.md) · [Browse the kernel by physical process](../kernel/README.md) · [Open the complete implementation](../E3_miu_GNN.py) · [Read the model equations](FORMULAE.md)

The [command line](../e3mu/cli.py), [Python interface](../e3mu/api.py) and [ASE calculator](../e3mu/calculator.py) load the same computational kernel. Its source resides in `E3_miu_GNN.py`. The `kernel/` directory divides the file at complete Python definitions. Each class includes its methods and each function retains its decorators. The 132 excerpts span 17 topics, with direct links to 2,918 definitions in 88,617 source lines.

## Repository tree

```text
E3-miu-GNN/
├── README.md                         Model, first calculation and reading guide
├── E3_miu_GNN.py                     Executable Socket-v6 kernel
├── kernel/                           Source in physical and implementation order
├── e3mu/
│   ├── __init__.py                   Names exported by the Python package
│   ├── __main__.py                   Entry point for python3 -m e3mu
│   ├── _backend.py                   Access to the single-file implementation
│   ├── api.py                        Checkpoints, prediction, relaxation and export
│   ├── calculator.py                 Atomic Simulation Environment calculator
│   └── cli.py                        Arguments and dispatch for e3mu
├── coupling/
│   ├── README.md                     Predictions through ASE and JSON
│   ├── ase_example.py                Energy and largest force magnitude
│   ├── cu4.xyz                        Four-site example geometry
│   ├── task_example.json             CPU prediction on that geometry
│   ├── model_manifest.schema.json    Checkpoint metadata
│   ├── prediction_result.schema.json Prediction fields and units
│   └── task_request.schema.json      Calculation inputs
├── Datasets_Preparation.py           Import and preparation of reference data
├── datasets/
│   └── README.md                     Data inventory and source terms
├── models/
│   ├── README.md                     Model cards and recommended modes
│   ├── base model with E-MAE 0.1428eV_atoms.pt
│   ├── base model with E-MAE 0.43eV_atoms.pt
│   └── Verify_Test_of_Base_Stage/    Archived Cu phonon tables, spectra and thermal curves
├── Verify_Program_Phonon.py          Phonon calculations and comparison plots
├── examples/
│   ├── argon.py                       Fitting atomic energies, forces and sparse responses
│   └── relax_cu4.py                   Relaxing the periodic copper cell
├── tests/
│   ├── test_benchmark_runner.py       Reconstruction of saved fits and interrupted calculations
│   ├── test_calculator_runtime.py     Engine scope, precision and shared checkpoints
│   ├── test_charge_stability.py       Curvature bounds and replica invariance
│   ├── test_checkpoint_surface.py     Selection of the potential from metadata and labels
│   ├── test_coupled_limits.py         Limits of the coupled electric and spin energy
│   ├── test_deepspin.py               Spin labels and field units for nickel oxide
│   ├── test_documentation_math.py     GitHub syntax for inline and displayed equations
│   ├── test_electric_branch.py        Electric work and periodic representatives
│   ├── test_electrostatic_limits.py   Image sums and permanent dipoles
│   ├── test_epc_folded_carriers.py    Carrier screening and lattice response
│   ├── test_euclidean_symmetry.py     Bond angles, parity and spin feedback
│   ├── test_hdf5_export.py            Atomic structures, observation masks and partitions
│   ├── test_interface_outputs.py      Units and shape conventions at public interfaces
│   ├── test_kernel_regression.py      Physical and dataset regression suite
│   ├── test_model_response_flags.py   Selection of physical derivative calculations
│   ├── test_molecular_d4.py           Charge-dependent dispersion coefficients
│   ├── test_optical_limits.py         Spectral thresholds, symmetry and sum rules
│   ├── test_phonon_branch.py          Displacement symmetry, periodic origins and devices
│   ├── test_prediction_outputs.py     Outputs requested through the prediction interface
│   ├── test_release.py                End-to-end checks of the self-test report
│   ├── test_standalone_sockets.py     Electric work, spin derivatives and nonlinear optics
│   └── test_wire_reference.py         Electrostatic reference of a charged wire
├── tools/
│   ├── split_kernel.py                Rebuild and verify the source tree
│   └── benchmarks/
│       ├── requirements.txt           Molecular fitting environment
│       ├── run.py                     Full comparison, restart and evaluation of selected states
│       ├── base_models.py             Checkpoint manifests and copper predictions
│       ├── rmd17.py                   Energy and force fits at two interaction depths
│       ├── rmd17_summary.py           Checkpoint replay and torsional torque
│       ├── rmd17.json                 Grouped errors for ethanol and malonaldehyde
│       ├── rmd17-matched.json         Extended fits with rank-two MACE features
│       ├── qm7x.py                    Charges, dipoles and polarizability
│       ├── qm7x_partition.py          Molecular identities and train–test assignment
│       ├── qm7x_summary.py            Component and molecular response errors
│       ├── qm7x.json                  Molecular response measurements
│       ├── qm7x-standard.json         Response errors on Neo Standard
│       ├── water.py                   Finite electric fields at fixed geometry
│       ├── nio.py                     Spin and lattice derivatives in nickel oxide
│       ├── born.py                    Dynamic charges in crystals
│       ├── loading.py                 HDF5 loading and graph reuse
│       └── scaling.py                 Force and training times across devices
├── docs/
│   ├── README.md                     Research questions, calculations and reading guide
│   ├── SOURCE_MAP.md                 Repository and source locations
│   ├── WHY_E3_MIU_GNN.md             Name, symmetry and mixed granularity
│   ├── PAPER.md                      Software article and numerical results
│   ├── BENCHMARKS.md                 Held-out measurements and baseline models
│   ├── SCIENTIFIC_BACKGROUND.md      Physical motivation
│   ├── ARCHITECTURE.md               Data flow and module dependencies
│   ├── PHYSICS.md                    Energies, response and derivatives
│   ├── FORMULAE.md                   Equations and implementing classes
│   ├── COUPLING.md                   Calculator settings, fields and external drivers
│   ├── OPTICAL_RESPONSE.md           Linear and nonlinear spectra
│   ├── QUANTUM_BAND_AND_EPC.md       Bands, modes and scattering
│   ├── DATASETS.md                   Sources, formats and units
│   ├── MULTISOURCE_AND_CALIBRATION.md  Energy references and classification
│   ├── TRAINING_AND_VALIDATION.md    Training stages and evaluation
│   ├── MLX_BACKEND_AND_PARITY.md     Backend execution and numerical comparisons
│   ├── API.md                        Python and command-line examples
│   ├── INTERFACES.md                 Tensor dimensions, names and units
│   ├── REPRODUCIBILITY.md            Environment and numerical protocols
│   └── assets/
│       ├── gui/                      Desktop training on twelve argon structures
│       ├── proposal/                 Six diagrams used by the technical articles
│       ├── publication/
│       │   ├── README.md             Figure and slide index
│       │   ├── Captions.md           Captions for the six figures
│       │   ├── Reading-notes.md      Physical interpretation of individual details
│       │   ├── svg/                  Vector drawings
│       │   ├── pdf/                  Article, slide deck, atlas and individual Figures/
│       │   └── slides/               Individual presentation pages in PNG format
│       ├── experiments/             Held-out response, timing and regression records
│       ├── generated/                Numerical figures, measured arrays and units
│       └── scripts/
│           ├── generate_kernel_figures.py   Numerical examples and execution plan
│           ├── measure_angular.py           Angle sweep at fixed bond lengths
│           ├── measure_reciprocity.py       Spin, electric and mechanical derivatives
│           ├── measure_relaxation.py        Modes under strain and electric field
│           ├── measure_cluster.py           Validation and radial forces in argon
│           ├── measure_quantum.py           Chain dispersion and polar screening
│           ├── measure_water_response.py    Periodic dipoles at fixed geometry
│           ├── measure_response_residuals.py Molecular contributions to electric response errors
│           ├── measure_neo_coverage.py    Coverage by collection and data source
│           ├── plot_benchmarks.py         Held-out errors and control models
│           ├── plot_validation.py         Validation forces over 600 epochs
│           ├── plot_scaling.py            Time per step and throughput
│           └── plot_neo_coverage.py         Structure counts and observed labels
├── IMPLEMENTATION_STATUS.md          Numerical tests and conditions
├── pyproject.toml                    Package metadata, dependencies and entry points
├── requirements.txt                  Scientific Python environment
├── MANIFEST.in                       Files included with the Python source distribution
├── .gitattributes                    Cross-platform file handling
├── .gitignore                        Local Python caches and build output
├── SHA256SUMS.txt                    File digests for the repository snapshot
├── CITATION.cff                      Software authors and citation
├── CONTRIBUTING.md                   Development and test procedures
├── NOTICE.md                         Attribution and distribution terms
└── LICENSE                           Research and non-commercial license
```

## Tracing a calculation

In the [first calculation](../README.md#installation-and-first-calculation), a checkpoint specifies the interactions among the copper atoms at [four positions](../coupling/cu4.xyz). The [calculator](../e3mu/calculator.py) builds the atomic graph on which the [message-passing block](../kernel/03_backbone/05_interaction.py) updates each site's features. The [coupled model](../kernel/11_energy/10_coupled_model.py) differentiates the sum of the active energy contributions to obtain the forces.

For a spectral calculation, the [electronic prior](../kernel/05_response/01_electronic_prior.py) sets the transition thresholds. The [optical kernel](../kernel/05_response/04_optical_kernel.py) constructs the response at the requested photon energies. The [band solver](../kernel/08_screening/06_baseline.py) provides a complementary calculation from orbital matrix elements.

The [benchmark chapter](BENCHMARKS.md) pairs each physical question with its observations, reference model and evaluation protocol. For example, [nickel oxide](BENCHMARKS.md#spin-and-lattice-motion-in-nickel-oxide) links derivatives of the [spin Hamiltonian](../kernel/11_energy/07_magnetism.py) to the [joint fit](../tools/benchmarks/nio.py) and its [force and torque errors](assets/experiments/nio.json).

### Locating a source line

The line numbers in the tables below refer to `E3_miu_GNN.py`. If an excerpt begins at line $`b`$ in that file, a definition on line $`n`$ appears at $`n-b+1`$ in the excerpt. The index in each topic links directly to the corresponding local line.

```bash
python3 tools/split_kernel.py --check
```

The [indexer](../tools/split_kernel.py) reads the Python syntax tree, compiles every excerpt and compares their ordered concatenation with the executable source byte for byte. After editing the executable file, `python3 tools/split_kernel.py --write` rebuilds the excerpts, symbol links and the directory tables below.

## Kernel directory tree

The [kernel index](../kernel/README.md) follows physical dependencies. The tree below follows source order. Open any topic to locate a definition or method. The line numbers refer to the [complete kernel](../E3_miu_GNN.py).

### Runtime and atomic data

[`kernel/01_foundations/`](../kernel/01_foundations/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_imports.py`](../kernel/01_foundations/01_imports.py) | 1–366 | Imports, numerical context and optional dependencies |
| [`02_runtime.py`](../kernel/01_foundations/02_runtime.py) | 367–959 | Device selection, units, runtime settings and utilities |
| [`03_structures.py`](../kernel/01_foundations/03_structures.py) | 960–1366 | Dataset keys, extended XYZ frames and labels |
| [`04_graphs.py`](../kernel/01_foundations/04_graphs.py) | 1367–2228 | Atomic configurations, neighbor lists and graph construction |
| [`05_schema.py`](../kernel/01_foundations/05_schema.py) | 2229–2831 | Structure and atom labels, physical units and split identifiers |
| [`06_hdf5.py`](../kernel/01_foundations/06_hdf5.py) | 2832–3523 | HDF5 iteration, streaming plans and subset selection |
| [`07_quantum_records.py`](../kernel/01_foundations/07_quantum_records.py) | 3524–4716 | Orbital, spectral and electron–phonon reference records |

### Dataset preparation and sampling

[`kernel/02_archives/`](../kernel/02_archives/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_energy_references.py`](../kernel/02_archives/01_energy_references.py) | 4717–4977 | Elemental energies and source-specific energy offsets |
| [`02_topology.py`](../kernel/02_archives/02_topology.py) | 4978–6048 | Neighbor caches and composite index maps |
| [`03_datasets.py`](../kernel/02_archives/03_datasets.py) | 6049–6433 | Composite topology construction and graph datasets |
| [`04_streams.py`](../kernel/02_archives/04_streams.py) | 6434–7298 | Byte streams, composite archives and indexing |
| [`05_ingestion.py`](../kernel/02_archives/05_ingestion.py) | 7299–7911 | Prefetching, record validation and OMat24 ingestion |
| [`06_capabilities.py`](../kernel/02_archives/06_capabilities.py) | 7912–8631 | Available labels, training options and batch sizing |
| [`07_model_selection.py`](../kernel/02_archives/07_model_selection.py) | 8632–9073 | Architecture options, parameter counts and in-memory graphs |
| [`08_reductions.py`](../kernel/02_archives/08_reductions.py) | 9074–9614 | Segment reductions, weights and robust losses |
| [`09_stress_targets.py`](../kernel/02_archives/09_stress_targets.py) | 9615–9893 | Dimensional stress components and spectral controls |

### Euclidean symmetry and atomic messages

[`kernel/03_backbone/`](../kernel/03_backbone/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_configuration.py`](../kernel/03_backbone/01_configuration.py) | 9894–10086 | Model parameters, parity, interaction depth and optional response channels |
| [`02_tensor_bases.py`](../kernel/03_backbone/02_tensor_bases.py) | 10087–10342 | Cartesian traceless bases and element embeddings |
| [`03_radial_filters.py`](../kernel/03_backbone/03_radial_filters.py) | 10343–10534 | Smooth cutoffs, radial basis functions and bounded feature maps |
| [`04_legacy_block.py`](../kernel/03_backbone/04_legacy_block.py) | 10535–10641 | Rotation-equivariant update for earlier checkpoints |
| [`05_interaction.py`](../kernel/03_backbone/05_interaction.py) | 10642–10941 | Polar and axial messages, tensor contractions and invariant gates |
| [`06_propagation.py`](../kernel/03_backbone/06_propagation.py) | 10942–11153 | Graph propagation, periodic shifts and feature-wise linear modulation |
| [`07_readout.py`](../kernel/03_backbone/07_readout.py) | 11154–11235 | Atomic readouts, fourth-order elastic harmonics and charge per atom |

### Periodicity and physics sockets

[`kernel/04_geometry/`](../kernel/04_geometry/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_geometry.py`](../kernel/04_geometry/01_geometry.py) | 11236–11405 | Periodic subspaces, invariant measures and cell projectors |
| [`02_state.py`](../kernel/04_geometry/02_state.py) | 11406–11804 | Shared node tensors, directed edges and bond features |
| [`03_registry.py`](../kernel/04_geometry/03_registry.py) | 11805–12134 | Socket specifications, dependencies and the total energy |
| [`04_elasticity.py`](../kernel/04_geometry/04_elasticity.py) | 12135–12373 | Elastic stiffness, spin exchange and shared tensor contractions |
| [`05_energy_sockets.py`](../kernel/04_geometry/05_energy_sockets.py) | 12374–12670 | Energy, electrostatics, dispersion, elasticity and static response |

### Optical response and physical observables

[`kernel/05_response/`](../kernel/05_response/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_electronic_prior.py`](../kernel/05_response/01_electronic_prior.py) | 12671–13267 | Transition thresholds, electronic priors and continuum poles |
| [`02_residues.py`](../kernel/05_response/02_residues.py) | 13268–13734 | Tensor residues, symmetry and ionic polarizability |
| [`03_causal_response.py`](../kernel/05_response/03_causal_response.py) | 13735–14694 | Retarded kernels, frequency products and optical vertices |
| [`04_optical_kernel.py`](../kernel/05_response/04_optical_kernel.py) | 14695–15273 | Linear response, excitons and second-harmonic generation |
| [`05_objectives.py`](../kernel/05_response/05_objectives.py) | 15274–16356 | Spectral integration, line shapes and comparison of complex tensors |
| [`06_response_sockets.py`](../kernel/05_response/06_response_sockets.py) | 16357–16662 | Optical, magnetic and electron–phonon interfaces |

### Orbital couplings and Bloch spectra

[`kernel/06_orbitals/`](../kernel/06_orbitals/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_angular_couplings.py`](../kernel/06_orbitals/01_angular_couplings.py) | 16663–17134 | Orbital labels, real Clebsch–Gordan coefficients and array operations |
| [`02_hopping.py`](../kernel/06_orbitals/02_hopping.py) | 17135–17729 | Radial tables, local environments and real-space matrix elements |
| [`03_bloch_frames.py`](../kernel/06_orbitals/03_bloch_frames.py) | 17730–18346 | Orbital support, Bloch transformations and eigensystem derivatives |
| [`04_eigensolvers.py`](../kernel/06_orbitals/04_eigensolvers.py) | 18347–19092 | Metric factorization and precision control for the Bloch problem |
| [`05_populations.py`](../kernel/06_orbitals/05_populations.py) | 19093–20106 | Band projections, occupations and paths through reciprocal space |

### Electronic transitions and optical matrix elements

[`kernel/07_transitions/`](../kernel/07_transitions/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_band_edges.py`](../kernel/07_transitions/01_band_edges.py) | 20107–20837 | Band edges, transition amplitudes and optical derivatives |
| [`02_transition_sums.py`](../kernel/07_transitions/02_transition_sums.py) | 20838–22016 | Transition sums and spectral integration grids |
| [`03_collective_residues.py`](../kernel/07_transitions/03_collective_residues.py) | 22017–22585 | Collective transition modes and oscillator strengths |
| [`04_quadrature.py`](../kernel/07_transitions/04_quadrature.py) | 22586–23393 | Mesh symmetry, interpolation and local band expansions |
| [`05_thermal_response.py`](../kernel/07_transitions/05_thermal_response.py) | 23394–23827 | Fermi occupations and temperature-dependent nonlinear response |
| [`06_frozen_transitions.py`](../kernel/07_transitions/06_frozen_transitions.py) | 23828–24791 | Transition archives, interpolation and orbital frames |
| [`07_pair_frames.py`](../kernel/07_transitions/07_pair_frames.py) | 24792–25354 | Pair frames and indexed transition matrices |

### Screening and the optical baseline

[`kernel/08_screening/`](../kernel/08_screening/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_local_fields.py`](../kernel/08_screening/01_local_fields.py) | 25355–25792 | Local charge distributions and orbital mixing |
| [`02_interaction_metrics.py`](../kernel/08_screening/02_interaction_metrics.py) | 25793–26434 | Cell integrals, multipoles and screened interaction metrics |
| [`03_electron_hole_pairs.py`](../kernel/08_screening/03_electron_hole_pairs.py) | 26435–27041 | Screened pair operators and electron–hole transitions |
| [`04_excitons.py`](../kernel/08_screening/04_excitons.py) | 27042–27790 | Variational excitations, spectral weights and retarded response |
| [`05_optical_basis.py`](../kernel/08_screening/05_optical_basis.py) | 27791–28632 | Basis compilation, optical packets and integration cells |
| [`06_baseline.py`](../kernel/08_screening/06_baseline.py) | 28633–29144 | Optical spectra from the band Hamiltonian |
| [`07_coupling_modes.py`](../kernel/08_screening/07_coupling_modes.py) | 29145–29863 | Spectral mixing, screening and derivatives of the optical baseline |
| [`08_inline_bands.py`](../kernel/08_screening/08_inline_bands.py) | 29864–30475 | Differentiable band calculations and optical mixing |

### Projected operators and lattice dynamics

[`kernel/09_hamiltonian/`](../kernel/09_hamiltonian/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_projected_blocks.py`](../kernel/09_hamiltonian/01_projected_blocks.py) | 30476–30992 | Orbital subspaces and projected matrix elements |
| [`02_band_operators.py`](../kernel/09_hamiltonian/02_band_operators.py) | 30993–31660 | Projected and multipole band operators |
| [`03_band_socket.py`](../kernel/09_hamiltonian/03_band_socket.py) | 31661–31966 | Electronic Hamiltonian, overlap, spin and requested band outputs |
| [`04_supercells.py`](../kernel/09_hamiltonian/04_supercells.py) | 31967–32679 | Commensurate images, supercells and displacement patterns |
| [`05_force_constants.py`](../kernel/09_hamiltonian/05_force_constants.py) | 32680–33043 | Energy curvature, force constants and dynamical matrices |
| [`06_differentiation.py`](../kernel/09_hamiltonian/06_differentiation.py) | 33044–33580 | Supercell force constants from automatic differentiation |

### Phonons and electron–phonon coupling

[`kernel/10_scattering/`](../kernel/10_scattering/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_polar_response.py`](../kernel/10_scattering/01_polar_response.py) | 33581–34334 | Band derivatives, polar fields and mode conventions |
| [`02_strain.py`](../kernel/10_scattering/02_strain.py) | 34335–34918 | Metric projection, elastic relaxation and internal strain |
| [`03_short_range.py`](../kernel/10_scattering/03_short_range.py) | 34919–35696 | Three-center derivatives, local scattering and basis motion |
| [`04_image_sums.py`](../kernel/10_scattering/04_image_sums.py) | 35697–36366 | Periodic folding, displaced bonds and phonon messages |
| [`05_phonon_mesh.py`](../kernel/10_scattering/05_phonon_mesh.py) | 36367–37171 | Primitive meshes, dynamical matrices and cached modes |
| [`06_scattering_plan.py`](../kernel/10_scattering/06_scattering_plan.py) | 37172–37833 | Scattering grids, acoustic sum rules and phonon frequencies |
| [`07_scattering_matrix.py`](../kernel/10_scattering/07_scattering_matrix.py) | 37834–38096 | Electron–phonon matrix elements, linewidths and spectral weights |
| [`08_transport.py`](../kernel/10_scattering/08_transport.py) | 38097–38757 | Bloch windows, band derivatives and transport factors |
| [`09_quantum_window.py`](../kernel/10_scattering/09_quantum_window.py) | 38758–39638 | Joint electronic and vibrational calculations |

### Coupled energy, forces and fields

[`kernel/11_energy/`](../kernel/11_energy/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_potential.py`](../kernel/11_energy/01_potential.py) | 39639–40157 | Socket registration, atomic energies and response adapters |
| [`02_derivatives.py`](../kernel/11_energy/02_derivatives.py) | 40158–40842 | Electric fields, differentiable geometry, forces and stresses |
| [`03_electrostatics.py`](../kernel/11_energy/03_electrostatics.py) | 40843–41645 | Coulomb kernels, constrained charges and numerical stability |
| [`04_polarization.py`](../kernel/11_energy/04_polarization.py) | 41646–41840 | Induced dipoles and self-consistent polarization |
| [`05_dispersion_data.py`](../kernel/11_energy/05_dispersion_data.py) | 41841–42441 | Embedded reference coefficients for D4 dispersion |
| [`06_dispersion.py`](../kernel/11_energy/06_dispersion.py) | 42442–42694 | Molecular and periodic dispersion energies |
| [`07_magnetism.py`](../kernel/11_energy/07_magnetism.py) | 42695–43025 | Exchange, anisotropy and spin–orbit interactions |
| [`08_field_model.py`](../kernel/11_energy/08_field_model.py) | 43026–43852 | Electric response and energy derivatives in the two-layer model |
| [`09_checkpoints.py`](../kernel/11_energy/09_checkpoints.py) | 43853–44211 | Checkpoint loading, configuration migration and parameter transfer |
| [`10_coupled_model.py`](../kernel/11_energy/10_coupled_model.py) | 44212–45571 | Charge and spin feedback, the total energy and its derivatives |

### Apple MLX execution and portable export

[`kernel/12_mlx/`](../kernel/12_mlx/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_runtime.py`](../kernel/12_mlx/01_runtime.py) | 45572–46222 | MLX availability, device capabilities and numerical primitives |
| [`02_linear_algebra.py`](../kernel/12_mlx/02_linear_algebra.py) | 46223–46871 | Curvature, array indexing and differentiable linear algebra |
| [`03_graph_inputs.py`](../kernel/12_mlx/03_graph_inputs.py) | 46872–47571 | Atomic graphs, spin pairs and static model specifications |
| [`04_propagation.py`](../kernel/12_mlx/04_propagation.py) | 47572–48102 | MLX message passing and local energy evaluation |
| [`05_electrostatics.py`](../kernel/12_mlx/05_electrostatics.py) | 48103–48799 | Periodic images, electrostatic solvers and spin conditioning |
| [`06_response.py`](../kernel/12_mlx/06_response.py) | 48800–49322 | Elastic, optical and spectral observables |
| [`07_energy.py`](../kernel/12_mlx/07_energy.py) | 49323–49839 | Coupled energy terms, augmented inputs and dispersion |
| [`08_evaluation.py`](../kernel/12_mlx/08_evaluation.py) | 49840–50267 | Evaluation of observables and their derivatives |
| [`09_pullback.py`](../kernel/12_mlx/09_pullback.py) | 50268–50526 | Vector–Jacobian products and the PyTorch gradient interface |
| [`10_engine.py`](../kernel/12_mlx/10_engine.py) | 50527–51283 | Engine binding, execution and parameter synchronization |
| [`11_torchscript.py`](../kernel/12_mlx/11_torchscript.py) | 51284–51708 | TorchScript ground-state blocks and SevenNet export |

### Optimization and model selection

[`kernel/13_training/`](../kernel/13_training/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_configuration.py`](../kernel/13_training/01_configuration.py) | 51709–52835 | Training parameters and validation metrics |
| [`02_losses.py`](../kernel/13_training/02_losses.py) | 52836–53809 | Weighted objectives, moment fitting and tensor losses |
| [`03_search_space.py`](../kernel/13_training/03_search_space.py) | 53810–54256 | Search parameters, sampling and Bayesian updates |
| [`04_search.py`](../kernel/13_training/04_search.py) | 54257–56687 | Model selection and optimization trials |
| [`05_force_weights.py`](../kernel/13_training/05_force_weights.py) | 56688–57110 | Force strata, observation masks and class weights |
| [`06_elastic_systems.py`](../kernel/13_training/06_elastic_systems.py) | 57111–57927 | Linear solves and relaxation constraints for elastic targets |
| [`07_elastic_losses.py`](../kernel/13_training/07_elastic_losses.py) | 57928–58631 | Elastic objectives and mechanical validation |
| [`08_optical_losses.py`](../kernel/13_training/08_optical_losses.py) | 58632–59235 | Energy gaps, absorption, optical objectives and validation |

### Fitting electronic and vibrational observables

[`kernel/14_quantum_training/`](../kernel/14_quantum_training/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_band_models.py`](../kernel/14_quantum_training/01_band_models.py) | 59236–60196 | Orbital initialization, basis selection and band fitting |
| [`02_lattice_models.py`](../kernel/14_quantum_training/02_lattice_models.py) | 60197–60653 | Electronic fitting and harmonic force constants |
| [`03_moments.py`](../kernel/14_quantum_training/03_moments.py) | 60654–61612 | Moment constraints and fitting of phonon spectra |
| [`04_phonon_losses.py`](../kernel/14_quantum_training/04_phonon_losses.py) | 61613–62253 | Dynamical matrices, band dispersion and spectral objectives |
| [`05_vertex_fit.py`](../kernel/14_quantum_training/05_vertex_fit.py) | 62254–62946 | Scattering amplitudes and coupling to lattice distortions |
| [`06_symmetry_sectors.py`](../kernel/14_quantum_training/06_symmetry_sectors.py) | 62947–63525 | Symmetry-resolved fitting and band ensembles |
| [`07_integration.py`](../kernel/14_quantum_training/07_integration.py) | 63526–64274 | Symmetry stars, optical integration rules and error estimates |
| [`08_dispersion.py`](../kernel/14_quantum_training/08_dispersion.py) | 64275–65356 | Orbital parameters, band dispersion and quantum losses |
| [`09_transitions.py`](../kernel/14_quantum_training/09_transitions.py) | 65357–65886 | Optical supervision, diagnostics and grid preparation |

### Training, evaluation and physical tests

[`kernel/15_execution/`](../kernel/15_execution/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_training_entry.py`](../kernel/15_execution/01_training_entry.py) | 65887–66215 | Parameter averaging, training entry points and checkpoint weights |
| [`02_sampling.py`](../kernel/15_execution/02_sampling.py) | 66216–66825 | Grouped batches and composite dataset sampling |
| [`03_training_loop.py`](../kernel/15_execution/03_training_loop.py) | 66826–70600 | Training epochs, loss assembly, gradients and validation |
| [`04_loading.py`](../kernel/15_execution/04_loading.py) | 70601–71121 | Configuration parsing and inference models |
| [`05_evaluation.py`](../kernel/15_execution/05_evaluation.py) | 71122–71786 | Checkpoint evaluation and error aggregation |
| [`06_self_tests.py`](../kernel/15_execution/06_self_tests.py) | 71787–72056 | Symmetry checks, derivatives and the regression entry point |

### Desktop applications and optical archives

[`kernel/16_desktop/`](../kernel/16_desktop/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_widgets.py`](../kernel/16_desktop/01_widgets.py) | 72057–72441 | Desktop controls and model settings |
| [`02_optical_export.py`](../kernel/16_desktop/02_optical_export.py) | 72442–73223 | Export options and optical reference states |
| [`03_optical_grid.py`](../kernel/16_desktop/03_optical_grid.py) | 73224–73966 | Momentum grids, optical metadata and import |
| [`04_tk_controls.py`](../kernel/16_desktop/04_tk_controls.py) | 73967–74267 | Tkinter socket controls |
| [`05_tk_application.py`](../kernel/16_desktop/05_tk_application.py) | 74268–77046 | Tkinter training and evaluation application |
| [`06_parameters.py`](../kernel/16_desktop/06_parameters.py) | 77047–78031 | Parameter descriptions and default values |
| [`07_validation.py`](../kernel/16_desktop/07_validation.py) | 78032–79002 | Numeric bounds, option dependencies and interface validation |
| [`08_qt_controls.py`](../kernel/16_desktop/08_qt_controls.py) | 79003–79513 | PyQt6 controls and dynamic socket panels |
| [`09_qt_application.py`](../kernel/16_desktop/09_qt_application.py) | 79514–84314 | PyQt6 training, monitoring and evaluation application |

### Two-dimensional materials and public entry points

[`kernel/17_interfaces/`](../kernel/17_interfaces/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_sheet_options.py`](../kernel/17_interfaces/01_sheet_options.py) | 84315–84667 | Sheet observables, training stages and symmetry presets |
| [`02_sheet_data.py`](../kernel/17_interfaces/02_sheet_data.py) | 84668–85336 | Two-dimensional reference archives and graph construction |
| [`03_sheet_training.py`](../kernel/17_interfaces/03_sheet_training.py) | 85337–85641 | Training and evaluation on mixed sheet data |
| [`04_prediction.py`](../kernel/17_interfaces/04_prediction.py) | 85642–86207 | Structure inputs and prediction output |
| [`05_arguments.py`](../kernel/17_interfaces/05_arguments.py) | 86208–86554 | Command-line options for optical and mechanical response |
| [`06_manifest.py`](../kernel/17_interfaces/06_manifest.py) | 86555–86984 | Dataset metadata and record selection |
| [`07_adapters.py`](../kernel/17_interfaces/07_adapters.py) | 86985–87243 | Structure readers and dataset conversion |
| [`08_routing.py`](../kernel/17_interfaces/08_routing.py) | 87244–87727 | Target selection, dependencies and compatibility checks |
| [`09_sessions.py`](../kernel/17_interfaces/09_sessions.py) | 87728–88326 | Shared controls and interface state |
| [`10_cli.py`](../kernel/17_interfaces/10_cli.py) | 88327–88617 | Command parser and program entry point |
