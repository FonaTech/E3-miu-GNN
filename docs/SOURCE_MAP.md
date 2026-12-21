# Repository and kernel source map

**Yufeng Zhan and Guohua Hu**

[Research documentation](README.md) · [Browse the kernel by physical process](../kernel/README.md) · [Open the complete implementation](../E3_miu_GNN.py) · [Read the model equations](FORMULAE.md)

The [command line](../e3mu/cli.py), [Python interface](../e3mu/api.py) and [ASE calculator](../e3mu/calculator.py) load the same computational kernel. Its source resides in `E3_miu_GNN.py`. The `kernel/` directory divides the file at complete Python definitions. A class stays together with its methods, and a decorated function stays together with its decorators.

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
│   ├── base model with E-MAE 0.1428eV_atoms.pt
│   ├── base model with E-MAE 0.43eV_atoms.pt
│   └── Verify_Test_of_Base_Stage/    Archived Cu phonon tables, spectra and thermal curves
├── Verify_Program_Phonon.py          Phonon calculations and comparison plots
├── tests/
│   ├── test_euclidean_symmetry.py    Bond angles, tensor transformations and spin feedback
│   ├── test_hdf5_export.py           Atomic structures, observation masks and data partitions
│   ├── test_kernel_regression.py     Physical and dataset regression suite
│   └── test_release.py               End-to-end checks of the self-test report
├── tools/
│   └── split_kernel.py               Rebuild and compare the source excerpts
├── docs/
│   ├── README.md                     Research questions, calculations and reading guide
│   ├── SOURCE_MAP.md                 Repository and source locations
│   ├── WHY_E3_MIU_GNN.md             Name, symmetry and mixed granularity
│   ├── PAPER.md                      Research article
│   ├── SCIENTIFIC_BACKGROUND.md      Physical motivation
│   ├── ARCHITECTURE.md               Data flow and module dependencies
│   ├── PHYSICS.md                    Energies, response and derivatives
│   ├── FORMULAE.md                   Equations and implementing classes
│   ├── COUPLING.md                   Electric and magnetic feedback
│   ├── OPTICAL_RESPONSE.md           Linear and nonlinear spectra
│   ├── QUANTUM_BAND_AND_EPC.md       Bands, modes and scattering
│   ├── DATASETS.md                   Sources, formats and units
│   ├── MULTISOURCE_AND_CALIBRATION.md  Energy references and classification
│   ├── TRAINING_AND_VALIDATION.md    Training stages and evaluation
│   ├── MLX_BACKEND_AND_PARITY.md     Backend execution and numerical comparisons
│   ├── API.md                        Python and command-line examples
│   ├── INTERFACES.md                 Tensor dimensions, names and units
│   ├── REPRODUCIBILITY.md            Environment and numerical protocols
│   ├── LICENSE_RATIONALE.md          Licensing rationale in Chinese
│   ├── licensing/                    Licensing history and historical MIT text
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
│       ├── generated/                Numerical figures, measured arrays and units
│       └── scripts/
│           ├── generate_kernel_figures.py   Numerical examples and execution plan
│           ├── measure_angular.py           Angle sweep at fixed bond lengths
│           ├── measure_reciprocity.py       Spin, electric and mechanical derivatives
│           ├── measure_relaxation.py        Modes under strain and electric field
│           ├── measure_cluster.py           Validation and radial forces in argon
│           ├── measure_quantum.py           Chain dispersion and polar screening
│           ├── measure_water_response.py    Periodic dipoles at fixed geometry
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

The original line number and the line number in a source excerpt differ by a fixed offset. Subtract the first original line of the excerpt and add one. The symbol indexes in each folder perform this conversion directly in their links.

## Kernel directory tree

The [kernel index](../kernel/README.md) follows physical dependencies. The tree below follows source order. Open any topic to locate a definition or method. The line numbers refer to the [complete kernel](../E3_miu_GNN.py).

### Runtime and atomic data

[`kernel/01_foundations/`](../kernel/01_foundations/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_imports.py`](../kernel/01_foundations/01_imports.py) | 1–373 | Imports, numerical context and optional dependencies |
| [`02_runtime.py`](../kernel/01_foundations/02_runtime.py) | 374–966 | Device selection, units, runtime settings and utilities |
| [`03_structures.py`](../kernel/01_foundations/03_structures.py) | 967–1368 | Dataset keys, extended XYZ frames and labels |
| [`04_graphs.py`](../kernel/01_foundations/04_graphs.py) | 1369–2207 | Atomic configurations, neighbour lists and graph construction |
| [`05_schema.py`](../kernel/01_foundations/05_schema.py) | 2208–2749 | Structure and atom labels, physical units and split identifiers |
| [`06_hdf5.py`](../kernel/01_foundations/06_hdf5.py) | 2750–3439 | HDF5 iteration, streaming plans and subset selection |
| [`07_quantum_records.py`](../kernel/01_foundations/07_quantum_records.py) | 3440–4621 | Orbital, spectral and electron–phonon reference records |

### Dataset preparation and sampling

[`kernel/02_archives/`](../kernel/02_archives/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_energy_references.py`](../kernel/02_archives/01_energy_references.py) | 4622–4882 | Elemental energies and source-specific energy offsets |
| [`02_topology.py`](../kernel/02_archives/02_topology.py) | 4883–5953 | Neighbour caches and composite index maps |
| [`03_datasets.py`](../kernel/02_archives/03_datasets.py) | 5954–6338 | Composite topology construction and graph datasets |
| [`04_streams.py`](../kernel/02_archives/04_streams.py) | 6339–7203 | Byte streams, composite archives and indexing |
| [`05_ingestion.py`](../kernel/02_archives/05_ingestion.py) | 7204–7814 | Prefetching, record validation and OMat24 ingestion |
| [`06_capabilities.py`](../kernel/02_archives/06_capabilities.py) | 7815–8536 | Available labels, training options and batch sizing |
| [`07_model_selection.py`](../kernel/02_archives/07_model_selection.py) | 8537–8980 | Architecture options, parameter counts and in-memory graphs |
| [`08_reductions.py`](../kernel/02_archives/08_reductions.py) | 8981–9521 | Segment reductions, weights and robust losses |
| [`09_stress_targets.py`](../kernel/02_archives/09_stress_targets.py) | 9522–9800 | Dimensional stress components and spectral controls |

### Euclidean symmetry and atomic messages

[`kernel/03_backbone/`](../kernel/03_backbone/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_configuration.py`](../kernel/03_backbone/01_configuration.py) | 9801–9989 | Model parameters, parity, interaction depth and optional response channels |
| [`02_tensor_bases.py`](../kernel/03_backbone/02_tensor_bases.py) | 9990–10245 | Cartesian traceless bases and element embeddings |
| [`03_radial_filters.py`](../kernel/03_backbone/03_radial_filters.py) | 10246–10437 | Smooth cutoffs, radial basis functions and bounded feature maps |
| [`04_legacy_block.py`](../kernel/03_backbone/04_legacy_block.py) | 10438–10544 | Rotation-equivariant update for earlier checkpoints |
| [`05_interaction.py`](../kernel/03_backbone/05_interaction.py) | 10545–10844 | Polar and axial messages, tensor contractions and invariant gates |
| [`06_propagation.py`](../kernel/03_backbone/06_propagation.py) | 10845–11056 | Graph propagation, periodic shifts and feature-wise linear modulation |
| [`07_readout.py`](../kernel/03_backbone/07_readout.py) | 11057–11138 | Atomic readouts, fourth-order elastic harmonics and charge per atom |

### Periodicity and physics sockets

[`kernel/04_geometry/`](../kernel/04_geometry/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_geometry.py`](../kernel/04_geometry/01_geometry.py) | 11139–11308 | Periodic subspaces, invariant measures and cell projectors |
| [`02_state.py`](../kernel/04_geometry/02_state.py) | 11309–11707 | Shared node tensors, directed edges and bond features |
| [`03_registry.py`](../kernel/04_geometry/03_registry.py) | 11708–12037 | Socket specifications, dependencies and the total energy |
| [`04_elasticity.py`](../kernel/04_geometry/04_elasticity.py) | 12038–12252 | Elastic stiffness, spin exchange and shared tensor contractions |
| [`05_energy_sockets.py`](../kernel/04_geometry/05_energy_sockets.py) | 12253–12549 | Energy, electrostatics, dispersion, elasticity and static response |

### Optical response and physical observables

[`kernel/05_response/`](../kernel/05_response/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_electronic_prior.py`](../kernel/05_response/01_electronic_prior.py) | 12550–13146 | Transition thresholds, electronic priors and continuum poles |
| [`02_residues.py`](../kernel/05_response/02_residues.py) | 13147–13589 | Tensor residues, symmetry and ionic polarizability |
| [`03_causal_response.py`](../kernel/05_response/03_causal_response.py) | 13590–14481 | Retarded kernels, frequency products and optical vertices |
| [`04_optical_kernel.py`](../kernel/05_response/04_optical_kernel.py) | 14482–15062 | Linear response, excitons and second-harmonic generation |
| [`05_objectives.py`](../kernel/05_response/05_objectives.py) | 15063–16145 | Spectral integration, line shapes and comparison of complex tensors |
| [`06_response_sockets.py`](../kernel/05_response/06_response_sockets.py) | 16146–16449 | Optical, magnetic and electron–phonon interfaces |

### Orbital couplings and Bloch spectra

[`kernel/06_orbitals/`](../kernel/06_orbitals/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_angular_couplings.py`](../kernel/06_orbitals/01_angular_couplings.py) | 16450–16887 | Orbital labels, real Clebsch–Gordan coefficients and array operations |
| [`02_hopping.py`](../kernel/06_orbitals/02_hopping.py) | 16888–17482 | Radial tables, local environments and real-space matrix elements |
| [`03_bloch_frames.py`](../kernel/06_orbitals/03_bloch_frames.py) | 17483–18099 | Orbital support, Bloch transformations and eigensystem derivatives |
| [`04_eigensolvers.py`](../kernel/06_orbitals/04_eigensolvers.py) | 18100–18845 | Metric factorization and precision control for the Bloch problem |
| [`05_populations.py`](../kernel/06_orbitals/05_populations.py) | 18846–19859 | Band projections, occupations and paths through reciprocal space |

### Electronic transitions and optical matrix elements

[`kernel/07_transitions/`](../kernel/07_transitions/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_band_edges.py`](../kernel/07_transitions/01_band_edges.py) | 19860–20590 | Band edges, transition amplitudes and optical derivatives |
| [`02_transition_sums.py`](../kernel/07_transitions/02_transition_sums.py) | 20591–21769 | Transition sums and spectral integration grids |
| [`03_collective_residues.py`](../kernel/07_transitions/03_collective_residues.py) | 21770–22338 | Collective transition modes and oscillator strengths |
| [`04_quadrature.py`](../kernel/07_transitions/04_quadrature.py) | 22339–23146 | Mesh symmetry, interpolation and local band expansions |
| [`05_thermal_response.py`](../kernel/07_transitions/05_thermal_response.py) | 23147–23580 | Fermi occupations and temperature-dependent nonlinear response |
| [`06_frozen_transitions.py`](../kernel/07_transitions/06_frozen_transitions.py) | 23581–24544 | Transition archives, interpolation and orbital frames |
| [`07_pair_frames.py`](../kernel/07_transitions/07_pair_frames.py) | 24545–25107 | Pair frames and indexed transition matrices |

### Screening and the optical baseline

[`kernel/08_screening/`](../kernel/08_screening/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_local_fields.py`](../kernel/08_screening/01_local_fields.py) | 25108–25545 | Local charge distributions and orbital mixing |
| [`02_interaction_metrics.py`](../kernel/08_screening/02_interaction_metrics.py) | 25546–26187 | Cell integrals, multipoles and screened interaction metrics |
| [`03_electron_hole_pairs.py`](../kernel/08_screening/03_electron_hole_pairs.py) | 26188–26794 | Screened pair operators and electron–hole transitions |
| [`04_excitons.py`](../kernel/08_screening/04_excitons.py) | 26795–27543 | Variational excitations, spectral weights and retarded response |
| [`05_optical_basis.py`](../kernel/08_screening/05_optical_basis.py) | 27544–28385 | Basis compilation, optical packets and integration cells |
| [`06_baseline.py`](../kernel/08_screening/06_baseline.py) | 28386–28897 | Optical spectra from the band Hamiltonian |
| [`07_coupling_modes.py`](../kernel/08_screening/07_coupling_modes.py) | 28898–29616 | Spectral mixing, screening and derivatives of the optical baseline |
| [`08_inline_bands.py`](../kernel/08_screening/08_inline_bands.py) | 29617–30228 | Differentiable band calculations and optical mixing |

### Projected operators and lattice dynamics

[`kernel/09_hamiltonian/`](../kernel/09_hamiltonian/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_projected_blocks.py`](../kernel/09_hamiltonian/01_projected_blocks.py) | 30229–30745 | Orbital subspaces and projected matrix elements |
| [`02_band_operators.py`](../kernel/09_hamiltonian/02_band_operators.py) | 30746–31413 | Projected and multipole band operators |
| [`03_band_socket.py`](../kernel/09_hamiltonian/03_band_socket.py) | 31414–31719 | Electronic Hamiltonian, overlap, spin and requested band outputs |
| [`04_supercells.py`](../kernel/09_hamiltonian/04_supercells.py) | 31720–32427 | Commensurate images, supercells and displacement patterns |
| [`05_force_constants.py`](../kernel/09_hamiltonian/05_force_constants.py) | 32428–32799 | Energy curvature, force constants and dynamical matrices |
| [`06_differentiation.py`](../kernel/09_hamiltonian/06_differentiation.py) | 32800–33336 | Supercell force constants from automatic differentiation |

### Phonons and electron–phonon coupling

[`kernel/10_scattering/`](../kernel/10_scattering/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_polar_response.py`](../kernel/10_scattering/01_polar_response.py) | 33337–33961 | Band derivatives, polar fields and mode conventions |
| [`02_strain.py`](../kernel/10_scattering/02_strain.py) | 33962–34543 | Metric projection, elastic relaxation and internal strain |
| [`03_short_range.py`](../kernel/10_scattering/03_short_range.py) | 34544–35321 | Three-centre derivatives, local scattering and basis motion |
| [`04_image_sums.py`](../kernel/10_scattering/04_image_sums.py) | 35322–35991 | Periodic folding, displaced bonds and phonon messages |
| [`05_phonon_mesh.py`](../kernel/10_scattering/05_phonon_mesh.py) | 35992–36796 | Primitive meshes, dynamical matrices and cached modes |
| [`06_scattering_plan.py`](../kernel/10_scattering/06_scattering_plan.py) | 36797–37453 | Scattering grids, acoustic sum rules and phonon frequencies |
| [`07_scattering_matrix.py`](../kernel/10_scattering/07_scattering_matrix.py) | 37454–37717 | Electron–phonon matrix elements, linewidths and spectral weights |
| [`08_transport.py`](../kernel/10_scattering/08_transport.py) | 37718–38358 | Bloch windows, band derivatives and transport factors |
| [`09_quantum_window.py`](../kernel/10_scattering/09_quantum_window.py) | 38359–39244 | Joint electronic and vibrational calculations |

### Coupled energy, forces and fields

[`kernel/11_energy/`](../kernel/11_energy/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_potential.py`](../kernel/11_energy/01_potential.py) | 39245–39763 | Socket registration, atomic energies and response adapters |
| [`02_derivatives.py`](../kernel/11_energy/02_derivatives.py) | 39764–40478 | Electric fields, differentiable geometry, forces and stresses |
| [`03_electrostatics.py`](../kernel/11_energy/03_electrostatics.py) | 40479–41175 | Coulomb kernels, constrained charges and numerical stability |
| [`04_polarization.py`](../kernel/11_energy/04_polarization.py) | 41176–41367 | Induced dipoles and self-consistent polarization |
| [`05_dispersion_data.py`](../kernel/11_energy/05_dispersion_data.py) | 41368–41968 | Embedded reference coefficients for D4 dispersion |
| [`06_dispersion.py`](../kernel/11_energy/06_dispersion.py) | 41969–42228 | Molecular and periodic dispersion energies |
| [`07_magnetism.py`](../kernel/11_energy/07_magnetism.py) | 42229–42517 | Exchange, anisotropy and spin–orbit interactions |
| [`08_field_model.py`](../kernel/11_energy/08_field_model.py) | 42518–43343 | Electric response and energy derivatives in the two-layer model |
| [`09_checkpoints.py`](../kernel/11_energy/09_checkpoints.py) | 43344–43699 | Checkpoint loading, configuration migration and parameter transfer |
| [`10_coupled_model.py`](../kernel/11_energy/10_coupled_model.py) | 43700–45033 | Charge and spin feedback, the total energy and its derivatives |

### Apple MLX execution and portable export

[`kernel/12_mlx/`](../kernel/12_mlx/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_runtime.py`](../kernel/12_mlx/01_runtime.py) | 45034–45684 | MLX availability, device capabilities and numerical primitives |
| [`02_linear_algebra.py`](../kernel/12_mlx/02_linear_algebra.py) | 45685–46333 | Curvature, array indexing and differentiable linear algebra |
| [`03_graph_inputs.py`](../kernel/12_mlx/03_graph_inputs.py) | 46334–47032 | Atomic graphs, spin pairs and static model specifications |
| [`04_propagation.py`](../kernel/12_mlx/04_propagation.py) | 47033–47563 | MLX message passing and local energy evaluation |
| [`05_electrostatics.py`](../kernel/12_mlx/05_electrostatics.py) | 47564–48358 | Periodic images, electrostatic solvers and spin conditioning |
| [`06_response.py`](../kernel/12_mlx/06_response.py) | 48359–48873 | Elastic, optical and spectral observables |
| [`07_energy.py`](../kernel/12_mlx/07_energy.py) | 48874–49396 | Coupled energy terms, augmented inputs and dispersion |
| [`08_evaluation.py`](../kernel/12_mlx/08_evaluation.py) | 49397–49907 | Evaluation of observables and their derivatives |
| [`09_pullback.py`](../kernel/12_mlx/09_pullback.py) | 49908–50166 | Vector–Jacobian products and the PyTorch gradient interface |
| [`10_engine.py`](../kernel/12_mlx/10_engine.py) | 50167–50909 | Engine binding, execution and parameter synchronization |
| [`11_torchscript.py`](../kernel/12_mlx/11_torchscript.py) | 50910–51326 | TorchScript ground-state blocks and SevenNet export |

### Optimization and model selection

[`kernel/13_training/`](../kernel/13_training/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_configuration.py`](../kernel/13_training/01_configuration.py) | 51327–52453 | Training parameters and validation metrics |
| [`02_losses.py`](../kernel/13_training/02_losses.py) | 52454–53415 | Weighted objectives, moment fitting and tensor losses |
| [`03_search_space.py`](../kernel/13_training/03_search_space.py) | 53416–53862 | Search parameters, sampling and Bayesian updates |
| [`04_search.py`](../kernel/13_training/04_search.py) | 53863–56295 | Model selection and optimization trials |
| [`05_force_weights.py`](../kernel/13_training/05_force_weights.py) | 56296–56701 | Force strata, observation masks and class weights |
| [`06_elastic_systems.py`](../kernel/13_training/06_elastic_systems.py) | 56702–57513 | Linear solves and relaxation constraints for elastic targets |
| [`07_elastic_losses.py`](../kernel/13_training/07_elastic_losses.py) | 57514–58212 | Elastic objectives and mechanical validation |
| [`08_optical_losses.py`](../kernel/13_training/08_optical_losses.py) | 58213–58816 | Energy gaps, absorption, optical objectives and validation |

### Fitting electronic and vibrational observables

[`kernel/14_quantum_training/`](../kernel/14_quantum_training/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_band_models.py`](../kernel/14_quantum_training/01_band_models.py) | 58817–59777 | Orbital initialization, basis selection and band fitting |
| [`02_lattice_models.py`](../kernel/14_quantum_training/02_lattice_models.py) | 59778–60234 | Electronic fitting and harmonic force constants |
| [`03_moments.py`](../kernel/14_quantum_training/03_moments.py) | 60235–61149 | Moment constraints and fitting of phonon spectra |
| [`04_phonon_losses.py`](../kernel/14_quantum_training/04_phonon_losses.py) | 61150–61790 | Dynamical matrices, band dispersion and spectral objectives |
| [`05_vertex_fit.py`](../kernel/14_quantum_training/05_vertex_fit.py) | 61791–62483 | Scattering amplitudes and coupling to lattice distortions |
| [`06_symmetry_sectors.py`](../kernel/14_quantum_training/06_symmetry_sectors.py) | 62484–63062 | Symmetry-resolved fitting and band ensembles |
| [`07_integration.py`](../kernel/14_quantum_training/07_integration.py) | 63063–63811 | Symmetry stars, optical integration rules and error estimates |
| [`08_dispersion.py`](../kernel/14_quantum_training/08_dispersion.py) | 63812–64893 | Orbital parameters, band dispersion and quantum losses |
| [`09_transitions.py`](../kernel/14_quantum_training/09_transitions.py) | 64894–65423 | Optical supervision, diagnostics and grid preparation |

### Training, evaluation and physical tests

[`kernel/15_execution/`](../kernel/15_execution/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_training_entry.py`](../kernel/15_execution/01_training_entry.py) | 65424–65752 | Parameter averaging, training entry points and checkpoint weights |
| [`02_sampling.py`](../kernel/15_execution/02_sampling.py) | 65753–66362 | Grouped batches and composite dataset sampling |
| [`03_training_loop.py`](../kernel/15_execution/03_training_loop.py) | 66363–70141 | Training epochs, loss assembly, gradients and validation |
| [`04_loading.py`](../kernel/15_execution/04_loading.py) | 70142–70572 | Configuration parsing and inference models |
| [`05_evaluation.py`](../kernel/15_execution/05_evaluation.py) | 70573–71196 | Checkpoint evaluation and error aggregation |
| [`06_self_tests.py`](../kernel/15_execution/06_self_tests.py) | 71197–71459 | Symmetry checks, derivatives and the regression entry point |

### Desktop applications and optical archives

[`kernel/16_desktop/`](../kernel/16_desktop/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_widgets.py`](../kernel/16_desktop/01_widgets.py) | 71460–71846 | Desktop controls and model settings |
| [`02_optical_export.py`](../kernel/16_desktop/02_optical_export.py) | 71847–72628 | Export options and optical reference states |
| [`03_optical_grid.py`](../kernel/16_desktop/03_optical_grid.py) | 72629–73366 | Momentum grids, optical metadata and import |
| [`04_tk_controls.py`](../kernel/16_desktop/04_tk_controls.py) | 73367–73667 | Tkinter socket controls |
| [`05_tk_application.py`](../kernel/16_desktop/05_tk_application.py) | 73668–76449 | Tkinter training and evaluation application |
| [`06_parameters.py`](../kernel/16_desktop/06_parameters.py) | 76450–77434 | Parameter descriptions and default values |
| [`07_validation.py`](../kernel/16_desktop/07_validation.py) | 77435–78404 | Numeric bounds, option dependencies and interface validation |
| [`08_qt_controls.py`](../kernel/16_desktop/08_qt_controls.py) | 78405–78915 | PyQt6 controls and dynamic socket panels |
| [`09_qt_application.py`](../kernel/16_desktop/09_qt_application.py) | 78916–83717 | PyQt6 training, monitoring and evaluation application |

### Two-dimensional materials and public entry points

[`kernel/17_interfaces/`](../kernel/17_interfaces/README.md)

| File | Original lines | Implementation |
| --- | ---: | --- |
| [`01_sheet_options.py`](../kernel/17_interfaces/01_sheet_options.py) | 83718–84070 | Sheet observables, training stages and symmetry presets |
| [`02_sheet_data.py`](../kernel/17_interfaces/02_sheet_data.py) | 84071–84739 | Two-dimensional reference archives and graph construction |
| [`03_sheet_training.py`](../kernel/17_interfaces/03_sheet_training.py) | 84740–85044 | Training and evaluation on mixed sheet data |
| [`04_prediction.py`](../kernel/17_interfaces/04_prediction.py) | 85045–85532 | Structure inputs and prediction output |
| [`05_arguments.py`](../kernel/17_interfaces/05_arguments.py) | 85533–85875 | Command-line options for optical and mechanical response |
| [`06_manifest.py`](../kernel/17_interfaces/06_manifest.py) | 85876–86305 | Dataset metadata and record selection |
| [`07_adapters.py`](../kernel/17_interfaces/07_adapters.py) | 86306–86564 | Structure readers and dataset conversion |
| [`08_routing.py`](../kernel/17_interfaces/08_routing.py) | 86565–87050 | Target selection, dependencies and compatibility checks |
| [`09_sessions.py`](../kernel/17_interfaces/09_sessions.py) | 87051–87649 | Shared controls and interface state |
| [`10_cli.py`](../kernel/17_interfaces/10_cli.py) | 87650–87940 | Command parser and program entry point |
