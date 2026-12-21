# E3-miu-GNN · Research documentation

**Yufeng Zhan and Guohua Hu**

[Research article](PAPER.md) · [Article PDF](assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Equation index](FORMULAE.md) · [Kernel source](../kernel/README.md) · [Installation](../README.md#installation-and-first-calculation) · [Figures and slides](assets/publication/README.md)

A displacement changes the energy, redistributes charge and alters the magnetic field on nearby atoms. The curvature of the energy determines how strongly the lattice resists distortion. The electronic response to that same motion determines how a vibration scatters an electron.

The [research article](PAPER.md) develops these connections from a common atomic representation. The [physical background](SCIENTIFIC_BACKGROUND.md) relates the model quantities to their electronic-structure references. For a first calculation, the [four-atom copper example](API.md#calculate-an-energy-and-atomic-forces) uses a checkpoint and coordinates included with the software.

## From a physical variable to a measurement

| Change to the system | Quantity held fixed | Measured response | Calculation |
| --- | --- | --- | --- |
| Rotate the entire system | Relative orientation of the specimen, spins and field | Covariance of forces, spins and tensor features | [Euclidean symmetry](WHY_E3_MIU_GNN.md#e3-specifies-the-spatial-symmetry) |
| Bend two bonds | Radial environment and edge list | Angular dependence of scalar and tensor features | [Three sites](ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) |
| Reverse one spin | Nuclear positions and total charge | Redistribution of site charges | [Charge and spin feedback](COUPLING.md#isolating-the-effect-of-spin-alignment) |
| Displace one atom | Electric field, other coordinates and spins | Change in effective magnetic field | [Reciprocal perturbations](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) |
| Strain a sheet | Internal positions or zero internal forces | Clamped or relaxed stiffness | [Internal relaxation](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) |
| Apply a static electric field | Strain and electrical boundary conditions | Electronic and ionic susceptibility | [Mode charges](PHYSICS.md#mode-charges-and-the-optical-limit) |
| Vary photon energy | Geometry and observation width | Absorption, local fields, excitons and second harmonics | [Optical response](OPTICAL_RESPONSE.md) |
| Excite a lattice mode | Mode wave vector and normalization | Electron–phonon matrix element | [Polar and short-range coupling](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) |

## From a dipole to a spectrum

A slowly varying electric field first perturbs the electronic density. A sufficiently slow perturbation can also move the ions. The [static calculation](PHYSICS.md#electric-perturbation-response) separates these responses by specifying which atomic coordinates can relax. The [optical calculation](OPTICAL_RESPONSE.md#a-cell-dipole-and-an-optical-spectrum) recovers the fixed-ion electronic contribution at the intrinsic zero-frequency limit of an insulator.

![A common electronic prior supplies a continuum, local fields, electron–hole pairs and second harmonics. The static limit separates electronic and ionic motion.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

*Reading the optical calculation.* The upper path starts with the independent-particle approximation (IPA) and adds screening in the random phase approximation (RPA). The middle path describes a bound pair in the Bethe–Salpeter equation (BSE) representation. The bottom path follows two incident fields through a structure with and without inversion symmetry.

In the [two-pole experiment](OPTICAL_RESPONSE.md#screening-a-pair-of-transitions), the highest absorption peak changes branches as screening grows. In the [nonlinear experiment](OPTICAL_RESPONSE.md#second-harmonic-generation), inversion partners cancel the electric-dipole response. The [orbital calculation](QUANTUM_BAND_AND_EPC.md#optical-transitions-in-the-orbital-basis) constructs transition strengths from Bloch states and identifies which screening has already entered the spectrum.

## From strain to lattice motion

A uniform translation has zero restoring force in a free crystal. Removing that direction exposes the internal modes that can relax under strain. The same inverse force constants govern elastic softening, ionic polarizability and the ionic change in dipole per unit strain. Their different signs and magnitudes depend on which modes carry charge.

![The strain and electric responses of two relative modes become perpendicular at a finite stiffness. The ionic dipole change then vanishes while both diagonal responses remain finite.](assets/generated/internal-relaxation.png)

*An internal displacement shared by elasticity and polarization.* The two colored arrows in panel b represent a strain and an electric perturbation in energy-scaled coordinates. Orthogonality at the marked curvature explains the cancellation in d. The diagonal responses in c measure squared lengths and remain positive.

The [derivation](PHYSICS.md#how-two-polar-modes-cancel) gives the bound on the mixed response. The [calculation](REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) evaluates both derivatives independently. At finite wave vector the [dynamical matrix](QUANTUM_BAND_AND_EPC.md#from-force-constants-to-lattice-vibrations) incorporates lattice translations and mass weighting. Its eigenvectors supply the displacement patterns in electronic scattering.

## From observations to a trained model

An energy offset assigned to each element shifts a formation energy across reference conventions while preserving the forces at fixed composition. A zero in a stored tensor can represent either a measured zero or an absent entry. These two issues call for distinct operations in the training calculation.

| Task | Method | Example |
| --- | --- | --- |
| Identify units and co-occurring measurements | [Physical data and masks](DATASETS.md) | [Counting labels](REPRODUCIBILITY.md#structure-counts-and-label-coverage) |
| Combine electronic references | [Composition and common shifts](MULTISOURCE_AND_CALIBRATION.md#aligning-energies-at-fixed-composition) | [An element absent from a source](MULTISOURCE_AND_CALIBRATION.md#a-controlled-test-with-an-unseen-element) |
| Fit an energy and its derivatives | [Training modes](TRAINING_AND_VALIDATION.md#choosing-a-training-mode) | [Twelve argon clusters](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) |
| Supervise an electronic operator | [Reference eigenbasis](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) | [Diagonal shifts and orbital mixing](TRAINING_AND_VALIDATION.md#wavefunction-alignment-objective) |
| Set a gap decision threshold | [Training scores](MULTISOURCE_AND_CALIBRATION.md#selecting-a-metal-threshold-on-the-training-split) | [Held-out classification](MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment) |
| Select a checkpoint | [Task scales](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) | [Model evaluation](REPRODUCIBILITY.md#evaluation) |

## From an equation to the implementation

The [equation index](FORMULAE.md) links mathematical operations to individual functions. The [repository map](SOURCE_MAP.md) gives the locations of the same definitions in the executable file and in the [source excerpts](../kernel/README.md). The [architecture guide](ARCHITECTURE.md) shows which intermediate results pass from one calculation to another.

| Interface | What it specifies |
| --- | --- |
| [Python API](API.md) | Model construction, checkpoint loading, prediction, relaxation and export |
| [Structures and tensors](INTERFACES.md) | Units, component order, axes, masks, task files and desktop settings |
| [Simulation interfaces](COUPLING.md) | Charge and spin conventions, forces, periodic stress, finite-displacement phonons and TorchScript |
| [PyTorch and Apple MLX](MLX_BACKEND_AND_PARITY.md) | Tensor layout, mixed derivatives, precision settings and paired numerical results |
| [Numerical tests](../IMPLEMENTATION_STATUS.md) | Symmetry residuals, conservation and derivative measurements |
| [Reproducibility](REPRODUCIBILITY.md) | Commands, input geometries, fitting examples and numerical figures |

The [figure collection](assets/publication/README.md) pairs the mechanism drawings with their quantitative examples. The [presentation](assets/publication/pdf/E3-miu-GNN-slides.pdf) by **Yufeng Zhan** follows the calculations from a shared atomic representation to magnetic and electric response.
