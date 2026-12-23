# E3-miu-GNN research documentation

[Installation](../README.md#installation-and-first-calculation) · [Paper](PAPER.md) · [Article PDF](assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Equation index](FORMULAE.md) · [Repository map](SOURCE_MAP.md) · [Figures and slides](assets/publication/README.md)

Displacing a nucleus at fixed electric field changes the force acting on a neighboring atom. The negative slope of that force against displacement gives a force constant. In an insulator, varying the field at fixed positions measures a [Born effective charge](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) through the response of the same force.

For a first calculation, [relax a periodic copper cell](COUPLING.md#ase) or [fit a potential to argon clusters](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset). The [model cards](../models/README.md) relate each distributed potential to its energy reference, neighbor rule, and errors in crystalline environments.

## Atomic geometry and magnetic order

For a given arrangement of nuclei, the [electronic ground state](SCIENTIFIC_BACKGROUND.md#electronic-ground-states-and-atomic-forces) determines the forces and the distribution of charge. Changing the relative orientation of two spins can modify both quantities even if every atom stays in place. The [symmetry of the atomic features](WHY_E3_MIU_GNN.md) distinguishes a change in magnetic order from a change of reference frame (Table 1).

**Table 1. Geometry and physical response.** The final column gives a calculation in which the indicated perturbation can be varied independently.

| Perturbation | Physical mechanism | Calculation |
| --- | --- | --- |
| Change the angle between two bonds of fixed length | [Directional messages and correlations among neighbors](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) | [Equidistant neighbors](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) |
| Reflect a magnetic structure and its applied field | [Polar and axial transformations](ARCHITECTURE.md#tensor-channels-and-inversion-parity) | [Symmetry tests](../IMPLEMENTATION_STATUS.md#spatial-symmetry-and-time-reversal) |
| Reverse one spin at fixed geometry | [Exchange and charge redistribution](PHYSICS.md#charge-and-spin-feedback) | [Spin alignment](COUPLING.md#isolating-the-effect-of-spin-alignment) |
| Displace an atom near a magnetic site | [Mechanical and magnetic reciprocity](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) | [Independent finite differences](REPRODUCIBILITY.md#full-matrices-and-perturbation-size) |

## Electric fields and light

An electric field can displace the electronic charge centers in a crystal even when the nuclei remain fixed. Following the [polarization branch](SCIENTIFIC_BACKGROUND.md#polarization-branches-in-an-insulator) connects a finite change in the cell dipole to the [electric work](PHYSICS.md#electric-work-in-a-periodic-cell) along that path. In [periodic water](DATASETS.md#dipole-changes-in-periodic-water), pairs of configurations share a lattice and nuclear positions but differ in applied field.

A field oscillating near an electronic transition probes both the excitation energy and the strength of the transition. A [bound electron–hole excitation](OPTICAL_RESPONSE.md#a-bound-line-and-an-unbound-continuum) can absorb light below the energy needed to create an unbound pair at the [continuum edge](OPTICAL_RESPONSE.md#absorption-at-the-continuum-edge). The [screening calculation](OPTICAL_RESPONSE.md#a-two-pole-calculation) connects shifts in the resonances to the static polarizability that the [optical response](OPTICAL_RESPONSE.md) recovers at zero frequency. In [second-harmonic generation](OPTICAL_RESPONSE.md#second-harmonic-generation), the contributions from bonds related by inversion cancel in the electric-dipole approximation.

## Mechanical relaxation and electronic scattering

A polar lattice mode can respond to both strain and an electric field. The two perturbations couple differently to each mode, so their contributions to the piezoelectric response can cancel even while the ionic polarizability grows. The [internal relaxation analysis](PHYSICS.md#how-two-polar-modes-cancel) derives the cancellation condition, and the [harmonic sheet calculation](REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) evaluates it with independent solvers.

At finite wave vector, the relative phases of neighboring cells determine how a displacement pattern propagates. Those phases enter the orbital Hamiltonian for [electronic bands](QUANTUM_BAND_AND_EPC.md#orbital-blocks-and-electronic-states) and the dynamical matrix for [lattice vibrations](QUANTUM_BAND_AND_EPC.md#lattice-vibrations-and-electrical-boundary-conditions). The resulting eigenvectors determine the [coupling](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) between two electronic states whose crystal momenta differ by the phonon wave vector.

## Data, fitting, and evaluation

The [data specification](DATASETS.md) assigns each observation a unit and a mask, and each structure a physical group. In [Neo Tiny](../datasets/README.md), configurations measured under different fields share a group when the underlying atomic geometry is identical. Keeping these groups intact determines which variations of a structure can enter the fit (Table 2).

**Table 2. Decisions that determine the meaning of a fitted error.** Each row pairs the statistical procedure with its implementation or a numerical example.

| Decision | Method | Example |
| --- | --- | --- |
| Choose observations for a physical module | [Target coverage](DATASETS.md#direct-supervision-of-the-physical-modules) | [Count coexisting labels](REPRODUCIBILITY.md#structure-counts-and-label-coverage) |
| Combine total energies with different reference zeros | [Fit offsets by composition and source](MULTISOURCE_AND_CALIBRATION.md#aligning-energies-at-fixed-composition) | [An element absent from a source](MULTISOURCE_AND_CALIBRATION.md#a-controlled-test-with-an-unseen-element) |
| Fit forces and sparse electric observations | [Training modes](TRAINING_AND_VALIDATION.md#choosing-a-training-mode) | [Charge and dipole masks](TRAINING_AND_VALIDATION.md#sparse-response-labels-on-the-same-structures) |
| Classify a material as metallic | [Estimate a threshold on the training split](MULTISOURCE_AND_CALIBRATION.md#selecting-a-metal-threshold-on-the-training-split) | [Held-out scores](MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment) |
| Select a checkpoint | [Validation errors in physical units](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) | [Radial force near equilibrium](TRAINING_AND_VALIDATION.md#the-energy-minimum-and-the-radial-force) |

The [benchmark studies](BENCHMARKS.md#test-structures-and-observables) pair each held-out population with an observable. For [isolated molecules](BENCHMARKS.md#isotropic-and-directional-response), one third of the polarizability trace gives the average response, while the traceless part resolves its directional dependence. In [crystals](BENCHMARKS.md#born-effective-charges-in-crystals), displacing a single ion probes the charge that moves with it. The [numerical tests](../IMPLEMENTATION_STATUS.md) use prescribed perturbations to measure the accuracy of the underlying operators.

## Implementation and simulation

In [Socket-v6](ARCHITECTURE.md#execution-by-physical-dependency), each physical calculation declares the quantities it needs before the model evaluates its outputs. The [kernel index](../kernel/README.md) links each of the eleven modules to the corresponding section of the [single-file implementation](../E3_miu_GNN.py).

- [Python interfaces](API.md) cover checkpoint inspection, prediction, relaxation, training parameters, and export.
- [Tensor conventions](INTERFACES.md) specify units, a component order for each observable, and the signs of lattice translations.
- [Simulation examples](COUPLING.md) combine electric fields, spin configurations, periodic stress, and finite-displacement phonons with external programs.
- [PyTorch and Apple MLX](MLX_BACKEND_AND_PARITY.md) share a checkpoint and compare observables and parameter gradients at matched precision.
- [Reproduction commands](REPRODUCIBILITY.md) specify the inputs, numerical controls, and outputs for each calculation.

[Figure atlas](assets/publication/pdf/E3-miu-GNN-atlas.pdf) · [Slides by Yufeng Zhan](assets/publication/pdf/E3-miu-GNN-slides.pdf) · [Individual figures](assets/publication/README.md)
