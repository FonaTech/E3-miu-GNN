# E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

[First calculation](#installation-and-first-calculation) · [Documentation](docs/README.md) · [Paper](docs/PAPER.md) · [Article PDF](docs/assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Model cards](models/README.md) · [Benchmarks](docs/BENCHMARKS.md) · [Source by topic](kernel/README.md)

E3-miu-GNN is an E(3)-equivariant graph neural network for molecules, wires, sheets, and bulk crystals. It couples local bonding to charge redistribution, induced polarization, dispersion, and magnetic order through a common energy. The same atomic representation supplies the electronic transitions that absorb light and the lattice vibrations that scatter electrons.

[![Molecules, chains, sheets, and crystals share atomic features used to calculate forces, optical spectra, and electron–phonon scattering.](docs/assets/proposal/socket-v6-unified-backbone.png)](docs/assets/publication/pdf/Figures/socket-v6-unified-backbone.pdf)

*The four planes represent different features of the same atoms. [Charge and spin alignment](docs/ARCHITECTURE.md#mixed-granularity-feedback) modify the messages exchanged between neighbors.*

Changing the orientation of a spin in a magnetic crystal can alter the force on a neighboring atom. The reciprocal experiment displaces that atom and measures the change in the effective field on the spin. Both observations probe the [same mixed derivative](docs/PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) of the energy, including the contribution from charge redistribution.

## Installation and first calculation

In the [copper example](examples/relax_cu4.py), displacing one atom breaks the force balance in a periodic cell of face-centered cubic copper. The package includes the potential and the initial geometry. Run the example from the repository root in a Unix shell with [Python 3.10 or later](pyproject.toml).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
mkdir -p build/cu4
python3 examples/relax_cu4.py --out build/cu4/relaxation.json
```

The Atomic Simulation Environment (ASE) optimizes all four atomic positions at a fixed lattice constant of 3.61 Å. In the [reference calculation](docs/assets/generated/cu-relaxation.json), six optimization steps reduce the largest force from 0.3163 to 0.0000867 eV/Å. The output pairs each set of atomic coordinates with its cell energy and individual force vectors.

### An isolated copper cluster

The [cluster file](coupling/cu4.xyz) describes four copper atoms in a different geometry with open boundaries in every direction. ASE constructs a finite neighbor list for this geometry. With either [distributed checkpoint](models/README.md#checkpoint-records), the calculator automatically selects the local energy model, `ground_only`, for the evaluation.

```python
import numpy as np
from ase.io import read
from e3mu import E3MUCalculator

model = "models/base model with E-MAE 0.1428eV_atoms.pt"
atoms = read("coupling/cu4.xyz")
atoms.calc = E3MUCalculator(model, device="cpu", model_mode="auto")
forces = atoms.get_forces()
print(atoms.calc.model_mode)
print(atoms.get_potential_energy(), "eV")
print(np.linalg.norm(forces, axis=1).max(), "eV/Å")
```

At zero applied field, this neutral cluster has a [calculated energy](docs/COUPLING.md#an-isolated-cluster) of −4.30694 eV and a largest force of 1.15525 eV/Å. For binding energies, evaluate the separated atoms with the same checkpoint to preserve the atomic energy reference.

The command line accepts the same geometry and checkpoint as separate arguments or in a single [task file](coupling/task_example.json). Use the [manifest](docs/API.md#checkpoint-inspection) to check the supported elements, active interactions, and recommended outputs before evaluating a new structure.

```bash
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu inspect "$model" --output build/cu4/manifest.json
python3 -m e3mu predict "$model" coupling/cu4.xyz --device cpu \
  --output build/cu4/prediction.json
python3 -m e3mu run-task coupling/task_example.json --output build/cu4/task.json
```

## The meaning of E3-miu-GNN

**E3** denotes the Euclidean group in three dimensions. A uniform translation cancels in every relative displacement, including the displacement to a periodic image. Under spatial inversion a bond direction reverses and a spin retains its orientation. Separate [polar and axial channels](docs/WHY_E3_MIU_GNN.md#a-force-and-a-spin-respond-differently-to-a-mirror) in the Cartesian representation preserve this distinction throughout each interaction block.

**miu**, pronounced *mu* (μ), means *mixture*. Local coordination determines how an atom bonds to its neighbors, while the electrostatic potential depends on charges throughout the structure. [Mixed-granularity coupling](docs/ARCHITECTURE.md#mixed-granularity-feedback) brings that potential, the site charges, and the alignment of nearby spins into the next update of the local environment.

**GNN** stands for graph neural network. Each atom receives messages along its bonds. [E3-miu-GNN, NequIP, and MACE](docs/WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) differ in how they combine the directions of several bonds into a local energy.

Rotating the [hydroxyl group in ethanol](docs/BENCHMARKS.md#torsional-torque-in-ethanol) can preserve every edge length and local bond angle in a short-range graph. In E3-miu-GNN, a third interaction lets the energy depend on the relative orientations of the O–H and C–C bonds.

## Physical calculations

The [Socket-v6 architecture](docs/ARCHITECTURE.md#data-flow) organizes eleven physical calculations according to the intermediate quantities they share (Table 1). The static electronic polarizability at fixed nuclear positions sets the zero-frequency limit of the interband optical response. In a polar crystal, electronic screening also determines the electric field that accompanies a lattice vibration.

**Table 1. Physical inputs to the main observable calculations.** Each entry uses the [shared atomic representation](docs/ARCHITECTURE.md#atomic-representation) and the interactions specified by the checkpoint.

| Observable | Physical inputs | Implementation |
| --- | --- | --- |
| [Forces, dipoles, and magnetic fields](docs/PHYSICS.md#energy-and-its-derivatives) | Energy at fixed total charge, with the selected electrostatic, dispersion, and spin interactions | [Coupled energy](kernel/11_energy/10_coupled_model.py) |
| [Stress and stiffness](docs/PHYSICS.md#mechanical-normalization) | Strain relative to the periodic length, area, or volume, with internal coordinates fixed or relaxed | [Mechanical response](kernel/04_geometry/04_elasticity.py) |
| [Optical absorption and second harmonics](docs/OPTICAL_RESPONSE.md) | Causal response functions for transitions, screening, bound electron–hole pairs, and nonlinear polarization | [Optical kernel](kernel/05_response/04_optical_kernel.py) |
| [Electronic bands](docs/QUANTUM_BAND_AND_EPC.md#orbital-blocks-and-electronic-states) | Bloch sums of the real-space Hamiltonian and overlap matrices | [Orbital Hamiltonian](kernel/09_hamiltonian/03_band_socket.py) |
| [Phonons and electron scattering](docs/QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) | Supercell force constants, vibrational eigenvectors, and changes in the electronic Hamiltonian | [Force constants](kernel/09_hamiltonian/05_force_constants.py) · [Scattering](kernel/10_scattering/README.md) |

The [ASE calculator](docs/COUPLING.md#ase) supplies energies and forces for structural optimization, and [Phonopy](docs/COUPLING.md#finite-displacement-phonons) uses the forces in displaced supercells to recover force constants. A [SevenNet-compatible export](docs/API.md#sevennet-compatible-export) packages the local potential for TorchScript. The [interface specification](docs/INTERFACES.md) fixes tensor units, axis order, periodic translations, and the sign of each derivative.

## Training on energies and forces

In the [argon example](examples/argon.py), a Lennard–Jones potential supplies the energies and forces of twelve distorted tetrahedra. Eight structures enter the fit, two determine which checkpoint to retain, and two provide the test errors. The script evaluates the same checkpoint on extended XYZ files and on the [binary archive](docs/DATASETS.md#canonical-ragged-hdf5) converted from those files.

```bash
python3 -m pip install -e ".[all]"
python3 examples/argon.py --fit
run="build/cluster-example"
python3 Datasets_Preparation.py dataset-summary "$run/argon.h5"
python3 Datasets_Preparation.py dataset-validate "$run/argon.h5" \
  --output "$run/validation.json"
```

On those two geometries the [reference fit](docs/TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) gives mean absolute errors of 0.05144 meV per atom and 1.3771 meV/Å per force component. The [response example](docs/REPRODUCIBILITY.md#validation-and-radial-forces-in-an-argon-cluster) adds synthetic site charges to every cluster and a dipole to every other cluster. To inspect training curves and change the learning schedule interactively, start [Research Studio](docs/REPRODUCIBILITY.md#gui-workflow) with `python3 E3_miu_GNN.py gui`.

The [Neo collections](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) combine molecular, crystalline, electric, and magnetic observations from multiple electronic-structure calculations. A [target inventory](docs/DATASETS.md#direct-supervision-of-the-physical-modules) gives the number of structures carrying direct observations for each physical module. [Reference alignment and calibration](docs/MULTISOURCE_AND_CALIBRATION.md) use the training partition to estimate source energy offsets and the threshold for metallic behavior.

## Numerical tests and source code

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output build/symmetry.json
```

Prescribed perturbations of the geometry and applied fields measure [symmetry and derivative residuals](IMPLEMENTATION_STATUS.md) at fixed model parameters. In the [benchmark studies](docs/BENCHMARKS.md), fitted models predict observables on structures held apart from their training population. Comparing [PyTorch and Apple MLX](docs/MLX_BACKEND_AND_PARITY.md) involves both forward predictions and the parameter gradients needed to train on forces.

[`E3_miu_GNN.py`](E3_miu_GNN.py) contains the executable kernel. The [source map](docs/SOURCE_MAP.md) locates each part of that file in the [topic directories](kernel/README.md), and the [equation index](docs/FORMULAE.md) links individual operators to their definitions.

[Reproduction commands](docs/REPRODUCIBILITY.md) · [Python API](docs/API.md) · [Figure atlas](docs/assets/publication/pdf/E3-miu-GNN-atlas.pdf) · [Slides by Yufeng Zhan](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf) · [Contributing](CONTRIBUTING.md)

## Citation and acknowledgments

Cite the [software](CITATION.cff) and [paper](docs/PAPER.md) with the revision, checkpoint, and data release used for the calculation.

Yufeng Zhan thanks Professors Yoshitada Morikawa, Ikutaro Hamada, and Harry H. Halim for their guidance and advice.

## License

[E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE) · [Release notice](NOTICE.md) · [Commercial authorization](NOTICE.md#commercial-authorization)
