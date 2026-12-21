# E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

[Paper](docs/PAPER.md) · [Article PDF](docs/assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Documentation](docs/README.md) · [Kernel source](kernel/README.md) · [Repository map](docs/SOURCE_MAP.md) · [Numerical tests](IMPLEMENTATION_STATUS.md) · [Figure atlas](docs/assets/publication/pdf/E3-miu-GNN-atlas.pdf) · [Slides by Yufeng Zhan](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf)

Rotating a spin can change the force on a neighboring atom. Displacing that atom can change the magnetic field acting on the spin. E3-miu-GNN computes both responses by differentiating one energy. The same atomic representation supplies the electronic transitions that absorb light and the lattice vibrations that scatter electrons.

The diagram follows a molecule, a wire, a sheet and a crystal through this calculation. The four planes in the center represent different features of the same atoms. The gold path carries information about charge and magnetic order back to the local bonds.

![Molecules, wires, sheets and bulk crystals feed shared tensor features into the calculations of energy, response and electron–phonon scattering.](docs/assets/proposal/socket-v6-unified-backbone.png)

*Shared atomic features and physical observables.* Scalar, polar, axial and rank-two channels transform independently under a change of frame. The energy determines forces. Electronic and vibrational states meet at the scattering vertex. The [architecture guide](docs/ARCHITECTURE.md#execution-by-physical-dependency) follows the required inputs of each calculation.

## Installation and first calculation

From a checkout of `Advanced-Release`, use Python 3.10 or later to create a virtual environment. The supplied four-site copper geometry and two model files are sufficient for a first calculation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
mkdir -p build/cu4
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu inspect "$model" --output build/cu4/manifest.json
python3 -m e3mu predict "$model" coupling/cu4.xyz --device cpu \
  --output build/cu4/prediction.json
```

The manifest gives the supported species and the selected energy model. The prediction contains one energy per structure and one force vector per atom. The following Python calculation reads the same [copper coordinates](coupling/cu4.xyz) through the Atomic Simulation Environment (ASE).

```python
import numpy as np
from ase.io import read
from e3mu import E3MUCalculator

atoms = read("coupling/cu4.xyz")
atoms.calc = E3MUCalculator(
    "models/base model with E-MAE 0.1428eV_atoms.pt",
    device="cpu",
    model_mode="auto",
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
print("Energy (eV)", energy)
print("Largest force (eV/Å)", np.linalg.norm(forces, axis=1).max())
```

On the CPU with PyTorch 2.10 in single precision, the two checkpoints give the following results for neutral Cu₄ in zero field. The identifiers are fragments of their filenames.

| Checkpoint | Automatic mode | Energy (eV) | Largest force norm (eV Å⁻¹) |
| --- | --- | ---: | ---: |
| `0.1428eV_atoms` | `full_coupled` | −5.19644 | 30.4721 |
| `0.43eV_atoms` | `ground_only` | −10.76696 | 1.37397 |

Holding the first checkpoint fixed and selecting `ground_only` gives −4.30694 eV. This comparison isolates the change of Hamiltonian at fixed weights. The [energy decomposition](docs/COUPLING.md#energy-decomposition) resolves the contributions and the effect of charge feedback on local bonding.

The [Python interface](docs/API.md) also accepts an existing model object. For a series of magnetic states, initialize the model once and use the same instance throughout. The [loading example](docs/API.md#recovering-the-state-of-an-earlier-checkpoint) identifies which bond parameters come from the checkpoint and which receive initial values on loading.

## The meaning of E3-miu-GNN

**E3** denotes the Euclidean group in three dimensions. A common translation cancels in the relative position of two atoms. Under spatial inversion, a bond direction reverses while a spin retains its orientation. The network separates polar and axial vectors so that each transforms correctly under rotations and reflections.

**miu**, pronounced *mu* (μ), means *mixture*. A bond senses the electronic environment of nearby atoms. The potential at the same bond can change when charge redistributes throughout a structure. A spin rotation can alter both the local exchange energy and the charge distribution. These descriptions of the same physical state operate at different scales.

**GNN** denotes the graph neural network. Each atom receives messages from its neighbors and their periodic images. A sum of bond vectors retains information about angles even when all bond lengths stay fixed. The [three-atom experiment](docs/WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) traces this information into a scalar feature and compares the operations used by E3-miu-GNN, NequIP and MACE.

## Architecture at a glance

**NequIP and MACE** are force fields specialized for high-body-order representations of local atomic geometry, whereas **E3-miu-GNN** is a unified computational physics kernel built on a lightweight, strictly E(3)-equivariant backbone and centred on multiphysics conservation laws and causal response functions that recover the static limit.

The atomic, electric and magnetic layers describe contributions to an energy. The execution stages in Socket-v6 specify which results a calculation needs. For instance, charge-dependent dispersion uses equilibrated charges. Polar scattering uses electronic states, screening and a displacement pattern.

| Physical layer | Variables and operations | Source |
| --- | --- | --- |
| Local atomic environment | Scalar, polar, axial and symmetric traceless channels. The optional odd rank-three state carries seven independent components per channel. | [Interactions](kernel/03_backbone/05_interaction.py) · [Propagation](kernel/03_backbone/06_propagation.py) |
| Electric response and dispersion | Charge equilibration at fixed total charge, molecular and periodic electrostatics, Thole-damped induced dipoles and charge-dependent D4 dispersion | [Electrostatics](kernel/11_energy/03_electrostatics.py) · [Polarization](kernel/11_energy/04_polarization.py) · [Dispersion](kernel/11_energy/06_dispersion.py) |
| Magnetic order | Geometry-dependent exchange, single-ion anisotropy and the Dzyaloshinskii–Moriya interaction | [Spin Hamiltonian](kernel/11_energy/07_magnetism.py) · [Coupled model](kernel/11_energy/10_coupled_model.py) |

Feature-wise linear modulation (FiLM) returns the charge, potential, squared spin length and weighted alignment with neighboring spins to the atomic layers. Reversing all spins preserves both magnetic inputs. An invariant gain multiplies every angular component in a directional channel. The [symmetry construction](docs/WHY_E3_MIU_GNN.md) gives the transformation rules for the hidden tensors.

### Effective Hamiltonian

The active energy terms enter one scalar. The electrostatic part separates local electronegativity and hardness from Coulomb interactions between charge distributions. The electric field does work on charges and dipoles. Their contributions appear once each in the assembly,

```math
\begin{aligned}
U &= U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}\\
  &\quad+U_{\rm disp}+U_{\rm spin}+U_{\rm resp},\\
\mathbf F_i&=-\nabla_{\mathbf r_i}U,\qquad
\mathbf H_i^{\rm eff}=-\nabla_{\mathbf S_i}U,\\
\boldsymbol\mu&=-\nabla_{\boldsymbol{\mathcal E}}U .
\end{aligned}
```

Here the forces, effective fields and dipole respond to position, spin and electric field, respectively. With spin feedback active, local bonding and charge transfer can also depend on the spins. Differentiating the entire energy includes these contributions in the effective field.

For a smooth energy and fixed total charge, the following two measurements are reciprocal,

```math
\frac{\partial F_{ia}}{\partial S_{jb}}=
\frac{\partial H^{\rm eff}_{jb}}{\partial r_{ia}}.
```

The [four-site calculation](docs/REPRODUCIBILITY.md#spin-and-displacement-reciprocity) measures the two derivatives independently. The initial model includes charge feedback and an explicit spin energy. Changing only the weights on pair alignment allows a spin rotation to redistribute charge. This also creates an electric response of the effective magnetic field.

![A spin flip redistributes charge at fixed total charge. The two ways to measure a magnetic force response give the same derivative across all directions.](docs/assets/generated/coupled-reciprocity.png)

*Mixed responses of four noncollinear spins.* Panel a shows the changes in signed site charges after reversing one spin. Panel b resolves the response to an electric field. Each point in c compares two independent perturbations. Panel d shows their discrepancy as the step size changes. The [numerical record](docs/assets/generated/coupled-reciprocity.json) contains both response matrices for each pair of variables.

Across 144 displacement and spin pairs the largest absolute difference with alignment active was 8.67 × 10⁻¹³ eV Å⁻¹ per unit spin. The largest electric derivative of the effective field was 1.509 × 10⁻³ e Å per unit spin. Its reciprocal is the change in dipole under a spin perturbation.

### Physical observables

The [eleven registered modules](docs/ARCHITECTURE.md#execution-by-physical-dependency) use the shared state and a set of physical dependencies. The choice of variable held fixed distinguishes several observables that share the same units.

| Calculation | Physical relation | Derivation and example |
| --- | --- | --- |
| Stress and stiffness | The reference measure is length for a wire, area for a sheet and volume for a crystal. Internal motion reduces the clamped stiffness at a stable minimum. | [Dimensional mechanics](docs/PHYSICS.md#mechanical-normalization) |
| Born charges and polarization | The change of dipole under displacement also enters the ionic susceptibility through the mode charges. | [Cancellation between polar modes](docs/PHYSICS.md#how-two-polar-modes-cancel) |
| Linear and nonlinear optics | A retarded continuum describes interband absorption. Local fields, bound electron–hole states and second harmonics probe different parts of the response. | [Screening and inversion symmetry](docs/OPTICAL_RESPONSE.md) |
| Bands and optical transitions | Real-space Hamiltonian and overlap matrices determine electronic energies and transition amplitudes throughout the Brillouin zone. | [Electronic structure](docs/QUANTUM_BAND_AND_EPC.md) |
| Phonons and scattering | Supercell derivatives supply the force constants. A mode connects electronic states separated by its wave vector. | [Electron–phonon matrix elements](docs/QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) |

### Optional electronic alignment

A fixed orbital subspace admits a second kind of supervision. Given a reference Hamiltonian H and its orthonormal eigenvectors V, the wavefunction alignment loss (WALoss) compares matrix entries in the reference eigenbasis,

```math
\begin{aligned}
D &= V^{\mathsf T}(\widehat H-H)V,\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm diag}
             +\lambda_{\rm o}L_{\rm off}.
\end{aligned}
```

The diagonal residuals give first-order shifts of isolated orbital levels. Off-diagonal residuals mix the reference states and have a stronger effect near degeneracy. Each population has its own normalization. The [orbital basis convention](docs/DATASETS.md#optional-wavefunction-alignment) and the [loss derivation](docs/TRAINING_AND_VALIDATION.md#wavefunction-alignment-objective) describe the paired observations.

## Command-line workflows

### From a structure to an observable

The [task file](coupling/task_example.json) specifies the model, geometry, charge, field, device and requested quantities. Paths in the task file are relative to the working directory. The same copper calculation can run through a task file or the ASE calculator.

```bash
python3 -m e3mu run-task coupling/task_example.json --output build/cu4/task.json
python3 coupling/ase_example.py "$model" coupling/cu4.xyz --device cpu
```

The [interface guide](docs/INTERFACES.md) defines the order of the Cartesian components, the orientation of edges and the convention for periodic translations. These choices also fix the sign of a Born charge and the phase of an electronic matrix element. The [coupling examples](docs/COUPLING.md#ase) include periodic stress and the corresponding finite strain calculation.

### Data preparation, training and evaluation

The [argon tutorial](docs/TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) generates twelve distorted tetrahedra with reference energies and forces from a Lennard–Jones potential. Run its structure-generation block before the commands below. Eight structures enter the fit, two determine the checkpoint and two form the test sample.

```bash
python3 -m pip install -e ".[all]"
run="$PWD/build/cluster-example"
python3 E3_miu_GNN.py train --mode base --dataset "$run/clusters.extxyz" \
  --out-ckpt "$run/model.pt" --device cpu --seed 7 --epochs 50 --ema-decay 0.9 \
  --channels 8 --interactions 2 --radial-basis 4 --batch-size 4 \
  --no-epoch-plots --no-sevennet
python3 E3_miu_GNN.py evaluate "$run/model.pt" "$run/clusters.extxyz" \
  --device cpu --mode base --split test --output "$run/test.json"
```

The two test structures contribute two energy errors and 24 force components. In the [reference run](docs/TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset), the mean absolute errors were 0.000728 eV per atom and 0.01352 eV Å⁻¹ per force component. A [second fit](docs/TRAINING_AND_VALIDATION.md#sparse-response-labels-on-the-same-structures) adds charge and dipole labels to selected structures and follows the masks into the reported errors.

For the same structures, the [HDF5 example](docs/DATASETS.md#validation-commands) stores the geometry, units, physical groups, partitions and observed labels. Inspect the resulting file and validate it before fitting.

```bash
python3 Datasets_Preparation.py dataset-summary "$run/argon.h5"
python3 Datasets_Preparation.py dataset-validate "$run/argon.h5" \
  --output "$run/validation.json"
```

With a mixed archive, `base` fits local bonding and mechanical response. The `response` stage fixes the ground representation and learns the new couplings. In `joint` mode both branches can change. The [training guide](docs/TRAINING_AND_VALIDATION.md#choosing-a-training-mode) gives the corresponding learning rates, freeze intervals, target weights and checkpoint selection rules.

### Desktop research studio

```bash
python3 E3_miu_GNN.py gui
```

Select `build/cluster-example/argon.h5` under **Data**. The interface finds twelve structures with energy and force labels. Choose **L1 Base**, set the training parameters for the example and open **MAE History**. The left plot tracks the weighted objective. The right plot divides each validation error by its physical scale.

![Research Studio after a fifty-epoch fit to twelve argon clusters. Energy and force validation curves reach their best values at different epochs.](docs/assets/gui/qt-research-studio.png)

*Training on the two observed quantities.* The live display shows the mean absolute errors (MAEs) at epoch 50. The minimum combined validation score of 0.05885 occurred at epoch 34. The saved checkpoint corresponds to that minimum.

The [desktop workflow](docs/REPRODUCIBILITY.md#gui-workflow) uses the same trainer as the command line. The [Auto Research procedure](docs/TRAINING_AND_VALIDATION.md#auto-research) compares individual settings, combines them within physical groups and repeats the comparison on a second sample. **Apply Best** transfers the selected configuration to the controls.

### Phonons and electronic structure

```bash
python3 Verify_Program_Phonon.py
```

The [finite-displacement workflow](docs/COUPLING.md#finite-displacement-phonons) uses Phonopy to construct displaced supercells and recover force constants. A replicated charged state preserves charge per atom. Specify the same spin state, field and energy model in the reference cell and each displaced structure. The [SevenNet-style TorchScript export](docs/COUPLING.md#sevennet-style-interoperability) supplies ground-state energies and forces.

The [supercell derivative calculation](docs/QUANTUM_BAND_AND_EPC.md) obtains force constants directly from the energy. An analytical chain makes the different roles of electronic overlap and translational invariance explicit. In the upper panels below, overlap changes the band edges while a uniform displacement costs zero energy.

![Bloch energies, acoustic frequencies and the polar interaction in bulk, sheet and wire geometries.](docs/assets/generated/quantum-chain-and-screening.png)

*Dispersion and polar scattering.* The lines in the upper panels give the one-orbital band and the longitudinal vibration of a chain. Symbols are kernel evaluations. In the lower panels the dielectric environment changes the interaction of an electron with a polar mode. The [calculation](docs/REPRODUCIBILITY.md#electronic-and-acoustic-dispersion-in-a-chain) specifies the lattice phases and screening parameters.

## Dataset access and physical coverage

The [Neo collections](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) combine structures with different sets of measured quantities. Each label carries a mask. A measured zero stiffness, energy or magnetic moment contributes a residual, while an absent observation has zero weight.

| Collection | Response structures | Open Materials 2024 structures | Total structures | Total atoms |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 5,780 | 0 | 5,780 | 394,755 |
| Small | 16,703 | 0 | 16,703 | 1,069,318 |
| Standard | 46,414 | 0 | 46,414 | 2,316,736 |
| SE | 46,414 | 559,279 | 605,693 | 12,767,209 |
| Large | 613,267 | 0 | 613,267 | 17,760,024 |
| Plus | 613,267 | 25,206,004 | 25,819,271 | 488,227,614 |
| Max | 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 |

*Structure and atom counts from the [Neo tier summary](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/tier_summary.parquet).* The canonical files use a shared hierarchy of structures, labels, masks and metadata. SE embeds Standard. Plus and Max embed Large. Each composite includes its selected Open Materials 2024 records.

Standard and Large each contain 662 structures with Born effective charges. The larger population changes how often a random batch encounters those labels. The [coverage table](docs/DATASETS.md#observations-by-target) gives the labeled population for each response. The [sampling and calibration study](docs/MULTISOURCE_AND_CALIBRATION.md) follows a reference correction into an unseen composition and a metal threshold into held-out evaluation.

Training streams the selected HDF5 records and reuses exact neighbor indices and periodic shifts across epochs. On a selection of 4,971 structures, the cached topology occupied 43.62 MiB for 13,495,436 directed edges. The [memory measurements](docs/TRAINING_AND_VALIDATION.md#host-storage-and-topology-reuse) separate preparation, iteration and the active memory used by tensors.

## Reproducing the calculations

The first command tests the spatial and magnetic symmetries of a neutral iron pair, charge stationarity and energy derivatives. The second follows individual tensor channels through periodic images. The last command runs the full physical and data tests.

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output build/symmetry.json
python3 -m pytest -q tests/test_euclidean_symmetry.py
python3 E3_miu_GNN.py self-test --seed 7 --data-pipeline --output build/physics.json
```

The [numerical tests](IMPLEMENTATION_STATUS.md) give the residuals, units and calculation conditions. The [reproducibility guide](docs/REPRODUCIBILITY.md) includes the four-site mixed derivative, a harmonic sheet, the angular sweep and the one-dimensional chain. Each experiment has a program and numerical output alongside its figure.

### PyTorch and Apple MLX

A force loss differentiates a position derivative of energy in parameter space. Comparing both the observables and these gradients tests the forward and reverse calculations separately. The [backend chapter](docs/MLX_BACKEND_AND_PARITY.md) follows one force derivative through a weight perturbation and compares four model configurations on the CPU and Apple silicon.

For the Apple MLX path, install MLX in a compatible Apple silicon environment and set the precision control before importing the model.

```bash
python3 -m pip install "mlx==0.32.4"
MLX_ENABLE_TF32=0 python3 E3_miu_GNN.py self-test --seed 7 \
  --data-pipeline --output build/physics-mlx.json
```

## Reading the source

[E3_miu_GNN.py](E3_miu_GNN.py) contains the executable kernel. The [source map](docs/SOURCE_MAP.md) gives the complete directory tree and each section's line range in that file. The [kernel index](kernel/README.md) presents the same source in smaller files arranged by physical calculation.

| Reader's task | Starting point | Detailed reference |
| --- | --- | --- |
| Follow an interaction | [Tensor contractions](kernel/03_backbone/05_interaction.py) | [Atomic representation](docs/ARCHITECTURE.md#atomic-representation) |
| Find the energy and its derivatives | [Coupled model](kernel/11_energy/10_coupled_model.py) | [Physical mechanisms](docs/PHYSICS.md) · [Equation index](docs/FORMULAE.md) |
| Trace optical screening | [Optical kernel](kernel/05_response/04_optical_kernel.py) | [Causal response](docs/OPTICAL_RESPONSE.md) |
| Compute lattice vibrations | [Force constants](kernel/09_hamiltonian/05_force_constants.py) | [Bands and scattering](docs/QUANTUM_BAND_AND_EPC.md) |
| Prepare data and fit a model | [Dataset preparation](Datasets_Preparation.py) · [Training loop](kernel/15_execution/03_training_loop.py) | [Data](docs/DATASETS.md) · [Training](docs/TRAINING_AND_VALIDATION.md) |
| Integrate a simulation | [Python package](e3mu/) · [Worked examples](coupling/) | [API](docs/API.md) · [Interfaces](docs/INTERFACES.md) · [Coupling](docs/COUPLING.md) |

The [documentation guide](docs/README.md) links the [scientific background](docs/SCIENTIFIC_BACKGROUND.md), [article](docs/PAPER.md) and [individual figures](docs/assets/publication/README.md) to the corresponding experiments. The [contribution guide](CONTRIBUTING.md) describes the tests for changes to the implementation.

## Citation and acknowledgements

The [software citation](CITATION.cff) identifies the authors and repository. Record the commit, checkpoint and dataset version used in each calculation.

Yufeng Zhan thanks Prof. Yoshitada Morikawa, Prof. Ikutaro Hamada and Prof. Harry H. Halim for their guidance and advice.

## License

The [E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE) covers the original software and documentation. It permits qualifying non-commercial research and sharing with attribution to **Yufeng Zhan and Guohua Hu**. Commercial use requires [prior written authorization](NOTICE.md#commercial-authorization).

The [project notice](NOTICE.md) describes redistribution requirements, third-party terms and [historical MIT grants](docs/licensing/README.md). Data and model files retain their respective terms. The [licensing rationale](docs/LICENSE_RATIONALE.md) is available in Chinese.
