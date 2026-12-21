**NequIP and MACE** are force fields specialized for high-body-order representations of local atomic geometry, whereas **E3-miu-GNN** is a unified computational physics kernel built on a lightweight, strictly E(3)-equivariant backbone and centred on multiphysics conservation laws and causal response functions that recover the static limit.

# E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

[Paper](docs/PAPER.md) · [Kernel source](kernel/README.md) · [Repository map](docs/SOURCE_MAP.md) · [Physical principles](docs/WHY_E3_MIU_GNN.md) · [Figure atlas](docs/assets/publication/pdf/E3-miu-GNN-atlas.pdf) · [Slides by Yufeng Zhan](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf) · [Numerical tests](IMPLEMENTATION_STATUS.md)

E3-miu-GNN is an E(3)-equivariant graph neural network for interacting atoms, charges and spins. It describes molecules, wires, sheets and crystals in three-dimensional space. Forces and effective magnetic fields follow from the same energy.

## The meaning of E3-miu-GNN

**E3** denotes the Euclidean group E(3). Relative atomic positions remove the choice of origin. Under spatial inversion, a bond vector reverses direction while a spin retains its direction. The network carries polar and axial vectors in separate channels to preserve this distinction.

**miu** is pronounced *mu* (μ) and means *mixture*. It refers to the coupling of physical descriptions at different scales. A distant redistribution of charge can change the potential at a bond. A change in neighbouring spin alignment can alter the force along that bond.

**GNN** stands for *graph neural network*. Atoms exchange messages along bonds to neighbouring sites and their periodic images. The coupled model feeds the local potential, charge and spin correlations back into these messages.

[The physics behind the name](docs/WHY_E3_MIU_GNN.md) derives the transformation laws and connects a spin-induced force to the magnetic response to an atomic displacement. The [comparison with NequIP and MACE](docs/WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) follows the angular information carried by two bonds that share an atom.

![Molecules, wires, sheets and crystals share a graph representation that supplies the energy and response calculations.](docs/assets/proposal/socket-v6-unified-backbone.png)

*Shared atomic features.* Each plane shows a different tensor channel at the same atomic sites. The gold path returns charge and spin information to the graph. Electronic states and lattice vibrations meet in the calculation of electron–phonon scattering.

## Reading the source

The [source map](docs/SOURCE_MAP.md) lists the repository tree and the original line range of each excerpt. The [kernel index](kernel/README.md) links directly to the functions that implement each physical calculation.

- [Tensor message passing](kernel/03_backbone/05_interaction.py) separates polar and axial vectors.
- [Charge and spin feedback](kernel/11_energy/10_coupled_model.py) connects atomic forces to effective magnetic fields.
- [Supercell differentiation](kernel/09_hamiltonian/06_differentiation.py) converts energy curvature into force constants.

The executable implementation remains in [E3_miu_GNN.py](E3_miu_GNN.py).

## Installation and first calculation

Use Python 3.10 or later. From the repository root, install the package and inspect one of the two included checkpoints.

```bash
python3 -m pip install -e .
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu inspect "$model" --output manifest.json
python3 -m e3mu predict "$model" coupling/cu4.xyz --device cpu --output prediction.json
```

The [copper cluster](coupling/cu4.xyz) has four atoms in an isolated geometry. The prediction contains a total energy in electronvolts and one force vector per atom in electronvolts per ångström. The [ASE and JSON examples](coupling/README.md) evaluate the same geometry through the Atomic Simulation Environment (ASE) and a task file.

## Physical observables

Socket-v6 organizes the calculations by their physical dependencies. A socket is a module that reads shared atomic features or the results of a preceding calculation.

| Calculation | Physical inputs and outputs | Methods |
| --- | --- | --- |
| Energy and forces | Local bonding, charge equilibration, polarization, dispersion and spin interactions contribute to a common energy. | [Energy and fields](docs/PHYSICS.md) · [Feedback](docs/COUPLING.md) |
| Mechanical and electromagnetic response | Strain and electric fields probe stress, stiffness, dipoles, polarizability and Born effective charges. | [Equations](docs/FORMULAE.md) |
| Optical spectra | Electronic transitions supply the continuum for screened absorption, excitonic structure and second-harmonic generation. | [Optical response](docs/OPTICAL_RESPONSE.md) |
| Bands and lattice dynamics | Real-space orbital matrix elements and supercell force constants determine electronic bands, phonons and electron–phonon matrix elements. | [Bands and scattering](docs/QUANTUM_BAND_AND_EPC.md) |

## Reproducing the calculations

The first command runs the double-precision checks for a magnetic pair and a periodic cell. The second and third install the optional dependencies and test the hidden tensor channels and the coupled response.

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output symmetry.json
python3 -m pip install -e ".[all]"
python3 -m pytest -q tests/test_euclidean_symmetry.py
```

The [reproducibility guide](docs/REPRODUCIBILITY.md) covers the full regression suite, dataset checks and figure generation. The [backend comparison](docs/MLX_BACKEND_AND_PARITY.md) gives the conditions and numerical differences for PyTorch and Apple MLX.

| Topic | Resources |
| --- | --- |
| Theory and implementation | [Scientific background](docs/SCIENTIFIC_BACKGROUND.md) · [Architecture](docs/ARCHITECTURE.md) · [Source code](E3_miu_GNN.py) |
| Training and evaluation | [Datasets](docs/DATASETS.md) · [Reference alignment and calibration](docs/MULTISOURCE_AND_CALIBRATION.md) · [Training](docs/TRAINING_AND_VALIDATION.md) |
| Interfaces | [Python and command line](docs/API.md) · [Data and tensor conventions](docs/INTERFACES.md) · [Contributing](CONTRIBUTING.md) |
| Figures | [Individual figures, captions and slides](docs/assets/publication/README.md) · [Numerical records](docs/assets/generated/figure_provenance.json) |

## Citation and acknowledgements

The [software citation](CITATION.cff) identifies the authors and repository. Record the commit, checkpoint and dataset version used in each calculation.

Yufeng Zhan thanks Prof. Yoshitada Morikawa, Prof. Ikutaro Hamada and Prof. Harry H. Halim for their guidance and advice.

## License

The [E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE) covers the original software and documentation. It permits qualifying non-commercial research and sharing with attribution to **Yufeng Zhan and Guohua Hu**. Commercial use requires [prior written authorization](NOTICE.md#commercial-authorization).

The [project notice](NOTICE.md) describes redistribution requirements, third-party terms and [historical MIT grants](docs/licensing/README.md). Data and model files retain their respective terms. The [licensing rationale](docs/LICENSE_RATIONALE.md) is available in Chinese.
