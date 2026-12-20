# E(3)-mu-GNN

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Advanced Release · Revised December 21, 2026](RELEASE_CANDIDATE_NOTES.md) · [Slides by Yufeng Zhan](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf) · [Figure atlas](docs/assets/publication/pdf/E3-miu-GNN-atlas.pdf)

**A Unified Single-Backbone, Declarative Socket-v6 O(3)-Equivariant Graph Neural Network for 0D–3D Atomistic Mechanics, Electrostatics, Magnetism, Linear & Nonlinear Optics, Electronic Bands, and Electron-Phonon Coupling**

[![License](https://img.shields.io/badge/License-Research%20%26%20Non--Commercial%20v1.0-153B50.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/Backends-PyTorch%20%7C%20Apple%20MLX%20Metal-18757E.svg)](docs/MLX_BACKEND_AND_PARITY.md)
[![Dimensionality](https://img.shields.io/badge/Domains-0D%20%7C%201D%20%7C%202D%20%7C%203D-4B987B.svg)](docs/PHYSICS.md)

`E3-miu-GNN` is an energy- and causality-constrained atomistic research platform implemented in a self-contained single-file runtime kernel (`E3_miu_GNN.py`, 87,856 lines; paired with the 19,403-line standalone regression suite `tests/test_kernel_regression.py`). One shared parity-aware O(3)-equivariant backbone (`UniversalL1Potential` + `BackboneState` + `EquivariantEdgeReadout`) drives **11 declarative physics sockets** across three ordered execution stages — spanning conservative potential energy surfaces, 0D–3D electrostatics and dispersion, magnetism, 2D/3D elasticity, frequency-resolved linear/nonlinear optical spectra (IPA, RPA, BSE, SHG), real-space electronic band Hamiltonians, exact-autodiff phonons, and electron-phonon coupling — with verified numerical parity across **PyTorch** and a native **Apple Silicon MLX Metal GPU** engine.

![Four atomic environments enter a shared backbone that supplies energy, response and electron-phonon calculations.](docs/assets/proposal/socket-v6-unified-backbone.png)

**One backbone across dimensions.** The planes show how the same atomic sites contribute to scalar, polar vector, axial vector and tensor channels. The gold loop carries a bounded update from the charge and spin calculations back to the shared features. The response stage supplies both electronic band states and the static response needed for polar electron-phonon coupling.

---

## Architecture at a Glance

```mermaid
flowchart LR
    IN["0D-3D Structures\nMolecule / Wire / 2D Sheet / 3D Bulk\nZ, R, cell, pbc, Q_tot, E_ext, S"] --> BB["Unified O(3) BackboneState\nUniversalL1Potential + Q/N charge_head\n+ EquivariantEdgeReadout (s, v, a, t2, t3)"]

    subgraph S1["Stage 1: Conservative Energy Ledger"]
        direction TB
        E1["pes_core (E, F, 1D/2D/3D Stress, Binding)"]
        E2["electrostatics_qeq (0D/1D/2D ew3dc/3D Ewald)"]
        E3["polarization_deq (Thole Induced Dipoles)"]
        E4["d4_dispersion (Molecular & Periodic D4)"]
        E5["spin_hamiltonian (J, Di, Exchange-Odd DMI)"]
    end

    subgraph S2["Stage 2: Causal Response & Electronic Structure"]
        direction TB
        R1["elastic_mechanics (Mandel PSD + Schur HVP)"]
        R2["static_em (Dipole, Electronic & Ionic Alpha, BEC)"]
        R3["linear_optics_rpa (Prior, Retarded Poles, TRK, Dyson)"]
        R4["exciton_bse (Transverse Congruence + Scissors)"]
        R5["nonlinear_shg (Kleinman, Bond SHG, SO(3) 5-Sector)"]
        R6["band_hamiltonian (Real-Space H/S, SOC, Liouville)"]
    end

    subgraph S3["Stage 3: Coupled Lattice Dynamics"]
        Q1["epc_socket + ExactADSupercellEngine\n(3-Center Pulay + Metal-Gated Frohlich)"]
    end

    BB --> S1
    BB --> S2
    S1 -.->|"Bounded TR-Even FiLM Feedback"| BB
    S1 --> Q1
    R6 --> Q1
    R2 -->|"Static response for polar coupling"| Q1
    S1 --> ENG["Dual Backend Execution\nPyTorch Autograd  <===>  Apple MLX Metal GPU"]
    S2 --> ENG
    S3 --> ENG
```

### Major Capabilities in the Unified Socket-v6 Kernel

- **Unified 0D–3D Mechanics & Intensive Charge Conditioning**: `PeriodicGeometry` projects stresses (`stress`, `stress_sheet`, `stress_wire`) and susceptibilities onto canonical periodic measures ($`1, L, A, V`$), guaranteeing exact **vacuum-padding invariance** for 2D sheets. Intensive $`Q_{\mathrm{tot}}/N`$ conditioning (`condition_charge`, auto-enabled whenever charged rows appear) preserves exact supercell extensivity ($`E(2\times 2, 4Q)/4 = E(1\times 1, Q)`$ to machine precision).
- **Dimension-Complete Stage-1 Physics**: Helmert-projected differentiable QEq (0D Gaussian open Green's function, 1D wire Ewald, 2D Yeh–Berkowitz `ew3dc`, 3D Ewald/PME), symmetric-solve Thole induced polarization, molecular & periodic DFT-D4 dispersion sharing QEq charges, time-reversal-even spin Hamiltonians with exchange-odd DMI, and bounded label-aware FiLM feedback.
- **Causal Linear & Nonlinear Optical Kernel (`UniversalOpticalKernel` v12)**: Shared `UnifiedElectronicPrior` (dual SOC/no-SOC axes + Drude metal gate), retarded continuum threshold oscillators (`_retarded_threshold`, exact Kramers–Kronig & UHP complex broadening $`z=\omega+i\eta`$), all-electron TRK f-sum $`L_8`$ oscillator budget, paired bare-IPA $`\to`$ Dyson local-field RPA screening with modal vertices, excitonic BSE congruence, and parity-odd SHG with exact centrosymmetric cancellation, static Kleinman symmetry, exchange-odd bond polarizability, $`E^{\pm 2}`$ virtual moments, and orthogonal $\mathrm{SO}(3)$ 5-sector loss.
- **Elastic Stability & Internal-Ion Relaxation**: `ElasticMechanicsSocket` guarantees mechanically positive-definite 2D/3D Mandel stiffness ($`\mathbf{C}_{\mathrm{Mandel}} \succ 0`$) anchored to PES strain curvature with internal-ion Schur-complement / Krylov HVP relaxation.
- **Quantum Electronic Bands, First-Principles Optics & Exact-AD EPC**: Real-space equivariant $`H(\mathbf{R}), S(\mathbf{R})`$ with SOC (`BandHamiltonianSocket`), Kubo–Greenwood & Aversa–Sipe baselines with complex Liouville local fields (`BandOpticalBaselineSolver`, `CollectiveOpticalResidues`), image-resolved supercell block-Lanczos phonons (`ExactADSupercellEngine`, `CoupledForceConstants`), metal-gated polar Fröhlich EPC (`ElectronPhononSocket`), and memory-bounded `QuantumWindowEngine`.
- **Multi-Source 0D–3D Generalization Contract**: Default-on hierarchical empirical-Bayes energy reference offset alignment (`"__default_shift__"` fallback for unseen elements), Response metal/insulator class balancing with single-class `w_zero_gap` circuit breaker, zero-leakage train-calibrated gap thresholds, smooth `asinh(x/50)` binding and rank-resolved ionic polarizability losses, and universal `DatasetAdapter` (`e3mu-hdf5-v1`, `e3mu-composite-hdf5-v1`, `Mixed2DArchive`, `extXYZ`, ASE `.traj`, Parquet).
- **Native Apple Silicon MLX Metal GPU Engine (`MLXEngine`)**: Dual backend executing FP32 on Metal GPU (with `MLX_ENABLE_TF32=0` M5 NAX precision guard and custom Metal kernels) and FP64 on MLX CPU through `_MLXBridgeFunction` with verified forward and second-order VJP parity.

---

## Deterministic Verification and Dual-Backend Parity

The [measurement record](docs/assets/generated/figure_provenance.json) identifies the release kernel and the [plotting script](docs/assets/scripts/generate_kernel_figures.py) by their SHA-256 digests.

- **Float64 invariants (`seed = 7`)**: O(3) rotation error `0`–`4.44e-16`, reflection `0`, time reversal `0`, QEq charge conservation `0`, QEq stationarity `1.17e-13`, conservative force FD `1.31e-11`, 2D sheet stress FD `6.13e-12 N/m`, $`2\times 2`$ charged supercell `0`, centrosymmetric SHG `2.69e-24` (1T vs 2H monolayer: `3.3e-18` vs `5.3e-03`), static Kleinman `8.47e-22`, static-optical $`\omega\to 0`$ closure `3.47e-18`, SO(3) 5-sector Parseval error `8.67e-19`.
- **PyTorch and MLX on Apple M5 Max** with `MLX_ENABLE_TF32=0` gave relative discrepancies of $`5.5\times 10^{-16}`$–$`3.7\times 10^{-12}`$ in FP64 and $`2.5\times 10^{-7}`$–$`2.3\times 10^{-3}`$ in FP32. The [backend comparison](docs/MLX_BACKEND_AND_PARITY.md) identifies the two FP32 values above the plotted target.
- **Built-in verification suites**: Fast core self-test (`self-test --quick`) inside `E3_miu_GNN.py` paired with 255 extracted checks and helpers in `tests/test_kernel_regression.py`, including `_optical_forward_self_checks` (`115/115` FP64, `102/102` FP32), `_strain_consistency_self_checks` (`75/75`), `test_static_optical_closure` (`14/14`), and `_shg_bond_self_checks` (`12/12`).

![Deterministic Float64 physics checks and PyTorch vs Apple Silicon MLX parity](docs/assets/generated/physics-self-tests.png)

![Causal continuum threshold kernel, Dyson local-field screening, TRK budget, and sub-gap excess window](docs/assets/generated/optical-causal-kernel-and-dyson.png)

![Kernel subsystem breakdown and Socket Registry v6 0D-3D / dual-backend coverage matrix](docs/assets/generated/kernel-architecture-scale.png)

> [!IMPORTANT]
> Deterministic tests verify structural symmetries, conservation laws, causal closures, and backend parity. Short smoke baselines and open empirical validation boundaries are reported transparently in [Implementation status](IMPLEMENTATION_STATUS.md) and [Training and validation](docs/TRAINING_AND_VALIDATION.md); they must not be interpreted as finished production accuracy claims across all 96 elements.

---

## Quick Start

The verification commands generate temporary examples and run without the [Neo Tiny archive](datasets/README.md).

```bash
# On Apple Silicon (especially M5+ NAX GPUs), pin full FP32 precision before Python starts:
export MLX_ENABLE_TF32=0

# Run the fast built-in Float64 core physics verification suite
python3 E3_miu_GNN.py self-test --quick

# Run the extended physics checks and the data pipeline tests
python3 tests/test_kernel_regression.py --pipeline

# Regenerate all six figures and their numerical records
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py \
  --out-dir build/verification-figures
```

---

## Paper and Technical Documentation Map

Every part of the implementation-aligned manuscript links to a deeper technical monograph:

| Topic / Subsystem | Technical Document |
| --- | --- |
| Full implementation-aligned manuscript | [Paper (`docs/PAPER.md`)](docs/PAPER.md) |
| Live verification & empirical status matrix | [Implementation status (`IMPLEMENTATION_STATUS.md`)](IMPLEMENTATION_STATUS.md) |
| Scientific motivation and theoretical scope | [Scientific background (`docs/SCIENTIFIC_BACKGROUND.md`)](docs/SCIENTIFIC_BACKGROUND.md) |
| Unified single backbone & Socket Registry v6 | [Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) |
| 0D–3D mechanics, electrostatics, D4, elasticity & spin | [Physics (`docs/PHYSICS.md`)](docs/PHYSICS.md) |
| Complete mathematical catalog (Formulas 1–32) | [Formula reference (`docs/FORMULAE.md`)](docs/FORMULAE.md) |
| **NEW** Causal optics, Dyson screening, TRK, BSE & SHG | [Optical & nonlinear response (`docs/OPTICAL_RESPONSE.md`)](docs/OPTICAL_RESPONSE.md) |
| **NEW** Real-space bands, Liouville optics, phonons & EPC | [Quantum band & EPC (`docs/QUANTUM_BAND_AND_EPC.md`)](docs/QUANTUM_BAND_AND_EPC.md) |
| **NEW** Multi-source alignment, $`Q/N`$ charge & calibration | [Multi-source & calibration (`docs/MULTISOURCE_AND_CALIBRATION.md`)](docs/MULTISOURCE_AND_CALIBRATION.md) |
| **NEW** Native Apple Silicon MLX engine & backend parity | [MLX backend & parity (`docs/MLX_BACKEND_AND_PARITY.md`)](docs/MLX_BACKEND_AND_PARITY.md) |
| **NEW** Concept figures & Nano Banana Pro prompt book | [Concept figure prompt book (`docs/assets/proposal/CONCEPT_FIGURE_PROMPTS.md`)](docs/assets/proposal/CONCEPT_FIGURE_PROMPTS.md) |
| **NEW** Print vector PDFs, SVGs, 12-page Atlas & 15-slide deck | [Publication figure suite (`docs/assets/publication/README.md`)](docs/assets/publication/README.md) ([Atlas PDF](docs/assets/publication/pdf/E3-miu-GNN-atlas.pdf), [Slides PDF](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf)) |
| Cross-granularity FiLM & inter-socket coupling | [Coupling (`docs/COUPLING.md`)](docs/COUPLING.md) |
| Neo 7-tier, Mixed2D, quantum & extXYZ schemas | [Datasets (`docs/DATASETS.md`)](docs/DATASETS.md) |
| Staged training, validation scales & verified checks | [Training and validation (`docs/TRAINING_AND_VALIDATION.md`)](docs/TRAINING_AND_VALIDATION.md) |
| Complete `ModelConfig`, `TrainConfig` & Python API | [API reference (`docs/API.md`)](docs/API.md) |
| Tensor contracts, GUI Socket panels & ASE/SevenNet I/O | [Interface guide (`docs/INTERFACES.md`)](docs/INTERFACES.md) |
| Environment pinning, self-tests & figure scripts | [Reproducibility (`docs/REPRODUCIBILITY.md`)](docs/REPRODUCIBILITY.md) |
| Research license, commercial authorization & official sources | [Licensing rationale (Chinese)](docs/LICENSE_RATIONALE.md) |

---

## Repository Layout

```text
E3_miu_GNN.py                 Single executable Socket-v6 runtime kernel (87,856 LOC)
tests/test_kernel_regression.py  Companion physics and pipeline suite (19,403 LOC)
tests/test_release.py            Pytest checks for the full command-line report
e3mu/                         Public Python, ASE, and JSON API (Torch & MLX)
coupling/                     Versioned schemas and integration examples
skills/e3-miu-gnn/            LLM-callable workflow skill
RELEASE_CANDIDATE_NOTES.md    Release-candidate changelog, pruning & verification summary
IMPLEMENTATION_STATUS.md      Subsystem verification & boundary matrix
docs/PAPER.md                 Implementation-aligned Markdown manuscript
docs/*.md                     Technical monographs, formula map, and API guides
docs/assets/generated/        Live 300-DPI Matplotlib physics figures & provenance JSON
docs/assets/proposal/         6 integrated 2K PNG concept illustrations & prompt book
docs/assets/publication/      Print 180 mm vector PDFs, SVGs, 12-page Atlas, 15-slide deck & anchor audits
docs/assets/scripts/          Reproducible Matplotlib figure generation script
datasets/                     Neo Tiny source counts and checksum (HDF5 omitted)
requirements.txt              Complete research environment
pyproject.toml                Installable package and `e3mu` entry point
```

---

## Acknowledgements

I gratefully acknowledge Prof. Yoshitada Morikawa, Prof. Ikutaro Hamada, and
Prof. Harry H. Halim for their guidance and valuable advice. This
acknowledgement does not imply their authorship or endorsement of this
repository, and they bear no responsibility for its contents, implementation,
results, or conclusions. All responsibility rests solely with the author.

## Citation

Use [CITATION.cff](CITATION.cff) when citing the software. Until a versioned
archival release or journal DOI exists, cite the repository commit used in the
experiment together with the dataset versions and checksums.

## License

Original software and project documentation are offered under the
[E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE).
**Unauthorized commercial use is not permitted under this license.**
The commercial-use definition includes enterprise internal R&D, commercial
model training, paid consulting, and hosted commercial services. Follow the
[authorization request route](NOTICE.md#commercial-authorization) before
commercial use.

Qualifying non-commercial research and sharing are allowed without a license
fee. Preserve **Yufeng Zhan and Guohua Hu** attribution and required notices;
when distributing modified versions, identify the changes, provide the
corresponding source, and retain the same license. Existing valid MIT grants
are not revoked; see the [historical notice](docs/licensing/README.md).

Datasets, checkpoints, and third-party dependencies retain their separate
terms. In particular, the GPL version of PyQt6 cannot be combined into a
GPL-covered distribution carrying this non-commercial restriction; appropriate
permissions or a compatible replacement are needed for such a distribution.
Read [NOTICE.md](NOTICE.md), [dataset boundaries](docs/DATASETS.md), and the
[Chinese rationale and official sources](docs/LICENSE_RATIONALE.md).
