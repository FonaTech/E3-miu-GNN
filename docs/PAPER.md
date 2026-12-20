# Unified Single-Backbone O(3)-Equivariant Graph Neural Network for Coupled 0D–3D Mechanics, Electrostatics, Magnetism, Optical Response, Electronic Bands, and Electron-Phonon Coupling

**Yufeng Zhan (Fona)**  
Implementation-aligned manuscript, December 2026 (Socket-v6 Unified Kernel Edition)

> **Software attribution:** Yufeng Zhan and Guohua Hu. The accompanying
> original project software and documentation use the
> [E3-miu-GNN Research and Non-Commercial License v1.0](../LICENSE).
> Qualifying non-commercial research and sharing are permitted; commercial use
> requires prior written authorization. See the [licensing statement](#code-data-and-licensing-statement).

This manuscript documents the unified single-backbone, declarative Socket-v6 architecture implemented in `E3_miu_GNN.py` (87,856-line runtime kernel paired with the 19,403-line standalone regression suite `tests/test_kernel_regression.py`), spanning 0D–3D conservative mechanics, dimension-complete electrostatics and dispersion, time-reversal-aware spin Hamiltonians, elastic stability, causally constrained linear and nonlinear optical response, equivariant real-space electronic band Hamiltonians, exact-autodiff supercell phonons and electron-phonon coupling, multi-source empirical-Bayes calibration, and dual-backend execution across PyTorch and Apple Silicon MLX Metal GPUs.

---

## Abstract

Machine-learning interatomic potentials (MLIPs) typically compress atomistic environments into local geometric descriptors that predict a scalar potential energy. While effective for neutral short-range bulk trajectories, local scalar architectures cannot consistently represent global charge conservation, low-dimensional slab electrostatics, vacuum-invariant 2D mechanics, causal linear and nonlinear optical susceptibilities, time-reversal-constrained magnetism, real-space electronic Hamiltonians, or coupled electron-phonon scattering. We present the unified Socket-v6 architecture of `E(3)-mu-GNN`, in which **one shared parity-aware O(3)-equivariant backbone** (`UniversalL1Potential`, `BackboneState`, and `EquivariantEdgeReadout`) drives **11 declarative physics sockets** across three ordered execution stages over 0D molecules, 1D wires, 2D sheets, and 3D crystals (`PeriodicGeometry`). Stage 1 assembles one conservative total-energy ledger (`_hamiltonian_energy`) combining an intensive charge-conditioned ($`Q/N`$) short-range PES, Helmert-projected 0D–3D charge equilibration (open Gaussian, 1D wire Ewald, 2D Yeh–Berkowitz `ew3dc`, and 3D Ewald/PME), symmetric-solve Thole induced polarization, molecular and periodic DFT-D4 dispersion, and a time-reversal-even spin Hamiltonian with exchange-odd Dzyaloshinskii–Moriya interaction, feeding back into atomic interactions through bounded parity-safe FiLM coupling. Stage 2 dispatches mechanically positive-definite Mandel elasticity (anchored via internal-ion Schur-complement and Krylov Hessian-vector products), static electronic and ionic polarizabilities, a unified causal optical kernel (`UniversalOpticalKernel`: retarded continuum threshold oscillators with exact Kramers–Kronig closure and complex upper-half-plane broadening, all-electron Thomas–Reiche–Kuhn $`L_8`$ oscillator budget, paired bare-IPA to Dyson local-field RPA screening, excitonic BSE congruence, and parity-odd SHG enforcing exact centrosymmetric cancellation, static Kleinman symmetry, exchange-odd bond polarizability, and orthogonal $\mathrm{SO}(3)$ 5-sector decomposition), and a two-centre real-space electronic band Hamiltonian (`BandHamiltonianSocket`) supporting Kubo–Greenwood, Aversa–Sipe, and complex Liouville optical baselines. Stage 3 couples conservative supercell harmonic phonons (`ExactADSupercellEngine`, `CoupledForceConstants`) with Bloch orbital Pulay derivatives and metal-gated polar Fröhlich electron-phonon coupling (`ElectronPhononSocket`). To generalize reliably across heterogeneous electronic-structure archives without data leakage, the training contract incorporates hierarchical empirical-Bayes multi-reference energy offset alignment with unseen-element transfer (`"__default_shift__"`), Response metal/insulator class balancing with single-class safeguards, and strictly training-split Youden-$`J`$ threshold calibration. A native Apple Silicon `MLXEngine` mirrors every physics path via a custom PyTorch autograd bridge with TF32 disabled (`MLX_ENABLE_TF32=0`). Deterministic Float64 checks verify O(3) equivariance ($`0`$–$`4.4\times 10^{-16}`$), time reversal ($`0`$), charge conservation ($`0`$), charged $`2\times 2`$ supercell extensivity ($`0`$), 2D sheet-stress finite differences ($`6.1\times 10^{-12}\;\mathrm{N/m}`$), centrosymmetric SHG vanishing ($`2.7\times 10^{-24}`$), static Kleinman symmetry ($`8.5\times 10^{-22}`$), static-optical closure ($`3.5\times 10^{-18}`$), and PyTorch–MLX parity ($`5.5\times 10^{-16}`$–$`3.7\times 10^{-12}`$ in FP64; $`2.5\times 10^{-7}`$–$`2.3\times 10^{-3}`$ on FP32 Metal GPU). Structural verification is reported strictly apart from ongoing large-scale empirical training benchmarks and explicit dataset scope limits.

---

## 1. Scientific Background and Motivation

### 1.1 From Electronic Structure to Coupled Atomistic Observables

In Kohn–Sham density-functional theory (DFT) [2, 3], the interacting many-electron problem maps to effective single-particle equations,

```math
\left[-\frac{\hbar^2}{2m_e}\nabla^2 + V_{\mathrm{eff}}(\mathbf{r})\right]
\phi_i(\mathbf{r}) = \epsilon_i \phi_i(\mathbf{r}),
\qquad
n(\mathbf{r}) = \sum_i |\phi_i(\mathbf{r})|^2,
```

with quasiparticle band gaps shifted by the exchange-correlation derivative discontinuity $`E_g^{\mathrm{QP}} = E_g^{\mathrm{KS}} + \Delta_{\mathrm{xc}}`$ and localized correlated manifolds often augmented by $`\mathrm{DFT}+U`$. While DFT and many-body perturbation theory ($`GW`$/BSE/DFPT) supply ground-truth energies, forces, stresses, susceptibilities, bands, and electron-phonon matrix elements, their cubic-to-quartic scaling restricts dynamical sampling and high-throughput screening across chemical space.

### 1.2 Why Local Scalar Potentials Are Structurally Incomplete

Short-range equivariant MLIPs [4, 5] decompose energy locally as $`E_{\mathrm{local}} = \sum_i \varepsilon_i(\mathcal{N}_i^{r_c})`$. Beyond neutral short-range bulk trajectories, six physical regimes break this assumption:

1. **Global charge transfer and dimensional electrostatics**: Net charge $`Q_{\mathrm{tot}}`$, polar surfaces, 1D wires, and 2D slabs obey long-range $`1/r`$ kernels whose boundary conditions depend explicitly on periodic rank $`d \in \{0, 1, 2, 3\}`$ [6–8, 16].
2. **Vacuum-invariant 2D mechanics and elasticity**: Normalizing 2D sheet stresses, elastic stiffnesses, or polarizabilities by 3D supercell volume $`V = A L_z`$ introduces an unphysical $`1/L_z`$ dilution artifact.
3. **Causal linear and nonlinear spectroscopy**: Dielectric spectra (IPA, RPA, BSE) and second-harmonic generation ($`\chi^{(2)}`$) must satisfy Kramers–Kronig analyticity, sub-gap transparency in insulators, Dyson local-field screening, the all-electron Thomas–Reiche–Kuhn (TRK) f-sum bound, spatial inversion cancellation in centrosymmetric crystals, and exact static Kleinman symmetry [17–19].
4. **Time-reversal and parity separation in spin systems**: Spins, magnetic moments, and Dzyaloshinskii–Moriya vectors are time-reversal-odd axial vectors ($`\det(\mathbf{Q})\mathbf{Q}`$); mixing them into parity-even scalar gates breaks physical symmetries [15].
5. **Microscopic electronic bands and electron-phonon scattering**: Real-space orbital blocks $`H(\mathbf{R}), S(\mathbf{R})`$, non-orthogonal Pulay overlap derivatives, and metal-screened polar Fröhlich coupling [20] require consistent equivariant bond operators and conservative harmonic force constants.
6. **Heterogeneous multi-source corpora**: Combining distinct DFT codes (`MPtrj`, `OMat24`, `JARVIS-DFT`, `C2DB`, `QPOD`, `QM7-X`, `SCFNN`, `DeepSPIN`) introduces incompatible elemental energy zeros, sparse target masks, mixed charge states, and severe metal/insulator class imbalance.

The central design question addressed by `E(3)-mu-GNN` is therefore:

> *Can a single O(3)-equivariant atomistic backbone serve declarative, symmetry-exact, energy- and causality-consistent physics sockets across 0D–3D mechanics, electrostatics, magnetism, optics, electronic bands, and electron-phonon coupling, while executing identically on PyTorch and Apple Silicon Metal GPUs?*

---

## 2. Unified Single-Backbone & Declarative Socket-v6 Architecture

Earlier prototypes paired a ground-state network (`BackupGroundModel`) with a separate response stack. The current kernel eliminates that duplication entirely: **`UniversalL1Potential` computes one shared `BackboneState`**, augmented by `EquivariantEdgeReadout` (parity-split last-layer bond features) and a lightweight bottleneck `EquivariantAdapter`, which serves all **11 declarative `PhysicsSocket` modules** registered in `SocketRegistry` and ordered by the pure-metadata DAG scheduler `_SocketPlan`.

![Four atomic environments enter a shared backbone that supplies energy, response and electron-phonon calculations.](assets/proposal/socket-v6-unified-backbone.png)

**One backbone across dimensions.** The planes show how the same atomic sites contribute to scalar, polar vector, axial vector and tensor channels. The gold loop carries a bounded update from the charge and spin calculations back to the shared features. The response stage supplies both electronic band states and the static response needed for polar electron-phonon coupling.

```mermaid
flowchart TB
    IN["0D-3D Atomistic Batch\n(Z, R, cell, pbc, Q, E_ext, S)"] --> PG["PeriodicGeometry\nRank d in {0,1,2,3}, P_par, P_perp, M_d"]
    IN --> QN["Intensive Charge Input\nQ / N -> charge_head"]
    PG --> BB["UniversalL1Potential\nShared O(3) Backbone (s, v, a, t2, [t3])\n+ EquivariantEdgeReadout"]
    QN --> BB

    BB --> S1["Stage 1: Conservative Energy Ledger\npes_core | electrostatics_qeq | polarization_deq | d4_dispersion | spin_hamiltonian"]
    S1 -.->|"Bounded TR-Even FiLM Feedback"| BB
    BB --> S2["Stage 2: Mechanical, Optical & Band Sockets\nelastic_mechanics | static_em | linear_optics_rpa | exciton_bse | nonlinear_shg | band_hamiltonian"]
    S1 --> S3["Stage 3: Coupled Lattice Dynamics\nepc_socket + ExactADSupercellEngine + CoupledForceConstants"]
    S2 --> S3
```

### 2.1 `PeriodicGeometry` and Canonical Dimensional Measures

From the periodicity flags `pbc` and non-degenerate lattice vectors, `PeriodicGeometry` classifies each structure into rank $`d \in \{0, 1, 2, 3\}`$ (`molecule`, `wire`, `sheet`, `crystal`), constructs the periodic projector $`\mathbf{P}_{\parallel}`$ and perpendicular projector $`\mathbf{P}_{\perp} = \mathbf{I} - \mathbf{P}_{\parallel}`$, and assigns the canonical conjugate measure $`M_d \in \{1, L, A, V\}`$. Every stress tensor and extensive susceptibility is projected through `PeriodicGeometry` once, guaranteeing exact invariance to vacuum padding $`L_z`$ in 2D monolayers and 1D wires.

### 2.2 Intensive Charge Conditioning ($`Q/N`$)

Whenever a training archive contains charged structures ($`|Q_{\mathrm{tot}}| > 10^{-6}`$), `ModelConfig.condition_charge` auto-enables `UniversalL1Potential.charge_head`, adding a zero-initialized projection of the intensive per-atom charge density $`\bar{q}_g = Q_g / N_g`$ into the initial scalar node state. For neutral inputs ($`Q_g = 0`$), the perturbation vanishes identically; under $`K`$-fold supercell replication ($`N \to KN, Q \to KQ`$), $`\bar{q}_g`$ is strictly invariant, guaranteeing exact size extensivity $`E(K\text{-cell}, KQ) = K\,E(1\text{-cell}, Q)`$.

---

## 3. Stage 1: Conservative Energy Ledger and Long-Range Coupling

All Stage-1 energies assemble inside exactly one function, `_hamiltonian_energy`:

```math
E_{\mathrm{tot}}
= E_{\mathrm{PES}}
+ E_{\mathrm{QEq,local}}
+ E_{\mathrm{Coulomb/Ewald}}
+ E_{\mathrm{D4}}
+ E_{\mathrm{spin}}
+ E_{\mathrm{resp}},
```

from which forces $`\mathbf{F}_i = -\partial E_{\mathrm{tot}}/\partial \mathbf{R}_i`$, dimensional stresses $`\boldsymbol{\sigma}^{(d)} = (c_d/M_d)\mathbf{P}_{\parallel}\,\mathrm{sym}(\partial E_{\mathrm{tot}}/\partial \boldsymbol{\varepsilon})\mathbf{P}_{\parallel}`$, Born effective charges $`Z^*_{i,\alpha\beta} = \partial \mu_\alpha/\partial R_{i\beta}`$, piezoelectric tensors, and effective spin fields $`\mathbf{H}_i^{\mathrm{eff}} = -\partial E_{\mathrm{spin}}/\partial \mathbf{S}_i`$ follow by exact automatic differentiation.

### 3.1 Dimension-Complete Differentiable QEq (`ElectrostaticsQEqSocket`)

QEq minimizes the quadratic electrostatic functional $`E_{\mathrm{QEq}}(\mathbf{q}) = \boldsymbol{\chi}^{\mathsf{T}}\mathbf{q} + \frac{1}{2}\mathbf{q}^{\mathsf{T}}[\mathrm{diag}(\boldsymbol{\eta}) + \mathbf{K}^{(d)}]\mathbf{q} + \boldsymbol{\phi}_{\mathrm{ext}}^{\mathsf{T}}\mathbf{q}`$ subject to $`\mathbf{1}^{\mathsf{T}}\mathbf{q} = Q_{\mathrm{tot}}`$ [6]. Eliminating the constraint with an analytic orthonormal **Helmert neutral basis** $`\mathbf{B}`$ ($`\mathbf{1}^{\mathsf{T}}\mathbf{B}=\mathbf{0}, \mathbf{B}^{\mathsf{T}}\mathbf{B}=\mathbf{I}`$) converts the indefinite KKT system into an unconstrained positive-definite Cholesky solve,

```math
\left(\mathbf{B}^{\mathsf{T}}\mathbf{H}\mathbf{B}\right)\mathbf{z}^*
= -\mathbf{B}^{\mathsf{T}}\left(\mathbf{H}\mathbf{q}_0 + \boldsymbol{\chi} + \boldsymbol{\phi}_{\mathrm{ext}}\right),
\qquad
\mathbf{q}^* = \mathbf{q}_0 + \mathbf{B}\mathbf{z}^*.
```

The Coulomb operator $`\mathbf{K}^{(d)}`$ adapts automatically to lattice rank: softened open Gaussian Green's function (0D), 1D wire Ewald (`_wire_ewald`), 3D Ewald with exact **Yeh–Berkowitz 2D slab dipole correction** (`qeq_ew3dc=True`) [16], and 3D differentiable Gaussian Ewald/PME [7, 8].

### 3.2 Thole Induced Polarization, Periodic DFT-D4, Spin Hamiltonian, and FiLM Coupling

- **Self-consistent Thole polarization (`polarization_deq`)**: Solves the Thole-damped dipole equilibrium $`(\mathbf{I} - \mathbf{A}^{1/2}\mathbf{T}\mathbf{A}^{1/2})\mathbf{x} = \mathbf{A}^{1/2}\mathbf{E}_{\mathrm{drv}}`$ directly [9], preserving exact equilibrium derivatives without unrolling inner iterations.
- **Molecular and periodic DFT-D4 (`d4_dispersion`)**: Evaluates charge-dependent dispersion using the same QEq equilibrium charges $`q_i^*`$ across both non-periodic (`tad-dftd4` [10]) and periodic lattice sums (`_periodic_d4_energy`, `d4_periodic_mode="auto"`).
- **Time-reversal-even spin Hamiltonian (`spin_hamiltonian`)**: Assembles Heisenberg exchange $`J_{ij}`$, traceless single-ion anisotropy $`\mathbf{D}_i`$, and exchange-odd axial DMI $`\mathbf{D}_{ij}^{\mathrm{DMI}} = -\mathbf{D}_{ji}^{\mathrm{DMI}}`$ (`dmi_exchange_odd=True`) [15]:

```math
E_{\mathrm{spin}}
= -\sum_{i < j} J_{ij}\,\mathbf{S}_i\cdot\mathbf{S}_j
+ \sum_i \mathbf{S}_i^{\mathsf{T}}\mathbf{D}_i\mathbf{S}_i
+ \sum_{i < j} \mathbf{D}_{ij}^{\mathrm{DMI}}\cdot\left(\mathbf{S}_i \times \mathbf{S}_j\right).
```

- **Bounded parity-safe FiLM feedback & label-aware gating**: Charge, potential, and time-reversal-even spin invariants $`\mathbf{c}_i = [\tanh q_i, \tanh(\phi_i/10), \|\mathbf{S}_i\|^2, \mathrm{mean}_j(\mathbf{S}_i\cdot\mathbf{S}_j)]`$ modulate scalar channels affinely and geometric tensor channels strictly multiplicatively (`1 + 0.25 tanh gamma`) [11], gated per graph by mechanism activity masks $`a_g^{(m)}`$ during training.

![The atomic representation supplies charge and spin calculations. Bounded feedback returns to the shared features, while forces, force constants and effective fields follow from one energy.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Coupled contributions to a single energy.** Atomic, electrostatic/dispersion, and spin mechanisms share one conservative energy ledger and interact through bounded time-reversal-even FiLM updates prior to force, force-constant, and effective-field differentiation.

---

## 4. Stage 2 & 3: Elasticity, Causal Optics, Electronic Bands, and EPC

### 4.1 Mechanically Stable Elasticity & Internal-Ion Relaxation (`ElasticMechanicsSocket`)

`ElasticMechanicsSocket` constructs the full $`L=0+L=2+L=4`$ symmetric elastic tensor (`ElasticTensorKernel`) and enforces strict positive-definiteness of the 2D/3D Mandel matrix ($`\mathbf{C}_{\mathrm{Mandel}} \succ 0`$) via a smooth softplus eigenvalue projection. Periodically during training (`w_elastic_consistency`), the fast elastic head is anchored to exact conservative strain second derivatives of $`E_{\mathrm{tot}}`$, accounting for **internal-ion relaxation** via the Schur complement

```math
\mathbf{C}^{\mathrm{relaxed}}
= \mathbf{C}^{\mathrm{clamped}}
- \boldsymbol{\Xi}^{\mathsf{T}}\,\mathbf{H}_{\mathrm{ion}}^{+}\,\boldsymbol{\Xi},
```

evaluated directly for small cells or via matrix-free Krylov conjugate-gradient Hessian-vector products (`elastic_ion_mode="auto"`).

### 4.2 Unified Causal Optical and Nonlinear Response (`UniversalOpticalKernel`)

`UniversalOpticalKernel` (`_version = 12`; detailed in [OPTICAL_RESPONSE.md](OPTICAL_RESPONSE.md)) unifies `static_em`, `linear_optics_rpa`, `exciton_bse`, and `nonlinear_shg` under one `UnifiedElectronicPrior` (ordered fundamental/direct/quasiparticle/exciton gap ladder, dual SOC/no-SOC axes, and Drude metal gate) and one log-progressive `ScaleInvariantPoleBank`:

1. **Retarded continuum threshold & UHP broadening (`_retarded_threshold`, `_causal_interband_kernel`)**: Averaging $`\sqrt{z^2 - t}`$ on the retarded branch ($`\mathrm{Im}\,z > 0`$) over $`t \in [E_{\mathrm{lo}}^2, E_{\mathrm{hi}}^2]`$ gives the exact cancellation-free algebraic form $`\frac{2}{3}(a + b - ab/(a+b))`$ with $`a = \sqrt{z^2 - E_{\mathrm{lo}}^2}`$, $`b = \sqrt{z^2 - E_{\mathrm{hi}}^2}`$, and $`z = \omega + i\eta_{\mathrm{obs}}`$. Insulators exhibit exact sub-gap transparency ($`\mathrm{Im}\,K(\omega) \equiv 0`$ for $`\eta_{\mathrm{obs}} = 0`$), exact Kramers–Kronig dispersion, and analytic complex instrument broadening without altering DC limits.
2. **Positive Gram residues & all-electron TRK f-sum budget (`_oscillator_factor`)**: `UniversalRank2Residue` builds positive semidefinite residues $`\mathbf{R}_p = A_{\mathrm{global}}\sum_i \mathbf{F}_{ip}\mathbf{F}_{ip}^{\mathsf{T}} \succeq 0`$. With `optical_sum_budget=True`, all amplitudes scale smoothly by $`f(\mathbf{M}) = C_{\mathrm{TRK}}/(C_{\mathrm{TRK}}^8 + \mathrm{Tr}(\mathbf{M}^8))^{1/8}`$ where $`C_{\mathrm{TRK}} = N_e e^2\hbar^2 / m_e`$ ($`N_e = \sum Z_i - Q_{\mathrm{tot}}`$), bounding directional oscillator strength smoothly without degenerate eigenvector derivatives.
3. **Paired bare-IPA to Dyson local-field screening (`_ipa_material_screen`)**: Eliminating microscopic Hartree local fields transforms bare cell susceptibility $`\mathbf{A}(z)`$ via a positive-semidefinite kernel $`\mathbf{D} \succeq 0`$ (and optional mode-resolved charge vertices $`\mathbf{L}, \mathbf{M}`$) according to

```math
\mathbf{A}_{\mathrm{scr}}(z)
= \mathbf{A}(z) - \mathbf{L}(z)\left(\mathbf{I} + \mathbf{D}\,\mathbf{M}(z)\right)^{-1}\mathbf{D}\,\mathbf{L}(z),
```

preserving reciprocity, passivity, leading $`1/z^2`$ moment, supercell scaling, and the static Loewner inequality $`\mathbf{A}_{\mathrm{scr}}(0) \preceq \mathbf{A}(0)`$.
4. **Tail-subtracted sub-gap absorption penalty (`_subgap_interband_absorption_loss`)**: Detached trapezoidal quadrature penalizes only positive excess absorption above the observed finite-$`\eta`$ reference tail below $`E_{\mathrm{edge}}`$.
5. **BSE excitons & parity-odd SHG (`ExcitonBSESocket`, `UniversalRank3Residue`)**: BSE reweights positive Gram residues through bounded transverse congruence transforms below $`E_g^{\mathrm{QP}}`$ with explicit rigid-scissors frames. SHG evaluates retarded three-propagator weights at $`(-2z, z, z)`$ (`_shg_frequency_products`, optional $`E^{\pm 2}`$ virtual moments) over parity-odd `STF3`, mixed vector-quadrupole, and exchange-odd chemical-shell bond polarizability (`_shg_bond_response`) channels. Every centrosymmetric crystal cancels identically to machine zero, static mixed channels vanish identically at $`\omega \to 0`$ (exact Kleinman symmetry [19]), and `_shg_sector_basis` enables rotationally invariant 5-sector $\mathrm{SO}(3)$ loss decomposition (`shg_irrep_loss`).
6. **Static-optical & ionic closure**: At $`\omega \to 0`$, $`\mathrm{Re}\,\boldsymbol{\chi}^{\mathrm{RPA,red}}(0) \equiv \boldsymbol{\alpha}_{\infty}^{\mathrm{red}}`$, while `IonicPolarizabilityHead` adds the positive-semidefinite lattice contribution $`\mathbf{L}\mathbf{L}^{\mathsf{T}}`$ to obtain relaxed polarizability.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Optical response pathways.** The independent-particle approximation (IPA) and the random phase approximation (RPA) give the bare and screened spectra on identical axes. In this simulated example, screening shifts the main peak to higher energy. Bound electron-hole pairs produce the narrow peaks below the continuum edge in the Bethe-Salpeter equation (BSE) spectrum. In the lower right structure, inversion symmetry cancels the electric-dipole contribution to the second harmonic.

![Causal continuum threshold kernel, Dyson local-field screening, TRK budget, and sub-gap excess window](assets/generated/optical-causal-kernel-and-dyson.png)

![Retarded SHG dispersion, exact inversion selection, and Janus C3v SO(3) 5-sector decomposition](assets/generated/shg-bond-and-sectors.png)

### 4.3 Electronic Band Hamiltonian, First-Principles Optics, Phonons, and EPC

Full derivations are documented in [QUANTUM_BAND_AND_EPC.md](QUANTUM_BAND_AND_EPC.md):

- **`BandHamiltonianSocket`**: Predicts equivariant two-centre real-space blocks $`H_{ij}(\mathbf{R}) = H_{ji}^{\dagger}(-\mathbf{R})`$ and $`S_{ij}(\mathbf{R}) = S_{ji}^{\dagger}(-\mathbf{R})`$ with optional $`2\times 2`$ spinor SOC, orthogonal Wannier mode, PAO radial tapering (`.restrict_operator`), Bloch diagonalization, and gap distillation into `UnifiedElectronicPrior`. (The earlier fixed-dimension real-symmetric `WavefunctionHamiltonianHead` / `WALoss` remains available via `legacy_wf_head=True`.)
- **First-principles optical baselines**: `BandOpticalBaselineSolver` constructs gauge-covariant velocity operators in the Bloch eigenframe for Kubo–Greenwood linear conductivity [17] and Aversa–Sipe length-gauge SHG [18], paired with `FrozenOpticalTransitions`, `ElectronHoleTransitions`, and complex Liouville local-field/exchange screening (`CollectiveOpticalResidues`).
- **Exact-AD Supercell Phonons & Polar Fröhlich EPC**: `ExactADSupercellEngine` computes image-resolved short-range Hessian-vector products (`dynamical_matvec`), thick-restart block Lanczos signed phonon modes, and two-JVP Bloch orbital displacement derivatives preserving non-orthogonal Pulay overlap terms; `CoupledForceConstants` evaluates full total-energy Hessians with constrained QEq response and non-analytic $\Gamma$-point LO–TO splitting; `ElectronPhononSocket` adds dimension-aware polar Fröhlich coupling [20] gated smoothly by $`(1 - p_{\mathrm{metal}})`$; and `QuantumWindowEngine` executes memory-bounded k/q/eV inference identically on PyTorch and MLX.

---

## 5. Multi-Source 0D–3D Data Contract & Dual-Backend Engine

### 5.1 Multi-Schema Ingestion and Neo Seven-Tier Inventory

`DatasetAdapter` unifies canonical `e3mu-hdf5-v1`, composite `e3mu-composite-hdf5-v1` (embedding Standard or Large Neo response corpora alongside packed float64 OMat24 foundation shards), `Mixed2DArchive` (0D–3D mechanics, elasticity, and complex frequency-resolved optics), extXYZ, ASE `.traj`, and Parquet. Explicit target masks drive `SocketRouter` (`AUTO_ACTIVE` / `OPTIONAL_COMPAT` / `UNAVAILABLE`) so missing labels are never treated as physical zeros.

| Tier | Schema | Embedded Neo response | OMat24 foundation | Total structures | Total atoms | On-disk size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | canonical | 5,780 | 0 | 5,780 | 394,755 | 20.011 MiB |
| Small | canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.218 MiB |
| Standard | canonical | 46,414 | 0 | 46,414 | 2,316,736 | 0.120772 GiB |
| SE | composite | Standard: 46,414 | 559,279 | 605,693 | 12,767,209 | 0.690297 GiB |
| Large | canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.219244 GiB |
| Plus | composite | Large: 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 38.237181 GiB |
| Max | composite | Large: 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 128.559024 GiB |

![Neo dataset tiers](assets/generated/dataset-tiers.png)

### 5.2 Multi-Source Reference Alignment, Class Balancing, and Zero-Leakage Calibration

Detailed in [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md):

- **Hierarchical empirical-Bayes energy reference alignment (`fit_energy_reference_offsets=True`)**: Fits ridge-regularized per-source atomic energy offsets around each source's global per-atom mean shift and stores `"__default_shift__"` for unseen species, reducing out-of-distribution reference error on unseen elements from $`1.13\;\mathrm{eV/atom}`$ (unaligned) and $`0.39\;\mathrm{eV/atom}`$ (OLS without fallback) down to $`0.0013\;\mathrm{eV/atom}`$ while leaving conservative forces and stresses untouched.
- **Balanced metal/insulator training & single-class circuit breaker**: Balances metallic vs insulating populations during `response`/`joint` epochs across both primary and IPA gap axes (`gap_classes`, `ipa_gap_classes`), automatically disarming `w_zero_gap` via `_training_gap_counts` if a dataset contains only one class.
- **Zero-leakage threshold calibration**: Fits the optimal Youden-$`J`$ threshold $`\tau^*`$ strictly on training-split predictions (`gap_threshold_mode="calibrated"`) and freezes it into the checkpoint prior to held-out validation.
- **Smooth bounded auxiliary losses**: Replaces the legacy $`|y|\le 150\;\mathrm{meV/\AA}^2`$ binding discontinuity with smooth $`\mathrm{asinh}(x/50)`$, retains 2D ionic polarizability gradients via $`\mathrm{asinh}(x/5.0)`$, decouples `stratify_force_weights`, and ranks checkpoints by the weight-independent normalized score $`S_{\mathrm{val}} = |\mathcal{T}_{\mathrm{active}}|^{-1}\sum_t \mathrm{MAE}_t / s_t`$.

![Multi-source offset alignment, intensive charge conditioning, and smooth auxiliary scaling](assets/generated/multisource-alignment-and-charge.png)

![2D vacuum-padding invariance, Mandel PSD guard, and zero-leakage train-calibrated threshold](assets/generated/dimensional-mechanics-and-calibration.png)

### 5.3 Apple Silicon Native `MLXEngine` Dual Backend

The `MLXEngine` backend ([MLX_BACKEND_AND_PARITY.md](MLX_BACKEND_AND_PARITY.md)) mirrors every physics path on Apple Silicon unified memory: FP32 executes on Metal GPU with custom kernels (`_mlx_ordered_take`), fused vmapped inference on $`\ge 64\;\mathrm{GB}`$ Macs, and `MLX_ENABLE_TF32=0` precision guarding on M5+ NAX GPUs, while FP64 executes on the native MLX CPU stream. `_MLXBridgeFunction` returns exact per-job vector-Jacobian products to PyTorch optimizers while emitting `None` for unreachable heads to prevent spurious `AdamW` weight decay.

---

## 6. Deterministic Verification, Cross-Backend Parity, and Baselines

### 6.1 Float64 Deterministic Invariants and PyTorch–MLX Parity

The release kernel produced the [reported measurements](assets/generated/figure_provenance.json) on an Apple M5 Max with `MLX_ENABLE_TF32=0`. Each figure tolerance refers to the corresponding numerical diagnostic.

| Verification Check (Float64, `seed = 7`) | Maximum Measured Error | Acceptance Threshold |
| --- | ---: | ---: |
| O(3) Rotation: energy / polarizability | `0` / `4.44e-16` | `1e-10` / `1e-08` |
| O(3) Rotation: force / dipole | `8.67e-19` / `2.17e-19` | `1e-08` |
| Parity Reflection: energy / force / dipole / polarizability | `0` (exact) | `1e-08` |
| Time Reversal: spin energy & effective field | `0` (exact) | `1e-10` |
| QEq charge conservation / stationarity residual | `0` / `1.17e-13` | `1e-10` / `1e-08` |
| Conservative force FD / 2D sheet stress FD | `1.31e-11` / `6.13e-12` N/m | `1e-05` / `1e-06` |
| 2×2 supercell extensivity ($`Q \neq 0`$) | `0` (and `1.11e-16` eV across $`Q\in[-2,3]`$) | `1e-10` |
| Centrosymmetric SHG inversion cancellation | `2.69e-24` (1T vs 2H: `3.3e-18` vs `5.3e-03`) | `1e-12` |
| SHG static Kleinman ($`\omega \to 0`$) / SO(3) Parseval | `8.47e-22` / `8.67e-19` | `1e-12` |
| Static-optical $`\omega \to 0`$ interband closure | `3.47e-18` | `1e-11` |
| 2D vacuum sweep ($`L_z\in[12,32]\;\mathrm{\AA}`$) spread ($`\alpha^{\mathrm{2D}}, C_{11}^{\mathrm{2D}}`$) | `0` (exact) | `1e-12` |

| PyTorch vs Apple MLX Suite (`MLX_ENABLE_TF32=0`) | FP64 Forward | FP64 VJP Grad | FP32 Metal Fwd | FP32 Metal Grad |
| --- | ---: | ---: | ---: | ---: |
| Base PES (2D sheet) | `2.45e-15` | `8.86e-16` | `9.40e-07` | `4.88e-07` |
| Joint QEq + Spin + FiLM | `4.52e-15` | `3.72e-12` | `2.51e-06` | `2.34e-03` |
| Charge-Conditioned PES ($`Q \neq 0`$) | `2.24e-14` | `5.45e-16` | `1.03e-05` | `2.51e-07` |
| Optics RPA + SHG + TRK | `7.78e-13` | `2.26e-15` | `3.68e-04` | `1.63e-06` |

Two single-precision (FP32) measurements exceed the common reference line of `1e-4` in the figure. The relative errors reach `2.34e-03` for the joint charge and spin gradient with FiLM and `3.68e-04` for the optical forward pass. The regression suite evaluates each observable against the tolerance defined for that calculation.

The [companion suite](../tests/test_kernel_regression.py) also tests strain consistency, optical selection rules and static optical closure. The [reproducibility guide](REPRODUCIBILITY.md) gives the complete commands.

![Deterministic Float64 physics validation and PyTorch vs MLX parity](assets/generated/physics-self-tests.png)

### 6.2 Short Functional Baselines and Memory Behavior

Short held-out functional smoke tests establish end-to-end gradient flow without claiming converged production accuracy:

| Dataset and Split | Short Smoke Scope | Held-Out Smoke Result |
| --- | --- | --- |
| QM7-X (8 test molecules) | 12 epochs; energy, dipole, $`\alpha`$, charge, atomic $`\alpha`$ | energy `1.907 eV/sys`; dipole `0.1313 eÅ`; $`\alpha`$ `0.7217 Å³`; charge `0.0949 e`; atomic $`\alpha`$ `0.3089 Å³` |
| BEC (4 val cells / 768 atoms) | 2 epochs | BEC MAE `0.2156 e/component` |
| SCFNN (4 val cells / 768 atoms) | 20 epochs | dipole MAE `2.435 eÅ` vs zero baseline `2.972 eÅ` |

During a 5-epoch Apple MPS audit with energy, force, dipole, and polarizability losses, process RSS increased by `16.3 MiB` from epoch 1 to epoch 5 while active MPS tensors stayed near `30.8 MiB`, with no memory-growth warning triggered.

![Memory profile](assets/generated/memory-profile.png)

---

## 7. Discussion and Explicit Scientific Boundaries

The deterministic checks establish exact structural validity across all 11 sockets and both execution backends. Equally important are the explicit empirical boundaries of the current release:

- **Pretrained weights**: Large-scale multi-source pretraining across full 0D–3D and 2D optical corpora is ongoing; short smoke numbers must not be interpreted as converged production accuracy over all 96 supported elements.
- **Electronic band & EPC archives**: `BandHamiltonianSocket`, `BandOpticalBaselineSolver`, `CollectiveOpticalResidues`, `ExactADSupercellEngine`, and `ElectronPhononSocket` are verified structurally and algebraically, but portable Neo tiers (`Tiny`–`Max`) do not yet bundle aligned real-space $`H(\mathbf{R}), S(\mathbf{R})`$ or $`g_{mn\nu}(\mathbf{k}, \mathbf{q})`$ supervision datasets.
- **Direct spin-parameter labels**: Portable Neo tiers contain spins, magnetic moments, and effective spin fields, while direct $`J_{ij}`$, $`D_i`$, and DMI masks remain false until paired magnetic-parameter benchmarks are attached.
- **Born effective charges**: Published BEC tensors are retained without silent acoustic-sum modification; residual sum-rule penalties remain explicit opt-in diagnostics (`w_bec_sum_rule`).

---

## 8. Conclusion

The Socket-v6 `E(3)-mu-GNN` architecture unifies conservative 0D–3D potential energy surfaces, dimension-complete electrostatics and periodic dispersion, time-reversal-consistent magnetism, mechanically stable elasticity, causally constrained linear and nonlinear optics, equivariant real-space electronic Hamiltonians, and exact-autodiff phonons/EPC atop **one shared O(3)-equivariant backbone**. Coupled with a leakage-free multi-source calibration contract and a bit-consistent PyTorch / Apple Silicon MLX Metal GPU dual engine, it establishes a rigorous, auditable research platform for coupled multi-physics atomistic modeling.

---

## Code, Data, and Licensing Statement

The implementation resides in `E3_miu_GNN.py` and is offered under the [E3-miu-GNN Research and Non-Commercial License v1.0](../LICENSE), with software attribution to **Yufeng Zhan and Guohua Hu**. Qualifying non-commercial research and sharing are permitted; commercial use requires prior written authorization. Earlier valid MIT grants are not revoked; see [NOTICE.md](../NOTICE.md) for scope and dependency compatibility. Dataset binaries hosted on the [project Hugging Face repository](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) retain their upstream terms (`MPtrj`, `OMat24`, `JARVIS-DFT`, `QM7-X`, `C2DB`, `QPOD`, `SO3LR`, `SCFNN`, `DeepSPIN`); standalone redistribution rights of the locally supplied BEC archive remain under review.

---

## References

1. Y. Zhan and G. Hu, *E(3)-mu-GNN*, source-available research software repository (2026), <https://github.com/FonaTech/E3-miu-GNN>.
2. P. Hohenberg and W. Kohn, "Inhomogeneous Electron Gas," *Physical Review* **136**, B864–B871 (1964), <https://doi.org/10.1103/PhysRev.136.B864>.
3. W. Kohn and L. J. Sham, "Self-Consistent Equations Including Exchange and Correlation Effects," *Physical Review* **140**, A1133–A1138 (1965), <https://doi.org/10.1103/PhysRev.140.A1133>.
4. I. Batatia et al., "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields," *NeurIPS* (2022), <https://doi.org/10.48550/arXiv.2206.07697>.
5. S. Batzner et al., "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials," *Nature Communications* **13**, 2453 (2022), <https://doi.org/10.1038/s41467-022-29939-5>.
6. A. K. Rappe and W. A. Goddard III, "Charge equilibration for molecular dynamics simulations," *The Journal of Physical Chemistry* **95**, 3358–3363 (1991), <https://doi.org/10.1021/j100161a070>.
7. T. Darden, D. York, and L. Pedersen, "Particle mesh Ewald: An N log(N) method for Ewald sums in large systems," *The Journal of Chemical Physics* **98**, 10089 (1993), <https://doi.org/10.1063/1.464397>.
8. U. Essmann et al., "A smooth particle mesh Ewald method," *The Journal of Chemical Physics* **103**, 8577 (1995), <https://doi.org/10.1063/1.470117>.
9. B. T. Thole, "Molecular polarizabilities calculated with a modified dipole interaction," *Chemical Physics* **59**, 341–350 (1981), <https://doi.org/10.1016/0301-0104(81)85176-2>.
10. E. Caldeweyher et al., "A generally applicable atomic-charge dependent London dispersion correction," *The Journal of Chemical Physics* **150**, 154122 (2019), <https://doi.org/10.1063/1.5090222>.
11. E. Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer," *AAAI* (2018), <https://doi.org/10.48550/arXiv.1709.07871>.
12. B. Deng et al., "CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling," *Nature Machine Intelligence* **5**, 1031–1041 (2023), <https://doi.org/10.1038/s42256-023-00716-3>.
13. J. Hoja et al., "QM7-X, a comprehensive dataset of quantum-mechanical properties spanning the chemical space of small organic molecules," *Scientific Data* **8**, 43 (2021), <https://doi.org/10.1038/s41597-021-00812-2>.
14. A. Gao and R. C. Remsing, "Self-consistent determination of long-range electrostatics in neural network potentials," *Nature Communications* **13**, 1572 (2022), <https://doi.org/10.1038/s41467-022-29243-2>.
15. T. Yang et al., "Screening Spin Lattice Interaction Using Deep Learning Approach," arXiv (2023), <https://doi.org/10.48550/arXiv.2304.09606>.
16. I.-C. Yeh and M. L. Berkowitz, "Ewald summation for systems with slab geometry," *The Journal of Chemical Physics* **111**, 3155–3162 (1999), <https://doi.org/10.1063/1.479595>.
17. R. Kubo, "Statistical-Mechanical Theory of Irreversible Processes. I," *Journal of the Physical Society of Japan* **12**, 570–586 (1957), <https://doi.org/10.1143/JPSJ.12.570>.
18. C. Aversa and J. E. Sipe, "Nonlinear optical susceptibilities of semiconductors: Results with a length-gauge analysis," *Physical Review B* **52**, 14636–14645 (1995), <https://doi.org/10.1103/PhysRevB.52.14636>.
19. D. A. Kleinman, "Nonlinear Dielectric Polarization in Optical Media," *Physical Review* **126**, 1977–1979 (1962), <https://doi.org/10.1103/PhysRev.126.1977>.
20. C. Verdi and F. Giustino, "Fröhlich Electron-Phonon Vertex from First Principles," *Physical Review Letters* **115**, 176401 (2015), <https://doi.org/10.1103/PhysRevLett.115.176401>.
