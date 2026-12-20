# Scientific Background and Theoretical Motivation

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

Machine-learning interatomic potentials (MLIPs) have transformed atomistic simulation by approaching first-principles density-functional theory (DFT) accuracy at linear scaling in system size. Yet capturing the full coupled physics of real molecules, low-dimensional quantum materials, and functional solids requires moving substantially beyond short-range neutral potential energy surfaces.

---

## 1. Beyond Short-Range Neutral Potentials

Standard short-range equivariant message-passing potentials (such as NequIP and MACE) achieve impressive local force accuracy for neutral bulk crystals, but encounter six structural bottlenecks when extended to general 0D–3D functional materials:

1. **Long-range electrostatics and non-local charge redistribution**: Charge transfer across polar surfaces, doped 2D slabs, defects, and ionic molecules decays as $`1/r`$ and responds globally to net charge $`Q_{\mathrm{tot}}`$ and external electric fields $`\boldsymbol{\mathcal{E}}`$. Finite-cutoff local networks cannot represent global charge conservation or slab dipole corrections (`ew3dc`) without an explicit variational electrostatic solver.
2. **Dimensional heterogeneity (0D–3D)**: Molecules (0D), nanowires (1D), van der Waals monolayers (2D), and bulk crystals (3D) obey different electrostatic Green's functions, different strain-conjugate stress measures (wire tension in eV/Å, sheet tension in N/m, bulk Cauchy stress in eV/Å³), and different susceptibility normalizations. Treating 2D sheets with naive 3D cell volumes introduces unphysical $`1/L_z`$ vacuum-padding artifacts.
3. **Causality, passivity, and sum rules in linear and nonlinear optics**: Frequency-dependent dielectric spectra (IPA, RPA, BSE) and second-harmonic generation ($`\chi^{(2)}`$ SHG) are governed by strict analytical constraints — Kramers–Kronig analyticity, sub-gap transparency in insulators, local-field Dyson screening ($`\mathbf{A}_{\mathrm{scr}} = \mathbf{A}(\mathbf{I}+\mathbf{D}\mathbf{A})^{-1}`$), the Thomas–Reiche–Kuhn (TRK) all-electron f-sum bound, spatial inversion cancellation of $`\chi^{(2)}`$ in centrosymmetric crystals, and exact static Kleinman full-permutation symmetry at $`\omega \to 0`$. Unconstrained spectral regressors routinely violate all of these laws.
4. **Time-reversal and parity separation in magnetism**: Spins, magnetic moments, and Dzyaloshinskii–Moriya vectors are parity-even axial vectors that reverse sign under time reversal ($`\mathcal{T}`$). Conflating polar and axial vectors or feeding raw spin vectors into invariant gates violates fundamental symmetries of magnetic crystals.
5. **Coupled electronic structure and lattice dynamics**: Predicting band dispersion, microscopic Kubo–Greenwood / Aversa–Sipe optical transitions, harmonic phonon spectra, LO–TO splitting, and electron-phonon coupling ($`g_{mn\nu}(\mathbf{k}, \mathbf{q})`$) demands equivariant two-centre real-space operators ($`H(\mathbf{R}), S(\mathbf{R})`$) coupled consistently with conservative second derivatives of the total energy and metal-screened polar Fröhlich interactions.
6. **Multi-source data heterogeneity**: Combining corpora from distinct electronic-structure codes (`MPtrj`, `OMat24`, `JARVIS-DFT`, `C2DB`, `QPOD`, `QM7-X`, `SCFNN`, `DeepSPIN`) introduces incompatible per-element energy zeros, mixed charge states, sparse label masks, and severe metal/insulator class imbalance.

---

## 2. Design Philosophy of the Unified Socket-v6 `E3-miu-GNN` Platform

`E3-miu-GNN` addresses these six bottlenecks through one unifying physical design principle: **one shared O(3)-equivariant representation (`BackboneState`) driving declarative, symmetry-exact, energy- and causality-consistent physics sockets**:

- **Conservative Stage-1 Hamiltonian**: Short-range PES (`UniversalL1Potential`, conditioned intensively on $`Q/N`$), Helmert-constrained 0D–3D QEq electrostatics, symmetric-solve Thole induced polarization, molecular and periodic DFT-D4 dispersion, and a time-reversal-even spin Hamiltonian combine inside one total energy ledger (`_hamiltonian_energy`), linked back to local bonding via bounded parity-safe FiLM coupling. Every mechanical, dielectric, and magnetic derivative follows by exact automatic differentiation.
- **Causal Stage-2 Mechanics, Optics, and Electronic Structure**: Elastic stiffness tensors enforce Mandel positive-definiteness and internal-ion Schur-complement consistency against PES strain curvature; `UniversalOpticalKernel` enforces retarded continuum thresholds, exact Kramers–Kronig closure, Dyson local-field screening, TRK oscillator bounds, exact SHG inversion cancellation, and static Kleinman symmetry; and `BandHamiltonianSocket` constructs equivariant real-space $`H(\mathbf{R}), S(\mathbf{R})`$ with optional microscopic Liouville optical baselines.
- **Stage-3 Coupled Lattice Dynamics**: `ExactADSupercellEngine`, `CoupledForceConstants`, and `ElectronPhononSocket` couple conservative harmonic phonons directly with Bloch orbital displacement derivatives (including Pulay overlap terms) and metal-gated polar Fröhlich scattering.
- **Mask-Driven Multi-Source Generalization & Dual-Backend Parity**: Hierarchical empirical-Bayes energy-reference alignment, stratified class balancing, zero-leakage train-split calibration, and a bit-consistent PyTorch / Apple Silicon MLX Metal GPU dual engine allow the same physical kernel to operate cleanly across both small single-domain benchmarks and large heterogeneous 0D–3D corpora.

---

## 3. Distinction Between Structural Verification and Empirical Calibration

In keeping with rigorous scientific reporting, this repository explicitly separates two levels of evidence:

1. **Exact mathematical and numerical verification** — O(3) rotation/reflection equivariance, time-reversal invariance, charge conservation, $`2\times 2`$ charged supercell extensivity, centrosymmetric SHG vanishing, static Kleinman symmetry, static-optical and Kramers–Kronig closure, Mandel PSD stability, conservative force/stress finite-difference agreement, and PyTorch–MLX forward/VJP parity are proven structurally and verified to machine or tight solver precision by deterministic self-checks.
2. **Empirical predictive accuracy** — Achieving production-grade accuracy across all 96 elements, optical spectra, magnetic exchange couplings, band dispersions, and electron-phonon matrix elements depends on large-scale multi-source training campaigns and curated reference archives, which are documented transparently alongside current smoke baselines and open validation boundaries in [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md) and [TRAINING_AND_VALIDATION.md](TRAINING_AND_VALIDATION.md).
