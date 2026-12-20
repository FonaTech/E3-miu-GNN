# Physical Formulation

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This document summarizes the physical laws, symmetry invariants, dimensional projections, and energy-derivative contracts implemented across the unified Socket-v6 `E3-miu-GNN` kernel (`E3_miu_GNN.py`). Specialized mathematical deep dives are provided in the companion monographs:

- [FORMULAE.md](FORMULAE.md) — Complete numbered equation catalog (Formulas 1–32) mapped directly to source symbols.
- [OPTICAL_RESPONSE.md](OPTICAL_RESPONSE.md) — Causal continuum poles, Dyson local-field screening, TRK f-sum budget, BSE excitons, and SHG.
- [QUANTUM_BAND_AND_EPC.md](QUANTUM_BAND_AND_EPC.md) — Real-space $`H(\mathbf{R}), S(\mathbf{R})`$, Bloch bands, Liouville optics, Exact-AD phonons, and Fröhlich EPC.
- [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md) — Multi-reference energy alignment, charge conditioning, and zero-leakage calibration.

---

## 1. Symmetry Group and Representation Channels

For any proper or improper orthogonal transformation $`\mathbf{Q} \in \mathrm{O}(3)`$ (with $`\det\mathbf{Q} = \pm 1`$) and time reversal $`\mathcal{T}`$ ($`\mathbf{S}_i \mapsto -\mathbf{S}_i`$):

- **Scalars** (`s`, $`L=0, +`$): invariant under $`\mathbf{Q}`$ and $`\mathcal{T}`$.
- **Polar vectors** (`v`, forces, dipoles, electric fields, $`L=1, -`$): transform as $`\mathbf{v} \mapsto \mathbf{Q}\mathbf{v}`$ (parity-odd).
- **Axial vectors** (`a`, spins, magnetic moments, effective spin fields, DMI vectors, $`L=1, +`$): transform as $`\mathbf{a} \mapsto (\det\mathbf{Q})\mathbf{Q}\mathbf{a}`$ (parity-even). Spins, magnetic moments, and effective fields additionally reverse sign under $`\mathcal{T}`$.
- **Traceless symmetric rank-2 tensors** (`t2`, polarizability anisotropy, single-ion anisotropy $`\mathbf{D}_i`$, $`L=2, +`$): transform as $`\mathbf{T} \mapsto \mathbf{Q}\mathbf{T}\mathbf{Q}^{\mathsf{T}}`$.
- **Traceless symmetric rank-3 tensors** (`t3`, SHG `STF3` channel, $`L=3, -`$): parity-odd rank-3 tensors whose centrosymmetric sum vanishes identically to machine precision.

All interaction blocks in `UniversalL1Potential` use smooth $`C^2`$ radial cutoffs (`cutoff_c2=True`) and strictly parity-even scalar gates ($`\|\mathbf{v}\|^2, \|\mathbf{a}\|^2, \|\mathbf{T}^{(2)}\|_F^2`$), while `EquivariantEdgeReadout` exposes matching parity-split directed bond features for two-centre electronic, magnetic, and nonlinear-optical sockets.

---

## 2. Unified 0D–3D Periodic Geometry and Dimensional Mechanics

`PeriodicGeometry` unifies 0D molecules, 1D wires, 2D sheets, and 3D crystals under one exact canonical projector calculus. Let $`d \in \{0, 1, 2, 3\}`$ be the number of periodic lattice vectors, $`\mathbf{P}_{\parallel}`$ the orthogonal projector onto the periodic subspace, $`\mathbf{P}_{\perp} = \mathbf{I} - \mathbf{P}_{\parallel}`$, and $`M_d \in \{1, L, A, V\}`$ the canonical periodic measure.

### 2.1 Conservative Forces and Dimensional Stresses

Every force and stress observable is differentiated directly from the single total energy ledger $`E_{\mathrm{tot}}`$:

```math
\mathbf{F}_i = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{R}_i},
\qquad
\boldsymbol{\sigma}^{(3\mathrm{D})} = \frac{1}{V}\,\mathrm{sym}\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}},
\qquad
\boldsymbol{\sigma}^{(2\mathrm{D})}_{\mathrm{sheet}}
= \frac{16.02176634}{A}\,\mathbf{P}_{\parallel}\,\mathrm{sym}\!\left(\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}}\right)\mathbf{P}_{\parallel},
```

and for 1D periodic wires ($`d = 1`$), the axial wire tension is `stress_wire` $`= \frac{1}{L}\,\mathbf{P}_{\parallel}\,\mathrm{sym}(\partial E_{\mathrm{tot}}/\partial \boldsymbol{\varepsilon})\,\mathbf{P}_{\parallel}`$ in $`\mathrm{eV/\AA}`$. Because 2D sheet stress, 2D Mandel stiffness, and 2D reduced polarizability normalize by sheet area $`A`$ rather than 3D simulation box volume $`V = A L_z`$, all 2D observables are strictly **invariant to vacuum padding height $`L_z`$**.

### 2.2 Intensive Charge Conditioning ($`Q/N`$)

For systems carrying non-zero net charge $`Q_{\mathrm{tot}}`$, `UniversalL1Potential` injects the intensive per-atom charge density $`\bar{q} = Q_{\mathrm{tot}}/N`$ into initial scalar embeddings (`condition_charge`, auto-enabled whenever any training row has $`|Q_{\mathrm{tot}}| > 10^{-6}`$). This preserves exact supercell extensivity: replicating a charged cell $`K`$ times ($`N \to KN, Q \to KQ`$) leaves $`\bar{q}`$ unchanged and yields $`E(K\text{-cell}, KQ) = K\,E(1\text{-cell}, Q)`$.

---

## 3. Dimension-Complete Electrostatics, Induced Polarization, and Periodic D4

### 3.1 Differentiable Charge Equilibration (`ElectrostaticsQEqSocket`)

QEq minimizes the quadratic electrostatic energy subject to exact graph-wise charge conservation $`\mathbf{1}^{\mathsf{T}}\mathbf{q} = Q_{\mathrm{tot}}`$:

```math
E_{\mathrm{QEq}}(\mathbf{q})
= \boldsymbol{\chi}^{\mathsf{T}}\mathbf{q}
+ \frac{1}{2}\mathbf{q}^{\mathsf{T}}\!\left[\mathrm{diag}(\boldsymbol{\eta}) + \mathbf{K}^{(d)}\right]\mathbf{q}
+ \boldsymbol{\phi}_{\mathrm{ext}}^{\mathsf{T}}\mathbf{q},
```

using an analytic orthonormal **Helmert neutral basis** $`\mathbf{B}`$ ($`\mathbf{1}^{\mathsf{T}}\mathbf{B} = \mathbf{0}, \mathbf{B}^{\mathsf{T}}\mathbf{B} = \mathbf{I}`$) to eliminate the equality constraint before solving a strictly positive-definite Cholesky system on CPU, CUDA, MPS, or Apple Silicon MLX.

The Coulomb kernel $`\mathbf{K}^{(d)}`$ automatically adapts to the lattice dimensionality $`d`$:

- **0D open boundary (`qeq_gaussian_molecular=True`)**: Softened Gaussian-charge open Green's function (`_gaussian_open_green`) with molecular hardness floor (`qeq_molecular_hardness_min=5.0`).
- **1D periodic wire**: 1D Ewald wire summation (`_wire_ewald`).
- **2D periodic sheet (`qeq_ew3dc=True`)**: 3D Ewald plus the exact **Yeh–Berkowitz slab dipole correction** removing spurious inter-slab image interactions across vacuum.
- **3D periodic bulk**: Differentiable Gaussian Ewald / smooth PME (`qeq_gaussian_pme=True`, `qeq_pme_smearing=1.0`, `qeq_pme_lr_wavelength=0.8`), with configurable periodic charge-flow semantics (`periodic_charge_flow=True`, `periodic_charge_displacement=False`).

### 3.2 Self-Consistent Induced Polarization (Thole DEQ)

Induced atomic dipoles obey the Thole-damped linear equilibrium fixed point $`\mathbf{p} = \mathbf{A}(\mathbf{E}_{\mathrm{drv}} + \mathbf{T}\mathbf{p})`$, solved directly via its symmetric transformed positive-definite system:

```math
\left(\mathbf{I} - \mathbf{A}^{1/2}\mathbf{T}\mathbf{A}^{1/2}\right)\mathbf{x}
= \mathbf{A}^{1/2}\mathbf{E}_{\mathrm{drv}},
\qquad
\mathbf{p} = \mathbf{A}^{1/2}\mathbf{x},
```

preserving exact equilibrium derivatives without unrolling an iterative computational graph.

### 3.3 Molecular and Periodic DFT-D4 Dispersion (`D4DispersionSocket`)

Unlike earlier 2026 releases restricted to molecular structures, the Socket-v6 kernel supports **both** non-periodic `tad-dftd4` and periodic lattice D4 dispersion (`d4_periodic_mode="auto"`, `_periodic_d4_energy`), driven seamlessly by the same QEq equilibrium charges $`q_i^*`$ across PyTorch and MLX (`_MLXD4Bridge`).

---

## 4. Elastic Mechanics, Mandel PSD Stability, and Internal-Ion Relaxation

`ElasticMechanicsSocket` (`socket_id = "elastic_mechanics"`, Stage 2) predicts the full symmetric Mandel stiffness tensor (3×3 for 2D sheets in $`\mathrm{N/m}`$, `stiffness_sheet`; 6×6 for 3D crystals) directly from `BackboneState` while guaranteeing strict mechanical stability through a smooth positive-definite eigenvalue floor ($`\mathbf{C}_{\mathrm{Mandel}} \succ 0`$).

To keep the fast elastic head physically consistent with the conservative PES curvature, `w_elastic_consistency` anchors it periodically against exact strain second derivatives of $`E_{\mathrm{tot}}`$ — including **internal-ion relaxation** via the Schur complement of the clamped-ion stiffness:

```math
\mathbf{C}^{\mathrm{relaxed}}
= \mathbf{C}^{\mathrm{clamped}}
- \boldsymbol{\Xi}^{\mathsf{T}}\,\mathbf{H}_{\mathrm{ion}}^{+}\,\boldsymbol{\Xi},
\qquad
\Xi_{i\alpha, \mu} = \frac{\partial^2 E_{\mathrm{tot}}}{\partial R_{i\alpha}\,\partial \varepsilon_\mu},
\qquad
H_{i\alpha, j\beta} = \frac{\partial^2 E_{\mathrm{tot}}}{\partial R_{i\alpha}\,\partial R_{j\beta}},
```

solved exactly for small cells (`elastic_relax_max_atoms=4`) or via matrix-free Krylov conjugate-gradient Hessian-vector products (`elastic_ion_mode="auto"`, `elastic_cg_max_iter=16`, `elastic_cg_rtol=0.01`, `elastic_time_budget=0.08`).

---

## 5. Time-Reversal-Aware Spin Hamiltonian (`SpinHamiltonianSocket`)

The classical magnetic energy combines isotropic Heisenberg exchange, traceless single-ion anisotropy, and exchange-odd axial Dzyaloshinskii–Moriya interaction (`dmi_exchange_odd=True`):

```math
E_{\mathrm{spin}}
= -\sum_{i < j} J_{ij}\,\mathbf{S}_i \cdot \mathbf{S}_j
+ \sum_i \mathbf{S}_i^{\mathsf{T}}\mathbf{D}_i\mathbf{S}_i
+ \sum_{i < j} \mathbf{D}_{ij}^{\mathrm{DMI}} \cdot \left(\mathbf{S}_i \times \mathbf{S}_j\right).
```

Every term is strictly even under simultaneous time reversal ($`\mathbf{S}_i \mapsto -\mathbf{S}_i`$) and invariant under O(3) rotations and improper reflections. Magnetic moments $`\mathbf{m}_i = \mathrm{softplus}(f_m(\mathbf{s}_i))\mathbf{S}_i`$ and conservative effective spin fields $`\mathbf{H}_i^{\mathrm{eff}} = -\partial E_{\mathrm{spin}}/\partial \mathbf{S}_i`$ are strictly time-reversal-odd axial vectors.

---

## 6. Optical, Nonlinear Optical, Electronic Band, and EPC Physics

- **Unified linear & nonlinear optics (`UniversalOpticalKernel`)**: One shared `UnifiedElectronicPrior`, retarded continuum threshold pole bank (`_causal_interband_kernel`, exact Kramers–Kronig & UHP complex broadening), positive Gram residues, all-electron TRK f-sum budget, bare-IPA to Dyson local-field RPA screening, excitonic BSE ladder, parity-odd SHG with exact static Kleinman symmetry and exchange-odd bond polarizability, and static electronic + ionic closure. See **[OPTICAL_RESPONSE.md](OPTICAL_RESPONSE.md)**.
- **Electronic bands, first-principles optics, phonons, and EPC**: Two-centre equivariant $`H(\mathbf{R}), S(\mathbf{R})`$ with SOC, Kubo–Greenwood and Aversa–Sipe length-gauge baselines, complex Liouville collective local fields, `ExactADSupercellEngine` image-resolved force constants and block Lanczos phonons, `CoupledForceConstants` LO–TO splitting, and short-range + metal-gated polar Fröhlich electron-phonon coupling. See **[QUANTUM_BAND_AND_EPC.md](QUANTUM_BAND_AND_EPC.md)**.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Optical response pathways.** The independent-particle approximation (IPA) and the random phase approximation (RPA) give the bare and screened spectra on identical axes. In this simulated example, screening shifts the main peak to higher energy. Bound electron-hole pairs produce the narrow peaks below the continuum edge in the Bethe-Salpeter equation (BSE) spectrum. In the lower right structure, inversion symmetry cancels the electric-dipole contribution to the second harmonic.

---

## 7. Single Energy Ledger and Higher-Order Observables

All conservative physical energies sum in `_hamiltonian_energy`:

```math
E_{\mathrm{tot}}
= E_{\mathrm{PES}}
+ E_{\mathrm{QEq,local}}
+ E_{\mathrm{Coulomb/Ewald}}
+ E_{\mathrm{D4}}
+ E_{\mathrm{spin}}
+ E_{\mathrm{resp}},
```

yielding exact first- and second-order observables by automatic differentiation:

```math
\mathbf{F}_i = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{R}_i},
\quad
\boldsymbol{\sigma}^{(d)} = \frac{1}{M_d}\,\mathbf{P}_{\parallel}\,\mathrm{sym}\!\left(\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}}\right)\mathbf{P}_{\parallel},
\quad
Z^*_{i,\alpha\beta} = \frac{\partial \mu_\alpha}{\partial R_{i\beta}},
\quad
\mathbf{H}_i^{\mathrm{eff}} = -\frac{\partial E_{\mathrm{spin}}}{\partial \mathbf{S}_i},
\quad
e_{\alpha\beta\gamma} = -\frac{\partial P_\alpha}{\partial \varepsilon_{\beta\gamma}}.
```

Deterministic verification margins across all physical symmetries, conservation laws, finite differences, optical closures, and PyTorch–MLX parity are reported in [TRAINING_AND_VALIDATION.md](TRAINING_AND_VALIDATION.md) and plotted live in [physics-self-tests.png](assets/generated/physics-self-tests.png).
