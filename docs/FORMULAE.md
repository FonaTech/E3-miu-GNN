# Mathematical Formulae and Source Mapping

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This reference collects the complete mathematical formulation of `E3-miu-GNN` (Formulas 1–32), preserving the original core equations (Formulas 1–19a) and extending them across all Socket-v6 0D–3D mechanics, unified optical/nonlinear kernels, electronic band/EPC solvers, and multi-source calibration primitives in `E3_miu_GNN.py` (87,856-line runtime kernel; companion test suite in `tests/test_kernel_regression.py`).

Every formula below maps directly to its live code implementation and is verified by deterministic Float64 and PyTorch–MLX parity self-checks.

---

## Formula Map

| Formula | Physical Quantity / Mechanism | Primary Implementation in `E3_miu_GNN.py` |
| --- | --- | --- |
| 1–2 | O(3) irreducible channels, parity-split edge updates & $`C^2`$ cutoff | `UniversalL1Potential`, `EquivariantEdgeReadout` |
| 3–4 | Short-range PES energy & conservative forces | `PESCoreSocket`, `_hamiltonian_energy` |
| 5–6 | Conservative 3D/2D/1D stresses & strain virials | `PeriodicGeometry.project_stress`, `MixedGranularityE3GNN.forward` |
| 7–8 | Born–Oppenheimer finite-field energy expansion & dipole/polarizability | `StaticEMSocket`, `_permanent_field_energy`, `_induced_energy` |
| 9 | Atomic & static electronic Gram polarizability $`\mathbf{L}\mathbf{L}^{\mathsf{T}}`$ | `StaticEMSocket._gram`, `UniversalRank2Residue` |
| 10–11 | Total dipole & Born effective charges $`Z^*_{i,\alpha\beta}`$ | `MixedGranularityE3GNN.forward` |
| 12 | Dimension-complete QEq (0D Gaussian, 1D wire, 2D `ew3dc`, 3D Ewald) | `ElectrostaticsQEqSocket`, `_gaussian_open_green`, `_wire_ewald` |
| 13 | Exact Helmert neutral-basis constraint elimination | `ElectrostaticsQEqSocket.qeq` |
| 14 | Thole-damped self-consistent induced polarization (DEQ) | `PolarizationDEQ` symmetric transformed solve |
| 15 | Charge-dependent molecular & periodic DFT-D4 dispersion | `D4DispersionSocket`, `_periodic_d4_energy` |
| 16a–b | Spin-pair readout & time-reversal-even spin Hamiltonian ($`J, D_i, \mathrm{DMI}`$) | `SpinHamiltonianSocket` |
| 17–18 | Parity-safe FiLM feedback & label-aware activity masks | `UniversalL1Potential`, `MixedGranularityE3GNN.forward` |
| 19–19a | Mask-aware multi-target loss & legacy `WALoss` alignment | `_train_dual_layer_impl`, `WavefunctionHamiltonianHead` |
| **20** | **0D–3D `PeriodicGeometry` canonical measure & vacuum-invariant projection** | `PeriodicGeometry.measure`, `UniversalOpticalKernel.project` |
| **21** | **Intensive per-atom charge conditioning ($`Q/N`$) & supercell invariance** | `UniversalL1Potential` (`condition_charge`, `charge_head`) |
| **22** | **Hierarchical empirical-Bayes multi-reference energy offset alignment** | `_solve_reference_offset_table`, `reference_energy_delta` |
| **23** | **Elastic Mandel PSD guard & internal-ion Schur-complement relaxation** | `ElasticMechanicsSocket`, `_strain_consistency_self_checks` |
| **24** | **Retarded continuum threshold kernel & UHP complex broadening ($`z = \omega + i\eta`$)** | `_retarded_threshold`, `_causal_interband_kernel` |
| **25** | **All-electron TRK (f-sum) smooth $`L_8`$ oscillator budget envelope** | `_electron_capacity`, `_oscillator_factor` |
| **26** | **Paired bare-IPA to Dyson local-field screening & modal charge vertices** | `_ipa_material_field`, `_ipa_modal_vertices`, `_ipa_material_screen` |
| **27** | **Detached tail-subtracted sub-gap interband absorption penalty** | `_subgap_interband_absorption_loss` |
| **28** | **BSE transverse congruence reweighting & rigid-scissors alignment** | `ExcitonBSESocket`, `_bse_residues` |
| **29a–c** | **Retarded SHG $(-2z,z,z)$, exact static Kleinman, exchange-odd bond response & SO(3) 5-sector basis** | `UniversalRank3Residue`, `_shg_bond_response`, `_shg_frequency_products`, `_shg_sector_basis` |
| **30** | **Static-optical ($`\omega \to 0`$) & ionic/relaxed polarizability closure** | `_close_static`, `IonicPolarizabilityHead` |
| **31a–c** | **Two-centre real-space $`H(\mathbf{R}), S(\mathbf{R})`$, Bloch pencil, Kubo–Greenwood & Aversa–Sipe** | `BandHamiltonianSocket`, `BandOpticalBaselineSolver`, `CollectiveOpticalResidues` |
| **32a–b** | **Exact-AD supercell dynamical matrix & metal-gated polar Fröhlich EPC** | `ExactADSupercellEngine`, `CoupledForceConstants`, `ElectronPhononSocket` |

---

## Core Architecture & Stage-1 Energy Formulations (Formulas 1–19a)

### Formulas 1–2: O(3) Equivariant Channels and Parity-Split Bond Readout

Every atom $`i`$ carries parity-resolved irreducible representations $`(\mathbf{s}_i, \mathbf{v}_i, \mathbf{a}_i, \mathbf{T}_i^{(2)}, \mathbf{T}_i^{(3)})`$. Radial envelopes use a smooth $`C^2`$ cutoff $`f_c(r)`$ vanishing with zero first and second derivatives at $`r_{\max}`$. Update gates depend solely on parity-even and time-reversal-even invariants ($`\|\mathbf{v}_i\|^2, \|\mathbf{a}_i\|^2, \|\mathbf{T}_i^{(2)}\|_F^2`$). After the final interaction layer, `EquivariantEdgeReadout` constructs symmetric and antisymmetric bond channels under directed-edge reversal $`(i \to j) \leftrightarrow (j \to i)`$ so two-centre Hamiltonians, exchange-odd DMI, and bond-resolved SHG share one backbone pass.

### Formulas 3–6: Unified Total Energy, Forces, and Dimensional Stresses

All conservative Stage-1 energy contributions combine inside `_hamiltonian_energy`:

```math
E_{\mathrm{tot}}
= E_{\mathrm{PES}}
+ E_{\mathrm{QEq,local}}
+ E_{\mathrm{Coulomb/Ewald}}
+ E_{\mathrm{D4}}
+ E_{\mathrm{spin}}
+ E_{\mathrm{resp}},
```

```math
E_{\mathrm{PES}}
= \sum_i \left[E_{z_i}^{(0)} + \Delta E_{s, z_i} + f_E(\mathbf{s}_i)\right],
\qquad
\mathbf{F}_i = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{R}_i},
```

```math
\boldsymbol{\sigma}^{(d)}
= \frac{c_d}{M_d}\,\mathbf{P}_{\parallel}\,
\mathrm{sym}\!\left(\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}}\right)\mathbf{P}_{\parallel},
```

where $`(M_d, c_d)`$ equals $`(V, 1)`$ for 3D Cauchy stress (`stress`, $`\mathrm{eV/\AA}^3`$), $`(A, 16.02176634)`$ for 2D sheet stress (`stress_sheet`, $`\mathrm{N/m}`$), and $`(L, 1)`$ for 1D wire tension (`stress_wire`, $`\mathrm{eV/\AA}`$).

### Formulas 7–11: Field-Response Expansion, Gram Polarizability, Dipole, and BEC

Retaining second order in a static electric field $`\boldsymbol{\mathcal{E}}`$ yields:

```math
E(\mathbf{R}, \boldsymbol{\mathcal{E}})
= E_{\mathrm{PES}}(\mathbf{R})
- \boldsymbol{\mu}^{(0)}(\mathbf{R})\cdot\boldsymbol{\mathcal{E}}
- \frac{1}{2}\boldsymbol{\mathcal{E}}^{\mathsf{T}}\boldsymbol{\alpha}(\mathbf{R})\boldsymbol{\mathcal{E}}
+ \mathcal{O}\!\left(\|\boldsymbol{\mathcal{E}}\|^3\right).
```

`StaticEMSocket` constructs positive-semidefinite static electronic polarizability via Gram factorization (mirroring `UniversalRank2Residue`):

```math
\mathbf{L}_i = a_i\,\mathbf{I} + b_i\,\mathbf{P}_{\perp} + c_i\,\mathbf{T}_i^{(2)},
\qquad
\boldsymbol{\alpha}_i = \mathbf{L}_i \mathbf{L}_i^{\mathsf{T}} \succeq 0,
\qquad
\boldsymbol{\alpha} = \sum_i \boldsymbol{\alpha}_i.
```

The total dipole and conservative Born effective charge tensor are:

```math
\boldsymbol{\mu}
= \sum_i \boldsymbol{\mu}_i^{\mathrm{perm}}
+ \sum_i q_i(\mathbf{R}_i - \mathbf{R}_c)
+ \sum_i \mathbf{p}_i^{\mathrm{ind}},
\qquad
Z^*_{i,\alpha\beta} = \frac{\partial \mu_\alpha}{\partial R_{i\beta}}.
```

### Formulas 12–13: Dimension-Complete QEq and Analytic Helmert Elimination

For each graph, QEq minimizes

```math
E_{\mathrm{QEq}}(\mathbf{q})
= \boldsymbol{\chi}^{\mathsf{T}}\mathbf{q}
+ \frac{1}{2}\mathbf{q}^{\mathsf{T}}\mathbf{H}\mathbf{q}
+ \boldsymbol{\phi}_{\mathrm{ext}}^{\mathsf{T}}\mathbf{q},
\qquad
\mathbf{H} = \mathrm{diag}(\boldsymbol{\eta}) + \mathbf{K}^{(d)},
\qquad
\mathbf{1}^{\mathsf{T}}\mathbf{q} = Q_{\mathrm{tot}}.
```

With an analytic orthonormal Helmert neutral basis $`\mathbf{B}`$ ($`\mathbf{1}^{\mathsf{T}}\mathbf{B} = \mathbf{0}, \mathbf{B}^{\mathsf{T}}\mathbf{B} = \mathbf{I}`$) and particular solution $`\mathbf{q}_0 = (Q_{\mathrm{tot}}/N)\mathbf{1}`$, the constrained problem reduces to an unconstrained positive-definite linear solve:

```math
\mathbf{q}^* = \mathbf{q}_0 + \mathbf{B}\mathbf{z}^*,
\qquad
\left(\mathbf{B}^{\mathsf{T}}\mathbf{H}\mathbf{B}\right)\mathbf{z}^*
= -\mathbf{B}^{\mathsf{T}}\left(\mathbf{H}\mathbf{q}_0 + \boldsymbol{\chi} + \boldsymbol{\phi}_{\mathrm{ext}}\right).
```

The Coulomb kernel $`\mathbf{K}^{(d)}`$ selects open softened Gaussian (`0D`), 1D wire Ewald (`1D`), 3D Ewald + Yeh–Berkowitz slab correction `ew3dc` (`2D`), or 3D Gaussian Ewald/PME (`3D`).

### Formula 14: Thole-Damped Equilibrium Polarization (DEQ)

With Thole damping $`u_{ij} = r_{ij}/(\alpha_i \alpha_j)^{1/6}`$, $`f_3 = 1 - e^{-a u_{ij}^3}`$, $`f_5 = 1 - (1 + a u_{ij}^3)e^{-a u_{ij}^3}`$, and dipole-dipole tensor $`\mathbf{T}_{ij} = \frac{k_e}{r_{ij}^3}(3 f_5 \hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}^{\mathsf{T}} - f_3 \mathbf{I})`$, the fixed point $`\mathbf{p} = \mathbf{A}(\mathbf{E}_{\mathrm{drv}} + \mathbf{T}\mathbf{p})`$ is solved directly in symmetric form:

```math
\left(\mathbf{I} - \mathbf{A}^{1/2}\mathbf{T}\mathbf{A}^{1/2}\right)\mathbf{x}
= \mathbf{A}^{1/2}\mathbf{E}_{\mathrm{drv}},
\qquad
\mathbf{p} = \mathbf{A}^{1/2}\mathbf{x}.
```

### Formula 15: Molecular and Periodic DFT-D4 Dispersion

Two-body charge-dependent London dispersion uses QEq charges $`q_i^*`$ for both molecular (`tad-dftd4`) and periodic lattice sums (`_periodic_d4_energy`):

```math
E_{\mathrm{D4}}^{(2)}
= -\frac{1}{2}\sum_{A, B, \mathbf{R}}' \sum_{n \in \{6, 8\}}
s_n \frac{C_n^{AB}(q_A^*, q_B^*)}{R_{AB,\mathbf{R}}^n + \left(a_1 R_0^{AB} + a_2\right)^n}.
```

### Formulas 16a–b: Spin-Pair Readout and Time-Reversal-Even Spin Hamiltonian

```math
E_{\mathrm{spin}}
= -\sum_{i < j} J_{ij}\,\mathbf{S}_i\cdot\mathbf{S}_j
+ \sum_i \mathbf{S}_i^{\mathsf{T}}\mathbf{D}_i\mathbf{S}_i
+ \sum_{i < j} \mathbf{D}_{ij}^{\mathrm{DMI}}\cdot\left(\mathbf{S}_i \times \mathbf{S}_j\right),
\qquad
\mathbf{H}_i^{\mathrm{eff}} = -\frac{\partial E_{\mathrm{spin}}}{\partial \mathbf{S}_i},
```

where $`\mathbf{D}_i`$ is symmetric traceless and $`\mathbf{D}_{ij}^{\mathrm{DMI}} = -\mathbf{D}_{ji}^{\mathrm{DMI}}`$ is an exchange-odd axial vector.

### Formulas 17–18: Bounded FiLM Coupling and Activity Masks

From the TR-even condition vector $`\mathbf{c}_i = [\tanh(q_i), \tanh(\phi_i/10), \|\mathbf{S}_i\|^2, \mathrm{mean}_{j\in\mathcal{N}(i)}(\mathbf{S}_i\cdot\mathbf{S}_j)]`$, bounded modulation acts on scalars and strictly multiplicatively on tensors:

```math
\mathbf{s}_i \leftarrow \left[1 + 0.25\tanh\boldsymbol{\gamma}_i^{(s)}\right]\odot\mathbf{s}_i + \boldsymbol{\beta}_i^{(s)},
\qquad
\mathbf{X}_i^{(L)} \leftarrow \left[1 + 0.25\tanh\boldsymbol{\gamma}_i^{(L)}\right]\odot\mathbf{X}_i^{(L)},
```

gated by per-graph mechanism activity masks $`a_g^{(m)} \in \{0, 1\}`$.

### Formulas 19 & 19a: Mask-Aware Objective, Weight-Independent Score, and Legacy `WALoss`

```math
\mathcal{L}_{\mathrm{total}}
= \sum_{t \in \mathcal{T}_{\mathrm{active}}} w_t\,\mathcal{L}_t\!\left(\widehat{\mathbf{y}}_t, \mathbf{y}_t; \mathbf{m}_t\right),
\qquad
S_{\mathrm{val}}
= \frac{1}{|\mathcal{T}_{\mathrm{active}}|}
\sum_{t \in \mathcal{T}_{\mathrm{active}}} \frac{\mathrm{MAE}_t}{s_t},
```

with characteristic scales $`s_t`$ fixed in `VALIDATION_MAE_SCALES`. When `legacy_wf_head=True`, `WALoss` aligns predicted $`\widehat{H}_g`$ inside the fixed reference eigenframe $`U_g^*`$ via $`\widetilde{H}_g = (U_g^*)^\dagger \widehat{H}_g U_g^*`$ with independently normalized diagonal and strict-upper-triangle errors.

---

## Socket-v6 Extensions: 0D–3D Mechanics, Optics, Quantum Bands, EPC & Calibration (Formulas 20–32)

### Formula 20: Canonical 0D–3D Dimensional Measure and Reduced Projection

Given an extensive cell-level rank-2 susceptibility or polarizability $`\boldsymbol{\alpha}_{\mathrm{cell}}`$ (in $`\mathrm{\AA}^3`$), `UniversalOpticalKernel.project` maps it uniquely to the canonical measure of periodic rank $`d`$:

```math
\boldsymbol{\alpha}_{\mathrm{red}}^{(d)}
= \frac{c_{\mathrm{opt}, d}}{M_d}\,\boldsymbol{\alpha}_{\mathrm{cell}},
\qquad
M_d =
\begin{cases}
1, & d = 0\text{ (molecule, }\mathrm{\AA}^3\text{)}\\
L, & d = 1\text{ (wire, }\mathrm{\AA}^2\text{)}\\
A = \|\mathbf{a}_1 \times \mathbf{a}_2\|, & d = 2\text{ (sheet, }\mathrm{\AA}\text{)}\\
V = |\det\mathbf{C}|, & d = 3\text{ (bulk, dimensionless }\boldsymbol{\varepsilon} - \mathbf{I}\text{)}
\end{cases}
```

### Formula 21: Intensive Charge Conditioning ($`Q/N`$)

For a structure of $`N_g`$ atoms and net charge $`Q_g`$, the initial scalar embedding receives an intensive additive shift:

```math
\mathbf{s}_i^{(0)}
= \mathbf{e}(Z_i) + \mathbf{W}_q\,\left(\frac{Q_g}{N_g}\right),
```

initialized with $`\mathbf{W}_q = \mathbf{0}`$, guaranteeing $`\mathbf{s}_i^{(0)}(K\text{-supercell}, K Q_g) \equiv \mathbf{s}_i^{(0)}(1\text{-cell}, Q_g)`$.

### Formula 22: Hierarchical Empirical-Bayes Multi-Reference Offset Alignment

Given global atomic energies $`E_Z^{(0)}`$ and per-source training stoichiometry Gram matrices $`\mathbf{N}_s = \sum_{g \in s}\mathbf{c}_g\mathbf{c}_g^{\mathsf{T}}`$ with source mean per-atom residual $`\bar{\delta}_s`$:

```math
\left(\mathbf{N}_s + \lambda_s \mathbf{I}\right)\left(\boldsymbol{\Delta}_s - \bar{\delta}_s\mathbf{1}\right)
= \mathbf{r}_s - \mathbf{N}_s\left(\bar{\delta}_s\mathbf{1}\right),
\qquad
\Delta E_{s, Z} =
\begin{cases}
(\boldsymbol{\Delta}_s)_Z, & Z \text{ observed in source } s\\
\bar{\delta}_s\;(\text{\texttt{\_\_default\_shift\_\_}}), & Z \text{ unseen in source } s.
\end{cases}
```

### Formula 23: Elastic Mandel PSD Floor and Internal-Ion Schur Relaxation

Let $`\mathbf{C}_{\mathrm{raw}} = \mathbf{Q}\mathrm{diag}(\boldsymbol{\lambda}_{\mathrm{raw}})\mathbf{Q}^{\mathsf{T}}`$ be the symmetric predicted Mandel stiffness matrix. `ElasticMechanicsSocket` enforces strict mechanical positivity via a smooth softplus eigenvalue projection $`\lambda_{\mathrm{eff}} = \mathrm{softplus}(\lambda_{\mathrm{raw}}) > 0`$. Consistent PES reference relaxation eliminates internal ionic degrees of freedom via the Schur complement:

```math
\mathbf{C}^{\mathrm{relaxed}}
= \mathbf{C}^{\mathrm{clamped}}
- \boldsymbol{\Xi}^{\mathsf{T}}\,\mathbf{H}_{\mathrm{ion}}^{+}\,\boldsymbol{\Xi},
\qquad
\mathbf{C}^{\mathrm{clamped}}_{\mu\nu}
= \frac{1}{M_d}\frac{\partial^2 E_{\mathrm{tot}}}{\partial \varepsilon_\mu\,\partial \varepsilon_\nu}.
```

### Formula 24: Retarded Continuum Threshold Kernel and UHP Broadening

Averaging the retarded square-root branch $`\sqrt{z^2 - t}`$ ($`\mathrm{Im}\,z > 0, \mathrm{Im}\sqrt{\cdot} > 0`$) over squared onset energies $`t \in [E_{\mathrm{lo}}^2, E_{\mathrm{hi}}^2]`$ yields the cancellation-free algebraic identity (`_retarded_threshold`):

```math
v(z) + i\,\delta(z)
= \frac{1}{E_{\mathrm{hi}}^2 - E_{\mathrm{lo}}^2}\int_{E_{\mathrm{lo}}^2}^{E_{\mathrm{hi}}^2} \sqrt{z^2 - t}\,dt
= \frac{2}{3}\left(a + b - \frac{ab}{a + b}\right),
\qquad
a = \sqrt{z^2 - E_{\mathrm{lo}}^2},\; b = \sqrt{z^2 - E_{\mathrm{hi}}^2},
```

where $`z = \omega + i\eta_{\mathrm{obs}}`$. Coupling pole $`p`$ (center $`E_p`$, damping $`d_p`$, metal gate $`p_{\mathrm{metal}}`$) to this retarded continuum produces:

```math
K_p(z)
= \frac{N_p}{\left[\beta_p - \frac{\omega^2 - \eta_{\mathrm{obs}}^2}{E_p^2} + d_p\left(p_{\mathrm{metal}}\eta_{\mathrm{obs}} + (1 - p_{\mathrm{metal}})\delta(z)\right)\right]
- i\left[\frac{2\omega\eta_{\mathrm{obs}}}{E_p^2} + d_p\left(p_{\mathrm{metal}}\omega + (1 - p_{\mathrm{metal}})v(z)\right)\right]}.
```

### Formula 25: All-Electron TRK (f-Sum) Smooth $`L_8`$ Oscillator Envelope

With all-electron capacity $`C_{\mathrm{TRK}} = \max(\sum_i Z_i - Q_{\mathrm{tot}}, 0)\,e^2\hbar^2 / m_e`$ and total raw second spectral moment tensor $`\mathbf{M} \succeq 0`$, `_oscillator_factor` scales all residues uniformly by:

```math
f(\mathbf{M})
= \frac{C_{\mathrm{TRK}}}{\left(C_{\mathrm{TRK}}^8 + \mathrm{Tr}(\mathbf{M}^8)\right)^{1/8}} \in (0, 1],
\qquad
f(\mathbf{M})\,\lambda_{\max}(\mathbf{M}) < C_{\mathrm{TRK}}.
```

### Formula 26: Paired Bare-IPA to Dyson Local-Field Screening and Modal Vertices

With bare cell susceptibility $`\mathbf{A}(z) = \sum_p K_p(z)\,\mathbf{R}_p`$ and positive-semidefinite local-field kernel $`\mathbf{D} \succeq 0`$ (`_ipa_material_field`), scalar Dyson screening obeys:

```math
\mathbf{A}_{\mathrm{scr}}(z) = \mathbf{A}(z)\left(\mathbf{I} + \mathbf{D}\,\mathbf{A}(z)\right)^{-1}.
```

With mode-resolved charge vertices $`(1 + u_p)`$ generating $`\mathbf{C}(z) = \sum_p u_p K_p(z)\mathbf{R}_p`$, $`\mathbf{G}(z) = \sum_p u_p^2 K_p(z)\mathbf{R}_p`$, $`\mathbf{L} = \mathbf{A} + \mathbf{C}`$, and $`\mathbf{M} = \mathbf{A} + 2\mathbf{C} + \mathbf{G}`$ (`_ipa_modal_vertices`), `_ipa_material_screen` solves:

```math
\mathbf{A}_{\mathrm{scr}}(z)
= \mathbf{A}(z) - \mathbf{L}(z)\left(\mathbf{I} + \mathbf{D}\,\mathbf{M}(z)\right)^{-1}\mathbf{D}\,\mathbf{L}(z),
\qquad
\mathbf{A}_{\mathrm{scr}}(0) \preceq \mathbf{A}(0).
```

### Formula 27: Detached Tail-Subtracted Sub-Gap Interband Excess Loss

With smooth sub-gap window $`s(\omega) = \sigma\!\left((E_{\mathrm{edge}} - \delta_m - \omega)/\delta_w\right)`$, `_subgap_interband_absorption_loss` evaluates via trapezoidal quadrature:

```math
\mathcal{L}_{\mathrm{subgap}}
= \frac{1}{\mathcal{N}_d}\int_0^{E_{\mathrm{edge}}} s(\omega)
\left[\mathrm{Im}\,\mathrm{Tr}\,\boldsymbol{\chi}_{\mathrm{inter}}(\omega)
- \mathrm{Im}\,\mathrm{Tr}\,\boldsymbol{\chi}_{\mathrm{obs}}(\omega)\right]_+ d\omega.
```

### Formula 28: Exciton BSE Transverse Congruence

`ExcitonBSESocket` reweights positive rank-2 Gram residues through a bounded congruence transform $`\mathbf{T}_p = \tanh(g_p)\mathbf{A}`$:

```math
\mathbf{R}_p^{\mathrm{BSE}}
= \left(\mathbf{I} + \mathbf{T}_p\right)\mathbf{R}_p\left(\mathbf{I} + \mathbf{T}_p\right)^{\mathsf{T}} \succeq 0.
```

### Formulas 29a–c: Retarded SHG, Exchange-Odd Bond Polarizability, and SO(3) 5-Sector Decomposition

1. **Retarded three-propagator weights (`_shg_frequency_products`)** evaluated at $`(-2z, z, z)`$ with $`A_p(z) = K_p(2z)J(z)^2`$ and $`B_p(z) = K_p(z)J(z)J(2z)`$:

```math
W_{\mathrm{sym}, p}(z) = \frac{\mathrm{DC}_p^2}{3}\left(A_p(z) + 2 B_p(z)\right),
\qquad
W_{\mathrm{mix}, p}(z) = \mathrm{DC}_p\left(A_p(z) - B_p(z)\right),
\qquad
W_{\mathrm{mix}, p}(0) \equiv 0.
```

2. **Exchange-odd bond polarizability (`_shg_bond_response`)**: Antisymmetric shell-pair bond coordinates $`\mathbf{f}_{ij} = -\mathbf{f}_{ji}`$ contract with odd bond unit-vector moments ($`\hat{\mathbf{u}}_{ij}^{\otimes 3}`$ projected onto `STF3` and dipole trace $`\hat{\mathbf{u}}_{ij}`$), guaranteeing exact cancellation under spatial inversion.
3. **Orthogonal $\mathrm{SO}(3)$ 5-sector Parseval decomposition (`_shg_sector_basis`)**: Decomposes $`\mathbb{R}^{3\times 3\times 3}`$ into five mutually orthogonal subspaces (`Sym³ V` dim 3, `STF3` dim 7, `Mix V` dim 3, `Mix L2` dim 5, `jk-odd` dim 9) satisfying:

```math
\left\|\boldsymbol{\chi}^{(2)}(\omega)\right\|_F^2
= \sum_{s=1}^{5} \left\|\mathbf{P}_s \boldsymbol{\chi}^{(2)}(\omega)\right\|_F^2.
```

### Formula 30: Static-Optical and Ionic Closure

```math
\boldsymbol{\alpha}_{\infty}^{\mathrm{red}}
= \lim_{\omega \to 0}\mathrm{Re}\,\boldsymbol{\chi}^{\mathrm{RPA, red}}(\omega),
\qquad
\boldsymbol{\alpha}_{\mathrm{relaxed}}^{\mathrm{red}}
= \boldsymbol{\alpha}_{\infty}^{\mathrm{red}} + \boldsymbol{\alpha}_{\mathrm{ionic}}^{\mathrm{red}},
\qquad
\boldsymbol{\alpha}_{\mathrm{ionic}} = \sum_i \mathbf{L}_i^{\mathrm{ion}}(\mathbf{L}_i^{\mathrm{ion}})^{\mathsf{T}} \succeq 0.
```

### Formulas 31a–c: Real-Space Band Hamiltonian, Bloch Pencil, and Microscopic Optical Baseline

```math
H(\mathbf{k})\,C_n(\mathbf{k}) = \varepsilon_n(\mathbf{k})\,S(\mathbf{k})\,C_n(\mathbf{k}),
\qquad
H(\mathbf{k}) = \sum_{\mathbf{R}} H(\mathbf{R})\,e^{i\mathbf{k}\cdot\mathbf{R}},
\qquad
S(\mathbf{k}) = \sum_{\mathbf{R}} S(\mathbf{R})\,e^{i\mathbf{k}\cdot\mathbf{R}},
```

feeding covariant velocity operators $`\hbar v_\alpha, D_\beta(\hbar v_\alpha), F_{\beta\alpha}`$, Kubo–Greenwood linear IPA spectra, Aversa–Sipe length-gauge SHG (`BandOpticalBaselineSolver`), and complex Liouville collective local-field equations (`CollectiveOpticalResidues`).

### Formulas 32a–b: Exact-AD Supercell Dynamical Matrix and Metal-Gated Polar Fröhlich EPC

```math
\left[D^{\mathrm{SR}}(\mathbf{q})\,\mathbf{u}\right]_{a\alpha}
= \frac{1}{\sqrt{m_a}}\sum_{\mathbf{T},b,\beta}
\frac{\partial^2 E_{\mathrm{central}}}{\partial R_{0a\alpha}\,\partial R_{\mathbf{T}b\beta}}
\frac{e^{i\mathbf{q}\cdot\mathbf{T}}}{\sqrt{m_b}}\,u_{b\beta},
```

```math
g_{mn\nu}(\mathbf{k}, \mathbf{q})
= g_{mn\nu}^{\mathrm{SR}}(\mathbf{k}, \mathbf{q})
+ \left(1 - p_{\mathrm{metal}}\right) g_{mn\nu}^{\mathrm{Fr\ddot{o}hlich}}\!\left(\mathbf{q}; Z^*, \boldsymbol{\alpha}_\infty^{\mathrm{red}}, d\right),
```

where $`g^{\mathrm{SR}}`$ includes the exact non-orthogonal Pulay overlap derivative $`-\frac{1}{2}(\varepsilon_m + \varepsilon_n)\,C_m^{\dagger}(\partial S/\partial u)C_n`$ computed via `ExactADSupercellEngine.compute_bloch_gS_jvp`.
