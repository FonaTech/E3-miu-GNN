# Unified Optical and Nonlinear Response Kernel (`UniversalOpticalKernel`)

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

`UniversalOpticalKernel` (`_version = 12`) provides one unified, causally constrained optical engine shared by `static_em`, `linear_optics_rpa`, `exciton_bse`, and `nonlinear_shg` across 0D molecules, 1D wires, 2D sheets, and 3D crystals. Rather than training independent black-box neural regressors for static polarizability, bare independent-particle absorption (IPA), local-field RPA spectra, excitonic BSE spectra, and second-harmonic generation (SHG), the kernel constructs all five response channels from **one shared electronic prior, one retarded continuum pole bank, one positive Gram residue space, and one all-electron oscillator budget**.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Optical response pathways.** The independent-particle approximation (IPA) and the random phase approximation (RPA) give the bare and screened spectra on identical axes. In this simulated example, screening shifts the main peak to higher energy. Bound electron-hole pairs produce the narrow peaks below the continuum edge in the Bethe-Salpeter equation (BSE) spectrum. In the lower right structure, inversion symmetry cancels the electric-dipole contribution to the second harmonic.

---

## 1. Unified Pipeline Architecture

```mermaid
flowchart LR
    B["Shared O(3) BackboneState\ns, v, a, t2 + PeriodicGeometry"] --> PR["UnifiedElectronicPrior\nOrdered DFT/QP/Exciton Ladder\n+ Drude Metal Gate"]
    B --> R2["UniversalRank2Residue\nPositive Gram R_p = A sum F_ip F_ip^T"]
    B --> R3["UniversalRank3Residue\nSTF3 + Mixed + Bond Polarizability"]
    B --> ION["IonicPolarizabilityHead\nPSD Lattice Alpha_ion = L L^T"]

    PR --> PB["ScaleInvariantPoleBank\nLog-Progressive Retarded Poles"]
    PB --> CK["_causal_interband_kernel\nRetarded sqrt(z^2 - t) & UHP eta"]
    R2 --> TRK["All-Electron TRK Budget\nC / (C^8 + Tr M^8)^(1/8)"]
    TRK --> IPA["Bare IPA Spectrum A(z)"]
    CK --> IPA
    IPA --> DYS["_ipa_material_screen\nDyson A_scr = A (I + D A)^-1\n+ Modal Vertices"]
    DYS --> RPA["RPA Linear Spectrum\n+ Drude Intraband"]
    RPA -->|"omega -> 0"| STAT["Static Electronic Closure\n+ Ionic -> Relaxed Alpha"]
    ION --> STAT

    R2 --> BSE["BSE Exciton Ladder\nTransverse Congruence\n& Scissors Frames"]
    PB --> BSE

    R3 --> SHG["SHG 3-Propagator (-2z, z, z)\nKleinman Limit + E^+/-2 Moments\n+ SO(3) 5-Sector Loss"]
    PB --> SHG
```

---

## 2. Electronic Prior and Ordered Transition Ladder (`UnifiedElectronicPrior`)

`UnifiedElectronicPrior` predicts a physically ordered ladder of electronic energy scales from pooled backbone invariants while enforcing non-negative gaps and consistent metallic gating:

1. **Ordered insulating ladder**:
   - Fundamental band gap $`E_g^{\mathrm{fund}} \ge 0`$ (`fundamental_gap_pos_ev`)
   - Direct optical gap $`E_g^{\mathrm{dir}} \ge E_g^{\mathrm{fund}}`$ (`direct_gap_ev`)
   - Quasiparticle direct gap $`E_g^{\mathrm{QP}} \ge E_g^{\mathrm{dir}}`$ (`qp_direct_gap_ev`)
   - Bound excitonic onset $`E_{\mathrm{exc}} \le E_g^{\mathrm{QP}}`$ (`exciton_edge_ev`, `bse_native_edge_ev`)
2. **Dual single-particle axes (`independent_ipa`)**: When a corpus mixes scalar-relativistic (no-SOC) and spin-orbit-coupled (SOC) optical references, `UnifiedElectronicPrior` maintains a dedicated paired IPA axis (`ipa_contrast`) alongside the primary gap axis while sharing one canonical zero-gap metallic classification gate (`_shared_gap_axis`).
3. **Drude metal gate**: A calibrated metallic probability $`p_{\mathrm{metal}} = \sigma(\text{zero\_gap\_logit})`$ switches continuously between insulating threshold dispersion and finite-resolution Ohmic/Drude intraband damping along periodic directions (`optics_enable_drude=True`), with its decision threshold $`\tau^*`$ calibrated strictly on the training split (see [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md)).

---

## 3. Causal Continuum Threshold Kernel and Complex Broadening

### 3.1 Scale-Invariant Pole Bank (`ScaleInvariantPoleBank`)

The kernel replaces unconstrained free frequencies with a log-progressive pole ladder (`optics_poles`, default `16`) anchored strictly above the predicted absorption onset $`E_{\mathrm{edge}}`$. Each pole $`p`$ carries a center $`E_p`$, a smooth damping width $`\gamma_p \ge \gamma_{\mathrm{floor}}`$, and an exact zero-frequency weight $`L_p(0) = 1/(1 + \eta_p^2)`$.

### 3.2 Retarded Continuum Threshold (`_causal_interband_kernel`, `_retarded_threshold`)

Ordinary Lorentz oscillators leak unphysical $`\mathrm{Im}\,\chi(\omega) > 0`$ deep below the band gap of an insulator. `UniversalOpticalKernel` couples each pole to a retarded continuum threshold by averaging $`\sqrt{z^2 - t}`$ on the retarded branch ($`\mathrm{Im}\,z > 0, \mathrm{Im}\sqrt{\cdot} > 0`$) over squared onset energies $`t \in [E_{\mathrm{lo}}^2, E_{\mathrm{hi}}^2]`$:

```math
\overline{\sqrt{z^2 - t}}
= \frac{2}{3}\left(a + b - \frac{ab}{a + b}\right),
\qquad
a = \sqrt{z^2 - E_{\mathrm{lo}}^2},
\qquad
b = \sqrt{z^2 - E_{\mathrm{hi}}^2},
\qquad
z = \omega + i\eta_{\mathrm{obs}}.
```

This algebraic form (`_retarded_threshold`) requires no complex dtype, zero frequency padding, and suffers no subtractive cancellation far from onset. Its physical properties are exact:

- **Sharp insulating transparency ($`\eta_{\mathrm{obs}} = 0, p_{\mathrm{metal}} = 0`$)**: Below $`E_{\mathrm{lo}}`$, the threshold root is purely imaginary, contributing only a causal dispersive shift to the denominator while $`\mathrm{Im}\,K_p(\omega) \equiv 0`$. Above $`E_{\mathrm{lo}}`$, absorption opens smoothly.
- **Exact Kramers–Kronig analyticity & passivity**: Because every pole sits strictly in the lower half-plane, $`K_p(z)`$ is holomorphic throughout $`\mathrm{Im}\,z > 0`$, obeys Kramers–Kronig dispersion relations identically, and guarantees $`\mathrm{Im}\,K_p(\omega) \ge 0`$ for all $`\omega \ge 0`$.
- **Exact upper-half-plane (UHP) instrument broadening (`_linear_observation_views`)**: When reference DFT spectra carry a known finite Lorentzian smearing $`\eta_{\mathrm{obs}} \ge 10^{-5}\;\mathrm{eV}`$, the kernel evaluates the exact analytic continuation at $`z = \omega + i\eta_{\mathrm{obs}}`$ without mutating the material's intrinsic DC static limit or physical lifetime parameters.

---

## 4. Positive Gram Residues, Dyson Local-Field Screening, and TRK Oscillator Budget

### 4.1 Positive Semidefinite Rank-2 Residues (`UniversalRank2Residue`)

For every atom $`i`$ and pole $`p`$, `UniversalRank2Residue` constructs a symmetric covariant factor

```math
\mathbf{F}_{ip}
= a_{ip}\,\mathbf{I}
+ b_{ip}\,\mathbf{P}_{\perp}
+ \frac{1}{4}\sum_{h,k} w_{iph}\, t^{(2)}_{ihk}\,\mathbf{B}_k^{(2)},
\qquad
\mathbf{R}_p = A_{\mathrm{global}} \sum_i \mathbf{F}_{ip}\,\mathbf{F}_{ip}^{\mathsf{T}},
```

where $`\mathbf{P}_{\perp}`$ is the `PeriodicGeometry` out-of-plane projector and $`\mathbf{B}_k^{(2)}`$ is the 5-component traceless symmetric $`L=2`$ basis. Every residue $`\mathbf{R}_p \succeq 0`$ is structurally positive semidefinite and O(3)-covariant. When `linear_normalize_multipoles=True`, `_optical_local_frame` normalizes backbone vector/quadrupole amplitudes before contraction so residues remain well-conditioned across arbitrary chemical bonding environments.

### 4.2 All-Electron Thomas–Reiche–Kuhn (f-Sum) Oscillator Budget (`_oscillator_factor`, `_electron_capacity`)

When `ModelConfig.optical_sum_budget=True`, the kernel enforces the non-relativistic Thomas–Reiche–Kuhn (TRK) all-electron spectral-weight upper bound in extensive cell units ($`\mathrm{eV}^2\,\mathrm{\AA}^3`$):

```math
C_{\mathrm{TRK}} = N_e \frac{e^2 \hbar^2}{m_e},
\qquad
N_e = \max\!\left(\sum_i Z_i - Q_{\mathrm{tot}},\, 0\right).
```

Given the total raw second spectral moment tensor $`\mathbf{M} \succeq 0`$ summed across poles and carrier terms, the smooth $`L_8`$ envelope scales every amplitude uniformly by:

```math
f(\mathbf{M})
= \frac{C_{\mathrm{TRK}}}{\left(C_{\mathrm{TRK}}^8 + \mathrm{Tr}(\mathbf{M}^8)\right)^{1/8}}.
```

Because $`\mathrm{Tr}(\mathbf{M}^8) \ge \lambda_{\max}(\mathbf{M})^8`$, every directional eigenvalue of the scaled oscillator strength strictly satisfies $`f(\mathbf{M})\,\lambda_{\max}(\mathbf{M}) < C_{\mathrm{TRK}}`$ while remaining $`C^\infty`$-smooth, O(3)-invariant, supercell-replication invariant, and completely free of eigenvector derivatives at degenerate eigenvalues.

### 4.3 Paired Bare-IPA to Local-Field Dyson Screening (`_ipa_material_field`, `_ipa_modal_vertices`, `_ipa_material_screen`)

For one electronic Hamiltonian, bare independent-particle susceptibility $`\mathbf{A}(z)`$ and RPA local-field-screened susceptibility $`\mathbf{A}_{\mathrm{scr}}(z)`$ are not unrelated spectra: eliminating microscopic Hartree local fields yields a retarded Dyson equation driven by a positive semidefinite frequency-independent inverse-polarizability kernel $`\mathbf{D} \succeq 0`$:

```math
\mathbf{A}_{\mathrm{scr}}(z)
= \mathbf{A}(z)\,\left(\mathbf{I} + \mathbf{D}\,\mathbf{A}(z)\right)^{-1}.
```

With optional mode-resolved charge vertices (`ipa_modal_screening=True`, `_ipa_modal_vertices`), introducing projected charge couplings $`(1 + u_p)`$ produces mixed and charge susceptibilities $`\mathbf{L} = \mathbf{A} + \mathbf{C}`$ and $`\mathbf{M} = \mathbf{A} + 2\mathbf{C} + \mathbf{G}`$, yielding the Schur-form retarded Dyson screen:

```math
\mathbf{A}_{\mathrm{scr}}(z)
= \mathbf{A}(z) - \mathbf{L}(z)\,\left(\mathbf{I} + \mathbf{D}\,\mathbf{M}(z)\right)^{-1}\mathbf{D}\,\mathbf{L}(z),
```

evaluated in an algebraically cancellation-free rearrangement (`_ipa_material_screen`). Crucially:

1. Screening is executed in the **extensive** cell frame before dimensional projection (`project_spectrum`), so parallel supercell replication scales $`\mathbf{D} \propto 1/N`$ with zero dependence on vacuum height or frequency mesh.
2. It preserves exact reciprocity ($`\mathbf{A}_{\mathrm{scr}} = \mathbf{A}_{\mathrm{scr}}^{\mathsf{T}}`$ without conjugation that would erase absorption), passivity, leading $`1/z^2`$ high-frequency moment, and the static Loewner ordering $`\mathbf{A}_{\mathrm{scr}}(0) \preceq \mathbf{A}(0)`$.

### 4.4 Excess Sub-Gap Interband Absorption Loss (`_subgap_interband_absorption_loss`)

To prevent spurious oscillator weight from leaking below the insulating onset $`E_{\mathrm{edge}}`$ without fighting the legitimate finite-broadening tail present in DFT reference spectra, the kernel evaluates a detached trapezoidal quadrature weighted by a smooth sub-gap gate $`s(\omega) = \sigma\!\left((E_{\mathrm{edge}} - \delta_m - \omega)/\delta_w\right)`$:

```math
\mathcal{L}_{\mathrm{subgap}}
= \frac{1}{\mathcal{N}_d} \int_0^{E_{\mathrm{edge}}} s(\omega)
\left[\mathrm{Im}\,\mathrm{Tr}\,\chi_{\mathrm{inter}}(\omega)
- \mathrm{Im}\,\mathrm{Tr}\,\chi_{\mathrm{obs}}(\omega)\right]_+ \, d\omega,
```

with explicit 3D $`\boldsymbol{\varepsilon} - \mathbf{I}`$ normalization and O(3)-invariant trace evaluation.

![Causal continuum threshold kernel, Dyson local-field screening, TRK budget, and sub-gap excess window](assets/generated/optical-causal-kernel-and-dyson.png)

---

## 5. Exciton BSE Ladder and Rigid-Scissors Reference Frames (`ExcitonBSESocket`)

Bound electron-hole excitations redistribute oscillator strength below the quasiparticle continuum onset without creating net oscillator strength out of nowhere. `ExcitonBSESocket` reweights the shared positive rank-2 Gram residues through a strictly positive-definite transverse congruence transform $`(\mathbf{I} + \mathbf{T})\,\mathbf{R}_p\,(\mathbf{I} + \mathbf{T})^{\mathsf{T}}`$ (with singular values bounded in $`[1/3, 5/3]`$ so the bypass is numerically exact even in mixed precision) evaluated on independent excitonic poles below $`E_g^{\mathrm{QP}}`$.

- **Rigid-scissors alignment (`bse_resonant_reference`)**: Supports explicit alignment frames (`kernel`, `direct`, `ipa`) and optional resonant broadening (`bse_resonant_eta_ev`) so excitonic binding energies (`w_exciton_binding`) remain physically anchored to the underlying quasiparticle gap.
- **Dynamic BSE quadrature grid**: Adapts the evaluated photon grid per material to span the excitonic peak window rather than wasting resolution deep inside wide band gaps.

---

## 6. Second-Harmonic Generation (`UniversalRank3Residue` & `NonlinearSHGSocket`)

Second-harmonic generation $`\chi^{(2)}_{ijk}(-2\omega; \omega, \omega)`$ is a third-rank polar tensor symmetric in its two incoming photon indices ($`j \leftrightarrow k`$) that **must vanish identically under spatial inversion** ($`\mathbf{r} \mapsto -\mathbf{r}`$).

### 6.1 Parity-Odd Tensor Basis & Exchange-Odd Bond Polarizability (`_shg_bond_response`)

`UniversalRank3Residue` (`_version = 4` with `shg_bond_response=True`, `_version = 3` otherwise) builds two explicitly parity-odd channels per pole:

- **Channel 0 (fully symmetric $`\mathrm{Sym}^3`$ Kleinman sector)**: Contracts the last-shell odd rank-3 bond density $`\sum_{j \in \mathcal{N}(i)} f_c(r_{ij})\,\hat{\mathbf{u}}_{ij}^{\otimes 3}`$ onto the 7-component symmetric traceless $`L=3`$ (`STF3`) basis plus radial/site multiplets, independent polar traces, and (when `shg_bond_response=True`) the **invariant exchange-odd bond polarizability** `_shg_bond_response`. Reversing any directed bond $`i \to j`$ flips both its chemical shell-pair coefficient and its odd spatial basis ($`\hat{\mathbf{u}}_{ij}^{\otimes 3}, \hat{\mathbf{u}}_{ij}`$), whereas inverting the crystal flips only the spatial basis; hence every centrosymmetric structure yields **machine-zero $`\chi^{(2)} = 0`$**.
- **Channel 1 (dispersive mixed-symmetry sector)**: Constructs the $`jk`$-symmetric minus totally symmetric remainder from equivariant vector–quadrupole contractions ($`\mathbf{v}_i \otimes \mathbf{T}_i^{(2)}`$ with optional `_optical_local_frame` normalization via `shg_normalize_multipoles=True`).

### 6.2 Retarded Three-Propagator Dispersion, Static Kleinman Limit & Virtual Moments (`_shg_frequency_products`)

Evaluating SHG at complex frequency $`(-2z, z, z)`$ with $`z = \omega + i\eta`$ (so the outgoing second-harmonic leg sees $`2\eta`$ while incoming legs see $`\eta`$), the kernel forms retarded three-propagator products combining $`K_p(2z)`$ and virtual incoming sums $`J(z) = \sum_p w_p K_p(z)/\mathrm{DC}_p`$:

```math
W_{\mathrm{sym},p}(z) = \frac{\mathrm{DC}_p^2}{3}\left(A_p(z) + 2 B_p(z)\right),
\qquad
W_{\mathrm{mix},p}(z) = \mathrm{DC}_p\left(A_p(z) - B_p(z)\right),
```

where $`A_p(z) = K_p(2z)\, J(z)^2`$ and $`B_p(z) = K_p(z)\, J(z)\, J(2z)`$. At $`\omega \to 0`$ (lossless static limit), $`A_p(0) = B_p(0)`$, so $`W_{\mathrm{mix},p}(0) \equiv 0`$ **identically**, enforcing exact static Kleinman full-permutation symmetry ($`\chi^{(2)}_{ijk}(0) = \chi^{(2)}_{jik}(0) = \chi^{(2)}_{kji}(0)`$).

When `shg_virtual_moments=True`, the kernel augments the primary virtual measure with normalized $`E^{-2}`$ (static-weighted) and $`E^{+2}`$ (high-energy-weighted) spectral moments after subtracting the primary path, enriching two-photon dispersion without disturbing the static Kleinman limit.

### 6.3 Orthogonal $\mathrm{SO}(3)$ 5-Sector Irreducible Loss (`_shg_sector_basis`, `shg_irrep_loss`)

In 27-dimensional Cartesian tensor space, `_shg_sector_basis` constructs an exact orthogonal change of basis decomposing any rank-3 tensor into five mutually orthogonal $\mathrm{SO}(3)$-invariant subspaces:

| Sector | Dimension | Symmetry Content | Physical Role |
| --- | ---: | --- | --- |
| 1. `Sym³ V` | 3 | Vector trace inside $`\mathrm{Sym}^3(\mathbb{R}^3)`$ | Kleinman-allowed polar dipole trace |
| 2. `STF3` | 7 | Symmetric traceless $`L = 3`$ octupole | Kleinman-allowed pure octupolar SHG (e.g., $`D_{3h}`$ monolayers) |
| 3. `Mix V` | 3 | Vector trace inside mixed $`jk`$-symmetric remainder | Dispersive-only ($`=0`$ at $`\omega \to 0`$) |
| 4. `Mix L2` | 5 | Traceless rank-2 inside mixed $`jk`$-symmetric remainder | Dispersive-only ($`=0`$ at $`\omega \to 0`$) |
| 5. `jk-odd` | 9 | Antisymmetric in incoming legs $`(j, k)`$ | Strictly forbidden ($`=0`$ identically; isolates inconsistent raw labels) |

Enabling `TrainConfig.shg_irrep_loss=True` evaluates spectral loss directly inside this orthogonal 5-sector basis, guaranteeing rotational invariance of the training objective while separating static-allowed Kleinman channels from purely dispersive channels.

![Retarded SHG dispersion, exact inversion selection, and SO(3) 5-sector Parseval decomposition](assets/generated/shg-bond-and-sectors.png)

---

## 7. Static Electronic & Ionic Closure (`StaticEMSocket`, `IonicPolarizabilityHead`)

At zero photon frequency ($`\omega \to 0`$), the kernel enforces exact **static-optical closure** (`_close_static`, `static_em_closure_mode`):

```math
\boldsymbol{\alpha}_{\infty}^{\mathrm{red}}
= \lim_{\omega \to 0} \mathrm{Re}\,\boldsymbol{\chi}^{\mathrm{RPA, red}}(\omega),
\qquad
\boldsymbol{\alpha}_{\mathrm{relaxed}}^{\mathrm{red}}
= \boldsymbol{\alpha}_{\infty}^{\mathrm{red}} + \boldsymbol{\alpha}_{\mathrm{ionic}}^{\mathrm{red}},
```

where `IonicPolarizabilityHead` predicts the lattice (ionic) polarizability through the same positive-semidefinite Gram form $`\mathbf{L}\mathbf{L}^{\mathsf{T}}`$ (`ionic_closure`, `ionic_soft_thz2`, `w_ionic_dielectric`, `w_ionic_anchor`, `w_relaxed_dielectric`), anchored to Born effective charges and harmonic lattice stiffness whenever second-derivative curvature probes are active.

---

## 8. Optical Training Objectives & Configuration Reference

| Flag (`ModelConfig` / `TrainConfig`) | Default | Scope / Effect |
| --- | --- | --- |
| `optics_poles` | `16` | Number of log-progressive continuum poles in `ScaleInvariantPoleBank` |
| `optics_enable_drude` | `True` | Adds finite-resolution Drude intraband response gated by `p_metal` |
| `independent_ipa` / `learn_ipa_response` | `None` / `False` | Dual SOC/no-SOC gap axis and paired bare-IPA vs Dyson-screened RPA |
| `ipa_modal_screening` | `False` | Mode-resolved charge vertices ($`\mathbf{L}, \mathbf{M}`$) inside `_ipa_material_screen` |
| `optical_sum_budget` | `False` | Enforces smooth $`L_8`$ all-electron TRK f-sum oscillator upper envelope |
| `shg_bond_response` | `False` | Adds exchange-odd chemical-shell bond polarizability to `UniversalRank3Residue` |
| `shg_virtual_moments` | `False` | Adds $`E^{\pm 2}`$ virtual-state spectral moments to retarded SHG dispersion |
| `linear_normalize_multipoles` / `shg_normalize_multipoles` | `False` | Enables `_optical_local_frame` multipole amplitude normalization |
| `shg_irrep_loss` | `False` | Computes SHG spectral loss in the orthogonal $\mathrm{SO}(3)$ 5-sector basis |
| `w_ipa`, `w_rpa`, `w_bse`, `w_shg`, `w_alpha_static` | `0.0` | Target loss weights for bare IPA, RPA, BSE, SHG, and static reduced $`\alpha`$ |
| `w_gap_pos`, `w_zero_gap`, `w_optical_onset_consistency` | `0.6`, `0.8`, `0.2` | Prior gap regression, metallic classification, and sub-gap excess onset loss |
| `enable_optical_phys_window` | `False` | Activates physics-window spectral weighting (`w_win_rpa_edge`, `w_win_bse_exc`, `w_win_shg_2p`, etc.) |
| `optical_sample_loss_cap` | `20.0` | Per-sample robust loss cap preventing outlier DFT spectra from destabilizing gradients |
