# Electronic Band Hamiltonian, First-Principles Optical Baseline, Phonons, and Electron-Phonon Coupling

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This monograph documents the quantum electronic-structure and coupled lattice-dynamics subsystem of the unified Socket-v6 `E3-miu-GNN` kernel (`BandHamiltonianSocket`, `BandOpticalBaselineSolver`, `CollectiveOpticalResidues`, `ExactADSupercellEngine`, `CoupledForceConstants`, `ElectronPhononSocket`, and `QuantumWindowEngine`).

All components operate strictly on top of the **single shared O(3)-equivariant backbone** (`BackboneState`) and its last-layer `EquivariantEdgeReadout`, eliminating any second message-passing stack while guaranteeing consistent spatial symmetry, gauge transparency, and exact automatic differentiation across PyTorch and Apple Silicon MLX.

![A pair representation supplies electronic bands and supercell phonons that meet at a scattering vertex.](assets/proposal/quantum-band-epc-supercell.png)

**Shared electronic states.** The same Bloch states determine the optical transitions and the electronic part of the scattering vertex. The normalized honeycomb example uses one reciprocal-space path for the electronic bands and phonon frequencies. The lower right sketch illustrates how mobile carriers screen the electric field of a polar vibration.

---

## 1. End-to-End Quantum Subsystem Architecture

```mermaid
flowchart LR
    B["Shared O(3) BackboneState\n+ EquivariantEdgeReadout"] --> BH["BandHamiltonianSocket\nReal-space H(R), S(R) + SOC"]
    B --> L1["UniversalL1Potential\n+ Stage-1 QEq/D4/Spin"]

    subgraph Electronic["Electronic Structure & First-Principles Optics (Stage 2)"]
        BH --> BL["Bloch Pencil\nH(k) C(k) = S(k) C(k) E(k)"]
        BL --> DIST["Band Distillation\n-> UnifiedElectronicPrior"]
        BL --> BOS["BandOpticalBaselineSolver\nKubo-Greenwood & Aversa-Sipe"]
        BOS --> COL["CollectiveOpticalResidues\nComplex Liouville RPA/Exchange"]
        COL --> OPT["UniversalOpticalKernel\nDelta / Residual Fusion"]
    end

    subgraph Lattice["Harmonic Lattice Dynamics & EPC (Stage 3)"]
        L1 --> AD["ExactADSupercellEngine\nTwo-JVP Bloch & Block Lanczos"]
        L1 --> CFC["CoupledForceConstants\nFull E_tot + QEq Hessian + LO-TO"]
        BH --> AD
        AD --> PH["Phonon Modes & Frequencies\nomega_nu(q), e_nu(q)"]
        CFC --> PH
        PH --> EPC["ElectronPhononSocket\n3-Center Short + Polar Frohlich"]
        BL --> EPC
    end

    BL --> QWE["QuantumWindowEngine\nMemory-Bounded k/q/eV Inference"]
    PH --> QWE
    EPC --> QWE
```

---

## 2. Equivariant Real-Space Band Hamiltonian (`BandHamiltonianSocket`)

Unlike the earlier fixed-dimension `WavefunctionHamiltonianHead` (retained only as a legacy option via `legacy_wf_head`), `BandHamiltonianSocket` (`socket_id = "band_hamiltonian"`, Stage 2) predicts variable-size real-space two-centre orbital blocks $`H_{i\alpha, j\beta}(\mathbf{R})`$ and optional non-orthogonal overlap blocks $`S_{i\alpha, j\beta}(\mathbf{R})`$ directly from the final node features and parity-split bond features of `BackboneState`.

### 2.1 Equivariant Block Construction and Symmetry

For every directed pair $`(i, j, \mathbf{R})`$ within `band_cutoff`, the socket constructs angular-momentum blocks between atomic orbitals $`(\ell_i, m_i)`$ and $`(\ell_j, m_j)`$ using Clebsch–Gordan / Wigner-D equivariant contractions of the backbone irreducible channels ($`s, \mathbf{v}, \mathbf{a}, \mathbf{T}^{(2)}, \mathbf{T}^{(3)}`$):

```math
H_{ij}(\mathbf{R}) = H_{ji}^{\dagger}(-\mathbf{R}),
\qquad
S_{ij}(\mathbf{R}) = S_{ji}^{\dagger}(-\mathbf{R}),
```

where Hermitian symmetry across reverse edges (`edge_rev_index`) is enforced structurally rather than penalized softly.

Key operational modes controlled by `ModelConfig`:

- **Orbital basis declaration (`orbital_basis_spec`, `orbital_basis`)**: Declares the per-element angular-momentum shell table (e.g., $`s, p, d`$ PAO or Wannier basis) and fixes the canonical spherical-harmonic ordering.
- **Orthogonal Wannier mode (`orthogonal_wannier=True`)**: Fixes $`S_{ij}(\mathbf{R}) = \delta_{ij}\delta_{\mathbf{R},\mathbf{0}} \mathbf{I}`$, turning the Bloch eigenvalue problem into a standard Hermitian diagonalization.
- **Spin-orbit coupling (`enable_soc=True`)**: Expands each orbital block into $`2 \times 2`$ spinor space with time-reversal-consistent on-site and bond spin-orbit blocks driven by axial (`a`) and polar (`v`) backbone channels.
- **Radius-consistent PAO operator tapering (`.restrict_operator`)**: When supervising on long-range pseudo-atomic-orbital (PAO) DFT reference matrices whose tail extends beyond `band_cutoff`, `.restrict_operator` applies a smooth radial taper to signed reference blocks while preserving the low-order Bloch moments within the socket's cutoff sphere.

### 2.2 Bloch Generalized Eigenproblem and Neutral Fermi Level

For any fractional wavevector $`\mathbf{k}`$ in the Brillouin zone (applicable across 1D wires, 2D sheets, and 3D crystals via `PeriodicGeometry`), Bloch summation yields:

```math
H(\mathbf{k}) = \sum_{\mathbf{R}} H(\mathbf{R})\, e^{i\mathbf{k}\cdot\mathbf{R}},
\qquad
S(\mathbf{k}) = \sum_{\mathbf{R}} S(\mathbf{R})\, e^{i\mathbf{k}\cdot\mathbf{R}},
```

```math
H(\mathbf{k})\, C_n(\mathbf{k}) = \varepsilon_n(\mathbf{k})\, S(\mathbf{k})\, C_n(\mathbf{k}),
\qquad
C_m^{\dagger}(\mathbf{k})\, S(\mathbf{k})\, C_n(\mathbf{k}) = \delta_{mn}.
```

Charge neutrality fixes the Fermi level $`\varepsilon_F`$ strictly by Brillouin-zone quadrature over the predicted band dispersion (`neutral_fermi_level`), with no label leakage from optical or band-gap targets.

### 2.3 Band Distillation and Inline Löwdin Bridge

`BandHamiltonianSocket` declares three canonical distillation targets:

- `fundamental_gap_pos_ev`
- `direct_gap_ev`
- `zero_gap_logit`

When supervised (`w_band_distillation > 0`), the band socket distills its Bloch-resolved gap and metallic state into `UnifiedElectronicPrior`, aligning the fast continuum optical prior with first-principles electronic structure. In addition, an optional frozen teacher calibration (`.fit_projected_operator`) can be fitted strictly on the electronic `TRAIN` split.

When `optical_band_inline=True`, the kernel exposes a lightweight inline Löwdin orthogonalization context (`BandInlineContext` stored on `BackboneState.band_inline`) that couples the band eigensystem directly into the optical response pipeline during training, controlled by gradual warmup and gradient-clipping safeguards (`enable_band_optical_grad`, `band_optical_grad_scale`, `band_optical_warmup_epochs`, `band_optical_ramp_epochs`, `band_optical_grad_clip`, `detach_l1_from_band_optics`).

---

## 3. First-Principles Optical Baseline & Collective Liouville Optics

To bridge machine-learned continuum optical poles (`UniversalOpticalKernel`) with explicit microscopic transitions from $`H(\mathbf{k}), S(\mathbf{k})`$, the kernel provides a complete non-energetic microscopic optical pipeline that operates identically on PyTorch and MLX.

### 3.1 Covariant Velocities, Kubo–Greenwood Linear Optics, and Aversa–Sipe SHG (`BandOpticalBaselineSolver`)

Given the Bloch eigenframe $`\{\varepsilon_n(\mathbf{k}), C_n(\mathbf{k})\}`$ and real-space position / lattice derivatives, `BandOpticalBaselineSolver.covariant_operators` constructs the gauge-covariant velocity matrix elements $`\hbar v_{\alpha,nm}(\mathbf{k})`$, covariant derivatives $`D_\beta(\hbar v_\alpha)`$, and generalized curvature/overlap operators $`F_{\beta\alpha}`$ in one unified eigenframe (preserving exact non-orthogonal Pulay overlap corrections).

1. **Linear Kubo–Greenwood IPA response (`.kubo_greenwood`)**: Evaluates the interband and intraband independent-particle polarizability per unit cell on uniform k-meshes (`optical_k_grid`, `OpticalKRule`, `OpticalCubature`, `OpticalMeshAudit`):

```math
\chi^{(1),\mathrm{IPA}}_{\alpha\beta}(z)
= \frac{e^2}{\Omega_d} \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_{n \neq m}
\frac{f_{nm}(\mathbf{k})\, r^\alpha_{nm}(\mathbf{k})\, r^\beta_{mn}(\mathbf{k})}{\varepsilon_{mn}(\mathbf{k}) - \hbar z},
\qquad
z = \omega + i\eta_{\mathrm{IPA}},
```

with exact $`0\mathrm{D}`$ finite-basis dipole evaluation via `.from_position_matrices` and exact lossless insulating static derivative verification via `.lossless_static`.

2. **Second-harmonic generation via Aversa–Sipe length gauge (`.aversa_sipe`)**: Computes both pure interband and intraband-modified length-gauge SHG contributions on the exact same k-mesh and orbital frame, guaranteeing consistent parity and static Kleinman symmetry before residual fusion (`optical_delta_mode="residual"`, `optical_mixing_rule`).

### 3.2 Frozen Transitions & Collective Local-Field Liouville Solver

For large-scale optical training without repeatedly diagonalizing $`H(\mathbf{k})`$ inside every optimization step, the kernel provides three modular transition engines:

| Class | Role | Mathematical Operation |
| --- | --- | --- |
| `FrozenOpticalTransitions` | Cached transition manifold | Stores dipole matrix elements, transition energies, and occupation differences within `optical_band_window_ev` for fast frequency-grid evaluation. |
| `ElectronHoleTransitions` | Active electron-hole pair basis | Constructs the occupied–unoccupied transition subspace `(v, c, k)` with explicit gauge-invariant transition dipoles and optional pair-span truncation (`optical_pair_model`, `optical_pair_span_ev`). |
| `CollectiveOpticalResidues` | Complex Liouville RPA / Exchange solver | Solves the insulating reciprocal-space direct-RPA / adiabatic local-field equation (Hartree plus even/odd exchange kernels) offline from photon grids to generate screened collective eigenpoles and residues reused identically by Torch and MLX. |

The microscopic baseline returns **extensive** per-cell increments (`BandOpticalBaselineSolver.forward`) and defers dimensional projection ($`1, L, A, V`$) to a single canonical point inside `UniversalOpticalKernel` so 0D–3D units are never double-projected.

---

## 4. Exact-AD Supercell Phonons and Coupled Force Constants

Phonons and second-order lattice responses are obtained directly by differentiating the conservative energy surface without any uncoupled auxiliary Hessian head.

### 4.1 Image-Resolved Short-Range Engine (`ExactADSupercellEngine`)

`ExactADSupercellEngine` operates on a single geometry and parameter snapshot to construct exact harmonic lattice-dynamics operators and Bloch electron-phonon matrix elements:

- **Exact short-range Hessian-vector products (`.dynamical_matvec`)**: Computes the action of the mass-weighted dynamical matrix at arbitrary fractional phonon wavevector $`\mathbf{q}`$ without materializing the dense $`3N_{\mathrm{sc}} \times 3N_{\mathrm{sc}}`$ supercell matrix:

```math
\left[D^{\mathrm{SR}}(\mathbf{q})\, \mathbf{u}\right]_{a\alpha}
= \frac{1}{\sqrt{m_a}} \sum_{\mathbf{T}, b, \beta}
\frac{\partial^2 E_{\mathrm{central}}}{\partial R_{0a\alpha}\,\partial R_{\mathbf{T}b\beta}}
\frac{e^{i\mathbf{q}\cdot\mathbf{T}}}{\sqrt{m_b}}\, u_{b\beta}
= B(\mathbf{q})^{\dagger}\, \mathrm{Hess}\!\left(E_{\mathrm{central}}\right) B(\mathbf{q})\, \mathbf{u},
```

in units of $`\mathrm{eV}/(\mathrm{amu}\cdot\mathrm{\AA}^2)`$. Crucially, `._moment_sum` shares the exact same site-energy path across image extraction, harmonic HVPs, and standard autograd forces.
- **Thick-restart block Lanczos (`.partial_modes`, `.stability_probe`)**: Extracts the lowest *signed* phonon eigenvalues (detecting soft/imaginary harmonic instabilities directly without dense diagonalization).
- **Two-JVP Bloch electron-phonon derivatives (`.compute_bloch_gS_jvp`, `.extract_realspace_gS`)**: Differentiates $`H(\mathbf{R})`$ and $`S(\mathbf{R})`$ with respect to atomic displacements along Bloch phonon eigenvectors while explicitly retaining the non-orthogonal **overlap Pulay derivative** $`\partial S / \partial u`$, bounding VJP memory independently of orbital count.

### 4.2 Full Coupled Force Constants & Non-Analytic $\Gamma$ Limit (`CoupledForceConstants`)

When long-range electrostatics (`electrostatics_qeq`), induced polarization, dispersion, or spin are active, `CoupledForceConstants` computes the finite-cell Hessian of the **complete total energy** $`E_{\mathrm{tot}}`$ including the implicit equilibrium charge response $`\partial \mathbf{q}^* / \partial \mathbf{R}`$:

- `.dynamical_matrix(q, direction=...)` produces the complete $`[3N, 3N, 2]`$ complex dynamical matrix; passing a unit propagation direction $`\hat{\mathbf{q}}`$ at $`\mathbf{q} \to \mathbf{0}`$ evaluates the insulating longitudinal macroscopic electric field (LO–TO splitting) consistently with Born effective charges $`Z^*`$ and the static electronic dielectric tensor $`\boldsymbol{\varepsilon}_\infty`$.
- `.elasticity()` computes the exact Green-strain Hessian of the active energy per canonical periodic measure ($`A`$ for 2D sheets, $`V`$ for 3D bulk), supplying the reference operator for elastic consistency supervision.

### 4.3 Curvature & Phonon-Trace Supervision

During training, `TrainConfig` exposes two lightweight curvature regularizers that supervise second derivatives of the PES without requiring full dense Hessian assembly:

- `w_dynamical_matrix` (with `dynamical_sample_fraction`, `dynamical_probes`): Hutchinson / directional HVP matching against reference dynamical matrices.
- `w_phonon_trace`: Matches the trace $`\mathrm{Tr}\,D(\mathbf{q}) = \sum_\nu \omega_\nu^2(\mathbf{q})`$ directly via stochastic trace probes, plus equilibrium force and virial anchors (`phonon_force_penalty`, `phonon_virial_penalty`).

---

## 5. Electron-Phonon Coupling (`ElectronPhononSocket`)

`ElectronPhononSocket` (`socket_id = "epc_socket"`, Stage 3, `_version = 8`) models electron-phonon matrix elements $`g_{mn\nu}(\mathbf{k}, \mathbf{q})`$ as the physical sum of a short-range three-centre deformation-potential contribution and a screened long-range polar Fröhlich contribution:

```math
g_{mn\nu}(\mathbf{k}, \mathbf{q})
= g_{mn\nu}^{\mathrm{SR}}(\mathbf{k}, \mathbf{q})
+ g_{mn\nu}^{\mathrm{L}}(\mathbf{k}, \mathbf{q}).
```

### 5.1 Short-Range Three-Centre Coupling & Hybrid AD Modes

The short-range term combines equivariant three-centre features from `BackboneState` and/or exact displacement derivatives of `BandHamiltonianSocket` selected by `epc_ad_mode`:

- Analytical / automatic-differentiation derivative of $`H(\mathbf{R}), S(\mathbf{R})`$ with respect to nuclear displacements (`ExactADSupercellEngine.compute_bloch_gS_jvp`), capturing exact Pulay terms in the eigenbasis:

```math
g_{mn\nu}^{\mathrm{SR}}(\mathbf{k}, \mathbf{q})
= \sum_{a\alpha} \sqrt{\frac{\hbar}{2 m_a \omega_\nu(\mathbf{q})}}\, e_{a\alpha,\nu}(\mathbf{q})\,
C_m^{\dagger}(\mathbf{k}+\mathbf{q})
\left[\frac{\partial H}{\partial u_{a\alpha}}(\mathbf{k},\mathbf{q})
- \frac{\varepsilon_m(\mathbf{k}+\mathbf{q})+\varepsilon_n(\mathbf{k})}{2}
\frac{\partial S}{\partial u_{a\alpha}}(\mathbf{k},\mathbf{q})\right] C_n(\mathbf{k}).
```

- Reference-frame handling (`epc_lab_frame`) and periodic anchoring (`epc_anchor_interval`, `epc_warmup_epochs`, `epc_q_samples`) stabilize joint band + phonon + EPC optimization.

### 5.2 Dimension-Aware Metal-Gated Polar Fröhlich Coupling

In polar insulators and semiconductors, longitudinal optical phonons generate macroscopic electric fields whose $`1/|\mathbf{q}|`$ (3D) or $`2\mathrm{D}`$ screened dipole divergence cannot be represented by a finite-cutoff short-range network. `ElectronPhononSocket` adds the analytic long-range Fröhlich kernel using the model's own Born effective charges $`Z^*_a`$ and high-frequency electronic polarizability / dielectric tensor, with:

- **Dimensional screening**: 3D Ewald summation (`epc_ewald`), 2D slab dipole/quadrupole screening, and 1D wire screening regularized by `epc_wire_radius`.
- **Metal-screening gate (`frohlich_metal_gate`)**: Multiplies the polar long-range term by the smooth insulating probability $`(1 - p_{\mathrm{metal}})`$ from `UnifiedElectronicPrior`, ensuring that free carriers in metallic systems smoothly screen out the unphysical $`q \to 0`$ insulating Fröhlich divergence without a hard discontinuity.

---

## 6. Memory-Bounded Inference (`QuantumWindowEngine`)

For deployment and post-training spectroscopy on large unit cells or dense Brillouin-zone meshes, `QuantumWindowEngine` captures an immutable evaluation-mode snapshot of a trained model and executes native block actions identically on PyTorch and Apple Silicon MLX:

- **Streaming k-tiles and energy windows (`.bands`)**: Evaluates band eigenvalues and eigenstates in tiled $`\mathbf{k}`$-blocks or variable-width eV windows around $`\varepsilon_F`$ without retaining previous tiles in memory.
- **Amortized harmonic sweeps (`.prepare_force_constants`, `.phonons`, `.harmonic_response`)**: Amortizes the short-range Hessian once per geometry and evaluates arbitrary $`\mathbf{q}`$-paths by combining exact short-range HVPs with low-rank long-range updates (`phonon_cache_mib`).
- **Consistent Fermi level (`.fermi_level`)**: Solves global electron count conservation on a Brillouin-zone quadrature without shifting raw Hamiltonian eigenvalues.

---

## 7. Configuration Reference & Validation Scales

| Parameter (`ModelConfig` / `TrainConfig`) | Default | Physical Role |
| --- | --- | --- |
| `band_cutoff` | `None` (backbone `r_max`) | Real-space cutoff radius for two-centre $`H(\mathbf{R}), S(\mathbf{R})`$ blocks |
| `orbital_basis_spec` / `orbital_basis` | `None` | Per-species angular-momentum basis specification |
| `enable_soc` | `None` | Enables $`2\times 2`$ spinor spin-orbit coupling blocks |
| `orthogonal_wannier` | `None` | Enforces $`S(\mathbf{R}) = \delta_{\mathbf{R},\mathbf{0}}\mathbf{I}`$ for orthogonal Wannier Hamiltonians |
| `enable_band_optical_baseline` | `False` | Activates `BandOpticalBaselineSolver` Kubo–Greenwood / Aversa–Sipe baseline |
| `optical_band_inline` | `False` | Enables inline Löwdin band-to-optics gradient path |
| `optical_k_grid` / `optical_band_window_ev` | `6` / `8.0` | Uniform Brillouin-zone mesh and transition window for microscopic optics |
| `optical_eta_ipa_ev` | `0.08` | Complex broadening $`\eta_{\mathrm{IPA}}`$ (eV) for microscopic optical baseline |
| `epc_ad_mode` | `None` | Selects exact-AD / hybrid differentiation mode for $`\partial H/\partial u, \partial S/\partial u`$ |
| `frohlich_metal_gate` | `None` | Gates polar long-range Fröhlich coupling by $`(1 - p_{\mathrm{metal}})`$ |
| `w_band_hamiltonian`, `w_band_distillation` | `None` | Loss weights for real-space $`H/S`$ blocks and gap distillation |
| `w_epc`, `w_epc_gamma` | `None` | Loss weights for $`g_{mn\nu}(\mathbf{k},\mathbf{q})`$ and electron linewidth |
| `w_dynamical_matrix`, `w_phonon_trace` | `0.0`, `0.0` | Curvature supervision weights for harmonic dynamical matrix and phonon trace |

Canonical weight-independent validation scales (`VALIDATION_MAE_SCALES`) declared in `E3_miu_GNN.py`:

| Target Metric | Characteristic Scale $`s_t`$ | Units |
| --- | ---: | --- |
| `band_eigenvalues_ev` | `0.05` | eV |
| `band_gap_ev` / `band_direct_gap_ev` | `0.10` | eV |
| `hamiltonian_realspace_ev` | `0.02` | eV |
| `overlap_realspace` | `0.02` | dimensionless |
| `epc_g_mev` | `5.0` | meV |
| `electron_linewidth_mev` | `2.0` | meV |
| `phonon_freq_mev` | `2.0` | meV |
| `dynamical_relative` | `0.20` | relative |

---

## 8. Verification Status and Scientific Scope Boundaries

- **Verified structurally and numerically**: Hermiticity of $`H(\mathbf{R}), S(\mathbf{R})`$, O(3) rotational and parity covariance of orbital blocks, consistency of covariant velocity operators and Pulay overlap derivatives, exact agreement between `ExactADSupercellEngine` HVPs and finite-difference Hessians, metal-gate suppression of polar Fröhlich divergence, and cross-backend execution of block actions in `QuantumWindowEngine`.
- **Empirical training boundary**: Standard portable `Neo` HDF5 tiers and `kai2_l1_l2_2d_only.h5` do not bundle full aligned real-space $`H(\mathbf{R}), S(\mathbf{R})`$ or $`g_{mn\nu}(\mathbf{k},\mathbf{q})`$ labels; `BandHamiltonianSocket` and `ElectronPhononSocket` activate automatically only when an archive supplies verified orbital/EPC schemas (see [DATASETS.md](DATASETS.md)). Production cross-material band-structure and EPC benchmarks are therefore deferred to dedicated electronic-structure dataset releases.
