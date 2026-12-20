# Cross-Granularity Coupling, Label-Aware Gating, and Socket Orchestration

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This document details how physical states exchange information across atomic, electrostatic, magnetic, optical, and lattice-dynamical scales inside the Socket-v6 `E3-miu-GNN` kernel (`E3_miu_GNN.py`) without breaking O(3) symmetry, time-reversal invariance, or conservative energy-derivative consistency.

---

## 1. Closed-Loop Stage-1 FiLM Feedback

![The atomic representation supplies charge and spin calculations. Bounded feedback returns to the shared features, while forces, force constants and effective fields follow from one energy.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Coupled contributions to a single energy.** Layer 1 (atomic interactions), Layer 2 (QEq, long-range electrostatics, and DFT-D4), and Layer 3 (time-reversal-even spin Hamiltonian) assemble into one total energy before differentiation, while bounded FiLM feedback returns charge, potential, and spin invariants to the shared backbone.

When `ModelConfig.enable_film=True` and `coupling_iterations > 1`, the kernel runs a bounded self-consistent feedback loop between the shared `UniversalL1Potential` backbone and Stage-1 electrostatic/magnetic solvers (`_SocketPlan.energy_feedback`):

```mermaid
sequenceDiagram
    participant BB as UniversalL1Potential (BackboneState)
    participant QEq as ElectrostaticsQEqSocket
    participant Spin as SpinHamiltonianSocket
    participant FiLM as Parity-Safe FiLM Generator
    participant Resp as Stage-1 DEQ/D4 & Stage-2/3 Sockets

    BB->>QEq: Initial chi, hardness (Q/N conditioned)
    BB->>Spin: Initial scalar, polar, axial, t2 features
    loop Up to coupling_iterations (stop if max |Delta q| < coupling_tol)
        QEq-->>FiLM: Equilibrium q_i, electrostatic potential phi_i
        Spin-->>FiLM: TR-even invariants ||S_i||^2 and mean(S_i . S_j)
        FiLM-->>BB: Bounded scale (1 + 0.25 tanh gamma) & scalar bias beta
        BB->>BB: Recompute modulated O(3) interaction layers
        BB->>QEq: Updated chi, hardness
        BB->>Spin: Updated J_ij, D_i, DMI
    end
    BB->>Resp: Converged BackboneState + converged charges q*
```

### 1.1 Parity-Safe and Time-Reversal-Even Condition Vector

Raw spin vectors $`\mathbf{S}_i`$ are axial and time-reversal-odd, so injecting them directly into invariant scalar gates would violate both O(3) equivariance and time-reversal symmetry ($`\mathbf{S}_i \mapsto -\mathbf{S}_i`$). Instead, the FiLM condition vector at atom $`i`$ uses strictly invariant, time-reversal-even scalars:

```math
\mathbf{c}_i = \left[
\tanh(q_i),\;
\tanh\!\left(\frac{\phi_i}{10}\right),\;
\|\mathbf{S}_i\|^2,\;
\frac{1}{|\mathcal{N}(i)|}\sum_{j\in\mathcal{N}(i)} \mathbf{S}_i \cdot \mathbf{S}_j
\right].
```

### 1.2 Bounded Multiplicative Tensor Modulation

Every atomic interaction block modulates scalar channels with bounded scale and bias, while higher-order geometric tensors receive **strictly multiplicative** bounded scaling (never an additive bias that would break rotational or inversion equivariance):

```math
\mathbf{s}_i \leftarrow \left[1 + 0.25\tanh\boldsymbol{\gamma}_i^{(s)}\right]\odot\mathbf{s}_i + \boldsymbol{\beta}_i^{(s)},
```

```math
\mathbf{X}_i^{(L)} \leftarrow \left[1 + 0.25\tanh\boldsymbol{\gamma}_i^{(L)}\right]\odot\mathbf{X}_i^{(L)},
\qquad
\mathbf{X}^{(L)} \in \{\mathbf{v}, \mathbf{a}, \mathbf{T}^{(2)}, \mathbf{T}^{(3)}\}.
```

With `ModelConfig.film_zero_field=True` (default), the zero-field equilibrium state ($`q_i^{(0)}, \phi_i^{(0)}`$) anchors the FiLM loop before external-field perturbations are differentiated, keeping finite-field dipole and polarizability derivatives well-conditioned. Optional fixed-point regularization is controlled by `TrainConfig.w_coupling_consistency`.

---

## 2. Label-Aware Mechanism Activity Masks

In heterogeneous multi-source batches, one mini-batch may mix pure ground-state PES rows (from `MPtrj`/`OMat24`) with electrostatic, optical, or magnetic rows (from `QM7-X`, `C2DB`, `DeepSPIN`). With `TrainConfig.label_aware_coupling=True` (default), each physical mechanism $`m \in \{\text{electric}, \text{polarization}, \text{dispersion}, \text{spin}\}`$ evaluates a per-graph binary activity mask:

```math
a_g^{(m)} = \mathbb{1}\!\left[
\bigvee_{t \in \mathcal{T}_m} m_{g,t} > 0
\;\lor\;
\text{non-zero external field, net charge, or active spin state on graph } g
\right].
```

During training:

- Inactive graphs receive exact **identity FiLM modulation** ($`\boldsymbol{\gamma} = \mathbf{0}, \boldsymbol{\beta} = \mathbf{0}`$) and zero energy contribution from dormant Stage-1 mechanisms.
- A Joint batch containing only PES labels therefore executes purely along the conservative `pes_core` path without gradient interference from unobserved heads.
- During explicit inference (`training=False`), all enabled sockets execute coupled by default unless explicitly toggled off via `use_response_terms`, `use_domain_terms`, `use_polarization_terms`, `use_dispersion_terms`, or `use_spin_terms`.

---

## 3. Inter-Socket Physical Couplings Across Stages 1–3

Beyond Stage-1 FiLM feedback, Socket Registry v6 enforces explicit physical consistency links across stages:

1. **Charge-to-Dispersion Coupling (`electrostatics_qeq` $`\to`$ `d4_dispersion`)**: Both molecular (`tad-dftd4`) and periodic lattice D4 dispersion (`_periodic_d4_energy`) consume the exact same QEq atomic charges $`q_i^*`$, keeping electrostatics and van der Waals polarizability thermodynamically unified.
2. **PES-to-Elasticity Coupling (`pes_core` $`\leftrightarrow`$ `elastic_mechanics`)**: During training, `w_elastic_consistency` periodically anchors the fast `ElasticMechanicsSocket` Mandel stiffness tensor against exact conservative strain derivatives of the PES — including internal-ion Schur-complement / Krylov HVP relaxation (`elastic_ion_mode="auto"`, `elastic_cg_max_iter=16`) so the elastic head cannot drift away from the underlying potential energy surface.
3. **Optics-to-Static Closure (`linear_optics_rpa` $`\leftrightarrow`$ `static_em`)**: The zero-frequency limit of the causal RPA susceptibility closes identically onto `static_polarizability_reduced`, while `IonicPolarizabilityHead` adds the positive-semidefinite lattice contribution anchored to Born effective charges and harmonic stiffness (`w_ionic_anchor`, `ionic_closure`).
4. **Band-to-Optics Coupling (`band_hamiltonian` $`\to`$ `linear_optics_rpa` / `nonlinear_shg`)**: When `band_hamiltonian` is active, Bloch band gaps and metallic probabilities distill into `UnifiedElectronicPrior` (`w_band_distillation`), and optional microscopic Kubo–Greenwood / Aversa–Sipe / Liouville baselines (`enable_band_optical_baseline`, `optical_band_inline`) fuse with `UniversalOpticalKernel` (`optical_delta_mode="residual"`).
5. **PES + Band + Static-EM to Electron-Phonon Coupling (`Stage 1 + Stage 2` $`\to`$ `epc_socket`)**: `ElectronPhononSocket` couples exact supercell harmonic phonon modes (`ExactADSupercellEngine` / `CoupledForceConstants`), Bloch orbital displacement derivatives (`compute_bloch_gS_jvp`), Born effective charges $`Z^*`$, high-frequency screening $`\boldsymbol{\alpha}_\infty^{\mathrm{red}}`$, and the `UnifiedElectronicPrior` metal probability $`p_{\mathrm{metal}}`$ (`frohlich_metal_gate`).
6. **Phantom-Gradient Efficiency (`ModelConfig.response_phantom_gradient=True`)**: Avoids unrolling expensive inner fixed-point iterations when differentiating through converged response states while preserving exact implicit/equilibrium gradients across both PyTorch and MLX.
