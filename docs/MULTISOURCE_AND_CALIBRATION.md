# Multi-Source 0D–3D Generalization, Reference Alignment, and Calibration Contract

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

Real-world atomistic training corpora rarely originate from a single quantum-chemistry code, pseudopotential set, exchange-correlation functional, charge state, or periodic dimensionality. A single training run in `E3-miu-GNN` may combine 0D charged organic molecules (`QM7-X`), 1D nanoribbons, 2D layered sheets (`C2DB`, `QPOD`, `MC2D`, `2DMatPedia`), and 3D periodic bulk trajectories (`MPtrj`, `JARVIS-DFT`, `OMat24`, `SCFNN`, `DeepSPIN`).

This document specifies the **data-to-physics generalization contract** implemented across the unified Socket-v6 kernel (`E3_miu_GNN.py`), covering multi-reference energy alignment, intensive charge conditioning, dimensional unit projection, sparse-target class balancing, zero-leakage threshold calibration, and smooth auxiliary loss scaling.

![Four archives feed aligned energy references, per-atom charge conditioning, mask-aware supervision and one-way threshold transfer.](assets/proposal/multisource-0d-3d-contract.png)

**Calibration without validation leakage.** Only observed targets enter the loss. The curves on the right show the class distributions of the metal score in the synthetic calibration example. The vertical line marks the decision threshold fitted on training scores and held fixed for evaluation.

---

## 1. Architectural Pipeline of the Multi-Source Contract

```mermaid
flowchart LR
    subgraph Sources["Heterogeneous 0D-3D Archives"]
        S0["0D Molecules\nQM7-X, charged ions"]
        S1["1D Wires\nNanoribbons"]
        S2["2D Sheets\nC2DB, QPOD, MC2D"]
        S3["3D Bulk\nMPtrj, JARVIS, OMat24"]
    end

    S0 --> AD["DatasetAdapter\nHDF5 / Composite / extXYZ / .traj / Parquet"]
    S1 --> AD
    S2 --> AD
    S3 --> AD

    AD --> ALIGN["Hierarchical Empirical-Bayes\nReference Offset Alignment\n(__default_shift__ fallback)"]
    AD --> CHG["Auto Intensive Charge\nConditioning (Q / N)"]
    AD --> BAL["Stratified Subsampling &\nResponse Metal/Insulator\nClass Balancing"]

    ALIGN --> KERN["Unified Socket-v6 Kernel\nMask-Aware Routing & 0D-3D Units"]
    CHG --> KERN
    BAL --> KERN

    KERN --> CAL["Train-Split Gap Threshold\nCalibration (tau*)"]
    CAL -->|"One-way threshold\n(zero validation leakage)"| VAL["Held-Out Validation &\nWeight-Independent Score"]
```

---

## 2. Hierarchical Multi-Reference Energy Offset Alignment

### 2.1 The Cross-Functional Energy-Zero Problem

Different DFT codes (VASP PAW-PBE, GPAW, Quantum ESPRESSO, FHI-aims) and pseudopotential libraries assign arbitrary per-element absolute energy zeros that can differ by $`0.5\text{–}10\;\mathrm{eV/atom}`$ even when their forces, stresses, and relative formation energies are mutually consistent. Treating all sources as sharing one global atomic reference vector either forces the short-range PES to absorb unphysical step discontinuities or requires excluding entire datasets from energy supervision.

### 2.2 Empirical-Bayes Shrinkage with Unseen-Element Fallback (`_solve_reference_offset_table`)

`TrainConfig.fit_energy_reference_offsets` defaults to `True`. Whenever two or more distinct source identities with valid energy labels appear in the training split (across both HDF5 streaming and extXYZ/ASE inputs), the trainer fits a hierarchical per-source atomic energy correction table $`\Delta E_{s, Z}`$ around the global atomic baseline $`E_Z^{(0)}`$:

1. **Source mean shift ($`\bar{\delta}_s`$)**: Computed as the mean per-atom energy residual of source $`s`$ over its training structures after subtracting $`E_Z^{(0)}`$.
2. **Ridge-regularized element deviations**: For each element $`Z`$ present in source $`s`$, solve the shrunken normal system around the source mean:

```math
\left(\mathbf{N}_s + \lambda_s \mathbf{I}\right) \left(\boldsymbol{\Delta}_s - \bar{\delta}_s \mathbf{1}\right)
= \mathbf{r}_s - \mathbf{N}_s \left(\bar{\delta}_s \mathbf{1}\right),
```

where $`\mathbf{N}_s = \sum_{g \in s} \mathbf{c}_g \mathbf{c}_g^{\mathsf{T}}`$ is the stoichiometry Gram matrix of training graphs in source $`s`$, $`\mathbf{r}_s`$ is the residual right-hand side, and $`\lambda_s > 0`$ prevents collinear or rare stoichiometries from blowing up individual element offsets.
3. **Zero-shot unseen-element fallback (`"__default_shift__"`)**: For any element $`Z`$ absent from source $`s`$ during training (e.g., an out-of-distribution chemistry evaluated at inference or held-out validation), `UniversalL1Potential.reference_energy_delta` falls back to the source's stored `"__default_shift__"` ($`\bar{\delta}_s`$) rather than zero.

Crucially, source offsets are pure **composition-dependent additive constants**: their coordinate and strain derivatives vanish identically, so conservative forces $`-\partial E / \partial \mathbf{R}`$, stresses, and harmonic force constants remain completely unaffected while multi-source absolute energies align smoothly onto one physical surface.

![Multi-source alignment, charge conditioning, and smooth auxiliary scaling](assets/generated/multisource-alignment-and-charge.png)

---

## 3. Intensive Supercell-Invariant Charge Conditioning (`condition_charge`)

In corpora containing mixed oxidation states, doped 2D slabs, or charged molecular ions ($`Q_{\mathrm{tot}} \neq 0`$), a pure short-range PES that ignores net total charge is mathematically underdetermined even when QEq is disabled (such as during the Base stage).

- **Automatic activation (`ModelConfig.condition_charge: Optional[bool] = None`)**: When left as `None`, the trainer scans the training dataset; if any training structure carries a finite non-zero total charge ($`|Q| > 10^{-6}`$), `condition_charge` automatically enables itself. Users can also force it explicitly (`True` or `False`).
- **Intensive per-atom scaling ($`Q / N`$)**: Rather than feeding extensive total charge $`Q`$ into the short-range backbone (which would violate size extensivity upon supercell replication), `UniversalL1Potential` injects the intensive normalized density

```math
\bar{q}_g = \frac{Q_g}{N_g}
```

into the initial scalar node embedding through a dedicated zero-initialized linear projection (`charge_head`).
- **Exact physical invariants**:
  1. For neutral structures ($`Q_g = 0`$), the perturbation is identically zero, preserving exact backwards compatibility with neutral checkpoints.
  2. Under $`k_1 \times k_2 \times k_3`$ supercell replication with $`N \to K N`$ and $`Q \to K Q`$, the intensive input $`\bar{q}_g = (K Q)/(K N) = Q/N`$ is strictly invariant, guaranteeing $`E(K\text{-supercell}, K Q) = K \, E(1\text{-cell}, Q)`$ to machine precision (verified in Figure panel **b** above and in [physics-self-tests.png](assets/generated/physics-self-tests.png)).
  3. The same intensive embedding is mirrored identically inside `MLXEngine` on Apple Silicon Metal GPU.

---

## 4. Dimensional Generality (0D–3D) and Rank-Resolved Units

Every structure carries an explicit lattice rank $`d \in \{0, 1, 2, 3\}`$ computed by `PeriodicGeometry` from its periodic boundary conditions (`pbc`) and non-degenerate lattice vectors:

| Rank $`d`$ | Domain Label | Canonical Measure $`M_d`$ | Conservative Stress Observable | Linear Polarizability / Optical Reduced Unit |
| --- | --- | --- | --- | --- |
| `0` | `molecule` | $`1`$ | N/A | $`\mathrm{\AA}^3`$ (extensive molecular polarizability) |
| `1` | `wire` | Length $`L`$ ($`\mathrm{\AA}`$) | `stress_wire` ($`\mathrm{eV/\AA}`$) | $`\mathrm{\AA}^2`$ (polarizability per unit length) |
| `2` | `sheet` | Area $`A = \|\mathbf{a}_1 \times \mathbf{a}_2\|`$ ($`\mathrm{\AA}^2`$) | `stress_sheet` ($`\mathrm{N/m}`$) | $`\mathrm{\AA}`$ (2D sheet polarizability $`\alpha_{\mathrm{2D}}`$) |
| `3` | `crystal` | Volume $`V = |\det\mathbf{C}|`$ ($`\mathrm{\AA}^3`$) | `stress` ($`\mathrm{eV/\AA}^3`$) | Dimensionless $`\boldsymbol{\varepsilon} - \mathbf{I}`$ |

### Vacuum-Padding Invariance and Rank-Resolved Finalization

Because `UniversalOpticalKernel.project` and `PeriodicGeometry.measure` normalize every observable strictly by the periodic subspace measure $`M_d`$ rather than the full 3D simulation box volume, changing the out-of-plane vacuum height $`L_z`$ of a 2D sheet (from $`12\;\mathrm{\AA}`$ to $`32\;\mathrm{\AA}`$) produces **zero drift** in both `static_polarizability_reduced` and `stiffness_sheet`, eliminating the $`1/L_z`$ dilution artifact of naive 3D susceptibility formulas.

At unit finalization, `polarizability_asinh_scales` applies distinct, physically matched scales by tensor kind (`static`, `ionic`, `relaxed`) and periodic dimension $`d \in \{0, 1, 2, 3\}`$ — including an enlarged 2D ionic scale ($`s_{\mathrm{ionic}, 2\mathrm{D}} = 5.0\;\mathrm{\AA}`$ instead of $`1.0`$) so high-dielectric ionic monolayers retain informative gradients rather than saturating inside the logarithmic asymptote of $`\mathrm{asinh}(x / s)`$.

![0D-3D dimensional invariance, elastic Mandel PSD guard, and zero-leakage calibration](assets/generated/dimensional-mechanics-and-calibration.png)

---

## 5. Class Balancing, Stratified Sampling, and Zero-Leakage Calibration

### 5.1 Response-Stage Metal/Insulator Class Balancing & Single-Class Guard

In heterogeneous 2D and 3D materials archives, metals and semiconductors often occur in heavily skewed ratios (or a specific response subset may be predominantly metallic or predominantly insulating). Left unbalanced, Response-stage optimization can collapse the Drude metal gate (`zero_gap_logit`) toward the majority class.

- **Balanced epoch sampling (`HDF5StreamPlan.gap_classes`, `ipa_gap_classes`)**: During the `response` and `joint` stages, the sampler explicitly tracks metallic ($`E_g = 0`$) versus gapped ($`E_g > 0`$) populations across both the primary gap axis and the independent IPA gap axis (`_shared_gap_axis`), constructing balanced sampling weights so both classes appear consistently in every epoch.
- **Single-class `w_zero_gap` circuit breaker (`_training_gap_counts`)**: If a specialized dataset genuinely contains only one class (e.g., an all-molecular insulating QM7-X corpus or an all-metallic alloy archive), forcing a binary metal/insulator cross-entropy loss with zero negative examples causes unbounded logit drift. The trainer inspects `_training_gap_counts` on the active training split and automatically disarms `w_zero_gap` when either class count is zero, keeping the architecture universally safe for homogeneous and mixed datasets alike.

### 5.2 Zero-Leakage Train-Calibrated Gap Threshold (`gap_threshold_mode="calibrated"`)

Evaluating metal false-negative rate (`zero_gap_fnr`) and insulator false-positive rate (`pos_gap_fpr`) requires a decision threshold $`\tau \in (0, 1)`$ on the predicted metallic probability $`p_{\mathrm{metal}} = \sigma(\text{zero\_gap\_logit})`$.

Previously, tuning $`\tau`$ on validation predictions introduced optimistic validation leakage. In the unified kernel:

1. At the end of each epoch, the trainer computes the optimal Youden-$`J`$ threshold

```math
\tau^* = \arg\max_{\tau \in (0, 1)} \left[\mathrm{TPR}_{\mathrm{train}}(\tau) - \mathrm{FPR}_{\mathrm{train}}(\tau)\right]
```

strictly on **training-split predictions** (never touching validation labels).
2. The resulting frozen scalar $`\tau^*`$ is stored on `UnifiedElectronicPrior` (`set_calibration`) and serialized into the checkpoint, then applied unchanged to held-out validation and test splits (or overridden via `gap_threshold_mode="fixed"`, `gap_fixed_threshold=0.5`).

### 5.3 Decoupled Force-Strata Weighting & Stratified Rare-Target Subsampling

- **Decoupled `stratify_force_weights: Optional[bool]`**: Batch sampling (`balance_force_stress_batches`) and per-sample loss reweighting (`stratify_force_weights`) are cleanly separated so rare high-force/stress frames can be surfaced in batches without distorting global unweighted force MAE statistics unless explicitly requested.
- **Stratified subsampling (`subset_fraction < 1.0`)**: When subsampling large archives for rapid prototyping or Auto Research, rare response targets (e.g., SHG, BSE, BEC, stiffness, binding energy) are preserved proportionally by stratum rather than dropped by uniform random subsampling.
- **Dead-parameter freezing during optimization**: Inside `_train_dual_layer_impl`, legacy or inactive heads whose sockets are dormant in the current stage have `requires_grad` temporarily frozen during optimizer stepping (without mutating `__init__`, so eval/self-check autograd probes remain intact).

---

## 6. Smooth Auxiliary Losses and Physical Stability Guards

Several auxiliary physical targets exhibit heavy tails or strict positive-definiteness invariants that destabilize raw quadratic losses:

| Target / Mechanism | Implemented Safeguard | Physical Rationale |
| --- | --- | --- |
| **Areal binding energy (`binding_energy_areal`)** | Smooth $`\mathrm{asinh}(x / 50)`$ Huber/MSE residual (`w_binding_energy_areal`) | Replaces the legacy discontinuous $`|y_{\mathrm{ref}}| \le 150\;\mathrm{meV/\AA}^2`$ hard filter cliff; retains smooth, bounded gradients for strongly bound layered materials while staying linear near van der Waals energies ($`10\text{–}40\;\mathrm{meV/\AA}^2`$). |
| **2D elastic stiffness (`stiffness_sheet`)** | Softplus-floored Mandel PSD projection (`C_mandel > 0`) + per-sample loss cap + PES curvature anchor (`w_elastic_consistency`, `_optical_sample_cap`) | Guarantees positive elastic strain energy $`\frac{1}{2}\boldsymbol{\varepsilon}^{\mathsf{T}}\mathbf{C}\boldsymbol{\varepsilon} > 0`$ for every predicted sheet, while preventing outlier DFT stiffness labels from overwhelming the shared backbone. |
| **Ionic & relaxed polarizability** | Dimension-specific $`\mathrm{asinh}(x / s_d)`$ (`s=5.0` for 2D ionic) + `IonicPolarizabilityHead` Gram PSD factorization $`\mathbf{L}\mathbf{L}^{\mathsf{T}}`$ | Ensures positive-semidefinite lattice polarizability across 0D–3D while avoiding gradient saturation on high-permittivity polar sheets. |
| **Dynamic BSE frequency grid** | Adapts BSE quadrature range per structure from predicted excitonic / QP edge | Prevents wasted frequency points deep below the gap or truncated peaks in wide-gap insulators (e.g., hBN, oxides). |
| **Sub-gap interband absorption** | Detached trapezoidal excess integral subtracting observed finite-$`\eta`$ tail (`_subgap_interband_absorption_loss`, 3D $`\varepsilon - 1`$ normalized) | Suppresses unphysical sub-gap leakage in insulators without fighting the finite broadening tail of DFT reference spectra. |
| **Non-finite recovery** | Automatic step rollback and learning-rate decay (`nonfinite_recovery_attempts=3`, `nonfinite_lr_decay=0.25`) + corrupted sample skipping (`skip_bad_samples=True`) | Keeps multi-day mixed-corpus runs resilient against isolated malformed archive rows. |

---

## 7. Quick-Reference Configuration Summary

Users migrating from earlier single-source configurations generally **do not need to modify existing training scripts** to benefit from this contract — the most impactful protections are either enabled by default or auto-detected from dataset contents:

- **Default-on**: `fit_energy_reference_offsets=True`, `gap_threshold_mode="calibrated"`, `balance_force_stress_batches=True`, smooth `asinh(x/50)` binding loss, 2D ionic `asinh` scale `5.0`, single-class `w_zero_gap` guard, and dead-parameter freezing during training.
- **Auto-detected**: `condition_charge=None` (auto-enables whenever non-zero `total_charge` is present in training data) and `stratify_force_weights=None`.
- **Opt-in physics upgrades**: `optical_sum_budget`, `shg_bond_response`, `shg_virtual_moments`, `shg_irrep_loss`, `ipa_modal_screening`, `linear_normalize_multipoles`, `shg_normalize_multipoles`, `w_ipa`, and `bse_resonant_reference` (documented in [OPTICAL_RESPONSE.md](OPTICAL_RESPONSE.md) and [API.md](API.md)).
