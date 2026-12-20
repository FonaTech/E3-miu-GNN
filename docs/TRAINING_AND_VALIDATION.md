# Training, Calibration, and Validation

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This guide documents the staged training protocols, multi-source generalization safeguards, weight-independent validation metrics, and live deterministic verification results of the unified Socket-v6 `E3-miu-GNN` kernel (`E3_miu_GNN.py`).

---

## 1. Staged Training Workflows (`_M2D_MODES`)

To train conservative potential energy surfaces jointly with higher-order electrostatic, elastic, optical, electronic-band, and electron-phonon observables without destabilizing shared backbone features, the trainer supports five structured modes:

```mermaid
flowchart LR
    P["Stage 0 (Optional)\npretrain / ipa_pretrain\nMass PES or Bare-IPA Warmup"] --> B["Stage 1: Base\nConservative PES (E, F, 1D/2D/3D Stress)\n+ Auto Q/N Charge & Reference Offsets"]
    B --> R["Stage 2: Response\nOptics (IPA/RPA/BSE/SHG), Elasticity,\nQEq/DEQ/D4/Spin + Class Balancing"]
    R --> J["Stage 3: Joint / Full Chain\nJoint Ground + Response Fine-Tuning\n(lr_ground = 0.1x, PES anchor 2.5x)"]
    J --> CAL["Zero-Leakage Train Calibration\ntau* = argmax Youden-J on Train Split"]
    CAL --> EVAL["Held-Out Validation\nWeight-Independent Score S_val"]
```

| Mode (`TrainConfig.mode`) | Active Focus | Key Stabilization Controls |
| --- | --- | --- |
| `pretrain` | Foundation mass PES (`OMat24` / large trajectories) | `fit_energy_reference_offsets=True`, Huber force/stress losses |
| `base` | Conservative `pes_core` (energy, forces, 1D/2D/3D stresses, binding) | Auto `condition_charge`, `balance_force_stress_batches=True`, decoupled `stratify_force_weights` |
| `response` | Frozen or warm-started ground branch + Stage-2 response sockets | `warmup_freeze_epochs`, Response metal/insulator class balancing, single-class `w_zero_gap` circuit breaker, `w_optical_ipa_pretrain`, `optical_sample_loss_cap=20.0` |
| `joint` / `full_chain` | End-to-end coupled optimization across all active sockets | `joint_lr_ground_scale=0.1`, `joint_pes_anchor_multiplier=2.5`, `label_aware_coupling=True`, `w_elastic_consistency=0.05` (ramped), dead-parameter freezing for inactive sockets |

---

## 2. Multi-Source Generalization & Calibration Safeguards

For complete derivations and diagnostic figures, see [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md). Every training run benefits automatically from:

1. **Hierarchical empirical-Bayes energy reference offsets (`fit_energy_reference_offsets=True`)**: Aligns multi-code DFT archives (`C2DB`, `MPtrj`, `JARVIS`, `QPOD`, `OMat24`) around a shared elemental prior with `"__default_shift__"` zero-shot transfer to unseen elements, without altering conservative forces or stresses.
2. **Auto-detected intensive charge conditioning (`condition_charge=None`)**: Automatically activates `UniversalL1Potential.charge_head` on $`Q_{\mathrm{tot}}/N`$ whenever training data contain non-zero net charges, maintaining exact supercell extensivity.
3. **Response metal/insulator class balancing & single-class guard**: Balances metallic vs insulating structures across both primary and IPA gap axes (`HDF5StreamPlan.gap_classes`, `ipa_gap_classes`) and automatically disarms `w_zero_gap` via `_training_gap_counts` if a dataset contains only one class.
4. **Zero-leakage train-calibrated gap threshold (`gap_threshold_mode="calibrated"`)**: Fits the optimal Youden-$`J`$ threshold $`\tau^*`$ strictly on training-split predictions and freezes it onto `UnifiedElectronicPrior` before evaluating validation/test `zero_gap_fnr` and `pos_gap_fpr`.
5. **Smooth bounded auxiliary objectives**: Uses smooth $`\mathrm{asinh}(x/50)`$ areal binding-energy residuals (eliminating the legacy $`|y|\le 150`$ discontinuity), 2D ionic polarizability $`\mathrm{asinh}(x/5.0)`$ gradient retention, softplus Mandel PSD stiffness protection, detached tail-subtracted sub-gap absorption loss (`_subgap_interband_absorption_loss`), and optional orthogonal $\mathrm{SO}(3)$ 5-sector SHG loss (`shg_irrep_loss=True`).
6. **Stratified subsampling & resilient stepping**: Preserves rare response targets under `subset_fraction < 1.0`, freezes unused legacy parameters during optimization, skips malformed archive rows (`skip_bad_samples=True`), and recovers from transient non-finite gradients via step rollback (`nonfinite_recovery_attempts=3`, `nonfinite_lr_decay=0.25`).

![Four archives feed aligned energy references, per-atom charge conditioning, mask-aware supervision and one-way threshold transfer.](assets/proposal/multisource-0d-3d-contract.png)

**Calibration without validation leakage.** Only observed targets enter the loss. The curves on the right show the class distributions of the metal score in the synthetic calibration example. The vertical line marks the decision threshold fitted on training scores and held fixed for evaluation.

![Multi-source reference alignment, intensive charge conditioning, and smooth auxiliary scaling](assets/generated/multisource-alignment-and-charge.png)

---

## 3. Weight-Independent Validation Score (`VALIDATION_MAE_SCALES`)

Model selection, early stopping, and Auto Research rank candidates strictly by the weight-independent normalized validation score so reducing a training loss weight can never artificially inflate checkpoint rank:

```math
S_{\mathrm{val}}
= \frac{1}{|\mathcal{T}_{\mathrm{active}}|}
\sum_{t \in \mathcal{T}_{\mathrm{active}}}
\frac{\mathrm{MAE}_t}{s_t}.
```

Selected characteristic scales $`s_t`$ from `VALIDATION_MAE_SCALES` in `E3_miu_GNN.py`:

| Target Family | Representative Keys | Scale $`s_t`$ | Units |
| --- | --- | ---: | --- |
| Conservative PES | `energy`, `forces` | `0.05`, `0.05` | eV/atom, eV/Å |
| Dimensional Stress | `stress`, `stress_sheet`, `stress_wire` | `0.10`, `0.10`, `0.10` | eV/Å³, N/m, eV/Å |
| Elasticity & Binding | `stiffness_sheet`, `binding_energy_areal`, `elastic_pes_discrepancy` | `5.0`, `5.0`, `0.10` | N/m, meV/Å², relative |
| Static & Ionic EM | `dipole`, `polarizability`, `static/ionic/relaxed_polarizability_reduced`, `charges`, `bec` | `1.0`, `1.0`, `1.0`, `0.10`, `0.10` | $`e\mathrm{\AA}`$, $`\mathrm{\AA}^3`$, reduced, $`e`$, $`e`$ |
| Optical Spectra | `ipa_spectrum_mae`, `rpa_spectrum_mae`, `bse_spectrum_mae`, `shg_spectrum_mae` | `0.50`, `0.50`, `1.00`, `0.25` | reduced optical units |
| Electronic Gap & Metal Gate | `band_gap`, `gap_pos_mae`, `optical_binding`, `zero_gap_fnr`, `pos_gap_fpr`, `gap_brier` | `0.50`, `0.50`, `0.25`, `0.15`, `0.15`, `0.10` | eV / probability |
| Spin & Magnetoelastic | `magnetic_moments`, `effective_field`, `magnetoelastic_stress` | `1.0`, `0.01`, `0.02` | $`\mu_B`$, eV, eV/Å³ |
| Quantum Band & EPC | `band_eigenvalues_ev`, `hamiltonian_realspace_ev`, `epc_g_mev`, `phonon_freq_mev`, `dynamical_relative` | `0.05`, `0.02`, `5.0`, `2.0`, `0.20` | eV, eV, meV, meV, relative |

---

## 4. Deterministic Physics & Cross-Backend Verification Results

The tables summarize the [diagnostic measurements](assets/generated/figure_provenance.json) for the release kernel. Each listed tolerance applies to the figure diagnostic in its row.

### 4.1 Float64 Deterministic Symmetry, Conservation & Closure Checks (`seed = 7`)

| Verification Check | Measured Error | Acceptance Threshold | Status |
| --- | ---: | ---: | :---: |
| O(3) Rotation: energy | `0` (exact) | `1e-10` | PASS |
| O(3) Rotation: force | `8.67e-19` | `1e-08` | PASS |
| O(3) Rotation: dipole | `2.17e-19` | `1e-08` | PASS |
| O(3) Rotation: polarizability | `4.44e-16` | `1e-08` | PASS |
| Parity Reflection: energy / force / dipole / polarizability | `0` (exact) | `1e-08` | PASS |
| Time Reversal: spin energy & effective field | `0` (exact) | `1e-10` | PASS |
| QEq charge conservation ($`\sum_i q_i - Q`$) | `0` (exact) | `1e-10` | PASS |
| QEq stationarity residual | `1.17e-13` | `1e-08` | PASS |
| Conservative force finite difference | `1.31e-11` | `1e-05` | PASS |
| 2D sheet stress finite difference (`N/m`) | `6.13e-12` | `1e-06` | PASS |
| 2×2 charged supercell extensivity ($`Q \neq 0`$) | `0` (exact) | `1e-10` | PASS |
| Centrosymmetric SHG inversion cancellation | `2.69e-24` | `1e-12` | PASS |
| SHG static Kleinman symmetry ($`\omega \to 0`$) | `8.47e-22` | `1e-12` | PASS |
| Static-optical $`\omega \to 0`$ interband closure | `3.47e-18` | `1e-11` | PASS |

### 4.2 PyTorch vs Apple Silicon MLX Parity (Apple M5 Max, `MLX_ENABLE_TF32=0`)

| Physics Suite | FP64 Forward | FP64 VJP Grad | FP32 Metal Forward | FP32 Metal VJP Grad |
| --- | ---: | ---: | ---: | ---: |
| Base PES (2D sheet) | `2.45e-15` | `8.86e-16` | `9.40e-07` | `4.88e-07` |
| Joint QEq + Spin + FiLM | `4.52e-15` | `3.72e-12` | `2.51e-06` | `2.34e-03` |
| Charge-Conditioned PES ($`Q \neq 0`$) | `2.24e-14` | `5.45e-16` | `1.03e-05` | `2.51e-07` |
| Optics RPA + SHG + TRK | `7.78e-13` | `2.26e-15` | `3.68e-04` | `1.63e-06` |

Two single-precision (FP32) measurements exceed the common reference line of `1e-4` in the figure. The relative errors reach `2.34e-03` for the joint charge and spin gradient with FiLM and `3.68e-04` for the optical forward pass. The regression suite evaluates each observable against the tolerance defined for that calculation.

### 4.3 Extended regression checks

The [companion suite](../tests/test_kernel_regression.py) adds optical, strain, carrier, checkpoint and data pipeline tests to the quick physics checks. The [reproducibility guide](REPRODUCIBILITY.md) describes both entry points.

![Float64 deterministic symmetry checks and PyTorch vs Apple Silicon MLX parity](assets/generated/physics-self-tests.png)

---

## 5. Short Functional Baselines and Memory Profile

To distinguish functional pipeline baselines from full-scale production potentials, the repository retains its documented short held-out smoke benchmarks and Apple MPS memory audit:

| Dataset & Split | Short Smoke Scope | Held-Out Smoke Result |
| --- | --- | --- |
| QM7-X (8 test molecules) | 12 epochs; energy, dipole, polarizability, charge, atomic $`\alpha`$ | Energy `1.907 eV/sys`; dipole `0.1313 eÅ`; $`\alpha`$ `0.7217 Å³`; charge `0.0949 e`; atomic $`\alpha`$ `0.3089 Å³` |
| BEC (4 val cells / 768 atoms) | 2 epochs | BEC MAE `0.2156 e/component` |
| SCFNN (4 val cells / 768 atoms) | 20 epochs | Dipole MAE `2.435 eÅ` vs zero baseline `2.972 eÅ` |

During a 5-epoch Apple MPS audit with energy, force, dipole, and polarizability supervision, process RSS rose by only `16.3 MiB` from epoch 1 to epoch 5 while active MPS tensors remained near `30.8 MiB` after cleanup, confirming bounded autograd graph memory.

![Memory profile](assets/generated/memory-profile.png)
