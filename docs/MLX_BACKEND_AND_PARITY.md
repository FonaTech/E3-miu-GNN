# Apple Silicon Native MLX Metal GPU Engine and Cross-Backend Parity

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

While PyTorch serves as the canonical reference implementation on CPU, CUDA, and MPS, higher-order atomistic differentiation (forces, stresses, Born effective charges, elastic strain consistency, and optical/EPC pullback) incurs heavy dynamic-graph overhead on Apple MPS. To deliver native high-throughput execution on Apple Silicon unified memory (M1–M5 families) without maintaining a separate model format or diverging mathematically from PyTorch, `E3_miu_GNN.py` embeds the **`MLXEngine`** backend.

A single PyTorch `MixedGranularityE3GNN` checkpoint binds lazily to `MLXEngine`, executes forward physics and reverse-mode vector-Jacobian products natively in MLX, and returns standard `torch.Tensor` outputs and gradients seamlessly into PyTorch optimizers (`AdamW`, EMA, gradient clipping, and checkpoint serialization).

![One checkpoint branches into PyTorch and MLX execution paths with separate comparisons of observables and gradients.](assets/proposal/mlx-metal-dual-backend.png)

**Forward and reverse paths.** PyTorch and MLX read the same checkpoint and compute forces from the same energy function. Solid arrows carry the forward results, while dashed arrows follow the gradients back to the optimizer. The MLX bridge computes the vector-Jacobian product (VJP) that PyTorch uses for the backward pass. The archived tests compare forward observables and parameter gradients separately for each pair of matched calculations.

---

## 1. Dual-Backend Execution and Autograd Bridge

```mermaid
sequenceDiagram
    participant T as PyTorch Trainer / Optimizer
    participant B as _MLXBridgeFunction (autograd.Function)
    participant E as MLXEngine (sync_weights & _MLXEvaluation)
    participant G as Apple Metal GPU (FP32) / MLX CPU (FP64)

    T->>E: forward(model, batch, training=True)
    E->>E: sync_weights() via parameter version/fingerprint
    E->>B: _MLXBridgeFunction.apply(call, *trainable_params)
    B->>G: _MLXEvaluation.compute(weights, eager/fused)
    G-->>B: mx.eval() forward observables (E, F, sigma, optics, band, EPC)
    B-->>T: torch.Tensor outputs attached to autograd node
    T->>B: loss.backward() -> cotangents (grad_outputs)
    B->>G: Per-job mx.vjp / _mlx_optional_grad + EPC/phonon adjoint
    G-->>B: Exact parameter gradients (None for unreachable heads)
    B-->>T: torch.Tensor grads -> AdamW step & EMA update
```

### 1.1 Architectural Guarantees of `_MLXBridgeFunction` and `_MLXTrainingCall`

- **Single authoritative checkpoint**: `MLXEngine` holds only weak references to the bound PyTorch model (`weakref.ref(model)`) and synchronizes immutable MLX parameter views (`sync_weights`). Copying or pickling a model returns `_mlx_unbound_engine()` and rebinds lazily without duplicating weights.
- **Exact per-job adjoint decomposition**: Multi-observable physics passes (e.g., base PES + finite-field dipole/polarizability + elastic strain + optical grids) are decomposed into frozen job records (`frozen.items()`). During backward execution, the bridge sums per-job reverse-mode derivatives

```math
\frac{\partial \mathcal{L}}{\partial \theta}
= \sum_{j \in \text{jobs}}
\left.\frac{\partial}{\partial \theta}\,
\left\langle \bar{\mathbf{y}},\, \mathcal{F}\!\left(\mathrm{raw}_j(\theta), \mathrm{raw}_{-j}^{\mathrm{frozen}}\right) \right\rangle\right|_{\text{active } j},
```

keeping peak unified-memory footprint tightly bounded even under nested second-order derivatives (forces, stress, BEC, and dynamical-matrix pullback).
- **Single-pass EPC and band-replay pullback**: When supervising electron-phonon coupling (`_EPC_OUTPUTS`), `_MLXTrainingCall.backward_tensors` pulls back all EPC observables in a single `mx.vjp` pass (preventing duplicate $`\mathbf{k}+\mathbf{q}`$ eigensolves), delegates phonon dynamical-matrix adjoints to `_mlx_phonon_adjoint` on the FP64 CPU stream, and reuses forward Bloch eigensystems (`band_replay`) cleanly.
- **Zero-decay exclusion of unreachable heads**: When a batch contains exclusively electronic or ground-state cotangents, `_MLXTrainingCall` restricts differentiation to the reachable parameter prefix subset and returns `None` (rather than dense zero tensors) for dormant sockets so `AdamW` does not apply spurious weight decay to unsupervised optical, elastic, or spin heads.
- **Mirroring eval-mode graph attachment**: In evaluation mode, `_eval_grad_keys` matches PyTorch's exact convention: observables actually differentiated from `positions` remain graph-attached while unused stub zeros remain leaves.

---

## 2. Apple Silicon Hardware Adaptation & Precision Guards

### 2.1 Capability Discovery (`MLXCapabilities`)

At engine startup, `_mlx_detect()` probes the host hardware and MLX runtime (`MIN_MLX_VERSION`), capturing:

- Apple GPU architectural family via `_mlx_gpu_generation` (`g13` = M1, `g14` = M2, `g15` = M3, `g16` = M4, `g17` = M5),
- Total unified memory (`memory_bytes`) and `max_recommended_working_set_size`,
- Availability of `mx.custom_function`, `mx.fast.metal_kernel`, `mx.compile`, and `mx.checkpoint`,
- Safe `nanobind` import isolation protecting against multi-extension interpreter crashes.

### 2.2 Precision Guard: Disabling TF32 on M5 NAX GPUs (`MLX_ENABLE_TF32=0`)

Newer Apple Silicon GPUs (including M5 Neural Accelerator / NAX units, `gpu_generation >= 17`) may default FP32 matrix multiplications to TF32 (10-bit mantissa) unless explicitly disabled before Metal initialization. Because atomistic conservative forces, stress virials, QEq Cholesky solves, and optical Kramers–Kronig residues are sensitive to mantissa truncation, `E3_miu_GNN.py`:

1. Pins `MLX_ENABLE_TF32=0` prior to Metal device initialization whenever `E3MU_MLX_TF32` is not explicitly overridden.
2. Runs `_mlx_matmul_precision()` at `MLXEngine.__init__` time and emits a `RuntimeWarning` if relative GEMM error exceeds $`10^{-5}`$ (for example, if another library initialized the GPU earlier in the Python process before `E3_miu_GNN.py` was imported).

For guaranteed full-precision FP32 parity on Apple M5-class hardware, launch Python with:

```bash
export MLX_ENABLE_TF32=0
python3 E3_miu_GNN.py ...
```

### 2.3 Device Stream Routing (`_device_scope`)

- **`float32`**: Executes on the Apple Metal GPU stream (`mx.gpu`), using custom Metal kernels (`_mlx_ordered_take`, verified by `_mlx_kernel_self_check`) and segmented scatter/gather (`_MLXSegments`, `_MLXForwardSegments`).
- **`float64`**: Executes natively on the MLX CPU stream (`mx.cpu`), because Apple Metal GPU shaders are natively 32-bit; this gives full IEEE-754 double-precision parity with PyTorch FP64 for deterministic verification, phonon adjoints, and exact finite-difference audits.

### 2.4 Fused Vmapped Shared-Forward Inference (`E3MU_MLX_FUSED`)

On high-memory Apple Silicon systems ($`\ge 64\;\mathrm{GB}`$ unified memory), `MLXEngine.fusion_enabled(dtype)` automatically enables fused vmapped inference across batched graphs (controllable explicitly via `E3MU_MLX_FUSED=auto|1|0`), reducing Metal command-buffer dispatch overhead on small 2D and molecular unit cells.

---

## 3. Physics Coverage and Cross-Backend Parity

Every core physics path shares identical algebraic formulations across PyTorch and MLX via backend-polymorphic primitives (`xp is torch` vs `xp is mx`, `_ArrayOps`, `_MLXOpticalObjective`, `_MLXSpectralPullback`):

| Subsystem | PyTorch Reference | MLX Metal GPU (FP32) / MLX CPU (FP64) | Notes |
| --- | --- | --- | --- |
| `UniversalL1Potential` + `condition_charge` ($`Q/N`$) | Native | Native (`_MLXEvaluation`) | Exact 1×1 vs 2×2 supercell scaling with $`Q \neq 0`$ |
| `ElectrostaticsQEqSocket` (0D/1D/2D `ew3dc`/3D Ewald) | Native | Native | Helmert neutral-basis Cholesky solve |
| `PolarizationDEQ` (Thole equilibrium dipoles) | Native | Native | Symmetric transformed linear solve |
| `D4DispersionSocket` (molecular & periodic D4) | Native | `_MLXD4Bridge` | Shares QEq charges seamlessly |
| `SpinHamiltonianSocket` ($`J, D_i, \mathrm{DMI}`$) + FiLM | Native | Native | Exact time-reversal parity |
| `ElasticMechanicsSocket` & strain consistency | Native | Native | Mandel PSD guard & internal-ion Schur HVP |
| `UniversalOpticalKernel` (IPA/Dyson/RPA/BSE/SHG/TRK) | Native | Native (`_MLXOpticalObjective`) | Identical `_retarded_threshold`, `_ipa_material_screen`, `_shg_bond_response`, `_shg_sector_basis` |
| `BandHamiltonianSocket` & `QuantumWindowEngine` | Native | Native block actions + FP64 CPU eigensolve | Band-frame inference & replay VJP |
| `ElectronPhononSocket` & `ExactADSupercellEngine` | Native | Single-pass VJP + FP64 phonon adjoint | Exact Pulay overlap pullback |

The [measurements](assets/generated/figure_provenance.json) compare PyTorch and MLX on Apple M5 Max with `MLX_ENABLE_TF32=0`. Each entry reports the largest relative discrepancy across the tested output tensors or parameter gradients.

| Physics Suite | FP64 Forward Rel. Err | FP64 VJP Grad Rel. Err | FP32 Metal Forward Rel. Err | FP32 Metal VJP Grad Rel. Err |
| --- | ---: | ---: | ---: | ---: |
| Base PES (2D sheet) | `2.45e-15` | `8.86e-16` | `9.40e-07` | `4.88e-07` |
| Joint QEq + Spin + FiLM | `4.52e-15` | `3.72e-12` | `2.51e-06` | `2.34e-03` |
| Charge-Conditioned PES ($`Q \neq 0`$) | `2.24e-14` | `5.45e-16` | `1.03e-05` | `2.51e-07` |
| Optics RPA + SHG + TRK | `7.78e-13` | `2.26e-15` | `3.68e-04` | `1.63e-06` |

Two single-precision (FP32) measurements exceed the common reference line of `1e-4` in the figure. The relative errors reach `2.34e-03` for the joint charge and spin gradient with FiLM and `3.68e-04` for the optical forward pass. The regression suite evaluates each observable against the tolerance defined for that calculation.

![Deterministic Float64 physics invariants and PyTorch vs MLX Metal GPU parity](assets/generated/physics-self-tests.png)

---

## 4. Environment Variables and Diagnostic Controls

| Environment Variable | Values / Default | Effect |
| --- | --- | --- |
| `MLX_ENABLE_TF32` | `0` (recommended) | Disables TF32 matmul truncation on Apple M5+ NAX GPUs for strict FP32 parity with PyTorch |
| `E3MU_MLX_TF32` | unset | Set explicitly only to acknowledge intentional TF32 override and silence precision warnings |
| `E3MU_MLX_FUSED` | `auto` / `1` / `0` | Controls fused vmapped shared-forward MLX inference (`auto` enables on $`\ge 64\;\mathrm{GB}`$ Macs) |
| `TrainConfig.device` | `"auto"` / `"mlx"` / `"mps"` / `"cuda"` / `"cpu"` | Selects execution backend; `"auto"` prefers MLX on supported Apple Silicon when compatible |

---

## 5. Built-In Parity Verification Suites

`E3_miu_GNN.py` ships with dedicated inline MLX parity verification routines covering forward tensors, conservative forces, stresses, charge conditioning, optics, strain consistency, and second-order parameter gradients. Any modification to a Socket-v6 physics primitive must pass both the PyTorch deterministic suite and the Torch–MLX FP64/FP32 forward and VJP parity checks before release (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [TRAINING_AND_VALIDATION.md](TRAINING_AND_VALIDATION.md)).
