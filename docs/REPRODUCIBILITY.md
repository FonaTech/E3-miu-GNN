# Reproducibility, Deterministic Self-Checks, and Figure Provenance

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

The release separates the runtime kernel from its extended checks and data pipeline fixtures. Use the commands below to test the current checkout and store fresh results separately from the archived figures. The [release notice](../NOTICE.md) records the project attribution and the provenance of the accompanying data.

---

## 1. Software and Hardware Environment

### 1.1 Reference Verification Environment (December 2026)

- **Kernel source**: `E3_miu_GNN.py` (87,856-line unified Socket-v6 runtime kernel) + `tests/test_kernel_regression.py` (19,403-line companion regression suite)
- **PyTorch backend**: CPU / CUDA / Apple MPS (Float64 for deterministic invariance audits; Float32 for accelerated training)
- **Apple Silicon native backend**: `mlx` $`\ge 0.32`$ on Apple Silicon unified memory (verified on Apple M5 Max, 128 GB, GPU generation `g17`) with `MLX_ENABLE_TF32=0` pinned to prevent NAX TF32 mantissa truncation.

![One checkpoint branches into PyTorch and MLX execution paths with separate comparisons of observables and gradients.](assets/proposal/mlx-metal-dual-backend.png)

**Forward and reverse paths.** PyTorch and MLX read the same checkpoint and compute forces from the same energy function. Solid arrows carry the forward results, while dashed arrows follow the gradients back to the optimizer. The MLX bridge computes the vector-Jacobian product (VJP) that PyTorch uses for the backward pass. The archived tests compare forward observables and parameter gradients separately for each pair of matched calculations.

### 1.2 Environment Pinning for Strict FP32 Parity

On Apple M5+ hardware, export `MLX_ENABLE_TF32=0` **before** importing Python so Metal matrix multiplications run in full IEEE-754 float32 rather than 10-bit TF32:

```bash
export MLX_ENABLE_TF32=0
export MPLCONFIGDIR=/tmp/e3mu_mpl_cache
```

For fused vmapped inference on high-memory Macs ($`\ge 64\;\mathrm{GB}`$), `E3MU_MLX_FUSED=auto` is enabled automatically and can be toggled explicitly with `E3MU_MLX_FUSED=0` or `1`.

---

## 2. Deterministic verification

The runtime kernel contains the quick physics checks. The companion file `tests/test_kernel_regression.py` supplies the extended checks and the temporary datasets used for pipeline tests. Run these commands from the repository root with the dependencies in [requirements.txt](../requirements.txt).

```bash
python3 E3_miu_GNN.py self-test --quick --output build/core.json
python3 tests/test_kernel_regression.py --list
python3 tests/test_kernel_regression.py --pipeline --output build/regression.json
```

The command `python3 -m pytest -q` runs the same extended checks through the command-line interface. It checks report completeness, upper and lower bounds, and agreement between HDF5 and extended XYZ inputs.

The regression report pairs each numerical check with a threshold and a pass flag. Its `data_pipeline` section records the results of the integration tests. The available checks depend on the execution backends detected by the host.

---

## 3. Reproducing the documentation figures

The [figure generator](assets/scripts/generate_kernel_figures.py) records the source digests and numerical results in [figure_provenance.json](assets/generated/figure_provenance.json). The logarithmic bars in the symmetry plot use a display floor of `1e-19` for small residuals. The labels show the measured errors, including zeros, and the numerical record preserves their full precision.

```bash
export MLX_ENABLE_TF32=0
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py \
  --out-dir build/verification-figures
```

The command produces six figures at 300 dpi and includes backend measurements when MLX is available. The architecture diagram pairs source counts with a qualitative map of the operations each socket supports.

| Generated Asset | Live Kernel Sources Exercised |
| --- | --- |
| `docs/assets/generated/physics-self-tests.png` | `run_physics_self_tests(seed=7)`, 2×2 supercell $`Q\neq 0`$, centrosymmetric SHG, static Kleinman, static-optical closure, 2D sheet stress FD, and PyTorch vs MLX FP64/FP32 forward & VJP parity |
| `docs/assets/generated/optical-causal-kernel-and-dyson.png` | `_causal_interband_kernel`, `_retarded_threshold`, `_ipa_material_screen`, `_oscillator_factor`, `_subgap_interband_absorption_loss` |
| `docs/assets/generated/shg-bond-and-sectors.png` | `_shg_frequency_products`, live `MixedGranularityE3GNN` 2H vs 1T monolayers (`shg_bond_response=True`), `_shg_sector_basis` |
| `docs/assets/generated/multisource-alignment-and-charge.png` | `_solve_reference_offset_table` (`__default_shift__`), live `condition_charge=True` $`1\times 1`$ vs $`2\times 2`$ scaling, `asinh(x/50)` binding & 2D ionic scale sensitivity |
| `docs/assets/generated/dimensional-mechanics-and-calibration.png` | Live `PeriodicGeometry` 2D vacuum sweep ($`L_z \in [12, 32]\;\mathrm{\AA}`$), live `ElasticMechanicsSocket` Mandel PSD eigenvalues, train-calibrated Youden-$`J`$ zero-leakage threshold |
| `docs/assets/generated/kernel-architecture-scale.png` | AST-based source counts for the 87,856-line runtime and a map of 11 registered sockets. The optional `--baseline` argument adds a source comparison. |

---

## 4. Seed Policy, Split Hygiene, and Checkpoint Provenance

1. **Deterministic splits**: All canonical Neo, Composite, and `Mixed2DArchive` datasets embed explicit physical parent group IDs and deterministic train/val/test assignments so conformers, trajectories, field perturbations, and strain frames never leak across splits.
2. **Zero-leakage threshold calibration**: The metallic/insulating classification threshold $`\tau^*`$ is calibrated strictly on the training split and serialized directly into checkpoints (`UnifiedElectronicPrior.set_calibration`).
3. **Checkpoint self-description**: Every `.pt` checkpoint stores `ModelConfig`, `TrainConfig`, active socket declarations, per-source atomic reference offsets, calibration scalars, and schema version metadata so inference is reproducible without external configuration files.
