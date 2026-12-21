# Comparing PyTorch and Apple MLX

**Yufeng Zhan and Guohua Hu**

A fit to forces tests two parts of an implementation. The forward calculation differentiates the energy with respect to atomic positions. The optimizer then needs the derivative of the force loss with respect to the model weights. A comparison of energies alone would miss errors in this second step.

![One checkpoint supplies PyTorch and MLX execution paths, with separate comparisons of observables and parameter gradients.](assets/proposal/mlx-metal-dual-backend.png)

*Two calculations with the same weights.* PyTorch holds the model parameters and optimizer state. Apple MLX evaluates the selected operations on the Metal graphics processor or the CPU. A vector–Jacobian product (VJP) returns the parameter gradients to PyTorch.

## Choosing the execution path

The [device selector](../kernel/01_foundations/02_runtime.py) accepts `cpu`, `cuda`, `mps`, `mlx` and `auto`. Automatic selection checks CUDA and then Metal Performance Shaders (MPS), with the CPU as the default when neither is available. Choose `mlx` explicitly for the MLX engine.

| Device request | PyTorch tensors | Model calculation |
| --- | --- | --- |
| `cpu` | CPU | PyTorch CPU |
| `cuda` | CUDA | PyTorch CUDA |
| `mps` | MPS | PyTorch MPS, single precision |
| `mlx` | CPU | MLX Metal in single precision or MLX CPU in double precision |

A PyTorch tensor on the CPU is the expected input to [MLXEngine](../kernel/12_mlx/10_engine.py#L3). The [input adapter](../kernel/12_mlx/03_graph_inputs.py) assembles positions, periodic shifts, cell measures and charge constraints in unified memory. Changes in precision, array layout or index type can require a copy.

On Apple silicon, the following commands evaluate the same copper cluster on both paths. The [reference environment](REPRODUCIBILITY.md#environment) used MLX 0.32.4. The [runtime](../kernel/12_mlx/01_runtime.py) checks for MLX 0.22.0 or later and support for custom differentiation.

```bash
export MLX_ENABLE_TF32=0
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu predict "$model" coupling/cu4.xyz --device cpu --output cpu.json
python3 -m e3mu predict "$model" coupling/cu4.xyz --device mlx --output mlx.json
```

Set `MLX_ENABLE_TF32=0` before importing MLX to retain full single-precision inputs in the matrix products. The optional `E3MU_MLX_TF32` override takes precedence. With `E3MU_MLX_FUSED=auto`, shared forward evaluation can fuse four or more eligible rows on a Metal device with at least 64 GiB of memory. Setting this variable to `0` disables fusion. A value of `1` lowers the threshold to two rows.

## From a force to a parameter gradient

Write $`E_\theta(\mathbf r)`$ for the energy and $`\mathbf F_\theta=-\nabla_{\mathbf r}E_\theta`$ for its force. For a loss that depends on energy and force, the chain rule gives

```math
\nabla_\theta \mathcal L
=\frac{\partial \mathcal L}{\partial E}\nabla_\theta E_\theta
-\left(\frac{\partial\,\nabla_{\mathbf r}E_\theta}{\partial\theta}\right)^{\mathsf T}
\nabla_{\mathbf F}\mathcal L .
```

The second term contracts a mixed derivative with the sensitivity of the loss to each force component. The [autograd bridge](../kernel/12_mlx/09_pullback.py#L6) receives these sensitivities from PyTorch. The [MLX evaluation](../kernel/12_mlx/08_evaluation.py) computes the corresponding products and the bridge returns them in parameter order.

| Operation | Implementation |
| --- | --- |
| Atomic features | [Cartesian tensor contractions and scalar gates](../kernel/12_mlx/04_propagation.py) |
| Electric response | [Charge equilibration and induced dipoles](../kernel/12_mlx/05_electrostatics.py) |
| Mechanical and optical response | [Response calculations](../kernel/12_mlx/06_response.py) |
| Charge-dependent dispersion | [D4 energy and derivative bridge](../kernel/12_mlx/07_energy.py#L360) |
| Electronic and vibrational states | [Spectral operations](../kernel/12_mlx/01_runtime.py) and [quantum calculations](../kernel/10_scattering/09_quantum_window.py) |
| Portable ground-state calculation | [TorchScript models for SevenNet export](../kernel/12_mlx/11_torchscript.py) |

## Measured differences

The [figure calculation](assets/scripts/generate_kernel_figures.py) evaluates matching inputs and parameters in PyTorch and MLX. For each tensor $`X`$ it divides the largest absolute component difference by the largest absolute reference component, with a denominator floor of $`10^{-8}`$.

```math
\delta(X)=
\frac{\max_i\lvert X_i^{\mathrm{MLX}}-X_i^{\mathrm{PyTorch}}\rvert}
{\max\!\left(10^{-8},\,\max_i\lvert X_i^{\mathrm{PyTorch}}\rvert\right)} .
```

The forward columns report the maximum over the available energies, forces, dipoles and optical spectra. The gradient columns report the maximum over trainable parameter tensors. The test objective adds the total energy to 0.1 times the sum of squared force components. In the optical calculation it also includes 0.05 times each sum of squared linear and second-harmonic response components.

| Calculation | Double, forward | Double, gradient | Single, forward | Single, gradient |
| --- | ---: | ---: | ---: | ---: |
| Local energy of a sheet | 2.45 × 10⁻¹⁵ | 8.86 × 10⁻¹⁶ | 9.40 × 10⁻⁷ | 4.88 × 10⁻⁷ |
| Charge and spin with feedback | 4.52 × 10⁻¹⁵ | 3.72 × 10⁻¹² | 2.51 × 10⁻⁶ | 2.34 × 10⁻³ |
| Charge-conditioned local energy | 2.24 × 10⁻¹⁴ | 5.45 × 10⁻¹⁶ | 1.03 × 10⁻⁵ | 2.51 × 10⁻⁷ |
| Screened linear and second-harmonic response | 7.78 × 10⁻¹³ | 2.26 × 10⁻¹⁵ | 3.68 × 10⁻⁴ | 1.63 × 10⁻⁶ |

The [measurements](assets/generated/figure_provenance.json) used an Apple M5 Max with `MLX_ENABLE_TF32=0`. Double precision used the CPU on both paths. Single precision compared PyTorch on the CPU with MLX on Metal.

![Measured discrepancies in physical tests and backend comparisons.](assets/generated/physics-self-tests.png)

*Forward and derivative comparisons.* Two single-precision maxima exceed the 10⁻⁴ reference line. The charge and spin calculation gives 2.34 × 10⁻³ for parameter gradients. The optical calculation gives 3.68 × 10⁻⁴ for forward outputs. The [regression suite](REPRODUCIBILITY.md#regression-suite-and-data-flow) records a separate acceptance bound for each tested quantity.
