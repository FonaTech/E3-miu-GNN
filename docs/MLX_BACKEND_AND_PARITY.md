# Comparing PyTorch and Apple MLX

A fit to atomic forces depends on how a change in a model weight alters the slope of the energy surface. Two implementations can agree on the energy at a given geometry and still predict different force updates. Applying the same force residual to both models isolates the contribution of this mixed derivative to the parameter gradient.

![PyTorch and Apple MLX calculate energy and forces from the same checkpoint. The reverse paths return parameter gradients to one optimizer.](assets/proposal/mlx-metal-dual-backend.png)

**Figure 1. Energy, forces, and the parameter update.** PyTorch holds the optimizer state while the selected engine evaluates the energy and its position derivative. When Apple MLX computes the forces, a vector–Jacobian product (VJP) carries their loss sensitivities back to the PyTorch parameters. Both evaluations begin with the same graph and weights.

## Choosing the execution path

The [device selector](../kernel/01_foundations/02_runtime.py#L300) resolves a device for PyTorch tensors and chooses the implementation of the model calculation. Automatic selection checks CUDA and then Metal Performance Shaders (MPS), with the central processing unit (CPU) as the default when neither is available. Select `mlx` explicitly for the MLX engine.

**Table 1. Placement of model parameters and numerical operations for each device request.**

| Device request | PyTorch tensors | Default model calculation |
| --- | --- | --- |
| `cpu` | CPU | PyTorch on the CPU |
| `cuda` | CUDA | PyTorch on the selected CUDA device |
| `mps` | MPS | PyTorch on Metal in single precision |
| `mlx` | CPU | MLX on the Metal graphics processing unit (GPU) for single precision when available, MLX on the CPU for double precision |

PyTorch resolves a double-precision request on Metal Performance Shaders to single precision, whereas MLX preserves double precision on its CPU stream. Some single-precision calculations also use higher-precision host solvers for individual operations. The calculation record identifies which engine performed the operations and where PyTorch stored the tensors.

The [reference environment](REPRODUCIBILITY.md#environment) used MLX 0.32.4. The [runtime](../kernel/12_mlx/01_runtime.py#L387) checks for MLX 0.22.0 or later and support for custom differentiation. On Apple silicon, install MLX alongside the [project dependencies](API.md#installation) and set the matrix multiplication policy before starting Python.

```bash
python3 -m pip install "mlx==0.32.4"
export MLX_ENABLE_TF32=0
```

### Copper cluster at fixed geometry

The [automatic checkpoint rule](API.md#checkpoint-inspection) selects `ground_only` for the base potential. The two commands evaluate the same neutral cluster at zero applied field using the positions in `cu4.xyz`.

```bash
export MLX_ENABLE_TF32=0
mkdir -p build/coupling
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu predict "$model" coupling/cu4.xyz \
  --device cpu --output build/coupling/cpu.json
python3 -m e3mu predict "$model" coupling/cu4.xyz \
  --device mlx --output build/coupling/mlx.json
```

```python
import json
from pathlib import Path
import numpy as np

run = Path("build/coupling")
cpu = json.loads((run / "cpu.json").read_text())
mlx = json.loads((run / "mlx.json").read_text())
assert cpu["structure"] == mlx["structure"]
assert cpu["model"]["mode"] == "ground_only"
assert cpu["model"]["compute_engine"] == "torch"
assert mlx["model"]["compute_engine"] == "mlx"
for key in ("mode", "dtype", "total_charge", "electric_field_V_per_A"):
    assert cpu["model"][key] == mlx["model"][key]
for key in ("energy", "forces"):
    a = np.asarray(cpu["results"][key])
    b = np.asarray(mlx["results"][key])
    print(key, np.max(np.abs(a - b)), cpu["units"][key])
```

With single-precision weights on the Apple M5 Max, the absolute energy difference was 9.54 × 10⁻⁷ eV. The largest force difference over twelve Cartesian components was 3.93 × 10⁻⁶ eV/Å. Both records give `model.device="cpu"` for the tensors stored in host memory, with `model.compute_engine` identifying which implementation evaluated the energy.

### Engine selection in a Python process

[`compute_engine_scope`](../kernel/01_foundations/02_runtime.py#L69) selects `"torch"` or `"mlx"` for the enclosed model calls and restores the previous choice on exit. The scope changes the implementation of the forward call while the PyTorch model and input graph retain their existing placement.

The engine setting belongs to the Python process, so explicit scopes separate successive PyTorch and MLX calls within a program. Separate processes also isolate the numerical environment when testing different matrix multiplication policies.

## One checkpoint and two implementations

The [MLX engine](../kernel/12_mlx/10_engine.py#L3) binds to the PyTorch module on the first MLX call. It holds a weak reference to the model and a description of the active numerical operations. A change to the active sockets, orbital basis or field convention can change the [model fingerprint](../kernel/12_mlx/10_engine.py#L705) and cause the next call to rebuild the engine.

A training step ordinarily changes the weights without changing the architecture. The [synchronization routine](../kernel/12_mlx/10_engine.py#L65) checks each parameter and buffer using its version, storage identity, address, shape, stride, device and precision. A changed entry receives a new MLX array, while each pending derivative retains the arrays from its own forward call. Copying the module leaves it free to bind a new engine at the next evaluation.

### Unified memory and graph layout

The [input adapter](../kernel/12_mlx/03_graph_inputs.py) constructs the graph layout from the same atom indices, positions, periodic images and charge constraints used by PyTorch. It retains the graph membership of every atom and the edge ownership needed for reductions. The [structure example](INTERFACES.md#batched-graphs) illustrates these arrays for a molecular cluster and a periodic crystal.

On Apple silicon, the host processor and the graphics processor can address the same physical memory. To pass a tensor to MLX, the [array adapter](../kernel/12_mlx/07_energy.py#L285) first takes a NumPy view of a detached CPU tensor. It makes the input contiguous where necessary and converts ordinary 64-bit graph indices to 32-bit indices. Sharing physical memory still leaves the cost of a new allocation whenever the receiving operation requires a different data type or layout.

### The transpose of a neighbor sum

An edge with message $`m_e`$ contributes to the sum at the receiving site $`p(e)`$. The derivative of this sum assigns the same site sensitivity to each incoming edge. Summation by receiver and gathering by the same receiver index are adjoint operations,

```math
y_i=\sum_{e:\,p(e)=i}m_e,
\qquad
\frac{\partial L}{\partial m_e}=
\frac{\partial L}{\partial y_{p(e)}} .
```

Several images of one atom can contribute to the same neighbor list in a small periodic cell. Each image contributes a separate edge to the sum and receives its own term in the position derivative.

The [Metal reduction](../kernel/12_mlx/01_runtime.py#L571-L620) uses contiguous ranges of edges ordered by their owner, with an offset array in compressed sparse row form. The reverse rule for the [ordered gather](../kernel/12_mlx/02_linear_algebra.py#L97) uses a padded table for nearly regular coordination and grouped reductions for disparate neighbor counts. The same rule permits differentiation of the message reduction inside a force loss.

### Reusing random choices

A perturbation of an element descriptor enters both the energy and the derivatives of that energy. Using an independent draw on the reverse pass would evaluate the derivative at a different input. The [augmentation record](../kernel/12_mlx/07_energy.py#L319) preserves draws from the PyTorch CPU generator for reuse during differentiation, with separate records for the target and reference magnetic states.

## Parameter gradients of force losses

Let $`E_\theta(\mathbf r)`$ denote the energy at positions $`\mathbf r`$ for a model with parameters $`\theta`$. A loss on both energy and forces assigns a sensitivity to the energy and a vector sensitivity to each force,

```math
\overline E=\frac{\partial L}{\partial E},
\qquad
\overline{\mathbf F}=\nabla_{\mathbf F}L,
\qquad
\mathbf F=-\nabla_{\mathbf r}E_\theta .
```

Differentiating the loss along both paths gives the gradient that the optimizer applies to the model parameters,

```math
\nabla_\theta L=
\overline E\,\nabla_\theta E_\theta
-\left(\frac{\partial\,\nabla_{\mathbf r}E_\theta}
{\partial\theta}\right)^{\mathsf T}\overline{\mathbf F}.
```

The mixed derivative has one row per position component and one column per model parameter. Its transpose acts directly on the force sensitivities, yielding a parameter gradient without storing the full matrix.

On a fixed polarization branch, the Born effective charge is the negative mixed field–displacement derivative of the energy. A fit to that tensor requires a third derivative, since the mixed response also varies with the model weights. The [electric response calculation](../kernel/12_mlx/08_evaluation.py#L54-L78) selects the derivative rows that enter the measured components.

### Differentiating a constrained solve

Eliminating the uniform charge coordinate reduces charge equilibration to a symmetric positive definite system on neutral fluctuations. The [induced dipoles](PHYSICS.md#permanent-and-induced-dipoles) satisfy a second symmetric system in the space of vector components. In either case, a perturbation of the model can affect both the matrix $`A`$ and the driving term $`\mathbf b`$,

```math
A\mathbf x=\mathbf b,\qquad
A\,\mathrm d\mathbf x=\mathrm d\mathbf b-(\mathrm d A)\mathbf x .
```

The adjoint variable $`\boldsymbol\lambda`$ solves a second system driven by the sensitivity $`\overline{\mathbf x}=\nabla_{\mathbf x}L`$ of the loss to the solution. Substitution into the differential gives

```math
A^{\mathsf T}\boldsymbol{\lambda}=\overline{\mathbf x},
\qquad
\mathrm dL=\boldsymbol{\lambda}^{\mathsf T}\mathrm d\mathbf b
-\boldsymbol{\lambda}^{\mathsf T}(\mathrm d A)\mathbf x .
```

The [MLX reverse rule](../kernel/12_mlx/02_linear_algebra.py#L498-L503) returns $`\boldsymbol\lambda`$ for the driving term and $`-\boldsymbol\lambda\mathbf x^{\mathsf T}`$ for the matrix. Its composition with the symmetric matrix construction propagates gradients into the site hardness, polarizability and geometry. As the smallest eigenvalue approaches zero, a fixed perturbation of the inputs can produce a larger change in the solution. The stability shift measures the change in curvature, while the residual measures how closely the computed solution satisfies that system.

For the [neutral pair](COUPLING.md#a-neutral-pair-in-a-uniform-field), define $`\alpha_\parallel`$ as the dipole slope along the bond in e Å²/V. The slope equals the squared bond length divided by the curvature $`\kappa`$ along the charge-transfer coordinate. At fixed bond vector $`\mathbf d`$, a parameter that changes this curvature contributes

```math
\frac{\partial \alpha_{\parallel}}{\partial\theta}
=-\frac{\lVert\mathbf d\rVert^2}{\kappa^2}
  \frac{\partial\kappa}{\partial\theta}.
```

The derivative of the matrix supplies the entire response in this example because the driving term remains fixed. The [forward derivative](../kernel/12_mlx/02_linear_algebra.py#L507-L513) and reverse rule both evaluate the implicit dependence of the solution on $`A`$. For several sensitivities at once, the [matrix form](../kernel/12_mlx/02_linear_algebra.py#L517-L529) shares a Cholesky factor across the columns of the right-hand side.

### Joint differentiation of observables

The [evaluation plan](../kernel/12_mlx/08_evaluation.py#L54-L78) groups the energy and its first derivatives into one calculation. It can also request dipole derivatives, an ionic Hessian, component stresses, and a magnetic reference state. Forces derived from the total energy bypass the Bloch eigensystem and optical spectra, which have separate response objectives.

A measured response $`\mathbf y`$ can depend on several intermediate results that share the same set of model weights. For $`m`$ intermediate results, the forward calculation has the form

```math
\mathbf y=f(\mathbf u_1,\ldots,\mathbf u_m),
\qquad \mathbf u_j=\mathbf u_j(\theta).
```

In each partial derivative the reverse pass holds the remaining intermediates at their forward values. The chain rule sums these contributions in the same parameter space,

```math
\nabla_\theta L
=\sum_j
\left(\frac{\partial\mathbf u_j}{\partial\theta}\right)^{\mathsf T}
\left(\frac{\partial f}{\partial\mathbf u_j}\right)^{\mathsf T}
\nabla_{\mathbf y}L .
```

The PyTorch autograd function [`_MLXBridgeFunction`](../kernel/12_mlx/09_pullback.py#L6) returns tensors in a recorded order and receives one sensitivity for each selected output. Its [`_MLXTrainingCall`](../kernel/12_mlx/09_pullback.py#L170-L235) re-evaluates each contributing operation in turn with the remaining values fixed. MLX accumulates the partial gradients and returns each tensor to its original PyTorch parameter. PyTorch then applies gradient clipping, optimization and any moving average specified by the [training procedure](TRAINING_AND_VALIDATION.md).

A parameter with no path to the selected outputs differs from one whose contributions happen to cancel. The [reachability test](../kernel/10_scattering/05_phonon_mesh.py#L205) returns `None` for an unused parameter and a numerical gradient for a connected parameter. This distinction keeps AdamW from applying weight decay or momentum to a dormant head. A second backward call on the same saved calculation requires `retain_graph=True` on the earlier PyTorch derivative request.

### A gradient from a measured spectrum

An optical loss compares a calculated tensor on a photon grid with observations at the corresponding frequencies. The [objective](../kernel/05_response/05_objectives.py#L928) first selects the measured components and applies the recorded scale, mask and channel settings. The resulting loss is a scalar, yet its derivative has a component for every participating spectral value. A spectrum containing F photon energies and a complex three-by-three tensor at each energy has 18 × F real entries per graph.

For an eligible single-precision Metal calculation, the [compiled spectral program](../kernel/05_response/05_objectives.py#L903) evaluates the loss and its derivative in the predicted spectrum. The [saved derivative](../kernel/05_response/05_objectives.py#L914) returns to PyTorch in the original tensor shape. Other numerical paths can use the [scalar optical objective](../kernel/13_training/07_elastic_losses.py#L679), which differentiates a unit output sensitivity once. The outer loss weight then multiplies the saved derivative during the backward call.

This division separates the effect of the measurement convention from the derivative of the underlying optical model. A change in observation width can alter the spectral loss without changing the electronic pole parameters. The [response chapter](OPTICAL_RESPONSE.md) follows the same distinction from the causal response to a measured line shape.

### Electronic and phonon derivatives

Bloch energies, orbital coefficients and overlaps can enter several observables at the same wave vector. The [spectral functions](../kernel/12_mlx/01_runtime.py#L248) retain the forward eigensystem for use in the reverse calculation. A loss on eigenvalues alone has a different dependence on the eigenvectors from a loss on an orbital projection. The replay path records which of these derivatives the selected observables require.

For electron–phonon coupling (EPC), the [joint reverse calculation](../kernel/12_mlx/09_pullback.py#L90) collects the requested scattering responses in one VJP. It passes the sensitivities of the electronic intermediates to the ordinary parameter calculation. The sensitivities of the dynamical matrices enter a [phonon adjoint](../kernel/10_scattering/05_phonon_mesh.py#L341) in double precision on the CPU. The resulting parameter contributions rejoin the electronic derivatives in the working precision.

The [band and scattering calculation](QUANTUM_BAND_AND_EPC.md) uses the overlap as part of the basis definition. Displacing an atom can change both the Hamiltonian and the overlap. A comparison of derivatives in a moving basis therefore needs both inputs and the same convention for the electronic frame.

### Evaluation and training controls

The model's `eval()` setting controls training-dependent behavior such as descriptor perturbations. The forward argument `training=True` requests the derivative calculation needed for a parameter gradient. A controlled comparison can use both settings, as in the example below.

The [bridge](../kernel/12_mlx/10_engine.py#L456-L466) creates a PyTorch autograd node when training derivatives are requested, gradients are enabled and trainable parameters exist. Its differentiable inputs are those parameters. At evaluation time the engine calculates forces internally and preserves PyTorch's expected gradient flags on selected outputs. Read `out["forces"]` directly for a force calculation and activate the training bridge for the derivative of a force loss. An evaluation tensor's `requires_grad` flag alone does not describe a differentiable coordinate path across the two libraries.

## Comparing a force loss on the same graph

The example uses the [four-site copper cluster](../coupling/cu4.xyz), the supplied `0.43eV_atoms` checkpoint and the local potential. The scalar objective combines energy with 0.1 times the sum of squared force components in the model's numerical units. This choice exercises both terms of the gradient expression. The same loaded module serves both evaluations, and each receives a fresh copy of the input graph.

```python
import torch
import e3mu
import E3_miu_GNN as kernel
from ase.io import read

torch.manual_seed(41)
model = e3mu.load_checkpoint("models/base model with E-MAE 0.43eV_atoms.pt")
model.eval()
atoms = read("coupling/cu4.xyz")
cfg = kernel.Configuration(
    atomic_numbers=atoms.numbers, positions=atoms.positions,
    cell=atoms.cell.array, pbc=tuple(atoms.pbc),
    properties={"total_charge": 0.0}, property_weights={}
)
table = kernel.AtomicNumberTable(model.z_table_zs)
graph = kernel.AtomicData.from_config(cfg, z_table=table, cutoff=model.cfg.r_max)
named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

def measure(engine):
    batch = kernel._TGBatch.from_data_list([graph.clone()])
    with kernel.compute_engine_scope(engine):
        out = model(batch, training=True, compute_forces=True,
                    use_response_terms=False, retain_graph=True)
        energy, force = out["energy"], out["forces"]
        objective = energy.sum() + 0.1 * force.square().sum()
        gradients = torch.autograd.grad(
            objective, [p for _, p in named], allow_unused=True
        )
    return energy.detach(), force.detach(), gradients

def maximum(a, b):
    return (a.detach().double() - b.detach().double()).abs().max().item()

et, ft, gt = measure("torch")
em, fm, gm = measure("mlx")
errors = {}
for (name, p), a, b in zip(named, gt, gm):
    if a is None and b is None:
        continue
    a = torch.zeros_like(p) if a is None else a
    b = torch.zeros_like(p) if b is None else b
    errors[name] = maximum(a, b)

engine = kernel.mlx_engine_of(model)
print(kernel._mlx_caps().describe(), engine.stats)
print("Energy", maximum(et, em), "force", maximum(ft, fm))
print("Gradient", max(errors, key=errors.get), max(errors.values()))
print("Matrix multiplication", engine.matmul_error, engine.kernel_message)
```

One forward and one backward call to MLX on the Apple M5 Max gave the same single-precision energy as PyTorch. The largest absolute differences were 5.96 × 10⁻⁷ eV/Å in force and 3.81 × 10⁻⁶ in the loss gradient of `ground.core.layers.1.update.2.weight`.

### Independent perturbation of one weight

A direct change to a model weight tests the mixed derivative independently of either implementation's reverse rule. For this calculation the objective contains only the squared forces. The following code selects the entry with the largest absolute PyTorch derivative in the second interaction block's update matrix. Run it in a fresh process so double precision applies when the model and graph are constructed.

```python
import torch
from ase.io import read
import e3mu
import E3_miu_GNN as kernel

torch.set_default_dtype(torch.float64)
torch.manual_seed(41)
model = e3mu.load_checkpoint("models/base model with E-MAE 0.43eV_atoms.pt").double().eval()
atoms = read("coupling/cu4.xyz")
cfg = kernel.Configuration(
    atomic_numbers=atoms.numbers, positions=atoms.positions,
    cell=atoms.cell.array, pbc=tuple(atoms.pbc),
    properties={"total_charge": 0.0}, property_weights={}
)
graph = kernel.AtomicData.from_config(
    cfg, z_table=kernel.AtomicNumberTable(model.z_table_zs), cutoff=model.cfg.r_max
)
weight = model.ground.core.layers[1].update[2].weight

def force_loss():
    batch = kernel._TGBatch.from_data_list([graph.clone()])
    out = model(batch, training=True, compute_forces=True,
                use_response_terms=False, retain_graph=True)
    return 0.1 * out["forces"].square().sum()

with kernel.compute_engine_scope("torch"):
    derivative, = torch.autograd.grad(force_loss(), weight)
    ij = torch.unravel_index(derivative.abs().argmax(), derivative.shape)
    original = weight[ij].item()
    estimates = []
    try:
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            values = []
            for sign in (-1, 1):
                with torch.no_grad():
                    weight[ij] = original + sign*h
                values.append(force_loss().item())
            estimates.append((h, (values[1] - values[0]) / (2*h)))
    finally:
        with torch.no_grad():
            weight[ij] = original

print(tuple(i.item() for i in ij), derivative[ij].item(), estimates, flush=True)
with kernel.compute_engine_scope("mlx"):
    ml_gradient, = torch.autograd.grad(force_loss(), weight)
print(ml_gradient[ij].item(), (derivative - ml_gradient).abs().max().item())
```

At zero-based index (82, 6), both CPU implementations returned −1.98333416747 for the derivative of the force objective. Across the full weight matrix, the largest absolute difference was 2.05 × 10⁻¹⁵.

**Table 2. Centered differences for one entry in the second interaction block.**

| Weight increment | Centered derivative from perturbed PyTorch forces |
| ---: | ---: |
| 0.001 | −1.98333723616 |
| 0.0001 | −1.98333419815 |
| 0.00001 | −1.98333416783 |
| 0.000001 | −1.98333416768 |

Reducing the increment from 0.001 to 0.0001 cuts the discrepancy by a factor of about one hundred, as expected for a centered difference. At the smallest increments, roundoff in the difference between nearby losses limits further improvement.

### Differentiation through electric feedback

Training on forces differentiates the energy first in a displacement and then in a model parameter. A Born effective charge already involves both a displacement and an electric field, so fitting it requires a third derivative. When `film_zero_field=False`, the finite-field charge and potential enter the next atomic update and carry this derivative through layer normalization.

The differentiated normalization recomputes the mean and variance within the parameter graph. This preserves the response of the variance to a simultaneous change in field and geometry. A [directional test](../tests/test_electric_branch.py) contracts the training gradient with a unit perturbation of the modulation weights and compares it with two independent predictions. The test uses a parameter step of $`2\times10^{-5}`$ for the Born charge, piezoelectric response and polarizability.

## Measured differences

The [physical tests](assets/generated/figure_provenance.json) transform the inputs or perturb a coordinate and compare the result with a symmetry law or an analytic derivative. The backend tests fix the graph, weights, and objective, then change the numerical implementation.

![The left panel compares measured physical residuals with their tolerances. The right panel separates the forward and gradient discrepancies by precision.](assets/generated/physics-self-tests.png)

**Figure 2. Symmetry residuals and backend differences.** Panel a measures the margin below each tolerance on a logarithmic scale, with a plotting floor of 10⁻¹⁹. Panel b compares single (FP32) and double (FP64) precision with TensorFloat-32 (TF32) disabled. The horizontal lines mark scales of 10⁻⁴ and 10⁻¹¹. The tests include charge equilibration (QEq), finite differences (FD), and feature-wise linear modulation (FiLM) of the local potential energy surface (PES). Optical observables include the random phase approximation (RPA), second-harmonic generation (SHG), and the Thomas–Reiche–Kuhn (TRK) oscillator budget.

### Geometries and objectives

The [figure calculation](assets/scripts/generate_kernel_figures.py#L121) initializes the examples with seed 7 and casts each model to the selected precision before the paired evaluations. Replicating the sheet multiplies the charge in proportion to the number of atoms so that the intensive input stays fixed.

**Table 3. Systems used to compare physical outputs and parameter gradients.**

| Calculation | Geometry and active quantities |
| --- | --- |
| Local potential energy surface (PES) | A two-site Si–O sheet with periodic lengths of 4.2 Å, total charge +0.5 e and charge conditioning |
| Charge and spin with feedback | A neutral Fe pair with noncollinear spins, QEq and two feature-wise linear modulation (FiLM) updates in a field of (0.01, −0.02, 0.005) V Å⁻¹ |
| Charged supercell | A 2 × 2 replication of the same Si–O sheet with eight sites, total charge +2 e and the same local model |
| Optical response | A three-site Si–S sheet without inversion symmetry. The random phase approximation (RPA) uses nine photon energies from 0 to 4 eV. Second-harmonic generation (SHG) uses seven from 0 to 3 eV. |

The probe objective uses the same energy and force terms as the copper calculation. In the optical example it adds 0.05 times each sum of squared RPA and SHG components. The linear and nonlinear responses share the Thomas–Reiche–Kuhn (TRK) oscillator budget described in the [optical chapter](OPTICAL_RESPONSE.md).

For each nonempty tensor X with matching shape, the [comparison](assets/scripts/generate_kernel_figures.py#L317-L327) divides the largest absolute component difference by the largest absolute PyTorch component, with a denominator floor.

```math
\delta(X)=
\frac{\max_i\lvert X_i^{\mathrm{MLX}}-X_i^{\mathrm{PyTorch}}\rvert}
{\max\!\left(10^{-8},\,\max_i\lvert X_i^{\mathrm{PyTorch}}\rvert\right)} .
```

The forward statistic is the maximum over energies, forces, dipoles, and spectra present in each calculation. The gradient statistic takes the maximum over parameter tensors, assigning zero to a gradient absent on one side and omitting parameters unused on both sides. A second statistic measures the relative Euclidean error across the concatenated gradients $`g`$.

```math
\epsilon_g=\frac{\lVert g_\mathrm{MLX}-g_\mathrm{PyTorch}\rVert_2}{\lVert g_\mathrm{PyTorch}\rVert_2}.
```

**Table 4. Largest scaled tensor differences and relative errors in the full gradient on the Apple M5 Max.**

| Calculation | Precision | Forward maximum | Gradient maximum | Full gradient |
| --- | --- | ---: | ---: | ---: |
| Two-site sheet | FP64 | 2.45 × 10⁻¹⁵ | 8.86 × 10⁻¹⁶ | 1.39 × 10⁻¹⁶ |
| Charge and spin | FP64 | 5.22 × 10⁻¹⁵ | 1.74 × 10⁻¹¹ | 1.83 × 10⁻¹⁶ |
| Charged supercell | FP64 | 2.24 × 10⁻¹⁴ | 5.45 × 10⁻¹⁶ | 1.27 × 10⁻¹⁶ |
| Optical response | FP64 | 6.15 × 10⁻¹¹ | 3.89 × 10⁻¹⁵ | 1.29 × 10⁻¹⁶ |
| Two-site sheet | FP32 | 9.40 × 10⁻⁷ | 4.88 × 10⁻⁷ | 8.75 × 10⁻⁸ |
| Charge and spin | FP32 | 2.99 × 10⁻⁶ | 1.24 × 10⁻² | 1.18 × 10⁻⁷ |
| Charged supercell | FP32 | 1.03 × 10⁻⁵ | 2.51 × 10⁻⁷ | 8.91 × 10⁻⁸ |
| Optical response | FP32 | 3.68 × 10⁻⁴ | 1.40 × 10⁻⁶ | 7.96 × 10⁻⁸ |

The [measurements](assets/generated/figure_provenance.json) compare two CPU calculations in double precision and PyTorch on the CPU with MLX on Metal in single precision. In the neutral Fe pair, the largest scaled gradient discrepancy occurs in the electronegativity projection `response.chi_head.2.weight`. Its largest reference component is 9.41 × 10⁻¹¹, so the metric divides the absolute difference of 1.24 × 10⁻¹⁰ by the floor of 10⁻⁸. The corresponding error across all weights is 1.18 × 10⁻⁷.

A uniform shift of electronegativity contributes the shift times the net charge to the constrained energy. That contribution vanishes for this neutral structure. When assessing small charge sensitivities, compare the absolute residual to the intended weight update and repeat the same graph in double precision. In the optical calculation, the largest scaled forward difference belongs to the static dipole. The linear and second-harmonic spectra have single-precision differences of 3.67 × 10⁻⁷ and 2.68 × 10⁻⁷. Recording the absolute differences as well as the spectral and gradient norms preserves the scale of each observable.

## Computational cost and scaling

At fixed cutoff and channel count, the local model accumulates messages along directed edges. The edge count grows approximately linearly with the number of atoms at fixed density. Charge equilibration introduces an independent dense problem of dimension $`N-1`$, while three dipole components per atom give a $`3N`$-dimensional polarization problem. Storing either matrix requires quadratic space, and its direct factorization requires cubic work. Reusing a factorization reduces the cost of additional right-hand sides to quadratic order.

The [timing program](../tools/benchmarks/scaling.py) constructs finite nickel oxide clusters on a 2.2 Å grid with a 0.025 Å standard deviation in the coordinates. Nickel spins follow an in-plane spiral. The graph uses a 4 Å cutoff, eight radial functions, sixteen channels, and two interaction blocks. Seed 41 fixes the coordinates and weights for each comparison. The coupled calculation adds charge equilibration, induction, magnetic interactions, and feature modulation to the local potential. Molecular dispersion is a separate workload because the three-site terms allocate arrays that grow cubically with atom count.

The [MACE reference](../tools/benchmarks/rmd17.py) uses the same directed edges, cutoff, radial basis size, and two interactions. Its hidden representation contains sixteen channels each for scalars, polar vectors, and even rank-two tensors. The threefold symmetric contraction acts on the aggregated site features. The four-thread CPU comparison uses the same objective and Adam update for the two local models.

Each fresh process prepares its graph before two warmup calls, then synchronizes the device around each of five timed evaluations. Force evaluation includes the position derivative. A training step also differentiates the energy per atom plus 0.1 times the mean squared force and executes Adam at zero learning rate. This keeps the model fixed across the timing series.

```bash
python3 -m pip install -r tools/benchmarks/requirements.txt
python3 tools/benchmarks/scaling.py --threads 4 --warmup 2 --repeats 5 \
  --backends cpu mps mlx --stages ground coupled mace --out build/scaling
```

### Synchronized force and training times

The [recorded run](assets/experiments/scaling.json) used an Apple M5 Max with macOS 26.4.1, Python 3.10.20, PyTorch 2.10.0, and MLX 0.32.4. The PyTorch central processing unit (CPU) path used four threads. PyTorch Metal Performance Shaders (MPS) ran with automatic CPU fallback disabled. The MLX bridge transferred forces and parameter gradients to the host interface with TensorFloat-32 disabled. The E3-miu-GNN and MACE measurements used single precision.

![Force and training times grow more rapidly with size when the calculations include charge and induced dipoles.](assets/generated/backend-scaling.png)

**Figure 3. Timing on nickel oxide clusters.** Panels a and c compare local calculations on identical neighbor graphs. The MACE reference uses four CPU threads. Panels b and d add charge, induced dipoles, spin, and feedback. The median and range of five synchronized steps are shown at each size. Both axes are logarithmic. CPU denotes the central processing unit and MPS denotes Metal Performance Shaders.

**Table 5. Median time per step and throughput on the same prepared graph.** Throughput divides the number of atoms in one cluster by its median step time. The edge count includes both orientations.

| Atoms | Edges | Terms | Backend | Forces (ms) | Atoms/s | Training (ms) | Atoms/s |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 32 | 368 | Local | PyTorch CPU | 4.36 | 7,337 | 9.13 | 3,506 |
| 32 | 368 | Local | PyTorch MPS | 9.09 | 3,520 | 41.27 | 775 |
| 32 | 368 | Local | MLX Metal | 4.77 | 6,711 | 14.83 | 2,158 |
| 32 | 368 | MACE | PyTorch CPU | 9.32 | 3,433 | 25.45 | 1,257 |
| 32 | 368 | Coupled | PyTorch CPU | 31.64 | 1,011 | 72.89 | 439 |
| 32 | 368 | Coupled | PyTorch MPS | 182.12 | 176 | 362.12 | 88 |
| 32 | 368 | Coupled | MLX Metal | 26.15 | 1,224 | 101.41 | 316 |
| 128 | 2,072 | Local | PyTorch CPU | 11.90 | 10,759 | 24.85 | 5,152 |
| 128 | 2,072 | Local | PyTorch MPS | 9.29 | 13,772 | 33.26 | 3,849 |
| 128 | 2,072 | Local | MLX Metal | 6.18 | 20,713 | 11.91 | 10,751 |
| 128 | 2,072 | MACE | PyTorch CPU | 23.94 | 5,346 | 74.23 | 1,724 |
| 128 | 2,072 | Coupled | PyTorch CPU | 97.03 | 1,319 | 225.30 | 568 |
| 128 | 2,072 | Coupled | PyTorch MPS | 166.05 | 771 | 331.16 | 387 |
| 128 | 2,072 | Coupled | MLX Metal | 29.32 | 4,365 | 102.51 | 1,249 |
| 512 | 10,136 | Local | PyTorch CPU | 36.28 | 14,111 | 78.03 | 6,561 |
| 512 | 10,136 | Local | PyTorch MPS | 8.52 | 60,107 | 31.06 | 16,485 |
| 512 | 10,136 | Local | MLX Metal | 6.81 | 75,189 | 17.82 | 28,733 |
| 512 | 10,136 | MACE | PyTorch CPU | 89.26 | 5,736 | 244.88 | 2,091 |
| 512 | 10,136 | Coupled | PyTorch CPU | 739.17 | 693 | 2,147.48 | 238 |
| 512 | 10,136 | Coupled | PyTorch MPS | 340.36 | 1,504 | 790.56 | 648 |
| 512 | 10,136 | Coupled | MLX Metal | 162.81 | 3,145 | 621.56 | 824 |
| 1,024 | 21,240 | Local | PyTorch CPU | 62.13 | 16,483 | 133.20 | 7,688 |
| 1,024 | 21,240 | Local | PyTorch MPS | 10.32 | 99,223 | 33.53 | 30,542 |
| 1,024 | 21,240 | Local | MLX Metal | 10.07 | 101,660 | 24.79 | 41,310 |
| 1,024 | 21,240 | MACE | PyTorch CPU | 195.14 | 5,247 | 524.86 | 1,951 |
| 1,024 | 21,240 | Coupled | PyTorch CPU | 4,201.76 | 244 | 12,687.27 | 81 |
| 1,024 | 21,240 | Coupled | PyTorch MPS | 1,149.56 | 891 | 3,046.46 | 336 |
| 1,024 | 21,240 | Coupled | MLX Metal | 826.11 | 1,240 | 3,225.56 | 317 |

For the 32-atom cluster, local force evaluation took 4.36 ms on the CPU, 9.09 ms on MPS, and 4.77 ms on MLX. The corresponding CPU time for MACE was 9.32 ms. At 1,024 atoms the E3-miu-GNN and MACE force calculations on the CPU took 62.13 and 195.14 ms, respectively, on a graph of 21,240 directed edges.

Doubling the system from 512 to 1,024 atoms increases the dimension of the induced-dipole matrix from 1,536 to 3,072. The coupled MLX calculation took 5.07 times as long for forces and 5.19 times as long for training. Several right-hand sides can share a factorization within one step, but atomic displacements change the matrix itself.

The first warmup records the output arrays and, for training, the concatenated parameter gradient. Relative to the PyTorch CPU calculation, the largest relative Euclidean differences for coupled forces were $`5.39\times10^{-5}`$ on MPS and $`6.68\times10^{-5}`$ on MLX. The corresponding maxima for gradients were $`8.96\times10^{-7}`$ and $`1.00\times10^{-6}`$. All charge and induction stability shifts vanished in these calculations.

### Process and device memory

**Table 6. Memory in mebibytes for steps that differentiate forces.** The process measurement gives the peak resident set size (RSS) since process startup. The MPS column gives the largest driver allocation sampled after a timed step. The MLX column gives the peak reported by the MLX allocator after resetting the counter at the end of warmup.

| Atoms | Terms | CPU RSS | MPS RSS | MLX RSS | MPS driver | MLX allocator |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Local | 716 | 836 | 715 | 36 | 17 |
| 32 | MACE | 798 | — | — | — | — |
| 32 | Coupled | 789 | 1,022 | 809 | 76 | 33 |
| 128 | Local | 778 | 884 | 786 | 100 | 85 |
| 128 | MACE | 918 | — | — | — | — |
| 128 | Coupled | 1,083 | 962 | 887 | 413 | 296 |
| 512 | Local | 1,113 | 842 | 727 | 302 | 396 |
| 512 | MACE | 1,212 | — | — | — | — |
| 512 | Coupled | 3,752 | 1,015 | 1,496 | 3,152 | 3,261 |
| 1,024 | Local | 1,256 | 840 | 751 | 1,170 | 756 |
| 1,024 | MACE | 1,764 | — | — | — | — |
| 1,024 | Coupled | 10,383 | 1,075 | 2,267 | 10,683 | 9,156 |

On Apple Silicon, device buffers and host tensors use a common physical memory pool. Adding the process and device counters can count the same storage twice. The driver sample describes memory retained at a step boundary, while an allocator peak can include transient allocations within the step. The measurement record includes all three storage metrics for force evaluation where available.

## Precision and memory controls

The [capability record](../kernel/12_mlx/01_runtime.py#L387) retains the MLX version, device name, architecture, reported memory and recommended working set. It also checks the availability of custom derivatives, Metal kernels, compilation and activation checkpointing. The runtime checks the installed features directly when selecting an implementation.

The [matrix multiplication probe](../kernel/12_mlx/01_runtime.py#L518) multiplies a 64 × 64 matrix by a 64 × 8 matrix on the GPU in single precision. It compares the result with a double-precision NumPy product of the original random arrays. The maximum absolute discrepancy divided by the largest absolute reference entry was 2.14 × 10⁻⁷ in the copper run.

At initialization the engine issues a warning if this ratio exceeds 10⁻⁵ and the user has supplied no explicit `E3MU_MLX_TF32` override. The probe measures matrix multiplication in the current process, where another library may already have initialized the device. Start a fresh process after changing the multiplication policy to ensure that the new settings apply before initialization.

**Table 7. Precision, memory, and execution settings read by the MLX runtime.**

| Variable | Effect on the calculation |
| --- | --- |
| `MLX_ENABLE_TF32` | The importer supplies `0` if the variable is absent. Set it before starting Python for the reference protocol. |
| `E3MU_MLX_TF32` | If supplied, this project-level override sets `MLX_ENABLE_TF32` before the first MLX import. Values `1`, `true`, `yes` and `on` enable the alternative precision. |
| `E3MU_MLX_DEVICE=cpu` | Run the model on the MLX CPU stream even in single precision. |
| `E3MU_MLX_METAL_KERNELS=0` | Disable the optional custom Metal reduction kernel for a diagnostic comparison. |
| `E3MU_MLX_CACHE_LIMIT_MB` | Set the MLX buffer cache limit in units of 2²⁰ bytes. The limit concerns reusable buffers, separate from live arrays. |
| `E3MU_MLX_FUSED` | Select automatic (`auto`), explicitly enabled (`1`) or disabled (`0`) fusion for eligible inference operations. |

The [startup check](../kernel/12_mlx/02_linear_algebra.py#L149) compares the optional Metal segment kernel with indexed addition. A mismatch of 10⁻⁴ or more in that test disables the custom path. The threshold applies to the segment reduction, while the physical identities and gradients have separate acceptance criteria.

The [cache policy](../kernel/12_mlx/01_runtime.py#L491) requests one eighth of reported system memory, bounded between 1 and 2 GiB, when the runtime offers a cache setter. With no reported memory size the request is 2 GiB. The amount of live storage depends on graph size, requested derivative rows and the retained forward states.

### Sharing one forward calculation

During inference, a force or stress calculation can share its energy evaluation with other compatible derivative rows. The [fused calculation](../kernel/12_mlx/08_evaluation.py#L334) applies a vectorized pullback to several sensitivities. It trades storage for those simultaneous rows against repeated evaluation of their shared inputs.

In automatic mode, the [selection rule](../kernel/12_mlx/10_engine.py#L116) requires at least four eligible rows, single-precision Metal execution and at least 64 GiB of reported system memory. Explicit activation lowers the minimum to two rows. The count refers to derivative rows within a calculation, independently of the number of structures in the batch.

The eligible jobs include a base energy derivative, dipole components and selected stress contributions. The fully coupled `mixed` path, descriptor augmentation and the molecular dispersion bridge use separate evaluations. The training bridge also follows its own derivative plan.

### Operations by physical subsystem

**Table 8. Derivative paths for the principal calculations.**

| Physical calculation | Implementation and derivative route |
| --- | --- |
| Local energy and charge conditioning | [Cartesian contractions and scalar gates](../kernel/12_mlx/04_propagation.py) on the shared graph |
| Electrostatics and induced dipoles | [Boundary-dependent Coulomb kernels and symmetric solves](../kernel/12_mlx/05_electrostatics.py) |
| Magnetic order and feedback | [Site and pair features, bounded modulation and energy assembly](../kernel/12_mlx/07_energy.py#L3) |
| Dispersion | [Molecular D4](../kernel/12_mlx/07_energy.py#L365) uses the host implementation with custom derivatives. [Periodic D4](../kernel/11_energy/06_dispersion.py#L99) uses a shared array formulation. |
| Mechanical and optical response | [Tensor readouts](../kernel/12_mlx/06_response.py) and [field and strain derivative rows](../kernel/12_mlx/08_evaluation.py) |
| Electronic bands | [Bloch spectral operations](../kernel/12_mlx/01_runtime.py#L147) and the [quantum window](../kernel/10_scattering/09_quantum_window.py) |
| Electron–phonon coupling | [Joint observable pullback and phonon adjoint](../kernel/12_mlx/09_pullback.py#L90) |
| External local potential | [TorchScript model for SevenNet-style inputs](COUPLING.md#sevennet-style-interoperability), exported from the PyTorch checkpoint |

## Repeating the numerical checks

The [physical self-tests](../kernel/15_execution/06_self_tests.py#L215-L224) include spin energy, magnetic moment and field comparisons when MLX is available. The first command below selects the short test. The [figure script](assets/scripts/generate_kernel_figures.py#L124) runs the extended tests, adds the paired numerical comparisons and saves the measurements alongside the plot.

```bash
export MLX_ENABLE_TF32=0
mkdir -p build/backend
python3 E3_miu_GNN.py self-test --quick --seed 7 \
  --output build/backend/physical.json
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py --only fig1 --out-dir build/backend/figures
```

The paired results appear in `figure_provenance.json` under `figures.physics_self_tests.panel_b_mlx_parity`. The [complete reproduction procedure](REPRODUCIBILITY.md) records the input files, software versions and separate physical tests.
