# Comparing PyTorch and Apple MLX

**Yufeng Zhan and Guohua Hu**

A fit to atomic forces tests two derivatives of the energy. The forward calculation differentiates the energy in position space to obtain the forces. Optimization then requires the derivative of the force loss in parameter space. Two implementations can agree on the energy at a geometry and differ in either derivative.

The highlighted points on the energy and force curves below refer to the same atomic displacement. The solid arrows follow the calculation from one set of weights to those observables. The dashed arrows carry information about the force error back to the weights. At the right, each circle denotes a calculated observable and each square denotes a parameter gradient.

![PyTorch and Apple MLX calculate energy and forces from the same checkpoint. The reverse paths return parameter gradients to one optimizer.](assets/proposal/mlx-metal-dual-backend.png)

*Two calculations with the same weights.* PyTorch stores the parameters and the optimizer state. Apple MLX evaluates the selected operations and returns a vector–Jacobian product (VJP) to PyTorch. The comparison pairs the observables and the gradients separately.

[Device selection](#choosing-the-execution-path) · [Force gradients](#from-a-force-to-a-parameter-gradient) · [Reproducible calculation](#comparing-a-force-loss-on-the-same-graph) · [Numerical results](#measured-differences) · [Runtime controls](#precision-and-memory-controls)

## Choosing the execution path

The [device selector](../kernel/01_foundations/02_runtime.py#L300) resolves a device for PyTorch tensors and chooses the implementation of the model calculation. Automatic selection checks CUDA and then Metal Performance Shaders (MPS), with the central processing unit (CPU) as the default when neither is available. Select `mlx` explicitly for the MLX engine.

| Device request | PyTorch tensors | Default model calculation |
| --- | --- | --- |
| `cpu` | CPU | PyTorch on the CPU |
| `cuda` | CUDA | PyTorch on the selected CUDA device |
| `mps` | MPS | PyTorch on Metal in single precision |
| `mlx` | CPU | MLX on the Metal graphics processing unit (GPU) for single precision when available, MLX on the CPU for double precision |

A request for double precision on MPS resolves to single precision. With MLX the same request selects its CPU stream and preserves double precision. Some operators also use a higher-precision host calculation inside a single-precision run. The precision of the model weights and the device of a particular solver are separate parts of the numerical protocol.

The [reference environment](REPRODUCIBILITY.md#environment) used MLX 0.32.4. The [runtime](../kernel/12_mlx/01_runtime.py#L387) checks for MLX 0.22.0 or later and support for custom differentiation. On Apple silicon, install MLX alongside the [project dependencies](API.md#installation) and set the matrix multiplication policy before starting Python.

```bash
python3 -m pip install "mlx==0.32.4"
export MLX_ENABLE_TF32=0
```

### A coupled prediction on the copper cluster

Both commands read a neutral cluster at zero applied field without a supplied spin array. The [automatic checkpoint rule](API.md#checkpoint-inspection) selects `full_coupled` for this file, activating charge equilibration and induced dipoles.

```bash
export MLX_ENABLE_TF32=0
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
for key in ("mode", "dtype", "total_charge", "electric_field_V_per_A"):
    assert cpu["model"][key] == mlx["model"][key]
for key in ("energy", "forces"):
    a = np.asarray(cpu["results"][key])
    b = np.asarray(mlx["results"][key])
    print(key, np.max(np.abs(a - b)), cpu["units"][key])
```

In single precision on the Apple M5 Max, the absolute energy difference was 2.19 × 10⁻⁵ eV. The largest difference in a force component was 1.18 × 10⁻⁴ eV Å⁻¹. The JSON records both give `model.device="cpu"` because that field describes the PyTorch tensors. Retain the command or the requested backend alongside each record. The in-process experiment below also inspects the engine's forward and backward counters.

### Engine selection in a Python process

[`compute_engine_scope`](../kernel/01_foundations/02_runtime.py#L69) selects an engine for the enclosed model calls and restores the previous choice on exit. Its arguments are `"torch"` and `"mlx"`. The scope changes the implementation of the forward call while the PyTorch model and input graph retain their existing placement.

The engine setting belongs to the Python process, so explicit scopes separate successive PyTorch and MLX calls within a program. Separate processes also isolate the numerical environment when testing different matrix multiplication policies.

## One checkpoint and two implementations

The [MLX engine](../kernel/12_mlx/10_engine.py#L3) binds to the PyTorch module on the first MLX call. It holds a weak reference to the model and a description of the active numerical operations. A change to the active sockets, orbital basis or field convention can change the [model fingerprint](../kernel/12_mlx/10_engine.py#L691) and cause the next call to rebuild the engine.

A training step ordinarily changes the weights without changing the architecture. The [synchronization routine](../kernel/12_mlx/10_engine.py#L65) checks each parameter and buffer using its version, storage identity, address, shape, stride, device and precision. A changed entry receives a new MLX array, while each pending derivative retains the arrays from its own forward call. Copying the module leaves it free to bind a new engine at the next evaluation.

### Unified memory and graph layout

The [input adapter](../kernel/12_mlx/03_graph_inputs.py) constructs the graph layout from the same atom indices, positions, periodic images and charge constraints used by PyTorch. It retains the graph membership of every atom and the edge ownership needed for reductions. The [structure example](INTERFACES.md#batched-graphs) illustrates these arrays for a molecular cluster and a periodic crystal.

Apple silicon lets both processors access system memory. The [array adapter](../kernel/12_mlx/07_energy.py#L280) matches the array layout and data type to each library. It takes a NumPy view of a detached CPU tensor, makes the input contiguous where necessary and constructs the MLX array. The adapter converts ordinary 64-bit graph indices to 32-bit indices. A dtype conversion, a change in memory layout or a transfer from another device can allocate a new array.

### The transpose of a neighbor sum

Suppose an edge contributes message m to a receiving atom. Gathering a site feature and summing edge messages are adjoint operations. For an edge-to-site assignment p, the forward sum and its reverse action are

```math
y_i=\sum_{e:\,p(e)=i}m_e,
\qquad
\frac{\partial L}{\partial m_e}=
\frac{\partial L}{\partial y_{p(e)}} .
```

The reverse of a gather likewise adds the contributions from every copy of the same site. This case occurs repeatedly in a periodic graph because several images can refer to one atom. Losing one occurrence would change the force on that atom even if the gathered forward values agreed.

The [Metal reduction](../kernel/12_mlx/01_runtime.py#L571-L620) uses contiguous ranges of edges ordered by their owner, with an offset array in compressed sparse row form. The reverse rule for the [ordered gather](../kernel/12_mlx/02_linear_algebra.py#L97) uses a padded table for nearly regular coordination and grouped reductions for disparate neighbor counts. The same rule permits differentiation of the message reduction inside a force loss.

### Reusing random choices

A training pass can perturb the chemical descriptors of selected elements. Repeating the calculation with a fresh perturbation would differentiate a different input. The [augmentation record](../kernel/12_mlx/07_energy.py#L314) saves draws from the PyTorch CPU generator and reuses them when a derivative requires another evaluation. The target and reference magnetic streams carry separate records.

## From a force to a parameter gradient

Let the energy depend on positions r and parameters θ. For a loss depending on energy and forces, write the sensitivities of the loss to its inputs as

```math
\overline E=\frac{\partial L}{\partial E},
\qquad
\overline{\mathbf F}=\nabla_{\mathbf F}L,
\qquad
\mathbf F=-\nabla_{\mathbf r}E_\theta .
```

The derivative required by the optimizer is

```math
\nabla_\theta L=
\overline E\,\nabla_\theta E_\theta
-\left(\frac{\partial\,\nabla_{\mathbf r}E_\theta}
{\partial\theta}\right)^{\mathsf T}\overline{\mathbf F}.
```

The second term contracts the mixed position–parameter derivative against one vector of force sensitivities. Forming the dense matrix would require one row per position component and one column per parameter. A vector–Jacobian product computes the contraction directly from the force sensitivities supplied by the loss.

A Born effective charge combines a field derivative and a position derivative of the energy, with a periodic contribution where required. Its training loss can require a third derivative that also acts on the weights. The [electric response calculation](../kernel/12_mlx/08_evaluation.py#L52) requests just the derivative rows needed for those observables.

### Differentiating a constrained solve

The charge calculation eliminates the uniform charge coordinate before solving a symmetric positive-definite system. The [induced-dipole calculation](COUPLING.md#energy-decomposition) also reduces to a symmetric linear system. For either system let A be the reduced matrix and let x solve the equation below.

```math
A\mathbf x=\mathbf b,\qquad
A\,\mathrm d\mathbf x=\mathrm d\mathbf b-(\mathrm d A)\mathbf x .
```

Given the sensitivity of the loss to x, the adjoint variable λ solves a second system with the transposed coefficient matrix. Substitution into the differential gives

```math
A^{\mathsf T}\boldsymbol{\lambda}=\overline{\mathbf x},
\qquad
\mathrm dL=\boldsymbol{\lambda}^{\mathsf T}\mathrm d\mathbf b
-\boldsymbol{\lambda}^{\mathsf T}(\mathrm d A)\mathbf x .
```

The [MLX reverse rule](../kernel/12_mlx/02_linear_algebra.py#L498-L503) returns λ for the right-hand side and the negative outer product of λ and x for the matrix. Its composition with the symmetric matrix construction propagates gradients into the site hardness, polarizability and geometry. As the smallest eigenvalue approaches zero, a fixed perturbation of the inputs can produce a larger change in the solution. The stability shift and the linear-system residual describe different aspects of this calculation.

For the [neutral pair](COUPLING.md#a-neutral-pair-in-a-uniform-field), the longitudinal charge response equals the squared bond length divided by the charge-transfer curvature. If a parameter θ changes that curvature at fixed bond vector, the derivative of the longitudinal response is

```math
\frac{\partial \alpha_{\parallel}}{\partial\theta}
=-\frac{\lVert\mathbf d\rVert^2}{\kappa^2}
  \frac{\partial\kappa}{\partial\theta}.
```

Holding the factorized matrix fixed throughout differentiation would erase this term. The [forward derivative](../kernel/12_mlx/02_linear_algebra.py#L507-L513) and reverse rule both evaluate the implicit dependence of the solution on A. For several sensitivities at once, the [matrix form](../kernel/12_mlx/02_linear_algebra.py#L517-L529) shares a Cholesky factor across the columns of the right-hand side.

### Observable derivatives and the training call

Different observables in the same prediction can require distinct combinations of energy derivatives. The [evaluation plan](../kernel/12_mlx/08_evaluation.py#L52) assigns the base energy and its first derivatives to a common calculation. It can add dipole derivatives, periodic charge transport, an ionic Hessian, component stresses and a magnetic reference state. An energy derivative can skip the band eigensystem and the optical spectrum because neither adds a potential-energy term.

For joint training, let each intermediate result be a function of the same weights. Write y for the final observable assembled from these results.

```math
\mathbf y=f(\mathbf u_1,\ldots,\mathbf u_m),
\qquad \mathbf u_j=\mathbf u_j(\theta).
```

The reverse pass holds all other intermediates at their forward values when differentiating each contribution. The chain rule then gives the total derivative in parameter space.

```math
\nabla_\theta L
=\sum_j
\left(\frac{\partial\mathbf u_j}{\partial\theta}\right)^{\mathsf T}
\left(\frac{\partial f}{\partial\mathbf u_j}\right)^{\mathsf T}
\nabla_{\mathbf y}L .
```

The PyTorch autograd function [`_MLXBridgeFunction`](../kernel/12_mlx/09_pullback.py#L6) returns tensors in a recorded order and receives one sensitivity for each selected output. Its [`_MLXTrainingCall`](../kernel/12_mlx/09_pullback.py#L170-L192) re-evaluates each contributing operation in turn with the remaining values fixed. MLX accumulates the partial gradients and returns each tensor to its original PyTorch parameter. PyTorch then applies gradient clipping, optimization and any moving average specified by the [training procedure](TRAINING_AND_VALIDATION.md).

A parameter with no path to the selected outputs differs from one whose contributions happen to cancel. The [reachability test](../kernel/10_scattering/05_phonon_mesh.py#L205) returns `None` for an unused parameter and a numerical gradient for a connected parameter. This distinction keeps AdamW from applying weight decay or momentum to a dormant head. A second backward call on the same saved calculation requires `retain_graph=True` on the earlier PyTorch derivative request.

### A gradient from a measured spectrum

An optical loss compares a calculated tensor on a photon grid with observations at the corresponding frequencies. The [objective](../kernel/05_response/05_objectives.py#L928) first selects the measured components and applies the recorded scale, mask and channel settings. The resulting loss is a scalar, yet its derivative has a component for every participating spectral value. A spectrum containing F photon energies and a complex three-by-three tensor at each energy has 18 × F real entries per graph.

For an eligible single-precision Metal calculation, the [compiled spectral program](../kernel/05_response/05_objectives.py#L903) evaluates the loss and its derivative in the predicted spectrum. The [saved derivative](../kernel/05_response/05_objectives.py#L914) returns to PyTorch in the original tensor shape. Other numerical paths can use the [scalar optical objective](../kernel/13_training/07_elastic_losses.py#L674), which differentiates a unit output sensitivity once. The outer loss weight then multiplies the saved derivative during the backward call.

This division separates the effect of the measurement convention from the derivative of the underlying optical model. A change in observation width can alter the spectral loss without changing the electronic pole parameters. The [response chapter](OPTICAL_RESPONSE.md) follows the same distinction from the causal response to a measured line shape.

### Electronic and phonon derivatives

Bloch energies, orbital coefficients and overlaps can enter several observables at the same wave vector. The [spectral functions](../kernel/12_mlx/01_runtime.py#L248) retain the forward eigensystem for use in the reverse calculation. A loss on eigenvalues alone has a different dependence on the eigenvectors from a loss on an orbital projection. The replay path records which of these derivatives the selected observables require.

For electron–phonon coupling (EPC), the [joint reverse calculation](../kernel/12_mlx/09_pullback.py#L90) collects the requested scattering responses in one VJP. It passes the sensitivities of the electronic intermediates to the ordinary parameter calculation. The sensitivities of the dynamical matrices enter a [phonon adjoint](../kernel/10_scattering/05_phonon_mesh.py#L341) in double precision on the CPU. The resulting parameter contributions rejoin the electronic derivatives in the working precision.

The [band and scattering calculation](QUANTUM_BAND_AND_EPC.md) uses the overlap as part of the basis definition. Displacing an atom can change both the Hamiltonian and the overlap. A comparison of derivatives in a moving basis therefore needs both inputs and the same convention for the electronic frame.

### Evaluation and training controls

The model's `eval()` setting controls training-dependent behavior such as descriptor perturbations. The forward argument `training=True` requests the derivative calculation needed for a parameter gradient. A controlled comparison can use both settings, as in the example below.

The [bridge](../kernel/12_mlx/10_engine.py#L443-L453) creates a PyTorch autograd node when training derivatives are requested, gradients are enabled and trainable parameters exist. Its differentiable inputs are those parameters. At evaluation time the engine calculates forces internally and preserves PyTorch's expected gradient flags on selected outputs. Read `out["forces"]` directly for a force calculation and activate the training bridge for the derivative of a force loss. An evaluation tensor's `requires_grad` flag alone does not describe a differentiable coordinate path across the two libraries.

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

The single-precision run on the Apple M5 Max recorded one MLX forward call and one backward call. Both implementations returned the same energy. The largest absolute force-component difference was 5.96 × 10⁻⁷ eV Å⁻¹. The largest absolute parameter-gradient difference was 3.81 × 10⁻⁶ in `ground.core.layers.1.update.2.weight` for this objective.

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

Both CPU implementations gave −1.98333416747 for the derivative at row 82 and column 6 under zero-based indexing. The comparison also covers the other entries of the matrix. The maximum absolute difference over the complete block was 2.05 × 10⁻¹⁵ for this numerical loss.

| Weight increment | Centered derivative from perturbed PyTorch forces |
| ---: | ---: |
| 0.001 | −1.98333723616 |
| 0.0001 | −1.98333419815 |
| 0.00001 | −1.98333416783 |
| 0.000001 | −1.98333416768 |

Reducing the increment by a factor of ten from 0.001 to 0.0001 reduces the absolute discrepancy by approximately a factor of one hundred. This is the leading quadratic dependence of the centered difference. At the smallest increments, subtraction of nearby losses limits the gain in precision.

## Measured differences

The [backend comparison](assets/generated/figure_provenance.json) uses four controlled calculations with the same inputs and parameters on both paths. Panel a measures physical identities in double precision, with longer bars indicating larger margins below the assigned tolerances. In panel b a taller bar marks a larger relative difference between the two implementations.

![The left panel compares measured physical residuals with their tolerances. The right panel separates the forward and gradient discrepancies by precision.](assets/generated/physics-self-tests.png)

*Physical identities and numerical parity.* The left scale uses a plotting floor of 10⁻¹⁹. Labels give residuals before applying the floor. The right panel compares single (FP32) and double (FP64) precision with TensorFloat-32 (TF32) disabled. The dashed and dotted lines mark reference discrepancies of 10⁻¹¹ and 10⁻⁴.

The left panel combines rotation, reflection, time reversal, charge equilibration (QEq), finite differences (FD) of forces and stress, charged-cell replication and optical symmetry tests. A symmetry test compares one calculation with its transformed counterpart. A backend comparison instead holds the physical inputs fixed and changes the numerical implementation.

### Geometries and objectives

The [figure calculation](assets/scripts/generate_kernel_figures.py#L121) initializes the examples with seed 7. Each realized model is copied into the selected precision before the paired evaluations. The sheet and its replication share the same charge per atom.

| Calculation | Geometry and active quantities |
| --- | --- |
| Local potential energy surface (PES) | A two-site Si–O sheet with periodic lengths of 4.2 Å, total charge +0.5 e and charge conditioning |
| Charge and spin with feedback | A neutral Fe pair with noncollinear spins, QEq and two feature-wise linear modulation (FiLM) updates in a field of (0.01, −0.02, 0.005) V Å⁻¹ |
| Charged supercell | A 2 × 2 replication of the same Si–O sheet with eight sites, total charge +2 e and the same local model |
| Optical response | A three-site Si–S sheet without inversion symmetry. The random phase approximation (RPA) uses nine photon energies from 0 to 4 eV. Second-harmonic generation (SHG) uses seven from 0 to 3 eV. |

The probe objective uses the same energy and force terms as the copper calculation. In the optical example it adds 0.05 times each sum of squared RPA and SHG components. The linear and nonlinear responses share the Thomas–Reiche–Kuhn (TRK) oscillator budget described in the [optical chapter](OPTICAL_RESPONSE.md).

For each nonempty tensor X with matching shape, the [comparison](assets/scripts/generate_kernel_figures.py#L319) divides the largest absolute component difference by the largest absolute PyTorch component, with a denominator floor.

```math
\delta(X)=
\frac{\max_i\lvert X_i^{\mathrm{MLX}}-X_i^{\mathrm{PyTorch}}\rvert}
{\max\!\left(10^{-8},\,\max_i\lvert X_i^{\mathrm{PyTorch}}\rvert\right)} .
```

The forward columns report the maximum over available energies, forces, dipoles and the two spectra. The gradient columns report the maximum over parameter tensors. When both implementations omit a parameter gradient, the comparison skips it. A gradient present on only one side is compared with zero on the other.

| Calculation | Double, forward | Double, gradient | Single, forward | Single, gradient |
| --- | ---: | ---: | ---: | ---: |
| Local energy of a sheet | 2.45 × 10⁻¹⁵ | 8.86 × 10⁻¹⁶ | 9.40 × 10⁻⁷ | 4.88 × 10⁻⁷ |
| Charge and spin with feedback | 4.52 × 10⁻¹⁵ | 3.72 × 10⁻¹² | 2.51 × 10⁻⁶ | 2.34 × 10⁻³ |
| Charge-conditioned local energy of the supercell | 2.24 × 10⁻¹⁴ | 5.45 × 10⁻¹⁶ | 1.03 × 10⁻⁵ | 2.51 × 10⁻⁷ |
| Screened linear and second-harmonic response | 7.78 × 10⁻¹³ | 2.26 × 10⁻¹⁵ | 3.68 × 10⁻⁴ | 1.63 × 10⁻⁶ |

The [measurements](assets/generated/figure_provenance.json) used an Apple M5 Max with `MLX_ENABLE_TF32=0`. Both implementations used the CPU for double precision. Single precision compared PyTorch on the CPU with MLX on Metal.

For charge and spin feedback, the largest single-precision relative differences were 2.51 × 10⁻⁶ in the forward calculation and 2.34 × 10⁻³ in the parameter gradient. The optical response gave 3.68 × 10⁻⁴ and 1.63 × 10⁻⁶, respectively. The [regression suite](REPRODUCIBILITY.md#regression-suite-and-data-flow) specifies the acceptance criterion for each observable and derivative.

## Precision and memory controls

The [capability record](../kernel/12_mlx/01_runtime.py#L387) retains the MLX version, device name, architecture, reported memory and recommended working set. It also checks the availability of custom derivatives, Metal kernels, compilation and activation checkpointing. The runtime checks the installed features directly when selecting an implementation.

The [matrix multiplication probe](../kernel/12_mlx/01_runtime.py#L518) multiplies a 64 × 64 matrix by a 64 × 8 matrix on the GPU in single precision. It compares the result with a double-precision NumPy product of the original random arrays. The maximum absolute discrepancy divided by the largest absolute reference entry was 2.14 × 10⁻⁷ in the copper run.

At initialization the engine issues a warning if this ratio exceeds 10⁻⁵ and the user has supplied no explicit `E3MU_MLX_TF32` override. The test measures the actual matrix multiplication in the current process. Another library can initialize the device before the kernel reads its environment. Start a fresh process when changing the multiplication policy.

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

During inference, a force or stress calculation can share its energy evaluation with other compatible derivative rows. The [fused calculation](../kernel/12_mlx/08_evaluation.py#L417) applies a vectorized pullback to several sensitivities. It trades storage for those simultaneous rows against repeated evaluation of their shared inputs.

In automatic mode, the [selection rule](../kernel/12_mlx/10_engine.py#L116) requires at least four eligible rows, single-precision Metal execution and at least 64 GiB of reported system memory. Explicit activation lowers the minimum to two rows. The count refers to derivative rows within a calculation, independently of the number of structures in the batch.

The eligible jobs include a base energy derivative, dipole components and selected stress contributions. The fully coupled `mixed` path, descriptor augmentation and the molecular dispersion bridge use separate evaluations. The training bridge also follows its own derivative plan.

### Operations by physical subsystem

| Physical calculation | Implementation and derivative route |
| --- | --- |
| Local energy and charge conditioning | [Cartesian contractions and scalar gates](../kernel/12_mlx/04_propagation.py) on the shared graph |
| Electrostatics and induced dipoles | [Boundary-dependent Coulomb kernels and symmetric solves](../kernel/12_mlx/05_electrostatics.py) |
| Magnetic order and feedback | [Site and pair features, bounded modulation and energy assembly](../kernel/12_mlx/07_energy.py#L3) |
| Dispersion | [Molecular D4](../kernel/12_mlx/07_energy.py#L360) uses the host implementation with custom derivatives. [Periodic D4](../kernel/11_energy/06_dispersion.py#L99) uses a shared array formulation. |
| Mechanical and optical response | [Tensor readouts](../kernel/12_mlx/06_response.py) and [field and strain derivative rows](../kernel/12_mlx/08_evaluation.py) |
| Electronic bands | [Bloch spectral operations](../kernel/12_mlx/01_runtime.py#L147) and the [quantum window](../kernel/10_scattering/09_quantum_window.py) |
| Electron–phonon coupling | [Joint observable pullback and phonon adjoint](../kernel/12_mlx/09_pullback.py#L90) |
| External local potential | [TorchScript model for SevenNet-style inputs](COUPLING.md#sevennet-style-interoperability), exported from the PyTorch checkpoint |

## Repeating the numerical checks

The [physical self-tests](../kernel/15_execution/06_self_tests.py#L211) include spin energy, magnetic moment and field comparisons when MLX is available. The first command below selects the short test. The [figure script](assets/scripts/generate_kernel_figures.py#L124) runs the extended tests, adds the paired numerical comparisons and saves the measurements alongside the plot.

```bash
export MLX_ENABLE_TF32=0
mkdir -p build/backend
python3 E3_miu_GNN.py self-test --quick --seed 7 \
  --output build/backend/physical.json
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py --only fig1 --out-dir build/backend/figures
```

The paired results appear in `figure_provenance.json` under `figures.physics_self_tests.panel_b_mlx_parity`. The [complete reproduction procedure](REPRODUCIBILITY.md) records the input files, software versions and separate physical tests.
