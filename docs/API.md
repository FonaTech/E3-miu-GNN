# Python interfaces and configuration

**Yufeng Zhan and Guohua Hu**

An energy calculation requires a checkpoint, an atomic configuration and a choice of Hamiltonian. Two evaluations at identical coordinates can yield different forces when one includes charge redistribution and the other uses the local potential alone. The [`e3mu` package](../e3mu/__init__.py) records this choice in each prediction. The [tensor interface](INTERFACES.md) exposes the individual interactions and derivatives used to construct the observables.

[Checkpoint inspection](#checkpoint-inspection) · [Prediction](#prediction-api) · [Relaxation](#fixed-cell-relaxation) · [Evaluation](#dataset-evaluation) · [Model settings](#model-configuration) · [Training settings](#training-configuration) · [Graph calculations](#graph-and-response-calculations)

## Installation

Run the examples from a checkout containing the [models](../models/) and [copper coordinates](../coupling/cu4.xyz). Installation registers a command for use outside a running Python session. The [package definition](../pyproject.toml) requires Python 3.10 or later and installs `e3mu`, equivalent to `python3 -m e3mu`.

```bash
python3 -m pip install -e .
python3 -m e3mu --help
```

The required optional packages depend on the interactions stored in the checkpoint and the format of the input data. For example, `python3 -m pip install -e '.[physics,phonon]'` includes dispersion and lattice dynamics. The [research environment](../requirements.txt) also supplies the data readers, desktop interface and test libraries.

| Extra | Supplied operations |
| --- | --- |
| `data` | Hierarchical Data Format version 5 (HDF5) archives, streaming input and columnar data |
| `physics` | Particle mesh Ewald (PME) electrostatics and D4 dispersion dependencies |
| `phonon` | Phonopy finite displacements, reciprocal paths and plotting |
| `gui` | PyQt6 desktop application and plotting |
| `dev` | Regression tests and process diagnostics |
| `all` | All the groups above. Apple [MLX](MLX_BACKEND_AND_PARITY.md) has a separate installation. |

## Calculate an energy and atomic forces

The Atomic Simulation Environment (ASE) holds the coordinates, element identities and periodic cell. The following example uses the four copper atoms supplied with the repository, zero net charge and zero applied field. A single call returns the total energy in electronvolts (eV) and one Cartesian force vector per atom.

```python
import e3mu
import numpy as np
from ase.io import read

checkpoint = "models/base model with E-MAE 0.1428eV_atoms.pt"
atoms = read("coupling/cu4.xyz")
manifest = e3mu.inspect_checkpoint(checkpoint)
prediction = e3mu.predict(
    checkpoint, atoms, device="cpu", properties=["energy", "forces"]
)
forces = np.asarray(prediction["results"]["forces"])
print(manifest["inference"]["recommended_mode"])
print(prediction["results"]["energy"], prediction["units"]["energy"])
print(np.linalg.norm(forces, axis=1).max(), prediction["units"]["forces"])
for atom, force in zip(atoms, forces):
    print(atom.symbol, *force)
```

Automatic mode selection assigns different Hamiltonians to the two checkpoints distributed with the code. The first column identifies each file by a fragment of its name. The energies and maximum force norms come from single-precision calculations on the supplied cluster with PyTorch 2.10.0 on the CPU.

| Checkpoint identifier | Parameters | Selected mode | Energy (eV) | Largest force norm (eV Å⁻¹) |
| --- | ---: | --- | ---: | ---: |
| `0.1428eV_atoms` | 171,017 | `full_coupled` | −5.19644 | 30.4721 |
| `0.43eV_atoms` | 170,921 | `ground_only` | −10.76696 | 1.37397 |

Holding the first checkpoint fixed and setting `model_mode="ground_only"` gives −4.30694 eV. The [energy decomposition](COUPLING.md) resolves the change in local bonding induced by charge feedback.

## Checkpoint inspection

The [loader](../kernel/11_energy/08_field_model.py#L134) first reads the checkpoint on the CPU with `weights_only=True`. It reconstructs models from mixed-granularity and dual-layer checkpoints or from compatible state dictionaries with the necessary metadata. The option `allow_unsafe_legacy=True` permits unrestricted deserialization of a trusted legacy module. For a checkpoint from an unfamiliar source, keep the default restricted loading mode.

The [`e3mu-model-manifest-v1` record](../coupling/model_manifest.schema.json) identifies the checkpoint by its SHA-256 digest, size, format and schema version. During [inspection](../e3mu/api.py#L132) the reconstructed model supplies the element order, cutoff, precision, configuration and parameter counts. The field `configured_physics` lists enabled charge, polarization, dispersion, spin and feedback options. Inspect the complete configuration and the model's active sockets for the other physical modules.

```python
from pathlib import Path
import e3mu

for path in sorted(Path("models").glob("base model with E-MAE *eV_atoms.pt")):
    data = e3mu.inspect_checkpoint(path)
    decision = data["inference"]
    print(path.name, data["checkpoint"]["sha256"])
    print(data["model"]["cutoff_A"], data["model"]["chemical_symbols"])
    print(decision["recommended_mode"], decision["reason"])
    print(decision["outputs"]["recommended"])
    print(data["training_metadata"].get("loss_weights"))
```

The [mode selector](../e3mu/calculator.py#L53) uses the first applicable entry in the table. Explicit `model_mode="ground_only"` or `model_mode="full_coupled"` overrides this decision for a calculation. A model retains its stored weights and enabled interactions under either request.

| Checkpoint fields in order of precedence | Decision for `model_mode="auto"` |
| --- | --- |
| `recommended_inference_mode` | Use a recorded `full_coupled` or `ground_only` choice. |
| `training_mode` | `base` selects `ground_only`. Both `response` and `joint` select `full_coupled`. |
| Legacy filename | A `base` token delimited by the stem boundaries, dots, hyphens or the `_` character selects `ground_only`. |
| Recorded response weights | A positive recognized coefficient selects `full_coupled`. Recognized entries with no positive weight select `ground_only`. |
| Default | Use `full_coupled`. |

Both supplied filenames contain a space after `base`, so neither matches the legacy naming convention. The first file lacks stage metadata and takes the final rule, while the second records response weights without active response supervision. Renaming an earlier file by replacing each space with `_` can change the decision. For production trajectories, record the digest and specify the physical mode explicitly.

The `potential` list describes candidates across calculations, including spectra that require a photon grid. The `unsupported` list records the absence of a separate virial tensor. The `recommended` list combines the selected mode, enabled layers and selected supervision weights. For example, `w_stress` governs the recommendation for three-dimensional stress.

### Recovering the state of an earlier checkpoint

The [checkpoint loader](../kernel/11_energy/08_field_model.py#L327) reconstructs the model in the saved physical convention. For a mixed-granularity bundle it retains recognized configuration fields, restores the earlier defaults where needed and matches tensor names and shapes. If a stored weight uses double precision, the [constructor](../kernel/11_energy/08_field_model.py#L319-L325) allocates the model in that precision before copying the tensors.

The `migration_report` of a mixed-granularity checkpoint gives the number of mapped entries and lists the renamed, dropped and missing keys. A missing weight retains its initial value in the reconstructed module.

```python
import e3mu
import torch

torch.manual_seed(41)
model = e3mu.load_checkpoint("models/base model with E-MAE 0.1428eV_atoms.pt")
print(model.cfg.physics_revision, model.cfg.film_zero_field)
print(sorted(model.active_sockets))
print([name for name in model.migration_report["missing"]
       if name.startswith("edge_readout.")])
```

Both supplied copper examples use revision 1 of the physical model. The current bond readout includes parameters absent from these files. Reconstructing the same file with a different random seed can therefore change a calculation that uses those bond features for spin exchange. For paired magnetic states, load the model once and use the same object for both evaluations. A quantitative exchange calculation requires the checkpoint containing the fitted bond and spin parameters. The [spin example](INTERFACES.md#spin-states) fixes the initialization to illustrate tensor shapes.

## ASE calculator

For a trajectory or a relaxation, keep one [calculator](../e3mu/calculator.py) attached to the structure. The first energy request evaluates the forces as well, so a subsequent call at the same geometry can use the cached result. The example reads a checkpoint once and inspects the number of model evaluations.

```python
import e3mu
from ase.io import read

atoms = read("coupling/cu4.xyz")
model = e3mu.load_checkpoint("models/base model with E-MAE 0.43eV_atoms.pt")
atoms.calc = e3mu.create_calculator(
    model, model_mode="ground_only", device="cpu",
    total_charge=0.0, electric_field=(0.0, 0.0, 0.0), spin_policy="off",
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
print(energy, forces.shape, atoms.calc.summary()["force_evaluations"])
```

The class `e3mu.E3MUCalculator` and its alias `DualLayerPESCalculator` accept either a checkpoint path or a loaded model. The constructor moves a supplied model to the requested device and sets evaluation mode. The following options specify the physical state and the derivatives available to ASE.

| Option | Default | Effect |
| --- | --- | --- |
| `device` | `"auto"` | Select CUDA, Metal Performance Shaders (MPS) or CPU in that order. Request `"mlx"` explicitly. |
| `model_mode` | `"auto"` | Choose the energy surface using the rules above. |
| `total_charge` | `0.0` | Finite charge in elementary charges for the complete input structure |
| `electric_field` | `(0, 0, 0)` | Three finite Cartesian components in V Å⁻¹ |
| `spin_policy` | `"auto"` | Read available [spin directions](INTERFACES.md#spin-states), ignore them with `"off"`, or require both an active spin model and a magnetic state with `"required"`. |
| `compute_bec` | `False` | Request Born effective charges, including the derivatives needed by the response model. |
| `compute_piezoelectric`, `compute_stress_components`, `compute_magnetoelastic` | `False` | Request strain derivatives in a fully periodic cell. The last calculation needs paired spin states. |
| `compile_inference` | `False` | Request PyTorch compilation. The calculator uses eager execution for MPS and MLX. |
| `allow_unsafe_legacy` | `False` | Permit the legacy loading path described above. |
| `log` | `print` | Receive calculator messages through a callable. |

The [periodic example](COUPLING.md#strain-derivative-in-a-periodic-cell) gives the sign and component order for `atoms.get_stress()`. The [tensor tables](INTERFACES.md) distinguish the full graph outputs from the arrays exposed through ASE. For state changes outside the conventional ASE geometry, such as a new custom spin array, explicitly recalculate or construct a fresh calculator.

## Prediction API

[`predict`](../e3mu/api.py#L240) evaluates one ASE structure and returns an `e3mu-prediction-v1` mapping. The `properties` sequence selects the returned quantities and activates the derivatives required for stress, piezoelectricity, magnetoelasticity and Born effective charges. The model summary records the realized mode, device, precision and active field settings.

[`predict_file`](../e3mu/api.py#L316) selects structures by an ASE index expression, with `"0"` for the first frame by default and `":"` for all frames. A single frame returns one prediction, while multiple frames produce `e3mu-prediction-batch-v1` with `count` and an ordered `predictions` list.

```python
import e3mu

result = e3mu.predict_file(
    "models/base model with E-MAE 0.43eV_atoms.pt",
    "coupling/cu4.xyz", index=":", device="cpu",
    properties=("energy", "forces"),
)
frames = result["predictions"] if "predictions" in result else [result]
for frame in frames:
    print(frame["structure"]["formula"], frame["results"]["energy"])
```

To reuse one loaded model across many frames, pass each object returned by `read_structures` to `predict(model, atoms, ...)` or keep a calculator. The returned `structure` records geometry and periodicity, while the original input retains the custom atomic arrays and full spin state. The [JSON writer](../e3mu/api.py#L505-L520) serializes tensors as nested arrays and rejects nonfinite numbers. Use the [graph interface](#graph-and-response-calculations) for explicit frequency grids, selected orbitals and differentiable outputs.

## Fixed-cell relaxation

[`relax`](../e3mu/api.py#L335) moves the atoms on a copy of the input while keeping the lattice vectors fixed. The fast inertial relaxation engine (FIRE) and the Broyden–Fletcher–Goldfarb–Shanno (BFGS) optimizer use the maximum atomic force norm as a stopping criterion. The original object retains its coordinates.

```python
from pathlib import Path
import e3mu
from ase.io import read

folder = Path("build/relax")
folder.mkdir(parents=True, exist_ok=True)
report = e3mu.relax(
    "models/base model with E-MAE 0.43eV_atoms.pt", read("coupling/cu4.xyz"),
    device="cpu", model_mode="ground_only", optimizer="FIRE",
    fmax=0.05, steps=200,
    trajectory=folder / "cu4.traj",
    output_structure=folder / "relaxed.extxyz",
)
print(report["converged"], report["steps"], report["max_force_eV_per_A"])
```

The reference run with ASE 3.28.0 reached 0.04437 eV Å⁻¹ after 37 steps, below the requested 0.05 eV Å⁻¹. The `ok` field records successful execution, so a run that reaches its step limit can have `ok=True` and `converged=False`. For variable-cell optimization use a cell filter with independently validated bulk stresses.

## Dataset evaluation

[`evaluate`](../e3mu/api.py) calls the [mask-aware evaluator](../kernel/15_execution/05_evaluation.py#L123) with the saved model. After the [argon cluster exercise](TRAINING_AND_VALIDATION.md), the following call selects the two test structures from the extended XYZ file. It reports total energy, energy per atom and individual force components separately.

```python
from pathlib import Path
import e3mu

run = Path("build/cluster-example")
scores = e3mu.evaluate(
    run / "model.pt", run / "clusters.extxyz",
    split="test", batch_size=4, device="cpu", output_json=run / "api.json",
)
print(scores["structures"], scores["atoms"], scores["streaming"])
for name in ("energy", "energy_per_atom", "forces"):
    print(name, scores["metrics"][name])
```

In this synthetic example the test partition contains eight atoms and 24 force components. The mean absolute error was 0.000728 eV per atom for energy and 0.01352 eV Å⁻¹ per force component. The dataset uses a Lennard–Jones reference and one family of distortions of a four-atom cluster.

The same function streams selected structures from a compatible HDF5 archive. Set `split` to `"train"`, `"val"`, `"test"` or `"all"` to choose a nonempty partition. In an extended XYZ file, the `split` property of each frame determines its membership. The report separates energy errors by source convention under `energy_per_atom_by_reference`.

## Phonon workflow

[`run_phonon`](../e3mu/api.py#L421) calls the finite-displacement solver in [Verify_Program_Phonon.py](../Verify_Program_Phonon.py#L926). The following calculation holds a conventional face-centered cubic copper cell at a prescribed lattice constant of 3.61 Å.

```python
from pathlib import Path
from ase.build import bulk
from ase.io import write
import e3mu

folder = Path("build/phonons")
folder.mkdir(parents=True, exist_ok=True)
file = folder / "cu.extxyz"
write(file, bulk("Cu", "fcc", a=3.61, cubic=True))
result = e3mu.run_phonon(
    "models/base model with E-MAE 0.43eV_atoms.pt", file,
    device="cpu", model_mode="ground_only",
    supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    displacement_amplitude_A=0.01, subtract_equilibrium_forces=True,
    dos_mesh=(10, 10, 10), thermal_temperatures_K=[100, 200, 300],
)
print(result["band"]["path_source"], result["band"]["fmax_THz"])
print(result["thermal"]["temperatures_K"])
```

The [integration guide](COUPLING.md#finite-displacement-phonons) explains how the supercell inherits the charge and spin state. For a directional derivative of the energy or an orbital matrix at a specific wave vector, use the [supercell engines](#graph-and-response-calculations).

## SevenNet-compatible export

Use [`export_sevennet`](../e3mu/api.py#L437) to construct a short-range TorchScript model. The exporter reloads a temporary candidate to check deserialization before installing `*_compat_sevennet.pt` alongside the input checkpoint. Supplying `output=` also copies the model to the chosen destination. The following example keeps both files under `build`.

```python
from pathlib import Path
from shutil import copy2
import e3mu

folder = Path("build/export")
folder.mkdir(parents=True, exist_ok=True)
source = copy2("models/base model with E-MAE 0.43eV_atoms.pt", folder)
export = e3mu.export_sevennet(source)
print(export["scope"], export["supported_outputs"], export["output"])
```

Compare the exported forces with the native `ground_only` calculation on the same periodic neighbor graph. The [TorchScript example](COUPLING.md#sevennet-style-interoperability) supplies the lattice shifts and the checkpoint's ordered element indices.

## Task API

[`execute_task`](../e3mu/api.py#L471) accepts the same request mapping as `python3 -m e3mu run-task` and resolves relative paths from the working directory. The following call saves the [supplied prediction](../coupling/task_example.json) with numeric arrays converted to JSON lists.

```python
import json
from pathlib import Path
import e3mu

request = json.loads(Path("coupling/task_example.json").read_text())
report = e3mu.execute_task(request)
e3mu.write_json("build/prediction.json", report)
```

For scheduled calculations, the [command and task interfaces](INTERFACES.md#declarative-task-interface) describe the schema for each action and the distinction between an execution error and an unconverged relaxation.

## WALoss primitive

The wavefunction alignment loss (WALoss) compares two electronic Hamiltonians in one reference eigenbasis. The [primitive](../kernel/02_archives/08_reductions.py#L114) in `E3_miu_GNN` accepts a matrix of shape `(K, K)` or a batch of shape `(B, K, K)`. Each sample needs the reference Hamiltonian and its orthonormal eigenvectors, stored as columns of the matrix U.

For a predicted matrix H and reference matrix H₀, the residual in the reference eigenbasis is

```math
\Delta = U^\dagger
\left(\frac{H+H^\dagger}{2}-H_0\right) U .
```

The diagonal entries measure errors in the expectation values on the reference states. The strict upper triangle measures residual mixing between distinct states and fixes the lower triangle by Hermiticity. Each set of entries has its own normalization, which keeps the larger set of couplings from dominating the loss by multiplicity alone.

For the index set A, let M be its size and let each sample b have a nonnegative weight w. The loss uses separate means for the diagonal and upper triangle,

```math
\begin{aligned}
L_A &=
\frac{\sum_b w_b\sum_{(i,j)\in A}
          \lvert\Delta_{bij}\rvert^2}
     {\max(10^{-12},\,M\sum_b w_b)}, \\
L_{\mathrm{WA}} &= c_{\mathrm{d}}L_{\mathrm{diag}}
             +c_{\mathrm{u}}L_{\mathrm{upper}}.
\end{aligned}
```

With a single orbital there are no off-diagonal entries and the coupling contribution vanishes. The fixed basis makes the loss differentiable in the predicted matrix without an eigensolve on its computational graph. In this two-orbital example, the diagonal errors are ±0.1 eV and the coupling error is 0.2 eV.

```python
import torch
from E3_miu_GNN import wavefunction_alignment_loss

reference = torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.float64))
basis = torch.eye(2, dtype=reference.dtype)
prediction = torch.tensor(
    [[-0.9, 0.2], [0.2, 0.9]], dtype=reference.dtype, requires_grad=True
)
terms = wavefunction_alignment_loss(
    prediction, reference, basis,
    diagonal_weight=1.0, off_diagonal_weight=1.0,
    sample_weight=torch.ones(1, dtype=reference.dtype),
)
terms["loss"].backward()
print(terms["diagonal_loss"], terms["off_diagonal_loss"], prediction.grad)
```

The two component losses of 0.01 and 0.04 eV² give a total of 0.05 eV² before multiplication by the trainer's `w_waloss`. The result also contains component mean absolute errors, aligned arrays and sample weights. By default, the function checks Hermiticity, orthonormality and diagonalization of the reference matrix.

The standalone primitive accepts complex Hermitian matrices, while the [fixed-basis archive](../kernel/01_foundations/05_schema.py) stores a real symmetric `orbital_hamiltonian` paired with `orbital_eigenvectors`. Their orbital order, energy zero, spin channel and wave vector convention must agree across the dataset. Within a degenerate subspace, arbitrary rotations can redistribute the residual between the two populations. The [published Neo collections](DATASETS.md#optional-wavefunction-alignment) omit this matrix pair, so a fit to this observable needs separately aligned data.

The [auxiliary readout](../kernel/11_energy/10_coupled_model.py#L881-L894) uses one fixed dimension across structures. Set `enable_waloss=True` and specify `waloss_dim`, or let the training data supply the common dimension before model construction. Its loss updates shared parameters through the response features. The matrix itself contributes no term to the energy whose derivatives give forces and stress. Periodic calculations with a nonorthogonal basis use the separate [block loss](../kernel/06_orbitals/05_populations.py#L985) and the overlap matrix.

## Model configuration

The gold atom in each layer of the diagram represents the same site. Inversion reverses the polar vector at that site and leaves its axial vector unchanged. The distinction determines which channel carries the result of a vector product. The gold return path carries scalar information back to the site before the next interaction.

![One highlighted atom carries separate scalar, polar, axial and tensor features. Its graph supplies the energy, response and quantum calculations.](assets/proposal/socket-v6-unified-backbone.png)

*From a local representation to observables.* The four illustrated channel types form the default representation. The energy stage returns charge and spin information. The response stage supplies band states and electrical response to the scattering calculation.

The tables list the defaults for a new [ModelConfig](../kernel/03_backbone/01_configuration.py#L4) before any overrides from a training preset or checkpoint. The [symmetry guide](WHY_E3_MIU_GNN.md) explains the physical meaning of the angular channels.

A setting has a different effect at construction, at training time and when reading a saved model. A field declared `None` can be resolved from training labels. For a loaded checkpoint, start with `inspect_checkpoint(path)["model"]["config"]`. The following example obtains the defaults for a new model independently of the saved metadata.

```python
from dataclasses import asdict
from E3_miu_GNN import ModelConfig, TrainConfig

model_options = ModelConfig()
fit_options = TrainConfig(mode="base", model=model_options)
print(asdict(model_options))
print(asdict(fit_options)["w_forces"])
```

### Atomic features and boundary conditions

The number of channels sets the multiplicity of each representation, while the maximum angular order limits the ranks of the tensors exchanged between atoms. Separate polar and axial channels preserve reflection symmetry in the default E(3)-equivariant backbone.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `r_max` | `float` | `5.0` | Radial neighbor cutoff (Å) |
| `num_radial_basis` | `int` | `8` | Number of radial basis functions (`rbf_type="gaussian"`) |
| `num_interactions` | `int` | `2` | Number of E(3)-equivariant message-passing blocks in `UniversalL1Potential` |
| `num_channels` | `int` | `64` | Channel width per irreducible representation (`s, v, a, t2, [t3]`) |
| `dtype` | `str` | `"float32"` | Floating-point precision (`"float32"` or `"float64"`) |
| `e3mu_use_parity` | `bool` | `True` | Explicit polar (`v`) vs axial (`a`) parity separation |
| `e3mu_use_l3` | `bool` | `False` | Enables traceless symmetric rank-3 (`t3`) backbone channels |
| `cutoff_c2` | `bool` | `True` | Radial envelope with continuous first and second derivatives at the cutoff |
| `condition_charge` | `Optional[bool]` | `None` | The [trainer](../kernel/15_execution/03_training_loop.py#L528) detects charge magnitudes above 10⁻⁶ e in training rows. An enabled model uses charge per atom Q/N. |
| `energy_reference_offsets` | `Dict[str, Dict[str, float]]` | `{}` | Fitted or supplied per-source atomic energy shifts (`"__default_shift__"` fallback) |
| `enable_continuous_chem` | `bool` | `False` | Continuous periodic-table embedding (`chem_max_z=96`, optional alchemical augmentation) |
| `pes_moment_cutoff` | `Optional[float]` | `None` | Radial cutoff for the optional moment contribution to the potential energy surface (PES) |
| `physics_revision` / `m2d_optics_revision` | `int` | `3` / `6` | Internal physics and optical schema revision tags |

### Charge, polarization, dispersion, spin and feedback

Charge equilibration (QEq) constrains the sum of atomic charges to the prescribed total for each structure. The separate flag `condition_charge` lets the local energy depend on the charge per atom. The [coupling mechanism](COUPLING.md) can also return individual charges and their potentials to the atomic graph.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_qeq` | `bool` | `False` | Activates `ElectrostaticsQEqSocket` (Helmert-projected QEq) |
| `enable_pme` | `bool` | `False` | Select periodic Ewald or particle mesh Ewald electrostatics where applicable (`qeq_gaussian_pme=True`, `qeq_pme_smearing=1.0`, `qeq_pme_lr_wavelength=0.8`). |
| `qeq_ew3dc` | `bool` | `True` | Use the Yeh–Berkowitz dipole correction in the slab Ewald calculation. |
| `periodic_response` | `str` | `"auto"` | Select the [Gaussian Green function](../kernel/11_energy/03_electrostatics.py#L196) for coupled static or ionic closure, Hessian elasticity or coupled phonons. The explicit choices are `"gaussian_open"` and `"legacy"`. |
| `qeq_gaussian_molecular` | `bool` | `True` | Uses softened Gaussian open Green's function for 0D molecules (`qeq_molecular_hardness_min=5.0`) |
| `qeq_smearing` / `qeq_hardness_min` / `qeq_stability_floor` | `float` | `0.35` / `0.25` / `0.1` | Charge smoothing, minimum hardness and minimum stiffness on the neutral subspace |
| `periodic_charge_flow` / `periodic_charge_displacement` | `bool` | `True` / `False` | Periodic dipole and charge-flow boundary conventions |
| `enable_deq` | `bool` | `False` | [Induced dipoles](../kernel/11_energy/04_polarization.py) from a symmetric linear solve with Thole damping |
| `deq_damping` / `deq_alpha_max` | `float` | `0.5` / `100.0` | Thole damping and atomic polarizability cap |
| `enable_d4` | `bool` | `False` | Activates `D4DispersionSocket` (`d4_functional="pbe"`, `d4_periodic_mode="auto"`) |
| `enable_spin` / `enable_dmi` | `bool` | `False` / `False` | Spin and Dzyaloshinskii–Moriya interactions. The 5 Å spin cutoff is bounded by `r_max`. Bond reversal is odd for the Dzyaloshinskii–Moriya vector by default. |
| `enable_film` | `bool` | `False` | Bounded feature-wise linear modulation (FiLM) from site charge, potential and two spin invariants |
| `film_zero_field` | `bool` | `True` | Use a zero-field charge state for the feedback path when charge equilibration is active. |
| `coupling_iterations` | `int` | `2` | Fixed feedback count with at least one update when active. The residual is a diagnostic. |
| `response_phantom_gradient` | `bool` | `True` | In response training, prior iterates may detach for multiple feedback steps when no physical derivative is requested. |

The [solver controls](../kernel/02_archives/06_capabilities.py#L506-L516) retain `deq_max_iter=50`, `deq_tol=1e-6` and `coupling_tol=1e-5` for earlier configurations. Charge and spin feedback runs for a fixed number of updates. The [induced-dipole calculation](../kernel/11_energy/10_coupled_model.py#L908-L925) then solves a linear system directly using the resulting baseline charges.

### Optical and static response

Independent-particle approximation (IPA), random phase approximation (RPA) and Bethe–Salpeter equation (BSE) spectra share a model of the electronic transitions. The second-harmonic generation (SHG) calculation selects its energy reference separately. The [optical chapter](OPTICAL_RESPONSE.md) gives the zero-frequency and inversion tests.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `optics_poles` | `int` | `16` | Number of log-progressive continuum poles in `ScaleInvariantPoleBank` |
| `optics_enable_drude` | `bool` | `True` | Enables Drude intraband response gated by `p_metal` along periodic axes |
| `polarizability_unit` | `str` | `"angstrom3"` | Base extensive polarizability unit before 0D–3D dimensional projection |
| `independent_ipa` | `Optional[bool]` | `None` | Select a separate gap reference for independent-particle data when the electronic convention differs. |
| `learn_ipa_response` | `bool` | `False` | Pair bare IPA and screened RPA spectra through the local-field calculation. |
| `ipa_modal_screening` | `bool` | `False` | Use mode-resolved microscopic charge vertices in Dyson screening. |
| `optical_sum_budget` | `bool` | `False` | Apply the smooth eighth-order envelope for the Thomas–Reiche–Kuhn oscillator budget. |
| `linear_normalize_multipoles` | `bool` | `False` | `_optical_local_frame` multipole normalization in `UniversalRank2Residue` |
| `shg_energy_reference` | `str` | `"ipa"` | SHG pole energy reference (`"ipa"` or `"bse"`) |
| `shg_bond_response` | `bool` | `False` | Exchange-odd chemical-shell bond polarizability (`_shg_bond_response`) |
| `shg_virtual_moments` | `bool` | `False` | Moments weighted by squared and inverse-squared virtual-state energies |
| `shg_normalize_multipoles` | `bool` | `False` | `_optical_local_frame` multipole normalization in `UniversalRank3Residue` |
| `static_em_closure_mode` / `ionic_closure` | `str` | `"legacy"` / `"legacy"` | Electronic closure also accepts `coupled_exact` or `coupled_delta`. Ionic closure accepts `distill` or `exact_delta`. |
| `elastic_eval_mode` / `elastic_eval_ions` | `str` | `"head"` / `"clamped"` | Use `exact_hessian` for energy curvature and `relaxed` for internal relaxation. |

The [constructor](../kernel/03_backbone/01_configuration.py#L152-L170) enforces compatibility between the pole model and the requested constraints. The continuum model supports modal screening, virtual SHG moments and the oscillator budget. Selecting modal screening also enables `learn_ipa_response` for the bare spectrum. A finite positive `field_scale` is required for coupled static closure. The ionic regularization scale `ionic_soft_thz2` defaults to 0.001 THz².

### Electronic structure and electron–phonon interactions

The orbital basis and overlap convention fix the electronic eigenproblem. The nuclear displacement derivative of that problem enters the electron–phonon coupling (EPC). For a nonorthogonal basis, a displacement also changes the overlap matrix.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `band_cutoff` | `Optional[float]` | `None` | Real-space cutoff for two-center Hamiltonian and overlap blocks |
| `orbital_basis_spec` / `orbital_basis` | `Optional[str]` | `None` | Per-element angular-momentum basis definition |
| `enable_soc` / `orthogonal_wannier` | `Optional[bool]` | `None` | Spin–orbit coupling with two-component spinors and the optional identity overlap convention |
| `enable_band_optical_baseline` | `bool` | `False` | Activates `BandOpticalBaselineSolver` (Kubo–Greenwood / Aversa–Sipe) |
| `optical_band_inline` | `bool` | `False` | Enables inline Löwdin band-to-optics bridge on `BackboneState` |
| `optical_k_grid` / `optical_band_window_ev` / `optical_eta_ipa_ev` | `int` / `float` / `float` | `6` / `8.0` / `0.08` | Brillouin-zone mesh, energy window, and broadening for microscopic optics |
| `optical_field_model` / `optical_mixing_rule` / `optical_pole_model` | `str` | `"legacy"` / `"additive"` / `"continuum"` | Selects microscopic local-field, baseline fusion, and pole formulation |
| `epc_ad_mode` / `frohlich_metal_gate` | `Optional[str]` / `Optional[bool]` | `None` / `None` | EPC differentiation strategy and metallic Fröhlich screening gate |
| `epc_ewald` / `epc_wire_radius` / `epc_lab_frame` | `Optional[float]` / `Optional[float]` / `Optional[bool]` | `None` | Dimensional Fröhlich Ewald/wire regularization and frame convention |
| `phonon_eval_mode` | `str` | `"short_polar"` | Phonon dynamical matrix assembly mode |
| `enable_waloss` / `waloss_dim` / `legacy_wf_head` | `bool` / `int` / `Optional[bool]` | `False` / `0` / `None` | Legacy fixed-dimension symmetric readout for [WALoss](#waloss-primitive) |

The [option parser](../kernel/02_archives/09_stress_targets.py#L213) checks dimensions and grid sizes before the calculation. The [band and scattering chapter](QUANTUM_BAND_AND_EPC.md) distinguishes derivatives of the short-range model from the screened polar contribution.

## Training configuration

[TrainConfig](../kernel/13_training/01_configuration.py) stores the model, data sources, optimizer, target weights and validation controls. The [training guide](TRAINING_AND_VALIDATION.md) describes how each mode selects trainable parameters.

### Mode, optimization and data access

The optimizer updates the trainable parts of the chosen model. A separate exponential moving average (EMA) can supply weights for validation. Subsampling selects the structures for training, while batching groups those structures for each update.

| Field | Default | Description |
| --- | --- | --- |
| `mode` / `training_stage` | required / `None` | The `train` command accepts `base`, `response` and `joint`. The optional stage selects a set of physics modules. |
| `device` | `"auto"` | Backend selector (`"auto"`, `"mlx"`, `"mps"`, `"cuda"`, `"cpu"`) |
| `epochs` / `batch_size` / `lr` / `weight_decay` / `ema_decay` | `50` / `4` / `1e-3` / `1e-4` / `0.98` | Core AdamW + EMA optimization hyperparameters |
| `lr_ground` / `lr_response` / `joint_lr_ground_scale` | `None` / `None` / `0.1` | Per-branch learning rates during joint fine-tuning |
| `lr_scheduler` / `warmup_freeze_epochs` | `"flat"` / `0` | Learning-rate schedule and initial ground-freeze warmup |
| `stream_hdf5` / `cache_neighbor_graphs` / `subset_fraction` | `True` / `True` / `1.0` | Streaming HDF5 loader, shift-dictionary graph cache, and stratified subsampling |
| `active_sockets` / `auto_quantum_sockets` | `()` / `None` | Explicit socket overrides or automatic dataset-driven quantum socket activation |
| `grad_clip_norm` / `nonfinite_recovery_attempts` / `skip_bad_samples` | `100.0` / `3` / `True` | Gradient clipping, automatic step rollback, and malformed-row protection |

### Energy alignment, sampling and calibration

Each source receives its own energy reference, while the class sampler controls how often the optimizer encounters metallic and insulating structures. The [calibration procedure](MULTISOURCE_AND_CALIBRATION.md) uses the training scores to choose the classification threshold.

| Field | Default | Description |
| --- | --- | --- |
| `fit_energy_reference_offsets` | `True` | Fits hierarchical empirical-Bayes per-source atomic energy offsets with `"__default_shift__"` fallback |
| `balance_force_stress_batches` | `True` | Distribute structures with force or stress labels across the available batches. |
| `stratify_force_weights` | `None` | Decouples per-sample force-strata reweighting from batch balancing |
| `gap_threshold_mode` / `gap_fixed_threshold` | `"calibrated"` / `0.5` | Estimate the metal threshold from training scores or supply a fixed probability. |
| `polarizability_asinh_scales` | `None` | Rank-resolved `asinh` scales (`static`/`ionic`/`relaxed` × `0D–3D`, default 2D ionic scale `5.0`) |
| `label_aware_coupling` | `True` | Compatibility field. Supervision masks select observed targets in the loss. The physical forward calculation uses the requested interactions. |
| `joint_pes_anchor_multiplier` | `2.5` | Multiplier for the potential energy terms during joint fine-tuning |

### Loss weights

The [loss implementation](../kernel/13_training/02_losses.py) combines the supervised properties of each batch. The weights below set the initial contributions of each property. The active terms depend on the training stage, label coverage and calibration.

| Targets | Configuration |
| --- | --- |
| Energy and forces | `w_energy=1.0`, `w_forces=25.0`, `force_loss="huber"`, `force_huber_delta=0.05` |
| Stress, elasticity and binding | `w_stress`, `w_stress_sheet`, `w_stress_wire`, `w_stiffness_sheet` and `w_binding_energy_areal` start at zero. |
| Charge and polarization | `w_dipole`, `w_polarizability`, `w_charges`, `w_atomic_dipoles`, `w_atomic_polarizability`, `w_c6`, `w_bec` and `w_bec_sum_rule` start at zero. |
| Magnetic and mixed response | `w_magnetic_moments`, `w_effective_field`, `w_j`, `w_di`, `w_dmi`, `w_piezoelectric`, `w_magnetoelastic` and `w_coupling_consistency` start at zero. |
| Static response and binding | `w_alpha_static`, `w_ionic_dielectric`, `w_relaxed_dielectric` and `w_exciton_binding` start at zero. The anchor coefficient `w_ionic_anchor` starts at 0.1. |
| Aligned orbital matrices | `w_waloss=0`. Its diagonal and off-diagonal coefficients both start at 1. |
| Spectra | `w_ipa`, `w_rpa`, `w_bse` and `w_shg` start at zero. The optical loss cap per sample is `optical_sample_loss_cap=20.0`. |
| Electronic gaps | `w_gap_pos=0.6`, `w_zero_gap=0.8` and `w_optical_onset_consistency=0.2` |
| Elastic and vibrational response | `w_elastic_consistency=0.05`, `elastic_consistency_interval=32`, `w_dynamical_matrix=0.0` and `w_phonon_trace=0.0` |
| Electronic and vibrational states | `w_band_hamiltonian`, `w_band_distillation`, `w_epc` and `w_epc_gamma` use `None` for automatic selection. |

The [training configuration](../kernel/13_training/01_configuration.py) also controls the derivatives used as supervision. For elastic response, `elastic_ion_mode="auto"` follows the ionic convention of the label and `elastic_cg_max_iter=16` bounds the conjugate-gradient iterations. An optical baseline can influence the forward spectrum even when its parameters receive no gradient from the optical loss. By default the band-to-optics gradient path is disabled and `detach_l1_from_band_optics=True`.

## Graph and response calculations

The following example builds a nonperiodic graph from the same geometry. It initializes a small model with a fixed seed to show how to request a derivative directly. The output shapes are one energy and four three-component force vectors.

```python
import numpy as np
import torch
from ase.io import read
import E3_miu_GNN as kernel

torch.manual_seed(7)
atoms = read("coupling/cu4.xyz")
elements = kernel.AtomicNumberTable([29])
cfg = kernel.ModelConfig(
    num_channels=8, num_radial_basis=4, num_interactions=2,
    learn_ipa_response=True, optics_poles=4,
)
sample = kernel.Configuration(
    atomic_numbers=atoms.numbers,
    positions=atoms.positions,
    cell=atoms.cell.array,
    pbc=tuple(atoms.pbc),
    properties={"total_charge": 0.0, "field": np.zeros(3)},
    property_weights={},
)
graph = kernel.AtomicData.from_config(sample, z_table=elements, cutoff=cfg.r_max)
batch = kernel._TGBatch.from_data_list([graph])
model = kernel.MixedGranularityE3GNN(
    z_table=elements, atomic_energies_1d=np.zeros(1), cfg=cfg
).eval()
model.set_active_sockets(("pes_core",))
out = model(batch, training=False, compute_forces=True, use_response_terms=False)
assert tuple(out["energy"].shape) == (1,)
assert tuple(out["forces"].shape) == (4, 3)
```

[MixedGranularityE3GNN.forward](../kernel/11_energy/10_coupled_model.py#L516) accepts flags for forces, stress, Born effective charges and magnetic fields. A dictionary of photon energy grids passed as `optics_grids` requests spectra from the active optical modules. The [tensor reference](INTERFACES.md) lists the output axes and units.

The next call requests all four spectral tensors on one photon grid using the same model and batch. The three photon energies in eV suffice to verify the axis order with the untrained model.

```python
model.set_active_sockets((
    "pes_core", "static_em", "linear_optics_rpa",
    "exciton_bse", "nonlinear_shg",
))
grid = batch.positions.new_tensor([0.0, 0.5, 1.5])
out = model(
    batch, training=False, compute_forces=False,
    optics_grids={name: grid for name in ("ipa", "rpa", "bse", "shg")},
)
for name in ("ipa_spectrum", "rpa_spectrum", "bse_spectrum"):
    assert out[name].shape == (1, 3, 3, 3, 2)
assert out["shg_spectrum"].shape == (1, 3, 3, 3, 3, 2)
```

The specialized solvers reuse a graph at fixed geometry and fixed parameters, so a change to either requires a fresh solver. The arguments `k` and `q` below denote fractional reciprocal coordinates. Atomic masses enter in unified atomic mass units.

| Calculation | Entry point |
| --- | --- |
| Forward pass through Apple MLX | [MLXEngine](../kernel/12_mlx/10_engine.py#L3) uses `MLXEngine(model).forward(model, batch, compute_forces=True)`. |
| Supercell derivatives | [ExactADSupercellEngine](../kernel/09_hamiltonian/06_differentiation.py#L3) accepts `model, batch` and resolves derivatives by periodic image. The orbital calculation requires an active `band_hamiltonian` with parity splitting. |
| Mode derivatives | `dynamical_matvec(q, mode, masses)` and `partial_modes(q, masses, count)` apply the short-range dynamical matrix and resolve selected modes. |
| Orbital displacement | `compute_bloch_gS_jvp(k, q, mode, masses, include_overlap=True)` differentiates the Bloch blocks along a chosen mode. |
| Force constants | [CoupledForceConstants](../kernel/09_hamiltonian/05_force_constants.py#L148) evaluates `dynamical_matrix(q, masses, direction=direction)` for a specified wave vector and atomic masses. |
| Band windows | `QuantumWindowEngine(model, batch)` provides `bands(k_points)` and `fermi_level(k_points)` for the chosen electronic basis. |
| Selected vibrational modes | [QuantumWindowEngine](../kernel/10_scattering/09_quantum_window.py#L3) evaluates `phonons(q_points, count=count)` for the requested mode count. |

## Commands

The package and the full kernel have separate command parsers. The following calls show the options for checkpoint use, fitting, evaluation and numerical tests.

```bash
python3 -m e3mu --help
python3 E3_miu_GNN.py train --help
python3 E3_miu_GNN.py evaluate --help
python3 E3_miu_GNN.py self-test --help
```

Use the [package commands](../e3mu/cli.py) for checkpoint calculations and the [kernel commands](../kernel/17_interfaces/10_cli.py) for training, dataset evaluation and physical tests.
