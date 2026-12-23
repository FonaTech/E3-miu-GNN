# Python interfaces and configuration

An atomic configuration supplies the positions, species, and external variables at which the calculator evaluates the potential stored in a checkpoint. For crystals, the [`e3mu` package](../e3mu/__init__.py) also needs the lattice vectors and the directions in which the structure repeats. Both [distributed potentials](../models/README.md) support calculations of energies and forces on periodic copper.

## Installation

Install the package from a checkout with [Python 3.10 or later](../pyproject.toml) and run the examples from the repository root. The `e3mu` command and `python3 -m e3mu` invoke the same parser.

```bash
python3 -m pip install -e .
python3 -m e3mu --help
```

The standard installation includes the Atomic Simulation Environment (ASE), which supplies the structures and optimizers for the copper examples. Installing `python3 -m pip install -e '.[data,physics,phonon]'` adds archive readers, dispersion, and finite-displacement phonons to this environment.

**Table 1. Optional installation groups.** The [research environment](../requirements.txt) lists the dependencies used across the examples and tests.

| Extra | Supplied operations |
| --- | --- |
| `data` | Hierarchical Data Format version 5 (HDF5) archives, streaming input and columnar data |
| `physics` | Molecular D4 dispersion including the three-body term and the D4 reference library |
| `phonon` | Phonopy finite displacements, reciprocal paths and plotting |
| `gui` | PyQt6 desktop application and plotting |
| `dev` | Regression tests and process diagnostics |
| `all` | All five groups. Install [Apple MLX](MLX_BACKEND_AND_PARITY.md) separately on supported systems. |

## Calculate an energy and atomic forces

A small displacement of one atom breaks the symmetry of the conventional cell of face-centered cubic copper. The displacement creates a nonzero force at each site even though the total force vanishes by translational invariance. The calculation below requests the cell energy in eV and four Cartesian force vectors in eV/Å.

```python
from pathlib import Path
import numpy as np
from ase.build import bulk
import e3mu

checkpoint = Path("models/base model with E-MAE 0.1428eV_atoms.pt")
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.positions[0] += [0.040, -0.025, 0.015]
prediction = e3mu.predict(checkpoint, atoms, device="cpu", properties=["energy", "forces"])
forces = np.asarray(prediction["results"]["forces"])
print(prediction["model"]["mode"])
print(prediction["results"]["energy"], prediction["units"]["energy"])
print(np.linalg.norm(forces, axis=1).max(), prediction["units"]["forces"])
print(forces.sum(axis=0))
```

In single precision on the CPU, the [initial frame](assets/generated/cu-relaxation.json) gives a cell energy of −14.90091 eV and a maximum force of 0.31628 eV/Å. During [fixed-cell relaxation](#fixed-cell-relaxation), interactions with periodic neighbors help restore the displaced atom to its lattice site. The [isolated copper cluster](COUPLING.md#an-isolated-cluster) uses a different geometry and omits periodic images along all three axes.

## Checkpoint inspection

[`inspect_checkpoint`](../e3mu/api.py#L134) reconstructs the [model manifest](../coupling/model_manifest.schema.json) directly from the checkpoint, so inspection requires no input structure. Its `model` entry records the element order, cutoff, precision, parameter counts, and physical interactions included in the model. The `inference` entry identifies the selected surface and available outputs, while `training_metadata` contains the training information saved with the weights.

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

With `model_mode="auto"` the [selector](../e3mu/calculator.py#L56) uses the first applicable row in Table 2. An explicit choice of `ground_only` or `full_coupled` applies to the requested calculation and leaves the checkpoint unchanged.

**Table 2. Inference modes in order of precedence.** The local potential supplies energy and mechanical derivatives in `ground_only`. The coupled surface also evaluates the active physical interactions.

| Recorded information | Selection |
| --- | --- |
| `recommended_inference_mode` | The stored choice of `ground_only` or `full_coupled` |
| `training_mode` | `base` selects `ground_only`. The `response` and `joint` modes select `full_coupled`. |
| Finite response loss weights | A positive weight for a recognized physical response selects `full_coupled`. If all such weights vanish, the selector uses `ground_only`. |
| Filename of an older checkpoint | The word `base` delimited by whitespace, dots, hyphens, underscores or the ends of the stem selects `ground_only`. |
| No matching entry | `full_coupled` |

The two [base potentials](../models/README.md#checkpoint-records) resolve to `ground_only` through different entries in the table. The 0.43 file records the weights used for training, while the name of the 0.1428 file identifies the training stage.

For routine inference, select entries from `recommended` to request observables on the surface identified by the loader. Other entries in `potential` require a compatible structure, an active socket, or additional input such as a photon grid. Requesting an unavailable observable raises an exception identifying the missing input or output.

### Recovering the state of an earlier checkpoint

The [loader](../kernel/11_energy/08_field_model.py#L147) reads parameters on the CPU with `weights_only=True` and reconstructs the model before transferring it to the requested device. The optional `allow_unsafe_legacy=True` permits unrestricted deserialization for a trusted object saved as a Python module.

For an older mixed model, `migration_report` identifies the tensors restored under new names and the entries omitted or initialized during loading. The loader preserves the radial cutoff, charge reference, and dipole convention recorded by the original model. For example, checkpoints that predate `epc_sheet_dipoles` use the in-plane polar interaction when the input is a sheet.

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

The supplied revision 1 potentials contain the parameters of the local energy learned during base training. In older spin models the additional bond term in the exchange interaction starts at zero. The [nickel oxide example](BENCHMARKS.md#spin-and-lattice-motion-in-nickel-oxide) illustrates how energies, atomic forces, and spin torques constrain magnetic interactions.

## ASE calculator

A calculator attached to an ASE structure keeps the loaded model in memory throughout a trajectory. Since one evaluation returns both the energy and forces, the second request at unchanged coordinates can reuse the first result.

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

`E3MUCalculator` and its alias `DualLayerPESCalculator` accept a checkpoint path or a loaded model as the first argument. The calculator reuses a model in evaluation mode when its tensors already match the requested device and precision. A model in training mode or one that requires conversion is copied first, preserving the caller’s parameters and training state.

**Table 3. Calculator settings.** The defaults describe a neutral structure at zero external field. Magnetic calculations also read the [spin arrays](INTERFACES.md#spin-states) attached to the structure.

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

The calculator tracks changes in geometry, the applied field, total charge, spin arrays, polarization origins, and active sockets. Call `reset()` after modifying weights in memory to discard results evaluated at the previous parameter values. Stress requests follow the [dimension of the periodic span](INTERFACES.md#derivative-requests-and-ase-conventions), with separate names for bulk, sheet, and wire tensors.

## Prediction API

[`predict`](../e3mu/api.py#L243) returns an `e3mu-prediction-v1` record with a structure, a model summary, the requested results, their units and the energy contributions. The `properties` list also activates the derivatives needed for stress, Born effective charges, piezoelectricity or the difference between two magnetic stresses.

[`predict_file`](../e3mu/api.py) accepts ASE index expressions such as `"0"` for the first frame or `"-1"` for the last. Selecting a single frame returns one prediction, while `":"` requests the complete sequence. For several frames the result contains `count` and a list of `predictions` in the same order as the input.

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

For long trajectories, reuse one calculator or pass a loaded model to `predict` for each configuration returned by `read_structures`. The [JSON record](../e3mu/api.py#L232-L240) preserves the species, positions, lattice vectors, and periodicity of each structure. Keep the original trajectory alongside the predictions when subsequent analysis requires custom arrays attached to individual atoms.

## Fixed-cell relaxation

[`relax`](../e3mu/api.py) copies the input structure and updates its atomic positions at fixed lattice vectors. The default fast inertial relaxation engine (FIRE) and the Broyden–Fletcher–Goldfarb–Shanno (BFGS) optimizer use the largest atomic force norm as the stopping criterion.

```python
from pathlib import Path
import e3mu
from ase.build import bulk

folder = Path("build/relax")
folder.mkdir(parents=True, exist_ok=True)
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.positions[0] += [0.040, -0.025, 0.015]
report = e3mu.relax(
    "models/base model with E-MAE 0.1428eV_atoms.pt", atoms,
    optimizer="BFGS", fmax=1.0e-4, steps=200, device="cpu",
    trajectory=folder / "path.traj", output_structure=folder / "minimum.extxyz",
)
assert report["converged"]
print(report["steps"], report["max_force_eV_per_A"], report["energy_eV"])
```

Use the `converged` flag to select structures whose largest atomic force has fallen below `fmax`. A run reaching the step limit can finish successfully with `ok=True` while the maximum force still exceeds that tolerance. For copper, the [relaxation record](COUPLING.md#ase) also gives the residual displacement after subtracting a uniform translation.

## Dataset evaluation

[`evaluate`](../e3mu/api.py) reads the checkpoint and scores the observed components of each requested partition. After running the [argon example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset), compare the results for the same test structures in extended XYZ and Hierarchical Data Format version 5 (HDF5).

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
archive = e3mu.evaluate(run / "model.pt", run / "argon.h5", split="test", device="cpu")
assert scores["metrics"]["forces"]["components"] == 24
assert archive["metrics"]["forces"]["components"] == 24
```

The force metrics pool all 24 Cartesian components of the eight atoms in the two test clusters. Each record gives the count, mean absolute error, root mean square error, and physical unit. Both energy metrics give equal weight to each structure. The `energy` entry uses the total energy residual, while `energy_per_atom` divides each residual by the corresponding atom count.

The evaluator streams the partition specified by `split` (`"train"`, `"val"`, `"test"`, or `"all"`) in batches using the precision of the loaded model. A response contributes to the metrics where the model evaluates that quantity and the structure carries its reference label. With local charge flow, an absolute periodic dipole also requires the [site origins](INTERFACES.md#polarization-origins-in-a-structure-file) of its reference branch.

## Phonon workflow

[`run_phonon`](../e3mu/api.py#L470) evaluates forces for the displacements generated by [Phonopy](../Verify_Program_Phonon.py#L967) in a supercell containing eight copies of the conventional copper cell. Subtracting the equilibrium forces removes the contribution common to all displaced configurations of the 32 atoms.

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

The [supercell input](COUPLING.md#finite-displacement-phonons) fixes the charge, spin state and electric branch of each replica. For mode-resolved derivatives of electronic matrices, the [graph interface](#graph-and-response-calculations) takes the electron and phonon wave vectors explicitly.

## SevenNet-compatible export

[`export_sevennet`](../e3mu/api.py#L486) serializes the local potential as a TorchScript model and checks that it reloads before installing the result. By default the exported file takes the suffix `_compat_sevennet.pt` beside the native checkpoint. Pass an explicit `output` path to place the model in a separate directory for deployment.

```python
import e3mu
export = e3mu.export_sevennet(
    "models/base model with E-MAE 0.43eV_atoms.pt",
    output="build/export/local.pt",
)
print(export["scope"], export["supported_outputs"], export["sha256"])
```

For a direct comparison with native inference use the [periodic graph example](COUPLING.md#sevennet-style-interoperability). The element indices follow the saved chemical order, and the integer shifts select the periodic image of each neighboring atom.

## Task API

[`execute_task`](../e3mu/api.py#L517) accepts the same request as `python3 -m e3mu run-task` and resolves relative paths from the working directory. The example reads the [supplied prediction task](../coupling/task_example.json) and saves its results as JSON.

```python
import json
from pathlib import Path
import e3mu

request = json.loads(Path("coupling/task_example.json").read_text())
report = e3mu.execute_task(request)
e3mu.write_json("build/prediction.json", report)
```

Each [task](INTERFACES.md#declarative-task-interface) combines the action name with the corresponding options in one JSON object. The writer converts tensors to nested arrays and validates all numbers before replacing the destination file.

## Model configuration

Tables 4–7 give the defaults of a new [`ModelConfig`](../kernel/03_backbone/01_configuration.py#L4) before training presets and dataset metadata resolve optional settings. To reproduce an existing calculation, read the resolved configuration from `inspect_checkpoint(path)["model"]["config"]`.

```python
from dataclasses import asdict
from E3_miu_GNN import ModelConfig, TrainConfig

model_options = ModelConfig()
fit_options = TrainConfig(mode="base", model=model_options)
print(asdict(model_options))
print(asdict(fit_options)["w_forces"])
```

### Atomic features and boundary conditions

The channel count sets the multiplicity of each [tensor representation](ARCHITECTURE.md#tensor-channels-and-inversion-parity), while the rank cutoff determines which angular components propagate across an edge. The graph contains every periodic image that lies within the radial cutoff along the specified periodic directions.

**Table 4. Graph, element and representation settings.** The potential energy surface (PES) can also include a longer-range moment contribution.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `r_max` | `float` | `5.0` | Radial neighbor cutoff (Å) |
| `num_radial_basis` | `int` | `8` | Number of radial basis functions (`rbf_type="gaussian"`) |
| `num_interactions` | `int` | `2` | Number of E(3)-equivariant message-passing blocks in `UniversalL1Potential` |
| `num_channels` | `int` | `64` | Channel width per irreducible representation (`s, v, a, t2, [t3]`) |
| `dtype` | `str` | `"float32"` | Floating-point precision (`"float32"` or `"float64"`) |
| `e3mu_use_parity` | `bool` | `True` | Separate polar (`v`) and axial (`a`) vectors |
| `e3mu_use_l3` | `bool` | `False` | Propagate symmetric traceless rank-three channels (`t3`) |
| `cutoff_c2` | `bool` | `True` | Radial envelope with continuous first and second derivatives at the cutoff |
| `condition_charge` | `Optional[bool]` | `None` | The [trainer](../kernel/15_execution/03_training_loop.py#L528) detects charge magnitudes above 10⁻⁶ e in training rows. An enabled model uses charge per atom Q/N. |
| `energy_reference_offsets` | `Dict[str, Dict[str, float]]` | `{}` | Fitted or supplied per-source atomic energy shifts (`"__default_shift__"` fallback) |
| `enable_continuous_chem` | `bool` | `False` | Continuous periodic-table embedding (`chem_max_z=96`, optional alchemical augmentation) |
| `pes_moment_cutoff` | `Optional[float]` | `None` | Radial cutoff for the optional moment contribution to the potential energy surface (PES) |
| `physics_revision` / `m2d_optics_revision` | `int` | `3` / `6` | Internal physics and optical schema revision tags |

### Charge, polarization, dispersion, spin and feedback

Charge equilibration (QEq) assigns partial charges to individual sites under the constraint of a fixed total charge for each structure. These charges enter the polarization and dispersion energies, while the [electric branch](PHYSICS.md#electric-work-in-a-periodic-cell) determines the dipole that couples to the applied field.

**Table 5. Interactions entering the energy.** Ewald settings retain the field names used in serialized checkpoints. Feature-wise linear modulation (FiLM) conditions the local graph on charge and spin information.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_qeq` | `bool` | `False` | Minimize charge energy on the subspace of fixed total charge |
| `enable_pme` | `bool` | `False` | Select dense Ewald interactions in periodic directions and enable the charge solver |
| `qeq_gaussian_pme` | `bool` | `True` | Gaussian charges in the Ewald kernel. Set `False` for point charges. |
| `qeq_pme_smearing` / `qeq_pme_lr_wavelength` | `float` | `1.0` / `0.8` | Splitting width and reciprocal convergence length for the point-charge calculation, in Å |
| `qeq_ew3dc` | `bool` | `True` | Include the [slab surface term and compensating background](PHYSICS.md#slab-correction). |
| `periodic_response` | `str` | `"auto"` | Select the [Gaussian Green function](../kernel/11_energy/03_electrostatics.py#L331-L335) for coupled static or ionic closure, Hessian elasticity or coupled phonons. The explicit choices are `"gaussian_open"` and `"legacy"`. |
| `qeq_gaussian_molecular` | `bool` | `True` | Gaussian charges including their self-energies in free space |
| `qeq_molecular_hardness_min` | `float` | `0.0` | Additional molecular lower bound in eV per squared elementary charge. Zero retains the common minimum hardness. |
| `qeq_smearing` / `qeq_hardness_min` / `qeq_stability_floor` | `float` | `0.35` / `0.25` / `0.1` | Charge smoothing, minimum hardness and minimum stiffness on the neutral subspace |
| `periodic_charge_flow` / `periodic_charge_displacement` | `bool` | `True` / `False` | Local charge flow and optional absolute coordinate coupling. Supply `polarization_origins` to specify a branch per site. |
| `field_scale` | `float` | `1.0` | Multiplier of the input electric field in the energy. Each input-field derivative contributes one factor of this multiplier. |
| `enable_deq` | `bool` | `False` | [Induced dipoles](../kernel/11_energy/04_polarization.py) from a symmetric linear solve with Thole damping |
| `scp_tensor` | `bool` | `True` | Use the full polarizability tensor. The isotropic path retains the [same units for induction and damping](PHYSICS.md#short-range-damping). |
| `deq_damping` / `deq_alpha_max` | `float` | `0.5` / `100.0` | Thole damping and atomic polarizability cap |
| `deq_permanent_interactions` | `bool` | `True` | Include permanent charge–dipole and dipole–dipole work in addition to induction |
| `enable_d4` | `bool` | `False` | D4 dispersion with `d4_functional="pbe"` |
| `d4_periodic_mode` | `str` | `"auto"` | New models use periodic pair sums. Choose `"bj2"` explicitly for periodic D4 data or `"legacy"` for older molecular-only checkpoints. |
| `enable_spin` / `enable_dmi` | `bool` | `False` / `False` | Spin and Dzyaloshinskii–Moriya interactions. The 5 Å spin cutoff is bounded by `r_max`. Bond reversal is odd for the Dzyaloshinskii–Moriya vector by default. |
| `enable_film` | `bool` | `False` | Bounded feature-wise linear modulation (FiLM) from site charge, potential and two spin invariants |
| `film_zero_field` | `bool` | `True` | Use a zero-field charge state for the feedback path when charge equilibration is active. |
| `coupling_iterations` | `int` | `2` | Fixed feedback count with at least one update when active. The residual is a diagnostic. |
| `response_phantom_gradient` | `bool` | `True` | Permit truncated parameter gradients in early response passes for eligible value losses. Physical derivatives retain their feedback path. |

With `periodic_response="auto"` the Gaussian kernel with open transverse boundaries takes precedence for coupled static or ionic closure, energy Hessians and coupled phonons. For a direct comparison of boundary conditions, hold the interaction model fixed and select the [periodic kernel](PHYSICS.md#electrostatic-boundaries-and-periodicity) explicitly.

The linear solver for induced dipoles uses the reference charges from the last feedback pass. Its [residuals](PHYSICS.md#solver-diagnostics) quantify the linear solve, while the site mean of the absolute difference between the latest solution and its mixed charge input measures the outer update. The [configuration reader](../kernel/02_archives/06_capabilities.py#L507-L517) accepts `deq_max_iter`, `deq_tol` and `coupling_tol` from earlier files.

### Optical and static response

A common model of electronic transitions connects the independent-particle spectrum to its screened counterpart and to bound excitations. Each [optical channel](OPTICAL_RESPONSE.md) accepts a separate observation grid, and the nonlinear response can use either the bare or the excitonic reference energy.

**Table 6. Optical and static response settings.** IPA denotes the independent-particle approximation, RPA the random phase approximation, BSE the Bethe–Salpeter equation and SHG second-harmonic generation.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `optics_poles` | `int` | `16` | Number of ordered resonances per bank |
| `optics_enable_drude` | `bool` | `True` | Drude intraband response in the periodic span, weighted by the IPA metallic probability |
| `polarizability_unit` | `str` | `"angstrom3"` | Base extensive polarizability unit before 0D–3D dimensional projection |
| `independent_ipa` | `Optional[bool]` | `None` | Select a separate gap reference for independent-particle data when the electronic convention differs. |
| `learn_ipa_response` | `bool` | `False` | Pair bare IPA and screened RPA spectra through the local-field calculation. |
| `ipa_modal_screening` | `bool` | `False` | Use mode-resolved microscopic charge vertices in Dyson screening. |
| `optical_sum_budget` | `bool` | `False` | Bound the native continuum moment and check the final field-matched spectrum. |
| `linear_normalize_multipoles` | `bool` | `False` | Normalize local angular features before constructing rank-two transition weights |
| `shg_energy_reference` | `str` | `"ipa"` | SHG pole energy reference (`"ipa"` or `"bse"`) |
| `shg_bond_response` | `bool` | `False` | Include a chemical bond term whose scalar coefficient reverses with the bond |
| `shg_virtual_moments` | `bool` | `False` | Moments weighted by squared and inverse-squared virtual-state energies |
| `shg_normalize_multipoles` | `bool` | `False` | Normalize local angular features before constructing rank-three weights |
| `static_em_closure_mode` / `ionic_closure` | `str` | `"legacy"` / `"legacy"` | Electronic closure also accepts `coupled_exact` or `coupled_delta`. Ionic closure accepts `distill` or `exact_delta`. |
| `elastic_eval_mode` / `elastic_eval_ions` | `str` | `"head"` / `"clamped"` | Use `exact_hessian` for energy curvature and `relaxed` for internal relaxation. |

The [constructor](../kernel/03_backbone/01_configuration.py#L155-L162) checks the combination of pole model, modal screening, virtual moments and oscillator budget. Modal screening enables a separate bare response through `learn_ipa_response`. Coupled static closure requires a positive `field_scale`, and `ionic_soft_thz2` sets the upper end of the low-frequency interpolation at 0.001 THz² by default.

### Electronic structure and electron–phonon interactions

The orbital basis fixes the dimension and ordering of the electronic eigenproblem. In a nonorthogonal basis, the displacement derivative for electron–phonon coupling (EPC) includes the change in orbital overlap. Periodic crystals also admit a [polar contribution](QUANTUM_BAND_AND_EPC.md) determined by Born charges and electronic screening.

**Table 7. Orbital, optical baseline and vibrational settings.** An optional value of `None` delegates selection to the configuration and data readers.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `band_cutoff` | `Optional[float]` | `None` | Real-space cutoff for two-center Hamiltonian and overlap blocks |
| `orbital_basis_spec` / `orbital_basis` | `Optional[str]` | `None` | Per-element angular-momentum basis definition |
| `enable_soc` / `orthogonal_wannier` | `Optional[bool]` | `None` | Spin–orbit coupling with two-component spinors and the optional identity overlap convention |
| `enable_band_optical_baseline` | `bool` | `False` | Evaluate optical transitions using the orbital model and its band matrix elements |
| `optical_band_inline` | `bool` | `False` | Compute the band contribution during the forward pass using Löwdin orthogonalization |
| `optical_k_grid` / `optical_band_window_ev` / `optical_eta_ipa_ev` | `int` / `float` / `float` | `6` / `8.0` / `0.08` | Brillouin-zone mesh, energy window, and broadening for microscopic optics |
| `optical_field_model` / `optical_mixing_rule` / `optical_pole_model` | `str` | `"legacy"` / `"additive"` / `"continuum"` | Selects microscopic local-field, baseline fusion, and pole formulation |
| `epc_ad_mode` / `frohlich_metal_gate` | `Optional[str]` / `Optional[bool]` | `None` / `None` | Displacement differentiation (resolved to `head`) and carrier compressibility in the Fröhlich interaction |
| `epc_ewald` / `epc_wire_radius` / `epc_lab_frame` | `Optional[float]` / `Optional[float]` / `Optional[bool]` | `None` | [Resolved parameters](../kernel/10_scattering/06_scattering_plan.py#L47) of 0.12 Å⁻² and 1 Å, with a comoving orbital frame |
| `epc_sheet_dipoles` | `bool` | `True` | Resolve the normal dipole channel in the polar interaction of a sheet |
| `phonon_eval_mode` | `str` | `"short_polar"` | Phonon dynamical matrix assembly mode |
| `enable_waloss` / `waloss_dim` / `legacy_wf_head` | `bool` / `int` / `Optional[bool]` | `False` / `0` / `None` | [Deprecated fixed-basis readout](#waloss-primitive) for earlier orbital archives |

The [option parser](../kernel/02_archives/09_stress_targets.py#L213) checks dimensions and grid sizes before constructing the model. For a polar calculation, supply `epc_born_input` in elementary charges or let the model compute the Born tensor. The latter route divides the mixed displacement–field derivative by `field_scale` once to recover the physical field response.

## Training configuration

[`TrainConfig`](../kernel/13_training/01_configuration.py) stores the sources, optimization settings, target weights and validation controls for a selected model. The [training mode](TRAINING_AND_VALIDATION.md#choosing-a-training-mode) determines which parameter groups participate in the updates.

### Mode, optimization and data access

Subsampling determines membership of the training set, while the batch sampler groups these structures for each parameter update. An exponential moving average (EMA) can supply smoother parameter estimates for validation.

**Table 8. Optimizer and data access.** The learning rates refer to AdamW updates before any scheduling.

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

**Table 9. Statistical controls.** Reference fitting and metal classification use the training partition.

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

The [loss calculation](../kernel/13_training/02_losses.py) combines the supervised components selected for the current batch. A positive coefficient contributes only where the corresponding property has a reference value and an active prediction.

**Table 10. Initial loss coefficients.** The wavefunction alignment loss (WALoss) uses an earlier fixed orbital basis. IPA, RPA, BSE and SHG denote the optical channels in Table 6.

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

The native interface exposes individual tensors in the automatic differentiation graph for calculations that require further derivatives. To inspect the shapes of the energy and force arrays, the example initializes a small model on a nonperiodic copper graph.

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

[`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L535) accepts flags for mechanical and electric derivatives and for the effective magnetic field. To obtain spectra, activate the required modules and pass a dictionary of photon grids through `optics_grids`.

Continuing with the same model, set a common photon grid in eV to check [spectral axis order](INTERFACES.md#spectral-axes-and-observation-settings). The final dimension holds the real and imaginary components of each tensor.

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

The specialized solvers cache information for one geometry and parameter state. Rebuild the solver when either changes, supply fractional reciprocal coordinates for `k` and `q`, and express masses in unified atomic mass units.

**Table 11. Calls for derivatives and selected electronic or vibrational states.** The model and batch refer to the native graph interface above.

| Calculation | Entry point |
| --- | --- |
| Forward pass through Apple MLX | [MLXEngine](../kernel/12_mlx/10_engine.py#L3) uses `MLXEngine(model).forward(model, batch, compute_forces=True)`. |
| Supercell derivatives | [ExactADSupercellEngine](../kernel/09_hamiltonian/06_differentiation.py#L3) accepts `model, batch` and resolves derivatives by periodic image. The orbital calculation requires an active `band_hamiltonian` with parity splitting. |
| Mode derivatives | `dynamical_matvec(q, mode, masses)` and `partial_modes(q, masses, count)` apply the short-range dynamical matrix and resolve selected modes. |
| Orbital displacement | `compute_bloch_gS_jvp(k, q, mode, masses, include_overlap=True)` differentiates the Bloch blocks along a chosen mode. |
| Force constants | [CoupledForceConstants](../kernel/09_hamiltonian/05_force_constants.py#L148) evaluates `dynamical_matrix(q, masses, direction=direction)` for a specified wave vector and atomic masses. |
| Band windows | `QuantumWindowEngine(model, batch)` provides `bands(k_points)` and `fermi_level(k_points)` for the chosen electronic basis. |
| Selected vibrational modes | [QuantumWindowEngine](../kernel/10_scattering/09_quantum_window.py#L3) evaluates `phonons(q_points, count=count)` for the requested mode count. |

### WALoss primitive

The deprecated fixed-basis head remains available for archives in a common orbital frame. Its [wavefunction alignment loss](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) compares diagonal shifts and orbital mixing in the reference eigenbasis. The standalone function accepts a Hermitian matrix of shape `(K, K)` or a batch of shape `(B, K, K)`, with eigenvectors in columns.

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

The component losses in this example are 0.01 and 0.04 eV² with unit coefficients. The archive convention pairs a real symmetric `orbital_hamiltonian` with `orbital_eigenvectors` and requires a common `waloss_dim`. For orbitals attached to individual atoms, select [`band_hamiltonian`](QUANTUM_BAND_AND_EPC.md) and supply the basis and periodic image labels.

## Commands

Use the package command for prediction, relaxation, evaluation, and export with structured inputs and outputs. The single-file program adds training, dataset preparation, and numerical checks to the commands available from a checkout.

```bash
python3 -m e3mu --help
python3 E3_miu_GNN.py train --help
python3 E3_miu_GNN.py evaluate --help
python3 E3_miu_GNN.py self-test --help
```
