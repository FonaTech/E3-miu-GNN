# Structures, tensor conventions and simulation interfaces

A structure file specifies the nuclei and the cell, but an applied field or a magnetic configuration can change their forces at identical coordinates. The prediction record connects those forces to a checkpoint, a choice of interactions and the physical inputs supplied to the calculation.

## Choose an interface

A simulation can request the energy and forces of successive structures through one calculator attached to the atomic system. Exporting a spectrum or scattering tensor also requires the photon or wave-vector axes used in the calculation. For custom responses, the native graph call exposes the derivative controls directly.

**Table 1. Entry points and records for reproducing a calculation.**

| Calculation | Entry point | Record to keep |
| --- | --- | --- |
| Inspect a checkpoint or evaluate individual structures | [`e3mu.inspect_checkpoint` and `e3mu.predict`](API.md) | File identity, selected Hamiltonian, system inputs, units and predictions |
| Optimize atomic positions or run a trajectory | [`E3MUCalculator`](COUPLING.md#ase) in the Atomic Simulation Environment (ASE) | Structure, constraints, stopping condition and force history |
| Execute an external job | `python3 -m e3mu predict` or `run-task` | Versioned request, result and input files |
| Export optical spectra, bands or electron–phonon matrix elements | `python3 E3_miu_GNN.py predict` | Arrays, axes and metadata in JSON or a compressed NumPy archive |
| Differentiate a tensor or construct a batch | [`MixedGranularityE3GNN.forward`](API.md#graph-and-response-calculations) | Configuration, active sockets, graph offsets and derivative switches |
| Fit and inspect a model interactively | `python3 E3_miu_GNN.py gui` or `gui-tk` | Resolved controls, dataset, partitions, checkpoint and validation history |

### Checkpoint modes

Each prediction command accepts `--model-mode`, which corresponds to the `model_mode` argument of the Python package. In `auto` mode, the loader first checks the checkpoint for an explicit `recommended_inference_mode`. When this field is absent, `training_mode="base"` selects `ground_only`, while `response` and `joint` select `full_coupled`.

When the training stage is unknown, the loader examines the finite response loss weights recorded in the checkpoint. A positive weight selects coupled inference, while a recorded set with no positive weight selects the local potential. If both sources of information are absent, the loader recognizes `base` in the filename as a separate token delimited by whitespace, `.`, `-` or `_`. Older files with no such indicator retain the complete calculation.

The [checkpoint manifest](../coupling/model_manifest.schema.json) gives the recommendation under `inference`, while a package prediction records the decision in `model.requested_mode`, `model.mode` and `model.mode_reason`. The `configured_physics` list describes mechanisms in the configuration, while `active_sockets` identifies the selected modules. The mode, geometry and supplied physical state determine which of them contribute to a [particular evaluation](COUPLING.md#selecting-the-physical-interactions).

### Two prediction commands

A conventional face-centered cubic cell of copper provides a direct comparison of energy and force arrays across the two interfaces. Save one geometry at a prescribed lattice constant for both commands.

```python
from pathlib import Path
from ase.build import bulk
from ase.io import write

Path("build/interfaces").mkdir(parents=True, exist_ok=True)
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
write("build/interfaces/copper.extxyz", atoms)
```

```bash
model="models/base model with E-MAE 0.43eV_atoms.pt"
run=build/interfaces
python3 -m e3mu predict "$model" "$run/copper.extxyz" \
  --model-mode auto --device cpu --output "$run/auto.json"
python3 E3_miu_GNN.py predict "$model" \
  --structure "$run/copper.extxyz" --device cpu --model-mode auto \
  --observable energy --observable forces --out "$run/tensors.npz"
```

The package writes a structured prediction and the tensor exporter stores the metadata as a scalar JSON string in the NumPy archive. The comparison reads the mode and dimensionality before matching the force components in atom order.

```python
import json
from pathlib import Path
import numpy as np

run = Path("build/interfaces")
record = json.loads((run / "auto.json").read_text())
with np.load(run / "tensors.npz", allow_pickle=False) as arrays:
    metadata = json.loads(arrays["metadata_json"].item())
    runtime = metadata["inference_runtime"]
    assert record["model"]["mode"] == runtime["model_mode"] == "ground_only"
    assert metadata["dimension"] == 3
    assert arrays["forces"].shape == (4, 3)
    for name in ("energy", "forces"):
        np.testing.assert_allclose(arrays[name], record["results"][name],
                                   atol=2.e-5, rtol=0)
    print(runtime["mode_reason"], arrays["energy"].item())
```

With PyTorch 2.10.0 in single precision on the CPU, both commands selected `ground_only` and returned −15.678076 eV for the four atoms. The force components agreed within the stated tolerance for every atom and Cartesian direction at zero applied field.

## Script interface

After [installation](API.md#installation), the `e3mu` executable accepts the same arguments as `python3 -m e3mu`. The global `--pretty` option precedes the action, while `--output` names the machine-readable result of that action.

```bash
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu --pretty inspect "$model" \
  --output build/interfaces/checkpoint.json
python3 -m e3mu predict "$model" coupling/cu4.xyz \
  --device cpu --properties energy,forces \
  --total-charge 0 --electric-field 0 0 0 \
  --output build/interfaces/cluster.json
```

**Table 2. Package actions and output formats.**

| Action | Arguments and behavior | Output |
| --- | --- | --- |
| `inspect` | Load a native checkpoint and read its model and training metadata | `e3mu-model-manifest-v1` |
| `predict` | The default `--index 0` reads the first frame, and `--index :` reads the trajectory | `e3mu-prediction-v1` for one frame or `e3mu-prediction-batch-v1` for several |
| `relax` | One frame, fixed cell, `--optimizer FIRE` or `BFGS`, force threshold `--fmax` and iteration limit `--steps` | `e3mu-relaxation-v1`, optional `--trajectory` and `--output-structure` |
| `evaluate` | Dataset, `--split` set to `train`, `val`, `test` or `all`, and `--batch-size` | Counts and errors for observed targets |
| `phonon` | Periodic structure, `--supercell`, `--displacement`, `--dos-mesh` and required `--output` | [Phonopy frequencies and density of states](COUPLING.md#finite-displacement-phonons) |
| `export-sevennet` | `--model-output` names the serialized local model, while `--output` names its report | [`e3mu-sevennet-export-v1`](COUPLING.md#sevennet-style-interoperability) |
| `run-task` | File containing a versioned task | Result of the requested action |

A successful command returns status zero and prints JSON to standard output. For a relaxation, `converged` indicates whether the optimizer met the specified force tolerance within the step limit. A [runtime failure](../e3mu/cli.py#L213-L238) returns status one and sends `e3mu-error-v1` to standard error with `error.type` and `error.message`. Malformed arguments can instead produce a usage message and status two during parsing.

### Declarative task interface

A task file preserves the controls of one calculation for a workflow engine or a later run. The [supplied request](../coupling/task_example.json) evaluates the isolated neutral copper cluster in zero applied field.

```json
{
  "schema": "e3mu-task-v1",
  "action": "predict",
  "checkpoint": "models/base model with E-MAE 0.1428eV_atoms.pt",
  "structure": "coupling/cu4.xyz",
  "options": {
    "device": "cpu",
    "model_mode": "auto",
    "properties": ["energy", "forces"],
    "spin_policy": "auto",
    "total_charge": 0.0,
    "electric_field": [0.0, 0.0, 0.0]
  }
}
```

```bash
python3 -m e3mu run-task coupling/task_example.json \
  --output build/interfaces/task-result.json
```

Run this request from the repository root because the process resolves each relative path from its working directory. The [dispatcher](../e3mu/api.py#L517-L548) passes `options` as keyword arguments to the selected Python function, so `output_structure` names the final geometry of a relaxation.

A `phonon` task takes a nested `supercell_matrix` and an optional list of equally spaced temperatures under `thermal_temperatures_K`. Since `evaluate` processes an archive partition, it takes a `dataset` path in place of a single `structure`. An `export_sevennet` task writes its binary to `options.output` and its report to the path specified after `--output`.

The [workflow example](COUPLING.md#workflow-engines-and-services) validates the file arguments against the [request schema](../coupling/task_request.schema.json), then checks the model manifest, output schema, chemical species and force dimensions. Retain the input structure for custom spin and polarization arrays, since the JSON structure record covers the geometry, species and periodicity.

## Structure and graph

Each [`Configuration`](../kernel/01_foundations/04_graphs.py#L79) combines an atom list and a lattice with the physical properties of one structure. The periodicity flag on each lattice row determines whether its vector generates translated copies of the atoms. An additional vector representing vacuum can change the height of a slab cell without adding a third periodic direction.

**Table 3. Geometry and physical inputs for a structure of N atoms.**

| Input | Shape | Physical convention |
| --- | --- | --- |
| `atomic_numbers` | `(N,)` | Positive atomic numbers present in the checkpoint's element table |
| `positions` | `(N, 3)` | Cartesian coordinates in Å |
| `cell` | `(3, 3)` | Lattice vectors in rows, in Å |
| `pbc` | `(3,)` | Boolean flags in the order of the cell rows |
| `properties["total_charge"]` | Scalar | Charge of the supplied structure in elementary charges |
| `properties["field"]` | `(3,)` | Cartesian electric field in V/Å, a polar vector |
| `properties["polarization_origins"]` | `(N, 3)` | Optional fractional origins, one row per site |
| `properties["spins"]` | `(N, 3)` | Dimensionless axial vectors, odd under time reversal |
| `properties["reference_spins"]` | `(N, 3)` | Reference directions for a magnetic stress difference |

The geometry check requires a finite cell matrix and linearly independent vectors along the periodic axes. A wire or sheet can have zero rows along open directions because its mechanical normalization uses only the periodic span. The slab Ewald correction needs a nonzero cell volume for its [electrostatic boundary convention](PHYSICS.md#electrostatic-boundaries-and-periodicity).

In the package, `total_charge` and `electric_field` come from the calculator arguments and default to zero. For a file-based calculation, pass the same values to `python3 -m e3mu predict` through `--total-charge` and `--electric-field`. The [tensor exporter](../kernel/17_interfaces/04_prediction.py#L70-L88) accepts `--charge` for a structure or as an override of an archived charge. Use the package or a native graph to prescribe a finite field or magnetic state.

### Periodic images and edge orientation

[`AtomicData.from_config`](../kernel/01_foundations/04_graphs.py#L286) maps each atomic number to its index in the element table and constructs directed edges within the model cutoff. For lattice rows $`A`$, the integer image $`n_{ij}`$ identifies the translated neighbor of site $`i`$. The displacement stored through the edge indices and Cartesian translation is

```math
d_{ij}=r_j-r_i+t_{ij},\qquad t_{ij}=n_{ij}A .
```

Several images of the same site can lie inside the cutoff, including periodic self-images. Since the endpoint indices alone cannot distinguish these edges, reorder the translations together with the indices during a sort. Reversing a directed edge exchanges its endpoints and reverses the sign of its translation.

The native `shifts` array contains Cartesian translations, whereas a [SevenNet-style input](COUPLING.md#reconstructing-the-periodic-input) supplies the integer images as `pbc_shift`. Under a [rotation or reflection](../tests/test_euclidean_symmetry.py), the image indices remain fixed and both the lattice and the Cartesian translations follow the frame.

### Polarization origins in a structure file

An ASE structure stores `polarization_origins` as a per-atom array, which extended XYZ can preserve alongside the positions. Each fractional coordinate refers to the corresponding cell row, with zero entries required along the open directions. Under the default `periodic_charge_displacement=False`, omission retains only the components of the charge coordinates perpendicular to the periodic span. An explicit zero array selects the supplied positions on all axes, including the periodic ones.

The [finite-field example](COUPLING.md#a-finite-field-cell-with-explicit-origins) moves an atom by one lattice vector and updates its origin by the same integer image. During a homogeneous deformation, the Cartesian origin moves with the lattice because its fractional coordinates stay fixed. Replicating the cell requires transforming the fractional origins to the supercell basis before applying an atomic displacement.

### Batched graphs

PyTorch Geometric forms one batch by concatenating the atom and edge arrays of the individual structures. The dimensions below count graphs $`G`$, atoms $`N`$ and directed edges $`E`$ over that entire batch.

**Table 4. Native arrays after collation.**

| Array | Stored shape | Interpretation |
| --- | --- | --- |
| `positions`, `atom_types`, `atomic_numbers` | `(N, 3)`, `(N,)`, `(N,)` | Coordinates, element-table indices and atomic numbers |
| `batch`, `ptr` | `(N,)`, `(G+1,)` | Graph indices of atoms and offsets of the graph slices |
| `edge_index`, `shifts` | `(2, E)`, `(E, 3)` | Endpoints with batch offsets and Cartesian image translations |
| `cell`, `pbc` | `(3G, 3)`, `(G, 3)` | Reshape the cell as `(G, 3, 3)` before selecting a graph |
| `total_charge`, `field` | `(G,)`, `(G, 3)` | Total charges and applied fields |
| `polarization_origins`, `has_polarization_origins` | `(N, 3)`, `(G,)` | Fractional origins and a Boolean indicating explicit selection for each graph |

For graph `g`, the atom slice runs from `ptr[g]` up to but excluding `ptr[g+1]`. The following example combines the isolated cluster and periodic copper cell at a common 5 Å cutoff. Although both contain four atoms, the periodic images raise the number of directed edges from 12 to 168.

```python
import numpy as np
import torch
from ase.build import bulk
from ase.io import read
import E3_miu_GNN as kernel

def graph(atoms):
    config = kernel.Configuration(
        atomic_numbers=atoms.numbers, positions=atoms.positions,
        cell=atoms.cell.array, pbc=tuple(atoms.pbc),
        properties={"total_charge": 0.0, "field": np.zeros(3)},
        property_weights={}
    )
    return kernel.AtomicData.from_config(
        config, z_table=kernel.AtomicNumberTable([29]), cutoff=5.0
    )

cluster = graph(read("coupling/cu4.xyz"))
crystal = graph(bulk("Cu", "fcc", a=3.61, cubic=True))
batch = kernel._TGBatch.from_data_list([cluster, crystal])
i, j = batch.edge_index
d = batch.positions[j] - batch.positions[i] + batch.shifts
assert batch.ptr.tolist() == [0, 4, 8]
assert torch.equal(batch.batch[i], batch.batch[j])
assert torch.bincount(batch.batch[i]).tolist() == [12, 168]
assert torch.all(torch.linalg.vector_norm(d, dim=-1) < 5.0)
print(batch.cell.reshape(-1, 3, 3), batch.pbc)
```

The [archive schema](../kernel/01_foundations/05_schema.py) stores the optional origins under `structures/polarization_origins`, using the atom offsets in `structures/atom_ptr`. The Boolean column `structures/has_polarization_origins` distinguishes a deliberately chosen zero origin from a padded row in a mixed batch. The supervision masks under `masks/` independently select the reference values that enter the [training objective](DATASETS.md).

## Spin states

For each structure, the [ASE adapter](../e3mu/calculator.py#L101) reads the first available array in the sequence `e3mu_spins`, `spins` and `initial_magmoms`. A scalar moment chooses the sign of the Cartesian $`z`$ direction, while a vector supplies a direction in three dimensions. The adapter sets spins with norm at most $`10^{-10}`$ to zero and normalizes the remaining vectors. A separate learned amplitude sets the magnetic moment along each supplied direction.

**Table 5. Spin selection in the package and calculator.**

| `spin_policy` | With nonzero spins | With absent or all-zero spins |
| --- | --- | --- |
| `auto` | Evaluate the magnetic term in a compatible coupled configuration | Continue with the other active interactions |
| `required` | Require `full_coupled`, `enable_spin=True` and an active `spin_hamiltonian` socket | Raise an error |
| `off` | Omit the magnetic term | Omit the magnetic term |

The native `Configuration` preserves the supplied spin components, so varying a Cartesian graph coordinate can also change the length of the spin. Renormalization after a perturbation instead projects the variation onto the tangent plane at a unit spin. The [mixed-response test](COUPLING.md#mechanical-and-magnetic-response) varies the Cartesian components directly to retain the longitudinal derivative of the energy.

### Magnetic stress from two spin states

At identical geometry, `magnetoelastic_stress` measures the stress of the target state minus the stress of the reference. Supply the second state as `e3mu_reference_spins` or `reference_spins` with one three-vector per site. The example imposes two synthetic spin arrangements on the same cubic lattice and gives both the same nonmagnetic third site.

```python
import numpy as np
import torch
from ase.build import bulk
import e3mu
from E3_miu_GNN import AtomicNumberTable, MixedGranularityE3GNN, ModelConfig

torch.set_default_dtype(torch.float64)
torch.manual_seed(41)
cfg = ModelConfig(dtype="float64", num_channels=8, num_radial_basis=4,
                  num_interactions=2, enable_spin=True, enable_dmi=True)
model = MixedGranularityE3GNN(
    z_table=AtomicNumberTable([29]), atomic_energies_1d=[0.], cfg=cfg
).eval()
model.set_active_sockets(["pes_core", "spin_hamiltonian"])
with torch.no_grad():
    model.spin_layer.j_head[-1].bias.fill_(.03)
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.set_array("e3mu_spins", np.array([
    [0., 0., 2.], [.5, 0., 0.], [0., 0., 0.], [0., 1., 0.]
]))
atoms.set_array("e3mu_reference_spins", np.array([
    [0., 0., 2.], [0., 0., 1.], [0., 0., 0.], [0., 0., 1.]
]))
options = dict(device="cpu", model_mode="full_coupled", spin_policy="required")
record = e3mu.predict(
    model, atoms, **options,
    properties=["stress", "magnetoelastic_stress", "effective_field"]
)
values = record["results"]
assert np.shape(values["stress"]) == (6,)
assert np.shape(values["magnetoelastic_stress"]) == (3, 3)
assert np.shape(values["effective_field"]) == (4, 3)
```

An independent calculation on the reference state gives a second estimate of the same stress difference. Since ASE stores the total bulk stress as six components, the comparison first converts the difference back to a Cartesian matrix.

```python
from ase.stress import voigt_6_to_full_3x3_stress

ref = atoms.copy()
ref.set_array("e3mu_spins", atoms.arrays["e3mu_reference_spins"].copy())
other = e3mu.predict(model, ref, **options, properties=["stress"])
difference = np.subtract(values["stress"], other["results"]["stress"])
paired = np.asarray(values["magnetoelastic_stress"])
np.testing.assert_allclose(paired, voigt_6_to_full_3x3_stress(difference),
                           atol=1e-11, rtol=1e-9)
print(np.max(np.abs(paired)))
```

With the prescribed exchange bias and seed 41, the largest absolute component of the stress difference is 0.00385685 eV/Å³. The [paired stress](PHYSICS.md#magnetoelastic-stress) differentiates the change in total energy, including any change in the nonmagnetic contributions induced by spin feedback.

## Energy, mechanics and electromagnetic observables

The native [forward call](../kernel/11_energy/10_coupled_model.py#L535) reserves a common tensor layout so structures of different lattice rank can share a batch. The active sockets, lattice rank and derivative switches identify the physical entries for each graph. The package checks those conditions when a caller requests a specific observable.

**Table 6. Energies and mechanical tensors.**

| Native output | Shape | Unit or definition |
| --- | --- | --- |
| `energy` | `(G,)` | Total energy in eV for each structure |
| `energy_short`, `energy_qeq`, `energy_pme`, `energy_d4`, `energy_spin`, `energy_response` | `(G,)` each | [Additive contributions](COUPLING.md#energy-decomposition) in eV |
| `forces` | `(N, 3)` | Negative position gradient in eV/Å |
| `stress` | `(G, 3, 3)` | Tensile bulk stress in eV/Å³ |
| `stress_sheet` | `(G, 3, 3)` | Cartesian stress in the periodic plane in N/m |
| `stress_wire` | `(G, 3, 3)` | Axial stress per repeat length in eV/Å |
| `stress_l1`, `stress_l2`, `stress_l3`, `stress_dispersion` | `(G, 3, 3)` each | Component bulk stresses in eV/Å³ |
| `elastic_tensor`, `elastic_voigt` | `(G, 3, 3, 3, 3)`, `(G, 6, 6)` | Cartesian stiffness and Voigt matrix per physical periodic measure |
| `stiffness_sheet` | `(G, 3, 3)` | In-plane Mandel stiffness in N/m |
| `binding_energy_areal` | `(G,)` | Binding energy per area in meV/Å² |

For periodic structures, the [stress calculation](../kernel/11_energy/02_derivatives.py#L631) assigns each graph to the tensor corresponding to its lattice rank. A wire or sheet uses the length or area of its periodic cell, independently of any transverse vacuum thickness. An isolated cluster has no periodic stress.

A sheet stress and a sheet stiffness have the same array dimensions but use different bases. Stress carries Cartesian laboratory indices, while [sheet stiffness](../kernel/04_geometry/04_elasticity.py#L20-L24) maps symmetric in-plane strains to in-plane stresses. For orthonormal in-plane axes $`u`$ and $`v`$, the Mandel strain coordinate is

```math
\varepsilon_{\rm M} =
(\varepsilon_{uu},\varepsilon_{vv},\sqrt{2}\,\varepsilon_{uv})^{\mathsf T}.
```

Applying the same shear factor to stress preserves the work under this change of coordinates. The pure shear stiffness in the Mandel matrix then equals twice the corresponding Cartesian shear coefficient.

**Table 7. Electric and magnetic observables at unit field scale.**

| Native output | Shape | Unit or definition |
| --- | --- | --- |
| `charges` | `(N,)` | Site charge in elementary charges |
| `c6` | `(N,)` | Atomic dispersion coefficients in eV Å⁶ |
| `dipole`, `atomic_dipoles`, `induced_dipoles` | `(G, 3)`, `(N, 3)`, `(N, 3)` | Total, site and induced dipoles in e Å |
| `polarizability`, `atomic_polarizability` | `(G, 3, 3)`, `(N, 3, 3)` | Total and site tensors in the configured polarizability convention |
| `bec` | `(N, 3, 3)` | Born effective charge in e, dipole component before displacement direction |
| `piezoelectric` | `(G, 3, 3, 3)` | Reference-volume dipole derivative in C/m², polarization component followed by the two symmetric strain indices |
| `magnetoelastic_stress` | `(G, 3, 3)` | Target minus reference bulk stress in eV/Å³ |
| `magnetic_moments` | `(N, 3)` | Site moments in Bohr magnetons |
| `effective_field` | `(N, 3)` | Negative spin gradient in eV per unit spin |
| `spin_pair_index`, `Jij`, `DMIij` | `(2, P)`, `(P,)`, `(P, 3)` | Endpoints of P pairs, exchange and Dzyaloshinskii–Moriya vector in eV |
| `Di` | `(N, 3, 3)` | Single-ion anisotropy in eV |

For nonzero `field_scale` equal to $`s`$, the field entering the energy is $`s`$ times the supplied field. Divide the total dipole, Born charge and piezoelectric derivative by $`s`$ to express them per physical field. The total polarizability involves two field derivatives and hence a factor of $`s^2`$. The [field conventions](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) also specify the affine term in bulk piezoelectricity.

The [dispersion readout](../kernel/11_energy/06_dispersion.py#L142-L145) scales each diagonal coefficient by the learned `c6_scale` when present. The [molecular calculation](../kernel/11_energy/06_dispersion.py#L235-L245) and [periodic pair sum](../kernel/11_energy/06_dispersion.py#L147-L156) use the unscaled dispersion model for the energy. In the [magnetic calculation](../kernel/11_energy/07_magnetism.py), `J_effective` and `DMI_effective` average over pairs and `Di_effective` averages over sites.

For a bulk insulator at zero field, `E3_miu_GNN.proper_piezoelectric(e, P, field_scale=s)` converts the reported tensor `e` and the polarization `P` in C/m² to the [proper strain response](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity). The tensors share all leading batch axes. Use the same polarization branch for both inputs.

### Derivative requests and ASE conventions

**Table 8. Tensor switches and corresponding property requests.**

| Quantity | Native request | Package property |
| --- | --- | --- |
| Forces | `compute_forces=True` | `forces`, also evaluated with the energy |
| Periodic stress | `compute_stress=True` | `stress_wire`, `stress_sheet` or `stress` for one, two or three periodic axes |
| Bulk contributions | `compute_stress_components=True` | `stress_l1`, `stress_l2`, `stress_l3` or `stress_dispersion` |
| Born effective charges | `compute_bec=True` | `bec` |
| Bulk piezoelectric tensor | `compute_piezoelectric=True` | `piezoelectric` |
| Magnetic stress difference | `compute_magnetoelastic=True` | `magnetoelastic_stress` with two spin states on the same bulk cell |

ASE uses the order `xx, yy, zz, yz, xz, xy` for the symmetrized bulk stress and returns the full matrix with `atoms.get_stress(voigt=False)`. The component stresses and the paired magnetic difference retain both Cartesian indices. The ASE `free_energy` property holds the predicted energy, while [vibrational free energy](COUPLING.md#finite-displacement-phonons) requires the phonon calculation.

The rank-specific names `stress_wire` and `stress_sheet` trigger the appropriate strain derivative in `e3mu.predict` or `calc.get_property`. The following calculation uses cells with zero vectors on their nonperiodic axes and checks that the transverse stress vanishes.

```python
import numpy as np
from ase import Atoms
from e3mu import E3MUCalculator

model = "models/base model with E-MAE 0.1428eV_atoms.pt"
calc = E3MUCalculator(model, device="cpu", log=lambda _: None)
wire = Atoms("Cu", positions=[[0., 0., 0.]],
             cell=[2.58, 0., 0.], pbc=[True, False, False])
sheet = Atoms("Cu", positions=[[0., 0., 0.]],
              cell=[2.58, 2.58, 0.], pbc=[True, True, False])
for atoms, name, axes in [(wire, "stress_wire", 1), (sheet, "stress_sheet", 2)]:
    tensor = calc.get_property(name, atoms)
    assert tensor.shape == (3, 3)
    np.testing.assert_allclose(tensor[axes:, :], 0., atol=1e-8)
    print(name, tensor.diagonal())
```

For each property, the [package predictor](../e3mu/api.py#L243) first checks `calculator.results` and then the available tensors in `last_outputs`. The calculator removes the one-graph axis from `dipole`, `polarizability`, `piezoelectric` and the listed stress matrices. Raw tensors retain the native batch axis, including for the response of a single periodic cell. A request for `virial` raises an error because the calculator provides tensile stress as its mechanical response.

In the tensor exporter, `--observable stress_sheet` requests the strain derivative in either model mode. The auxiliary outputs `stiffness_sheet` and `binding_energy_areal` require a sheet with the corresponding readout enabled. A Base checkpoint records these names under `ground_auxiliary_outputs` when the respective training weights are positive.

The optional output `orbital_hamiltonian` stores a real matrix in eV with shape `(G, K, K)`, where `K` equals [`waloss_dim`](API.md#waloss-primitive). The periodic orbital representation below assigns separate indices to sites, translations and Bloch wave vectors.

## Optical response

The native `optics_grids` dictionary assigns each channel its own photon energies in eV and its own number of points $`F`$. The last axis of a complex spectrum stores the real and imaginary parts in that order.

**Table 9. Optical tensors and corresponding `--observable` selections.**

| Selection | Native tensor | Shape and meaning |
| --- | --- | --- |
| `electronic` | `static_polarizability_reduced` | `(G, 3, 3)`, electronic response at fixed ionic positions |
| `ionic` | `ionic_polarizability_reduced` | `(G, 3, 3)`, ionic increment |
| `relaxed` | `relaxed_polarizability_reduced` | `(G, 3, 3)`, sum of electronic and ionic responses |
| `exciton_binding` | `optical_binding` | `(G,)`, binding energy in eV |
| `ipa` | `ipa_spectrum` | `(G, F, 3, 3, 2)`, independent-particle approximation |
| `rpa` | `rpa_spectrum`, `rpa_interband_spectrum` | `(G, F, 3, 3, 2)` each, random phase approximation with total and interband responses |
| `bse` | `bse_spectrum` | `(G, F, 3, 3, 2)`, causal excitonic response in the channel named for the Bethe–Salpeter equation |
| `shg` | `shg_spectrum` | `(G, F, 3, 3, 3, 2)`, second-harmonic generation with the output polarization index first |

The optical calculation also provides `optical_prior_egap` and `optical_prior_exciton` in eV and a metallic probability `optical_prior_metal`, each of shape `(G,)`. The [optical kernel](../kernel/05_response/04_optical_kernel.py) normalizes the extensive tensor by the physical periodic measure while retaining all three Cartesian directions.

The [units by periodic dimension](PHYSICS.md#mechanical-normalization) apply to the reduced electronic, ionic and relaxed tensors. The bulk electronic tensor includes the vacuum identity once. Adding the ionic increment $`4\pi\alpha_{\rm ion}/V`$ gives the relaxed tensor. The field curvature retains the extensive polarizability of the cell.

### Spectral axes and observation settings

The [exporter](../kernel/17_interfaces/04_prediction.py#L241) defaults to 251 evenly spaced photon energies between 0 and 5 eV. Use `--min-ev`, `--max-ev` and `--points` for a custom axis. Each energy must remain finite and nonnegative at the working precision, with strict increase between successive points.

For an archived sample, combine `--bundle` and `--sample-id` with `--archive-photon-grids` to recover its channel-specific axes. Since the archive specifies the grid, omit the custom bounds when selecting this option. Frozen optical operators require the matching archived transitions for the same sample.

The exported `optics.channels` metadata pairs each material response with its observable spectrum. For linear optics, `--linear-retarded-eta-ev` controls the measurement width and `--rpa-interband-only` selects the interband observable. A resonant exciton projection can shift the photon axis between quasiparticle and independent-particle references.

For second-harmonic generation, `--shg-retarded-eta-ev` supplies the pump width, with twice that width on the output leg. Keep the material spectra, observation settings and energy grids together when comparing these tensors with [optical data](OPTICAL_RESPONSE.md).

## Electronic bands, phonons and scattering

An electron initially at wave vector $`k`$ can absorb a phonon of wave vector $`q`$ and scatter into a state at $`k+q`$. A vertical optical transition preserves crystal momentum, while optical integration requires weights across the Brillouin zone.

The [quantum predictor](../kernel/17_interfaces/04_prediction.py#L134) reads both vectors as fractional coordinates in the reciprocal basis. Repeat `--k-point` for explicit electronic points or use `--k-path` for a path from the zone center to a face. For phonons, repeat `--q-point` for explicit samples or use `--q-grid` for a mesh along each periodic axis. The exporter drops the archived integration weights whenever the user replaces the corresponding grid.

**Table 10. Electronic and vibrational quantities for one graph after removal of padding and selection of bands.**

| Output | Axes or interpretation | Unit |
| --- | --- | --- |
| `H_realspace`, `S_realspace` | Translation block and orbital indices, identified by `band_block_index` | eV and dimensionless |
| `H_k`, `S_k` | Electronic wave vector, orbital indices and complex components | eV and dimensionless |
| `eigenvalues_k` | `(K, bands)` | eV |
| `eigenvectors_k` | Wave vector, basis component, band and complex components | Overlap-normalized amplitudes |
| `g_short_realspace`, `dS_short_realspace` | Displacement derivatives indexed by `epc_triplet_index` | eV/Å and Å⁻¹ |
| `g_long_bloch` | Polar contribution to the Bloch vertex | eV/Å |
| `deformation_potential` | Mass-weighted mode projection | eV/(Å √amu) |
| `phonon_freq_mev` | `(Q, M)` | meV |
| `g_mnnu_sq` | `(K, Q, final, initial, M)` | eV² |
| `electron_linewidth` | `(K, initial)` or `(K, T, initial)` | meV |
| `eliashberg_weights`, `eliashberg_lambda` | Spectral weights and coupling constant | eV and dimensionless |

The grid sizes `K` and `Q` count electronic and phonon wave vectors, while `M` and `T` count modes and temperatures. The initial and final band sets may differ. The archive stores the basis, spin–orbit setting, chemical potential convention and origin of the Bloch vertex in the quantum metadata.

The five entries of `band_block_index` identify the first orbital site, second site and three integer lattice translations. Each `epc_triplet_index` row identifies the Hamiltonian block, displaced primitive site and translation of the displaced image. Keep these indices with the matrices when reconstructing [real-space blocks and scattering amplitudes](QUANTUM_BAND_AND_EPC.md).

A band-edge calculation takes the number of occupied eigenvectors from the archive or from `--n-occupied`, counting each spinor once. The chemical potential supplied by `--fermi-ev` must share the energy zero of the learned Hamiltonian. The `--epc-ad-mode` control selects how electron–phonon coupling is evaluated. The `head` setting uses a learned derivative, while `hybrid` trains that head and applies automatic differentiation during inference. The `exact` setting selects automatic differentiation for inference only.

The polar term accepts `epc_born_input` in elementary charges or computes the Born tensor from the model response. In the latter case the calculation requires a positive field scale and divides the input-field derivative by that scale. Both routes remove the site mean so that the summed Born tensor vanishes.

The [scattering output](../kernel/10_scattering/07_scattering_matrix.py) `g_mnnu_sq` stores squared matrix elements in eV², while the [training metric](../kernel/13_training/01_configuration.py#L293) `epc_g_mev` compares amplitudes in meV. Take the square root of each value and multiply by 1,000 to convert the output to the metric’s units.

## Calculators, export and desktop interfaces

The native calculator retains the fitted parameters for physical derivatives, while a [SevenNet-style export](COUPLING.md#sevennet-style-interoperability) serializes a local graph for energy and forces. For the desktop training environment, launch `python3 E3_miu_GNN.py gui` for PyQt6 or `python3 E3_miu_GNN.py gui-tk` for Tkinter.

The [PyQt6](../kernel/16_desktop/08_qt_controls.py#L52) and [Tkinter](../kernel/16_desktop/04_tk_controls.py#L3) panels use the same [session controller](../kernel/17_interfaces/09_sessions.py) to resolve the training configuration. It starts by identifying the domains and reference labels in the selected dataset. The [dataset adapters](../kernel/17_interfaces/07_adapters.py#L181-L191) examine mixed, composite and unified HDF5 archives, ASE trajectories, Parquet records and extended XYZ files. The [socket router](../kernel/17_interfaces/08_routing.py#L45) uses the resulting manifest to assign an availability state to each physical calculation.

**Table 11. Availability states in the desktop panels.**

| Router state | Meaning |
| --- | --- |
| `AUTO_ACTIVE` | The core potential or a compatible module with a recognized training target |
| `OPTIONAL_COMPAT` | A compatible module without direct supervision, or a reserved entry that remains disabled |
| `UNAVAILABLE` | A required package, domain or prerequisite is absent |

The router excludes incompatible calculations and activates the prerequisites of each remaining request. For example, second-harmonic generation can require an electronic static tensor even when the dataset supplies only a nonlinear spectrum. The static calculation provides a physical input while the measured spectrum supplies the direct loss.

The [control rules](../kernel/17_interfaces/09_sessions.py#L319) link antisymmetric exchange to the spin Hamiltonian and the Ewald option to the charge solver. For a sheet with no vacuum, the Ewald control also requires automatic vacuum padding.

### Reproducing the argon fit

Run `python3 examples/argon.py` to create the [twelve-cluster dataset](../examples/argon.py) and select `build/cluster-example/argon.h5` in the **L1 Base** workflow. The stored split assigns eight structures to training, two to validation and two to testing.

**Table 12. Desktop controls and their resolved training fields for the argon calculation.**

| Setting | Field in the resolved configuration | Value |
| --- | --- | --- |
| Local potential | `mode`, `active_sockets` | `base`, `["pes_core"]` |
| Execution | `device`, `cpu_threads`, `model.dtype`, `seed` | `cpu`, 1, `float32`, 7 |
| Interactions and channels | `model.num_interactions`, `model.num_channels` | 2, 16 |
| Neighbor cutoff and radial functions | `model.r_max`, `model.rbf_type`, `model.num_radial_basis` | 5 Å, `bessel`, 12 |
| Equivariant channels | `model.e3mu_use_parity`, `model.e3mu_use_l3` | `true`, `false` |
| Epochs and batch size | `epochs`, `batch_size` | 180, 4 |
| Initial learning rate and schedule | `lr`, `lr_scheduler` | 0.004, `cosine` |
| Energy and force loss | `w_energy`, `w_forces`, `force_loss` | 1, 100, `mse` |
| Weight decay and exponential moving average | `weight_decay`, `ema_decay` | 0.0001, 0.9 |

The **Live Analysis** view reports validation errors on the energy per atom and Cartesian force components. At the selected epoch 180, the mean absolute errors were 3.65 × 10⁻⁶ eV/atom and 1.76 × 10⁻⁴ eV/Å. The [checkpoint score](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) was 0.0017954 using the two validation scales.

### Observation weights and socket selection

A measured Born effective charge can reflect both charge transfer and changes in local dipoles under atomic displacement. The [routing rule](../kernel/17_interfaces/08_routing.py#L141) assigns its weight to the charge solver when active and otherwise to the static electromagnetic calculation.

The following controller example defines a bulk structure with a Born charge observation, saves the session and restores it against the same dataset. It then disables charge equilibration and finally removes the observation.

```python
import json
from E3_miu_GNN import DatasetManifest, GuiSessionController, LabelSupport

manifest = DatasetManifest(structure_count=1, domains=(3,))
manifest.available_labels["born_effective_charges"] = LabelSupport(train=1)
page = GuiSessionController()
page.set_dataset_manifest(manifest)
page.values["w_bec"] = 0.4
page.apply_panel_state({"sockets": {
    "electrostatics_qeq": {"enabled": True, "weight": 0.5},
    "static_em": {"enabled": True, "weight": 0.25},
}})
print(page.effective_loss_weights()["w_bec"])
saved = json.loads(json.dumps(page.export_v6()))
restored = GuiSessionController()
restored.import_payload(saved)
restored.set_dataset_manifest(manifest)
restored.set_socket_enabled("electrostatics_qeq", False)
print(restored.effective_loss_weights()["w_bec"])
restored.set_dataset_manifest(DatasetManifest(structure_count=1, domains=(3,)))
print(restored.effective_loss_weights()["w_bec"])
```

With the charge solver active, its multiplier of 0.5 gives an effective weight of 0.2 for a page weight of 0.4. The static module takes over after the charge solver is disabled, giving 0.1 with its multiplier of 0.25. An explicit zero weight on an active solver retains ownership of the target. Removing the observation gives a final weight of zero.

### Settings, fitted parameters and validation history

The [`e3mu-gui-config-v6` session file](../kernel/17_interfaces/09_sessions.py#L409) stores the workflow, panel values and socket choices. Restoring the data manifest resolves these settings against the archive selected for the new run. The resolved training file contains the effective controls passed to the trainer, including the nested `model` fields above.

[Auto Research](../kernel/13_training/04_search.py#L505-L515) can hold selected architecture parameters fixed and exclude choices without an eligible training target. The **Apply Best** control in [PyQt6](../kernel/16_desktop/09_qt_application.py#L3151) and [Tkinter](../kernel/16_desktop/05_tk_application.py#L2522) transfers the selected trial values to the corresponding fields.

The trainer resolves `out_ckpt` from the working directory when the user supplies a relative path. With `save_epoch_artifacts=True`, a checkpoint named `model.pt` has a sibling directory `train/model/` containing the [training records](../kernel/15_execution/03_training_loop.py#L2004-L2025). The file `multitask_metrics_history.json` contains validation diagnostics and `memory_history.json` records resource use. Enabling `save_epoch_plots` with Matplotlib installed adds histories and regression plots for the eligible observables under `plots/`.
