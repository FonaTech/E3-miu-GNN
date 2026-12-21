# Structures, tensors and simulation interfaces

**Yufeng Zhan and Guohua Hu**

Two calculations on the same geometry can represent different physical systems if the charge, applied field or magnetic state changes. The checkpoint defines the interactions and the order of the chemical species. Reproducing the calculation in a simulation or analysis program requires both the physical inputs and the model conventions.

[Command line](#script-interface) · [Task files](#declarative-task-interface) · [Graph construction](#structure-and-graph) · [Spin states](#spin-states) · [Tensor outputs](#energy-mechanics-and-electromagnetic-observables) · [Optics](#optical-response) · [Electronic and lattice states](#electronic-bands-phonons-and-scattering)

## Choose an interface

| Calculation | Entry point | Record to retain |
| --- | --- | --- |
| Interactive training and analysis | `python3 E3_miu_GNN.py gui` or `gui-tk` | Dataset manifest, resolved controls, splits, checkpoint and validation history |
| Read a checkpoint and calculate observables | [`e3mu.inspect_checkpoint` and `e3mu.predict`](API.md) | File identity, resolved Hamiltonian, physical inputs, units and results |
| Relax positions or drive a simulation | [`E3MUCalculator`](COUPLING.md) with the Atomic Simulation Environment (ASE) | Structures, forces, constraints and stopping condition |
| Process a structure in a separate process | `python3 -m e3mu predict` or `run-task` | Versioned JSON request and result |
| Export spectra, bands or scattering tensors | `python3 E3_miu_GNN.py predict` | Arrays and metadata in JSON or a compressed NumPy archive (`.npz`) |
| Differentiate an observable or vary the boundary conditions | [`MixedGranularityE3GNN.forward`](API.md#graph-and-response-calculations) | Model configuration, active sockets, batch, derivative switches and axes |

### Checkpoint modes

The [checkpoint manifest](../coupling/model_manifest.schema.json) records the recommended inference mode and its origin. In `auto` mode the calculator first considers an explicit recommendation, then the stage used for training. Older models can supply a filename convention or response loss weights. The [full precedence table](API.md#checkpoint-inspection) includes the fallback for checkpoints with incomplete training metadata.

The `ground_only` calculation evaluates the local potential. In `full_coupled` mode the configured interactions can change the atomic features and contribute to the energy. For a magnetic calculation the supplied spins select the state of the spin Hamiltonian. Check `model.mode`, `model.mode_reason`, `model.configured_physics` and the contributing energies for each result. For property selection, compare the manifest with the recorded loss weights, target masks and validation results for the intended domain.

### Two prediction commands

The [package command](../e3mu/cli.py) selects the Hamiltonian through `--model-mode`, corresponding to the Python argument `model_mode`. The [tensor exporter](../kernel/17_interfaces/04_prediction.py#L338) enables response terms and evaluates the active sockets.

The following comparison uses a conventional face-centered cubic copper cell at a prescribed lattice constant. It writes the same structure to both interfaces.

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
python3 -m e3mu predict "$model" "$run/copper.extxyz" \
  --model-mode full_coupled --device cpu --output "$run/full.json"
python3 E3_miu_GNN.py predict "$model" \
  --structure "$run/copper.extxyz" --device cpu \
  --observable energy --observable forces --out "$run/tensors.npz"
```

```python
import json
from pathlib import Path
import numpy as np

run = Path("build/interfaces")
for name in ("auto", "full"):
    record = json.loads((run / f"{name}.json").read_text())
    print(record["model"]["mode"], record["results"]["energy"])
with np.load(run / "tensors.npz", allow_pickle=False) as arrays:
    metadata = json.loads(arrays["metadata_json"].item())
    print(metadata["dimension"], metadata["optics"]["channels"])
    print(arrays["energy"].item(), arrays["forces"].shape)
    np.testing.assert_allclose(
        arrays["energy"].item(), record["results"]["energy"], atol=2e-5, rtol=0
    )
```

On the CPU with PyTorch 2.10.0 in single precision, `auto` selected `ground_only` and returned −15.67808 eV for the four atoms. Selecting `full_coupled` gave −15.74093 eV and reproduced the tensor export within the comparison tolerance of 0.00002 eV. The checkpoint has no active optical channels, as indicated by the empty list in `metadata["optics"]["channels"]`. The export preserves the array names so that readers can use the same schema for each checkpoint.

## Script interface

Install the [Python package](API.md#installation) to use `e3mu` in place of `python3 -m e3mu`. Place the global `--pretty` flag before the command and `--output` after it to save a formatted result separately from the terminal log.

```bash
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu --pretty inspect "$model" \
  --output build/interfaces/checkpoint.json
python3 -m e3mu predict "$model" coupling/cu4.xyz \
  --device cpu --properties energy,forces \
  --total-charge 0 --electric-field 0 0 0 \
  --output build/interfaces/cluster.json
```

| Subcommand | Inputs and operation | Result |
| --- | --- | --- |
| `inspect` | Reconstruct one native checkpoint and read its capabilities | `e3mu-model-manifest-v1` |
| `predict` | Read an ASE structure or trajectory. The default `--index 0` selects the first frame and `--index :` selects every frame. | `e3mu-prediction-v1` for one frame, `e3mu-prediction-batch-v1` for multiple frames |
| `relax` | Select exactly one frame. Optimize positions at fixed cell with `--optimizer FIRE` or `BFGS`. | `e3mu-relaxation-v1`, optional trajectory and final structure |
| `evaluate` | Select `train`, `val`, `test` or `all` and a batch size | Evaluation report with counts and errors for observed quantities |
| `phonon` | Supply a periodic structure, supercell, displacement and mesh. A report path is required. | [Band, mesh and density of states](COUPLING.md#finite-displacement-phonons) |
| `export-sevennet` | Export the local potential. Use `--model-output` for the binary and `--output` for its report. | `e3mu-sevennet-export-v1` |
| `run-task` | Execute a task recorded in a JSON file | Result of the selected action |

A successful command prints JSON to standard output and returns status zero. A [runtime failure](../e3mu/cli.py#L184-L208) returns status one and writes `e3mu-error-v1` to standard error with `error.type` and `error.message`. Argument parsing precedes dispatch, so a malformed command can instead return status two and print usage. To separate the result from any additional numerical diagnostics, read the named output file after checking the exit status.

### Declarative task interface

The [task schema](../coupling/task_request.schema.json) assigns paths and physical inputs to named fields. Run the [supplied example](../coupling/task_example.json) from the repository root because relative paths resolve from the working directory of the process.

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

The [dispatcher](../e3mu/api.py#L471-L501) passes `options` as Python arguments, including `output_structure` for the final structure of a relaxation. A `phonon` task takes a nested `supercell_matrix` and an optional `thermal_temperatures_K` list. For `evaluate` supply `dataset` in place of `structure`. An `export_sevennet` task writes the binary to `options.output` and the task report to the path given by `--output`.

The schema checks the action and file paths, while the selected calculation checks the numerical values of its inputs. The [workflow example](COUPLING.md#workflow-engines-and-services) validates the checkpoint manifest and the single-frame prediction against their separate schemas.

## Structure and graph

Each [configuration](../kernel/01_foundations/04_graphs.py#L79) represents one structure, with a separate periodicity flag for each row of the lattice matrix. A large nonperiodic cell vector can provide vacuum around a slab without adding a third periodic direction.

| Input | Shape | Physical convention |
| --- | --- | --- |
| `atomic_numbers` | `(N,)` | Positive atomic numbers present in the checkpoint's element table |
| `positions` | `(N, 3)` | Cartesian coordinates in Å |
| `cell` | `(3, 3)` | Lattice vectors as rows in Å |
| `pbc` | `(3,)` | Boolean flags in the same order as the cell rows |
| `properties["total_charge"]` | Scalar | Total structure charge in elementary charges |
| `properties["field"]` | `(3,)` | Electric field in V Å⁻¹, a polar vector |
| `properties["spins"]` | `(N, 3)` | Dimensionless axial vectors, odd under time reversal |
| `properties["reference_spins"]` | `(N, 3)` | Reference state for a magnetic stress difference |

For a periodic structure, the ASE calculator requires a finite nonsingular cell while the tensor exporter checks linear independence of the periodic rows. Supply the cell, all three flags and the atomic numbers explicitly when moving between the two. The calculator takes `total_charge` and `electric_field` from its arguments, with zero defaults. Record these alongside the coordinates even if the input format carries charge metadata.

### Periodic images and edge orientation

[`AtomicData.from_config`](../kernel/01_foundations/04_graphs.py#L264) translates each atomic number into a channel index using the model's element table. It builds the directed neighbor graph at the model cutoff. For a row-vector cell matrix A, the integer image of site j on an edge from i determines its Cartesian shift.

```math
\mathbf d_{ij}=\mathbf r_j-\mathbf r_i+\mathbf t_{ij},
\qquad \mathbf t_{ij}=\mathbf n_{ij}A .
```

The native `shifts` array contains Cartesian translations, while the [SevenNet-style graph](COUPLING.md#sevennet-style-interoperability) receives integer images in the lattice basis. A short bond can cross a cell face even when both stored positions lie inside the cell. Several images can share the same pair of atom indices, so sort each edge together with its image shift. Reversing a directed edge also reverses the sign of its shift.

The [periodic symmetry test](../tests/test_euclidean_symmetry.py) transforms a bond crossing the boundary. Under a rotation or reflection the Cartesian shift follows the frame while the lattice indices stay fixed. Under homogeneous strain the cell and the image vectors deform together.

### Batched graphs

PyTorch Geometric concatenates the atoms and edges of the structures into one batch. The dimensions below count graphs (`G`), all atoms in the batch (`N`) and directed edges (`E`). A structure spanning atoms `ptr[g]` through `ptr[g+1] - 1` has graph index `g`.

| Batch field | Stored shape | Interpretation |
| --- | --- | --- |
| `positions`, `atom_types`, `atomic_numbers` | `(N, 3)`, `(N,)`, `(N,)` | Cartesian positions, element-table indices and atomic numbers |
| `batch`, `ptr` | `(N,)`, `(G+1,)` | Graph index of each atom and offsets for slicing |
| `edge_index`, `shifts` | `(2, E)`, `(E, 3)` | Endpoints with batch offsets and their image translations in Å |
| `cell`, `pbc` | `(3G, 3)`, `(G, 3)` | Reshape the cell as `(G, 3, 3)` before indexing by graph |
| `total_charge`, `field` | `(G,)`, `(G, 3)` | One total charge and one electric field per graph |

The following example combines the isolated copper cluster and the periodic crystal using a common cutoff of 5 Å. Both contain four atoms, yet the cluster has 12 directed edges and the crystal has 168 because it includes periodic images.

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

The [archive schema](../kernel/01_foundations/05_schema.py) separates the physical inputs from reference values. For example, an absent force and an observed zero force can share the same stored numerical value. Their observation weights differ, so only the measured zero contributes to the supervised objective. The [dataset guide](DATASETS.md) follows these weights through batching and evaluation.

## Spin states

The [ASE adapter](../e3mu/calculator.py#L94) reads `e3mu_spins` first, then `spins`, then `initial_magmoms`. A scalar moment specifies the sign along the Cartesian z axis, while a vector supplies the spin direction. Sites at or below the norm threshold of 10⁻¹⁰ retain zero spin. The model predicts the moment amplitude separately and returns the resulting vectors in `magnetic_moments`.

| `spin_policy` | Behavior for a valid spin array | Behavior for absent or entirely zero spins |
| --- | --- | --- |
| `auto` | Use the directions in a compatible coupled calculation | Evaluate the other active interactions |
| `required` | Require a coupled spin-enabled model and at least one nonzero spin | Raise an error |
| `off` | Omit the spin interaction | Omit the spin interaction |

Magnetoelastic stress compares two magnetic states at fixed lattice vectors and atomic coordinates. Supply the reference under `e3mu_reference_spins` or `reference_spins` with one three-vector per site. The following synthetic spin patterns on the conventional copper cell share a nonmagnetic third site. The [checkpoint example](API.md#recovering-the-state-of-an-earlier-checkpoint) explains why this calculation fixes the initialization of the bond features.

```python
import numpy as np
import torch
from ase.build import bulk
import e3mu

torch.manual_seed(41)
model = e3mu.load_checkpoint("models/base model with E-MAE 0.1428eV_atoms.pt")
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.set_array("e3mu_spins", np.array([
    [0., 0., 2.], [.5, 0., 0.], [0., 0., 0.], [0., 1., 0.]
]))
atoms.set_array("e3mu_reference_spins", np.array([
    [0., 0., 2.], [0., 0., 1.], [0., 0., 0.], [0., 0., 1.]
]))
record = e3mu.predict(
    model, atoms, device="cpu", model_mode="full_coupled", spin_policy="required",
    properties=["stress", "magnetoelastic_stress", "effective_field"]
)
values = record["results"]
assert np.shape(values["stress"]) == (6,)
assert np.shape(values["magnetoelastic_stress"]) == (3, 3)
assert np.shape(values["effective_field"]) == (4, 3)
```

A direct `Configuration` preserves the supplied spin components when constructing the graph. The derivative along a Cartesian spin component depends on this choice. Normalizing every perturbed direction projects the variation onto the tangent plane of a sphere. The [spin and displacement experiment](COUPLING.md#mechanical-and-magnetic-response) perturbs the graph inputs directly.

## Energy, mechanics and electromagnetic observables

The [forward call](../kernel/11_energy/10_coupled_model.py#L516) applies the active socket plan to a batch and accepts derivative switches. The tables describe enabled native tensors. Inactive modules can return zero arrays of the same shape. Identify the active physical term, the derivative requested and the domain of the structure before interpreting an entry.

| Native output | Shape | Unit or definition |
| --- | --- | --- |
| `energy` | `(G,)` | Total energy in eV |
| `energy_short`, `energy_qeq`, `energy_pme`, `energy_d4`, `energy_spin`, `energy_response` | `(G,)` each | [Contributions to the total](COUPLING.md) in eV |
| `forces` | `(N, 3)` | Negative position gradient in eV Å⁻¹ |
| `stress` | `(G, 3, 3)` | Volume-normalized tensile stress in eV Å⁻³ |
| `stress_sheet` | `(G, 3, 3)` | Sheet stress in the periodic plane in N m⁻¹ |
| `stress_wire` | `(G, 3, 3)` | Axial stress per repeat length in eV Å⁻¹ |
| `stress_l1`, `stress_l2`, `stress_l3`, `stress_dispersion` | `(G, 3, 3)` each | Component stresses for a bulk cell in eV Å⁻³ |
| `elastic_tensor`, `elastic_voigt` | `(G, 3, 3, 3, 3)`, `(G, 6, 6)` | Cartesian stiffness and its Voigt form per periodic measure |
| `stiffness_sheet` | `(G, 3, 3)` | In-plane Mandel stiffness in N m⁻¹ |
| `binding_energy_areal` | `(G,)` | Binding energy per area in meV Å⁻² |

The [geometry derivative](../kernel/11_energy/02_derivatives.py#L661) forms all three stress arrays by differentiating a single energy under strain. Set `compute_stress=True` in the tensor call to request them. Each graph contributes to the array for its own lattice rank. An isolated cluster has no periodic stress. A wire or a sheet uses the length or area of its periodic cell.

A sheet stress and a sheet stiffness occupy three-by-three arrays with different index conventions. Stress carries Cartesian indices in the laboratory frame. The [sheet stiffness](../kernel/04_geometry/04_elasticity.py#L20-L24) maps a symmetric in-plane strain to an in-plane stress. In an orthonormal sheet frame with directions u and v, the Mandel strain vector is

```math
\boldsymbol{\varepsilon}_{\mathrm{M}}
=\bigl(\varepsilon_{uu},\,\varepsilon_{vv},\,\sqrt{2}\,\varepsilon_{uv}\bigr)^{\mathsf T}.
```

Applying the same shear factor to the stress vector makes the vector dot product equal to the tensor contraction of stress and strain. A pure shear stiffness in this basis equals twice the corresponding Cartesian shear coefficient.

| Native output | Shape | Unit or definition |
| --- | --- | --- |
| `charges` | `(N,)` | Atomic charge in elementary charges |
| `c6` | `(N,)` | Atomic dispersion coefficients in eV Å⁶ |
| `dipole`, `atomic_dipoles`, `induced_dipoles` | `(G, 3)`, `(N, 3)`, `(N, 3)` | Total, site and induced dipoles in e Å |
| `polarizability`, `atomic_polarizability` | `(G, 3, 3)`, `(N, 3, 3)` | Total and site tensors in the configured polarizability convention |
| `bec` | `(N, 3, 3)` | Born effective charge in elementary charges, with dipole component before displacement direction |
| `piezoelectric` | `(G, 3, 3, 3)` | Polarization component followed by the strain indices, in C m⁻² |
| `magnetoelastic_stress` | `(G, 3, 3)` | Target minus reference spin stress in eV Å⁻³ |
| `magnetic_moments` | `(N, 3)` | Magnetic moments in Bohr magnetons |
| `effective_field` | `(N, 3)` | Negative spin gradient in eV per unit spin |
| `spin_pair_index`, `Jij`, `DMIij` | `(2, P)`, `(P,)`, `(P, 3)` | Endpoints of P magnetic pairs, exchange and Dzyaloshinskii–Moriya coupling in eV |
| `Di` | `(N, 3, 3)` | Single-ion anisotropy in eV |

The [dispersion routine](../kernel/11_energy/06_dispersion.py#L142) returns one diagonal coefficient per atom, multiplied by the learned `c6_scale` when present. The [molecular D4 calculation](../kernel/11_energy/06_dispersion.py#L223) and [periodic pair sum](../kernel/11_energy/06_dispersion.py#L147) evaluate the dispersion energy independently of this scale.

The [magnetic calculation](../kernel/11_energy/07_magnetism.py) separates the site and pair contributions to the energy of each graph. The averages `J_effective` and `DMI_effective` run over magnetic pairs, while `Di_effective` averages over sites. The coupled calculation also reports charge and induced-dipole residuals, stability shifts and feedback diagnostics. The [feedback analysis](COUPLING.md#feedback-steps-and-residuals) distinguishes changes between updates from numerical errors within a solve.

### Derivative requests and ASE conventions

| Quantity | Tensor request | Package interface |
| --- | --- | --- |
| Forces | `compute_forces=True` | Cache together with the energy |
| Three-dimensional stress | `compute_stress=True` | Select `stress` on a fully periodic cell |
| Wire and sheet stress | `compute_stress=True`, then read the rank-specific tensor | Use the tensor call for these derivatives |
| Component stress | `compute_stress_components=True` | Select the desired `stress_l1`, `stress_l2`, `stress_l3` or `stress_dispersion` |
| Born effective charge | `compute_bec=True` | Select `bec` with `e3mu.predict` or enable `compute_bec` when constructing the calculator |
| Piezoelectric tensor | `compute_piezoelectric=True` | Select `piezoelectric` for a fully periodic cell |
| Magnetic stress difference | `compute_magnetoelastic=True` | Select `magnetoelastic_stress` with both spin states on a fully periodic cell |

The [ASE calculator](../e3mu/calculator.py#L555-L577) symmetrizes bulk stress and returns the six components `xx, yy, zz, yz, xz, xy`. It keeps the component stresses and the magnetic difference as full matrices. The calculator removes the single graph axis from the total dipole, polarizability and piezoelectric tensor. The calculator returns the predicted energy under `free_energy`, while the [phonon free energy](COUPLING.md#finite-displacement-phonons) comes from a separate vibrational calculation.

For a fitted [wavefunction alignment](API.md#waloss-primitive) model, `orbital_hamiltonian` stores one real symmetric electronic matrix per structure. In `full_coupled` mode the [fixed-basis readout](../kernel/11_energy/10_coupled_model.py#L881-L894) returns shape `(G, K, K)` in eV, where K denotes `waloss_dim`. Exchange and anisotropy instead describe the energy of the classical spins. The [Bloch matrices](#electronic-bands-phonons-and-scattering) below have their own basis and wave-vector axes.

The [package predictor](../e3mu/api.py#L240) reads the requested property from `calculator.results` first and then from `last_outputs`. A raw field name can retrieve a stored tensor without requesting its derivative. In particular, selecting `stress_sheet` alone leaves the strain derivative disabled. The calculator rejects `virial` and restricts bulk strain derivatives to three periodic directions.

## Optical response

The argument `optics_grids` maps each requested channel to a photon energy axis in eV. Each channel can have its own number `F` of points. The final axis of a complex spectrum stores the real part followed by the imaginary part. The [Python example](API.md#graph-and-response-calculations) constructs a model with the independent-particle channel enabled.

| Native output | Shape | Quantity |
| --- | --- | --- |
| `static_polarizability_reduced` | `(G, 3, 3)` | Electronic response at fixed ionic positions |
| `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` each | Ionic contribution and relaxed response |
| `optical_prior_egap`, `optical_prior_exciton`, `optical_binding` | `(G,)` each | Gap, excitation and binding energies in eV |
| `optical_prior_metal` | `(G,)` | Probability of metallic behavior |
| `ipa_spectrum` | `(G, F, 3, 3, 2)` | Independent-particle approximation (IPA) |
| `rpa_spectrum`, `rpa_interband_spectrum` | `(G, F, 3, 3, 2)` each | Total and interband responses in the random phase approximation (RPA) |
| `bse_spectrum` | `(G, F, 3, 3, 2)` | Electron–hole response in the Bethe–Salpeter equation (BSE) channel |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Second-harmonic generation (SHG), with the output polarization index first |

The [optical kernel](../kernel/05_response/04_optical_kernel.py) divides an extensive quantity by the physical periodic measure. The number of periodic directions determines the [reported units](../kernel/13_training/01_configuration.py#L480) for each spectrum.

| Domain | Normalization | Static and linear response | Second-harmonic response |
| --- | --- | --- | --- |
| Cluster | Unity | Å³ | nm² Å² V⁻¹ |
| Wire | Periodic length | Å² | nm² Å V⁻¹ |
| Sheet | Periodic area | Å | nm² V⁻¹ |
| Crystal | Cell volume | Dimensionless | nm² Å⁻¹ V⁻¹ |

The [exporter](../kernel/17_interfaces/04_prediction.py#L239) uses 251 evenly spaced points between 0 and 5 eV by default. Set `--min-ev`, `--max-ev` and `--points` together to define another axis. For an archived sample, `--bundle`, `--sample-id` and `--archive-photon-grids` recover the individual channel axes. The archive option excludes custom bounds. The energies must remain finite, nonnegative and strictly increasing at the working precision.

The material response and its representation on a measurement grid can differ. For example, `--rpa-interband-only` selects the interband observable while retaining the physical response. A finite `--linear-retarded-eta-ev` changes the observation width. A resonant BSE projection can translate the photon axis between different gap references. The SHG pump and output legs have distinct frequencies. Preserve the channel metadata, photon coordinates and complex axis when comparing spectra with [reference data](OPTICAL_RESPONSE.md).

## Electronic bands, phonons and scattering

The diagram follows electronic states along the upper row and lattice vibrations along the lower row. Both paths start at the zone center, pass an edge midpoint and a corner, and return to the center. The optical weight at upper right instead represents a sum over the full zone. A path that resolves band extrema generally lacks the integration weights needed for such a sum.

![Orbital pairs give real-space Hamiltonian and overlap blocks. The resulting electronic states and the supercell modes meet at a screened scattering vertex.](assets/proposal/quantum-band-epc-supercell.png)

*Electronic and vibrational coordinates.* The vertical transition in the upper row preserves crystal momentum. A phonon can transfer momentum between electronic states in the lower row. The two wave-vector axes of the scattering tensor retain this distinction.

The [quantum predictor](../kernel/17_interfaces/04_prediction.py#L132) interprets electronic and vibrational wave vectors as fractional coordinates in the reciprocal basis. Repeat `--k-point` for individual electronic wave vectors or use `--k-path` to sample a path. Repeat `--q-point` for individual phonon wave vectors or use `--q-grid` to request a mesh. A supplied mesh replaces the associated archive grid and its integration weights. Specify `--fermi-ev` relative to the same energy zero as the learned Hamiltonian.

The table gives the axes of a single graph after band selection and removal of padding. The electronic grid contains `K` wave vectors and the phonon grid contains `Q` wave vectors. The symbols `M` and `T` count phonon modes and temperatures, respectively. The initial and final band sets may have different sizes.

| Output | Axes or meaning | Unit |
| --- | --- | --- |
| `H_realspace`, `S_realspace` | Translation block and orbital indices, identified by `band_block_index` | eV and dimensionless |
| `H_k`, `S_k` | Wave vector and orbital indices, with complex components | eV and dimensionless |
| `eigenvalues_k` | `(K, bands)` | eV |
| `eigenvectors_k` | Wave vector, basis component, band and complex components | Overlap-normalized amplitudes |
| `g_short_realspace`, `dS_short_realspace` | Orbital derivatives identified by `epc_triplet_index` | eV Å⁻¹ and Å⁻¹ |
| `g_long_bloch` | Polar contribution to the Bloch vertex | eV Å⁻¹ |
| `deformation_potential` | Mode projection with mass weighting | eV Å⁻¹ amu⁻¹⁄² |
| `phonon_freq_mev` | `(Q, M)` | meV |
| `g_mnnu_sq` | `(K, Q, final, initial, M)` | eV² |
| `electron_linewidth` | `(K, initial)` or `(K, T, initial)` | meV |
| `eliashberg_weights`, `eliashberg_lambda` | Spectral weights and coupling constant | eV and dimensionless |

Band edges require the number of occupied eigenvectors, counting each spinor once. The archive supplies this value or the user sets it with `--n-occupied`. The exporter accompanies real-space blocks with `band_block_index` and derivative blocks with their triplet indices. It includes the phonon energies alongside squared couplings. The metadata identify the orbital basis, the spin–orbit setting and the source of the Bloch vertex.

The [scattering calculation](../kernel/10_scattering/07_scattering_matrix.py) returns squared matrix elements in eV², while the [training metric](../kernel/13_training/01_configuration.py#L293) `epc_g_mev` compares magnitudes in meV. To compare the two, take the square root and multiply the magnitude in eV by 1,000. The [band and electron–phonon chapter](QUANTUM_BAND_AND_EPC.md) gives the phase conventions needed to compare individual states.

## Calculators, export and desktop interfaces

The [native calculator](../e3mu/calculator.py) retains the model parameters and evaluates derivatives for the requested physical state. The [SevenNet-style export](COUPLING.md#sevennet-style-interoperability) serializes a separate local energy and force model. Retain the native checkpoint for coupled response and strain calculations.

```bash
python3 E3_miu_GNN.py gui
python3 E3_miu_GNN.py gui-tk
```

The [PyQt6 panel](../kernel/16_desktop/08_qt_controls.py#L52) and [Tkinter panel](../kernel/16_desktop/04_tk_controls.py#L3) use the [same session controller](../kernel/17_interfaces/09_sessions.py). Each session begins with a survey of the data available for training. The [dataset adapters](../kernel/17_interfaces/07_adapters.py#L182-L190) distinguish mixed, composite and unified HDF5 archives, ASE trajectories, Parquet records and extended XYZ files. Each adapter supplies a manifest of domains, fields and observations to the [socket router](../kernel/17_interfaces/08_routing.py#L45).

| Router state | Meaning for a calculation |
| --- | --- |
| `AUTO_ACTIVE` | The core potential or a compatible socket with a recognized training target |
| `OPTIONAL_COMPAT` | A compatible module without direct supervision, or a reserved entry that stays disabled |
| `UNAVAILABLE` | A required package, lattice domain or prerequisite is absent |

The router propagates exclusions and then enables the prerequisites of each viable request. An SHG observation can require static electronic response even when the archive has no measured static tensor. The static calculation supplies the input to the optical model. Only the measured quantities receive direct supervision.

The [control rules](../kernel/17_interfaces/09_sessions.py#L319) track these dependencies as a user edits the model. Selecting the Dzyaloshinskii–Moriya interaction activates the spin Hamiltonian, while selecting particle mesh Ewald (PME) activates the charge solver. For a file containing sheets with no vacuum, the PME control also requires the automatic vacuum-padding option.

A [desktop fit to twelve argon clusters](REPRODUCIBILITY.md#gui-workflow) illustrates the connection between the left-hand controls and the measured quantities. The data scan finds energies and forces for a single species. Selecting **L1 Base** activates the local potential. Under **Live Analysis**, the two validation traces use the energy-per-atom and force scales of the [checkpoint score](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint).

### From a measured derivative to a loss weight

A Born effective charge measures a dipole derivative. Local dipoles can change under an atomic displacement even with charge equilibration switched off. The [routing rule](../kernel/17_interfaces/08_routing.py#L141) assigns this derivative to the charge solver when active and otherwise to the available static electromagnetic calculation.

The following example uses a manifest for one bulk structure with a Born charge observation. It sets the page weight to 0.4 and the two module weights to 0.5 and 0.25. The calculation uses the shared controller directly, without opening a window.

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

The first effective weight is 0.2, the page weight times the charge solver weight. After restoring the configuration and disabling the charge solver, the static calculation supplies the multiplier and the weight becomes 0.1. Removing the observation reduces the weight to zero. An explicit zero on an enabled charge solver also gives zero, since the solver retains ownership of the target.

### Settings, fitted parameters and results

The [versioned interface file](../kernel/17_interfaces/09_sessions.py#L409) records the workflow, control values and resolved socket choices under `e3mu-gui-config-v6`. Reapplying the data manifest resolves these settings against the observations in the selected archive. The [Auto Research search space](../kernel/13_training/04_search.py#L513) can hold the selected architecture fixed and exclude parameters without an eligible target. Both [PyQt6](../kernel/16_desktop/09_qt_application.py#L3152) and [Tkinter](../kernel/16_desktop/05_tk_application.py#L2525) provide **Apply Best** to transfer the selected trial values to the controls.

The [native checkpoint](API.md#checkpoint-inspection) stores the fitted tensors and their physical configuration. The [training records](../kernel/15_execution/03_training_loop.py#L2002-L2027) describe how the fit developed. With `save_epoch_artifacts=True`, a checkpoint named `model.pt` has a sibling directory `train/model/`. Its `multitask_metrics_history.json` contains validation diagnostics, while `memory_history.json` records resource use. With `save_epoch_plots=True` and Matplotlib available, the `plots/` subdirectory contains the histories and regression plots for eligible observables.

The [training guide](TRAINING_AND_VALIDATION.md) describes the sampling, validation and selection of a checkpoint. Keep the dataset partition and training records together when comparing the same model configuration across different fits.
