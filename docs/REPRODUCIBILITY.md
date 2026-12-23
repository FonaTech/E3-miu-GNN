# Reproducing the calculations

A numerical residual inherits the units of the quantity being compared. Its interpretation depends on the perturbation, the constraints on the remaining coordinates, and the precision of the calculation. For a fitted model, the choice of training population and the rule for selecting a checkpoint also determine the reported error.

[Software environment](#environment) · [Numerical tests](../IMPLEMENTATION_STATUS.md) · [Data archives](#dataset-validation) · [Argon fit](#validation-and-radial-forces-in-an-argon-cluster) · [Benchmark commands](BENCHMARKS.md#running-the-calculations) · [Figure calculations](#calculations-behind-the-figures)

## Environment

Run the commands from the repository root in a Unix shell with Python 3.10 or later. The [package definition](../pyproject.toml) groups the archive readers, dispersion libraries, phonon tools, desktop application, and test dependencies in the `all` extra.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[all]"
mkdir -p build
export MPLCONFIGDIR="$PWD/build/matplotlib"
export E3MU_GRAPH_CACHE_DIR="$PWD/build/graph-cache"
```

The reference environment used Python 3.10.20, PyTorch 2.10.0, PyTorch Geometric 2.7.0, NumPy 1.26.4, SciPy 1.15.3, and h5py 3.16.0. The Atomic Simulation Environment (ASE) supplies the structures, optimizers, and analytical pair potential used in the examples. The calculations use ASE 3.28.0 for structural relaxation and the [listed libraries](../requirements.txt) `tad-dftd4==0.8.0` and `dftd4==4.2.0` for [dispersion](PHYSICS.md#dft-d4-dispersion).

The [copper relaxation](COUPLING.md#ase) needs only the core package and the supplied base potential. A run on the periodic four-atom cell records the initial and final forces together with the selected energy model.

```bash
python3 examples/relax_cu4.py --out build/cu-relaxation.json
```

### Recording the runtime

The Python process inherits the thread settings of its environment. The trainer also records the number of threads it uses after applying its own runtime settings. For a [comparison across devices](MLX_BACKEND_AND_PARITY.md), configure the optional backend before recording the environment.

```bash
python3 --version
python3 -m pip freeze > build/environment.freeze.txt
```

```python
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path
import sys
import torch

packages = ("numpy", "scipy", "torch", "torch-geometric", "ase", "h5py",
            "tad-dftd4", "dftd4", "mlx", "mlx-metal", "pytest")
versions = {}
for name in packages:
    try:
        versions[name] = md.version(name)
    except md.PackageNotFoundError:
        versions[name] = None
report = dict(python=sys.version, system=platform.platform(), versions=versions,
              cpu_threads=torch.get_num_threads(), cuda=torch.cuda.is_available(),
              mps=torch.backends.mps.is_available(),
              precision=os.getenv("MLX_ENABLE_TF32"),
              fusion=os.getenv("E3MU_MLX_FUSED", "auto"))
Path("build/environment.json").write_text(json.dumps(report, indent=2))
print(report)
```

## Source integrity

The [source map](SOURCE_MAP.md) associates each topic in the [kernel index](../kernel/README.md) with a continuous section of the [executable kernel](../E3_miu_GNN.py). A checkout identifies the source revision and the changes present when a calculation began.

```bash
git rev-parse HEAD > build/revision.txt
git status --porcelain=v1 > build/worktree.txt
git diff HEAD --binary > build/source.patch
```

For a release archive, the [manifest](../SHA256SUMS.txt) lists a digest and relative path for each distributed file except the manifest itself. Splitting at the first double space preserves the spaces in checkpoint filenames.

```python
from pathlib import Path
import hashlib

count = 0
for line in Path("SHA256SUMS.txt").read_text().splitlines():
    expected, filename = line.split("  ", 1)
    digest = hashlib.sha256()
    with Path(filename).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(filename)
    count += 1
print(count, "files verified")
```

### Fast source checks

```bash
python3 -m py_compile E3_miu_GNN.py Datasets_Preparation.py \
  tests/test_kernel_regression.py tests/test_euclidean_symmetry.py \
  tests/test_hdf5_export.py tests/test_release.py
python3 tools/split_kernel.py --check
```

The [partition checker](../tools/split_kernel.py) locates each function, class, and method and compares the ordered excerpts byte for byte with the kernel. The source index covers 2,918 definitions in 132 files across 17 topics.

## Symmetry and derivatives

The [quick test](../kernel/15_execution/06_self_tests.py) starts with three noncollinear iron spins at fixed total charge in a uniform electric field. A common rotation of the positions, spins, and field preserves their relative orientations. Reflection distinguishes the polar transformation of the field and dipole from the axial transformation of the spins. Global spin reversal holds the field and geometry fixed.

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output build/symmetry.json
python3 -m pytest -q -s tests/test_euclidean_symmetry.py
```

Displacing the first nucleus by ±10⁻⁵ Å along the first Cartesian direction gives a central estimate of the corresponding force component. A stress perturbation also changes the cell, so the lattice, coordinates, and periodic image vectors deform together at fixed neighbor indices. The test applies longitudinal strains of ±2 × 10⁻⁵ to a two-site cell with orthogonal edges of 6.0, 6.2, and 6.4 Å.

The [Euclidean tests](../tests/test_euclidean_symmetry.py) include a bond crossing a periodic boundary and reconstruct Cartesian tensors in each transformed cell. They repeat the transformation at maximum angular orders two and three with feedback active and inactive. The [residual tables](../IMPLEMENTATION_STATUS.md#spatial-symmetry-and-time-reversal) give the units and numerical results for the energy derivatives.

## Bond angle at fixed edge lengths

The [angular sweep](assets/scripts/measure_angular.py) places two identical neighbors 3 Å from a central site and varies the angle from 90° to 180° in half-degree steps. The outer atoms stay beyond the interaction range, so the central atom mediates their entire angular dependence. The calculation uses a 4 Å cutoff and two interaction blocks with eight channels and five radial functions. Seed 37 fixes the initial weights in double precision.

```bash
python3 -m pytest -q tests/test_euclidean_symmetry.py::test_bond_angle_at_fixed_distances
python3 docs/assets/scripts/measure_angular.py --out-dir build/angle
```

In the [stored arrays](assets/generated/angular-messages.json), `first_layer` contains directional norms and `second_layer_change` contains scalar changes relative to the straight chain. The `both_fixed` calculation supplies the second block with the two directional inputs of the straight geometry at every angle. The [angular analysis](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) relates the resulting curves to correlations among neighbors.

## Spin and displacement reciprocity

A neutral cluster of four iron sites occupies a nonperiodic cell of side 20 Å (Table 1). The electric field stays at (0.01, −0.02, 0.005) V/Å during the mechanical and magnetic perturbations.

**Table 1. Initial positions and spin coordinates in the [four-site calculation](assets/scripts/measure_reciprocity.py).** Spins have dimensionless Cartesian components. Perturbing one component leaves the other two unchanged, so the calculation differentiates in Cartesian spin space.

| Site | Position (Å) | Spin |
| ---: | --- | --- |
| 1 | (0, 0, 0) | (0, 0, 1) |
| 2 | (2, 0.2, 0.1) | (0.3, 0, −0.9) |
| 3 | (0.3, 1.8, −0.5) | (−0.5, 0.8, 0.2) |
| 4 | (−0.1, 0.7, 2.1) | (0.1, 0.8, 0.3) |

The [test model](../tests/test_euclidean_symmetry.py) uses eight channels, four radial functions, two interaction blocks, and a 5 Å cutoff. Two feedback updates follow the initial site-charge calculation. Seed 37 fixes the initial state in double precision on the CPU. The final exchange, anisotropy, and antisymmetric exchange layers use weights evenly spaced between 0.01 and 0.08 and a bias of 0.03.

The initial evaluation keeps the modulation weights on both spin descriptors at zero while retaining explicit magnetic interactions. Activating spin alignment changes only the weights on that descriptor, with values evenly spaced between −0.08 and 0.08 in each layer.

At each endpoint the calculation rebuilds the neighbor graph, solves the charge problem, and evaluates the force and effective magnetic field. A perturbation of the second spin along the second axis probes the force on the first atom along the first axis. Exchanging the perturbation and measurement gives an independent estimate of the [mixed derivative](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response).

```bash
python3 -m pytest -q tests/test_euclidean_symmetry.py::test_mixed_spin_displacement_response
python3 docs/assets/scripts/measure_reciprocity.py --out-dir build/reciprocity
```

### Full matrices and perturbation size

The program perturbs 12 position components, 12 spin components, and three field components in turn. Each central difference uses two evaluations with steps of 10⁻⁵ Å, 10⁻⁵ spin units, or 10⁻⁵ V/Å. Within each matrix of the [numerical record](assets/generated/coupled-reciprocity.json), a site contributes three consecutive components in the order x, y, z (Table 2).

**Table 2. Array order for the mixed derivatives.** Each `reciprocal` array stores the transpose of the independently evaluated reverse derivative in the same row and column order as `direct`.

| Block | Rows | Columns | Reciprocal measurement | Shape |
| --- | --- | --- | --- | --- |
| `F_S` | Force | Spin | Effective field under displacement | 12 × 12 |
| `F_E` | Force | Electric field | Dipole under displacement | 12 × 3 |
| `H_E` | Effective field | Electric field | Dipole under spin variation | 12 × 3 |

Subtracting the stored arrays gives the [reported discrepancies](../IMPLEMENTATION_STATUS.md#mixed-magnetic-and-mechanical-response) for the two choices of modulation weights. The entry at `[0, 4]` in `F_S` contains the single pair of directions used in the sweep.

```python
from pathlib import Path
import hashlib
import json
import numpy as np

d = json.loads(Path("build/reciprocity/coupled-reciprocity.json").read_text())
assert d["kernel_sha256"] == hashlib.sha256(Path("E3_miu_GNN.py").read_bytes()).hexdigest()
for case in ("initial", "aligned"):
    for key in ("F_S", "F_E", "H_E"):
        block = d[case][key]
        a, b = np.asarray(block["direct"]), np.asarray(block["reciprocal"])
        assert a.shape == b.shape == tuple(block["shape"])
        residual = np.max(np.abs(a - b))
        np.testing.assert_allclose(residual, block["max_abs_difference"], rtol=1e-12)
        print(case, key, a.shape, residual, block["units"])
    pair = d[case]["F_S"]
    print(case, pair["direct"][0][4], pair["reciprocal"][0][4])
    print([(row["step"], row["difference"]) for row in d[case]["step_scan"]])
```

For a smooth response the leading truncation error of a central difference scales with the square of the step. In the alignment calculation, reducing the increments from 10⁻² to 10⁻³ lowers the discrepancy from 1.20 × 10⁻⁹ to 1.20 × 10⁻¹¹ eV/Å per unit spin. At smaller increments subtracting nearly equal values makes roundoff more prominent. The eleven-point sweep reaches its smallest discrepancy at 3 × 10⁻⁵ in the respective coordinate units.

## Spin reversal at fixed geometry

Reversing only the second spin preserves its length and changes its alignment with neighboring spins. The [control calculation](COUPLING.md#isolating-the-effect-of-spin-alignment) records the signed change of each charge in `single_spin_flip_delta_q_e` for both settings. Summing those changes tests total charge conservation even when individual sites gain or lose charge.

```bash
python3 -m pytest -q tests/test_euclidean_symmetry.py::test_spin_alignment_redistributes_charge
```

Under global spin reversal, `global_reversal_max_abs_residual` compares the energy, forces, dipole, and charges with their initial values and the effective field with its negative. A separate [torque balance](PHYSICS.md#virtual-work-and-torque-balance) includes the applied electric field in a common infinitesimal rotation. The rows of `torques_position_spin_field_eV` give the positional, spin, and field contributions whose sum appears in `net_torque_eV`.

## Internal relaxation of a harmonic sheet

The [two-site cell](assets/scripts/measure_relaxation.py) has periodic vectors of length 4 and 3 Å along the first two axes. Equal masses give the normalized internal coordinate $`\mathbf u=(\Delta\mathbf r_1-\Delta\mathbf r_2)/\sqrt{2}`$. Its three components are orthogonal to the uniform translations.

The [harmonic model](PHYSICS.md#how-two-polar-modes-cancel) holds two curvatures at 2 and 6 eV/Å² while varying the first over 131 logarithmically spaced values from 0.5 to 16 eV/Å². Only the first two internal directions couple to both the strain and the applied field. The strain coupling is (1, 1, 0) eV/Å, and the mode charges for a field along the first axis are (1, −0.5, 0) e.

```bash
python3 docs/assets/scripts/measure_relaxation.py --out-dir build/relaxation
```

The dense solver removes the three translations explicitly, while the iterative solver projects them out of each Hessian product. An independent calculation introduces three Lagrange multipliers to constrain the center of mass. Solving at strains of ±10⁻⁴ gives the equilibrium dipole change per strain. Applied fields of ±10⁻⁴ V/Å yield the reciprocal change in the negative strain derivative of the energy.

The [output](assets/generated/internal-relaxation.json) stores the loads and mode curvatures separately, so the analytical reference can be reconstructed without evaluating the network. For each mode, multiplying the two loads and dividing by the curvature gives its contribution to the mixed response, with the sign set by the electric work.

```python
from pathlib import Path
import json
import numpy as np

d = json.loads(Path("build/relaxation/internal-relaxation.json").read_text())
kx = np.asarray(d["curvature_x_ev_per_a2"])
ky, kz = d["curvature_yz_ev_per_a2"]
k = np.column_stack((kx, np.full_like(kx, ky), np.full_like(kx, kz)))
strain = np.asarray(d["internal_strain_ev_per_a"])
charge = np.asarray(d["mode_charge_e"])
references = {
    "softening_ev": (strain**2 / k).sum(axis=1),
    "ionic_alpha_a3": (charge**2 / k).sum(axis=1) / d["alpha_conversion"],
    "dipole_per_strain_ea": -(charge * strain / k).sum(axis=1),
}
for method in ("dense", "krylov", "constrained_differences"):
    for key, reference in references.items():
        response = np.asarray(d["response"][method][key])
        print(method, key, np.max(np.abs(reference - response)))
        np.testing.assert_allclose(reference, response, atol=1e-11, rtol=0)
```

At 4 eV/Å² the two signed contributions to the mixed response cancel. Squaring each charge preserves a finite ionic polarizability at the same curvature. The mode sum uses unit atomic masses and a frequency-squared cutoff of 0.01 THz², below all three internal modes.

## Electronic and acoustic dispersion in a chain

The [chain calculation](assets/scripts/measure_quantum.py) Fourier transforms real-space blocks at lattice offsets −1, 0, and 1 for 241 fractional wave vectors between −½ and ½. Nearest neighbors have a hopping of −1 eV and an orbital overlap of 0.1. In this nonorthogonal basis a shift of the energy origin must move every eigenvalue by the same amount. A second evaluation adds 3 eV times the overlap matrix to the Hamiltonian at each wave vector.

```bash
python3 docs/assets/scripts/measure_quantum.py --out-dir build/quantum
```

The longitudinal spring stiffness is 1 eV/Å² and the atomic mass is one unified atomic mass unit. The [stored results](assets/generated/quantum-chain-and-screening.json) use the square root of stiffness over mass as the frequency unit. Each entry pairs a reference curve with an independent evaluation of the [electronic or vibrational eigenproblem](QUANTUM_BAND_AND_EPC.md).

```python
from pathlib import Path
import json
import numpy as np

d = json.loads(Path("build/quantum/quantum-chain-and-screening.json").read_text())
chain = d["chain"]
for name in ("orthogonal_ev", "band_ev", "change_ev", "acoustic_scaled"):
    pair = chain[name]
    error = np.abs(np.asarray(pair["model"]) - np.asarray(pair["kernel"]))
    print(name, len(error), error.max())
    np.testing.assert_allclose(error.max(), pair["max_abs"], rtol=1e-12)
center = chain["fractional_wave_vector"].index(0.0)
np.testing.assert_allclose(chain["acoustic_scaled"]["kernel"][center], 0.0, atol=1e-12)
```

### Longitudinal and normal dipoles

The same program samples 161 longitudinal wave numbers between 10⁻⁵ and 0.1 Å⁻¹ for a bulk crystal, a sheet, and a wire. Their dipolar amplitudes use the largest sampled wave number as a common normalization point. An independent quadrature evaluates the modified Bessel function for a wire of radius 1.3 Å.

The `sheet` record isolates the macroscopic electric contribution of two opposite unit charges in an area of 12 Å². For a wave vector along the first axis, the sites lie at heights ±0.70 Å or in a common plane. Comparing the [normal and longitudinal contributions](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) tests the signs and the dependence on which side of the plane contains the electronic state.

```python
from pathlib import Path
import json
import numpy as np

s = json.loads(Path("build/quantum/quantum-chain-and-screening.json").read_text())["sheet"]
upper = np.asarray(s["upper_ev_per_a"]["kernel"])
lower = np.asarray(s["lower_ev_per_a"]["kernel"])
assert np.max(np.abs(upper)) > 0
np.testing.assert_allclose(upper, -lower, atol=2e-13, rtol=2e-12)
np.testing.assert_allclose(s["coplanar_ev_per_a"]["kernel"], 0, atol=2e-13)
print(np.max(np.abs(s["coplanar_normal_ev_per_u_a2"]["kernel"])))
```

For coplanar sites the sampled normal interaction vertex vanishes by symmetry. The corresponding contribution to the dynamical matrix remains finite at nonzero wave vector.

## Regression suite and data flow

The [regression program](../tests/test_kernel_regression.py) evaluates electrical, mechanical, optical, electronic, and vibrational quantities and builds temporary archives for integrated data tests. The [pytest suite](../tests/) also exercises package entry points, checkpoint loading, and calculator behavior.

```bash
python3 tests/test_kernel_regression.py --list
python3 tests/test_kernel_regression.py --pipeline --seed 7 --output build/regression.json
python3 -m pytest -q tests
```

The numerical comparisons available in a run depend on the installed backends. Each value in `checks` has a corresponding limit in `thresholds` and a Boolean result in `passed`. The [reference report](assets/experiments/regression.json) uses lower bounds for the exchange splitting, antisymmetric exchange amplitude, and minimum overlap eigenvalue.

```python
from pathlib import Path
import json
import math

report = json.loads(Path("build/regression.json").read_text())
checks, bounds = report["checks"], report["thresholds"]
lower = set(report["lower_bound_checks"])
assert checks.keys() == report["passed"].keys() and lower <= checks.keys()
assert report["all_passed"] and all(report["passed"].values())
for name, value in checks.items():
    limit = bounds[name]
    assert math.isfinite(value) and math.isfinite(limit)
    assert (value >= limit if name in lower else value <= limit), name
print(len(checks), "checks", len(report["data_pipeline"]), "data groups")
```

The `canonical_extxyz_and_supplements` group compares predictions for equivalent structures stored in extended XYZ and Hierarchical Data Format version 5 (HDF5). Other entries in `data_pipeline` report the behavior of composite selectors, label masks, optical derivatives, and model selection. These groups have [separate counts](../IMPLEMENTATION_STATUS.md#regression-coverage) from the scalar bounds checked above.

## Dataset validation

The [argon generator](../examples/argon.py) writes both `clusters.extxyz` and `argon.h5` from twelve tetrahedra with energies and forces. A second conversion to a new filename makes it possible to compare the archive written by the script with the standalone converter.

```bash
python3 examples/argon.py
run="$PWD/build/cluster-example"
python3 Datasets_Preparation.py dataset-extxyz \
  "$run/clusters.extxyz" "$run/argon-cli.h5"
python3 Datasets_Preparation.py dataset-summary "$run/argon.h5" \
  --output "$run/summary.json"
python3 Datasets_Preparation.py dataset-validate "$run/argon-cli.h5" \
  --output "$run/validation.json"
```

Consecutive atom pointers delimit each structure in the [canonical layout](DATASETS.md#canonical-ragged-hdf5). Comparing those pointers, the element sequence, and the coordinates checks the atom order before a componentwise force comparison. Each physical group must belong to one partition across the two representations.

```python
from collections import Counter
from pathlib import Path
import h5py
import numpy as np

run = Path("build/cluster-example")
with h5py.File(run / "argon.h5") as a, h5py.File(run / "argon-cli.h5") as b:
    for key in ("structures/atom_ptr", "structures/atomic_numbers", "structures/positions",
                "metadata/group_id", "metadata/split", "masks/energy", "masks/forces",
                "labels/energy", "labels/forces"):
        np.testing.assert_array_equal(a[key][:], b[key][:])
    splits = a["metadata/split"].asstr()[:]
    groups = a["metadata/group_id"].asstr()[:]
    owners = {}
    for group, part in zip(groups, splits, strict=True):
        assert group.strip() and part in {"train", "val", "test"}
        assert owners.setdefault(group, part) == part
    assert Counter(owners.values()) == {"train": 8, "val": 2, "test": 2}
    assert a["structures/atom_ptr"][-1] == 48
    for name in ("energy", "forces", "dipole"):
        present = a["masks/" + name][:].reshape(len(splits), -1).any(axis=1)
        print(name, Counter(splits[present]))
```

The [group identifier](DATASETS.md#partitioning-related-structures) can link conformers, successive trajectory frames, or responses to different fields. When two sources use different names for the same parent structure, a shared identifier preserves that relationship across the combined partition.

## Neo Tiny

The [Neo collection](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) includes both physical records and aggregate tables. The [coverage analysis](#structure-counts-and-label-coverage) uses the aggregate tables alone. The following commands select the Tiny archive for calculations requiring individual structures, subject to the [terms of each source](../NOTICE.md#dataset-boundary).

```bash
python3 -m pip install huggingface_hub
export NEO_ROOT="$PWD/build/Neo"
rev="d1390bb8f484a4d1dee6ff1d6a762813c1e8548d"
hf download FonaTech/E3-miu-GNN canonical/neo_tiny_l1_l2_l3.h5 \
  --revision "$rev" --repo-type dataset --local-dir "$NEO_ROOT"
tiny="$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5"
python3 Datasets_Preparation.py dataset-summary "$tiny" --output build/tiny-summary.json
```

### Physical groups in Neo Tiny

Reproducing the [source inventory](../datasets/README.md#source-populations) requires separate counts of structures, atoms, and distinct physical groups for each originating calculation. Intersecting the two sets of water identifiers gives the number of groups shared across field conditions.

```python
import os
from pathlib import Path
import h5py
import numpy as np

path = Path(os.environ["NEO_ROOT"]) / "canonical/neo_tiny_l1_l2_l3.h5"
with h5py.File(path, "r") as f:
    atoms = np.diff(f["structures/atom_ptr"][:])
    source = f["metadata/source"].asstr()[:]
    group = f["metadata/group_id"].asstr()[:]
    split = f["metadata/split"].asstr()[:]

names = ("train", "val", "test")
owner = {}
for key, part in zip(group, split, strict=True):
    assert key and part in names
    assert owner.setdefault(key, part) == part

for name in sorted(set(source)):
    mask = source == name
    counts = [(split[mask] == p).sum() for p in names]
    print(name, mask.sum(), atoms[mask].sum(), len(set(group[mask])), *counts)

zero = set(group[source == "SCFNN/zero-field"])
finite = set(group[source == "SCFNN/finite-field"])
print(len(owner), len(zero & finite))
```

The final line gives 5,017 distinct groups, of which 127 occur in both water sources. The [model comparison](../models/README.md#reproduction) uses the same archive to select the validation cells associated with two crystalline sources.

### Finite-field response of periodic water

For the periodic cells of [Gao and Remsing](https://zenodo.org/records/5521328), [pair the observations](assets/scripts/measure_water_response.py) by group and verify the field and dipole masks at both endpoints. Members of a pair have the same partition, lattice, ordered species, and nuclear coordinates.

```bash
python3 docs/assets/scripts/measure_water_response.py \
  --archive "$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5" \
  --out-dir build/water
```

For each pair, the program expresses the dipole difference in the lattice basis and wraps each component to the interval $`[-1/2,1/2)`$. The [paired records](assets/generated/paired-water-response.json) preserve the field strength and the branch choice. The [water analysis](DATASETS.md#dipole-changes-in-periodic-water) relates the resulting finite increments to an electronic response at fixed nuclei. The [water fits](BENCHMARKS.md#finite-field-response-of-periodic-water) compare axial and transverse increments in each held-out cell.

### Published Neo collections

For [Small, Standard, and Large](DATASETS.md#sampling-and-split-counts), the canonical schema supports the same inspection and validation commands as Tiny. An optional comparison between Small and Standard uses their ordered physical selections.

```bash
hf download FonaTech/E3-miu-GNN \
  canonical/neo_small_l1_l2_l3.h5 canonical/neo_mixed_l1_l2_l3.h5 \
  --revision "$rev" --repo-type dataset --local-dir "$NEO_ROOT"
neo="$NEO_ROOT/canonical"
python3 Datasets_Preparation.py dataset-tier-audit \
  --tier "small=$neo/neo_small_l1_l2_l3.h5" \
  --tier "standard=$neo/neo_mixed_l1_l2_l3.h5" \
  --output build/nesting.json
```

The [composite collections](DATASETS.md#composite-packed-tiers) use separate selectors for the packed Open Materials 2024 structures and the embedded response data. For SE, Plus, and Max, `dataset-composite-validate` checks source digests as well as the composite structure. The training mode and selector policy together determine the observations sampled during an epoch.

## Minimal training checks

A two-epoch calculation on the [local argon archive](#dataset-validation) exercises the gradient of the force loss and the selection of a saved state. The model processes two structures per batch using one interaction block, eight channels, and four radial functions.

```bash
run="$PWD/build/cluster-example"
export E3MU_GRAPH_CACHE_DIR="$run/graphs"
python3 E3_miu_GNN.py train --dataset "$run/argon.h5" \
  --mode base --device cpu --cpu-threads 1 --epochs 2 --batch-size 2 \
  --channels 8 --interactions 1 --radial-basis 4 \
  --w-energy 1 --w-forces 10 --seed 7 --no-sevennet \
  --no-epoch-plots --out-ckpt "$run/base-short.pt"
python3 E3_miu_GNN.py evaluate "$run/base-short.pt" "$run/argon.h5" \
  --mode base --split test --device cpu --cpu-threads 1 \
  --output "$run/base-short-test.json"
```

## Evaluation

The [selection rule](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) chooses an epoch using validation observations. Each of the two test structures contains four atoms, so the mean absolute energy error per cluster is four times the error per atom. The 24 Cartesian force components contribute individually to the force error.

```python
from pathlib import Path
import json
import math
import torch

run = Path("build/cluster-example")
result = json.loads((run / "base-short-test.json").read_text())
assert result["split"] == "test" and result["structures"] == 2
metrics = result["metrics"]
assert metrics["forces"]["components"] == 24
assert math.isclose(metrics["energy"]["mae"],
                    4 * metrics["energy_per_atom"]["mae"], rel_tol=1e-6)
model = torch.load(run / "base-short.pt", map_location="cpu", weights_only=True)
extra = model["extra"]
print(model["schema_version"], model["z_table_zs"])
print(extra["best_epoch"], extra["validation_score"], extra["split"])
for name in ("energy", "energy_per_atom", "forces"):
    print(name, metrics[name]["mae"], metrics[name]["unit"])
```

With unequal structure sizes, dividing each energy residual by its own atom count before averaging gives equal weight to every structure. A component average over forces assigns greater weight to larger structures. The [model cards](../models/README.md#energies-and-forces-in-crystalline-environments) apply those two conventions to a common set of crystals.

## Validation and radial forces in an argon cluster

The complete [argon calculation](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) fits a potential for 180 epochs, then repeats shorter fits with two learning schedules in both file formats. Two further stages add synthetic charges on all twelve structures and dipoles on six. A fresh run directory keeps the states for the long fit and each control together.

```bash
python3 examples/argon.py --run-dir build/argon-reproduction --fit --controls --response
python3 docs/assets/scripts/measure_cluster.py \
  --run-dir build/argon-reproduction --out-dir build/cluster-selection
```

The two interaction blocks of the long fit use 16 channels and 12 Bessel radial functions. With a cosine schedule starting at 0.004, the fit weights the energy and force losses by 1 and 100, respectively.

To isolate the effect of the learning schedule, the [control calculations](TRAINING_AND_VALIDATION.md#the-energy-minimum-and-the-radial-force) use a smaller model with eight channels and four radial functions. Each control starts at 0.001 and runs for 50 epochs. All fits use seed 7, one CPU thread, and batches of four structures.

The [radial calculation](assets/scripts/measure_cluster.py) selects the minimum validation score in each run. It then evaluates the long fit and the constant-rate control along a uniform expansion of `cluster-10`. The displacement has unit norm in the twelve-dimensional coordinate space, and all six pairs remain inside the 5 Å cutoff. Their initial distances determine the exact stationary point of the reference Lennard–Jones potential along this path.

A scan over 81 amplitudes between −0.10 and 0.30 Å locates each change from positive to negative radial force. The program bisects each interval and records the result in `minima_angstrom`. At the initial geometry, a central difference with step 10⁻⁴ Å checks the force projected along the expansion direction. Both model evaluations use the selected single-precision parameters converted to double precision.

```python
from pathlib import Path
import json
import numpy as np

data = json.loads(Path("build/cluster-selection/cluster-selection.json").read_text())
for schedule, pair in data["controls"].items():
    print(schedule, pair["xyz"], pair["h5"])
v = data["validation"]
assert int(np.argmin(v["validation_score"])) + 1 == v["score_epoch"]
ref = data["scan"]["reference"]
radius = ref["radius_angstrom"]
q = radius * ((2 * ref["sum12"] / ref["sum6"])**(1 / 6) - 1)
np.testing.assert_allclose(q, ref["equilibrium_angstrom"], atol=1e-12, rtol=0)
for name, row in data["scan"].items():
    print(name, row["minima_angstrom"], row["difference_eV_per_angstrom"])
```

The [numerical record](assets/generated/cluster-selection.json) includes the validation histories, force curves, and metrics for the two held-out clusters. With the record as input, the plotting program reconstructs the panels directly from the stored arrays.

```bash
python3 docs/assets/scripts/measure_cluster.py \
  --record docs/assets/generated/cluster-selection.json \
  --out-dir build/cluster-selection
```

## GUI workflow

The graphical user interface (GUI) and command line use the same trainer. To compare their selected checkpoints, hold the partition, seed, model, and learning-rate schedule fixed.

```bash
python3 E3_miu_GNN.py gui
```

Select `build/cluster-example/argon.h5` under **Data** and choose **L1 Base**. The **MAE History** view shows the mean absolute error of each target alongside the training and validation objectives. For the [50-epoch controls](#validation-and-radial-forces-in-an-argon-cluster), use the model dimensions and batch size given above. Set the starting rate to 0.001, seed to 7, and exponential moving average decay to 0.9.

In the [control runs](assets/generated/cluster-selection.json), a constant learning rate selects epoch 48 in both formats. Warmup followed by cosine decay selects epoch 34 in both formats. The choice of schedule accounts for the difference between the two validation histories.

The desktop application saves preferences in `~/.dual_layer_field_gui.defaults.json`. Export the `e3mu-gui-config-v6` settings alongside the run history to retain the actual training choices. The Tkinter interface reads the same configuration through `python3 E3_miu_GNN.py gui-tk`.

## Determinism and graph construction

The training seed affects initialization and batch order. The [sampling policy](TRAINING_AND_VALIDATION.md#sources-and-target-coverage) can also select a subset of the available structures, while [Auto Research](TRAINING_AND_VALIDATION.md#auto-research) uses a separate search seed. To measure sensitivity to initialization, keep the sampled group identifiers, partition, and reference energies fixed across runs.

For isolated structures the [neighbor search](../kernel/01_foundations/04_graphs.py) compares squared distances directly through 512 atoms or whenever the SciPy spatial tree is unavailable. For larger structures the tree supplies candidate pairs, and a double-precision distance comparison retains only pairs strictly inside the cutoff.

Each periodic edge identifies two atoms and a lattice translation. A strain transforms the translation along with the lattice, even at fixed atom indices. Near a [neighbor shell crossing](../models/README.md#a-neighbor-shell-at-the-cutoff), comparing the endpoint graphs reveals which contacts enter or leave the cutoff during a finite difference.

### Counting neighbors and periodic images

Each argon atom has three neighbors within 5 Å, and every pair contributes two directed edges. The following calculation builds the graph cache for the training and validation sets. Set `E3MU_AUDIT_FILE` to a different canonical archive to compare its periodic images under the same neighbor rule.

```bash
python3 - <<'PY'
import os
from pathlib import Path
import h5py
import numpy as np
from E3_miu_GNN import prepare_hdf5_stream_plan, build_hdf5_topology_cache

path = os.getenv("E3MU_AUDIT_FILE", "build/cluster-example/argon.h5")
plan = prepare_hdf5_stream_plan(path, val_fraction=0.1, seed=7)
cache = build_hdf5_topology_cache(plan, cutoff=5.0, cache_directory="build/graph-audit")
rows = plan.selected_indices
with h5py.File(cache) as f:
    assert np.array_equal(f["global_indices"][:], rows)
    print("structures", len(rows), "atoms", np.diff(plan.atom_ptr)[rows].sum())
    print("edges", f["edge_ptr"][-1], "bytes", Path(cache).stat().st_size)
    print("shifted edges", len(f["shift_nonzero_local_indices"]))
    print("shift entries", len(f["shift_unique_values"]))
PY
```

The argon cache contains 10 structures, 40 atoms, and 120 directed edges, all with zero lattice shift. In a crystal multiple edges can share a translation, so the number of stored shift vectors can be smaller than the number of shifted edges. The [memory experiment](TRAINING_AND_VALIDATION.md#host-storage-and-topology-reuse) measures the storage and loading costs of this representation.

## Apple backends and precision

PyTorch Metal Performance Shaders (MPS) and Apple MLX provide distinct execution paths on Apple silicon. For an MPS version of the [short fit](#minimal-training-checks), set `--device mps` in training and evaluation, select `--dtype float32` for training, and choose new output paths. The molecular D4 term uses double-precision reference tables on the CPU, with derivatives carried through the device transfer.

Install MLX separately for the [paired backend calculations](MLX_BACKEND_AND_PARITY.md) and set the precision controls before launching Python.

```bash
python3 -m pip install "mlx==0.32.4"
export MLX_ENABLE_TF32=0
export E3MU_MLX_FUSED=auto
```

Automatic fusion groups at least four eligible single-precision rows on a graphics processor with 64 GiB or more of system memory. Setting `E3MU_MLX_FUSED=0` runs the rows separately, while `1` permits fusion starting at two rows. The [engine](../kernel/12_mlx/10_engine.py) retains the simultaneous reverse calculations in memory during a fused update.

Training on forces requires a mixed derivative of the energy in position and parameter space. Both implementations evaluate this derivative on the same graph with identical weights, loss terms, and numerical precision. The [backend records](assets/generated/figure_provenance.json) include the largest absolute and relative gradient differences and the norms used to aggregate errors across tensors.

## Checkpoints and artifacts

The [native checkpoint](API.md#checkpoint-inspection) contains the element table, reference energies, model configuration, and parameter tensors. Training also records the selected epoch, active modules, effective loss weights, and split summaries. The group membership lists preserve the identity of the structures represented by each summary.

The [epoch directory](TRAINING_AND_VALIDATION.md#live-artifacts) holds the metric histories, solver diagnostics, memory measurements, and any saved intermediate states. Keeping the histories with the selected checkpoint allows the validation score to be recomputed for each epoch. An [older checkpoint](API.md#recovering-the-state-of-an-earlier-checkpoint) may initialize additional readouts when loaded with a new configuration. For a transfer experiment, record the loaded parameters and the observations used to fit each new readout.

The [SevenNet-compatible export](API.md#sevennet-compatible-export) carries the short-range potential for energy and force predictions. Coupled electric and magnetic calculations use the native checkpoint with the active interactions and applied fields specified in the [simulation setup](COUPLING.md#selecting-the-physical-interactions).

## Calculations behind the figures

The [figure program](assets/scripts/generate_kernel_figures.py) evaluates the numerical models in Table 3 and records their inputs, source digests, and unrounded outputs. On Apple silicon with MLX installed, it also compares forward results and parameter gradients with PyTorch.

```bash
export MLX_ENABLE_TF32=0
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py \
  --out-dir build/verification-figures
```

**Table 3. Calculations in the [figure record](assets/generated/figure_provenance.json).** Each figure has a separate entry under `figures`. The programs for the angle, magnetic perturbations, lattice relaxation, polar modes, and argon fits write their own records beside the plots.

| Figure | Record key | Quantities evaluated |
| --- | --- | --- |
| [Physical tests](assets/generated/physics-self-tests.png) | `physics_self_tests` | Rotations, reflection, spin reversal, charge conservation, cell replication, energy derivatives, optical limits, and backend differences |
| [Optical screening](assets/generated/optical-causal-kernel-and-dyson.png) | `optical_causal_dyson` | Continuum edges, oscillator weights, screened spectra, and subgap absorption |
| [Second harmonics](assets/generated/shg-bond-and-sectors.png) | `shg_bond_sectors` | Responses of model sheets, frequency dependence, static symmetry, and tensor projections |
| [Energy references](assets/generated/multisource-alignment-and-charge.png) | `multisource_charge` | Composition offsets, charge conditioning, and energy changes under replication |
| [Mechanics and calibration](assets/generated/dimensional-mechanics-and-calibration.png) | `dimensional_calibration` | Vacuum dependence, stiffness eigenvalues of distorted sheets, and a training-set classification threshold |
| [Architecture](assets/generated/kernel-architecture-scale.png) | `architecture_scale` | Source sizes, required dependencies, and conditional execution order |

A separate induction step within the static electric response brings the [execution plan](ARCHITECTURE.md#execution-by-physical-dependency) to twelve operations for eleven registered modules. The architecture record distinguishes inputs required by an operation from those that only set the order of execution.

The `--reuse-mlx-parity` option reads the backend measurements already present in the output directory. The field `reused_mlx_parity` identifies this choice in the new record.

```python
import hashlib
import json
from pathlib import Path

record = Path("build/verification-figures/figure_provenance.json")
data = json.loads(record.read_text())
for key, path in [
    ("kernel_sha256", "E3_miu_GNN.py"),
    ("generator_sha256", "docs/assets/scripts/generate_kernel_figures.py"),
]:
    assert data[key] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
print(list(data["figures"]))
rows = data["figures"]["physics_self_tests"]["panel_b_mlx_parity"]
print(len(rows), "backend comparisons", "reused", data["reused_mlx_parity"])
```

### Test errors and elapsed time

The [experiment driver](BENCHMARKS.md#running-the-calculations) assigns the same structures to both models in each comparison. Validation histories track the choice of weights over 600 epochs, while the test errors use the weights selected by the joint validation objective. The [timing series](MLX_BACKEND_AND_PARITY.md#computational-cost-and-scaling) keeps the graph and weights fixed across devices. All three plots can be regenerated directly from the distributed numerical records.

```bash
python3 docs/assets/scripts/plot_benchmarks.py \
  --output build/benchmark-errors.png
python3 docs/assets/scripts/plot_validation.py \
  --input tools/benchmarks/rmd17-matched.json \
  --out build/validation-forces.png
python3 docs/assets/scripts/plot_scaling.py \
  --input docs/assets/experiments/scaling.json \
  --out build/backend-scaling.png
```

## Structure counts and label coverage

Across the seven Neo collections, the [coverage program](assets/scripts/measure_neo_coverage.py) combines information from the source registry, summary tables, and build reports. It uses the same archive revision as the [Tiny download](#neo-tiny). The following calculation requires only aggregate metadata and writes the complete table for the eleven modules.

```bash
python3 docs/assets/scripts/measure_neo_coverage.py --fetch \
  --output build/neo-coverage.json
python3 docs/assets/scripts/plot_neo_coverage.py \
  --manifest build/neo-metadata/RELEASE_MANIFEST.json \
  --coverage build/neo-metadata/viewer/label_coverage.parquet \
  --output build/dataset-tiers.png
```

With a local Tiny file, the additional `--tiny` argument checks the source counts, group assignments, and intersections of observation masks. The following command reuses the downloaded tables.

```bash
python3 docs/assets/scripts/measure_neo_coverage.py \
  --tiny "$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5" \
  --output build/neo-coverage-checked.json
```

The [inventory](assets/generated/neo-coverage.json) counts each structure once for every module with at least one corresponding target. A crystal with both stress and Born effective charges contributes to two modules. Adding a piezoelectric tensor leaves the count for `electrostatics_qeq` unchanged because the Born charges already qualify the crystal for that module.

```python
from pathlib import Path
import json

counts = json.loads(Path("build/neo-coverage.json").read_text())["tiers"]
for name in ("tiny", "small", "standard", "large", "se", "plus", "max"):
    row = counts[name]
    born = row["public_bec"] + row["restricted_bec"]
    print(name, row["structures"], born, row["stress_bec_piezoelectric"])
    assert len(row["socket_unions"]) == 11
```

The [coverage fractions](DATASETS.md#observations-by-target) use all structures in the corresponding collection as the denominator. For a loss or error estimate, the relevant population consists of the observed components in the selected partition.

## Dataset release reproducibility

The original sample identifiers, selection code, and mapping to physical groups determine which observations enter each partition. Preserve this mapping across conversions and recompute label coverage after filtering. The [archive tests](../tests/test_hdf5_export.py) check the correspondence between physical groups, energy references, sparse optical targets, and the files produced by conversion.

For [aligned electronic matrices](DATASETS.md#optional-wavefunction-alignment), a sample identifier also links the operator to a reference eigenbasis. Retain the orbital ordering, phases, treatment of degenerate states, spin channel, energy zero, wave vector convention, and electronic-structure method. The paired observation masks and `wavefunction_dim` determine which matrices enter the comparison.

## Publication checklist

Forces, response tensors, and classification scores each use a different population of observations. Recording the partition and the aggregation rule makes the denominator of each reported error explicit (Table 4).

**Table 4. Records needed to reproduce a reported calculation.** The physical system and the normalization of each residual determine how an independent calculation can be compared with the reported one.

| Record | Contents |
| --- | --- |
| Software | [Revision and source digest](#source-integrity), local changes, package versions, device, precision, and thread counts |
| Physical tests | Quick and extended reports, active backends, perturbation sizes, geometry, and field conditions |
| Data | [Source terms](../NOTICE.md#dataset-boundary), archive revision, sample identifiers, parent groups, partitions, masks, and element coverage |
| Model | Initial weights, interaction order, cutoff, energy zero, total charge, spin convention, active modules, and effective loss coefficients |
| Selection | Epoch, validation scope, normalized contributions to the score, observed counts, and [training-set calibration](MULTISOURCE_AND_CALIBRATION.md#selecting-a-metal-threshold-on-the-training-split) |
| Evaluation | Held-out population, baseline model, residuals in physical units, component counts, and aggregation by atom or structure |
| Solvers | Charge and polarization residuals, stability corrections, feedback updates, and boundary conditions |
| Performance | Structures and edges per batch, preparation time, cache state, synchronization, timing interval, and peak memory |

The [software citation](../CITATION.cff) identifies the authors and repository. The revision, checkpoint digest, and dataset partition identify the calculation performed with that software.
