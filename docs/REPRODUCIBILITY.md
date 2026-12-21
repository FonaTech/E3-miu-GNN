# Reproducing the calculations

**Yufeng Zhan and Guohua Hu**

The [numerical tests](../IMPLEMENTATION_STATUS.md) compare atomic features under a change of frame and observables under independent physical perturbations. The cluster calculations below use fixed parameters and specified geometries to isolate the physical response from optimizer variation. The [training example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) fits a small argon model, while a [separate checkpoint example](../coupling/README.md) evaluates copper with supplied parameters.

A test of mixed derivatives depends on the chosen geometry, model parameters, precision and perturbation size. A held-out error also depends on the source calculation, physical units, group assignment, target masks and model selection. Keeping each run in its own directory ties every measured discrepancy to the corresponding source and input files.

## Environment

The December 2026 reference calculations used an Apple M5 Max with 128 GiB of unified memory under macOS 26.4.1. The software environment paired Python 3.10.20 with PyTorch 2.10.0, PyTorch Geometric 2.7.0, NumPy 1.26.4 and SciPy 1.15.3. The calculations used the Atomic Simulation Environment (ASE) 3.28.0 and h5py 3.16.0. The Apple MLX comparison used MLX 0.32.4 with the matching Metal package.

From the repository root, create an isolated environment with Python 3.10 or later on a Unix-like system. The [package definition](../pyproject.toml) lists separate data, physics, phonon, desktop and development dependencies. The `all` extra installs the packages needed for the calculations below, including pytest.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[all]"
mkdir -p build
export MPLCONFIGDIR="$PWD/build/matplotlib"
export E3MU_GRAPH_CACHE_DIR="$PWD/build/graph-cache"
```

For a source checkout, `python3 -m pip install -r requirements.txt` installs the [listed dependencies](../requirements.txt) directly. Both dependency lists specify `torch-pme==0.5.0` for the particle mesh Ewald treatment of periodic electrostatics. They use `tad-dftd4==0.8.0` for molecular dispersion and `dftd4==4.2.0` for comparison with the D4 reference implementation.

Install MLX separately on Apple silicon for the [Metal comparison](MLX_BACKEND_AND_PARITY.md). Set the environment variable below before starting Python to disable TensorFloat-32 rounding on supported devices.

```bash
python3 -m pip install "mlx==0.32.4"
export MLX_ENABLE_TF32=0
export E3MU_MLX_FUSED=auto
```

The [automatic fusion rule](../kernel/12_mlx/10_engine.py#L116-L131) requires at least four eligible single-precision rows on a graphics processor with 64 GiB or more of system memory. The setting `0` disables grouping, while `1` requests it from two rows. Record this choice with timing and peak memory because simultaneous backward passes can change both.

### Recording the runtime

The environment record identifies the numerical libraries, processor, thread count and precision settings used in a calculation.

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
            "torch-pme", "tad-dftd4", "dftd4", "mlx", "mlx-metal", "pytest")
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

The trainer applies its own policy to the initial CPU thread count and reports the effective count during training. Timing comparisons require both values, particularly when the launching process restricts the initial thread pool.

## Source integrity

The [source map](SOURCE_MAP.md) links each topic under `kernel/` to its section of the executable [Socket-v6 runtime](../E3_miu_GNN.py). The [companion suite](../tests/test_kernel_regression.py) supplies the extended regression checks called by the runtime when the test file is present. These two Python files contain 87,940 and 19,403 lines respectively in the reference calculation.

For a Git checkout, save the revision and working tree state before the experiment. If a calculation includes local edits, retain the patch and any untracked source files used for that calculation.

```bash
git rev-parse HEAD > build/revision.txt
git status --porcelain=v1 > build/worktree.txt
git diff HEAD --binary > build/source.patch
```

For a downloaded release, verify [the file manifest](../SHA256SUMS.txt) from the root of the extracted directory. Each distributed file except the manifest has an entry containing its SHA-256 digest, two spaces and the relative filename. Splitting each entry at the first double space preserves any subsequent spaces in the model name.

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

The [source checker](../tools/split_kernel.py) verifies that the excerpts match their listed line ranges and reconstruct the complete runtime in order. The December source contains 132 excerpts across 17 topics. Rebuilding the concatenation gave the same SHA-256 digest as the runtime, `7a8d173672af93038cc4562dbb2f329331176be31e411468d87adea3c0ae6643`.

## Symmetry and derivatives

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output build/symmetry.json
python3 -m pytest -q -s tests/test_euclidean_symmetry.py
```

The [quick calculation](../kernel/15_execution/06_self_tests.py) rotates and reflects a neutral iron pair in a uniform electric field. The field transforms with the specimen, and the force and dipole transform as polar vectors. The spin and its conjugate effective field transform as axial vectors. Reversing both spins at fixed electric field then tests the distinct symmetry under time reversal.

The force check compares the analytic derivative with a central difference using displacements of ±10⁻⁵ Å. The stress check applies longitudinal strains of ±2 × 10⁻⁵ to both the positions and lattice vectors of a periodic cell. Divide the energy difference by the reference volume and the difference between the two strains. The reference CPU run passed all 16 quick checks in double precision.

| Quick check | Measured maximum absolute discrepancy |
| --- | ---: |
| Total charge | 0 e |
| Force from energy differences | 1.31 × 10⁻¹¹ eV Å⁻¹ |
| Bulk normal stress from energy differences | 6.43 × 10⁻¹⁴ eV Å⁻³ |
| Stress tensor symmetry | 0 eV Å⁻³ |

*Table 1. Selected derivative and charge checks.* The quick test evaluates charge conservation, finite differences and stress symmetry in double precision.

The [Euclidean tests](../tests/test_euclidean_symmetry.py) follow a bond through a periodic boundary. Its edge vector includes an image shift along the first cell vector. The test transforms the lattice with the coordinates and reconstructs the Cartesian tensors from the symmetric traceless basis. It repeats the calculation with feedback on and off at maximum angular orders two and three. A separate cluster test compares the force, dipole, polarizability, charge, energy and effective magnetic field.

## Bond angle at fixed edge lengths

Place two identical neighbors 3 Å from a central site at the origin and hold the first on the positive x axis. The second lies either on the positive y axis or on the negative x axis. The corresponding outer distances of 3√2 Å and 6 Å both exceed the 4 Å cut-off. Both graphs therefore have the same edges and central bond lengths.

The double-precision CPU calculation uses PyTorch seed 37, two species, eight channels, five radial functions and two interactions. Keeping the model at its initial weights isolates the angular response without fitting a potential or introducing a direct edge between the outer sites.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_bond_angle_at_fixed_distances
```

After the first interaction, the central polar norm is 0.01653 for the right angle and zero for the straight chain. Opposite bonds cancel in the straight chain, while their rank-two contributions reinforce each other. The largest change in a central scalar after the second interaction is 1.85 × 10⁻⁵ in model units.

The [angular sweep](assets/scripts/measure_angular.py) follows this change through 181 angles spaced by half a degree. Panel b of Figure 1 tracks the two angular contributions across the sweep. Panels c and d identify the interaction at which a scalar first distinguishes the geometries.

```bash
python3 docs/assets/scripts/measure_angular.py --out-dir build/angle
```

![Angular dependence of the vector and rank-two norms and their separate contributions to the scalar update at the central site.](assets/generated/angular-messages.png)

*Figure 1. Angular messages at fixed bond length.* The first interaction separates directional features. The second transfers their information to the central scalars. In d a fixed input takes its value from the straight chain.

The [stored arrays](assets/generated/angular-messages.json) give the first-layer norms before saturation. The program reverses the radial cap and samples the rank-two input before its final gain. Normalize the squared polar norm at 90° and the squared rank-two norm at 180°. The two sums of equal bond contributions then obey

```math
P_1(\theta)=1+\cos\theta,\qquad
P_2(\theta)=\frac{1+3\cos^2\theta}{4}.
```

The maximum absolute discrepancy from either expression was 1.67 × 10⁻¹⁵. Substituting both straight-chain inputs in the second scalar update reduced the largest angular change to 2.22 × 10⁻¹⁶. Holding only the polar input fixed left a change of 3.04 × 10⁻⁸, isolating the rank-two contribution for this initialization.

## Spin and displacement reciprocity

The neutral cluster contains four iron sites in a nonperiodic cell of side 20 Å. The electric field is (0.01, −0.02, 0.005) V Å⁻¹. The table gives the Cartesian position and dimensionless spin of each site in the order used in the test.

| Site | Position (Å) | Spin |
| ---: | --- | --- |
| 1 | (0, 0, 0) | (0, 0, 1) |
| 2 | (2, 0.2, 0.1) | (0.3, 0, −0.9) |
| 3 | (0.3, 1.8, −0.5) | (−0.5, 0.8, 0.2) |
| 4 | (−0.1, 0.7, 2.1) | (0.1, 0.8, 0.3) |

*Table 2. Initial geometry and spins of the iron cluster.* The Cartesian spin components are dimensionless and their lengths vary by site.

The [cluster fixture](../tests/test_euclidean_symmetry.py) sets the PyTorch seed to 37 and uses double precision on the CPU. The model has eight channels, four radial functions, a 5 Å cutoff and two interaction blocks. It solves for site charges and applies two feedback updates. Fixed nonzero output weights activate exchange, single-ion anisotropy and the Dzyaloshinskii–Moriya interaction.

The first calculation uses the [initial zero weights](../kernel/11_energy/10_coupled_model.py#L26-L30) on the two spin inputs to feature modulation. This retains charge and potential feedback together with the explicit spin energy. The second calculation changes only the column multiplying the neighboring spin alignment. The 24 weights in that column are equally spaced from −0.08 to 0.08 in each of the two interaction blocks.

The exchange, anisotropy and chiral coupling heads have final weights spaced from 0.01 to 0.08 and biases of 0.03. The first perturbation adds ±10⁻⁵ to the y component of the second spin without renormalizing the resulting vector. The second moves the first atom by ±10⁻⁵ Å along x while holding all spin components fixed. The calculation solves the coupled system again at both ends of each displacement.

```math
\begin{aligned}
A &= \frac{F_{1x}(S_{2y}+h_S)-F_{1x}(S_{2y}-h_S)}{2h_S},\\
B &= \frac{H^{\mathrm{eff}}_{2y}(r_{1x}+h_r)-
H^{\mathrm{eff}}_{2y}(r_{1x}-h_r)}{2h_r}.
\end{aligned}
```

The force change under a spin perturbation and the field change under displacement estimate the same negative mixed derivative of energy. The test prints both central differences alongside their absolute discrepancy, allowing a comparison before rounding.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_mixed_spin_displacement_response
```

| Spin alignment input | A | B | Absolute difference |
| --- | ---: | ---: | ---: |
| Initial | 3.0839087978 × 10⁻⁵ | 3.0839088054 × 10⁻⁵ | 7.59 × 10⁻¹⁴ |
| Active | −3.7211844616 × 10⁻⁴ | −3.7211844613 × 10⁻⁴ | 2.98 × 10⁻¹⁴ |

*Table 3. Central differences in eV Å⁻¹ per unit spin.* The differences use the full-precision estimates from the [cluster calculation](../tests/test_euclidean_symmetry.py). Activating alignment changes the sign of this response while preserving reciprocity.

### Full matrices and perturbation size

Testing a single component leaves the remaining directions and their cross-couplings outside the comparison. The [matrix calculation](assets/scripts/measure_reciprocity.py) perturbs each of 12 position components, 12 spin components and three electric field components independently. The central differences use two forward calculations per coordinate with steps of 10⁻⁵ Å, 10⁻⁵ spin units and 10⁻⁵ V Å⁻¹.

```bash
python3 docs/assets/scripts/measure_reciprocity.py --out-dir build/reciprocity
```

Panel c of Figure 2 extends Table 3 to every pair of displacement and spin directions. Distance from the diagonal measures the reciprocity error, while the spread along it reflects the strength of the coupling. Panel d varies the steps for the particular entry in Table 3.

![Charge redistribution and electric response of a four-site iron cluster, with a reciprocity plot and a sweep of finite-difference steps.](assets/generated/coupled-reciprocity.png)

*Figure 2. Mixed response in a neutral iron cluster.* Panel a shows charge transfer after a single spin reversal. Panel b resolves the magnetic response by site and field direction. Panel c compares 144 derivative pairs per setting, and d uses active alignment.

The [numerical record](assets/generated/coupled-reciprocity.json) orders the response by site, then by Cartesian component x, y and z. For each block, the reverse calculation has already been transposed into the order of the direct derivative. The table gives the maximum absolute difference across each pair of matrices.

| Recorded block | Derivative pair | Shape | Initial | Active alignment | Unit |
| --- | --- | --- | ---: | ---: | --- |
| `F_S` | Force with spin, effective field with position | 12 × 12 | 4.28 × 10⁻¹³ | 8.67 × 10⁻¹³ | eV Å⁻¹ per unit spin |
| `F_E` | Force with electric field, dipole with position | 12 × 3 | 1.86 × 10⁻¹² | 1.39 × 10⁻¹² | e |
| `H_E` | Effective field with electric field, dipole with spin | 12 × 3 | 0 | 1.06 × 10⁻¹² | e Å per unit spin |

*Table 4. Reciprocity across the three input spaces.* The calculation uses double precision on the CPU. Each entry compares a different pair of differentiations of the same energy.

The script below recomputes all six discrepancies from the stored matrices and confirms the kernel digest. The initial `H_E` matrix vanishes because the effective magnetic field is then independent of the electric field in this calculation. Activating alignment gives a maximum absolute component of 1.51 × 10⁻³ e Å per unit spin. This difference separates a vanishing coupling from agreement between two independent estimates of a finite coupling.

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
        np.testing.assert_allclose(residual, block["max_abs_difference"])
        print(case, key, a.shape, residual, block["units"])
```

For a smooth scalar function, the leading truncation error of a central derivative is proportional to the square of the step. The sweep uses eleven steps from 10⁻² to 10⁻⁷, with matched numerical values for the spin and displacement increments. A tenfold reduction from 10⁻² to 10⁻³ lowered the discrepancy from 1.20 × 10⁻⁹ to 1.20 × 10⁻¹¹ eV Å⁻¹ per unit spin.

At the smallest increments the two values being subtracted are nearly equal. The discrepancy grew from 2.98 × 10⁻¹⁴ at a step of 10⁻⁵ to 8.40 × 10⁻¹² at 10⁻⁷. The minimum in this sweep occurs at the step used for Table 3.

## Spin reversal at fixed geometry

The [control calculation](COUPLING.md#isolating-the-effect-of-spin-alignment) reverses all three components of the second spin at fixed positions and applied field. The initial and active alignment settings use the same geometry, spins and model parameters apart from the specified input weights.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_spin_alignment_redistributes_charge
```

The initial model gives zero charge change at every site, whereas activating spin alignment changes all four individual charges. The signed charge on the second site increases by 1.78 × 10⁻⁵ e. The sum of all four changes is 4.61 × 10⁻¹⁹ e. Simultaneously reversing every spin preserves energy, forces, dipole and charges and reverses the effective field in this fixture.

A rigid rotation acts on the applied electric field as well as the atoms and spins. The [matrix calculation](assets/scripts/measure_reciprocity.py#L83-L101) therefore includes the field contribution in the torque balance. With H the effective magnetic field, μ the electric dipole and i the site index, the residual is

```math
\boldsymbol{\tau}=
\sum_i\left(\mathbf r_i\times\mathbf F_i
+\mathbf S_i\times\mathbf H_i\right)
+\boldsymbol{\mathcal E}\times\boldsymbol{\mu}.
```

The program stores all three contributions separately, together with the net force and the total torque. The largest absolute component of the torque sum was 2.44 × 10⁻¹⁸ eV in the calculation with active alignment. Omitting the electric field contribution would describe a rotation of the specimen in a fixed laboratory field.

## Internal relaxation of a harmonic sheet

The [two-mode example](PHYSICS.md#how-two-polar-modes-cancel) prescribes a harmonic energy for two sites of equal mass in a 4 Å by 3 Å cell. The internal coordinates are the Cartesian displacement differences divided by √2. The center of mass stays fixed. For the chosen positive strain η and electric field along x, the cell energy in electronvolts is

```math
\begin{aligned}
U={}&3\eta^2+\tfrac12(k u_x^2+2u_y^2+6u_z^2)\\
 &+\eta(u_x+u_y)-\mathcal E_x(u_x-u_y/2).
\end{aligned}
```

The numerical values use ångströms for displacements, eV Å⁻² for k and V Å⁻¹ for the field. The coupling to the two sites sums to zero in every Cartesian direction. Changing the center of mass leaves the energy unchanged.

```bash
python3 docs/assets/scripts/measure_relaxation.py --out-dir build/relaxation
```

The [program](assets/scripts/measure_relaxation.py) samples 131 curvatures from 0.5 to 16 eV Å⁻² at equal intervals in their logarithm. It supplies the strain and electric loads as two columns of the [internal relaxation problem](../kernel/09_hamiltonian/05_force_constants.py#L308-L349). The first solution removes translations explicitly. The second projects each Hessian product and solves by conjugate gradients. The [ionic response](../kernel/09_hamiltonian/04_supercells.py#L462-L489) uses unit atomic masses and a filter threshold of 0.01 THz². All internal modes lie above this threshold.

An independent constrained solve adds three Lagrange multipliers to the Cartesian force equations. Differences between the two equilibria at strains ±10⁻⁴ yield the induced dipole per unit strain. Fields of ±10⁻⁴ V Å⁻¹ give the reciprocal change in the negative strain derivative of the cell energy, using $`-\partial_{\mathcal E_x}(\partial_\eta U)`$. At 4 eV Å⁻² the contributions from the two active modes cancel.

| Quantity | Direct projection | Projected iteration | Constrained differences |
| --- | ---: | ---: | ---: |
| Softening of cell curvature (eV) | 4.44 × 10⁻¹⁶ | 8.88 × 10⁻¹⁶ | 8.88 × 10⁻¹⁶ |
| Cell polarizability (Å³) | 7.11 × 10⁻¹⁵ | 7.11 × 10⁻¹⁵ | 1.42 × 10⁻¹⁴ |
| Dipole per strain (e Å) | 4.44 × 10⁻¹⁶ | 4.44 × 10⁻¹⁶ | 4.44 × 10⁻¹⁶ |

*Maximum absolute differences from the analytical solutions.* The [record](assets/generated/internal-relaxation.json) also gives the ionic tensor calculation and the reciprocal field perturbation. The reported quantities refer to one cell. Dividing the dipole derivative by the area yields its contribution to the sheet piezoelectric coefficient.

## Electronic and acoustic dispersion in a chain

A one-orbital chain supplies an analytic check of the lattice phase, overlap and mass convention. The [calculation](assets/scripts/measure_quantum.py) transforms three image blocks at 241 fractional wavevectors between −½ and ½. It also evaluates the dipolar interaction along a fixed longitudinal direction for bulk, sheet and wire geometries.

```bash
python3 docs/assets/scripts/measure_quantum.py --out-dir build/quantum
```

Figure 3a isolates orbital overlap by holding the hopping fixed. Panel b normalizes the acoustic frequency so that its initial slope depends only on the fractional wavevector convention.

![A nonorthogonal electronic band, an acoustic branch, dimension-dependent polar amplitudes and carrier screening in a sheet.](assets/generated/quantum-chain-and-screening.png)

*Figure 3. Chain dispersion and polar screening.* Solid curves show the analytic models and symbols show kernel evaluations. The upper row uses fractional wavevectors. The lower row uses Cartesian wave numbers in inverse ångströms.

With hopping t = −1 eV and overlap s = 0.1, the electronic energy follows the generalized eigenproblem. The acoustic calculation uses a mass M of one atomic mass unit and a nearest-neighbor stiffness K of 1 eV Å⁻². The [electronic and vibrational derivation](QUANTUM_BAND_AND_EPC.md) gives the two reference curves.

```math
\begin{aligned}
E(k)&=\frac{2t\cos(2\pi k)}{1+2s\cos(2\pi k)},\\
\omega(q)\sqrt{M/K}&=2\lvert\sin(\pi q)\rvert .
\end{aligned}
```

The [record](assets/generated/quantum-chain-and-screening.json) stores the calculated values alongside the analytic references at every sampled wave vector before subtraction. The largest discrepancies were 8.88 × 10⁻¹⁶ eV for band energy and 2.22 × 10⁻¹⁶ for scaled acoustic frequency. A separate 3 eV shift of the energy origin tests whether the Hamiltonian changes consistently with its overlap matrix.

The polar calculation samples 161 wave numbers from 10⁻⁵ to 0.1 Å⁻¹ and normalizes each curve at the largest wave number. The long-wavelength dipole amplitude grows in the bulk, approaches a finite limit in a sheet and decreases in the wire. The last panel compares screened and unscreened sheet amplitudes at three carrier screening scales. Its ratio approaches unity as the wave number becomes large compared with the screening scale.

## Regression suite and data flow

The extended suite evaluates electrical, mechanical, optical, band, phonon and scattering observables and constructs temporary data for the integration tests. The first command lists the available functions and the second creates a numerical report of the checks. The third exercises the packaged command-line interface through pytest and includes the Euclidean symmetry tests.

```bash
python3 tests/test_kernel_regression.py --list
python3 tests/test_kernel_regression.py --pipeline --seed 7 --output build/regression.json
python3 -m pytest -q
```

The tests in [test_release.py](../tests/test_release.py) call `self-test --data-pipeline` and check completeness, limits and agreement between input formats. The additional [Euclidean tests](../tests/test_euclidean_symmetry.py) exercise transformations, the angle control and the mixed derivatives above. All 13 pytest cases passed in the December reference run, with individual cases aggregating many scalar comparisons.

| Recorded execution environment | Numerical checks passed | Data groups completed |
| --- | ---: | ---: |
| PyTorch on the CPU | 3,105 of 3,105 | 17 of 17 |
| PyTorch with MLX available | 5,286 of 5,286 | 17 of 17 |

*Table 5. [Recorded regression runs](../IMPLEMENTATION_STATUS.md#regression-coverage) on Apple M5 Max.* The second run includes the CPU checks. The available execution paths determine the total number of comparisons.

The report pairs each value in `checks` with a bound in `thresholds` and a Boolean in `passed`. The entries `v3_min_eigenvalue` and `v4_exchange_splitting` have lower bounds in the reference report. The field `lower_bound_checks` selects the direction of each comparison.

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

The `data_pipeline` group `canonical_extxyz_and_supplements` compares predictions for equivalent Hierarchical Data Format version 5 (HDF5) and extended XYZ records. Other groups exercise composite selectors, sparse masks, validation terms, optical derivatives and precision settings. A disagreement in group membership or units can alter a test result even when the underlying numerical prediction is unchanged.

## Dataset validation

The [data guide](DATASETS.md) identifies the archive, its physical units and the observations available at each periodic rank. For a small local test, first run the [argon example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) and its [HDF5 conversion](DATASETS.md#validation-commands). These examples create a complete archive from explicitly defined inputs without a separate dataset download.

```bash
file="$PWD/build/cluster-example/argon.h5"
python3 Datasets_Preparation.py dataset-summary "$file" --output build/summary.json
python3 Datasets_Preparation.py dataset-validate "$file" --output build/validation.json
```

The local archive contains 48 atoms in twelve structures, each assigned to its own physical group. Eight groups enter training and two each enter validation and testing. This independent check reads string-valued identifiers from the canonical file and reports the number of active masks per partition.

```python
from collections import Counter
from pathlib import Path
import h5py

file = Path("build/cluster-example/argon.h5")
with h5py.File(file) as f:
    groups = f["metadata/group_id"].asstr()[:]
    splits = f["metadata/split"].asstr()[:]
    n = len(splits)
    assert n == len(f["structures/atom_ptr"]) - 1
    assert len(groups) == n
    owners = {}
    for group, split in zip(groups, splits):
        assert group.strip() and split in {"train", "val", "test"}
        assert owners.setdefault(group, split) == split
    print("rows", Counter(splits), "groups", Counter(owners.values()))
    for label in ("energy", "forces", "dipole"):
        if "masks/" + label in f:
            mask = f["masks/" + label][:].reshape(n, -1).any(axis=1)
            print(label, Counter(splits[mask]))
```

A group identifier denotes the physical parent of related conformers, trajectory steps, spin states, field perturbations or strains. The calculation detects an identifier shared by two partitions, while different identifiers for the same parent require a cross-source comparison. Publish the original mapping and the group membership lists with each split to preserve this relationship.

### Published Neo collections

The [dataset release](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) identifies the sources and sampling policy for each tier. The [coverage calculation](#structure-counts-and-label-coverage) below requires only the manifest and coverage table. For work with the physical records, first check the [source terms](DATASETS.md#redistribution-boundary) for the selected collection. The Small, Standard and Large collections use the canonical structure layout.

```bash
python3 -m pip install huggingface_hub
export NEO_ROOT="$PWD/build/Neo"
rev="d1390bb8f484a4d1dee6ff1d6a762813c1e8548d"
hf download FonaTech/E3-miu-GNN \
  canonical/neo_small_l1_l2_l3.h5 \
  canonical/neo_mixed_l1_l2_l3.h5 \
  canonical/neo_large_l1_l2_l3.h5 \
  --revision "$rev" --repo-type dataset --local-dir "$NEO_ROOT"
```

Use `dataset-summary` and `dataset-validate` to recover the sample counts and check the active labels in each canonical file. The [ordered nesting check](DATASETS.md#validation-commands) accepts repeated `--tier` arguments. With the three downloads above, the first two selections give the Small to Standard comparison.

```bash
neo="$NEO_ROOT/canonical"
python3 Datasets_Preparation.py dataset-tier-audit \
  --tier "small=$neo/neo_small_l1_l2_l3.h5" \
  --tier "standard=$neo/neo_mixed_l1_l2_l3.h5" \
  --output build/nesting.json
```

The seven [Neo tiers](DATASETS.md#neo-collections) use two schemas for different sampling procedures. Tiny, Small, Standard and Large use `e3mu-hdf5-v1`, while SE, Plus and Max use `e3mu-composite-hdf5-v1`. Their embedded canonical response collection and packed Open Materials 2024 data have separate selectors. Use `dataset-composite-validate` to verify their sources and record the selector policy, which a flattened archive would lose.

For a [wavefunction alignment](TRAINING_AND_VALIDATION.md#wavefunction-alignment-objective) experiment, retain the paired reference matrices and their sample identifiers. Record the orbital or Wannier subspace, ordering, phases, alignment of degenerate states, energy zero, spin channel, wavevector convention and electronic-structure method. Confirm that the two masks coincide in both training and validation and that the stored `wavefunction_dim` matches the matrices.

### Physical groups in Neo Tiny

The [source inventory](../datasets/README.md) counts structures by their originating calculation. The group identifier binds related observations across those sources. To reproduce the inventory, select the Tiny file from the [Neo collection](https://huggingface.co/datasets/FonaTech/E3-miu-GNN).

```bash
export NEO_ROOT="$PWD/build/Neo"
hf download FonaTech/E3-miu-GNN canonical/neo_tiny_l1_l2_l3.h5 \
  --revision d1390bb8f484a4d1dee6ff1d6a762813c1e8548d \
  --repo-type dataset --local-dir "$NEO_ROOT"
```

The rows below give the number of structures and atoms followed by the training, validation and test counts. Subtracting consecutive atom pointers gives the size of each structure.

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
    print(name, mask.sum(), atoms[mask].sum(), *counts)

zero = set(group[source == "SCFNN/zero-field"])
finite = set(group[source == "SCFNN/finite-field"])
print(len(owner), len(zero & finite))
```

The final pair gives 5,017 distinct groups and 127 shared between field conditions. Each water group contributes once to the count of independent groups even if its members appear in both source populations.

### Finite-field response of periodic water

Use the [Tiny archive](#physical-groups-in-neo-tiny) to pair the periodic water configurations from [Gao and Remsing](https://zenodo.org/records/5521328). The [calculation](assets/scripts/measure_water_response.py) checks the field and dipole masks, partition, lattice vectors, atomic numbers and positions of each pair. It uses the stored order of the nuclei.

```bash
python3 docs/assets/scripts/measure_water_response.py \
  --archive "$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5" \
  --out-dir build/water
```

The [figure](assets/generated/paired-water-response.png) uses one period of each reduced coordinate. The code maps the difference into $`[-1/2,1/2)`$ and transforms the result back to a Cartesian dipole. As an independent check, it adds two periods along the first cell vector, subtracts one along the second and adds three along the third. Solving the transposed lattice system recovers the same reduced change to within an absolute tolerance of $`10^{-13}`$.

For each configuration divide the change in the longitudinal cell dipole by the applied field. The [summary](assets/generated/paired-water-response.json) uses linear interpolation between neighboring ordered values for the quartiles. At 0.10 V/Å the 54 secants have a median of 6.935 e Å²/V and an interquartile interval of 6.804–7.078 e Å²/V. At 0.20 V/Å the 73 secants have a median of 6.923 e Å²/V and an interval of 6.769–7.128 e Å²/V. The [branch construction](PAPER.md#paired-dipoles-in-periodic-water) connects these intervals to the dipole derivative at fixed nuclear positions.

## Minimal training checks

The short fit keeps the physical groups of the [argon example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset). It uses one interaction block, two structures per batch and a force coefficient of 10. Two epochs suffice to follow a gradient from the forces into the saved parameters and evaluate the selected state.

```bash
run="$PWD/build/cluster-example"
export E3MU_GRAPH_CACHE_DIR="$run/graphs"
python3 E3_miu_GNN.py train --dataset "$run/argon.h5" \
  --mode base --device cpu --epochs 2 --batch-size 2 \
  --channels 8 --interactions 1 --radial-basis 4 \
  --w-energy 1 --w-forces 10 --seed 7 --no-sevennet \
  --no-epoch-plots --out-ckpt "$run/base-short.pt"
python3 E3_miu_GNN.py evaluate "$run/base-short.pt" "$run/argon.h5" \
  --mode base --split test --device cpu --output "$run/base-short-test.json"
```

The measured CPU run selected epoch two, with two test energies and 24 observed force components. The training and evaluation commands above use the same device, execution mode and canonical archive. On a Mac with PyTorch Metal Performance Shaders (MPS), repeat with `--device mps` in both commands and `--dtype float32` in training. Choose a separate checkpoint and output filename for that run.

## Evaluation

The `evaluate` command reads the selected state and its inference precision. Validation determines the epoch. For the two test clusters, four atoms per cluster give twelve force components each. The mean absolute errors per cluster and per atom therefore differ by exactly a factor of four for energy.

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

The two-epoch CPU calculation gave a mean absolute error of 0.67253 eV per cluster, equivalent to 0.16813 eV per atom. The mean absolute component error in the forces was 0.01369 eV Å⁻¹. For systems with different atom counts, averaging the per-atom errors weights each structure equally after dividing by its own size.

The [selection procedure](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) reports the training objective and the normalized validation score separately. For energy, distinguish the residual per structure from the residual divided by the atom count. For force and dipole, retain both the component error and the number of observed components. For a metal classifier, report the class counts and decision rates obtained with the [calibration fitted on training predictions](MULTISOURCE_AND_CALIBRATION.md#selecting-a-metal-threshold-on-the-training-split).

## Validation and radial forces in an argon cluster

Run the [50-epoch extended XYZ fit](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) with the twelve argon structures. The [radial calculation](assets/scripts/measure_cluster.py) reads the validation histories and the two epoch checkpoints. It selects the minima of the validation loss and normalized validation score before evaluating the first test geometry, `cluster-10`.

```bash
python3 docs/assets/scripts/measure_cluster.py \
  --run-dir build/cluster-example --out-dir build/cluster-selection
```

Each atom moves along its displacement from the center. The concatenated direction has unit norm. The [scan](assets/generated/cluster-selection.json) contains 81 equally spaced amplitudes from −0.10 to 0.30 Å. At every amplitude the analytic pair sum and its derivative agree with the Atomic Simulation Environment (ASE) calculation within 10⁻¹³ eV and 10⁻¹³ eV/Å. The program also evaluates the [stationary point](TRAINING_AND_VALIDATION.md#the-energy-minimum-and-the-radial-force) from the initial six distances.

The fit uses single precision. For the derivative comparison the program converts the saved parameters to double precision and evaluates the energy on the CPU. A symmetric displacement of 10⁻⁴ Å about the initial geometry gives a second estimate of the projected force. The absolute differences were 3.27 × 10⁻¹¹ eV/Å at epoch 16 and 4.35 × 10⁻¹¹ eV/Å at epoch 48.

The [figure](assets/generated/cluster-selection.png) can also be drawn from the numerical record alone.

```bash
python3 docs/assets/scripts/measure_cluster.py \
  --record docs/assets/generated/cluster-selection.json \
  --out-dir build/cluster-selection
```

## GUI workflow

```bash
python3 E3_miu_GNN.py gui
```

After selecting an archive in PyQt6, let the interface scan periodicity and active labels before choosing the physical modules. The controls describe their required inputs and solver dependencies. The desktop and command-line interfaces use the same trainer, so their selected architecture, weights and group counts can be compared directly. The [Auto Research workflow](TRAINING_AND_VALIDATION.md#auto-research) retains a candidate for review before **Apply Best** transfers it to the configuration.

The [argon HDF5 calculation](DATASETS.md#validation-commands) supplies an example with a fixed split. Select `argon.h5` and **L1 Base**, then run 50 epochs on the CPU with seed 7. Use eight channels, two interactions, four radial basis functions, a batch size of four and exponential averaging with decay 0.9. Choose **MAE History** under **Live Analysis**.

![Energy and force errors in the desktop display after training a two-interaction model on the argon clusters.](assets/gui/qt-research-studio.png)

*Learning curves for the twelve argon structures.* The training and validation objectives appear at left in the plot area. The right plot divides the mean absolute error (MAE) of each validation observable by its task scale. The colors distinguish the energy per atom from the Cartesian force components.

The force and energy errors reached their minima at epochs 4 and 34, respectively. The combined score selected epoch 34 at 0.05885. The final display gives the score of 0.07447 at epoch 50.

The desktop interface stores preferences in `~/.dual_layer_field_gui.defaults.json`, so export a separate configuration for each calculation. On systems with Tkinter, `gui-tk` opens a second interface that accepts the same `e3mu-gui-config-v6` representation.

## Determinism and graph construction

The training seed affects initialization, subset selection and batch order, while Auto Research records a separate search seed. Explicit canonical partitions follow metadata and remain fixed when the training seed changes. The primary and independent-particle gap classes, charge conditioning and source offsets all depend on which rows enter the training population. Keep the same training population when isolating the effect of initialization across different seeds.

The [nonperiodic graph builder](../kernel/01_foundations/04_graphs.py#L28-L58) tests pair distances directly for at most 512 atoms or when the SciPy spatial tree is unavailable. For larger systems a k-dimensional tree supplies candidate pairs, which a double-precision comparison retains only strictly inside the cut-off. Periodic structures use the [periodic neighbor builder](../kernel/01_foundations/04_graphs.py#L594-L619), which stores the Cartesian lattice shifts along with the directed edge indices.

Record the cell convention, periodic axes, cut-off, graph implementation and cache policy. When comparing two builds, compare edge tuples with their shifts before interpreting a change in the energy derivative. A bond exactly at the cut-off can change membership under a displacement. Record any change in membership across the two finite displacements.

### Counting neighbors and periodic images

The [argon example](DATASETS.md#validation-commands) gives a direct check on the counting convention. Each atom in a four-atom cluster has three neighbors within 5 Å, and the graph stores both directions of every bond. The eight training and two validation structures contribute 120 directed edges, excluding the two test structures from the cache.

Run this calculation after writing `build/cluster-example/argon.h5`. To examine a different canonical archive, set `E3MU_AUDIT_FILE` to its path before running the same command.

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

The argon run gives 10 structures, 40 atoms and zero shifts. The [host memory experiment](TRAINING_AND_VALIDATION.md#host-storage-and-topology-reuse) uses 4,971 training and validation structures containing 332,336 atoms. A total of 5,542,544 of the 13,495,436 directed edges connect atoms in different periodic images. Counting each distinct nonzero shift once per structure reduces the number of stored shift vectors to 78,758.

## Apple backends and precision

The derivative checks use double precision on the CPU, whereas PyTorch MPS executes the training examples in single precision. Figure 4 traces both the PyTorch calculation and the Apple MLX path back to their common weights. The forward comparison tests the observables at fixed parameters. The reverse comparison measures how these observables change when the parameters vary.

![The same weights and structures enter two execution paths. Solid arrows link forward operations and dashed arrows return gradients.](assets/proposal/mlx-metal-dual-backend.png)

*Figure 4. Matched calculations in PyTorch and Apple MLX.* The lower path returns a vector–Jacobian product (VJP) to the optimizer. Each pair of outputs or parameter gradients has its own comparison.

Fitting to forces requires mixed energy derivatives in the position and parameter coordinates. The [backend guide](MLX_BACKEND_AND_PARITY.md) defines the tensor normalization. The largest [single-precision discrepancy](TRAINING_AND_VALIDATION.md#agreement-between-pytorch-and-mlx) for the coupled model was 2.51 × 10⁻⁶ in the forward outputs and 2.34 × 10⁻³ in the parameter gradients.

On MPS the [charge solve](../kernel/11_energy/03_electrostatics.py#L593-L642) separates the required total charge from the neutral fluctuations. A Helmert basis spans the neutral subspace in which a Cholesky factorization solves the stabilized positive-definite system. Depending on the electrostatic kernel, the shift uses a lower bound from the atomic hardness or a [smooth bound on the projected spectrum](../kernel/11_energy/03_electrostatics.py#L3-L39). The residual measures stationarity in the shifted system.

The [molecular D4 calculation](../kernel/11_energy/06_dispersion.py#L206-L221) transfers its inputs to the CPU on MPS because the reference tables use double precision. The transfer preserves the differentiation path, while the periodic two-body calculation uses a separate implementation. The transfer time covers this operation. Global fallback can move additional operations to the CPU.

For workloads with force or Born effective charge supervision, retain edge counts with memory measurements. The [memory comparison](TRAINING_AND_VALIDATION.md#memory-behavior) separates process residency, active tensors, driver allocation and reclaimable cache. Numerical tolerances and archived versions allow comparisons across devices whose reduction orders differ.

## Checkpoints and artifacts

A native checkpoint stores the model configuration, element table, atomic energy references and state dictionaries. The current training path adds [selection metadata](../kernel/15_execution/03_training_loop.py#L3685-L3737), effective loss weights, active modules, split summaries and numerical recoveries. The input configuration and the list of group identifiers specify the membership of each partition.

The [native loader](../kernel/11_energy/08_field_model.py#L134-L167) attempts a weights-only load, while the [warm-start path](../kernel/11_energy/09_checkpoints.py#L267-L269) also allows legacy full-object loading. Use checkpoints from a trusted source and verify their digests before a warm start. For an older model that lacks the orbital head, retain its original settings to reproduce the original outputs. Enabling a new readout initializes its additional parameters and requires paired training labels.

The [epoch directory](TRAINING_AND_VALIDATION.md#live-artifacts) holds metric histories, solver diagnostics, memory observations, optional plots and per-epoch states. Keep the history with the model so the selection score can be recomputed at each epoch. The [SevenNet TorchScript export](../kernel/12_mlx/11_torchscript.py#L320) carries the short-range ground potential, whereas coupled electrical and magnetic calculations require the native model and its physical modules.

## Calculations behind the figures

The [generator](assets/scripts/generate_kernel_figures.py) computes the quantities in Table 6 and plots them in the output directory. The [numerical results](assets/generated/figure_provenance.json) include the seeds and measured values before rounding. On a machine with MLX, the first figure includes comparisons of forward outputs and parameter gradients.

```bash
export MLX_ENABLE_TF32=0
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py \
  --out-dir build/verification-figures
```

| Figure | Calculation and source |
| --- | --- |
| [Physical tests](assets/generated/physics-self-tests.png) | `run_physics_self_tests` at seed 7, a charged 2 × 2 replica, sheet stress, inversion, static permutation symmetry, optical closure and backend comparisons |
| [Optical response](assets/generated/optical-causal-kernel-and-dyson.png) | The threshold, causal interband kernel, oscillator factor, material screening and sub-gap absorption penalty |
| [Second-harmonic generation](assets/generated/shg-bond-and-sectors.png) | Bond response in 2H and 1T sheets, frequency products, tensor projections and the static limit |
| [Energy references](assets/generated/multisource-alignment-and-charge.png) | `_solve_reference_offset_table` on synthetic sources, a charge-conditioned supercell and the derivatives of transformed labels |
| [Mechanical response](assets/generated/dimensional-mechanics-and-calibration.png) | Vacuum heights from 12 to 32 Å, Mandel stiffness eigenvalues and a training-set metal threshold |
| [Source and modules](assets/generated/kernel-architecture-scale.png) | Source counts in 17 topics and the execution dependencies of 11 registered modules |

*Table 6. Numerical and structural figures from the kernel generator.* The [angle sweep](#bond-angle-at-fixed-edge-lengths), [radial deformation](#validation-and-radial-forces-in-an-argon-cluster), [reciprocity test](#full-matrices-and-perturbation-size), [chain calculation](#electronic-and-acoustic-dispersion-in-a-chain), [internal relaxation](#internal-relaxation-of-a-harmonic-sheet), [water pairs](#finite-field-response-of-periodic-water) and [coverage analysis](#structure-counts-and-label-coverage) each use a dedicated calculation.

The [source index](../kernel/README.md) gives the line ranges for the architecture count. Its second panel reads the [execution plan](../kernel/04_geometry/03_registry.py#L245) and its conditional ordering rules directly from the model. The extra row for induced dipoles belongs to the static response interface. The optional `--baseline` argument supplies a comparison source with the matching section markers.

The numerical record links each panel to its generating functions and counts the paired backend measurements. The option `--reuse-mlx-parity` reads those measurements from the output directory when regenerating a plot.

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

## Structure counts and label coverage

The [coverage figure](DATASETS.md#observations-by-target) uses the four canonical Neo collections from the July 2026 release. The [plotting program](assets/scripts/plot_neo_coverage.py) reads the number of structures and the observed count for each label from the published tables.

```bash
repo="https://huggingface.co/datasets/FonaTech/E3-miu-GNN"
rev="d1390bb8f484a4d1dee6ff1d6a762813c1e8548d"
mkdir -p build/verification-figures
curl --fail --location "$repo/resolve/$rev/RELEASE_MANIFEST.json" -o build/RELEASE_MANIFEST.json
curl --fail --location "$repo/resolve/$rev/viewer/label_coverage.parquet" -o build/label_coverage.parquet
python3 docs/assets/scripts/plot_neo_coverage.py \
  --manifest build/RELEASE_MANIFEST.json --coverage build/label_coverage.parquet \
  --output build/verification-figures/dataset-tiers.png
```

The [release manifest](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/RELEASE_MANIFEST.json) and [coverage table](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/label_coverage.parquet) supply the counts directly. Each fraction uses the number of structures in the corresponding canonical file.

For a target t and a collection of N structures, the plotted fraction is the sum of its structure masks divided by N. A crystal with a Born tensor for every atom contributes one observation to this count. A componentwise error calculation gives that same crystal a contribution for every observed tensor entry.

For example, the 662 structures with Born effective charges in Standard represent 1.43% of its 46,414 rows. The same count in Large represents 0.108% of 613,267 structures, independent of the number of resolved atomic tensors in each structure. The [coverage table](DATASETS.md#observations-by-target) gives the unrounded integer counts behind the figure.

## Dataset release reproducibility

Define each training population by its source, physical parents and sample identifiers. After filtering or merging groups, retain the selection code, its seed and the mapping from samples to parents. Recompute label coverage separately for training, validation and testing. The [dataset notice](../NOTICE.md#dataset-boundary) and [source attribution ledger](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/main/LICENSES_AND_ATTRIBUTION.md) give the terms for the constituent collections.

## Publication checklist

The denominator of an error depends on the measurement. A mean over force components gives more weight to large structures than an equal average of the errors per structure. Recording the active masks and both population counts makes the weighting explicit.

| Record | Contents |
| --- | --- |
| Software | Revision, local changes, source digest, environment, execution device, thread counts and precision controls |
| Physics tests | Quick report, full regression report, data groups, derivative steps and physical units |
| Dataset | Source references, schema, parent mapping, fixed splits, masks and element coverage |
| Model | Initial checkpoint, configured and effective weights, active sockets, seed, energy zeros, charge convention and calibration |
| Selection | Epoch, target scope, each normalized contribution, validation counts and reasons for any exclusions |
| Held-out evaluation | Raw errors, units, aggregation per component or per structure, baselines and observed counts |
| Solver diagnostics | Charge and polarization residuals, stability shifts, modulation residuals and paired reference states |
| Performance | Batch and edge counts, preparation time, cache state, peak and post-cleanup memory, device and timing protocol |

*Table 7. Records for reproducing a reported calculation.* The selection and observation masks specify the population behind each reported error.

For electronic operators, the orbital gauge fixes the sign and phase convention of the matrix elements. The paired masks identify which matrices share that convention. For a force or response derivative, the observation mask specifies the geometries at which the derivative enters the loss directly.

The [citation metadata](../CITATION.cff) identify **Yufeng Zhan and Guohua Hu** as the software authors. The [project license](../LICENSE) and [notice](../NOTICE.md) specify the conditions for use, attribution and distribution. The [license history](licensing/README.md) preserves the earlier MIT grant, and the [licensing rationale](LICENSE_RATIONALE.md) describes the terms for the graphical interface.
