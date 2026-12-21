# Reproducing the calculations

**Yufeng Zhan and Guohua Hu**

The [numerical tests](../IMPLEMENTATION_STATUS.md) examine how atomic features transform and how forces, fields and optical response follow from the model. The examples below use small, specified geometries. The [checkpoint example](../coupling/README.md) evaluates a separate copper cluster with fitted parameters.

## Environment

The December 2026 calculations ran on an Apple M5 Max with 128 GiB of unified memory under macOS 26.4.1. The environment used Python 3.10.20, PyTorch 2.10.0, PyTorch Geometric 2.7.0, NumPy 1.26.4, SciPy 1.15.3 and the Atomic Simulation Environment (ASE) 3.28.0. The Apple MLX comparison used MLX 0.32.4 and the matching Metal package.

Run the commands from the repository root in a Python environment with the [project dependencies](../pyproject.toml). The `all` extra includes pytest and the data, physics, phonon and graphical packages.

```bash
python3 -m pip install -e ".[all]"
python3 tools/split_kernel.py --check
```

The second command compares each file in the [source map](SOURCE_MAP.md) with the corresponding section of [E3_miu_GNN.py](../E3_miu_GNN.py). It also checks that joining the sections in order recovers the entire source file.

On Apple silicon, install MLX separately for the [backend comparison](MLX_BACKEND_AND_PARITY.md). Set the matrix multiplication precision before starting the Python process.

```bash
python3 -m pip install "mlx==0.32.4"
export MLX_ENABLE_TF32=0
```

## Symmetry and derivatives

```bash
python3 E3_miu_GNN.py self-test --quick --seed 7 --output symmetry.json
python3 -m pytest -q -s tests/test_euclidean_symmetry.py
```

The [first calculation](../kernel/15_execution/06_self_tests.py) rotates and reflects a neutral iron pair in an electric field. It compares the force with a central energy difference at displacements of ±10⁻⁵ Å. A periodic cell gives a separate comparison of normal stress at longitudinal strains of ±2 × 10⁻⁵.

The [second calculation](../tests/test_euclidean_symmetry.py) follows the hidden tensors across a periodic boundary. The graph includes a lattice shift along the first cell vector. The test transforms the cell along with the positions and reconstructs Cartesian tensors from the symmetric traceless basis. An independent cluster calculation checks the force, dipole, polarizability, charge, energy and magnetic field.

## Bond angle at fixed edge lengths

The central site lies at the origin and its two identical neighbours lie 3 Å away. The first neighbour is on the positive $`x`$ axis. The second is on the positive $`y`$ axis or the negative $`x`$ axis. The distance between the outer sites is $`3\sqrt 2`$ or $`6`$ Å, beyond the 4 Å cutoff in both cases.

The CPU calculation uses double precision, PyTorch seed 37, two species, eight channels, five radial functions and two interactions. The model retains its initial weights. After the first interaction the polar norm at the centre is 0.01653 for the right angle and zero for the straight chain. The largest absolute difference between central scalar features after the second interaction is $`1.85\times10^{-5}`$ in model units.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_bond_angle_at_fixed_distances
```

## Spin and displacement reciprocity

The neutral cluster contains four iron sites in a nonperiodic cell of side 20 Å. The electric field is (0.01, −0.02, 0.005) V Å⁻¹. The table gives the Cartesian position and dimensionless spin of each site in the order used in the test.

| Site | Position (Å) | Spin |
| ---: | --- | --- |
| 1 | (0, 0, 0) | (0, 0, 1) |
| 2 | (2, 0.2, 0.1) | (0.3, 0, −0.9) |
| 3 | (0.3, 1.8, −0.5) | (−0.5, 0.8, 0.2) |
| 4 | (−0.1, 0.7, 2.1) | (0.1, 0.8, 0.3) |

The [cluster fixture](../tests/test_euclidean_symmetry.py) sets the PyTorch seed to 37 and uses double precision on the CPU. The model has eight channels, four radial functions, a 5 Å cutoff and two interaction blocks. It solves for site charges and applies two feedback updates. Fixed nonzero output weights activate exchange, single-ion anisotropy and the Dzyaloshinskii–Moriya interaction.

The first calculation uses the [initial zero weights](../kernel/11_energy/10_coupled_model.py#L26-L30) on the two spin inputs to feature modulation. This retains charge and potential feedback together with the explicit spin energy. The second calculation changes only the column multiplying the neighbouring spin alignment. The 24 weights in that column are equally spaced from −0.08 to 0.08 in each of the two interaction blocks.

The first perturbation changes only the second spin's $`y`$ component by $`\pm h_S`$, with $`h_S=10^{-5}`$. The second moves only the first atom along $`x`$ by $`\pm h_r`$, with $`h_r=10^{-5}`$ Å. Each perturbed geometry or spin state gives a fresh solution for the coupled system.

```math
\frac{F_{1x}(S_{2y}+h_S)-F_{1x}(S_{2y}-h_S)}{2h_S}
\quad\text{and}\quad
\frac{H^{\rm eff}_{2y}(r_{1x}+h_r)-H^{\rm eff}_{2y}(r_{1x}-h_r)}{2h_r}
```

Both quotients estimate the negative mixed derivative of the common energy. The first probes a force through a spin variation. The second probes a magnetic field through a displacement. To print both values and their absolute difference, run

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_mixed_spin_displacement_response
```

## Spin reversal at fixed geometry

The [control calculation](COUPLING.md#isolating-the-effect-of-spin-alignment) reverses all three components of the second spin at fixed positions and applied field. It compares the initial and nonzero alignment weights defined above. The final transformation reverses all four spins together and checks the sign of the effective magnetic field.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py::test_spin_alignment_redistributes_charge
```

## Regression suite and data flow

```bash
python3 tests/test_kernel_regression.py --list
python3 tests/test_kernel_regression.py --pipeline --output regression.json
```

The [program](../tests/test_kernel_regression.py) constructs temporary data for its pipeline tests. The JSON report pairs each entry in `checks` with a bound in `thresholds` and a Boolean result in `passed`. The `lower_bound_checks` list identifies quantities that must exceed a minimum. The `data_pipeline` section includes predictions from matching HDF5 and extended XYZ inputs.

Running `python3 -m pytest -q` invokes the full regression calculation through [test_release.py](../tests/test_release.py) and adds the tensor and reciprocity tests. To reproduce a training result, retain the checkpoint, dataset version, parent groups, split indices and fitted calibration parameters. The [training guide](TRAINING_AND_VALIDATION.md) describes how to evaluate that model on held-out structures.

## Calculations behind the figures

```bash
python3 docs/assets/scripts/generate_kernel_figures.py \
  --kernel E3_miu_GNN.py \
  --out-dir build/verification-figures
```

The [generator](assets/scripts/generate_kernel_figures.py) writes six figures and a JSON record. The [published record](assets/generated/figure_provenance.json) contains the source digests and the measured values before rounding. On a machine with MLX, the first figure includes comparisons of both forward outputs and parameter gradients.

| Figure | Calculation |
| --- | --- |
| [Physical tests](assets/generated/physics-self-tests.png) | Rigid motions, time reversal, charge conservation, derivatives, optical limits and backend comparisons |
| [Optical response](assets/generated/optical-causal-kernel-and-dyson.png) | Interband threshold, continuum absorption and local-field screening |
| [Second-harmonic generation](assets/generated/shg-bond-and-sectors.png) | Centrosymmetric and noncentrosymmetric sheets, tensor projections and the static limit |
| [Energy references](assets/generated/multisource-alignment-and-charge.png) | Synthetic source shifts, a charged supercell and transformed loss scales |
| [Mechanical response](assets/generated/dimensional-mechanics-and-calibration.png) | Vacuum spacing, stiffness eigenvalues and a training-set classification threshold |
| [Source and modules](assets/generated/kernel-architecture-scale.png) | Source lines in each of the seventeen topics and the dependencies of the eleven registered modules |

The [source index](../kernel/README.md) gives the original line ranges for the first panel of the last figure. The second panel reads the [execution plan](../kernel/04_geometry/03_registry.py#L245) and its conditional ordering rules directly from the model. The extra row for induced dipoles belongs to the static response interface.

## Structure counts and label coverage

The [coverage figure](DATASETS.md#observations-by-target) uses the four canonical Neo collections from the July 2026 release. The [plotting program](assets/scripts/plot_neo_coverage.py) checks the label table against the manifest digest. It also matches the source checksum for each collection before computing the percentages.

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
