# Model cards for the two base potentials

Both checkpoints predict scalar energies as functions of the atomic species, positions, and periodic images in the graph. The calculator automatically selects `ground_only` and differentiates this energy to obtain the atomic forces and the response to an imposed strain. The [electric and magnetic benchmarks](../docs/BENCHMARKS.md) use separate fits to dipole increments and spin torques.

## Checkpoint records

**Table 1. Architecture and training records.** The identifiers follow the filenames. Each model uses three interaction blocks, 24 channels, eight Gaussian radial functions and a 5 Å cutoff. The [inspection record](../docs/assets/experiments/base-models.json) includes both element lists and the parameters saved at selection.

| Property | [0.1428](base%20model%20with%20E-MAE%200.1428eV_atoms.pt) | [0.43](base%20model%20with%20E-MAE%200.43eV_atoms.pt) |
| --- | --- | --- |
| Elements in the input table | 89 | 85 |
| Parameters in the loaded model | 171,017 | 170,921 |
| Precision and neighbor rule | Single precision, revision 1 | Single precision, revision 1 |
| Training collection | Archive identity absent from checkpoint | Metadata split matches [Neo Standard](../docs/DATASETS.md#sampling-and-split-counts) in size |
| Training / validation / test structures | Partition absent from checkpoint | 37,192 / 4,541 / 4,681 |
| Training / validation groups | Group IDs absent from checkpoint | 22,735 / 2,821 with zero overlap |
| Selection | No validation record in file | Epoch 10, normalized score 0.289676 |
| Stored loss coefficients | No loss record in file | Energy 3.17636, forces 99.5973 |
| Example | [Fixed-cell relaxation](../examples/relax_cu4.py) | [Python prediction](../docs/API.md#prediction-api) |

The 0.43 checkpoint records the partition sizes and selection score but contains no identifiers for the individual training structures. For a common evaluation, both potentials use the same cells and reference energies from an independently specified archive.

## Energies and forces in crystalline environments

The [comparison script](../tools/benchmarks/base_models.py) selects every validation cell from the two Materials Project trajectory (MPtrj) sources in Neo Tiny. Both models cover all the elements in this set of 232 cells, each drawn from a separate group. The Tiny split keeps these groups disjoint from its training partition. The original checkpoints supply too little information to test overlap with their own training sets.

**Table 2. Validation errors for two base potentials on 9,226 atoms.** Each cell has equal weight in the mean absolute error (MAE) and signed bias of the energy per atom. The bias measures prediction minus reference at the energy zero of the source. Force MAE and root mean square error (RMSE) weight all 27,678 Cartesian components equally.

| Model | MPtrj subset | Cells | Energy MAE (eV/atom) | Energy bias (eV/atom) | Force MAE (eV/Å) | Force RMSE (eV/Å) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.1428 | Static | 120 | 0.54785 | +0.48800 | 0.22314 | 0.54885 |
| 0.1428 | Magnetic | 112 | 0.69053 | +0.59099 | 0.25175 | 0.61270 |
| 0.1428 | Combined | 232 | 0.61673 | +0.53772 | 0.23740 | 0.58155 |
| 0.43 | Static | 120 | 0.39647 | +0.08700 | 0.15594 | 0.35733 |
| 0.43 | Magnetic | 112 | 0.42774 | +0.00194 | 0.13185 | 0.75375 |
| 0.43 | Combined | 232 | 0.41157 | +0.04594 | 0.14393 | 0.58923 |

The 0.1428 potential places the mean energy above the reference by about half an electronvolt per atom in each population. A constant shift of the atomic energy reference changes this bias while leaving all force components unchanged.

The 0.43 potential reduces the pooled force MAE by 0.09346 eV/Å, yet the RMSE favors the 0.1428 potential.

The difference in squared error is concentrated in two cells in the magnetic subset. Both structures have reference force components above 10 eV/Å in magnitude. The largest absolute component reaches 40.56 eV/Å in `mp-804970` and 27.22 eV/Å in `mp-890597`. Together these cells contribute [78.26% of the squared force error](../docs/assets/experiments/base-models.json) for the 0.43 potential and 2.99% for the 0.1428 potential.

## A neighbor shell at the cutoff

In face-centered cubic copper the fourth shell lies at $`\sqrt{2}a`$, where $`a`$ is the conventional lattice parameter. At a cutoff of 5 Å the shell crosses the interaction boundary at $`a=5/\sqrt{2}`$ Å. The number of directed neighbors per site drops from 54 to 42. Revision 1 divides the sum of messages by this integer count, so departing neighbors can rescale the contribution of bonds that remain inside the cutoff.

The [shell scan](../docs/assets/experiments/base-models.json) evaluates the same cubic cell 0.0001 Å on either side of this boundary. The energy per atom changes by −0.31202 eV for the 0.1428 potential and +0.03561 eV for the 0.43 potential. When a cell changes shape during dynamics, a shell crossing can therefore change its energy abruptly. For the [relaxation example](../docs/assets/generated/cu-relaxation.json), the fixed lattice parameter of 3.61 Å keeps the fourth shell outside the cutoff. After six steps the maximum atomic force reaches 0.0867 meV/Å.

In the current [interaction block](../kernel/03_backbone/05_interaction.py), smooth neighbor weights give the normalization a common limit on both sides of a shell crossing. The loader preserves the original normalization when reconstructing either of the base potentials from its archived parameters.

## Reproduction

Use the [Neo Tiny archive](../docs/REPRODUCIBILITY.md#neo-tiny) with a CPU installation of PyTorch. The comparison records the model and data digests, the selected row indices as a digest, and each source distribution.

```bash
python examples/relax_cu4.py
python tools/benchmarks/base_models.py "$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5" \
  --out build/base-models.json
```
