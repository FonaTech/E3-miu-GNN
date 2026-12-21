# Training and evaluating E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

A force constrains how the energy changes under a displacement. A spectrum constrains the time-dependent response to a field. The trainer lets these measurements update different parts of the same model. The training mode selects the parameters that can change, and the target masks select the observations that contribute to each loss.

## A complete calculation on a small dataset

This example creates twelve isolated four-atom clusters, fits a model and evaluates two held-out structures. A Lennard–Jones potential supplies all energies and forces. Its well depth is 0.01 eV, its length parameter is 3.4 Å and the cutoff is 5 Å. These parameters define a synthetic numerical exercise.

Run the following Python code from the repository root after [installation](../README.md#installation-and-first-calculation). The random displacements define independent samples of the same local distortion problem. Each frame carries an explicit partition and group identifier.

```python
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import write

out = Path("build/cluster-example")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
frames = []
for i in range(12):
    sites = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]) * 2.7
    atoms = Atoms("Ar4", positions=sites + rng.normal(0, 0.09, sites.shape))
    atoms.info["group_id"] = f"cluster-{i}"
    atoms.info["split"] = "train" if i < 8 else "val" if i < 10 else "test"
    atoms.calc = LennardJones(epsilon=0.01, sigma=3.4, rc=5.0)
    atoms.get_potential_energy()
    atoms.get_forces()
    frames.append(atoms)
write(out / "clusters.extxyz", frames)
```

The following commands fit the ground-state model on eight structures. Two validation structures determine which checkpoint to retain. The last command reads the remaining two structures from the test partition.

```bash
run=build/cluster-example
python3 E3_miu_GNN.py train --mode base --dataset "$run/clusters.extxyz" \
  --out-ckpt "$run/model.pt" --device cpu --seed 7 --epochs 50 --ema-decay 0.9 \
  --channels 8 --interactions 2 --radial-basis 4 --batch-size 4 \
  --no-epoch-plots --no-sevennet
python3 E3_miu_GNN.py evaluate "$run/model.pt" "$run/clusters.extxyz" \
  --device cpu --mode base --split test --output "$run/test.json"
```

The evaluation file `build/cluster-example/test.json` reports two structures and eight atoms. Its `metrics` section separates total energy in eV, energy per atom in eV and force components in eV Å⁻¹. The [training log](../kernel/15_execution/03_training_loop.py) records the group split and the quantities used for model selection.

## Choosing a training mode

The `train` command accepts three modes. With `--base-ckpt`, the trainer transfers compatible parameters from a saved checkpoint and initializes the optimizer for the new fit.

| Mode | Parameters updated | Typical observations |
| --- | --- | --- |
| `base` | Ground-state representation and its active readouts | Energy, force, stress, sheet stiffness and binding energy |
| `response` | Active response and interaction modules with ground-state parameters held fixed | Charge, dipole, spin, dielectric and optical response |
| `joint` | Both branches, subject to the chosen initial freeze interval | Combined mechanical and response data |

For a response fit, pass the trained ground-state checkpoint to `--base-ckpt`. When this argument is absent, the response fit holds a newly initialized ground branch fixed. In joint training the default ground learning rate is 0.1 times the main learning rate. The factor `joint_pes_anchor_multiplier=2.5` scales the configured weights on energy, forces and bulk, sheet and wire stresses.

The graphical interface's `full_chain` workflow runs the stages in order. The [sheet training adapter](../kernel/17_interfaces/03_sheet_training.py) maps the older `train-2d` choices `pretrain` and `ground` to `base`. The [API reference](API.md) lists the model and training settings, including the differences between the default angular channels and the sheet preset.

## Sources and target coverage

The [group split](../kernel/02_archives/07_model_selection.py) keeps related structures together. For a trajectory, assign the same group to frames of the same physical parent. For screening by structure type, the sheet reader can reserve an entire prototype for evaluation. Check the train, validation and test group lists before fitting source references.

The [calibration procedure](MULTISOURCE_AND_CALIBRATION.md) fits the energy zero of each reference and selects a decision threshold for zero-gap structures. A training set containing only one gap class supplies no contrast for the classifier. In that case the trainer sets its classification weight to zero and retains applicable energy-gap losses.

The [batch sampler](../kernel/15_execution/02_sampling.py) distributes sparsely labelled structures across batches. Force weighting is a separate option. During a joint fit, inspect the number of observed components for each target together with the mean error. Two datasets can have the same number of structures and very different coverage of atomic forces or electric response.

## How the trainer selects a checkpoint

The [selection routine](../kernel/13_training/01_configuration.py#L558) averages a set of dimensionless error terms. For an ordinary mean absolute error (MAE), the contribution is the error divided by a fixed scale. For a set $`\mathcal T`$ of such terms the score is

```math
S_{\mathrm{val}}
=\frac{1}{\lvert\mathcal T\rvert}
\sum_{t\in\mathcal T}\frac{\mathrm{MAE}_t}{s_t}.
```

The fitting weights affect the parameter updates. The selection score uses the [reference scales](../kernel/13_training/01_configuration.py#L290) for each observable. The default `validation_task_scope="observed"` includes eligible observed targets. The `supervised` scope restricts the comparison to tasks selected for training.

| Observable | Reference scale | Unit |
| --- | ---: | --- |
| Energy per atom | 0.05 | eV per atom |
| Force component | 0.05 | eV Å⁻¹ |
| Bulk, sheet and wire stress | 0.10 each | eV Å⁻³, N m⁻¹ and eV Å⁻¹ respectively |
| Sheet stiffness | 5.0 | N m⁻¹ |
| Areal binding energy | 5.0 | meV Å⁻² |
| Dipole and polarizability | 1.0 each | e Å and Å³ respectively |
| Atomic charge and Born effective charge | 0.10 each | Elementary charge |
| Effective magnetic field | 0.01 | eV per unit spin |
| Electronic band energy | 0.05 | eV |
| Real-space Hamiltonian entry | 0.02 | eV |
| Electron–phonon coupling magnitude | 5.0 | meV |
| Phonon energy | 2.0 | meV |

Some spectra have separate robust selection terms. When present, each replaces the corresponding raw MAE in the average. The trainer handles errors of different periodic ranks in their own units. Each epoch records the actual `selection_terms` used for checkpoint selection and early stopping.

## Earlier calculations with reference data

The [archived training report](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/TRAINING_AND_VALIDATION.md#L266-L277) gives the following held-out errors for short fits. The first experiment measured molecular properties. The periodic experiments measured Born effective charges and dipoles.

| Reference set | Held-out sample | Epochs | Reported mean absolute errors |
| --- | --- | ---: | --- |
| QM7-X | 8 test molecules | 12 | Energy 1.907 eV per molecule, dipole 0.1313 e Å per component, polarizability 0.7217 Å³ per component, charge 0.0949 e per atom and atomic polarizability 0.3089 Å³ per component |
| Born effective charges | 4 validation cells, 768 atoms | 2 | 0.2156 e per component |
| Self-consistent field neural network data | 4 validation cells, 768 atoms | 20 | Dipole 2.435 e Å per component. The zero prediction gave 2.972 e Å per component. |

The molecular fit used zero weights on forces and dispersion coefficients. Its charge-equilibration solve applied a mean stability shift of 14.39 eV on the test set. Retain this shift alongside the charge error when comparing fits.

![Process memory and Metal Performance Shaders allocations over five epochs.](assets/generated/memory-profile.png)

*Memory use during force and response fitting.* The [five-epoch run](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/TRAINING_AND_VALIDATION.md#L342-L345) used Apple Metal Performance Shaders (MPS) with energy, force, dipole and polarizability targets. Resident process memory increased by 16.3 MiB between epochs one and five. Active MPS tensor allocation after cleanup stayed near 30.8 MiB.

The [reproducibility guide](REPRODUCIBILITY.md) gives the current symmetry and derivative tests. The [backend comparison](MLX_BACKEND_AND_PARITY.md) evaluates identical parameters in PyTorch and MLX.
