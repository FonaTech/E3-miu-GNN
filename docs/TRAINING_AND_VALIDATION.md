# Training and evaluating E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

Forces constrain the slope of the energy surface, while optical spectra constrain the response to a time-dependent field. When the same structure provides both measurements, each can shape the atomic features learned during training. The training mode selects which parameters can change, and the masks identify which observations enter the objective.

## Training contract

The trainer reads a single [canonical HDF5 file](DATASETS.md#canonical-ragged-hdf5), a [composite archive](DATASETS.md#composite-packed-tiers) or extended XYZ (extXYZ) structures. Hierarchical Data Format version 5 (HDF5) stores the physical groups, partitions, units and target masks alongside the structures. A composite archive carries its response records at the root and its selected Open Materials 2024 (OMat24) records under `sources/omat24/packed/`. The trainer streams both sets from the same file. Molecular calculations can also use a pair of extXYZ files for static and response data.

```mermaid
flowchart LR
  A["Structures and masks"] --> B["Neighbor graphs"]
  B --> C["Shared atomic features"]
  C --> D["Energy and response"]
  D --> E["Observed residuals"]
  E --> F["Gradient checks and update"]
  F --> G["Validation on fixed groups"]
  G --> H["Selected checkpoint"]
```

Partition the data by physical parent before fitting elemental energies, source corrections or classification thresholds. These quantities depend on the training rows and remain fixed when the model predicts the validation structures. A separate test partition measures the selected model after the choices of data, architecture and training schedule are complete.

## A complete calculation on a small dataset

The calculation below creates twelve isolated four-atom clusters and fits the energies and forces supplied by a Lennard–Jones potential. A well depth of 0.01 eV, a length parameter of 3.4 Å and a cut-off of 5 Å define the synthetic interaction.

After [installation](../README.md#installation-and-first-calculation), run the following code from the repository root to generate independent distortions of a single tetrahedron. Each frame carries an explicit partition and a unique group identifier for this interpolation experiment.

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

The trainer fits the ground-state model on eight structures and uses two more to select the checkpoint. The evaluation command reads the remaining two structures from the test partition.

```bash
run="$PWD/build/cluster-example"
python3 E3_miu_GNN.py train --mode base --dataset "$run/clusters.extxyz" \
  --out-ckpt "$run/model.pt" --device cpu --seed 7 --epochs 50 --ema-decay 0.9 \
  --channels 8 --interactions 2 --radial-basis 4 --batch-size 4 \
  --no-epoch-plots --no-sevennet
python3 E3_miu_GNN.py evaluate "$run/model.pt" "$run/clusters.extxyz" \
  --device cpu --mode base --split test --output "$run/test.json"
```

The file `build/cluster-example/test.json` contains mean absolute errors (MAEs) and root mean square errors (RMSEs) for two structures and eight atoms. Each per-atom energy error divides the cluster energy residual by four, and each atomic force contributes three Cartesian components.

| Observable | Components | Measured MAE | Measured RMSE |
| --- | ---: | ---: | ---: |
| Total energy (eV) | 2 | 0.002910 | 0.003631 |
| Energy per atom (eV) | 2 | 0.000728 | 0.000908 |
| Force (eV Å⁻¹) | 24 | 0.01352 | 0.01668 |

*Table 1. Held-out errors for the argon clusters.* MAE and RMSE denote mean absolute error and root mean square error. Each energy residual has one value per cluster.

The single-precision fit used 18 CPU threads and selected [epoch 48](#the-energy-minimum-and-the-radial-force) of 50. Across the 24 test components the mean absolute reference force was 0.01406 eV Å⁻¹.

### Sparse response labels on the same structures

Run the [HDF5 example](DATASETS.md#validation-commands) to write `argon.h5` from the same frames with their original partitions. The next calculation adds synthetic charges to a copy of that file and retains a dipole for every other frame. This controlled omission makes the effect of an observation mask visible in the final component counts.

For each atom, take its distance from the cluster center and subtract the mean distance in that frame. A coefficient of 0.10 e Å⁻¹ converts the difference into charge. These charges sum to zero, so the associated dipole is independent of the origin. The assigned charges serve as auxiliary labels while the Lennard–Jones potential continues to supply the reference energies and forces.

```python
from pathlib import Path
import h5py
import numpy as np

run = Path("build/cluster-example")
with h5py.File(run / "argon.h5", "r") as src, h5py.File(run / "response.h5", "x") as dst:
    for key in src:
        src.copy(key, dst)
    dst.attrs.update(src.attrs)
    r = dst["structures/positions"][:].reshape(-1, 4, 3)
    x = r - r.mean(axis=1, keepdims=True)
    d = np.linalg.norm(x, axis=2)
    q = 0.10 * (d - d.mean(axis=1, keepdims=True))
    mu = np.einsum("ni,nij->nj", q, x)
    active = np.arange(len(q)) % 2 == 0
    dst["labels/charges"] = q.ravel()
    dst["masks/charges"] = np.ones(len(q), dtype=bool)
    dst["labels/dipole"] = np.where(active[:, None], mu, 0.0)
    dst["masks/dipole"] = active
    dst["metadata/method_id"][:] = ["LJ+synthetic-charge"] * len(q)
```

The response stage enables charge equilibration (QEq) and holds the ground branch fixed. The joint stage adds energy and force losses while retaining both electrical targets. The two fits share a graph cache because the selected geometries and cut-off remain fixed between stages. The output paths are absolute so the saved files stay together when the working directory changes.

```bash
run="$PWD/build/cluster-example"
export E3MU_GRAPH_CACHE_DIR="$run/graphs"
python3 E3_miu_GNN.py train --mode response --base-ckpt "$run/model.pt" \
  --dataset "$run/response.h5" --out-ckpt "$run/response.pt" \
  --channels 8 --interactions 2 --radial-basis 4 --seed 7 --device cpu \
  --epochs 3 --batch-size 4 --enable-qeq --w-charges 1 --w-dipole 1 \
  --w-energy 0 --w-forces 0 --validation-task-scope supervised \
  --no-epoch-plots --no-sevennet
python3 E3_miu_GNN.py train --mode joint --base-ckpt "$run/response.pt" \
  --dataset "$run/response.h5" --out-ckpt "$run/joint.pt" \
  --channels 8 --interactions 2 --radial-basis 4 --seed 7 --device cpu \
  --epochs 3 --batch-size 4 --enable-qeq --w-charges 1 --w-dipole 1 \
  --w-energy 1 --w-forces 25 --validation-task-scope supervised \
  --no-epoch-plots --no-sevennet
python3 E3_miu_GNN.py evaluate "$run/joint.pt" "$run/response.h5" \
  --device cpu --mode joint --split test --output "$run/joint-test.json"
```

The single-precision CPU run selected the third epoch in each of these short stages. The [validation score](#how-the-trainer-selects-a-checkpoint) covered charges and dipoles in the first stage, then added energy and force in the second. Compare each stage against a baseline with the same targets and masks.

| Joint test observable | Observed components | Measured MAE | Zero prediction MAE |
| --- | ---: | ---: | ---: |
| Force (eV Å⁻¹) | 24 | 0.01352 | 0.01406 |
| Charge (e) | 8 | 0.005129 | 0.005131 |
| Dipole (e Å) | 3 | 0.01741 | 0.01736 |

*Table 2. Electrical and mechanical errors after joint training.* The mean absolute error (MAE) and the zero prediction use identical test masks.

Test frames 10 and 11 both contribute charges, but only frame 10 supplies an observed dipole. The mask on frame 11 excludes the stored zero vector from both the numerator and denominator of the MAE.

The following calculation reads the observed values directly from the archive and checks the counts in `joint-test.json`. Differences between successive `atom_ptr` entries determine how often to repeat each mask, even when the structures have different sizes.

```python
import json
from pathlib import Path
import h5py
import numpy as np

run = Path("build/cluster-example")
metrics = json.loads((run / "joint-test.json").read_text())["metrics"]
with h5py.File(run / "response.h5") as f:
    test = f["metadata/split"].asstr()[:] == "test"
    for key in ("forces", "charges", "dipole"):
        active = test & f["masks/" + key][:]
        if key != "dipole":
            active = np.repeat(active, np.diff(f["structures/atom_ptr"][:]))
        observed = f["labels/" + key][:][active]
        assert observed.size == metrics[key]["components"]
        print(key, observed.size, metrics[key]["mae"], np.abs(observed).mean())
```

## Choosing a training mode

The `train` command accepts three modes, each with its own set of trainable parameters. Passing a trusted checkpoint through `--base-ckpt` transfers matching parameters and starts a fresh optimizer for the next stage. Retain the transfer log to identify the tensors reused in the new fit.

| Mode | Trainable parameters | Typical observations |
| --- | --- | --- |
| `base` | Ground-state representation and its active readouts | Energy, forces, bulk, sheet and wire stresses, stiffness and binding energy |
| `response` | Response and interaction modules above a fixed ground model | Charges, dipole, spin, dielectric response and optical spectra |
| `joint` | Both branches after the chosen initial freeze interval | Combined mechanical and response data |

*Table 3. Trainable parameters at each stage.* The response calculation uses the ground representation at every stage.

A response fit without a base checkpoint holds a newly initialized ground model fixed. For a transfer experiment, use the same element table, cut-off, channel widths and number of interactions as the ground fit. The [checkpoint loader](../kernel/11_energy/09_checkpoints.py) maps compatible elements and reports missing species, skipped tensors and newly initialized modules. A new electronic head can learn from paired electronic labels while retaining the representation of the trained potential.

In joint fitting, the ground learning rate defaults to 0.1 times the main rate. Explicit `lr_ground` and `lr_response` settings override the branch defaults. The parameter `warmup_freeze_epochs` holds the ground branch fixed for an initial interval. The [trainer](../kernel/15_execution/03_training_loop.py#L83) multiplies the energy, force and three stress weights by `joint_pes_anchor_multiplier`, which defaults to 2.5. In the joint example, this multiplier gives effective energy and force weights of 2.5 and 62.5. Checkpoint metadata preserve both the configured and effective values.

The desktop workflow `full_chain` schedules base, response and joint fits in sequence. Further joint stages can increase the response weights gradually. In the [sheet adapter](../kernel/17_interfaces/03_sheet_training.py#L143), `train-2d` maps the older `pretrain` and `ground` choices to `base`. The optical control `w_optical_ipa_pretrain` trains an independent-particle approximation (IPA) against a teacher derived from electronic bands. The [API reference](API.md) gives the available presets and angular channels.

## Sources and target coverage

The [group split](../kernel/02_archives/07_model_selection.py) keeps related structures together when their identifiers reflect the physical parent. Assign consecutive trajectory frames from the same system to a common group. For structural extrapolation, the sheet loader can reserve an entire prototype for evaluation. Compare group overlap, chemical composition and periodicity before contrasting models trained on different collections.

The [calibration procedure](MULTISOURCE_AND_CALIBRATION.md) estimates the energy zero of each reference and sets a metal threshold from training predictions. A set containing a single gap class provides no contrast for classification. The trainer then sets the classification weight to zero and retains applicable gap regression terms. Charge conditioning uses the net charge per atom so that a replicated cell receives the same intensive input.

The [batch sampler](../kernel/15_execution/02_sampling.py) uses the observation masks to distribute structures carrying sparse measurements across the batches of an epoch. A fractional subset can include rare observations even when a uniform draw would omit them. In a composite archive, track how often a response record recurs during a pass over the foundation data. The number of distinct structures and the number of optimization steps measure different aspects of exposure. The setting `balance_force_stress_batches` governs sampling, while `stratify_force_weights` changes the contribution of individual force residuals.

## Architecture and data compatibility

An observed force can depend on charge, spin or dispersion even when those quantities lack direct labels. The desktop interface [scans the dataset](../kernel/16_desktop/03_optical_grid.py#L611) for masks and periodicity and checks the [model configuration](../kernel/16_desktop/01_widgets.py#L282) before training. The table links each observed quantity to the physical inputs needed to evaluate it.

| Mechanism | Required input or dependency | Physical consequence |
| --- | --- | --- |
| Particle mesh Ewald (PME) | Periodic cell, QEq and `torch-pme` | Long-range interactions enter the charge solve |
| D4 dispersion | QEq charges, element parameters and the chosen functional | Charge-dependent dispersion contributes to the energy and its derivatives |
| Induced polarization | Local response and an interaction operator | The induced moments depend on their self-consistent field |
| Dzyaloshinskii–Moriya interaction (DMI) | Spin branch and parity separation | The energy can depend on the relative orientation of noncollinear spins |
| Third-order channels | Parity separation | Directional information propagates through the higher angular sector |
| Feature-wise linear modulation (FiLM) | Parity separation and an active source of conditioning | Electric or spin features can modulate the next atomic update |
| Orbital alignment | Paired matrices and a common basis | Diagonal and off-diagonal errors constrain different parts of the learned operator |

*Table 4. Input dependencies of the physical terms.* Charge equilibration (QEq) distributes the specified total charge over the atoms.

The [D4 implementation](../kernel/11_energy/06_dispersion.py) uses `tad-dftd4` to compute the Axilrod–Teller–Muto contribution for molecular geometries. The periodic path evaluates charge-dependent two-body terms with Becke–Johnson damping and built-in parameters for PBE, PBE0 and B3LYP. The loader preserves the molecular convention of earlier D4 checkpoints. The functional and `d4_periodic_mode` specify the dispersion model.

A mixed Socket-v6 model evaluates its configured Hamiltonian even on a batch containing only mechanical labels. The switch `label_aware_coupling` governs the older dual-layer execution path. An absent spin label removes the supervised spin residual. The energy gradient retains the contributions of the specified spin configuration and the active dispersion model.

## Mask-aware objective

For each target family, compare the prediction and reference using the confidence assigned to each measured component. A missing component receives zero confidence and contributes to neither the residual sum nor its normalization. For ordinary squared errors the [reduction](../kernel/02_archives/08_reductions.py) averages over observed components within each family before applying the task weight.

```math
\begin{aligned}
M_t &= \sum_{k,c}m_{tkc},\\
L_t &= \frac{1}{M_t}
\sum_{k,c}m_{tkc}(\hat y_{tkc}-y_{tkc})^2,\\
L_{\mathrm{data}} &= \sum_{t\in\mathcal A} w_t L_t .
\end{aligned}
```

Here k indexes records or atoms and c indexes components. Each task in the active set has a positive weight, positive observed support and a corresponding model output. A common confidence on a complete vector contributes once per component to the denominator. The energy residual enters per atom, limiting the influence of cell size on the objective.

### Mechanical derivatives and tensor norms

The model obtains forces from negative position derivatives and stresses from strain derivatives of the same energy. Fitting either quantity needs the mixed derivative of the energy in the physical coordinate and the trainable parameters. A batch can also request derivatives for evaluation, even when their training weight vanishes.

The [mechanical loss](../kernel/02_archives/08_reductions.py#L424) uses the root mean square residual r of each force vector or independent stress block. Each block receives a single confidence weight shared by all its components. For a positive crossover δ the scaled Huber penalty has the same small-error curvature as the squared loss.

```math
\rho_\delta(r)=
\begin{cases}
r^2 & r\leq\delta,\\
2\delta r-\delta^2 & r\gt\delta .
\end{cases}
```

The default crossover is 0.05 in each quantity's own units. The force and bulk stress scales rescale both the residual and its crossover. Set `force_loss` or `stress_loss` to `mse` to retain the quadratic branch at all magnitudes. The energy term uses squared error unless a positive `energy_huber_delta` specifies a crossover in eV per atom.

| Target | Eligible geometry | Independent components | Weight and unit |
| --- | --- | --- | --- |
| Force | Observed atom | Three Cartesian components | `w_forces`, eV Å⁻¹ |
| Bulk stress | Nonsingular, fully periodic cell | xx, yy, zz, yz, xz, xy | `w_stress`, eV Å⁻³ |
| Sheet stress | Two independent periodic vectors | uu, vv, uv in the sheet frame | `w_stress_sheet`, N m⁻¹ |
| Wire stress | One periodic axis | Axial projection | `w_stress_wire`, eV Å⁻¹ |

*Table 5. Mechanical observations by periodic rank.* The two unit vectors u and v span the sheet plane.

For a symmetric tensor, each off-diagonal component occurs twice in the squared Frobenius norm. The loss multiplies each independent shear component by √2 before forming the norm, while reported errors retain unscaled tensor components. The [reduced-dimensional projection](../kernel/02_archives/09_stress_targets.py) selects the strains supported by the lattice and excludes mechanical supervision along a vacuum direction.

### Coupled and response objectives

The piezoelectric objective uses the strain derivative of the electric dipole at fixed field. A paired magnetoelastic calculation takes the strain derivative of the energy difference between two spin states on the same structure. A single total stress leaves the reference-state contribution undetermined. Each pair must supply `spins`, `reference_spins` and `magnetoelastic_stress` together. The weights `w_piezoelectric` and `w_magnetoelastic` both default to zero and can be set independently for the two tasks.

The response terms can include molecular and atomic dipoles, molecular and atomic polarizabilities, charges, dispersion coefficients and Born effective charges. The [Born tensor penalty](../kernel/13_training/02_losses.py#L745) limits the influence of large errors in the charge response to a unit displacement. For a complete tensor, let m denote the mean of its nine squared residuals in elementary-charge units. A uniform average over unit displacement directions gives a mean squared response error of three times m. The loss uses this average to set the scale of the square root in the denominator.

```math
L_{\mathrm{Born}}(m)=\frac{2m}{1+\sqrt{1+3m}}.
```

The leading term for small residuals is m, whereas large residuals incur a penalty proportional to the tensor norm. A separate acoustic sum rule and the electric and spin FiLM residuals can constrain consistency without supplying fictitious atomic labels. Spin observations can include magnetic moments, effective fields, exchange, anisotropy and DMI. The [published coverage table](DATASETS.md#observations-by-target) identifies the observed spin channels in each of the four canonical response collections.

Elastic consistency compares predicted stiffness with the curvature of the energy surface on eligible structures. The default weight `w_elastic_consistency=0.05` follows a warm-up and ramp. Optical supervision includes the IPA, screened response, excitons and second-harmonic generation. Its [nonlinear penalties](MULTISOURCE_AND_CALIBRATION.md#robust-residuals-and-target-scales) distinguish the onset, sub-gap intensity and spectral shape. The setting `optical_sample_loss_cap` limits the influence of a single optical sample and defaults to 20. The [quantum records](DATASETS.md#electronic-bands-and-electronphonon-coupling) carry the orbital, wavevector and phonon conventions needed to compare operators and matrix elements.

### Wavefunction alignment objective

The optional wavefunction alignment loss (WALoss) compares an electronic Hamiltonian in a reference eigenbasis. The [auxiliary head](DATASETS.md#optional-wavefunction-alignment) reads shared response features and emits a real symmetric matrix of fixed dimension K. Each structure supplies `orbital_hamiltonian` together with `orbital_eigenvectors`, which stores the reference eigenvectors as columns of U. The smaller of the two label weights sets the confidence of the pair in the loss.

```math
\begin{aligned}
D &= U^{\mathsf T}(\widehat H-H)U,\\
L_{\mathrm d} &= \frac{1}{K}\sum_a D_{aa}^2,\\
L_{\mathrm o} &= \frac{2}{K(K-1)}\sum_{a\lt b} D_{ab}^2 .
\end{aligned}
```

For K greater than one, the diagonal population measures orbital-energy shifts and the strict upper triangle measures each independent coupling once. The [alignment routine](../kernel/02_archives/08_reductions.py#L114) normalizes each population by its own number of entries. This removes the quadratic advantage that the coupling population would otherwise gain as K increases.

```math
L_{\mathrm{WA}}=w_{\mathrm{WA}}
\bigl(\lambda_{\mathrm d}L_{\mathrm d}
+\lambda_{\mathrm o}L_{\mathrm o}\bigr).
```

The outer coefficient `w_waloss` scales the combined loss, while `waloss_diagonal_weight` and `waloss_off_diagonal_weight` each default to one. Holding the reference basis fixed sends the training gradient through two matrix products without an eigensolve on the prediction. A common change of orbital coordinates preserves the comparison. Independently chosen bases within a degenerate subspace can change the assigned diagonal and coupling errors.

Set `model.enable_waloss=True` and use `response` or `joint`, including the corresponding stages in `full_chain`. The setting `waloss_dim=0` infers the dimension from the dataset, while any positive value must match the labels. The desktop search consults the data scan for paired observations in both training and validation before including this objective.

## Stable optimization safeguards

Each step checks predicted quantities, the assembled objective and parameter gradients before committing an update. The [gradient norm](../kernel/13_training/02_losses.py#L565) rescales the elements before summing their squares to prevent overflow during evaluation of a large finite gradient. The trainer clips the gradient when its norm exceeds the configured limit, which defaults to 100.

The [update check](../kernel/15_execution/03_training_loop.py#L1530) inspects model and optimizer state after the step. If an update produces non-finite values, the trainer restores the last validated parameters, initially the starting model. Recovery clears the optimizer and averaging state and multiplies the learning rates by `nonfinite_lr_decay`, normally 0.25. An invalid forward pass or gradient can instead trigger a retry before parameters change.

The setting `nonfinite_recovery_attempts` defaults to 3. In the [batch failure path](../kernel/15_execution/03_training_loop.py#L2248), a positive value enables one retry before isolation. If `skip_bad_samples=True`, the trainer splits a repeatedly failing batch into graphs and records which structures fail alone. Disabling this option stops the run with an error report identifying the batch and the failing calculation.

The default limit on distinct failed training samples is the smaller of 1,000 and 1% of the training set rounded up, with a minimum of one. The trainer stops when failures exceed this limit. Inspect skipped identifiers, source, atom counts, edge counts and offending parameter names before interpreting a change in accuracy. Validation exclusions have separate counts because comparing checkpoints requires the same held-out support.

QEq and induced polarization report both the residual and any stabilizing shift. The residual measures stationarity of the solved system, whose curvature can differ appreciably from the original curvature after a large shift. The molecular benchmark below illustrates why a small residual alone leaves uncertainty in the physical response.

## How the trainer selects a checkpoint

The [selection routine](../kernel/13_training/01_configuration.py#L558) converts each eligible error to a dimensionless term before taking the mean across tasks. For ordinary MAEs, the denominator is the fixed characteristic scale of the corresponding observable.

```math
s_t^{\mathrm{obs}}=\frac{\mathrm{MAE}_t}{s_t},
\qquad
S_{\mathrm{val}}=\frac{1}{\lvert\mathcal T\rvert}
\sum_{t\in\mathcal T}s_t^{\mathrm{obs}}.
```

The reference scales s compare physical errors across tasks, while the training coefficients w control parameter updates. Reducing a positive weight leaves the score of an unchanged predictor fixed whenever the set of terms stays the same.

The [reference scales](../kernel/13_training/01_configuration.py#L290) below distinguish extensive, reduced and dimensionless targets. The training history gives the energy error per atom, while the evaluation files also report total energy per structure.

| Observable | Scale | Unit or convention |
| --- | ---: | --- |
| Energy per atom | 0.05 | eV per atom |
| Force component | 0.05 | eV Å⁻¹ |
| Bulk, sheet and wire stress | 0.10 each | eV Å⁻³, N m⁻¹ and eV Å⁻¹ respectively |
| Sheet stiffness, areal binding energy | 5.0 each | N m⁻¹, meV Å⁻² |
| Elastic curvature discrepancy | 0.10 | Relative |
| Dipole, polarizability | 1.0 each | e Å, Å³ |
| Charge, total charge, Born effective charge | 0.10 each | Elementary charge |
| Atomic dipole, atomic polarizability | 0.10 each | e Å, Å³ |
| Dispersion coefficient C₆ | 10 | eV Å⁶ |
| Piezoelectric response | 0.50 | C m⁻² |
| Paired magnetoelastic stress | 0.02 | eV Å⁻³ |
| Moment, effective spin field | 1.0, 0.01 | Bohr magneton, eV per unit spin |
| Exchange, anisotropy, DMI | 0.01 each | eV |
| Orbital energy, orbital coupling | 0.10 each | eV |
| Reduced electronic, ionic and relaxed polarizability | 1.0 each | By periodic rank |
| IPA, screened, excitonic and second-harmonic spectra | 0.50, 0.50, 1.00, 0.25 | Raw single-rank fallback, in the recorded optical units |
| Response gap, positive gap, optical binding | 0.50, 0.50, 0.25 | eV |
| Missed metal rate, false metal rate, Brier score | 0.15, 0.15, 0.10 | Dimensionless |
| Band energy, band-derived gap and direct gap | 0.05, 0.10, 0.10 | eV |
| Real-space Hamiltonian, overlap | 0.02 each | eV, dimensionless |
| Electron–phonon coupling, linewidth, phonon energy | 5.0, 2.0, 2.0 | meV |
| Dynamical matrix | 0.20 | Relative |

*Table 6. Reference scales for model selection.* The score expresses each selected error in units of the corresponding scale.

By default, `validation_task_scope="observed"` includes every eligible observation for the active mode, whereas `supervised` includes only tasks with active training weights. For some spectra and reduced polarizabilities, the score substitutes a transformed error for the raw MAE. The [optical pretraining path](../kernel/15_execution/03_training_loop.py#L2992) scores agreement with the teacher derived from the electronic bands. A phonon spectral floor can enter when the trace objective is active and a full frequency MAE is absent. The diagnostics field `selection_terms` identifies the individual contributions to the selection score for each evaluated model.

In the base cluster calculation, the selected epoch has validation MAEs of 0.000015687 eV per atom and 0.00532402 eV Å⁻¹ per force component. The score reconstructed from these two entries is

```math
S_{\mathrm{val}}
=\frac{1}{2}\left(
\frac{0.000015687}{0.05}
+\frac{0.00532402}{0.05}\right)
\simeq 0.0533971.
```

The weighted validation loss at that epoch was 0.000890737. The different numerical values follow from the Huber transformation, the force weight and the scales in the table. Early stopping tracks the same normalized score as checkpoint selection, with its own minimum improvement and patience. After at least one successful validation epoch, the trainer saves the best state with its fitted gap threshold.

### The energy minimum and the radial force

In the [extended XYZ fit](#a-complete-calculation-on-a-small-dataset) the validation loss reached its minimum of 0.00073942 at epoch 16. The normalized score reached its minimum of 0.0533971 at epoch 48. Between the two epochs the validation energy error changed from 0.935 to 0.0157 meV per atom and the force error from 4.74 to 5.32 meV/Å per component.

Figure 1 follows both states along a prescribed deformation of the first test tetrahedron. The initial coordinates $`\mathbf x_i`$ are measured from its center. Write $`R^2=\sum_i\|\mathbf x_i\|^2`$ and multiply all coordinates by $`s=1+q/R`$. The displacement in the full configuration space has length $`|q|`$. All bond lengths scale by the same factor, and every bond stays within the cutoff.

![Comparison of validation loss and normalized selection score, energy and force errors, and the potential and projected force on expanding the test tetrahedron.](assets/generated/cluster-selection.png)

*Figure 1. Selection of two states from one argon fit.* The broken vertical lines in a and b mark the two selected epochs. The energy in c refers to the whole cluster. The force in d is the sum of the individual force projections onto a single normalized direction in configuration space. The zero of the reference force marks a minimum along this direction.

For the Lennard–Jones reference, define $`K_n=\sum_{i\lt j}(\sigma/r_{ij})^n`$ from the initial distances. The constant $`U_c`$ is six times the unshifted pair energy at the cutoff. The energy and its negative derivative are

```math
\begin{aligned}
U(q)&=4\epsilon(K_{12}s^{-12}-K_6s^{-6})-U_c,\\
F_q&=\frac{24\epsilon}{R}(2K_{12}s^{-13}-K_6s^{-7}),\\
q_*&=R\left[\left(\frac{2K_{12}}{K_6}\right)^{1/6}-1\right].
\end{aligned}
```

The initial geometry gives $`R=4.46378`$ Å, $`K_{12}=2.78460`$ and $`K_6=4.03485`$. The reference force vanishes at $`q_*=0.24632`$ Å. The [radial calculation](REPRODUCIBILITY.md#validation-and-radial-forces-in-an-argon-cluster) evaluates all three energies and forces at this displacement.

| Potential | Cluster energy (meV) | Radial force (meV/Å) |
| --- | ---: | ---: |
| Lennard–Jones | −37.0824 | 0 |
| Epoch 16 | −33.4354 | 9.18 |
| Epoch 48 | −37.1026 | 12.70 |

*Energy and force at the stationary point of the reference potential along the expansion path.* Positive force points outward.

For $`\mathbf x_i(q)=(1+q/R)\mathbf x_i`$ the Cartesian forces project onto the radial coordinate as

```math
F_q=\sum_i\mathbf F_i\cdot\frac{\mathbf x_i}{R}.
```

The two powers in the reference force cancel at $`s_*=(2K_{12}/K_6)^{1/6}`$. Their radial derivatives give the curvature $`U''(q_*)=144\epsilon K_6/(R^2s_*^8)`$, or 0.18974 eV/Å². The work done by an external force during a small quasistatic change of amplitude $`h`$ is

```math
U(q+h)-U(q)=-F_q h+\tfrac12 U''(q)h^2+O(h^3).
```

## Auto Research

[Auto Research](../kernel/13_training/04_search.py) compares short training runs against the current desktop configuration. The dataset scan excludes incompatible targets and solvers. The architecture remains locked by default. The [search levels](../kernel/13_training/04_search.py#L136) expand the candidate set from objective weights to optimizer and backbone settings, joint schedules and permitted solver controls.

The baseline and the first comparisons share a deterministic subset and split. The search perturbs one active quantity at a time to estimate the direction of its effect. A local search then combines settings that improved the score within a physical group, such as charge equilibration or spin coupling. A local Gaussian-process model can propose candidates by expected improvement within a default limit of four dimensions per group.

```mermaid
flowchart LR
  A["Data and architecture"] --> B["Baseline"]
  B --> C["One parameter at a time"]
  C --> D["Local search by group"]
  D --> E["Repeat both fits on a second subset"]
  E --> F["Retain baseline or candidate"]
```

The [confirmation step](../kernel/13_training/04_search.py#L2283) repeats both the baseline and the candidate with a second deterministic subset and initialization. Both comparisons must favor the candidate, and the average gain must exceed the configured effect threshold. The [search defaults](../kernel/13_training/03_search_space.py) use a relative threshold of 0.0005 and a confirmation epoch multiplier of 1.5.

Review the paired validation terms and label coverage before selecting **Apply Best**. Preserve the retained configuration alongside the baseline and candidate runs, then repeat the capability scan whenever the dataset changes. A full training run on the intended partition then measures the effect at the target budget.

## Live artifacts

The trainer stores the epoch records in `<checkpoint parent>/train/<checkpoint stem>/`, which gives `build/cluster-example/train/model/` for the cluster example. The file `model.pt` in the parent directory holds the weights selected by the lowest validation score. This example uses an exponential moving average coefficient of 0.9 in place of the default 0.98. With a coefficient of zero, validation uses the current model parameters directly at the end of each epoch.

| Saved item | Interpretation |
| --- | --- |
| `epoch_0001.pt` and subsequent files | Validated states for comparing epochs |
| `multitask_metrics_history.json` | Losses, target MAEs, solver residuals, physical diagnostics and selection terms |
| `force_stats_history.json` | Force statistics and changes with epoch |
| `memory_history.json` | Resident and device allocations over the run |
| `plots/` when plotting is enabled | Regression, force norms, MAEs, residuals and memory histories |

*Table 7. Files in the training directory.* The history and individual states refer to the same sequence of validation epochs.

Comparing the full and clipped energy and force plots reveals outliers beyond the limits of the clipped view. The desktop interface maintains separate histories for stress, orbital energies and orbital couplings when the corresponding labels are present. For self-consistency, compare the QEq and polarization residuals with the separate electric and spin FiLM traces. The [desktop example](REPRODUCIBILITY.md#gui-workflow) shows how the validation score changes as the energy and force errors reach their minima at different epochs.

The cluster example disables plot generation while retaining the numeric histories. The script below reconstructs the two-term score for every base epoch directly from these records.

```python
import json
from pathlib import Path
import numpy as np

folder = Path("build/cluster-example/train/model")
history = json.loads((folder / "multitask_metrics_history.json").read_text())
energy = np.asarray(history["energy_mae"])
force = np.asarray(history["force_mae"])
scores = (energy / 0.05 + force / 0.05) / 2
best = int(np.nanargmin(scores))
print(best + 1, scores[best], history["val_loss"][best])
```

## Deterministic physical validation

An error against a reference force measures how closely the model reproduces a fitted energy surface. Comparing that force with the numerical derivative of the predicted energy tests the internal consistency of the model. Figure 2 combines derivative and symmetry probes with a separate comparison between implementations.

![Margins below physical tolerances and discrepancies in observables and gradients between PyTorch and Apple MLX.](assets/generated/physics-self-tests.png)

*Figure 2. Physical consistency and backend agreement.* Longer bars in a indicate a larger margin below tolerance. Shorter bars in b indicate closer agreement. The [figure calculation](assets/scripts/generate_kernel_figures.py#L121) uses seed 7.

### Symmetry and derivative residuals

The left panel reports the margin between each measured discrepancy and the bound for that observable. For a measured error ε and tolerance t, the [plotting routine](assets/scripts/generate_kernel_figures.py#L435-L441) uses

```math
M=\log_{10}\left(\frac{t}{\max(\varepsilon,10^{-19})}\right).
```

The [numerical record](assets/generated/figure_provenance.json) gives each residual before applying the plotting floor. The table gives the double-precision errors and the bound for each comparison.

| Quantity tested | Measured error | Tolerance |
| --- | ---: | ---: |
| Energy under rotation | 0 | 10⁻¹⁰ |
| Force under rotation | 8.67 × 10⁻¹⁹ | 10⁻⁸ |
| Dipole under rotation | 2.17 × 10⁻¹⁹ | 10⁻⁸ |
| Polarizability under rotation | 4.44 × 10⁻¹⁶ | 10⁻⁸ |
| Reflection of the same four outputs | 0 | 10⁻⁸ |
| Energy and field under spin reversal | 0 | 10⁻¹⁰ |
| Charge conservation | 0 | 10⁻¹⁰ |
| Charge stationarity | 1.17 × 10⁻¹³ | 10⁻⁸ |
| Force against finite differences (eV Å⁻¹) | 1.31 × 10⁻¹¹ | 10⁻⁵ |
| Sheet stress against finite differences (N m⁻¹) | 6.13 × 10⁻¹² | 10⁻⁶ |
| Charged cell and 2 × 2 replica | 0 | 10⁻¹⁰ |
| Second-harmonic generation in a centrosymmetric structure | 2.69 × 10⁻²⁴ | 10⁻¹² |
| Static permutation symmetry of the second-order response | 8.47 × 10⁻²² | 10⁻¹² |
| Zero-frequency interband and static response | 3.47 × 10⁻¹⁸ | 10⁻¹¹ |

*Table 8. Numerical checks underlying panel a of Figure 2.* Each tolerance applies to the quantity and units of its row.

A zero in this table denotes equality at the precision of the recorded comparison. The [sheet stress calculation](assets/scripts/generate_kernel_figures.py#L238-L263) deforms the positions and cell together by longitudinal strains of ±10⁻⁵. Dividing the central energy derivative by the reference area gives a force per length. The [bulk stress check](REPRODUCIBILITY.md#symmetry-and-derivatives) instead divides by the volume to obtain a force per area.

For the charged replication test, the primitive cell and the supercell share the same charge per atom. The [charge sweep](MULTISOURCE_AND_CALIBRATION.md#charge-and-cell-replication) varies this quantity over a set of primitive cells. Optical closure compares the electronic interband response with its static limit. The [optical chapter](OPTICAL_RESPONSE.md) distinguishes this contribution from the ionic response and the low-frequency carrier term.

### Agreement between PyTorch and MLX

The right panel of Figure 2 compares forward outputs and parameter gradients for identical inputs and weights. Both double-precision paths run on the CPU. In single precision PyTorch runs on the CPU and MLX on Metal with `MLX_ENABLE_TF32=0`. The [backend comparison](MLX_BACKEND_AND_PARITY.md) specifies the scalar objective and the normalization of each discrepancy on an Apple M5 Max.

| Model | Double forward | Double gradient | Single forward | Single gradient |
| --- | ---: | ---: | ---: | ---: |
| Sheet energy and forces | 2.45 × 10⁻¹⁵ | 8.86 × 10⁻¹⁶ | 9.40 × 10⁻⁷ | 4.88 × 10⁻⁷ |
| Coupled charge, spin and FiLM | 4.52 × 10⁻¹⁵ | 3.72 × 10⁻¹² | 2.51 × 10⁻⁶ | 2.34 × 10⁻³ |
| Energy conditioned on charge | 2.24 × 10⁻¹⁴ | 5.45 × 10⁻¹⁶ | 1.03 × 10⁻⁵ | 2.51 × 10⁻⁷ |
| Screened linear and second-harmonic response | 7.78 × 10⁻¹³ | 2.26 × 10⁻¹⁵ | 3.68 × 10⁻⁴ | 1.63 × 10⁻⁶ |

*Table 9. PyTorch and MLX discrepancies in panel b of Figure 2.* Forward and gradient columns use the same parameters in both implementations.

In single precision the maximum relative difference in a parameter gradient was 2.34 × 10⁻³ for coupled charge and spin. The maximum forward difference was 3.68 × 10⁻⁴ for optical response. The [regression suite](REPRODUCIBILITY.md#regression-suite-and-data-flow) specifies the numerical tolerance for each quantity.

## Molecular and periodic reference calculations

Table 10 compares [held-out errors from molecular and periodic fits](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/TRAINING_AND_VALIDATION.md#L266-L277). The molecular calculation fits several electrostatic quantities, while the periodic experiments probe Born effective charges and dipoles.

| Reference set | Held-out sample | Epochs | Reported mean absolute errors |
| --- | --- | ---: | --- |
| QM7-X | 8 test molecules | 12 | Energy 1.907 eV per molecule, dipole 0.1313 e Å per component, polarizability 0.7217 Å³ per component, charge 0.0949 e per atom and atomic polarizability 0.3089 Å³ per component |
| Born effective charges | 4 validation cells, 768 atoms | 2 | 0.2156 e per component |
| Self-consistent field neural network data | 4 validation cells, 768 atoms | 20 | Dipole 2.435 e Å per component. The zero prediction gave 2.972 e Å per component. |

*Table 10. Short fits on molecular and periodic structures.* The held-out column distinguishes test observations from validation observations.

The molecular fit assigned zero weight to both the force and dispersion-coefficient terms in the objective. The charge-equilibration solve applied a mean stability shift of 14.39 eV on the test set. This shift enters the diagonal of the charge Hessian before the constrained solve.

## Memory behavior

A derivative loss retains intermediate tensors while the optimizer differentiates forces, stresses or Born effective charges through the model. The resulting peak depends on the edge count, feature widths, active derivatives and solver configuration. The following measurements separate the host memory used by structures and graphs from the device memory used by model calculations.

### Host storage and topology reuse

During training and evaluation, both canonical and composite HDF5 files stream into batches by default. The index of atom ranges, group assignments, masks and element metadata remains in memory as batches change. The packed OMat24 reader groups adjacent selected structures into contiguous spans when requesting the underlying atom arrays. The [topology cache](../kernel/02_archives/02_topology.py) records exact neighbor indices and periodic shifts for the chosen source, selection, cut-off and graph implementation. Subsequent epochs read the completed cache through memory maps instead of rebuilding the neighbors for each structure.

The [training loader](../kernel/15_execution/02_sampling.py#L576) prefetches two batches in a CPU thread for streamed data without worker processes. On CUDA, the loader keeps worker processes alive between epochs when the runtime supports persistent workers. Apple Metal Performance Shaders (MPS) can use cached edge counts to limit the number of edges per derivative batch. The option `--no-stream-hdf5` materializes the selected structures for comparison, while the extXYZ reader materializes its frames during parsing.

The [Neo Tiny memory experiment](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/TRAINING_AND_VALIDATION.md#L298-L341) used a 5 Å cut-off and batches of eight. Its training and validation selection contained 4,971 structures, 332,336 atoms and 13,495,436 directed edges. Each measurement started in a fresh ARM64 process. The incremental resident set size (RSS) uses the imported runtime in that process as the baseline.

| Data path | Preparation | Data-only epoch | Peak incremental RSS | Total peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Materialized configurations and graphs | 36.55 s | 0.592 s | 918.4 MiB | 1,352.1 MiB |
| Streamed, cold topology cache | 30.44 s | 3.707 s | 372.3 MiB | 807.0 MiB |
| Streamed, reused topology cache | 0.0246 s | 3.733 s | 120.3 MiB | 552.0 MiB |

*Table 11. Data preparation and memory for the training and validation structures.* Resident set size (RSS) includes pages touched during data loading.

Reusing the cache reduced preparation time and peak host memory, while materialization gave the shortest data-only epoch. Scanning the archive and reading the batches bring file-backed pages into resident memory. The operating system can reclaim these pages independently of the model. The data-only times exclude the forward and backward passes, which can overlap with preparation of the next batch.

The reusable cache occupied 43.62 MiB, a reduction of 130.30 MiB from the earlier 173.92 MiB representation. The compressor chose an unsigned integer width for local atom indices and restored them to `int64` for evaluation. Each structure had a dictionary of exact three-component double-precision shifts. Across 5,542,544 nonzero shift rows the dictionaries contained 78,758 distinct entries, with at most 80 in one structure.

The shift dictionaries and their `uint8` codes occupied about 7.09 MiB, excluding the separate `uint16` indices for nonzero rows. For each indexed row, a dictionary lookup and a copy recovered the original bit pattern of the shift. The two loading paths yielded identical labels, weights, atom types, coordinates, edges, metadata and periodic shifts. The same batch in each mode occupied 2.460 MiB in active MPS tensors and 40.453 MiB in driver memory.

### Memory retained between epochs

The process may retain host data even when device tensors have been released. Figure 3 compares process RSS with allocations after cleanup during a [five-epoch run](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/TRAINING_AND_VALIDATION.md#L342-L345). That calculation fitted energy, force, dipole and polarizability on Apple MPS.

![Process resident memory and driver, cache and active tensor allocations across five epochs.](assets/generated/memory-profile.png)

*Figure 3. Memory after each training epoch, in mebibytes.* The left panel shows resident process memory. The right separates active tensors and reclaimable cache within the Metal Performance Shaders (MPS) driver allocation.

Process RSS rose by 16.3 MiB between epochs one and five, while active tensors stayed near 30.8 MiB. Driver allocation settled near 116.2 MiB, leaving about 85.4 MiB reclaimable. The stable tensor footprint and rising process RSS identify different sources of memory use over this interval. To measure the peak during differentiation, record the device allocation before cleanup as well.

## Interpreting a fitted model

At fixed parameters a displacement probes the gradient of the fitted energy. The [argon calculation](#the-energy-minimum-and-the-radial-force) projects that gradient onto a single collective coordinate. For a magnetic structure, rotating the spins at fixed geometry and strain isolates the magnetic contribution to the change in stress. The [spin and lattice derivatives](PHYSICS.md) give the corresponding response of the effective field to strain.

For a band or phonon branch the mean energy and the dispersion enter the squared error separately. Match the branches on the same wave-vector grid and let $`d_j`$ be the predicted energy minus the reference energy at point $`j`$. For weights $`w_j`$ that sum to one,

```math
\bar d=\sum_j w_j d_j,\qquad
\sum_j w_j d_j^2=\bar d^{\,2}+\sum_jw_j(d_j-\bar d)^2 .
```

A uniform shift changes the first term alone. The second term measures the variation of the error along the branch. For [phonons](QUANTUM_BAND_AND_EPC.md), the supercell determines which real-space translations enter the force constants. Increasing the supercell at fixed wave vectors changes the range of those interactions while preserving the sampling weights.

In molecular dynamics, the interval between successive configurations sets the resolution of force and energy traces. The [calculation record](REPRODUCIBILITY.md#publication-checklist) associates each trajectory with its integration step, duration, initial state and model parameters.
