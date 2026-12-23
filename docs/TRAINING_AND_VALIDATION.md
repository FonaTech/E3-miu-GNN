# Training and evaluating E3-miu-GNN

Forces constrain the slope of the energy surface at each observed geometry. Even a small energy error can mask a displaced minimum if neighboring configurations provide little information about that slope. A calculation on a distorted argon tetrahedron locates the minimum independently and tracks the learned force through it.

## Training contract

The trainer accepts [canonical](DATASETS.md#canonical-ragged-hdf5) and [composite](DATASETS.md#composite-packed-tiers) archives in Hierarchical Data Format version 5 (HDF5), as well as extended XYZ (extXYZ) files. Alongside atomic coordinates, an archive stores group assignments, partitions, units and masks for the available observations. A composite file combines response records at the root with packed Open Materials 2024 (OMat24) records in `sources/omat24/packed/`. The molecular workflow can read separate static and response files in extXYZ format.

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

A regular tetrahedron with edge length $`2.7\sqrt 2`$ Å lies close to the minimum of the argon pair potential. In the [cluster calculation](../examples/argon.py) each Cartesian coordinate receives an independent Gaussian displacement with standard deviation 0.09 Å. The Atomic Simulation Environment (ASE) evaluates the Lennard–Jones energy and forces with $`\epsilon=0.01`$ eV, $`\sigma=3.4`$ Å and a cutoff of 5 Å. The generator assigns each distortion to a separate group. Eight frames enter training, two determine the checkpoint and two measure interpolation around the same tetrahedron.

Run the following commands from the repository root after [installation](REPRODUCIBILITY.md#environment). The first command fits the potential, repeats a smaller fit under two learning schedules, and transfers the potential to a charge model. The second computes the radial force and checks the stationary point against its analytic value.

```bash
python3 examples/argon.py --fit --controls --response
python3 docs/assets/scripts/measure_cluster.py --run-dir build/cluster-example
```

The two interaction layers operate on 16 channels with 12 radial Bessel functions. Adam weights the squared errors in energy per atom and force components by 1 and 100, respectively. The force term gives the optimizer direct information about the radial slope on each distorted structure.

A batch of four structures gives two updates per epoch. Over 180 epochs the learning rate follows a cosine schedule starting at 0.004. Every stage uses seed 7, single precision on one CPU thread, weight decay of 0.0001 and an exponential moving average coefficient of 0.9.

For a single base run in a new directory, `python3 examples/argon.py` writes both structure files. The following commands train on the extended XYZ file and evaluate the resulting potential on the HDF5 test partition.

```bash
d=build/cluster-example
python3 E3_miu_GNN.py train --mode base --dataset "$d/clusters.extxyz" \
  --out-ckpt "$d/model.pt" --device cpu --cpu-threads 1 --seed 7 --batch-size 4 \
  --channels 16 --interactions 2 --radial-basis 12 --rbf-type bessel \
  --lr 0.004 --lr-scheduler cosine --epochs 180 --ema-decay 0.9 \
  --w-energy 1 --w-forces 100 --force-loss mse --no-sevennet --no-epoch-plots
python3 E3_miu_GNN.py evaluate "$d/model.pt" "$d/argon.h5" --mode base \
  --split test --device cpu --cpu-threads 1 --output "$d/h5test.json"
```

**Table 1. Interpolation errors for two simulated argon clusters.** Each total energy residual contributes once to the mean absolute error (MAE) and root mean square error (RMSE). Force errors pool the three components on every atom. The [calculation record](assets/generated/cluster-selection.json) includes separate evaluations of both file formats.

| Target | Components | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Cluster energy (meV) | 2 | 0.20576 | 0.28803 |
| Energy per atom (meV) | 2 | 0.05144 | 0.07201 |
| Force (meV/Å) | 24 | 1.3771 | 2.0576 |

The validation score reached its minimum at epoch 180. The held-out forces had a mean absolute component of 14.061 meV/Å, so replacing the fitted force with zero increased the error by a factor of 10.2. Both test configurations have four atoms, giving the same conversion between total and per-atom residuals throughout Table 1.

### Sparse response labels on the same structures

The response example assigns positive charge to atoms farther from the center than the average radius. With centered coordinates $`\mathbf x_i`$ and $`r_i=|\mathbf x_i|`$, the charge and dipole labels are

```math
q_i=c(r_i-\bar r),\qquad \bar r=\frac14\sum_i r_i,\qquad
\boldsymbol\mu=\sum_i q_i\mathbf x_i,\qquad
c=0.10\,e/\mathrm{\mathring A}.
```

Subtracting the mean radius guarantees charge neutrality for every distortion, making the dipole independent of the origin. The script writes atomic charges for all twelve frames and a dipole for the six even-numbered frames, starting at zero. The resulting `response.h5` retains the original energy and force labels.

The response stage holds the ground representation fixed while fitting charge equilibration (QEq) to charges and dipoles at equal weight. The learning rate follows a cosine schedule starting at 0.003, and validation selects epoch 79 of 120.

Joint training starts from that checkpoint and restores the energy and force terms in the loss. During this stage, cosine decay begins at 0.0002 for the response parameters and 0.00002 for the ground model. The supervised validation score is lowest at the first of the 60 epochs.

**Table 2. Mean absolute test errors under identical observation masks.** A zero prediction gives the mean absolute component of each synthetic target. The energy and force losses enter the joint fit.

| Target | Components | Zero | Response | Joint |
| --- | ---: | ---: | ---: | ---: |
| Force (meV/Å) | 24 | 14.061 | 3.279 | 3.228 |
| Charge (10⁻³ e) | 8 | 5.131 | 1.751 | 1.720 |
| Dipole (10⁻³ e Å) | 3 | 17.360 | 14.499 | 14.288 |

Adding the electrostatic energy changes the force even while the original local potential remains frozen. The imposed charges follow a geometric rule, whereas the force labels contain only the derivative of the Lennard–Jones potential. The joint fit reduces the force error relative to the response stage, with a residual of 3.228 meV/Å against the local fit's 1.377 meV/Å.

Frames 10 and 11 contribute all eight test charges, but only frame 10 supplies a dipole. The code checks the support of each metric against the HDF5 masks. The offsets in `atom_ptr` give the number of atoms to which each structure mask applies.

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

**Table 3. Parameters updated in each training mode.**

| Mode | Trainable parameters | Typical observations |
| --- | --- | --- |
| `base` | Ground-state representation and its active readouts | Energy, forces, bulk, sheet and wire stresses, stiffness and binding energy |
| `response` | Response and interaction modules above a fixed ground model | Charges, dipole, spin, dielectric response and optical spectra |
| `joint` | Both branches after the chosen initial freeze interval | Combined mechanical and response data |

A response fit keeps the supplied ground model fixed, including its initial weights if the run starts without a checkpoint. For transfer across tasks, match the element table, cutoff, channel widths and depth to the ground fit. The [loader](../kernel/11_energy/09_checkpoints.py) maps compatible elements and records missing species, skipped tensors and new modules. An electronic readout can then learn from paired labels while retaining the representation of the fitted potential.

Joint training allows the measured responses to refine that representation. The ground learning rate defaults to one tenth of the main rate, with separate overrides through `lr_ground` and `lr_response`. The parameter `warmup_freeze_epochs` postpones ground updates for the specified number of epochs. To preserve the potential during transfer, the [trainer](../kernel/15_execution/03_training_loop.py#L83) multiplies the energy, force and three stress weights by `joint_pes_anchor_multiplier`. The default multiplier of 2.5 gives effective energy and force weights of 2.5 and 250 in the joint argon fit. The checkpoint records both sets of values.

The desktop workflow `full_chain` runs the three stages in Table 3 in sequence. Further joint stages can increase the response weights gradually. In the [sheet adapter](../kernel/17_interfaces/03_sheet_training.py#L143), `train-2d` maps the earlier `pretrain` and `ground` choices to `base`. For optical pretraining, `w_optical_ipa_pretrain` weights the difference between the independent-particle approximation (IPA) and a teacher spectrum derived from the electronic bands.

## Sources and target coverage

A [group split](../kernel/02_archives/07_model_selection.py) determines the physical meaning of a test error. Holding out a few frames from a trajectory tests interpolation on the same system. To measure transfer between systems, assign each parent to a single partition and compare the chemical composition of the resulting sets. The sheet loader can also reserve a complete structural prototype for evaluation.

The [reference fit](MULTISOURCE_AND_CALIBRATION.md#aligning-energies-at-fixed-composition) estimates source offsets on the training partition, where charge per atom conditions the representation independently of cell replication. A separate [classification step](MULTISOURCE_AND_CALIBRATION.md#selecting-a-metal-threshold-on-the-training-split) uses the training predictions to set the metal threshold. When all observed gaps belong to one class, the classification weight drops to zero and the applicable regression terms remain active.

The [batch sampler](../kernel/15_execution/02_sampling.py) uses observation masks to spread scarce measurements across batches. In a fractional subset this choice can retain labels that a uniform draw would omit. In a composite archive, repeated use of a response record increases the number of updates it affects while leaving the count of distinct structures unchanged. The control `balance_force_stress_batches` sets the sampling policy, while `stratify_force_weights` changes the contributions of individual force residuals.

## Architecture and data compatibility

An observed force can depend on spin or dispersion even when both lack direct labels. The desktop interface scans for periodicity and observed targets before comparing them with the requested physics. The [dependency graph](ARCHITECTURE.md#execution-by-physical-dependency) determines which operations supply each observable.

**Table 4. Physical inputs to a mixed calculation.**

| Mechanism | Required input or dependency | Physical consequence |
| --- | --- | --- |
| Periodic electrostatics | A periodic lattice and charge equilibration (QEq) | Long-range interactions enter the charge solve |
| D4 dispersion | Site charges, element parameters and the chosen functional | Charge-dependent dispersion contributes to the energy and its derivatives |
| Induced polarization | Local response and an interaction operator | The induced moments depend on their self-consistent field |
| Dzyaloshinskii–Moriya interaction (DMI) | Spin branch and parity separation | The energy can depend on the relative orientation of noncollinear spins |
| Rank-three channels | Parity separation | Directional information propagates through the higher angular sector |
| Feature-wise linear modulation (FiLM) | Parity separation and an active source of conditioning | Electric or spin features can modulate the next atomic update |
| Orbital Hamiltonian | Site order, orbital basis, overlap and translations | Bloch sums determine band energies and transitions |
| Reference-basis alignment | Paired operators in a fixed convention | Diagonal and off-diagonal residuals enter the auxiliary loss separately |

Charges and coordination numbers determine the [dispersion energy](PHYSICS.md#dft-d4-dispersion). The molecular calculation uses `tad-dftd4` for the pair and Axilrod–Teller–Muto terms. In periodic cells the damped pair sum includes interactions with translated images. The functional and `d4_periodic_mode` specify the convention, with built-in parameters for PBE, PBE0 and B3LYP.

In a mixed calculation the configured Hamiltonian supplies forces even when the batch contains only mechanical measurements. For instance, a known spin configuration contributes to the energy gradient on a sample with no magnetic force target. The `label_aware_coupling` control applies to the earlier dual-layer path.

## Mask-aware objective

A component's confidence $`m_{tkc}`$ weights its residual in task $`t`$, record or atom $`k`$ and component $`c`$. For a squared loss the normalization uses exactly the same support as the numerator,

```math
\begin{aligned}
M_t &= \sum_{k,c}m_{tkc},\\
L_t &= \frac{1}{M_t}
\sum_{k,c}m_{tkc}(\hat y_{tkc}-y_{tkc})^2,\\
L_{\mathrm{data}} &= \sum_{t\in\mathcal A} w_t L_t .
\end{aligned}
```

The active set $`\mathcal A`$ contains tasks with a positive weight, positive observed support and a matching model output. A confidence shared by an entire vector enters the denominator once per component. Energy residuals enter per atom so the same per-atom discrepancy carries the same weight in two cells of different sizes.

### Mechanical derivatives and tensor norms

Predicting a force requires the spatial gradient of the energy. Fitting the force requires a second derivative, since changing a parameter $`\theta`$ changes that gradient. For a batch with force weights $`m_{i\alpha}`$, total confidence $`M`$ and residuals $`\Delta F_{i\alpha}`$, the parameter gradient of a squared loss is

```math
\nabla_\theta L_F
=-\frac{2}{M}\sum_{i,\alpha}
m_{i\alpha}\,\Delta F_{i\alpha}
\frac{\partial^2 U}{\partial\theta\,\partial r_{i\alpha}} .
```

Reverse differentiation contracts the mixed derivative with the weighted residuals in a single pass. Stress training replaces the position derivative with a strain derivative and applies the mechanical normalization for the periodic dimension.

The [mechanical objective](../kernel/02_archives/08_reductions.py#L424) also supports a penalty with a linear tail on the root mean square residual $`r`$ of a force vector or independent stress block. With a single confidence for the entire block, a rotation of the spatial frame preserves its weight. The scaled Huber function changes slope at a positive crossover $`\delta`$,

```math
\rho_\delta(r)=
\begin{cases}
r^2 & r\leq\delta,\\
2\delta r-\delta^2 & r\gt\delta .
\end{cases}
```

The default crossover is 0.05 in each quantity's own units. The force and bulk stress scales rescale both the residual and its crossover. Set `force_loss` or `stress_loss` to `mse` to retain the quadratic branch at all magnitudes. The energy term uses squared error unless a positive `energy_huber_delta` specifies a crossover in eV per atom.

**Table 5. Mechanical observations by periodic rank.** The orthonormal directions u and v span the sheet.

| Target | Eligible geometry | Independent components | Weight and unit |
| --- | --- | --- | --- |
| Force | Observed atom | Three Cartesian components | `w_forces`, eV/Å |
| Bulk stress | Nonsingular, fully periodic cell | xx, yy, zz, yz, xz, xy | `w_stress`, eV/Å³ |
| Sheet stress | Two independent periodic vectors | uu, vv, uv in the sheet frame | `w_stress_sheet`, N/m |
| Wire stress | One periodic axis | Axial projection | `w_stress_wire`, eV/Å |

For a symmetric tensor, each off-diagonal component occurs twice in the squared Frobenius norm. The loss multiplies each independent shear component by √2 before forming the norm, while reported errors retain unscaled tensor components. The [reduced-dimensional projection](../kernel/02_archives/09_stress_targets.py) selects the strains supported by the lattice and excludes mechanical supervision along a vacuum direction.

### Coupled and response objectives

At fixed field, the strain derivative of the dipole determines the [clamped-ion piezoelectric response](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity). Following a continuous polarization branch preserves the periodic charge contribution throughout the strain.

In a magnetoelastic pair the common mechanical stress cancels when the spin states share a geometry. Each pair supplies `spins`, `reference_spins` and `magnetoelastic_stress`. The model then differentiates the energy difference between the two spin states under the same strain. The controls `w_piezoelectric` and `w_magnetoelastic` weight the two tasks independently, with both set to zero by default.

The trainer can also compare predicted charges, dispersion coefficients, dipoles and polarizabilities with atomic or molecular observations. For a Born tensor residual $`D`$ in elementary-charge units, let $`m=\|D\|_F^2/9`$. A unit displacement $`u`$ sampled uniformly over the sphere has $`\langle uu^{\mathsf T}\rangle=I/3`$, hence $`\langle\|Du\|^2\rangle=3m`$. The [Born tensor penalty](../kernel/13_training/02_losses.py#L749) puts the crossover at unit root mean square response to this displacement,

```math
L_{\mathrm{Born}}(m)=\frac{2m}{1+\sqrt{1+3m}}.
```

The leading term at small residuals is $`m`$, and the penalty grows linearly in the tensor norm at large residuals. An acoustic sum penalty can constrain the sum over ions separately from errors on individual tensors. The [crystal calculation](BENCHMARKS.md#born-effective-charges-in-crystals) uses this distinction to measure the response to charge motion relative to a reference site.

Spin targets include magnetic moments, effective fields, exchange, anisotropy and the Dzyaloshinskii–Moriya interaction. Separate residuals measure changes in the electric and spin inputs to feature-wise linear modulation (FiLM). Their magnitudes describe the finite feedback sequence evaluated by the [coupled energy](PHYSICS.md#charge-and-spin-feedback).

Elastic consistency compares the predicted stiffness with the strain curvature of the energy for eligible structures. Its default weight `w_elastic_consistency=0.05` follows a warmup period and ramp. Linear, excitonic and second-harmonic spectra use [losses](MULTISOURCE_AND_CALIBRATION.md#robust-residuals-and-target-scales) that distinguish the onset, intensity below the edge and spectral shape. The cap `optical_sample_loss_cap` defaults to 20 per optical sample. Comparing [electronic and phonon operators](DATASETS.md#electronic-bands-and-electronphonon-coupling) also requires a common orbital convention, wave vector grid and mode normalization.

### Wavefunction alignment objective

Setting `model.enable_waloss=True` activates the [wavefunction alignment loss](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) during response and joint fits. With `waloss_dim=0` the paired reference matrices determine the dimension, while a specified positive dimension must match the data. The outer weight `w_waloss` multiplies the diagonal and off-diagonal contributions, each of which has an independent factor with a default of one. The desktop search requires paired observations in both training and validation. For orbitals that transform with each atom, [real-space block supervision](QUANTUM_BAND_AND_EPC.md) preserves the site and angular indices explicitly.

## Stability of the fit

Each step checks predicted quantities, the assembled objective and parameter gradients before committing an update. The [gradient norm](../kernel/13_training/02_losses.py#L569) rescales the elements before summing their squares to prevent overflow during evaluation of a large finite gradient. The trainer clips the gradient when its norm exceeds the configured limit, which defaults to 100.

The [update check](../kernel/15_execution/03_training_loop.py#L1544-L1559) inspects model and optimizer state after the step. If an update produces non-finite values, the trainer restores the last validated parameters, initially the starting model. Recovery clears the optimizer and averaging state and multiplies the learning rates by `nonfinite_lr_decay`, normally 0.25. An invalid forward pass or gradient can instead trigger a retry before parameters change.

The setting `nonfinite_recovery_attempts` defaults to 3. In the [batch failure path](../kernel/15_execution/03_training_loop.py#L2249), a positive value enables one retry before isolation. If `skip_bad_samples=True`, the trainer splits a repeatedly failing batch into graphs and records which structures fail alone. Disabling this option stops the run with an error report identifying the batch and the failing calculation.

The default limit on distinct failed training samples is the smaller of 1,000 and 1% of the training set rounded up, with a minimum of one. The trainer stops when failures exceed this limit. Inspect skipped identifiers, source, atom counts, edge counts and offending parameter names before interpreting a change in accuracy. Validation exclusions have separate counts because comparing checkpoints requires the same held-out support.

The [charge and polarization solves](PHYSICS.md#curvature-and-numerical-stability) report stationarity residuals alongside the shift applied to the curvature. The residual measures the error in solving the system at its final curvature. A finite shift also changes the response to perturbations, so the molecular experiment records both quantities on every configuration.

## How the trainer selects a checkpoint

The [selection routine](../kernel/13_training/01_configuration.py#L558) converts each eligible error to a dimensionless term before taking the mean across tasks. For ordinary MAEs, the denominator is the fixed characteristic scale of the corresponding observable.

```math
s_t^{\mathrm{obs}}=\frac{\mathrm{MAE}_t}{s_t},
\qquad
S_{\mathrm{val}}=\frac{1}{\lvert\mathcal T\rvert}
\sum_{t\in\mathcal T}s_t^{\mathrm{obs}}.
```

The scale $`s_t`$ fixes the error that contributes one unit to the score for task $`t`$. Its training weight $`w_t`$ instead determines the contribution to the parameter update. Changing a positive weight leaves the score of a fixed set of predictions unchanged if the tasks entering the score remain identical.

**Table 6. Scales for checkpoint selection.** The energy score uses the absolute error per atom. The independent-particle approximation (IPA) and the Dzyaloshinskii–Moriya interaction (DMI) have distinct scales.

| Observable | Scale | Unit or convention |
| --- | ---: | --- |
| Energy per atom | 0.05 | eV per atom |
| Force component | 0.05 | eV/Å |
| Bulk, sheet and wire stress | 0.10 each | eV/Å³, N/m and eV/Å respectively |
| Sheet stiffness, areal binding energy | 5.0 each | N/m, meV/Å² |
| Elastic curvature discrepancy | 0.10 | Relative |
| Dipole, polarizability | 1.0 each | e Å, Å³ |
| Charge, total charge, Born effective charge | 0.10 each | Elementary charge |
| Atomic dipole, atomic polarizability | 0.10 each | e Å, Å³ |
| Dispersion coefficient C₆ | 10 | eV Å⁶ |
| Piezoelectric response | 0.50 | C m⁻² |
| Paired magnetoelastic stress | 0.02 | eV/Å³ |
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

By default, `validation_task_scope="observed"` includes every eligible observation for the active mode, while `supervised` selects tasks with positive training weights. The `selection_terms` field records the contributions.

For some spectra and reduced polarizabilities the score substitutes a transformed error for the raw MAE. During [optical pretraining](../kernel/15_execution/03_training_loop.py#L2993) it measures agreement with the teacher derived from electronic bands. A phonon spectral floor can enter when the trace objective is active and a full frequency MAE is absent.

In the argon calculation, validation at epoch 180 gives 0.003646 meV per atom and 0.175894 meV/Å per force component. Taking both scales in the same units gives a mean score of $`(0.003646/50+0.175894/50)/2=0.0017954`$. The weighted validation loss at this epoch is $`5.790\times10^{-6}`$, since optimization squares the residuals and multiplies the force term by 100.

### The energy minimum and the radial force

For a shorter calculation, the compact potential retains two interactions and uses eight channels with four Gaussian radial functions. It trains for 50 epochs with an initial learning rate of 0.001, energy weight 1 and force weight 25. A Huber penalty limits the influence of large force residuals. The `--controls` option crosses the two input formats with the default schedules of the command line and [desktop](INTERFACES.md#reproducing-the-argon-fit).

**Table 7. Selection under two learning rate schedules.** Both input formats carry the same twelve structures and partition. The scores combine the validation errors in energy per atom and Cartesian forces.

| Schedule | Extended XYZ epoch | HDF5 epoch | Extended XYZ score | HDF5 score |
| --- | ---: | ---: | ---: | ---: |
| Constant | 48 | 48 | 0.0533971 | 0.0533971 |
| Warmup and cosine decay | 34 | 34 | 0.0588513 | 0.0588513 |

Holding the schedule fixed gives the same selection in both formats. With a constant rate, the minimum validation loss occurs at epoch 16, while the normalized absolute error favors epoch 48. By epoch 48 the validation energy error has fallen to 0.01569 meV per atom, but the force error has risen from 3.586 to 5.324 meV/Å. The compact potential fits the energies of these two structures more closely as its force errors grow.

![Two training histories and the dependence of the energy and radial force of a held-out argon tetrahedron on uniform expansion.](assets/generated/cluster-selection.png)

**Figure 1. Selection and equilibrium along a collective displacement.** In the compact fit (a), dividing each validation criterion by its minimum reveals the separation of the two selected epochs. The 180-epoch fit (b) resolves the force with a larger radial basis and greater force weight. Both models follow a uniform expansion of test cluster 10 in (c) and (d). A zero crossing with negative force slope identifies the stable stationary point along this path.

Center the initial coordinates $`\mathbf x_i`$ and set $`R^2=\sum_i|\mathbf x_i|^2`$. A uniform expansion maps each position to $`s\mathbf x_i`$, where $`s=1+q/R`$. The direction of this displacement has unit norm in the twelve-dimensional configuration space, so the conjugate force is

```math
F_q=\sum_i\mathbf F_i\cdot\frac{\mathbf x_i}{R}.
```

Throughout the scan all six pair distances stay within the cutoff. Define $`K_n=\sum_{i\lt j}(\sigma/r_{ij})^n`$ using the initial distances and let $`U_c`$ be six times the pair energy at the cutoff before shifting. Differentiation of the Lennard–Jones energy gives

```math
\begin{aligned}
U(q)&=4\epsilon(K_{12}s^{-12}-K_6s^{-6})-U_c,\\
F_q&=\frac{24\epsilon}{R}(2K_{12}s^{-13}-K_6s^{-7}),\\
q_*&=R\left[\left(\frac{2K_{12}}{K_6}\right)^{1/6}-1\right].
\end{aligned}
```

For this geometry $`R=4.46378`$ Å, $`K_{12}=2.78460`$ and $`K_6=4.03485`$. At the stationary point $`s_*=(2K_{12}/K_6)^{1/6}`$, the competing force contributions cancel. Their derivatives give the curvature $`U''(q_*)=144\epsilon K_6/(R^2s_*^8)=0.18974`$ eV/Å².

**Table 8. Energy and slope at the analytic minimum.** The last column reports stable zero crossings along the scan from −0.10 to 0.30 Å. Forces are positive for expansion.

| Potential | Energy at $`q_*`$ (meV) | Force at $`q_*`$ (meV/Å) | Position of minimum (Å) |
| --- | ---: | ---: | ---: |
| Lennard–Jones | −37.0824 | 0 | 0.24632 |
| Compact, epoch 48 | −37.1026 | 12.702 | None in the interval |
| Force fit, epoch 180 | −37.2201 | 2.104 | 0.25898 |

The compact potential remains repulsive along the entire scan, including points where its energy nearly coincides with the reference. In the 180-epoch fit the projected force reverses sign 0.01265 Å beyond the analytic minimum. The distinction follows from the local expansion

```math
U(q+h)-U(q)=-F_q h+\tfrac12 U''(q)h^2+O(h^3).
```

An additive energy offset leaves every term on the right unchanged. The [radial calculation](assets/scripts/measure_cluster.py) checks the force at the original geometry against a central energy difference with a displacement of $`10^{-4}`$ Å. For the two fitted potentials the discrepancies are below $`3\times10^{-10}`$ eV/Å after promoting the selected parameters to double precision.

## Auto Research

[Auto Research](../kernel/13_training/04_search.py) compares short runs against the current desktop configuration. The data scan determines which targets and solvers are eligible, with the architecture fixed by default. Increasing the [search level](../kernel/13_training/04_search.py#L135-L180) extends the comparison to optimizer settings, atomic features, joint schedules and solver controls.

The first comparisons share one initialization policy and a deterministic subset with the baseline. A change to a single parameter estimates the direction of its effect. The search then combines favorable changes within a physical group such as charge equilibration or spin coupling. A local Gaussian process can propose settings by expected improvement, using up to four dimensions per group by default.

```mermaid
flowchart LR
  A["Data and architecture"] --> B["Baseline"]
  B --> C["One parameter at a time"]
  C --> D["Local search by group"]
  D --> E["Repeat both fits on a second subset"]
  E --> F["Retain baseline or candidate"]
```

The [confirmation step](../kernel/13_training/04_search.py#L2281-L2304) repeats both the baseline and the candidate with a second deterministic subset and initialization. Both comparisons must favor the candidate, and the average gain must exceed the configured effect threshold. The [search defaults](../kernel/13_training/03_search_space.py) use a relative threshold of 0.0005 and a confirmation epoch multiplier of 1.5.

The **Apply Best** control copies the selected configuration to the desktop. A complete fit on the original training groups gives the learning curves for that configuration at the full sample size. The baseline and selected run should use the same validation support, especially for sparsely observed quantities.

## Live artifacts

For a checkpoint at `<parent>/<stem>.pt` the trainer writes per-epoch records in `<parent>/train/<stem>/`. The main argon fit uses `build/cluster-example/train/model/`, while `model.pt` stores the state selected by the validation score. An exponential moving average smooths the states passed to validation. Its default coefficient is 0.98, with 0.9 in the example and zero selecting the live parameters.

**Table 9. Files saved with epoch histories.** Each numbered checkpoint and its metrics refer to the same validation epoch.

| Saved item | Interpretation |
| --- | --- |
| `epoch_0001.pt` and subsequent files | Validated states for comparing epochs |
| `multitask_metrics_history.json` | Losses, target MAEs, solver residuals, physical diagnostics and selection terms |
| `force_stats_history.json` | Force statistics and changes with epoch |
| `memory_history.json` | Resident and device allocations over the run |
| `plots/` when plotting is enabled | Regression, force norms, MAEs, residuals and memory histories |

The full and clipped scatter plots expose isolated large residuals and the central part of each distribution at different scales. For a coupled fit, the charge and polarization residuals measure the inner solves while the electric and spin traces follow the feedback steps. The desktop also retains separate histories for the observed stress and orbital components.

The cluster example saves numerical histories with plots disabled. The following calculation reconstructs the two-term validation score and retrieves the loss for the selected state.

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

### Symmetry and derivative residuals

An energy fit can be tested on a second representation of a held-out configuration without another reference calculation. Transform the cell together with the atoms, rotate axial spins with the parity factor and compare the resulting forces in the original frame. The [symmetry checks](REPRODUCIBILITY.md#symmetry-and-derivatives) include improper rotations, which exchange the signs of polar and axial channels differently.

A strain or field perturbation also tests the derivative of a learned quantity in its physical units. Keep the polarization branch and the neighbor images continuous, then halve the perturbation until the change in the derivative is smaller than the desired resolution. For a smooth energy, the leading central-difference truncation error falls by a factor of four on halving the step. Roundoff eventually grows as the two energy values approach one another.

### Agreement between PyTorch and MLX

A comparison of [forward values and parameter gradients](MLX_BACKEND_AND_PARITY.md#measured-differences) uses the same batch, parameter state and loss weights. The force loss also probes mixed derivatives, making its gradient sensitive to precision in the charge and polarization solves. Comparing the two terms in the validation score separately reveals which prediction changed when a different precision selects a neighboring epoch.

## Molecular and periodic reference calculations

The same validation criterion can favor different checkpoints as the number of available molecules changes. In the [molecular response fits](BENCHMARKS.md#molecular-response-on-the-larger-sample), the smaller test set is a strict subset of the larger one. Evaluating both fits on those shared coordinates separates changes in the fitted model from differences in the test population. Averaging residuals by molecular identity also shows how many independent molecules support a difference in component error.

Forces and torques from a common energy constrain distinct derivatives. The [ethanol calculation](BENCHMARKS.md#torsional-torque-in-ethanol) projects the Cartesian forces onto a rotation that preserves adjacent bond lengths and angles. In [nickel oxide](BENCHMARKS.md#charge-transfer-and-magnetic-order-in-one-energy), spin rotations probe the transverse magnetic field while oxygen displacements probe the sensitivity of exchange to the ligand positions. Comparing separate fits measures the change in predictive accuracy. Holding the learned weights fixed and suppressing the charge or spin inputs measures the dependence of the predicted forces on each feedback path.

The electric response calculations exchange the roles of field and displacement. A pair of water cells with identical nuclear positions isolates the electronic dipole increment induced by the applied field. Displacing a crystal sublattice at fixed field instead probes the Born effective charge.

## Memory behavior

Training on forces, stress or Born tensors retains intermediate values for differentiation through a physical derivative. Host storage for structures, labels and neighbor lists can also be appreciable before any tensor reaches the device. Measuring those contributions independently distinguishes the number of records in the archive from the size of a single differentiation graph.

### Host storage and topology reuse

Both canonical and composite HDF5 archives support streaming. By default, atom ranges, group assignments, masks and element metadata remain in memory while the loader reads structures and labels for the current batch. The packed OMat24 reader combines adjacent requests into contiguous spans of the underlying atom arrays.

For a given source, selection, cutoff and graph implementation, the [topology cache](../kernel/02_archives/02_topology.py) stores the exact neighbor indices and periodic shifts. Each epoch reads these arrays through memory maps, reusing the expensive search for periodic images.

The [training loader](../kernel/15_execution/02_sampling.py#L576) prefetches two batches in a CPU thread for streamed data without worker processes. On CUDA, the loader keeps worker processes alive between epochs when the runtime supports persistent workers. Apple Metal Performance Shaders (MPS) can use cached edge counts to limit the number of edges per derivative batch. The option `--no-stream-hdf5` materializes the selected structures for comparison, while the extXYZ reader materializes its frames during parsing.

The [loading experiment](../tools/benchmarks/loading.py) iterates over the 4,539 training and 627 validation structures of Neo Tiny in archive order. At a cutoff of 5 Å these 353,766 atoms generate 14,197,588 directed edges. Disabling prefetch and worker processes isolates the cost of collation on a single CPU thread. A pass produces 646 batches of at most eight structures. The program checks that atom indices, coordinates, edges and image shifts agree across all three paths.

```bash
python3 tools/benchmarks/loading.py neo_tiny_l1_l2_l3.h5 \
  --repeats 3 --out build/loading.json
```

**Table 10. Data preparation and batching on an Apple M5 Max.** The [measurement record](assets/experiments/loading.json) reports the medians of three independent processes per path. Preparation includes reading split information and building or opening the graphs. The batching time excludes the digest check. The resident set size (RSS) increase is the difference between the process high-water marks after the pass and before preparation.

| Graph storage | Preparation (s) | Batching (s) | Increase in peak RSS (MiB) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Resident graphs | 46.575 | 3.200 | 1122.7 | 1745.9 |
| Streaming, build cache | 35.009 | 6.451 | 399.1 | 1012.8 |
| Streaming, reuse cache | 0.054 | 6.437 | 92.3 | 726.9 |

The 45.17 MiB cache stores two one-byte local site indices for every edge. Only 5,648,146 edges carry a nonzero translation, so the cache stores a two-byte row index and a one-byte dictionary code for those edges. A total of 74,232 three-component translations in double precision supply the dictionaries for individual structures. Memory mapping lets the loader access only the ranges selected for the current batch.

A full pass with resident graphs took 3.20 s, about half the time needed to assemble graphs from the cache. The cache reduced peak memory by about 1 GiB when reused and opened in 0.054 s. With these median costs, opening an existing cache saves time over the first fourteen passes. A fifteenth pass brings the cumulative batching cost above that of retaining the graphs in memory. This comparison covers preparation and collation at a fixed graph, before any model evaluation.

### Memory retained between epochs

The process high-water mark records the largest resident allocation since startup, including file-backed pages and temporary arrays. A persistent increase in the live device allocation after an epoch has a different interpretation. On Apple hardware, `memory_history.json` separates active tensors from cached storage that the allocator can reuse. Comparing those values at the same point in successive epochs controls for the extra work of validation and checkpoint export. The [timing measurements](MLX_BACKEND_AND_PARITY.md#computational-cost-and-scaling) hold the graph size fixed within each series.

## Interpreting a fitted model

The radial force in Figure 1 measures the local slope along one collective coordinate. For a spin system the corresponding angular derivative is a torque. Comparing force and torque along prescribed paths identifies where two configurations of similar energy respond differently to small distortions.

For a band or phonon branch the mean energy and the dispersion enter the squared error separately. Match the branches on the same wave vector grid and let $`d_j`$ be the predicted energy minus the reference energy at point $`j`$. For weights $`w_j`$ that sum to one,

```math
\bar d=\sum_j w_j d_j,\qquad
\sum_j w_j d_j^2=\bar d^{\,2}+\sum_jw_j(d_j-\bar d)^2 .
```

An energy offset changes only the first term. The second measures the error in dispersion along the branch. For [phonons](QUANTUM_BAND_AND_EPC.md), enlarging the supercell at fixed wave vectors changes which real-space translations enter the force constants while preserving the sampling weights.

In molecular dynamics the interval between stored configurations sets the time resolution of force and energy traces. The [calculation record](REPRODUCIBILITY.md#publication-checklist) associates each trajectory with its integration step, duration, initial state and model parameters.
