# Combining energy references and calibrating electronic response

**Yufeng Zhan and Guohua Hu**

Two electronic-structure calculations can agree on the forces in a crystal and assign different zeros to its total energy. A second ambiguity arises when one archive represents the crystal by a primitive cell and another uses a charged supercell. Comparing these energies requires a common reference and an explicit account of the cell size and charge state.

Figure 1 follows the molecular and periodic records from their source files to the held-out evaluation. The [archive fields](DATASETS.md#canonical-ragged-hdf5) store the reference, charge, periodic axes and observations separately. The horizontal position of a target in a mask specifies the observable, while the switch below it determines whether it enters the loss.

![Archive labels, reference alignment, charge per atom, selective supervision and threshold calibration.](assets/proposal/multisource-0d-3d-contract.png)

*Figure 1. Physical inputs and observed targets.* The left columns specify energy references and charge states. The right column applies a threshold fixed by the training scores to a separate set of structures.

## Aligning energies at fixed composition

Two structures with the same composition receive the same elemental correction, so their energy difference is independent of that correction. A balanced reaction also cancels the elemental zeros when every term uses a consistent reference. Mixing conventions across reactants and products can leave a residual even in a stoichiometrically balanced equation.

The [reference fit](../kernel/02_archives/01_energy_references.py#L77-L188) groups observed training energies by the `energy_reference` identifier supplied for each structure. A source can contain several references, and trajectories from different archives can share one convention. Distinguish the functional, pseudopotentials and applied corrections whenever these define different energy zeros.

### Shared atomic energies

The [canonical atomic fit](../kernel/02_archives/01_energy_references.py#L3-L53) uses a design matrix A with one row of **element counts** for each observed training structure. The corresponding entry of E is the total cell energy. In Eq. (1) the vector b contains the shared elemental energies, and the prior μ is the median training energy per atom.

```math
\begin{aligned}
(A^{\mathsf T}A+\lambda_0 I)b
 &= A^{\mathsf T}E+\lambda_0\mu\mathbf 1,\\
\sqrt{\lambda_0}
 &= \max\left(10^{-12},10^{-3}\sigma_{\max}(A)\right).
\end{aligned}
\tag{1}
```

The largest singular value of the count matrix sets the scale of the regularizer. A set of geometries with one stoichiometry determines only one linear combination of the elemental energies. The prior fixes the remaining directions, so individual elemental coefficients retain a dependence on the reference convention.

### Common shifts and source-specific corrections

For reference s the second fit replaces element counts with **atomic fractions**. Divide the count vector and cell energy of each of its mₛ training structures by that structure's atom count. The results form the rows of Xₛ and the entries of the per-atom energy vector yₛ. A primitive cell and its replicated counterpart now carry equal weight in the mean residual. Equation (2) separates the common shift dₛ from the elemental deviations uₛ.

```math
\begin{aligned}
d_s &= \frac{1}{m_s}\sum_{g\in s}
 \left(y_g-x_g^{\mathsf T}b\right),\\
G_s &= X_s^{\mathsf T}X_s,\\
(G_s+\lambda_s I)u_s
 &= X_s^{\mathsf T}\bigl[y_s-X_s(b+d_s\mathbf 1)\bigr].
\end{aligned}
\tag{2}
```

The last solve uses a column for each element represented in the training rows of reference s. The [solver](../kernel/02_archives/01_energy_references.py#L86-L120) counts these elements as kₛ and forms the diagonal of Gₛ. For a single observation the fit estimates the common shift dₛ and sets the entire vector uₛ to zero. For larger samples let aₛ and cₛ denote the maximum and mean of this diagonal. The ridge in Eq. (3) increases the influence of the common shift in small samples.

```math
\lambda_s =
\begin{cases}
10^{-6}\max(1,a_s), & m_s\ge 2k_s,\\
\max\left(0.05,\dfrac{k_s}{m_s}\max(0.05,c_s)\right),
 & 1\lt m_s\lt 2k_s .
\end{cases}
\tag{3}
```

The [energy readout](../kernel/11_energy/01_potential.py) stores an **absolute coefficient** for each fitted element under its atomic number. The `__default_shift__` entry instead stores a **difference** from the baseline. Table 1 specifies which terms enter the atomic sum when the source lacks a coefficient for an element. Adding the shared baseline twice to a fitted entry would create a composition-dependent error.

| Training information for element Z and reference s | Coefficient entering the atomic sum |
| --- | --- |
| Element represented in a fitted group | Shared elemental energy plus common shift and fitted elemental deviation |
| Element absent from this group but present in the model | Shared elemental energy plus common shift |
| No fitted entry for the group | Shared elemental energy |

*Table 1. Reference applied to one atom.* The default shift transfers a reference zero to a species already represented by the model's element table.

The [training loop](../kernel/15_execution/03_training_loop.py#L868-L883) enables `fit_energy_reference_offsets` by default, with an explicit coefficient table taking precedence. Both [streaming](../kernel/02_archives/01_energy_references.py#L122-L188) and [in-memory](../kernel/02_archives/01_energy_references.py#L191-L236) calculations skip the additional fit when the source has a single reference. Assign explicit reference identifiers when pooling different energy conventions. The separate `source_identity` entry allows the stream to identify the file for [topology reuse](../kernel/02_archives/01_energy_references.py#L239-L260).

For a subsampled canonical stream the reference fit can use the full eligible training partition before the loader selects a subset. The [integrated sheet calculation](../tests/test_kernel_regression.py#L10163-L10196) estimates the offsets before applying a cap to the foundation rows used for gradient updates. The [packed OMat24 curriculum](DATASETS.md#composite-packed-tiers) uses its own foundation reference and masks the embedded response energies during joint optimization.

### Consequences for derivatives

At fixed composition, a reference correction stays constant under a displacement, a homogeneous strain or a change of spin. Differentiation removes this additive constant from the forces, stresses, magnetic fields and Hessian of the total energy. Two geometries with the same element counts retain their relative energy and original forces at fixed model weights.

A comparison along the same distortion path can distinguish an energy offset from a difference between electronic methods. Plot the aligned energy difference against displacement and compare its slope with the difference between the corresponding force components, including the force sign. A nonzero slope requires separate references for the underlying surfaces or a model that conditions the energy on the electronic method.

## A controlled test with an unseen element

Consider two synthetic records containing two silicon atoms each, with the energy axis of B raised by 0.4 eV per atom. The shared baseline assigns −5 eV per atom to silicon and −4 eV per atom to sulfur. One observation of B determines its common shift, which also applies to sulfur even though neither record contains sulfur.

```python
from types import SimpleNamespace
import numpy as np
from E3_miu_GNN import _fit_config_reference_offsets

rows = []
for name, shift in [("A", 0.0), ("B", 0.4)]:
    rows.append(SimpleNamespace(
        atomic_numbers=np.array([14, 14]), property_weights={"energy": 1.0},
        properties={"energy_reference": name, "energy": 2 * (-5 + shift)},
    ))
prior = np.array([-5.0, -4.0])
table = _fit_config_reference_offsets(rows, [14, 16], prior, log=lambda _: None)
assert "16" not in table["B"]
np.testing.assert_allclose(table["B"]["14"], -4.6)
np.testing.assert_allclose(prior[1] + table["B"]["__default_shift__"], -3.6)
```

The B coefficient for sulfur is −3.6 eV per atom after this transfer. Quantifying the resulting error requires a reference calculation for a composition containing the missing element.

The [larger numerical experiment](assets/scripts/generate_kernel_figures.py#L893-L944) constructs 120 compositions per reference using silicon, sulfur, molybdenum and tungsten. Tungsten appears in the training compositions of A and B and is absent from those of C and D. Independent Gaussian noise has a standard deviation of 0.03 eV per atom, with random seed 42. For each reference, Table 2 compares the known and reconstructed shifts of one WS₂ formula unit.

| Absolute error in eV per atom | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Shared reference | 0.00000 | 0.58667 | 0.40333 | 1.12667 |
| Fitted coefficients with zero shift for absent elements | 0.00799 | 0.00184 | 0.13606 | 0.38577 |
| Fitted coefficients with common shift for absent elements | 0.00799 | 0.00184 | 0.01027 | 0.00065 |

*Table 2. Synthetic tungsten disulfide energies.* The [numerical record](assets/generated/figure_provenance.json) gives the unrounded residuals. Each comparison uses one fixed test composition per reference.

Within each of C and D, the last two fits in Table 2 use the same sulfur coefficient. The separation of their bars in panel a of Figure 2 isolates the choice of tungsten coefficient within each source. The shared baseline is exact for A by construction, so fitting noisy samples introduces a small error there.

![Reference errors on synthetic tungsten disulfide, a charge-conditioned supercell and derivatives of transformed labels.](assets/generated/multisource-alignment-and-charge.png)

*Figure 2. Reference choice, cell replication and target scale.* The energy-error axis in a is linear below 0.001 eV per atom and logarithmic above it. Panels b and c show the charge response and local sensitivity of transformed labels.

For reference D the common shift reduces the error from 0.38577 to 0.00065 eV per atom. In reference C the error falls from 0.13606 to 0.01027 eV per atom. This transfer depends on how closely the unknown elemental shift follows the common offset in each synthetic source.

## Charge and cell replication

The same nuclei at the same positions can represent different charge states. The [local charge descriptor](../kernel/03_backbone/07_readout.py#L70) supplies the pair (Q/N, 1) to a bias-free linear map. The model adds the resulting vector to the scalar features immediately before the local energy readout. [PyTorch](../kernel/11_energy/01_potential.py) and [MLX](../kernel/12_mlx/04_propagation.py#L400-L440) apply this two-component map at the same point in the calculation of the local energy.

The charge map starts at zero, although its constant channel can contribute to a neutral structure after training. At the default setting `condition_charge=None`, the [training scan](../kernel/15_execution/03_training_loop.py#L528-L560) enables the map when a finite training charge exceeds 10⁻⁶ elementary charges in magnitude. Choosing `True` or `False` fixes the architecture independently of the charge states represented in the training sample. At prediction time the model assumes neutrality for an omitted charge, so a charged structure requires its net charge as input.

For equivalent periodic neighborhoods, replicating the cell m times while scaling its total charge by m leaves the descriptor unchanged. Summing the equivalent atomic contributions then gives the second equality in Eq. (4).

```math
\frac{mQ}{mN}=\frac{Q}{N},
\qquad
E_{\mathrm{local}}^{(m)}(mQ)=mE_{\mathrm{local}}^{(1)}(Q).
\tag{4}
```

The [replication test](assets/scripts/generate_kernel_figures.py#L961-L1004) uses a two-site silicon–oxygen sheet, a 2 × 2 supercell and 21 primitive charges from −2 to +3 elementary charges. The calculation isolates the ground energy in double precision with nonzero charge weights and all response terms disabled. The largest discrepancy after division by four was 1.11 × 10⁻¹⁶ eV.

Holding Q fixed while increasing the number of atoms changes Q/N and describes a different experiment. In a coupled calculation the [charge-equilibration solve](PHYSICS.md#electrostatics-and-polarization) also enforces the specified sum over site charges. The two operations constrain different aspects of the charge state.

## Boundary conditions and physical units

The [periodic geometry](../kernel/04_geometry/01_geometry.py) uses the independent periodic vectors to define the measure in Table 3. A large vacuum dimension can be numerically convenient for a sheet calculation. Counting that vacuum in the reference area would make the inferred material response depend on a simulation setting.

| Periodic rank | Measure | Mechanical target | Reduced electronic response |
| --- | --- | --- | --- |
| Molecule, 0 | Unity | No bulk stress | Molecular polarizability in Å³ |
| Wire, 1 | Length of the periodic vector | Axial `stress_wire` in eV Å⁻¹ | Polarizability per length in Å² |
| Sheet, 2 | Area spanned by the two periodic vectors | In-plane `stress_sheet` in N m⁻¹ | Polarizability per area in Å |
| Bulk, 3 | Absolute cell determinant | Cauchy `stress` in eV Å⁻³ | Dimensionless dielectric increment |

*Table 3. Mechanical and electric measurements by periodic rank.* A bulk dielectric increment excludes the identity tensor. The full dielectric tensor includes it once.

Figure 3 separates changes in the simulation box from changes in the atomic structure. Panels a and b keep the model weights fixed while varying the vacuum height and the in-plane geometry, respectively. Panel c fixes the classification threshold learned from training scores and compares errors in two independent populations.

![Response to vacuum height, calculated sheet stiffness and a classifier evaluated on independent scores.](assets/generated/dimensional-mechanics-and-calibration.png)

*Figure 3. Geometry and classification controls.* Panel a varies the vacuum height and panel b varies the sheet geometry. The ×2 markers denote pairs of points that overlap at the plotted scale. The vertical line in c gives the threshold determined on training scores.

The [vacuum calculation](assets/scripts/generate_kernel_figures.py#L1084-L1136) keeps a three-site sheet centered as the box height increases through nine values from 12 to 32 Å. The in-plane components αₓₓ and C₁₁ each had zero numerical spread in double precision. Volume normalization introduces a factor of 12/32 at the largest height, leaving 37.5% of the value at 12 Å.

The [distortion calculation](assets/scripts/generate_kernel_figures.py#L1140-L1197) keeps the model weights fixed at seed 31 and uses geometry seeds 100 to 111. The twelve in-plane areas range from 8.51 to 10.14 Å². The lowest eigenvalue of the symmetric Mandel stiffness varies from 7.91 to 9.43 N m⁻¹ across these geometries. Its positivity tests the stiffness construction on this sample of distorted cells.

## Supervision with sparse labels

The [Neo inventory](DATASETS.md#observations-by-target) gives 662 structures with Born effective charges in each of Standard and Large. Increasing the total number of structures without adding such labels lowers the chance of drawing one in a random batch.

### Allocation within a batch

The [batch sampler](../kernel/15_execution/02_sampling.py#L3-L163) combines the force and stress strata with the available response labels. For a population containing both gap classes, the [ordering routine](../kernel/17_interfaces/03_sheet_training.py#L56-L92) places one member of each class in as many batches as possible. The remaining structures fill the open places in each batch. A short final batch or a limit on edges can alter the realized composition.

A sample of sixteen structures with three zero-gap records can fill four batches of four. Without repetition, the rarer class can occur in at most three of those batches. Reordering the rows distributes those observations through the epoch while retaining the empirical class frequencies before any capacity restrictions.

The [force strata](../kernel/13_training/05_force_weights.py#L3-L65) use periodic rank, configuration type and the largest observed atomic force norm. The intervals end at 0.01 eV Å⁻¹ inclusive for the quiet group and start at 0.5 eV Å⁻¹ for the high-force group. Two structures with the same maximum force can enter different strata through their periodic rank or configuration type.

The `balance_force_stress_batches` switch controls batch ordering and, when `stratify_force_weights=None`, the relative force weights in the loss. An explicit `False` retains the supplied force weights while permitting balanced batches. When enabled, the weight of an observed atom in structure i follows Eq. (5). Here aᵢ counts observed atoms, nₕ counts observed structures in stratum h of that batch and nₘₐₓ is the largest such count.

```math
w'_{ij}=\frac{w_{ij}}{a_i}
 \min\left(4,\sqrt{\frac{n_{\max}}{n_{h(i)}}}\right).
\tag{5}
```

Dividing by aᵢ prevents a large cell from acquiring extra influence simply through its atom count. A stratum represented by one structure among nine in the largest stratum receives a factor of three. The validation report counts observed force components in physical units.

### Robust residuals and target scales

A fixed absolute error in polarizability can dominate a squared loss when the reference spans several orders of magnitude. The [auxiliary loss](../kernel/13_training/08_optical_losses.py#L214-L265) compresses the prediction and target separately before comparing them. Equation (6) gives the transformation and its slope for positive scale s.

```math
f_s(y)=s\,\mathrm{asinh}(y/s),
\qquad
f'_s(y)=\frac{1}{\sqrt{1+(y/s)^2}} .
\tag{6}
```

The slope in Figure 2c falls from one at the origin to about 0.10 at ten times the scale. The transformation reduces the sensitivity to large residuals in the tails while preserving the order of the target values. The areal binding energy uses a scale of 50 meV Å⁻², and Table 4 lists the [polarizability scales](../kernel/13_training/05_force_weights.py#L144-L148) controlled by `polarizability_asinh_scales`.

| Reduced response | Molecule (Å³) | Wire (Å²) | Sheet (Å) | Bulk (dimensionless) |
| --- | ---: | ---: | ---: | ---: |
| Electronic | 10 | 5 | 10 | 5 |
| Ionic | 10 | 5 | 5 | 2 |
| Relaxed | 25 | 15 | 5 | 8 |

*Table 4. Compression scales for the observed tensors.* Each column uses the units of its own periodic measure. The comparison uses the difference between transformed values, followed by a separate residual scale.

For sheet stiffness, the loss acts on the root mean square of the observed Mandel residuals. For a fully observed tensor, this norm is invariant under rotation of the in-plane axes. Clipping each Cartesian entry separately would give a different loss after rotation. The [elastic consistency term](../kernel/13_training/07_elastic_losses.py#L3-L101) compares the response with derivatives of the potential energy.

Broadening an interband resonance spreads some of its spectral weight below the nominal absorption edge. The [subgap loss](../kernel/13_training/08_optical_losses.py#L112-L190) integrates over observed intervals and subtracts the reference tail before penalizing positive excess. For bulk data it removes the dielectric identity contribution from the static normalization. Only the observed part of the subgap region contributes to the comparison with the broadened reference.

## Selecting a metal threshold on the training split

The electronic prior estimates two quantities for each structure, a probability of zero gap and the size of a positive gap. The decision rule reports zero when the probability reaches the threshold τ and the positive estimate otherwise. The [class mask](../kernel/01_foundations/06_hdf5.py#L411-L452) marks a measured zero as metallic and a gap above 10⁻⁴ eV as gapped. A strictly positive value at or below this resolution receives neither class.

The primary band gap and the independent-particle approximation (IPA) gap can describe different electronic references. On a shared axis, a valid primary observation takes precedence over an IPA label on the same row. When the two gaps refer to distinct axes, each contributes to the training count on its own axis. The [single-class check](../kernel/15_execution/03_training_loop.py#L1001-L1040) disables `w_zero_gap` when exactly one class is present, retaining the configured weights for applicable positive-gap and onset terms.

The [classification objective](../kernel/13_training/08_optical_losses.py#L66-L111) weights the class contributions in proportion to their counts. A balanced decision statistic gives equal importance to the two conditional success rates even when one class dominates the archive.

### Training scores and the decision rule

Equation (7) uses the true-positive rate (TPR) for the fraction of zero-gap structures correctly classified as metallic. The false-positive rate (FPR) is the fraction of gapped structures classified as metallic. Maximizing balanced accuracy (BA) gives the same ordering as maximizing Youden's statistic J.

```math
\begin{aligned}
J(\tau) &= \mathrm{TPR}(\tau)-\mathrm{FPR}(\tau),\\
\mathrm{BA}(\tau)&=\tfrac12\left[1+J(\tau)\right].
\end{aligned}
\tag{7}
```

The [calibration routine](../kernel/13_training/07_elastic_losses.py#L606-L641) evaluates 71 thresholds from 0.15 to 0.85 in steps of 0.01. For equal J it first favors fewer false positives among gaps below 0.25 eV. Further ties favor proximity to 0.5 and finally the larger threshold.

In `gap_threshold_mode="calibrated"`, the [epoch loop](../kernel/15_execution/03_training_loop.py#L2927-L2944) uses scores collected from training batches when both classes occur. Validation reuses the resulting threshold with calibration disabled, and the selected model stores it with the calibration parameters. The setting `gap_threshold_mode="fixed"` uses `gap_fixed_threshold`, which defaults to 0.5.

The reporting threshold leaves the [carrier response](../kernel/05_response/01_electronic_prior.py#L284-L297) unchanged. A separate `carrier_threshold` controls the continuous dependence of the response on the IPA metallic probability. A [regression test](../tests/test_kernel_regression.py#L8622-L8639) changes the reporting threshold from 0.2 to 0.8 for a probability of 0.5. It checks that the reported class changes while the computed Drude weight, screened spectrum and direct gap stay fixed.

### Worked calibration experiment

The [synthetic score experiment](assets/scripts/generate_kernel_figures.py#L1199-L1229) in Figure 3 draws normally distributed logits for each class and converts them to probabilities. Small shifts in their means and widths distinguish the two samples. The example supplies constant positive gaps of 1 eV to isolate the decision rule from gap regression.

```python
import numpy as np
from E3_miu_GNN import _gap_validation_report

rng = np.random.default_rng(7)

def sample(n0, np_gap, mean0, sd0, mean_gap, sd_gap):
    logits = np.r_[rng.normal(mean0, sd0, n0),
                   rng.normal(mean_gap, sd_gap, np_gap)]
    gaps = np.r_[np.zeros(n0), np.ones(np_gap)]
    return gaps, np.ones_like(gaps), 1 / (1 + np.exp(-logits))

train = sample(300, 900, 1.40, 0.90, -1.60, 0.95)
held = sample(80, 240, 1.35, 0.92, -1.55, 0.98)
tau = _gap_validation_report([train], calibrate=True)["gap_threshold"]
report = _gap_validation_report([held], threshold=tau, calibrate=False)
print(tau, report["zero_gap_recall"] - report["pos_gap_fpr"])
```

Table 5 compares the predictions at τ = 0.47, the threshold that maximizes J on the training sample. The difference between the held-out true-positive rate of 78/80 and false-positive rate of 31/240 gives J = 0.84583. Averaging the two class recalls with equal weights gives a balanced accuracy of 0.92292 on this sample.

| Population | Correct zero | Missed zero | False zero | Correct positive |
| --- | ---: | ---: | ---: | ---: |
| Training | 285 | 15 | 49 | 851 |
| Held out | 78 | 2 | 31 | 209 |

*Table 5. Synthetic classification counts.* Each row uses the same threshold. The two class denominators are 300 and 900 for training and 80 and 240 for evaluation.

The gold marker in panel c of Figure 3 lies on the validation curve at the training optimum. At the adjacent threshold τ = 0.48, the training and held-out values of J are 0.89333 and 0.86250. The classifier uses the training maximum of 0.89556 at τ = 0.47.

At the training threshold, 2 of 80 held-out metals fall below the cut-off and 31 of 240 insulators receive a metallic assignment. The two class-specific error rates, 2.50% and 12.92%, enter J with equal weight.

The positive-gap mean absolute error compares the continuous gap estimate with known positive gaps. The binned errors use the point estimate after thresholding, whereas the Brier score measures squared probability error before thresholding.

Training scores determine the threshold. Validation scores determine [checkpoint selection](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint). Assess the selected checkpoint on a separate set of physical parents. Archive the split identifiers, source shifts, temperature and thresholds with the [calculation record](REPRODUCIBILITY.md#calculations-behind-the-figures).
