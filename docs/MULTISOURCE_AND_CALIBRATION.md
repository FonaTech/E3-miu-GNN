# Combining energy references and calibrating electronic response

Displacing an atom at fixed electronic charge changes the energy of its bonds to the neighboring atoms. Two electronic structure methods can agree on that difference even when they assign different absolute energies to the system. A reaction energy assembled across both methods can inherit the entire discrepancy in the reference energies.

Cell replication raises a separate issue when the input structure carries a net charge. Doubling a charged wire at fixed carrier density doubles its charge, whereas adding vacuum around the wire leaves both quantities unchanged. In Figure 1 the [archive fields](DATASETS.md#canonical-ragged-hdf5) identify the electronic reference, periodic axes, charge state and observed properties independently for each structure.

![Energy alignment, charge conditioning, observation masks and training thresholds.](assets/proposal/multisource-0d-3d-contract.png)

**Figure 1. Reference alignment and electronic classification across molecular and periodic archives.** Elemental offsets align the energy zeros, while charge per atom preserves the local input under cell replication. Observation masks select the terms that contribute to a gradient update. The threshold for reporting a vanishing gap follows from the training scores and remains fixed during evaluation.

## Aligning energies at fixed composition

An elemental change of reference adds the same energy to every configuration with the same atom counts. Within one convention, the correction also cancels in a balanced reaction because the reactants and products contain equal numbers of each element. Different conventions for the two sides can leave a residual even after balancing the reaction.

For example, consider the formation of one sheet of $`\mathrm{WS}_2`$ from elemental solids at a common electronic reference. A shift of $`c_{\mathrm W}`$ per tungsten atom and $`c_{\mathrm S}`$ per sulfur atom adds $`c_{\mathrm W}+2c_{\mathrm S}`$ to both sides per formula unit. Changing the reference for the sheet alone adds that entire quantity to its formation energy.

The [reference fit](../kernel/02_archives/01_energy_references.py#L77-L188) groups observed training energies by `energy_reference`. Calculations in different files can share an energy zero, while a single file can include several electronic structure methods. Changes to pseudopotentials, exchange and correlation or elemental corrections can require distinct identifiers even for the same material.

### Shared atomic energies

The [canonical atomic fit](../kernel/02_archives/01_energy_references.py#L3-L53) estimates a common set of elemental energies from the total energies of the training structures. Row $`g`$ of the matrix $`A`$ counts the atoms of each element, and $`E_g`$ is the corresponding cell energy. With $`\mu`$ equal to the median training energy per atom, the fit minimizes $`\lVert Ab-E\rVert^2+\lambda_0\lVert b-\mu\mathbf 1\rVert^2`$ over the elemental coefficients $`b`$.

```math
\begin{aligned}
(A^{\mathsf T}A+\lambda_0 I)b
 &= A^{\mathsf T}E+\lambda_0\mu\mathbf 1,\\
\sqrt{\lambda_0}
 &= \max\left(10^{-12},10^{-3}\sigma_{\max}(A)\right).
\end{aligned}
\tag{1}
```

The scale of the penalty follows the largest singular value of the composition matrix. For a collection of pure water cells, the energies constrain only the combination $`2b_{\mathrm H}+b_{\mathrm O}`$ per molecule. The prior selects the remaining component even when both bond lengths and angles vary throughout the sample.

Cell size affects this fit through the total energy residual. For equal errors per atom, doubling the number of atoms quadruples the squared residual in the shared fit. The subsequent estimate of the difference between reference conventions gives the two records equal weight.

### Common shifts and source-specific corrections

For reference $`s`$, dividing each count vector and its energy by the number of atoms produces the fractions $`x_g`$ and energy per atom $`y_g`$. The $`m_s`$ rows of $`X_s`$ collect these fractions, and the corresponding entries of $`y_s`$ collect the energies. Their mean residual against the shared fit gives the common shift $`d_s`$ about which the elemental corrections $`u_s`$ vary.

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

A single structure determines a mean shift but supplies no compositional contrast, so the [solver](../kernel/02_archives/01_energy_references.py#L86-L120) sets $`u_s=0`$ for that reference. For multiple structures, the linear system retains the $`k_s`$ elements that occur in the group. The maximum $`a_s`$ and mean $`c_s`$ of the retained diagonal entries of $`G_s`$ determine the ridge strength.

```math
\lambda_s =
\begin{cases}
10^{-6}\max(1,a_s), & m_s\ge 2k_s,\\
\max\left(0.05,\dfrac{k_s}{m_s}\max(0.05,c_s)\right),
 & 1\lt m_s\lt 2k_s .
\end{cases}
\tag{3}
```

The regularizer acts most strongly along directions with little variation in composition. A nonzero singular value $`\sigma`$ of $`X_s`$ gives a factor $`\sigma^2/(\sigma^2+\lambda_s)`$ multiplying the unregularized correction in the corresponding direction. Each component orthogonal to the span of the observed composition vectors retains its shifted baseline.

The [energy readout](../kernel/11_energy/01_potential.py) looks up each fitted coefficient by atomic number. Each entry already includes the common baseline, so its value enters the atomic sum directly. The separate `__default_shift__` entry stores only the difference $`d_s`$ needed for a species missing from that group.

**Table 1. Atomic contributions to the energy reference.** The shared model table contains every element in the calculation. A reference group may cover only a subset of those elements. The last row applies when the training set supplies no offset for that group.

| Training information for element Z and reference s | Coefficient entering the atomic sum |
| --- | --- |
| Element represented in a fitted group | Shared elemental energy plus common shift and fitted elemental deviation |
| Element absent from this group but present in the model | Shared elemental energy plus common shift |
| No fitted entry for the group | Shared elemental energy |

The [training loop](../kernel/15_execution/03_training_loop.py#L868-L883) enables `fit_energy_reference_offsets` by default and gives priority to an explicit coefficient table. Both the [streaming](../kernel/02_archives/01_energy_references.py#L122-L188) and [in-memory](../kernel/02_archives/01_energy_references.py#L191-L236) paths omit the additional fit when all observed training energies share one reference. The independent `source_identity` field locates the file for [topology reuse](../kernel/02_archives/01_energy_references.py#L239-L260).

Separating [physical parents](DATASETS.md#partitioning-related-structures) before the fit keeps a strained cell and its equilibrium geometry in the same partition. Neighboring points on a distortion path carry nearly identical information about the source offset. A shift inferred from the entire path would already include the energy residual of any point later assigned to validation.

The rows used to estimate a reference can outnumber those sampled for gradient updates. In the [integrated sheet calculation](../tests/test_kernel_regression.py#L10224-L10255), the full eligible training partition determines the offsets before the loader limits the number of foundation structures. The [packed OMat24 curriculum](DATASETS.md#composite-packed-tiers) retains the foundation energy convention and masks energies in the embedded response data during joint training.

### Consequences for derivatives

At fixed composition and charge, the reference energy is constant under displacement, homogeneous strain and spin rotation. Its derivatives vanish in the forces, stresses, magnetic fields and Hessian at fixed model weights. The correction can change the energies entering a training loss and thereby affect the parameters learned during optimization.

A common distortion path separates a change of energy zero from a change of bonding. Let $`R_i(t)`$ describe the trajectory of atom $`i`$ at fixed cell and field in two calculations labeled A and B. Differentiating the difference between their aligned energies connects its slope to a force measurement.

```math
\frac{\mathrm d}{\mathrm dt}\left(E_{\mathrm A}-E_{\mathrm B}\right)
= -\sum_i\left(\mathbf F_i^{\mathrm A}-\mathbf F_i^{\mathrm B}\right)
\cdot\frac{\mathrm d\mathbf R_i}{\mathrm dt}.
```

Only the component of the force difference parallel to the chosen displacement contributes to this slope. A scan along several independent directions can resolve differences hidden by a single symmetry direction. Near a shared stationary point, a difference in curvature likewise survives alignment and can change the corresponding vibrational frequencies. Reproducing two different forces on identical nuclei requires a method label that can modify the interactions themselves.

## A controlled test with an unseen element

Consider a model with shared elemental energies of −5 eV for silicon and −4 eV for sulfur. Two synthetic structures each contain two silicon atoms, with reference B raised by 0.4 eV per atom relative to A. The single B observation fixes its common shift and transfers that shift to sulfur.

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

The resulting coefficient for sulfur in B is −3.6 eV per atom. The silicon observations alone cannot determine how closely sulfur follows the same offset. A test on a compound containing the missing species exposes the resulting error.

The [synthetic composition experiment](assets/scripts/generate_kernel_figures.py#L920-L969) takes 120 samples per reference from a model of silicon, sulfur, molybdenum and tungsten. For each element, the sampled count ranges uniformly from zero to three, with tungsten excluded in C and D. Two silicon atoms replace an empty draw, and Gaussian noise with standard deviation 0.03 eV per atom perturbs the training energies.

All four calculations use elemental energies of $`(-5.42,-4.13,-10.85,-12.96)`$ eV in the order Si, S, Mo and W. The rows of the following matrix give the prescribed shifts in the same order, in electronvolts per atom. In C and D the last column enters the test energy but has no effect on any training observation.

```math
\begin{array}{c|rrrr}
 & \mathrm{Si} & \mathrm{S} & \mathrm{Mo} & \mathrm{W}\\
\hline
\mathrm A & 0 & 0 & 0 & 0\\
\mathrm B & -0.62 & -0.58 & -0.66 & -0.60\\
\mathrm C & 0.38 & 0.41 & 0.34 & 0.39\\
\mathrm D & -1.15 & -1.10 & -1.22 & -1.18
\end{array}
```

Each reference assigns a known energy to a single formula unit of tungsten disulfide. The [numerical record](assets/generated/figure_provenance.json) reports the absolute error per atom against this value after fitting the noisy compositions with random seed 42. In A the shared baseline is exact by construction, so the scatter in the training energies introduces a small error.

**Table 2. Absolute errors for synthetic tungsten disulfide energies.** The shared reference uses the prescribed elemental baseline. Both fitted estimates use identical coefficients for every observed element. They differ only in the offset applied to tungsten in C and D.

| Absolute error in eV per atom | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Shared reference | 0.00000 | 0.58667 | 0.40333 | 1.12667 |
| Fitted coefficients with zero shift for absent elements | 0.00799 | 0.00184 | 0.13606 | 0.38577 |
| Fitted coefficients with common shift for absent elements | 0.00799 | 0.00184 | 0.01027 | 0.00065 |

![Reference errors, charge scaling under replication and target sensitivity.](assets/generated/multisource-alignment-and-charge.png)

**Figure 2. Energy offsets, cell replication and target scales.** In panel a, the error axis is linear below 0.001 eV per atom and logarithmic above it. Panel b compares a primitive cell with a supercell carrying four times its charge. Panel c gives the local sensitivity of a transformed target to a change in its physical value.

For a formula unit of $`\mathrm{WS}_2`$, the transferred tungsten offset changes the predicted energy per atom by $`d_s/3`$. The signed residual per atom is $`(\Delta b_{\mathrm W}+2\Delta b_{\mathrm S})/3`$, where each $`\Delta b`$ denotes the fitted coefficient minus its prescribed value. The absolute errors in Figure 2a depend on the relative signs of these two contributions.

In D the tungsten contribution is +20.73 meV per formula unit, while the two sulfur atoms contribute −22.68 meV together. This cancellation leaves an absolute error of 0.65 meV per atom. In C the corresponding terms have the same sign, leaving 10.27 meV per atom even after transfer of the common shift.

## Charge and cell replication

A charge state distinguishes electronic configurations that have identical nuclear positions. Immediately before the energy readout, the [local charge descriptor](../kernel/03_backbone/07_readout.py#L70) maps $`(Q/N,1)`$ to a scalar feature increment through a bias-free linear transformation. Both [PyTorch](../kernel/11_energy/01_potential.py) and [MLX](../kernel/12_mlx/04_propagation.py#L400-L443) add this increment to the local features of every atom.

The map starts at zero and can learn a constant contribution even for a neutral system. With `condition_charge=None`, the [training scan](../kernel/15_execution/03_training_loop.py#L528-L560) enables the map if a finite training charge exceeds $`10^{-6}`$ elementary charges in magnitude. An explicit `True` or `False` fixes this choice independently of the sample, and prediction assumes neutrality when the net charge is absent.

Replicating a periodic cell $`m`$ times at fixed charge density multiplies its atom count and net charge by the same factor. Every site retains both its local environment and its charge descriptor. The sum of equivalent site energies then scales with the number of copies.

```math
\frac{mQ}{mN}=\frac{Q}{N},
\qquad
E_{\mathrm{local}}^{(m)}(mQ)=mE_{\mathrm{local}}^{(1)}(Q).
\tag{4}
```

The [replication test](assets/scripts/generate_kernel_figures.py#L990-L1036) compares a two-site silicon–oxygen sheet with a $`2\times2`$ supercell at 21 primitive charges between −2 and +3 elementary charges. The charge map varies the local features while the atom positions remain fixed. The example uses seed 19 and charge weights spaced uniformly between −0.18 and 0.24. Disabling the response terms isolates the contribution of the local energy, which spans 0.18015 eV over the sweep.

In double precision the largest difference between the primitive energy and one quarter of the supercell energy was $`1.11\times10^{-16}`$ eV. Holding the net charge fixed during replication would instead dilute the carriers over a larger cell. In a coupled calculation, the [charge equilibration solve](PHYSICS.md#electrostatics-and-polarization) distributes the prescribed total charge among sites according to their local chemical environments.

## Boundary conditions and physical units

The [periodic geometry](../kernel/04_geometry/01_geometry.py) sets the measure that converts an extensive derivative to a material response. Stretching a wire changes the length conjugate to its axial tension, whereas changing the transverse vacuum leaves this length fixed. The corresponding measure for a sheet is the area spanned by its two periodic vectors.

**Table 3. Transformations of reference labels under changes of cell.** A repeated cell contains $`m`$ identical motifs. The [mechanical and electric units](PHYSICS.md#mechanical-normalization) refer to the physical periodic subspace. These transformations assume the same physical state and electrostatic boundary.

| Change in representation | Extensive quantities | Quantities preserved |
| --- | --- | --- |
| Replicate along a periodic axis | Energy, total charge and cell polarizability scale by $`m`$ | Energy and charge per atom, stress and reduced polarizability |
| Add vacuum along an open axis | The physical cell response retains its value in the isolated limit | Periodic measure and number of sites |
| Rotate the structure and cell together | Vector and tensor components rotate with the frame | Scalar energy, stress eigenvalues and tensor norms |

![Vacuum dependence, sheet stiffness and classification of synthetic scores.](assets/generated/dimensional-mechanics-and-calibration.png)

**Figure 3. Variations in geometry and electronic classification at fixed parameters.** Panel a changes the height of the simulation box, while panel b changes the in-plane geometry. The ×2 markers identify pairs of overlapping points. The vertical line in panel c locates the threshold selected on the training scores.

The [vacuum calculation](assets/scripts/generate_kernel_figures.py#L1112-L1152) keeps a three-site sheet centered at nine box heights between 12 and 32 Å. The reduced in-plane polarizability $`\alpha_{xx}`$ and sheet stiffness $`C_{11}`$ each have zero numerical spread in double precision. Volume normalization would reduce the response to 37.5% of its initial value at the largest height.

In the [distortion calculation](assets/scripts/generate_kernel_figures.py#L1171-L1205), the [elastic readout](../kernel/04_geometry/04_elasticity.py#L3-L24) combines isotropic and angular terms into a symmetric Mandel matrix. Its coefficients determine the sign of each eigenvalue. The example fixes the model seed at 31, sets the two scalar biases to 2.4 and 0.85, and varies the geometry seed from 100 through 111.

The lowest eigenvalue ranges from 7.91 to 9.43 N/m for cell areas between 8.51 and 10.14 Å². Multiplying each eigenvalue by its area recovers the cell coefficient for the softest normalized strain mode. In this conversion one electronvolt per square angstrom corresponds to 16.02176634 N/m. The resulting interval of 5.00783 to 5.00792 eV shows that area normalization accounts for nearly all the trend in panel b of Figure 3.

## Supervision with sparse labels

Increasing the number of energy and force observations can make a particular response harder to sample. In the [Neo inventory](DATASETS.md#observations-by-target), Standard contains 46,414 structures and Large contains 613,267. Each inventory includes 662 structures with Born effective charges.

For $`r`$ observed structures among $`N`$ records, a uniform draw of $`b`$ distinct records misses that observable with probability $`\binom{N-r}{b}/\binom{N}{b}`$. A draw of 64 from the complete inventories would miss Born charges with probabilities of 39.85% in Standard and 93.32% in Large. Actual training batches draw from the eligible training partition, whose label frequencies govern the opportunities for joint supervision.

### Allocation within a batch

The [batch sampler](../kernel/15_execution/02_sampling.py#L3-L163) uses masks for forces and stresses to determine the mechanical strata. During joint or response training, selected auxiliary targets enter the ordering when their weights are positive and their coverage falls below half the sample. These targets include optical spectra, ionic and relaxed polarizabilities, sheet stiffness and binding energy per area.

Born charges enter the response loss through their observation masks. The selection of structures and source archives determines their frequency in an epoch. A larger fraction of periodic structures with stress data need not increase this frequency.

For a sample with both gap classes, the [ordering routine](../kernel/17_interfaces/03_sheet_training.py#L56-L92) places one member of each class in as many batches as possible. The remaining structures occupy the open places subject to capacity and edge limits. Suppose sixteen structures include three with a measured zero gap. When four batches of four exhaust the sample without replacement, at most three batches can contain both classes. Distributing the three zero-gap examples among separate batches preserves the frequency of each class over the epoch.

Force sampling also depends on the magnitude of the largest observed atomic force in each structure. The [force strata](../kernel/13_training/05_force_weights.py#L3-L65) group structures by periodic rank, configuration type and this maximum norm. The quiet interval extends through 0.01 eV/Å, and the high-force interval begins at 0.5 eV/Å.

The `balance_force_stress_batches` option controls batch ordering. With `stratify_force_weights=None`, the same switch controls the relative importance of force observations in the training objective. Setting `stratify_force_weights=False` preserves the supplied weights while allowing the sampler to balance batches.

When force weighting is active, $`a_i`$ counts atoms with observed forces in structure $`i`$. Within its batch, $`n_h`$ counts structures with force observations in stratum $`h`$ and $`n_{\max}`$ is the largest such count. For atom $`j`$ the original confidence weight $`w_{ij}`$ enters the training objective with the following adjustments.

```math
w'_{ij}=\frac{w_{ij}}{a_i}
 \min\left(4,\sqrt{\frac{n_{\max}}{n_{h(i)}}}\right).
\tag{5}
```

Dividing by the number of observed atoms gives each structure the same aggregate weight for uniform confidence within one stratum. A stratum with one structure receives a factor of three when the largest stratum has nine. The upper bound of four limits the contribution of isolated configurations, while validation reports errors per observed force component in physical units.

### Robust residuals and target scales

An error of one cubic angstrom represents a different fraction of the electronic polarizability in a small molecule and a large cluster. The [auxiliary loss](../kernel/13_training/08_optical_losses.py#L214-L265) compares a transformed prediction with a separately transformed target. For a positive scale $`s`$, the derivative of this transformation determines the local sensitivity to a change in the target.

```math
f_s(y)=s\,\mathrm{asinh}(y/s),
\qquad
f'_s(y)=\frac{1}{\sqrt{1+(y/s)^2}} .
\tag{6}
```

Small values retain their original scale because the slope approaches unity near the origin. At ten times the scale, the slope has fallen to about 0.10 in Figure 2c. For two large positive values the transformed difference approaches $`s\log(\hat y/y)`$, so equal fractional errors incur comparable penalties.

**Table 4. Compression scales for observed polarizabilities.** Periodic rank fixes the units of each column. The `polarizability_asinh_scales` setting can override the [default scales](../kernel/13_training/05_force_weights.py#L144-L148) separately for each response. A distinct Huber scale sets the crossover between quadratic and linear penalties on the transformed difference.

| Reduced response | Molecule (Å³) | Wire (Å²) | Sheet (Å) | Bulk (dimensionless) |
| --- | ---: | ---: | ---: | ---: |
| Electronic | 10 | 5 | 10 | 5 |
| Ionic | 10 | 5 | 5 | 2 |
| Relaxed | 25 | 15 | 5 | 8 |

The areal binding energy uses a compression scale of 50 meV/Å² and a Huber scale of 5 meV/Å². This separation allows the loss to respond quadratically to small errors near weak binding. In strongly bound structures the logarithmic dependence reduces the contribution from a given absolute energy error.

For sheet elasticity, applying the Huber penalty to the root mean square of the observed Mandel residuals preserves rotation invariance for a complete tensor. A rotation of the in-plane axes mixes its entries through an orthogonal transformation, leaving the Frobenius norm fixed. The [elastic consistency term](../kernel/13_training/07_elastic_losses.py#L3-L101) compares the predicted response with the curvature of the energy along sampled strain directions.

Spectral broadening can move part of an interband resonance below the nominal absorption edge in the reference calculation. The [subgap loss](../kernel/13_training/08_optical_losses.py#L112-L190) integrates both spectra over observed intervals and penalizes excess weight above this reference tail. For a bulk crystal the static normalization uses the dielectric increment after subtracting the identity contribution.

## Selecting a metal threshold on the training split

The electronic prior estimates a probability of zero gap and a continuous gap conditional on the material being gapped. A probability at or above the reporting threshold $`\tau`$ yields a zero gap. Otherwise the reported gap takes the continuous estimate.

The [class mask](../kernel/01_foundations/06_hdf5.py#L405-L412) assigns an observed zero to the metallic class and values above $`10^{-4}`$ eV to the gapped class. A strictly positive value at or below that resolution remains unclassified. The [single-class check](../kernel/15_execution/03_training_loop.py#L1002-L1040) disables `w_zero_gap` when exactly one class occurs, retaining the applicable positive-gap and onset objectives.

The primary band gap and the gap in the independent-particle approximation (IPA) can refer to different electronic calculations. When both describe the same energy axis, an observed primary gap takes precedence over the IPA label. On separate axes, a zero primary gap and a resolved positive IPA gap contribute one observation to each class.

The [classification objective](../kernel/13_training/08_optical_losses.py#L66-L111) weights the mean score for each class by its observed fraction. For a constant predictor, the binary log loss reaches its minimum at the observed fraction of metals. One metal per three insulators therefore favors a metallic probability of one quarter. The choice of a reporting threshold depends separately on the costs of missing a metal and misclassifying a gapped material.

### Training scores and the decision rule

The true-positive rate (TPR) counts the fraction of zero-gap structures correctly identified as metallic. The false-positive rate (FPR) counts the fraction of gapped structures assigned to that class. Giving the two class recalls equal weight defines balanced accuracy (BA), which ranks thresholds in the same order as Youden’s statistic $`J`$.

```math
\begin{aligned}
J(\tau) &= \mathrm{TPR}(\tau)-\mathrm{FPR}(\tau),\\
\mathrm{BA}(\tau)&=\tfrac12\left[1+J(\tau)\right].
\end{aligned}
\tag{7}
```

The [calibration routine](../kernel/13_training/07_elastic_losses.py#L607-L645) evaluates 71 thresholds between 0.15 and 0.85 in steps of 0.01. Several thresholds can assign identical classes to every observed structure. Ties in balanced accuracy favor a lower false-positive rate among positive gaps below 0.25 eV. Further ties favor proximity to 0.5 and finally the larger threshold.

The [epoch loop](../kernel/15_execution/03_training_loop.py#L2928-L2942) pools training scores when `gap_threshold_mode="calibrated"` and selects a threshold if both classes occur across the epoch. Validation applies the resulting threshold unchanged, and the selected model stores it alongside the other calibration parameters. The alternative `gap_threshold_mode="fixed"` uses `gap_fixed_threshold`, whose default is 0.5.

A separate `carrier_threshold` controls the continuous dependence of the [carrier response](../kernel/05_response/01_electronic_prior.py#L355-L359) on the IPA metallic probability. A [fixed-probability calculation](../tests/test_kernel_regression.py#L8680-L8698) sets the probability to 0.5 and moves the reporting threshold from 0.2 to 0.8. This switches the assigned class while leaving the Drude weight, screened spectrum and direct gap unchanged.

### Worked calibration experiment

The [synthetic score experiment](assets/scripts/generate_kernel_figures.py#L1227-L1249) in Figure 3c draws normally distributed logits within each class and converts them to probabilities. The two samples have slightly different means and widths but the same proportion of metals. A constant positive gap of 1 eV isolates the effect of classification on the reported point estimate.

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

**Table 5. Synthetic classification counts at the training optimum.** The training sample contains 300 zero gaps and 900 positive gaps. The independent sample preserves these proportions with 80 zero gaps and 240 positive gaps. Each row uses the threshold selected on the training sample.

| Population | Correct zero | Missed zero | False zero | Correct positive |
| --- | ---: | ---: | ---: | ---: |
| Training | 285 | 15 | 49 | 851 |
| Held out | 78 | 2 | 31 | 209 |

The training maximum of $`J=0.89556`$ occurs at $`\tau=0.47`$. On the independent sample, the difference between the true-positive rate of 78/80 and the false-positive rate of 31/240 gives $`J=0.84583`$. The two class error rates of 2.50% and 12.92% correspond to a balanced accuracy of 0.92292.

Raising the threshold to 0.48 would correct four false metallic assignments in the independent sample without losing a true metal. In the training sample the same change would miss two more metals while correcting four false positives. These shifts bring the training and independent values of $`J`$ to 0.89333 and 0.86250, respectively.

Changing the decision threshold leaves the Brier score fixed because it measures the mean squared probability error before classification. The scores here are 0.06255 for training and 0.07946 for independent evaluation. The positive-gap mean absolute error uses the continuous estimate, while the errors within gap intervals use the reported point estimate.

In a model fit, validation scores guide [checkpoint selection](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) after the training scores determine the threshold. The [synthetic experiment](REPRODUCIBILITY.md#calculations-behind-the-figures) specifies both samples through a random seed. For a trained model, the partition identifiers distinguish the validation parents from the independent test population. Applying the stored energy shifts, probability temperature and thresholds to that population gives the final test scores.
