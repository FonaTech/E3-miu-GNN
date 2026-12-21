# Combining energy references and calibrating electronic response

**Yufeng Zhan and Guohua Hu**

Two electronic-structure calculations can agree on the forces in a crystal and assign different zeros to its total energy. The crystal can also appear as a primitive cell in one archive and a supercell in another. These differences call for separate treatments. A composition-dependent shift aligns the energies. Charge per atom specifies the charge state independently of the cell size.

![Archive labels, reference alignment, charge per atom, selective supervision and threshold calibration.](assets/proposal/multisource-0d-3d-contract.png)

*Physical inputs and measured targets.* The horizontal lines represent energy references. The squares identify available target values. The final decision boundary comes from the training split and stays fixed during evaluation.

## Aligning energies at fixed composition

The [reference fit](../kernel/02_archives/01_energy_references.py#L77) groups training structures by `energy_reference`. A group can distinguish methods within one archive. In a structure $`g`$ with $`N_g`$ atoms, let $`n_{gZ}`$ count atoms of element $`Z`$. Define the fraction $`x_{gZ}=n_{gZ}/N_g`$ and the energy per atom $`y_g=E_g/N_g`$.

A row of $`X_s`$ contains the fractions in one training structure from reference $`s`$. The vector $`b`$ contains the shared elemental energies. For the $`m_s`$ observations from that reference, the mean residual estimates the common change in energy zero,

```math
d_s=\frac{1}{m_s}\sum_{g\in s}\left(y_g-x_g^{\mathsf T}b\right).
```

The second step estimates elemental corrections $`u_s`$ around the shifted reference. For elements represented in the training rows the system is

```math
(X_s^{\mathsf T}X_s+\lambda_s I)u_s
=X_s^{\mathsf T}\left[y_s-X_s(b+d_s\mathbf 1)\right].
```

The solver uses a small ridge when the number of samples is at least twice the number of represented elements. For smaller groups the ridge increases the influence of the common shift. A single observation determines only $`d_s`$. The [energy readout](../kernel/11_energy/01_potential.py) stores the following values.

| Information available | Atomic reference used for element $`Z`$ |
| --- | --- |
| Element represented in the fitted group | $`b_Z+d_s+u_{sZ}`$ |
| Element absent from a fitted group | $`b_Z+d_s`$, using `__default_shift__` |
| No fitted entry for the group | $`b_Z`$ |

At fixed composition, the change in total energy is a constant. Its derivatives with respect to displacement and strain vanish. The [HDF5](../kernel/02_archives/01_energy_references.py#L122) and [in-memory](../kernel/02_archives/01_energy_references.py#L191) readers both form their normal equations from per-atom energies and elemental fractions.

## A controlled test with an unseen element

The [numerical example](assets/scripts/generate_kernel_figures.py) generates synthetic energies for four reference groups. Each group contains 120 compositions of silicon, sulfur, molybdenum and tungsten, with tungsten excluded from groups C and D. The energy noise has a standard deviation of 0.03 eV per atom. The random seed is 42.

![Reference errors on synthetic tungsten disulfide, a charge-conditioned supercell and derivatives of transformed labels.](assets/generated/multisource-alignment-and-charge.png)

*Sensitivity to reference choice, cell replication and target scale.* The first panel evaluates one tungsten disulfide composition under each synthetic reference. Its vertical axis is linear below 0.001 eV per atom and logarithmic above that value. The second compares a primitive cell with four repetitions. The last shows how the transformed target changes with the magnitude of the original value.

| Absolute error on WS₂ in eV per atom | Source C | Source D |
| --- | ---: | ---: |
| Shared reference | 0.40333 | 1.12667 |
| Fitted sulfur reference, zero tungsten shift | 0.13606 | 0.38577 |
| Fitted sulfur reference, common source shift for tungsten | 0.01027 | 0.00065 |

The last two rows use identical sulfur coefficients. The difference isolates the treatment of tungsten. The [numerical record](assets/generated/figure_provenance.json) includes all four groups and the unrounded residuals.

## Charge and cell replication

The [local charge descriptor](../kernel/03_backbone/07_readout.py#L70) contains $`(Q_g/N_g,1)`$. A learned linear map adds these two components to the scalar features before the local energy readout. With `condition_charge=None`, the trainer checks the training charges for a magnitude above $`10^{-6}`$ elementary charges.

Replicating both the cell and its charge $`m`$ times leaves $`mQ_g/(mN_g)`$ unchanged. Every repeated neighbourhood receives the same descriptor. With equivalent periodic environments, the total local energy scales by $`m`$. The independent [charge-equilibration solve](PHYSICS.md#electrostatics-and-polarization) constrains the sum of the site charges to the specified total.

The charge example uses a two-atom periodic sheet and a two-by-two supercell. The model has fixed, nonzero charge weights and runs in double precision. Across 21 charges from −2 to +3 elementary charges per primitive cell, the largest difference between $`E_1(Q)`$ and $`E_4(4Q)/4`$ was 1.11 × 10⁻¹⁶ eV.

## Supervision with sparse labels

The [batch sampler](../kernel/15_execution/02_sampling.py) groups observations by force, stress and response coverage. When both gap classes are present, the [joint ordering](../kernel/17_interfaces/03_sheet_training.py#L56) puts one member of each class into as many batches as the available observations permit. The remaining structures fill the open positions. The sampler preserves the selected observations within the epoch.

Masks enter the loss at the level of the observed components. Each [auxiliary loss](../kernel/13_training/08_optical_losses.py#L214) applies its physical scale before the Huber reduction. For a target $`y`$, a smooth compression has the form

```math
f_s(y)=s\,\operatorname{asinh}(y/s),\qquad
f'_s(y)=\frac{1}{\sqrt{1+(y/s)^2}}.
```

The loss compares $`f_s(\widehat y)`$ with $`f_s(y)`$. Near zero the slope approaches one. Large values retain a finite influence that decreases smoothly with magnitude. The binding energy scale is 50 meV Å⁻². The [polarizability scales](../kernel/13_training/05_force_weights.py#L144) follow the physical units of each periodic rank.

| Reduced response | Molecule (Å³) | Wire (Å²) | Sheet (Å) | Bulk (dimensionless) |
| --- | ---: | ---: | ---: | ---: |
| Electronic | 10 | 5 | 10 | 5 |
| Ionic | 10 | 5 | 5 | 2 |
| Relaxed | 25 | 15 | 5 | 8 |

## Selecting a metal threshold on the training split

The electronic prior predicts a probability $`p`$ for the zero-gap class. A decision threshold $`\tau`$ assigns that class when $`p\ge\tau`$. The continuous probability also enters the intraband optical response. Classification and spectral weighting use the same probability for different purposes.

The [calibration routine](../kernel/13_training/07_elastic_losses.py#L606) evaluates 71 thresholds from 0.15 to 0.85 on the training split. It maximizes balanced accuracy, which orders the candidates in the same way as Youden's statistic,

```math
J(\tau)=\mathrm{TPR}(\tau)-\mathrm{FPR}(\tau),
\qquad
\mathrm{BA}(\tau)=\frac{1+J(\tau)}{2}.
```

The true-positive rate (TPR) measures the fraction of zero-gap structures classified as metallic. The false-positive rate (FPR) measures the fraction of positive-gap structures assigned to that class. In a tie, the routine minimizes false positives for gaps below 0.25 eV. It then favours proximity to 0.5 and finally the larger threshold.

The [training loop](../kernel/15_execution/03_training_loop.py) fits the threshold when both classes occur in the training records. It stores the threshold with the model and applies it unchanged to the validation records. With a single training class it disables the classification loss. The fixed-threshold option uses `gap_fixed_threshold`.

![Response to vacuum height, calculated sheet stiffness and a classifier evaluated on independent scores.](assets/generated/dimensional-mechanics-and-calibration.png)

*Boundary conditions and classification.* Nine cell heights from 12 to 32 Å give the same reduced electronic polarizability and in-plane stiffness in the illustrated sheet calculation. The middle panel shows the smallest Mandel eigenvalue for each of twelve distorted sheets at fixed model weights. A multiplication sign with a count identifies overlapping points. The final panel uses synthetic scores for 300 zero-gap and 900 positive-gap training examples. The fitted threshold of 0.47 gives $`J=0.8458`$ on 80 zero-gap and 240 positive-gap validation examples.

The [training guide](TRAINING_AND_VALIDATION.md) describes model selection. The [reproducibility guide](REPRODUCIBILITY.md#calculations-behind-the-figures) gives the commands for the calculations above.
