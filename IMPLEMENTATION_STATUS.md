# Numerical tests of E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

The [E(3) construction](docs/WHY_E3_MIU_GNN.md) fixes how a force, a spin and a response tensor transform when the reference frame changes. The calculations below test these laws in the [Socket-v6 implementation](kernel/README.md). A second set of tests probes the common energy by varying a spin or an atomic position independently.

[Reproduction commands](docs/REPRODUCIBILITY.md) · [Physical modules](docs/ARCHITECTURE.md#execution-by-physical-dependency) · [Numerical record](docs/assets/generated/figure_provenance.json)

## From the model to the numerical tests

An energy residual measures the difference between two scalar values. A symmetry residual measures how an observable changes when its arguments transform in a prescribed way. A mixed derivative probes the physical dependence of one observable on a different variable. The examples below hold the parameters fixed during each comparison.

| Calculation | Variable changed | Relation tested | Method |
| --- | --- | --- | --- |
| Atomic features | Bond angle at fixed distances | Polar norm and rank-two contraction | [Angular sweep](docs/REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) |
| Electrostatics | Potential, displacement or net charge | Charge conservation and stationary energy | [Constrained solve](docs/PHYSICS.md#exact-constrained-solve) |
| Magnetic order | Spin, displacement and electric field | Reciprocity and torque balance | [Four-site model](docs/REPRODUCIBILITY.md#full-matrices-and-perturbation-size) |
| Mechanical response | Strain and internal motion | Curvature, mode charge and Schur complement | [Harmonic sheet](docs/REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) |
| Optical response | Frequency, observation width and inversion | Absorption edge, static limit and dipole selection | [Optical experiments](docs/OPTICAL_RESPONSE.md) |
| Lattice dynamics | Reciprocal coordinate and orbital overlap | Bloch phases, acoustic sum and scattering kernel | [Chain calculation](docs/REPRODUCIBILITY.md#electronic-and-acoustic-dispersion-in-a-chain) |
| Training gradients | Weight in an interaction matrix | Force loss differentiated by two numerical backends and by perturbation | [Copper calculation](docs/MLX_BACKEND_AND_PARITY.md#independent-perturbation-of-one-weight) |

## Spatial symmetry and time reversal

The [two-site calculation](kernel/15_execution/06_self_tests.py) uses a neutral iron pair with non-collinear spins in a uniform electric field. Each spatial transformation acts on the positions, field and spins. The error is the largest absolute component of the difference between the recomputed observable and its transformed value.

| Observable | Unit | Rotation about the third axis by 0.71 rad | Reflection |
| --- | --- | ---: | ---: |
| Energy | eV | 0 | 0 |
| Force | eV Å⁻¹ | 8.67 × 10⁻¹⁹ | 0 |
| Dipole | e Å | 2.17 × 10⁻¹⁹ | 0 |
| Polarizability | Å³ | 4.44 × 10⁻¹⁶ | 0 |

These values were measured in double precision on the CPU with seed 7. Reversing both spins at fixed geometry preserved the energy and reversed the nonzero effective field. Both residuals were zero in this calculation.

A [periodic four-site test](tests/test_euclidean_symmetry.py) follows a bond through a cell boundary. It transforms the lattice and compares scalar, polar, axial and symmetric traceless features after three interactions. The test covers translation, rotation, reflection, inversion and a translated improper rotation. It repeats the calculation with and without feedback, at maximum angular orders two and three.

The angular sweep changes the included angle of two equal bonds from 90° to 180°. With the outer pair outside the cutoff, the first central scalar is independent of angle. The largest change in a second-layer scalar is 1.85 × 10⁻⁵ for seed 37. Holding both directional norm inputs at their straight-chain values reduces this change to 2.22 × 10⁻¹⁶. The [measured angular laws](docs/ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) identify the source of the angular dependence.

## Mixed magnetic and mechanical response

A displacement changes the magnetic environment of a neighboring atom. The same interaction changes the force when that neighbor's spin varies. For a twice continuously differentiable energy the two responses are equal.

| Perturbation in a neutral four-site iron cluster | Response in eV Å⁻¹ per unit spin |
| --- | ---: |
| Vary the second spin along $`y`$ and measure the first force along $`x`$ | 3.0839087978 × 10⁻⁵ |
| Displace the first atom along $`x`$ and measure the second effective field along $`y`$ | 3.0839088054 × 10⁻⁵ |

The absolute difference is 7.59 × 10⁻¹⁴ eV Å⁻¹ per unit spin for charge and potential feedback. With additional [spin-alignment feedback](docs/COUPLING.md#isolating-the-effect-of-spin-alignment), the response becomes −3.72118 × 10⁻⁴ in the same units. The two estimates then differ by 2.98 × 10⁻¹⁴. The [calculation](docs/REPRODUCIBILITY.md#spin-and-displacement-reciprocity) specifies the model parameters, geometry and independent perturbations.

The [full perturbation calculation](docs/assets/scripts/measure_reciprocity.py) repeats the comparison for each Cartesian direction at every site. Twelve position components, twelve spin components and three field components give 216 mixed pairs per setting. The calculations use seed 37 in double precision with steps of 10⁻⁵ Å, 10⁻⁵ spin units and 10⁻⁵ V Å⁻¹.

| Response pair | Matrix shape | Maximum absolute discrepancy with alignment active |
| --- | ---: | ---: |
| Force under spin change and magnetic field under displacement | 12 × 12 | 8.67 × 10⁻¹³ eV Å⁻¹ per unit spin |
| Force under electric field and dipole under displacement | 12 × 3 | 1.39 × 10⁻¹² e |
| Effective magnetic field under electric field and dipole under spin change | 12 × 3 | 1.06 × 10⁻¹² e Å per unit spin |

The [last pair](docs/COUPLING.md#mechanical-and-magnetic-response) has zero response at the initial alignment weights. Its maximum magnitude becomes 1.509 × 10⁻³ e Å per unit spin when the alignment term is active. Summing the positional, spin and electric torques then gives a largest residual component of 2.44 × 10⁻¹⁸ eV.

## Conservation, derivatives and optical response

| Calculation | Measured absolute residual | Quantity compared |
| --- | ---: | --- |
| Charge equilibration | 0 e | Sum of site charges against the specified total |
| Molecular force | 1.31 × 10⁻¹¹ eV Å⁻¹ | Energy derivative against a central displacement difference |
| Periodic stress | 6.43 × 10⁻¹⁴ eV Å⁻³ | Normal stress against the energy change per volume under strain |
| Sheet stress | 6.13 × 10⁻¹² N m⁻¹ | In-plane stress against the energy change per area under strain |
| Centrosymmetric second-harmonic generation | 2.69 × 10⁻²⁴ | Maximum absolute response in the optical test |
| Static index permutation | 8.47 × 10⁻²² | Second-order response at zero frequency under index permutation |
| Static and optical response | 3.47 × 10⁻¹⁸ | Electronic polarizability against the zero-frequency optical result |

The [quick test](kernel/15_execution/06_self_tests.py) evaluates the pair and the bulk stress. The [figure calculations](docs/assets/scripts/generate_kernel_figures.py) supply the sheet and optical results in the kernel's response conventions. In a centrosymmetric structure, inversion reverses the induced electric dipole while leaving a product of two electric fields unchanged. The electric-dipole second-order response must therefore vanish.

![Residuals for transformations, derivatives and optical response, with separate comparisons of forward tensors and parameter gradients.](docs/assets/generated/physics-self-tests.png)

*Numerical residuals.* The left panel uses a logarithmic display floor of 10⁻¹⁹. The right panel compares PyTorch with Apple MLX. The [backend analysis](docs/MLX_BACKEND_AND_PARITY.md) defines the normalization and identifies the largest differences in single precision.

The [nonlinear sheet calculation](docs/OPTICAL_RESPONSE.md#second-harmonic-generation) compares two local coordination environments at identical weights. Trigonal-prismatic coordination permits a finite second harmonic. Inversion cancels it for the octahedral sheet. Over 161 pump energies the peak tensor norms were 5.33 × 10⁻³ and 5.05 × 10⁻¹⁸ in model units. The table above reports the separate centrosymmetric test at seed 7.

## Internal displacements and lattice waves

At fixed strain, an electric field displaces a polar mode. At zero field a strain can excite the same mode. The [two-mode calculation](docs/PHYSICS.md#how-two-polar-modes-cancel) varies one mode curvature while holding both couplings fixed. At 4 eV Å⁻² the two dipole derivatives cancel even though the cell polarizability increases by 5.40 Å³.

| Analytical comparison | Sample size | Maximum absolute discrepancy |
| --- | ---: | ---: |
| Cell softening by projected iteration | 131 curvatures | 8.88 × 10⁻¹⁶ eV |
| Ionic response from the internal mode sum | 131 curvatures | 7.11 × 10⁻¹⁵ Å³ |
| Change of dipole per strain | 131 curvatures | 4.44 × 10⁻¹⁶ e Å |
| One-orbital band with overlap | 241 wave vectors | 8.88 × 10⁻¹⁶ eV |
| Longitudinal frequency in units of the square root of stiffness over mass | 241 wave vectors | 2.22 × 10⁻¹⁶ |

The [harmonic data](docs/assets/generated/internal-relaxation.json) contain separate projected and constrained solutions. The [chain data](docs/assets/generated/quantum-chain-and-screening.json) store the real-space and reciprocal-space comparisons. Both calculations remove uniform translation from the restoring forces.

## Training and model selection

The [training experiment](docs/TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) fits eight distorted argon tetrahedra, selects a checkpoint on two structures and evaluates it on two more. The test errors are 0.000728 eV per atom and 0.01352 eV Å⁻¹ per force component. The [sparse response fit](docs/TRAINING_AND_VALIDATION.md#sparse-response-labels-on-the-same-structures) evaluates a measured dipole on one test structure and measured charges on both.

In the [classification example](docs/MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment), a training sample of 1,200 synthetic scores selects a threshold of 0.47. A separate sample of 320 scores gives a balanced accuracy of 0.92292 at that threshold. The [memory experiment](docs/TRAINING_AND_VALIDATION.md#host-storage-and-topology-reuse) measures the cost of preparing the neighbor lists for a larger training population.

## Regression coverage

The December 2026 runs used an Apple M5 Max. The [regression program](tests/test_kernel_regression.py) records each residual, its acceptance bound and its result. Backend availability determines which calculations run.

| Environment | Numerical checks passed | Data pipeline groups completed |
| --- | ---: | ---: |
| PyTorch on CPU | 3,105 of 3,105 | 17 of 17 |
| PyTorch with MLX available | 5,286 of 5,286 | 17 of 17 |

The second run includes the shared CPU checks. The data tests compare equivalent structures across file formats and exercise splitting, target masks and training options. [Training and validation](docs/TRAINING_AND_VALIDATION.md) describes the separate evaluation of fitted models on held-out structures.
