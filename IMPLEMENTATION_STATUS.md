# Numerical tests of E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

The [E(3) construction](docs/WHY_E3_MIU_GNN.md) fixes how a force, a spin and a response tensor transform when the reference frame changes. The calculations below test these laws in the [Socket-v6 implementation](kernel/README.md). A second set of tests probes the common energy by varying a spin or an atomic position independently.

[Reproduction commands](docs/REPRODUCIBILITY.md) · [Physical modules](docs/ARCHITECTURE.md#execution-by-physical-dependency) · [Numerical record](docs/assets/generated/figure_provenance.json)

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

## Mixed magnetic and mechanical response

A displacement changes the magnetic environment of a neighbouring atom. The same interaction changes the force when that neighbour's spin varies. For a twice continuously differentiable energy the two responses are equal.

| Perturbation in a neutral four-site iron cluster | Response in eV Å⁻¹ per unit spin |
| --- | ---: |
| Vary the second spin along $`y`$ and measure the first force along $`x`$ | 3.0839087978 × 10⁻⁵ |
| Displace the first atom along $`x`$ and measure the second effective field along $`y`$ | 3.0839088054 × 10⁻⁵ |

The absolute difference is 7.59 × 10⁻¹⁴ eV Å⁻¹ per unit spin for charge and potential feedback. With additional [spin-alignment feedback](docs/COUPLING.md#isolating-the-effect-of-spin-alignment), the response becomes −3.72118 × 10⁻⁴ in the same units. The two estimates then differ by 2.98 × 10⁻¹⁴. The [calculation](docs/REPRODUCIBILITY.md#spin-and-displacement-reciprocity) specifies the model parameters, geometry and independent perturbations.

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

## Regression coverage

The December 2026 runs used an Apple M5 Max. The [regression program](tests/test_kernel_regression.py) records each residual, its acceptance bound and its result. Backend availability determines which calculations run.

| Environment | Numerical checks passed | Data pipeline groups completed |
| --- | ---: | ---: |
| PyTorch on CPU | 3,105 of 3,105 | 17 of 17 |
| PyTorch with MLX available | 5,286 of 5,286 | 17 of 17 |

The second run includes the shared CPU checks. The data tests compare equivalent structures across file formats and exercise splitting, target masks and training options. [Training and validation](docs/TRAINING_AND_VALIDATION.md) describes the separate evaluation of fitted models on held-out structures.
