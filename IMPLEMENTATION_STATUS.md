# Numerical tests of E3-miu-GNN

The response to a rigid rotation or reflection depends on the tensor character of each physical observable. An independent displacement or field perturbation tests whether the reported force or dipole agrees with a derivative of the energy. The simulations below use prescribed structures and parameters, with analytical solutions available for the harmonic sheet and the atomic chain.

[Reproduction commands](docs/REPRODUCIBILITY.md) · [Regression results](docs/assets/experiments/regression.json) · [Figure data](docs/assets/generated/figure_provenance.json) · [Fitted models](docs/BENCHMARKS.md)

## Spatial symmetry and time reversal

The [symmetry calculation](docs/REPRODUCIBILITY.md#symmetry-and-derivatives) rotates three iron sites, their noncollinear spins, and the electric field together by 0.71 radians about the third Cartesian axis. A separate calculation reflects the entire system across the plane normal to the first axis (Table 1). Under this reflection the force follows the displacement, while the spin and the antisymmetric exchange vector acquire an additional minus sign.

**Table 1. Largest absolute component residuals under a change of frame.** Each entry compares the transformed prediction with the corresponding transformation of the original observable. The [double-precision calculation](docs/assets/experiments/regression.json) uses seed 7.

| Quantity | Rotation | Reflection | Unit |
| --- | ---: | ---: | --- |
| Energy | 0 | 0 | eV |
| Atomic force | 8.67 × 10⁻¹⁹ | 0 | eV/Å |
| Dipole | 6.94 × 10⁻¹⁸ | 0 | e Å |
| Polarizability | 5.33 × 10⁻¹⁵ | 0 | Å³ |
| Dzyaloshinskii–Moriya vector | 2.17 × 10⁻¹⁹ | 0 | eV |

For these sites the largest Cartesian component of the [antisymmetric exchange vector](docs/PHYSICS.md#dzyaloshinskiimoriya-interaction) has magnitude 1.619 × 10⁻³ eV. Reversing all spins at fixed electric field preserves this vector and the energy while reversing the effective magnetic field. All three residuals vanish at the recorded precision. With [equivalent magnetic sites](tests/test_coupled_limits.py), reversing either the bond direction or the polar axis reverses the antisymmetric exchange vector.

## Conservation and mechanical derivatives

During charge equilibration, the site charges can redistribute until the electrochemical potential is uniform throughout the cluster. The neutral cluster has zero net charge to the recorded precision, with a maximum [stationarity residual](docs/PHYSICS.md#exact-constrained-solve) of 1.03 × 10⁻¹² eV/e. The force calculation varies a nuclear coordinate and repeats the charge solve at both endpoints (Table 2).

**Table 2. Energy derivatives and replication at fixed charge per atom.** The [molecular and bulk tests](kernel/15_execution/06_self_tests.py) and [sheet calculations](docs/assets/scripts/generate_kernel_figures.py) use central differences for force and stress. Replication preserves the charge per atom, and the energy comparison uses a common primitive cell.

| Calculation | Independent comparison | Absolute residual |
| --- | --- | ---: |
| First force component on the first iron site | Negative energy slope for displacements of ±10⁻⁵ Å | 6.83 × 10⁻¹² eV/Å |
| Bulk longitudinal stress | Cell energy slope per volume for strains of ±2 × 10⁻⁵ | 6.43 × 10⁻¹⁴ eV/Å³ |
| Sheet longitudinal stress | Cell energy slope per area for strains of ±10⁻⁵ | 6.13 × 10⁻¹² N/m |
| Charge-conditioned local energy | A two-site cell at +0.5 e and its 2 × 2 replica at +2 e | 0 eV |

The strain calculations transform the atomic coordinates and the lattice together, so internal fractional coordinates remain fixed. For a sheet the area spanned by the two periodic vectors replaces the bulk cell volume in the stress derivative. The [vacuum-spacing test](docs/PHYSICS.md#mechanical-normalization) changes the length of the third lattice vector while holding that area fixed.

## Mixed magnetic and mechanical response

In the [four-site calculation](docs/REPRODUCIBILITY.md#spin-and-displacement-reciprocity), independent changes in spin, position, and applied electric field probe three reciprocal derivative pairs (Table 3). Charges and electrostatic potentials feed back into the local interactions in both simulations. The alignment term adds a dependence on the relative orientation of neighboring spins to the local features.

**Table 3. Maximum absolute discrepancies between reciprocal derivatives.** The [paired matrices](docs/assets/generated/coupled-reciprocity.json) use seed 37 and double precision. Steps are 10⁻⁵ Å, 10⁻⁵ in dimensionless Cartesian spin coordinates, and 10⁻⁵ V/Å.

| Reciprocal measurements | Components | Charge and potential | With spin alignment | Unit |
| --- | ---: | ---: | ---: | --- |
| Force under spin change and effective field under displacement | 144 | 3.90 × 10⁻¹³ | 6.61 × 10⁻¹³ | eV/Å per unit spin |
| Force under electric field and dipole under displacement | 36 | 4.02 × 10⁻¹² | 3.28 × 10⁻¹² | e |
| Effective field under electric field and dipole under spin change | 36 | 0 | 2.99 × 10⁻¹² | e Å per unit spin |

With feedback limited to charge and potential, the electric and magnetic sectors have zero mixed response. With [spin alignment active](docs/PHYSICS.md#mixed-magnetic-mechanical-and-electric-response), their largest direct component reaches 1.462 × 10⁻³ e Å per unit spin. The [step sweep](docs/REPRODUCIBILITY.md#full-matrices-and-perturbation-size) resolves how truncation and roundoff affect a single mixed derivative as the perturbations shrink.

## Optical response

Spatial inversion reverses the electric dipole and leaves the product of two electric fields unchanged. For a centrosymmetric sheet these transformation laws require cancellation of the [electric-dipole second harmonic](docs/OPTICAL_RESPONSE.md#directed-bonds-and-inversion) at each frequency (Table 4). A sheet without inversion symmetry allows a finite response whose indices become interchangeable in the static limit of the model.

**Table 4. Electric response of model sheets in double precision.** The [optical calculation](docs/assets/generated/figure_provenance.json) uses seed 7. Each entry gives the maximum absolute tensor component of the residual in the [sheet convention](docs/OPTICAL_RESPONSE.md#dimensional-reduction).

| Condition | Quantity compared | Absolute residual |
| --- | --- | ---: |
| Inversion symmetry | Second harmonic over 17 pump energies between 0 and 4 eV | 2.84 × 10⁻²⁴ nm²/V |
| Static index symmetry | Real second-order tensor under adjacent index exchanges | 8.47 × 10⁻²² nm²/V |
| Fixed nuclei, interband response | Zero-frequency screened polarizability against the static electronic value | 3.47 × 10⁻¹⁸ Å |

The static comparison holds the nuclear positions fixed and evaluates the interband spectrum with the free-carrier term disabled. Allowing the nuclei to relax adds the [ionic contribution](docs/OPTICAL_RESPONSE.md#motion-of-the-ions) through the effective charges and inverse mode curvatures.

## Internal displacements and lattice waves

Translating both sites of the model sheet by the same amount leaves its harmonic energy unchanged. The [sheet calculation](docs/REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) removes all three translations before solving for the internal displacements under strain (Table 5). In the [chain calculation](docs/REPRODUCIBILITY.md#electronic-and-acoustic-dispersion-in-a-chain), the same invariance fixes the frequency of the acoustic mode at the zone center.

**Table 5. Maximum absolute differences from analytical solutions.** The [sheet](docs/assets/generated/internal-relaxation.json) and [chain](docs/assets/generated/quantum-chain-and-screening.json) calculations use double precision. The final row gives the frequency in units of the square root of spring stiffness divided by atomic mass.

| Quantity | Comparison | Sample | Maximum difference |
| --- | --- | --- | ---: |
| Elastic softening per cell | Projected iteration | 131 curvatures | 8.88 × 10⁻¹⁶ eV |
| Ionic polarizability | Sum over modes | 131 curvatures | 7.11 × 10⁻¹⁵ Å³ |
| Dipole change per unit strain | Constrained differences | 131 curvatures | 4.44 × 10⁻¹⁶ e Å |
| Band energy with orbital overlap | Generalized eigenvalue problem | 241 wave vectors | 8.88 × 10⁻¹⁶ eV |
| Band shift under a change of energy zero | Hamiltonian shifted by 3 eV times the overlap matrix | 241 wave vectors | 1.78 × 10⁻¹⁵ eV |
| Scaled acoustic frequency | Mass-weighted force constants | 241 wave vectors | 2.22 × 10⁻¹⁶ |

## Regression coverage

The [regression run](docs/assets/experiments/regression.json) with PyTorch and Apple MLX available satisfied all 5,291 numerical criteria and completed 17 data-processing groups. Three criteria impose lower bounds on the antisymmetric exchange amplitude, the smallest overlap eigenvalue, and the exchange splitting. Each remaining criterion sets an upper bound on a numerical residual or a discrete indicator of failure.

All 265 cases in the [pytest suite](tests/) passed. The tests distinguish a common in-plane phase from the layer height in the polar vertex and compare relaxed wire stiffness with a constrained harmonic solution. They also cover archive conversion, model selection, calculator outputs, and checkpoint evaluation. Several tests evaluate multiple [numerical bounds](docs/REPRODUCIBILITY.md#regression-suite-and-data-flow), including separate checks on observables and parameter gradients in the [backend comparison](docs/MLX_BACKEND_AND_PARITY.md).

## Training and model selection

In the [argon experiment](docs/TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset), the validation error selects a checkpoint for evaluating energies and forces on separate test geometries. A [schedule comparison](docs/REPRODUCIBILITY.md#validation-and-radial-forces-in-an-argon-cluster) holds the structure partition fixed across two file formats. For the distributed potentials, the [model cards](models/README.md#energies-and-forces-in-crystalline-environments) report both mean absolute and root mean square errors on the same crystalline configurations.
