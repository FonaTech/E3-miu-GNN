# Atomic forces, torques, and electric response on held-out structures

Rotating the hydroxyl group in ethanol changes the orientation of its O–H bond relative to the methyl group. If the cutoff includes only the bonds near the hydroxyl group, a small rotation preserves each edge length and local bond angle. The torque then measures whether the potential can couple the orientations on opposite sides of the C–O bond.

## Test structures and observables

Moving an atom along one Cartesian axis probes a single component of the energy gradient. A rotation couples several components, while a uniform electric field can change the electronic state even at fixed nuclei. Each fit uses a fixed partition of the electronic structure calculations for one physical system, with all labels for a configuration kept together.

**Table 1. Structures used for fitting, checkpoint selection, and testing.**

| System | Unit counted | Training | Validation | Test | Supervised quantities |
| --- | --- | ---: | ---: | ---: | --- |
| Ethanol | Conformation | 950 | 50 | 1,000 | Energy and forces |
| Malonaldehyde | Conformation | 950 | 50 | 1,000 | Energy and forces |
| QM7-X, Neo Tiny | Molecular geometry | 246 | 24 | 32 | Atomic charges, dipole, polarizability |
| QM7-X, Neo Standard | Molecular geometry | 3,320 | 320 | 420 | Atomic charges, dipole, polarizability |
| Periodic water | Pair of fields at fixed geometry | 110 | 6 | 11 | Dipole change per unit field |
| Nickel oxide | Magnetic configuration | 60 | 20 | 20 | Energy, forces, spin torques |
| JARVIS crystals | Unit cell | 92 | 6 | 14 | Born effective charge tensors |

The mean absolute error (MAE) weights component errors linearly, whereas the root mean square error (RMSE) gives greater weight to large residuals. For dipoles, the norm of the vector residual is independent of the coordinate frame. Holding the partition fixed isolates the variation introduced by initialization and minibatch order. Each neural estimate gives the mean and sample standard deviation over seeds 7, 17, and 27, with seed 37 included in the water experiment.

## Molecular energies and forces

The [revised MD17 dataset](https://doi.org/10.1088/2632-2153/abba6f) contains energies and forces recalculated along molecular dynamics trajectories using the Perdew–Burke–Ernzerhof functional and the def2-SVP basis. Each molecule has its own fitted potential. The fits for ethanol and malonaldehyde retain all 1,000 test indices of [split 01](https://figshare.com/articles/dataset/Revised_MD17_dataset_rMD17_/12672038/4). A permutation of the 1,000 training indices with NumPy seed 1729 assigns its last 50 conformations to validation.

The 1,000 test conformations of each nine-atom molecule supply 27,000 Cartesian force components. The two sets sample single trajectories. Two ethanol and four malonaldehyde test frames immediately adjoin a training frame in the original trajectories. The median separation to the nearest training frame is 209.5 steps for ethanol and 371.5 for malonaldehyde. The reference for each trajectory assigns the training mean energy to every conformation and predicts zero forces.

### Local interactions at fixed width

With 32 channels per tensor type, the local [E3-miu-GNN potential](../tools/benchmarks/rmd17.py) has 60,641 parameters at two interactions and 90,369 at three. The [MACE potential](https://doi.org/10.52202/068431-0830) in the 180-epoch comparison uses two interactions and 72,592 parameters. In each interaction, MACE forms symmetric products through correlation order three using features aggregated over the atomic neighborhood. At fixed width, the models share the same directed neighbor graphs and the same sequence of minibatches for each seed.

Subtracting the training mean energy in double precision preserves the conformational energy differences when the network runs in single precision. Let $`f_0`$ denote the root mean square of the training force components and $`E_0`$ its product with one angstrom. For $`B`$ conformations with $`N`$ atoms each, the potential minimizes

```math
\mathcal L =
\frac{1}{B}\sum_{b=1}^B
\left(\frac{\Delta U_b}{E_0}\right)^2
+\frac{1}{3BN}\sum_{b=1}^B\sum_{i=1}^N
\frac{\lVert\Delta\mathbf F_{bi}\rVert^2}{f_0^2},
\qquad \mathbf F_{bi}=-\nabla_{\mathbf r_{bi}}U_b .
```

**Table 2. Errors in total energy (meV/molecule) and force (meV/Å).** Fits ran for 180 epochs unless marked otherwise. The reported errors correspond to the minimum joint validation loss.

| Molecule | Cutoff (Å) | Model | Energy MAE | Energy RMSE | Force MAE | Force RMSE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Ethanol | — | Constant | 140.86 | 179.85 | 876.75 | 1192.48 |
| Ethanol | 5.00 | E3-miu-GNN, two layers | 16.28 ± 1.01 | 21.21 ± 1.51 | 51.12 ± 2.57 | 71.03 ± 3.10 |
| Ethanol | 5.00 | E3-miu-GNN, three layers | 6.32 ± 0.13 | 8.72 ± 0.16 | 26.90 ± 0.47 | 39.02 ± 1.28 |
| Ethanol | 5.00 | MACE | 7.25 ± 0.45 | 9.76 ± 0.60 | 27.90 ± 1.20 | 40.08 ± 1.72 |
| Malonaldehyde | — | Constant | 144.22 | 180.60 | 947.85 | 1302.42 |
| Malonaldehyde | 5.00 | E3-miu-GNN, two layers | 15.52 ± 0.41 | 20.76 ± 0.33 | 54.85 ± 0.60 | 77.38 ± 0.56 |
| Malonaldehyde | 5.00 | E3-miu-GNN, three layers | 8.86 ± 1.02 | 11.93 ± 1.12 | 36.26 ± 2.72 | 51.62 ± 3.65 |
| Malonaldehyde | 5.00 | MACE | 11.28 ± 0.61 | 14.87 ± 0.83 | 38.64 ± 0.46 | 54.22 ± 0.84 |
| Ethanol | 1.80 | E3-miu-GNN, two layers | 57.59 ± 0.36 | 73.28 ± 0.59 | 124.10 ± 1.89 | 193.91 ± 21.12 |
| Ethanol | 1.80 | E3-miu-GNN, three layers | 40.68 ± 3.08 | 52.64 ± 4.18 | 81.87 ± 3.67 | 151.12 ± 4.69 |
| Ethanol | 1.80 | MACE | 45.84 ± 1.61 | 60.00 ± 2.15 | 85.07 ± 2.56 | 201.79 ± 107.65 |
| Ethanol | 5.00 | E3-miu-GNN, three layers, 600 epochs | 3.54 ± 0.22 | 5.19 ± 0.22 | 17.67 ± 0.51 | 26.85 ± 0.95 |
| Ethanol | 5.00 | MACE, rank two, 600 epochs | 3.11 ± 0.16 | 4.46 ± 0.20 | 15.15 ± 0.45 | 22.68 ± 0.95 |
| Malonaldehyde | 5.00 | E3-miu-GNN, three layers, 600 epochs | 5.38 ± 0.31 | 7.65 ± 0.49 | 24.05 ± 0.90 | 35.51 ± 1.47 |
| Malonaldehyde | 5.00 | MACE, rank two, 600 epochs | 5.03 ± 0.05 | 7.03 ± 0.04 | 20.52 ± 0.61 | 29.93 ± 0.86 |

In the 180-epoch fits at 5 Å, a third E3-miu-GNN interaction lowers the ethanol force MAE from 51.12 to 26.90 meV/Å. The corresponding change in malonaldehyde is from 54.85 to 36.26 meV/Å. With scalar and polar vector features, MACE gives 27.90 and 38.64 meV/Å, respectively.

At the shorter cutoff, a few compressed C–O bonds account for a large fraction of the squared force error. Five test distances fall below the training interval of 1.332–1.632 Å and one exceeds it. For the shortest bond (1.277 Å), the fraction of the squared MACE force error ranges from 1.7% to 84.9% across initializations. The mean fraction of 35.3% refers to a single conformation among the [1,000 test structures](../tools/benchmarks/rmd17.json).

## Torsional torque in ethanol

Let $`\hat{\mathbf u}_{\mathrm{CO}}`$ be the unit vector along the bond from carbon to oxygen. A small rotation through $`\mathrm d\phi`$ moves the hydroxyl hydrogen tangentially while the other eight nuclei remain fixed. The work done by the force on that hydrogen determines the torque,

```math
\tau_\phi=-\frac{\partial U}{\partial\phi}
=\mathbf F_{\mathrm H}\cdot
\left[\hat{\mathbf u}_{\mathrm{CO}}\times
(\mathbf r_{\mathrm H}-\mathbf r_{\mathrm O})\right].
```

With a cutoff of 1.80 Å, 986 test conformations have a terminal hydroxyl hydrogen, a two-coordinate oxygen, and an edge between the carbons. Rotation preserves every edge length and local angle in these graphs. The [second scalar update](ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) sees projections of first-layer tensors onto adjacent bonds and the squared norms of those tensors. The terminal group can rotate without changing either contraction or the resulting scalar energy.

Oxygen can pass its first-layer polar vector to carbon during the second interaction. The resulting carbon vector combines the O–H orientation with the local C–C direction. Squaring its norm in the third scalar update introduces a dot product that varies with torsion. In MACE, symmetric products of the incoming features at a site can couple these directions in the second interaction.

Extending the cutoff to 5 Å opens another route. Every atom in each of the 2,000 ethanol structures is then a neighbor of every other atom. The changing distances between the hydroxyl hydrogen and the methyl group enter the first radial messages. On the same 986 conformations the electronic structure calculations give a root mean square (RMS) torque of 76.61 meV/rad.

**Table 3. Hydroxyl torque on 986 test conformations (meV/rad).**

| Cutoff (Å) | Potential | Predicted RMS | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
| 1.80 | E3-miu-GNN, two layers | 6.80 × 10⁻⁵ ± 7.98 × 10⁻⁶ | 61.46 ± 1.91 × 10⁻⁷ | 76.61 ± 6.92 × 10⁻⁷ |
| 1.80 | E3-miu-GNN, three layers | 49.21 ± 8.53 | 35.25 ± 10.78 | 43.38 ± 11.79 |
| 1.80 | MACE | 34.98 ± 2.51 | 53.30 ± 3.15 | 63.81 ± 4.50 |
| 5.00 | E3-miu-GNN, two layers | 64.00 ± 0.76 | 26.87 ± 1.37 | 33.71 ± 1.97 |
| 5.00 | E3-miu-GNN, three layers | 74.85 ± 1.03 | 10.88 ± 1.05 | 14.01 ± 1.12 |
| 5.00 | MACE | 73.32 ± 0.31 | 12.79 ± 0.62 | 16.45 ± 0.59 |

The two-layer response at short range decreases to numerical roundoff when the fixed tensor basis is rebuilt in double precision. Its RMS torque falls to 1.32 × 10⁻¹⁶ eV/rad, compared with 0.0492 eV/rad for the three-layer potential. A central difference of energies provides a separate check on this projection of the forces. Rotations of ±10⁻⁵ rad preserve all 986 neighbor lists and recover the torque to within 1.10 × 10⁻¹⁰ eV/rad at either depth.

Grouping the conformations by reference torque after model selection resolves the response at both ends of the distribution (Figure 1). The third layer restores the sign of the mean torque at both ends of the short-range distribution, with a reduced magnitude. Extending the cutoff reveals a systematic residual in the two-layer model. In the largest positive group the mean predicted torque reaches 105.8 meV/rad against 135.7 meV/rad in the reference calculation.

![Hydroxyl torques and component errors in four electric and magnetic responses.](assets/generated/benchmark-errors.png)

**Figure 1. Torques, forces, and electric response on held-out structures.** For 986 ethanol conformations, **a** gives the mean hydroxyl torque at a 1.80 Å cutoff. Panel **b** gives the torque residual at 5 Å on the same conformations. Sorting by reference torque after fitting gives groups of 98 or 99 conformations for each average. The residual is the prediction minus the reference. Dashed lines denote exact agreement. Panel **c** separates the isotropic and traceless contributions to polarizability error on 32 QM7-X geometries. Panel **d** resolves dipole errors in eleven water cells into components parallel and perpendicular to the field. In nickel oxide, 20 configurations give separate force errors for nickel and oxygen (**e**). The Born tensor comparison covers 293 ions in 14 crystals (**f**). Panels **c**, **e**, and **f** give mean absolute errors. Markers and whiskers give the mean and one sample standard deviation across four initializations for water and three for each other neural fit. The bond and pair models each use a single fit.

### Validation at matched model size

The lowest validation loss in the original ethanol fits occurred at epoch 179 or 180 for all three MACE initializations. A [second comparison](../tools/benchmarks/rmd17-matched.json) trains both potentials from initialization with a cosine schedule spanning 600 epochs. Adding 32 even rank-two channels to the hidden state of MACE brings its 89,616 parameters within 1% of the three-layer E3-miu-GNN potential. Both models use the same 5 Å graph, training frames, minibatch order, and objective. E3-miu-GNN retains its axial channel alongside the polar vector and rank-two channels in both comparisons.

![Force errors on the ethanol and malonaldehyde validation partitions over 600 epochs.](assets/generated/validation-forces.png)

**Figure 2. Validation at matched model size.** Each panel tracks the mean absolute error (MAE) of Cartesian force components over 600 epochs. Ethanol (**a**) and malonaldehyde (**b**) each contribute 50 validation frames. For each initialization, the [validation curve](assets/scripts/plot_validation.py) uses the median MAE in each successive interval of 50 epochs. Symbols at the interval centers give the mean of the three medians. Shading spans their full range on a logarithmic scale.

Between epochs 501–550 and 551–600, the ethanol validation error declined from 16.41 to 16.33 meV/Å for E3-miu-GNN and from 13.57 to 13.52 meV/Å for MACE. The corresponding changes for malonaldehyde were 23.43 to 23.35 and 19.76 to 19.70 meV/Å. In each case the decrease was less than 0.5%.

The ordering of the two models on held-out frames changed with the protocol. In all six molecule–seed pairs, the rank-two MACE model had smaller energy and force errors than the three-layer E3-miu-GNN model (Table 2). Using the final weights instead of the validation minimum gave force MAEs of 15.13 and 17.65 meV/Å for ethanol, respectively. For malonaldehyde the corresponding errors were 20.50 and 23.92 meV/Å.

## Electric response of QM7-X molecules

Training on molecular electric response couples the redistribution of atomic charge to the change in dipole under a weak field. The smaller sample contains the 302 neutral, isolated QM7-X geometries in [Neo Tiny](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/canonical/neo_tiny_l1_l2_l3.h5). The [QM7-X property table](https://doi.org/10.1038/s41597-021-00812-2) assigns Hirshfeld charges (`hCHG`) and dipoles (`vDIP`) to PBE0 calculations. The polarizability tensors (`mTPOL`) also include many-body dispersion. The [archive conversion](../Datasets_Preparation.py) multiplies each tensor component in cubic bohr by the cube of 0.529177210903 to obtain Å³.

### Molecular identity and connectivity

The molecule, stereoisomer, and conformer indices together identify the equilibrium parent of each geometry in QM7-X. In Neo Tiny, the 302 records contain three optimized structures and 299 displaced structures drawn from 208 distinct parents. All geometries of a molecule belong to the same partition. Among the 125 pairs of structures drawn from one molecule, 94 share an equilibrium parent.

**Table 4. Molecular identities and shared equilibrium parents in the Neo Tiny subset of QM7-X.**

| Partition | Groups | Parents | Atoms | Pairs from one molecule | Pairs from one parent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 145 | 173 | 3,121 | 101 | 73 |
| Validation | 15 | 16 | 288 | 9 | 8 |
| Test | 17 | 19 | 397 | 15 | 13 |

Among structures with the same elemental composition, 847 pairs span different partitions. For each structure the [identity analysis](../tools/benchmarks/qm7x_partition.py) sorts distances separately for each pair of elements. The largest difference between corresponding entries bounds the maximum distance discrepancy from below under any permutation of like atoms. The minimum bound is 0.767 Å across partitions and 0.869 Å among the 429 pairs spanning training and test sets.

The graph connects heavy atoms closer than 1.20 times the sum of their covalent radii. Two graphs match when an element-preserving relabeling maps every edge of one onto an edge of the other and vice versa. Ten training–validation pairs and six training–test pairs share a heavy-atom graph. Four of the training–test pairs link molecular groups 7187 and 7061. Two link groups 7190 and 7191. Attaching each hydrogen to its nearest heavy atom distinguishes every pair that crosses a partition. Repeating this comparison at radius factors of 1.15, 1.25, and 1.30 also gives distinct all-atom graphs across partitions.

The [Neo Standard sample](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/canonical/neo_mixed_l1_l2_l3.h5) contains 4,060 geometries of 203 molecules. Its 45 optimized and 4,015 displaced structures belong to 426 equilibrium parents. The 166 training, 16 validation, and 21 test molecules have disjoint identifiers. Each of the 302 Neo Tiny records retains its original assignment, nuclear coordinates, and response labels in this larger collection.

### Coupled derivatives and atomic tensor sums

E3-miu-GNN uses [Gaussian charge equilibration](PHYSICS.md#electrostatics-and-polarization) to determine the site charges that contribute to the local electric fields. Two further updates of the local representation use the charges and potentials evaluated at zero field. Permanent and induced atomic dipoles contribute to the energy, whose first and second field derivatives determine the molecular dipole and polarizability. With a local hardness floor of 0.25 eV/e², neither solver required an additional diagonal shift in any of the selected fits on either sample.

The [AtomicDielectricMACE model](https://pypi.org/project/mace-torch/0.3.16/) imposes neutrality by subtracting the molecular mean from each of its predicted site charges. The molecular dipole combines the first moment of these charges with the sum of atomic dipole vectors. The molecular polarizability is a sum of the symmetric tensors predicted at the individual atomic sites. The optimizer holds state for 63,923 parameter entries in E3-miu-GNN and 136,960 in AtomicDielectricMACE.

A linear model assigns a charge coefficient to each element and subtracts the molecular mean to impose neutrality. Least squares determines the coefficients jointly from the training charges and dipoles. A separate fit uses elemental counts to predict one third of the polarizability trace, which multiplies the identity to give an isotropic tensor.

For each neural model, the [training objective](../tools/benchmarks/qm7x.py) adds three mean squared errors after scaling the targets. In Neo Tiny, charges and dipoles use their training RMS values of 0.1429 e and 0.4535 e Å. The tensor scale is 2.379 Å³, the RMS residual of the elemental fit over the nine Cartesian components. Recomputing the scales on Standard training data gives 0.1424 e, 0.4548 e Å, and 2.381 Å³, respectively.

**Table 5. Charge (e), dipole (e Å), and polarizability (Å³) errors.**

| Sample and model | Charge MAE | Charge RMSE | Dipole MAE | Dipole RMSE | Tensor MAE | Tensor RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny, Zero | 0.0969 | 0.1308 | 0.3037 | 0.4285 | 5.2461 | 7.8804 |
| Tiny, Elemental | 0.0520 | 0.0816 | 0.1635 | 0.2244 | 1.7393 | 2.4760 |
| Tiny, E3-miu-GNN | 0.0132 ± 0.0005 | 0.0199 ± 0.0012 | 0.0635 ± 0.0073 | 0.1044 ± 0.0164 | 0.1745 ± 0.0463 | 0.2619 ± 0.0587 |
| Tiny, AtomicDielectricMACE | 0.0146 ± 0.0011 | 0.0225 ± 0.0016 | 0.0758 ± 0.0067 | 0.1111 ± 0.0075 | 0.2147 ± 0.0610 | 0.3317 ± 0.0884 |
| Standard, Zero | 0.0983 | 0.1343 | 0.3389 | 0.4480 | 5.1649 | 7.7652 |
| Standard, Elemental | 0.0522 | 0.0840 | 0.1720 | 0.2346 | 1.6641 | 2.3992 |
| Standard, E3-miu-GNN | 0.0078 ± 0.0016 | 0.0169 ± 0.0113 | 0.0459 ± 0.0098 | 0.1071 ± 0.0730 | 0.0596 ± 0.0089 | 0.1045 ± 0.0412 |
| Standard, AtomicDielectricMACE | 0.0073 ± 0.0001 | 0.0109 ± 0.0007 | 0.0400 ± 0.0040 | 0.0713 ± 0.0235 | 0.0708 ± 0.0019 | 0.1159 ± 0.0052 |

The 32 Tiny test geometries supply 397 charges, 96 dipole components, and 288 polarizability components. Both response models impose molecular charge neutrality. Translating every nucleus by $`\mathbf a`$ changes the first moment of the charges by $`\mathbf a\sum_i q_i`$, which vanishes for a neutral molecule. Across the six fits per sample, the maximum absolute net test charge is 2.78 × 10⁻¹⁶ e for Tiny and 3.33 × 10⁻¹⁶ e for Standard. The energy model also permits a finite-field check. Applying fields of ±10⁻⁴ V/Å along each Cartesian axis gives central differences of the energy and dipole at fixed geometry. The largest discrepancies in the Tiny sample are 1.44 × 10⁻¹¹ e Å in the dipole and 3.33 × 10⁻¹¹ Å³ in the polarizability. Across 420 Standard test geometries, the corresponding maxima are 4.19 × 10⁻¹¹ e Å and 5.54 × 10⁻¹¹ Å³.

### Isotropic and directional response

Changing only the mean diagonal of a polarizability tensor shifts the response along every axis by the same amount. For a tensor error $`D`$, write $`s=\operatorname{tr}(D)/3`$ and $`A=D-sI`$. The scalar and traceless parts are orthogonal in the Frobenius inner product. The mean squared error over the nine components then satisfies

```math
\frac{1}{9}\left\langle\lVert D\rVert_F^2\right\rangle
=\frac{1}{3}\left\langle s^2\right\rangle
+\frac{1}{9}\left\langle\lVert A\rVert_F^2\right\rangle .
```

**Table 6. Isotropic and traceless polarizability errors (Å³).**

| Sample and model | Trace/3 MAE | Trace/3 RMSE | Traceless MAE | Traceless RMSE |
| --- | ---: | ---: | ---: | ---: |
| Tiny, Zero | 12.9073 | 12.9687 | 1.7114 | 2.4574 |
| Tiny, Elemental | 0.3855 | 0.5245 | 1.7114 | 2.4574 |
| Tiny, E3-miu-GNN | 0.1725 ± 0.0570 | 0.2201 ± 0.0534 | 0.1552 ± 0.0368 | 0.2290 ± 0.0501 |
| Tiny, AtomicDielectricMACE | 0.3701 ± 0.1165 | 0.4953 ± 0.1401 | 0.1223 ± 0.0274 | 0.1680 ± 0.0368 |
| Standard, Zero | 12.7529 | 12.7994 | 1.6514 | 2.3853 |
| Standard, Elemental | 0.3534 | 0.4465 | 1.6514 | 2.3853 |
| Standard, E3-miu-GNN | 0.0598 ± 0.0118 | 0.0930 ± 0.0410 | 0.0540 ± 0.0097 | 0.0896 ± 0.0338 |
| Standard, AtomicDielectricMACE | 0.1108 ± 0.0080 | 0.1574 ± 0.0131 | 0.0486 ± 0.0014 | 0.0714 ± 0.0085 |

Each diagonal element contains the same isotropic contribution. Averaging the squared errors over the three Tiny fits assigns 23.7% of the total to this contribution in E3-miu-GNN and 74.7% in AtomicDielectricMACE. E3-miu-GNN recovers the mean diagonal and the full tensor more accurately, while AtomicDielectricMACE gives smaller traceless errors (Figure 1c).

This ordering persists when each molecular group receives equal weight. E3-miu-GNN gives a smaller mean-diagonal MAE in 16 of 17 groups after averaging over conformations and seeds. AtomicDielectricMACE gives a smaller traceless MAE in 12 groups.

The [paired group errors](../tools/benchmarks/qm7x.json) favor E3-miu-GNN for charges in 14 groups, dipoles in 13, and full polarizabilities in 12. Leaving out one test group at a time preserves the sign of the average difference for each observable. For the full tensor, the group-weighted MAE difference between E3-miu-GNN and AtomicDielectricMACE ranges from −0.0432 to −0.0271 Å³.

### Molecular response on the larger sample

The Standard sample contains more test molecules and a broader conformational sample of each molecule. The [two samples](../tools/benchmarks/qm7x-standard.json) share 32 test geometries, which permit a comparison at fixed coordinates. When the training set grows from 246 to 3,320 geometries, the tensor MAE on these 32 structures falls from 0.1745 to 0.0711 Å³ for E3-miu-GNN. For AtomicDielectricMACE it falls from 0.2147 to 0.0777 Å³. Both fits run for 180 epochs, so the larger sample also gives each optimizer more updates.

The full Standard test set supplies 5,280 charges, 1,260 dipole components, and 3,780 polarizability components. AtomicDielectricMACE gives lower pooled charge and dipole MAEs, while E3-miu-GNN gives the lower tensor MAE (Table 5). The isotropic part accounts for 27.0% of the squared tensor error in E3-miu-GNN and 61.7% in AtomicDielectricMACE. Grouping by molecule shows that E3-miu-GNN recovers the mean diagonal more accurately in 18 of 21 groups. AtomicDielectricMACE gives the smaller traceless error in 16 groups.

### Error by molecular identity

Each test molecule contributes twenty geometries to Standard, yet their contributions to the squared errors in Table 5 vary widely. The [residual calculation](assets/scripts/measure_response_residuals.py) divides each molecule’s sum of squared component errors by the corresponding sum over all 420 geometries. The fractions are calculated separately for charge, dipole, and polarizability in each fit.

Molecule `QM7-X:7188` accounts for the largest share of the dipole error in five of the six Standard fits. For E3-miu-GNN, its [share of the squared error](assets/experiments/qm7x-residuals.json) ranges from 27.09% to 93.93%. In the fit with seed 7, this molecule also contributes 90.36% of the squared charge error and 71.34% of the squared polarizability error. Its share of the squared dipole error in AtomicDielectricMACE ranges from 10.88% to 76.85%.

The training partition contains 100 geometries with the same molecular formula, C₄H₄ClNO. None of the validation molecules contains chlorine. Selecting the smallest validation loss thus gives no direct measure of the error on chlorinated molecules.

## Finite-field response of periodic water

[Gao and Remsing](https://doi.org/10.1038/s41467-022-29243-2) applied a uniform electric field to periodic water cells containing 64 molecules. The [matched observations](DATASETS.md#dipole-changes-in-periodic-water) use identical nuclear coordinates at zero field and at either 0.1 or 0.2 V/Å along the third Cartesian axis. Holding the nuclei fixed isolates the electronic contribution to the dipole change.

A periodic cell dipole is defined up to a lattice quantum. The [pairing calculation](assets/scripts/measure_water_response.py) expresses the difference between the two dipoles in lattice coordinates and wraps each component into the interval $`[-1/2,1/2)`$. Six of the 110 training pairs cross an axial boundary between their principal representatives. The Cartesian increment $`\Delta\boldsymbol\mu`$ recovered after wrapping is unchanged if a lattice quantum is added to either endpoint.

### Axial and transverse increments

Each field pair constrains the secant of the cell dipole along the third Cartesian axis. The [water model](../tools/benchmarks/water.py) represents that secant with the third column of the static polarizability volume $`\alpha`$ at the zero-field geometry. For $`\mathcal E_z`$ in V/Å and $`\alpha`$ in Å³, the predicted dipole increment in e Å is

```math
\widehat{\Delta\boldsymbol\mu}
= c\,\mathcal E_z\,\alpha\hat{\mathbf z},
\qquad c=0.0694461542 .
```

The axial response depends on $`\alpha_{zz}`$, while the two transverse components depend on $`\alpha_{xz}`$ and $`\alpha_{yz}`$. An isotropic tensor predicts a change parallel to the applied field. A bond model assigns an axis $`\mathbf u`$ to each O–H contact within a radius $`r_c`$ of 1.5 Å. It fits separate coefficients for the identity, the weighted contact count times the identity, and the traceless bond tensor

```math
\sum_{r<r_c} \left[1-(r/r_c)^2\right]^3
\left(\mathbf u\mathbf u^{\mathsf T}-I/3\right).
```

The neural fit applies the Huber loss to the Euclidean norm of each secant residual. One weight therefore applies to all three Cartesian components. The median response along the applied field is 6.923 e Å²/V in the training set. Centering the secants on this longitudinal response gives a median residual magnitude of 0.2117 e Å²/V, which sets the Huber transition.

The linear controls use ordinary least squares or the same Huber loss as the neural model. In each reweighted least squares step, a cell with secant residual $`\mathbf r`$ receives weight $`\delta/\max(\delta,\lVert\mathbf r\rVert)`$, where $`\delta`$ denotes the transition. The neural checkpoint minimizes the mean magnitude of the dipole increment error across six validation cells.

The [training residuals](assets/experiments/water-response-fit.json) have a long upper tail. Across four initializations, the mean of the median vector errors is 0.02663 e Å, while the mean root mean square error reaches 1.101 e Å. To locate the source of this difference, the training cells were ranked by the distance of their secants from the median axial response. The first five account for 96.24% of the squared dipole error of the ordinary least-squares bond fit.

In the most extreme [field pair](DATASETS.md#dipole-changes-in-periodic-water), the nearest polarization image has a large residual even though the coordinates match exactly. Omitting just this pair raises the least-squares test error from 0.08134 to 0.11358 e Å. Omitting the first five lowers it to 0.03986 e Å. The Huber fit varies between 0.02657 and 0.02663 e Å across these three selections. Table 7 uses all 110 training pairs.

**Table 7. Water dipole increment errors (10⁻³ e Å).** Each vector error is a norm over the three components. RMS denotes the root mean square and MAE the mean absolute error. The neural fit uses four initializations.

| Model | Vector mean | Vector RMS | Component MAE | Axial | Transverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isotropic, least squares | 35.74 | 45.01 | 16.28 | 26.29 | 18.18 |
| Isotropic, Huber | 35.09 | 40.80 | 16.17 | 25.97 | 18.18 |
| O–H bonds, least squares | 81.34 | 102.00 | 34.09 | 75.96 | 20.50 |
| O–H bonds, Huber | 26.57 | 33.54 | 13.00 | 15.72 | 18.61 |
| E3-miu-GNN | 29.07 ± 4.06 | 34.13 ± 5.07 | 13.17 ± 1.85 | 23.16 ± 2.13 | 13.19 ± 2.69 |

The O–H model captures the axial increment more closely, while the graph model reduces the mean transverse error from 0.01861 to 0.01319 e Å (Figure 1d). The full vector error averages 0.02907 e Å for the graph model. Restricting the average to the three seeds common to all tasks gives 0.02864 ± 0.00486 e Å. Seed 27 alone gives 0.03180 e Å.

The field groups sample different configurations. For the [seven cells](assets/experiments/water-response-fit.json) at 0.1 V/Å the mean vector errors are 0.01277 e Å for the Huber bond fit and 0.02182 e Å for the graph model. In the four cells at 0.2 V/Å the order reverses, with errors of 0.05073 and 0.04176 e Å, respectively.

## Spin and lattice motion in nickel oxide

The [DeepSPIN calculations](https://doi.org/10.1103/PhysRevB.110.064427) assign directions to the nickel moments in a crystal with 16 nickel and 16 oxygen ions. Each of the five consecutive blocks of 20 configurations in the [original nickel oxide files](https://github.com/yangtengleo/DeepSPIN/tree/526ade353906f21cf4d8cb32db3d53ce83e1ed53/example/NiO) belongs to a single partition. The first three blocks supply the training targets. The fourth selects the weights and the fifth measures the errors on 20 new configurations. This test block supplies 20 cell energies, 1,920 Cartesian force components, and 960 Cartesian torque components.

Each nickel moment has the form $`\mathbf m_i=m_0\mathbf S_i`$, where $`m_0=1.2737\,\mu_{\mathrm B}`$ and $`\mathbf S_i`$ is a unit vector. The [magnetic force labels](DATASETS.md#atomic-and-magnetic-forces-in-nickel-oxide) describe how the energy changes when a Cartesian component of the moment varies. Rotation at fixed length selects the transverse component of this derivative,

```math
\boldsymbol\tau_i
=\mathbf S_i\times\mathbf H_i^{\mathrm{eff}},
\qquad
\mathbf H_i^{\mathrm{eff}}=-m_0\frac{\partial U}{\partial\mathbf m_i}.
```

The spin model predicts forces and torques by differentiating a common energy under atomic displacements and spin rotations. With geometry alone the predicted spin torque vanishes. The training loss scales the energy by its standard deviation over the 60 cells and the forces and torques by their respective RMS components. Subtracting the mean energy residual within each minibatch removes the arbitrary choice of energy zero. An offset estimated across all training configurations fixes the energy reference for validation and testing.

### Exchange and bond distortion

In the [pair model](../tools/benchmarks/nio.py), each of nine neighbor shells contributes a linear and a quadratic term in its bond extension. Three nickel–nickel shells also carry isotropic exchange with a coefficient linear in that extension. For one such pair with bond extension $`x`$, the interaction takes the form

```math
U_{ij}=a x+\tfrac12 k x^2
-(J_0+J_1 x)\,\mathbf S_i\cdot\mathbf S_j .
```

Rotating either moment changes the radial force through the term proportional to $`J_1`$. This coefficient also controls the change in exchange torque as the ions move apart. Including a constant energy offset gives 25 coefficients, determined jointly by weighted least squares on energies, forces, and torques.

**Table 8. Energy (meV/cell), force (meV/Å), and torque (meV/rad) errors.**

| Model | Energy MAE | Energy RMSE | Force MAE | Force RMSE | Torque MAE | Torque RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 134.49 | 145.78 | 75.75 | 109.09 | 12.121 | 17.267 |
| Geometry only | 104.63 ± 0.18 | 115.03 ± 0.17 | 12.13 ± 0.46 | 17.52 ± 0.63 | 12.121 | 17.267 |
| Harmonic pairs with exchange | 9.06 | 9.62 | 7.02 | 9.88 | 0.734 | 1.176 |
| E3-miu-GNN with spins | 9.24 ± 0.07 | 9.85 ± 0.08 | 2.38 ± 0.15 | 3.91 ± 0.15 | 0.720 ± 0.006 | 1.168 ± 0.017 |
| E3-miu-GNN with spins and charge feedback | 9.14 ± 0.09 | 9.74 ± 0.12 | 2.30 ± 0.12 | 3.82 ± 0.12 | 0.728 ± 0.012 | 1.181 ± 0.025 |

The pair potential and the spin network without charge feedback give nearly equal torque errors, yet their force errors differ almost threefold. The MAE on nickel drops from 6.78 meV/Å for the pair model to 2.39 meV/Å for E3-miu-GNN. On oxygen it drops from 7.26 to 2.37 meV/Å (Figure 1e).

An oxygen site carries no independent spin direction, but its position enters the local environment of a nickel pair. Changing that position can modify the predicted [exchange interaction](PHYSICS.md#spin-hamiltonian). The derivative of this interaction contributes to the force on oxygen. The [geometry-only fit](assets/experiments/nio.json) gives a much larger oxygen force MAE of 11.68 meV/Å.

### Charge transfer and magnetic order in one energy

The [joint fit](assets/experiments/nio-coupled.json) adds periodic Gaussian charge equilibration and two rounds of feature-wise linear modulation (FiLM) to the spin calculation. Each round passes the site charge, electrostatic potential, squared spin length, and local spin alignment to the [atomic updates](PHYSICS.md#charge-and-spin-feedback). The complete model contains 89,721 parameters, including the readouts for charge and magnetism. Cell energies, forces, and spin torques supply the training signal for both sectors.

The three fits give root mean square site charges of 0.443, 0.621, and 0.551 e on the test cells. The largest absolute cell charge was 1.89 × 10⁻¹⁵ e, and the extra hardness shift was zero in all three evaluations. Across the same cells the standard deviation of the charge energy ranged from 0.82 to 2.29 meV. The corresponding range for the spin energy was 95.93 to 102.80 meV.

A small variation in the charge energy can coexist with a large contribution from charge to local bonding. To measure this dependence, each selected network was evaluated twice more on the test cells. One evaluation zeroed the charge and potential columns of every FiLM weight matrix. The other restored those columns and zeroed the spin length and alignment columns. Both calculations retained the charge solve and the spin Hamiltonian.

Removing the electrical inputs changed the force components by 13.97 ± 7.97 meV/Å and the torque components by 0.296 ± 0.227 meV/rad. Removing the magnetic inputs changed them by 2.55 ± 0.62 meV/Å and 2.409 ± 1.153 meV/rad, respectively. These are mean absolute differences from the intact model, averaged over the three initializations. Force and torque differences eliminate the arbitrary energy offset shared by cells of the same composition.

The test errors of the separately trained models in Table 8 differ much less. For every paired seed, allowing charge transfer and feedback lowered the force error and slightly raised the torque error. Averaged over seeds, the gain in force accuracy after refitting was 0.08 meV/Å.

## Born effective charges in crystals

Moving one ion at fixed cell changes the electric dipole, while applying a uniform field changes the force on that ion. The Born tensor represents both derivatives. The fitting targets are the [density functional perturbation theory](https://doi.org/10.1038/s41524-020-0337-2) tensors in the public JARVIS subset of Neo Tiny. Each ion contributes nine tensor components, including the transverse response to a displacement. The 112 neutral cells contain 2,029 ions for training, 147 for validation, and 293 for testing.

### Motion of the site charges

The [crystal fits](../tools/benchmarks/born.py) isolate the contribution of site charges to the dipole change accompanying an atomic displacement. The atomic dipoles vary with the local environment in both models. In the fit with explicit site charges, each ion has a fractional origin at its equilibrium position. This origin stays fixed in the cell when the ion moves, so the displacement $`\mathbf u_i`$ vanishes at equilibrium while its derivative remains finite.

For neutralized site charges $`q_i`$, the additional contribution to the dipole is $`\sum_i q_i\mathbf u_i`$. At the reference geometry the derivative of each charge multiplies a zero displacement. Carrying the site charge along with the ion adds an isotropic term to its [Born tensor](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity),

```math
\left.
\frac{\partial}{\partial r_{ib}}\sum_j q_j u_{ja}
\right|_{\mathbf u=0}
=q_i\delta_{ab}.
```

At fixed dipoles the explicit site contribution changes only the mean diagonal. The traceless response depends on how the atomic dipoles vary with the surrounding geometry. Each model fits those dipoles independently using the [tensor loss](TRAINING_AND_VALIDATION.md#coupled-and-response-objectives) on all nine components. The elemental control fits an isotropic response for each chemical species and subtracts the mean within each cell to impose the acoustic sum rule.

The 293 ions in the 14 test crystals yield 2,637 tensor components. Averaging over all components gives larger cells greater weight because they contribute more ions to the error. The cell MAE first averages over the ions in each crystal and gives every crystal equal weight.

**Table 9. Born effective charge errors in elementary charges.**

| Model | Component MAE | Component RMSE | Cell MAE | Trace/3 MAE | Traceless MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero | 0.6924 | 1.1997 | 0.7107 | 1.7787 | 0.2157 |
| Elemental | 0.3315 | 0.5898 | 0.3588 | 0.5575 | 0.2157 |
| Atomic dipoles | 0.3494 ± 0.0178 | 0.6527 ± 0.0418 | 0.3326 ± 0.0246 | 0.5653 ± 0.0230 | 0.2488 ± 0.0258 |
| Atomic dipoles and site charges | 0.2451 ± 0.0506 | 0.4989 ± 0.1136 | 0.2579 ± 0.0752 | 0.4214 ± 0.0812 | 0.1544 ± 0.0322 |

Adding site charges lowers the mean-diagonal MAE from 0.565 to 0.421 e (Figure 1f). The independently fitted atomic dipoles also reduce the traceless error from 0.249 to 0.154 e. The elemental model predicts an isotropic tensor, giving the same traceless error as zero prediction.

Eleven test crystals contain only elements represented in the training set, accounting for 221 test ions. Each of the remaining three cells contains palladium, samarium, or thorium, elements absent from training. These crystals supply 72 of the 293 test ions. The [site-charge predictions](assets/experiments/born.json) have component MAEs of 0.221 e on the first set and 0.320 e on the second.

A uniform translation preserves the internal dipole of a neutral cell. Across both models and all three seeds, the largest absolute component of the summed Born tensors is 2.18 × 10⁻¹⁴ e. The corresponding maximum in the reference labels is 0.0611 e. The field derivative of an atomic force probes the same response one ion at a time. Central differences of the forces in fields of ±10⁻⁴ V/Å give a maximum discrepancy of 1.23 × 10⁻¹² e from the analytical tensors.

## Reproducing the fits

The E3-miu-GNN and MACE comparisons use matching seeds for [molecular energies](../tools/benchmarks/rmd17.py) and [electric response](../tools/benchmarks/qm7x.py). Within each task the models receive the same training labels and the same sequence of minibatches. The molecular potentials use single precision for network evaluation, while the response and periodic calculations use double precision. For a fixed angular rank and parity, the width specifies the number of feature channels.

**Table 10. Model sizes and optimization schedules.**

| Fit | Interactions | Width | Radial basis | Cutoff (Å) | Batch | Epochs | Initial rate | Schedule floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Molecular energies, E3-miu-GNN | 2 or 3 | 32 | 8 Bessel | 5.00 or 1.80 | 16 | 180 | 0.003 | 0.00003 |
| Molecular energies, MACE | 2 | 32 | 8 Bessel | 5.00 or 1.80 | 16 | 180 | 0.003 | 0.00003 |
| Molecular energies, extended comparison | 3 or 2 | 32 | 8 Bessel | 5.00 | 16 | 600 | 0.003 | 0.00003 |
| Molecular electric response, both samples | 2 | 32 | 8 Bessel | 5.00 | 16 | 180 | 0.003 | 0.00003 |
| Water | 2 | 8 | 4 Gaussian | 3.00 | 10 | 48 | 0.003 | 0.00001 |
| Nickel oxide | 2 | 16 | 12 Bessel | 5.60 | 6 | 180 | 0.004 | 0 |
| Born tensors | 2 | 16 | 8 Bessel | 4.00 | 8 | 120 | 0.003 | 0.00001 |

The two molecular trajectories share the 5 Å cutoff, with additional fits for ethanol at 1.80 Å. The MACE models use edge harmonics through degree two, correlation order three, and a radial network with three hidden layers of width 64. The initial energy fits propagate scalars and polar vectors. Both the 600-epoch comparison and the electric response fits add even rank-two features. E3-miu-GNN uses its [parity-separated Cartesian channels](ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) through rank two in every fit.

All fits use a cosine learning rate schedule. The molecular fits use Adam with AMSGrad and a gradient norm limit of 10, selecting weights by the minimum validation loss over all epochs. Periodic calculations use Adam with a gradient norm limit of one. The water validation set determines the score after every epoch. For nickel oxide and the crystals, validation every five epochs selects the lowest scaled loss and the lowest component MAE, respectively.

### Checkpoint selection

The first minimum of the validation score selects the checkpoint for each initialization. In the original 180-epoch comparison, four ethanol fits and one Neo Tiny fit reached that minimum at the endpoint. The additional water fit with seed 37 selected epoch 10.

**Table 11. Epochs selected on the validation partitions.**

| System | Model | Seed 7 | Seed 17 | Seed 27 |
| --- | --- | ---: | ---: | ---: |
| Ethanol at 5.00 Å | E3-miu-GNN, two interactions | 180 | 175 | 172 |
| Ethanol at 5.00 Å | E3-miu-GNN, three interactions | 180 | 174 | 163 |
| Ethanol at 5.00 Å | MACE | 180 | 180 | 179 |
| Malonaldehyde at 5.00 Å | E3-miu-GNN, two interactions | 170 | 160 | 177 |
| Malonaldehyde at 5.00 Å | E3-miu-GNN, three interactions | 163 | 171 | 142 |
| Malonaldehyde at 5.00 Å | MACE | 177 | 174 | 178 |
| Ethanol at 1.80 Å | E3-miu-GNN, two interactions | 176 | 170 | 175 |
| Ethanol at 1.80 Å | E3-miu-GNN, three interactions | 144 | 157 | 175 |
| Ethanol at 1.80 Å | MACE | 154 | 164 | 175 |
| Ethanol, 600 epochs | E3-miu-GNN, three layers | 597 | 530 | 580 |
| Ethanol, 600 epochs | MACE, rank two | 564 | 575 | 528 |
| Malonaldehyde, 600 epochs | E3-miu-GNN, three layers | 525 | 588 | 499 |
| Malonaldehyde, 600 epochs | MACE, rank two | 590 | 558 | 592 |
| QM7-X, Neo Tiny | E3-miu-GNN | 112 | 132 | 125 |
| QM7-X, Neo Tiny | AtomicDielectricMACE | 180 | 71 | 123 |
| QM7-X, Neo Standard | E3-miu-GNN | 133 | 147 | 91 |
| QM7-X, Neo Standard | AtomicDielectricMACE | 111 | 96 | 74 |
| Water | E3-miu-GNN | 20 | 7 | 8 |
| Nickel oxide | Geometry only | 145 | 155 | 130 |
| Nickel oxide | Spin model | 145 | 155 | 160 |
| Nickel oxide | Spin and charge feedback | 145 | 155 | 160 |
| Crystals | Dipoles and site charges | 20 | 75 | 35 |
| Crystals | Dipoles only | 35 | 35 | 10 |

On the 24 validation geometries of Neo Tiny, AtomicDielectricMACE with seed 17 reached its smallest joint loss at epoch 71. Its test tensor MAE was 0.2808 Å³ at that checkpoint and 0.2111 Å³ at epoch 180. At epoch 180, the mean tensor MAEs across seeds are 0.1684 ± 0.0410 Å³ for E3-miu-GNN and 0.1878 ± 0.0254 Å³ for AtomicDielectricMACE. With the larger Standard validation partition, the corresponding endpoint errors are 0.0568 ± 0.0088 and 0.0684 ± 0.0034 Å³. Table 5 retains the weights selected by the joint validation criterion throughout.

### Running the calculations

The [experiment driver](../tools/benchmarks/run.py) fits 70 models and evaluates both the selected and final molecular checkpoints. It also plots the test errors and the validation curves for the 600-epoch comparison. Run it at the repository root in a fresh Python 3.10 environment. The [benchmark dependencies](../tools/benchmarks/requirements.txt) include PyTorch 2.10.0 and MACE 0.3.16.

```bash
python -m pip install -r tools/benchmarks/requirements.txt
python tools/benchmarks/run.py --download --data data --out results
```

The driver verifies the input files before training. Each molecular fit has a separate log and checkpoint pair, while each periodic task groups its initializations into one calculation. The 51 molecular fits and four periodic groups give 55 entries in `results/progress.json`. After an interruption, `--resume` checks the script and output digests before reusing completed calculations. The interrupted calculation starts again at its first epoch.

```bash
python tools/benchmarks/run.py --data data --out results --resume
```

The `--rescore` option loads the fitted weights into a separate directory. The molecular calculations read both checkpoints and the validation histories, while each periodic model uses the weights from its selected epoch. The water calculation also uses the stored epoch scores.

```bash
python tools/benchmarks/run.py --data data --rescore results --out replay
```

### Individual calculations

The commands below reproduce each experiment separately in a fresh results directory. For a subset of the tasks, the driver also accepts `--tasks` followed by one or more of `rmd17`, `qm7x`, `water`, `nio`, `born`, `matched`, `standard` and `joint`. The molecular fits save the partition indices, validation histories, and both the selected and final weights.

```bash
python tools/benchmarks/rmd17.py --download --data data --out results/rmd17
python tools/benchmarks/rmd17.py --data data --out results/short \
  --molecules ethanol --cutoff 1.8 --models e3_2 e3_3 mace --threads 1
python tools/benchmarks/rmd17_summary.py --data data --out results/rmd17 --short results/short
python tools/benchmarks/qm7x.py --download --data data --out results/qm7x
python tools/benchmarks/qm7x_summary.py --data data --out results/qm7x
python tools/benchmarks/rmd17.py --data data --out results/matched \
  --models e3_3 mace2 --epochs 600 --threads 1
python tools/benchmarks/rmd17_summary.py --data data --out results/matched --matched
python tools/benchmarks/qm7x.py --download --data data --out results/standard --tier standard
python tools/benchmarks/qm7x_summary.py --data data --out results/standard --tier standard --tiny-test
python docs/assets/scripts/measure_response_residuals.py --data data \
  --weights results/standard --out results/qm7x-residuals.json
```

The `--tiny-test` option matches the Standard test rows to the original 32 test geometries by sample identifier. The [Neo Tiny archive](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/canonical/neo_tiny_l1_l2_l3.h5) also supplies the water and crystal records. The nickel oxide command retrieves five raw arrays from the original DeepSPIN example. It verifies their checksums against the selected revision before converting the magnetic forces to derivatives of the unit spins.

```bash
python tools/benchmarks/water.py data/neo_tiny_l1_l2_l3.h5 \
  --out results/water-response-fit.json --save-states results/water
python tools/benchmarks/nio.py --download --data data/nio --out results/nio
python tools/benchmarks/nio.py --data data/nio --out results/joint --coupled --threads 1
python tools/benchmarks/born.py data/neo_tiny_l1_l2_l3.h5 --out results/born
```

Both the [force](../tools/benchmarks/rmd17_summary.py) and [molecular response](../tools/benchmarks/qm7x_summary.py) programs reload the selected and endpoint parameters, check the partition indices and verify the test errors against the fit histories. The force summaries appear under `rmd17` and `matched` as `rmd17.json`. The molecular summaries appear under `qm7x` and `standard` as `qm7x.json`.

For nickel oxide and the crystals, appending `--rescore` evaluates saved weights. The water calculation accepts `--rescore results/water-response-fit.json results/water` with a new output path. The periodic experiments produce `results/water-response-fit.json`, `results/nio/nio.json`, `results/joint/nio-coupled.json` and `results/born/born.json`.

The [figure script](assets/scripts/plot_benchmarks.py) reads the numerical records distributed with the article and renders the six panels in Figure 1. It loads the molecular results from `tools/benchmarks/` and the periodic results from `docs/assets/experiments/`. With `--results results`, the same script reads the five summaries from the preceding commands. The [validation plot](assets/scripts/plot_validation.py) uses only the force errors on the 50 validation structures of each trajectory.

```bash
python docs/assets/scripts/plot_benchmarks.py --output results/published-errors.png
python docs/assets/scripts/plot_benchmarks.py --results results --output results/fitted-errors.png
python docs/assets/scripts/plot_validation.py --input results/matched/rmd17.json \
  --out results/validation-forces.png
```
