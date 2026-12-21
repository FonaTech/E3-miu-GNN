# Coupling local bonding, charge redistribution and spin order in an E(3)-equivariant graph neural network

**Yufeng Zhan (Fona)**

E3-miu-GNN · Socket-v6 · December 2026

[Figures](assets/publication/README.md) · [Equations](FORMULAE.md) · [Source map](SOURCE_MAP.md) · [Numerical methods](REPRODUCIBILITY.md)

## Abstract

Atomic forces in a magnetic material depend on both the charge distribution and the orientation of neighbouring spins. Local coordination sets the bond geometry, while charge can redistribute across the entire specimen. We introduce E3-miu-GNN, a graph neural network that couples an E(3)-equivariant description of atomic environments to charge equilibration and a spin Hamiltonian. The network uses local potentials and spin correlations to update atomic features while preserving the transformation laws of each tensor. Differentiating the resulting energy gives forces and effective magnetic fields. In a four-site calculation, varying one spin changed a force on a neighbouring site. Displacing that site produced the reciprocal response in the effective magnetic field. The independent central differences agreed within $`7.59\times10^{-14}`$ eV Å⁻¹ per unit spin. The same atomic features supply elastic, optical and orbital calculations. The interband spectrum recovers the static electronic response at fixed ionic positions. The periodic subspace sets the normalization for wires, sheets and bulk solids.

## Introduction

Displacing an atom in a magnet changes the orbital overlap and can alter the exchange interaction between neighbouring spins. Conversely, reorienting the spins can change the force on an atom at fixed geometry. A mixed derivative of the energy quantifies both responses.

Density functional theory provides a common basis for calculating energies and electronic response [1, 2]. Learned force fields approximate the dependence of the energy on atomic geometry. In NequIP, successive interactions build correlations between neighbours by coupling atomic features to spherical harmonics of bond directions [3]. MACE constructs products of pooled neighbour features within a single interaction [4].

NequIP and MACE are force fields specialized for high-body-order representations of local atomic geometry, whereas E3-miu-GNN is a unified computational physics kernel built on a lightweight, strictly E(3)-equivariant backbone and centred on multiphysics conservation laws and causal response functions that recover the static limit.

A change in atomic coordination can redistribute charge beyond the range of a local interaction. The total charge constrains that redistribution. In an insulator, the electronic response to a slowly varying electric field must approach the static electronic polarizability at fixed ionic positions. These constraints link a local representation to observables of the whole system.

Charge equilibration couples site populations through an electrostatic energy and a global constraint [5]. Learned models have incorporated long-range electrostatics through self-consistent fields [6] and electronic information through magnetic moment supervision [7]. DeepSPIN treats atomic and magnetic degrees of freedom in a common energy model [8]. We examine how these descriptions can modify the atomic representation while retaining the spatial symmetry of each observable.

In the name **E3-miu-GNN**, *E3* denotes the Euclidean group in three dimensions. *miu*, pronounced *mu* (μ), means *mixture*. It refers to the interaction of local bonding, collective electrostatics and site-resolved magnetism. *GNN* denotes the graph neural network through which the atoms exchange information [9].

## Equivariant representation of the atomic environment

Each directed edge connects a site $`i`$ to a neighbour $`j`$ or one of its periodic images. The displacement $`\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i`$ includes the lattice translation $`\mathbf L_{ij}`$. A common translation of the atoms cancels. An orthogonal transformation $`R`$ of the positions and cell maps each displacement to $`R\mathbf d_{ij}`$.

A reflection distinguishes polar from axial features. A polar vector $`\mathbf v`$ transforms as $`R\mathbf v`$, whereas a cross product of two polar vectors transforms as $`\det(R)R(\mathbf v\times\mathbf u)`$. The default network carries the two quantities in separate channels. Relative displacements and parity-resolved tensor operations together implement the action of $`E(3)=\mathbb R^3\rtimes O(3)`$.

![Molecular, wire, sheet and bulk structures share a representation of atomic neighbourhoods.](assets/proposal/socket-v6-unified-backbone.png)

**Figure 1. Atomic features and response calculations.** The same atomic sites carry scalar, polar vector, axial vector and symmetric traceless rank-two features. The gold path returns electric and magnetic information to the graph. Later calculations combine electronic states with lattice vibrations.

The base model propagates even scalars, odd polar vectors, even axial vectors and even rank-two tensors. The two-dimensional training preset adds odd rank-three tensors. The [message-passing block](../kernel/03_backbone/05_interaction.py) contracts these Cartesian features with the bond direction. For a polar feature $`\mathbf v_j`$ and a bond direction $`\mathbf u_{ij}`$, the scalar, axial and rank-two contributions include

```math
\mathbf v_j\cdot\mathbf u_{ij},\qquad
\mathbf v_j\times\mathbf u_{ij},\qquad
\operatorname{ST}(\mathbf v_j\otimes\mathbf u_{ij}).
```

Here $`\operatorname{ST}`$ denotes the symmetric traceless projection. Scalar filters control the contribution of each radial and angular channel. The node update also forms an axial vector by taking the cross product of two independently learned combinations of polar features.

## Coupling charge and spin to the local energy

The atomic graph predicts the local energetic cost of redistributing charge. For site electronegativities $`\boldsymbol\chi`$, hardnesses $`\boldsymbol\eta`$ and external potential $`\boldsymbol\phi`$, the model solves

```math
\mathbf q^*=\underset{\mathbf 1^\mathsf T\mathbf q=Q}{\arg\min}
\left[
(\boldsymbol\chi+\boldsymbol\phi)^\mathsf T\mathbf q+
\frac{1}{2}\mathbf q^\mathsf T
\left(\operatorname{diag}(\boldsymbol\eta)+K^{(d)}\right)\mathbf q
\right].
```

The rank $`d`$ counts the independent periodic directions. It selects the electrostatic boundary condition for $`K^{(d)}`$. The periodic options include particle mesh Ewald methods [10, 11] and a slab correction [12]. Induced dipoles interact through a damped dipole tensor [13]. The charge distribution also determines the atomic coefficients of the D4 dispersion energy [14].

The local energy readout can condition on the charge per atom $`Q/N`$. Replication of the unit cell and its total charge by the same factor preserves this quantity. The charge-equilibration solution supplies separate values for inequivalent sites.

For each interacting pair, the magnetic energy includes an exchange term $`-J_{ij}\mathbf S_i\cdot\mathbf S_j`$. Single-ion anisotropy couples a spin to its local tensor environment. An optional Dzyaloshinskii–Moriya term couples the spin cross product to an axial vector. All three contributions remain invariant under simultaneous reversal of the spins.

![Electrostatic and magnetic variables modify local features, and the total energy supplies forces, force constants and effective fields.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Figure 2. Coupling between physical descriptions.** Charge equilibration (QEq) fixes the net charge. Particle mesh Ewald (PME) summation describes periodic electrostatics when selected. The magnetic branch includes an optional Dzyaloshinskii–Moriya interaction (DMI). Feature-wise linear modulation (FiLM) passes local electric and spin information to the next atomic update.

Feature-wise linear modulation [15] maps site charge, electric potential, squared spin length and local spin alignment to bounded coefficients. A scalar channel receives a gain and a shift. All components of a directional channel receive a common gain. This scalar multiplication commutes with the action of the rotation or reflection matrix. The model repeats the [coupled update](COUPLING.md) a fixed number of times.

## A reciprocal force and field response

The model adds the local, electrostatic, dispersion, magnetic and field-dependent energies. A spin rotation can affect the local energy through the updated graph. Differentiating the total energy retains this dependence in the effective magnetic field,

```math
F_{i\alpha}=-\frac{\partial E_{\mathrm{tot}}}{\partial r_{i\alpha}},
\qquad
H^{\mathrm{eff}}_{j\beta}=-\frac{\partial E_{\mathrm{tot}}}{\partial S_{j\beta}}.
```

When the energy has continuous second derivatives, a mechanical measurement and a magnetic measurement probe the same mixed derivative,

```math
\frac{\partial F_{i\alpha}}{\partial S_{j\beta}}
=\frac{\partial H^{\mathrm{eff}}_{j\beta}}{\partial r_{i\alpha}} .
```

We evaluated both derivatives independently in a neutral four-site iron cluster with non-collinear spins. One calculation perturbed the second spin along $`y`$, and the other displaced the first atom along $`x`$. The model included charge equilibration, exchange, magnetic anisotropy, antisymmetric exchange and two feedback updates.

We varied the contribution of spin alignment to the atomic features while holding the magnetic Hamiltonian parameters fixed. In the first calculation, only charge and potential entered the feedback. In the second, the [alignment coefficients](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) ranged from −0.08 to 0.08. The table reports central differences in eV Å⁻¹ per unit spin.

| Feedback inputs | $`\partial F_{1x}/\partial S_{2y}`$ | $`\partial H^{\mathrm{eff}}_{2y}/\partial r_{1x}`$ | Absolute difference |
| --- | ---: | ---: | ---: |
| Charge and potential | 3.0839087978 × 10⁻⁵ | 3.0839088054 × 10⁻⁵ | 7.59 × 10⁻¹⁴ |
| Charge, potential and spin alignment | −3.7211844616 × 10⁻⁴ | −3.7211844613 × 10⁻⁴ | 2.98 × 10⁻¹⁴ |

The alignment contribution changed the sign of the mixed response in this example. The two derivative estimates agreed in both calculations. A separate reversal of the second spin preserved its length and changed the site charges only when alignment entered the feedback. The largest absolute [change in site charge](COUPLING.md#isolating-the-effect-of-spin-alignment) was $`1.78\times10^{-5}`$ elementary charges. Simultaneous reversal of all four spins preserved the charge distribution.

## Mechanical, optical and electronic response

The energy derivative with respect to strain scales with the amount of material in the cell. A wire has a repeat length, a sheet an in-plane area and a bulk solid a volume. The model projects strain onto the periodic subspace and divides by the corresponding measure. An increase in vacuum height therefore leaves the normalization of sheet stress unchanged.

In linear response, a retarded susceptibility relates a time-dependent field to the induced polarization [16]. The [optical kernel](OPTICAL_RESPONSE.md) constructs the interband spectrum from transition thresholds and continuum poles. Local-field screening modifies the independent-particle response. Electron–hole attraction can move spectral weight below the continuum edge.

![Electronic transitions supply screened optical spectra, bound excitons and second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Figure 3. Electronic polarization and optical spectra.** The independent-particle approximation (IPA) supplies a reference spectrum for the random phase approximation (RPA). The Bethe–Salpeter equation (BSE) branch represents electron–hole attraction. Second-harmonic generation (SHG) couples two incident fields to the polarization at twice the incident frequency.

The electric-dipole second-order susceptibility changes sign under inversion [17]. In a centrosymmetric structure, each inverted environment contributes the opposite tensor. The static limit also permits permutation of the Cartesian indices under the conditions of Kleinman symmetry [18]. We evaluated both constraints independently.

The [orbital calculation](QUANTUM_BAND_AND_EPC.md) constructs real-space Hamiltonian and overlap blocks from the bond features. Bloch summation gives the generalized eigenproblem $`H(\mathbf k)c_n=\epsilon_n S(\mathbf k)c_n`$. Derivatives of the total energy in a supercell give the force constants and, after mass weighting, the phonon modes. The electron–phonon matrix element couples electronic states through displacement along a mode. For polar materials a long-range contribution depends on the dielectric response and the Born effective charges [19].

![Real-space matrices yield electronic states while supercell displacements yield normal modes.](assets/proposal/quantum-band-epc-supercell.png)

**Figure 4. Orbitals and lattice motion.** The two paths share a local orbital environment. The upper path gives electronic bands and transition amplitudes. The lower path gives normal modes. Scattering changes the electron momentum by the phonon wavevector up to a reciprocal lattice vector.

## Training across electronic-structure sources

The [data collection](DATASETS.md) spans molecular reference calculations such as QM7-X [20] and periodic solid-state archives. Identical elements can carry different energy references across electronic-structure methods. We estimate source-specific elemental offsets from the training structures. A common shift within each source supplies the reference for an element absent from that source during fitting.

At fixed composition an elemental offset cancels from energy differences and leaves forces unchanged. For each structure, the observation mask selects the available targets. We fit the metal classification threshold on the training split and retain it for all held-out structures.

![Source-specific energy offsets, charge conditioning and label masks precede training and evaluation.](assets/proposal/multisource-0d-3d-contract.png)

**Figure 5. Reference fitting and classification.** Horizontal marks denote energy zeros and filled cells identify observed targets. The distributions on the right illustrate the application of a training threshold to held-out examples. The [calibration calculation](MULTISOURCE_AND_CALIBRATION.md) uses synthetic scores.

## Numerical experiments

We first isolated angular information on a [three-site graph](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) with two equal bonds. Changing their angle from 180° to 90° preserved the edge lengths and the first scalar update. The polar messages cancelled in the linear geometry and added to a nonzero vector in the bent geometry. After the second interaction, the largest central scalar difference was $`1.85\times10^{-5}`$ in model units.

We transformed the positions, spins and applied field together in a double-precision calculation on an iron pair. For each quantity we compared the transformed prediction with the tensor obtained by transforming the original prediction. The table gives the largest absolute component difference in each observable.

| Observable | Rotation | Reflection | Unit |
| --- | ---: | ---: | --- |
| Energy | 0 | 0 | eV |
| Force | `8.67 × 10⁻¹⁹` | 0 | eV Å⁻¹ |
| Dipole | `2.17 × 10⁻¹⁹` | 0 | e Å |
| Polarizability | `4.44 × 10⁻¹⁶` | 0 | Å³ |

A separate four-atom sheet contained two inversion-related pairs. The largest absolute component of the reduced second-harmonic response was $`2.69\times10^{-24}`$ over the sampled frequencies. The [numerical record](assets/generated/figure_provenance.json) also reports the static permutation residual and the error in the zero-frequency electronic response.

![Forward and reverse derivatives of a common checkpoint on PyTorch and MLX.](assets/proposal/mlx-metal-dual-backend.png)

**Figure 6. Model evaluation on two backends.** PyTorch and MLX read the same parameters. A vector–Jacobian product (VJP) returns gradients from MLX to the PyTorch optimizer. The comparison includes both forward observables and parameter gradients.

We compared the two backends on local energy, coupled charge and spin, charge-conditioned energy and optical spectra. The largest relative parameter-gradient difference in double precision was $`3.72\times10^{-12}`$. In single precision on Metal the largest differences occurred in the joint charge and spin gradient and the forward optical response. Their values were $`2.34\times10^{-3}`$ and $`3.68\times10^{-4}`$, respectively. The [backend comparison](MLX_BACKEND_AND_PARITY.md) specifies the normalization and precision for each calculation.

## Discussion

The separation of polar and axial features determines how the model transforms under reflection. The choice of angular orders and tensor products determines which correlations the hidden state can express. The default network propagates angular orders through two. Elasticity uses a fourth-order bond harmonic at readout, and the orbital Hamiltonian uses real Clebsch–Gordan coefficients.

A [fully connected tensor product in e3nn](https://docs.e3nn.org/en/stable/api/o3/o3_tp.html) can assign an independent coefficient to each allowed combination of channels. For a single bond harmonic and $`C`$ input and output channels, a dense map has $`C^2`$ coefficients. The channelwise contraction uses $`C`$ coefficients on the same path. The [three-site example](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) shows how the subsequent scalar update still resolves a bond angle.

These choices affect the derivatives retained during training. A force loss requires a mixed position–parameter derivative. Fitting an energy Hessian can require third derivatives. Extending the hidden representation to additional parities and higher neighbour correlations creates a measurable trade-off between response accuracy, derivative evaluation time and memory use. The reciprocal force and field calculation provides a common physical test for these extensions.

## Code, data and attribution

The [software](../E3_miu_GNN.py) and its [source index](../kernel/README.md) are by **Yufeng Zhan and Guohua Hu**. The [research and non-commercial license](../LICENSE) and [notice](../NOTICE.md) describe the terms for use and redistribution. The [dataset guide](DATASETS.md) identifies the source collections. The [reproducibility guide](REPRODUCIBILITY.md) describes the numerical experiments.

## References

1. P. Hohenberg and W. Kohn. [Inhomogeneous Electron Gas](https://doi.org/10.1103/PhysRev.136.B864). *Physical Review* **136**, B864–B871 (1964).
2. W. Kohn and L. J. Sham. [Self-Consistent Equations Including Exchange and Correlation Effects](https://doi.org/10.1103/PhysRev.140.A1133). *Physical Review* **140**, A1133–A1138 (1965).
3. S. Batzner et al. [E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials](https://doi.org/10.1038/s41467-022-29939-5). *Nature Communications* **13**, 2453 (2022).
4. I. Batatia et al. [MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://proceedings.neurips.cc/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html). *Advances in Neural Information Processing Systems* **35** (2022).
5. A. K. Rappé and W. A. Goddard III. [Charge equilibration for molecular dynamics simulations](https://doi.org/10.1021/j100161a070). *The Journal of Physical Chemistry* **95**, 3358–3363 (1991).
6. A. Gao and R. C. Remsing. [Self-consistent determination of long-range electrostatics in neural network potentials](https://doi.org/10.1038/s41467-022-29243-2). *Nature Communications* **13**, 1572 (2022).
7. B. Deng et al. [CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling](https://doi.org/10.1038/s42256-023-00716-3). *Nature Machine Intelligence* **5**, 1031–1041 (2023).
8. T. Yang et al. [Deep Learning Illuminates Spin and Lattice Interaction in Magnetic Materials](https://arxiv.org/abs/2304.09606). Preprint, arXiv 2304.09606 (2023).
9. Y. Zhan and G. Hu. [E3-miu-GNN, Socket-v6](https://github.com/FonaTech/E3-miu-GNN/tree/Advanced-Release). Research software (2026).
10. T. Darden, D. York, and L. Pedersen. [Particle mesh Ewald: An N log(N) method for Ewald sums in large systems](https://doi.org/10.1063/1.464397). *The Journal of Chemical Physics* **98**, 10089–10092 (1993).
11. U. Essmann et al. [A smooth particle mesh Ewald method](https://doi.org/10.1063/1.470117). *The Journal of Chemical Physics* **103**, 8577–8593 (1995).
12. I.-C. Yeh and M. L. Berkowitz. [Ewald summation for systems with slab geometry](https://doi.org/10.1063/1.479595). *The Journal of Chemical Physics* **111**, 3155–3162 (1999).
13. B. T. Thole. [Molecular polarizabilities calculated with a modified dipole interaction](https://doi.org/10.1016/0301-0104(81)85176-2). *Chemical Physics* **59**, 341–350 (1981).
14. E. Caldeweyher et al. [A generally applicable atomic-charge dependent London dispersion correction](https://doi.org/10.1063/1.5090222). *The Journal of Chemical Physics* **150**, 154122 (2019).
15. E. Perez et al. [FiLM: Visual Reasoning with a General Conditioning Layer](https://doi.org/10.1609/aaai.v32i1.11671). *Proceedings of the AAAI Conference on Artificial Intelligence* **32** (2018).
16. R. Kubo. [Statistical-Mechanical Theory of Irreversible Processes. I. General Theory and Simple Applications to Magnetic and Conduction Problems](https://doi.org/10.1143/JPSJ.12.570). *Journal of the Physical Society of Japan* **12**, 570–586 (1957).
17. C. Aversa and J. E. Sipe. [Nonlinear optical susceptibilities of semiconductors: Results with a length-gauge analysis](https://doi.org/10.1103/PhysRevB.52.14636). *Physical Review B* **52**, 14636–14645 (1995).
18. D. A. Kleinman. [Nonlinear Dielectric Polarization in Optical Media](https://doi.org/10.1103/PhysRev.126.1977). *Physical Review* **126**, 1977–1979 (1962).
19. C. Verdi and F. Giustino. [Fröhlich Electron-Phonon Vertex from First Principles](https://doi.org/10.1103/PhysRevLett.115.176401). *Physical Review Letters* **115**, 176401 (2015).
20. J. Hoja et al. [QM7-X, a comprehensive dataset of quantum-mechanical properties spanning the chemical space of small organic molecules](https://doi.org/10.1038/s41597-021-00812-2). *Scientific Data* **8**, 43 (2021).
