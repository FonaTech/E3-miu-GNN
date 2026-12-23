# The physics behind the name E3-miu-GNN

A mirror reflection reverses the handedness of a crystal. An electric dipole reflects with the bonds that carry charge, while a magnetic moment transforms like the oriented normal to a plane. Distinguishing these two kinds of vectors lets an atomic model represent a polar distortion and a magnetic texture in the same coordinate frame.

**E3** identifies the Euclidean symmetry that relates descriptions of the same physical state in different coordinate frames. **miu**, pronounced *mu* (μ), means *mixture*. It refers to the different levels of detail at which the model represents local bonding, electric polarization and magnetic order. The **graph neural network** (GNN) carries this information between atoms as it updates their local bonding environments.

## E3 specifies the spatial symmetry

A change of frame preserves every distance in a configuration, including those between atoms outside one another’s local environments. The Euclidean group in three dimensions contains translations, rotations and reflections. With $`R`$ an orthogonal matrix and $`\mathbf t`$ a translation, the position of atom $`i`$ transforms as

```math
E(3)=\mathbb R^3\rtimes O(3), \qquad
\mathbf r_i'=R\mathbf r_i+\mathbf t,\qquad
R^{\mathsf T}R=I .
```

The order of these operations matters. If a translation by $`\mathbf t`$ precedes the rotation, the final displacement of the specimen is $`R\mathbf t`$. This action of the orthogonal group on the group of translations accounts for the semidirect product in $`E(3)`$.

In a small periodic cell, several images of the same atom can lie inside a single cutoff sphere. Each edge at site $`i`$ points toward a particular image of neighbor $`j`$. The cell carries the lattice translation $`\mathbf L_{ij}`$ of that image into $`R\mathbf L_{ij}`$, giving

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
\mathbf d'_{ij}=R\mathbf d_{ij},\qquad
\mathbf u_{ij}=\frac{\mathbf d_{ij}}{\lVert\mathbf d_{ij}\rVert}.
```

The common translation cancels at the endpoints. A radial weight depends only on the distance, while $`\mathbf u_{ij}`$ carries the orientation of the bond. The same construction applies to a molecule, wire, sheet or bulk crystal by choosing the allowed lattice translations.

Relabeling the atoms poses a separate symmetry requirement. A sum over neighbors is independent of their order, so relabeling the graph carries each atomic feature to the corresponding new site. The sum of the site energies stays fixed and the rows of the force array follow the atoms.

### A force and a spin respond differently to a mirror

An orthogonal transformation takes a force to $`R\mathbf F`$ and a spin to $`\det(R)R\mathbf S`$. The determinant records the change in handedness that accompanies an improper rotation. For two polar vectors the cross product obeys

```math
(R\mathbf v)\times(R\mathbf u)
=\det(R)\,R(\mathbf v\times\mathbf u).
```

For a proper rotation the determinant is unity, so forces and spins follow the same rotation matrix. A mirror operation reverses the handedness of the coordinate frame and has a determinant of minus one. Reflection in the $`xy`$ plane gives

```math
\begin{aligned}
(F_x,F_y,F_z)&\mapsto(F_x,F_y,-F_z),\\
(S_x,S_y,S_z)&\mapsto(-S_x,-S_y,S_z).
\end{aligned}
```

A bond parallel to the mirror normal reverses while a spin along that normal stays fixed. Their scalar product changes sign on reflection. Squaring it gives a possible anisotropy energy that distinguishes alignment along a bond from alignment across it.

Spatial parity and time reversal impose independent conditions. A spin and the normal to a plane of bonds both transform as axial vectors under spatial operations. Reversing time flips the spin and preserves the normal. In zero magnetic field a term linear in their dot product would assign different energies to two states related by time reversal.

A magnetic bond can nevertheless select a preferred sense of rotation between the spins on its two sites. For two noncollinear spins their cross product selects a normal to the plane of the spins. Its projection along a geometric axial vector gives the Dzyaloshinskii–Moriya interaction,

```math
U_{ij}^{\mathrm{DM}}=\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j),
\qquad \mathbf D_{ji}=-\mathbf D_{ij}.
```

Reversing both spins leaves their cross product unchanged, whereas exchanging the two sites reverses its sign. The antisymmetry of $`\mathbf D_{ij}`$ makes the energy independent of the order in which the pair is listed. At a cobalt–platinum interface the polar normal $`\mathbf n`$ supplies a possible [bond dependence](https://doi.org/10.1103/physrevlett.115.267210) $`\mathbf D_{ij}\propto\mathbf n\times\mathbf u_{ij}`$. If the bond midpoint is an inversion center, the operation exchanges the two sites and leaves the axial vector unchanged. Antisymmetry under exchange then gives $`\mathbf D_{ij}=0`$.

The backbone keeps distinct transformation laws in separate channels. In the [Cartesian basis](../kernel/03_backbone/02_tensor_bases.py#L7-L71), removing the trace of a symmetric three-dimensional matrix leaves five independent components that rotate together. Each angular order $`\ell`$ has $`2\ell+1`$ independent real components, and the suffix `e` or `o` gives the sign under spatial inversion.

**Table 1. Spatial representations of the atomic features**

| Feature | Order and parity | Components per channel | Geometric example |
| --- | --- | ---: | --- |
| Scalar `s` | `0e` | 1 | Dot product of two bond directions |
| Polar vector `v` | `1o` | 3 | Directed bond |
| Axial vector `a` | `1e` | 3 | Oriented normal to two bonds |
| Rank-two tensor `t2` | `2e` | 5 | Symmetric traceless part of a dyad |
| Optional rank-three tensor `t3` | `3o` | 7 | Symmetric traceless part of three polar factors |

A model can thus choose its highest angular order independently of its treatment of inversion. The [default model](../kernel/03_backbone/01_configuration.py#L16-L19) propagates the first four representations with `e3mu_use_parity=True` and `e3mu_use_l3=False`. The [sheet training preset](../kernel/17_interfaces/03_sheet_training.py#L135) adds the odd rank-three channel, which changes sign when all bond directions reverse.

The full action of the Euclidean group on an edge includes the image chosen in the neighbor list. In [FastEquivariantCoreO3](../kernel/03_backbone/06_propagation.py#L56) and [FastEquivariantBlockO3](../kernel/03_backbone/05_interaction.py#L3), the suffix names the orthogonal part of the transformation. Together with relative displacements, these channel rules give the backbone its $`E(3)`$ equivariance.

The [earlier `so3` block](../kernel/03_backbone/04_legacy_block.py#L3) adds a cross product of two polar vectors to a feature that otherwise transforms as a polar vector. These terms transform alike under proper rotations and acquire opposite signs under inversion. A checkpoint therefore inherits the spatial symmetry of the update rule selected when its weights were trained.

## miu denotes a mixture of physical descriptions

Two atomic positions determine the length and orientation of a bond. Its electric environment depends on charge redistribution across the specimen, even among sites outside the local neighborhood. Each magnetic site carries an additional degree of freedom whose orientation can vary independently of the atomic positions. Mixed granularity lets an individual bond respond to both the collective charge distribution and the magnetic order around it.

Replicating a cell multiplies the number of atoms $`N`$ and its prescribed charge $`Q`$ by the same factor. The [charge per atom](../kernel/03_backbone/07_readout.py#L70) therefore provides an intensive input for a local environment. A constrained calculation then distributes the charge among sites, allowing chemically distinct atoms to carry different $`q_i`$ while enforcing $`\sum_i q_i=Q`$.

With electric and magnetic feedback enabled, the [coupled model](../kernel/11_energy/10_coupled_model.py#L836-L886) uses each site's charge and electrostatic potential to condition the next calculation of its bonding environment. The magnetic contribution depends on squared spin length and a [neighbor average of spin dot products](../kernel/11_energy/10_coupled_model.py#L431-L440). Both survive a global spin reversal. Turning one spin changes its alignment with nearby spins and can alter the energy of a neighboring bond.

These electric and magnetic inputs remain unchanged when a spatial symmetry operation acts on the entire atomic graph. Each interaction learns its own map of the bounded inputs into changes in a channel’s gain and offset. The [feature update](../kernel/03_backbone/06_propagation.py#L184-L205) applies [feature-wise linear modulation](https://doi.org/10.1609/aaai.v32i1.11671) to the atomic features. Immediately before message passing in channel $`h`$, the atomic scalar $`s_h`$ and each directional tensor $`T_h`$ transform as

```math
\begin{aligned}
s_h'&=(1+\gamma_h^{s})s_h+\beta_h,\\
T_h'&=(1+\gamma_h^{T})T_h,\quad
T_h\in\{\mathbf v_h,\mathbf a_h,t_{2h},t_{3h}\}.
\end{aligned}
```

The hyperbolic tangent in the gain limits each multiplier to the interval between 0.75 and 1.25. A smooth bound limits the magnitude of the additive scalar shift to five in feature units. A single directional gain multiplies all spatial components and tensor orders at the same channel index. This gain commutes with every change of frame, so an electric or magnetic perturbation can vary the magnitude of a tensor while preserving its symmetry.

The model unrolls a fixed number of feedback updates, each with its own constrained charge solution. In the default sequence of two updates, the first uses the initial charges $`q^{(0)}`$ and yields a new distribution $`q^{(1)}`$. The second uses their mean, which still has the prescribed total charge. This mixing damps changes in the electric input between updates. Physical derivatives follow the dependence of the final energy on the entire sequence, including the changes in the earlier charges.

### A reciprocal response links mechanics and magnetism

Consider an exchange pair with energy $`U=-J(r)\mathbf S_1\cdot\mathbf S_2`$ and unit vector $`\mathbf u_{12}`$ pointing toward the second site. Increasing the separation and displacing the first atom toward the second have opposite effects on $`r`$. The force on the first atom and effective field on the second are

```math
\mathbf F_1=-J'(r)(\mathbf S_1\cdot\mathbf S_2)\mathbf u_{12},
\qquad
\mathbf H^{\mathrm{eff}}_2=J(r)\mathbf S_1.
```

A large positive $`J`$ favors parallel alignment of the two spins even at a separation where $`J'=0`$. A small displacement of the first atom along the bond then leaves the exchange field unchanged to first order. Away from a stationary point, the slope of the exchange interaction controls both responses,

```math
\frac{\partial F_{1\alpha}}{\partial S_{2\beta}}
=-J'(r)u_{12,\alpha}S_{1\beta}
=\frac{\partial H^{\mathrm{eff}}_{2\beta}}{\partial r_{1\alpha}} .
```

For the full system, forces and effective fields are the negative position and spin derivatives of one twice differentiable energy. With total charge, cell vectors and applied electric field held fixed, reciprocity extends to every atom pair. The [four-site calculation](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) also perturbs the electric field, probing how spin alignment reaches the dipole through the redistribution of charge.

## GNN specifies how atoms exchange information

A neighboring atom contributes more than its chemical identity and distance. After the first interaction its vector features also encode the asymmetry of its own local environment. A second atom can use the orientation of these vectors relative to the bond between them.

Let $`\mathbf v_j`$ be one polar feature on the neighboring atom. Its outer product with $`\mathbf u_{ij}`$ is a matrix that carries both an orientation and a sense of handedness. The [interaction block](../kernel/03_backbone/05_interaction.py#L158-L193) can resolve its product with the bond direction into a scalar, an axial vector and a symmetric traceless tensor,

```math
\begin{aligned}
p&=\mathbf v_j\cdot\mathbf u_{ij},\\
\mathbf a&=\mathbf v_j\times\mathbf u_{ij},\\
T&=\tfrac12\left(\mathbf v_j\mathbf u_{ij}^{\mathsf T}
+\mathbf u_{ij}\mathbf v_j^{\mathsf T}\right)-\tfrac13 p I .
\end{aligned}
```

These objects account for all nine components of the original dyad. The scalar records the projection along the bond, and the axial vector records the orientation and magnitude of its transverse part. The tensor retains information about the common axis even for parallel vectors, where the cross product vanishes. At each separation, learned radial functions control the contribution of these angular components to the message.

## Local geometry in E3-miu-GNN, NequIP and MACE

An almost pure bending vibration can vary the angle between two bonds while leaving both lengths nearly fixed. In a graph with no direct edge between the two outer atoms, the angle must reach the local energy through a shared atomic environment. The choice of angular representation determines how that environment records the bend.

Consider two identical neighbors with directions $`\mathbf u`$ and $`\mathbf w`$ at the same distance from the central atom. Both bonds have equal radial weights in any given channel. Their first polar contributions add in proportion to $`\mathbf u+\mathbf w`$, whereas the rank-two contributions add through the traceless dyads $`T(\mathbf u)=\mathbf u\mathbf u^{\mathsf T}-I/3`$ and $`T(\mathbf w)`$. For a bond angle $`\theta`$, the two relevant cross terms are

```math
\mathbf u\cdot\mathbf w=\cos\theta,\qquad
\operatorname{Tr}\!\left[T(\mathbf u)^{\mathsf T}T(\mathbf w)\right]
=\cos^2\theta-\tfrac13 .
```

The polar sum has squared norm two at a right angle. When the bonds lie along a common line, the rank-two tensors add constructively and their sum has squared Frobenius norm $`8/3`$. Using these values for normalization gives

```math
\begin{aligned}
P_1(\theta)&=\tfrac12\lVert\mathbf u+\mathbf w\rVert^2
=1+\cos\theta,\\
P_2(\theta)&=\tfrac38\lVert T(\mathbf u)+T(\mathbf w)\rVert_{\mathrm F}^2
=\tfrac14(1+3\cos^2\theta).
\end{aligned}
```

Opposite bonds cancel in the polar sum and reinforce the same axis in the rank-two sum. A small bend therefore creates a polar feature while weakening the anisotropy along the original axis. Figure 1 traces the resulting change through two successive interactions of the graph.

![The polar norm vanishes in a straight chain. The rank-two norm reaches its maximum there. The second scalar update tracks both norms.](assets/generated/angular-messages.png)

**Figure 1. Directional features carry the bond angle into the local scalar representation.** The outer atoms remain beyond the cutoff as the bond angle increases from 90° to 180° (a). Lines give the normalized squared norms and symbols sample the computed features (b). The comparison removes the smooth bound on feature magnitudes and uses the rank-two tensor before its final gain. Each trace in (c) gives the change in a central scalar feature relative to the straight chain. The logarithmic scale in (d) resolves the effect of fixing either norm input at its straight-chain value.

In the [three-atom test](../tests/test_euclidean_symmetry.py#L98), each outer atom lies 3 Å from the central atom and the cutoff radius is 4 Å. The distance between outer atoms is $`6\sin(\theta/2)`$ Å, with a minimum of $`3\sqrt{2}`$ Å over the sweep. The [angular sweep](assets/scripts/measure_angular.py) samples 181 geometries at half-degree intervals with double-precision arithmetic on the host processor. The network has eight channels, five radial basis functions and fixed initial weights drawn with seed 37.

The [computed scalar features](assets/generated/angular-messages.json) at the central atom are identical across the sweep after one interaction. At the second interaction their largest absolute change is $`1.8513\times10^{-5}`$. Holding the rank-two input fixed gives a maximum of $`1.8540\times10^{-5}`$, while holding the polar input fixed reduces it to $`3.0411\times10^{-8}`$. Fixing both reduces the change to $`2.22\times10^{-16}`$. In the channel with the largest change, the two inputs act in opposite directions at the right angle.

### Which channels mix

Cartesian symmetric traceless tensors and real spherical harmonics of a given order describe equivalent rotation representations. Different models select different products of those representations and different ways of combining repeated copies of each one. The [e3nn library](https://arxiv.org/abs/2207.09453) provides tensor products whose input and output representations determine the allowed couplings.

Consider $`C`$ copies of a polar vector and a single bond direction. Projecting each vector onto the bond produces $`C`$ scalars that may be combined freely without breaking the spatial symmetry. A dense map to $`C`$ scalar outputs assigns a radial weight to each allowed input and output pair,

```math
m_{ij,h}=\sum_{c=1}^{C}W_{hc}(r_{ij})\,
\mathbf v_{jc}\cdot\mathbf u_{ij}.
```

The E3-miu-GNN edge contraction uses $`W_{hc}=\delta_{hc}w_h`$, requiring $`C`$ radial coefficients per bond for this projection in place of $`C^2`$. Each scalar output receives the projection of a single polar input. The [site update](../kernel/03_backbone/05_interaction.py#L217-L249) then mixes scalar features, aggregated scalar messages and the incoming squared norms to set the gains for the directional channels.

Polar vectors may also mix at the same site through the bias-free maps `self_v_a` and `self_v_b`. Each map forms a linear combination of vectors, with independent weights in the two maps. Crossing their outputs gives the axial contribution

```math
\Delta\mathbf a_{ih}=g_{ih}
\left(\sum_c A_{hc}\mathbf v_{ic}\right)
\times
\left(\sum_d B_{hd}\mathbf v_{id}\right).
```

The two matrices $`A`$ and $`B`$ mix polar channels while acting identically on all three Cartesian components of each vector. The two mixtures can point in different directions, allowing the axial update to respond to noncollinear features at a single atom. A positive `pes_moment_cutoff` enables a [moment expansion](../kernel/11_energy/01_potential.py#L91) that couples different radial channels directly in the short-range energy.

### What the angular cutoff controls

Angular order sets the directional detail in an individual feature. Body order counts the distinct atoms that contribute to an interaction. A squared vector sum already includes terms involving the central atom and two neighbors, even though each vector has angular order one.

The original [NequIP model](https://doi.org/10.1038/s41467-022-29939-5) couples neighbor features to spherical harmonics and propagates them through successive interactions. In [MACE](https://doi.org/10.52202/068431-0830), products of several aggregated features give explicit correlations among neighbors within one interaction. A first-layer product of three sums over neighbors can involve three distinct neighbors and the central site, giving a four-body term. In a deeper layer the factors themselves contain features from other neighborhoods, increasing the number of atoms that can contribute to a product.

E3-miu-GNN propagates $`1+3+3+5=12`$ active components per channel through angular order two. The optional third-order feature adds seven components. Neither choice includes a pseudoscalar (`0o`), an odd rank-two tensor (`2o`), an even rank-three tensor (`3e`) or hidden features above order three. A signed volume spanned by three bonds, for instance, changes sign under inversion and would require a pseudoscalar to propagate as an individual feature.

The highest angular order required to represent an observable can exceed the angular cutoff of the hidden state. The [sheet elasticity calculation](../kernel/03_backbone/07_readout.py#L44) constructs a fourth-order bond harmonic when forming a fourth-rank stiffness tensor. In the [orbital calculation](../kernel/06_orbitals/01_angular_couplings.py#L52), real Clebsch–Gordan coefficients convert angular components into matrix elements between orbital multiplets.

A four-atom chain illustrates how graph depth affects the response to a torsion. Let the only edges connect consecutive atoms along $`A`$–$`B`$–$`C`$–$`D`$, and take the local energy to depend on the final site scalars. Rotating $`CD`$ about $`BC`$ preserves all three bond lengths and both valence angles. The scalar message from $`C`$ to $`B`$ at the second interaction projects the features onto the central bond, losing the azimuth of $`CD`$.

A vector message can still transmit the transverse component to $`B`$. By the third interaction the incoming squared norm at $`B`$ can contain $`\mathbf u_{BA}\cdot\mathbf u_{CD}`$, which varies with the dihedral angle. Axial features follow a separate route. Starting with [zero directional features](../kernel/03_backbone/06_propagation.py#L161-L164), the first interaction creates polar vectors and the second can generate axial vectors. Their squared norms first enter the local scalar update at depth three.

The [hydroxyl rotation in ethanol](BENCHMARKS.md#torsional-torque-in-ethanol) isolates this dependence on depth. Reducing the cutoff removes the direct methyl–hydrogen contacts across the central bond. A projection of the force onto the rotational displacement then measures how much angular information has reached the energy.

## Conservation laws and response across scales

Enlarging the neighborhood gives an atom more information about its surroundings. Charge conservation poses a different problem. A change in electronegativity can shift charge between distant atoms even when the changes to their local environments are independent. In E3-miu-GNN the [shared atomic state](../kernel/04_geometry/02_state.py) supplies the parameters of the electric problem, whose solution connects these neighborhoods.

Table 2 compares how atomistic models represent local geometry and how they introduce variables with a longer range or different symmetry. Some models take the electronic state as an input. Others determine it from collective variables that respond to local atomic environments.

**Table 2. Physical variables and their representation in atomistic models**

| Quantity | Mechanism in related work | E3-miu-GNN |
| --- | --- | --- |
| Bond angle | [PaiNN](https://proceedings.mlr.press/v139/schutt21a.html) contracts learned combinations of vectors. [NequIP](https://doi.org/10.1038/s41467-022-29939-5) couples neighboring features to spherical harmonics of each bond. | Projections and traceless dyads preserve the first two angular moments of the bonds in a channel. |
| Correlations among neighbors | [MACE](https://doi.org/10.52202/068431-0830) forms symmetric products of pooled features. [Equiformer](https://openreview.net/forum?id=_efamP7PSjg) uses invariant attention weights to combine directional messages. | Tensor norms and repeated interactions couple several bonds. An optional expansion contracts moments across radial channels. |
| Spatial range | [Allegro](https://doi.org/10.1038/s41467-023-36329-y) evaluates a directed pair within the neighborhood of its central atom. [SevenNet](https://doi.org/10.1021/acs.jctc.4c00190) exchanges features and gradients across spatial domains. | Each local interaction adds a graph step. The electric problem couples all sites in the same charge constraint. |
| Charge redistribution | The [fourth-generation high-dimensional neural network potential](https://doi.org/10.1038/s41467-020-20427-2) (4G-HDNNP) passes [equilibrated charges](https://doi.org/10.1021/j100161a070) to the short-range energy. [SpookyNet](https://doi.org/10.1038/s41467-021-27504-0) embeds the total charge and spin state. | Atomic charges and potentials modulate local features over a fixed number of updates. |
| Polarization and long-range energy | The [self-consistent field neural network](https://doi.org/10.1038/s41467-022-29243-2) (SCFNN) iterates Wannier centers and fields to convergence. [Latent Ewald summation](https://doi.org/10.1038/s41524-025-01577-7) (LES) augments local models such as the [Cartesian atomic cluster expansion](https://doi.org/10.1038/s41524-024-01332-4) (CACE). | Separate linear systems determine constrained charges and induced dipoles. An applied field enters the energy that determines forces. |
| Magnetic order | [CHGNet](https://doi.org/10.1038/s42256-023-00716-3) learns local moments during pretraining. [DeepSPIN](https://doi.org/10.1103/physrevb.110.064427) encodes a spin as the displacement of an auxiliary site. | Squared spin length and pair alignment enter the graph as quantities even under time reversal. |
| Magnetic force | [SpinGNN](https://doi.org/10.1103/physrevb.109.144426) combines environment-dependent exchange with spin-dependent edge features. [MagNet](https://doi.org/10.1007/s44214-024-00055-3) differentiates energy in atomic and magnetic coordinates. | Exchange and anisotropy contribute to the same energy as local bonding. Its spin gradient gives the effective field. |
| Orbital matrix elements | [DeepH](https://doi.org/10.1038/s43588-022-00265-6) predicts blocks in local orbital frames. [DeepH-E3](https://doi.org/10.1038/s41467-023-38468-8) and [HamGNN](https://doi.org/10.1038/s41524-023-01130-4) impose the orbital transformation law on the output. | Angular couplings assemble real-space blocks of the Hamiltonian and overlap matrices. |
| Optical excitation | [BerkeleyGW](https://doi.org/10.1016/j.cpc.2011.12.006) computes quasiparticle corrections and solves the Bethe–Salpeter equation for correlated electron–hole states. | A causal spectral model predicts excitation energies and oscillator strengths. The orbital calculation supplies a separate basis of transitions. |
| Electron–phonon scattering | [EPW](https://doi.org/10.1016/j.cpc.2016.07.028) interpolates short-range matrix elements in a Wannier basis and restores the long-range polar term. | The local vertex uses derivatives of the Hamiltonian and overlap. Effective charges and dielectric screening enter the polar term. |

### Distinct responses of the same sheet

A suspended insulating sheet illustrates why several observables need different physical information about the same atoms. Stretching the sheet changes the bond lengths and can also move the atoms relative to one another within a cell. At equilibrium the [internal displacements](../kernel/09_hamiltonian/05_force_constants.py) lower the strain energy by an amount set by the forces that strain induces and the stiffness of the internal modes.

For a sheet under a small in-plane strain $`\eta`$, the stress conjugate to that strain is $`A^{-1}\partial U/\partial\eta`$. The [normalization](../kernel/04_geometry/01_geometry.py) uses the area $`A`$ of the two periodic lattice vectors. Increasing the cell height leaves this stress unchanged whenever the in-plane energy derivative and the sheet area stay fixed. A wire uses its repeat length and a bulk crystal its volume.

An electric field probes how much charge the same internal motions transport. In the [interband optical response](OPTICAL_RESPONSE.md), the zero-frequency limit measures the electronic polarizability with the atoms fixed. Allowing the ions to relax adds the response of the infrared-active modes. The [electron–phonon calculation](QUANTUM_BAND_AND_EPC.md) uses the mass-normalized displacements of these modes to project changes in orbital matrix elements onto a particular vibration.

Inversion symmetry places a further restriction on the response to two incident fields. Inverting both fields preserves their product and reverses the emitted polarization, so the bulk electric-dipole second harmonic vanishes in a centrosymmetric crystal. In a polar sheet the [second-harmonic tensor](../kernel/05_response/05_objectives.py#L523) can include a mixed-symmetry component of angular order two. This component belongs to the response tensor formed at the output.

### Derivative order and computational cost

Fitting a force requires differentiating the energy once in position and once in a model parameter. Fitting a force constant can raise the derivative order to three. Each radial coefficient that enters a forward contraction contributes derivatives to these calculations. A diagonal contraction limits the number of such functions, at the expense of direct coupling between different input and output channels on an edge.

Automatic differentiation must retain or recompute the intermediate quantities needed by the derivatives. Building a supercell for a [phonon calculation](../kernel/09_hamiltonian/06_differentiation.py) adds atomic images, each with its own bond features and associated position derivatives. The size of the electric problem grows as well. For $`N`$ atomic sites, the charge matrix has $`N`$ rows and the induced-dipole matrix has $`3N`$. Doubling the number of sites therefore quadruples the dense storage and raises the leading arithmetic cost of a Cholesky factorization eightfold.

Different implementations can evaluate a given angular contraction with instructions tailored to the processor. NequIP supports [specialized graphics processor kernels](https://nequip.readthedocs.io/en/latest/guide/accelerations/gpu_kernel_modifiers.html). MACE supports [Metal Performance Shaders on Apple silicon](https://mace-docs.readthedocs.io/en/latest/guide/training.html) and [molecular dynamics on multiple graphics processors](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html). E3-miu-GNN implements the Cartesian contractions directly in PyTorch and [Apple MLX](../kernel/12_mlx/04_propagation.py), with no dependency on e3nn. The [TorchScript export](../kernel/12_mlx/11_torchscript.py#L286) carries the same operations into a serialized model. The [backend measurements](MLX_BACKEND_AND_PARITY.md) compare observables and parameter gradients at identical weights.

## Reproducing the symmetry checks

The [symmetry tests](../tests/test_euclidean_symmetry.py#L52) transform the hidden tensors on a periodic graph, varying the feedback and rank-three settings. They also compare physical outputs and mixed derivatives on finite clusters. After [installation](../README.md#installation-and-first-calculation), run these commands at the repository root.

```bash
python3 -m pytest -q tests/test_euclidean_symmetry.py
python3 E3_miu_GNN.py self-test --quick --seed 7 --output symmetry.json
python3 docs/assets/scripts/measure_angular.py --out-dir build/angle
```

The quick self-test records individual residuals for a separate two-atom calculation. The last command regenerates Figure 1 and the numerical arrays for each angle. The [reported residuals](../IMPLEMENTATION_STATUS.md) use the precision of the corresponding calculation.

The neutral cluster in the dipole test makes the translation law especially simple. For a charged cluster the raw moment $`\sum_iq_i\mathbf r_i`$ changes by $`Q\mathbf t`$ under a uniform translation, and that term vanishes at neutrality. A change of frame also transforms the cell, spins and applied field together. Holding the laboratory field fixed while rotating a specimen can change its energy by changing the orientation of its dipole relative to the field.
