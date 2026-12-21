# The physics behind the name E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

Consider two neighboring magnetic atoms. A rigid rotation of the specimen, its spins and the applied electric field leaves the energy unchanged. Rotating one spin relative to the other can change the force along their bond. A model of that bond must distinguish a change of reference frame from a change of physical state.

**E3** specifies how the model responds to a change of frame. **miu**, pronounced *mu* (μ), means *mixture*. It describes the coupling of local bonding, collective charge redistribution and atomic spins. **GNN** identifies the graph neural network that carries this information between atomic sites.

The three columns below follow a single magnetic bond. They connect its electric environment on the left to its local geometry in the center and its spin state on the right. The bottom row shows which quantities return to the atomic interactions.

![Atomic environments, electric fields and spin interactions contribute to a common energy through updates to a shared graph.](assets/proposal/mixed-granularity-charge-spin-film.png)

*Coupling across physical scales.* The atomic graph supplies the local features used to calculate charges and spin interactions. Charge equilibration (QEq) enforces the specified total. Feature-wise linear modulation (FiLM) returns charge, potential and spin invariants to the graph before the energy is evaluated. The negative position and spin gradients give the forces and effective magnetic fields.

## E3 specifies the spatial symmetry

The Euclidean group in three dimensions combines translations with rotations and reflections. For an orthogonal matrix $`R`$ and a translation $`\mathbf t`$, its action on atomic positions is

```math
E(3)=\mathbb R^3\rtimes O(3), \qquad
\mathbf r_i' = R\mathbf r_i+\mathbf t,\qquad R^\mathsf T R=I .
```

A directed edge from atom $`i`$ to an image of atom $`j`$ carries the displacement

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
\mathbf d_{ij}'=R\mathbf d_{ij}.
```

The lattice translation $`\mathbf L_{ij}`$ rotates or reflects with the cell. A common translation cancels between the endpoints. The distance remains fixed, and the bond direction transforms as a polar vector. This construction applies to isolated molecules, wires, sheets and bulk crystals. Their periodic boundary conditions determine the allowed images.

### A force and a spin respond differently to a mirror

A force transforms as $`\mathbf F'=R\mathbf F`$. A spin transforms as $`\mathbf S'=\det(R)R\mathbf S`$. The distinction follows from the transformation of a cross product of polar vectors,

```math
(R\mathbf v)\times(R\mathbf u)
=\det(R)\,R(\mathbf v\times\mathbf u).
```

Under inversion, a bond vector reverses and a spin retains its direction. Under time reversal, the spin reverses while the bond stays fixed. A reflection in the xy plane gives a direct way to follow these signs,

```math
\begin{aligned}
(F_x,F_y,F_z)&\mapsto(F_x,F_y,-F_z),\\
(S_x,S_y,S_z)&\mapsto(-S_x,-S_y,S_z).
\end{aligned}
```

The component of a spin normal to the mirror stays fixed. A bond along the same normal reverses. A dot product of that bond with a spin changes sign under reflection and under time reversal. Squaring the dot product gives an allowed axial anisotropy energy. A hidden axial vector and a physical spin can share a spatial transformation law while having different responses to time reversal.

The default backbone stores each quantity in a channel with a definite transformation law. The integer $`\ell`$ gives the angular order. The suffixes `e` and `o` denote even and odd parity under spatial inversion.

| Feature | Representation | Independent components per channel | Example |
| --- | --- | ---: | --- |
| `s` | `0e` | 1 | Scalar contraction of two polar vectors |
| `v` | `1o` | 3 | Bond direction |
| `a` | `1e` | 3 | Cross product of two polar vectors |
| `t2` | `2e` | 5 | Symmetric traceless part of a dyadic product |
| `t3` | `3o` | 7 | Symmetric traceless part of a third-rank polar tensor |

The [default model](../kernel/03_backbone/01_configuration.py) sets `e3mu_use_parity=True` and `e3mu_use_l3=False`. It propagates the first four features. The `train-2d` preset also enables `t3` through `e3mu_use_l3`. The suffix in [FastEquivariantCoreO3](../kernel/03_backbone/06_propagation.py#L56) and [FastEquivariantBlockO3](../kernel/03_backbone/05_interaction.py#L3) denotes the orthogonal part of the symmetry. Relative displacements supply translation invariance. Together these operations give the default backbone E(3) equivariance.

The [legacy `so3` configuration](../kernel/03_backbone/04_legacy_block.py#L3) adds cross products of polar vectors to polar features. Those terms transform alike under proper rotations and acquire opposite signs under inversion. Checkpoint metadata identifies which update rule a model uses.

## miu denotes a mixture of physical descriptions

An atom has a local coordination environment, a share of the total charge and, in a magnetic system, a spin. Each description draws on a different set of neighbors. The electric potential at a site can change when charges rearrange far outside the local graph cutoff. A spin rotation can change the exchange energy at fixed interatomic separation.

With charge equilibration active, the model solves for site charges subject to $`\sum_i q_i=Q`$. The local potential can also use the charge per atom $`Q/N`$. Replicating a cell and its charge by the same factor preserves this intensive input. Inequivalent sites can carry different charges.

The [coupled calculation](COUPLING.md) returns four scalars to the graph through feature-wise linear modulation (FiLM). They encode site charge, electric potential, squared spin length and neighboring spin alignment. Reversing every spin preserves both spin scalars. Rotating one spin changes the pair alignment, which can alter the local energy and the force.

Each block learns an additive shift and a gain for its scalars. One gain per feature channel multiplies all components of its directional tensors. A common scalar factor commutes with the action of $`R`$. The environment can change the strength of a directional response while preserving its transformation law.

### A reciprocal response links mechanics and magnetism

The model evaluates one energy $`E_{\mathrm{tot}}`$ after the configured feedback steps. A displacement and a spin variation probe different derivatives of that energy,

```math
F_{i\alpha}=-\frac{\partial E_{\mathrm{tot}}}{\partial r_{i\alpha}},
\qquad
H^{\mathrm{eff}}_{j\beta}=-\frac{\partial E_{\mathrm{tot}}}{\partial S_{j\beta}} .
```

For a twice continuously differentiable energy, the mixed derivatives commute at fixed charge, applied field and cell,

```math
\frac{\partial F_{i\alpha}}{\partial S_{j\beta}}
=
\frac{\partial H^{\mathrm{eff}}_{j\beta}}{\partial r_{i\alpha}} .
```

An exchange pair makes the sign of this identity explicit. Write $`U=-J(r)\mathbf S_1\cdot\mathbf S_2`$ and let u point from the first site to the second. The force on the first site is $`-J'(r)(\mathbf S_1\cdot\mathbf S_2)u`$ and the field at the second is $`J(r)\mathbf S_1`$. Differentiating in either order gives

```math
\frac{\partial F_{1a}}{\partial S_{2b}}
=-J'(r)u_a S_{1b}
=\frac{\partial H^{\rm eff}_{2b}}{\partial r_{1a}} .
```

The force response vanishes at a stationary point of the exchange coefficient even when the effective field is large. A spin perturbation away from such a point changes the force on the first atom. Displacing that atom changes the effective field at the second site. The same mixed derivative sets both responses. The [reciprocity test](../tests/test_euclidean_symmetry.py) evaluates these responses independently on a four-atom cluster with non-collinear spins. A separate [spin-reversal experiment](COUPLING.md#isolating-the-effect-of-spin-alignment) traces charge redistribution to a specific feedback coefficient.

## GNN specifies how atoms exchange information

Atoms form nodes. Edges connect neighbors within the cutoff, including periodic images. A message combines the neighboring features with a radial filter and the direction $`\mathbf u_{ij}`$ of the bond. One polar feature $`\mathbf v_j`$ can generate three distinct messages,

```math
\underbrace{\mathbf v_j\cdot\mathbf u_{ij}}_{\text{scalar}},\qquad
\underbrace{\mathbf v_j\times\mathbf u_{ij}}_{\text{axial vector}},\qquad
\underbrace{\mathrm{ST}(\mathbf v_j\otimes\mathbf u_{ij})}_{\text{rank-two tensor}} .
```

Here $`\mathrm{ST}`$ symmetrizes a tensor and removes its traces. The node aggregates contributions from its neighbors. The resulting features enter the next interaction, so the energy of a bond can depend on the arrangement of surrounding atoms. The model passes the same features to its [energy and response modules](ARCHITECTURE.md).

## Local geometry in E3-miu-GNN, NequIP and MACE

Consider two bonds of fixed length that form a variable angle at a central atom. A pooled polar feature $`\mathbf p_i=\sum_j w_{ij}\mathbf u_{ij}`$ already contains information about those angles. Its squared length is

```math
\|\mathbf p_i\|^2
=\sum_j w_{ij}^2
+2\sum_{j\lt k}w_{ij}w_{ik}\cos\theta_{jik}.
```

Each vector contribution involves the central atom and one neighbor. A cross term between different neighbors involves three atoms. A rank-one feature thus generates a three-body scalar correlation through its squared norm.

A [three-atom calculation](../tests/test_euclidean_symmetry.py#L98) isolates this angular dependence. Two identical neighbors sit 3 Å from a central site at an angle of either 90° or 180°. Their separation exceeds the 4 Å cutoff in both geometries. All graph edges retain the same lengths.

After the first interaction, the central scalar features agree. The polar messages cancel for the straight arrangement and add to a nonzero vector for the right angle. The second interaction reads the squared vector norms and the central scalars separate. The [test protocol](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) gives the weights and the measured difference.

The [angular sweep](assets/scripts/measure_angular.py) interpolates between the two geometries while keeping the edge list fixed. At each angle, the quadrupole measures a different combination of the same unit directions.

![Changing the angle at fixed bond lengths cancels the straight-chain polar feature and reinforces the rank-two feature. Scalar changes appear at the second interaction.](assets/generated/angular-messages.png)

*Two bonds and one angle.* The outer pair stays beyond the cutoff in a. In b, the polar and rank-two channels carry distinct rotational invariants. Panel c gives changes in the central scalar state. Panel d isolates the dependence on the two norm inputs by holding selected values at their straight-chain limits.

In double precision the largest change in a second-layer scalar was 1.85 × 10⁻⁵ for this initialization. Holding the polar norm fixed reduced it to 3.04 × 10⁻⁸. Holding both norms fixed reduced the residual to 2.22 × 10⁻¹⁶. The [analytical expressions](ARCHITECTURE.md) follow from the dot product and the trace of the product of two traceless dyads.

The original [NequIP](https://doi.org/10.1038/s41467-022-29939-5) and [MACE](https://proceedings.neurips.cc/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html) architectures resolve many-body correlations in local atomic environments through different operations. [e3nn](https://docs.e3nn.org/en/stable/api/o3/o3_tp.html) supplies general equivariant tensor operations. A model specifies which representations to retain and which tensor products to evaluate.

| Design choice | E3-miu-GNN, Socket-v6 | NequIP | MACE |
| --- | --- | --- | --- |
| Angular basis | Cartesian vectors and symmetric traceless tensors with explicit parity | Spherical harmonics of bond directions coupled to atomic features | Spherical harmonics followed by symmetry-adapted products of neighbor features |
| Mixing at an interaction | Selected channelwise contractions, scalar gates and a learned vector cross product | Equivariant tensor products, learned radial weights and linear mixing of like representations | Neighbor aggregation, symmetric products and learned contractions into each output representation |
| Correlations between neighbors | Invariant norms, cross products, successive interactions and an optional moment expansion | Nonlinear updates and repeated message passing | Explicit products of several pooled features within one interaction |
| Physical calculation | Eleven [physics modules](ARCHITECTURE.md#execution-by-physical-dependency) share atomic features across energy, response and scattering calculations | Atomic contributions to the total energy and forces from its gradient | Atomic energy contributions from successive interactions and forces from the total energy |

For a first interaction on species features, the [MACE correlation order](https://mace-docs.readthedocs.io/en/latest/guide/training.html) $`\nu`$ counts the factors in a product. Three factors can involve three different neighbors and the central atom, giving a four-body term. In a deeper network the incoming features themselves carry information about other atoms.

### Which channels mix

Cartesian symmetric traceless tensors and real spherical harmonics of the same angular order describe equivalent rotation representations. The choice of coupling paths determines which combinations of features a layer can produce. The [fully connected tensor product in e3nn](https://docs.e3nn.org/en/stable/api/o3/o3_tp.html#e3nn.o3.FullyConnectedTensorProduct) learns weights for all compatible paths into the requested outputs.

In the [edge update](../kernel/03_backbone/05_interaction.py#L158-L162), one channel of a neighboring tensor couples to the shared bond direction. Consider a single allowed angular coupling with $`C`$ input channels and $`C`$ output channels. A diagonal map uses $`C`$ radial coefficients per edge. A dense map uses $`C^2`$ coefficients for the same coupling. The comparison counts coefficients in that operation alone.

The [site update](../kernel/03_backbone/05_interaction.py#L217) mixes scalar channels and tensor norms to determine the gains on directional messages. Each gain multiplies every angular component of its channel. The polar, axial and higher-rank residual updates preserve the channel index. The axial update also takes a cross product of two learned mixtures of the polar channels,

```math
\Delta\mathbf a_{ih}
=g_{ih}
\left(\sum_c A_{hc}\mathbf v_{ic}\right)
\times
\left(\sum_d B_{hd}\mathbf v_{id}\right).
```

Here `self_v_a` and `self_v_b` implement the two bias-free maps. The [optional moment expansion](../kernel/11_energy/01_potential.py#L91) takes inner products between pooled moments from different radial channels. It adds many-body terms directly to the energy when `pes_moment_cutoff` is positive.

### What the angular cutoff controls

The default hidden state extends through $`\ell=2`$. The optional `3o` channel adds an odd third-rank tensor. A pseudoscalar (`0o`), an odd second-rank tensor (`2o`), an even third-rank tensor (`3e`) and angular orders of four or more lie outside this propagated set. For example, the triple product of three polar bond directions changes sign under inversion. A pseudoscalar channel would carry this signed quantity directly.

An observable can contain angular sectors beyond those of the hidden state. The [elastic readout](../kernel/03_backbone/07_readout.py#L44) evaluates a fourth-order bond harmonic. The [orbital construction](../kernel/06_orbitals/01_angular_couplings.py#L52) uses real Clebsch–Gordan coefficients to assemble Hamiltonian blocks. In the [second-harmonic response](../kernel/05_response/05_objectives.py#L523), a change of basis resolves the mixed-symmetry rank-two sector of the output. Each of these operations acts at a particular readout.

## Conservation laws and response across scales

The [shared state](../kernel/04_geometry/02_state.py) supplies both the short-range energy and the quantities needed by the longer-range calculations. The active [energy contributions](../kernel/04_geometry/03_registry.py#L196) enter the same scalar before differentiation. The [optical kernel](../kernel/05_response/04_optical_kernel.py) also uses the atomic features, with additional constraints on the frequency dependence of response.

| Physical operation | Constraint | Observable consequence |
| --- | --- | --- |
| [Periodic geometry](../kernel/04_geometry/01_geometry.py) | Normalize by the measure of the periodic subspace | Sheet stress refers to in-plane area and is independent of the height assigned to vacuum in the normalization. |
| [Charge equilibration](PHYSICS.md) | Fix total charge when solving for individual site charges | Charge can move between distant sites, with an equal and opposite change elsewhere. |
| [Induced dipoles](../kernel/11_energy/04_polarization.py) and [spin interactions](../kernel/11_energy/07_magnetism.py) | Use a common energy for active interactions | A perturbation of one degree of freedom alters the force conjugate to another. |
| [Elasticity and lattice motion](../kernel/09_hamiltonian/05_force_constants.py) | Differentiate with respect to displacement and strain | Relaxation couples homogeneous strain to the internal motion of atoms. |
| [Linear optics](OPTICAL_RESPONSE.md) | Share the electronic spectral weight and the zero-frequency limit | The insulating interband response at zero frequency recovers the electronic polarizability at fixed ions. |
| [Second-harmonic generation](OPTICAL_RESPONSE.md) | Respect spatial inversion and the exchange of two incident fields | Inversion cancels the bulk electric-dipole response of a centrosymmetric crystal. |
| [Electron–phonon scattering](QUANTUM_BAND_AND_EPC.md) | Combine electronic matrix derivatives with mass-normalized lattice modes | The mode displacement selects which electronic states the vibration couples. |

A contraction in the forward calculation also enters every derivative used in a fit. Force training requires a mixed derivative in position and model parameters, while a displacement Hessian loss can require a third derivative. The [supercell calculation](../kernel/09_hamiltonian/06_differentiation.py) differentiates the energy of periodic images to obtain force constants. The [MLX implementation](../kernel/12_mlx/04_propagation.py) and [TorchScript export](../kernel/12_mlx/11_torchscript.py#L286) express the same selected backbone contractions directly.

The deployment paths also differ. NequIP documents [GPU kernels for tensor products](https://nequip.readthedocs.io/en/latest/guide/accelerations/gpu_kernel_modifiers.html). MACE supports [Metal Performance Shaders on Apple silicon](https://mace-docs.readthedocs.io/en/latest/guide/training.html) and [multi-GPU molecular dynamics through LAMMPS](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html). E3-miu-GNN implements its Cartesian operations in PyTorch and Apple MLX without an e3nn dependency. Its [backend comparison](MLX_BACKEND_AND_PARITY.md) measures observables and parameter gradients with the same weights on both paths.

### Separating geometric resolution from physical coupling

An angular distortion at fixed bond lengths probes how the representation resolves local geometry. Changing the total charge or rotating one spin at fixed geometry probes the dependence on additional physical variables. These experiments distinguish errors in the local energy surface from errors in the coupling between physical degrees of freedom.

For the four-site cluster the initial weights on spin feedback are zero. Explicit exchange gives a nonzero force response to spin, while the effective field is independent of the applied electric field. The [second calculation](REPRODUCIBILITY.md#full-matrices-and-perturbation-size) changes the input weights for pair alignment alone. The resulting pattern of charge transfer identifies the path that connects spin and electric response.

![Charges rearrange under a single spin reversal. The electric response of the effective field appears when the atomic state receives pair alignment.](assets/generated/coupled-reciprocity.png)

*Reciprocity across physical scales.* Panel a shows charge changes at fixed total charge. Panel b resolves the electric derivative of the effective field. In c each point corresponds to a pair of independent spin and displacement perturbations. The step sweep in d separates truncation at large steps from numerical cancellation at small steps.

The largest induced component in panel b is 1.509 × 10⁻³ e Å per unit spin. The reciprocal experiment measures the change of the electric dipole under a perturbation of one spin component. The equal derivatives arise from one energy, while the size and sign of the coupling depend on the learned state. Here the mixture enters through the dependence of the equilibrium charge distribution on the alignment of neighboring spins.

## Reproducing the symmetry checks

Run the following commands from the repository root after [installation](../README.md#installation-and-first-calculation).

```bash
python3 -m pytest -q tests/test_euclidean_symmetry.py
python3 E3_miu_GNN.py self-test --quick --seed 7 --output symmetry.json
```

The first command transforms the hidden tensors on a periodic graph, with and without feedback and the optional rank-three channel. It also tests the coupled observables and the mixed derivative above. The second command reports individual residuals for a separate two-atom calculation. The [numerical results](../IMPLEMENTATION_STATUS.md) identify the precision and observable in each comparison.

In a spatial symmetry test, the lattice, electric field and spins transform with the specimen. Holding the field fixed while rotating the specimen changes their relative orientation. For a charged cluster, the raw charge moment $`\sum_i q_i\mathbf r_i`$ also acquires $`Q\mathbf t`$ under translation. The dipole test uses a neutral cluster.
