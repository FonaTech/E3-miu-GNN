# Coupling local bonding, electrostatics and spin order in an E(3)-equivariant graph neural network

**Yufeng Zhan (Fona)**

E3-miu-GNN · Socket-v6 · December 2026

[Article PDF](assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Equation index](FORMULAE.md) · [Experimental protocols](REPRODUCIBILITY.md) · [Source map](SOURCE_MAP.md)

## Abstract

Rotating a spin can change the force on a neighboring atom. The reciprocal experiment displaces that atom and measures the change in the effective magnetic field. Both responses depend on how the surrounding electrons redistribute. We present E3-miu-GNN, a mixed-granularity graph neural network that couples local bonding to constrained charge transfer, induced polarization, dispersion and spin interactions. A shared E(3)-equivariant representation separates polar and axial vectors. Charge, potential and time-even spin invariants modify subsequent atomic interactions. Differentiating the resulting energy gives the forces, dipole and effective magnetic fields. In a controlled four-site calculation, activating spin-alignment feedback produced a finite electric derivative of the magnetic field. Its largest component was 1.509 × 10⁻³ e Å per unit spin. We evaluated the reciprocal responses by independent central differences. The maximum absolute difference across all 36 components was 1.06 × 10⁻¹² e Å per unit spin. The same atomic features supply elastic tensors, causal optical spectra and real-space orbital matrices. Cell periodicity determines the normalization of response and the long-wavelength form of polar scattering. We connect these calculations through static limits, internal relaxation and the derivatives of a common energy.

## 1. Physical basis

### 1.1 From electronic structure to an atomistic potential

An energy surface for a magnetic solid depends on which electronic state accompanies a displacement. Two structures with identical nuclei can differ in total charge, spin order or applied electric field. Even at fixed charge and spin, a displacement changes the electronic density throughout the specimen. A model of atomic forces must describe which degrees of freedom relax and which remain fixed.

A bond between two unit spins illustrates the connection. Let r be the bond length and θ the angle between the spins. The exchange energy $`U_{\rm ex}=-J(r)\cos\theta`$ produces a radial force $`F_r=J'(r)\cos\theta`$ and a torque $`\tau_\theta=-J(r)\sin\theta`$. Their mixed response is

```math
\frac{\partial F_r}{\partial\theta}
 =-J'(r)\sin\theta
 =\frac{\partial\tau_\theta}{\partial r}.
```

Parallel spins can exert a large exchange force while this mixed response vanishes. A noncollinear state exposes the dependence of the torque on bond length. The same derivative can then be measured by rotating a spin at fixed separation.

In the Born–Oppenheimer description, the nuclear coordinates R enter the electronic problem as parameters. For a chosen state the electronic energy and nuclear repulsion define a potential for the nuclei. Density functional theory (DFT) expresses the ground-state energy as a functional of the electron density [1]. The Kohn–Sham construction [2] obtains that density from occupied one-electron states,

```math
\begin{aligned}
\left[-\frac{\hbar^2}{2m_e}\nabla^2+V_{\rm eff}(\mathbf r)\right]\phi_i
 &=\epsilon_i\phi_i,\\
n(\mathbf r)&=\sum_i f_i|\phi_i(\mathbf r)|^2,\\
V_{\rm eff}&=V_{\rm n}+V_{\rm H}
              +\frac{\delta E_{\rm xc}}{\delta n}.
\end{aligned}
```

The occupations $`f_i`$ count electrons in each orbital according to the chosen spin convention. The force on a nucleus depends on the exchange–correlation energy through the self-consistent density. A local approximation evaluates the energy density at the local electron density, while a generalized gradient approximation also resolves its spatial variation. Even at identical nuclear positions, the two choices can give different reference forces.

A distinction between electron addition and optical excitation enters as soon as one uses electronic labels. At fixed nuclear geometry the fundamental gap is

```math
\begin{aligned}
E_g^{\rm fund}
 &=E(N+1)+E(N-1)-2E(N)\\
 &=\epsilon_{\rm c}^{\min}-\epsilon_{\rm v}^{\max}
   +\Delta_{\rm xc}.
\end{aligned}
```

The second equality relates the exact Kohn–Sham gap to the exchange–correlation derivative discontinuity [3, 4]. A vertical optical transition connects occupied and empty states at the same wave vector. Its oscillator strength depends on their transition matrix element. Attraction between the excited electron and the hole can place a bound state below the continuum [5]. A fundamental gap, a vertical gap and an absorption onset thus constrain different parts of the model.

Localized electrons introduce a second source of variation between reference methods. For an occupation matrix $`n_{I\sigma}`$ on the correlated subspace of site I, the rotationally invariant DFT+U correction [6] is

```math
E_{\rm DFT+U}-E_{\rm DFT}
=\frac{U_{\rm eff}}{2}\sum_{I\sigma}
  \mathrm{Tr}\,[n_{I\sigma}(I_d-n_{I\sigma})].
```

The identity $`I_d`$ acts within the subspace. An orbital with occupation p contributes in proportion to $`p(1-p)`$. Changing the projector or the effective interaction $`U_{\rm eff}`$ can therefore change the energy difference between two spin configurations at identical composition. An elemental reference shift cancels from that difference. The distinction determines which observations can share an energy reference in a heterogeneous training set.

### 1.2 Local geometry and collective variables

An interatomic potential with finite range assigns an energy to the neighborhood of each site,

```math
U_{\rm loc}(R)=\sum_i \epsilon_{z_i}(\mathcal N_i).
```

Here $`z_i`$ is the species, and $`\mathcal N_i`$ includes the neighbors reached by the selected interactions. An angular distortion of two bonds changes their joint geometry even at fixed bond lengths. NequIP couples features on neighboring atoms through equivariant tensor products [7]. MACE constructs higher-order products of the pooled neighbor density within an interaction [8]. The e3nn library supplies general operations on irreducible representations [9].

NequIP and MACE are force fields specialized for high-body-order representations of local atomic geometry, whereas E3-miu-GNN is a unified computational physics kernel built on a lightweight, strictly E(3)-equivariant backbone and centred on multiphysics conservation laws and causal response functions that recover the static limit.

A charge transfer can change the energy of a bond whose length and immediate neighborhood remain fixed. In an electrically connected system, a change in electron affinity at one site redistributes charge subject to the total charge constraint. Magnetic order supplies a second independent variable. Varying the pitch of a spin spiral changes the alignment of adjacent spins at fixed nuclear coordinates.

The charge-equilibration model of Rappé and Goddard determines site populations by equalizing their electrochemical potentials [10]. Self-consistent field models have coupled learned local information to long-range electrostatics [11]. CHGNet uses magnetic moment supervision to encode information about local electronic states [12]. DeepSPIN includes explicit spin degrees of freedom in an energy model [13]. We combine a constrained electric problem and a spin Hamiltonian with a shared, differentiable description of the atomic environment.

## 2. Coupling across physical scales

The name E3-miu-GNN describes the construction [14]. **E3** denotes the Euclidean group in three dimensions. **miu**, pronounced *mu* (μ), means *mixture*. It refers to the coupling of local bonding, collective electric response and site-resolved magnetic order. **GNN** denotes the graph neural network through which information passes between atoms.

The relevant symmetry depends on the quantity passed between physical scales. Redistribution of charge couples distant sites through a constraint on their sum. The magnetic energy of a bond depends on the two spins and on the electronic environment between them. The scalar product of the spins carries their relative orientation into the atomic update in every spatial frame.

Figure 1 follows the atomic state into the calculation of a ground-state energy, a response function and a transition matrix element. The gold path carries invariant electric and magnetic information back to the atomic features. The ground-state potential determines the forces at equilibrium and under displacement. An optical transition samples the energy difference between two electronic states at the same nuclear positions. Its spatial derivative measures the difference between their energy gradients.

![Molecules, wires, sheets and crystals feed scalar, vector and tensor features to energy, response and scattering calculations.](assets/proposal/socket-v6-unified-backbone.png)

**Figure 1. A shared atomic representation across periodic dimensions.** Each plane carries one type of feature on the same sites. Polar and axial vectors transform differently under reflection, while the rank-two channel resolves the anisotropy of a neighborhood. The gold arrow returns bounded charge and spin information to the network. The first stage supplies energies and their derivatives, the second supplies material response and electronic states, and the last couples electrons to lattice vibrations.

The eleven modules in Socket-v6 declare the physical inputs they consume and the outputs they produce. Their dependencies determine the order of a calculation on the shared site and edge tensors. Charge equilibration precedes dispersion whenever the dispersion coefficients depend on the charges. Static and linear optical response provide spectral quantities for the excitonic and second-harmonic calculations. Polar scattering draws its electronic states from the band calculation and its dielectric screening from the static response.

The three physical layers that contribute energy all enter the first execution stage in Figure 1. Layer 1 describes the local interaction between atoms, layer 2 treats electrostatics and dispersion, and layer 3 describes magnetic interactions. Their joint energy determines the force. The effect of each coupling can be isolated by varying its strength at fixed geometry, spin coordinates and external field.

## 3. Model and physical observables

### 3.1 Inputs, geometry and transformations

Each structure has species, positions, cell vectors and a periodicity flag for each lattice direction. A total charge Q, an applied electric field $`\boldsymbol{\mathcal E}`$ and site spins specify the additional state variables. For a bond from i to the image of j displaced by $`\mathbf L_{ij}`$, the graph uses

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
r_{ij}=\|\mathbf d_{ij}\|,\qquad
\mathbf u_{ij}=\mathbf d_{ij}/r_{ij}.
```

A common translation drops out of every bond. The Euclidean group has the form $`E(3)=\mathbb R^3\rtimes O(3)`$. A translation t and an orthogonal matrix R act jointly on positions. The field transforms as a polar vector and each spin as an axial vector,

```math
\begin{aligned}
\mathbf r_i'&=R\mathbf r_i+\mathbf t,\qquad
  \mathbf L_{ij}'=R\mathbf L_{ij},\\
\boldsymbol{\mathcal E}'&=R\boldsymbol{\mathcal E},\qquad
  \mathbf S_i'=\det(R)R\mathbf S_i.
\end{aligned}
```

An inversion reverses a displacement and preserves a spin. Time reversal preserves the displacement and reverses the spin. Enforcing both transformation laws constrains how magnetic information enters an atomic message. The combined translation and parity construction gives the default atomic core E(3) equivariance.

The periodic lattice rows form a matrix $`A_p`$ of rank d. For $`d\geq1`$, the physical measure and the projector onto the periodic subspace are

```math
M_d=\sqrt{\det(A_pA_p^{\mathsf T})},\qquad
P=A_p^{\mathsf T}(A_pA_p^{\mathsf T})^{-1}A_p.
```

These definitions give a length, area or volume for a wire, sheet or bulk crystal. For a molecule the response refers to the whole object and there is no periodic strain. In a sheet the two selected lattice rows determine the normal even when the sheet is inclined to the coordinate axes.

### 3.2 Layer 1 and the atomic representation

The default encoder assigns learned scalar features to entries in the element table. A second encoder uses normalized group, period, electronegativity, radius, ionization energy, electron affinity, a valence proxy and mass. Noise and mixing of chemical descriptors can regularize the continuous encoder during training. The initial directional tensors vanish.

The radial basis can use fixed Gaussians, trainable Gaussians or spherical Bessel functions. A neural network maps radial values to coefficients for the tensor contractions. With $`x=r/r_c`$, the current cutoff is

```math
f_c(x)=
\begin{cases}
(1-x)^3(1+3x+6x^2)&0\leq x\lt 1,\\
0&x\geq1 .
\end{cases}
```

Value, slope and curvature vanish at the cutoff. The cosine envelope $`[1+\cos(\pi x)]/2`$ used by earlier configurations has a finite second derivative at the inner side of that boundary. A curvature calculation can distinguish these choices even when both yield continuous forces.

The atomic state carries an even scalar $`s`$, a polar vector $`v`$, an axial vector $`a`$ and a symmetric traceless tensor $`T^{(2)}`$. Their respective angular and parity labels are 0e, 1o, 1e and 2e. A further odd rank-three tensor, 3o, is optional. Real orthonormal Cartesian bases store the five independent quadratic and seven independent cubic components. Traces are removed before orthonormalization of the cubic basis.

The interaction contracts each input with the unit bond direction in selected angular channels. Suppress the channel index and let $`T_j=T_j^{(2)}`$. For the default angular cutoff, representative scalar, polar and axial messages have the form

```math
\begin{aligned}
m_{ij}^{s}&=w_1s_j+w_2v_j\cdot u+w_3 T_j:(u\otimes u),\\
m_{ij}^{v}&=w_4v_j+w_5s_j u+w_6 T_j u+w_7 a_j\times u,\\
m_{ij}^{a}&=w_8a_j+w_9v_j\times u .
\end{aligned}
```

Here $`u=\mathbf u_{ij}`$ and each $`w_k`$ depends on distance and includes the cutoff. The identity $`(Rv)\times(Ru)=\det(R)R(v\times u)`$ explains the destination of the last term. The rank-two message uses the symmetric traceless parts of $`u\otimes u`$ and $`v_j\otimes u`$ alongside the transported tensor.

The current aggregation divides the summed messages by a continuous measure of coordination,

```math
n_i=\sum_j f_c(r_{ij}/r_c),\qquad
\bar m_i=\frac{\sum_j m_{ij}}{\sqrt{1+n_i^2}}.
```

As a distant edge disappears, its contribution to both sums goes smoothly to zero. The remaining messages retain their weights in the limit. At a node the previous scalar, aggregated scalar and squared tensor norms feed an update network. A scalar gate multiplies each directional channel. A cross product of two independently learned mixtures of polar channels contributes to the axial update.

The scalar energy readout sums learned corrections and atomic reference energies. With reference source s and structure g, the basic contribution is

```math
U_{\rm short}=\sum_{i\in g}
\left[b_{z_i}+\Delta b_{s,z_i}
+f_\theta\!\left(s_i+W_q(Q_g/N_g,1)^{\mathsf T}\right)\right].
```

An optional projection $`W_q`$ conditions the atomic contribution on charge per atom. Replicating the cell and its total charge by the same factor preserves this descriptor. Site-specific redistribution enters separately through the electric layer. A further local energy option contracts pooled radial moments to include explicit correlations between neighbors.

### 3.3 Electric-field response

Figure 2 shows the energy calculation with the nuclear coordinates held fixed. An applied field couples directly to atomic dipoles and drives charge transfer. The redistributed charges and induced dipoles change the internal electric field. In the feedback calculation the local energy on the central path also responds to the charge and potential at each site.

![The atomic graph, charge equilibrium and spin interactions contribute to one energy. A separate path returns local electric and magnetic information to the graph.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Figure 2. Electric and magnetic contributions to a common energy.** Atomic positions and species define the neighbor graph. Charge equilibration (QEq) redistributes the prescribed total charge, with particle mesh Ewald (PME) electrostatics available for periodic cells. The spin energy includes exchange, anisotropy and an optional Dzyaloshinskii–Moriya interaction (DMI). In the lower panel, feature-wise linear modulation (FiLM) returns invariant quantities to the central path. Differentiating its total energy gives the forces, effective fields and force constants.

For a smooth, insulating ground state the perturbation $`-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E}`$ gives an expansion at fixed nuclei,

```math
\begin{aligned}
U(\boldsymbol{\mathcal E})={}&U_0-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E}\\
 &-\frac{c_\alpha}{2}
  \boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E}
  +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

The constant $`c_\alpha`$ converts a polarizability volume in Å³ to eV per squared V/Å. The factor one half follows from integrating the induced dipole as the field increases. The negative gradient in the position of atom i gives

```math
\begin{aligned}
\mathbf F_i={}&-\nabla_i U_0+
   (\partial_{\mathbf r_i}\boldsymbol\mu_0)^{\mathsf T}\boldsymbol{\mathcal E}\\
 &+\tfrac12 c_\alpha\nabla_i
      (\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E})
      +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

The coefficient of the linear term in the force is the transpose of the dipole derivative. This relation allows an independent comparison of electric and mechanical perturbations.

A local response adapter reads the same atomic tensors as the potential. Scalar gates combine polar features into a permanent atomic dipole. At fixed charge the molecular dipole also contains $`\sum_i q_i(\mathbf r_i-\mathbf r_c)`$ relative to a specified center. For a neutral system a common displacement of the origin leaves the moment unchanged. The raw moment of a charged object depends on its origin.

A positive scalar $`a_i`$ and a traceless tensor $`B_i`$ determine the direct atomic polarizability,

```math
\alpha_i=a_i I+
  \frac{0.85a_i B_i}{0.85a_i+\sqrt{\|B_i\|_{\rm F}^2+10^{-12}}}.
```

The anisotropic part has spectral norm below $`0.85a_i`$. Each principal response therefore retains at least 15% of the isotropic value. The direct atomic sum describes local polarizability. Charge relaxation and mutual induction also contribute to the field curvature of the full energy.

### 3.4 Layer 2 and the collective electric problem

#### Constrained charge equilibration

The atomic state determines electronegativities χ and site hardnesses η. For the chosen boundary conditions let K be the Coulomb matrix and $`\phi_{\rm ext}`$ the applied potential. At fixed features charge equilibration (QEq) minimizes

```math
\begin{aligned}
U_q(q)&=b^{\mathsf T}q+\tfrac12q^{\mathsf T}Aq,\qquad
 \mathbf1^{\mathsf T}q=Q,\\
b&=\chi+\phi_{\rm ext},\qquad
 A=K+\mathrm{diag}(\eta)+\delta I.
\end{aligned}
```

The shift δ raises the curvature if the lower bound on the neutral subspace falls below the specified floor. For a positive semidefinite Gaussian kernel, the smallest hardness gives a direct lower bound. For other kernels a smooth spectral estimate uses traces of powers of the centered matrix. The [solver derivation](PHYSICS.md#curvature-and-numerical-stability) gives the bound and its differentiable evaluation.

A matrix B of orthonormal Helmert contrasts spans the space of charge transfers. Its columns are orthogonal to the uniform vector. With $`q_0=(Q/N)\mathbf1`$,

```math
q=q_0+Bz,\qquad
 (B^{\mathsf T}AB)z=-B^{\mathsf T}(Aq_0+b).
```

The charge constraint holds for every value of z. The reduced matrix admits a Cholesky factorization at positive neutral curvature. The numerical factorization adds a diagonal term of $`\max(10^{-10},10\epsilon_{\rm mach})`$ in the working units. The reported stationarity residual uses the physical shifted matrix before this numerical increment. A one-site structure has the unique charge Q.

For the stationary functional a variation of the parameters or geometry at fixed total charge gives

```math
dU_q^*=q^{\mathsf T}db+\tfrac12q^{\mathsf T}(dA)q.
```

At the constrained minimum the electrochemical potentials are equal. Their contraction with $`dq`$ vanishes since the charge variations sum to zero. This cancellation applies to the stationary charge energy. The dispersion energy depends on the same charges through its pair coefficients. Differentiating these coefficients through the charge solution contributes an additional term to the force.

#### Boundary conditions and image sums

The short-range graph determines which local features enter χ and η. The charge kernel determines how information propagates beyond that graph. In an isolated system two Gaussian sites of widths $`s_i,s_j`$ interact through

```math
K_{ij}=k_e\frac{\mathrm{erf}[r_{ij}/\sqrt{2(s_i^2+s_j^2)}]}{r_{ij}},
\qquad
K_{ii}=\frac{k_e}{\sqrt{\pi}s_i}.
```

The finite self term fixes part of the local charging cost. In three periodic directions the same Gaussian form factor gives a reciprocal sum,

```math
\begin{aligned}
\rho(\mathbf G)&=\sum_j q_j e^{-s_j^2G^2/2}e^{i\mathbf G\cdot\mathbf r_j},\\
U_{\rm Coul}&=\frac{2\pi k_e}{V}
  \sum_{\mathbf G\ne0}\frac{|\rho(\mathbf G)|^2}{G^2}.
\end{aligned}
```

Omission of the uniform mode fixes the reference potential and the compensating-background convention in a charged cell. For point charges the Ewald decomposition pairs a reciprocal calculation with a real-space complement and self correction. Particle mesh Ewald and smooth interpolation provide a grid formulation of this calculation [15, 16].

The wire calculation sums discrete Fourier modes along the periodic axis and treats the transverse separation explicitly. In a slab represented by a three-dimensional Ewald cell, the Yeh–Berkowitz term removes the spurious macroscopic coupling of repeated normal dipoles [17]. For a neutral slab of normal coordinates z, it adds

```math
\Delta U_{\rm slab}=\frac{2\pi k_e}{V}(z^{\mathsf T}q)^2,\qquad
\Delta K=\frac{4\pi k_e}{V}zz^{\mathsf T}.
```

Only one linear combination of charges enters this correction. A separate mixed-boundary Gaussian Green function uses discrete modes along the periodic rows and open coordinates in the remaining directions. The current automatic selection uses this route for calculations including coupled static closure or the exact coupled elastic and phonon derivatives. Dimensional normalization and electrostatic image convergence are distinct physical operations.

#### Self-consistent induced polarization

Each permanent dipole and baseline charge contributes to the driving field b at the other sites. The response of one site adds a further field at its neighbors. This mutual induction is a linear equilibrium problem at fixed atomic response tensors.

Thole damping [18] softens the short-range dipole interaction. With effective polarizability volumes $`v_i,v_j`$ define $`x=a r_{ij}^3/\sqrt{v_i v_j}`$. For a pair of sites,

```math
\begin{aligned}
f_3&=1-e^{-x},\qquad f_5=1-(1+x)e^{-x},\\
T_{ij}&=\frac{k_e}{r_{ij}^3}
 \left(3f_5\mathbf u_{ij}\mathbf u_{ij}^{\mathsf T}-f_3I\right).
\end{aligned}
```

At short distance $`f_3`$ is linear in x and $`f_5`$ begins at second order. The isotropic term remains finite and the directional term vanishes at contact. On the periodic open-boundary route, derivatives of the Gaussian Green function supply the electric interaction.

Let $`LL^{\mathsf T}`$ be the block-diagonal response in field units. Write the induced dipoles as $`p=Lx`$. With a stability shift $`\delta_p`$ where required, the transformed equations are

```math
\begin{aligned}
M&=(1+\delta_p)I-\mathrm{sym}(L^{\mathsf T}TL),\\
Mx&=L^{\mathsf T}b,\qquad U_{\rm ind}=-\tfrac12 p^{\mathsf T}b .
\end{aligned}
```

A single symmetric solve gives the stationary energy and the induced moments. Differentiating the solve requires the same matrix acting on a new right-hand side. The residual measures the accuracy of the equilibrium. The shift records the change of curvature used to obtain it. These diagnostics separate an accurate linear solve from a large change in susceptibility caused by stabilization.

#### Molecular and periodic dispersion

The D4 model assigns charge- and coordination-dependent polarizabilities to atoms [19, 20]. Integration over imaginary frequency gives the pair coefficient $`C_6^{ij}`$. The two-body energy with Becke–Johnson damping is

```math
U_{\rm D4}^{(2)}
=-\tfrac12\sum_{ij\mathbf R}' w(r)
 \sum_{n\in\{6,8\}}
 \frac{s_n C_n^{ij}}{r^n+(a_1 R_0^{ij}+a_2)^n}.
```

The translation is included in r. The prime excludes the zero-translation self term. The molecular calculation uses the molecular D4 implementation, including its three-body option. The periodic calculation sums translated pairs within a 15 Å radius and evaluates coordination with a 16 bohr cutoff. A quintic switch w brings the periodic contribution, its slope and its curvature to zero at the outer boundary.

The charge state used for these terms specifies the electric perturbation being modeled. Under the default zero-field feedback convention, induction and dispersion receive the equilibrated baseline charges. The induction problem also receives the applied field directly. A final charge solve at that field determines the perturbed charge contribution to the energy.

### 3.5 Electronic Hamiltonian supervision

Electronic matrix labels resolve orbital energies and the hybridization between orbitals. A graph-level head pools atomic scalars and predicts the independent lower-triangular entries of a real symmetric matrix. The dimension K, orbital convention, spin channel and energy zero are fixed within the aligned subspace. The matrix describes a reference electronic problem. Its residual influences the network through the training objective in Section 4.4.

Consider two reference orbitals separated by an energy $`\Delta>0`$. An off-diagonal coupling t gives the matrix and level spacing

```math
H(t)=\begin{pmatrix}-\Delta/2&t\\t&\Delta/2\end{pmatrix},
\qquad
\epsilon_+-\epsilon_-=\sqrt{\Delta^2+4t^2}.
```

At weak coupling, the level spacing changes by $`2t^2/\Delta`$ to leading order. The magnitude of the [orbital rotation](PHYSICS.md#orbital-energy-and-orbital-mixing) already changes at order $`|t|/\Delta`$. An optical matrix element involving one of these states can therefore respond at first order even as the transition energy changes only at second order.

The periodic band calculation in Section 3.11 retains the lattice translations of individual orbital couplings. This structure permits Bloch summation over the same real-space blocks at many wave vectors. Both forms of electronic supervision benefit from a distinction between a shift of orbital energies and a change in the mixing of nearby states.

### 3.6 Layer 3 and time reversal

The magnetic energy contains an isotropic pair exchange, single-ion anisotropy and an optional Dzyaloshinskii–Moriya interaction (DMI) [21]. Let $`\mathcal B`$ count each translated bond once. The sign convention is

```math
\begin{aligned}
U_{\rm spin}={}&-\sum_{ij\in\mathcal B}J_{ij}\mathbf S_i\cdot\mathbf S_j
   +\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
 &+\sum_{ij\in\mathcal B}\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j).
\end{aligned}
```

A positive exchange favors parallel spins. A network reads the scalar bond features, radial functions and smoothed norm of the polar bond features to set $`J_{ij}`$. The site tensor $`D_i`$ is symmetric and traceless. Its eigenvectors select preferred axes. At fixed spin length the removed trace would contribute the same energy for every orientation.

Exchanging the endpoints reverses the spin chirality. For the same bond energy in both orientations, the DMI vector changes sign under site exchange. The exchange-odd construction combines a difference of axial features with a difference of polar cross products,

```math
c_{ij}=\tfrac12(p_i\times q_j-p_j\times q_i).
```

Here p and q denote two learned polar mixtures. The combination is axial under a reflection and odd under site exchange. Inversion about the midpoint of a bond between symmetry-equivalent sites makes these two requirements compatible only with a vanishing DMI vector.

Time reversal changes the signs of both spins and preserves their dot product, chirality and quadratic anisotropy energy. The spin derivative is odd under this operation. A magnetic moment measures an orientation and amplitude, while the effective field measures the energy cost of varying a spin. Multiplying the input spin by a positive site amplitude gives the former. The gradient of the complete energy determines the latter.

### 3.7 Cross-granularity feedback

Feature-wise linear modulation (FiLM) [22] transmits electric and magnetic information to each atomic interaction. The first atomic pass supplies charges, electrostatic potentials and spin-dependent quantities. Subsequent passes read four invariant inputs at each active site. With smooth bound $`b_L(x)=x/\sqrt{1+(x/L)^2}`$ and cutoff mass $`n_i`$,

```math
\begin{aligned}
p_i&=\frac{\sum_j f_c(r_{ij}/r_c)\mathbf S_i\cdot\mathbf S_j}
              {\sqrt{1+n_i^2}},\\
c_i&=\left(\tanh q_i,\tanh(\phi_i/10),
  b_4(\|\mathbf S_i\|^2),b_4(p_i)\right).
\end{aligned}
```

The two magnetic quantities distinguish a change of spin length from a rotation relative to the neighbors. A separate electric activity mask gates the first two entries. A spin activity mask gates the last two. An affine projection gives arrays $`g_s,h_s,g_T`$, with the projected bias included in the site mask.

```math
\begin{aligned}
s'&=(1+0.25\tanh g_s)\odot s+b_5(h_s),\\
X'&=(1+0.25\tanh g_T)\odot X.
\end{aligned}
```

X ranges over the directional channels. A single gain per hidden channel acts on all its angular components. A scalar shift is allowed for s. Adding the same fixed Cartesian shift to a vector would break rotational covariance. The multiplicative tensor update commutes with rotations and reflections.

A feedback pass recomputes the atomic features and the active electric and magnetic quantities. The next charge input averages the previous input and the new charge. The current periodic charge-flow setting applies the same rule to the potential. The default sequence uses two such updates after the initial pass. The electric and spin residuals quantify how far the state moves between passes.

### 3.8 Energy assembly and derivative observables

The model evaluates one scalar from short-range bonding, local charging, the Coulomb interaction, dispersion, magnetism and electric response,

```math
U=U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}
 +U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
```

At equilibrium the local charge term already contains the external potential work. The electric response term then accounts for the permanent atomic moments and the selected induction energy. This allocation counts the work of the field on the charges once.

The conjugate variables are

```math
\mathbf F_i=-\nabla_{\mathbf r_i}U,\qquad
\mathbf H_i^{\rm eff}=-\nabla_{\mathbf S_i}U,\qquad
\boldsymbol\mu=-\nabla_{\boldsymbol{\mathcal E}}U .
```

The spin derivative acts on the entire energy. For instance, a reorientation can alter local bonding through the alignment component of FiLM. The corresponding change in short-range energy contributes to the effective field.

A twice continuously differentiable energy gives three reciprocal mixed responses,

```math
\begin{aligned}
\partial_{S_{jb}}F_{ia}&=\partial_{r_{ia}}H^{\rm eff}_{jb},\\
\partial_{\mathcal E_b}F_{ia}&=\partial_{r_{ia}}\mu_b,\\
\partial_{\mathcal E_b}H^{\rm eff}_{ia}&=\partial_{S_{ia}}\mu_b .
\end{aligned}
```

The first identity connects the effect of spin on a force to the effect of displacement on a magnetic field. The last connects the electric control of that field to the spin dependence of the dipole. We test the three relations by perturbing the two sides independently in a neutral cluster.

Rotational invariance gives a separate integral constraint. For a simultaneous infinitesimal rotation of the positions, spins and applied field of the cluster, the first variation vanishes. Hence

```math
\sum_i\mathbf r_i\times\mathbf F_i+
\sum_i\mathbf S_i\times\mathbf H_i^{\rm eff}
+\boldsymbol{\mathcal E}\times\boldsymbol\mu=0.
```

The last term contains the change of the laboratory field under the rotation. When the field is held fixed, the specimen can experience the torque $`\boldsymbol\mu\times\boldsymbol{\mathcal E}`$.

#### Strain, polarization and spin stress

We deform all atomic positions, cell rows and periodic image translations by the same infinitesimal strain projected onto the periodic subspace. The symmetric energy gradient divided by $`M_d`$ gives tensile-positive stress. The wire, sheet and bulk outputs use eV/Å, N/m and eV/Å³. The sheet conversion is 16.02176634 N/m per eV/Å².

A bulk Born effective charge is the polarization derivative times the reference volume [23, 24]. In a periodic solid an atom can cross the cell boundary without a singularity in the local charge current. The model forms the charge-flow part of the response from local image coordinates $`L_{ij,a}`$,

```math
\begin{aligned}
B_{i,ab}&=\sum_j L_{ij,a}\frac{\partial q_j}{\partial r_{ib}},\\
Z_{i,ab}^{\rm flow}&=(q_i-Q/N)\delta_{ab}
    +B_{i,ab}-N^{-1}\sum_l B_{l,ab}.
\end{aligned}
```

The first term transports the charge relative to the mean. The other terms measure redistribution and remove the uniform translation component. This correction sums to zero over atoms and augments the field-derived response in the local periodic convention.

The clamped-ion piezoelectric output is $`e_{a,bc}=V_0^{-1}\partial\mu_a/\partial\varepsilon_{bc}`$ with symmetric strain, including the charge moment in that convention. Keeping $`V_0`$ fixed removes the derivative of the normalization. The same-geometry magnetoelastic observable is the difference of two tensile stresses evaluated with the specified spins and their reference values. Recomputing the entire energy at both spin states retains any reorganization of bonding and charge.

### 3.9 Elasticity, internal relaxation and static susceptibility

A strain changes the equilibrium positions within a unit cell. A static electric field displaces charged modes of the same lattice. Both responses are governed by the force-constant matrix [25, 26]. This common dependence provides a physical relation between elastic and dielectric measurements.

Write η for strain in an orthonormal Mandel basis, u for the internal displacements and K for their Hessian. The matrices $`\Lambda=U_{u\eta}`$ and $`Z=\partial\boldsymbol\mu/\partial u`$ couple internal displacements to strain and field. Near a stationary structure the internal contribution to the energy is

```math
U_{\rm int}=\tfrac12 u^{\mathsf T}Ku
 +u^{\mathsf T}\Lambda\eta-\boldsymbol{\mathcal E}^{\mathsf T}Zu .
```

Remove rigid translations and any additional rigid motions allowed by the boundary conditions. At a stable internal minimum the inverse on the remaining subspace gives

```math
\begin{aligned}
b&=Z^{\mathsf T}\boldsymbol{\mathcal E}-\Lambda\eta,\\
u_{\rm eq}&=K^+ b,\qquad
\Delta U_{\rm rel}=-\tfrac12 b^{\mathsf T}K^+ b .
\end{aligned}
```

Expansion in strain and field yields

```math
\begin{aligned}
C_{\rm rel}&=C_{\rm cl}-\Lambda^{\mathsf T}K^+\Lambda/M_d,\\
\alpha_{\rm ion}&=ZK^+Z^{\mathsf T}/c_\alpha,\\
\Delta(\partial_\eta\boldsymbol\mu)&=-ZK^+\Lambda .
\end{aligned}
```

Internal relaxation can only lower the quadratic strain energy. It adds a positive semidefinite term to the static polarizability at fixed strain. A mode with a large strain coupling and zero mode charge softens the crystal without increasing its dielectric response. A mode with both couplings contributes to the piezoelectric increment.

The model provides a direct elastic readout and an energy-curvature calculation. Minor and major elastic symmetries reduce the bulk tensor to 21 independent components. In a Cartesian harmonic basis they comprise two scalars, two rank-two tensors and a rank-four harmonic. The last contribution uses a bond harmonic at readout. A projection onto the periodic span gives three independent strain coordinates for a sheet and one for a wire. The Mandel shear component carries a factor of $`\sqrt2`$ to preserve the tensor norm.

In the energy-curvature calculation the clamped response is the Green-strain Hessian per reference measure. For relaxed ions the calculation checks the residual forces and the internal stiffness. Small cells use an explicit internal basis. In larger cells a projected conjugate-gradient solve evaluates the action of $`K^+`$ on each strain load through Hessian–vector products. A free wire admits a further rigid rotation about its axis. Removing this direction avoids assigning an elastic relaxation to an arbitrary rotation of the cross section.

The ionic susceptibility can be predicted from positive tensor factors, supervised by selected force-constant calculations or evaluated from the filtered internal compliance. The last route admits a bounded tensor correction. The [compliance filter](PHYSICS.md#mode-charges-and-the-optical-limit) agrees with the inverse above its soft-mode window and joins smoothly to zero at nonpositive curvature. The lowest internal eigenvalue and the number of unstable modes accompany this response.

#### Cancellation between polar modes

For a given strain and dipole component, the same internal modes contribute to the mechanical and electric responses. Let λ denote the strain load on the internal coordinates and z the mode charges for the x dipole. On the stable subspace the vectors $`a=K^{-1/2}\lambda`$ and $`b=K^{-1/2}z`$ weight both couplings by the same inverse square root of the stiffness. The diagonal responses measure their squared lengths, and the ionic dipole derivative measures their signed overlap,

```math
\begin{aligned}
M_d(C_{\rm cl}-C_{\rm rel})&=a^{\mathsf T}a,\\
c_\alpha\alpha_{\rm ion}&=b^{\mathsf T}b,\\
p_{\rm ion}&=-a^{\mathsf T}b,\\
p_{\rm ion}^2&\leq M_d(C_{\rm cl}-C_{\rm rel})\,
                          c_\alpha\alpha_{\rm ion}.
\end{aligned}
```

A single internal mode with both couplings saturates this inequality. Two modes allow the overlap to vanish while both lengths remain finite. Figure 3 shows how this occurs in a harmonic sheet with two sites per cell.

![Opposite motions of two sublattices produce a positive elastic softening and polarizability. Two signed contributions to the dipole per unit strain cancel at a particular curvature.](assets/generated/internal-relaxation.png)

**Figure 3. Elastic softening without an ionic piezoelectric increment.** Panel a shows the two active internal displacements. Panel b shows normalized displacements under positive strain and electric field in coordinates scaled by the square roots of their curvatures. The circles are contours of the harmonic energy. Panel c normalizes each response to its own value at the cancellation point. In panel d the solid line sums the dashed mode contributions. Symbols in c and d give the projected solves and independent displacement differences, respectively.

Each internal displacement couples to strain with strength 1 eV Å⁻¹, while the two mode charges have opposite signs, +1 and −0.5 e. With the y curvature fixed at 2 eV Å⁻², this mode contributes +0.25 e Å to the dipole derivative. The x mode contributes −1/k in the same units, where k is its curvature in eV Å⁻². At k = 4 the modes cancel in the dipole derivative. Their contributions add in the diagonal responses, reducing the cell strain curvature by 0.75 eV and increasing the polarizability by 5.40 Å³.

The sign change in Figure 3d occurs within the stable region of the harmonic sheet. Over [131 positive curvatures](REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet), the dense and iterative solutions reproduced the analytical softening within 8.89 × 10⁻¹⁶ eV and the ionic response within 7.11 × 10⁻¹⁵ Å³. The remaining electronic polarizability measures the change in the dipole with the ions held fixed.

### 3.10 Causal linear and nonlinear optical response

An electronic response at fixed ionic positions has two complementary descriptions. A homogeneous static field measures a curvature of the energy. A time-dependent field transfers energy to excited states. For a reciprocal insulating response the two descriptions are connected by the zero-frequency Kramers–Kronig relation [27],

```math
\mathrm{Re}\,\alpha(0)=\frac{2}{\pi}
  \int_0^\infty\frac{\mathrm{Im}\,\alpha(\omega+i0^+)}{\omega}\,d\omega .
```

Here and below the optical frequency argument is expressed in photon-energy units. The inverse weighting gives a low-energy transition a disproportionately large influence on the static polarizability. A change in screening can therefore be detected in both the resonance position and the static tensor.

Figure 4 separates the interband continuum, bound electron–hole states and nonlinear polarization. In the upper path the induced electric field changes the spectrum seen by an external probe. The right-hand block separates the fixed-ion limit of this electronic calculation from the additional displacement of the lattice.

![Retarded continuum poles feed screened absorption, bound excitations and second-harmonic polarization. The static drawing separates electronic and ionic motion.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Figure 4. Screening, bound states and nonlinear polarization.** In the upper path the random phase approximation (RPA) includes the induced field in the spectrum from the independent-particle approximation (IPA). The Bethe–Salpeter equation (BSE) branch represents bound electron–hole excitations. The lower path compares emission from a noncentrosymmetric environment with cancellation by inversion partners. The gold line marks the optional bound on oscillator strength.

#### Retarded threshold and spectral weight

The electronic prior supplies a gap scale and a probability for the metallic state. In the continuum model a pole of energy $`\Omega_p`$ interacts with a range of excitation thresholds. For complex photon energy $`z=\omega+i\eta`$ in the upper half-plane and an interval of squared thresholds $`[\ell,h]`$, define

```math
V(z)=\frac{1}{h-\ell}\int_\ell^h\sqrt{z^2-t}\,dt.
```

The retarded square root has positive imaginary part. Below the lower threshold at zero observation width, V is purely imaginary for positive photon energies. Above the edge the real part opens the absorptive channel. The dispersive shift and damping follow from the same analytic function.

Let m be the metallic fraction. The interband pole combines an Ohmic term and the threshold response,

```math
\begin{aligned}
W(z)&=mz+(1-m)V(z),\\
K_p(z)&=\frac{N_p}{B_p-(z/\Omega_p)^2-i b_p W(z)},\\
N_p&=d_p[B_p+b_p\,\mathrm{Im}\,W(0)] .
\end{aligned}
```

The width fixes $`B_p`$ and $`b_p`$ through the [resonant normalization](FORMULAE.md#24-interband-onset-and-linewidth). The numerator gives $`K_p(0)=d_p`$. For an insulating continuum with $`m=0`$, the absorptive part below the lower edge vanishes in the intrinsic limit. A finite instrumental width samples the same function at positive imaginary energy. The tail that then appears below the edge is part of the observation.

The square root fixes the shape of the onset. For a positive real energy ω and $`\ell\lt\omega^2\lt h`$, only thresholds below $`\omega^2`$ contribute to the real part of V. Integrating over that interval gives

```math
\mathrm{Re}\,V(\omega+i0^+)
 =\frac{2(\omega^2-\ell)^{3/2}}{3(h-\ell)} .
```

The phase space for absorption opens continuously, with a vanishing slope at the lower edge. A constant linewidth would leave absorption below that edge even at zero instrumental broadening.

A sum of positive tensor residues $`R_p=L_pL_p^{\mathsf T}`$ weighted by $`K_p(z)`$ gives the interband response. In a metal an additional intraband term accounts for mobile charge. Let $`M_\infty`$ be the coefficient of $`-1/z^2`$ in the cell polarizability. The optional all-electron bound uses

```math
\begin{aligned}
N_e&=\max\bigl(\sum_i z_i-Q,0\bigr),\qquad
C=N_e k_e\hbar^2/m_e,\\
f&=\frac{C}{\left[C^8+\mathrm{Tr}(M_\infty^8)\right]^{1/8}} .
\end{aligned}
```

The scale applies to the residues and any included free-carrier strength. For positive C the maximum eigenvalue of $`fM_\infty`$ is at most C. Strength outside a finite spectral window can reside in higher transitions. The bound allows the modeled transitions to use a fraction of the full sum.

#### Local fields, excitons and static matching

Let A be the independent-particle polarizability and D a positive semidefinite local-field kernel. For a common charge vertex the internal electric field obeys $`E_{\rm loc}=E_{\rm ext}-DP`$ with induced moment $`P=AE_{\rm loc}`$. Eliminating the internal field gives

```math
A_{\rm scr}=A(I+DA)^{-1}.
```

For a scalar pole with strength f and bare energy Ω, screening changes its squared resonance energy from $`\Omega^2`$ to $`\Omega^2+Df`$. It reduces the static response while preserving the leading high-energy coefficient. Transition-dependent vertices allow the induced charge and optical dipole to couple with different strengths. The [matrix expression](FORMULAE.md#26-screening-by-the-local-electric-field) retains the order of the noncommuting factors.

Attractive electron–hole interactions redistribute strength toward the edge [5]. A separate excitonic pole representation assigns energies and positive tensor residues to this response. A congruence transformation rescales the nonperiodic polarization components and preserves mixed components. In a wire or a sheet the long-wavelength field depends on the surrounding space [28].

The intrinsic interband limit defines the electronic response with the ions fixed. In the coupled calculation this limit matches the field curvature of the energy, with a bounded congruence correction available for the static tensor. Ionic relaxation adds the contribution derived in Section 3.9. Molecular polarizability refers to the whole molecule, while wires and sheets carry polarizability per unit length and area, respectively. In bulk the cell polarizability gives the relative permittivity $`I+4\pi\alpha/V`$. We separate the free-carrier pole before taking the static limit because its susceptibility is singular at zero frequency.

#### Second-harmonic generation

Two incident fields at z produce a polarization at $`2z`$. The electric-dipole susceptibility $`X_{abc}`$ is symmetric under exchange of b and c. Spatial inversion reverses the output polarization and preserves the product of the two input fields [29]. In a centrosymmetric environment the electric-dipole contribution must therefore vanish.

A directed bond can contribute a polar third-rank tensor with a coefficient odd under endpoint exchange. Reversing the bond convention changes the signs of both factors. Inversion of the specimen reverses the tensor. These operations explain why the same bond construction respects the choice of edge orientation and the spatial selection rule.

For normalized virtual amplitude $`J(0)=1`$, the propagator can act on the outgoing leg or either incident leg. Writing $`A_p=K_p(2z)J(z)^2`$ and $`B_p'=K_p(z)J(z)J(2z)`$, the fully symmetric and mixed weights are

```math
W_{{\rm sym},p}=d_p^2(A_p+2B_p')/3,\qquad
W_{{\rm mix},p}=d_p(A_p-B_p').
```

At zero intrinsic frequency both placements equal $`d_p`$. The mixed part cancels and the fully symmetric weight becomes $`d_p^3`$, consistent with the static permutation symmetry [30]. Near resonance the incoming and outgoing denominators differ. The implementation resolves the 18 input-symmetric components into subspaces of dimensions 3, 7, 3 and 5. The remaining nine components of an arbitrary reference tensor measure antisymmetry in the incident indices.

### 3.11 Real-space orbitals, Bloch states and collective transitions

A band dispersion and a phonon dispersion can be plotted on the same symmetry path. Only the electronic states carry the occupation factors and transition dipoles that enter optical absorption. A lattice vibration instead selects a displacement direction along which the electronic matrices change. Figure 5 shows the two roles of the electronic eigenvectors.

![A bond connects orbital lobes, real-space matrices and electronic bands. Displacements of replicated atoms give vibrations that scatter the electronic states.](assets/proposal/quantum-band-epc-supercell.png)

**Figure 5. Bloch states, lattice vibrations and polar scattering.** The upper path constructs a Hamiltonian and overlap matrix from translated orbital pairs. The lower path obtains a mass-weighted normal mode from the energy Hessian. The illustrative honeycomb dispersions follow a common reciprocal path. The optical sum samples the full zone. The scattering vertex receives the incoming and outgoing electronic states and the displacement of a normal mode.

The band calculation couples orbitals through directional bond matrices [31]. Real Clebsch–Gordan coefficients connect the two orbital angular momenta to the allowed angular sectors. Each Hamiltonian or overlap block X carries its translation index n. Hermitian pairing and Bloch summation in fractional reciprocal coordinates give

```math
\begin{aligned}
X_{ij}(\mathbf n)&=X_{ji}(-\mathbf n)^\dagger,\\
X(\mathbf k)&=\sum_{\mathbf n}X(\mathbf n)e^{2\pi i\mathbf k\cdot\mathbf n},\\
H(\mathbf k)C_n&=\epsilon_n S(\mathbf k)C_n,\qquad C^\dagger S C=I .
\end{aligned}
```

The cell phase uses the integer translation. The position derivative also involves the separation of the orbital centers within a cell. Omitting this displacement would suppress the velocity due to intracell hopping. For Cartesian wave-vector derivatives $`H_a,S_a`$ with the centers included, let $`B^a`$ denote the remaining position matrix in the eigenframe. The velocity is

```math
\begin{aligned}
\hbar v^a_{mn}={}&C_m^\dagger
  [H_a-\tfrac12(\epsilon_m+\epsilon_n)S_a]C_n\\
 &+i(\epsilon_m-\epsilon_n)B^a_{mn}.
\end{aligned}
```

Under a shift of the energy zero $`H\mapsto H+\Delta S`$, the first derivative gains $`\Delta S_a`$. The shift in the mean energy cancels this contribution. Thus an arbitrary energy reference has no effect on the velocity.

For a transition from an occupied band v to an empty band c, the gap $`T_{cv}=\epsilon_c-\epsilon_v`$ gives the position matrix element $`r^a_{cv}=-i\hbar v^a_{cv}/T_{cv}`$. The reciprocal independent-particle response in an insulator follows from pairs of positive and negative frequency poles,

```math
\alpha_{ab}(z)=k_e g\sum_{\mathbf k,cv}w_{\mathbf k}
  \mathrm{Re}[(r^a_{cv})^*r^b_{cv}]
  \frac{2T_{cv}}{T_{cv}^2-z^2}.
```

Here g is the spin multiplicity and $`w_{\mathbf k}`$ the integration weight. The Brillouin-zone sum weights each energy difference by the transition dipole at the same wave vector.

In the collective calculation, an induced Hartree field mixes the transitions. For a real orthonormal orbital frame, a diagonal matrix Δ of transition energies and a direct interaction K give the squared-frequency operator

```math
D_{\rm el}=\Delta^2+2g\Delta^{1/2}K\Delta^{1/2}.
```

This form follows by eliminating the current amplitudes from the linearized density-matrix equations with an unmodified current metric. A single transition at 2 eV with $`g=2`$ and $`K=0.25`$ eV moves to $`\sqrt{6}`$ eV. Its energy-weighted residue is unchanged. The static response falls to two thirds of its original value. The [collective solver](QUANTUM_BAND_AND_EPC.md) also handles a positive current metric by symmetric factorization. With the induced microscopic field already included, the collective route excludes a second dipole-screening step.

### 3.12 Lattice motion and electron–phonon coupling

The force constants are second derivatives of the chosen cell energy. With integer cell translations n and fractional phonon wave vector q, the dynamical matrix is

```math
D_{ia,jb}(\mathbf q)=\frac{1}{\sqrt{m_i m_j}}
 \sum_{\mathbf n}\frac{\partial^2 U}
 {\partial u_{0ia}\partial u_{\mathbf n jb}}\,
 e^{2\pi i\mathbf q\cdot\mathbf n}.
```

A rigid translation at the zone center has no restoring force. Its mass-weighted eigenvector contains the square root of each site mass. The coupled curvature calculation differentiates a commensurate supercell and can apply the Hessian to selected displacement patterns. The short-range and polar route evaluates a local curvature and a long-range electric contribution. A longitudinal mode can acquire a direction-dependent energy through the macroscopic field of its mode charge [24].

A phonon of wave vector q connects states at k and k + q modulo a reciprocal vector [32]. For a positive-frequency mode ν, let $`\partial_\nu`$ contain the mass-weighted eigenvector and the zero-point displacement amplitude. The short-range matrix element is

```math
\begin{aligned}
\bar\epsilon_{mn}&=\tfrac12(\epsilon_{m,\mathbf k+\mathbf q}+
                                \epsilon_{n,\mathbf k}),\\
g^{\rm SR}_{mn\nu}&=
 C_{m,\mathbf k+\mathbf q}^\dagger
 [\partial_\nu H-\bar\epsilon_{mn}\partial_\nu S] C_{n,\mathbf k}.
\end{aligned}
```

The overlap derivative cancels an arbitrary energy shift by the same mechanism as in the optical velocity. A displacement of a third atom can change the matrix element while both orbital centers stay fixed. The implementation can fit this local dependence or differentiate the electronic blocks along a prescribed mode.

A polar vibration displaces the Born charges and produces a long-range potential [33]. The longitudinal source vanishes linearly with the wave number Q. In an insulator the bulk Coulomb factor $`1/Q^2`$ converts this source into a dipole amplitude proportional to $`1/Q`$. The weaker $`1/Q`$ kernel of a sheet gives a finite limit. For a wire of effective radius R the amplitude decays as $`Q|\log(QR)|`$. Free carriers add a density derivative to the screening denominator, while a separate electronic weight sets the fraction of the insulating polar response.

The scattering intensity is $`|g^{\rm SR}+g^{\rm L}|^2`$. The interference term contains the relative phase of the two contributions. For degenerate modes the sum over a complete multiplet is independent of the chosen basis. The [scattering implementation](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) keeps the members of such a group together during evaluation.

## 4. Data generation and training strategy

### 4.1 Mixed observations in a common structure record

A force calculation, a finite-field calculation and a spin rotation can probe the same crystal. Splitting these observations independently puts nearly identical atomic environments in the training and test populations. We assign each physical parent to one partition and keep its related observations together. A parent can be a molecular graph, a trajectory family, a field series or a magnetic configuration block.

In [Neo Tiny](../datasets/README.md#source-populations) the finite-field and zero-field water calculations share 127 physical groups. Each pair shares the cell vectors, atomic species and nuclear coordinates. Both members of each pair enter the same partition.

The Neo collections retain the electronic reference of each observation. Materials Project trajectories (MPtrj) supply compatible energies and forces for the mixed canonical fit [12]. JARVIS calculations supply stress, Born effective charges and clamped-ion piezoelectric tensors on common structures [34]. QM7-X [35] and the molecular collections used by SO3LR [36] supply local charges, dipoles and other molecular responses. Water configurations from the self-consistent field neural network study [11] probe finite fields. DeepSPIN nickel oxide [13] relates prescribed spins to moments and effective fields. Separate calculations supply Born charges for water, water dimers and methylammonium lead iodide.

The horizontal markers and filled squares in Figure 6 describe independent properties of an observation. Moving the energy zero at fixed composition changes the intercept of an energy curve and leaves all its slopes intact. The filled squares specify which of those slopes enter the fit. The classification threshold on the right depends on scores from the training population alone.

![Source-dependent energy levels, charge per atom and sparse observations enter a shared model. A threshold fitted on training scores passes unchanged to evaluation.](assets/proposal/multisource-0d-3d-contract.png)

**Figure 6. Energy references, observed quantities and partitioning.** The alignment step brings energy differences at fixed composition onto a common reference. Scaling the total charge with the cell size preserves the charge per atom under replication. The switches pass only measured components to the objective. On the right, a single threshold selected from the upper distribution divides both populations into metallic and insulating structures.

In the canonical Hierarchical Data Format version 5 (HDF5) layout, consecutive entries in `structures/atom_ptr` delimit each structure's atoms. Dense or packed labels have matching masks. The metadata identify the source, electronic method, parent and split. A measured zero contributes to a fit. An unobserved component makes no contribution even when its storage location also contains zero.

The composite layout embeds a complete response collection at the root. It adds selected Open Materials 2024 (OMat24) configurations [37] under `sources/omat24/packed` with their original shard and row identifiers. Positions, cell vectors, energies, forces and stresses retain the source precision. The packed population has its own reference energies. In the joint foundation curriculum the embedded structures contribute their response labels while the foundation supplies the energy targets.

**Table 1. Structure and atom counts in the July 2026 Neo inventory.** Counts and binary file sizes follow the [seven-tier summary](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/tier_summary.parquet). Response and foundation columns count structures. Each composite total includes its response collection once. MiB and GiB denote mebibytes and gibibytes.

| Tier | Schema | Response | OMat24 | Structures | Atoms | Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | canonical | 5,780 | 0 | 5,780 | 394,755 | 20.011 MiB |
| Small | canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.218 MiB |
| Standard | canonical | 46,414 | 0 | 46,414 | 2,316,736 | 0.120772 GiB |
| SE | composite | 46,414 | 559,279 | 605,693 | 12,767,209 | 0.690297 GiB |
| Large | canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.219244 GiB |
| Plus | composite | 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 38.237181 GiB |
| Max | composite | 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 128.559024 GiB |

Tiny and Small are nested subsets of Standard. Large follows a separate trajectory sampling policy. The full OMat24 selection retains 100,670,282 configurations after removing 154,252 duplicate identifiers. SE samples this population at a target fraction of 1/180 and adds Standard. Plus selects material families with probability one quarter. Plus and Max both include the complete Large response collection.

The number of structures constraining a response can grow much more slowly than the total population. Figure 7 shows this effect for Born effective charges. Between Standard and Large the number of structures increases more than thirteenfold. The number with Born tensors stays fixed at 662.

![Absolute counts of structures and fractions with energy, stress, dipole, spin, polarizability, Born charge, piezoelectric and effective-field labels.](assets/generated/dataset-tiers.png)

**Figure 7. Sampling density of physical observables.** The vertical scale in panel a is logarithmic. Each column in panel b gives percentages within one collection on a logarithmic color scale. A structure with a Born tensor on every site counts once. The source observations and the [plotting procedure](REPRODUCIBILITY.md#structure-counts-and-label-coverage) determine each entry.

Uniform sampling of 1,000 structures would give 14.3 structures with Born charges on average in Standard and 1.08 in Large. Co-occurrence imposes a further restriction. An experiment on magnetoelastic stress needs two spin states at one geometry with the same strain and electronic method. A single stress tensor accompanied by a spin configuration fixes the total stress at that state.

**Table 2. Structures with observed targets in the canonical collections.** The [label counts](DATASETS.md#observations-by-target) group observables with identical marginal counts and give the intersection of stress and spin measurements separately. C₆ is the leading dipole dispersion coefficient. The wavefunction alignment loss (WALoss) compares paired matrices.

| Target family | Tiny | Small | Standard | Large |
| --- | ---: | ---: | ---: | ---: |
| Energy and forces | 1,912 | 8,131 | 22,761 | 505,736 |
| Cauchy stress | 2,024 | 8,243 | 22,873 | 505,848 |
| Field and total charge | 3,768 | 8,472 | 23,553 | 107,431 |
| Dipole | 3,145 | 7,810 | 22,891 | 106,769 |
| Charges and atomic dipoles | 2,011 | 4,844 | 18,130 | 101,993 |
| Molecular and atomic polarizability, C₆ | 302 | 406 | 4,060 | 43,430 |
| Born effective charge | 623 | 662 | 662 | 662 |
| Clamped-ion piezoelectric tensor | 112 | 112 | 112 | 112 |
| Spins and magnetic moments | 1,074 | 4,320 | 12,100 | 73,029 |
| Effective spin field | 100 | 100 | 100 | 100 |
| Stress and spins together | 974 | 4,220 | 12,000 | 72,929 |
| Paired magnetoelastic stress | 0 | 0 | 0 | 0 |
| Paired WALoss matrices | 0 | 0 | 0 | 0 |

The effective fields in Table 2 constrain a derivative of the total spin energy. Exchange, anisotropy and the antisymmetric interaction can all contribute to that derivative. Distinguishing their coefficients requires spin configurations that vary the relevant scalar products, projections and cross products independently.

#### Paired dipoles in periodic water

The water calculations of Gao and Remsing [11] provide a direct example of information carried by a pair of observations. An applied field polarizes the electrons at fixed nuclear positions. In a periodic insulator, transferring one electron by a lattice vector changes the cell dipole by a polarization quantum times the cell volume [23]. Two nearby states can lie on opposite sides of a chosen branch boundary.

Let the rows of $`A`$ be the lattice vectors and let $`e`$ denote the positive elementary charge. We express a cell dipole $`\boldsymbol\mu`$ in reduced coordinates and select a representative of its change component by component,

```math
\begin{aligned}
\boldsymbol u(E)&=\boldsymbol\mu(E)^{\mathsf T} A^{-1}/e,
& w(x)&=x-\lfloor x+1/2\rfloor,\\
\delta\boldsymbol u&=w\bigl(\boldsymbol u(E)-\boldsymbol u(0)\bigr),
& \Delta\boldsymbol\mu^{\mathsf T}&=e\,\delta\boldsymbol u\,A .
\end{aligned}
```

Adding any integer triplet to either endpoint leaves the reduced difference unchanged. The principal interval recovers the continuous change when each reduced component moves by less than half a period. More generally, intermediate fields trace the branch along the path. In Figure 8b the two displayed coordinates differ by −0.955. The short arc crosses the boundary and gives +0.045.

![Dipoles in 127 pairs of periodic water calculations, one crossing of a branch boundary and the distribution of longitudinal response at two electric fields.](assets/generated/paired-water-response.png)

**Figure 8. Dipole changes in periodic water at fixed nuclear positions.** Panel a compares the third reduced coordinate before and after applying the field. The dashed line marks equal coordinates. Gold rings identify the six pairs that cross the chosen boundary in panels a and c. Panel b follows one pair around a single period. Panel d gives medians and interquartile ranges of the longitudinal secant from the [water calculations](https://zenodo.org/records/5521328) of Gao and Remsing [11].

For a field along $`z`$, the secant $`S_z=\Delta\mu_z/E_z`$ averages the longitudinal differential response over the field interval on a continuous branch. The median dipole increment was 0.6935 e Å for 54 configurations at 0.10 V/Å and 1.3847 e Å for 73 configurations at 0.20 V/Å. The corresponding [median secants](REPRODUCIBILITY.md#finite-field-response-of-periodic-water) were 6.935 and 6.923 e Å²/V. The interquartile intervals were 6.804–7.078 and 6.769–7.128 e Å²/V, respectively.

### 4.2 Energy references and intensive charge

Consider two calculations at fixed composition with distinct reference energies for the isolated atoms. A constant assigned to each element changes the absolute energy of the cell. It cancels in the difference between two structures of that composition and in the forces. A shift that varies with geometry would alter the forces themselves.

Let A contain the element counts of the observed training structures and let E contain their total energies. The shared elemental reference b follows from ridge regression toward the median energy per atom μ. For source convention s, divide each count row and energy by the atom count to obtain the composition matrix $`X_s`$ and energy vector $`y_s`$. The fit separates a common shift $`d_s`$ from elemental deviations $`u_s`$,

```math
\begin{aligned}
(A^{\mathsf T}A+\lambda_0 I)b
 &=A^{\mathsf T}E+\lambda_0\mu\mathbf 1,\\
d_s&=\mathrm{mean}(y_s-X_sb),\\
(X_s^{\mathsf T}X_s+\lambda_s I)u_s
 &=X_s^{\mathsf T}[y_s-X_s(b+d_s\mathbf 1)].
\end{aligned}
```

The second regression gives a cell and its exact replica equal weight per observation. The [regularization strength](MULTISOURCE_AND_CALIBRATION.md#common-shifts-and-source-specific-corrections) depends on the number of structures, represented elements and composition matrix. A single structure determines the common shift alone. A species present in the model but absent from a particular source inherits its shared reference plus that source's common shift.

The distinction between a cell total and a local input also applies to charge. Replicating a periodic state m times sends $`(Q,N)`$ to $`(mQ,mN)`$. The local charge condition $`Q/N`$ remains fixed. The constrained electrostatic solve uses the total charge of the actual cell. These operations give each site the same local condition on replication while preserving the correct extensive constraint.

### 4.3 Observed components and derivative losses

For target t let $`m_{tkc}`$ be the confidence assigned to component c of item k. An item can be a structure, an atom or a point on a spectral grid. For an ordinary quadratic target, the weight $`w_t`$ multiplies the mean over observed components,

```math
\begin{aligned}
M_t&=\sum_{k,c}m_{tkc},\\
L_t&=\frac{\sum_{k,c}m_{tkc}(\widehat y_{tkc}-y_{tkc})^2}{M_t},\\
L_{\rm data}&=\sum_{t\in\mathcal A}w_t L_t .
\end{aligned}
```

The active set $`\mathcal A`$ contains requested targets with a positive weight, an available prediction and positive support. Energies enter per atom. A vector force residual enters through its root mean square magnitude. For a symmetric stress residual the shear terms acquire a factor of $`\sqrt{2}`$ before taking this norm. This factor counts both occurrences of each off-diagonal entry. Projecting onto the periodic subspace leaves six independent stress components in a crystal, three in a sheet and one in a wire.

With a positive crossover δ the mechanical loss uses a quadratic core and a linear tail,

```math
\rho_\delta(r)=
\begin{cases}
 r^2,&r\leq\delta,\\
 2\delta r-\delta^2,&r\gt\delta .
\end{cases}
```

A rotation preserves the norm of a fully observed vector or tensor. Applying the crossover after taking the norm therefore gives the same weight to the observation in any rotated frame. For polarizabilities spanning a wide range, the auxiliary loss compares $`s\,\mathrm{asinh}(y/s)`$ for the prediction and the reference. Its slope falls smoothly with magnitude. Section 5.4 examines the effect of this transformation on a sheet response.

The sampler distributes scarce labels across batches. Given both metallic and gapped structures, it places one of each in as many batches as the available counts permit. A measured zero belongs to the metallic class. Positive gaps above 10⁻⁴ eV belong to the gapped class. Values between zero and that resolution have no class weight. With a single observed class the trainer omits the binary term and keeps the applicable continuous targets.

A threshold τ converts the fitted metallicity score p into a class label. Calibration maximizes the difference between the true-positive and false-positive rates on training scores,

```math
\begin{aligned}
J(\tau)&=P(p\geq\tau\mid{\rm metal})\\
       &\quad-P(p\geq\tau\mid{\rm gapped}),\\
\mathrm{BA}(\tau)&=\tfrac12[1+J(\tau)].
\end{aligned}
```

Here BA denotes balanced accuracy. The search covers 0.15 through 0.85 in steps of 0.01. Ties favor fewer false positives for gaps below 0.25 eV, then proximity to 0.5, then the higher threshold. The selected value passes unchanged to validation and test. A separate continuous carrier weight enters the optical response. Varying the reporting threshold leaves the Drude contribution and screened spectrum fixed.

### 4.4 Wavefunction-aligned Hamiltonian supervision

For the fixed orbital subspace of Section 3.5, write the real symmetric reference Hamiltonian as $`H=U\epsilon U^{\mathsf T}`$. The columns of U are its normalized eigenvectors. A prediction error $`\Delta H=\widehat H-H`$ has the representation $`D=U^{\mathsf T}\Delta H U`$ in that eigenbasis. For an isolated level, first-order perturbation theory gives

```math
\begin{aligned}
\delta\epsilon_i&=D_{ii},\\
\delta u_i&=\sum_{j\ne i}u_j\frac{D_{ji}}{\epsilon_i-\epsilon_j}.
\end{aligned}
```

The diagonal error determines the leading shift of the level. An off-diagonal error of similar magnitude can produce a large rotation when two levels approach one another. The ordered eigenvalues obey the bound $`\max_i|\widehat\epsilon_i-\epsilon_i|\leq\|\Delta H\|_2`$ even at degeneracy. Inside a degenerate subspace the eigenvalues of its projected perturbation determine the first-order splitting.

For each structure g the smaller of the two matrix confidences gives the paired weight $`a_g`$. Let $`W=\sum_g a_g`$ and K be the common dimension. With positive W and more than one orbital, the loss is

```math
\begin{aligned}
L_{\rm d}&=\frac{1}{WK}\sum_g a_g\sum_i D_{g,ii}^2,\\
L_{\rm o}&=\frac{2}{WK(K-1)}
 \sum_g a_g\sum_{i\lt j}D_{g,ij}^2,\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm d}+\lambda_{\rm o}L_{\rm o}.
\end{aligned}
```

Each independent coupling enters once. Separate denominators keep the number of off-diagonal entries from setting the relative weight of the two errors. The reference eigenvectors stay fixed during optimization. Two matrix multiplications carry the gradient back to the predicted entries.

A common orthogonal change of orbital coordinates transforms both matrices and the columns of U, leaving D invariant. Rotating the reference eigenvectors alone within a degenerate subspace can redistribute diagonal and off-diagonal weight. The [matrix data specification](DATASETS.md#optional-wavefunction-alignment) fixes the subspace, ordering, phases, degeneracy convention, spin, wave vector, energy zero and electronic method. Ingestion tests orthonormality and diagonalization along with symmetry and finite values. The variable-size orbital blocks in Section 3.11 instead use a basis attached to the atoms and their translated images.

### 4.5 Optimization and model selection

Base training fits the ground representation to energies and mechanical observables. Response training holds this representation fixed while fitting electronic, magnetic and optical quantities. Joint training allows gradients from both groups to modify the representation. After an optional freeze interval the default ground learning rate is one tenth of the main rate. The joint schedule multiplies the energy, force and stress weights by 2.5. The full sequence can increase response weights gradually across successive joint fits.

A reduction in a task weight changes the optimization trajectory. It also lowers the nominal loss at fixed predictions. To compare checkpoints on the same observables, the trainer expresses the validation mean absolute errors (MAEs) in fixed physical scales $`s_t`$ and averages the resulting dimensionless terms,

```math
S_{\rm val}=\frac{1}{|\mathcal T|}
  \sum_{t\in\mathcal T}\frac{\mathrm{MAE}_t}{s_t}.
```

The [selection scales](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) distinguish energy per atom from total energy and separate bulk, sheet and wire stress. The set $`\mathcal T`$ contains the eligible terms. A change in the sampling population can change this set even at fixed model parameters.

The desktop [Auto Research procedure](TRAINING_AND_VALIDATION.md#auto-research) holds the architecture fixed by default. It first varies individual settings on a common subset. A local Gaussian process can then propose combinations within a physical group. Confirmation repeats the baseline and the candidate on a second subset with a new initialization. The candidate must improve both comparisons and exceed the prescribed mean effect.

### 4.6 Differentiating the energy on two backends

Fitting forces requires the dependence of an energy gradient on the model parameters θ. Write $`\bar U`$ and $`\bar{\mathbf F}`$ for the sensitivities of the loss to the predicted energy and forces. Differentiating the force law gives

```math
\nabla_\theta L=\bar U\nabla_\theta U
 -\sum_{i,a}\bar F_{ia}
   \frac{\partial^2 U}{\partial\theta\,\partial r_{ia}} .
```

The mixed derivative enters as a contraction with the known force sensitivity. Fitting a Hessian introduces another derivative and prolongs the lifetime of intermediate tensors. A force loss reuses quantities that an energy calculation can discard after the forward pass. Bounding the number of directed edges per batch limits the memory occupied by these tensors.

Figure 9 follows one graph and one set of parameters through PyTorch and Apple MLX. The forward arrows lead to the requested observables. The return arrows start with their loss derivatives. For a sum over neighbors, the transpose operation sends the sensitivity at each receiving atom back to all its incoming edges.

![Two calculations read the same weights and graph. Forward paths produce observables and reverse paths carry loss sensitivities to the same optimizer.](assets/proposal/mlx-metal-dual-backend.png)

**Figure 9. Forward calculation and parameter derivatives on Apple silicon.** The PyTorch path differentiates a dynamic graph. The Apple MLX path uses shared tensor views where the layout permits and Metal kernels for selected operations. A vector–Jacobian product (VJP) maps the output sensitivities to parameter gradients. The comparison at right pairs each observable and each gradient with its counterpart.

For a response vector $`y(\theta)`$ and incoming sensitivity v, the bridge sends $`(\partial y/\partial\theta)^{\mathsf T}v`$ to the PyTorch optimizer. MLX evaluates this product on the same graph that generated the physical response. When y contains a force, differentiating the position gradient inside that graph supplies the mixed term in the parameter update. The optimizer receives the sum of the contributions from all active outputs.

## 5. Validation and results

### 5.1 Angular correlations and transformations of the atomic state

We first isolated the geometric information carried by the directional channels. Two identical neighbors were placed 3 Å from a central atom. We varied the included angle θ from 90° to 180° at 181 equally spaced values. The closest separation of the outer atoms was $`3\sqrt{2}`$ Å. A 4 Å cutoff excluded the outer bond throughout the experiment. Every radial feature and the list of neighbors remained fixed.

For unit bond directions u and v, the squared norm of their sum is $`2(1+\cos\theta)`$. Define the traceless dyad $`T(u)=uu^{\mathsf T}-I/3`$. Its contraction with $`T(v)`$ is $`\cos^2\theta-1/3`$. Normalizing the squared polar magnitude to the right angle and the quadrupole magnitude squared to the straight geometry gives

```math
\begin{aligned}
P(\theta)&=\frac{\|u+v\|^2}{2}=1+\cos\theta,\\
B(\theta)&=\frac{3}{8}\|T(u)+T(v)\|_F^2
            =\tfrac14+\tfrac34\cos^2\theta.
\end{aligned}
```

At the straight geometry the polar contributions cancel while the two traceless dyads coincide. The resulting norms are invariant under a change of frame. Figure 10 follows the angular information in these norms into the next update of the central scalar features.

![An angular sweep with fixed radial inputs recovers different polar and quadrupolar laws. Fixing the two norms suppresses the change in the second scalar update.](assets/generated/angular-messages.png)

**Figure 10. Angular information at fixed bond lengths.** Panel a shows the graph. Panel b compares the analytical laws with the aggregated features after inversion of their smooth magnitude bounds. Panel c shows changes in eight central scalar channels relative to the straight geometry. In panel d the selected norms retain their straight-geometry values at the second update. The vertical scale in d is logarithmic.

The [double-precision sweep](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) at seed 37 recovered the angular laws within 1.67 × 10⁻¹⁵. The central scalar features retained no angular dependence after the first interaction. A change appeared after the second interaction, reaching 1.851 × 10⁻⁵ relative to the straight geometry. Fixing the polar norm at its straight value reduced the difference to 3.041 × 10⁻⁸, and fixing both norms reduced it to 2.22 × 10⁻¹⁶. At these weights the polar norm carried most of the angular dependence into the scalar update.

The [periodic transformation test](../tests/test_euclidean_symmetry.py) follows a bond across the cell boundary for three interactions. Translation, rotation, inversion and reflection act on the lattice as well as the sites. The test compares individual tensor channels with and without the rank-three state and the feedback step. In a separate neutral iron pair, rotating the positions, spins and applied field by 0.71 rad left the energy unchanged. Table 3 gives the componentwise residuals for that calculation.

**Table 3. Spatial symmetry of a noncollinear iron pair.** The calculation used double precision on a CPU with seed 7. Each entry is the largest absolute difference between the recalculated observable and the transformed original.

| Observable | Unit | Rotation | Reflection |
| --- | --- | ---: | ---: |
| Energy | eV | 0 | 0 |
| Force | eV Å⁻¹ | 8.67 × 10⁻¹⁹ | 0 |
| Dipole | e Å | 2.17 × 10⁻¹⁹ | 0 |
| Polarizability | Å³ | 4.44 × 10⁻¹⁶ | 0 |

Reversing both spins preserved the spin energy and reversed the effective field. Both residuals were zero. The total charge residual was zero and the largest stationarity residual of the constrained charge problem was 1.17 × 10⁻¹³. A central displacement difference reproduced the force to 1.31 × 10⁻¹¹ eV Å⁻¹.

### 5.2 Reciprocity of forces, effective fields and electric dipoles

The distance dependence of the exchange energy in Section 1.1 generates a spin-dependent force at fixed charge. In a three-dimensional cluster the mixed derivative is a matrix with one Cartesian index for the force and another for the spin. Contracting its spin index with $`\delta\mathbf S_j=\delta\boldsymbol\theta_j\times\mathbf S_j`$ gives the force change under a small rotation at fixed spin length. We evaluated the full Cartesian matrix and varied the spin input to the modulation in Section 3.7 to isolate its effect on electric response.

The [four-site calculation](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) uses a neutral cluster of iron sites with noncollinear spins in a field of (0.01, −0.02, 0.005) V Å⁻¹. We initialized eight channels and two interactions with seed 37, then assigned nonzero exchange, anisotropy and antisymmetric coupling weights. The model evaluated two feedback updates. The initial projection transmitted charge and potential while retaining the explicit spin energy. We then set the 24 weights multiplying pair alignment in each interaction to equally spaced values from −0.08 to 0.08. All other parameters stayed fixed.

We perturbed one Cartesian component at a time, using central differences of 10⁻⁵ Å in position, 10⁻⁵ in spin and 10⁻⁵ V Å⁻¹ in electric field. For the initial projection we varied the y component of the second spin. The x force on the first site changed at a rate of 3.0839087978 × 10⁻⁵ eV Å⁻¹ per unit spin. Displacing the first site along x gave a reciprocal effective-field derivative of 3.0839088054 × 10⁻⁵ in the same units. The absolute difference was 7.59 × 10⁻¹⁴. Activating pair alignment reversed the sign of the response and increased its magnitude to 3.72118 × 10⁻⁴.

The two changes in Figure 11 are physically distinct. Reversing one spin changes its alignment with surrounding sites and transfers charge among them. An infinitesimal electric perturbation changes the effective field continuously. A global reversal preserves every pair alignment.

![Four charge changes sum to zero. The electric derivative of the effective field depends on site and direction. Independent magnetic and mechanical derivatives follow the diagonal.](assets/generated/coupled-reciprocity.png)

**Figure 11. Spin-dependent redistribution of a fixed total charge.** Panel a shows the change in each site charge after reversing the second spin. Panel b resolves the electric derivative of each effective field with alignment active. Panel c compares all 144 spin and displacement pairs for each projection. Panel d varies the central difference step for the first force along x and the second effective field along y. The dashed guide gives quadratic scaling.

The change of charge extends beyond the site of the reversed spin. With alignment active, the site charges changed by (4.09, 17.83, −10.15, −11.77) × 10⁻⁶ e in site order. The last two sites balanced the increase on the first pair. The largest electric response occurred in the z component of the third site's effective field for an applied field along x. By reciprocity this component also gives the x dipole induced per unit change of the third spin along z.

**Table 4. Independent evaluations of the mixed energy derivatives.** Each row gives the largest absolute response and the largest absolute difference from its reciprocal across the indicated block. For the force derivatives the units are eV Å⁻¹ per unit spin and e for an electric perturbation. The effective-field derivative has units of e Å per unit spin.

| Pair of variables | Entries | Initial response | Initial difference | Active response | Active difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Position and spin | 144 | 3.108 × 10⁻³ | 4.28 × 10⁻¹³ | 4.631 × 10⁻³ | 8.67 × 10⁻¹³ |
| Position and electric field | 36 | 8.908 × 10⁻³ | 1.86 × 10⁻¹² | 9.015 × 10⁻³ | 1.39 × 10⁻¹² |
| Spin and electric field | 36 | 0 | 0 | 1.509 × 10⁻³ | 1.06 × 10⁻¹² |

The error in the two estimates follows the quadratic step dependence of a central difference over the first decade in Figure 11d. Reducing both steps from 10⁻² to 10⁻³ decreased the absolute difference from 1.20 × 10⁻⁹ to 1.20 × 10⁻¹¹ eV Å⁻¹ per unit spin. At smaller steps, subtraction of nearly equal values begins to dominate. The difference rose from 2.98 × 10⁻¹⁴ near 10⁻⁵ to 8.40 × 10⁻¹² at 10⁻⁷.

The torque balance in Section 3.8 tests the orientation of the response vectors independently of the mixed derivatives. For the y component with alignment active, the mechanical torque, spin torque and contribution from rotating the applied field were

```math
\begin{aligned}
 \tau_{r,y} &= +7.24038\times10^{-4}\ {\rm eV},\\
 \tau_{S,y} &= -7.59321\times10^{-4}\ {\rm eV},\\
 (\boldsymbol{\mathcal E}\times\boldsymbol\mu)_y
  &=+3.52834\times10^{-5}\ {\rm eV}.
\end{aligned}
```

The mechanical and spin torques nearly cancel. Their sum is the torque $`\boldsymbol\mu\times\boldsymbol{\mathcal E}`$ exerted on the specimen by the laboratory field. Summing all three vectors at full precision gave a maximum absolute residual of 2.44 × 10⁻¹⁸ eV.

### 5.3 Sheet response and metallicity calibration

A repeated slab offers a direct test of the measure used for an intensive response. We kept the three sites of a silicon–sulfur sheet at fixed relative positions and changed the vacuum height from 12 to 32 Å. Dividing a fixed sheet dipole response by the simulation volume predicts a decrease to 12/32 of its original value. The in-plane response per area contains no such factor.

![The sheet response is constant with vacuum height. Distorted cells have positive stiffness eigenvalues. A threshold chosen on training scores transfers to separate validation scores.](assets/generated/dimensional-mechanics-and-calibration.png)

**Figure 12. Response under a change of cell and a change of the sampled population.** Panel a compares reduced in-plane polarizability and stiffness with the inverse-height dependence of a volume average. Panel b shows the lowest eigenvalue of the in-plane Mandel stiffness for twelve distortions at fixed weights. Panel c gives the difference J between true-positive and false-positive rates for synthetic metal scores. The vertical line marks the training optimum.

Both the reduced polarizability and the first longitudinal stiffness had zero spread over the sampled heights in double precision. The lowest Mandel eigenvalue ranged from 7.91 to 9.43 N m⁻¹ across the distorted cells. The positive spectrum follows from the stiffness construction in Section 3.9. Separate strain differences of the energy tested the stress. They gave absolute discrepancies of 6.13 × 10⁻¹² N m⁻¹ for the sheet and 6.43 × 10⁻¹⁴ eV Å⁻³ for the bulk cell.

In Figure 12c a change in the distribution of scores shifts the fractions of structures classified as metallic. The [controlled calculation](MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment) selected τ = 0.47 from 300 zero-gap and 900 positive-gap training examples. At that threshold, 78 of 80 zero-gap and 31 of 240 positive-gap validation examples fell on the metallic side. Subtracting the false-positive rate from the true-positive rate gave 0.84583, equivalent to a balanced accuracy of 0.92292. The threshold determines the reported class, while the continuous carrier term retains the underlying probability.

### 5.4 Transfer of an energy zero across compositions

The common shift in Section 4.2 makes a specific prediction for a species missing from one reference group. We tested it with four synthetic energy conventions and 120 compositions per convention. The elements were silicon, sulfur, molybdenum and tungsten. Sources A and B included tungsten. Sources C and D excluded it. The imposed random noise had a standard deviation of 0.03 eV per atom. We evaluated the fitted intercepts against the known noiseless energy offsets of WS₂.

![Elemental and common offsets reduce the reference error for an unseen species. At equal charge per atom the energy of a replicated cell follows the primitive cell.](assets/generated/multisource-alignment-and-charge.png)

**Figure 13. Composition, replication and the scale of a response residual.** Panel a gives the absolute error in the synthetic energy zero for tungsten disulfide (WS₂). Panel b compares the charge-dependent energy of a silicon–oxygen cell with one quarter of its fourfold replica's energy. Panel c compares the slope of a smooth inverse hyperbolic sine transformation with that of hard clipping. The inset uses two scales for ionic sheet polarizability.

In source D, refitting the represented species reduced the reference error from 1.12667 to 0.38577 eV per atom. Transferring the common shift to tungsten brought the error down to 0.000651 eV per atom. The same sequence in source C gave 0.40333, 0.13606 and 0.01027 eV per atom. In source A the prescribed shift was zero. Fitting the intercept to the noisy observations gave an error of 0.00799 eV per atom.

The charge dependence in Figure 13b survived cell replication. The local energy of a two-site cell varied by 0.18015 eV over 21 charges between −2 and +3 e. After quadrupling both the cell and its charge, the energy per original cell agreed within 1.11 × 10⁻¹⁶ eV across the sweep.

For the response transformation in Figure 13c, the slope at ten times the chosen scale is $`1/\sqrt{101}`$. The ionic polarizability in Section 3.9 grows as the inverse curvature of a soft polar mode. The response transformation reduces its weight in the gradient continuously as the mode softens.

### 5.5 Local fields, absorption edges and the static limit

The two-pole calculation in Figure 14 separates the onset of an intrinsic continuum from the absorption observed at finite resolution. The two continua begin at 1.53 and 2.07 eV. At a real energy below both thresholds the imaginary part of the intrinsic response vanishes. Sampling the retarded function above the real axis gives a low-energy tail whose magnitude depends on the observation width.

![Real and imaginary response near an interband onset, spectral transfer under screening, a directional bound on spectral weight and excess subgap absorption.](assets/generated/optical-causal-kernel-and-dyson.png)

**Figure 14. Spectral weight and screening in a model insulator.** Panel a varies the observation width. Panel b compares the independent-particle approximation (IPA) with the random phase approximation (RPA) at a common width of 0.05 eV. Panel c shows the limiting eigenvalue under the Thomas–Reiche–Kuhn (TRK) sum constraint for isotropic and directional weights. Panel d shades the excess over an equally broadened reference below the gap.

For a bare static response of 5.5 in model units and a scalar local-field coefficient D, the static solution is $`5.5/(1+5.5D)`$. Table 5 compares this value with the real part on the broadened grid. The two values approach one another as the sampling point approaches the origin of the complex energy plane.

**Table 5. Screening in the two-pole calculation.** D has inverse response units. The last column gives the maximum of the imaginary part on the 0–6 eV grid with a spacing of 0.01 eV.

| D | Intrinsic static response | Real part at zero grid energy | Peak energy (eV) |
| ---: | ---: | ---: | ---: |
| 0 | 5.50000 | 5.49832 | 2.60 |
| 0.08 | 3.81944 | 3.81863 | 4.17 |
| 0.22 | 2.48869 | 2.48834 | 4.94 |

At D = 0.08 the higher resonance has overtaken the lower one. The shift of the largest peak from 2.60 to 4.17 eV therefore combines a change in pole position with a redistribution of oscillator strength. Following either excitation requires its residue as well as its energy.

The loss in Figure 14d uses the same observation width for both spectra. A matched tail gives zero penalty. Adding a Gaussian centered at 1.05 eV with a standard deviation of 0.22 eV raises the penalty to 0.0996 for a 2 eV gap. The [spectral objective](OPTICAL_RESPONSE.md) integrates the positive excess over measured intervals. A separate test of the intrinsic electronic response gives a static to optical discrepancy of 3.47 × 10⁻¹⁸ in model units.

### 5.6 Inversion symmetry and second-harmonic generation

The input pair of a second-harmonic tensor is symmetric because both incident fields have the same frequency. At zero frequency the additional interchange of an input and the output index reduces the number of independent components from eighteen to ten. Figure 15 resolves both the symmetry of the local environment and the frequency dependence of this reduction.

![Resonances of the incoming and outgoing propagators, cancellation of inversion partners and projections of a Janus sheet response into symmetry sectors.](assets/generated/shg-bond-and-sectors.png)

**Figure 15. Frequency and spatial symmetry of the nonlinear response.** Panel a shows the pump and output resonances for a pump width of 0.06 eV. Panel b compares second-harmonic generation (SHG) in trigonal-prismatic and octahedral model sheets. Panel c separates the tensor of a Janus sheet into orthogonal angular sectors. The outer layers of this sheet contain different species.

With a common set of eight poles per model and weights initialized at seed 11, the calculation sampled 161 incident energies from 0 to 4 eV. The largest tensor norm was 5.33 × 10⁻³ for the trigonal prism and 5.05 × 10⁻¹⁸ for the centrosymmetric octahedron in model units. In the latter geometry every directed polar contribution has a partner of equal magnitude and opposite sign. An independent centrosymmetric test in the regression suite gave a largest component of 2.69 × 10⁻²⁴.

The [tensor projections](OPTICAL_RESPONSE.md#tensor-projections) recovered the squared norm of the Janus tensor within 1.73 × 10⁻¹⁸. At the intrinsic static point the mixed propagator weight vanished and the permutation residual was 8.47 × 10⁻²². Broadening the pump and output arguments by 0.06 and 0.12 eV samples the propagators away from that point. The mixed weight there reached 1.174 × 10⁻⁴.

### 5.7 Electronic and acoustic dispersion on the same lattice

A chain with one orbital and one longitudinal displacement per cell admits closed expressions for both dispersions. We placed the hopping $`t=-1`$ eV and overlap $`s=0.1`$ on the two adjacent images. The spring constant K was 1 eV Å⁻² and the mass M was one atomic mass unit. With k and q in fractional reciprocal coordinates,

```math
\begin{aligned}
E(k)&=\frac{2t\cos(2\pi k)}{1+2s\cos(2\pi k)},\\
\omega(q)\sqrt{M/K}&=2|\sin(\pi q)|.
\end{aligned}
```

Figure 16 places the two dispersions on the same reciprocal interval. Overlap suppresses the magnitude of the electronic energy at the center and enhances it at the edge, giving a range of −5/3 to 5/2 eV. The acoustic mode has zero energy at the center and a finite slope on either side. Opening a gap at the origin would change the low-frequency phase space available for scattering.

![An analytical chain and the lattice Fourier sums give matching electronic and vibrational dispersions. Polar scattering follows different limits in a crystal, sheet and wire.](assets/generated/quantum-chain-and-screening.png)

**Figure 16. Lattice phases and the long-wavelength electric field.** Panels a and b compare analytical curves with the calculated values at fractional wave vectors. Panel c varies the periodic dimension at fixed longitudinal source charge. Each amplitude is normalized at 0.1 Å⁻¹. Panel d shows the fraction of the sheet amplitude retained at three carrier screening strengths.

Over 241 wave vectors the largest errors were 8.88 × 10⁻¹⁶ eV for the electronic energy and 2.22 × 10⁻¹⁶ for the scaled vibration frequency. Adding 3 eV times the overlap matrix to the Hamiltonian shifts the entire dispersion by 3 eV. An identity shift would instead move each state by an amount inversely proportional to its overlap eigenvalue.

In the [longitudinal calculation](QUANTUM_BAND_AND_EPC.md#reciprocal-space-limits-in-the-model-calculations), 161 wave numbers span 10⁻⁵ to 0.1 Å⁻¹. The dipole amplitude grows toward the origin in the bulk, approaches a finite value in the sheet and decreases in the wire. At 0.001 Å⁻¹, increasing the sheet screening scale from 10⁻⁴ through 10⁻³ to 10⁻² Å⁻¹ reduced the retained fraction from 0.911 through 0.507 to 0.093. The polar contribution to the scattering probability falls as the square of this ratio. The total probability also depends on interference with the short-range amplitude.

### 5.8 Parameter derivatives and numerical precision

We evaluated the same model parameters in PyTorch and MLX on an Apple M5 Max. Double precision used the central processing unit (CPU) for both paths. Single precision paired PyTorch on the CPU with MLX on the Metal graphics processor. The environment setting `MLX_ENABLE_TF32=0` disabled reduced-mantissa multiplication on the MLX path. Each calculation compared the observables and the gradients of a common scalar objective.

Let X be one matched tensor. We took the largest component difference relative to the largest absolute PyTorch component, with a floor of 10⁻⁸ in the denominator. Figure 17b gives the maximum of this ratio over observable tensors and separately over parameter gradients. The absolute symmetry and derivative residuals in Figure 17a have their own units and tolerances.

![Symmetry and derivative residuals relative to their tolerances, and paired forward and gradient differences for four model calculations.](assets/generated/physics-self-tests.png)

**Figure 17. Symmetry, conservation and agreement between numerical implementations.** Panel a gives the decimal logarithm of the tolerance divided by the absolute error, with a display floor of 10⁻¹⁹. The labels identify charge equilibration (QEq), finite differences (FD) and second-harmonic generation (SHG). Panel b compares the potential energy surface (PES), feature-wise linear modulation (FiLM), a charged replica and optical response. The latter includes the random phase approximation (RPA) and the Thomas–Reiche–Kuhn (TRK) constraint. The dotted lines are reference levels for single and double precision.

The [four paired calculations](MLX_BACKEND_AND_PARITY.md#geometries-and-objectives) identify different sources of sensitivity in the forward and reverse calculations. Coupled charge and spin gave the largest relative differences in a parameter gradient, 3.72 × 10⁻¹² in double precision and 2.34 × 10⁻³ in single precision. In the single-precision forward pass, the optical tensors gave the largest difference, 3.68 × 10⁻⁴.

A direct perturbation of one weight in the [four-site copper calculation](MLX_BACKEND_AND_PARITY.md#independent-perturbation-of-one-weight) tests the mixed derivative independently of either reverse calculation. For the objective $`0.1\sum_i\|\mathbf F_i\|^2`$, a central difference at step 10⁻⁵ gave −1.98333416783, compared with −1.98333416747 from both CPU implementations. The two reverse calculations agreed within 2.05 × 10⁻¹⁵ across the entire update matrix of the second interaction.

### 5.9 Fits to molecular and periodic observations

Table 6 summarizes the [molecular and periodic fits](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/PAPER.md#L799-L821). The molecular objective assigned positive weights to energy, dipole, polarizability, site charges and atomic polarizabilities. Force and dispersion coefficient weights were zero. The periodic calculations supervised either the dipole or its displacement derivative.

**Table 6. Mean absolute errors on held-out structures.** Each component average uses the observed entries of the corresponding vector or tensor. The periodic validation populations each contain 768 atoms in four cells.

| Dataset and split | Epochs | Observable | Mean absolute error |
| --- | ---: | --- | ---: |
| QM7-X, 8 test molecules | 12 | Energy | 1.907 eV per molecule |
| QM7-X, same fit | 12 | Dipole | 0.1313 e Å per component |
| QM7-X, same fit | 12 | Polarizability | 0.7217 Å³ per component |
| QM7-X, same fit | 12 | Site charge | 0.0949 e per atom |
| QM7-X, same fit | 12 | Atomic polarizability | 0.3089 Å³ per component |
| Born charge, validation | 2 | Born effective charge | 0.2156 e per component |
| Water in electric fields, validation | 20 | Dipole | 2.435 e Å per component |

The molecular charge calculation used a mean hardness shift of 14.39 eV on the test structures. In the water cells the mean absolute dipole error fell from 2.972 e Å per component for a zero dipole to 2.435 e Å for the fitted model.

### 5.10 Memory during graph construction and differentiation

A periodic graph contains many copies of the same lattice translation. In the [host memory calculation](TRAINING_AND_VALIDATION.md#host-storage-and-topology-reuse), a 5 Å cutoff produced 13,495,436 directed edges for 332,336 atoms across 4,971 training and validation structures. Of these edges, 5,542,544 crossed a cell boundary. A dictionary indexed by structure reduced their image shifts to 78,758 stored nonzero vectors.

The resulting 43.62 MiB cache trades preparation time against repeated access to the structures. Preparing all graphs in memory took 36.55 s and raised the peak resident set by 918.4 MiB. Reusing the stored topology reduced preparation to 0.0246 s and the incremental peak to 120.3 MiB. Resident graphs were faster to traverse on subsequent passes. With batches of eight, iteration took 0.592 s per epoch in memory and 3.733 s with streaming. These timings cover data access before evaluation of the energy and its derivatives.

A separate five-epoch calculation fitted energy, forces, dipole and polarizability on Apple Metal Performance Shaders (MPS). Figure 18 separates the resident process size from the allocation retained by the graphics driver after each epoch.

![Process memory rises across five epochs while the active tensor allocation remains near 31 mebibytes and the driver cache decreases.](assets/generated/memory-profile.png)

**Figure 18. Host and device memory during a five-epoch fit.** The left panel shows the resident process size. The right panel separates the Metal Performance Shaders (MPS) driver allocation into active tensors and reclaimable cache. All values are in mebibytes (MiB) after cleanup.

Active tensors occupied about 30.8 MiB throughout the fit. The resident process grew by 16.3 MiB from the first epoch to the fifth. The driver retained storage for reuse, accounting for about 85.4 MiB of the final 116.2 MiB allocation. The process also held file-backed pages and host data.

## 6. Discussion

### 6.1 Symmetry and the angular information in a message

A rotation or a reflection determines how each feature transforms. At a given angular order many independent features obey the same law. The choice of contractions determines how they can interact. In the default E3-miu-GNN update, the contraction of a neighbor tensor with a bond direction acts channel by channel. The scalar update combines information from the channels. The axial update also takes a cross product of two learned linear combinations of polar vectors.

For one permitted input and output type with C channels each, a channelwise path through a fixed bond harmonic has C coefficients. A fully connected tensor product in e3nn can assign a coefficient to each of the $`C^2`$ channel pairs [9]. NequIP propagates tensor information along edges [7]. MACE forms symmetric products of neighbor features at the central atom [8]. A product of two neighbor sums already contains a term for every pair of neighbors. Their indices can coincide, so a given correlation order generally includes contributions of several body orders.

The angle experiment in Figure 10 identifies where a related cross term first affects the scalar state in E3-miu-GNN. A neighbor sum followed by a squared norm produces the inner product of two bond directions. With the outer edge excluded, this term enters the second scalar update. The effect survives reversal of both directions. The axial cross product carries different information about their orientation.

The default hidden state ends at angular order two. The optional cubic state has odd parity. Pseudoscalars, odd rank-two features, even rank-three features and rank-four harmonics have no independent recurrent channels in this state. The elastic readout evaluates its rank-four harmonic on bonds. The real-space orbital construction couples orbital pairs through real Clebsch–Gordan coefficients. The two operations supply the angular information required by their output tensors at different points in the calculation.

### 6.2 Coupling and identifiability

For collinear spins the antisymmetric exchange energy vanishes for every value of the Dzyaloshinskii–Moriya vector. The transverse derivative can remain finite. For the explicit pair term at fixed $`\mathbf D_{ij}`$, a variation of the first spin gives

```math
\delta U_{\rm DMI}
 =\delta\mathbf S_i\cdot(\mathbf S_j\times\mathbf D_{ij}),
 \qquad
 \mathbf H_{i,\rm DMI}=\mathbf D_{ij}\times\mathbf S_j.
```

A measurement of the effective field resolves the part of the interaction perpendicular to the neighboring spin. Rotating the common spin axis exposes a different projection, even when all measured pairs remain collinear. Repeating the measurement under a bond displacement probes the spatial variation of that coupling. In a model with feedback the total derivative also includes the response of the bond coefficient itself.

The four-site example separates magnetic interactions mediated by charge from those carried by the explicit spin Hamiltonian. With the initial projection, spin rotation affects the forces while the effective field is insensitive to the applied electric field. Transmitting pair alignment to the atomic features changes the charge solution. An applied field then acts on a spin-dependent distribution of charge. The reciprocal response in the last row of Table 4 measures the dipole induced by a spin perturbation.

The internal relaxation problem gives a complementary example. Elastic softening and ionic polarizability constrain the lengths of two vectors in a common metric. The piezoelectric increment measures their relative orientation. Equal diagonal responses can coexist with opposite piezoelectric signs. Joint observations of strain, field and atomic displacement constrain the sign through the mixed derivative. The JARVIS records in Table 2 supply the clamped-ion response, while the internal increment depends on the force constants and mode charges.

### 6.3 Boundary conditions in a response calculation

A vacuum layer changes the volume of a slab calculation without changing the material in the plane. A volume-averaged susceptibility therefore depends on the arbitrary height in Figure 12. A similar distinction enters the electric field of a longitudinal vibration. Its source is fixed by the mode charge. The Green function changes with the periodic dimension and sets the long-wavelength law in Figure 16.

Frequency introduces a second choice of boundary condition. In an insulating crystal, an electronic perturbation can be slow on the electronic scale and fast on the lattice scale. The ions then remain effectively fixed. Allowing the ions to relax adds the mode sum in Section 3.9. At finite optical resolution the argument of the retarded function also has a positive imaginary part. A measurement near zero photon energy can therefore differ from either static derivative.

These distinctions determine which quantities can be compared across experiments. A clamped-ion response, a relaxed static response and a broadened optical value at the first energy point each specify a different experiment. Their relation follows from the force constants, oscillator strengths and boundary conditions of the chosen state.

## 7. Conclusion

E3-miu-GNN couples atomic geometry, charge redistribution and spin order through a common differentiable energy. A bond angle reaches the scalar state through the norms of directional features. Pair alignment can alter the charge distribution while preserving total charge and invariance under global spin reversal. In the four-site calculation the induced electric response of the effective field agreed with the reciprocal spin response of the dipole across all 36 components.

Internal relaxation links mechanical and dielectric measurements through a second common object, the inverse force-constant matrix on the internal subspace. Its diagonal contractions soften the crystal and enhance the static polarizability. Its mixed contraction can pass through zero while both diagonal effects remain finite. The same lattice dynamics supplies the displacement patterns that couple electronic states across the Brillouin zone.

## Code, data and attribution

**Yufeng Zhan and Guohua Hu** developed [E3-miu-GNN](../E3_miu_GNN.py) [14]. The [source index](../kernel/README.md) relates each physical calculation to its implementation. The [research and non-commercial license](../LICENSE) permits qualifying research and sharing. Commercial use requires prior written authorization. The [notice](../NOTICE.md) describes the terms for dependencies and external material.

The [dataset guide](DATASETS.md) gives the physical sources, units and group definitions for Neo. Source collections retain their respective terms. The [calculation protocols](REPRODUCIBILITY.md) link the numerical results to the [measurement programs](assets/scripts/) and [tabulated outputs](assets/generated/). The [figure collection](assets/publication/README.md) provides the diagrams for use in presentations.

## References

1. P. Hohenberg and W. Kohn. [Inhomogeneous Electron Gas](https://doi.org/10.1103/PhysRev.136.B864). *Physical Review* **136**, B864–B871 (1964).
2. W. Kohn and L. J. Sham. [Self-Consistent Equations Including Exchange and Correlation Effects](https://doi.org/10.1103/PhysRev.140.A1133). *Physical Review* **140**, A1133–A1138 (1965).
3. J. P. Perdew and M. Levy. [Physical Content of the Exact Kohn-Sham Orbital Energies: Band Gaps and Derivative Discontinuities](https://doi.org/10.1103/physrevlett.51.1884). *Physical Review Letters* **51**, 1884–1887 (1983).
4. L. J. Sham and M. Schlüter. [Density-Functional Theory of the Energy Gap](https://doi.org/10.1103/physrevlett.51.1888). *Physical Review Letters* **51**, 1888–1891 (1983).
5. G. Onida, L. Reining, and A. Rubio. [Electronic excitations: density-functional versus many-body Green’s-function approaches](https://doi.org/10.1103/revmodphys.74.601). *Reviews of Modern Physics* **74**, 601–659 (2002).
6. S. L. Dudarev et al. [Electron-energy-loss spectra and the structural stability of nickel oxide: An LSDA+U study](https://doi.org/10.1103/physrevb.57.1505). *Physical Review B* **57**, 1505–1509 (1998).
7. S. Batzner et al. [E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials](https://doi.org/10.1038/s41467-022-29939-5). *Nature Communications* **13**, 2453 (2022).
8. I. Batatia et al. [MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://proceedings.neurips.cc/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html). *Advances in Neural Information Processing Systems* **35** (2022).
9. M. Geiger and T. Smidt. [e3nn: Euclidean Neural Networks](https://arxiv.org/abs/2207.09453). Preprint, arXiv 2207.09453 (2022).
10. A. K. Rappé and W. A. Goddard III. [Charge equilibration for molecular dynamics simulations](https://doi.org/10.1021/j100161a070). *The Journal of Physical Chemistry* **95**, 3358–3363 (1991).
11. A. Gao and R. C. Remsing. [Self-consistent determination of long-range electrostatics in neural network potentials](https://doi.org/10.1038/s41467-022-29243-2). *Nature Communications* **13**, 1572 (2022).
12. B. Deng et al. [CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling](https://doi.org/10.1038/s42256-023-00716-3). *Nature Machine Intelligence* **5**, 1031–1041 (2023).
13. T. Yang et al. [Deep Learning Illuminates Spin and Lattice Interaction in Magnetic Materials](https://arxiv.org/abs/2304.09606). Preprint, arXiv 2304.09606 (2023).
14. Y. Zhan and G. Hu. [E3-miu-GNN, Socket-v6](https://github.com/FonaTech/E3-miu-GNN/tree/Advanced-Release). Research software (2026).
15. T. Darden, D. York, and L. Pedersen. [Particle mesh Ewald: An N log(N) method for Ewald sums in large systems](https://doi.org/10.1063/1.464397). *The Journal of Chemical Physics* **98**, 10089–10092 (1993).
16. U. Essmann et al. [A smooth particle mesh Ewald method](https://doi.org/10.1063/1.470117). *The Journal of Chemical Physics* **103**, 8577–8593 (1995).
17. I.-C. Yeh and M. L. Berkowitz. [Ewald summation for systems with slab geometry](https://doi.org/10.1063/1.479595). *The Journal of Chemical Physics* **111**, 3155–3162 (1999).
18. B. T. Thole. [Molecular polarizabilities calculated with a modified dipole interaction](https://doi.org/10.1016/0301-0104(81)85176-2). *Chemical Physics* **59**, 341–350 (1981).
19. E. Caldeweyher et al. [A generally applicable atomic-charge dependent London dispersion correction](https://doi.org/10.1063/1.5090222). *The Journal of Chemical Physics* **150**, 154122 (2019).
20. E. Caldeweyher et al. [Extension and evaluation of the D4 London-dispersion model for periodic systems](https://doi.org/10.1039/d0cp00502a). *Physical Chemistry Chemical Physics* **22**, 8499–8512 (2020).
21. T. Moriya. [Anisotropic Superexchange Interaction and Weak Ferromagnetism](https://doi.org/10.1103/physrev.120.91). *Physical Review* **120**, 91–98 (1960).
22. E. Perez et al. [FiLM: Visual Reasoning with a General Conditioning Layer](https://doi.org/10.1609/aaai.v32i1.11671). *Proceedings of the AAAI Conference on Artificial Intelligence* **32** (2018).
23. R. D. King-Smith and D. Vanderbilt. [Theory of polarization of crystalline solids](https://doi.org/10.1103/physrevb.47.1651). *Physical Review B* **47**, 1651–1654 (1993).
24. X. Gonze and C. Lee. [Dynamical matrices, Born effective charges, dielectric permittivity tensors, and interatomic force constants from density-functional perturbation theory](https://doi.org/10.1103/physrevb.55.10355). *Physical Review B* **55**, 10355–10368 (1997).
25. X. Wu, D. Vanderbilt, and D. R. Hamann. [Systematic treatment of displacements, strains, and electric fields in density-functional perturbation theory](https://doi.org/10.1103/physrevb.72.035105). *Physical Review B* **72**, 035105 (2005).
26. S. Baroni et al. [Phonons and related crystal properties from density-functional perturbation theory](https://doi.org/10.1103/revmodphys.73.515). *Reviews of Modern Physics* **73**, 515–562 (2001).
27. R. Kubo. [Statistical-Mechanical Theory of Irreversible Processes. I. General Theory and Simple Applications to Magnetic and Conduction Problems](https://doi.org/10.1143/JPSJ.12.570). *Journal of the Physical Society of Japan* **12**, 570–586 (1957).
28. P. Cudazzo, I. V. Tokatly, and A. Rubio. [Dielectric screening in two-dimensional insulators: Implications for excitonic and impurity states in graphane](https://doi.org/10.1103/physrevb.84.085406). *Physical Review B* **84**, 085406 (2011).
29. C. Aversa and J. E. Sipe. [Nonlinear optical susceptibilities of semiconductors: Results with a length-gauge analysis](https://doi.org/10.1103/PhysRevB.52.14636). *Physical Review B* **52**, 14636–14645 (1995).
30. D. A. Kleinman. [Nonlinear Dielectric Polarization in Optical Media](https://doi.org/10.1103/PhysRev.126.1977). *Physical Review* **126**, 1977–1979 (1962).
31. J. C. Slater and G. F. Koster. [Simplified LCAO Method for the Periodic Potential Problem](https://doi.org/10.1103/physrev.94.1498). *Physical Review* **94**, 1498–1524 (1954).
32. F. Giustino. [Electron-phonon interactions from first principles](https://doi.org/10.1103/revmodphys.89.015003). *Reviews of Modern Physics* **89**, 015003 (2017).
33. C. Verdi and F. Giustino. [Fröhlich Electron-Phonon Vertex from First Principles](https://doi.org/10.1103/PhysRevLett.115.176401). *Physical Review Letters* **115**, 176401 (2015).
34. K. Choudhary et al. [High-throughput density functional perturbation theory and machine learning predictions of infrared, piezoelectric, and dielectric responses](https://doi.org/10.1038/s41524-020-0337-2). *npj Computational Materials* **6**, 64 (2020).
35. J. Hoja et al. [QM7-X, a comprehensive dataset of quantum-mechanical properties spanning the chemical space of small organic molecules](https://doi.org/10.1038/s41597-021-00812-2). *Scientific Data* **8**, 43 (2021).
36. A. Kabylda et al. [Molecular Simulations with a Pretrained Neural Network and Universal Pairwise Force Fields](https://doi.org/10.1021/jacs.5c09558). *Journal of the American Chemical Society* **147**, 33723–33734 (2025).
37. L. Barroso-Luque et al. [Open Materials 2024 (OMat24) Inorganic Materials Dataset and Models](https://arxiv.org/abs/2410.12771). Preprint, arXiv 2410.12771 (2024).
