# E3-miu-GNN couples local bonding, charge transfer, and spin order in an equivariant graph neural network

**Yufeng Zhan**

Architecture and numerical verification · December 2026

[Article PDF](assets/publication/pdf/E3-miu-GNN-paper.pdf) · [Equation index](FORMULAE.md) · [Experimental protocols](REPRODUCIBILITY.md) · [Source map](SOURCE_MAP.md)

## Abstract

Bond stretching can redistribute charge and change the exchange interaction between neighboring spins. E3-miu-GNN describes these effects with a graph neural network that couples local bonding, charge equilibration, induced polarization, dispersion, and spin interactions through one differentiable energy. Its polar and axial features transform separately under reflections, preserving equivariance under the Euclidean group E(3). Charge and spin correlations then modify the local interactions. Differentiating these updates along with the energy contributions gives consistent forces, dipoles, and effective magnetic fields. The same features parameterize orbital matrix elements and causal optical spectra whose static limit can be matched to the electronic energy curvature.

For ethanol with a 1.80 Å cutoff, a third interaction transmits the relative orientation of the two groups across the carbon–oxygen bond. With a 5 Å cutoff and 600 training epochs, the resulting potential gave mean absolute force errors of 17.67 meV/Å for ethanol and 24.05 meV/Å for malonaldehyde. A MACE potential of similar size gave 15.15 and 20.52 meV/Å on the same test frames. Across 420 held-out QM7-X geometries, E3-miu-GNN gave a smaller error in the isotropic polarizability, while AtomicDielectricMACE better resolved the traceless part. Adding charge feedback to the nickel oxide spin model reduced the force error from 2.38 to 2.30 meV/Å but increased the torque error slightly. Across fourteen crystals, transporting site charge with the ions lowered the mean absolute error in Born tensor components from 0.349 to 0.245 e.

## 1. Physical basis

### 1.1 Electronic states at fixed nuclear geometry

An interatomic potential for a magnetic solid must specify the electronic state that accompanies each displacement. At fixed nuclear coordinates, a change in charge, spin order, or applied field can change the force on the same atom. Even the sign of an exchange force can depend on which magnetic coordinates are free to relax.

For a pair of unit spins at separation $`r`$ and relative angle $`\theta`$, the interaction $`U_{\rm ex}=-J(r)\cos\theta`$ gives a radial force $`F_r=J'(r)\cos\theta`$. The torque conjugate to the angle is $`\tau_\theta=-J(r)\sin\theta`$. The two responses probe the same derivative of the exchange integral.

```math
\frac{\partial F_r}{\partial\theta}
 =-J'(r)\sin\theta
 =\frac{\partial\tau_\theta}{\partial r}.
```

Parallel spins may exert a substantial radial force even though the mixed derivative vanishes. A noncollinear configuration makes its magnitude accessible by either rotating a spin or changing the separation.

The Born–Oppenheimer potential sums the electronic energy and the nuclear repulsion for each nuclear configuration. Density functional theory (DFT) expresses the electronic ground-state energy as a functional of the density [1]. In the Kohn–Sham construction [2], the occupied orbitals of an effective one-electron Hamiltonian determine that density.

```math
\begin{aligned}
\left[-\frac{\hbar^2}{2m_e}\nabla^2+V_{\rm eff}(\mathbf r)\right]\phi_i
 &=\epsilon_i\phi_i,\\
n(\mathbf r)&=\sum_i f_i|\phi_i(\mathbf r)|^2,\\
V_{\rm eff}&=V_{\rm n}+V_{\rm H}
              +\frac{\delta E_{\rm xc}}{\delta n}.
\end{aligned}
```

The occupations $`f_i`$ count the electrons in each orbital according to the spin convention of the calculation. The choice of exchange–correlation functional affects both the self-consistent density and the force derived from it. A local approximation samples the density at each point, while a gradient approximation also resolves its variation around that point. Even when two functionals give nearly identical equilibrium structures, they can predict different curvatures of the energy surface.

Electron addition changes the particle number, whereas a neutral optical excitation redistributes the original electrons among the available states. For an insulator with $`N`$ electrons at fixed nuclear positions, the fundamental gap is

```math
\begin{aligned}
E_g^{\rm fund}
 &=E(N+1)+E(N-1)-2E(N)\\
 &=\epsilon_{\rm c}^{\min}-\epsilon_{\rm v}^{\max}
   +\Delta_{\rm xc}.
\end{aligned}
```

The derivative discontinuity $`\Delta_{\rm xc}`$ in the second line relates the fundamental gap to the exact Kohn–Sham gap [3, 4]. Light at negligible momentum instead connects states at the same wave vector, with an intensity set by the transition matrix element. Electron–hole attraction can move an optically active state below the continuum [5]. An energy model trained on electron addition, a direct transition energy, and an absorption threshold thus receives three distinct constraints.

For localized orbitals, the choice of correlated subspace affects the energy cost of changing magnetic order. In the rotationally invariant DFT+U correction [6], the occupation matrix $`n_{I\sigma}`$ on site $`I`$ enters through

```math
E_{\rm DFT+U}-E_{\rm DFT}
=\frac{U_{\rm eff}}{2}\sum_{I\sigma}
  \mathrm{Tr}\,[n_{I\sigma}(I_d-n_{I\sigma})].
```

Each eigenvalue $`p`$ of the occupation matrix contributes in proportion to $`p(1-p)`$, with $`I_d`$ the identity on that subspace. Changing a projector or the interaction strength can shift two spin configurations of identical composition by different amounts. An elemental reference offset cancels in their difference, leaving this state dependence in the training target.

### 1.2 Related work

Local potentials assign an energy to each atomic neighborhood $`\mathcal N_i`$, with $`z_i`$ the species at its center.

```math
U_{\rm loc}(R)=\sum_i \epsilon_{z_i}(\mathcal N_i).
```

The energy of a bent triatomic molecule distinguishes how different representations encode the angle at fixed bond lengths. PaiNN obtains angular correlations through vector dot products [7]. NequIP couples atomic features to spherical harmonics through equivariant tensor products [8, 9], and Equiformer uses invariant contractions to determine attention weights [10]. Multiplication of pooled neighbor features in MACE introduces correlations among several neighbors within one interaction [11]. Allegro assigns each pair energy a fixed local environment [12], while SevenNet exchanges features and gradients across spatial domains [13].

Charge equilibration allows a change in one part of a molecule to affect a distant bond through the common electrochemical potential [14]. The fourth-generation high-dimensional neural network potential uses learned electronegativities to obtain charges for both local and electrostatic energies [15]. SpookyNet conditions nonlocal interactions on charge and spin [16]. Gao and Remsing iterate the local electric field and the positions of Wannier centers to self-consistency [17]. In the Cartesian atomic cluster expansion, the same environment can supply local energies and the site variables for latent Ewald summation [18, 19].

CHGNet uses local magnetic moments from electronic structure calculations to supervise the atomic representation during pretraining [20]. Explicit spin coordinates also allow the magnetic configuration to change at fixed nuclear geometry. DeepSPIN encodes a moment through an auxiliary displacement [21], while SpinGNN combines environment-dependent exchange with a network of spin correlations [22]. In MagNet, positional and magnetic forces follow by differentiation of one energy in the joint space of positions and moments [23].

Orbital matrix elements transform with the basis on both sides of a bond. DeepH uses local frames [24], while DeepH-E3 and HamGNN incorporate orbital transformation laws into the network [25, 26]. For microscopic spectra, BerkeleyGW couples transitions between quasiparticle states through the Bethe–Salpeter equation [27]. The EPW code separates the macroscopic electric field of a polar vibration before interpolating short-range scattering in a Wannier basis [28].

E3-miu-GNN uses channelwise Cartesian contractions for the directional features and reserves collective solves for charges and induced dipoles. This choice controls which angular correlations reach the energy at each depth and which intermediates a force fit must differentiate. Sections 3.2 and 5.9 connect that choice to a four-atom torsion and to force errors along molecular trajectories.

## 2. Coupling across physical scales

In **E3-miu-GNN** [29], **E3** denotes the Euclidean group in three dimensions and **miu**, pronounced *mu* (μ), means *mixture*. A bond is local to its two endpoints, a redistribution of charge is constrained across the entire structure, and a magnetic moment carries its own orientation. The graph neural network (**GNN**) combines these descriptions by updating each atomic environment in the electric and magnetic state of the structure.

Transferring charge between two sites in a magnetic solid can change their exchange interaction even at fixed separation. The reverse influence enters through the site electronegativities, which depend on the local environment and its magnetic order. The charge and spin variables in Figure 1 thus affect the same set of atomic features.

![Molecules, wires, sheets and crystals feed scalar, vector and tensor features to energy, response and scattering calculations.](assets/proposal/socket-v6-unified-backbone.png)

**Figure 1. A shared atomic representation across periodic dimensions.** Local environments carry scalar, polar, axial, and symmetric traceless features on the same atoms. Charge, potential, and spin correlations modulate successive local updates. The energy determines mechanical and magnetic forces, while electronic and vibrational states enter the scattering amplitude.

Eleven physical modules declare the inputs required for each observable. Solving for charges precedes evaluation of charge-dependent dispersion coefficients, and the optical response uses the same electronic gap and static polarizability throughout a calculation. Polar scattering requires a band basis, dielectric screening, and the effective charge of each vibrating atom. The [dependency graph](ARCHITECTURE.md#execution-by-physical-dependency) sets the order for each requested combination.

The energy contains local, electrostatic, dispersive, and magnetic terms. A rotation of the spins can change both the explicit magnetic energy and the local term through altered atomic features. A frequency-dependent susceptibility has a different role. It describes how the system absorbs or redistributes spectral weight under a perturbation of a given frequency.

## 3. Model and physical observables

### 3.1 Inputs, geometry and transformations

A structure specifies species, positions, lattice vectors, and the periodicity of each lattice direction. The total charge $`Q`$, applied field $`\boldsymbol{\mathcal E}`$, and spins $`\mathbf S_i`$ describe its electronic and magnetic state. A directed bond points from atom $`i`$ to the image of atom $`j`$ translated by $`\mathbf L_{ij}`$.

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
r_{ij}=\|\mathbf d_{ij}\|,\qquad
\mathbf u_{ij}=\mathbf d_{ij}/r_{ij}.
```

A common translation leaves the bond vector unchanged, including when the two atoms lie in different periodic images. An element of $`E(3)=\mathbb R^3\rtimes O(3)`$ combines this translation $`\mathbf t`$ with an orthogonal transformation $`R`$. The electric field follows a polar vector under $`R`$, whereas the axial spin acquires an additional sign under reflection.

```math
\begin{aligned}
\mathbf r_i'&=R\mathbf r_i+\mathbf t,\qquad
  \mathbf L_{ij}'=R\mathbf L_{ij},\\
\boldsymbol{\mathcal E}'&=R\boldsymbol{\mathcal E},\qquad
  \mathbf S_i'=\det(R)R\mathbf S_i.
\end{aligned}
```

Spatial inversion reverses a displacement and preserves a spin, while time reversal reverses the spin and preserves the displacement. Separating polar and axial features gives the local core its reflection law. A separate choice of spin invariants enforces the energy symmetry under simultaneous reversal of all moments at zero magnetic field.

Let $`A_p`$ contain the $`d`$ linearly independent lattice rows that generate the periodic translations. For $`d\geq 1`$, the Gram matrix of these rows determines the periodic measure $`M_d`$ and the orthogonal projector $`P`$,

```math
M_d=\sqrt{\det(A_pA_p^{\mathsf T})},\qquad
P=A_p^{\mathsf T}(A_pA_p^{\mathsf T})^{-1}A_p.
```

The measure is the repeat length of a wire, the cell area of a sheet, or the volume of a bulk cell. Extending a nonperiodic lattice vector into the vacuum leaves the measure and the periodic projector unchanged. An isolated molecule has no periodic directions, so its dipole moment and polarizability refer to the entire molecule.

### 3.2 Angular channels and local energy

The species encoder initializes scalar features and sets all directional features to zero. An alternative continuous encoder uses the group, period, electronegativity, radius, ionization energy, electron affinity, a valence descriptor, and atomic mass. Perturbing those descriptors during training allows nearby elemental environments to share information.

A radial network maps Gaussian or spherical Bessel basis functions to the coefficients of the directional contractions. The default envelope multiplies each edge contribution by a polynomial in the reduced bond length $`x=r/r_c`$,

```math
f_c(x)=
\begin{cases}
(1-x)^3(1+3x+6x^2)&0\leq x\lt 1,\\
0&x\geq1 .
\end{cases}
```

The value, slope, and curvature vanish at the cutoff. The cosine envelope $`[1+\cos(\pi x)]/2`$ available for older potentials has a finite second derivative on the inner side. A force constant near the boundary can distinguish the two envelopes even when their forces are continuous.

Each site carries an even scalar $`s`$, a polar vector $`v`$, an axial vector $`a`$, and a symmetric traceless tensor $`T`$. The labels $`0e,1o,1e,2e`$ specify the angular momentum and inversion parity of these four representations in order. In a real orthonormal Cartesian basis, trace removal leaves five independent components of $`T`$ and seven of the optional odd rank-three tensor ($`3o`$).

With the channel index suppressed and $`u=\mathbf u_{ij}`$, representative messages at angular order two take the form

```math
\begin{aligned}
m_{ij}^{s}&=w_1s_j+w_2v_j\cdot u+w_3 T_j:(u\otimes u),\\
m_{ij}^{v}&=w_4v_j+w_5s_j u+w_6 T_j u+w_7 a_j\times u,\\
m_{ij}^{a}&=w_8a_j+w_9v_j\times u .
\end{aligned}
```

Every coefficient $`w_k`$ includes the radial envelope, so the directional terms vanish at the same range as the scalar message. The identity $`(Rv)\times(Ru)=\det(R)R(v\times u)`$ assigns the last term to the axial channel even under an improper rotation. The rank-two message transports the existing tensor and adds the symmetric traceless parts of $`u\otimes u`$ and $`v_j\otimes u`$. The receiving atom normalizes the sum by a continuous measure of local coordination.

```math
n_i=\sum_j f_c(r_{ij}/r_c),\qquad
\bar m_i=\frac{\sum_j m_{ij}}{\sqrt{1+n_i^2}}.
```

The contribution of a receding neighbor to both sums vanishes smoothly as the bond approaches the cutoff. The update network combines the previous scalar, the aggregated scalar, and the squared norms of the incoming site tensors. A gate scales each directional channel, and the cross product of two independently learned polar mixtures supplies an additional axial feature.

The timing of these contractions determines which angular correlations can enter a local energy. Starting with scalar atomic features, the first interaction generates polar vectors along the bonds. Their cross products can populate the axial channels in the second interaction. Since the scalar update takes norms of its inputs, the squared axial norm first affects the scalar features in the third interaction. A third message can couple the two bond planes on opposite sides of a four-site chain.

For $`C`$ copies of one directional representation, a channelwise transfer uses $`C`$ radial coefficients per edge and contraction. A dense transfer between the same input and output multiplicities uses $`C^2`$. Node networks still mix scalar features, so the savings occur specifically in edge-dependent tensors retained for differentiation. The angular cutoff fixes the rank of those tensors, while interaction depth controls the number of paths through which neighboring bonds can correlate.

The short-range energy of structure $`g`$ with reference convention $`s`$ combines elemental offsets, an atomic readout, and optional correlations $`p_i`$ of pooled radial moments.

```math
U_{\rm short}=\sum_{i\in g}\left[b_{z_i}+\Delta b_{s,z_i}
+f_\theta\!\left(s_i+W_q(Q_g/N_g,1)^{\mathsf T}\right)+p_i\right].
```

The optional projection $`W_q`$ conditions each atomic energy on the charge per atom $`Q_g/N_g`$, which stays constant under joint replication of the cell and its charge. The collective electric calculation determines how individual site charges depart from this mean in response to their chemical environments.

### 3.3 Electric-field response

A field at fixed nuclei can act directly on permanent dipoles, induce additional moments, and transfer charge between sites. The same charges set the electric fields driving mutual induction and can modify the local interaction at the next update (Figure 2).

![The atomic graph, charge equilibrium and spin interactions contribute to one energy. A separate path returns local electric and magnetic information to the graph.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Figure 2. Electric and magnetic contributions to a common energy.** Charge equilibration (QEq) fixes the sum of the atomic charges. Exchange and the optional Dzyaloshinskii–Moriya interaction (DMI) couple neighboring spins, while anisotropy acts on individual sites. Feature-wise linear modulation (FiLM) transfers invariant electric and magnetic quantities to the local network. Differentiating the resulting energy gives forces, effective magnetic fields, and force constants.

On a smooth insulating branch, the electric perturbation $`-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E}`$ gives the expansion at fixed nuclei

```math
\begin{aligned}
U(\boldsymbol{\mathcal E})={}&U_0-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E}\\
 &-\frac{c_\alpha}{2}
  \boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E}
  +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

For a polarizability volume in Å³ and field in V Å⁻¹, the factor $`c_\alpha=0.0694461542`$ eV/Å³ (V Å⁻¹)⁻² converts the quadratic term to eV. The corresponding Coulomb constant is $`k_e=14.3996455`$ eV Å/e². Integrating the induced moment over the applied field supplies the factor of one half. The negative gradient of this expansion gives the force on nucleus $`i`$,

```math
\begin{aligned}
\mathbf F_i={}&-\nabla_i U_0+
   (\partial_{\mathbf r_i}\boldsymbol\mu_0)^{\mathsf T}\boldsymbol{\mathcal E}\\
 &+\tfrac12 c_\alpha\nabla_i
      (\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E})
      +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

The coefficient of the field in the force is the transpose of the dipole derivative. This permits two independent numerical measurements of a Born effective charge, one by mechanical displacement and the other by electric perturbation.

The local response model combines polar features through scalar gates to form permanent dipoles. For each site, an isotropic coefficient $`a_i>0`$ and a traceless tensor $`B_i`$ determine its direct polarizability.

```math
\alpha_i=a_i I+
  \frac{0.85a_i B_i}{0.85a_i+\sqrt{\|B_i\|_{\rm F}^2+10^{-12}}}.
```

The spectral norm of the anisotropic part is bounded by $`0.85a_i`$, so each principal response retains at least 15% of the isotropic value. Mutual induction and charge relaxation modify the response of the whole structure.

### 3.4 Charge equilibration, polarization, and dispersion

#### Stationarity under a charge constraint

For a given atomic state, the site electronegativities $`\chi_i`$, chemical hardnesses $`\eta_i`$, and Coulomb kernel $`K`$ define a quadratic charge energy. The rows of $`D`$ contain the field-coupled coordinates specified in Section 3.8.

```math
\begin{aligned}
U_q&=\tfrac12 q^{\mathsf T}Aq+b^{\mathsf T}q,
&\mathbf 1^{\mathsf T}q&=Q,\\
A&=K+\operatorname{diag}(\eta)+\delta I,
&b&=\chi-D\boldsymbol{\mathcal E}.
\end{aligned}
```

An orthonormal basis $`B`$ of neutral fluctuations separates the conserved charge from the collective modes of charge transfer. In coordinates $`q=(Q/N)\mathbf1+Bz`$, the projected curvature $`A_N=B^{\mathsf T}AB`$ controls the response to changes in both site energies and interactions,

```math
A_N z=-B^{\mathsf T}(Aq_0+b), \qquad q_0=(Q/N)\mathbf1 .
```

The columns of $`B`$ are Helmert contrasts, each of which redistributes charge among sites while preserving the total. Differentiating the reduced equations at constant $`Q`$ gives the charge response and the differential of the constrained energy minimum,

```math
\begin{aligned}
dq&=-BA_N^{-1}B^{\mathsf T}[(dA)q+db],\\
dU_q^*&=q^{\mathsf T}db+\tfrac12 q^{\mathsf T}(dA)q .
\end{aligned}
```

Charge equilibration makes the energy gradient uniform in charge space, so its contraction with a neutral displacement $`dq`$ vanishes. Induction, dispersion, and successive feature updates depend on the equilibrated charges and retain their charge derivatives. At fixed site coefficients, the charge-transfer contribution to the polarizability volume is $`D^{\mathsf T}BA_N^{-1}B^{\mathsf T}D/c_\alpha`$.

The numerical factorization uses $`A_N+\epsilon I`$ with $`\epsilon=\max(10^{-10},10\epsilon_{\rm mach})`$ in eV/e², while the reported energy retains the original curvature $`A`$. Substitution of the computed solution into the unregularized equation leaves the projected residual $`-\epsilon z`$. Its contraction with the charge displacement contributes $`-\epsilon z^{\mathsf T}dz`$ to the differential of the reported energy.

The electrostatic potential also enters the atomic features. Adding $`c\mathbf1\mathbf1^{\mathsf T}`$ to the kernel preserves the charge minimum at fixed features but shifts every site potential by $`cQ`$. Its contribution $`cQ^2/2`$ to the energy has a strain derivative whenever the chosen reference depends on the cell. In a charged system the potential convention must therefore be shared across all feedback passes.

#### Curvature and replication

The stability correction acts on the curvature accessible to charge transfer at fixed total charge. Since a Gaussian Coulomb kernel is positive semidefinite on that subspace, the site hardnesses alone give a lower bound. For $`N>1`$ a smooth form of this bound is

```math
\ell_q=-\tau_q\log\!\left[
\frac{D_{\max}}{N}\sum_i e^{-\eta_i/\tau_q}\right],
\qquad \tau_q=10^{-5}\ \mathrm{eV}/e^2,\quad D_{\max}=2^{24}.
```

The bound lies within $`\tau_q\log D_{\max}\simeq1.664\times10^{-4}`$ eV/e² of the minimum chemical hardness for any allowed number of sites. The default hardness floor of 0.25 eV/e² leaves the stability shift exactly zero at the 0.10 eV/e² target.

Other kernels can have a large positive eigenvalue even when the smallest eigenvalue is near the stability threshold. For the direct pair and point-charge kernels, $`M=B^{\mathsf T}[K+\operatorname{diag}(\eta)]B`$ is the neutral curvature before stabilization. The same bound applies to the symmetric matrix of the damped dipoles. On the $`d`$ active coordinates, define $`m=\operatorname{tr}M/d`$ and $`C=M-mI`$. A normalized trace controls the lower spectral edge without counting copies of the same mode as additional curvature. In the numerical units of the matrix, use $`p=2^{24}`$ and target curvature $`f`$.

```math
\begin{aligned}
R^{16}&=\frac{D_{\max}}d\operatorname{tr}\big[(C^2+10^{-8} I)^8\big],\\
S&=R+p(10^{-8}+0.002|f|),\qquad X=I-C/S,\\
\ell&=m-S\left[\left(\frac{D_{\max}}d\operatorname{tr}X^p\right)^{1/p}-1\right].
\end{aligned}
```

The first trace majorizes $`\lVert C\rVert_2^{16}`$ because $`D_{\max}\ge d`$. The largest eigenvalue of $`X`$ thus corresponds to the lowest eigenvalue of $`M`$, and the second normalized moment bounds it from above. Repeated squaring evaluates the moment without choosing a basis inside a degenerate eigenspace. For independent replicas the total trace and the number of active coordinates grow in the same proportion, leaving both normalized traces unchanged. An interacting supercell can alter the spectrum because it admits additional modes of charge or dipole order.

Let $`g=f-\ell`$ be the difference between the requested floor and the bound on the lowest curvature. With transition width $`w=10^{-3}`$ and reduced coordinate $`t=(1+g/w)/2`$, the diagonal shift is

```math
\delta(g)=
\begin{cases}
0,&g\leq-w,\\
wt^4(5-6t+2t^2),&-w<g<w,\\
g,&g\geq w .
\end{cases}
```

The interpolation matches the value and the first three derivatives of each adjoining branch at the transition endpoints. Its contribution $`\tfrac12\lVert q\rVert^2d\delta`$ to the energy differential vanishes wherever the shift is inactive. In the transition region, retaining this derivative makes the force consistent with the geometry dependence of the reported energy.

#### Boundary conditions and image sums

The local graph determines the coefficients in the charge functional, while the Green function sets the range of the electrostatic interaction. A common electrochemical potential couples the sites even at separations where their pair interaction becomes small. For two isolated Gaussian charges with widths $`s_i,s_j`$, the interaction kernel is

```math
K_{ij}=k_e\frac{\mathrm{erf}[r_{ij}/\sqrt{2(s_i^2+s_j^2)}]}{r_{ij}},
\qquad
K_{ii}=\frac{k_e}{\sqrt{\pi}s_i}.
```

The diagonal term is the finite electrostatic cost of charging one Gaussian site. In three periodic dimensions, the Fourier transform of the same density gives the reciprocal-space energy in a volume $`V`$.

```math
\begin{aligned}
\rho(\mathbf G)&=\sum_j q_j e^{-s_j^2G^2/2}e^{i\mathbf G\cdot\mathbf r_j},\\
U_{\rm Coul}&=\frac{2\pi k_e}{V}
  \sum_{\mathbf G\ne0}\frac{w_G^2|\rho(\mathbf G)|^2}{G^2}.
\end{aligned}
```

The window $`w_G=(1-x)^3(1+3x+6x^2)`$ tapers the charge amplitudes as cell deformation moves a reciprocal vector through the cutoff. For $`G`$ in Å⁻¹ the argument $`x=(G^2-6^2)/(6.5^2-6^2)`$ is clipped to the unit interval. Each amplitude carries one factor of $`w_G`$, giving its square in the electrostatic energy.

Removing the uniform Fourier mode fixes the potential reference and introduces the neutralizing background for a charged cell. For point charges, an auxiliary Gaussian of width $`\sigma`$ separates the short-range real-space sum from the reciprocal sum. For $`\mathbf d_{ij\mathbf R}=\mathbf r_j+\mathbf R-\mathbf r_i`$ and $`d=|\mathbf d_{ij\mathbf R}|`$, the resulting matrix is

```math
\begin{aligned}
\frac{K_{ij}}{k_e}
&=\sum_{\mathbf R}'\frac{\operatorname{erfc}\!\left[d/(\sqrt{2}\sigma)\right]}{d}
-\sqrt{\frac{2}{\pi}}\frac{\delta_{ij}}{\sigma}
-\frac{2\pi\sigma^2}{V}\\
&\quad+\frac{4\pi}{V}\sum_{\mathbf G\ne0}
\frac{e^{-\sigma^2G^2/2}}{G^2}
\cos[\mathbf G\cdot(\mathbf r_j-\mathbf r_i)] .
\end{aligned}
```

The prime removes only the coincident self term. All translations within $`9\sigma`$ enter the real-space sum, including nonzero translations of the same atom and multiple images at equal distance. Both the Gaussian and point-charge calculations assemble a dense matrix for the constrained solve.

A wire has discrete Fourier modes along its axis, while the transverse separation remains a continuous coordinate. Changing the reference length of the uniform mode adds a constant to the pair kernel that cancels for a neutral cell. For a slab separated by vacuum, the Yeh–Berkowitz correction [30] removes the macroscopic interaction between repeated normal dipoles. With $`z`$ the normal coordinates of a neutral sheet, the correction takes the form

```math
\Delta U_{\rm slab}=\frac{2\pi k_e}{V}(z^{\mathsf T}q)^2,\qquad
\Delta K=\frac{4\pi k_e}{V}zz^{\mathsf T}.
```

On the charge-neutral subspace the correction has rank one. For a [charged slab](PHYSICS.md#slab-correction), the uniform compensating background also couples to the second moment of the normal charge distribution. An alternative [mixed-boundary Green function](PHYSICS.md#gaussian-charges-with-open-transverse-directions) uses discrete modes along the physical lattice and open directions elsewhere. The area normalization in Section 3.1 alone places no constraint on the interaction between periodic images.

#### Permanent and induced moments

With induction enabled, the driving field includes the external field, the field of the reference charges, and the field of the permanent dipoles. Thole damping [31] weakens the direct dipole interaction when the separation becomes comparable to the size of a polarizable site. For polarizability volumes $`v_i,v_j`$, the dimensionless variable $`x=a r_{ij}^3/\sqrt{v_i v_j}`$ sets the two damping functions.

```math
\begin{aligned}
f_3&=1-e^{-x},\qquad f_5=1-(1+x)e^{-x},\\
T_{ij}&=\frac{k_e}{r_{ij}^3}
 \left(3f_5\mathbf u_{ij}\mathbf u_{ij}^{\mathsf T}-f_3I\right).
\end{aligned}
```

Near contact the linear onset of $`f_3`$ in $`x`$ cancels the inverse cubic singularity of the isotropic term. The quadratic onset of $`f_5`$ leaves a directional contribution that vanishes as the cube of the separation. In the mixed-boundary Gaussian model the charge field $`E_q`$ uses a charge width at the source and a dipole width at the probe. The tensor $`T`$ uses two dipole widths and excludes the isolated self interaction. The [boundary condition](PHYSICS.md#gaussian-charges-with-open-transverse-directions) selects this treatment separately from the choice of charge density in an ordinary periodic lattice sum.

Let $`p^0`$ be the permanent moments and $`E`$ the applied field repeated at every site. Factoring the block-diagonal direct polarizability in field units as $`LL^{\mathsf T}`$ gives the induced moments $`p=Lx`$. With the permanent interactions included, the stationary equations and response energy read

```math
\begin{aligned}
b_p&=E+E_q+Tp^0,\qquad p=Lx,\\
[(1+\delta_p)I-L^{\mathsf T}TL]x&=L^{\mathsf T}b_p,\\
U_{\rm resp}
&=-(p^0)^{\mathsf T}(E+E_q)-\tfrac12(p^0)^{\mathsf T}Tp^0
-\tfrac12p^{\mathsf T}b_p .
\end{aligned}
```

The pair energy of the permanent dipoles carries a factor of one half because each pair occurs twice. For induced dipoles the factor follows from minimization of a quadratic functional. The scaled Gaussian self interaction is bounded above by 0.8, leaving a curvature of at least 0.2. For direct Thole interactions the normalized spectral bound sets a dimensionless curvature floor of 0.05.

#### Molecular and periodic dispersion

The D4 dispersion model interpolates reference polarizabilities according to the coordination and charge of each atom [32, 33]. Integrating products of these polarizabilities along the imaginary frequency axis gives the pair coefficients. In a periodic structure the sum of damped pair interactions is

```math
U_{\rm D4}^{(2)}
=-\tfrac12\sum_{ij\mathbf R}' w(r)
 \sum_{n\in\{6,8\}}
 \frac{s_n C_n^{ij}}{r^n+(a_1 R_0^{ij}+a_2)^n}.
```

The Becke–Johnson damping length depends on the ratio of dispersion coefficients through $`R_0^{ij}=\sqrt{C_8^{ij}/C_6^{ij}}`$. Each separation includes the lattice translation indicated in the sum, whose prime omits the coincident self pair. In periodic systems, neighbors within 16 bohr determine the coordination numbers, while pairs within 15 Å contribute to the energy. A quintic switch brings the pair energy and its first two derivatives to zero at the cutoff. Molecular D4 also includes a three-body contribution.

With zero-field conditioning, induction and dispersion use the reference charges obtained after the last feature update. The terminal charge functional equilibrates in the applied field, and induction receives the same field explicitly. This convention separates the charge distribution defining the dispersion coefficients from the charge response to a probe.

### 3.5 Orbital mixing as an electronic observable

The change in a wavefunction can be first order in a perturbation that alters its eigenvalue only at second order. For two orthogonal orbitals separated by $`\Delta>0`$ and coupled by a real matrix element $`t`$,

```math
H(t)=\begin{pmatrix}-\Delta/2&t\\t&\Delta/2\end{pmatrix},
\qquad
\epsilon_+-\epsilon_-=\sqrt{\Delta^2+4t^2}.
```

Weak coupling increases the level spacing by $`2t^2/\Delta`$, while the mixing amplitude is $`|t|/\Delta`$ to leading order. An eigenvalue loss can therefore give little weight to orbital mixing that strongly affects a transition dipole. The real-space model in Section 3.11 retains the site, orbital, and lattice indices of the matrix elements. Their transformation law specifies how to compare calculations performed in different frames.

### 3.6 Magnetic order and time reversal

The magnetic energy combines isotropic exchange and optional antisymmetric exchange on bonds with an anisotropy energy at individual sites [34]. Each translated pair appears once in the bond set $`\mathcal B`$, with a fixed orientation for its antisymmetric coefficient.

```math
\begin{aligned}
U_{\rm spin}={}&-\sum_{ij\in\mathcal B}J_{ij}\mathbf S_i\cdot\mathbf S_j
   +\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
 &+\sum_{ij\in\mathcal B}\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j).
\end{aligned}
```

A positive $`J_{ij}`$ favors parallel spins. Scalar bond features, radial functions, and polar feature norms determine the exchange coefficient, while the site tensor $`D_i`$ is symmetric and traceless. Reversal of the ordered bond changes the sign of $`\mathbf S_i\times\mathbf S_j`$ and requires the same change in $`\mathbf D_{ij}`$.

Let $`p_{ih}`$ and $`q_{ih}`$ denote two independent polar mixtures in channel $`h`$, distinct from the site charges. With a symmetric scalar gate $`g_{ijh}`$, cutoff $`w_{ij}`$, and learned coefficients $`b_h`$, the axial interaction is

```math
\begin{aligned}
\mathbf A_{ij}&=\sum_h g_{ijh}(a_{ih}-a_{jh}),\\
\mathbf B_{ij}&=\frac1{2C}\sum_h
 (p_{ih}\times q_{jh}-p_{jh}\times q_{ih}),\\
\mathbf P_{ij}&=\sum_h b_h(v_{ih}+v_{jh}),\\
\mathbf D_{ij}&=w_{ij}\left(\mathbf A_{ij}+\mathbf B_{ij}
 +\mathbf P_{ij}\times\mathbf u_{ij}\right).
\end{aligned}
```

For sites related by translation in the full electric and magnetic environment, the site features coincide and the first two contributions cancel. A polar interface can sustain the third term [35, 36]. For a shared polar axis along $`z`$ and a bond along $`x`$, the allowed coefficient points along $`y`$. Reversing either direction reverses this coefficient, whereas inversion symmetry at the bond midpoint forces it to vanish. Parallel spins have zero cross product and hence zero antisymmetric exchange energy even when the coefficient is finite.

A simultaneous reversal of the spins preserves their dot product, their vector chirality, and each quadratic anisotropy energy. The effective field reverses with the spins, leaving the torque $`\mathbf S_i\times\mathbf H_i^{\rm eff}`$ unchanged. For a spin of fixed length, only the transverse component of this field generates angular motion.

### 3.7 Cross-granularity feedback

Feature-wise linear modulation [37] controls the dependence of each local update on collective electric and magnetic coordinates. Denote the sum of cutoff weights by $`m_i=\sum_j f_c(r_{ij}/r_c)`$ and the mixed charge and potential by $`\bar q_i`$ and $`\bar\phi_i`$. Define $`b_c(x)=x/\sqrt{1+(x/c)^2}`$. On sites where both interactions are active, the descriptor contains a charge, potential, spin magnitude, and local alignment.

```math
\begin{aligned}
a_i&=\frac{\sum_j f_c(r_{ij}/r_c)\mathbf S_i\cdot\mathbf S_j}
              {\sqrt{1+m_i^2}},\\
\xi_i&=\left(\tanh\bar q_i,\tanh(\bar\phi_i/10),
  b_4(\|\mathbf S_i\|^2),b_4(a_i)\right).
\end{aligned}
```

A relative rotation of two moments changes their alignment even when the lengths of both moments remain fixed. After independent masks select the active electric and magnetic inputs, an affine map supplies $`g_s,h_s,g_T`$ for each interaction.

```math
\begin{aligned}
s'&=(1+0.25\tanh g_s)\odot s+b_5(h_s),\\
X'&=(1+0.25\tanh g_T)\odot X.
\end{aligned}
```

The gain lies between 0.75 and 1.25 and acts identically on all angular components of a directional channel $`X`$. A common multiplier commutes with rotations and reflections because it preserves the relative components of the tensor. Only the scalar channel admits a direction-independent additive shift.

Starting from the charge solution $`q^{(0)}`$ on the initial features, the first update produces new site coefficients and a second charge distribution $`q^{(1)}`$. The next update uses $`(q^{(0)}+q^{(1)})/2`$ and the analogous mean potential. Comparing the final state $`q^{(2)}`$ with this mixed input measures the change over the last update. Each charge solve minimizes a quadratic at its own fixed features, while the total energy gradient follows the entire sequence.

### 3.8 Energy assembly and derivative observables

Separating the local charging cost and external work from the pair interaction gives the energy

```math
U=U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}
 +U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
```

The charge functional contains the work of the external field on the equilibrated site populations. The remaining field work on permanent moments enters $`U_{\rm resp}`$ together with the induction energy. Differentiating the sum gives the forces, effective magnetic fields, and electric dipole of the coupled system,

```math
\mathbf F_i=-\nabla_{\mathbf r_i}U,\qquad
\mathbf H_i^{\rm eff}=-\nabla_{\mathbf S_i}U,\qquad
\boldsymbol\mu=-\nabla_{\boldsymbol{\mathcal E}}U .
```

A spin rotation changes both the explicit exchange energy and the local bonding energy through the spin alignment. Both contributions enter the effective field, including the dependence of the local features on the electric state. Wherever the total energy is twice continuously differentiable, the mixed responses satisfy

```math
\begin{aligned}
\partial_{S_{jb}}F_{ia}&=\partial_{r_{ia}}H^{\rm eff}_{jb},\\
\partial_{\mathcal E_b}F_{ia}&=\partial_{r_{ia}}\mu_b,\\
\partial_{\mathcal E_b}H^{\rm eff}_{ia}&=\partial_{S_{ia}}\mu_b .
\end{aligned}
```

The first identity relates the force induced by a spin rotation to the change in magnetic field under displacement. The last connects the electric control of this field to the spin dependence of the dipole. Independent perturbations in Section 5.2 test both derivative paths.

For an isolated cluster a simultaneous rotation of positions, spins, and applied field leaves the energy unchanged. Its first variation gives the torque balance

```math
\sum_i\mathbf r_i\times\mathbf F_i+
\sum_i\mathbf S_i\times\mathbf H_i^{\rm eff}
+\boldsymbol{\mathcal E}\times\boldsymbol\mu=0.
```

Holding the field fixed in the laboratory leaves a torque $`\boldsymbol\mu\times\boldsymbol{\mathcal E}`$ on the specimen.

#### Strain, polarization, and spin stress

A common deformation acts on the atomic positions, cell rows, and translations of periodic neighbors. Dividing the symmetric energy derivative by $`M_d`$ gives tensile-positive stress per unit length, area, or volume. The corresponding units are eV/Å for a wire, N/m for a sheet, and eV/Å³ for bulk. In two dimensions a derivative of 1 eV/Å² gives an in-plane stress of 16.02176634 N/m.

In a periodic insulator, a change in polarization follows a continuous branch [38, 39]. For a cell matrix $`H`$ with lattice vectors as rows, the charge model specifies each site representative by a fractional origin $`o_i`$.

```math
\begin{aligned}
\mathbf u_i&=\mathbf r_i-H^{\mathsf T}o_i,\qquad
 D_i=\mathbf u_i-\frac1N\sum_j\mathbf u_j,\\
\boldsymbol\mu_q&=D^{\mathsf T}q
=\sum_i(q_i-Q/N)\mathbf u_i .
\end{aligned}
```

Wrapping a position by $`H^{\mathsf T}n_i`$ and shifting its origin by the same integer vector $`n_i`$ preserves $`\mathbf u_i`$. In a supercell $`H'=UH`$, the origin of a copy translated by $`H^{\mathsf T}t`$ is $`U^{-\mathsf T}(o_i+t)`$. This transformation assigns every equivalent copy the same displacement from its own reference point. For a charged repeat unit the centering removes the uniform share of the net charge from the internal moment.

Without supplied origins, $`D_i=(I-P)(\mathbf r_i-\mathbf r_c)`$ retains only open directions. Under this convention the charge moment has two transverse components in a wire, one normal component in a sheet, and none in bulk. Local atomic dipoles retain all Cartesian components. The same coordinates enter the field work and the charge equilibrium, so the mixed derivatives use a single electric perturbation.

A scale $`s`$ maps the input $`\mathbf f`$ to the physical field $`\boldsymbol{\mathcal E}=s\mathbf f`$. In the bulk the input-field dipole, Born effective charge, and clamped-ion moment derivative satisfy

```math
\begin{aligned}
\mu_{f,a}&=-\partial_{f_a}U=s\mu_a,\\
Z^{(f)}_{i,ab}
&=\partial_{r_{ib}}\mu_{f,a}
=\partial_{f_a}F_{ib}=sZ^*_{i,ab},\\
e^{(f)}_{a,bc}
&=\frac{C_e}{V_0}\operatorname{sym}_{bc}\partial_{\varepsilon_{bc}}\mu_{f,a}
=-C_e\,\partial_{f_a}\sigma_{bc}.
\end{aligned}
```

Here $`C_e=16.02176634`$ converts e/Å² to C/m², and $`V_0`$ is the reference volume. The field derivative of tensile stress has the opposite sign to the strain derivative of the dipole. The returned moment derivative contains affine transport. For a specified continuous insulating branch, conversion to a proper zero-field current response [40] removes that transport.

```math
e^{\rm proper}_{a,bc}=\frac{e^{(f)}_{a,bc}}{s}
-\tfrac12(\delta_{ab}\mathcal P_c+\delta_{ac}\mathcal P_b),
\qquad \boldsymbol{\mathcal P}=C_e\boldsymbol\mu/V_0 .
```

Magnetoelastic stress is the difference between the tensile stresses of two spin states at identical geometry. Reevaluating charge transfer and feature modulation at both spin configurations includes the resulting change in bonding.

### 3.9 Elasticity, internal relaxation and static susceptibility

In a polar crystal both strain and electric field can displace the ions along the same normal mode. The force constants that resist this displacement connect the elastic, dielectric, and piezoelectric responses of the relaxed lattice [41, 42]. In an orthonormal Mandel basis let $`\eta`$ denote strain, $`u`$ the internal displacement, and $`K`$ its Hessian. With $`\Lambda=U_{u\eta}`$ and $`Z=\partial\boldsymbol\mu/\partial u`$, the internal energy near a stationary state is

```math
U_{\rm int}=\tfrac12 u^{\mathsf T}Ku
 +u^{\mathsf T}\Lambda\eta-\boldsymbol{\mathcal E}^{\mathsf T}Zu .
```

Projecting out rigid translations and any rotations compatible with the boundary conditions leaves the space of internal distortions. At a stable minimum its compliance $`K^+`$ gives

```math
\begin{aligned}
b&=Z^{\mathsf T}\boldsymbol{\mathcal E}-\Lambda\eta,\\
u_{\rm eq}&=K^+ b,\qquad
\Delta U_{\rm rel}=-\tfrac12 b^{\mathsf T}K^+ b .
\end{aligned}
```

The strain and electric derivatives of this relaxed energy are

```math
\begin{aligned}
C_{\rm rel}&=C_{\rm cl}-\Lambda^{\mathsf T}K^+\Lambda/M_d,\\
\alpha_{\rm ion}&=ZK^+Z^{\mathsf T}/c_\alpha,\\
\Delta(\partial_\eta\boldsymbol\mu)&=-ZK^+\Lambda .
\end{aligned}
```

Internal relaxation softens the clamped stiffness and increases the static polarizability at a stable minimum under fixed strain. A mode with a large strain coupling and zero mode charge affects only the mechanical response. A polar mode with finite strain coupling contributes to both diagonal responses and can give either sign of the mixed derivative.

The direct elastic model expands the 21 independent bulk coefficients into two scalar channels, two rank-two channels, and one rank-four harmonic. A contraction over the bond directions supplies the rank-four term when the model assembles the stiffness tensor. This expansion enforces the elastic index symmetries, while the signs of its eigenvalues depend on the fitted coefficients. Projection onto the periodic subspace gives three independent strain coordinates for a sheet and one for a wire. Mandel shear coordinates carry a factor $`\sqrt2`$ to preserve the tensor norm.

The energy-based calculation evaluates the Green-strain Hessian per reference measure and checks the residual force before relaxing internal coordinates. For small cells, an explicit basis resolves the internal modes. A projected conjugate-gradient solve applies $`K^+`$ to each strain load in larger systems using Hessian–vector products. In a free wire the projected subspace also removes rigid rotation of the cross section around the wire axis.

The ionic susceptibility can be read from positive tensor factors or evaluated from the filtered internal compliance. The [mode filter](PHYSICS.md#mode-charges-and-the-optical-limit) agrees with the inverse above the soft-mode window and approaches zero at nonpositive curvature. The lowest curvature and the number of unstable modes distinguish a filtered response from the harmonic response at a stable minimum.

#### Cancellation between polar modes

For one strain and one dipole component, let $`\lambda`$ denote the strain load and $`z`$ the charge vector in the space of internal modes. Multiplication by $`K^{-1/2}`$ gives $`a=K^{-1/2}\lambda`$ and $`b=K^{-1/2}z`$. Their squared lengths determine the diagonal changes, while their signed overlap determines the ionic dipole derivative $`p_{\rm ion}`$.

```math
\begin{aligned}
M_d(C_{\rm cl}-C_{\rm rel})&=a^{\mathsf T}a,\\
c_\alpha\alpha_{\rm ion}&=b^{\mathsf T}b,\\
p_{\rm ion}&=-a^{\mathsf T}b,\\
p_{\rm ion}^2&\leq M_d(C_{\rm cl}-C_{\rm rel})\,
                          c_\alpha\alpha_{\rm ion}.
\end{aligned}
```

One active internal mode saturates the bound whenever both couplings are nonzero. Two modes allow the overlap to vanish with both lengths finite, as illustrated for the harmonic sheet in Figure 3.

![Opposite motions of two sublattices produce a positive elastic softening and polarizability. Two signed contributions to the dipole per unit strain cancel at a particular curvature.](assets/generated/internal-relaxation.png)

**Figure 3. Elastic softening without an ionic piezoelectric increment.** Two internal displacements couple to the same strain and electric field (a). In coordinates weighted by the square roots of the curvatures, the energy contours are circles and the two loads are orthogonal at cancellation (b). Each diagonal response is normalized to its value at that point (c). The signed mode contributions sum to zero (d). Symbols mark projected solutions in c and independent displacement differences in d.

Both strain couplings are 1 eV/Å, while the two mode charges are +1 and −0.5 e. At a fixed transverse curvature of 2 eV/Å², the second mode contributes +0.25 e Å per unit strain. The first mode contributes −0.25 e Å when its curvature reaches 4 eV/Å². At cancellation the cell strain curvature decreases by 0.75 eV and the polarizability increases by 5.40 Å³.

Across [131 positive curvatures](assets/generated/internal-relaxation.json), the largest errors in the dense and iterative solutions were 8.88 × 10⁻¹⁶ eV in the softening and 7.11 × 10⁻¹⁵ Å³ in the ionic response.

### 3.10 Causal linear and nonlinear optical response

With the nuclei clamped, a weak static field measures the curvature of the electronic energy, whereas an oscillating field probes the spectrum of electronic transitions. In an insulator the dispersion relation at zero frequency connects the measured polarizability to absorption across this spectrum [43].

```math
\mathrm{Re}\,\alpha(0)=\frac{2}{\pi}
  \int_0^\infty\frac{\mathrm{Im}\,\alpha(\omega+i0^+)}{\omega}\,d\omega .
```

The frequency variable is expressed in photon-energy units. Two transitions of equal integrated absorption contribute differently to the static polarizability because the integral weights the lower energy more strongly. In Figure 4 the distinction between a bound line and the continuum matters even for a measurement far below the first resonance.

![Retarded continuum poles feed screened absorption, bound excitations and second-harmonic polarization. The static drawing separates electronic and ionic motion.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Figure 4. Electronic screening, bound absorption, and nonlinear polarization.** The independent-particle approximation (IPA) supplies a bare response for local-field screening in a reduced random phase approximation (RPA). A separate optical model couples a bound line to the same excitation threshold used to define binding. Inversion partners cancel in electric-dipole second-harmonic generation. The interband static limit precedes the addition of ionic motion.

#### Continuum edge and retarded response

The electronic prior assigns separate estimates to the indirect gap, the direct transition energy, and the probability of metallic behavior. For a continuum with onset $`E_0`$, the squared threshold varies uniformly between $`\ell=E_0^2`$ and $`h=(E_0+\sigma)^2`$, where $`\sigma=\min(0.35,\max(0.04,0.15E_0))`$ in eV. Averaging over these thresholds at complex energy $`z=\omega+i\eta`$ in the upper half-plane gives

```math
V(z)=\frac{1}{h-\ell}\int_\ell^h\sqrt{z^2-t}\,dt.
```

The retarded square root has positive imaginary part, so that $`V`$ is purely imaginary on the positive real axis below the first threshold. Above this edge the same function governs both the decay of a transition and its dispersive shift. The metallic fraction $`m`$ sets the relative weights of Ohmic and continuum damping in the propagator.

```math
\begin{aligned}
U(z)&=mz+(1-m)V(z),\\
K_p(z)&=\frac{N_p}{B_p-(z/\Omega_p)^2-i \kappa_p U(z)},\\
N_p&=d_p[B_p+\kappa_p\,\mathrm{Im}\,U(0)] .
\end{aligned}
```

For resonance width $`\gamma_p`$, the constant $`B_p=1+(\gamma_p/\Omega_p)^2`$ and the positive coefficient $`\kappa_p`$ set the [resonant damping](OPTICAL_RESPONSE.md#retarded-continuum), while the numerator fixes $`K_p(0)=d_p`$. Dividing the denominator $`D_p`$ by $`z`$ gives a quantity whose imaginary part has a definite sign,

```math
\operatorname{Im}\frac{D_p(z)}z=
-\frac{B_p\operatorname{Im}z}{|z|^2}
-\frac{\operatorname{Im}z}{\Omega_p^2}
-\kappa_p\operatorname{Re}\frac{U(z)}z < 0 .
```

Since each retarded root divided by $`z`$ has positive real part, the denominator cannot vanish in the upper half-plane. Between the two edges, $`\ell<\omega^2<h`$, only thresholds below $`\omega^2`$ contribute to dissipation.

```math
\mathrm{Re}\,V(\omega+i0^+)
 =\frac{2(\omega^2-\ell)^{3/2}}{3(h-\ell)} .
```

The three-halves power follows from integrating a square root over uniformly distributed thresholds in every spatial dimension. In a pure insulator the intrinsic continuum absorbs no light below $`E_0`$. Evaluating the response at a finite distance $`\eta`$ above the real axis broadens the edge and produces a subgap tail.

#### Free carriers and oscillator strength

The positive semidefinite residues $`R_p=L_pL_p^{\mathsf T}`$ determine the directional dependence of the interband response $`A(z)=\sum_p R_p K_p(z)`$. In a metal the projector $`P`$ onto the periodic subspace restricts carrier motion to the conducting directions. The Drude contribution for weight $`W_D`$ and scattering rate $`\gamma_D`$ is

```math
A_D(z)=-\frac{W_D P}{z(z+i\gamma_D)}
=\frac{iW_D P}{\gamma_Dz}-\frac{W_D P}{\gamma_D^2}+O(z).
```

Along each conducting direction the real part of the Drude response remains negative for all positive real energies. The product of energy and the imaginary part approaches $`W_D/\gamma_D`$ as the energy tends to zero. At the singular grid point the implementation stores the regular Laurent coefficient, which drops out when the interband response is evaluated separately.

The optional Thomas–Reiche–Kuhn oscillator constraint bounds the high-energy coefficient $`M_\infty`$ of $`-1/z^2`$ by an all-electron budget $`C`$,

```math
M_\infty=\sum_p N_p\Omega_p^2 R_p+W_D P,\quad
C=\max\left(0,\sum_i Z_i-Q\right)k_e\hbar^2/m_e .
```

Counting electrons by atomic number $`Z_i`$ includes core states, so valence transitions can exhaust only part of the budget in an all-electron description with active core excitations. Separating the trace from the anisotropy gives a rotationally invariant upper bound on the largest principal strength.

```math
\begin{aligned}
B&=(M_\infty+CI)^{256},\qquad b=\operatorname{tr}(B)/3,\\
\Lambda&=\left[b+\sqrt{2/3}\,\lVert B-bI\rVert_F\right]^{1/256}-C,\\
\lambda_{\max}(M_\infty)&\leq\Lambda,\qquad
f=C/\max(C,\Lambda) \quad (C>0).
\end{aligned}
```

The factor $`\sqrt{2/3}`$ follows from the vanishing sum of the three deviations about their mean. The two smaller deviations must balance the largest, so their squared magnitudes sum to at least half its square. This bound enforces $`fM_\infty\preceq CI`$ and allows simultaneous saturation along all three axes for an isotropic tensor. The [numerical multiplier](FORMULAE.md#25-spectral-weight-and-the-electron-count) uses eight trace-normalized squarings, a regularized norm, and a smooth transition near the cap. Static matching alters the spectral moment. The native continuum calculation checks the transformed moment together with the carrier weight, while a reference spectrum contributes the oscillator content of its retained states.

#### Local fields and bound excitation

An induced field $`-D\mathbf p`$ opposes the applied perturbation in a passive channel with $`D\succeq0`$. Solving $`\mathbf p=A(\mathbf E-D\mathbf p)`$ for a common charge vertex gives

```math
A_{\rm scr}=A(I+DA)^{-1}.
```

For a scalar transition of strength $`f`$ and energy $`\Omega`$, the restoring field raises the squared resonance to $`\Omega^2+Df`$. The static response decreases at fixed leading high-frequency coefficient. In a sheet the in-plane electronic polarizability per area also controls the wave vector dependence of electrostatic screening [44].

A bound electron–hole excitation can transfer spectral weight in the opposite direction [5]. The default excitonic model represents a bright line of energy $`E_X`$ and width $`\gamma_X`$ separately from the continuum,

```math
K_X(z)=\frac{d_X(E_X^2+\gamma_X^2)}{E_X^2-(z+i\gamma_X)^2},
\qquad A_X(z)=R_X K_X(z)+\sum_{p>1}R_p^X K_p(z).
```

For a binding energy $`E_b`$ the first unbound threshold lies at $`E_X+E_b`$ whenever the energy floor is inactive. Broadening can move the observed maximum away from both the bound line and the continuum edge. The default phenomenological model allocates the oscillator strength among sixteen poles, independently of the alternative independent-particle description of the same electrons.

In a supplied transition basis the [separable ladder](OPTICAL_RESPONSE.md#a-hamiltonian-for-an-electron-and-a-hole) instead diagonalizes or resolves $`H=T+XDX^{\mathsf T}-gYY^{\mathsf T}`$. The diagonal $`T`$ holds independent transition energies, and $`Y`$ weights the three Cartesian dipole columns of $`X`$ toward the direct edge. The attraction has rank at most three. An eigenvector of $`T`$ orthogonal to the columns of both $`X`$ and $`Y`$ retains its eigenvalue.

#### Matching the static tensor

The interband sum at zero frequency defines the default fixed-ion tensor. In a coupled calculation the energy curvature can supply a target tensor $`B`$, subject to a bounded correction in the residual model. A frequency-independent map $`T`$ transforms all residues together, preserving the energies of their poles. A scalar profile $`h`$ with $`h(0)=1`$ supplies the residual weight in directions absent from the transformed tensor.

```math
A_{\rm match}(z)=T A(z)T^{\mathsf T}
 +h(z)\left[B-TA(0)T^{\mathsf T}\right].
```

For a passive response with a gap, every excitation contributing to the static integral satisfies $`\omega^2\ge E_g^2`$. Weighting the integral by $`\omega^2`$ gives $`E_g^2 A(0)\preceq M_\infty`$, a lower bound on the oscillator strength required at a specified curvature and gap. For the native continuum, the optional oscillator constraint tests the transformed moment together with the unchanged carrier weight. Internal relaxation adds the ionic contribution derived in Section 3.9. The resulting polarizability refers to a whole molecule, a unit length of wire, or a unit area of sheet. In bulk the cell polarizability $`\alpha`$ gives a relative permittivity of $`I+4\pi\alpha/V`$.

#### Second-harmonic generation

Identical incident fields select the part of the electric-dipole susceptibility $`X_{abc}`$ symmetric in $`b,c`$. Inversion reverses the induced dipole but preserves the product of the two fields, forcing the bulk tensor to vanish in a centrosymmetric environment. On a directed bond, a cubic polar moment multiplied by an exchange-odd coefficient is unchanged by relabeling the endpoints.

The frequency model follows a driven anharmonic oscillator [45]. A first-order displacement proportional to $`G(z)`$ produces a quadratic force at twice the frequency, giving an amplitude proportional to $`G(2z)G(z)^2`$. The repeated pump factor arises from two copies of the incident displacement. In the learned response a collective propagator $`J`$ with positive weights $`m_p`$ replaces the intermediate displacement.

```math
\begin{aligned}
J(z)&=\frac{\sum_p m_p K_p(z)/d_p}{\sum_p m_p},
\quad J(0)=1,\\
A_p&=K_p(2z)J(z)^2,\qquad B'_p=K_p(z)J(z)J(2z),\\
W_{{\rm sym},p}&=d_p^2(A_p+2B'_p)/3,\qquad
W_{{\rm mix},p}=d_p(A_p-B'_p).
\end{aligned}
```

Both placements approach $`d_p`$ at zero frequency. The symmetric sector retains weight $`d_p^3`$ and the mixed sector vanishes, giving static Kleinman symmetry [46]. This symmetry-adapted surrogate learns the residues from atomic geometry. In a microscopic length-gauge calculation the phases of interband and intraband matrix elements determine their interference [47]. The [orbital calculation](QUANTUM_BAND_AND_EPC.md#independent-particle-and-nonlinear-response) uses band derivatives to construct a separate optical reference.

### 3.11 Real-space orbitals, Bloch states and collective transitions

An electron and a lattice vibration each carry a crystal momentum, but their translation phases enter different operators. The electronic matrix describes transfer between orbitals, while the vibrational matrix relates a displacement in one cell to a restoring force in another (Figure 5).

![A bond connects orbital lobes, real-space matrices and electronic bands. Displacements of replicated atoms give vibrations that scatter the electronic states.](assets/proposal/quantum-band-epc-supercell.png)

**Figure 5. Bloch states, lattice vibrations, and polar scattering.** Directional bond features determine Hamiltonian and overlap blocks. The corresponding Bloch states enter the transition density. Independent displacements of translated atoms give the force constants and normal modes. A phonon couples electronic states whose wave vectors differ by its momentum modulo a reciprocal vector.

Real Clebsch–Gordan coefficients couple the angular momenta of orbitals at opposite ends of a bond to the local tensor features [48]. Hermiticity relates the two orientations of each translated block $`X`$ of the Hamiltonian $`H`$ or the overlap $`S`$. For integer translations $`\mathbf n`$ and fractional wave vector $`\mathbf k`$, the Bloch sum obeys

```math
\begin{aligned}
X_{ij}(\mathbf n)&=X_{ji}(-\mathbf n)^\dagger,\\
X(\mathbf k)&=\sum_{\mathbf n}X(\mathbf n)e^{2\pi i\mathbf k\cdot\mathbf n},\\
H(\mathbf k)C_n&=\epsilon_n S(\mathbf k)C_n,\qquad C^\dagger S C=I .
\end{aligned}
```

The Bloch sum uses a cell translation. The velocity also depends on the intracell separation between orbital centers, present even for transfer within one cell. Let $`H_a,S_a`$ be the Cartesian wave-vector derivatives including this separation and $`B^a`$ the residual position matrix in the eigenframe.

```math
\begin{aligned}
\hbar v^a_{mn}={}&C_m^\dagger
  [H_a-\tfrac12(\epsilon_m+\epsilon_n)S_a]C_n\\
 &+i(\epsilon_m-\epsilon_n)B^a_{mn}.
\end{aligned}
```

Under a shift of energy origin $`H\mapsto H+\Delta S`$, the additional derivative $`\Delta S_a`$ cancels the change in the mean-energy term. For excitation energy $`T_{cv}=\epsilon_c-\epsilon_v>0`$, the velocity gives the position matrix element $`r^a_{cv}=-i\hbar v^a_{cv}/T_{cv}`$. In a reciprocal insulator the independent-particle reference takes the form

```math
\alpha_{ab}(z)=k_e g\sum_{\mathbf k,cv}w_{\mathbf k}
  \mathrm{Re}[(r^a_{cv})^*r^b_{cv}]
  \frac{2T_{cv}}{T_{cv}^2-z^2}.
```

Here $`g`$ is the spin multiplicity and $`w_{\mathbf k}`$ is the integration weight. A transition with a small dipole can have a negligible contribution even near the lowest direct gap. Contributions summed over complete degenerate manifolds are independent of the basis chosen within them.

An induced Hartree field mixes the transitions. For diagonal excitation energies $`\Delta`$ and a real symmetric interaction $`K`$, elimination of the current amplitudes with the independent current metric gives the squared-energy matrix

```math
D_{\rm el}=\Delta^2+2g\Delta^{1/2}K\Delta^{1/2}.
```

This form retains both frequency signs. A single transition at 2 eV with spin multiplicity two and interaction 0.25 eV shifts to $`\sqrt6`$ eV. In the multistate problem the eigenvectors also redistribute the dipole strength among collective modes.

### 3.12 Lattice motion and electron–phonon coupling

Displacing every periodic copy of an atom in phase measures the force response at the center of the Brillouin zone. At finite wave vector the relative phases distinguish forces on atoms in different cells. The Hessian of a commensurate supercell resolves the individual force constants in the mass-weighted Fourier sum

```math
D_{ia,jb}(\mathbf q)=\frac{1}{\sqrt{m_i m_j}}
 \sum_{\mathbf n}\frac{\partial^2 U}
 {\partial u_{0ia}\partial u_{\mathbf n jb}}\,
 e^{2\pi i\mathbf q\cdot\mathbf n}.
```

A rigid translation at the zone center has no restoring force and a mass-weighted eigenvector proportional to $`\sqrt{m_i}`$. The default calculation combines short-range force constants with an explicit polar correction. Differentiating the coupled supercell energy instead includes the charge and magnetic contributions retained in that energy. An analytic long-range term already present in the differentiated interactions must be separated before addition.

A phonon with wave vector $`\mathbf q`$ connects electronic states at $`\mathbf k`$ and $`\mathbf k+\mathbf q`$ [49]. For a stable mode, the directional derivative $`\partial_\nu`$ includes the eigenvector, phase, and zero-point amplitude $`\sqrt{\hbar/(2m_i\omega_\nu)}`$. The symmetric metric approximation gives the short-range vertex

```math
\begin{aligned}
\bar\epsilon_{mn}&=\tfrac12(\epsilon_{m,\mathbf k+\mathbf q}+
                                \epsilon_{n,\mathbf k}),\\
g^{\rm SR}_{mn\nu}&=
 C_{m,\mathbf k+\mathbf q}^\dagger
 [\partial_\nu H-\bar\epsilon_{mn}\partial_\nu S] C_{n,\mathbf k}.
\end{aligned}
```

The overlap derivative restores invariance to a common energy shift. For a moving orbital frame $`\Phi`$, the derivative of $`S=\Phi^\dagger\Phi`$ fixes only the Hermitian part of the basis connection [50]. In the represented subspace a real mode can also contribute

```math
\begin{aligned}
\Phi^\dagger\partial_\nu\Phi&=\tfrac12\partial_\nu S+K_\nu,\qquad K_\nu^\dagger=-K_\nu,\\
\delta g_{mn\nu}&=-(\epsilon_m-\epsilon_n) C_m^\dagger K_\nu C_n .
\end{aligned}
```

The correction vanishes for equal energies or when the projected connection vanishes in the chosen orbital frame. The laboratory frame accounts for orbital translation, while a general rotation of the basis under atomic displacement requires independent connection data. For complex modes the adjoint pairs $`\mathbf q`$ with $`-\mathbf q`$.

#### Polar vibrations in bulk, sheets, and wires

The long-range potential depends on the physical Born tensors $`Z^*=Z^{(f)}/s`$ from Section 3.8. Requesting polar scattering also requests those derivatives at inference. A longitudinal displacement produces a source proportional to $`\mathbf Q^{\mathsf T}Z^*`$, where $`\mathbf Q`$ is the physical reciprocal vector. For $`Q=|\mathbf Q|>0`$, the bulk and sheet kernels [51, 52] and the cylindrical wire model take the forms

```math
\begin{aligned}
V_3&=\frac{4\pi}{\mathbf Q^{\mathsf T}\varepsilon_\infty\mathbf Q+\kappa_3},\\
V_2&=\frac{2\pi}{Q+2\pi\mathbf Q^{\mathsf T}\alpha^{(2)}\mathbf Q+\kappa_2},\\
V_1&=\frac{2K_0(QR)}
 {1+2K_0(QR)(\mathbf Q^{\mathsf T}\alpha^{(1)}\mathbf Q+\kappa_1)} .
\end{aligned}
```

The range parameter $`\xi`$ sets the weight $`W_d=(k_e/M_d)e^{-Q^2/(4\xi)}V_d`$ of each kernel in the potential. The wire radius $`R`$ enters through the modified Bessel function $`K_0`$. Mobile carriers contribute a single term $`\kappa_d`$ proportional to their compressibility in each inverse interaction. In a bulk insulator the source is linear in $`Q`$, reducing the Coulomb singularity to a $`1/Q`$ divergence in the potential. The sheet amplitude has a finite in-plane limit, whereas the wire amplitude vanishes as $`Q|\log(QR)|`$.

A sheet also carries a dipole response normal to its plane [53, 54]. For normal $`\hat{\mathbf n}`$, the odd potential has source $`iQ\hat{\mathbf n}^{\mathsf T} Z^*`$ and weight $`-2\pi k_e e^{-Q^2/(4\xi)}/(M_2 Q)`$. Its value at an orbital center includes the factor $`Qz_i`$, where $`z_i`$ measures the signed height above the mean plane. The source and observation carry their respective lattice phases. Reversing the normal changes the sign of both the source and the height, leaving the potential unchanged. Centers in the mean plane sample a node of the odd potential. Off-plane charge motion can also excite the even field through its [geometric quadrupole](QUANTUM_BAND_AND_EPC.md#normal-dipoles-in-a-sheet).

The observable intensity contains $`|g^{\rm SR}+g^{\rm L}|^2`$, including interference between the two complex amplitudes. For degenerate states the summed intensity over a complete subspace removes the arbitrary choice of eigenvectors.

## 4. Data generation and training strategy

### 4.1 Mixed observations in a common structure record

A force calculation, a finite-field calculation, and a spin rotation may describe the same nuclear geometry. Splitting those records independently can place a configuration in the training set and its response to a perturbation in the test set. The Neo collections assign related observations a physical group before partitioning. In periodic water the group contains the two field values at the same atomic positions and cell.

Materials Project trajectories provide computed energies, forces, stresses, and magnetic moments [20]. The JARVIS calculations include Born charges and clamped-ion piezoelectric tensors on common structures [55]. Molecular observations in QM7-X [56] and the collections used by SO3LR [57] include local charges, dipoles, and electronic response. Periodic water probes changes at fixed nuclei [17], while the nickel oxide data of DeepSPIN relate prescribed spin states to magnetic derivatives [21].

A reference shift and a missing measurement affect training in different ways (Figure 6). A shift changes the reference energy assigned to a composition. The observation mask determines which components of the force or response contribute to a parameter update.

![Source-dependent energy levels, charge per atom and sparse observations enter a shared model. A threshold fitted on training scores passes unchanged to evaluation.](assets/proposal/multisource-0d-3d-contract.png)

**Figure 6. Energy references, observed quantities, and partitioning.** The source and elemental composition determine the energy correction. A charge per atom conditions the local potential under replication. Observation masks select supervised components, and a decision threshold fitted to training structures is held fixed for evaluation.

In the canonical archive each structure indexes a contiguous interval of atoms. Structure-level and atomic observations retain their own units and masks. The composite collections embed this response population together with selected Open Materials 2024 (OMat24) trajectories [58]. Both layouts use the same physical partition of the response data.

**Table 1. Structure and atom counts in the July 2026 Neo inventory.** The [collection manifest](DATASETS.md#neo-collections) counts the response population once per archive. A mebibyte (MiB) contains $`2^{20}`$ bytes and a gibibyte (GiB) contains $`2^{30}`$ bytes.

| Collection | Layout | Neo structures | OMat24 structures | Total structures | Atoms | Archive size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | Canonical | 5,780 | 0 | 5,780 | 394,755 | 20.01 MiB |
| Small | Canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.22 MiB |
| Standard | Canonical | 46,414 | 0 | 46,414 | 2,316,736 | 123.67 MiB |
| SE | Composite | 46,414 | 559,279 | 605,693 | 12,767,209 | 706.86 MiB |
| Large | Canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.22 GiB |
| Plus | Composite | 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 38.24 GiB |
| Max | Composite | 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 128.56 GiB |

Tiny and Small are nested subsets of Standard, whereas Large uses a separate trajectory sample. The foundation component of Max contains 100,670,282 configurations after removal of 154,252 duplicate identifiers. SE combines a target fraction of 1/180 of this population with Standard. Plus samples material families with probability one quarter and shares the Large response collection with Max.

The number of labels for a particular response can change little as the total sample grows (Figure 7). For instance, both Standard and Large contain 662 structures with Born effective charges across all sources. A uniform draw of 1,000 structures therefore contains an expected 14.3 such structures in Standard and 1.08 in Large.

![Absolute counts of structures and fractions with energy, stress, dipole, spin, polarizability, Born charge, piezoelectric and effective-field labels.](assets/generated/dataset-tiers.png)

**Figure 7. Sampling density of physical observables.** The logarithmic scale in a gives the number of labeled structures for each target. Each column in b divides those counts by the corresponding collection size. A structure can carry several observables. Enlarging the mechanical population reduces the frequency of a fixed set of electric observations.

**Table 2. Direct supervision of the eleven physical modules in Neo.** The four collection columns count structures drawn from public sources. Restricted entries give the additional populations in Tiny and in each larger collection, respectively. Each structure contributes at most once per row. The [target inventory](DATASETS.md#direct-supervision-of-the-physical-modules) identifies the sources and the component masks.

| Physical module | Tiny | Small | Standard | Large | Restricted | Target |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Potential energy | 2,024 | 8,243 | 22,873 | 505,848 | 0 | Energy, forces or stress |
| Charge equilibration | 3,257 | 7,922 | 23,003 | 106,881 | 511 / 550 | Charges, dipoles, Born charges or piezoelectricity |
| D4 dispersion | 302 | 406 | 4,060 | 43,430 | 0 | Atomic C₆ coefficients |
| Spin Hamiltonian | 1,074 | 4,320 | 12,100 | 73,029 | 0 | Moments or effective fields |
| Elasticity | 0 | 0 | 0 | 0 | 0 | Stiffness under strain |
| Static response | 302 | 406 | 4,060 | 43,430 | 0 | Molecular or atomic polarizability |
| Linear optics | 0 | 0 | 0 | 0 | 0 | Band gaps or frequency-dependent linear response |
| Excitons | 0 | 0 | 0 | 0 | 0 | Binding energies or electron–hole spectra |
| Second harmonic | 0 | 0 | 0 | 0 | 0 | Second-order response at a specified pump energy |
| Electronic bands | 0 | 0 | 0 | 0 | 0 | Orbital blocks, eigenvalues or band edges |
| Electron–phonon coupling | 0 | 0 | 0 | 0 | 0 | Phonons, scattering amplitudes or linewidths |

The public charge-equilibration count in Standard combines 22,891 structures with dipoles and 112 JARVIS crystals. Atomic charges occur within the dipole population. Additional water, water-dimer, and methylammonium lead iodide records raise the Born-charge count to 623 in Tiny and 662 in each larger collection.

Among 12,100 Standard structures with magnetic moments, 12,000 also have stress and 100 have effective fields. These observations lack the matched pairs of spin configurations at fixed geometry and strain needed to isolate the stress induced by spin reorientation. The six modules with zero direct observations require [external response or operator data](DATASETS.md#mechanical-and-electromagnetic-targets), including the reference geometry, basis, and field conventions of the corresponding calculation.

#### Paired dipoles in periodic water

By holding the nuclei fixed, Gao and Remsing [17] isolated the response of the electrons to an applied field. A lattice translation of one electron changes the representative of the cell dipole by a lattice vector times the elementary charge [38]. Nearby states can thus appear far apart in a principal interval.

For lattice rows $`A`$ and elementary charge $`e>0`$, the reduced dipole difference is taken component by component.

```math
\begin{aligned}
\boldsymbol u(E)&=\boldsymbol\mu(E)^{\mathsf T} A^{-1}/e,
& w(x)&=x-\lfloor x+1/2\rfloor,\\
\delta\boldsymbol u&=w\bigl(\boldsymbol u(E)-\boldsymbol u(0)\bigr),
& \Delta\boldsymbol\mu^{\mathsf T}&=e\,\delta\boldsymbol u\,A .
\end{aligned}
```

An integer translation of either endpoint leaves the result unchanged. The principal difference follows a continuous branch provided each reduced component changes by less than half a period. For larger changes the branch can be traced through intermediate fields. In the example in Figure 8b, the two coordinates differ by −0.955 in the chosen interval and by +0.045 along the continuous path.

![Dipoles in 127 pairs of periodic water calculations, one crossing of a branch boundary and the distribution of longitudinal response at two electric fields.](assets/generated/paired-water-response.png)

**Figure 8. Dipole changes in periodic water at fixed nuclear positions.** The third reduced dipole coordinate is compared at zero and finite field for 127 pairs (a). Six pairs cross the chosen branch boundary. The path in b illustrates one crossing. Panel c gives the reduced change for each pair. Medians and interquartile intervals in d describe the longitudinal dipole change per unit field.

For a field along $`z`$, the secant $`S_z=\Delta\mu_z/E_z`$ averages the differential response over the field interval. The median increments were 0.6935 e Å in 54 geometries at 0.10 V/Å and 1.3847 e Å in 73 geometries at 0.20 V/Å. The corresponding [median secants](assets/generated/paired-water-response.json) were 6.935 and 6.923 e Å²/V, with interquartile intervals of 6.804–7.078 and 6.769–7.128 e Å²/V. The prediction experiment in Section 5.9 measures the variation among geometries within these narrow distributions.

### 4.2 Energy references and intensive charge

Adding a constant to each element changes an absolute energy while preserving forces and energy differences at fixed composition. In the training partition, let $`A`$ contain elemental counts and $`E`$ total energies. A shared elemental reference $`b`$ follows from a ridge regression toward the median energy per atom $`\mu`$. Within source $`s`$, dividing each count row and energy by its atom count gives compositions $`X_s`$ and energies per atom $`y_s`$. The fit separates a common shift $`d_s`$ from element-dependent corrections $`u_s`$.

```math
\begin{aligned}
(A^{\mathsf T}A+\lambda_0 I)b
 &=A^{\mathsf T}E+\lambda_0\mu\mathbf 1,\\
d_s&=\mathrm{mean}(y_s-X_sb),\\
(X_s^{\mathsf T}X_s+\lambda_s I)u_s
 &=X_s^{\mathsf T}[y_s-X_s(b+d_s\mathbf 1)].
\end{aligned}
```

The source regression assigns the same weight per observation to a cell and its replica. The [regularization](MULTISOURCE_AND_CALIBRATION.md#common-shifts-and-source-specific-corrections) depends on the composition matrix, number of structures, and represented species. A single observation fixes only the common shift. An element absent from that source retains its shared reference plus the common shift.

Under replication by a factor $`m`$, both $`Q`$ and $`N`$ increase by $`m`$. Their ratio remains fixed at every site. Total charge still enters the constraint of Section 3.4, where it controls the uniform component of the charge distribution.

### 4.3 Observed components and derivative losses

For target $`t`$, let $`m_{tkc}`$ denote the confidence assigned to component $`c`$ of structure, atom, or frequency sample $`k`$. The squared loss uses the effective support of the measured components.

```math
\begin{aligned}
M_t&=\sum_{k,c}m_{tkc},\\
L_t&=\frac{\sum_{k,c}m_{tkc}(\widehat y_{tkc}-y_{tkc})^2}{M_t},\\
L_{\rm data}&=\sum_{t\in\mathcal A}w_t L_t .
\end{aligned}
```

The active set $`\mathcal A`$ includes the requested predictions with positive task weight and positive support. The confidence weights the squared residual before averaging, so a measured zero contributes through its prediction error. For a force vector or stress block, the mechanical loss uses the root mean square residual $`r`$ in orthonormal coordinates. The Huber form with crossover $`\delta>0`$ is

```math
\rho_\delta(r)=
\begin{cases}
 r^2,&r\leq\delta,\\
 2\delta r-\delta^2,&r\gt\delta .
\end{cases}
```

A complete vector or tensor retains its Euclidean or Frobenius norm under rotation. Applying the crossover after this contraction preserves rotational invariance. For partial measurements the mask selects a physical subspace, which must follow the observation frame.

### 4.4 Sampling and metallicity calibration

When a collection contains both metallic and insulating examples, the sampler puts one of each into as many batches as the populations allow. A measured zero gap identifies the metallic class. Positive gaps above $`10^{-4}`$ eV identify the gapped class, and values between zero and that resolution carry no classification weight. A single-class sample retains its available continuous targets.

The metal score $`p`$ is converted into a decision by a threshold $`\tau`$ selected on the training partition. The difference between true-positive and false-positive rates determines the balanced accuracy (BA).

```math
\begin{aligned}
J(\tau)&=P(p\geq\tau\mid{\rm metal})\\
       &\quad-P(p\geq\tau\mid{\rm gapped}),\\
\mathrm{BA}(\tau)&=\tfrac12[1+J(\tau)].
\end{aligned}
```

The search spans 0.15 to 0.85 in increments of 0.01. Ties favor fewer false positives among gaps below 0.25 eV, then proximity to 0.5, then the higher threshold. The selected value remains fixed on validation and test structures. A separate continuous carrier weight determines the intraband spectrum.

### 4.5 Optimization and model selection

Base training fits the local potential to mechanical observations. Response training holds the base representation fixed while fitting the physical readouts. Joint training allows all participating parameters to respond to the selected observations. The shared features then receive derivatives through each contributing charge and polarization solve.

Changing a task weight changes the numerical training objective even at fixed predictions. The general trainer compares checkpoints through validation mean absolute errors (MAEs) in fixed physical units $`s_t`$.

```math
S_{\rm val}=\frac{1}{|\mathcal T|}
  \sum_{t\in\mathcal T}\frac{\mathrm{MAE}_t}{s_t}.
```

The [selection scales](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) separate energy per atom from total energy and distinguish wire, sheet, and bulk stress. The comparison holds both the validation structures and the eligible target set $`\mathcal T`$ fixed. The controlled fits in Section 5.9 use task-specific selection statistics shared by all architectures within each experiment.

### 4.6 Differentiating the energy on two backends

Force fitting requires the dependence of a positional derivative on the model weights $`\theta`$. With $`\bar U=\partial L/\partial U`$ and $`\bar F_{ia}=\partial L/\partial F_{ia}`$, the optimizer receives

```math
\nabla_\theta L=\bar U\nabla_\theta U
 -\sum_{i,a}\bar F_{ia}
   \frac{\partial^2 U}{\partial\theta\,\partial r_{ia}} .
```

The mixed derivative contracts with a known vector of force sensitivities. A loss on a force constant or a Born tensor adds a third differentiation. The implementations in Figure 9 share the graph and model parameters while performing these contractions in their respective libraries.

![Two calculations read the same weights and graph. Forward paths produce observables and reverse paths carry loss sensitivities to the same optimizer.](assets/proposal/mlx-metal-dual-backend.png)

**Figure 9. Forward observables and parameter derivatives on Apple silicon.** PyTorch evaluates a dynamic graph directly or supplies the weights for execution in Apple MLX. The MLX bridge returns vector–Jacobian products (VJPs) to the PyTorch optimizer. Forward observables and gradients are compared at the same model state.

For a linear system $`Ax=b`$, a perturbation obeys $`A\,dx=db-(dA)x`$. If $`A^{\mathsf T}\lambda=\partial L/\partial x`$, the adjoint gives $`dL=\lambda^{\mathsf T}[db-(dA)x]`$. The contribution from $`dA`$ carries the derivative of the interaction geometry and the site coefficients. Several right-hand sides can share a factorization. The [implementation](MLX_BACKEND_AND_PARITY.md#differentiating-a-constrained-solve) differentiates these operations again when an observation already contains a derivative.

## 5. Validation and results

The calculations in Sections 5.1–5.8 isolate properties of the representation, the energy derivatives, and the numerical solvers at fixed parameters. Section 5.9 examines prediction errors on structures excluded from fitting. The distinction matters for a potential whose symmetries constrain the relation between observables while leaving their magnitudes to be learned.

### 5.1 Angular correlations and transformations of the atomic state

A three-atom configuration isolates the angular information acquired when messages meet at a common site. Two identical neighbors lie 3 Å from the center at 181 equally spaced angles between 90° and 180°. Their minimum separation, $`3\sqrt{2}`$ Å, exceeds the 4 Å cutoff. The neighbor graph and all radial inputs therefore remain fixed throughout the sweep.

For unit directions $`u`$ and $`v`$, the traceless dyads $`T(u)=uu^{\mathsf T}-I/3`$ satisfy $`T(u):T(v)=\cos^2\theta-1/3`$. Normalizing the polar magnitude squared at a right angle and its rank-two counterpart at the straight configuration gives

```math
\begin{aligned}
P_1(\theta)&=\frac{\|u+v\|^2}{2}=1+\cos\theta,\\
P_2(\theta)&=\frac{3}{8}\|T(u)+T(v)\|_F^2
            =\tfrac14+\tfrac34\cos^2\theta.
\end{aligned}
```

Opposite bonds cancel in the polar sum at 180° and give identical dyads. A scalar update that receives both norms can distinguish this arrangement from a bent configuration without an explicit edge between the outer atoms.

![An angular sweep with fixed radial inputs recovers different polar and quadrupolar laws. Fixing the two norms suppresses the change in the second scalar update.](assets/generated/angular-messages.png)

**Figure 10. Angular information at fixed bond lengths.** The central site receives two messages throughout the sweep (a). Removing the smooth amplitude bounds recovers the angular dependence of the two squared norms (b). Changes in the eight central scalar channels are measured relative to the straight configuration (c). Fixing one or both norms at their straight values isolates the pathways into the second scalar update (d).

The [double-precision sweep](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) at seed 37 recovered both polynomials within 1.67 × 10⁻¹⁵. The first scalar update was independent of angle. After the second interaction, the largest absolute change was 1.851 × 10⁻⁵ with both paths active and 1.854 × 10⁻⁵ with the polar path alone. The corresponding change fell to 3.041 × 10⁻⁸ for the dyads alone and 2.22 × 10⁻¹⁶ with both norms fixed. Most of the angular signal at these weights reached the central scalar through the polar norm.

A [periodic transformation test](../tests/test_euclidean_symmetry.py) tracks a bond across a cell face through three interactions, with the lattice and atomic coordinates transformed together. Each channel undergoes translations, proper rotations, inversion, and reflection. The test varies the rank-three state and the presence of fixed invariant inputs to the feature modulation. In a separate calculation, a neutral cluster of three iron sites carried noncollinear spins in an electric field. The coordinates, spins, and field underwent a common rotation by 0.71 rad. Table 3 compares the resulting observables with their tensor transformation laws.

**Table 3. Spatial symmetry of three iron sites with noncollinear spins.** The calculation used double precision on a CPU with seed 7. Each entry is the largest absolute difference between the recalculated observable and the transformed original.

| Observable | Unit | Rotation | Reflection |
| --- | --- | ---: | ---: |
| Energy | eV | 0 | 0 |
| Force | eV/Å | 8.67 × 10⁻¹⁹ | 0 |
| Electric dipole | e Å | 6.94 × 10⁻¹⁸ | 0 |
| Polarizability | Å³ | 5.33 × 10⁻¹⁵ | 0 |

Reversing both spins preserved the energy and reversed the effective fields to machine precision. The charge residual vanished and the stationarity residual was 1.03 × 10⁻¹² eV/e. Displacing the first iron atom by ±10⁻⁵ Å along the first Cartesian axis reproduced the associated force component within 6.83 × 10⁻¹² eV/Å.

### 5.2 Reciprocity of forces, effective fields and electric dipoles

An electric field can influence a spin through the redistribution of charge, even when the electric interaction contains no explicit spin coordinate. The converse perturbation changes the dipole when the relative orientation of neighboring spins changes. The two measurements probe the same mixed derivative, with independent calculations required on the two sides of the identity.

The [four-site calculation](assets/scripts/measure_reciprocity.py) uses a neutral, noncollinear iron cluster in a field of $`(0.01,-0.02,0.005)`$ V Å⁻¹. The network has eight channels, two interactions, and two feedback updates. Fixing the magnetic readout coefficients at seed 37 leaves a single controlled change between the two calculations. In each layer, the 24 coefficients multiplying the spin-alignment descriptor change from zero to equally spaced values between −0.08 and 0.08.

Each Cartesian coordinate, spin component, or field component receives a positive and a negative increment of 10⁻⁵ in its own units. Both endpoints require a new charge solution and a fresh evaluation of the energy derivatives. The Cartesian spin derivative includes longitudinal variations. Contraction with $`\delta S_i=\delta\theta_i\times S_i`$ selects the response to a rotation at fixed length.

![Four charge changes sum to zero. The electric derivative of the effective field depends on site and direction. Independent magnetic and mechanical derivatives follow the diagonal.](assets/generated/coupled-reciprocity.png)

**Figure 11. Spin-dependent charge transfer and reciprocal response in a four-site cluster.** Reversing the second spin redistributes charge at fixed total charge (a). The electric derivative of the effective field resolves all four sites and three field directions (b). Independent perturbations of positions and spins give 144 pairs of reciprocal derivatives (c). Varying the step for the second spin resolves the finite-difference error in the force derivative on site one (d).

Reversing the second spin changed the four charges by $`(1.635,5.425,-3.834,-3.226)\times10^{-5}`$ e with alignment feedback. The perturbation changes the local electronegativities through the scalar state, and the global charge constraint distributes the compensating charge over the other sites. Reversing all spins together leaves every pair alignment unchanged.

**Table 4. Mixed derivatives evaluated by independent central differences.** For each choice of parameters, the response is the largest absolute component, and the difference is the maximum discrepancy from the reciprocal transpose. Spin components enter as dimensionless coordinates.

| Pair of variables | Entries | Initial response | Initial difference | Active response | Active difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Position and spin (eV/Å) | 144 | 3.108 × 10⁻³ | 3.90 × 10⁻¹³ | 4.631 × 10⁻³ | 6.61 × 10⁻¹³ |
| Position and field (e) | 36 | 1.420 × 10⁻² | 4.02 × 10⁻¹² | 1.431 × 10⁻² | 3.28 × 10⁻¹² |
| Spin and field (e Å) | 36 | 0 | 0 | 1.462 × 10⁻³ | 2.99 × 10⁻¹² |

The position–spin block is finite in both configurations because the exchange energy already depends on the bond length. The spin–field block develops a finite amplitude only after activation of the alignment pathway in this model. Its magnitude measures the coupling induced by the chosen coefficients. Agreement with its transpose tests the differentiation through both charge equilibration and feedback.

For $`\partial F_{1x}/\partial S_{2y}`$, reducing the step from 10⁻² to 10⁻³ reduced the reciprocal discrepancy from 1.20 × 10⁻⁹ to 1.20 × 10⁻¹¹ eV/Å. This quadratic decrease is characteristic of centered differences. At a step of 10⁻⁴ both routes gave −3.72450 × 10⁻⁴ eV/Å.

A simultaneous infinitesimal rotation of the specimen and its external field tests the torque balance independently of the perturbation step. In the active calculation the three contributions along the second Cartesian axis were

```math
\begin{aligned}
 \left(\sum_i r_i\times F_i\right)_y
    &=+7.26952\times10^{-4}\ {\rm eV},\\
 \left(\sum_i S_i\times H_i^{\rm eff}\right)_y
    &=-7.59309\times10^{-4}\ {\rm eV},\\
 (\boldsymbol{\mathcal E}\times\boldsymbol\mu)_y
    &=+3.23572\times10^{-5}\ {\rm eV}.
\end{aligned}
```

The largest component of the sum before rounding was 1.29 × 10⁻¹⁸ eV. Omitting the field torque would leave the mechanical and spin contributions out of balance by the torque exerted by the applied field.

### 5.3 Sheet response and metallicity calibration

A sheet in a three-dimensional simulation cell has two measures of size. Increasing the vacuum height increases the cell volume while leaving the material area unchanged. Nine calculations on the same silicon–sulfur sheet used heights between 12 and 32 Å to distinguish these two normalizations.

![The sheet response is constant with vacuum height. Distorted cells have positive stiffness eigenvalues. A threshold chosen on training scores transfers to separate validation scores.](assets/generated/dimensional-mechanics-and-calibration.png)

**Figure 12. Mechanical response of a sheet and assignment of metallic character.** The first longitudinal stiffness and in-plane polarizability are normalized to their values at a cell height of 12 Å (a). The minimum eigenvalue of the in-plane Mandel stiffness is evaluated for twelve distorted model sheets (b). A threshold chosen on training scores is applied to a separate set of metallic and insulating examples (c).

Both area-normalized observables had zero spread over the sampled heights in double precision. Dividing the sheet polarizability by the cell height gives an apparent volume response at 32 Å of 37.5% of its value at 12 Å. This ratio depends entirely on the amount of vacuum separating the sheets.

The second calculation varies the structure at fixed elastic parameters. The [stiffness calculation](assets/scripts/generate_kernel_figures.py) sets the scalar biases to 2.4 and 0.85 at model seed 31, then draws twelve geometries with seeds 100–111. The smallest eigenvalues lie between 7.91 and 9.43 N/m for these cells. The scalar coefficients set an isotropic contribution that competes with the directional terms. The sign of the resulting curvature depends on the fitted coefficients and the geometry.

Metallicity enters the electric response through a separate decision about how to interpret a small gap. In a [controlled classification experiment](MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment), synthetic scores for 300 metals and 900 insulators fixed the threshold at 0.47. With that threshold, 78 of 80 metals and 209 of 240 insulators were assigned correctly in the independent sample. The difference between true- and false-positive rates was 0.84583, giving a balanced accuracy of 0.92292.

### 5.4 Transfer of an energy zero across compositions

When two electronic-structure calculations assign different energy zeros to the same element, transferring an elemental reference between them biases the energy of every structure containing that element. Withholding one element from selected sources tests how well the shifts of the remaining elements predict the missing reference.

Four synthetic sources each supplied 120 compositions drawn from silicon, sulfur, molybdenum, and tungsten. A prescribed elemental reference set the energy scale, with Gaussian noise of standard deviation 0.03 eV per atom generated at seed 42. Excluding tungsten from the fit in sources C and D left the known energy of tungsten disulfide as an independent transfer target for each source.

![Elemental and common offsets reduce the reference error for an unseen species. At equal charge per atom the energy of a replicated cell follows the primitive cell.](assets/generated/multisource-alignment-and-charge.png)

**Figure 13. Energy references, charge density, and weighting of large responses.** A common source shift supplies the missing tungsten offset in the two incomplete collections (a). The local energy per primitive cell is unchanged when the charge increases in proportion to the number of cells (b). The derivative of an inverse hyperbolic sine controls the influence of large response values on a transformed residual (c).

The sensitivity to the missing element varied between sources. Refitting the observed elements in source D lowered the absolute error from 1.12667 to 0.38577 eV per atom. With the [common source shift](MULTISOURCE_AND_CALIBRATION.md) assigned to tungsten, the error fell to 0.000651 eV per atom. Source C gave 0.40333, 0.13606, and 0.01027 eV per atom under the same three choices. The remaining error reflects how closely the shift for tungsten follows the mean shift of the observed elements.

A second experiment varied the charge of a two-site cell over 21 values between −2 and +3 e. The range of its local energy was 0.18015 eV. The local energy of the fourfold replica divided by four agreed with the primitive-cell value within 1.11 × 10⁻¹⁶ eV. Every atom received the same intensive conditioning variable $`Q/N`$ after replication.

Near a soft polar mode the ionic contribution to the polarizability grows inversely with the restoring curvature. A small error in that curvature can dominate a least-squares fit in physical units. Transforming an observation $`y`$ to $`a\operatorname{asinh}(y/a)`$ retains unit slope at zero and reduces the slope to $`1/\sqrt{101}`$ at ten times the scale $`a`$. The loss compares the transformed prediction and observation, while the reported susceptibility retains its physical units.

### 5.5 Local fields, absorption edges and the static limit

Absorption close to the gap depends on both the edge of the excitation spectrum and the width of the measurement. Two resonances at 2.6 and 3.8 eV share a continuum of decay thresholds between 1.80 and 2.07 eV. The intrinsic absorption vanishes below the lowest threshold. Evaluating the same retarded kernel at imaginary offsets of 0.05 and 0.15 eV gives progressively larger subgap tails.

![Real and imaginary response near an interband onset, spectral transfer under screening, a directional bound on spectral weight and excess subgap absorption.](assets/generated/optical-causal-kernel-and-dyson.png)

**Figure 14. Spectral weight and screening in a model insulator.** The observation width varies at fixed continuum threshold (a). A two-pole calculation compares the independent-particle approximation with local-field screening in the random phase approximation at a width of 0.05 eV (b). The largest principal strength is bounded for isotropic and anisotropic weights (c). Excess absorption is measured relative to a reference with the same width (d).

With two oscillators, the position of the largest absorption peak depends on how the spectral weight is divided between them. A bare static response of 5.5 and a scalar local-field coefficient $`D`$ give the intrinsic limit $`5.5/(1+5.5D)`$. Evaluating the broadened response at zero grid energy samples the analytic function at $`z=i\eta`$, a finite distance above that limit.

**Table 5. Screening in the two-pole calculation.** The coefficient $`D`$ has inverse response units. The last column gives the position of the largest imaginary component on a grid from 0 to 6 eV with a spacing of 0.01 eV.

| D | Intrinsic static response | Real part at zero grid energy | Peak energy (eV) |
| ---: | ---: | ---: | ---: |
| 0 | 5.50000 | 5.49835 | 2.60 |
| 0.08 | 3.81944 | 3.81865 | 4.18 |
| 0.22 | 2.48869 | 2.48835 | 4.95 |

The higher resonance carries the larger peak for $`D=0.08`$. The change in the dominant peak energy from 2.60 to 4.18 eV combines spectral redistribution with the displacement of each resonance. Interpreting the difference as the shift of a single transition would overestimate the motion of the lower pole.

The oscillator constraint acts on the high-frequency coefficient before broadening. Equal principal strengths can approach the common directional budget, while an anisotropic tensor reaches the bound first along its strongest axis. A common multiplier then preserves the relative strengths in the other directions.

In the [edge loss](OPTICAL_RESPONSE.md), a reference and prediction with identical tails give zero excess. Adding a Gaussian with amplitude 0.95, center 1.05 eV, and standard deviation 0.22 eV at an observation width of 0.15 eV gives a finite penalty. Its value changes from 0.11064 for a gap of 1.80 eV to 0.09962 for a gap of 2.00 eV as the averaging interval widens.

### 5.6 Inversion symmetry and second-harmonic generation

An output resonance occurs when the sum of the two incident photon energies matches an electronic transition. The model contains oscillators at 2.4 and 3.5 eV with widths of 0.16 and 0.22 eV. The lower oscillator sets nominal pump energies of 1.2 eV for output resonance and 2.4 eV for input resonance. At a pump width of 0.06 eV, the symmetric amplitude has local maxima at 1.18 and 2.30 eV on the 0.01 eV grid. Both features originate from the same electronic transition.

![Resonances of the incoming and outgoing propagators, cancellation of inversion partners and projections of a Janus sheet response into symmetry sectors.](assets/generated/shg-bond-and-sectors.png)

**Figure 15. Resonance and symmetry of the second-harmonic tensor.** A pump width of 0.06 eV resolves the input and output resonances of the lower oscillator (a). Moving one outer site changes a trigonal prism into an octahedral arrangement with inversion symmetry (b). Chemically distinct outer planes in a Janus layer permit both symmetric and mixed tensor sectors (c). STF3 denotes the symmetric traceless rank-three part.

The electric-dipole second harmonic changes sign under spatial inversion. In a centrosymmetric environment each directed contribution has a partner of equal magnitude and opposite sign. At fixed parameters with eight poles and seed 11, the largest tensor norm over 161 incident energies between 0 and 4 eV reached 5.45 × 10⁻³ for the prism. The corresponding value for the octahedron was 5.17 × 10⁻¹⁸ in the same model units.

Exchanging the incident fields preserves the response at all frequencies, while exchanging an incident index with the output imposes an additional constraint at the intrinsic static point. The [orthogonal projections](OPTICAL_RESPONSE.md#tensor-projections) recovered the squared norm of the Janus tensor within 8.67 × 10⁻¹⁹. In the two-oscillator model of Figure 15a, the summed mixed weight vanished at zero frequency and zero width. Pump and output widths of 0.06 and 0.12 eV moved the two arguments off the real axis, giving a magnitude of 1.134 × 10⁻⁴ at the grid origin.

### 5.7 Electronic and acoustic dispersion on the same lattice

A monatomic chain with one orbital and one longitudinal displacement per cell gives analytical tests of two distinct Fourier sums. The two adjacent images carry hopping $`t=-1`$ eV, overlap $`s=0.1`$, and a spring constant $`K=1`$ eV/Å². With mass $`M`$ equal to one atomic mass unit and $`k,q`$ in fractional reciprocal coordinates, the electronic and acoustic dispersions are

```math
\begin{aligned}
E(k)&=\frac{2t\cos(2\pi k)}{1+2s\cos(2\pi k)},\\
\omega(q)\sqrt{M/K}&=2|\sin(\pi q)|.
\end{aligned}
```

Overlap reduces the magnitude of the electronic energy at the zone center and increases it at the boundary. The resulting band extends from −5/3 to 5/2 eV. Shifting the energy origin by 3 eV requires the corresponding addition of $`3S`$ to the Hamiltonian, including the off-site matrix elements. A rigid translation of the atoms costs no elastic energy, and the acoustic frequency vanishes at the zone center.

![An analytical chain and the lattice Fourier sums give matching electronic and vibrational dispersions. Polar scattering follows different limits in a crystal, sheet and wire.](assets/generated/quantum-chain-and-screening.png)

**Figure 16. Lattice phases and the long-wavelength electric field.** Analytical dispersions and discrete Fourier sums share the same fractional reciprocal interval (a, b). The field of a longitudinal dipole changes with periodic dimension (c). Each amplitude is normalized at 0.1 Å⁻¹. The fraction retained in a sheet depends on carrier screening at long wavelengths (d).

Across 241 wave vectors, the [numerical dispersions](assets/generated/quantum-chain-and-screening.json) differed from the analytical results by at most 8.88 × 10⁻¹⁶ eV in energy and 2.22 × 10⁻¹⁶ in scaled frequency. In the long-wavelength limit a longitudinal dipole supplies one power of the wave number $`Q`$. The Coulomb kernel gives an amplitude proportional to $`1/Q`$ in bulk and a finite directional limit in a sheet. In a wire of radius $`R`$ the amplitude vanishes as $`Q\log(1/QR)`$.

The dimensional comparison uses 161 wave numbers between 10⁻⁵ and 0.1 Å⁻¹. The bulk relative permittivity is 4.3, the sheet polarizability 4.3 Å, and the wire polarizability 4.3 Å² at radius 1.3 Å. At 0.001 Å⁻¹, screening wave numbers of 10⁻⁴, 10⁻³, and 10⁻² Å⁻¹ retain 0.911, 0.507, and 0.093 of the unscreened sheet amplitude. At fixed electronic and vibrational phase space, the scattering probability falls as the square of the retained amplitude. The [normal response of a sheet](QUANTUM_BAND_AND_EPC.md#normal-dipoles-in-a-sheet) also depends on the heights of the source and the receiving orbitals.

### 5.8 Parameter derivatives and numerical precision

Training on forces differentiates the energy first in the atomic coordinates and then in the model parameters. The [paired evaluations](MLX_BACKEND_AND_PARITY.md#geometries-and-objectives) begin with identical weights at seed 7 for a two-site sheet, a charge–spin system, a charged replica, and an optical calculation. Both double-precision paths use the central processor. The single-precision comparison uses PyTorch on the central processor and MLX on the Metal device, with TensorFloat-32 disabled.

For a matched tensor $`X`$, the maximum absolute component difference is scaled by the largest absolute reference component, with a floor of 10⁻⁸. The largest such ratio over parameter tensors measures the sensitivity of an individual parameter group. The relative Euclidean error of the concatenated gradient measures the change in the full optimization direction.

![Symmetry and derivative residuals relative to their tolerances, and paired forward and gradient differences for four model calculations.](assets/generated/physics-self-tests.png)

**Figure 17. Symmetry, conservation, and numerical precision.** The decimal logarithm of the tolerance divided by the absolute residual uses a plotting floor of 10⁻¹⁹ (a). The labels identify charge equilibration (QEq), finite differences (FD), and second-harmonic generation (SHG). The forward and gradient comparisons include the potential energy surface (PES), feature-wise linear modulation (FiLM), a charged replica, and optical response (b). The random phase approximation (RPA) and Thomas–Reiche–Kuhn (TRK) budget enter the optical calculation. The reference lines indicate scales of 10⁻⁴ and 10⁻¹¹ for single (FP32) and double (FP64) precision.

The dipole in the optical calculation gave the largest scaled forward differences, 6.15 × 10⁻¹¹ in double precision and 3.68 × 10⁻⁴ in single precision. The corresponding single-precision differences for the linear and second-harmonic spectra were 3.67 × 10⁻⁷ and 2.68 × 10⁻⁷. The relative errors of the concatenated gradients were at most 1.83 × 10⁻¹⁶ and 1.18 × 10⁻⁷, respectively. Individual parameter groups gave a different ordering of sensitivities.

In the neutral iron pair a uniform electronegativity shift changes the constrained energy by the shift times the net charge, which vanishes. The largest reference gradient in the final electronegativity projection was only 9.41 × 10⁻¹¹ in single precision. An absolute discrepancy of 1.24 × 10⁻¹⁰ divided by the 10⁻⁸ floor produced a scaled difference of 1.24 × 10⁻². For a fit driven by such a small sensitivity, the absolute discrepancy and a double-precision evaluation of the same graph determine whether the update is resolved.

### 5.9 Fits to molecular and periodic observations

The experiments address two distinct effects of adding information to a local potential. In a molecule, an additional interaction can carry an angular correlation across a bond. In an ionic or magnetic solid, redistribution of charge or a change in the prescribed spin directions can alter the force at fixed geometry. Separate fits isolate these effects because the reference calculations report different combinations of observables.

#### Partitions and objectives

The calculations use split 01 of the revised MD17 trajectories for ethanol and malonaldehyde [59]. Of the 1,000 training frames per molecule, 950 supply parameter updates and 50 select the checkpoint. Each test partition contains another 1,000 frames. The two QM7-X samples [56] contain 302 and 4,060 geometries, drawn from 177 and 203 molecular groups, respectively. Every group belongs to a single partition, and all 302 shared geometries retain their assignments. The periodic partitions group water by geometry [17], nickel oxide by consecutive blocks of configurations [21], and Born tensors by crystal [55] (Table 6).

**Table 6. Allocation of observations and optimization schedules.** Partition and batch sizes count individual structures, with one observation for each pair of water cells evaluated at two fields. Each trajectory schedule applies separately to both molecules.

| System | Training | Validation | Test | Batch size | Epochs | Initial learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Revised MD17](../tools/benchmarks/rmd17.py) | 950 | 50 | 1,000 | 16 | 180 | 0.003 |
| Revised MD17, matched size | 950 | 50 | 1,000 | 16 | 600 | 0.003 |
| [QM7-X, Neo Tiny](../tools/benchmarks/qm7x.py) | 246 | 24 | 32 | 16 | 180 | 0.003 |
| QM7-X, Neo Standard | 3,320 | 320 | 420 | 16 | 180 | 0.003 |
| [Periodic water](../tools/benchmarks/water.py) | 110 | 6 | 11 | 10 | 48 | 0.003 |
| [Nickel oxide](../tools/benchmarks/nio.py) | 60 | 20 | 20 | 6 | 180 | 0.004 |
| [Crystals](../tools/benchmarks/born.py) | 92 | 6 | 14 | 8 | 120 | 0.003 |

The molecular models shared batches and neighbor lists, with eight radial functions and 32 channels per retained tensor type. The local E3-miu-GNN potential contains 60,641 parameters with two interactions and 90,369 with three. In the 180-epoch comparison, two interactions of MACE [11] propagate scalar and polar vector features with 72,592 parameters. The two response models use two interactions, one with charge and induced-dipole solves and the other with the AtomicDielectricMACE readout.

All fits used Adam with a cosine learning rate schedule. Molecular training also used the AMSGrad update. Seeds 7, 17, and 27 set the initial parameters and minibatch order, with a fourth initialization (37) for water. Each fit used the first minimum of its [validation criterion](BENCHMARKS.md#reproducing-the-fits) for [checkpoint selection](BENCHMARKS.md#checkpoint-selection). Reported dispersions are sample standard deviations at fixed partitions.

For the trajectories, the training mean sets the energy origin. The root mean square of the training force components sets the force scale, and its product with 1 Å sets the energy scale. The loss adds the mean squared residuals for molecular energy and force components in these reduced units. For QM7-X the loss sums three normalized mean squares. The charge and dipole scales are the respective training root mean squares, and a linear elemental fit supplies the residual scale for polarizability.

The water model fits the field-normalized dipole increment with a Huber penalty on the norm of its residual. Two interactions use eight channels and four Gaussian radial functions within 3 Å. The nickel oxide and Born charge models retain two interactions but use sixteen channels, with cutoffs of 5.6 and 4 Å, respectively. Energy, force, and torque contribute equally to the sum of scaled mean square errors for nickel oxide. Centering the energy residual within each minibatch removes an arbitrary energy offset.

For each ion, let $`m=\lVert\Delta Z^*\rVert_F^2/9`$ denote the mean squared tensor error per component in units of the squared elementary charge. Averaging the squared response error over unit displacement directions gives $`3m`$. The Born loss averages $`2m/(1+\sqrt{1+3m})`$ over ions, limiting the influence of large tensor errors.

#### Molecular forces and torsion

Either an additional interaction or a larger cutoff can transmit information about the position of a distant atom. At 5 Å the graph contains every pair in the ethanol test conformations, so rotating the hydroxyl group changes several distances available to the first interaction. In the 180-epoch fits, adding a third interaction lowered the mean absolute force error from 51.12 to 26.90 meV/Å (Table 7). In malonaldehyde the corresponding values were 54.85 and 36.26 meV/Å.

**Table 7. Mean absolute errors on the revised MD17 test frames at a 5 Å cutoff.** Each model was fitted separately to each molecule for 180 epochs unless specified otherwise. The averages include 1,000 energies and 27,000 Cartesian force components per molecule. Each uncertainty gives one sample standard deviation across three fits.

| Molecule | Potential | Energy (meV/molecule) | Force (meV/Å) |
| --- | --- | ---: | ---: |
| Ethanol | E3-miu-GNN, two layers | 16.28 ± 1.01 | 51.12 ± 2.57 |
| Ethanol | E3-miu-GNN, three layers | 6.32 ± 0.13 | 26.90 ± 0.47 |
| Ethanol | MACE | 7.25 ± 0.45 | 27.90 ± 1.20 |
| Malonaldehyde | E3-miu-GNN, two layers | 15.52 ± 0.41 | 54.85 ± 0.60 |
| Malonaldehyde | E3-miu-GNN, three layers | 8.86 ± 1.02 | 36.26 ± 2.72 |
| Malonaldehyde | MACE | 11.28 ± 0.61 | 38.64 ± 0.46 |
| Ethanol | E3-miu-GNN, three layers, 600 epochs | 3.54 ± 0.22 | 17.67 ± 0.51 |
| Ethanol | MACE, rank two, 600 epochs | 3.11 ± 0.16 | 15.15 ± 0.45 |
| Malonaldehyde | E3-miu-GNN, three layers, 600 epochs | 5.38 ± 0.31 | 24.05 ± 0.90 |
| Malonaldehyde | MACE, rank two, 600 epochs | 5.03 ± 0.05 | 20.52 ± 0.61 |

In the 600-epoch comparison the two potentials have similar parameter counts. Including even rank-two features in MACE raised its parameter count to 89,616, within 1% of the three-layer E3-miu-GNN model. Both potentials started from fresh initializations. Their [validation force errors](BENCHMARKS.md#validation-at-matched-model-size) decreased by less than 0.5% between the last two 50-epoch intervals. The extended MACE fits gave smaller energy and force errors for both molecules across all three seeds. The change in MACE performance across schedules combines a longer optimization with a richer angular representation.

The 1.80 Å graph leaves the hydroxyl hydrogen with a single neighbor in 987 test frames. In 986 of these frames oxygen is bonded only to that hydrogen and the adjacent carbon. The carbon–carbon bond remains in all 1,000 graphs. Rotating that hydrogen about the carbon–oxygen axis preserves both bond lengths and local bond angles on this graph. For a unit axis $`\hat b`$ directed from carbon to oxygen, the projected force measures the torsional derivative,

```math
\tau_\phi=-\frac{\partial U}{\partial\phi}
=\hat b\cdot[(r_{\rm H}-r_{\rm O})\times F_{\rm H}].
```

The reference torque has a root mean square of 76.61 meV per radian. With the shorter cutoff, the second scalar update receives the local angular invariants before information about the relative orientation of the two groups reaches the energy. The predicted root mean square torque is 6.80 × 10⁻⁵ meV per radian in single precision. Evaluating the same weights with a tensor basis rebuilt in double precision reduces the torque to 1.32 × 10⁻¹³ meV per radian.

A third interaction permits a contraction across the carbon–oxygen bond and raises the root mean square torque to 49.21 meV per radian. The two-interaction MACE potential gives 34.98 meV per radian (Figure 18a). Central differences of the E3-miu-GNN energies at opposite rotations of 10⁻⁵ rad agree with the projected forces within 1.10 × 10⁻¹⁰ eV per radian. Restoring the 5 Å cutoff reduces the three-layer mean absolute torque error from 35.25 to 10.88 meV per radian on the same frames (Figure 18b).

#### Molecular and periodic electric response

The smaller QM7-X test partition contains 397 atoms across 32 geometries of 17 molecules (Table 8). Decomposing each polarizability tensor into its mean diagonal and traceless part reveals a difference between the two models (Figure 18c). E3-miu-GNN gives a mean absolute error of 0.1725 Å³ in the isotropic response, compared with 0.3701 Å³ for AtomicDielectricMACE. The ordering reverses for the traceless components, which measure directional differences and give errors of 0.1552 and 0.1223 Å³, respectively.

Both the charge and induced-dipole systems required zero stabilizing shift across the two samples. On the [32 common geometries](../tools/benchmarks/qm7x.json), the Neo Tiny fits conserved total charge to 2.78 × 10⁻¹⁶ e. Central differences of the model energy and dipole used field steps of ±10⁻⁴ V Å⁻¹. They agreed with the analytical derivatives within 1.44 × 10⁻¹¹ e Å for dipoles and 3.33 × 10⁻¹¹ Å³ for polarizabilities.

The [Neo Standard partition](../tools/benchmarks/qm7x-standard.json) contains 420 test geometries of 21 molecules. The mean diagonal accounts for 27.0% of the squared polarizability error in E3-miu-GNN and 61.7% in AtomicDielectricMACE. The respective mean absolute errors are 0.0598 and 0.1108 Å³ for the mean diagonal, and 0.0540 and 0.0486 Å³ for the traceless components. Evaluating the larger fits on the same 32 test geometries used in Figure 18c gives full tensor errors of 0.0711 and 0.0777 Å³.

One chlorinated molecule accounted for the [largest share of the squared dipole error](BENCHMARKS.md#error-by-molecular-identity) in five of the six fits. The training set contained eleven chlorinated molecules, but the validation set contained none. Averaged over the three initializations, E3-miu-GNN gave smaller dipole errors for 12 of the 21 molecules. The pooled error over all dipole components favored AtomicDielectricMACE (Table 8).

**Table 8. Electric and magnetic prediction errors on the test partitions.** Entries are mean absolute component errors, except that water uses the mean magnitude of the dipole error per cell. Neural estimates give means and sample standard deviations over four fits for water and three for each other task. The bond and pair models use a single fit each.

| System | Observable | E3-miu-GNN | Comparison | Comparison error |
| --- | --- | ---: | --- | ---: |
| QM7-X, Tiny | Hirshfeld charge (e) | 0.0132 ± 0.0005 | AtomicDielectricMACE | 0.0146 ± 0.0011 |
| QM7-X, Tiny | Dipole (e Å) | 0.0635 ± 0.0073 | AtomicDielectricMACE | 0.0758 ± 0.0067 |
| QM7-X, Tiny | Polarizability (Å³) | 0.1745 ± 0.0463 | AtomicDielectricMACE | 0.2147 ± 0.0610 |
| QM7-X, Standard | Hirshfeld charge (e) | 0.0078 ± 0.0016 | AtomicDielectricMACE | 0.0073 ± 0.0001 |
| QM7-X, Standard | Dipole (e Å) | 0.0459 ± 0.0098 | AtomicDielectricMACE | 0.0400 ± 0.0040 |
| QM7-X, Standard | Polarizability (Å³) | 0.0596 ± 0.0089 | AtomicDielectricMACE | 0.0708 ± 0.0019 |
| Water | Dipole increment (e Å) | 0.02907 ± 0.00406 | O–H bonds, Huber | 0.02657 |
| Nickel oxide, spin | Force (meV/Å) | 2.38 ± 0.15 | Harmonic pairs with exchange | 7.02 |
| Nickel oxide, spin | Torque (meV/rad) | 0.720 ± 0.006 | Harmonic pairs with exchange | 0.734 |
| Nickel oxide, joint | Force (meV/Å) | 2.30 ± 0.12 | Spin model | 2.38 ± 0.15 |
| Nickel oxide, joint | Torque (meV/rad) | 0.728 ± 0.012 | Spin model | 0.720 ± 0.006 |
| Crystals | Born tensor (e) | 0.2451 ± 0.0506 | Atomic dipoles alone | 0.3494 ± 0.0178 |

In the [eleven water pairs](assets/experiments/water-response-fit.json), a tensor fitted to oxygen–hydrogen bonds yielded a smaller vector error through its response along the applied field. The graph model reduced the mean transverse error from 0.01861 to 0.01319 e Å (Figure 18d). Five of the 110 training pairs accounted for 96.24% of the squared error in the ordinary least-squares bond fit. A [sensitivity calculation](BENCHMARKS.md#finite-field-response-of-periodic-water) found little change in the Huber fit when these pairs were progressively removed from training.

A charge transported with its ion contributes a multiple of the identity to the Born tensor. Across 293 ions in [fourteen test crystals](assets/experiments/born.json), including this term lowers the mean absolute error in the mean diagonal from 0.565 to 0.421 e. The two fits optimize the atomic dipoles independently, so the traceless contribution can also change (Figure 18f).

#### Spin and lattice motion in nickel oxide

The [nickel oxide calculation](assets/experiments/nio.json) fits the energy and both derivatives on 32-ion cells with sixteen prescribed nickel spins. The torque errors were 0.734 meV/rad for distance-dependent pair exchange and 0.720 meV/rad for a spin network without charge feedback. The force errors separate the models more clearly, especially on the oxygen sites. On those sites the mean absolute error falls from 7.26 to 2.37 meV/Å (Figure 18e). Oxygen positions influence the environment of the nickel spins even though the reference torque acts on nickel alone.

The [joint model](assets/experiments/nio-coupled.json) adds periodic Gaussian charge equilibration and feeds the charge, electrostatic potential, and spin invariants back into the local interactions. All three fits used the same 60 training cells and the same energy, force, and torque targets as the spin model. Across the 20 test cells, the mean absolute energy error was 9.14 ± 0.09 meV per cell. Each initialization gave a smaller force error and a slightly larger torque error than the corresponding spin fit (Table 8).

![Hydroxyl torques and errors in the electric and magnetic responses.](assets/generated/benchmark-errors.png)

**Figure 18. Torques, forces, and electric response on held-out structures.** The same 986 ethanol configurations give the mean hydroxyl torque at 1.80 Å (a) and its residual at 5 Å (b). Grouping by reference torque after fitting gives bins of 98 or 99 frames. The dashed lines mark agreement for predicted torques and zero for prediction minus reference. The polarizability comparison separates isotropic and traceless errors for 32 QM7-X geometries (c). Dipole increments in eleven water cells resolve the components along and across the applied field (d). The nickel oxide comparison covers twenty configurations (e), and the Born charge comparison covers 293 ions in fourteen crystals (f). Panels c, e, and f report mean absolute errors. Markers and whiskers summarize four neural fits for water and three for each other task by the mean and sample standard deviation. Each bond or pair model uses one fit.

### 5.10 Computational cost and scaling

For a bulk system at fixed density and cutoff, the number of directed edges grows linearly with the atom count $`N`$. Surface atoms have fewer neighbors, reducing the average degree in small specimens. The total charge constraint leaves $`N-1`$ independent coordinates, while the dipole response requires three coordinates per site. Direct factorization of either dense matrix takes $`O(N^3)`$ work and $`O(N^2)`$ storage, with $`O(N^2)`$ work for each subsequent right-hand side.

The [timing experiment](MLX_BACKEND_AND_PARITY.md#computational-cost-and-scaling) uses finite nickel oxide clusters at four sizes on an Apple M5 Max. A 4 Å cutoff, two interactions, and sixteen channels fix the local model. The coupled workload adds charge equilibration, induction, spin, and two feedback updates. Each process uses one prepared graph and single precision. A training step differentiates the energy per atom plus 0.1 times the mean squared force and applies Adam at zero learning rate. A MACE reference shares the local graph, two interactions, and sixteen channels per tensor type on the CPU.

![Local and coupled force calculations show different growth of step time with cluster size.](assets/generated/backend-scaling.png)

**Figure 19. Computational cost of local and coupled interactions.** Force evaluation includes the position derivative (a, b), while training also requires the mixed derivative and an optimizer step (c, d). Each point shows the median of five synchronized measurements after two warmup steps. Vertical bars span the measured range at each cluster size, with both axes on logarithmic scales. PyTorch runs on four threads of the central processing unit (CPU) or through Metal Performance Shaders (MPS). MLX runs on the same Metal graphics processor. The MACE curve uses the CPU for the two local workloads.

**Table 9. Median elapsed time in milliseconds for a coupled calculation.** The three implementations use the same coordinates and initial parameters at each size. The cluster shapes and the resulting edge counts change with size.

| Atoms | Task | PyTorch CPU | PyTorch MPS | MLX Metal |
| ---: | --- | ---: | ---: | ---: |
| 32 | Forces | 31.64 | 182.12 | 26.15 |
| 32 | Training | 72.89 | 362.12 | 101.41 |
| 128 | Forces | 97.03 | 166.05 | 29.32 |
| 128 | Training | 225.30 | 331.16 | 102.51 |
| 512 | Forces | 739.17 | 340.36 | 162.81 |
| 512 | Training | 2,147.48 | 790.56 | 621.56 |
| 1,024 | Forces | 4,201.76 | 1,149.56 | 826.11 |
| 1,024 | Training | 12,687.27 | 3,046.46 | 3,225.56 |

The 1,024-atom cluster contains 21,240 directed edges. Its local force calculation took 62.13 ms for E3-miu-GNN and 195.14 ms for MACE on four CPU threads. Adding charge equilibration, induction, spin, and feedback increased the E3-miu-GNN time to 4,201.76 ms. On MLX the corresponding throughput fell from 101,660 to 1,240 atoms per second.

Doubling the atom count from 512 to 1,024 increased the local force time on MLX by a factor of 1.48 and the coupled time by 5.07. The corresponding training ratios were 1.39 and 5.19. Training through forces differentiates both dense solves a second time. For 1,024 atoms the MLX allocator recorded a peak of 756 MiB for the local training step and 9,156 MiB for the coupled step.

## 6. Discussion

### 6.1 Symmetry and the angular information in a message

The angle and torsion experiments distinguish the order of a tensor from the number of atoms that enter a scalar. In a three-site angle, squaring a sum of two polar vectors generates a cross term between the outer atoms. The same rank-one representation can sense a dihedral angle when a vector from the far end of the central bond reaches a second neighbor sum. The extra information in the latter case comes from the order of the contractions.

In the short-cutoff graph for ethanol, rotating the hydroxyl group about the carbon–oxygen bond leaves the axial projection of the oxygen–hydrogen bond unchanged. Its transverse component rotates at fixed length, so the oxygen site needs a second transverse direction to resolve the torsion. A carbon–hydrogen bond at the opposite end of the axis supplies that reference. The scalar energy first receives the correlation between these two directions in the third interaction.

Extending the cutoff adds edges between the two groups whose lengths change with the same torsion. Those distances account for the increase in two-layer torque as the cutoff grows. Even at fixed depth, the pairs admitted by the graph determine which angular correlations a given contraction can resolve.

The two architectures in Table 7 differ in how they form these contractions. For one allowed coupling through a fixed bond harmonic, a channelwise product requires $`C`$ coefficients. A general linear map between two sets of $`C`$ channels can use $`C^2`$. E3-miu-GNN mixes scalar channels and applies learned projections in selected vector products, whereas MACE forms higher-order products of neighbor sums within a single interaction [11]. Each additional intermediate field must be stored or recomputed when evaluating higher derivatives. The scalar networks, graph depth, and nonlocal linear systems also contribute to the total cost.

### 6.2 Coupling and identifiability

Two potentials that reproduce the same spin energies on a family of configurations can predict different forces or torques. For a collinear pair the antisymmetric exchange energy vanishes for every choice of Dzyaloshinskii–Moriya vector. A transverse variation at fixed bond coefficient gives

```math
\delta U_{\rm DMI}
 =\delta\mathbf S_i\cdot(\mathbf S_j\times\mathbf D_{ij}),
 \qquad
 \mathbf H_{i,\rm DMI}=\mathbf D_{ij}\times\mathbf S_j.
```

The effective field probes the component of the interaction perpendicular to the neighboring spin. Rotating the common spin axis exposes a different projection even when the observed configurations remain collinear. Measurements at several bond lengths also constrain how this interaction varies with atomic positions. In the coupled model that derivative includes the dependence of the interaction coefficient on the atomic features.

In nickel oxide the pair and graph models give similar mean errors for the spin torque, yet they predict markedly different forces on oxygen. A torque probes spin rotation at fixed geometry, whereas the oxygen force probes the dependence of exchange on the ligand environment.

The effect of feedback depends on which parameters remain free. With the [joint weights held fixed](BENCHMARKS.md#charge-transfer-and-magnetic-order-in-one-energy), suppressing the electrical inputs to the modulation layers changed the predicted force components by 13.97 meV/Å on average. Suppressing the magnetic inputs changed them by 2.55 meV/Å. Refitting without the charge sector raised the mean force error by just 0.08 meV/Å. The sensitivity of a fitted force to one input can therefore exceed the change in accuracy after retraining.

The electric response to spin rotation isolates a coupling that survives even when the ions are fixed. In the four-site calculation, the relative orientation of the spins changes site electronegativities and hence the dipole. In the reciprocal calculation, the electric field redistributes charge and thereby changes the effective magnetic field. Either measurement would constrain the sign and strength of this coupling.

The same ambiguity has a geometric origin in the relaxation of a polar crystal. In the metric defined by the inverse force constants, elastic softening and ionic polarizability measure the squared lengths of the strain force and mode charge. The internal piezoelectric increment measures their inner product. Reversing one of these vectors changes the sign of the increment while preserving both diagonal responses. The mixed measurement thus determines a relative orientation that the two diagonal measurements leave free.

### 6.3 Boundary conditions in a response calculation

The normalization of a response and the electrostatic boundary condition enter at different points in the calculation. A slab of fixed area acquires extra volume when the vacuum region grows, so a reported bulk susceptibility decreases even when the microscopic dipole is unchanged. For a longitudinal vibration, the dimensionality of the Coulomb kernel changes the electric field itself. The finite sheet limit in Figure 16 follows from its Green function and cannot be obtained by rescaling a bulk amplitude by the cell height.

The order of the frequency limits distinguishes several measurements at nominally low energy. In an insulator the perturbation can be slow relative to electronic transitions while the ions remain effectively fixed. Relaxing the ions adds the mode sum of Section 3.9. Retaining a finite observation width moves the argument of the electronic response away from the real axis. Matching a low-energy spectrum to a static tensor requires the same ionic constraint, electrostatic boundary, and field normalization in both calculations.

### 6.4 Limitations and scope

**Charge equilibration.** A single total charge constraint allows charge to move between fragments even after their electronic densities cease to overlap. For sites of different electronegativity the equilibrium transfer can remain finite as their mutual Coulomb interaction vanishes [60]. The product of transferred charge and separation then couples to an external field, which can lead to excessive polarizabilities in extended insulators [61]. Dense charge and dipole factorizations impose cubic cost and quadratic storage at large system size.

**Macroscopic electric response.** The bulk strain derivative uses the reference volume and retains the affine motion of a preexisting dipole. On a continuous insulating branch, subtracting that motion gives the proper zero-field piezoelectric tensor. The default periodic charge model couples to a uniform field along open directions. Transport along a lattice vector requires an explicit choice of polarization branch.

A global charge constraint leaves long-wavelength fluctuations free to screen a longitudinal field. In three dimensions a finite local charge susceptibility can generate a dielectric term proportional to $`|\mathbf q|^{-2}`$. The finite splitting of longitudinal and transverse optical modes imposed at the zone center assumes an insulating electronic response. In a charge-equilibrated system this correction and the small-wave-vector limit can describe different electrical boundaries.

**Feedback and magnetic order.** Each charge solve is stationary for the atomic state supplied to it. The two damped updates define a finite map, whereas a variational fixed point requires joint stationarity of all coupled variables. Reversing the vector chirality of a spin pair preserves scalar alignment but can change its antisymmetric exchange energy. A direct electric polarization driven by a spin current would require a polar coupling to the oriented spin pair.

**Recurrent tensor channels.** Starting from scalars, the first interaction produces no axial feature, and a scalar update can first use the second axial state in the third interaction. A two-layer local energy can miss the torsion of a sparsely connected chain (Figure 18). The standard state propagates tensors through degree two and optionally carries an odd degree-three channel. Pseudoscalars, odd quadrupoles, even degree-three tensors, and degree-four harmonics have no independent recurrent channels. The elastic model forms its degree-four contribution from the bond directions at readout.

**Optical spectra.** The excitonic surrogate represents bright absorption with a fitted bound line and a causal continuum. An optional separable interaction acts in the subspace spanned by transition dipoles, whereas the microscopic Bethe–Salpeter kernel couples individual pairs of electronic transitions [5]. Products of retarded factors in the second-harmonic surrogate obey permutation and inversion laws and can share a resonance. Resolving the individual interband and intraband interference terms of a microscopic length-gauge calculation [47] requires additional transition matrix elements.

**Orbital derivatives.** The default orbital model retains the positions of orbital centers and sets the residual position matrix $`B^a`$ to zero. On-site transitions between $`s`$ and $`p`$ or $`p`$ and $`d`$ orbitals then lose their intra-atomic dipole contribution. Inferring a position matrix from a velocity requires a common projected Hamiltonian and position operator. The finite orbital space limits the oscillator strength that this representation can recover.

In a nonorthogonal basis the symmetric overlap correction removes the dependence of the short-range scattering matrix on the energy origin. Transitions between states of unequal energy also probe the anti-Hermitian part of the basis connection, which the overlap derivative leaves undetermined. Their matrix elements then depend on how the orbital frame follows the ions.

**Training coverage.** The [two distributed potentials](../models/README.md) contain fitted short-range parameters. The targeted fits in Tables 7 and 8 use independent parameters for each experimental system. The partitions cover two molecular trajectories, two nested QM7-X samples, and three periodic tasks. The Neo collections provide no direct targets for full stiffness tensors, frequency-resolved linear, excitonic or second-harmonic spectra, real-space orbital blocks, or electron–phonon matrix elements. The corresponding numerical examples probe transformation laws, spectral constraints, and derivatives at specified parameters.

## 7. Conclusion

E3-miu-GNN describes local bonding and charge, dipole, and spin interactions through a common differentiable energy. Its parity-resolved messages allow a magnetic order parameter and a polar displacement to enter the same calculation with different transformation laws. The short-cutoff ethanol experiment locates the interaction at which the local energy first senses a torsion. In nickel oxide the force on oxygen distinguishes two descriptions that predict similar spin torques.

The response to one perturbation supplies information about another when both derivatives share an electronic or vibrational state. Transported site charge contributes to the trace of a Born tensor, and the same tensor sets the electric field of a polar vibration. The internal piezoelectric response measures a correlation between mode charge and strain force that neither the elastic nor the dielectric response determines separately. These examples identify which observations constrain the couplings between atomic geometry, charge transfer, and magnetic order.

## Code, data and attribution

The [E3-miu-GNN software](../E3_miu_GNN.py) is the work of Yufeng Zhan and Guohua Hu [29]. The [kernel index](../kernel/README.md) maps the governing equations to the implementations used in the [numerical calculations](REPRODUCIBILITY.md). For the subsets of the [source collections](DATASETS.md) used in Section 5.9, the [fitting protocols](BENCHMARKS.md#reproducing-the-fits) specify the partitions, optimization schedules, and evaluation metrics.

## Acknowledgments

Yufeng Zhan thanks Professors Yoshitada Morikawa, Ikutaro Hamada, and Harry H. Halim for their guidance and advice.

## Appendix A. Fixed-basis Hamiltonian supervision

Older checkpoints can contain a graph-level readout of a real symmetric matrix in a prescribed basis. Because pooling scalar features gives the same matrix after rotation or site permutation, training examples must share a fixed orbital order and orientation. The deprecated wavefunction alignment loss (WALoss) compares eigenvalues and mixing coefficients in this frame using the [sign and degeneracy conventions](PHYSICS.md#implemented-aligned-objective). The real-space blocks in Section 3.11 instead transform with the local orbital basis at each atom.

## References

1. P. Hohenberg and W. Kohn. [Inhomogeneous Electron Gas](https://doi.org/10.1103/PhysRev.136.B864). *Physical Review* **136**, B864–B871 (1964).
2. W. Kohn and L. J. Sham. [Self-Consistent Equations Including Exchange and Correlation Effects](https://doi.org/10.1103/PhysRev.140.A1133). *Physical Review* **140**, A1133–A1138 (1965).
3. J. P. Perdew and M. Levy. [Physical Content of the Exact Kohn-Sham Orbital Energies: Band Gaps and Derivative Discontinuities](https://doi.org/10.1103/physrevlett.51.1884). *Physical Review Letters* **51**, 1884–1887 (1983).
4. L. J. Sham and M. Schlüter. [Density-Functional Theory of the Energy Gap](https://doi.org/10.1103/physrevlett.51.1888). *Physical Review Letters* **51**, 1888–1891 (1983).
5. G. Onida, L. Reining, and A. Rubio. [Electronic excitations: density-functional versus many-body Green’s-function approaches](https://doi.org/10.1103/revmodphys.74.601). *Reviews of Modern Physics* **74**, 601–659 (2002).
6. S. L. Dudarev et al. [Electron-energy-loss spectra and the structural stability of nickel oxide: An LSDA+U study](https://doi.org/10.1103/physrevb.57.1505). *Physical Review B* **57**, 1505–1509 (1998).
7. K. T. Schütt, O. T. Unke, and M. Gastegger. [Equivariant message passing for the prediction of tensorial properties and molecular spectra](https://proceedings.mlr.press/v139/schutt21a.html). *Proceedings of the 38th International Conference on Machine Learning*, PMLR **139**, 9377–9388 (2021).
8. S. Batzner et al. [E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials](https://doi.org/10.1038/s41467-022-29939-5). *Nature Communications* **13**, 2453 (2022).
9. M. Geiger and T. Smidt. [e3nn: Euclidean Neural Networks](https://arxiv.org/abs/2207.09453). Preprint, arXiv 2207.09453 (2022).
10. Y.-L. Liao and T. Smidt. [Equiformer: Equivariant Graph Attention Transformer for 3D Atomistic Graphs](https://openreview.net/forum?id=_efamP7PSjg). *International Conference on Learning Representations* (2023).
11. I. Batatia et al. [MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://doi.org/10.52202/068431-0830). *Advances in Neural Information Processing Systems* **35**, 11423–11436 (2022).
12. A. Musaelian et al. [Learning local equivariant representations for large-scale atomistic dynamics](https://doi.org/10.1038/s41467-023-36329-y). *Nature Communications* **14**, 579 (2023).
13. Y. Park et al. [Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations](https://doi.org/10.1021/acs.jctc.4c00190). *Journal of Chemical Theory and Computation* **20**, 4857–4868 (2024).
14. A. K. Rappé and W. A. Goddard III. [Charge equilibration for molecular dynamics simulations](https://doi.org/10.1021/j100161a070). *The Journal of Physical Chemistry* **95**, 3358–3363 (1991).
15. T. W. Ko et al. [A fourth-generation high-dimensional neural network potential with accurate electrostatics including non-local charge transfer](https://doi.org/10.1038/s41467-020-20427-2). *Nature Communications* **12**, 398 (2021).
16. O. T. Unke et al. [SpookyNet: Learning force fields with electronic degrees of freedom and nonlocal effects](https://doi.org/10.1038/s41467-021-27504-0). *Nature Communications* **12**, 7273 (2021).
17. A. Gao and R. C. Remsing. [Self-consistent determination of long-range electrostatics in neural network potentials](https://doi.org/10.1038/s41467-022-29243-2). *Nature Communications* **13**, 1572 (2022).
18. B. Cheng. [Cartesian atomic cluster expansion for machine learning interatomic potentials](https://doi.org/10.1038/s41524-024-01332-4). *npj Computational Materials* **10**, 157 (2024).
19. B. Cheng. [Latent Ewald summation for machine learning of long-range interactions](https://doi.org/10.1038/s41524-025-01577-7). *npj Computational Materials* **11**, 80 (2025).
20. B. Deng et al. [CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling](https://doi.org/10.1038/s42256-023-00716-3). *Nature Machine Intelligence* **5**, 1031–1041 (2023).
21. T. Yang et al. [Deep learning illuminates spin and lattice interaction in magnetic materials](https://doi.org/10.1103/physrevb.110.064427). *Physical Review B* **110**, 064427 (2024).
22. H. Yu et al. [Spin-dependent graph neural network potential for magnetic materials](https://doi.org/10.1103/physrevb.109.144426). *Physical Review B* **109**, 144426 (2024).
23. Z. Yuan et al. [Equivariant neural network force fields for magnetic materials](https://doi.org/10.1007/s44214-024-00055-3). *Quantum Frontiers* **3**, 8 (2024).
24. H. Li et al. [Deep-learning density functional theory Hamiltonian for efficient ab initio electronic-structure calculation](https://doi.org/10.1038/s43588-022-00265-6). *Nature Computational Science* **2**, 367–377 (2022).
25. X. Gong et al. [General framework for E(3)-equivariant neural network representation of density functional theory Hamiltonian](https://doi.org/10.1038/s41467-023-38468-8). *Nature Communications* **14**, 2848 (2023).
26. Y. Zhong et al. [Transferable equivariant graph neural networks for the Hamiltonians of molecules and solids](https://doi.org/10.1038/s41524-023-01130-4). *npj Computational Materials* **9**, 182 (2023).
27. J. Deslippe et al. [BerkeleyGW: A massively parallel computer package for the calculation of the quasiparticle and optical properties of materials and nanostructures](https://doi.org/10.1016/j.cpc.2011.12.006). *Computer Physics Communications* **183**, 1269–1289 (2012).
28. S. Poncé et al. [EPW: Electron–phonon coupling, transport and superconducting properties using maximally localized Wannier functions](https://doi.org/10.1016/j.cpc.2016.07.028). *Computer Physics Communications* **209**, 116–133 (2016).
29. Y. Zhan and G. Hu. [E3-miu-GNN, Socket-v6](https://github.com/FonaTech/E3-miu-GNN/tree/Advanced-Release). Research software (2026).
30. I.-C. Yeh and M. L. Berkowitz. [Ewald summation for systems with slab geometry](https://doi.org/10.1063/1.479595). *The Journal of Chemical Physics* **111**, 3155–3162 (1999).
31. B. T. Thole. [Molecular polarizabilities calculated with a modified dipole interaction](https://doi.org/10.1016/0301-0104(81)85176-2). *Chemical Physics* **59**, 341–350 (1981).
32. E. Caldeweyher et al. [A generally applicable atomic-charge dependent London dispersion correction](https://doi.org/10.1063/1.5090222). *The Journal of Chemical Physics* **150**, 154122 (2019).
33. E. Caldeweyher et al. [Extension and evaluation of the D4 London-dispersion model for periodic systems](https://doi.org/10.1039/d0cp00502a). *Physical Chemistry Chemical Physics* **22**, 8499–8512 (2020).
34. T. Moriya. [Anisotropic Superexchange Interaction and Weak Ferromagnetism](https://doi.org/10.1103/physrev.120.91). *Physical Review* **120**, 91–98 (1960).
35. S. Rohart and A. Thiaville. [Skyrmion confinement in ultrathin film nanostructures in the presence of Dzyaloshinskii-Moriya interaction](https://doi.org/10.1103/physrevb.88.184422). *Physical Review B* **88**, 184422 (2013).
36. H. Yang et al. [Anatomy of Dzyaloshinskii-Moriya Interaction at Co/Pt Interfaces](https://doi.org/10.1103/physrevlett.115.267210). *Physical Review Letters* **115**, 267210 (2015).
37. E. Perez et al. [FiLM: Visual Reasoning with a General Conditioning Layer](https://doi.org/10.1609/aaai.v32i1.11671). *Proceedings of the AAAI Conference on Artificial Intelligence* **32** (2018).
38. R. D. King-Smith and D. Vanderbilt. [Theory of polarization of crystalline solids](https://doi.org/10.1103/physrevb.47.1651). *Physical Review B* **47**, 1651–1654 (1993).
39. X. Gonze and C. Lee. [Dynamical matrices, Born effective charges, dielectric permittivity tensors, and interatomic force constants from density-functional perturbation theory](https://doi.org/10.1103/physrevb.55.10355). *Physical Review B* **55**, 10355–10368 (1997).
40. D. Vanderbilt. [Berry-phase theory of proper piezoelectric response](https://doi.org/10.1016/s0022-3697(99)00273-5). *Journal of Physics and Chemistry of Solids* **61**, 147–151 (2000).
41. X. Wu, D. Vanderbilt, and D. R. Hamann. [Systematic treatment of displacements, strains, and electric fields in density-functional perturbation theory](https://doi.org/10.1103/physrevb.72.035105). *Physical Review B* **72**, 035105 (2005).
42. S. Baroni et al. [Phonons and related crystal properties from density-functional perturbation theory](https://doi.org/10.1103/revmodphys.73.515). *Reviews of Modern Physics* **73**, 515–562 (2001).
43. R. Kubo. [Statistical-Mechanical Theory of Irreversible Processes. I. General Theory and Simple Applications to Magnetic and Conduction Problems](https://doi.org/10.1143/JPSJ.12.570). *Journal of the Physical Society of Japan* **12**, 570–586 (1957).
44. P. Cudazzo, I. V. Tokatly, and A. Rubio. [Dielectric screening in two-dimensional insulators: Implications for excitonic and impurity states in graphane](https://doi.org/10.1103/physrevb.84.085406). *Physical Review B* **84**, 085406 (2011).
45. F. Bassani and V. Lucarini. [General properties of optical harmonic generation from a simple oscillator model](https://doi.org/10.1007/bf03185520). *Il Nuovo Cimento D* **20**, 1117–1125 (1998).
46. D. A. Kleinman. [Nonlinear Dielectric Polarization in Optical Media](https://doi.org/10.1103/PhysRev.126.1977). *Physical Review* **126**, 1977–1979 (1962).
47. C. Aversa and J. E. Sipe. [Nonlinear optical susceptibilities of semiconductors: Results with a length-gauge analysis](https://doi.org/10.1103/PhysRevB.52.14636). *Physical Review B* **52**, 14636–14645 (1995).
48. J. C. Slater and G. F. Koster. [Simplified LCAO Method for the Periodic Potential Problem](https://doi.org/10.1103/physrev.94.1498). *Physical Review* **94**, 1498–1524 (1954).
49. F. Giustino. [Electron-phonon interactions from first principles](https://doi.org/10.1103/revmodphys.89.015003). *Reviews of Modern Physics* **89**, 015003 (2017).
50. T. Frederiksen et al. [Inelastic transport theory from first principles: Methodology and application to nanoscale devices](https://doi.org/10.1103/physrevb.75.205413). *Physical Review B* **75**, 205413 (2007).
51. C. Verdi and F. Giustino. [Fröhlich Electron-Phonon Vertex from First Principles](https://doi.org/10.1103/PhysRevLett.115.176401). *Physical Review Letters* **115**, 176401 (2015).
52. T. Sohier, M. Calandra, and F. Mauri. [Two-dimensional Fröhlich interaction in transition-metal dichalcogenide monolayers: Theoretical modeling and first-principles calculations](https://doi.org/10.1103/physrevb.94.085415). *Physical Review B* **94**, 085415 (2016).
53. M. Royo and M. Stengel. [Exact Long-Range Dielectric Screening and Interatomic Force Constants in Quasi-Two-Dimensional Crystals](https://doi.org/10.1103/physrevx.11.041027). *Physical Review X* **11**, 041027 (2021).
54. S. Poncé et al. [Long-range electrostatic contribution to electron-phonon couplings and mobilities of two-dimensional and bulk materials](https://doi.org/10.1103/physrevb.107.155424). *Physical Review B* **107**, 155424 (2023).
55. K. Choudhary et al. [High-throughput density functional perturbation theory and machine learning predictions of infrared, piezoelectric, and dielectric responses](https://doi.org/10.1038/s41524-020-0337-2). *npj Computational Materials* **6**, 64 (2020).
56. J. Hoja et al. [QM7-X, a comprehensive dataset of quantum-mechanical properties spanning the chemical space of small organic molecules](https://doi.org/10.1038/s41597-021-00812-2). *Scientific Data* **8**, 43 (2021).
57. A. Kabylda et al. [Molecular Simulations with a Pretrained Neural Network and Universal Pairwise Force Fields](https://doi.org/10.1021/jacs.5c09558). *Journal of the American Chemical Society* **147**, 33723–33734 (2025).
58. L. Barroso-Luque et al. [The Open Materials 2024 (OMat24) inorganic materials dataset and models](https://doi.org/10.1038/s43588-026-00996-w). *Nature Computational Science* **6**, 642–652 (2026).
59. A. S. Christensen and O. A. von Lilienfeld. [On the role of gradients for machine learning of molecular energies and forces](https://doi.org/10.1088/2632-2153/abba6f). *Machine Learning: Science and Technology* **1**, 045018 (2020).
60. J. Chen and T. J. Martínez. [QTPIE: Charge transfer with polarization current equalization. A fluctuating charge model with correct asymptotics](https://doi.org/10.1016/j.cplett.2007.02.065). *Chemical Physics Letters* **438**, 315–320 (2007).
61. G. Lee Warren, J. E. Davis, and S. Patel. [Origin and control of superlinear polarizability scaling in chemical potential equalization methods](https://doi.org/10.1063/1.2872603). *The Journal of Chemical Physics* **128**, 144110 (2008).
