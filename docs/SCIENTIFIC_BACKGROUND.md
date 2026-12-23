# Electronic structure and coupled atomic response

A tunneling electron changes the charge of a semiconductor. An absorbed photon can transfer an electron between bands while leaving the crystal neutral. Both experiments probe electronic excitations, yet the energy assigned to a gap depends on which process the experiment measures.

A force measurement also depends on which degrees of freedom can respond as an atom moves. Electrons can redistribute during the displacement, and the resulting electric field can act on atoms many bonds away. In a magnetic material the force can also depend on how neighboring spins align. E3-miu-GNN uses the atomic environment to describe local bonding and retains the collective variables that can change the energy at fixed geometry.

## Electronic ground states and atomic forces

In the Born–Oppenheimer approximation, the electrons adjust to a specified set of nuclear positions $`R=\{\mathbf r_i\}`$. For fixed nuclear charges and $`N`$ electrons at zero temperature, the lowest electronic energy defines a potential surface for the nuclei. Writing $`E_{\mathrm{nn}}`$ for the repulsion between nuclei gives

```math
U(R,N)=E_{\mathrm{nn}}(R)+
\min_{\Psi\in\mathcal A_N,\ \langle\Psi|\Psi\rangle=1}
\langle\Psi|\widehat H_{\mathrm{el}}(R)|\Psi\rangle .
```

The space $`\mathcal A_N`$ contains antisymmetric electronic states. The electronic Hamiltonian includes the kinetic energy of the electrons, their mutual repulsion and their attraction to the nuclei. Moving a nucleus changes both the potential acting on the electrons and its repulsion from the other nuclei.

When a nucleus moves, both the electronic Hamiltonian and its minimizing state $`\Psi_0`$ change. The first variation of the energy vanishes for changes in the state that preserve its normalization at a smooth electronic minimum. In a complete basis the force on atom $`i`$ then follows directly from the explicit coordinate dependence of the Hamiltonian,

```math
\mathbf F_i=-\nabla_i E_{\mathrm{nn}}
-\langle\Psi_0|\nabla_i\widehat H_{\mathrm{el}}|\Psi_0\rangle .
```

A second displacement changes the force through the response of the electronic state to the first displacement. This electronic contribution enters the force constants that determine lattice vibrations. If the orbitals move with the atoms, differentiating their matrix elements also requires the [motion of the basis](QUANTUM_BAND_AND_EPC.md#displacement-derivative-in-a-nonorthogonal-basis).

### Density and orbital energies

[Hohenberg and Kohn](https://doi.org/10.1103/physrev.136.b864) showed that minimizing a functional of the electron density yields the ground-state energy. [Kohn and Sham](https://doi.org/10.1103/physrev.140.a1133) introduced an auxiliary system of independent electrons with the same density. In density functional theory (DFT), the spin-independent form of the resulting orbital equations is

```math
\begin{aligned}
\left[-\frac{\hbar^2}{2m_e}\nabla^2+v_{\mathrm{eff}}(\mathbf x)\right]
 \phi_j(\mathbf x)&=\epsilon_j\phi_j(\mathbf x),\\
n(\mathbf x)&=\sum_j f_j|\phi_j(\mathbf x)|^2,\qquad
\int n(\mathbf x)\,d^3x=N .
\end{aligned}
```

The occupations $`f_j`$ include the chosen spin multiplicity. An electron at $`\mathbf x`$ experiences the nuclear potential and the electrostatic potential of the electron density. The exchange and correlation functional supplies the remaining contribution to the effective potential,

```math
v_{\mathrm{eff}}=v_{\mathrm{nuc}}+v_{\mathrm H}+v_{\mathrm{xc}},
\qquad
v_{\mathrm{xc}}(\mathbf x)=
\frac{\delta E_{\mathrm{xc}}[n]}{\delta n(\mathbf x)} .
```

Self-consistency requires the occupied orbitals to reproduce the density that generated their potential. The Hartree potential contributes twice the classical electrostatic energy of the electron density to the sum of occupied eigenvalues. The sum also contains $`\int n v_{\mathrm{xc}}\,d^3x`$, while the energy functional contains $`E_{\mathrm{xc}}[n]`$. For a local multiplicative potential, the total energy follows by restoring the correct weights,

```math
\begin{aligned}
E_{\mathrm H}[n]&=\tfrac12\int n(\mathbf x)v_{\mathrm H}(\mathbf x)\,d^3x,\\
U&=E_{\mathrm{nn}}+\sum_j f_j\epsilon_j-E_{\mathrm H}[n]
+E_{\mathrm{xc}}[n]-\int n(\mathbf x)v_{\mathrm{xc}}(\mathbf x)\,d^3x .
\end{aligned}
```

Forces sample the variation of the entire energy functional. Resolving an optical excitation also requires the relative energies and symmetries of the states that exchange the photon. These enter the calculation through the [orbital matrix elements](QUANTUM_BAND_AND_EPC.md) and the transition operator.

### Distinct meanings of the gap

At fixed nuclear positions, removing an electron costs the ionization energy $`I`$, and adding one releases the electron affinity $`A`$. The difference measures the separation between the electron removal and addition thresholds. For an isolated system the fundamental gap is

```math
\begin{aligned}
I&=U(R,N-1)-U(R,N),\\
A&=U(R,N)-U(R,N+1),\\
E_g^{\mathrm{fund}}&=I-A
=U(R,N+1)+U(R,N-1)-2U(R,N).
\end{aligned}
```

The occupied and empty levels of a single Kohn–Sham calculation belong to the same electron count. Crossing an integer in particle number can shift the exact multiplicative exchange and correlation potential by a constant. [Perdew and Levy](https://doi.org/10.1103/physrevlett.51.1884) and [Sham and Schlüter](https://doi.org/10.1103/physrevlett.51.1888) identified the corresponding discontinuity $`\Delta_{\mathrm{xc}}`$ in the relation

```math
E_g^{\mathrm{fund}}=\epsilon_{\mathrm L}-\epsilon_{\mathrm H}
+\Delta_{\mathrm{xc}} .
```

Here $`\mathrm H`$ and $`\mathrm L`$ label the highest occupied and lowest unoccupied orbitals of the $`N`$-electron system. A generalized Kohn–Sham calculation can use a nonlocal operator. In an extended solid, its band gap equals the [fundamental gap of the chosen approximate functional](https://doi.org/10.1073/pnas.1621352114) when the operator varies continuously and the added charge delocalizes.

In a crystal, the energy of a transition also depends on the momentum available to the electron and hole. Let $`E_v(\mathbf k)`$ and $`E_c(\mathbf k)`$ be quasiparticle removal and addition energies on a common scale. An electron and a hole can reach their respective band extrema at different wave vectors. A photon with negligible crystal momentum selects a vertical transition,

```math
\begin{aligned}
E_g^{\mathrm{qp}}&=\min_{\mathbf k,c}E_c(\mathbf k)
-\max_{\mathbf k,v}E_v(\mathbf k),\\
E_g^{\mathrm{dir}}&=\min_{\mathbf k,v,c}
\left[E_c(\mathbf k)-E_v(\mathbf k)\right]
\ge E_g^{\mathrm{qp}} .
\end{aligned}
```

A phonon can supply the momentum difference between two band extrema. In [indirect absorption in silicon](https://doi.org/10.1103/physrevlett.108.167402), absorbing a phonon lowers the photon energy needed for the transition by the phonon energy. Emitting a phonon raises it by the same amount. The population of the assisting mode changes with temperature.

An attractive electron–hole interaction can bind a neutral excitation below the continuum at the same total momentum. For a bound state $`S`$ of energy $`E_S`$, the binding energy is $`E_{\mathrm{cont}}-E_S`$ in that sector. The incident polarization selects states with a nonzero transition amplitude, so the lowest neutral excitation can be optically dark.

A measurement on monolayer MoSe₂ illustrates the separation of these energies. [Ugeda and colleagues](https://doi.org/10.1038/nmat4061) studied a monolayer on bilayer graphene and measured a single-particle gap of 2.18 ± 0.04 eV by tunneling spectroscopy at 5 K. The photoluminescence peak lay at 1.63 ± 0.01 eV at 77 K. Using that peak as the low-temperature optical transition, the authors inferred an exciton binding energy of 0.55 ± 0.04 eV.

Substrate screening changes both the charge addition energy and the attraction between the excited electron and the hole. The [band edge, vertical continuum and neutral resonance](OPTICAL_RESPONSE.md#transition-energies-and-electronic-character) can then shift by different amounts in the same specimen.

### Localized electrons and the source of a label

In a transition metal compound, two arrangements of the local moments can have the same composition and nuclear coordinates. The energy difference depends on how the electronic calculation treats localized orbitals. The rotationally invariant correction of [Dudarev and colleagues](https://doi.org/10.1103/physrevb.57.1505) adds an occupation-dependent term to the density functional,

```math
E_{\mathrm{DFT}+U}-E_{\mathrm{DFT}}
=\frac{U_{\mathrm{eff}}}{2}
\sum_{I,\sigma}\mathrm{Tr}
\left[n_{I\sigma}(I_d-n_{I\sigma})\right],
\qquad U_{\mathrm{eff}}=U-J .
```

The occupation matrix $`n_{I\sigma}`$ acts in the correlated subspace of site $`I`$ and spin $`\sigma`$, with identity $`I_d`$. An eigenvalue $`p`$ contributes $`p(1-p)`$ inside the trace. This factor vanishes at empty and full occupation and reaches its maximum at half filling. Rotating the basis within a fixed subspace preserves the trace. Changing the projector that defines the subspace can change the occupations themselves.

An [elemental energy offset](MULTISOURCE_AND_CALIBRATION.md#aligning-energies-at-fixed-composition) adds the same constant to every structure of a given composition. This constant cancels from both a force and the energy difference between two magnetic orderings. A change in the exchange splitting survives the subtraction, which makes the functional, projectors and interaction parameters part of the reference for magnetic energies.

## Orbital mixing near a band crossing

A small error in an electronic energy can accompany a large change in the orbital character of the corresponding state. In an orthonormal basis, let $`H_*`$ be a Hermitian reference Hamiltonian and $`\Delta H`$ a Hermitian perturbation. The variational bounds on the ordered eigenvalues give

```math
|\widehat\epsilon_i-\epsilon_i^*|
\leq \|\Delta H\|_2\leq\|\Delta H\|_{\mathrm F}.
```

The operator norm bounds the largest possible change in the energy expectation of a normalized state. The Frobenius norm accumulates errors over the full matrix and equals $`K\delta`$ when all entries of a $`K\times K`$ residual have magnitude $`\delta`$. The orientation of the perturbation in the reference basis determines which states mix. For an isolated level $`i`$, first-order perturbation theory gives the amplitude of reference state $`j`$ in its perturbed eigenvector,

```math
c_{j\leftarrow i}\simeq
\frac{\langle u_j^*|\Delta H|u_i^*\rangle}
{\epsilon_i^*-\epsilon_j^*},\qquad j\ne i .
```

Near an avoided crossing, even a weak coupling can mix the two orbitals. Place the energy origin midway between levels separated by $`\Delta\gt 0`$. A real off-diagonal matrix element $`t`$ changes their separation and rotates the orbital basis through an angle $`\theta`$,

```math
\begin{gathered}
H=\begin{pmatrix}-\Delta/2&t\\ t&\Delta/2\end{pmatrix},\\
E_+-E_-=\sqrt{\Delta^2+4t^2},\qquad
|\tan 2\theta|=\frac{2|t|}{\Delta}.
\end{gathered}
```

For $`|t|\ll\Delta`$, each energy moves by approximately $`t^2/\Delta`$, while the mixing amplitude grows as $`|t|/\Delta`$. If a third state couples optically to just one of the original orbitals, mixing transfers some of its oscillator strength to the other. At exact degeneracy an arbitrary unitary rotation within the multiplet preserves the eigenspace projector. The total transition strength into that subspace is independent of the orbital labels.

Localized atomic orbitals generally overlap, so the metric $`S`$ enters the eigenproblem $`HC_n=\epsilon_n SC_n`$. Displacing a nucleus changes the overlap as well as the Hamiltonian. For a positive definite metric and an isolated level normalized by $`C_n^\dagger SC_n=1`$, the first-order shift becomes

```math
\delta\epsilon_n=C_n^\dagger(\delta H-\epsilon_n\,\delta S)C_n .
```

A change of energy origin by $`c`$ adds $`cS`$ to $`H`$ and $`c`$ to every eigenvalue. The extra $`c\,\delta S`$ then cancels from the derivative. For transitions between different levels, [motion of the orbital basis](https://doi.org/10.1103/physrevb.75.205413) can also mix states, as in the [electron–phonon matrix element](QUANTUM_BAND_AND_EPC.md#displacement-derivative-in-a-nonorthogonal-basis). The common orbital order, phase convention and metric determine how a matrix residual translates into a change in electronic states.

## Local machine-learning interatomic potentials

The electronic ground state depends on all the nuclei. In many materials a distortion of a coordination shell has its largest effect on nearby bonds. A local potential exploits this spatial structure by learning a sum of atomic contributions,

```math
U_{\mathrm{local}}(R)=\sum_i\varepsilon_{z_i}
\left(\mathcal N_i^{r_c}\right).
```

Here $`z_i`$ denotes the species, and $`\mathcal N_i^{r_c}`$ contains the neighbors within a cutoff radius $`r_c`$, including periodic images. In a bulk crystal at fixed density the number of neighbors per site stays bounded as the cell grows. Repeated exchanges of information between atoms extend the effective range along paths through the graph.

### Correlations between neighbors

The energy of a bent bond pair can vary even when both bond lengths remain fixed. A vector sum retains the angle between the two directions through its squared length. With invariant weights $`w_{ij}`$ and unit bond directions $`\mathbf u_{ij}`$, the angular term appears explicitly,

```math
\left\|\sum_j w_{ij}\mathbf u_{ij}\right\|^2
=\sum_j w_{ij}^2
+2\sum_{j\lt k}w_{ij}w_{ik}\cos\theta_{jik}.
```

The cross term couples two neighbors through their central atom, giving a three-body scalar even though each summand depends on one bond. For two opposite bonds the vector sum vanishes. Their common axis still contributes to the [anisotropy of the second moment](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace).

### Charge redistribution beyond the graph

Two sites can exchange charge even when no path between them fits within the available message-passing steps. In [charge equilibration](https://doi.org/10.1021/j100161a070), each site has a chemical potential that changes as it gains or loses charge. A neutral pair has one independent charge coordinate $`x`$, with $`q_1=x`$ and $`q_2=-x`$. For site energies linear in charge with coefficients $`b_i`$ and a symmetric hardness matrix $`A`$, the energy along this coordinate is

```math
\begin{aligned}
U_q(x)&=(b_1-b_2)x+\tfrac12 \kappa_q x^2,\\
\kappa_q&=A_{11}+A_{22}-2A_{12},\qquad
x^*=\frac{b_2-b_1}{\kappa_q}\quad(\kappa_q\gt 0).
\end{aligned}
```

The difference between the site potentials drives the transfer, and the curvature $`\kappa_q`$ sets its magnitude. Placing the sites at $`0`$ and $`L`$ along an electric field $`\mathcal E`$ adds $`xL\mathcal E`$ to the energy. Since the dipole is $`-Lx`$, charge transfer contributes $`L^2/\kappa_q`$ to the longitudinal polarizability at fixed geometry.

This example also identifies the physical assumption behind a global charge constraint. As the direct interaction $`A_{12}`$ vanishes at large separation, unequal site potentials still drive a [finite charge transfer between dissociated fragments](https://doi.org/10.1016/j.cplett.2007.02.065). Even equal sites can give a [polarizability that grows faster than molecular size](https://doi.org/10.1063/1.2872603) because the field acts across their full separation. In a many-site [equilibrium calculation](PHYSICS.md#electrostatics-and-polarization), the choice of which atoms share a charge constraint determines the allowed transfer directions.

### Spin orientation and lattice motion

Magnetic order introduces a degree of freedom that can change at fixed positions and electron count. For an exchange pair, let $`r`$ be its separation and $`J(r)`$ the exchange integral. The force conjugate to increasing separation and the effective field at site $`i`$ follow from the same energy,

```math
\begin{aligned}
U_{\mathrm{ex}}&=-J(r)\,\mathbf S_i\cdot\mathbf S_j,\\
F_r&=-\partial_rU_{\mathrm{ex}}=J'(r)\,\mathbf S_i\cdot\mathbf S_j,\\
\mathbf H_i^{\mathrm{eff}}&=-\partial_{\mathbf S_i}U_{\mathrm{ex}}
=J(r)\mathbf S_j .
\end{aligned}
```

Parallel and antiparallel moments of the same length exert opposite exchange forces at a given separation. For a spin of fixed length, only the component of the effective field perpendicular to the spin contributes to the torque. Even a large exchange field exerts no torque in a collinear state. The dependence of $`J`$ on separation gives a direct mechanism for coupling spin order to lattice vibrations.

## Spatial symmetry and time reversal

A common change of frame acts on the positions, the cell and the applied fields. Write $`O`$ for an orthogonal matrix and $`\mathbf t`$ for a translation. A relative displacement loses the common translation, and the force derived from an invariant energy follows the transformed displacement,

```math
\begin{aligned}
\mathbf r_i'&=O\mathbf r_i+\mathbf t,&U'&=U,\\
\mathbf F_i'&=O\mathbf F_i,&
\mathbf S_i'&=\det(O)\,O\mathbf S_i,\\
\boldsymbol\mu'&=O\boldsymbol\mu,&
\alpha'&=O\alpha O^{\mathsf T}.
\end{aligned}
```

Here the origin for the dipole $`\boldsymbol\mu`$ moves with the specimen. Translating a cluster of total charge $`Q`$ through a fixed laboratory frame adds $`Q\mathbf t`$ to its dipole. In a uniform electric field this translation changes the electric potential energy by $`-Q\boldsymbol{\mathcal E}\cdot\mathbf t`$.

Spatial inversion reverses a bond vector and preserves an axial vector. Both a magnetic moment and the cross product of two bond vectors obey the axial transformation law. [Time reversal](WHY_E3_MIU_GNN.md#e3-specifies-the-spatial-symmetry) distinguishes them by reversing the magnetic moment while preserving the bond geometry and the applied electric field.

In zero external magnetic field, exchange and quadratic single-ion anisotropy are even under reversal of every spin. The same holds for antisymmetric exchange, since reversing both spins preserves $`\mathbf S_i\times\mathbf S_j`$. Differentiating an even energy once in a spin component gives an effective field that reverses with the moments.

Inversion symmetry imposes a selection rule on second-harmonic generation. Two incident fields at angular frequency $`\omega`$ drive a polarization at $`2\omega`$. In the electric-dipole approximation, the second-order susceptibility $`\chi^{(2)}`$ relates the fields to that polarization in SI units,

```math
P_a(2\omega)=\epsilon_0\sum_{bc}\chi^{(2)}_{abc}(-2\omega;\omega,\omega)
\mathcal E_b(\omega)\mathcal E_c(\omega).
```

Inverting both incident fields preserves their product, while the outgoing polarization reverses. A crystal invariant under inversion must therefore have a vanishing bulk electric-dipole coefficient. [Malard and colleagues](https://doi.org/10.1103/physrevb.87.201401) observed strong second-harmonic generation in odd-layer MoS₂, where the stacking breaks inversion symmetry. A bilayer in the same stacking sequence restores inversion.

## Natural physical granularities

A local change in coordination can alter a bond energy, the tendency of a site to accept charge and the exchange between magnetic neighbors. These changes involve different sets of atoms. A charge constraint can span the entire specimen, while a local exchange interaction distinguishes the orientations of two moments.

A site can acquire a different charge or effective magnetic field even when its nearest neighbors remain in place. The degrees of freedom that convey this change determine the [granularity of the description](WHY_E3_MIU_GNN.md#miu-denotes-a-mixture-of-physical-descriptions). Table 1 relates each local update to the information it draws from the rest of the structure.

**Table 1. Degrees of freedom coupled by a local perturbation**

| Physical description | Variable held fixed | Quantity that can change |
| --- | --- | --- |
| Local bonding | Species and the set of neighboring sites | Bond lengths, angles, energy and orbital matrix elements |
| Charge transfer | Electron count of the connected system | Individual charges, local potentials and charge-dependent dispersion |
| Induced polarization | Positions of the nuclei | Induced dipoles and the electric field at neighboring sites |
| Magnetic order | Nuclear geometry and total charge | Spin correlations, exchange forces and effective fields |
| Internal relaxation | Strained lattice vectors | Relative atomic positions and polarization within the cell |

The interaction between these descriptions enters the energy even when the final observable is local. For example, a spin rotation can alter the electric potential that determines the charge on a neighboring atom. Allowing the bond energy to depend on that charge creates a second contribution to the force alongside the explicit exchange force.

## Energy as the common physical interface

Small changes in positions, spins, electric field and strain define conjugate observables through the work they do at fixed charge. Use $`U`$ for the energy including the electric coupling and $`M`$ for the periodic measure. With tensile stress positive and internal displacements measured separately from the affine strain, the first variation is

```math
\begin{aligned}
dU={}&-\sum_i \mathbf F_i\cdot d\mathbf r_i
-\sum_i\mathbf H_i^{\mathrm{eff}}\cdot d\mathbf S_i\\
&-\boldsymbol\mu\cdot d\boldsymbol{\mathcal E}
+M\boldsymbol\sigma:d\varepsilon .
\end{aligned}
```

The negative derivatives in a displacement and in the electric field give a force and a dipole, respectively. On a smooth energy surface the mixed derivatives commute. A displacement-induced change of dipole and a field-induced change of force therefore measure the same dynamical charge at fixed cell.

### Polarization branches in an insulator

For a neutral finite molecule, a dipole follows directly by integrating the charge density weighted by position. In a periodic crystal the same electronic charge can be assigned to an equivalent image one lattice vector away. Even the sign of the apparent change can depend on which image represents a center as it crosses a cell face.

The [modern theory of polarization](https://doi.org/10.1103/physrevb.47.1651) relates the electronic charge transported along an insulating path to a Berry phase of the occupied states. In a localized Wannier representation, the same change follows the motion of their centers. Let $`e\gt 0`$ denote the elementary charge, $`Z_\kappa^{\mathrm{ion}}`$ the ionic charge in units of $`e`$ and $`\Omega`$ the cell volume. Counting each occupied spin orbital once gives

```math
\begin{aligned}
\mathbf P&=\frac{e}{\Omega}
\left(\sum_\kappa Z_\kappa^{\mathrm{ion}}\mathbf r_\kappa
-\sum_{n\in\mathrm{occ}}\overline{\mathbf r}_n\right),\\
\mathbf P&\equiv\mathbf P+\frac{e\mathbf R}{\Omega},
\qquad \mathbf R\ \text{a lattice vector}.
\end{aligned}
```

Changing the periodic image of an occupied center adds a polarization quantum to the representative of $`\mathbf P`$. In [finite-field water](DATASETS.md#dipole-changes-in-periodic-water), two calculations at the same nuclear geometry can therefore return cell dipoles separated by almost a full quantum. A continuous field path would determine the winding through the integrated current.

Displacing one sublattice at fixed cell changes the polarization while leaving the polarization quantum fixed. Every continuous branch gives the same displacement derivative. The Born effective charge on sublattice $`\kappa`$, expressed here in units of charge, is

```math
\begin{aligned}
Z^*_{\kappa,ab}
&=\Omega\frac{\partial P_a}{\partial u_{\kappa b}}
=\frac{\partial F_{\kappa b}}{\partial\mathcal E_a}\\
&=eZ_\kappa^{\mathrm{ion}}\delta_{ab}
-e\sum_{n\in\mathrm{occ}}
\frac{\partial\overline r_{na}}{\partial u_{\kappa b}} .
\end{aligned}
```

The electronic term measures how all occupied centers move when one sublattice shifts. Motion of a covalent bond center can produce an effective charge quite different from a static population assigned to either atom. A common translation of every ion and electronic center preserves the dipole of a neutral cell. Summing the effective charges over sublattices then gives zero in each Cartesian component.

Strain changes both the cell volume and the vector that defines the polarization quantum. A direct strain derivative of the polarization therefore depends on the choice of branch. For a deformation $`r_i\mapsto r_i+\sum_j\eta_{ij}r_j`$, the [proper piezoelectric tensor](https://doi.org/10.1016/s0022-3697(99)00273-5) measures the current relative to the deforming lattice,

```math
\widetilde e_{ijk}=
\frac{\partial P_i}{\partial\eta_{jk}}
+\delta_{jk}P_i-\delta_{ij}P_k .
```

During a purely affine deformation, a surface attached to the crystal moves with the ions and electronic centers, so no charge crosses it. Internal displacements and electronic redistribution can drive a current relative to it. The last two terms remove the dependence of this [electric response](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) on the branch chosen for the initial polarization.

### Dimensionality and the meaning of a measured response

Stretching a wire changes the energy of one repeat through work against its axial tension. In a sheet, an area change does work against the in-plane stress. The work per unit [periodic measure](../kernel/04_geometry/01_geometry.py) determines the intensive response in each geometry.

Doubling the vacuum height of a sheet doubles its simulation volume while leaving its area fixed. Dividing an unchanged strain derivative by this volume would halve the reported stress. Normalization by area gives a sheet stress in newtons per meter. The electric field of repeated images also depends on the boundary conditions used to compute the interaction.

An electronic polarizability reported as a volume loses one power of length for each periodic direction. The [response units](PHYSICS.md#mechanical-normalization) follow by dividing the cell polarizability by the physical measure of one repeat. Only the three-dimensional ratio is dimensionless. Converting it to relative permittivity also requires the electromagnetic unit convention and the contribution of the vacuum.

### Electronic and ionic contributions to a spectrum

The distinction between a fast electronic response and a relaxed static response follows from the time allowed for the nuclei to move. At fixed strain, collect the internal displacements in $`u`$, write $`K`$ for the force-constant matrix and arrange the Born charges as $`Z_{a,\kappa b}=Z^*_{\kappa,ab}`$. Near a stable equilibrium the field-dependent energy through second order, after subtracting the permanent dipole term, is

```math
\Delta U=
\tfrac12 u^{\mathsf T}K u
-\boldsymbol{\mathcal E}^{\mathsf T}Z u
-\tfrac12\boldsymbol{\mathcal E}^{\mathsf T}
\alpha_{\mathrm{el}}\boldsymbol{\mathcal E}.
```

A uniform translation leaves the energy of a neutral crystal unchanged and belongs to the null space of $`K`$. The pseudoinverse $`K^+`$ acts on the stable internal modes after removing these translations. Minimizing the energy gives the displacement $`u=K^+ Z^{\mathsf T}\boldsymbol{\mathcal E}`$ and the [relaxed polarizability](https://doi.org/10.1103/physrevb.72.035105) of the cell,

```math
\alpha_{\mathrm{rel}}=\alpha_{\mathrm{el}}+Z K^+ Z^{\mathsf T}.
```

A soft vibration contributes strongly when the corresponding displacement carries a large effective charge. An equally soft mode whose atomic dipoles cancel can have a small dielectric response. The same force constants and atomic masses determine the normal modes used to evaluate [electron–phonon scattering](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements).

The static electronic polarizability fixes an integral over the absorption spectrum along each field direction. This constraint follows from causality, since the induced dipole at any instant depends only on earlier and present fields. For an insulating response that decays at high frequency, the Kramers–Kronig relation gives

```math
\mathrm{Re}\,\alpha_{\mathrm{el}}(0)
=\frac{2}{\pi}\int_0^\infty
\frac{\mathrm{Im}\,\alpha_{\mathrm{el}}(\omega)}{\omega}\,d\omega .
```

Moving absorption to higher frequencies reduces its contribution to this integral at fixed integrated intensity. Changes in oscillator strength can compensate that shift and preserve the static polarizability. The [optical model](OPTICAL_RESPONSE.md#electronic-and-ionic-response) connects the interband spectrum to the electronic polarizability with the nuclei fixed. A static measurement that allows the ions to relax also samples the displacement response of the polar modes.

## Physical tests

When exchange depends on the separation of two magnetic atoms, their relative spin orientation enters the force along the bond. Reversing both moments preserves their alignment. The [mixed response](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) to a relative rotation measures the same coupling as the variation of the exchange field under a bond extension.

For an optical measurement, fixing the specimen includes its dielectric surroundings and the state of its nuclei. A tunneling threshold, a luminescence peak and a static dielectric measurement constrain different parts of the electronic and ionic response. The [training data](MULTISOURCE_AND_CALIBRATION.md#supervision-with-sparse-labels) identify the measured quantity and the conditions under which that response was obtained.
