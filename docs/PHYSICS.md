# Physical mechanisms and response functions

**Yufeng Zhan and Guohua Hu**

Stretching a magnetic bond changes its exchange interaction. In a polar environment the same displacement moves charge and changes the electric field at the surrounding atoms. Each contribution to the force depends on the state in which the bond is stretched. E3-miu-GNN evaluates that state for the specified coordinates, cell, total charge, spins and applied electric field.

[Electronic-structure background](SCIENTIFIC_BACKGROUND.md) · [Execution order](ARCHITECTURE.md#execution-by-physical-dependency) · [Equation index](FORMULAE.md#equation-index) · [Numerical tests](../IMPLEMENTATION_STATUS.md)

## Units and conventions

Atomic positions and lattice vectors use ångströms. The model stores charges as multiples of the elementary charge e. We write $`\boldsymbol{\mathcal E}`$ for the applied electric field and reserve U for the energy. The equations use the default `field_scale=1`.

| Quantity | Convention |
| --- | --- |
| Energy, force, force constant | eV, eV/Å, eV/Å² |
| Wire, sheet, bulk stress | eV/Å, N/m, eV/Å³, tensile positive |
| Electric field, dipole | V/Å, e Å |
| Charge, Born effective charge | e, polarization axis before displacement axis |
| Polarizability, dispersion coefficient C₆ | Å³, eV Å⁶ |
| Spin variable, magnetic moment | Dimensionless Cartesian vector, Bohr magnetons |
| Exchange, single-ion anisotropy, antisymmetric exchange | eV in the spin convention of the labels |
| Effective field | eV per unit spin coordinate |
| Clamped-ion piezoelectric tensor | C/m² for the bulk output, polarization index first |

The [unit constants](../kernel/01_foundations/01_imports.py#L283-L284) connect electrostatic energies and polarizability volumes,

```math
\begin{aligned}
k_e&=14.3996454784255\ {\rm eV}\,\mathrm{\mathring A}/e^2,\\
c_\alpha&=0.06944615422483141\
\frac{{\rm eV}}{\mathrm{\mathring A}^{3}({\rm V}/\mathrm{\mathring A})^2}.
\end{aligned}
```

The factor $`c_\alpha`$ multiplies a polarizability volume when it enters the energy. Dividing the measured field curvature by the same factor converts it back. A calculation using polarizability in energy per squared field uses unity for this conversion.

## Spatial and magnetic symmetry

For an orthogonal matrix R and a translation t, position and spin transform according to

```math
\mathbf r_i'=R\mathbf r_i+\mathbf t,\qquad
\mathbf S_i'=\det(R)R\mathbf S_i .
```

The field and the force transform as polar vectors. A bond to a periodic image includes the lattice shift, which rotates or reflects with the specimen. An inversion maps the bond to its negative and leaves the spin unchanged. Time reversal leaves the bond fixed and reverses the spin.

These operations give independent tests. A reflection detects an incorrect mixture of polar and axial channels. A common reversal of all spins detects terms odd in spin at fixed electric field. In the absence of an applied magnetic field, the electric dipole and force are even under time reversal. The effective magnetic field is odd. The [tensor tests](../tests/test_euclidean_symmetry.py) transform the cell, spins, positions and electric field together.

## Energy and its derivatives

The [energy assembly](../kernel/04_geometry/03_registry.py#L196) adds each active term once,

```math
\begin{aligned}
U={}&U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}\\
    &+U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
\end{aligned}
```

The two charge terms form one constrained quadratic energy. The site term contains electronegativity, chemical hardness and the work of the applied potential on equilibrated charges. The interaction term contains the Coulomb quadratic form. The response term accounts for the permanent dipoles and the selected induction mechanism.

| Contribution | Variables entering its value | Route into the force |
| --- | --- | --- |
| Local potential | Species, element reference energies, neighbor features and active conditioning | Bond vectors and the dependency of the final features on earlier solves |
| Charge equilibration | Electronegativity, hardness, electrostatic kernel, field and fixed total charge | Geometric dependence of the site terms and kernel |
| Polarization | Atomic polarizabilities, permanent dipoles, baseline charges and electric field | Driving field, dipole interaction and local tensor response |
| Dispersion | Coordination, geometry, charge and functional parameters | Pair distances, charge dependence and coordination weights |
| Spin | Exchange, anisotropy, antisymmetric pair coupling and spins | Geometry dependence of each coefficient and feedback into the atomic features |

Differentiating the scalar gives the conjugate variables

```math
\mathbf F_i=-\nabla_{\mathbf r_i}U,\qquad
\mathbf H_i^{\rm eff}=-\nabla_{\mathbf S_i}U,\qquad
\boldsymbol\mu=-\nabla_{\boldsymbol{\mathcal E}}U .
```

Here each derivative includes the active computational paths leading to U. With spin-dependent feedback, the local bonding energy can change under a spin variation even at fixed coordinates. The [effective-field derivative](../kernel/11_energy/10_coupled_model.py) includes this change.

### Virtual work and torque balance

For an isolated neutral cluster, a rigid rotation acts simultaneously on the positions, spins and applied field. Under an infinitesimal rotation $`d\boldsymbol\theta`$, each vector x changes by $`d\boldsymbol\theta\times\mathbf x`$. Vanishing of the first variation of the energy then gives

```math
\sum_i\mathbf r_i\times\mathbf F_i+
\sum_i\mathbf S_i\times\mathbf H_i^{\rm eff}+
\boldsymbol{\mathcal E}\times\boldsymbol\mu=0 .
```

A uniform field fixed in the laboratory exerts a torque on the specimen of $`\boldsymbol\mu\times\boldsymbol{\mathcal E}`$. Translation invariance gives a separate identity, $`\sum_i\mathbf F_i=0`$, which makes the torque independent of the chosen origin.

The [four-site calculation](assets/generated/coupled-reciprocity.json) provides a numerical example. With spin-alignment feedback, the y components of the position, spin and co-rotating field terms are respectively +7.24038 × 10⁻⁴, −7.59321 × 10⁻⁴ and +3.52834 × 10⁻⁵ eV. Using the unrounded vectors gives a maximum residual of 2.44 × 10⁻¹⁸ eV over the three axes.

## Electric perturbation response

A static electric field couples to a microscopic dipole through $`\widehat V=-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E}`$. For a nondegenerate insulating ground state, ordinary perturbation theory gives the clamped-nuclei energy to second order,

```math
U(\boldsymbol{\mathcal E})=U_0
-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E}
-\tfrac12 c_\alpha
\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E}
+O(\|\boldsymbol{\mathcal E}\|^3).
```

The excited-state denominator has a definite sign. In a molecular eigenbasis the symmetric static response is

```math
c_\alpha\alpha_{ab}=
2\mathrm{Re}\sum_{n\ne0}
\frac{\langle 0|\widehat\mu_a|n\rangle
      \langle n|\widehat\mu_b|0\rangle}{E_n-E_0}.
```

Each transition contributes a nonnegative quadratic form when the field is contracted along a real direction. A small allowed excitation energy can therefore yield a large static response. A small gap with a vanishing transition dipole contributes little along that direction.

### Permanent and induced dipoles

For field-independent coefficients in the quadratic expansion,

```math
\boldsymbol\mu(\boldsymbol{\mathcal E})
=\boldsymbol\mu_0+c_\alpha\alpha\boldsymbol{\mathcal E}.
```

Integrating the linearly increasing induced dipole from zero to the final field gives the factor one half in the energy. Inserting the final dipole directly into the permanent work term would count the induced contribution twice. The [permanent work and induced energy functions](../kernel/04_geometry/03_registry.py#L201-L210) keep these terms separate.

For an isolated graph with geometric center $`\mathbf r_c`$, the explicit atomic and charge contributions to a dipole are

```math
\boldsymbol\mu_{\rm atom+charge}
=\sum_i\mathbf p_i^0+\sum_i q_i(\mathbf r_i-\mathbf r_c).
```

Mutual induction adds dipoles $`\mathbf p_i`$. In the full coupled calculation, field-dependent parameters and auxiliary solves can also contribute through the chain rule. The [reported dipole and total polarizability](../kernel/11_energy/10_coupled_model.py#L976-L992) follow from field derivatives of U. The code symmetrizes the second derivative and applies the volume conversion.

### Two tensor constructions

The [atomic response branch](../kernel/11_energy/01_potential.py#L466-L501) contracts polar features with scalar gates to form permanent dipoles. It reads a positive isotropic value a from scalar features and a symmetric traceless matrix B from the rank-two channels. The bounded tensor has the form

```math
\alpha_i=a_i I+
\frac{0.85a_i}{0.85a_i+\sqrt{\|B_i\|_{\rm F}^2+10^{-12}}}\,B_i .
```

The [implementation](../kernel/11_energy/01_potential.py#L417) rescales the norm before squaring and enforces a lower representable value for a. Since the spectral norm is bounded by the Frobenius norm, the smallest eigenvalue retains at least 15% of the isotropic contribution in exact arithmetic. Summing the atomic tensors gives the local response before equilibrium charge and dipole rearrangement.

The [optical residue construction](../kernel/04_geometry/04_elasticity.py#L87) uses Cartesian factors. A factor can combine an isotropic term, a projector onto nonperiodic directions and a learned traceless tensor,

```math
L_p=a_p I+b_p P_\perp+T_p,\qquad A_p=L_pL_p^{\mathsf T}.
```

For any probe direction v, $`\mathbf v^{\mathsf T}A_p\mathbf v=\|L_p^{\mathsf T}\mathbf v\|^2`$. This is a direct positivity condition on the residue. The [static optical interface](OPTICAL_RESPONSE.md) specifies how the zero-frequency sum is tied to the electronic field curvature.

## Electrostatics and polarization

### Variational model

The [charge-equilibration model](https://doi.org/10.1021/j100161a070) assigns a cost to moving charge between sites. In one graph, let χ be the site electronegativities, η the chemical hardnesses and K the kernel appropriate to the boundaries. The [charge solve](../kernel/11_energy/03_electrostatics.py#L559) uses

```math
\begin{aligned}
U_q(q)&=b^{\mathsf T}q+\tfrac12 q^{\mathsf T}Aq,
&\mathbf 1^{\mathsf T}q&=Q,\\
A&=K+\mathrm{diag}(\eta+\delta),&
b&=\chi+\phi_{\rm ext}.
\end{aligned}
```

The scalar δ denotes any additional stability shift. The molecular potential is $`\phi_{{\rm ext},i}=-(\mathbf r_i-\mathbf r_c)\cdot\boldsymbol{\mathcal E}`$. Adding a constant v to every entry of b changes the energy by vQ and leaves the optimum charges unchanged. Only potential differences drive charge transfer at fixed Q.

### Exact constrained solve

The stationary equations contain one Lagrange multiplier per graph,

```math
Aq+b+\lambda\mathbf 1=0,\qquad
\mathbf 1^{\mathsf T}q=Q.
```

For N atoms define the uniform reference $`q_0=(Q/N)\mathbf 1`$. The [Helmert construction](../kernel/11_energy/03_electrostatics.py#L411) gives N − 1 orthonormal columns orthogonal to the all-ones vector. Its column k has k entries equal to one, followed by −k and zeros, all divided by $`\sqrt{k(k+1)}`$.

```math
B^{\mathsf T}B=I,\quad B^{\mathsf T}\mathbf 1=0,\quad
q=q_0+Bz .
```

Projecting the stationary equation removes the multiplier,

```math
A_Nz=-B^{\mathsf T}(Aq_0+b),\qquad A_N=B^{\mathsf T}AB .
```

The [neutral solve](../kernel/11_energy/03_electrostatics.py#L628-L649) adds $`\max(10^{-10},10\epsilon_{\rm mach})`$ to the diagonal of the projected matrix before Cholesky factorization. Two triangular solves determine z. The solver recovers λ from the mean of the unprojected equations and checks stationarity with the original shifted matrix. For a single atom the constraint fixes the charge directly.

The same projection exposes the charge response. At fixed A and Q, a perturbation of the site potential gives

```math
dq=-B A_N^{-1} B^{\mathsf T}db .
```

The response is symmetric and annihilates uniform perturbations. For a moving geometry the right-hand side acquires $`(dA)q`$ inside the projection. The derivative of the minimized charge energy at fixed Q simplifies to

```math
dU_q^*=q^{\mathsf T}db+\tfrac12 q^{\mathsf T}(dA)q .
```

The omitted term is $`-\lambda\mathbf 1^{\mathsf T}dq=0`$. This cancellation holds for the stationary charge functional. A separate dispersion term or a later feature update depends explicitly on q, so its derivative retains the corresponding charge response.

### Curvature and numerical stability

For a positive semidefinite Gaussian Coulomb matrix, the minimum site hardness bounds the smallest neutral curvature from below. The code uses this bound on the molecular Gaussian path and selected periodic paths. The default base hardness floor is 0.25, the molecular Gaussian floor is 5 and the stability target is 0.1, in eV per squared charge number.

Other kernels use a [smooth spectral bound](../kernel/11_energy/03_electrostatics.py#L3). Let m be the mean eigenvalue on the active subspace, C the centered matrix and ρ a regularized Frobenius radius. The eigenvalues of $`D=(I-C/\rho)/2`$ lie in the unit interval. Hence

```math
\lambda_{\min}(A_N)\ \geq\
m+\rho\left[1-2\bigl(\mathrm{Tr}\,D^{64}\bigr)^{1/64}\right].
```

Repeated squaring evaluates the trace. A smoothed positive part of the deficit below the target sets δ. This construction avoids differentiation of eigenvectors at a repeated eigenvalue. A small stationarity residual measures how accurately the stabilized equations were solved. The shift measures how much their curvature changed.

### Boundary conditions from a molecule to a crystal

The periodic directions specify which images contribute to the electrostatic potential. The kernel specifies how to sum their contributions. Each graph has its own [choice of kernel](../kernel/11_energy/03_electrostatics.py#L428), so one batch can contain systems with different periodicities.

| Geometry and selection | Kernel used | Physical convention |
| --- | --- | --- |
| Isolated molecule, `qeq_gaussian_molecular=True` | Coulomb interaction between finite-width Gaussian densities | Finite self term and free-space boundary |
| Periodic graph, `periodic_response=gaussian_open` | Mixed Fourier and open-space Gaussian Green function | Only the selected axes repeat |
| Wire with reciprocal summation enabled | One-dimensional Ewald split | Axial images and open transverse separation |
| Sheet with `enable_pme` and `qeq_ew3dc` | Three-dimensional reciprocal cell plus a rank-one slab correction | Normal along the cross product of the periodic vectors |
| Fully periodic Gaussian charges with `enable_pme` | Reciprocal Gram matrix | Zero wave vector omitted, neutralizing-background convention |
| Direct pair route | Softened distance with the selected image convention | The current metric path retains the charging self term |

The open Green function takes precedence for periodic inputs. In `periodic_response=auto` the [selector](../kernel/11_energy/03_electrostatics.py#L196) enables it for coupled static or ionic closure, exact elastic Hessians or coupled-exact phonons. A direct pair calculation uses its own boundary convention when the reciprocal and open routes are inactive.

**Free space.** Gaussian site widths $`s_i`$ give the pair variance $`s_{ij}^2=s_i^2+s_j^2`$. The potential and its removable limit are

```math
K_{ij}=k_e\frac{\mathrm{erf}(r_{ij}/\sqrt{2s_{ij}^2})}{r_{ij}},
\qquad
K_{ii}=\frac{k_e}{\sqrt{\pi}\,s_i}.
```

The implementation uses a short-distance series at coalescence. The alternative softened kernel $`k_e/\sqrt{r_{ij}^2+s^2}`$ has a different diagonal and short-range curvature. Choosing a molecular hardness consistently with that diagonal affects charge transfer even in a neutral dimer.

**Wire.** For a displacement with axial separation z and transverse radius ρ, the [wire solver](../kernel/11_energy/03_electrostatics.py#L446) recenters the pair by an integer multiple of the repeat length L. Complementary error functions accelerate the real-space sum. The reciprocal part separates modes at $`2\pi m/L`$ for nonzero m from a zero-mode integral that fixes the potential convention. The image translation varies with L and contributes to the strain derivative.

**Sheet.** For a neutral slab, center the positions along the sheet normal and collect their heights in z. The [Yeh–Berkowitz correction](https://doi.org/10.1063/1.479595) adds

```math
\Delta K=\frac{4\pi k_e}{V}zz^{\mathsf T},\qquad
\Delta U=\frac{2\pi k_e}{V}(z^{\mathsf T}q)^2 .
```

Expanding the square shows why this correction has rank one. Only the net dipole along the normal enters it. The [implementation](../kernel/11_energy/03_electrostatics.py#L473) builds the underlying three-dimensional sum in the full padded volume V. A charge configuration with zero normal dipole has zero energy correction. Finite image interactions and the mechanical choice of normalization are separate convergence questions.

**Bulk.** With reciprocal vectors G and volume V, define a structure factor for the Gaussian site densities,

```math
S(\mathbf G)=\sum_j q_j e^{-s_j^2G^2/2}e^{i\mathbf G\cdot\mathbf r_j},
\qquad
U_{\rm C}=\frac{2\pi k_e}{V}
\sum_{\mathbf G\ne0}\frac{|S(\mathbf G)|^2}{G^2}.
```

The [Gaussian Gram calculation](../kernel/11_energy/03_electrostatics.py#L159) stores one vector from each opposite pair and doubles its weight. It includes finite self interactions. The alternative point-charge Ewald route uses a real-space complement, a reciprocal term with the splitting factor $`e^{-G^2/(4a^2)}`$ and the corresponding self correction. The parameters `qeq_pme_smearing` and `qeq_pme_lr_wavelength` control the calculator route. [Particle mesh Ewald](https://doi.org/10.1063/1.464397) and its [smooth interpolation](https://doi.org/10.1063/1.470117) describe the mesh formulation.

## Thole-damped polarization equilibrium

A polarizable atom responds to the applied field and to the charge and dipole fields of its neighbors. Its induced moment changes the field seen by every other atom. The simultaneous solution of these equations gives the collective polarization.

### Short-range damping

The longitudinal interaction of two bare point dipoles grows as the inverse cube of distance. At short separation, the model uses [Thole damping](https://doi.org/10.1016/0301-0104(81)85176-2). For effective polarizability volumes $`v_i,v_j`$, let

```math
u_{ij}=\frac{r_{ij}}{(v_i v_j)^{1/6}},
\qquad x=a u_{ij}^3,\qquad
f_3=1-e^{-x},\quad f_5=1-(1+x)e^{-x}.
```

The [dipole tensor](../kernel/04_geometry/04_elasticity.py#L93) separates longitudinal and isotropic terms,

```math
T_{ij}=\frac{k_e}{r_{ij}^3}
\left(3f_5\widehat{\mathbf r}_{ij}\widehat{\mathbf r}_{ij}^{\mathsf T}
-f_3 I\right).
```

At small x the leading terms are $`f_3\simeq x`$ and $`f_5\simeq x^2/2`$. The first removes the radial divergence of the isotropic part, while the second drives the dyadic part to zero at contact. Both factors approach unity at long range. The parameter `deq_damping` sets the dimensionless coefficient a.

The [tensor route](../kernel/11_energy/03_electrostatics.py#L671) uses a regularized, symmetrized atomic tensor. It bounds the Frobenius norm by `deq_alpha_max` and uses one third of the trace to set the damping volume. All three principal directions of the polarizability enter the induced moment. On the periodic open-Green route, the electric field and dipole interaction follow from derivatives of the same Gaussian Green function used for the charge kernel.

### Symmetric exact equilibrium

Write A for the block-diagonal atomic response in field units, and let $`A=LL^{\mathsf T}`$. The driving field b contains the external field, the field of the baseline charges and the field of the permanent atomic dipoles. With p the vector of all induced dipoles,

```math
p=A(b+Tp).
```

Substituting $`p=Lx`$ gives a symmetric problem. With the stabilization δ included, the energy and stationarity equations are

```math
\begin{aligned}
M&=I-\mathrm{sym}(L^{\mathsf T}TL)+\delta I,\qquad y=L^{\mathsf T}b,\\
U_{\rm ind}(x)&=\tfrac12 x^{\mathsf T}Mx-x^{\mathsf T}y,\qquad Mx=y .
\end{aligned}
```

At the stationary point $`U_{\rm ind}=-x^{\mathsf T}y/2`$. A positive eigenvalue close to zero gives a large response along its mode. The [solver](../kernel/11_energy/04_polarization.py#L132-L181) uses a smooth shift on the damped route and solves the periodic open-Green system without that shift. It reports both the added curvature and the residual.

A parameter variation gives

```math
dx=M^{-1}\bigl(dy-(dM)x\bigr),\qquad dp=(dL)x+L\,dx .
```

This derivative contains the collective field rearrangement. Both the equilibrium and its derivative use linear solves. The output `deq_iterations` counts one direct equilibrium solve per active graph. The recorded residual measures the error in that system.

### Separation of baseline and field-induced charges

With `film_zero_field=True` and active charge equilibration (QEq), the feedback passes solve the charge problem at zero applied field. The [final pass](../kernel/11_energy/10_coupled_model.py#L868-L878) evaluates the field-dependent charges from the updated features. The polarization and D4 calculations receive the baseline charge distribution. The induced-dipole driving term also receives the applied field directly.

A field perturbation can change the final site charges while leaving the baseline charges fixed. A displacement can change both sets of charges. Switching off `film_zero_field` also lets the field perturb the features through the feedback loop.

## DFT-D4 dispersion

The D4 model relates the dispersion strength of a site to its chemical environment and charge. Coordination weights interpolate reference polarizabilities. Charge-dependent scaling changes their magnitudes. With imaginary-frequency polarizabilities in atomic units, the Casimir–Polder integral gives the dipole dispersion coefficient,

```math
C_6^{ij}=\frac{3}{\pi}\int_0^\infty
\alpha_i(iu)\alpha_j(iu)\,du .
```

The [molecular formulation](https://doi.org/10.1063/1.5090222) and its [periodic extension](https://doi.org/10.1039/D0CP00502A) motivate the two evaluation paths. For the Becke–Johnson (BJ) damping convention define $`d_{ij}=a_1\sqrt{C_8^{ij}/C_6^{ij}}+a_2`$. The two-body energy for a directed list of translated pairs is

```math
U_{\rm BJ}^{(2)}=
-\frac12\sum_{ij\mathbf T}' w(r)
\sum_{n\in\{6,8\}}\frac{s_nC_n^{ij}}{r^n+d_{ij}^{\,n}} .
```

The prime excludes the interaction of an atom with itself at zero translation. The half compensates for counting opposite orientations. The distance r includes the translation $`\mathbf T`$. The functional sets the damping and scaling parameters.

**Isolated systems.** The [molecular layer](../kernel/11_energy/06_dispersion.py#L160) passes coordinates in bohr, a total charge and atomic charges to `tad-dftd4`. It converts the total energy from hartree to eV and the atomic coefficients to eV Å⁶. The molecular route supports the Axilrod–Teller–Muto three-body contribution. For the PyTorch Metal Performance Shaders path, the molecular subcalculation uses the CPU with differentiable device transfers.

**Periodic systems.** The [image builder](../kernel/11_energy/06_dispersion.py#L65) enumerates translations of the periodic lattice vectors within 15 Å. The [periodic pair calculation](../kernel/11_energy/06_dispersion.py#L99) uses a separate coordination cutoff of 16 bohr and the two BJ terms above. The periodic energy contains the image pairs within the switch. A three-body term and an extrapolated tail would require additional sums.

For an outer radius $`r_c`$ the switching function is

```math
t=\min(1,\max(0,5(1-r/r_c))),\qquad
w=t^3(10-15t+6t^2).
```

The weight remains one through four fifths of the radius. At both endpoints of the switching interval, its first and second radial derivatives vanish. The force constants therefore match continuously at the two boundaries. The learned `c6_scale` rescales the reported atomic coefficient. The periodic pair energy uses the quadrature coefficient, which follows the coordination and charge dependence directly.

## Spin Hamiltonian

The [magnetic layer](../kernel/11_energy/07_magnetism.py#L19) evaluates one representative of each undirected bond. In a periodic cell the reverse of $`(i,j,\mathbf T)`$ is $`(j,i,-\mathbf T)`$. A nonzero image of the same basis atom can contribute to exchange. For such pairs the sign of the largest translation component selects the representative.

Writing $`\mathcal B`$ for this bond set, the energy is

```math
\begin{aligned}
U_{\rm spin}={}&-\sum_{\mathcal B}J_{ij}\,\mathbf S_i\cdot\mathbf S_j
+\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
&+\sum_{\mathcal B}\mathbf d_{ij}\cdot
(\mathbf S_i\times\mathbf S_j).
\end{aligned}
```

Here D is the single-ion anisotropy and $`\mathbf d_{ij}`$ is the Dzyaloshinskii–Moriya vector. Image indices are implicit in the pair coefficients.

### Heisenberg exchange

A positive J favors parallel spins in this sign convention. The [shared edge readout](../kernel/11_energy/10_coupled_model.py#L405-L410) concatenates symmetric scalar bond features, norms of vector features and radial functions. This gives a rotation-invariant scalar input for the exchange readout. The alternative site representation combines sums, smooth absolute differences of site features and radial functions.

For an isolated pair at fixed spin length and fixed J, the difference between antiparallel and parallel energies is $`2J|\mathbf S_i||\mathbf S_j|`$. In the coupled network, reorienting a spin can also alter the electronic features and the effective exchange integral. The total energy difference then contains the response of the environment.

### Single-ion anisotropy

A scalar gate combines the five components of each symmetric traceless feature. Converting to a Cartesian matrix and projecting give

```math
D_i=\tfrac12(B_i+B_i^{\mathsf T})-\tfrac13\mathrm{Tr}(B_i)I .
```

An isotropic term would add the same energy for every direction at fixed spin length. Removing it isolates the orientational energy. The [moment readout](../kernel/04_geometry/04_elasticity.py#L49) multiplies the input spin by a positive learned amplitude. The resulting moment and the spin gradient of the energy have different units and different uses.

### Dzyaloshinskii–Moriya interaction

[Moriya's antisymmetric exchange](https://doi.org/10.1103/PhysRev.120.91) couples the chirality of a spin pair to its environment. Interchanging the sites reverses $`\mathbf S_i\times\mathbf S_j`$. The coefficient must reverse with it to preserve the energy of the undirected bond.

The [exchange-odd construction](../kernel/04_geometry/04_elasticity.py#L60-L71) uses a difference of axial site features and an antisymmetric combination of polar cross products. If the learned polar mixtures on each site are p and q, one such term is

```math
\mathbf c_{ij}=\tfrac12
(\mathbf p_i\times\mathbf q_j-\mathbf p_j\times\mathbf q_i),
\qquad
\mathbf c_{ji}=-\mathbf c_{ij}.
```

Both axial features and polar cross products acquire the determinant factor under reflection. This gives the required spatial transformation of the Dzyaloshinskii–Moriya interaction (DMI). A midpoint inversion that exchanges symmetry-equivalent sites forces the antisymmetric coefficient to vanish. Collinear spins give zero cross product even for a nonzero coefficient. Noncollinear configurations are therefore informative for fitting this interaction.

### Time reversal

Reversing every spin preserves the dot product, the cross product of two spins and the quadratic anisotropy. The [modulation](COUPLING.md) uses squared spin length and pair alignment, which are also even. The energy is even under the reversal, and its spin derivative changes sign,

```math
U(-S)=U(S),\qquad
\mathbf H_i^{\rm eff}(-S)=-\mathbf H_i^{\rm eff}(S).
```

For a constrained spin rotation, $`d\mathbf S_i=d\boldsymbol\theta_i\times\mathbf S_i`$. The physical torque is $`\mathbf S_i\times\mathbf H_i^{\rm eff}`$. The longitudinal component of the unconstrained Cartesian field does no work in this rotation. A Cartesian finite difference and a fixed-length rotation probe different derivatives.

### Mixed magnetic, mechanical and electric response

For a smooth energy, equality of mixed partial derivatives gives

```math
\begin{aligned}
\frac{\partial F_{i a}}{\partial S_{j b}}
&=\frac{\partial H^{\rm eff}_{j b}}{\partial r_{i a}},\\
\frac{\partial H^{\rm eff}_{j b}}{\partial\mathcal E_c}
&=\frac{\partial\mu_c}{\partial S_{j b}}.
\end{aligned}
```

The [numerical experiment](assets/scripts/measure_reciprocity.py) differentiates each side separately. The four iron sites have twelve Cartesian position components and twelve Cartesian spin components. Three electric-field components complete the perturbations. The two settings differ only in the weights multiplying the spin-pair input to feature-wise linear modulation (FiLM).

![Charge transfer, electric perturbation of the effective magnetic field, independent mechanical and magnetic derivatives, and a step-size test.](assets/generated/coupled-reciprocity.png)

*Spin alignment and reciprocal response of a neutral four-site cluster.* **a**, Reversing the second spin leaves its length fixed. Charge moves between sites when the alignment column is active. **b**, Electric-field derivative of the effective field with that column active. Each group of three columns belongs to one site. **c**, All 144 force–spin derivatives for each setting, paired with their transposed field–displacement derivatives. The dashed line marks equality. **d**, Absolute difference of the two central estimates for the first force along x and the second effective field along y. The dashed guide scales as the square of the step. Calculations use double precision on the CPU and controlled model parameters.

The largest electric derivative of an effective field changes from zero to 1.509 × 10⁻³ e Å when the pair input is activated. The mixed force–spin derivative is already finite in the initial state because exchange depends on the geometry. The [component arrays](assets/generated/coupled-reciprocity.json) give both estimates for every entry.

## Wavefunction alignment and electronic Hamiltonian

### Orbital energy and orbital mixing

A matrix element acquires physical meaning through its basis. Take an orthonormal pair of reference orbitals with energies $`-\Delta/2`$ and $`+\Delta/2`$, separated by a positive gap. Two possible errors in the Hamiltonian are

```math
A=\begin{pmatrix} -a&0\\0&a\end{pmatrix},
\qquad
B=\begin{pmatrix}0&a\\a&0\end{pmatrix}.
```

Both have squared Frobenius norm $`2a^2`$. For positive a, the first error opens the gap by $`2a`$ and leaves the orbitals unchanged. The second rotates the orbitals through an angle of magnitude $`\tfrac12\arctan(2a/\Delta)`$. The gap becomes $`\sqrt{\Delta^2+4a^2}`$. For $`a\ll\Delta`$ the change in the gap is quadratic in a, even though the rotation is linear.

The distinction extends to a Hermitian reference Hamiltonian $`H_*`$ and perturbation $`D=\widehat H-H_*`$. Weyl's inequality bounds the shift of each ordered eigenvalue. First-order perturbation theory determines the mixing of two nondegenerate reference states,

```math
\begin{aligned}
|\widehat\epsilon_i-\epsilon_{*i}|
   &\leq \|D\|_2\leq \|D\|_{\rm F},\\
c_{j\leftarrow i}
   &\simeq \frac{u_{*j}^\dagger D u_{*i}}{\epsilon_{*i}-\epsilon_{*j}}.
\end{aligned}
```

At fixed root-mean-square error per entry, the Frobenius norm increases linearly with matrix dimension. At fixed off-diagonal error, mixing grows as the gap narrows. Resolving these two effects calls for reference eigenvectors as well as matrix elements.

### Implemented aligned objective

The [graph-level head](../kernel/11_energy/07_magnetism.py#L136) predicts one real symmetric matrix per structure in a common K-dimensional subspace. The columns of $`U_{*g}`$ are the orthonormal reference eigenvectors for structure g. In that frame the residual is

```math
D_g'=U_{*g}^\dagger\widehat H_g U_{*g}
  -\mathrm{diag}(\epsilon_{*g,1},\ldots,\epsilon_{*g,K}).
```

For positive total sample weight $`W=\sum_g w_g`$, the [alignment loss](../kernel/02_archives/08_reductions.py#L114) separates diagonal shifts and off-diagonal couplings,

```math
\begin{aligned}
L_{\rm d}&=\frac{1}{WK}\sum_g w_g\sum_i |D'_{g,ii}|^2,\\
L_{\rm o}&=\frac{2}{WK(K-1)}
            \sum_g w_g\sum_{i\lt j}|D'_{g,ij}|^2,\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm d}+\lambda_{\rm o}L_{\rm o}.
\end{aligned}
```

A coupling enters once through the strict upper triangle. Separate averages keep its statistical weight independent of the number of possible pairs. The off-diagonal term vanishes for a single orbital. Only structures carrying both `orbital_hamiltonian` and `orbital_eigenvectors` contribute. Training differentiates the two matrix products against fixed reference vectors. The predicted matrix enters the loss, while the scalar energy determines the forces.

### Gauge, degeneracy and the orbital basis

A common unitary change V of the raw basis maps $`H\mapsto V^\dagger H V`$ and $`U_*\mapsto V^\dagger U_*`$. The factors of V cancel in the aligned matrix. Independent phase choices for reference eigenvectors change phases of off-diagonal entries but preserve their magnitudes. An arbitrary rotation inside a degenerate subspace can redistribute an error between the diagonal and the off-diagonal terms. A consistent choice of frame within each multiplet is essential when fitting the two terms with different weights.

The [orbital data contract](DATASETS.md) fixes the subspace, orbital order, spin channel, energy reference, wave vector and electronic-structure method. A separate [band calculation](QUANTUM_BAND_AND_EPC.md) constructs a wave-vector-dependent pair of matrices $`H(\mathbf k),S(\mathbf k)`$ from real-space blocks. Its eigenvectors are orthonormal in the overlap metric. For a simple band with $`c^\dagger S c=1`$, differentiating the generalized eigenproblem gives

```math
\partial\epsilon=c^\dagger\bigl(\partial H-\epsilon\,\partial S\bigr)c.
```

The second term accounts for the motion of the orbital metric. For a rigid change of energy zero, $`H\mapsto H+\delta S`$ and $`\epsilon\mapsto\epsilon+\delta`$, the two extra terms proportional to $`\partial S`$ cancel. This cancellation provides a sensitive check on the coupling of electronic bands to atomic motion.

## Mechanical normalization

The periodic lattice vectors alone determine the amount of material in a wire or sheet. Write the d periodic vectors as the rows of $`A_p`$. For independent rows, the periodic measure and the orthogonal projector onto their span are

```math
M_d=\sqrt{\det(A_p A_p^{\mathsf T})},\qquad
P=A_p^{\mathsf T}(A_p A_p^{\mathsf T})^{-1}A_p .
```

The [strain calculation](../kernel/11_energy/02_derivatives.py#L325) applies the same affine map to positions, cell vectors and periodic edge shifts. In column-vector notation the deformation is $`I+P\,\mathrm{sym}(\varepsilon)P`$. Omitting the shift would assign different strains to identical bonds on opposite sides of a cell face.

The [conservative derivatives](../kernel/11_energy/02_derivatives.py#L661) give a tensile-positive stress. Let $`G`$ denote the derivative of the cell energy under unrestricted affine strain, evaluated at the identity. Symmetrizing this derivative gives

```math
\sigma^{(d)}=\frac{P(G+G^{\mathsf T})P}{2M_d}.
```

| Periodicity | Deformation | Normalization and output |
| --- | --- | --- |
| Molecule | No homogeneous periodic strain | Atomic forces and molecular response |
| Wire | Extension along the periodic vector | `stress_wire` in eV/Å, per repeat length |
| Sheet | Symmetric in-plane strain | `stress_sheet` in N/m, per area with 1 eV/Å² equal to about 16.02 N/m |
| Bulk | Symmetric spatial strain | `stress` in eV/Å³, per volume |

Consider a sheet of area A in a cell of height L. Holding the atoms fixed relative to one another leaves A unchanged. A volume normalization would introduce a spurious factor $`1/L`$ into both the in-plane elastic response and the electric susceptibility. The descending curve in panel **a** traces this geometric effect. The in-plane quantities coincide along the upper line.

![Sheet response versus vacuum height, lowest in-plane stiffness eigenvalue versus area and the training threshold of a binary classifier.](assets/generated/dimensional-mechanics-and-calibration.png)

*Dimensional normalization, stability and calibration.* Panel a compares sheet stiffness and reduced polarizability relative to their values at the first vacuum height. The red curve uses the simulation volume. Panel b records the lowest eigenvalue of the in-plane stiffness in an orthonormal Mandel basis for twelve distorted sheets at fixed model weights. Panel c selects the metal threshold from synthetic training scores. The [calibration example](MULTISOURCE_AND_CALIBRATION.md) follows the chosen threshold into the independent sample.

Panel **b** varies the physical area. The minimum stiffness eigenvalue ranges from 7.91 to 9.43 N/m in this [controlled calculation](assets/scripts/generate_kernel_figures.py#L1145-L1198). All sampled sheets resist small in-plane strains in the predicted elastic tensor. Internal atomic displacements probe a different curvature, which enters the relaxed response below.

### Born effective charge and clamped-ion piezoelectricity

In a finite molecule a Born effective charge measures the change in dipole when one atom moves. For an insulating periodic solid the corresponding observable is the local derivative of polarization along a continuous branch. Translating one ion through a cell face changes the ordinary coordinate moment discontinuously. The periodic model uses local image displacements when it includes the motion of equilibrated charge.

For `periodic_charge_flow=True` and `periodic_charge_displacement=False`, let $`L_{ij,a}`$ be the frozen local image coordinate of j in the frame centered on i. The [charge derivative](../kernel/11_energy/02_derivatives.py#L517) contracts charge gradients with these coordinates,

```math
\begin{aligned}
B_{i,ab}&=\sum_j L_{ij,a}\frac{\partial q_j}{\partial r_{i b}},\\
Z^{\rm flow}_{i,ab}
   &=(q_i-Q/N)\delta_{ab}+B_{i,ab}-\frac{1}{N}\sum_l B_{l,ab}.
\end{aligned}
```

The first term transports the excess charge on the moving atom. The second accounts for redistribution over its neighbors. Both contributions sum to zero over the displaced sites. The [periodic response](../kernel/11_energy/10_coupled_model.py#L993-L1025) adds this correction to the field-derived tensor and includes the corresponding charge moment in the strain derivative.

For a three-dimensional cell the [clamped-ion piezoelectric tensor](../kernel/11_energy/02_derivatives.py#L618) uses a fixed reference volume,

```math
e_{a,bc}=\frac{1}{2V_0}
\left(\frac{\partial \mu_a}{\partial \varepsilon_{bc}}
     +\frac{\partial \mu_a}{\partial \varepsilon_{cb}}\right).
```

Holding the fractional coordinates fixed specifies clamped ions. The output lists the polarization axis first and the two strain axes last. Differentiating $`\mu_a/V`$ at the strained volume would add a term from volume dilation. The reference-volume convention reports the electric-enthalpy derivative in C/m².

### Magnetoelastic stress

A same-geometry spin pair isolates the part of the stress that responds to magnetic order. For spin configurations S and $`S_0`$ in the same bulk cell,

```math
\Delta\sigma=\frac{1}{V_0}
\frac{\partial}{\partial\varepsilon}
\left[U(\varepsilon,S)-U(\varepsilon,S_0)\right]_{\varepsilon=0}.
```

The [reference calculation](../kernel/11_energy/10_coupled_model.py#L1035-L1098) repeats the coupled solve with `reference_spins`. A change in spin order can shift the charges and the local bonding energy. Their stress changes therefore enter the difference along with the explicit magnetic stress.

## Internal relaxation, elasticity and the dielectric response

A polar displacement often couples both to a strain and to an electric field. Consider internal displacements u about an equilibrated cell, a vector of Mandel strain components η and a homogeneous field. Denote the force constants by K, the mixed displacement–strain derivative by Λ and the dipole derivative by Z. The part of the energy that changes upon relaxing u is

```math
U_{\rm int}=\tfrac12 u^{\mathsf T}Ku+
u^{\mathsf T}\Lambda\eta-
\boldsymbol{\mathcal E}^{\mathsf T}Zu .
```

The force on the internal coordinates is $`Z^{\mathsf T}\boldsymbol{\mathcal E}-\Lambda\eta`$. At a stable minimum, projecting out rigid motion gives

```math
\begin{aligned}
b&=Z^{\mathsf T}\boldsymbol{\mathcal E}-\Lambda\eta,\\
u_{\rm eq}&=K^+ b,\qquad
\Delta U_{\rm rel}=-\tfrac12 b^{\mathsf T}K^+b .
\end{aligned}
```

The same negative quadratic correction has opposite effects on the two observables. Stiffness is the strain curvature of the energy, while polarizability is proportional to the negative of its field curvature. Expanding the square gives

```math
\begin{aligned}
C_{\rm rel}&=C_{\rm cl}-M_d^{-1}\Lambda^{\mathsf T}K^+\Lambda,\\
\alpha_{\rm ion}&=c_\alpha^{-1} Z K^+ Z^{\mathsf T},\\
\left.\frac{\partial\mu_{\rm ion}}{\partial\eta}
        \right|_{\mathcal E=0}&=-ZK^+\Lambda .
\end{aligned}
```

The third relation explains why a soft polar mode can dominate piezoelectricity. Its effective charge and its coupling to strain must both be finite. A soft mode orthogonal to Z can soften a crystal while contributing no oscillator strength. The piezoelectric observable described above holds the ions fixed.

### How two polar modes cancel

Fix a strain direction and a component of the dipole. In an orthonormal basis of internal modes, let $`k_\nu`$ be the stiffness of mode ν. Denote its strain coupling by $`\lambda_\nu`$ and its effective charge by $`z_\nu`$. One mode contributes to three responses,

```math
\begin{aligned}
M_d(C_{\rm cl}-C_{\rm rel})_\nu
   &=\lambda_\nu^2/k_\nu,\\
c_\alpha(\alpha_{\rm ion})_\nu&=z_\nu^2/k_\nu,\\
p_\nu=\partial_\eta\mu_\nu&=-z_\nu\lambda_\nu/k_\nu .
\end{aligned}
```

Reversing the sign convention of a mode reverses both couplings and preserves each observable. Distinct modes can have opposite products of charge and strain coupling. Their contributions to softening and polarizability add, while their dipole derivatives can cancel.

In the [two-site calculation](assets/scripts/measure_relaxation.py), both relative displacements couple to strain with strength 1 eV Å⁻¹, but their mode charges have opposite signs, +1 and −0.5 e. Holding the y curvature at 2 eV Å⁻² fixes its positive contribution to the dipole derivative. Stiffening the x mode weakens its negative contribution until the derivative changes sign.

![Two internal motions with opposite mode charges. A field and a strain induce perpendicular responses in scaled coordinates where the dipole derivative changes sign.](assets/generated/internal-relaxation.png)

*Internal motion at zero ionic dipole derivative.* Panel a sets the positive direction of each normal coordinate. Panel b shows the orthogonality of the field and strain responses at cancellation in energy-scaled coordinates. Panel c compares softening and ionic polarizability with their values at that point. Panel d resolves the two contributions to the ionic dipole per unit strain. Their sum vanishes at the gold marker, where the x curvature is 4 eV Å⁻².

At the gold marker the mode contributions of −0.25 and +0.25 e Å cancel in the dipole derivative. Their sum in the strain energy reduces the cell curvature from 6 to 5.25 eV, or by 0.0625 eV Å⁻² over the 12 Å² cell. The corresponding increase in cell polarizability is $`0.375/c_\alpha`$, or 5.40 Å³. The clamped-ion part of the piezoelectric response can remain finite at this point.

For several modes the Cauchy–Schwarz inequality bounds the square of the total ionic dipole derivative by the product of the two diagonal corrections,

```math
\left|\sum_\nu p_\nu\right|^2
 \leq M_d(C_{\rm cl}-C_{\rm rel})\,c_\alpha\alpha_{\rm ion}.
```

Equality requires parallel or antiparallel load vectors in the internal compliance metric when both are nonzero. The internal basis can rotate freely in a degenerate eigenspace. The summed response is invariant under such a rotation. The [numerical protocol](REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) independently recovers the cross term from a strain-induced dipole and a field-induced stress.

### Elastic symmetry and internal stability

An orthonormal basis for symmetric strains preserves elastic work. In three dimensions the Mandel coordinates are

```math
\eta=(\varepsilon_{xx},\varepsilon_{yy},\varepsilon_{zz},
\sqrt{2}\varepsilon_{yz},\sqrt{2}\varepsilon_{xz},
\sqrt{2}\varepsilon_{xy})^{\mathsf T}.
```

The factors of $`\sqrt{2}`$ count both Cartesian entries of each shear. A stiffness matrix tabulated with engineering shear requires a change of basis before comparing eigenvalues. In a sheet only two normal components and one in-plane shear survive. The wire has a single axial component.

With both minor symmetries and exchange of index pairs, a three-dimensional stiffness has 21 independent components. The [elastic tensor head](../kernel/04_geometry/04_elasticity.py#L135) resolves them into two scalars, two traceless rank-two tensors and one rank-four harmonic. Their dimensions add to $`2+2\times5+9=21`$, with a bond harmonic supplying the final nine components at readout. This decomposition fixes the transformation law of the tensor. The eigenvalues of its Mandel matrix measure stability against homogeneous strain.

The default `elastic_eval_mode="head"` predicts this tensor directly. At inference, [`exact_hessian`](../kernel/09_hamiltonian/05_force_constants.py#L351-L357) evaluates the Green-strain Hessian of the active cell energy. At finite prestress the strain measure matters, since a nonlinear change of strain variables introduces an additional term proportional to the first derivative.

The [relaxation solve](../kernel/09_hamiltonian/05_force_constants.py#L276) first checks the maximum force. The default tolerance is 0.001 eV/Å for relaxation in a cell with internal coordinates. The dense path removes rigid displacements explicitly and tests the smallest internal eigenvalue. Above the default four-atom cutoff a projected conjugate-gradient calculation obtains the action of $`K^+`$ on each strain load. A free wire also admits rotation around its axis. The [projector](../kernel/09_hamiltonian/05_force_constants.py#L308) removes this direction when it generates a nonzero displacement. Negative or unresolved internal curvature interrupts the relaxation calculation.

### Mode charges and the optical limit

Let columns of J span the internal coordinates with mass weighting. If $`J^{\mathsf T}KJ e_\nu=\lambda_\nu e_\nu`$, the mode charge is $`z_\nu=ZJ e_\nu`$. The harmonic static contribution of stable modes is

```math
\alpha_{\rm ion}=\frac{1}{c_\alpha}\sum_\nu
\frac{z_\nu z_\nu^{\mathsf T}}{\lambda_\nu}.
```

At fixed strain this is the lattice contribution under short-circuit boundary conditions. A longitudinal long-wavelength vibration in a polar crystal can carry an additional macroscopic field. The [directional correction](../kernel/09_hamiltonian/05_force_constants.py#L127) uses the electronic dielectric tensor and the Born charges. The same quantities enter the [polar electron–phonon vertex](QUANTUM_BAND_AND_EPC.md).

The [ionic response calculation](../kernel/09_hamiltonian/04_supercells.py#L462) centers the Born charges over the cell. Below a small squared-frequency scale h, the reciprocal eigenvalue is replaced by a smooth compliance. In consistent squared-frequency units the [filter](../kernel/09_hamiltonian/04_supercells.py#L356) with $`z=\lambda/h`$ is

```math
f_h(\lambda)=
\begin{cases}
0 & \lambda\leq 0,\\
z^3(15-24z+10z^2)/h & 0\lt\lambda\lt h,\\
1/\lambda & \lambda\geq h .
\end{cases}
```

Value, slope and curvature match at both ends. The separate stability outputs record whether the stationary structure has a resolved spectrum. With `ionic_closure="distill"`, selected force-constant calculations supervise a learned tensor. With `exact_delta`, the calculation uses the filtered response with a bounded congruence correction. The default `legacy` uses the [learned ionic tensor](../kernel/05_response/02_residues.py#L263).

The electronic contribution survives with the atoms held fixed. The [optical kernel](OPTICAL_RESPONSE.md) takes the static tensor from its interband poles by default. With `static_em_closure_mode="coupled_exact"` it uses the converted electronic field curvature. The `coupled_delta` variant allows a bounded congruence correction. For an insulator the relaxed static response is the electronic contribution plus the ionic increment. In a metal the intraband current has a distinct low-frequency limit.

## Solver diagnostics

The constrained charge and induced-dipole problems have linear residuals at fixed atomic features. The outer feedback calculation instead records the change in its input variables. Keeping the two scales separate distinguishes a stiff or ill-conditioned solve from an appreciable change between successive feature updates.

| Reported field | Meaning in an active calculation |
| --- | --- |
| `qeq_residual` | Maximum of the absolute stationarity defect and the absolute charge error, each evaluated in its native numerical units |
| `qeq_stability_shift` | Extra curvature applied in the constrained charge solve |
| `deq_residual` | Largest absolute component of the residual in the transformed, stabilized dipole system |
| `deq_stability_shift` | Extra curvature of the transformed polarization Hessian |
| `deq_iterations` | One direct equilibrium solve per active structure |
| `coupling_residual_electric` | Site mean of the absolute charge difference from the previous mixed input |
| `coupling_residual_spin` | Site mean of the norm of the moment change from the previous mixed state |
| `coupling_residual` | Larger of these two numerical diagnostics |
| `ionic_probed`, `ionic_stable` | Selection for the internal-mode calculation and resolution above the stability threshold |
| `ionic_min_thz2`, `ionic_unstable_modes` | Lowest internal squared frequency in THz² and count of negative eigenvalues |

For example, a small dipole residual and an appreciable shift describe an accurate solution of a modified quadratic problem. Monitoring the shift identifies which structures are sensitive to the short-range damping or the learned atomic response. The [coupling chapter](COUPLING.md) follows the quantities through a complete forward pass. The [equation index](FORMULAE.md#equation-index) locates the corresponding source definitions.
