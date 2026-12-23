# Physical mechanisms and response functions

A local displacement changes the electrostatic potential even at sites beyond the range of the displaced atom’s bonds. Equilibrating the charge distribution transmits this perturbation across the structure. The force on each atom then depends on which internal variables relax and which quantities the experiment holds fixed.

The local features in E3-miu-GNN set site energies, interaction coefficients and the cost of redistributing charge. The resulting electric field induces dipoles, while the redistributed charge modifies dispersion and the next evaluation of the local bonding energy. Spin alignment enters this update through a scalar, so a magnetic perturbation can also change the electric response.

## Units and conventions

The energy $`U`$ refers to one molecule or simulation cell, with atomic positions and lattice vectors in ångströms. The physical field $`\boldsymbol{\mathcal E}=s\mathbf f`$ is the product of the input field $`\mathbf f`$ and `field_scale`, denoted by $`s`$. A subscript or superscript $`f`$ identifies derivatives in the input coordinates, which coincide with physical coordinates at the default scale of unity.

**Table 1. Units and index order for mechanical, electric and magnetic observables.**

| Quantity | Convention |
| --- | --- |
| Energy, force, force constant | eV, eV/Å, eV/Å² |
| Wire, sheet, bulk stress | eV/Å, N/m, eV/Å³, tensile positive |
| Electric field, dipole | V/Å, e Å |
| Charge, Born effective charge | Multiples of the elementary charge e, polarization axis before displacement axis |
| Polarizability volume, dispersion coefficient C₆ | Å³, eV Å⁶ |
| Spin coordinate, magnetic moment | Dimensionless Cartesian vector, Bohr magnetons |
| Exchange, single-ion anisotropy, antisymmetric exchange | eV in the spin convention of the labels |
| Effective magnetic field | eV per unit spin coordinate |
| Clamped-ion piezoelectric response | C/m² for the bulk tensor, polarization axis before the two strain axes |

The [unit constants](../kernel/01_foundations/01_imports.py#L276-L277) set the Coulomb scale and convert a polarizability volume into an energy curvature,

```math
\begin{aligned}
k_e &=14.3996454784255\ {\rm eV}\,\mathrm{\mathring A}/e^2,\\
c_\alpha&=0.06944615422483141\,
\frac{{\rm eV}}{\mathrm{\mathring A}^{3}({\rm V}/\mathrm{\mathring A})^2}.
\end{aligned}
```

In these units, a potential change of one volt changes the energy of one positive elementary charge by one electron volt. A polarizability expressed directly as an energy per squared field has a conversion factor of unity.

## Spatial and magnetic symmetry

A change of frame with orthogonal matrix $`R`$ and translation $`\mathbf t`$ acts differently on a position, a bond vector and a spin,

```math
\begin{aligned}
\mathbf r_i' &=R\mathbf r_i+\mathbf t,\\
\mathbf d_{ij}'&=R\mathbf d_{ij},\qquad
\mathbf d_{ij}=\mathbf r_j+\mathbf T-\mathbf r_i,\\
\mathbf S_i' &=\det(R)R\mathbf S_i .
\end{aligned}
```

A uniform translation cancels from every bond, including bonds to periodic images displaced by $`\mathbf T`$. The polar bond vector, electric field, and force reverse under inversion, while the axial spin and effective magnetic field retain their signs.

Time reversal changes the sign of a spin even though spatial inversion preserves it. In the absence of an applied magnetic field, reversing all spins at fixed positions and electric field preserves the energy. The resulting force and dipole inherit this even symmetry, whereas the effective magnetic field reverses with the spins. The [symmetry tests](../tests/test_euclidean_symmetry.py) apply spatial transformations to the full configuration and reverse the spins separately.

## Energy and its derivatives

The [sum of the active interactions](../kernel/04_geometry/03_registry.py#L196) defines the energy that generates mechanical, electric and magnetic responses for a given total charge and cell,

```math
\begin{aligned}
U={}&U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}\\
    &+U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
\end{aligned}
```

The site and Coulomb terms form a constrained charge functional whose linear coefficient includes the applied electric potential. The response energy $`U_{\rm resp}`$ includes the work of permanent dipoles and the energy gained through induction. The [execution order](ARCHITECTURE.md#execution-by-physical-dependency) determines which equilibrium distribution enters each term when the field changes.

**Table 2. Dependence of the force on the active interactions.**

| Interaction | Inputs at fixed geometry | Terms differentiated during a displacement |
| --- | --- | --- |
| Local potential | Species, element energies and conditioned atomic features | Bond lengths, directions and feature updates driven by previous solves |
| Charge equilibration | Electronegativity, chemical hardness, field and total charge | Site coefficients, field work and electrostatic kernel |
| Polarization | Atomic response tensors, permanent dipoles, reference charges and field | Local tensors, dipole interaction and the field driving induction |
| Dispersion | Charge, coordination and functional parameters | Pair distances, coordination weights and charge response |
| Spin | Spins, exchange, anisotropy and antisymmetric pair coupling | Geometry of the interactions and magnetic feedback into the atomic features |

Holding the cell fixed gives the force, effective magnetic field, and dipole as the derivatives conjugate to position, spin, and electric field,

```math
\mathbf F_i=-\nabla_{\mathbf r_i}U,\qquad
\mathbf H_i^{\rm eff}=-\nabla_{\mathbf S_i}U,\qquad
\boldsymbol\mu=-\nabla_{\boldsymbol{\mathcal E}}U .
```

The [effective magnetic field](../kernel/11_energy/10_coupled_model.py#L1115-L1125) includes the derivative of the local bonding energy wherever spin information enters the atomic features. Only its transverse component performs work during a rotation at fixed spin length.

### Virtual work and torque balance

In an isolated neutral cluster, a rigid rotation through $`d\boldsymbol\theta`$ changes each position and spin vector $`\mathbf x`$ by $`d\boldsymbol\theta\times\mathbf x`$. Rotating the uniform applied field through the same angle leaves the energy unchanged, so the first variation gives

```math
\sum_i\mathbf r_i\times\mathbf F_i+
\sum_i\mathbf S_i\times\mathbf H_i^{\rm eff}+
\boldsymbol{\mathcal E}\times\boldsymbol\mu=0 .
```

In the laboratory frame, the specimen experiences a torque $`\boldsymbol\mu\times\boldsymbol{\mathcal E}`$ from the fixed external field. Because translation invariance gives $`\sum_i\mathbf F_i=0`$, shifting the origin changes neither the mechanical torque nor the total balance.

In the [four-site calculation](assets/generated/coupled-reciprocity.json) with spin-alignment feedback, the position and spin terms along $`y`$ are $`+7.26952\times10^{-4}`$ and $`-7.59309\times10^{-4}`$ eV. The field term of $`+3.23572\times10^{-5}`$ eV balances their sum. Before rounding, the largest residual over the three axes is $`1.29\times10^{-18}`$ eV.

## Electric perturbation response

The interaction of an electric field with the microscopic dipole operator adds a perturbation $`\widehat V=-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E}`$ to the molecular Hamiltonian. For a molecule with a nondegenerate ground state and fixed nuclei, the energy through second order is

```math
U(\boldsymbol{\mathcal E})=U_0
-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E}
-\tfrac12 c_\alpha
\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E}
+O(\|\boldsymbol{\mathcal E}\|^3).
```

Each virtual transition lowers the ground-state energy by an amount proportional to the squared transition amplitude divided by the excitation energy. In a basis of molecular eigenstates this gives the symmetric static response

```math
c_\alpha\alpha_{ab}=
2\,\mathrm{Re}\sum_{n\ne0}
\frac{\langle 0|\widehat\mu_a|n\rangle
      \langle n|\widehat\mu_b|0\rangle}{E_n-E_0}.
```

Contracting both indices with the same real field direction turns the numerator into an absolute square. A low excitation energy enhances the polarizability only along directions for which the transition carries a dipole.

### Permanent and induced dipoles

Differentiating the quadratic term in the energy adds a field-dependent contribution to the permanent moment, giving $`\boldsymbol\mu=\boldsymbol\mu_0+c_\alpha\alpha\boldsymbol{\mathcal E}`$. A permanent dipole contributes throughout the application of a field, whereas a linear induced dipole grows continuously from zero. Integrating this growth produces the factor of one half in the [induction energy](../kernel/04_geometry/03_registry.py#L208-L213).

For an isolated structure with geometric center $`\mathbf r_c`$, the explicit atomic and charge moments are

```math
\boldsymbol\mu_{\rm atom+charge}
=\sum_i\mathbf p_i^0+\sum_i q_i(\mathbf r_i-\mathbf r_c).
```

Induced moments $`\mathbf p_i`$ respond to the charges and to one another, while charge feedback can also change the local site energies. The [dipole and total polarizability](../kernel/11_energy/10_coupled_model.py#L1010-L1026) follow by differentiating the complete energy. Expressing the polarizability as a volume gives the input-coordinate derivatives

```math
\boldsymbol\mu_f=-\nabla_{\mathbf f}U=s\boldsymbol\mu,\qquad
\alpha_f=-c_\alpha^{-1}\operatorname{sym}\nabla_{\mathbf f}^2 U
=s^2\alpha .
```

Doubling the scale and halving the input field preserves the physical field at which the energy is evaluated. The reported dipole then doubles and the reported polarizability increases by a factor of four.

### Two tensor constructions

The [atomic response](../kernel/11_energy/01_potential.py#L466-L511) combines polar vectors with scalar gates to give the permanent dipoles. To construct each polarizability, the model adds a bounded symmetric traceless matrix from the rank-two channels to a positive isotropic term from the scalar features,

```math
\alpha_i=a_i I+
\frac{0.85a_i}{0.85a_i+\sqrt{\|B_i\|_{\rm F}^2+10^{-12}}}\,B_i .
```

Here $`a_i>0`$ and $`B_i`$ is the unscaled traceless matrix. Since the Frobenius norm bounds its largest absolute eigenvalue, the correction leaves every eigenvalue of $`\alpha_i`$ above $`0.15a_i`$ in exact arithmetic. The [numerical evaluation](../kernel/11_energy/01_potential.py#L417) keeps this margin representable by rescaling the matrix before squaring its entries. The sum of these atomic tensors gives the local response before charge and dipole rearrangement.

An [optical residue](../kernel/04_geometry/04_elasticity.py#L95) can instead vanish along a direction forbidden by symmetry. A Cartesian factor combines an isotropic contribution, a projector onto open directions and a learned traceless tensor,

```math
L_p=a_p I+b_p P_\perp+T_p,\qquad A_p=L_pL_p^{\mathsf T}.
```

The identity $`\mathbf v^{\mathsf T}A_p\mathbf v=\|L_p^{\mathsf T}\mathbf v\|^2`$ makes the residue nonnegative along any probe direction and zero along the null space of $`L_p^{\mathsf T}`$. The [optical response](OPTICAL_RESPONSE.md) connects these spectral weights to the electronic polarizability in the static limit.

## Electrostatics and polarization

### Variational model

Transferring a small amount of charge between two atoms changes the local chemical energy and the potential throughout the structure. In [charge equilibration](https://doi.org/10.1021/j100161a070) (QEq), transfer ceases when adding an infinitesimal charge costs the same energy at every site. For electronegativities $`\chi_i`$, chemical hardnesses $`\eta_i`$ and electrostatic matrix $`K`$, the [charge functional](../kernel/11_energy/03_electrostatics.py#L670-L722) is

```math
\begin{aligned}
U_q(q)&=b^{\mathsf T}q+\tfrac12 q^{\mathsf T}Aq,
&\mathbf 1^{\mathsf T}q&=Q,\\
A&=K+\operatorname{diag}(\eta)+\delta I,
&b&=\chi+\phi_{\rm ext}.
\end{aligned}
```

Here $`Q`$ is the total charge and $`\delta`$ is an additional scalar hardness when the charge curvature requires stabilization. A homogeneous field acts on an isolated structure through the potential $`\phi_{{\rm ext},i}=-(\mathbf r_i-\mathbf r_c)\cdot\boldsymbol{\mathcal E}`$ measured from its geometric center. For a periodic structure this potential also depends on the [choice of representatives](#electric-work-in-a-periodic-cell) for sites related by lattice translations.

Adding a common potential $`v`$ to every site changes the energy by $`vQ`$. The work of moving charge between sites is unchanged because the total charge remains fixed.

### Exact constrained solve

Each structure has one Lagrange multiplier $`\lambda`$ and one equation for the total charge,

```math
Aq+b+\lambda\mathbf 1=0,\qquad
\mathbf 1^{\mathsf T}q=Q.
```

For $`N`$ atoms choose the uniform reference $`q_0=(Q/N)\mathbf 1`$ and represent charge fluctuations in the [Helmert basis](../kernel/11_energy/03_electrostatics.py#L551). Column $`k`$ of the basis matrix $`B`$ contains $`k`$ ones followed by $`-k`$ and zeros, with normalization $`1/\sqrt{k(k+1)}`$. These $`N-1`$ orthonormal columns span the neutral subspace and eliminate the multiplier from the reduced equations,

```math
\begin{aligned}
B^{\mathsf T}B&=I,& B^{\mathsf T}\mathbf 1&=0,& q&=q_0+Bz,\\
A_N&=B^{\mathsf T}AB,&
A_Nz&=-B^{\mathsf T}(Aq_0+b).
\end{aligned}
```

Positive definiteness of the neutral curvature $`A_N`$ guarantees a unique equilibrium for any set of site potentials. A single atom has no neutral coordinate, so its charge is fixed directly by $`Q`$.

The [Cholesky solve](../kernel/11_energy/03_electrostatics.py#L734-L755) uses $`A_N+\epsilon I`$, where $`\epsilon=\max(10^{-10},10\epsilon_{\rm mach})`$ in numerical hardness units. Two triangular solves give $`z`$, and averaging the entries of $`-(Aq+b)`$ recovers $`\lambda`$. The reported energy and residual use $`A`$, including the additional hardness $`\delta`$. Storing this dense matrix requires $`O(N^2)`$ memory, and projection and factorization each require $`O(N^3)`$ operations.

Differentiation of the stationary equations at fixed total charge gives the redistribution induced by changes in the site potentials and curvature,

```math
dq=-B A_N^{-1}B^{\mathsf T}\bigl[db+(dA)q\bigr].
```

The potential response is symmetric, annihilates a uniform perturbation and preserves total charge. For a field acting on fixed site coordinates collected as the rows of $`D`$, the potential shift is $`db=-D\,d\boldsymbol{\mathcal E}`$. Substituting this perturbation into the charge differential gives the charge-transfer contribution to the polarizability at fixed coefficients,

```math
c_\alpha\alpha_q
=D^{\mathsf T}B A_N^{-1}B^{\mathsf T}D .
```

Each neutral mode contributes the square of its projected dipole divided by the curvature of the energy along that mode. Either a larger dipole projection or a softer mode increases the response. A field perpendicular to the mode dipole cannot drive charge redistribution through that mode.

For the charge functional at its exact minimum, the term proportional to $`dq`$ vanishes because $`-\lambda\mathbf 1^{\mathsf T}dq=0`$. The remaining differential depends on changes to the linear and quadratic coefficients alone,

```math
dU_q^*=q^{\mathsf T}db+\tfrac12q^{\mathsf T}(dA)q .
```

The same charge relaxation changes the curvature along an atomic displacement or strain. For a perturbation $`h`$, the projected gradient changes at fixed charge distribution by $`l_h=B^{\mathsf T}[(\partial_h A)q+\partial_h b]`$ per unit perturbation. Allowing the charges to equilibrate under a second perturbation $`k`$ changes the mixed derivative to

```math
\partial_k\partial_h U_q^*
=\left.\partial_k\partial_h U_q\right|_{q}
-l_k^{\mathsf T} A_N^{-1}l_h.
```

For $`h=k`$, relaxation can only lower the curvature of this quadratic contribution. A mixed response can have either sign, set by the relative orientation of the two perturbations in the neutral subspace. A uniform potential perturbation has $`l_h=0`$, so it leaves every mixed relaxation term unchanged.

The numerical diagonal increment leaves a projected stationarity defect $`B^{\mathsf T}(Aq+b)=-\epsilon z`$ in exact arithmetic. The corresponding energy differential acquires the term $`-\epsilon z^{\mathsf T}dz`$, and the charge differential uses $`(A_N+\epsilon I)^{-1}`$. Automatic differentiation follows the actual solve and energy evaluation.

Dispersion, induction, and subsequent feature updates also depend on the equilibrium charge. For any such contribution $`V(q)`$, the force retains the term $`-(\partial q/\partial\mathbf r_i)^{\mathsf T}\nabla_q V`$. Stationarity removes the charge variation only from the functional whose minimum defines that particular distribution.

### Charge transfer at large separation

A neutral pair at positions $`0`$ and $`L`$ illustrates how a global charge constraint affects dissociation. Writing the charges as $`q`$ and $`-q`$ leaves a single neutral curvature $`J=A_{11}+A_{22}-2A_{12}>0`$. Resolving the field along the pair axis gives the equilibrium charge and longitudinal polarizability,

```math
\begin{aligned}
U_q&=(\chi_1-\chi_2+\mathcal E L)q+\tfrac12 Jq^2,\\
q^*&=(\chi_2-\chi_1-\mathcal E L)/J,\\
c_\alpha\alpha_{q,\parallel}
&=\partial_{\mathcal E}(-Lq^*)=L^2/J .
\end{aligned}
```

For a pair with separation vector $`\mathbf d`$ the charge-transfer contribution is a rank-one tensor, $`c_\alpha\alpha_q=\mathbf d\mathbf d^{\mathsf T}/J`$. A transverse field adds the same potential at both sites, so it can polarize individual atoms without driving charge between them.

Consider two Gaussian sites at $`x=\pm1`$ Å with the carbon width of 0.76 Å and equal chemical hardnesses of 2 eV/e². Assign electronegativities of 2 and 1 eV/e to the left and right sites, respectively. The [free-space interaction](#free-space-and-local-images) gives $`J=11.88353`$ eV/e². The zero-field [charge calculation](../kernel/11_energy/03_electrostatics.py#L695-L765) gives $`-0.084150`$ e on the left and $`+0.084150`$ e on the right, a dipole of 0.168300 e Å. Its longitudinal slope of 0.336600 e Å²/V corresponds to a charge-transfer polarizability of 4.84693 Å³.

If the sites retain different electronegativities and finite hardnesses as $`A_{12}`$ vanishes, the fragments retain a [fractional charge at dissociation](https://doi.org/10.1007/978-90-481-2596-8_19). Even identical sites retain the quadratic increase in charge-transfer polarizability at fixed $`J`$. Long paths for charge exchange can similarly produce [superlinear growth of polarizability](https://doi.org/10.1063/1.2872603) in large insulating molecules. [Distance-dependent charge transfer](https://doi.org/10.1016/j.cplett.2007.02.065) addresses a different physical constraint, the loss of electronic contact between separating fragments.

### Curvature and numerical stability

The stability of charge transfer depends on the curvature along variations with $`\mathbf1^{\mathsf T}dq=0`$. Adding the same constant to every element of the Coulomb kernel leaves the energy of each neutral variation unchanged. The distinction matters in an open wire or sheet, where the potential reference can change the sign of an eigenvalue of the full matrix.

For Gaussian site densities, the Coulomb energy of a neutral variation is an integral of the squared Fourier amplitude with nonnegative weights. The zero-mode subtraction vanishes on these variations, and the [slab correction](#slab-correction) adds a positive semidefinite term. Thus for the free-space, wire, sheet, and bulk Gaussian kernels,

```math
x^{\mathsf T}B^{\mathsf T}
\big[K+\operatorname{diag}(\eta)\big]Bx
\geq \min_i\eta_i\,\|x\|^2 .
```

During a displacement, a different site can acquire the lowest hardness. The solver maintains continuity of the derivatives at such a crossing by using a smooth lower bound with fixed capacity $`D_{\max}=2^{24}`$. For $`1<N\leq D_{\max}`$ sites and $`\tau_q=10^{-5}`$ eV/e², the bound is

```math
\begin{aligned}
\ell_q&=-\tau_q\log\!\left[
  \frac{D_{\max}}{N}\sum_i e^{-\eta_i/\tau_q}\right],\\
0&\leq \min_i\eta_i-\ell_q\leq \tau_q\log D_{\max}.
\end{aligned}
```

After factoring out the largest exponential, the sum including its prefactor lies between $`D_{\max}/N`$ and $`D_{\max}`$. The resulting bound lies at most $`1.664\times10^{-4}`$ eV/e² below the smallest hardness. Repeating the same list of hardnesses preserves the average inside the logarithm.

The default chemical hardness floor of 0.25 eV/e² exceeds the stability target of 0.10 eV/e² by more than this margin. The Gaussian charge solve therefore adds zero curvature. Setting `qeq_molecular_hardness_min` above the common floor increases the free-space Gaussian hardness while retaining the same Coulomb self energy.

For point charges and the direct pair kernel, the [spectral bound](../kernel/11_energy/03_electrostatics.py#L41) acts on $`M=B^{\mathsf T}[K+\operatorname{diag}(\eta)]B`$. The damped dipole equilibrium uses the same construction on its symmetric matrix in scaled coordinates. For $`d`$ active coordinates, subtracting the mean eigenvalue $`m=\operatorname{tr}M/d`$ gives the centered matrix $`C=M-mI`$. The target curvature $`f`$ sets the smoothing scale in the native units of each matrix.

```math
\begin{aligned}
R^{16}&=\frac{D_{\max}}{d}
  \operatorname{tr}\!\left[(C^2+10^{-8}I)^8\right],\\
p&=2^{24},\qquad \tau=10^{-8}+0.002|f|,\qquad S=R+p\tau,\\
X&=I-C/S,\qquad
u_p=\left[\frac{D_{\max}}{d}\operatorname{tr}(X^p)\right]^{1/p},\\
\ell&=m-S(u_p-1).
\end{aligned}
```

Since $`d\leq D_{\max}`$, the first trace bounds the centered spectral radius, $`R\geq\|C\|_2`$. The matrix $`X`$ is positive definite, with largest eigenvalue $`1+(m-\lambda_{\min})/S`$ for $`\lambda_{\min}=\lambda_{\min}(M)`$. Bounding its trace moment between the contribution of that eigenvalue and the sum of $`d`$ such contributions gives

```math
0\leq\lambda_{\min}-\ell
\leq\big(D_{\max}^{1/p}-1\big)(S+m-\lambda_{\min}).
```

The high moment order keeps the prefactor below $`10^{-6}`$ even when a long-wavelength Coulomb mode raises the upper end of the spectrum. The calculation tracks the deviation of each normalized power from the identity through 24 squarings. The recurrence $`(I+Y)^2-I=2Y+Y^2`$ preserves small corrections without subtracting nearly equal diagonal terms.

For a direct sum of identical copies, both the trace and active dimension grow by the replication factor. Every normalized moment and its derivatives under a common perturbation then remain unchanged. Distinct fragments in one graph can instead have different limiting curvatures. An active scalar shift then changes the response of every fragment in that graph, even at large separation. Independently equilibrated fragments use separate graphs and charge constraints. An interacting periodic supercell can also introduce new collective modes. The [supercell calculation](../tests/test_charge_stability.py) compares the resulting charge energy per site across cells with different long-wavelength spectra.

The solver converts the curvature deficit $`g=f-\ell`$ into a nonnegative shift, using $`\ell_q`$ for Gaussian charges. A transition region of half-width $`w=10^{-3}`$ in the units of the matrix connects the two linear branches,

```math
\delta(g)=
\begin{cases}
0 & g\le -w,\\
w t^4(5-6t+2t^2) & -w<g<w,\\
g & g\ge w,
\end{cases}
\qquad t=\frac{1+g/w}{2}.
```

The interpolation matches the value and first three derivatives of the adjacent branches at both endpoints. Its dimensionless polynomial has nonnegative second derivative $`60t^2(1-t)^2`$ in $`t`$. Convexity places the interpolant above its endpoint tangents, giving $`\delta\geq\max(0,g)`$ and a minimum curvature of at least $`f`$.

A geometry-dependent shift adds $`\tfrac12\|q\|^2d\delta`$ to the charge-energy differential. Retaining this term in the force gives the derivative of the same energy used in the solve. The shift records the change in curvature, while the residual measures stationarity for the resulting matrix.

### Electrostatic boundaries and periodicity

Lattice periodicity identifies each charge with its translated copies along the vectors that span the material. A wire, for example, has a discrete set of axial wave vectors and a continuum of transverse wave vectors. A batch may mix geometries of different dimensions because each structure retains its own [electrostatic kernel](../kernel/11_energy/03_electrostatics.py#L568).

**Table 3. Electrostatic boundary conditions for charge equilibration.**

| Geometry and selection | Interaction | Boundary convention |
| --- | --- | --- |
| Molecule with `qeq_gaussian_molecular=True` | Gaussian densities in free space | Finite electrostatic self energy |
| Periodic structure with `periodic_response="gaussian_open"` | Gaussian Green function in the periodic and open subspaces | Only the physical lattice vectors repeat |
| Wire with `enable_pme=True` | One-dimensional Gaussian or point-charge Ewald sum | Open transverse plane |
| Sheet with `enable_pme=True` | Three-dimensional Gaussian or point-charge sum | Padded cell with nonzero volume and an optional slab correction |
| Bulk with `enable_pme=True` and `qeq_gaussian_pme=True` | Reciprocal Gaussian Gram matrix | Omitted zero wave vector |
| Bulk with `enable_pme=True` and `qeq_gaussian_pme=False` | Point-charge Ewald sum | Real and reciprocal sums with self and uniform-background corrections |
| Direct pairs | Softened pair potential | Local image convention and a finite diagonal in the current metric formulation |

For periodic structures the [Green function selector](../kernel/11_energy/03_electrostatics.py#L331) takes precedence over the charge-kernel flags. In `periodic_response="auto"` mode, a nonlegacy static or ionic response, an exact elastic Hessian, or coupled exact phonons select the Gaussian Green function. The same lattice then determines the periodic images of charges and dipoles.

In other periodic calculations, `enable_pme=True` selects explicit lattice sums for the dense charge matrix. The flag `qeq_gaussian_pme` selects Gaussian densities or point charges, and `qeq_ew3dc` controls the slab correction. Polarization in this case uses damped local pairs. A long-range charge sum alone therefore leaves the dipole interaction dependent on the local image convention.

#### Free space and local images

Two spherical Gaussian charges of widths $`s_i`$ and $`s_j`$ have a relative coordinate with variance $`s_{ij}^2=s_i^2+s_j^2`$ along each axis. Averaging the free-space Coulomb potential over this relative coordinate gives the interaction and its diagonal limit,

```math
K_{ij}=k_e\frac{\operatorname{erf}(r_{ij}/\sqrt{2s_{ij}^2})}{r_{ij}},
\qquad
K_{ii}=\frac{k_e}{\sqrt{\pi}\,s_i}.
```

The model takes the widths from covalent radii bounded between 0.60 and 1.20 Å. A short-distance series preserves the finite limit and its derivatives when the centers coincide. The factor of one half in $`U_{q,\rm Coul}`$ turns the diagonal element into a self energy $`K_{ii}q_i^2/2`$.

For direct pairs, the smoothing length $`s_{\rm pair}`$ set by `qeq_smearing` gives a kernel $`k_e/\sqrt{r_{ij}^2+s_{\rm pair}^2}`$. The current metric convention retains the diagonal $`k_e/s_{\rm pair}`$. Near a tie between periodic images, the metric averages of squared distances and displacement vectors carry different information. For two exactly opposite images, the vector average vanishes while the mean squared distance remains finite.

#### Gaussian charges with open transverse directions

Let $`d`$ be the dimension of the periodic span, $`M_d`$ its length, area or volume, and $`h=3-d`$ the number of open directions. For two Gaussian charges separated by $`\mathbf r_{ij}`$, denote the transverse displacement by $`\boldsymbol\rho`$ and set $`a=(s_i^2+s_j^2)/2`$. For a wire or sheet, the Fourier kernel separates into discrete reciprocal lattice vectors $`\mathbf G`$ and continuous transverse wave vectors $`\mathbf k`$. Each $`G\ne0`$ term converges directly, while the zero mode requires a common potential reference.

```math
\begin{aligned}
K_{ij}&=\frac{4\pi k_e}{M_d}
\sum_{\mathbf G}w_G^2\cos(\mathbf G\cdot\mathbf r_{ij})\,I_h,\\
I_h&=\int\frac{d^h k}{(2\pi)^h}
\frac{e^{-a(G^2+k^2)}\cos(\mathbf k\cdot\boldsymbol\rho)}
     {G^2+k^2}.
\end{aligned}
```

The weight $`w_G`$ tapers the large periodic wave vectors. Expressing $`1/(G^2+k^2)`$ as a Laplace integral over positive $`t`$ allows the transverse Gaussian integral to be evaluated analytically. For $`h=1,2`$ the same expression covers every mode after the subtraction at the origin,

```math
I_h=\int_0^\infty\!\left[
\frac{e^{-(a+t)G^2-\rho^2/[4(a+t)]}}{[4\pi(a+t)]^{h/2}}
-\frac{\mathbf 1_{G=0}}{[4\pi(a_{\rm ref}+t)]^{h/2}}
\right]dt .
```

The common reference $`a_{\rm ref}=1`$ Å² removes the position-independent divergence from the wire and sheet integrals. The physical lattice vectors determine both $`M_d`$ and the reciprocal grid, leaving the result independent of transverse vacuum padding.

Changing the reference from $`a_{\rm ref}`$ to $`a'_{\rm ref}`$ adds $`c\mathbf1\mathbf1^{\mathsf T}`$ to $`K`$. Integrating the difference of the two reference terms gives

```math
c=
\begin{cases}
\displaystyle
\frac{k_e}{L}\log\!\frac{a'_{\rm ref}}{a_{\rm ref}}, & d=1,\\[6pt]
\displaystyle
\frac{4\sqrt{\pi}\,k_e}{A}
\left(\sqrt{a'_{\rm ref}}-\sqrt{a_{\rm ref}}\right), & d=2 .
\end{cases}
```

Here $`L`$ denotes the wire period and $`A`$ the sheet area. For a cell of charge $`Q`$, the site potentials change by $`cQ`$ and the cell energy by $`cQ^2/2`$. The minimizing charges at fixed site coefficients remain unchanged. The dependence of $`c`$ on the cell measure enters the strain derivative when $`Q\ne0`$.

#### Axial Ewald sum

The [wire calculation](../kernel/11_energy/03_electrostatics.py#L586) also admits a split into real-space images and reciprocal modes. For a repeat length $`L`$, axial separation $`z`$, and transverse separation $`\rho`$, the image radii are $`r_n^2=\rho^2+(z+nL)^2`$. The Ewald parameter $`a_{\rm E}`$ sets the range of the real-space complement, with each Gaussian pair contributing a term proportional to

```math
\frac{\operatorname{erfc}(a_{\rm E}r_n)
-\operatorname{erfc}(r_n/\sqrt{2s_{ij}^2})}{r_n}.
```

For point charges the second complementary error function vanishes at finite separation. Removing the central self pair leaves the diagonal subtraction $`-2k_e a_{\rm E}/\sqrt{\pi}`$ in $`K`$. For $`k_m=2\pi m/L`$ with $`m>0`$, combining opposite reciprocal vectors gives the contribution

```math
K_{\ne0}(z,\rho)=\frac{2k_e}{L}
\sum_{m=1}^{\infty}\cos(k_m z)
\int_0^1
\exp\!\left(-a_{\rm E}^2\rho^2 u-
 \frac{k_m^2}{4a_{\rm E}^2 u}\right)\frac{du}{u}.
```

The uniform axial mode retains the transverse dependence and the potential reference of the open integral,

```math
\begin{aligned}
K_0(\rho)&=\frac{k_e}{L}
\left[2\log(2a_{\rm E}\sqrt{a_{\rm ref}})
-\operatorname{Ein}(a_{\rm E}^2\rho^2)\right],\\
\operatorname{Ein}(x)&=\int_0^x\frac{1-e^{-t}}{t}\,dt .
\end{aligned}
```

The constant in brackets cancels in the energy of a neutral wire and contributes to that of a charged repeat unit. Changing the splitting parameter at fixed reference redistributes the electrostatic energy between real and reciprocal space. [Replication of the cell](../tests/test_wire_reference.py) preserves the energy per repeat, even when the split varies with cell length. Centering a pair by an integer translation retains the strain dependence of $`nL`$ in the axial stress.

#### Slab correction

The [slab calculation](../kernel/11_energy/03_electrostatics.py#L613) uses the full padded volume $`V=AH`$, where $`A`$ is the area of the periodic cell and $`H`$ is its normal height. For a neutral sheet, the interaction between repeated normal dipoles gives the [Yeh–Berkowitz correction](https://doi.org/10.1063/1.479595). Writing $`M=\sum_iq_i z_i`$ for the normal dipole gives $`\Delta U=2\pi k_e M^2/V`$. Only one collective coordinate enters this quadratic form.

A net charge $`Q`$ introduces a uniform compensating background. Its potential varies quadratically across the sheet, so both the first and second moments enter the [charged-slab correction](https://doi.org/10.1063/1.3216473). A point charge has $`s_i=0`$, whereas a spherical Gaussian of width $`s_i`$ contributes its axial variance to the second moment. With all heights measured from a common origin,

```math
\begin{aligned}
M_2 &= \sum_i q_i (z_i^2+s_i^2),\\
\Delta U &= \frac{2\pi k_e}{V}
\left(M^2-QM_2-\frac{Q^2H^2}{12}\right),\\
\Delta K_{ij} &=-\frac{2\pi k_e}{V}
\left[(z_i-z_j)^2+s_i^2+s_j^2+\frac{H^2}{6}\right].
\end{aligned}
```

The combination $`M^2-QM_2`$ is invariant under a common shift of all heights. At fixed charges the surface force is $`-4\pi k_e q_i(M-Qz_i)/V`$, which vanishes on a neutral site and sums to zero over the cell. The [force calculation](../tests/test_electric_branch.py) checks both point and Gaussian sites. Increasing the vacuum spacing suppresses the remaining image interactions, while the sheet stress retains the area normalization.

#### Bulk Gaussian and point-charge sums

In a three-dimensional cell of volume $`V`$, a Gaussian site contributes a form factor $`e^{-s_j^2G^2/2}`$. Summing the weighted site densities gives the structure factor and the Coulomb energy per cell,

```math
\begin{aligned}
S(\mathbf G)&=\sum_j q_j e^{-s_j^2G^2/2}e^{i\mathbf G\cdot\mathbf r_j},\\
U_{q,\rm Coul}&=\frac{2\pi k_e}{V}
\sum_{\mathbf G\ne0}w_G^2\frac{|S(\mathbf G)|^2}{G^2}.
\end{aligned}
```

Omitting the zero wave vector sets the uniform-background convention. The [Gram calculation](../kernel/11_energy/03_electrostatics.py#L294) stores one vector from each opposite pair and doubles its weight. The real and imaginary parts of the density each give a positive semidefinite matrix, including the finite self interaction. The taper decreases smoothly from unity at 6 Å⁻¹ to zero at 6.5 Å⁻¹. It enters the energy squared because it multiplies the density amplitude in each factor of the Gram matrix.

In a point-charge Ewald sum the auxiliary width $`\sigma`$ determines how the Coulomb interaction splits between real and reciprocal space. Write $`r_{ij\mathbf T}=\|\mathbf r_j+\mathbf T-\mathbf r_i\|`$ for the translated pair distance and $`S_0(\mathbf G)=\sum_jq_j e^{i\mathbf G\cdot\mathbf r_j}`$ for the point-charge structure factor. The real and reciprocal contributions combine with self and background corrections to give

```math
\begin{aligned}
\frac{U_{q,\rm Coul}}{k_e}
={}&\frac12\sum_{ij\mathbf T}'q_iq_j
\frac{\operatorname{erfc}(r_{ij\mathbf T}/(\sqrt{2}\sigma))}
     {r_{ij\mathbf T}}\\
&+\frac{2\pi}{V}\sum_{\mathbf G\ne0}
\frac{e^{-\sigma^2G^2/2}}{G^2}|S_0(\mathbf G)|^2\\
&-\frac{1}{\sqrt{2\pi}\,\sigma}\sum_i q_i^2
-\frac{\pi\sigma^2}{V}Q^2 .
\end{aligned}
```

The primed sum excludes only the coincident self interaction with $`i=j`$ and $`\mathbf T=0`$. Even a one-atom primitive cell therefore interacts with all its translated images within the real-space cutoff. The last term is independent of the positions at fixed cell and vanishes for a neutral structure.

The real sum counts both orientations out to $`9\sigma`$, and the reciprocal sum extends to $`\max(9/\sigma,2\pi/\lambda_{\rm lr})`$. The parameters `qeq_pme_smearing` and `qeq_pme_lr_wavelength` set $`\sigma`$ and $`\lambda_{\rm lr}`$, respectively. With $`N_G`$ retained modes, forming the dense reciprocal matrix takes $`O(N_GN^2)`$ work before the constrained solve.

## Thole-damped polarization equilibrium

Each polarizable atom responds to the induced moments of its neighbors and contributes in turn to the fields that polarize them. The dipole equilibrium is collective even when each site has a linear polarizability. In dipole equilibration, the direct calculation damps the short-range fields of local pairs. The periodic Gaussian calculation obtains those fields by differentiating the lattice Green function.

### Short-range damping

The scalar and tensor solvers share two unit conventions. For a field in V/Å, the polarizability volume $`v_i`$ in Å³ gives a dipole response $`v_i/k_e`$ in e Å²/V. Here $`k_e`$ is the Coulomb constant in eV Å/e². A response supplied directly in energy per squared field already contains this conversion. Only the volume enters the damping length. The [unit comparison](../tests/test_electric_branch.py) uses the same isotropic atom in both conventions and compares the induced moments, energy and stability shift.

The inverse-cube field of a point dipole can overwhelm the local energy cost of induction at short distances. [Thole damping](https://doi.org/10.1016/0301-0104(81)85176-2) introduces a length scale set by the polarizability volumes $`v_i,v_j`$ of the two sites. For the exponential form, the parameter $`a`$ is `deq_damping` and the two radial factors are

```math
\begin{aligned}
u_{ij}&=\frac{r_{ij}}{(v_i v_j)^{1/6}}, & x&=a u_{ij}^3,\\
f_3&=1-e^{-x}, & f_5&=1-(1+x)e^{-x}.
\end{aligned}
```

The vector $`\mathbf R_{ij}=\mathbf r_i-\mathbf r_j`$ points from source to probe and has unit direction $`\widehat{\mathbf R}_{ij}`$. The electric field of the reference charges and the [dipole interaction tensor](../kernel/04_geometry/04_elasticity.py#L117) are

```math
\begin{aligned}
\mathbf E_{q,i}&=k_e\sum_{j\ne i}q_j
   \frac{f_3}{r_{ij}^3}\mathbf R_{ij},\\
T_{ij}&=\frac{k_e}{r_{ij}^3}
\left(3f_5\widehat{\mathbf R}_{ij}\widehat{\mathbf R}_{ij}^{\mathsf T}
-f_3 I\right),\qquad i\ne j .
\end{aligned}
```

The short-range expansion $`f_3=x+O(x^2)`$ removes the inverse-cube divergence, while $`f_5=x^2/2+O(x^3)`$ makes the directional term vanish at contact. Evaluating $`f_5=e^{-x}\sum_{k\ge2}x^k/k!`$ for small $`x`$ preserves that quadratic behavior. The point-dipole field reappears at long range as the damping factors approach unity. Near an image tie the average of the unit dyads retains the even response of a pair of opposite directions.

The [atomic tensor calculation](../kernel/11_energy/03_electrostatics.py#L777) symmetrizes each polarizability in volume units and applies the spectral bound with a target of $`10^{-5}`$ Å³. It then limits the Frobenius norm to `deq_alpha_max`, by default 100 Å³. In `scp_tensor=True` mode, one third of the trace sets the damping volume and the full tensor determines the induced dipole. The isotropic option uses the mean diagonal polarizability for each direction.

### Permanent electrostatic interactions

A permanent dipole couples to the applied field, the field of the reference charges, and the other permanent dipoles. Stack the site vectors into $`p^0`$ and repeat the applied field on every site to form $`E`$. In the default dipole equilibrium model, `deq_permanent_interactions=True` combines the internal interactions of permanent dipoles with the external work,

```math
U_{\rm perm}
=-(p^0)^{\mathsf T} E-(p^0)^{\mathsf T}E_q
-\tfrac12(p^0)^{\mathsf T}T p^0 .
```

Each charge–dipole interaction appears once because the source of the field is a charge and the object responding to it is a dipole. In the last contraction every dipole acts as both source and probe, so a factor of one half removes the repeated orientation. The internal interactions contribute to the forces even at zero applied field.

For a [collinear pair](../tests/test_coupled_limits.py) with charges $`q,-q`$ and signed dipoles $`p_1^0,p_2^0`$ along the bond, the long-range limit illustrates both terms. For positive $`q`$, the charge field points along the bond from the first site toward the second at either end. Outside the damping region, the internal energy and radial force for fixed charges and moments are

```math
\begin{aligned}
U_{\rm perm,int}
&=-k_e\left[\frac{q(p_1^0+p_2^0)}{r^2}
       +\frac{2p_1^0p_2^0}{r^3}\right],\\
-\partial_rU_{\rm perm,int}
&=-2k_e\left[\frac{q(p_1^0+p_2^0)}{r^3}
       +\frac{3p_1^0p_2^0}{r^4}\right].
\end{aligned}
```

The external work $`-(p^0)^{\mathsf T}E`$ enters the total energy once, after the dipole solve. Setting `deq_permanent_interactions=False` retains the permanent field in the induction problem and omits the two internal terms of $`U_{\rm perm}`$.

Adding an induced moment $`p`$ to $`p^0`$ changes the dipole interaction energy by $`-p^{\mathsf T}T p^0-p^{\mathsf T}Tp/2`$. Symmetry of the pair matrix gives the first term a unit coefficient, so the permanent moments contribute their full field to the induction problem.

### Symmetric exact equilibrium

For a block-diagonal atomic polarizability $`A=LL^{\mathsf T}`$ in field units, the local cost of inducing the moments is $`p^{\mathsf T}A^{-1}p/2`$. Minimizing this cost together with the electric interactions gives the unstabilized equation for the induced dipoles,

```math
b=E+E_q+Tp^0,\qquad p=A(b+Tp).
```

Substituting $`p=Lx`$ gives a symmetric linear system in which a dimensionless shift $`\delta_p`$ can raise the smallest curvature,

```math
\begin{aligned}
M&=I-\operatorname{sym}(L^{\mathsf T}TL)+\delta_p I,& y&=L^{\mathsf T}b,\\
U_{\rm ind}(x)&=\tfrac12 x^{\mathsf T}Mx-x^{\mathsf T}y,& Mx&=y .
\end{aligned}
```

Inserting the stationarity condition $`Mx=y`$ in the quadratic energy gives the minimum $`U_{\rm ind}=-x^{\mathsf T}y/2`$. Along an eigenvector of $`M`$, a small positive eigenvalue amplifies the response to the corresponding component of the driving field. For the damped interaction the [direct solve](../kernel/11_energy/04_polarization.py#L132-L167) sets a lower target of 0.05 for this curvature.

In the `gaussian_open` calculation, the electric field and dipole interaction tensor are derivatives of the Green function with the corresponding charge and dipole widths. Subtracting the isolated self interaction retains the contribution of every translated image of the same site. For an atomic polarizability $`A_i=L_iL_i^{\mathsf T}`$, the dipole width depends on $`c_0=k_e/(6\sqrt{\pi})`$ through

```math
\sigma_i^3=(0.60\,\mathrm{\mathring A})^3+
\frac{c_0}{0.8}\sqrt{\|A_i\|_{\rm F}^2+10^{-22}} .
```

The second derivative of the isolated Gaussian potential contributes a self term $`c_0 I/\sigma_i^3`$. Let $`G`$ denote the positive semidefinite matrix of the dipole-density Fourier energy, including the on-site term. With $`T=\operatorname{diag}_i(c_0 I/\sigma_i^3)-G`$ and $`\delta_p=0`$, the scaled curvature satisfies

```math
x^{\mathsf T}Mx
=\|x\|^2-\sum_i \frac{c_0}{\sigma_i^3}\|L_i x_i\|^2
 +(Lx)^{\mathsf T}G(Lx)
\geq 0.2\|x\|^2 .
```

The subtracted term on each site is bounded by $`c_0\|A_i\|_{\rm F}\|x_i\|^2/\sigma_i^3\leq0.8\|x_i\|^2`$. This bound holds independently of the number of periodic sites. The [replication test](../tests/test_charge_stability.py) follows the energy and its first three strain derivatives for wires, sheets, and bulk cells.

Differentiating the equilibrium equations gives the collective response to a change in geometry, field or model parameter,

```math
dx=M^{-1}\bigl(dy-(dM)x\bigr),\qquad
dp=(dL)x+L\,dx .
```

The term $`(dL)x`$ accounts for the change in each atomic response tensor, while $`L\,dx`$ includes the field rearrangement throughout the structure. The same factorization of the curvature matrix serves the equilibrium equation and its differential.

### Separation of baseline and field-induced charges

The default `film_zero_field=True` evaluates the equilibrium charges and potentials for feature updates at zero applied field. On the resulting features, the [final calculation](../kernel/11_energy/10_coupled_model.py#L912-L918) solves for field-dependent charges. The reference distribution at zero field supplies the charges for induction and dispersion. The applied field enters the induction equations directly.

A field perturbation redistributes the final charges at fixed reference charges, whereas an atomic displacement can change both distributions. Setting `film_zero_field=False` also allows the applied field to perturb the features during the charge updates.

## Charge and spin feedback

A spin rotation at fixed bond length changes the alignment of neighboring spins. When the alignment enters the interaction blocks, it can also change site electronegativities and drive charge transfer. The resulting dipole provides an electric signature of magnetic order.

![Site charges and potentials combine with spin lengths and pair angles to modulate scalar and directional features in the next interaction pass.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Figure 1. Charge transfer and magnetic order in the local interactions.** Charge equilibration fixes the total charge while redistributing it among sites. Exchange favors a relative spin orientation determined by the sign of the pair coefficient. Feature-wise linear modulation combines the electric and magnetic inputs through scalar gains and shifts that preserve the transformation laws of the atomic features.

### Scalar conditioning of directional features

The radial weight $`w_{ij}`$ gives the strength of each neighbor in the alignment descriptor and the sum $`m_i=\sum_j w_{ij}`$ measures the local coordination. The descriptor and the [bounded scalar map](../kernel/03_backbone/03_radial_filters.py#L136) used in its normalization are

```math
a_i=\frac{\sum_j w_{ij}\,\mathbf S_i\cdot\mathbf S_j}
          {\sqrt{1+m_i^2}},\qquad
b_c(x)=\frac{x}{\sqrt{1+(x/c)^2}} .
```

The denominator keeps the alignment smooth as a last neighbor crosses the cutoff. Each site supplies four scalars to feature-wise linear modulation (FiLM),

```math
\xi_i=\left(
a_i^{\rm el}\tanh \bar q_i,\,
a_i^{\rm el}\tanh(\bar\phi_i/10),\,
a_i^{\rm mag}b_4(\|\mathbf S_i\|^2),\,
a_i^{\rm mag}b_4(a_i)
\right).
```

The activity factors $`a_i^{\rm el}`$ and $`a_i^{\rm mag}`$ select the electric and magnetic inputs independently. The update takes the charges in elementary units and the mixed Coulomb potential derived from $`Kq`$ in volts. Global spin reversal preserves the two magnetic descriptors, while a relative rotation of neighboring spins can change their alignment.

For a charged cell the [potential reference](#gaussian-charges-with-open-transverse-directions) also enters the feature update. A common shift of $`cQ`$ in the potential changes the second input to the modulation even when the minimizing charges remain fixed. Training and inference use the same convention for the [wire zero mode](#axial-ewald-sum) and the transverse sheet integral.

Before each [interaction block](../kernel/03_backbone/06_propagation.py#L184-L200), an affine function of $`\xi_i`$ supplies three values per feature channel. The resulting gains and scalar shift transform the features according to

```math
\begin{aligned}
s'&=(1+\gamma_s)s+\beta_s,\\
X'&=(1+\gamma_t)X,\qquad X\in\{v,a,t_2,t_3\}.
\end{aligned}
```

Each $`\gamma`$ is a hyperbolic tangent scaled by 0.25, bounding the multiplicative gain between 0.75 and 1.25. The function $`b_5`$ bounds the scalar shift $`\beta_s`$. A common gain acts on every Cartesian component within a channel, so the modulation commutes with rotation and reflection. Only a scalar feature admits a direction-independent additive shift.

### Finite feedback and response

The [initial calculation](../kernel/11_energy/10_coupled_model.py#L793-L798) sets all four modulation inputs to zero and retains the learned bias of the affine map. Switching off the modulation at its output recovers the identity transformation. The initial atomic features determine a charge distribution $`q^{(0)}`$ and the corresponding potential $`\phi^{(0)}`$. The default update gives equal weight to the previous input and the new solution for each of these quantities,

```math
\bar z^{(0)}=z^{(0)},\qquad
\bar z^{(k+1)}=\tfrac12\bar z^{(k)}+\tfrac12 z^{(k+1)} .
```

The average preserves the total charge because both the previous input and the new solution sum to $`Q`$. The potential follows the same averaging rule when `periodic_charge_flow=True` and otherwise takes the latest value of $`Kq`$.

The default two-step sequence supplies the second update with $`(q^{(0)}+q^{(1)})/2`$ together with the analogous mean potential. Solving the charge equations on the resulting features gives the reference distribution $`q^{(2)}`$ for induction and dispersion. The magnetic residual compares the new moments with their preceding mixed values. The prescribed spins and geometry determine the magnetic inputs at every step.

Each charge or dipole system is stationary at its own fixed inputs. The active feedback runs for `max(1, coupling_iterations)` updates, independently of the residual magnitude. Differentiation of the combined energy follows this finite sequence. An intermediate charge can change the next local potential and its derivatives even when the final charge residual vanishes.

## DFT-D4 dispersion

Charge and coordination affect the electronic fluctuations responsible for London dispersion. The [D4 dispersion correction for molecular density functional theory](https://doi.org/10.1063/1.5090222) interpolates reference polarizabilities according to coordination and scales them with the atomic charge. In atomic units, integrating the two site polarizabilities along the imaginary frequency axis gives the Casimir–Polder coefficient,

```math
C_6^{ij}=\frac{3}{\pi}\int_0^\infty
\alpha_i(iu)\alpha_j(iu)\,du .
```

The [periodic extension](https://doi.org/10.1039/d0cp00502a) retains the dependence of dispersion on the local environment and includes interactions with translated images of the atoms. Becke–Johnson damping sets the length scale $`d_{ij}=a_1\sqrt{C_8^{ij}/C_6^{ij}}+a_2`$ for each pair. Summing the damped terms of order six and eight over a directed pair list gives

```math
U_{\rm BJ}^{(2)}=
-\frac12\sum_{ij\mathbf T}' w(r)
\sum_{n\in\{6,8\}}\frac{s_nC_n^{ij}}{r^n+d_{ij}^{\,n}} .
```

The distance $`r`$ includes the lattice translation $`\mathbf T`$, and the prime excludes only the zero-translation self pair. This prescription retains dispersion between different images of the same basis atom. The factor of one half accounts for both orientations of each pair, and the density functional sets the damping and scaling parameters.

For isolated structures the [molecular calculation](../kernel/11_energy/06_dispersion.py#L160-L182) passes positions in bohr, the total charge, and the reference site charges to `tad-dftd4`. It combines the damped pair interaction with the Axilrod–Teller–Muto approximation to three-body dispersion. On Apple devices using PyTorch Metal Performance Shaders, differentiable transfers allow the central processor to evaluate this molecular contribution. The returned energies use eV and the dispersion coefficients use eV Å⁶.

The [periodic image list](../kernel/11_energy/06_dispersion.py#L65) includes pairs within 15 Å, while the [coordination numbers](../kernel/11_energy/06_dispersion.py#L99) use a shorter cutoff of 16 bohr. The periodic energy includes the two-body terms of orders six and eight. Coordination and pair energy each use a radial switch with their own outer radius $`r_c`$,

```math
t=\min(1,\max(0,5(1-r/r_c))),\qquad
w=t^3(10-15t+6t^2).
```

The weight remains unity through four fifths of the cutoff radius. Its first two radial derivatives vanish at the ends of the transition, preserving continuity of forces and force constants.

The two branches use the same site charges to evaluate the pair energy and the atomic coefficients. In the molecular branch these charges and the coordination numbers fix the interpolation weights for both observables. The learned factor `c6_scale` rescales the reported diagonal $`C_6^{ii}`$ after integration. The pair energy retains the original Casimir–Polder weights, so this final rescaling leaves the force unchanged.

## Spin Hamiltonian

In a periodic cell the [magnetic interaction](../kernel/11_energy/07_magnetism.py#L7-L16) uses one representative of the two equivalent bond orientations $`(i,j,\mathbf T)`$ and $`(j,i,-\mathbf T)`$. For a nonzero translation of the same basis atom, the sign of the largest absolute Cartesian component of the translation selects its orientation.

Summing the pair interactions over this set $`\mathcal B`$ and the anisotropy over the magnetic sites gives

```math
\begin{aligned}
U_{\rm spin}={}&-\sum_{\mathcal B}J_{ij}\,\mathbf S_i\cdot\mathbf S_j
+\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
&+\sum_{\mathcal B}\mathbf D_{ij}\cdot
(\mathbf S_i\times\mathbf S_j).
\end{aligned}
```

Here $`D_i`$ is a symmetric single-ion anisotropy tensor and $`\mathbf D_{ij}`$ is the Dzyaloshinskii–Moriya vector. The pair coefficients depend on the image as well as the two site labels.

### Heisenberg exchange

The [exchange calculation](../kernel/11_energy/10_coupled_model.py#L424-L429) combines symmetric scalar bond features, norms of vector features and radial functions to determine $`J_{ij}`$. Invariance under spatial rotation and bond reversal makes the resulting coefficient independent of the chosen bond orientation. A site-based alternative uses sums and smooth absolute differences of the endpoint features together with the radial functions.

Positive $`J_{ij}`$ favors parallel spins in an isolated pair with fixed spin lengths and a fixed exchange coefficient. Flipping one of the parallel spins raises the exchange energy by $`2J_{ij}\|\mathbf S_i\|\|\mathbf S_j\|`$. When the exchange varies with separation, reversal also changes the sign of the radial force contribution $`J'(r)\mathbf S_i\cdot\mathbf S_j`$. Through feedback, the reorientation can change the features that determine $`J`$ and the other interactions.

### Single-ion anisotropy

Scalar gates weight the rank-two channels equally across the five components of each irreducible tensor. Converting the weighted sum to a Cartesian matrix $`B_i`$ and removing its trace gives the single-ion anisotropy,

```math
D_i=\tfrac12(B_i+B_i^{\mathsf T})-\tfrac13\operatorname{tr}(B_i)I .
```

Removing the trace separates orientational energy from a term constant at fixed spin length. For a fixed tensor, its contribution to the effective field is $`-2D_i\mathbf S_i`$. A spin along a principal axis experiences no anisotropy torque, even where this Cartesian derivative is large.

A separate [magnetic moment calculation](../kernel/04_geometry/04_elasticity.py#L49) multiplies the input spin vector by a positive learned amplitude to give a moment in Bohr magnetons. The effective field instead measures the energy change per unit variation of a spin coordinate.

### Dzyaloshinskii–Moriya interaction

[Moriya’s antisymmetric exchange](https://doi.org/10.1103/PhysRev.120.91) couples the handedness of a spin pair to its local environment. Since interchanging the endpoints reverses $`\mathbf S_i\times\mathbf S_j`$, the coefficient must reverse under the same exchange. It transforms as an axial vector under a spatial reflection.

Choose the unit direction $`\mathbf u_{ij}=\mathbf d_{ij}/\|\mathbf d_{ij}\|`$ from site $`i`$ toward the translated image of site $`j`$. The $`C`$ polar and axial channels at each site have components $`\mathbf v_{ih}`$ and $`\mathbf a_{ih}`$, respectively. Two learned mixtures of the polar channels give $`\mathbf p_{ih}`$ and $`\mathbf q_{ih}`$. The [exchange-odd construction](../kernel/04_geometry/04_elasticity.py#L60-L79) combines an axial difference, a pair of cross products and a term involving the bond direction,

```math
\begin{aligned}
\mathbf A_{ij}
&=\sum_h g_{ijh}(\mathbf a_{ih}-\mathbf a_{jh}),\\
\mathbf B_{ij}
&=\frac{1}{2C}\sum_h
  (\mathbf p_{ih}\times\mathbf q_{jh}
  -\mathbf p_{jh}\times\mathbf q_{ih}),\\
\mathbf P_{ij}
&=\sum_h b_h(\mathbf v_{ih}+\mathbf v_{jh}),\\
\mathbf D_{ij}
&=w_{ij}\left(\mathbf A_{ij}+\mathbf B_{ij}
       +\mathbf P_{ij}\times\mathbf u_{ij}\right).
\end{aligned}
```

The gate $`g_{ijh}`$ and cutoff $`w_{ij}`$ are symmetric in the endpoints. Reversing a bond preserves the shared polar vector $`\mathbf P_{ij}`$ and reverses $`\mathbf u_{ij}`$, giving an exchange-odd cross product. The coefficients $`b_h`$ of `bond_dmi` start at zero. For a bond inside the cutoff, a transverse polar component at either end can give an immediate response to a change in $`b_h`$,

```math
\frac{\partial\mathbf D_{ij}}{\partial b_h}
=w_{ij}(\mathbf v_{ih}+\mathbf v_{jh})\times\mathbf u_{ij}.
```

Translational equivalence of the endpoints sets $`\mathbf A_{ij}=\mathbf B_{ij}=0`$ while allowing their common polar environment to select an axial direction perpendicular to the bond. In [interfacial exchange at Co/Pt](https://doi.org/10.1103/physrevlett.115.267210), the interface breaks inversion symmetry. The [equivalent-site calculation](../tests/test_coupled_limits.py) combines a polar axis along $`z`$ with a bond along $`x`$, selecting an axial vector along $`y`$. Its sign changes under reversal of either the bond or the polar environment. A midpoint inversion that exchanges the sites forces the coefficient to vanish.

For unit spins $`\mathbf S_i=\hat{\mathbf z}`$ and $`\mathbf S_j=\hat{\mathbf z}\cos\theta+\hat{\mathbf x}\sin\theta`$, the pair energy at fixed coefficients reduces to

```math
U_{ij}(\theta)=-J_{ij}\cos\theta+D_{ij,y}\sin\theta,\qquad
U_{ij}(\theta)-U_{ij}(-\theta)=2D_{ij,y}\sin\theta .
```

For $`J_{ij}>0`$, minimizing the pair energy at fixed spin length gives $`\tan\theta=-D_{ij,y}/J_{ij}`$ with $`\cos\theta>0`$. In the full spin energy, the off-diagonal anisotropy at site $`j`$ contributes $`4(D_j)_{xz}\sin\theta\cos\theta`$ to the same angular difference. A bond between periodic copies of the same site has zero chiral energy because the two copies carry the same spin.

Differentiating the pair energy at fixed coefficients gives a contribution to the effective field at each endpoint,

```math
\begin{aligned}
\mathbf H_i^{(ij)}&=J_{ij}\mathbf S_j+
                 \mathbf D_{ij}\times\mathbf S_j,\\
\mathbf H_j^{(ij)}&=J_{ij}\mathbf S_i-
                 \mathbf D_{ij}\times\mathbf S_i .
\end{aligned}
```

The opposite signs of the cross products follow from differentiating the two arguments of the same oriented spin pair. When spin alignment also modifies the site features, the effective field includes the derivatives of those coefficients and of the other active interactions.

### Time reversal

Simultaneous reversal of every spin preserves the exchange dot product, the cross product of two spins and the quadratic anisotropy. The [conditioning variables](#scalar-conditioning-of-directional-features) have the same time parity, so the coupled energy and its spin derivative obey

```math
U(-S)=U(S),\qquad
\mathbf H_i^{\rm eff}(-S)=-\mathbf H_i^{\rm eff}(S).
```

For a fixed-length rotation $`d\mathbf S_i=d\boldsymbol\theta_i\times\mathbf S_i`$, the field couples to the change of orientation through the torque,

```math
dU=-\sum_i(\mathbf S_i\times\mathbf H_i^{\rm eff})\cdot d\boldsymbol\theta_i .
```

The torque is even under global spin reversal because the spin and its conjugate field both reverse. Varying an unrestricted Cartesian spin component also probes the longitudinal derivative of the energy.

### Mixed magnetic, mechanical and electric response

A displacement can modify the exchange interaction even when the spin configuration is fixed. For a twice continuously differentiable energy, the resulting change in effective field equals the reciprocal force response to a spin variation. The same mixed-derivative symmetry relates a field-induced change in magnetic response to a spin-induced dipole,

```math
\begin{aligned}
\frac{\partial F_{ia}}{\partial S_{jb}}
&=\frac{\partial H^{\rm eff}_{jb}}{\partial r_{ia}},\\
\frac{\partial H^{\rm eff}_{jb}}{\partial\mathcal E_c}
&=\frac{\partial\mu_c}{\partial S_{jb}} .
\end{aligned}
```

A [controlled calculation](assets/scripts/measure_reciprocity.py) on four iron sites isolates the electric response to spin alignment at fixed noncollinear order. The model uses two interaction layers with eight channels each and fixed output weights. The applied field is $`(0.01,-0.02,0.005)`$ V/Å. At initialization every modulation layer has a vanishing alignment column. Activating this input replaces the column by 24 evenly spaced values between $`-0.08`$ and $`+0.08`$, keeping every other parameter fixed.

![A local spin reversal redistributes charge when the alignment enters the atomic features. Independent central differences compare the reciprocal mechanical and magnetic responses.](assets/generated/coupled-reciprocity.png)

**Figure 2. Spin alignment and reciprocal response in a simulated neutral four-site cluster.** Reversing the second spin at fixed length redistributes charge when the alignment input is active (**a**). The electric response of each effective field component appears as a column, with one row for each applied field direction (**b**). Independent central differences compare 144 force–spin components with their magnetic field–displacement counterparts for each setting (**c**). For $`\partial F_{1x}/\partial S_{2y}`$ and $`\partial H^{\rm eff}_{2y}/\partial r_{1x}`$, the difference initially decreases quadratically with the perturbation step (**d**).

The force responds to spin rotation in both settings because the exchange coefficients depend on the geometry. Enabling alignment also makes the charge distribution sensitive to spin orientation. Reversing the second spin increases its charge by $`5.425\times10^{-5}`$ e, balanced by changes at the other sites. The largest electric derivative of the effective magnetic field changes from zero to $`1.462\times10^{-3}`$ e Å per unit spin.

The [central differences](assets/generated/coupled-reciprocity.json) use double precision on the CPU and steps of $`10^{-5}`$ Å, $`10^{-5}`$ spin units, and $`10^{-5}`$ V/Å. Each perturbation rebuilds the atomic graph and recomputes the charge distribution. The comparison below covers every Cartesian component of each mixed derivative with the alignment input active.

**Table 4. Reciprocal responses at fixed model parameters.** The two maxima in each row refer to absolute values over the complete block of Cartesian components.

| Derivative pair | Components | Largest response | Largest difference | Unit |
| --- | ---: | ---: | ---: | --- |
| $`\partial F/\partial S`$ and $`\partial H^{\rm eff}/\partial r`$ | 144 | $`4.631\times10^{-3}`$ | $`6.61\times10^{-13}`$ | eV/Å per unit spin |
| $`\partial F/\partial\mathcal E`$ and $`\partial \mu/\partial r`$ | 36 | $`1.431\times10^{-2}`$ | $`3.28\times10^{-12}`$ | e |
| $`\partial H^{\rm eff}/\partial\mathcal E`$ and $`\partial \mu/\partial S`$ | 36 | $`1.462\times10^{-3}`$ | $`2.99\times10^{-12}`$ | e Å per unit spin |

## Mechanical normalization

The repeat length of a wire and the area of a sheet measure the amount of material in the cell. Arranging the $`d`$ independent periodic lattice vectors as the rows of $`A_p`$ gives the intrinsic measure and the projector onto their span,

```math
M_d=\sqrt{\det(A_p A_p^{\mathsf T})},\qquad
P=A_p^{\mathsf T}(A_p A_p^{\mathsf T})^{-1}A_p .
```

The [strain calculation](../kernel/11_energy/02_derivatives.py#L381) applies $`I+P\operatorname{sym}(\varepsilon)P`$ to the positions, lattice vectors and periodic edge translations. Deforming the translations ensures that equivalent bonds crossing different cell faces experience the same strain. If $`G`$ is the derivative of the cell energy under an unrestricted affine deformation at the identity, the [tensile-positive stress](../kernel/11_energy/02_derivatives.py#L631) in energy per physical measure is

```math
\sigma^{(d)}=\frac{P(G+G^{\mathsf T})P}{2M_d}.
```

**Table 5. Mechanical and electric observables per periodic measure.** The linear column gives the [fixed-ion and relaxed optical units](../kernel/13_training/01_configuration.py#L480). The final column uses the stored second-harmonic convention. Bulk stress in eV/Å³ converts to pascals, and wire tension in eV/Å converts to newtons.

| System | Deformation and measure | Mechanical output | Linear | Second harmonic |
| --- | --- | --- | --- | --- |
| Molecule | Internal motion, unity | Atomic forces in eV/Å | Å³ | nm² Å²/V |
| Wire | Axial extension, repeat length | `stress_wire` in eV/Å | Å² | nm² Å/V |
| Sheet | In-plane strain, area | `stress_sheet` in N/m | Å | nm²/V |
| Bulk | Symmetric strain, volume | `stress` in eV/Å³ | Dimensionless | nm²/(Å V) |

The in-plane work under strain scales with the sheet area $`A`$. Dividing it by the enclosing volume $`AL`$ introduces an inverse dependence on vacuum height $`L`$, as in a susceptibility per simulation volume. Area normalization removes this geometric factor, with 1 eV/Å² corresponding to 16.02176634 N/m. Any residual interaction between repeated slabs still enters the work through the energy.

For a [sheet sampled at nine cell heights](MULTISOURCE_AND_CALIBRATION.md#boundary-conditions-and-physical-units), the apparent volume susceptibility at 32 Å is $`12/32`$ of its value at 12 Å. The in-plane stiffness and polarizability retain their values at every height.

By contrast, changing the lattice vectors alters the bond geometry itself. The [Mandel eigenvalues](../kernel/04_geometry/04_elasticity.py#L3-L24) then depend on the angular coefficients and on the new distribution of bond directions. Symmetry fixes how the stiffness transforms and leaves the signs of the eigenvalues free.

## Electric work in a periodic cell

Periodic images of an atom share the same physical environment yet have Cartesian coordinates that differ by a lattice vector. Replacing one image by another changes its bare coordinate moment by the product of its charge and the translation. Electric work depends on how the chosen charge representatives move throughout a deformation.

### Open directions and explicit representatives

Only the part of a position normal to the periodic span is independent of the image chosen for that atom. In the absence of explicit origins, the default `periodic_charge_displacement=False` uses the projection of the centered coordinates,

```math
\mathbf d_i=P_\perp(\mathbf r_i-\mathbf r_c),\qquad
P_\perp=I-P .
```

A molecule retains all three coordinates, a wire retains the two transverse components and a sheet retains the normal component. In bulk, $`P_\perp=0`$ eliminates the coordinate moment of the partial charges. Permanent atomic dipoles and induced dipoles retain all three Cartesian components in every dimension.

An explicit `polarization_origins` array assigns one fractional origin $`o_i`$ to each site. Write $`H`$ for the cell matrix with lattice vectors as rows and use column vectors for the site coordinates. The chosen positions and the resulting charge work are

```math
\begin{aligned}
\mathbf u_i&=\mathbf r_i-H^{\mathsf T}o_i,\qquad
\mathbf d_i=\mathbf u_i-\frac1N\sum_j\mathbf u_j,\\
U_{\rm ext}^{q}
&=-\boldsymbol{\mathcal E}\cdot\sum_i q_i\mathbf d_i\\
&=-\boldsymbol{\mathcal E}\cdot\sum_i(q_i-Q/N)\mathbf u_i .
\end{aligned}
```

A neutral cell has the ordinary dipole of the selected representatives, independent of the common origin. For a charged cell the centered moment measures the displacement of charge relative to $`Q/N`$ on every site. The internal electric work is then invariant under uniform translation and excludes the acceleration of the net charge in an external field.

The `(N, 3)` array accepts finite fractional translations along periodic lattice vectors, with zeros along all nonperiodic rows. An explicit array of zeros selects the supplied coordinates including their periodic components, whereas omission retains only the open directions. A single batch can contain structures using either convention.

The older `periodic_charge_displacement=True` option uses a local choice of image when fractional origins are absent. Equilibrated charges use displacements relative to the first atom, and directly predicted charges use minimum images relative to the atomic center. Along a path crossing an image boundary, explicit origins keep the representatives continuous under wrapping.

The field contributes $`-\boldsymbol{\mathcal E}\cdot\mathbf d_i`$ to the linear coefficient of $`q_i`$ in the [charge solve](../kernel/11_energy/03_electrostatics.py#L670-L722). For a direct prediction $`\widetilde q_i`$, a uniform correction enforces the supplied total charge,

```math
q_i=\widetilde q_i+\frac{Q-\sum_j\widetilde q_j}{N}.
```

For directly predicted charges, the charge moment enters the permanent electric work. In charge equilibration, the same work already enters the site energy through the external potential.

### Continuity under wrapping and replication

Translating site $`i`$ by $`H^{\mathsf T}n_i`$ and adding the integer vector $`n_i`$ to its origin leaves $`\mathbf u_i`$ unchanged. The origin remains fixed in fractional coordinates during strain, so its Cartesian displacement follows the lattice. In a supercell $`H'=UH`$, the origin of a copy translated by $`H^{\mathsf T}t`$ must represent the same relative displacement,

```math
o'_{i,t}=U^{-\mathsf T}(o_i+t).
```

This rule gives every copy the same internal coordinates as its parent. For example, place charges $`+q`$ and $`-q`$ at $`0`$ and $`0.4L`$ in a wire of period $`L`$. Choosing zero origins gives a dipole per length of $`-0.4q`$. In a doubled cell, assigning the translated pair a fractional origin of one half doubles the dipole and repeat length together.

The [image and supercell calculations](../tests/test_electric_branch.py) compare charge, energy, dipole, and mixed derivatives across equivalent cells. A [separate charge-moment calculation](../tests/test_standalone_sockets.py) differentiates the selected representatives directly for tilted wires and sheets. In a neutral cell with fixed partial charges, changing the site origins alone alters the coordinate moment by $`-\sum_i q_iH^{\mathsf T}\Delta o_i`$. A finite field can also redistribute the charges in response to the change in representatives.

The coordinate moment varies continuously with the partial charges on a chosen set of representatives. In the modern theory of polarization, an insulating crystal has a discrete [polarization quantum](https://doi.org/10.1016/s0022-3697(99)00273-5). Comparing polarization changes along a deformation requires a continuous choice of branch for the reference data and consistent site representatives for the model.

### Born effective charge and clamped-ion piezoelectricity

For a finite molecule the electric response to an atomic displacement is the derivative of its dipole. In an insulating crystal the corresponding macroscopic derivative follows a continuous polarization branch. At fixed cell the [Born tensor](../kernel/11_energy/10_coupled_model.py#L1028-L1048) follows from the energy as

```math
Z^{(f)}_{i,ab}
=\frac{\partial \mu_{f,a}}{\partial r_{ib}}
=-\frac{\partial^2 U}{\partial r_{ib}\partial f_a}
=\frac{\partial F_{ib}}{\partial f_a}.
```

The tensor stores the field axis first and the displacement axis second. For a nonzero field scale $`s`$, the physical Born tensor is $`Z^*=Z^{(f)}/s`$. Translation invariance of the centered internal dipole implies the acoustic sum rule $`\sum_i Z^*_{i,ab}=0`$, including the internal response of a charged cell.

For an explicit branch, differentiating the charge moment at fixed cell separates two contributions to this displacement response,

```math
\frac{\partial}{\partial r_{ib}}\sum_j q_j d_{j,a}
=(q_i-Q/N)\delta_{ab}+
\sum_j d_{j,a}\frac{\partial q_j}{\partial r_{ib}} .
```

The displaced site carries its excess charge with it, while the changing environment redistributes charge among the chosen representatives. In the open-direction convention the first term contains $`P_{\perp,ab}`$ in place of $`\delta_{ab}`$. The full Born tensor also contains derivatives of the atomic moments and every other field-dependent energy contribution.

The [clamped-ion bulk response](../kernel/11_energy/02_derivatives.py#L573) holds fractional positions and fractional origins fixed while straining the cell at fixed Cartesian field. Denote the reference volume by $`V_0`$ and the conversion of e/Å² to C/m² by $`C_e=16.02176634`$. For symmetric strain the reported tensor obeys

```math
\begin{aligned}
e^{(f)}_{a,bc}
&=\frac{C_e}{2V_0}\left(
\frac{\partial\mu_{f,a}}{\partial\varepsilon_{bc}}
+\frac{\partial\mu_{f,a}}{\partial\varepsilon_{cb}}
\right)\\
&=-C_e\frac{\partial\sigma_{bc}}{\partial f_a}.
\end{aligned}
```

The minus sign follows from taking the negative field derivative for the dipole and the positive strain derivative for tensile stress. Holding the reference volume fixed preserves the affine change of a preexisting dipole in the cell moment.

For a continuous insulating polarization branch, the [proper piezoelectric response](https://doi.org/10.1016/s0022-3697(99)00273-5) measures current relative to the deforming lattice. For initial polarization $`\boldsymbol{\mathcal P}=C_e\boldsymbol\mu/V_0`$ in C/m², differentiating the moment per deformed volume introduces the term $`-\delta_{bc}\mathcal P_a`$. The conversion to the symmetric proper tensor cancels this volume contribution, leaving the zero-field expression

```math
e^{\rm proper}_{a,bc}
=\frac{e^{(f)}_{a,bc}}{s}
-\frac12(\delta_{ab}\mathcal P_c+\delta_{ac}\mathcal P_b).
```

The function `proper_piezoelectric` applies this subtraction to the reference-volume derivative. A separate finite difference of the dipole pulled back by the inverse deformation gradient tests the conversion. When all charges follow the lattice affinely, the reduced moment stays constant and the two terms cancel exactly. A finite proper response measures the internal transport of charge relative to that affine motion.

### Magnetoelastic stress

A pair of spin configurations at identical positions isolates the part of the stress that changes with magnetic order. For spin states $`S`$ and $`S_0`$ in the same bulk cell,

```math
\Delta\sigma=\frac{1}{V_0}
\frac{\partial}{\partial\varepsilon}
\left[U(\varepsilon,S)-U(\varepsilon,S_0)\right]_{\varepsilon=0}.
```

The [reference calculation](../kernel/11_energy/10_coupled_model.py#L1061-L1103) repeats the coupled evaluation using `reference_spins`. Every feedback step retains its strain dependence in the two evaluations, giving zero stress difference for identical spin configurations. A change of magnetic order can alter charge transfer, induction and the local bonding energy at fixed geometry. Their strain derivatives enter the difference together with the explicit magnetic stress.

## Internal relaxation, elasticity and the dielectric response

An internal displacement can relieve elastic stress and carry an electric dipole. The same force constants then determine how much the lattice softens under strain and how much the ions polarize in a field. Their cross response depends on the relative orientation of the two perturbations in the space of internal motions.

Expand the energy about a mechanically equilibrated cell in internal displacements $`u`$, Mandel strain coordinates $`\eta`$ and a uniform electric field. Let $`K`$ denote the force constants and $`\Lambda`$ the mixed displacement–strain derivative of the energy. The dipole derivative $`Z=\partial\boldsymbol\mu/\partial u`$ couples the internal coordinates to the applied field, giving the displacement-dependent part of the harmonic energy,

```math
U_{\rm int}=\tfrac12 u^{\mathsf T}Ku+
u^{\mathsf T}\Lambda\eta-
\boldsymbol{\mathcal E}^{\mathsf T}Zu .
```

Removing rigid motions at a stable minimum leaves a positive curvature in the space of internal displacements. The internal force $`b`$ at zero displacement determines both the displacement at equilibrium and the energy gained by relaxing the ions,

```math
\begin{aligned}
b&=Z^{\mathsf T}\boldsymbol{\mathcal E}-\Lambda\eta,\\
u_{\rm eq}&=K^+ b,\qquad
\Delta U_{\rm rel}=-\tfrac12 b^{\mathsf T}K^+b .
\end{aligned}
```

The superscript $`+`$ denotes inversion on the internal subspace. Expanding the square gives the relaxed stiffness, ionic polarizability and strain derivative of the ionic dipole,

```math
\begin{aligned}
C_{\rm rel}&=C_{\rm cl}-M_d^{-1}\Lambda^{\mathsf T}K^+\Lambda,\\
\alpha_{\rm ion}&=c_\alpha^{-1} Z K^+ Z^{\mathsf T},\\
\left.\frac{\partial\mu_{\rm ion}}{\partial\eta}
        \right|_{\mathcal E=0}&=-ZK^+\Lambda .
\end{aligned}
```

Stiffness is the strain curvature per reference measure, whereas polarizability is proportional to the negative field curvature. The same negative correction to the energy thus softens the lattice and increases the static polarizability. A soft mode contributes to piezoelectricity only if both the field and the strain couple to it. A mode orthogonal to $`Z`$ can reduce the stiffness without carrying electric oscillator strength.

### How two polar modes cancel

For a chosen direction of strain and component of the dipole, each internal mode has a strain coupling $`\lambda_\nu`$ and effective charge $`z_\nu`$. In an orthonormal mode basis, the stiffness $`k_\nu`$ sets the scale of the three contributions,

```math
\begin{aligned}
M_d(C_{\rm cl}-C_{\rm rel})_\nu&=\lambda_\nu^2/k_\nu,\\
c_\alpha(\alpha_{\rm ion})_\nu&=z_\nu^2/k_\nu,\\
p_\nu=\partial_\eta\mu_\nu&=-z_\nu\lambda_\nu/k_\nu .
\end{aligned}
```

A sign change of the normal coordinate reverses both couplings and preserves all three observables. Distinct modes with opposite products $`z_\nu\lambda_\nu`$ can cancel in the dipole derivative even as both increase the polarizability and soften the lattice.

A [two-site harmonic sheet](assets/scripts/measure_relaxation.py) has two active relative displacements with equal strain couplings of 1 eV/Å and mode charges of $`+1`$ and $`-0.5`$ e. Fixing the second curvature at 2 eV/Å² gives a positive contribution of 0.25 e Å per unit strain. As the first mode stiffens, its negative contribution decreases in magnitude until the total changes sign.

![Relative displacements with opposite mode charges cancel in the dipole derivative while retaining finite elastic softening and ionic polarizability.](assets/generated/internal-relaxation.png)

**Figure 3. Internal motion at vanishing ionic dipole derivative.** The two relative displacements define the positive directions of the internal coordinates (**a**). At cancellation, the field and strain responses are orthogonal in coordinates scaled by the square roots of the mode curvatures (**b**). Elastic softening and ionic polarizability are normalized to their values at this point (**c**). The sum of the two dipole derivatives changes sign as the first mode stiffens (**d**).

The two terms reach equal and opposite values of $`-0.25`$ and $`+0.25`$ e Å when $`k_x=4`$ eV/Å². The cell strain curvature falls from 6 to 5.25 eV, corresponding to a stiffness reduction of 0.0625 eV/Å² over the 12 Å² cell. The same motions contribute $`0.375/c_\alpha`$, or 5.40 Å³, to the polarizability. Cancellation of the ionic dipole derivative leaves the clamped-ion contribution to piezoelectricity intact.

For any number of modes, the load vectors with entries $`z_\nu/\sqrt{k_\nu}`$ and $`\lambda_\nu/\sqrt{k_\nu}`$ have a scalar product equal to the negative ionic dipole derivative. The Cauchy–Schwarz inequality bounds this mixed response by the two diagonal responses for the chosen directions,

```math
\left|\sum_\nu p_\nu\right|^2
 \leq M_d(C_{\rm cl}-C_{\rm rel})\,c_\alpha\alpha_{\rm ion}.
```

For nonzero loads, parallel or antiparallel vectors saturate the bound and perpendicular vectors give complete cancellation. A rotation of the basis inside a degenerate eigenspace leaves these scalar products unchanged. The [harmonic-sheet calculation](REPRODUCIBILITY.md#internal-relaxation-of-a-harmonic-sheet) recovers the cross term independently from the strain-induced dipole and the field-induced stress.

### Elastic symmetry and internal stability

An orthonormal basis preserves elastic work under the conversion from Cartesian strain tensors to Mandel coordinates. For a symmetric three-dimensional strain the basis contains three normal and three shear components,

```math
\eta=(\varepsilon_{xx},\varepsilon_{yy},\varepsilon_{zz},
\sqrt{2}\varepsilon_{yz},\sqrt{2}\varepsilon_{xz},
\sqrt{2}\varepsilon_{xy})^{\mathsf T}.
```

The factors of $`\sqrt{2}`$ account for the two Cartesian entries of each shear. The internal solver uses an orthonormal frame aligned with the periodic basis and orders its shear pairs as $`xy,xz,yz`$. The Cartesian Voigt output orders them as $`yz,xz,xy`$. Comparing eigenvalues requires conversion of engineering shear to Mandel coordinates in a common frame. Restricting the deformation to a sheet leaves two normal components and one shear, while a wire retains a single axial component.

A three-dimensional stiffness has 21 independent components after imposing both minor symmetries and the interchange of index pairs. The [elastic tensor calculation](../kernel/04_geometry/04_elasticity.py#L128-L156) decomposes these components into two scalars, two symmetric traceless rank-two tensors and one rank-four harmonic. The dimensions of these sectors account for the full set of $`2+2\times5+9=21`$ coefficients. For a unit bond direction $`\mathbf u`$, the rank-four contribution is the traceless part of the fourth tensor power,

```math
\begin{aligned}
Y_{ijkl}={}&u_i u_j u_k u_l
-\frac17\sum_{\rm six}\delta_{ij}u_k u_l
+\frac1{35}\sum_{\rm three}\delta_{ij}\delta_{kl}.
\end{aligned}
```

The first sum runs over the six choices of index pair, and the second over the three partitions into two pairs. Contracting any two indices of $`Y`$ gives zero. Weighted bond harmonics supply these nine components at readout while the default interaction blocks propagate features through angular order two.

The default `elastic_eval_mode="head"` assembles the tensor directly as a linear combination of these angular sectors. During inference [`exact_hessian`](../kernel/09_hamiltonian/05_force_constants.py#L343-L349) evaluates the curvature of the active energy in Green strain $`(F^{\mathsf T}F-I)/2`$, where $`F`$ is the deformation gradient. Prestress contributes an additional term to the transformed Hessian when the change of strain coordinates is nonlinear. For a scalar loading path $`\eta(t)`$ this term is visible in the chain rule,

```math
\frac{d^2U}{dt^2}
=\dot\eta^{\mathsf T}\nabla_\eta^2U\,\dot\eta
+\nabla_\eta U\cdot\ddot\eta .
```

The second term vanishes at zero stress or for a path linear in the chosen strain coordinates.

Relaxed stiffness also requires stability against internal motion. The [relaxation calculation](../kernel/09_hamiltonian/05_force_constants.py#L276) checks that the largest atomic force is at most 0.001 eV/Å by default. For up to four atoms the dense solver removes the rigid motions explicitly and tests the smallest internal eigenvalue. Larger systems use projected Hessian–vector products and conjugate gradients to evaluate $`K^+\Lambda`$ one strain direction at a time.

A freely suspended wire can rotate about its periodic axis. The [projection](../kernel/09_hamiltonian/05_force_constants.py#L308) removes this motion together with the translations whenever the rotation generates a nonzero displacement. For a noncollinear wire the normalized displacement $`r`$ is proportional to $`\hat u\times(\mathbf x_i-\bar{\mathbf x})`$ at each site, with $`\hat u`$ along the periodic vector. The [training calculation](../kernel/13_training/05_force_weights.py) uses the same subspace for the forward and adjoint solves. The [directional response](../tests/test_kernel_regression.py) admits an independent check on a diagonal harmonic model. For positive diagonal stiffness $`D`$ and translation-free driving force $`b`$, the constrained compliance is

```math
b^{\mathsf T}D^{-1}b-
\frac{(r^{\mathsf T}D^{-1}b)^2}{r^{\mathsf T}D^{-1}r}.
```

The correction can be finite even for $`r^{\mathsf T}b=0`$ when the transverse stiffnesses differ. In a collinear chain the axial rotation generates no displacement and the first term alone remains.

For larger systems an independent Krylov projection samples up to eight directions before the strain solves. A negative or unresolved curvature detected in this subspace or during a solve stops the calculation.

### Mode charges and the optical limit

Mass weighting connects the static internal response to the vibrational spectrum. Let the columns of $`J`$ span the internal displacements with the inverse square roots of the masses included. For modes $`J^{\mathsf T}KJ e_\nu=\lambda_\nu e_\nu`$ with $`\lambda_\nu>0`$, the mode charge and static ionic polarizability are

```math
z_\nu=ZJ e_\nu,\qquad
\alpha_{\rm ion}=\frac{1}{c_\alpha}\sum_\nu
\frac{z_\nu z_\nu^{\mathsf T}}{\lambda_\nu}.
```

This expression describes a fixed-strain, short-circuit response at the zone center. A longitudinal vibration in a bulk polar crystal can also generate a macroscopic electric field in the long-wavelength limit. The [directional correction](../kernel/09_hamiltonian/05_force_constants.py#L127) uses the Born charges and electronic dielectric tensor that enter the [polar electron–phonon interaction](QUANTUM_BAND_AND_EPC.md).

The [ionic calculation](../kernel/09_hamiltonian/04_supercells.py#L462) divides the input-field Born tensor by $`s`$ and subtracts the site mean before projection onto internal modes. The [electron–phonon calculation](QUANTUM_BAND_AND_EPC.md#lattice-vibrations-and-electrical-boundary-conditions) uses this same physical charge convention. An external Born tensor in `epc_born_input` already has physical units, so only the acoustic projection applies.

Near zero frequency, the [compliance filter](../kernel/09_hamiltonian/04_supercells.py#L356) replaces the reciprocal eigenvalue by a smooth function. The native eigenvalues use eV/(Å² u), where u denotes the unified atomic mass unit. Dividing `ionic_soft_thz2` by 244.40020146 expresses the threshold $`h`$ in these units. With $`z=\lambda/h`$,

```math
f_h(\lambda)=
\begin{cases}
0 & \lambda\leq 0,\\
z^3(15-24z+10z^2)/h & 0<\lambda<h,\\
1/\lambda & \lambda\geq h .
\end{cases}
```

The value, slope and curvature match at both ends of the interval. The default threshold of $`10^{-3}`$ THz² sets the width of this interval. The lowest internal squared frequency and the number of negative modes describe the stability of the original spectrum before filtering.

The default `ionic_closure="legacy"` uses a [learned ionic tensor](../kernel/05_response/02_residues.py#L263). In `distill` mode, selected force-constant calculations supervise that tensor. The `exact_delta` setting starts with the filtered ionic response and applies a bounded congruence transformation, which preserves positive semidefiniteness.

The [optical model](OPTICAL_RESPONSE.md) obtains the electronic static tensor at fixed ions from the interband spectrum by default. Selecting `static_em_closure_mode="coupled_exact"` sets this tensor from the converted electronic field curvature, while `coupled_delta` allows a bounded congruence correction. For an insulating system, the relaxed static response adds the ionic increment in the same dimensional measure. In a metal, the intraband current introduces a distinct low-frequency contribution.

## Solver diagnostics

The residuals of the charge and dipole equilibria test linear stationarity at fixed atomic features. The feedback residuals measure how far a fresh solution has moved from the previous mixed input. A small stationarity defect can coexist with a large change between updates if the local environment responds strongly to the previous solution.

**Table 6. Interpretation of the [solver outputs](FORMULAE.md#equation-index) for an active structure.**

| Reported quantity | Meaning |
| --- | --- |
| `qeq_residual` | Larger numerical value of the maximum stationarity defect and absolute charge error, evaluated in their respective native units |
| `qeq_stability_shift` | Additional hardness in the charge system, in eV/e² |
| `deq_residual` | Maximum absolute component of the transformed dipole residual $`Mx-y`$ |
| `deq_stability_shift` | Dimensionless additional curvature of the transformed dipole matrix |
| `deq_iterations` | One direct equilibrium solve per active structure |
| `coupling_residual_electric` | Site mean of the absolute difference between the latest charges and the preceding mixed charges |
| `coupling_residual_spin` | Site mean of the norm of the corresponding moment change |
| `coupling_residual` | Larger numerical value of the two feedback diagnostics |
| `ionic_probed`, `ionic_stable` | Selection for the internal-mode calculation and resolution of the spectrum above the chosen threshold |
| `ionic_min_thz2`, `ionic_unstable_modes` | Lowest internal squared frequency in THz² and number of negative internal eigenvalues |

A well-resolved minimum of the modified quadratic can give a small dipole residual even when the shift is appreciable. The shift records how much curvature the solver added to each transformed coordinate. Comparing induced moments under changes in the [damping parameters](COUPLING.md) reveals which responses are sensitive to that stabilization.

## Wavefunction alignment and electronic Hamiltonian

The wavefunction alignment loss (WALoss) couples orbital energies and mixing amplitudes in the fixed basis of legacy checkpoints. The [graph-level prediction](../kernel/11_energy/07_magnetism.py#L152) averages scalar site features and predicts the independent entries of one real symmetric matrix of dimension $`K`$. Averaging makes the output invariant to rotations and to permutations of the input sites. The deprecated head therefore requires a common orbital order and orientation across the data.

An atom-centered orbital matrix transforms by conjugation with the orbital representation $`D(R)`$ when the structure rotates. Relabeling atoms also permutes the rows and columns of the corresponding orbital blocks. The [real-space orbital model](QUANTUM_BAND_AND_EPC.md) represents these transformations through pair blocks and their angular couplings.

### Orbital energy and orbital mixing

Consider an orthonormal pair of reference orbitals with energies $`-\Delta/2`$ and $`+\Delta/2`$, separated by a positive gap. Two errors of equal squared Frobenius norm $`2a^2`$ are

```math
A=\begin{pmatrix} -a&0\\0&a\end{pmatrix},
\qquad
B=\begin{pmatrix}0&a\\a&0\end{pmatrix}.
```

For positive $`a`$, the first error increases the gap by $`2a`$ without changing the orbitals. The second rotates the orbitals through an angle of magnitude $`\tfrac12\arctan(2a/\Delta)`$ and changes the gap to $`\sqrt{\Delta^2+4a^2}`$. For $`a\ll\Delta`$, the change in the gap is quadratic in $`a`$ even though the rotation is linear.

For a Hermitian reference Hamiltonian $`H_*`$ and perturbation $`D=\widehat H-H_*`$, Weyl’s inequality bounds the shift of each ordered eigenvalue. First-order perturbation theory gives the mixing of nondegenerate reference states,

```math
\begin{aligned}
|\widehat\epsilon_i-\epsilon_{*i}|
   &\leq \|D\|_2\leq \|D\|_{\rm F},\\
c_{j\leftarrow i}
   &\simeq \frac{u_{*j}^\dagger D u_{*i}}{\epsilon_{*i}-\epsilon_{*j}}.
\end{aligned}
```

Increasing the dimension at fixed root-mean-square error per matrix entry increases the Frobenius norm in direct proportion. Orbital mixing is also sensitive to the level spacing, since a smaller denominator amplifies the same off-diagonal error. The reference eigenvectors identify the couplings between nearby levels.

### Implemented aligned objective

Collect the orthonormal reference eigenvectors of structure $`g`$ in the columns of $`U_{*g}`$. In this basis the reference matrix is diagonal and the residual takes the form

```math
\begin{aligned}
D_g'&=U_{*g}^\dagger(\widehat H_g-H_{*g})U_{*g}\\
&=U_{*g}^\dagger\widehat H_g U_{*g}
-\operatorname{diag}(\epsilon_{*g,1},\ldots,\epsilon_{*g,K}).
\end{aligned}
```

For nonnegative sample weights with $`W=\sum_g w_g>0`$ and $`K>1`$, the [alignment loss](../kernel/02_archives/08_reductions.py#L114) averages the diagonal shifts and the independent off-diagonal couplings separately,

```math
\begin{aligned}
L_{\rm d}&=\frac{1}{WK}\sum_g w_g\sum_i |D'_{g,ii}|^2,\\
L_{\rm o}&=\frac{2}{WK(K-1)}
            \sum_g w_g\sum_{i<j}|D'_{g,ij}|^2,\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm d}+\lambda_{\rm o}L_{\rm o}.
\end{aligned}
```

Each Hermitian pair contributes once through the strict upper triangle, so a single orbital has $`L_{\rm o}=0`$. The implementation bounds each normalization count, $`WK`$ and $`WK(K-1)/2`$, below by $`10^{-12}`$. Normalizing the two populations separately keeps their relative statistical weight independent of the number of pairs.

Each contributing structure supplies both `orbital_hamiltonian` and `orbital_eigenvectors` in the same basis. Training differentiates the matrix products with fixed reference eigenvectors, updating the auxiliary prediction and shared features. The scalar energy supplies the forces and stress.

### Gauge, degeneracy and the orbital basis

A common unitary basis transformation $`V`$ maps $`H\mapsto V^\dagger H V`$ and $`U_*\mapsto V^\dagger U_*`$, leaving the aligned matrix unchanged. Independent phases of the reference eigenvectors change the phases of the off-diagonal entries but preserve their magnitudes. Rotating a degenerate multiplet can redistribute error between diagonal and off-diagonal sectors, so a separately weighted fit requires a consistent frame within each multiplet.

The [orbital data convention](DATASETS.md) fixes the subspace, orbital order, spin channel, energy reference, wave vector and electronic-structure method. In a nonorthogonal orbital basis the band eigenproblem takes the form $`Hc=\epsilon Sc`$ with $`c^\dagger Sc=1`$. Differentiation for a simple band gives

```math
\partial\epsilon=c^\dagger\bigl(\partial H-\epsilon\,\partial S\bigr)c.
```

The second term accounts for the motion of the orbital metric. Under a constant energy shift $`H\mapsto H+\delta S`$ and $`\epsilon\mapsto\epsilon+\delta`$, the terms proportional to $`\delta\,\partial S`$ cancel. The resulting band derivative is independent of the chosen energy zero.
