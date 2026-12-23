# Electronic bands, optical transitions and electron–phonon scattering

An electron can scatter from a lattice vibration because a moving atom changes the potential along the electron's path. Even a single bond carries two pieces of information about that process. Its stiffness sets a vibrational time scale, while the derivative of the electronic hopping determines how strongly that vibration mixes electronic states.

E3-miu-GNN represents each atomic environment once and uses it to evaluate both a scalar energy and an orbital Hamiltonian. The second derivatives of the scalar energy determine the normal modes of the lattice. A derivative of the orbital Hamiltonian along one of these modes couples states whose momenta differ by the phonon wave vector.

![Bond orbitals supply the upper electronic path and a supercell calculation supplies vibrational modes along the lower path.](assets/proposal/quantum-band-epc-supercell.png)

**Figure 1. Electronic states and lattice motion in a periodic crystal.** Fourier transformation of real-space Hamiltonian and overlap blocks gives the electronic states. A vertical optical transition conserves electronic crystal momentum. A phonon can transfer momentum between distinct states, with an additional long-range contribution when its displacement creates a macroscopic electric field.

## Orbital blocks and electronic states

Consider an electron hopping between two localized orbitals, one on site $`i`$ of the reference cell and the other on site $`j`$ in cell $`\mathbf n`$. The corresponding [Hamiltonian block](../kernel/09_hamiltonian/03_band_socket.py#L3) carries orbital indices $`\alpha,\beta`$ at its two ends. With direct lattice vectors along the rows of $`A`$ and intracell positions $`\boldsymbol\tau_i`$, the physical displacement joining the centers is

```math
\mathbf d_{ij}(\mathbf n)
=\mathbf n A+\boldsymbol{\tau}_j-\boldsymbol{\tau}_i .
```

The integer vector $`\mathbf n`$ can have nonzero components only along the periodic directions of the structure. Even a chain with one site per cell can have a dispersive band through hopping to translated copies of that site.

The `band_hamiltonian` module assigns each site an on-site term and each directed bond a block of $`H`$ and, in a nonorthogonal basis, $`S`$. The [hopping radius](../kernel/04_geometry/02_state.py#L279) sets the distances over which an electron can move directly. The message cutoff and network depth determine which nearby atoms can modify that hopping.

### Angular momentum and the orbital frame

A spatial rotation mixes orbitals within each shell but preserves the energy of a state measured in the rotated frame. Let $`U_i(R)`$ represent a spatial operation $`R`$ on the orbitals of site $`i`$, including the inversion parity of each shell. A block $`X`$ of the Hamiltonian or overlap then transforms at both ends of a bond,

```math
X'_{ij}=U_i(R) X_{ij} U_j(R)^\dagger .
```

The [angular coupling tables](../kernel/06_orbitals/01_angular_couplings.py#L52) implement this law with real Clebsch–Gordan coefficients. In the spinless frame a block between shells of angular momenta ℓ and ℓ′ has the decomposition

```math
\begin{aligned}
X^{\ell\ell'}_{m m'}&=
\sum_{L,M}\mathcal C^{LM}_{\ell m,\ell' m'}\,x_{LM},\\
|\ell-\ell'|&\le L\le\ell+\ell',\qquad
p=(-1)^{\ell+\ell'} .
\end{aligned}
```

The rank $`L`$ fixes the rotation law of each coefficient, and $`p`$ determines how it transforms under inversion. The $`s`$–$`p`$ block has rank one and odd parity, so it transforms as a polar vector. The antisymmetric part of a $`p`$–$`p`$ block carries an axial vector, and its symmetric part splits into a trace and a traceless quadrupole. For a pair of $`d`$ shells, the [orbital readout](../kernel/06_orbitals/01_angular_couplings.py#L384) can form terms up to rank four by combining the local channels with the bond direction.

Consider a pair of $`p`$ orbitals with axes $`\hat{\mathbf a}`$ and $`\hat{\mathbf b}`$ separated along $`\hat{\mathbf d}`$. For an axially symmetric bond, the longitudinal and transverse hopping integrals $`t_\sigma`$ and $`t_\pi`$ give

```math
t=t_\pi\,\hat{\mathbf a}\cdot\hat{\mathbf b}
 +(t_\sigma-t_\pi)(\hat{\mathbf a}\cdot\hat{\mathbf d})
                  (\hat{\mathbf b}\cdot\hat{\mathbf d}).
```

Tilting one orbital changes the transfer integral even at fixed distance, whereas rigid rotation of the entire bond preserves all three scalar products. In a lower-symmetry environment, a neighboring atom can also distinguish the two directions transverse to the bond.

Comparing two operators requires a common [ordering of the orbital shells](../kernel/06_orbitals/01_angular_couplings.py#L18) for every Hamiltonian, overlap and position block. The default `spd` basis contains nine real functions per site before spin expansion, with the $`p`$ functions ordered as $`y,z,x`$. The orthonormal $`d`$ functions follow the sequence $`xy,yz,3z^2-r^2,xz,x^2-y^2`$, and `spds*` adds a second radial $`s`$ function.

The [reverse bond](../kernel/06_orbitals/02_hopping.py#L531) exchanges the sites and reverses the translation, so pairing it with the conjugate transpose enforces Hermiticity at every wave vector.

```math
\begin{aligned}
H_{ij}(\mathbf n)&=H_{ji}^{\dagger}(-\mathbf n),\\
S_{ij}(\mathbf n)&=S_{ji}^{\dagger}(-\mathbf n).
\end{aligned}
```

Enabling spin–orbit coupling (`enable_soc=True`) assigns two interleaved spinor components to each orbital in the real basis. The [spinor construction](../kernel/06_orbitals/01_angular_couplings.py#L452) uses Pauli matrices $`\sigma_a`$ to represent the exchange contribution $`M_a`$ and the spin–orbit contribution $`A_{s,a}`$,

```math
\begin{aligned}
H_{\mathrm{spin}}&=H_0\otimes I_2+
  \sum_a (M_a+i A_{s,a})\otimes\sigma_a,\\
S_{\mathrm{spin}}&=S_0\otimes I_2 .
\end{aligned}
```

Time reversal changes the signs of $`i`$ and all three Pauli matrices. Their product in the spin–orbit term survives reversal, while the exchange term also requires reversing the local moments. The spinor matrix describes the energy levels of an electron in this magnetic configuration. The [magnetic energy](PHYSICS.md) describes the cost of changing the configuration itself.

### Bloch phases and occupied states

Both the electronic wave vector $`\mathbf k`$ and the phonon wave vector $`\mathbf q`$ use fractional reciprocal coordinates. In the cell gauge, adding an integer vector to $`\mathbf k`$ leaves the phase of each hopping unchanged.

```math
\begin{aligned}
H(\mathbf k)&=\sum_{\mathbf n} H(\mathbf n)
e^{2\pi i\mathbf k\cdot\mathbf n},\\
S(\mathbf k)&=\sum_{\mathbf n} S(\mathbf n)
e^{2\pi i\mathbf k\cdot\mathbf n}.
\end{aligned}
```

The stationary values of the Rayleigh quotient $`C^\dagger H C/(C^\dagger S C)`$ solve the generalized eigenproblem

```math
H(\mathbf k) C_n=\varepsilon_n S(\mathbf k) C_n,
\qquad C^\dagger S(\mathbf k) C=I .
```

For an orthonormal Wannier frame, setting `orthogonal_wannier=True` fixes the overlap to the identity throughout reciprocal space. A learned nonorthogonal metric adds a positive semidefinite [on-site block](../kernel/06_orbitals/02_hopping.py#L540) of norm at most five to the identity. [Rescaling the hopping blocks](../kernel/06_orbitals/03_bloch_frames.py#L349) bounds each row sum of their norms by 0.85, including periodic self-images. Every Bloch phase has modulus one, so the bounds hold throughout the Brillouin zone.

```math
0.15\, I \preceq S(\mathbf k) \preceq 6.85\, I .
```

A Cholesky factorization reduces the generalized problem to an ordinary Hermitian one, with a triangular solve restoring the original orbital coefficients.

```math
S=LL^\dagger,\qquad
(L^{-1}HL^{-\dagger})Y=Y\varepsilon,\qquad
C=L^{-\dagger}Y .
```

A vertical transition on a band path measures the local energy difference between states at one wave vector. The chemical potential $`\mu`$ depends on the populations of all electronic states throughout the zone. Normalized quadrature weights $`w_{\mathbf k}`$ and spin multiplicity $`g`$ enter the filling equation through

```math
\begin{aligned}
N_e&=g\sum_{\mathbf k,n}w_{\mathbf k}
f_T(\varepsilon_{n\mathbf k}-\mu),\\
f_T(x)&=\frac{1}{1+\exp[x/(k_{\mathrm B}T)]}.
\end{aligned}
```

The count excludes frozen cores and includes the states represented by the chosen basis. Spin-degenerate scalar bands have multiplicity two, while spinors or a single spin sector use `spin_weight=1`. The same occupations give $`\partial N_e/\partial\mu`$, which controls screening by mobile carriers.

### A chain with overlapping orbitals

Take a chain with one orbital per site, zero on-site energy, nearest-neighbor hopping of −1 eV and nearest-neighbor overlap of 0.10. Opposite images contribute conjugate phases, yielding a cosine dispersion in electronvolts.

```math
\varepsilon(k)=\frac{-2\cos(2\pi k)}{1+0.20\cos(2\pi k)} .
```

At the zone center, quarter point and zone edge the energies are −5/3, 0 and 5/2 eV. Overlap raises the antibonding edge by more than it raises the bonding edge. A uniform potential $`\Delta`$ must shift $`H`$ by $`\Delta S`$ to move every eigenvalue by the same amount. Shifting the on-site element alone would introduce a spurious dependence on wave vector and change the bandwidth.

### Reference operators and band gaps

A finite hopping radius changes the derivatives of the Bloch sum if the reference operator has a long tail. Near the zone center each derivative samples one moment of the real-space blocks. The [restriction procedure](../kernel/09_hamiltonian/03_band_socket.py#L9) tapers Hamiltonian or position blocks while preserving low-order moments in a fixed orthonormal frame.

An optional [projected fit](../kernel/09_hamiltonian/03_band_socket.py#L18) uses the training structures to determine axial or multipole coefficients with the model's radial shell order. For spinors and nonorthogonal frames the fit uses the Hamiltonian and metric in the corresponding Bloch eigenproblem.

A vertical transition connects occupied and empty states at the same crystal momentum. For a given one-electron Hamiltonian, the minimum direct gap is at least as large as the fundamental gap.

```math
\begin{aligned}
E_{\mathrm g}&=\min_{\mathbf k}\varepsilon_{c\mathbf k}
                 -\max_{\mathbf k}\varepsilon_{v\mathbf k},\\
E_{\mathrm d}&=\min_{\mathbf k}
  (\varepsilon_{c\mathbf k}-\varepsilon_{v\mathbf k})
  \ge E_{\mathrm g}.
\end{aligned}
```

Restricting a mesh raises or preserves its sampled minimum and lowers or preserves its maximum. A path can miss an indirect overlap between two bands entirely. With `upper_bound` enabled, the [distillation loss](../kernel/09_hamiltonian/03_band_socket.py#L34) penalizes predicted gaps above the sampled values and allows a higher metal probability than the path implies.

The band calculation supplies fixed targets to the [electronic prior](OPTICAL_RESPONSE.md#transition-energies-and-electronic-character) during each distillation step. The insulating probability weights `fundamental_gap_pos_ev`, while `direct_gap_ev` remains relevant in a metal with finite vertical excitation energies. A Bernoulli relative entropy compares the metal probability derived from `zero_gap_logit` with the classification target from the band calculation.

### Energy errors and mixing of eigenstates

Two operators with the same eigenvalues can assign different oscillator strengths to a transition. Mixing a bright state with a dark state changes their dipole matrix elements at fixed energies. If $`U`$ contains the complete reference eigenvectors in an orthonormal frame, the perturbation in that frame bounds the shifts of ordered levels by Weyl's inequality.

```math
\begin{aligned}
R&=U^\dagger(\widehat H-H_{\mathrm{ref}})U,\\
\max_i|\widehat\varepsilon_i-\varepsilon_i|
&\le \|R\|_2\le \|R\|_{\mathrm F}.
\end{aligned}
```

A dense $`K\times K`$ residual with element magnitudes $`\delta`$ has Frobenius norm $`K\delta`$. An entrywise tolerance appropriate for a small basis can therefore admit larger spectral errors as the number of orbitals grows. For isolated levels, first-order perturbation theory gives a more local diagnostic in the gauge $`u_i^\dagger\delta u_i=0`$.

```math
\delta\varepsilon_i=R_{ii},\qquad
\delta u_i=\sum_{j\ne i}u_j
\frac{R_{ji}}{\varepsilon_i-\varepsilon_j}.
```

An off-diagonal residual far smaller than the bandwidth can still mix nearly degenerate states. At a degeneracy, the eigenvectors span a well-defined subspace even though the components of an individual vector depend on the diagonalization. A single choice of eigenvectors suffices for the [fixed-frame objective](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) when the reference frame remains consistent across structures.

The [band objective](../kernel/14_quantum_training/08_dispersion.py#L1062) groups closely spaced reference levels into subspaces at each wave vector using a tolerance of 0.0001 eV. Let $`C_a`$ collect the $`d_a`$ eigenvectors of cluster $`a`$ and let $`E_a`$ denote its mean energy. Projecting the generalized eigenproblem between two such subspaces defines the [block residual](../kernel/06_orbitals/05_populations.py#L985)

```math
\begin{aligned}
R_{ab}&=C_a^\dagger(H-E_b S)C_b,\\
r_{ab}^2&=\frac{\|R_{ab}\|_{\mathrm F}^2}{N_{ab}},
\qquad
N_{ab}=\begin{cases}
d_a & a=b,\\
d_a d_b & a\ne b .
\end{cases}
\end{aligned}
```

Changing the basis within either cluster multiplies the residual by a unitary matrix on that side, preserving its Frobenius norm. The objective sums Huber penalties on block magnitudes and divides by the number of observed levels at that wave vector. Diagonal blocks within 3 eV of a supplied Fermi level receive double weight.

## Optical transitions in the orbital basis

A photon transfers negligible crystal momentum on the scale of a Brillouin zone. The energy separation between two states at the same wave vector sets the resonance position, and the transition dipole selects its polarization. Rephasing either eigenvector changes the dipole amplitude by a phase that cancels from its intensity.

### Position, metric and velocity

The cell gauge omits the intracell separation from the Bloch phase. To compute the physical [velocity and curvature](../kernel/07_transitions/01_band_edges.py#L339), the derivatives act in the position gauge before the result returns to the cell gauge. Each block then carries the cell phase $`P_{\mathbf n}`$ and the full displacement $`\mathbf d`$.

```math
\begin{aligned}
P_{\mathbf n}&=e^{2\pi i\mathbf k\cdot\mathbf n},\\
X_a&=\sum_{\mathbf n} i d_a P_{\mathbf n} X(\mathbf n),\\
X_{ab}&=-\sum_{\mathbf n} d_a d_b P_{\mathbf n} X(\mathbf n).
\end{aligned}
```

The derivatives refer to Cartesian wave vectors in inverse ångströms, with both contributions to the intracell phase included. Moving a site to a neighboring cell changes the translation and intracell offset in opposite directions, preserving $`\mathbf d`$. Dropping the offset would eliminate every intracell contribution to the velocity, including allowed transitions within an isolated molecule.

In a nonorthogonal basis, differentiating the overlap fixes the Hermitian part of the connection between orbital frames at neighboring wave vectors. Let $`B^a`$ denote the residual position matrix in the eigenframe, which accounts for dipoles beyond the orbital centers. The [velocity operator](../kernel/07_transitions/01_band_edges.py#L598) multiplied by $`\hbar`$ then has matrix elements

```math
\begin{aligned}
V^a_{mn}={}&C_m^\dagger H_a C_n
-\tfrac12(\varepsilon_m+\varepsilon_n)C_m^\dagger S_a C_n\\
&+i(\varepsilon_m-\varepsilon_n)B^a_{mn}.
\end{aligned}
```

For an isolated level the diagonal term gives its energy derivative in eV Å. Shifting the energy by $`\Delta`$ adds $`\Delta S_a`$ to $`H_a`$, precisely canceling the shift of the mean energy in the metric term. The interband position matrix between occupied $`v`$ and empty $`c`$ is

```math
T_{cv}=\varepsilon_c-\varepsilon_v,\qquad
r^a_{cv}=-i V^a_{cv}/T_{cv}.
```

For distinct levels with a finite energy separation, the velocity follows from the commutator of the Hamiltonian with position. Projection onto a finite orbital space need not preserve this commutator. By default, `BandHamiltonianSocket` places the orbitals at their centers and sets $`B^a=0`$, omitting intra-atomic transition dipoles. The option `optical_local_dipoles` supplies additional matrix elements for on-site $`s\leftrightarrow p`$ and $`p\leftrightarrow d`$ transitions.

The [operator interface](../kernel/08_screening/06_baseline.py#L54) accepts `H` and optional `S` arrays of shape `(k, 10, orbitals, orbitals, 2)`. The second axis follows `value, x, y, z, xx, xy, xz, yy, yz, zz` and the last separates real and imaginary parts. It returns energies, velocities, covariant velocity derivatives and curvature in a common eigenframe. Interchanging two covariant derivatives retains information about the curvature of the basis connection.

A residual position matrix and its derivative must share the gauge of the Hamiltonian and overlap. The [connection correction](../kernel/07_transitions/01_band_edges.py#L439) enters both the velocity and its covariant derivative. For a finite molecule [`from_position_matrices`](../kernel/08_screening/06_baseline.py#L139) accepts the three complete atomic-orbital position matrices.

### Independent-particle and nonlinear response

In the [orbital optical calculation](../kernel/08_screening/06_baseline.py#L54), each positive transition energy has a negative-frequency partner. For the reciprocal interband response of an insulator, the paired sum gives a cell polarizability volume with Coulomb factor $`k_e`$.

```math
\begin{aligned}
P^{ab}_{cv}&=\mathrm{Re}\big[(r^a_{cv})^*r^b_{cv}\big],\\
\alpha_{ab}(z)&=k_e g\sum_{\mathbf k,cv}
w_{\mathbf k} P^{ab}_{cv}\frac{2T_{cv}}{T_{cv}^2-z^2}.
\end{aligned}
```

In the [static limit](../kernel/08_screening/06_baseline.py#L149) the weight of a transition scales as its squared dipole divided by its energy. A larger gap can leave the static response unchanged if the squared dipole grows in the same proportion. For metals the [integral](../kernel/08_screening/06_baseline.py#L417) includes occupation differences between the two levels and a separate plasma term in periodic directions.

A field applied in the [length gauge](https://doi.org/10.1103/PhysRevB.52.14636) changes the transition dipole by mixing the occupied and empty manifolds. The orbital calculation describes the dipole as a map $`X`$ between these manifolds, with the velocity acting on both ends,

```math
\mathcal V_b X=V_{b,cc}X-XV_{b,vv}.
```

The labels $`cc`$ and $`vv`$ denote entire blocks in the empty and occupied subspaces, including any degenerate partners. Dividing each entry of the interband velocity by its transition energy defines $`(P_j)_{cv}=V^j_{cv}/T_{cv}`$. The [covariant derivative](../kernel/07_transitions/01_band_edges.py#L628) of the dipole is then

```math
(iD_b r_j)_{cv}
=\frac{(D_b V_j)_{cv}
 -(\mathcal V_b P_j)_{cv}-(\mathcal V_j P_b)_{cv}}{T_{cv}} .
```

Every denominator spans the gap, so degeneracies internal to one manifold create no small divisors. The [second-harmonic integral](../kernel/08_screening/06_baseline.py#L127) combines the placements of this derivative among the three field indices and symmetrizes the incident pair. Periodic Ward identities require a complete reciprocal torus or a representative quadrature with both time-reversed partners. When the occupied manifold is isolated, `shg_valid` identifies an orbital spectrum suitable for comparison with the [causal oscillator model](OPTICAL_RESPONSE.md#second-harmonic-generation).

### Electronic input to the optical kernel

Folding a crystal into a larger cell places many states at the same reduced wave vector. A transition count can then include pairs from different primitive momentum sectors whose current matrix elements vanish. Retaining the oscillator weight distinguishes such dark pairs from bright transitions at the same energy.

**Table 1. Electronic inputs to the frequency-dependent response.**

| Representation | Information carried into the spectrum |
| --- | --- |
| [FrozenOpticalTransitions](../kernel/07_transitions/06_frozen_transitions.py#L4) | Stored energies and transition weights for repeated evaluations on photon grids |
| [ElectronHoleTransitions](../kernel/08_screening/03_electron_hole_pairs.py#L205) | Active occupied–empty pairs and optical weights for the [pair Hamiltonian](OPTICAL_RESPONSE.md#a-hamiltonian-for-an-electron-and-a-hole) |
| [CollectiveOpticalResidues](../kernel/07_transitions/03_collective_residues.py#L4) | Poles and residues after screening in a reciprocal insulating reference |
| [BandInlineContext](../kernel/07_transitions/01_band_edges.py#L9) | Site populations, transition counts and bright transition weights from the current eigensystem |

In a live band calculation (`optical_band_inline=True`), the [symmetric Löwdin transformation](../kernel/07_transitions/01_band_edges.py#L31) converts each eigenvector into orthonormal coefficients $`S^{1/2}C_n`$. Their squared amplitudes sum to one, so grouping the orbitals by site preserves total population. Ten coupled Newton–Schulz iterations evaluate the matrix square root starting from $`S/4`$, with regular derivatives at coincident eigenvalues.

Optical spectra can train the band model through these descriptors when `enable_band_optical_grad` is active. A [cosine schedule](../kernel/08_screening/07_coupling_modes.py#L636) increases the gradient after warm-up, with separate controls for its final scale, clipping and propagation into the atomic features.

A [frozen frame](../kernel/08_screening/06_baseline.py#L10) permits energy calibration or a finite window of interacting electron–hole pairs. [Collective residues](../kernel/07_transitions/03_collective_residues.py#L4-L35) already contain the chosen interaction, so the optical calculation omits a second dipole screening step. To evaluate second-harmonic generation at a pump energy of 2 eV, the retained states must cover the emitted energy of 4 eV as well.

Narrowing the observation width increases the integration density needed to resolve resonant transitions. The [mesh comparison](../kernel/14_quantum_training/07_integration.py#L4) compares complex tensors on successive grids at a fixed width, including grids with [positive cubature weights](../kernel/14_quantum_training/07_integration.py#L455). The [optical sum](../kernel/05_response/04_optical_kernel.py#L387) accumulates extensive terms before division by the periodic length, area or volume.

### Collective modes of the transition density

A local field can mix two transitions with perpendicular optical dipoles if their charge densities have a finite Coulomb matrix element. In a [real orthonormal frame](../kernel/07_transitions/03_collective_residues.py#L110), let $`\Delta`$ hold the positive excitation energies and $`x,y`$ be the half-sum and half-difference of forward and backward amplitudes. For a direct Hartree kernel $`K`$, spin multiplicity $`g`$ and optical drive $`d`$, the linearized Liouville equations read

```math
\begin{aligned}
z x&=T y,\qquad z y=C x+d,\\
T&=\Delta,\qquad C=\Delta+2gK .
\end{aligned}
```

Eliminating $`y`$ yields a squared-energy problem that retains the response at both signs of the frequency. If the current also responds, its Hessian adds a correction to $`T`$. For positive definite $`T`$ the Cholesky factors place the two couplings on equal footing in a symmetric eigenproblem.

```math
\begin{aligned}
T&=R R^{\mathsf T},\qquad x=R u ,\\
R^{\mathsf T} C R\,u_\lambda&=\Omega_\lambda^2 u_\lambda,\\
R^{\mathsf T} C R\big|_{T=\Delta}
&=\Delta^2+2g\Delta^{1/2}K\Delta^{1/2}.
\end{aligned}
```

An isolated transition at 2 eV with spin multiplicity two and a direct interaction of 0.25 eV illustrates the effect. With $`T=\Delta`$, the squared pole energy rises from 4 to 6 eV². Conservation of the energy-weighted residue then lowers the static response to two thirds of its independent-particle value.

For a periodic solid the [Bloch construction](../kernel/07_transitions/03_collective_residues.py#L368) uses an orthonormal Wannier frame and an odd, zone-centered tensor mesh. Differentiating operators on this mesh combines the reciprocal derivative with the intracell connection while avoiding arbitrary jumps in the phases of individual eigenvectors. Mesh refinement resolves the Brillouin-zone integral, while increasing the projection order retains more of the interacting transition space.

Nonlinear response involves the induced field on all three legs and the third derivative of the adiabatic energy at the same stationary density. If one excitation has twice the energy of another, two denominators coincide. Evaluating the [partial fractions](../kernel/07_transitions/02_transition_sums.py#L1069) in the repeated-pole limit keeps the combined expression finite away from resonance.

## Lattice vibrations and electrical boundary conditions

A moving ion creates a different perturbation for every normal mode. The force on site $`a`$ of the reference cell responds to a displacement of atom $`b`$ in cell $`\mathbf n`$ through the force constant

```math
\Phi_{0a\alpha,\mathbf n b\beta}
=-\frac{\partial F_{0a\alpha}}{\partial u_{\mathbf n b\beta}}
=\frac{\partial^2 E}
{\partial u_{0a\alpha}\,\partial u_{\mathbf n b\beta}} .
```

For Cartesian displacement directions $`\alpha`$ and $`\beta`$, commuting the derivatives exchanges the sites and reverses the lattice translation. A uniform displacement of every site leaves each force unchanged, giving a second identity known as the acoustic sum rule.

```math
\Phi_{0a\alpha,\mathbf n b\beta}
=\Phi_{0b\beta,-\mathbf n a\alpha},\qquad
\sum_{\mathbf n,b}\Phi_{0a\alpha,\mathbf n b\beta}=0 .
```

In the harmonic equations of motion each translated displacement carries a phase. Mass weighting converts the kinetic metric to the identity, so the eigenvalues of the dynamical matrix are squared angular frequencies.

```math
\begin{aligned}
D_{a\alpha,b\beta}(\mathbf q)
&=\sum_{\mathbf n}
\frac{\Phi_{0a\alpha,\mathbf n b\beta}}{\sqrt{m_a m_b}}\,
e^{2\pi i\mathbf q\cdot\mathbf n},\\
D(\mathbf q)e_\nu&=\omega_\nu^2 e_\nu .
\end{aligned}
```

At the zone center the three rigid translations have components proportional to the square roots of the masses. Relative motion of two sublattices can still stretch a bond at zero wave vector and give a finite optical frequency. In units of eV per atomic mass unit per squared ångström, a negative dynamical eigenvalue indicates an unstable direction. The [frequency output](../kernel/10_scattering/06_scattering_plan.py#L375-L381) represents an imaginary frequency by a negative signed energy.

Suppose that each longitudinal bond in the one-site chain has stiffness $`K`$ and each atom has mass $`M`$. The two neighbors contribute $`-K`$ each, fixing the diagonal entry at $`2K`$ by translation invariance. The Fourier sum then takes the form

```math
D(q)=\frac{2K}{M}[1-\cos(2\pi q)]
    =\frac{4K}{M}\sin^2(\pi q).
```

At fractional coordinates 0, ¼ and ½ the eigenvalues in units of $`K/M`$ are 0, 2 and 4. The acoustic frequency rises linearly with the magnitude of the wave vector close to the origin. Its slope measures the curvature of the total energy, whereas the electronic bandwidth of the same chain depends on hopping and overlap.

### Short-range and coupled derivatives

The [supercell calculation](../kernel/09_hamiltonian/06_differentiation.py#L3) expands the environments of a central cell far enough to evaluate every local site energy in that cell. Let $`B`$ map a mass-weighted primitive vector $`x`$ to displacements of all images. Applying the [Hessian to those displacements](../kernel/09_hamiltonian/06_differentiation.py#L327) and folding the result back gives

```math
\begin{aligned}
(Bx)_{\mathbf n a\alpha}
&=e^{2\pi i\mathbf q\cdot\mathbf n}
  x_{a\alpha}/\sqrt{m_a},\\
D_{\mathrm{short}}(\mathbf q)x
&=B^\dagger \nabla_u^2 E_{\mathrm{central}}\,Bx .
\end{aligned}
```

The adjoint phases assign forces on translated images to the original sites without storing the full supercell Hessian. Restricting the energy to the central cell counts each site once and excludes incomplete environments near the outermost images.

The [mode solver](../kernel/09_hamiltonian/06_differentiation.py#L356) uses restarted block Lanczos iterations to find the lowest signed eigenvalues. It removes translations at the zone center unless `include_translations=True` and returns complete degenerate groups even when they cross the requested mode count. The [stability calculation](../kernel/09_hamiltonian/06_differentiation.py#L488) reports a Ritz vector and its residual, so a negative curvature can be associated with a specific displacement pattern.

[Coupled force constants](../kernel/09_hamiltonian/05_force_constants.py#L148) include the changes in electrostatic, polarization, dispersion and spin energies induced by motion in a commensurate cell. Consider, for example, a stable energy $`E(u,x)`$ minimized over charge variations $`x`$ that preserve the total charge. The response of the optimal charges to an ionic displacement follows by differentiating their stationarity condition.

```math
\begin{aligned}
E_{xx}\frac{\partial x^*}{\partial u}&=-E_{xu},\\
K_{\mathrm{rel}}&=E_{uu}-E_{ux}E_{xx}^{-1}E_{xu}.
\end{aligned}
```

The inverse acts within the charge-conserving subspace, where a positive definite curvature $`E_{xx}`$ makes the subtracted term positive semidefinite. Relaxing the charges can therefore only soften this quadratic form. In the full model, charge redistribution also modifies the local bonding energy through successive updates, each of which contributes to the final curvature.

A [commensurate cell](../kernel/09_hamiltonian/04_supercells.py#L615) need only reproduce the phase pattern of the vibration along its lattice vectors. At $`\mathbf q=(1/2,1/2,1/2)`$ the sum of the cell indices determines whether a displacement has positive or negative phase. The two parity classes fit inside a cell containing just twice the primitive volume. The `repeats` argument can impose a larger diagonal box to match a finite-displacement reference at the same total charge and electrical boundary.

### Longitudinal modes at the zone center

In a polar bulk insulator a longitudinal displacement changes the macroscopic field. For propagation along the unit vector $`\mathbf n`$, the [directional correction](../kernel/09_hamiltonian/05_force_constants.py#L127) depends on the cell volume $`V`$, electronic permittivity $`\varepsilon_\infty`$ and Born effective charges $`Z^*`$ relative to their site average.

```math
\begin{aligned}
f_{a\alpha}&=\frac{\sum_\gamma n_\gamma
 (Z^*_{a,\gamma\alpha}-\overline Z^*_{\gamma\alpha})}
 {\sqrt{m_a}},\\
D_{\mathrm{long}}-D_{\mathrm{short\,circuit}}
&=\frac{4\pi k_e}{V}
 \frac{f f^{\mathsf T}}{\mathbf n^{\mathsf T}\varepsilon_\infty\mathbf n}.
\end{aligned}
```

The longitudinal field stiffens each displacement in proportion to the square of its projected mode charge. Centering the charges makes all three rigid translations orthogonal to $`f`$, preserving the acoustic sum rule. For a bulk crystal the [direction argument](../kernel/09_hamiltonian/05_force_constants.py#L225) selects the limit as the wave vector approaches zero. The calculation accepts a pair of Born and dielectric tensors or evaluates both at zero field. At finite wave vector the field enters through the coupled Hessian.

Internal motion also lowers the [relaxed elastic stiffness](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) of a stable stationary crystal. The Schur complement eliminates internal coordinates at fixed Green strain after projection of the translations. Dividing by the reference area of a sheet then gives a stiffness independent of the vacuum height.

### Information in a phonon spectrum

A reference dynamical matrix specifies the response to every displacement. The [matrix loss](../kernel/14_quantum_training/04_phonon_losses.py#L3) can estimate this error using independent displacement components that take either sign with equal probability. For a matrix difference $`A`$ and a unit-amplitude sign vector $`x`$,

```math
\mathbb E[xx^{\mathsf T}]=I,\qquad
\mathbb E\|Ax\|^2=\mathrm{Tr}(A^\dagger A).
```

The expectation recovers the full squared matrix error. The setting `dynamical_probes` selects the number of random vectors and `dynamical_sample_fraction` selects the fraction of eligible structures per step.

A complete set of measured frequencies determines the spectral moments while leaving the orientation of the mode vectors undetermined. The [spectral loss](../kernel/14_quantum_training/03_moments.py#L844) compares the trace and spread of the eigenvalues with bounds that account for the polar interaction. [Summing over columns](../kernel/14_quantum_training/03_moments.py#L768) recovers the trace when the dense matrix exceeds the memory budget. The dense calculation also compares ordered eigenvalue bounds, and [equilibrium terms](../kernel/14_quantum_training/04_phonon_losses.py#L92) constrain forces on relaxed sites and virials in stress-free cells.

## Electron–phonon matrix elements

A phonon with wave vector $`\mathbf q`$ connects an incoming state $`(n,\mathbf k)`$ to an outgoing state $`(m,\mathbf k+\mathbf q)`$, modulo a reciprocal lattice vector. The [scattering calculation](../kernel/05_response/06_response_sockets.py#L184) obtains the two states from the orbital Hamiltonian and the polar field from the static electric response.

The [long-range separation](https://doi.org/10.1103/PhysRevLett.115.176401) assigns the slowly decaying electric potential to a reciprocal-space term. The short-range deformation potential and this field add as complex amplitudes in the same phase convention.

```math
\begin{aligned}
g&=g^{\mathrm{SR}}+g^{\mathrm L},\\
|g|^2&=|g^{\mathrm{SR}}|^2+|g^{\mathrm L}|^2+
2\,\mathrm{Re}\big[(g^{\mathrm{SR}})^*g^{\mathrm L}\big].
\end{aligned}
```

Two amplitudes of equal magnitude can give any intensity between zero and four times the individual intensity. An unresolved degenerate multiplet requires summing intensities over the complete subspace, which removes the dependence on the chosen eigenvectors.

### Displacement derivative in a nonorthogonal basis

Let $`e_\nu`$ be a normalized mass-weighted mode with positive angular frequency $`\omega_\nu`$. Its displacement derivative contains the zero-point amplitude of each atom and the Bloch phase of its lattice images.

```math
\partial_\nu=\sum_{a\alpha}
\sqrt{\frac{\hbar}{2m_a\omega_\nu(\mathbf q)}}\,
e_{a\alpha,\nu}(\mathbf q)
\frac{\partial}{\partial u_{a\alpha}(\mathbf q)} .
```

As the lattice moves, both the Hamiltonian and the overlap change. The symmetric metric approximation to the short-range vertex is

```math
\begin{aligned}
\overline{\varepsilon}_{mn}&=
\tfrac12(\varepsilon_{m,\mathbf k+\mathbf q}+\varepsilon_{n,\mathbf k}),\\
g^{\mathrm{SR}}_{mn\nu}
&=C_{m,\mathbf k+\mathbf q}^\dagger
 \left[\partial_\nu H-\overline{\varepsilon}_{mn}
 \partial_\nu S\right] C_{n,\mathbf k}.
\end{aligned}
```

A shift of the energy reference adds $`\Delta\partial_\nu S`$ to the Hamiltonian derivative and $`\Delta`$ to the mean energy of the two levels. Their contributions cancel, leaving the derivative of an isolated level unchanged for a diagonal matrix element.

To see the extra information needed for an inelastic transition, consider an orbital frame $`\Phi`$ with $`S=\Phi^\dagger\Phi`$. For a real displacement coordinate the connection separates as

```math
\Phi^\dagger\partial_\nu\Phi=\tfrac12\partial_\nu S+K_\nu,
\qquad K_\nu^\dagger=-K_\nu .
```

For complex phonons the adjoint also reverses the wave vector. In the represented orbital space, differentiating both basis factors in $`\Phi^\dagger\hat H\Phi`$ gives a further contribution to the fixed-coordinate matrix element,

```math
\delta g_{mn\nu}=-(\varepsilon_m-\varepsilon_n)
C_m^\dagger K_\nu C_n .
```

This term vanishes at equal energies or in a frame with zero projected connection. An orthonormal basis can still rotate as the nuclei move, even if the physical operator remains fixed. For two such orbitals the matrix derivative alone produces a spurious off-diagonal term proportional to the level separation. The connection cancels it exactly, and the overlap derivative by itself cannot reconstruct the rotation.

The default comoving frame retains the symmetric metric term, while `epc_lab_frame=1` adds a contribution from translation of the orbitals. Each structure can specify its own choice of frame. If $`T`$ generates the displacement of the orbitals, the model approximates the translational part of the connection by

```math
K_\nu^{\mathrm{tr}}
=\tfrac12\left[S(\mathbf k+\mathbf q)T_\nu(\mathbf k,\mathbf q)
                 +T_\nu(\mathbf k,\mathbf q)S(\mathbf k)\right].
```

The local contribution couples adjacent angular momenta through skew matrices acting on orbitals of the same atom. A displacement of neighboring atoms also changes the hopping measured relative to the two site energies. In a nonorthogonal frame the spatial factor in this bond contribution takes the form

```math
\begin{aligned}
o_i&=\frac{\mathrm{Tr}\,H_{ii}(\mathbf 0)}
            {\mathrm{Tr}\,S_{ii}(\mathbf 0)},\\
\mathbf L_{ij}(\mathbf n)
&=\frac{\mathbf d_{ij}(\mathbf n)}{\hbar^2/m_e}
\left[H_{ij}(\mathbf n)-\tfrac12(o_i+o_j)S_{ij}(\mathbf n)\right].
\end{aligned}
```

Here $`\mathbf 0`$ denotes the home cell, and a uniform shift $`H\mapsto H+\Delta S`$ raises each $`o_i`$ by $`\Delta`$ while leaving $`\mathbf L_{ij}`$ unchanged. The factor has units of inverse length and contracts with a local average of the phonon displacement. The averaging weights sum to unity around each atom, preserving a rigid displacement of the orbital centers.

Exchanging the endpoints and reversing the phonon wave vector gives $`T_\nu(\mathbf k+\mathbf q,-\mathbf q)=-T_\nu(\mathbf k,\mathbf q)^\dagger`$ for conjugate modes. The connection and the level difference each change sign under this exchange, as required for a Hermitian perturbation. The translation coefficients start at zero and acquire their values through training on displacement data. A general inelastic vertex also depends on deformation of the orbitals in the same gauge.

The [three-center readout](../kernel/10_scattering/03_short_range.py#L3) identifies the displaced atom as well as the two orbital centers. A third atom can alter the hopping by changing the surrounding potential while both centers remain fixed. Alternatively, two [Jacobian–vector products](../kernel/09_hamiltonian/06_differentiation.py#L271) differentiate the orbital blocks along the real and imaginary parts of the mode.

With `include_overlap=True`, `compute_bloch_gS_jvp` returns both derivatives before multiplication by the zero-point factor. Setting `realspace=True` retains the original image blocks. [`extract_realspace_gS`](../kernel/09_hamiltonian/06_differentiation.py#L289) evaluates the Hamiltonian Jacobian by groups of outputs in reverse mode.

**Table 2. [Short-range derivative paths](../kernel/10_scattering/06_scattering_plan.py#L3).** Exact differentiation acts on the fitted orbital blocks at the supplied geometry.

| `epc_ad_mode` | Training | Inference |
| --- | --- | --- |
| `head` or `None` | Fit the three-center readout | Evaluate the fitted readout |
| `hybrid` | Fit the three-center readout | Differentiate the orbital blocks |
| `exact` | Inference only | Differentiate the orbital blocks |

The [scattering sum](../kernel/10_scattering/07_scattering_matrix.py#L186-L187) applies the [zero-point variance](../kernel/10_scattering/06_scattering_plan.py#L533) once to the squared derivative. Modes without a positive harmonic frequency receive zero variance, and a frequency-only request skips evaluation of the electronic transition pairs. During joint training, `epc_warmup_epochs`, `epc_q_samples` and `epc_anchor_interval` set the initial band fit, reciprocal sampling and schedule of zone-center derivative constraints.

### The macroscopic electric field

A normal mode with a finite effective charge modifies the dynamical matrix and produces a potential that can scatter electrons. A periodic polar calculation obtains them from the response to the physical field, or accepts `epc_born_input` in elementary charges with axes `(atom, polarization, displacement)`. For an input $`f`$ with $`\mathcal E=s f`$, the derivative of force along $`f`$ carries one factor of $`s`$. The [scattering calculation](../tests/test_coupled_limits.py) divides that derivative by `field_scale` before removing the site mean, leaving charges supplied in physical units unscaled.

Building the [reciprocal basis](../kernel/10_scattering/01_polar_response.py#L262) from the periodic lattice rows $`A_p`$ alone excludes wave vectors associated with unused vacuum directions.

```math
B_p=2\pi(A_p A_p^{\mathsf T})^{-1}A_p,\qquad
A_p B_p^{\mathsf T}=2\pi I .
```

Let $`\mathbf Q`$ be the sum $`\mathbf q+\mathbf G`$ of the Cartesian phonon wave vector and a reciprocal lattice vector, with magnitude $`Q`$. For displacement of atom $`a`$ along $`\beta`$, the [dipole source](../kernel/10_scattering/01_polar_response.py#L492) includes its intracell phase.

```math
s_{a\beta}(\mathbf Q)=
e^{-i\mathbf Q\cdot\boldsymbol{\tau}_a}
\sum_\gamma Q_\gamma Z^*_{a,\gamma\beta}.
```

The opposite phases of the source and the observing orbital cancel under a common translation of all sites. A rigid displacement of the lattice carries the orbital centers with it. In the comoving frame, the microscopic sources must therefore annihilate a uniform displacement at the zone center.

#### Translation of the lattice and zone folding

When cell replication folds several primitive wave vectors onto the same supercell momentum, the physical range of the interaction still determines which wavelengths follow the lattice. The [projection of each source](../tests/test_epc_folded_carriers.py) uses a reference wave number $`Q_c=\sqrt{\xi}`$ for the Gaussian factor $`e^{-Q^2/(4\xi)}`$. For an anisotropic factor $`e^{-\mathbf Q^{\mathsf T}A\mathbf Q}`$ the reference becomes $`1/(2\sqrt{\lambda_{\min}})`$, where $`\lambda_{\min}`$ is the smallest eigenvalue of $`A`$ in the periodic subspace.

Let $`\mathbf p`$ run over the Cartesian vectors $`\mathbf q+\mathbf G`$ with magnitude $`p\lt Q_c`$, including the uniform pattern at the zone center. This pattern enforces invariance under translation and carries no Coulomb weight. For a cell with $`N`$ sites, the weighted translation patterns and their regularized Gram matrix take the form

```math
\begin{aligned}
h(t)&=(1-t)^3(1+3t+6t^2) \quad (0\le t\lt 1),\\
w_p&=h(p/Q_c),\qquad
X_{a\mathbf p}=\sqrt{w_p/N}\,e^{i\mathbf p\cdot\boldsymbol\tau_a},\\
A_X&=X^\dagger X+\mathrm{diag}(1-w_p).
\end{aligned}
```

The cutoff $`h`$ vanishes for $`t\ge 1`$, and the uniform pattern is the only one with unit weight. The positive regularization on all other columns makes $`A_X`$ positive definite. For each displacement direction the fit subtracts the part of the source row $`s_{\mathbf Q}`$ carried by longer wavelengths. The ratio of the two reduced wave numbers under the map $`b(t)=t/(1-t)`$ sets the strength of this subtraction.

```math
\begin{aligned}
\eta_{Qp}
&=\begin{cases}
h\!\left(b(p/Q_c)/b(Q/Q_c)\right),&0\lt Q\lt Q_c,\\
1,&Q\ge Q_c,
\end{cases}\\
Y_{\mathbf Q\mathbf p}&=\eta_{Qp}(s_{\mathbf Q} X)_{\mathbf p},\\
\widetilde s_{\mathbf Q}
&=s_{\mathbf Q}-Y_{\mathbf Q}A_X^{-1}X^\dagger .
\end{aligned}
```

At the zone center, the uniform component enters the fit with $`Y_{\mathbf Q\mathbf 0}=s_{\mathbf Q} X_{\mathbf 0}`$. The product $`X^\dagger X_{\mathbf 0}`$ equals the uniform column of $`A_X`$, giving $`\widetilde s_{\mathbf Q}X_{\mathbf 0}=0`$ for every nonzero $`\mathbf Q`$. Away from the zone center, the nonzero wave vectors of smallest magnitude retain their full source, since all their coefficients $`\eta_{Qp}`$ vanish.

The distinction between a rigid translation and a long wave matters for dynamical quadrupoles. Contracting the source with its own Bloch pattern cancels the site phases, and charge neutrality removes the dipole sum. The quadrupole sum can remain finite, with its factor of $`Q^2`$ canceling the bulk Coulomb singularity in the potential.

In a supercell, summing over the repeated translations makes the patterns associated with distinct primitive momenta orthogonal. Each block of the Gram matrix retains its primitive-cell normalization. Under a prescribed Bloch displacement, the primitive cell and supercell give identical dynamical and potential responses at corresponding sites for the same displacement amplitude.

#### Longitudinal fields in different dimensions

For nonzero $`Q`$ the longitudinal [Coulomb kernels](../kernel/10_scattering/01_polar_response.py#L328) take different forms in bulk, sheet and wire geometries.

```math
\begin{aligned}
V_3&=\frac{4\pi}
{\mathbf Q^{\mathsf T}\varepsilon_\infty\mathbf Q+\kappa_3},\\
V_2&=\frac{2\pi}
{Q+2\pi\mathbf Q^{\mathsf T}\alpha^{(2)}\mathbf Q+\kappa_2},\\
V_1&=\frac{2K_0(QR)}
{1+2K_0(QR)(\mathbf Q^{\mathsf T}\alpha^{(1)}\mathbf Q+\kappa_1)} .
\end{aligned}
```

Here $`R`$ is the effective wire radius and $`K_0`$ the modified Bessel function of the second kind. The [electronic response](OPTICAL_RESPONSE.md#electronic-and-ionic-response) enters as bulk permittivity, sheet polarizability per area or wire polarizability per length. An isolated molecule has no periodic macroscopic term. For isotropic range parameter $`\xi`$ and periodic measure $`\mathcal M`$, the prefactor is

```math
W_d(\mathbf Q)=\frac{k_e}{\mathcal M}\,e^{-Q^2/(4\xi)} V_d(\mathbf Q).
```

The projected source $`\widetilde s`$ enters the force constants twice and the electron potential once. For a prescribed displacement $`u`$ and an orbital center $`\boldsymbol\tau_i`$, the longitudinal contractions are

```math
\begin{aligned}
x_{\mathbf Q,a\beta}
&=\widetilde s_{a\beta}(\mathbf Q)/\sqrt{m_a},\\
D^{\mathrm{polar}}
&=\sum_{\mathbf Q} W_d(\mathbf Q)
  x_{\mathbf Q}^\dagger x_{\mathbf Q},\\
V_i&=i\sum_{\mathbf Q}W_d(\mathbf Q)e^{i\mathbf Q\cdot\boldsymbol\tau_i}
  \sum_{a\beta}\widetilde s_{a\beta}(\mathbf Q)u_{a\beta}.
\end{aligned}
```

For a passive longitudinal response, each [outer product](../kernel/10_scattering/01_polar_response.py#L574) contributes a positive semidefinite correction. A shift of the origin multiplies the source and observation factors by opposite phases. Their product preserves the potential, including the factor $`i`$ from the spatial derivative.

An optional [dynamical quadrupole](../kernel/10_scattering/06_scattering_plan.py#L164) $`\mathcal Q_{a\beta}`$ has units of elementary charge times ångström and two symmetric charge indices. In bulk, its contribution inside the site phase is $`-i\mathbf Q^{\mathsf T}\mathcal Q_{a\beta}\mathbf Q/2`$. Using the same complex source in both contractions retains the [dipole–quadrupole cross term](../kernel/10_scattering/01_polar_response.py#L533).

The [orbital matrix element](../kernel/10_scattering/01_polar_response.py#L581) averages the overlap at the incoming and outgoing wave vectors.

```math
\delta H^{\mathrm{polar}}_{ij}(\mathbf k,\mathbf q)
=\frac{V_i S_{ij}(\mathbf k)+S_{ij}(\mathbf k+\mathbf q)V_j}{2}.
```

A spatially uniform perturbation at zero momentum shifts the Hamiltonian by a multiple of $`S`$. In an orthonormal basis the potential is diagonal, with its complex phase intact. The directional limits follow from small nonzero wave vectors because the macroscopic term at exactly $`Q=0`$ is omitted.

Setting `epc_phase_origin` to site $`o`$ assigns a common in-plane phase $`\exp(i\mathbf Q\cdot\boldsymbol\tau_o)`$ to the orbital probes. Each probe retains its own normal amplitude $`Qz_i`$. For a mirror pair at heights $`\pm h`$, the two odd potentials remain equal in magnitude and opposite in sign even when the phase origin lies on the mirror plane. This preserves the coupling between states of opposite mirror parity. The [site-resolved calculation](../tests/test_epc_folded_carriers.py) keeps the source phases fixed as the observation phase changes.

The nonanalytic zone-center correction uses the insulating dielectric tensor. A global charge-equilibration solve at finite wave vector can instead screen a bulk longitudinal perturbation with a susceptibility that remains finite as $`Q`$ vanishes. Multiplication by the Coulomb kernel then gives a dielectric term proportional to $`1/Q^2`$. For an insulating long-wave comparison, `enable_qeq=False`, `enable_deq=True` and `deq_permanent_interactions=True` retain the dipole interaction without this mobile charge channel.

The [inverse interaction](../kernel/10_scattering/01_polar_response.py#L300) contains one additive compressibility term for mobile charge unless `frohlich_metal_gate=False`. A finite screening length leaves a finite interaction at nonzero wave vector, even in a metal. A density derivative in `epc_dn_dmu` replaces the Thomas–Fermi estimate, allowing a doped semiconductor to screen the field even with a positive band gap.

```math
(\kappa_1,\kappa_2,\kappa_3)=
k_e\left(\frac{\partial n_1}{\partial\mu},
2\pi\frac{\partial n_2}{\partial\mu},
4\pi\frac{\partial n_3}{\partial\mu}\right).
```

The `fermi_level` method returns `dn_dmu_per_ev`, the derivative of the electron count per cell including spin multiplicity. To use these occupations for screening, divide the result by the physical length, area or volume. Supply the resulting `epc_dn_dmu` in $`\mathrm{eV}^{-1}\,\mathrm{\mathring A}^{-d}`$ when constructing the scattering window, or specify a Thomas–Fermi scale through `q_tf_inv_angstrom`. For a sheet the density derivative uses the physical area, so the screening length is independent of vacuum spacing.

### Reciprocal-space limits in the model calculations

The chain dispersion tests a Fourier sum over real-space blocks, whereas the long-wave polar field tests the choice of electrostatic boundary. Both admit closed expressions that can be compared directly with numerical matrix elements.

![The chain dispersion and longitudinal acoustic mode agree with Fourier sums. The long-wave dipole amplitude rises in bulk, saturates in a sheet and falls in a wire.](assets/generated/quantum-chain-and-screening.png)

**Figure 2. Bloch dispersion and the longitudinal polar interaction.** Lines denote analytical results and markers denote double-precision calculations. (a) Off-site overlap makes the bandwidth asymmetric about zero energy. (b) The slope of the acoustic mode at the origin determines the sound speed. (c) The same longitudinal charge perturbation produces different long-wave limits in a bulk solid, a sheet and a wire. Each amplitude is normalized at 0.1 Å⁻¹. (d) Carrier screening suppresses the long-wave component most strongly.

Across 241 fractional wave vectors the [recorded chain calculation](assets/generated/quantum-chain-and-screening.json) differs from the analytical dispersion by at most $`8.88\times10^{-16}`$ eV and from the scaled frequency by $`2.22\times10^{-16}`$. Translation invariance forces the acoustic frequency to zero at the origin for any nearest-neighbor spring constant.

The [longitudinal dipole model](../tests/test_kernel_regression.py#L592) samples 161 wave numbers between $`10^{-5}`$ and 0.1 Å⁻¹ with a common range parameter of 0.12 Å⁻². Fixing the numerical value of the response isolates how its dimensions change with the periodic measure. The calculation uses a bulk relative permittivity of 4.3, a sheet polarizability of 4.3 Å and a wire polarizability of 4.3 Å² at radius 1.3 Å.

In the absence of carriers, a longitudinal dipole supplies one power of $`Q`$. The bulk potential grows as $`1/Q`$, the sheet has a finite directional limit and the wire potential decays as $`Q\log(1/QR)`$. For an isotropic sheet the fraction remaining after carrier screening is

```math
\frac{W_2(\kappa_2)}{W_2(0)}
=\frac{Q+2\pi\alpha Q^2}{Q+2\pi\alpha Q^2+\kappa_2}.
```

At $`Q=0.001`$ Å⁻¹ the fractions are 0.911, 0.507 and 0.093 for screening wave numbers of $`10^{-4},10^{-3},10^{-2}`$ Å⁻¹. Varying only the carrier density derivative isolates the effect of screening at fixed electronic polarizability. The square of each ratio gives the fraction of polar intensity retained before interference with the short-range term.

### Normal dipoles in a sheet

Although the wave vector lies in the plane of an isolated sheet, the displacement of an ion can point along its normal. Such a displacement can generate a potential of opposite sign above and below the sheet. The [long-wavelength force constants](https://doi.org/10.1103/PhysRevX.11.041027) then have contributions of opposite sign from the even and odd electrostatic fields. The [scattering potential](https://doi.org/10.1103/PhysRevB.107.155424) samples those fields at the electron's position.

Take a sheet normal $`\hat{\mathbf n}`$, positions measured from the mean plane $`z_i=\hat{\mathbf n}\cdot(\boldsymbol\tau_i-\overline{\boldsymbol\tau})`$, and dipoles under open-circuit conditions along the normal. In the leading dipole approximation the odd source, orbital test function and weight are

```math
\begin{aligned}
s^\perp_{a\beta} &=
  iQ(\hat{\mathbf n}^{\mathsf T} Z_a^*)_\beta
  e^{-i\mathbf Q\cdot\boldsymbol\tau_a},\\
b^\perp_i&=Qz_i e^{i\mathbf Q\cdot\boldsymbol\tau_i},\\
W^\perp&=-\frac{2\pi k_e}{\mathcal A Q}e^{-Q^2/(4\xi)} .
\end{aligned}
```

The area $`\mathcal A`$ sets the surface density of normal dipoles. In the force and potential contractions, $`b^\perp_i`$ replaces the observation phase and $`W^\perp`$ weights the odd source. Reversing the normal changes the signs of both $`s^\perp`$ and $`b^\perp`$, leaving their product invariant. Near the origin, the negative weight lowers the squared frequency of a polar vibration normal to the sheet by an amount linear in $`Q`$. Its stability depends on the total restoring force, including the local curvature.

A quadrupole contributes through $`\mathbf Q^{\mathsf T}\mathcal Q\mathbf Q-Q^2\hat{\mathbf n}^{\mathsf T}\mathcal Q\hat{\mathbf n}`$ in the in-plane contraction and adds $`-i\hat{\mathbf n}^{\mathsf T}\mathcal Q\mathbf Q`$ to the effective normal dipole. The [sheet calculation](../tests/test_coupled_limits.py) keeps the leading normal screening factor $`\epsilon_\perp(0)=1`$ and samples the potential at orbital centers. Microscopic local fields, transitions between orbitals of opposite normal parity at the same center and mixed screening in an asymmetric layer require additional position matrix elements or field responses.

#### Specifying the quadrupole about the mean plane

The reference plane determines both the moment of a displaced charge and the height at which an electron samples its potential. A dipole derivative $`\mathbf d`$ localized at height $`z_a`$ contributes $`z_a(\hat{\mathbf n}\otimes\mathbf d+\mathbf d\otimes\hat{\mathbf n})`$ to the second moment about the mean plane. Two opposite normal dipoles on opposite faces have zero total dipole, yet their geometric moments add and can excite a mirror-even field.

The input `dynamical_quadrupole` stores effective moments in elementary charge times ångström, ordered by atom, displacement direction and the two symmetric moment indices. The tensor includes the shift to the mean plane. With dipoles alone the model retains the height of the observing orbital in $`b^\perp_i`$ and sets the source quadrupole to zero.

For a mirror-symmetric sheet, [Royo and Stengel](https://doi.org/10.1103/PhysRevX.11.041027) give the conversion from three-dimensional short-circuit supercell data in Appendix B. Take $`z`$ along the normal and let $`\alpha,\gamma`$ denote in-plane directions. Write $`Z`$, $`\mathcal Q`$ and $`\varepsilon`$ for the supercell Born charge, site-centered dynamical quadrupole and electronic permittivity. Suppressing the atom and displacement indices, the mixed-boundary inputs obey

```math
\begin{aligned}
\widehat Z_\alpha&= Z_\alpha,\qquad
\widehat Z_z=Z_z/\varepsilon_{zz},\\
\widehat{\mathcal Q}_{z\alpha}
&=(\mathcal Q_{z\alpha}+z_a Z_\alpha)/\varepsilon_{zz},\\
\widehat{\mathcal Q}_{zz}
&=(\mathcal Q_{zz}+2z_a Z_z)/\varepsilon_{zz},\\
\widehat{\mathcal Q}_{\alpha\gamma}
-\delta_{\alpha\gamma}\widehat{\mathcal Q}_{zz}
&=\mathcal Q_{\alpha\gamma}
 -\varepsilon_{\alpha\gamma}\widehat{\mathcal Q}_{zz}.
\end{aligned}
```

The in-plane source samples the last combination, while the odd source samples the mixed components. Adding a multiple of the identity to the effective quadrupole leaves both fields unchanged because $`\mathbf Q\cdot\hat{\mathbf n}=0`$. The conversion applies once, when preparing the input tensors.

![Two charge centers, opposite dynamical corrections and a normal potential sampled above, below and on the mean plane.](assets/generated/quantum-sheet-dipoles.png)

**Figure 3. Normal dipoles and the height of an electronic orbital.** (a) Two sites at heights ±0.70 Å carry opposite unit charges in a 12 Å² cell. The arrow denotes displacement of the positive site. (b) The longitudinal and normal corrections act on normalized relative displacements for equal masses of one atomic mass unit. (c) The potential derivative changes sign between the two sites. Lines denote the dipole formula and markers denote direct contractions of the field tensors.

In the [two-site model](assets/scripts/measure_quantum.py), a wave vector along $`x`$ gives both sites the same in-plane phase. At $`Q=0.08`$ Å⁻¹ the normal correction is −1.1904 eV per atomic mass unit per squared ångström. The two potential derivatives are +0.4166 and −0.4166 eV/Å. Making both centers coplanar sets the sampled odd potential to zero while preserving the normal contribution to the dynamical matrix. This separation follows directly from the height factor in $`b^\perp_i`$.

### Electronic linewidth and thermal occupation

A large matrix element broadens an electronic level only when the energy difference and occupations admit scattering. Let $`\Delta`$ be the initial minus final electron energy and $`\Omega=\hbar\omega_\nu\gt 0`$ the phonon energy. With Bose occupation $`N`$, final-state Fermi occupation $`f`$ and a normalized Gaussian of standard deviation $`\sigma`$, the [half-width](../kernel/10_scattering/02_strain.py#L88) is

```math
\begin{aligned}
\Gamma_{n\mathbf k}&=\pi\sum_{\mathbf q,m,\nu}
w_{\mathbf q}|g_{mn\nu}|^2\,P_{mn\nu},\\
P_{mn\nu}&=(N+1-f)\delta_\sigma(\Delta-\Omega)\\
&\quad +(N+f)\delta_\sigma(\Delta+\Omega).
\end{aligned}
```

At zero temperature the emission term selects an empty final electronic state, while the second term describes the corresponding hole process. Computing electron and hole populations separately preserves exponentially small weights at low temperature. The [single-temperature setting](../kernel/10_scattering/06_scattering_plan.py#L100-L115) uses 300 K and a standard deviation of 0.025 eV by default. For a temperature series, each row can specify its own chemical potential to conserve the filling.

The [Eliashberg coupling](../kernel/10_scattering/02_strain.py#L165) samples both electronic levels at the Fermi surface using broadened delta functions. If $`A`$ is the resulting strength per mode divided by the initial density of states, the dimensionless coupling is

```math
\lambda=2\sum_{\mathbf q,\nu}w_{\mathbf q}
\frac{A_{\mathbf q\nu}}{\Omega_{\mathbf q\nu}} .
```

The [phonon sum](../kernel/10_scattering/07_scattering_matrix.py#L235-L237) uses supplied weights or a uniform mean. Convergence depends on both wave-vector meshes, the Gaussian width and the electronic energy range. A narrow window containing the initial band can still omit accessible final states.

## Evaluation on a wave-vector mesh

The [electronic window](../kernel/10_scattering/09_quantum_window.py#L3) retains the operators for one structure under a specified electrical boundary condition and a fixed set of parameters. Activate `band_hamiltonian` before constructing a window for electronic bands. Scattering calculations also require the `epc_socket` module and the constructor argument `epc=True`. A change of geometry or model parameters calls for a new window with the corresponding operators.

**Table 3. Operations on a single structure.** Electronic and phonon wave vectors use fractional reciprocal coordinates. Band and mode indices start at zero.

| Calculation | Method and inputs |
| --- | --- |
| Occupation | [fermi_level](../kernel/10_scattering/09_quantum_window.py#L116) uses a mesh, electron count and temperature |
| Selected states | [bands](../kernel/10_scattering/09_quantum_window.py#L160) selects indices or an energy interval |
| Repeated phonon calculations | [prepare_force_constants](../kernel/10_scattering/09_quantum_window.py#L197) reuses short-range force constants for the same geometry |
| Displacement response | [harmonic_response](../kernel/10_scattering/09_quantum_window.py#L228) evaluates force and harmonic energy at a specified q |
| Mode selection | [phonons](../kernel/10_scattering/09_quantum_window.py#L284) evaluates selected vibrational modes |
| Scattering | [couplings](../kernel/10_scattering/09_quantum_window.py#L448) yields squared magnitudes and optional complex amplitudes |
| Group velocity | [velocities](../kernel/10_scattering/09_quantum_window.py#L693) returns velocities in meters per second and velocity dyadics |
| Spectral width | [linewidths](../kernel/10_scattering/09_quantum_window.py#L716) integrates over final states and phonons for each temperature |
| Transport | [transport](../kernel/10_scattering/09_quantum_window.py#L750) integrates the velocity response with relaxation times |

The `sparse` solver factors a shifted matrix on the host to target an energy interval. The `krylov` solver folds the spectrum and uses matrix actions with iterative overlap solves. An eigenpair residual measures accuracy in the original generalized equation. The number of recovered states can be checked against a wider interval or a complete diagonalization on a smaller system.

A long phonon path reuses [real-space force constants](../kernel/14_quantum_training/02_lattice_models.py#L332) across many wave vectors. The harmonic response combines the curvature of the potential energy surface, a local internal-strain term and a polar field. Setting `batch.phonon_pes_only=True` suppresses the internal term. For displacement $`u`$ the harmonic energy is half the unweighted force-constant quadratic form, and its negative gradient gives the force.

Supplying [frequencies and modes](../kernel/10_scattering/06_scattering_plan.py#L177-L198) fixes the eigenvectors used to project the electronic vertex. Frequencies alone serve as labels and leave the eigenvectors to the model. At inference with `phonon_eval_mode="coupled_exact"` and no supplied modes, the [commensurate cell](../kernel/10_scattering/06_scattering_plan.py#L218-L230) gives the total dynamical matrix.

### A numerical example with a periodic chain

The following calculation uses the masses and wave vectors of a [two-atom chain](../tests/test_kernel_regression.py#L570) and evaluates its vibrations from the energy model. A separate two-point electronic quadrature fixes the chemical potential at fractional filling, independently of the points selected for scattering. Run the code in the directory containing the kernel and its regression tests.

```python
from runpy import run_path

import numpy as np
import torch
from E3_miu_GNN import QuantumWindowEngine

torch.set_default_dtype(torch.float64)
torch.manual_seed(7)
suite = run_path("tests/test_kernel_regression.py")
model, batch = suite["_epc_fixture"](rank=1, supplied=False)
window = QuantumWindowEngine(model.eval(), batch, engine="torch", epc=True, k_chunk=2)

mesh = np.array([[-0.25, 0., 0.], [0.25, 0., 0.]])
state = window.fermi_level(mesh, electron_count=2.7, temperature_k=[100., 300.])
np.testing.assert_allclose(state["electron_count"], 2.7, rtol=0., atol=1.e-10)

for tile in window.couplings(mode_chunk=1, q_chunk=1, amplitudes=True):
    strength = tile["g_mnnu_sq"]
    assert np.isfinite(strength).all() and np.min(strength) >= 0.
    print(tile["q_index"], tile["k_start"], tile["mode_indices"], strength.shape)
```

The complete [scattering tensor](INTERFACES.md#electronic-bands-phonons-and-scattering) `g_mnnu_sq` has units of eV² and axes for graph, electronic wave vector, phonon wave vector, final band, initial band and mode. Selecting one graph and one phonon wave vector leaves four axes in each tile, which retains complete degenerate groups even when `mode_chunk=1`. The metric `epc_g_mev` compares the square roots of the intensities in meV.

For degenerate states the observable is a sum of intensities over the entire subspace. The window averages squared matrix elements within each incoming, outgoing and vibrational multiplet before applying the zero-point variance of each mode. With `amplitudes=True`, `g_mnnu_ev` retains the complex amplitude in the chosen eigenbasis and its squared magnitude reproduces `g_mnnu_sq` for an isolated transition. At a degeneracy the integrated intensities agree after summation over the complete multiplets.

### Population lifetimes and transport

Transport calculations accept a prescribed lifetime or a half-width from an external source or from the scattering calculation. In the self-energy relaxation-time approximation, the magnitude of the imaginary self-energy $`\Gamma`$ fixes the population lifetime.

```math
\tau_{n\mathbf k}=\frac{\hbar}{2\Gamma_{n\mathbf k}} .
```

The factor of two converts the decay rate of an amplitude to the decay rate of its squared magnitude. The linewidth array runs over temperature, initial wave vector and initial band. At each temperature the chemical potential and electronic states must share the energy origin of the orbital Hamiltonian.

An irreducible electronic quadrature needs Cartesian star rotations to reconstruct the velocity dyadic, which transforms as a second-rank tensor. Each incoming state samples phonons throughout the zone. For a truncated electronic domain, `k_fraction` gives its share of the reciprocal measure and an external chemical potential fixes the filling. The integral then gives the contribution of that domain to zero-field transport.

## Settings and validation scales

The model sets orbital, spin and overlap conventions. The training objective assigns weights to observed quantities, while the scattering plan resolves defaults that depend on the selected modules.

The [orbital and vibrational settings](API.md#electronic-structure-and-electronphonon-interactions) determine the Hamiltonian basis, the optical integration mesh and the phonon calculation. With no shell specification, the model uses the first available sequence and falls back to `spd`. An unspecified hopping cutoff resolves to 7.5 Å. The comoving frame keeps the overlap contribution to a displacement derivative. The structure can supply a laboratory-frame convention for orbital translation.

**Table 4. Electronic frame, gradient schedule and scattering supervision.** The optical mesh and broadening follow the orbital calculation. Explicit labels control which derivatives contribute to a training step.

| Setting | Constructor default | Interpretation |
| --- | --- | --- |
| `optical_axis_policy`, `optical_pair_model` | `prior`, `none` | Energy-axis selection and explicit pair model |
| `optical_pair_span_ev` | `0.1` | Energy span of the attractive interaction in eV |
| `optical_frozen_frame`, `optical_microscopic_fields` | `False` | Archived electronic states and collective response |
| `enable_band_optical_grad` | `False` | Gradient propagation through the live electronic descriptors |
| `band_optical_warmup_epochs`, `band_optical_ramp_epochs` | `2`, `5` | [Delay and ramp](../kernel/13_training/01_configuration.py#L247-L248) for the gradient schedule |
| `band_optical_grad_scale`, `band_optical_grad_clip` | `0.25`, `5.0` | Maximum schedule factor and clipping threshold |
| `detach_l1_from_band_optics` | `True` | Detach the atomic representation on this gradient path |
| `epc_ad_mode` | `None` | Resolves to `head` |
| `epc_warmup_epochs`, `epc_q_samples`, `epc_anchor_interval` | `None` | [Socket controls](../kernel/05_response/06_response_sockets.py#L208-L213) specify one warm-up epoch, four q points and a 16-step interval |
| `w_band_hamiltonian`, `w_band_distillation` | `None` | Orbital and gap supervision |
| `w_epc`, `w_epc_gamma` | `None` | Electronic scattering and zone-center derivative supervision |
| `w_dynamical_matrix`, `w_phonon_trace` | `0.0` | Matrix and spectral-moment supervision |

The [validation scales](../kernel/13_training/01_configuration.py#L290) convert errors to dimensionless contributions to the selection score. Keeping them fixed preserves a common scale across epochs when the training weights adapt.

**Table 5. Characteristic errors for model selection.** Each scale applies to the corresponding observed target.

| Error | Scale |
| --- | ---: |
| `band_eigenvalues_ev` | 0.05 eV |
| `band_gap_ev`, `band_direct_gap_ev` | 0.10 eV |
| `hamiltonian_realspace_ev` | 0.02 eV |
| `overlap_realspace` | 0.02 |
| `epc_g_mev` | 5 meV |
| `electron_linewidth_mev` | 2 meV |
| `phonon_freq_mev` | 2 meV |
| `dynamical_relative` | 0.20 |

### Numerical checks and reference data

The [Cartesian derivative calculation](../tests/test_kernel_regression.py#L11195) evaluates independent finite differences of the dense Fourier sum in the position gauge. Translating the cell origin, moving a site to a neighboring image and shifting the potential in the overlap metric preserve the optical tensors.

The [force-constant calculation](../tests/test_kernel_regression.py#L4260) compares a Fourier sum with direct Hessian actions for a molecule, wire, sheet and bulk crystal. The [scattering calculation](../tests/test_kernel_regression.py#L5532-L5560) reconstructs a full tensor by assembling tiles of electronic states and phonon modes.

**Table 6. Numerical discrepancies in simulated systems.** The velocity calculation uses a two-site crystal and a Cartesian step of 0.002 Å⁻¹. A shift of 4 eV times the overlap matrix tests spectral invariance at 19 photon energies between 0 and 3.97 eV. The last two rows give maximum absolute component differences.

| Quantity | Comparison | Discrepancy |
| --- | --- | ---: |
| `v19_position_gauge_h` | Hamiltonian derivative in eV Å | 9.18 × 10⁻¹⁴ |
| `v19_position_gauge_s` | Overlap derivative in Å | 3.63 × 10⁻¹⁵ |
| `v20_energy_zero_rpa` | Relative change of the linear tensor | 5.61 × 10⁻¹⁵ |
| `v20_energy_zero_shg` | Relative change of the second-harmonic tensor | 7.19 × 10⁻¹⁵ |
| `ifc_bloch_3d` | Bulk dynamical matrix in eV per atomic mass unit per squared ångström | 2.84 × 10⁻¹⁴ |
| `v12_window_epc` | Squared scattering magnitude in eV² | 1.38 × 10⁻¹³ |

The [analytical calculations](assets/scripts/measure_quantum.py) produce the chain and dipole figures, while the [numerical suite](../tests/test_kernel_regression.py) records the discrepancies and acceptance thresholds by name.

```bash
python3 docs/assets/scripts/measure_quantum.py --out-dir build/quantum
python3 E3_miu_GNN.py self-test --data-pipeline --seed 7 --output build/quantum/regression.json
```

The [electronic archive](DATASETS.md#electronic-bands-and-electronphonon-coupling) fixes a common orbital frame, overlap convention, reciprocal mesh and set of ionic masses. Band energies constrain the dispersion, but distinct orbital models can reproduce that dispersion with different transition amplitudes. Position matrices and displacement derivatives distinguish these models through the intensities of optical and vibrational transitions.
