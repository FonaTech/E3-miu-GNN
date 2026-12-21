# Electronic bands, optical transitions and electron–phonon scattering

**Yufeng Zhan and Guohua Hu**

Stretching a bond changes the hopping of an electron between two sites and the restoring force on each nucleus. The first change contributes to the transition amplitude for an electron that scatters from the moving lattice. The second determines which combinations of displacements constitute a vibration and how much energy the electron can exchange with it.

The [E(3)-equivariant backbone](WHY_E3_MIU_GNN.md) supplies both calculations with the same atomic environments. The band Hamiltonian acts on electronic orbitals, while the total energy supplies both the forces and their displacement derivatives. Figure 1 follows the same path through reciprocal space for an electron and a lattice vibration. These two operators meet in the electron–phonon matrix element. Its phase depends on the electronic and vibrational eigenvectors, whereas its squared magnitude for an isolated transition survives arbitrary changes of their phases.

![Bond orbitals supply the upper electronic path and a supercell calculation supplies vibrational modes along the lower path.](assets/proposal/quantum-band-epc-supercell.png)

*Figure 1. Electronic and vibrational states along a common reciprocal path.* The upper row follows a bond into the Hamiltonian and overlap matrices. The gold arrow marks a direct transition on a path from the zone center through an edge midpoint and a corner. Optical weight requires integration over the full zone. The lower row shows opposite sublattice displacements, an acoustic branch in green and an optical branch in coral. Both paths enter the scattering amplitude at the right, where mobile carriers screen the field of a polar displacement.

## From bond geometry to electronic states

The [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) connects orbital α on atom i in a reference cell to orbital β on atom j in cell n. Each row of the lattice matrix A is a direct lattice vector. For atomic positions τ defined inside the reference cell, each hopping integral depends on the full displacement between orbital centers.

```math
\mathbf d_{ij}(\mathbf n)
=\mathbf n A+\boldsymbol{\tau}_j-\boldsymbol{\tau}_i .
```

The integer vector n has zero components along nonperiodic directions. A molecule has only the reference cell, while a wire can have many images of the same atom along its axis. Hopping to these translated images generates a dispersive band even for a primitive cell containing a single atom.

The `band_hamiltonian` socket reads the final site and directed bond features in the response stage of Socket-v6. Each site contributes an on-site block. Each bond inside the [hopping radius](../kernel/04_geometry/02_state.py#L279) contributes a block to the intersite Hamiltonian H and, in a nonorthogonal basis, to the overlap S. The hopping radius and the cutoff of a message-passing layer control different neighborhoods.

### Angular momentum and the orbital frame

A rotation of a structure mixes the orbitals within each shell. An electronic eigenvalue remains invariant under rotation because the orbital basis and its matrix elements transform together. For a spatial operation R, let Uᵢ be its representation on the orbitals of site i, with inversion parity fixed by the shell. Each block X of either H or S transforms as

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

The rank L determines the rotation law of a coefficient and p determines its inversion parity. An s–p block carries a polar vector. The antisymmetric part of a p–p block carries an axial vector, while the symmetric part separates into a trace and a traceless quadrupole. Both sites can also carry d shells, whose product extends to rank four. The [orbital readout](../kernel/06_orbitals/01_angular_couplings.py#L350) constructs higher angular factors using the bond direction and the available feature channels.

Figure 1 illustrates the sensitivity of a p–p bond to the orientation of its two lobes. Tilting a pair away from head-on alignment changes the relative weight of the longitudinal and transverse orbital channels. The [shell sequence](../kernel/06_orbitals/01_angular_couplings.py#L18) fixes the meaning of every matrix entry. The default `spd` basis contains nine real functions per site before spin expansion. The p functions follow the order y, z, x. The d functions follow the order xy, yz, 3z² − r², xz, x² − y² in an orthonormal tensor basis. An additional s shell in `spds*` supplies a distinct radial channel. A reference with a different ordering needs the same change of basis for every Hamiltonian, overlap and position block.

The [reverse-edge construction](../kernel/06_orbitals/02_hopping.py#L531) pairs directed bonds before the Fourier transform. Reversing a bond exchanges the two sites, transposes the orbital indices and changes the sign of the lattice translation. The resulting identities guarantee Hermiticity at every wave vector.

```math
\begin{aligned}
H_{ij}(\mathbf n)&=H_{ji}^{\dagger}(-\mathbf n),\\
S_{ij}(\mathbf n)&=S_{ji}^{\dagger}(-\mathbf n).
\end{aligned}
```

With `enable_soc=True`, each orbital carries two interleaved spinor components. The [spinor construction](../kernel/06_orbitals/01_angular_couplings.py#L418) uses Pauli matrices σ, an exchange contribution M and a spin–orbit contribution Aₛ. In the real orbital basis these terms enter as

```math
\begin{aligned}
H_{\mathrm{spin}}&=H_0\otimes I_2+
  \sum_a (M_a+i A_{s,a})\otimes\sigma_a,\\
S_{\mathrm{spin}}&=S_0\otimes I_2 .
\end{aligned}
```

Time reversal changes the sign of both i and the spin matrices. The spin–orbit term thus survives reversal, while the exchange contribution requires reversal of the magnetic moments. These matrix elements act on electronic spinors. The magnetic interactions in the [energy model](PHYSICS.md) determine the energy of a configuration of local moments.

### Bloch phases and occupied states

The code stores the electronic wave vector k and phonon wave vector q in fractional reciprocal coordinates. The [Bloch transform](../kernel/06_orbitals/03_bloch_frames.py#L262) pairs k with integer lattice translations in the cell gauge. A shift by a reciprocal lattice vector leaves every phase unchanged.

```math
\begin{aligned}
H(\mathbf k)&=\sum_{\mathbf n} H(\mathbf n)
e^{2\pi i\mathbf k\cdot\mathbf n},\\
S(\mathbf k)&=\sum_{\mathbf n} S(\mathbf n)
e^{2\pi i\mathbf k\cdot\mathbf n}.
\end{aligned}
```

The inner product of two orbital coefficient vectors includes S. Requiring the Rayleigh quotient to be stationary for vectors of unit norm in this metric gives the generalized eigenproblem

```math
H(\mathbf k) C_n=\varepsilon_n S(\mathbf k) C_n,
\qquad C^\dagger S(\mathbf k) C=I .
```

The option `orthogonal_wannier=True` sets the metric to the identity. For learned nonorthogonal blocks the [on-site metric](../kernel/06_orbitals/02_hopping.py#L540) is the identity plus a bounded positive semidefinite update. The [hopping rescaling](../kernel/06_orbitals/03_bloch_frames.py#L349) bounds each row sum of off-site block norms by 0.85 after including all periodic self-images. The on-site update has norm at most five. The triangle inequality then gives the following bounds for the learned metric over the entire zone.

```math
0.15\, I \preceq S(\mathbf k) \preceq 6.85\, I .
```

The [Cholesky reduction](../kernel/06_orbitals/03_bloch_frames.py#L599) factors the positive overlap at each wave vector into a lower triangular matrix L and its adjoint. Solving an ordinary Hermitian problem in this frame gives coefficients in the original orbital basis by triangular substitution.

```math
S=LL^\dagger,\qquad
(L^{-1}HL^{-\dagger})Y=Y\varepsilon,\qquad
C=L^{-\dagger}Y .
```

The gold arrow at the zone corner in Figure 1 joins two levels at the same k. It measures a vertical transition on the plotted path. The [chemical potential](../kernel/10_scattering/09_quantum_window.py#L121) depends on the number of states throughout the Brillouin zone. For normalized quadrature weights w, spin multiplicity g and Fermi–Dirac occupations f at positive temperature T, it solves

```math
\begin{aligned}
N_e&=g\sum_{\mathbf k,n}w_{\mathbf k}
f_T(\varepsilon_{n\mathbf k}-\mu),\\
f_T(x)&=\frac{1}{1+\exp[x/(k_{\mathrm B}T)]}.
\end{aligned}
```

The electron count per cell includes only orbitals present in the model, with frozen cores excluded. The default multiplicity is two for spin-degenerate scalar bands and one for spinors. A scalar calculation for a single spin sector uses `spin_weight=1`. The solver also returns the change in electron count per unit change of the chemical potential at each temperature.

### A chain with overlapping orbitals

Consider a model chain with one orbital per cell, zero on-site energy, nearest-neighbor hopping −1 eV and overlap 0.10 between neighboring orbitals. The Fourier contributions from opposite images sum to a cosine. In units of electronvolts the resulting dispersion is

```math
\varepsilon(k)=\frac{-2\cos(2\pi k)}{1+0.20\cos(2\pi k)} .
```

At the zone center, quarter point and zone edge, the corresponding energies are −5/3, 0 and 5/2 eV. Overlap raises the antibonding edge more than it raises the bonding edge. Adding a constant electrostatic potential Δ requires adding ΔS to H, including the off-site overlap blocks. This shifts every level by Δ. Adding Δ only to the on-site energy would divide the shift by the k-dependent overlap and change the bandwidth.

### Reference operators and band gaps

Electronic-structure calculations can supply signed real-space blocks in a common localized orbital basis. A sharp truncation of a long hopping tail changes the value and derivatives of the Bloch sum near the zone center. The [restriction step](../kernel/09_hamiltonian/03_band_socket.py#L9) tapers the reference Hamiltonian or position blocks to the model radius while preserving low-order Bloch moments in a fixed orthonormal frame. In the Taylor expansion around the zone center, each moment multiplies the corresponding power of the reciprocal displacement.

The optional [projected operator fit](../kernel/09_hamiltonian/03_band_socket.py#L18) uses the electronic training split with the same radial shell order as the model. It supports axial and multipole fits in a spinless orthonormal basis. A spinor or nonorthogonal model uses the generalized Bloch problem directly.

For fixed band indices v and c on opposite sides of a filling, the fundamental and direct gaps involve different extrema. In the insulating case they obey

```math
\begin{aligned}
E_{\mathrm g}&=\min_{\mathbf k}\varepsilon_{c\mathbf k}
                 -\max_{\mathbf k}\varepsilon_{v\mathbf k},\\
E_{\mathrm d}&=\min_{\mathbf k}
  (\varepsilon_{c\mathbf k}-\varepsilon_{v\mathbf k})
  \ge E_{\mathrm g}.
\end{aligned}
```

Restricting the mesh can only increase the minimum and decrease the maximum used in the first expression. It can miss an indirect overlap altogether. The [distillation loss](../kernel/09_hamiltonian/03_band_socket.py#L34) treats the observed gaps as upper bounds on their full-zone values when `upper_bound` is set. A smaller predicted gap then incurs no penalty, and the metal probability may exceed the value inferred from the path.

During each distillation step the band solver supplies fixed targets for the [electronic prior](OPTICAL_RESPONSE.md#transition-energies-and-electronic-character) without receiving a gradient through those targets. The loss weights `fundamental_gap_pos_ev` by the insulating probability and supervises `direct_gap_ev` even when the material is metallic. A Bernoulli relative entropy compares probabilities derived from `zero_gap_logit`. These separate contributions allow the prior to predict finite vertical interband thresholds for a metal with partially occupied bands.

### Energy errors and mixing of eigenstates

Two matrices can have identical eigenvalues and different dipole matrix elements. A rotation that mixes a bright orbital with a dark orbital changes their oscillator strengths even if each energy remains fixed. An archive with electronic eigenvectors can distinguish these cases.

For a fixed K-dimensional orbital subspace, the auxiliary [`WavefunctionHamiltonianHead`](../kernel/11_energy/07_magnetism.py#L136) predicts the K(K + 1)/2 independent entries of a real symmetric matrix. A [fixed expansion](../kernel/11_energy/07_magnetism.py#L175) fills the lower triangle and copies each off-diagonal value to its transposed position. The input consists of pooled scalar features, so the reference orbitals must co-rotate with the structure or occupy a common canonical frame. The orbital objective changes shared features through training. The [spin Hamiltonian](../kernel/11_energy/07_magnetism.py#L19) supplies exchange and anisotropy to the total energy, while the auxiliary orbital matrix contributes no energy, force or stress term.

For checkpoints with this auxiliary matrix, the [configuration](../kernel/03_backbone/01_configuration.py#L170) accepts `legacy_wf_head=True` or the earlier option `enable_waloss=True`. The parameter `waloss_dim` specifies the dimension K of the aligned subspace. The [current band model](../kernel/11_energy/08_field_model.py#L26) instead learns orbital blocks with an explicit transformation law for each pair of shells.

Let U contain the orthonormal reference eigenvectors as columns and let R denote the operator error in this frame. For a Hermitian perturbation, Weyl's bound controls ordered eigenvalue shifts by the spectral norm of the error.

```math
\begin{aligned}
R&=U^\dagger(\widehat H-H_{\mathrm{ref}})U,\\
\max_i|\widehat\varepsilon_i-\varepsilon_i|
&\le \|R\|_2\le \|R\|_{\mathrm F}.
\end{aligned}
```

A common residual of magnitude δ on every entry of a K × K matrix gives a Frobenius norm of Kδ. For a dense error matrix, doubling the basis size doubles this bound at fixed error per entry.

For isolated levels, first-order perturbation theory resolves the same error into a diagonal energy shift and a rotation of the eigenvectors. In a phase convention with no component along the original state, these changes are

```math
\delta\varepsilon_i=R_{ii},\qquad
\delta u_i=\sum_{j\ne i}u_j
\frac{R_{ji}}{\varepsilon_i-\varepsilon_j}.
```

An off-diagonal error small on the scale of the bandwidth can produce appreciable mixing near a degeneracy. The [wavefunction alignment loss](../kernel/02_archives/08_reductions.py#L114) (WALoss) evaluates both components with the fixed U. It requires only matrix products with the supplied reference vectors during differentiation. The graph weight m is the smaller of the two [confidence weights](../kernel/13_training/02_losses.py#L696) for `orbital_hamiltonian` and `orbital_eigenvectors`. Over the observed graphs, the separate energy and mixing losses are

```math
\begin{aligned}
\mathcal L_{\mathrm d}&=
\frac{\sum_g m_g\sum_i|R_{g,ii}|^2}{K\sum_g m_g},\\
\mathcal L_{\mathrm o}&=
\frac{\sum_g m_g\sum_{i\lt j}|R_{g,ij}|^2}
{[K(K-1)/2]\sum_g m_g},\\
\mathcal L_{\mathrm{WA}}&=
\lambda_{\mathrm d}\mathcal L_{\mathrm d}
+\lambda_{\mathrm o}\mathcal L_{\mathrm o}.
\end{aligned}
```

Restricting the mixing term to the strict upper triangle counts each Hermitian pair once and gives zero for a single orbital. Separate [normalizations](../kernel/02_archives/08_reductions.py#L312) keep the number of mixing entries from setting their relative importance as K increases. The [training defaults](../kernel/13_training/01_configuration.py#L65) set both internal weights to one. In Response or Joint training, `w_waloss` multiplies their combined contribution and defaults to zero.

A common change of orbital coordinates for the two Hamiltonians and the reference eigenvectors leaves R unchanged. Rephasing the reference eigenvectors also preserves each squared residual. An arbitrary rotation within a degenerate eigenspace can, however, redistribute error between the diagonal and mixing terms.

An aligned dataset fixes the orbital order, energy zero, spin sector, wave vector and electronic-structure method across samples. The [paired matrix checks](DATASETS.md#optional-wavefunction-alignment) verify that the reference eigenvectors are orthonormal and diagonalize the supplied Hamiltonian. The public Neo collections omit this pair. When splittings remain unresolved, the physically meaningful object is the subspace spanned by the degenerate states.

The [band objective](../kernel/14_quantum_training/08_dispersion.py#L1062) uses reference eigenvectors at each k in a variable orbital space. It groups neighboring reference levels separated by less than 0.0001 eV and assigns their mean energy to each cluster. Write Cₐ for the supplied columns in cluster a, dₐ for their count and Eₐ for the cluster mean. The [block residual](../kernel/06_orbitals/05_populations.py#L985) takes the form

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

A rotation within either cluster acts by a unitary matrix on one side of the residual. Its Frobenius norm survives both rotations, including those at an exact degeneracy. The objective applies a Huber loss to each block magnitude and divides the result by the number of observed levels at that k. When a Fermi level is available, diagonal blocks within 3 eV of it receive double weight.

## Optical transitions in the orbital basis

A photon with negligible crystal momentum drives a vertical transition between states at the same k. The energy difference fixes its position in the absorption spectrum. The position matrix element fixes its strength for each polarization. A change of eigenvector phase changes the transition amplitude and cancels between the two factors in its intensity.

### Position, metric and velocity

In the cell gauge, the Bloch phase contains only the lattice translation. The physical separation of the orbital centers also includes the difference of their positions within the cell. Differentiating in the position gauge and transforming back gives the [matrix derivatives](../kernel/07_transitions/01_band_edges.py#L339) below. Write Pₙ for the cell phase and d for the full displacement of a given block.

```math
\begin{aligned}
P_{\mathbf n}&=e^{2\pi i\mathbf k\cdot\mathbf n},\\
X_a&=\sum_{\mathbf n} i d_a P_{\mathbf n} X(\mathbf n),\\
X_{ab}&=-\sum_{\mathbf n} d_a d_b P_{\mathbf n} X(\mathbf n).
\end{aligned}
```

The derivative coordinates are Cartesian wave vectors in inverse ångströms. Reassigning an atom to a neighboring cell changes the integer translation and the basis offset in opposite directions, leaving their sum d fixed. Omitting the basis offset would give zero velocity for every intracell hopping in a molecular crystal with decoupled cells.

The metric changes with k in a nonorthogonal basis. Differentiating the normalization gives the Hermitian part of the basis connection, while the residual position matrix describes additional dipoles. With V equal to ℏ times the velocity and B the residual position matrix in the eigenframe, the [covariant velocity](../kernel/07_transitions/01_band_edges.py#L598) is

```math
\begin{aligned}
V^a_{mn}={}&C_m^\dagger H_a C_n
-\tfrac12(\varepsilon_m+\varepsilon_n)C_m^\dagger S_a C_n\\
&+i(\varepsilon_m-\varepsilon_n)B^a_{mn}.
\end{aligned}
```

The diagonal element reduces to the derivative of an isolated eigenvalue. With H in electronvolts, V has units of eV Å. Shifting the energy origin by Δ adds ΔSₐ to the Hamiltonian derivative and Δ to the mean energy. The terms cancel exactly, leaving the optical velocity unchanged.

For a vertical transition from an occupied level v to an empty level c, write T for the positive gap. The [interband position matrix element](../kernel/07_transitions/01_band_edges.py#L636) in this convention is

```math
T_{cv}=\varepsilon_c-\varepsilon_v,\qquad
r^a_{cv}=-i V^a_{cv}/T_{cv}.
```

The [operator interface](../kernel/08_screening/06_baseline.py#L54) accepts H and optional S arrays of shape `(k, 10, orbitals, orbitals, 2)`. The derivative order is `value, x, y, z, xx, xy, xz, yy, yz, zz`, with real and imaginary parts on the last axis. The same call returns the energies, velocities, covariant velocity derivatives and curvature in a common eigenframe. The order of the two derivative indices carries physical information whenever the basis connection has nonzero curvature.

An explicit position term requires both the connection and its derivative in the same gauge as H and S. In the orbital-center gauge it contains the dipole left over after the centers have been included in d. The [connection correction](../kernel/07_transitions/01_band_edges.py#L439) then enters both V and its covariant derivative. In a finite molecule, [from_position_matrices](../kernel/08_screening/06_baseline.py#L139) can use the three complete atomic-orbital position matrices directly.

### Independent-particle and nonlinear response

The [`BandOpticalBaselineSolver`](../kernel/08_screening/06_baseline.py#L3) computes the optical response from the energies and transition dipoles of the same orbital Hamiltonian. For the reciprocal interband response of an insulator, its [Kubo–Greenwood sum](../kernel/07_transitions/02_transition_sums.py#L859) pairs each positive-energy transition with its negative-frequency partner. Write z for the complex photon energy, g for the spin multiplicity and kₑ for the Coulomb coefficient in eV Å. In the polarizability-volume convention the independent-particle result per cell is

```math
\begin{aligned}
P^{ab}_{cv}&=\mathrm{Re}\big[(r^a_{cv})^*r^b_{cv}\big],\\
\alpha_{ab}(z)&=k_e g\sum_{\mathbf k,cv}
w_{\mathbf k} P^{ab}_{cv}\frac{2T_{cv}}{T_{cv}^2-z^2}.
\end{aligned}
```

At zero photon energy and zero damping, a fixed dipole contributes inversely with its transition energy. A change in that dipole can offset the effect of the gap entirely. The [static solver](../kernel/08_screening/06_baseline.py#L149) evaluates this limit for an isolated occupied manifold. In a metal, the [integration routine](../kernel/08_screening/06_baseline.py#L417) includes occupation differences for interband transitions and accumulates a separate plasma term in periodic systems.

The [Aversa–Sipe length gauge](https://doi.org/10.1103/PhysRevB.52.14636) describes second-harmonic generation through the change of the optical transition under the driving field. The implementation evaluates this change in the space of maps from occupied to empty states. For any such map X, define the velocity action along b by

```math
\mathcal V_b X=V_{b,cc}X-XV_{b,vv}.
```

Here cc and vv denote the entire empty and occupied blocks. With Pⱼ equal to the interband block of Vⱼ divided elementwise by T, the [length-gauge derivative](../kernel/07_transitions/01_band_edges.py#L628) becomes

```math
(iD_b r_j)_{cv}
=\frac{(D_b V_j)_{cv}
 -(\mathcal V_b P_j)_{cv}-(\mathcal V_j P_b)_{cv}}{T_{cv}} .
```

The denominators span the gap between occupied and empty states. Degeneracies within either manifold cause no division by an internal splitting. The [second-harmonic calculation](../kernel/08_screening/06_baseline.py#L127) combines the placements of the derivative among the outgoing and incident fields, then symmetrizes the incident indices. Its periodic Ward quadrature requires a complete reciprocal torus or representative integration including both time-reversed partners. The solver reports `shg_valid` according to the separation of the occupied manifold.

### Electronic input to the optical kernel

The electronic representations in Table 1 differ in how much information they retain about individual optical transitions. For example, folding a primitive crystal into a larger cell places many states at the same reduced wave vector. Transitions between different primitive momentum sectors then appear in a simple count, even when their current matrix elements vanish. Their oscillator weight distinguishes the bright transitions from the folded dark pairs.

| Representation | Information carried into the spectrum |
| --- | --- |
| [FrozenOpticalTransitions](../kernel/07_transitions/06_frozen_transitions.py#L4) | Stored energies and transition weights for repeated evaluations on photon grids |
| [ElectronHoleTransitions](../kernel/08_screening/03_electron_hole_pairs.py#L205) | Active occupied–empty pairs and optical weights for the [pair Hamiltonian](OPTICAL_RESPONSE.md#a-hamiltonian-for-an-electron-and-a-hole) |
| [CollectiveOpticalResidues](../kernel/07_transitions/03_collective_residues.py#L4) | Poles and residues after screening in a reciprocal insulating reference |
| [BandInlineContext](../kernel/07_transitions/01_band_edges.py#L9) | Site populations, transition counts and bright transition weights from the current eigensystem |

*Table 1. Electronic representations used in the optical response.* Each row identifies the physical information available to the frequency-dependent calculation.

For `optical_band_inline=True`, the site populations follow from the [symmetric Löwdin transformation](../kernel/07_transitions/01_band_edges.py#L31). The vector S¹ᐟ²Cₙ has ordinary Euclidean norm one, so summing its squared amplitudes over a site's orbitals preserves the total population. The implementation applies ten coupled Newton–Schulz steps to the scaled metric S/4. This polynomial evaluation remains regular when the metric has coincident eigenvalues.

The [gradient schedule](../kernel/08_screening/07_coupling_modes.py#L636) controls how strongly optical data update the band model through these descriptors. With `enable_band_optical_grad` enabled, a cosine ramp follows the warm-up period. Separate settings control its final scale, gradient clipping and propagation to the shared atomic representation.

A [frozen electronic frame](../kernel/08_screening/06_baseline.py#L10) supports calibration of the electronic energy axis and a finite window of interacting pairs. The [collective modes](../kernel/07_transitions/03_collective_residues.py#L25) already incorporate the selected microscopic interaction, so this route disables further dipole screening. A projected basis must span both photon energies of the second-harmonic process. A calculation driven at 2 eV therefore needs a collective window reaching at least 4 eV.

A live calculation can refine the integration mesh or use [positive cubature weights](../kernel/14_quantum_training/07_integration.py#L455). Narrowing a resonance increases the sampling density needed to resolve transitions close to its peak. The [mesh audit](../kernel/14_quantum_training/07_integration.py#L4) compares complex tensors on successive quadratures at the requested observation width. The [optical kernel](../kernel/05_response/04_optical_kernel.py#L387) combines the extensive cell terms before reducing them by the appropriate length, area or volume. A sheet retains its full tensor of polarizabilities per area when the vacuum spacing changes.

### Collective modes of the transition density

A local field can mix two transitions even when their dipoles point in different directions. In a molecule the mixing depends on the Coulomb interaction between the transition densities. A narrow gap alone contains no information about this interaction.

In a [real, orthonormal orbital frame](../kernel/07_transitions/03_collective_residues.py#L110), let Δ collect the positive excitation energies on its diagonal. The components x and y of the transition density are the half-sum and half-difference of its forward and backward amplitudes. For spin multiplicity g, a direct Hartree kernel K and an optical drive d, their linearized Liouville equations read

```math
\begin{aligned}
z x&=T y,\qquad z y=C x+d,\\
T&=\Delta,\qquad C=\Delta+2gK .
\end{aligned}
```

Eliminating y gives a squared-energy eigenproblem that includes the response at both signs of the frequency. When the current sector also responds, T acquires the corresponding Hessian correction. For a positive current metric, the [Cholesky factorization](../kernel/07_transitions/03_collective_residues.py#L246) gives a symmetric operator in the transformed density coordinates.

```math
\begin{aligned}
T&=R R^{\mathsf T},\qquad x=R u ,\\
R^{\mathsf T} C R\,u_\lambda&=\Omega_\lambda^2 u_\lambda,\\
R^{\mathsf T} C R\big|_{T=\Delta}
&=\Delta^2+2g\Delta^{1/2}K\Delta^{1/2}.
\end{aligned}
```

Consider a single transition at 2 eV with spin multiplicity two and no current correction. A direct matrix element of 0.25 eV raises the pole to √6 eV. Its [energy-weighted residue](../kernel/07_transitions/03_collective_residues.py#L300) stays constant, so the static polarizability falls to two thirds of its original value. The [two-pole calculation](OPTICAL_RESPONSE.md#a-two-pole-calculation) shows how this link between spectral shifts and static response persists when the excitations mix.

In a periodic solid the [Bloch construction](../kernel/07_transitions/03_collective_residues.py#L368) uses an orthonormal Wannier frame on a full, odd, zone-centered tensor mesh. The position operator combines a reciprocal derivative with the intracell connection. Differentiating operators avoids phase jumps of individual eigenvectors across the mesh. Increasing the projection order and refining the mesh test distinct errors in the reduced spectrum.

A nonlinear calculation uses the same induced fields on the outgoing and both incoming legs. An adiabatic energy functional also supplies its third derivative at the same stationary density. When one excitation has twice the energy of another, two resonant denominators coincide. The [partial-fraction expansion](../kernel/07_transitions/02_transition_sums.py#L1069) takes the repeated-pole limit in squared energy to keep the combined residue finite.

## From force constants to lattice vibrations

An electronic perturbation couples to a particular pattern of ionic motion. To identify that pattern, displace atom b in cell n and differentiate the force on atom a in the reference cell. The resulting force constant has the opposite sign to the force derivative.

```math
\Phi_{0a\alpha,\mathbf n b\beta}
=-\frac{\partial F_{0a\alpha}}{\partial u_{\mathbf n b\beta}}
=\frac{\partial^2 E}
{\partial u_{0a\alpha}\,\partial u_{\mathbf n b\beta}} .
```

The indices α and β label Cartesian displacement directions. Equality of mixed derivatives gives reciprocity upon exchanging the two sites and reversing the lattice translation. Translation invariance imposes the acoustic sum rule, which removes the restoring force for a rigid shift of the entire lattice.

```math
\Phi_{0a\alpha,\mathbf n b\beta}
=\Phi_{0b\beta,-\mathbf n a\alpha},\qquad
\sum_{\mathbf n,b}\Phi_{0a\alpha,\mathbf n b\beta}=0 .
```

In the harmonic equations of motion, a displacement of wave vector q acquires a phase from each translated cell. Rescaling the amplitude by the square root of the site mass converts the force equation into a Hermitian eigenproblem.

```math
\begin{aligned}
D_{a\alpha,b\beta}(\mathbf q)
&=\sum_{\mathbf n}
\frac{\Phi_{0a\alpha,\mathbf n b\beta}}{\sqrt{m_a m_b}}\,
e^{2\pi i\mathbf q\cdot\mathbf n},\\
D(\mathbf q)e_\nu&=\omega_\nu^2 e_\nu .
\end{aligned}
```

The green branch in Figure 1 returns to zero at both ends of the closed path. The coral optical branch retains a finite frequency because its opposite sublattice displacements stretch the bonds even at the zone center. The dynamical matrix uses eV per atomic mass unit per squared ångström. In consistent physical units, a positive eigenvalue gives a vibrational energy ℏω. A negative eigenvalue indicates an unstable harmonic direction, which the [frequency output](../kernel/10_scattering/06_scattering_plan.py#L370) records as a negative signed energy. At the zone center the three rigid translations have eigenvector components proportional to the square roots of the masses.

Return to the model chain and let each longitudinal bond have spring constant K. The diagonal force constant equals twice the spring constant, while each neighboring bond contributes −K. For a common atomic mass M the Fourier sum is

```math
D(q)=\frac{2K}{M}[1-\cos(2\pi q)]
    =\frac{4K}{M}\sin^2(\pi q).
```

At fractional coordinates 0, ¼ and ½ the eigenvalues in units of K/M are 0, 2 and 4. The acoustic mode begins linearly in the magnitude of q because the squared frequency begins quadratically. The electronic dispersion of the same chain depends on hopping and overlap, while the sound velocity depends on the curvature of the total energy.

### Short-range and coupled derivatives

The [`ExactADSupercellEngine`](../kernel/09_hamiltonian/06_differentiation.py#L3) expands the local environments needed for the site energies of a central cell. Let B map a primitive mass-weighted vector x to the displacement of every image in this environment. The [dynamical action](../kernel/09_hamiltonian/06_differentiation.py#L327) differentiates the central energy along this displacement and folds the result back into the primitive cell.

```math
\begin{aligned}
(Bx)_{\mathbf n a\alpha}
&=e^{2\pi i\mathbf q\cdot\mathbf n}
  x_{a\alpha}/\sqrt{m_a},\\
D_{\mathrm{short}}(\mathbf q)x
&=B^\dagger \nabla_u^2 E_{\mathrm{central}}\,Bx .
\end{aligned}
```

The adjoint phase assigns forces on translated images to the correct primitive sites. Counting the energy of every atom in the expanded environment would count some interactions several times and include sites with incomplete neighborhoods. Both contractions are available without storing the full supercell Hessian.

The [partial mode solver](../kernel/09_hamiltonian/06_differentiation.py#L356) uses block Lanczos iteration with thick restarts to select the lowest signed eigenvalues. It projects out the translations at the zone center unless `include_translations=True`. A degenerate group crossing the requested mode count is returned in full. The [stability probe](../kernel/09_hamiltonian/06_differentiation.py#L488) reports a Ritz vector and its residual in the sampled space. A converged negative eigenvalue identifies a downhill displacement at the selected q.

The [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) calculation takes the Hessian of the active total energy in a commensurate periodic cell. Electrostatics, polarization, dispersion and spin contribute according to the chosen energy terms. Their response to atomic displacement can change the curvature even at a stationary electronic state.

For example, let x parametrize the charge variations with zero total charge, and suppose the charges minimize a stable local energy E(u,x). Differentiating the stationarity condition under an ionic displacement gives the relaxed curvature

```math
\begin{aligned}
E_{xx}\frac{\partial x^*}{\partial u}&=-E_{xu},\\
K_{\mathrm{rel}}&=E_{uu}-E_{ux}E_{xx}^{-1}E_{xu}.
\end{aligned}
```

The inverse acts on the charge-conserving subspace. The correction is positive semidefinite before subtraction, so allowing charge to redistribute can soften a vibrational mode. A charge model evaluated with a finite update sequence contributes the derivatives of that sequence to the full Hessian.

A [commensurate supercell](../kernel/09_hamiltonian/04_supercells.py#L615) repeats the displacement exactly. For q = (½, ½, ½), translated cells fall into two classes according to whether the sum of their indices is even or odd. A cell of index two suffices for this phase pattern. The `repeats` argument can enforce the larger diagonal box used in a finite-displacement calculation. A comparison then uses the same supercell, total charge, energy terms and electrostatic boundary.

### Longitudinal modes at the zone center

In a polar bulk insulator, a longitudinal displacement creates a macroscopic electric field. The [longitudinal correction](../kernel/09_hamiltonian/05_force_constants.py#L127) adds its restoring force to the short-circuit dynamical matrix. Let n be the unit Cartesian propagation direction, V the volume and ε∞ the electronic dielectric tensor. Center the Born tensors Z by subtracting their site average.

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

This outer product raises the curvature only along displacements that induce longitudinal polarization. The site average makes a rigid translation orthogonal to f. The [direction argument](../kernel/09_hamiltonian/05_force_constants.py#L225) selects this limit at exactly q = 0 in three periodic dimensions. The routine accepts both Born charges and dielectric tensor together, or evaluates them internally at zero applied field. At finite q the coupled energy already contains the field contribution.

The same internal relaxation enters [elasticity](../kernel/09_hamiltonian/05_force_constants.py#L276). The clamped coefficient is the Green-strain Hessian divided by the reference periodic measure. For relaxed ions the Schur complement eliminates the internal displacements after removal of rigid translations. The calculation requires a stationary structure with stable internal modes. In a sheet the reference measure is the area, so the stiffness remains independent of the vacuum spacing.

### What the vibrational labels constrain

A reference dynamical matrix specifies the action on every displacement. The [matrix loss](../kernel/14_quantum_training/04_phonon_losses.py#L3) compares the short-range operator with that reference, optionally on randomly chosen sign vectors. For the difference A between two matrices and independent components of x equal to ±1 with equal probability,

```math
\mathbb E[xx^{\mathsf T}]=I,\qquad
\mathbb E\|Ax\|^2=\mathrm{Tr}(A^\dagger A).
```

The probe expectation explains how a small set of displacement patterns samples the full matrix error. The setting `dynamical_probes` controls the number of directions, while `dynamical_sample_fraction` controls the share of eligible structures used at a step.

A complete list of frequencies fixes spectral moments but leaves the eigenvectors undetermined. For a stable crystal the trace equals the sum of squared frequencies. The [spectral objective](../kernel/14_quantum_training/03_moments.py#L814) uses the trace, the spread of the eigenvalues and bounds on the polar contribution. In [bounded memory](../kernel/14_quantum_training/03_moments.py#L738) it accumulates the trace exactly over column blocks. When the dense matrix is available it also compares ordered spectral bounds. The [equilibrium penalties](../kernel/14_quantum_training/04_phonon_losses.py#L92) constrain forces on relaxed sites and virials in stress-free reference cells.

## Electron–phonon matrix elements

A phonon with wave vector q connects an incoming state (n,k) to an outgoing state (m,k + q), modulo a reciprocal lattice vector. The [`ElectronPhononSocket`](../kernel/05_response/06_response_sockets.py#L184) requires the band Hamiltonian and static electromagnetic response. The electronic states enter through the Bloch coefficients and the polar field through the Born charges and fixed-ion screening.

The [separation of the bulk polar interaction](https://doi.org/10.1103/PhysRevLett.115.176401) places the slowly decaying field in a long-range term. The remaining deformation potential is local enough for a real-space representation. Their relative phase sets the interference term in the [scattering strength](../kernel/10_scattering/07_scattering_matrix.py#L142).

```math
\begin{aligned}
g&=g^{\mathrm{SR}}+g^{\mathrm L},\\
|g|^2&=|g^{\mathrm{SR}}|^2+|g^{\mathrm L}|^2+
2\,\mathrm{Re}\big[(g^{\mathrm{SR}})^*g^{\mathrm L}\big].
\end{aligned}
```

Even two contributions of equal magnitude can produce any intensity between zero and four times their individual intensity. A calculation that combines magnitudes alone loses this phase information. An unresolved degenerate multiplet requires summation over the entire subspace to recover an intensity independent of the chosen eigenvectors.

### Displacement derivative in a nonorthogonal basis

Let e be a normalized mass-weighted mode with positive angular frequency ω. The mode derivative includes the zero-point displacement of each site. The Fourier derivative along u(q) contains the spatial phase of the displacement across lattice images.

```math
\partial_\nu=\sum_{a\alpha}
\sqrt{\frac{\hbar}{2m_a\omega_\nu(\mathbf q)}}\,
e_{a\alpha,\nu}(\mathbf q)
\frac{\partial}{\partial u_{a\alpha}(\mathbf q)} .
```

For a moving orbital frame, the overlap changes with the relative orientation and distance between sites. Using the symmetric metric correction gives the short-range vertex between outgoing and incoming Bloch states.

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

The overlap term vanishes in a fixed orthonormal basis. In a nonorthogonal basis, the same cancellation that protected the optical velocity also protects the scattering amplitude. A shift by ΔS in H contributes Δ times the overlap derivative, exactly canceled by the increase in the mean energy.

The [three-center readout](../kernel/10_scattering/03_short_range.py#L3) labels the two orbital centers and the displaced atom, including its lattice image. The displaced atom can perturb the surrounding potential and change the hopping even when both orbital centers stay fixed. The [differentiation routine](../kernel/09_hamiltonian/06_differentiation.py#L271) can also evaluate the derivative of the underlying orbital blocks along a specified phonon. Two Jacobian–vector products act on the real and imaginary displacement patterns, whose sum with relative phase i recovers the complex response.

For a nonorthogonal model, `compute_bloch_gS_jvp(..., include_overlap=True)` returns the Hamiltonian and overlap derivatives before multiplication by the zero-point factor. The `realspace=True` option retains the image blocks prior to the electronic Fourier transform. For an explicit Hamiltonian Jacobian, [extract_realspace_gS](../kernel/09_hamiltonian/06_differentiation.py#L289) evaluates groups of output components in reverse mode to limit temporary storage. Table 2 shows when the scattering calculation uses an exact directional derivative or a fitted approximation.

| `epc_ad_mode` | Training | Inference |
| --- | --- | --- |
| `head` or `None` | Fit the three-center readout | Evaluate the fitted readout |
| `hybrid` | Fit the three-center readout | Differentiate the orbital blocks |
| `exact` | Inference only | Differentiate the orbital blocks |

*Table 2. Short-range displacement derivatives in training and inference.* The [execution plan](../kernel/10_scattering/06_scattering_plan.py#L3) selects the route through `epc_ad_mode`. The exact route differentiates the fitted Hamiltonian and overlap at the specified geometry.

The [scattering calculation](../kernel/10_scattering/07_scattering_matrix.py#L187) applies the [zero-point variance](../kernel/10_scattering/06_scattering_plan.py#L528) once to the squared derivative. A zero or unstable mode has no positive harmonic oscillator energy and receives zero variance in this sum. A frequency-only request bypasses the electronic transition pairs. For joint training, `epc_warmup_epochs`, `epc_q_samples` and `epc_anchor_interval` control the initial band fit, reciprocal sampling and zone-center derivative constraints.

### The macroscopic electric field

In a polar lattice, the same Born tensors that shift a longitudinal mode also set the electric potential acting on the electron. The [reciprocal lattice](../kernel/10_scattering/01_polar_response.py#L243) uses only the rows Aₚ of the direct lattice along periodic directions. Restricting the reciprocal basis Bₚ to their span removes the dependence on any auxiliary vacuum vectors.

```math
B_p=2\pi(A_p A_p^{\mathsf T})^{-1}A_p,\qquad
A_p B_p^{\mathsf T}=2\pi I .
```

Write **Q** for the Cartesian phonon wave vector plus a reciprocal lattice vector and Q for its magnitude. The [dipole source](../kernel/10_scattering/01_polar_response.py#L379) of atom a for displacement component β carries the position phase of that site. With charge-neutral Born tensors, its contribution before multiplication by the electron potential prefactor is

```math
s_{a\beta}(\mathbf Q)=
e^{-i\mathbf Q\cdot\boldsymbol{\tau}_a}
\sum_\gamma Q_\gamma Z^*_{a,\gamma\beta}.
```

The electron potential includes the opposite phase at the orbital site. In the default comoving frame, a [translation projection](../kernel/10_scattering/01_polar_response.py#L345) removes the microscopic field of rigid motion near the zone center when active. A calculation with fixed electronic coordinates uses `epc_lab_frame=1` and its corresponding connection. The [sample setting](../kernel/10_scattering/06_scattering_plan.py#L66) takes precedence over the model setting.

For nonzero Q, the [reduced Coulomb interactions](../kernel/10_scattering/01_polar_response.py#L310) in bulk, sheet and wire geometries are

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

Here R is the effective wire radius and K₀ is the modified Bessel function of the second kind. The [electronic response](OPTICAL_RESPONSE.md#electronic-and-ionic-response) enters as a dielectric tensor in bulk, polarizability per area in a sheet and polarizability per length in a wire. An isolated molecule has no periodic macroscopic term.

For the isotropic range parameter ξ and periodic measure M, the scalar factor multiplying the dipole source is

```math
W_d(\mathbf Q)=\frac{k_e}{M}
(1-p_{\mathrm{metal}})\,e^{-Q^2/(4\xi)} V_d(\mathbf Q).
```

The same source enters a quadratic form in the force constants and a linear contraction in the electron potential. Let s̃ denote the source after the translation projection and let u be a prescribed displacement. With the site phase at the center τᵢ of orbital i, these two contractions are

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

The [dynamical contribution](../kernel/10_scattering/01_polar_response.py#L445) is a sum of positive semidefinite outer products of the source rows when the screening is passive. The electron potential retains the complex phase, including the factor i from the spatial derivative. Shifting every atomic position by the same vector changes the phases of the source and the orbital by opposite amounts.

An optional [dynamical quadrupole](../kernel/10_scattering/06_scattering_plan.py#L159) adds a term quadratic in wave vector to the dipole source. For each site and displacement direction its last two indices form a symmetric tensor in elementary-charge ångströms. Inside the position phase the additional term is −i times half its contraction with two copies of **Q**. Using the same source in both contractions retains [interference between dipoles and quadrupoles](../kernel/10_scattering/01_polar_response.py#L418) in the vibrational response.

The [potential in orbital space](../kernel/10_scattering/01_polar_response.py#L452) samples the overlap at the incoming and outgoing wave vectors.

```math
\delta H^{\mathrm{polar}}_{ij}(\mathbf k,\mathbf q)
=\frac{V_i S_{ij}(\mathbf k)+S_{ij}(\mathbf k+\mathbf q)V_j}{2}.
```

At zero momentum, a spatially constant potential therefore shifts the Hamiltonian by a multiple of S, as in the overlapping chain. In an orthonormal basis the expression reduces to the diagonal site potential with its complex phase intact. The macroscopic component at exactly Q = 0 is omitted. Directional limits follow from small nonzero wave vectors.

The [carrier contribution](../kernel/10_scattering/01_polar_response.py#L282) κ enters the denominator separately from the factor 1 − pₘₑₜₐₗ. Disabling `frohlich_metal_gate` suppresses this additional screening and retains the amplitude factor. The parameter `epc_dn_dmu` accepts an explicit density derivative in eV⁻¹ per unit length, area or volume. This derivative replaces the Thomas–Fermi estimate and can describe a doped semiconductor whose gap remains open.

```math
(\kappa_1,\kappa_2,\kappa_3)=
k_e\left(\frac{\partial n_1}{\partial\mu},
2\pi\frac{\partial n_2}{\partial\mu},
4\pi\frac{\partial n_3}{\partial\mu}\right).
```

The occupation solver returns the derivative of the electron **count** per cell. Dividing by the periodic measure converts it to the density derivative for the chosen dimensionality. For a sheet, the area used in this conversion excludes the artificial vacuum between periodically repeated layers.

### Reciprocal-space limits in the model calculations

The chain and polar models separate the effect of periodic phase from the effect of electrostatic boundary conditions. Figure 2 compares the analytical expressions with direct kernel evaluations. The chain probes the full zone, while the polar calculation resolves the long-wavelength limit on a logarithmic grid.

![The chain dispersion and longitudinal acoustic mode agree with Fourier sums. The long-wave dipole amplitude rises in bulk, saturates in a sheet and falls in a wire.](assets/generated/quantum-chain-and-screening.png)

*Figure 2. Bloch dispersion and the screened polar interaction.* Solid curves show analytical models and open markers show double-precision kernel evaluations. Panel a compares an orthogonal chain with overlapping orbitals at the same hopping of −1 eV. In panel b the acoustic frequency in units of √(K/M) approaches the dashed linear limit for spring constant K and mass M. Panel c shows the amplitude for a unit longitudinal charge in each dimension, normalized to its value at 0.1 Å⁻¹. Panel d shows the fraction of the insulating sheet amplitude retained for three carrier screening strengths κ₂.

The upper panels use 241 fractional wave vectors. In the [recorded calculation](assets/generated/quantum-chain-and-screening.json) the largest absolute differences from the analytical chain are 8.88 × 10⁻¹⁶ eV in energy and 2.22 × 10⁻¹⁶ in scaled frequency. Both quantities attain their minima at the origin, where translation invariance fixes the acoustic frequency to zero.

The lower panels use 161 wave numbers between 10⁻⁵ and 0.1 Å⁻¹. At fixed longitudinal source charge, the electronic response has different physical dimensions in the three calculations. The [dipole model](../tests/test_kernel_regression.py#L592) sets the bulk permittivity to 4.3, the sheet polarizability to 4.3 Å and the wire polarizability to 4.3 Å². The wire radius is 1.3 Å and the range parameter is 0.12 Å⁻². Normalizing each curve separately removes its constant electrostatic and cell factors.

With no mobile carriers, the dipole source supplies one power of Q. The bulk amplitude grows as 1/Q, the sheet approaches a finite directional limit, and the wire amplitude falls as Q times a logarithm. The [numerical comparison](assets/scripts/measure_quantum.py) evaluates the wire reference by independent quadrature of the integral representation of K₀.

In the sheet, the fraction remaining after screening has a simple form for isotropic polarizability α.

```math
\frac{W_2(\kappa_2)}{W_2(0)}
=\frac{Q+2\pi\alpha Q^2}{Q+2\pi\alpha Q^2+\kappa_2}.
```

At Q = 0.001 Å⁻¹, the teal, gold and coral traces retain 0.911, 0.507 and 0.093 of the insulating amplitude, respectively. The comparison holds the metal probability at zero and varies only the density derivative of the mobile charge. Squaring each ratio gives the fraction of the polar intensity before interference with the short-range scattering amplitude.

### Electronic linewidth and thermal occupation

A strong matrix element contributes to a linewidth only where energy conservation and the occupations allow a transition. Let Δ be the initial energy minus the final energy and Ω the positive phonon energy ℏω. With Bose occupation N, final-state Fermi occupation f and a normalized Gaussian δ of width σ, the [electronic half-width](../kernel/10_scattering/02_strain.py#L88) is

```math
\begin{aligned}
\Gamma_{n\mathbf k}&=\pi\sum_{\mathbf q,m,\nu}
w_{\mathbf q}|g_{mn\nu}|^2\,P_{mn\nu},\\
P_{mn\nu}&=(N+1-f)\delta_\sigma(\Delta-\Omega)\\
&\quad +(N+f)\delta_\sigma(\Delta+\Omega).
\end{aligned}
```

At zero temperature the first factor selects an empty final state for electron emission of a phonon. The second accounts for the corresponding hole process. The implementation evaluates the hole and electron occupations separately to retain exponentially small contributions at low temperature. The [single-temperature defaults](../kernel/10_scattering/06_scattering_plan.py#L96) are 300 K and a Gaussian standard deviation of 0.025 eV. A temperature grid can carry a separate chemical potential for each row.

For the [Eliashberg coupling](../kernel/10_scattering/02_strain.py#L165), the integration instead weights both electronic levels by broadened delta functions at the Fermi surface. If A denotes the resulting strength per mode divided by the initial density of states, the dimensionless coupling is

```math
\lambda=2\sum_{\mathbf q,\nu}w_{\mathbf q}
\frac{A_{\mathbf q\nu}}{\Omega_{\mathbf q\nu}} .
```

The [wave-vector reduction](../kernel/10_scattering/07_scattering_matrix.py#L236) uses the supplied q weights or a uniform mean. Convergence of the Fermi-surface integral depends jointly on the electronic mesh, the phonon mesh and the Gaussian width. A narrow band window chosen for display can omit final states that carry a large share of the linewidth.

## Evaluation on a wave-vector mesh

The [`QuantumWindowEngine`](../kernel/10_scattering/09_quantum_window.py#L3) evaluates one structure with a fixed set of model parameters. Activate `band_hamiltonian` for bands and `epc_socket` for scattering before taking the snapshot. The latter also requires `epc=True` in the constructor. The methods in Table 3 reuse operators until a change of geometry, boundary conditions or parameters requires their recomputation.

| Calculation | Method and inputs |
| --- | --- |
| Occupation | [fermi_level](../kernel/10_scattering/09_quantum_window.py#L121) uses a mesh, electron count and temperature |
| Selected states | [bands](../kernel/10_scattering/09_quantum_window.py#L165) selects indices or an energy interval |
| Repeated phonon calculations | [prepare_force_constants](../kernel/10_scattering/09_quantum_window.py#L202) reuses short-range force constants for the same geometry |
| Displacement response | [harmonic_response](../kernel/10_scattering/09_quantum_window.py#L233) evaluates force and harmonic energy at a specified q |
| Mode selection | [phonons](../kernel/10_scattering/09_quantum_window.py#L289) evaluates selected vibrational modes |
| Scattering | [couplings](../kernel/10_scattering/09_quantum_window.py#L453) yields squared magnitudes and optional complex amplitudes |
| Group velocity | [velocities](../kernel/10_scattering/09_quantum_window.py#L698) returns velocities in meters per second and velocity dyadics |
| Spectral width | [linewidths](../kernel/10_scattering/09_quantum_window.py#L721) integrates over final states and phonons for each temperature |
| Transport | [transport](../kernel/10_scattering/09_quantum_window.py#L755) integrates the velocity response with relaxation times |

*Table 3. Electronic, vibrational and scattering calculations for one structure.* Electronic and phonon wave vectors use fractional reciprocal coordinates. Band indices and mode indices start at zero.

The `sparse` solver can factor the shifted matrix on the host to accelerate the search for states inside an energy interval. The `krylov` solver targets the interval through a folded spectral problem with matrix actions and iterative overlap solves. A small residual checks each eigenpair against the original generalized equation. Comparing the state count against a wider interval or a full diagonalization on a smaller system tests the completeness of the selection.

For a long phonon path, [real-space force constants](../kernel/14_quantum_training/02_lattice_models.py#L332) amortize the energy derivatives across wave vectors. The harmonic response separates the curvature of the potential energy surface, an optional local internal-strain contribution and the polar field. Setting `batch.phonon_pes_only=True` suppresses the internal contribution. For a prescribed displacement u, the harmonic energy per cell is one half of the quadratic form in the unweighted force-constant matrix and the force is its negative gradient.

In the [scattering plan](../kernel/10_scattering/06_scattering_plan.py#L172), supplying the phonon modes together with their frequencies fixes the reference eigenvectors used in the projection. Frequencies alone serve as labels, leaving the model to determine the vibrations. With `phonon_eval_mode="coupled_exact"` at inference and no supplied modes, the [finite-cell calculation](../kernel/10_scattering/06_scattering_plan.py#L213) supplies the total dynamical matrix.

### A numerical example with a periodic chain

The following example runs from the repository root with the [synthetic two-atom fixture](../tests/test_kernel_regression.py#L570). The reference specifies the atomic masses and the wave vectors. The model calculates its own phonons. The two-point electronic quadrature determines the chemical potential for a prescribed fractional filling, independently of the wave vectors used to display the couplings.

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

The [prediction interface](INTERFACES.md#electronic-bands-phonons-and-scattering) returns `g_mnnu_sq` in eV² with axes for graph, k, q, final band, initial band and mode. Each tile in the example selects one graph and one q. Its remaining axes are k, final band, initial band and mode. A tile can contain a complete degenerate group even when `mode_chunk=1`. The metric `epc_g_mev` compares the magnitude in meV, obtained by taking the square root of the stored intensity and multiplying by 1,000.

### From a half-width to a lifetime

The transport calculation accepts a prescribed lifetime, an independent half-width or the half-width obtained from the scattering matrix elements. In the self-energy relaxation-time approximation, the imaginary part of the electronic self-energy sets the population lifetime through its magnitude Γ.

```math
\tau_{n\mathbf k}=\frac{\hbar}{2\Gamma_{n\mathbf k}} .
```

The factor of two distinguishes a population decay rate from the decay rate of an amplitude. For each temperature the chemical potential and the bands must use the same energy reference as the original orbital Hamiltonian. The linewidth array is ordered by temperature, initial wave vector and initial band.

The velocity dyadic transforms as a second-rank tensor under point-group operations. An irreducible electronic quadrature therefore needs the Cartesian star rotations as well as the orbit weights. At each fixed incoming k, phonon scattering integrates over the full q zone. For a truncated k region, `k_fraction` gives its share of the zone measure and an external chemical potential fixes the filling. The resulting integral describes the contribution of that region to zero-field transport.

## Settings and validation scales

The [model configuration](../kernel/03_backbone/01_configuration.py#L99) fixes the orbital and optical conventions. The [training configuration](../kernel/13_training/01_configuration.py#L88) assigns the weights of observed targets. Several constructor fields defer to their corresponding socket controls, which resolve the numerical values at execution (Table 4).

| Setting | Constructor default | Interpretation |
| --- | --- | --- |
| `band_cutoff` | `None` | Resolves to a hopping radius of 7.5 Å |
| `orbital_basis_spec`, `orbital_basis` | `None` | First available shell sequence, with `spd` as the fallback |
| `enable_soc` | `None` | Interleaved spinors when enabled |
| `orthogonal_wannier` | `None` | Identity overlap when enabled |
| `enable_band_optical_baseline` | `False` | Optical calculation from orbital matrix elements |
| `optical_band_inline` | `False` | Electronic features in the optical readout |
| `optical_k_grid`, `optical_band_window_ev` | `6`, `8.0` | Optical mesh and transition energy window in eV |
| `optical_eta_ipa_ev` | `0.08` | One-particle observation width in eV |
| `optical_axis_policy`, `optical_pair_model` | `prior`, `none` | Energy-axis selection and explicit pair model |
| `optical_pair_span_ev` | `0.1` | Energy span of the attractive interaction in eV |
| `optical_frozen_frame`, `optical_microscopic_fields` | `False` | Archived electronic states and collective response |
| `enable_band_optical_grad` | `False` | Gradient propagation through the live electronic descriptors |
| `band_optical_warmup_epochs`, `band_optical_ramp_epochs` | `2`, `5` | [Delay and ramp](../kernel/13_training/01_configuration.py#L245) for the gradient schedule |
| `band_optical_grad_scale`, `band_optical_grad_clip` | `0.25`, `5.0` | Maximum schedule factor and clipping threshold |
| `detach_l1_from_band_optics` | `True` | Detach the atomic representation on this gradient path |
| `phonon_eval_mode` | `short_polar` | Short-range calculation with explicit polar contribution |
| `epc_ad_mode` | `None` | Resolves to `head` |
| `epc_warmup_epochs`, `epc_q_samples`, `epc_anchor_interval` | `None` | [Socket controls](../kernel/05_response/06_response_sockets.py#L206) specify one warm-up epoch, four q points and a 16-step interval |
| `frohlich_metal_gate` | `None` | Additional carrier screening enabled unless explicitly disabled |
| `epc_ewald`, `epc_wire_radius` | `None` | [Default values](../kernel/10_scattering/06_scattering_plan.py#L47) of 0.12 Å⁻² and 1 Å |
| `w_band_hamiltonian`, `w_band_distillation` | `None` | Orbital and gap supervision |
| `w_epc`, `w_epc_gamma` | `None` | Electronic scattering and zone-center derivative supervision |
| `w_dynamical_matrix`, `w_phonon_trace` | `0.0` | Matrix and spectral-moment supervision |

*Table 4. Quantum settings and resolved conventions.* The optical mesh and width refer to the orbital calculation. The carrier parameter and wire radius enter the long-range interaction.

The [validation scales](../kernel/13_training/01_configuration.py#L290) convert errors expressed in different physical units into dimensionless contributions to the model selection score. Dividing each error by the corresponding scale in Table 5 keeps the comparison independent of the loss weights adjusted during training.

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

*Table 5. Characteristic errors for model selection.* The scales apply separately to each observed quantity.

### Numerical checks and reference data

The [Cartesian derivative test](../tests/test_kernel_regression.py#L11136) compares the velocity inputs with independent finite differences of a dense Fourier sum in the position gauge. A second test translates the cell origin, reassigns individual sites to neighboring images and adds a constant potential in the overlap metric. The absorption and second-harmonic tensors remain invariant under these changes of representation.

The [force-constant test](../tests/test_kernel_regression.py#L4226) compares the real-space Fourier sum with direct Hessian actions for an isolated system, wire, sheet and bulk crystal. The [window calculation](../tests/test_kernel_regression.py#L5499) assembles the full scattering tensor from individual tiles. The discrepancies in Table 6 test derivatives and the ordering of states independently of any fit to a material.

| Quantity | Comparison | Discrepancy |
| --- | --- | ---: |
| `v19_position_gauge_h` | Hamiltonian derivative in eV Å | 9.18 × 10⁻¹⁴ |
| `v19_position_gauge_s` | Overlap derivative in Å | 3.63 × 10⁻¹⁵ |
| `v20_energy_zero_rpa` | Relative change of the linear tensor | 5.61 × 10⁻¹⁵ |
| `v20_energy_zero_shg` | Relative change of the second-harmonic tensor | 7.19 × 10⁻¹⁵ |
| `ifc_bloch_3d` | Bulk dynamical matrix in eV per atomic mass unit per squared ångström | 2.84 × 10⁻¹⁴ |
| `v12_window_epc` | Squared scattering magnitude in eV² | 1.78 × 10⁻¹³ |

*Table 6. Numerical discrepancies in synthetic regression systems.* The optical calculation uses a two-site crystal and a Cartesian difference step of 0.002 Å⁻¹. The spectral shift test compares tensor norms on 19 photon energies between 0 and 3.97 eV after adding 4 eV times the overlap to the Hamiltonian. The lattice and scattering rows report maximum absolute component differences.

The [analytical examples](assets/scripts/measure_quantum.py) and [regression suite](../tests/test_kernel_regression.py) reproduce the calculations from the repository root. Each row of Table 6 gives the name of a numerical discrepancy in the report and the corresponding test identifies its acceptance threshold.

```bash
python3 docs/assets/scripts/measure_quantum.py --out-dir build/quantum
python3 tests/test_kernel_regression.py --pipeline --output build/quantum/regression.json
```

For a material calculation, the [electronic and scattering archive](DATASETS.md#electronic-bands-and-electronphonon-coupling) identifies the local orbital frame, overlap convention, wave vectors, masses, units and measured channels. Matching a dispersion constrains the energies. Optical intensities also require the position operator, and scattering requires displacement derivatives in the same orbital frame. Supplying these quantities together makes it possible to separate an error in a transition energy from an error in its matrix element.
