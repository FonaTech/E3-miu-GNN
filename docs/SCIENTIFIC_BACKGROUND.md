# From electronic structure to a coupled atomistic model

**Yufeng Zhan and Guohua Hu**

A magnetic bond can exert different forces at the same length. Rotating one spin changes the exchange energy, and an electric field can redistribute charge between the atoms. A common rotation of the entire specimen, its spins and the applied field leaves every internal energy unchanged. The distinction between changing the state and changing the observer determines which variables the model needs and how each variable transforms.

[Paper](PAPER.md) · [Architecture](ARCHITECTURE.md) · [Physical mechanisms](PHYSICS.md) · [Equations and source](FORMULAE.md)

## From electronic structure to an atomistic energy model

For fixed nuclei, the Born–Oppenheimer approximation reduces the electronic problem to an energy surface parameterized by nuclear coordinates. Let $`R`$ denote the collection of nuclear positions, N the electron count and Z the nuclear charges. At zero temperature the ground-state surface can be written as a constrained minimum,

```math
U(R,N)=E_{\rm nn}(R)+
\min_{\Psi,\,\langle\Psi|\Psi\rangle=1}
\langle\Psi|\widehat H_{\rm el}(R)|\Psi\rangle .
```

The minimization runs over antisymmetric N-electron states. The electronic Hamiltonian contains the kinetic, electron–nuclear and electron–electron terms. Nuclear repulsion contributes the first term. Displacing a nucleus changes both the external potential seen by the electrons and the repulsion between nuclei.

[Hohenberg and Kohn](https://doi.org/10.1103/PhysRev.136.B864) identified the electron density as the variational variable for the ground-state energy. [Kohn and Sham](https://doi.org/10.1103/PhysRev.140.A1133) introduced an auxiliary orbital system with the same density. In the spin-independent notation of density-functional theory (DFT), the orbitals satisfy

```math
\left[-\frac{\hbar^2}{2m_e}\nabla^2+v_{\rm eff}(\mathbf x)\right]
\phi_n(\mathbf x)=\epsilon_n\phi_n(\mathbf x),
\qquad n(\mathbf x)=\sum_j f_j|\phi_j(\mathbf x)|^2 .
```

The occupations $`f_j`$ include the chosen spin convention. The effective potential combines the nuclear potential, the Hartree potential and the functional derivative of the exchange–correlation energy,

```math
v_{\rm eff}=v_{\rm nuc}+v_{\rm H}+v_{\rm xc},
\qquad
v_{\rm xc}(\mathbf x)=\frac{\delta E_{\rm xc}[n]}{\delta n(\mathbf x)} .
```

The density determines the potential and the potential determines the orbitals. At self-consistency the first variation of the energy vanishes along allowed electronic variations. This stationarity explains why a force can be obtained by differentiating the energy surface even though the electronic state changes with geometry. A moving finite basis adds terms through its own coordinate dependence.

### Distinct meanings of the gap

Removing and adding an electron at fixed nuclear positions define the ionization energy I and electron affinity A. Their difference is the fundamental gap,

```math
E_g^{\rm fund}=I-A
=U(R,N+1)+U(R,N-1)-2U(R,N).
```

In exact multiplicative Kohn–Sham theory, the discontinuity of the exchange–correlation potential at integer particle number contributes to this difference. [Perdew and Levy](https://doi.org/10.1103/PhysRevLett.51.1884) and [Sham and Schlüter](https://doi.org/10.1103/PhysRevLett.51.1888) related that contribution to the orbital gap,

```math
E_g^{\rm fund}=\epsilon_{\rm L}-\epsilon_{\rm H}+\Delta_{\rm xc}.
```

Here H and L denote the highest occupied and lowest unoccupied orbitals of the N-electron reference. Optical absorption probes a neutral excitation. In a direct-gap insulator, attraction between the electron and hole can place a bright state below the continuum. In an indirect-gap solid the lowest vertical transition can lie above the fundamental gap. Symmetry can also suppress the dipole matrix element of the lowest transition.

These distinctions determine how to train the [electronic prior and optical response](OPTICAL_RESPONSE.md). An orbital spectrum supplies occupied and empty levels. Their energy differences and transition amplitudes determine a vertical response. Screening and electron–hole attraction then redistribute the spectral weight. The label for a measured onset carries the response convention of its source.

### Localized electrons and the source of a label

For localized orbitals, the rotationally invariant correction of [Dudarev and colleagues](https://doi.org/10.1103/PhysRevB.57.1505) adds an occupation-dependent energy to the density functional,

```math
E_{\rm DFT+U}=E_{\rm DFT}
+\frac{U_{\rm eff}}{2}\sum_{\sigma}
\mathrm{Tr}\!\left[n_\sigma(I-n_\sigma)\right],
\qquad U_{\rm eff}=U-J .
```

A projector occupation p contributes a factor $`p(1-p)`$. It vanishes at integer occupation and reaches its maximum at half filling. Changing the projector or the value of $`U_{\rm eff}`$ can therefore change relative energies between spin states at identical composition.

Subtracting a sum of element offsets changes the energy zero of every structure with a given composition by the same amount. Such a shift cancels from a force and from the energy difference between two orderings at fixed composition. A method-dependent change in the exchange splitting survives. The [data contract](MULTISOURCE_AND_CALIBRATION.md) retains the electronic-structure method and target masks alongside the numerical values.

## From Hamiltonian error to orbital-state error

An electronic Hamiltonian determines eigenvalues and eigenspaces collectively. For a Hermitian reference matrix $`H_*`$ and a prediction $`H_*+\Delta H`$, the ordered eigenvalues obey

```math
|\widehat\epsilon_i-\epsilon_i^*|
\leq \|\Delta H\|_2\leq\|\Delta H\|_{\rm F}.
```

An error of magnitude δ in every entry of a K-dimensional matrix gives a Frobenius norm of Kδ. The direction of the perturbation matters as much as its size. First-order perturbation theory gives the admixture of reference state j into an isolated state i,

```math
c_{j\leftarrow i}\simeq
\frac{\langle u_j^*|\Delta H|u_i^*\rangle}
{\epsilon_i^*-\epsilon_j^*}.
```

A two-level avoided crossing illustrates the difference. Let the unperturbed spacing be Δ and take a real off-diagonal residual t. The levels separate and the eigenvectors rotate through an angle θ according to

```math
H=\begin{pmatrix}-\Delta/2 & t\\ t & \Delta/2\end{pmatrix},
\quad
E_+-E_-=\sqrt{\Delta^2+4t^2},
\quad
|\tan 2\theta|=\frac{2|t|}{|\Delta|}.
```

For small t at finite Δ, the level shifts start at second order while the mixing starts at first order. A transition dipole can change substantially while the level energies move little. At exact degeneracy a rotation within the degenerate subspace changes the orbital labels while preserving the subspace projector.

The [wavefunction alignment loss](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) measures diagonal and off-diagonal residuals in a supplied reference basis. The [periodic band calculation](QUANTUM_BAND_AND_EPC.md) starts from a different input. It constructs orbital blocks and overlap matrices on translated bonds and solves a generalized eigenproblem at each wave vector. A common orbital ordering, phase convention and energy zero give each matrix element a physical meaning.

## Local machine-learning interatomic potentials

A local potential decomposes the energy into atomic contributions,

```math
E_{\rm local}(R)=\sum_i\varepsilon_i(\mathcal N_i^{r_c}) .
```

The neighborhood contains species and positions within a cutoff radius. Multiple message-passing layers carry information along longer graph paths. In a screened solid, this construction can describe distortions of the coordination shell with a finite amount of work per site at fixed density.

### Correlations between neighbors

A vector message retains angular information that a list of radial contributions would discard. For bond directions $`\mathbf u_{ij}`$ and invariant weights $`w_{ij}`$, the norm of a pooled vector contains an explicit angular cross term,

```math
\left\|\sum_j w_{ij}\mathbf u_{ij}\right\|^2
=\sum_j w_{ij}^2
+2\sum_{j\lt k}w_{ij}w_{ik}\cos\theta_{jik}.
```

With two equal weights the norm vanishes at a straight angle and reaches $`\sqrt{2}|w|`$ at a right angle. The [three-atom calculation](REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) keeps both radial distances and the edge list fixed. The first polar features distinguish the two geometries. The following scalar update inherits the difference.

[NequIP](https://doi.org/10.1038/s41467-022-29939-5) builds angular correlations through repeated equivariant interactions. [MACE](https://proceedings.neurips.cc/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html) forms products of pooled features within each interaction. E3-miu-GNN selects Cartesian tensor contractions and carries their outputs into the electric and magnetic calculations. [Angular order and body order](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) describe different properties of these representations.

### Charge redistribution beyond the graph

Consider two sites too far apart for a message to travel between them in the available number of updates. At fixed total charge, increasing the first charge by x decreases the second by x. For a neutral pair with hardness matrix A and effective site potentials b, the charge-dependent energy is

```math
U(x)=(b_1-b_2)x+\tfrac12(A_{11}+A_{22}-2A_{12})x^2 .
```

Minimizing this expression gives

```math
q_1=-q_2=\frac{b_2-b_1}{A_{11}+A_{22}-2A_{12}}.
```

The numerator drives charge transfer. The denominator is the curvature along the only charge-neutral direction. Changing a distant site changes the optimum charge even when the direct interaction is weak. In the many-site system the [equilibrium solve](PHYSICS.md#electrostatics-and-polarization) couples every allowed charge-transfer direction. The resulting potential enters the next local update.

### Spin orientation and lattice motion

For an exchange pair at distance r, the force along the separation coordinate and the effective field at site i follow from the same exchange integral,

```math
U_{\rm ex}=-J(r)\mathbf S_i\cdot\mathbf S_j,\quad
F_r=J'(r)\mathbf S_i\cdot\mathbf S_j,\quad
\mathbf H_i^{\rm eff}=J(r)\mathbf S_j .
```

A rotation of one spin changes the radial force. A change in separation alters the exchange field. The common factor $`J'(r)`$ makes the two changes reciprocal. When the spin alignment also conditions atomic messages, the response includes the effect of spin on the local energy and on the equilibrium charges. The [coupled four-site example](COUPLING.md) separates this contribution by changing a single input to the modulation.

## Spatial symmetry and time reversal

A change of Euclidean frame acts on positions by an orthogonal transformation R and a translation t. The cell vectors, periodic shifts and applied field follow the same rotation or reflection. The relative bond cancels the translation. At fixed total charge the transformed internal quantities obey

```math
\begin{aligned}
\mathbf r_i'&=R\mathbf r_i+\mathbf t, &
U'&=U,\\
\mathbf F_i'&=R\mathbf F_i, &
\mathbf S_i'&=\det(R)R\mathbf S_i,\\
\boldsymbol\mu'&=R\boldsymbol\mu, &
\alpha'&=R\alpha R^{\mathsf T}.
\end{aligned}
```

The dipole law uses a co-moving origin. A fixed laboratory origin adds $`Q\mathbf t`$ to the charge moment of a translated charged cluster. The distinction affects the electric work assigned to translational motion.

Inversion changes the sign of a polar force and preserves an axial spin. Time reversal flips the spin while leaving the positions and electric field fixed. Exchange, single-ion anisotropy and the Dzyaloshinskii–Moriya interaction are even under simultaneous spin reversal. Their spin derivatives are odd. In the electric-dipole approximation, inversion also reverses the output polarization of a second-order optical process while preserving the product of the incident fields. The bulk response then vanishes in a centrosymmetric crystal.

## Natural physical granularities

Each physical variable belongs to a particular set of degrees of freedom. A bond lies on a pair of sites, the charge constraint acts on a whole structure and the polarization responds to an applied field. These distinctions survive when the calculation uses a single graph.

| Physical description | State and constraint | Information returned to the calculation |
| --- | --- | --- |
| Atomic environment | Species, bond geometry and tensor features with definite parity | Bonding energy, local response parameters and orbital blocks |
| Electric domain | Charges at fixed total charge, local fields and mutually induced dipoles | Rearrangement energy, site potential, polarization and charge-dependent dispersion |
| Magnetic order | Axial spin at each site, correlations on pairs and time reversal | Exchange, anisotropy, spin energy, moments and effective fields |
| Coupling | Invariant charge, potential, spin length and pair alignment | Scalar gain and shift, directional gain shared over Cartesian components |

![Bond geometry, constrained charge redistribution and spin order enter one differentiable energy.](assets/proposal/mixed-granularity-charge-spin-film.png)

*Three physical descriptions of the same specimen.* Charge equilibration (QEq) assigns site charges at fixed total charge. The electric and magnetic branches return invariants through feature-wise linear modulation (FiLM). The D4 dispersion energy depends on charge. The Dzyaloshinskii–Moriya interaction (DMI) resolves the handedness of a spin pair when enabled. The final energy determines the forces, effective magnetic fields and force constants.

In the [Socket-v6 execution plan](ARCHITECTURE.md#execution-by-physical-dependency) the atomic, electric and magnetic layers all contribute to the energy stage. The shared atomic state also enters the elastic and optical calculations. Electron–phonon scattering brings the orbital and vibrational descriptions together through the variation of the electronic Hamiltonian along a normal mode.

## Energy as the common physical interface

For a fixed graph away from a discontinuity, the first variation of the energy gives the work of changing the atomic positions, spins, electric field and strain. Write M for the appropriate periodic measure and use stress in energy per measure,

```math
\begin{aligned}
dU={}&-\sum_i\mathbf F_i\cdot d\mathbf r_i
      -\sum_i\mathbf H_i^{\rm eff}\cdot d\mathbf S_i\\
     &-\boldsymbol\mu\cdot d\boldsymbol{\mathcal E}
      +M\boldsymbol\sigma:d\varepsilon .
\end{aligned}
```

Interchanging two derivatives gives experimentally distinct ways of measuring a common response. For example, the force induced by an electric field and the dipole induced by displacement yield the same Born effective charge in a common branch convention,

```math
Z^*_{i,\alpha\beta}=
\frac{\partial\mu_\alpha}{\partial r_{i\beta}}
=\frac{\partial F_{i\beta}}{\partial\mathcal E_\alpha}.
```

In a periodic solid, transporting charge across a cell face can change the representation of the dipole. The [modern theory of polarization](https://doi.org/10.1103/PhysRevB.47.1651) identifies a polarization branch for an insulating crystal. The model's periodic charge-flow convention constructs local displacement derivatives. The training target must specify the same axes, sign and electrical boundary condition.

The [paired calculations for periodic water](DATASETS.md#dipole-changes-in-periodic-water) illustrate how a small dipole change can cross a branch boundary. Counting the lattice period across that boundary gives a continuous increment for a small displacement of the electronic charge centers.

### Dimensionality and the meaning of a measured response

Doubling the vacuum height of a free-standing sheet doubles the simulation volume while preserving its in-plane area. Dividing an unchanged in-plane energy derivative by volume would halve the reported stress. Normalizing by area gives a sheet stress in N/m. The [periodic geometry](../kernel/04_geometry/01_geometry.py) uses the repeat length of a wire, the area of a sheet or the volume of a bulk cell.

An analogous distinction applies to optical data. A molecular polarizability volume has units of Å³. Dividing by the periodic measure gives Å² for a wire and Å for a sheet. A bulk susceptibility is dimensionless. Physical interactions between repeated images depend separately on the electrostatic boundary condition.

### From energy derivatives to spectra

Force constants determine the harmonic restoring force. Atomic masses convert them into a dynamical matrix, whose eigenvectors specify the relative motions of the atoms. Contracting the derivative of an orbital Hamiltonian with one such displacement pattern gives a mode-resolved [electron–phonon vertex](QUANTUM_BAND_AND_EPC.md).

Optical response poses a different inverse problem. For a causal insulating interband response with a decaying high-frequency tail, the static value along a given direction constrains an integral over the spectrum,

```math
\mathrm{Re}\,\alpha(0)=
\frac{2}{\pi}\int_0^\infty
\frac{\mathrm{Im}\,\alpha(\omega)}{\omega}\,d\omega .
```

Many distributions of spectral weight share the same integral. Transition energies, oscillator strengths and coupling between transitions determine where absorption occurs. The [causal optical kernel](OPTICAL_RESPONSE.md) resolves those degrees of freedom and evaluates the electronic static limit with the ions held fixed. Moving the ions adds a lattice response governed by effective charges and force constants.

## Physical tests

A change of frame tests tensor transformation laws. Reversing one spin while fixing the atomic geometry tests the state dependence of the local charge distribution. Reversing every spin tests time reversal. Displacing an atom and changing its neighbor's spin in separate calculations tests reciprocity. Varying only the vacuum height tests the normalization of reduced-dimensional observables.

The [numerical results](../IMPLEMENTATION_STATUS.md) give these tests their physical units and conditions. The [equation index](FORMULAE.md#equation-index) connects each calculation to the source. The [training and validation protocol](TRAINING_AND_VALIDATION.md) then evaluates transfer to independent structures with the same label definition.
