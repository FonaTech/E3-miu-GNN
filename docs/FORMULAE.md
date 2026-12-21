# Equations and implementation

**Yufeng Zhan and Guohua Hu**

A derivative carries the conventions of the energy, geometry and field that define it. The same cell dipole gives a molecular polarizability in a finite system and a dielectric increment after volume normalization in a crystal. A change of basis likewise changes the matrix derivative in an electron–phonon amplitude. Each entry below identifies the quantity held fixed, its mathematical definition and the corresponding calculation.

[Physical interpretation](PHYSICS.md) · [Architecture](ARCHITECTURE.md) · [Source map](SOURCE_MAP.md) · [Calculation records](REPRODUCIBILITY.md)

## Equation index

The first entries define the electronic reference problem. Equations 5–19a follow the atomic graph through electric, magnetic and mechanical response to the loss. Equations 20–32b extend these relations to reduced dimensions, optical spectra, electronic bands and lattice motion.

| Entry | Physical quantity | Derivation or source |
| --- | --- | --- |
| [1–3](#1-electronic-structure-foundation) | Electronic structure, gap and local interactions | [Reference methods](SCIENTIFIC_BACKGROUND.md#from-electronic-structure-to-an-atomistic-energy-model) |
| [4](#4-hessian-and-dynamical-matrix) | Hessian and mode frequencies | [Force constants](../kernel/09_hamiltonian/05_force_constants.py#L148) |
| [5](#5-equivariant-message-passing) | Symmetry, messages and directed edges | [`FastEquivariantBlockO3`](../kernel/03_backbone/05_interaction.py#L3) · [`EquivariantEdgeReadout`](../kernel/04_geometry/02_state.py#L70) |
| [6–8](#6-bornoppenheimer-field-perturbation) | Electric perturbation and field energy | [`_permanent_field_energy`](../kernel/04_geometry/03_registry.py#L201) · [`_induced_energy`](../kernel/04_geometry/03_registry.py#L208) |
| [9](#9-effective-field-energy-and-response-heads) | Local polarizability and positive optical residues | [`StaticEMSocket._gram`](../kernel/04_geometry/05_energy_sockets.py#L270) · [`UniversalRank2Residue`](../kernel/05_response/01_electronic_prior.py#L451) |
| [10–11](#10-force-under-an-electric-field) | Force in a field and Born effective charge | [Geometry derivatives](../kernel/11_energy/02_derivatives.py#L661) · [Charge flow](../kernel/11_energy/02_derivatives.py#L517) |
| [12](#12-long-range-field-and-equilibrium-response) | Ewald sum and induced dipoles | [`SelfConsistentPolarization`](../kernel/11_energy/04_polarization.py#L3) · [Image kernels](../kernel/11_energy/03_electrostatics.py) |
| [13](#13-response-loss) | Response loss | [Loss functions](../kernel/13_training/02_losses.py) |
| [14](#14-short-range-bonding-and-interacting-fields) | Total energy and dispersion | [`PESCoreSocket`](../kernel/04_geometry/05_energy_sockets.py#L3) · [`_hamiltonian_energy`](../kernel/04_geometry/03_registry.py#L196) · [`D4DispersionSocket`](../kernel/04_geometry/05_energy_sockets.py#L129) · [`_periodic_d4_energy`](../kernel/11_energy/06_dispersion.py#L99) |
| [14a–c](#14a-conservative-force-and-cell-stress) | Stress, piezoelectricity and magnetoelastic response | [`PeriodicGeometry.project_stress`](../kernel/04_geometry/01_geometry.py#L157) · [`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L516) |
| [15](#15-charge-equilibrium) | Charge equilibration and neutral basis | [`DifferentiableQEq`](../kernel/11_energy/03_electrostatics.py#L383) · [`_gaussian_open_green`](../kernel/11_energy/03_electrostatics.py#L285) · [`_wire_ewald`](../kernel/11_energy/03_electrostatics.py#L72) · [`DifferentiableQEq._neutral_helmert_basis`](../kernel/11_energy/03_electrostatics.py#L411) |
| [16a–b](#16a-spin-pair-readout) | Exchange, magnetic anisotropy and spin–orbit coupling | [`SpinHamiltonianSocket`](../kernel/05_response/06_response_sockets.py#L135) |
| [17–18](#17-conditioned-message-update) | Coupling through invariant feature modulation | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186) · [`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L516) |
| [19–19a](#19-masked-objective-and-validation-score) | Observation masks, training loss and checkpoint selection | [`_train_dual_layer_impl`](../kernel/15_execution/03_training_loop.py#L3) · [`_validation_score_terms`](../kernel/13_training/01_configuration.py#L558) · [`WavefunctionHamiltonianHead`](../kernel/11_energy/07_magnetism.py#L136) |
| [20](#20-periodic-measure-and-reduced-polarizability) | Periodic measure and polarizability | [`PeriodicGeometry.measure`](../kernel/04_geometry/01_geometry.py#L146) · [`UniversalOpticalKernel.project`](../kernel/05_response/04_optical_kernel.py#L300) |
| [21](#21-charge-per-atom) | Charge per atom and cell replication | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186) |
| [22](#22-elemental-references-across-data-sources) | Reference energies for multiple data sources | [`_solve_reference_offset_table`](../kernel/02_archives/01_energy_references.py#L77) · [`UniversalL1Potential.reference_energy_delta`](../kernel/11_energy/01_potential.py#L246) |
| [22a](#22a-training-set-classification-threshold) | Training-only calibration | [Metal threshold](../kernel/13_training/07_elastic_losses.py#L606-L641) |
| [23](#23-sheet-stiffness-and-internal-relaxation) | Mandel stiffness and internal relaxation | [`ElasticTensorKernel`](../kernel/04_geometry/04_elasticity.py#L135) · [`_stiffness_label_is_stable`](../kernel/13_training/06_elastic_systems.py#L500) · [`_relaxed_stiffness`](../kernel/13_training/05_force_weights.py#L272) |
| [24](#24-interband-onset-and-linewidth) | Interband onset and spectral broadening | [`_retarded_threshold`](../kernel/05_response/03_causal_response.py#L3) · [`_causal_interband_kernel`](../kernel/05_response/03_causal_response.py#L27) |
| [25](#25-spectral-weight-and-the-electron-count) | All-electron bound on oscillator strength | [`_electron_capacity`](../kernel/05_response/02_residues.py#L437) · [`_oscillator_factor`](../kernel/05_response/02_residues.py#L415) |
| [26](#26-screening-by-the-local-electric-field) | Local-field screening | [`_ipa_material_field`](../kernel/05_response/03_causal_response.py#L819) · [`_ipa_modal_vertices`](../kernel/05_response/03_causal_response.py#L843) · [`_ipa_material_screen`](../kernel/05_response/03_causal_response.py#L866) |
| [27](#27-absorption-below-the-interband-edge) | Excess absorption below the onset | [`_subgap_interband_absorption_loss`](../kernel/13_training/08_optical_losses.py#L112) |
| [28](#28-excitonic-oscillator-strength) | Excitonic response and resonant reference frames | [`ExcitonBSESocket`](../kernel/05_response/06_response_sockets.py#L74) · [`_bse_residues`](../kernel/05_response/03_causal_response.py#L624) · [`_bse_resonant_grid`](../kernel/05_response/03_causal_response.py#L206) |
| [29a–c](#29ac-second-harmonic-generation) | Second-harmonic response and tensor symmetry | [`UniversalRank3Residue`](../kernel/05_response/02_residues.py#L76) · [`_shg_bond_response`](../kernel/05_response/02_residues.py#L37) · [`_shg_frequency_products`](../kernel/05_response/03_causal_response.py#L424) · [`_shg_sector_basis`](../kernel/05_response/05_objectives.py#L523) |
| [30](#30-electronic-and-lattice-contributions-at-zero-frequency) | Static electronic and ionic response | [`_close_static`](../kernel/06_orbitals/01_angular_couplings.py#L215) · [`IonicPolarizabilityHead`](../kernel/05_response/02_residues.py#L263) |
| [31a–c](#31ac-bands-and-optical-matrix-elements) | Bloch states, interband transitions and optical spectra | [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) · [`BandOpticalBaselineSolver`](../kernel/08_screening/06_baseline.py#L3) · [`CollectiveOpticalResidues`](../kernel/07_transitions/03_collective_residues.py#L4) |
| [32a–b](#32ab-lattice-dynamics-and-polar-scattering) | Phonons and electron–phonon scattering | [`ExactADSupercellEngine`](../kernel/09_hamiltonian/06_differentiation.py#L3) · [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) · [`ElectronPhononSocket`](../kernel/05_response/06_response_sockets.py#L184) |

**Notation.** The energy $`U`$ of a structure depends on the positions $`\mathbf r_i`$, Cartesian spins $`\mathbf S_i`$, total charge $`Q`$ and applied field $`\boldsymbol{\mathcal E}`$. We express energy in eV, charge in elementary-charge units and field in V/Å. The factor $`c_\alpha`$ converts a polarizability volume to energy per squared field. The energy derivatives use unit field scale and the conversions in the [unit table](PHYSICS.md#units-and-conventions).

## Electronic reference and representation

### 1. Electronic-structure foundation

Let r collect the electronic coordinates and R the nuclear coordinates. The many-body equation fixes a reference energy for each state,

```math
\widehat H_{\rm tot}\Psi(r,R)=E\Psi(r,R).
```

For fixed nuclei, Kohn–Sham density functional theory (DFT) replaces the interacting density problem by a self-consistent one-electron problem. With occupations $`f_i`$ including the spin convention of the reference calculation,

```math
\begin{aligned}
\left[-\frac{\hbar^2}{2m_e}\nabla^2+V_{\rm eff}(\mathbf x)\right]
\phi_i(\mathbf x)&=\epsilon_i\phi_i(\mathbf x),\\
n(\mathbf x)&=\sum_i f_i|\phi_i(\mathbf x)|^2,\\
V_{\rm eff}&=V_{\rm n}+V_{\rm H}+V_{\rm xc},\\
V_{\rm xc}(\mathbf x)&=\frac{\delta E_{\rm xc}[n]}{\delta n(\mathbf x)} .
\end{aligned}
```

The nuclear potential and Hartree term fix the external and classical electrostatic parts. The local density approximation (LDA) uses the homogeneous electron gas. A generalized gradient approximation (GGA) also uses spatial variation of the density,

```math
\begin{aligned}
E_{\rm xc}^{\rm LDA}&=\int n(\mathbf x)
  \epsilon_{\rm xc}^{\rm hom}(n(\mathbf x))\,d^3x,\\
E_{\rm xc}^{\rm GGA}&=\int f(n(\mathbf x),\nabla n(\mathbf x))\,d^3x .
\end{aligned}
```

The [electronic-structure method](SCIENTIFIC_BACKGROUND.md) fixes the meaning of the energies, derivatives and band labels supplied to the graph. Composition offsets in equation 22 act on the energy reference.

### 2. Fundamental, orbital and optical gaps

At fixed nuclear geometry, removal and addition energies give the fundamental gap. Writing E(N) for the ground-state energy at electron number N,

```math
\begin{aligned}
I&=E(N-1)-E(N),\qquad A=E(N)-E(N+1),\\
E_g^{\rm fund}&=I-A=E(N+1)+E(N-1)-2E(N),\\
E_g^{\rm KS}&=\epsilon_{\rm CBM}-\epsilon_{\rm VBM},\\
E_g^{\rm fund}&=E_g^{\rm KS}+\Delta_{\rm xc}.
\end{aligned}
```

Here CBM and VBM denote the conduction minimum and valence maximum. The last equality uses the derivative discontinuity of exact Kohn–Sham theory. The minimum vertical direct transition uses both levels at the same wave vector. A bound, optically allowed electron–hole state can appear below that transition continuum. Equations 24 and 28 treat the continuum edge and excitonic residues separately.

### 3. Localized orbitals and DFT+U

For a rotationally invariant occupation correction, let $`n_{I\sigma}`$ be the projected density matrix on site I in spin channel σ. The difference between the on-site Coulomb and Hund parameters sets the effective interaction $`U_{\rm eff}=U_{\rm H}-J_{\rm H}`$.

```math
E_{\rm DFT+U}=E_{\rm DFT}
+\frac{U_{\rm eff}}{2}\sum_{I,\sigma}
\mathrm{Tr}\!\left[n_{I\sigma}(I_d-n_{I\sigma})\right].
```

Here $`I_d`$ is the identity in the projected subspace. On an eigenvalue p the correction varies as $`p(1-p)`$. A difference in projector occupations between two spin states changes their splitting even at the same composition. This dependence survives an elemental reference shift.

### 4. Hessian and dynamical matrix

The energy curvature in atomic coordinates equals the negative displacement derivative of the force,

```math
\Phi_{ia,jb}=\frac{\partial^2 U}{\partial r_{ia}\partial r_{jb}}
=-\frac{\partial F_{ia}}{\partial r_{jb}}.
```

Translation invariance implies $`\sum_j\Phi_{ia,jb}=0`$ with the periodic image sum included. For a Cartesian wave vector q and lattice translation R, the cell-periodic convention gives

```math
D_{ia,jb}(\mathbf q)=
\frac{1}{\sqrt{m_i m_j}}\sum_{\mathbf R}
\Phi_{0ia,\mathbf R jb}e^{i\mathbf q\cdot\mathbf R}.
```

A rigid translation thus gives a zero mode at the zone center. The phase convention for fractional reciprocal coordinates includes $`2\pi`$. Equation 32a connects these modes to the supercell calculation.

### 5. Equivariant message passing

An angular label $`\lambda=(\ell,p)`$ specifies rotation order and inversion parity. The general tensor-product expression for a bond message is

```math
m_{ij}^{\lambda'}=\sum_{\lambda,L} w_{\lambda L\lambda'}(r_{ij})
\left[h_j^\lambda\otimes Y_L(\mathbf u_{ij})\right]_{\lambda'} .
```

The selected Cartesian contractions use the bond to the translated neighbor,

```math
\begin{aligned}
\mathbf d_{ij}&=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
\mathbf u_{ij}=\mathbf d_{ij}/\|\mathbf d_{ij}\|,\\
s'&=s,\quad \mathbf v'=R\mathbf v,\quad
\mathbf a'=\det(R)R\mathbf a,\quad
T_\ell'=R^{\otimes\ell}T_\ell .
\end{aligned}
```

Under an orthogonal transformation R, the natural-parity tensors of ranks two and three acquire one factor of R per index. The rank-three channel is optional. Both the scalar projection $`\mathbf v_j\cdot\mathbf u_{ij}`$ and the axial product $`\mathbf v_j\times\mathbf u_{ij}`$ are even under inversion. Their different responses to rotation put them in distinct angular channels.

For the directed-bond readout let $`\bar e=(j,i,-\mathbf L_{ij})`$ denote the reverse of e. For any edge quantity X in a common frame, the combinations $`(X_e\pm X_{\bar e})/2`$ have definite exchange symmetry. The [bend calculation](ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) isolates angular dependence before the bond readout.

## Fields, energy and derivatives

### 6. Born–Oppenheimer field perturbation

The adiabatic product separates the nuclear amplitude from the electronic state at fixed nuclei. The dipole perturbation defines the sign of every electrical derivative,

```math
\begin{aligned}
\Psi(r,R)&\simeq\psi_{\rm e}(r;R)\chi_{\rm n}(R),\\
\widehat V_{\rm ext}&=-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E},\\
\widehat H(\boldsymbol{\mathcal E})&=\widehat H_0+\widehat V_{\rm ext}.
\end{aligned}
```

For a periodic insulator, an infinitesimal field derivative follows a continuous branch of the polarization. The displacement formula in equation 11 specifies the corresponding charge transport.

### 7. Second-order expansion

Assume a smooth insulating state at fixed positions, spin coordinates, charge and cell. At small electric field,

```math
U(\boldsymbol{\mathcal E})=
 U_0+U^{(1)}+U^{(2)}+O(\|\boldsymbol{\mathcal E}\|^3).
```

Here $`U_0`$ is the full energy with the active interactions at zero applied field. A polar structure can carry a finite permanent dipole in that state.

### 8. Perturbation terms

For a nondegenerate electronic ground state, let $`\mu^a_{mn}`$ denote dipole matrix elements and $`E_m`$ the excited-state energies. Perturbation theory gives

```math
\begin{aligned}
U^{(1)}&=-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E},\\
U^{(2)}&=-\tfrac12 c_\alpha
     \boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E},\\
c_\alpha\alpha_{ab}&=2\,\mathrm{Re}\sum_{m\ne0}
        \frac{\mu^a_{0m}\mu^b_{m0}}{E_m-E_0}.
\end{aligned}
```

A contraction with a real field vector gives a sum of squared amplitudes over positive excitation energies. This establishes the sign of the ground-state curvature and motivates positive optical residues.

### 9. Effective field energy and response heads

The local molecular dipole combines a permanent polar feature with a charge moment relative to the chosen origin $`\mathbf r_c`$. For a polarizability tensor independent of the applied field, the direct induction energy is

```math
\begin{aligned}
\boldsymbol\mu_{\rm perm}&=\sum_i
  [\boldsymbol\mu_i^{\rm atom}+q_i(\mathbf r_i-\mathbf r_c)],\\
\alpha_{\rm loc}&=\sum_i\alpha_i,\qquad
U_{\rm ind}=-\tfrac12 c_\alpha
 \boldsymbol{\mathcal E}^{\mathsf T}\alpha_{\rm loc}\boldsymbol{\mathcal E}.
\end{aligned}
```

The molecular readout adds a bounded traceless anisotropy to a positive isotropic part. For an optical residue a Gram factor can contain a scalar, a transverse projection and a traceless tensor,

```math
L_p=a_pI+b_pP_\perp+T_p,\qquad R_p=L_pL_p^{\mathsf T}.
```

The projection selects the nonperiodic directions. The [two constructions](PHYSICS.md#two-tensor-constructions) have distinct roles. Equation 12 gives the stationary induced dipoles when mutual polarization is active.

### 10. Force under an electric field

Differentiating the expansion at fixed laboratory field gives the mechanical force through second order,

```math
\begin{aligned}
\mathbf F_i(\boldsymbol{\mathcal E})={}&-\nabla_i U_0+
   (\partial_{\mathbf r_i}\boldsymbol\mu_0)^{\mathsf T}\boldsymbol{\mathcal E}\\
 &+\tfrac12 c_\alpha\nabla_i
   (\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E})
   +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

The first correction is linear in the dipole derivative. The quadratic correction samples the change of polarizability along a displacement. In the coupled calculation, automatic differentiation acts on the actual field-dependent energy.

### 11. Born effective charge

At fixed cell and zero homogeneous field, the finite-system dipole derivative and its reciprocal force derivative are

```math
Z^*_{i,ab}=\frac{\partial\mu_a}{\partial r_{ib}}
          =\frac{\partial F_{ib}}{\partial\mathcal E_a}.
```

For a bulk insulator $`Z^*_{i,ab}=V_0\,\partial P_a/\partial u_{ib}`$, where P is polarization and u is an internal displacement. In the periodic local charge-flow convention the model augments the field-derived response. With local image coordinates $`L_{ij,a}`$ frozen during the charge contraction,

```math
\begin{aligned}
B_{i,ab}&=\sum_j L_{ij,a}\partial_{r_{ib}}q_j,\\
Z^{\rm flow}_{i,ab}&=(q_i-Q/N)\delta_{ab}
  + B_{i,ab}-N^{-1}\sum_l B_{l,ab}.
\end{aligned}
```

This contribution obeys the acoustic sum rule by construction. The [finite-cluster experiment](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) compares the two derivative paths directly without a periodic correction.

### 12. Long-range field and equilibrium response

For point charges in an Ewald split, write $`S(\mathbf k)=\sum_j q_j e^{-i\mathbf k\cdot\mathbf r_j}`$. With splitting parameter $`\kappa`$ the reciprocal part is

```math
U_{\rm rec}=\frac{2\pi k_e}{V}
\sum_{\mathbf k\ne0}\frac{e^{-k^2/(4\kappa^2)}}{k^2}
|S(\mathbf k)|^2 .
```

The point-charge formula pairs with real-space and self terms. For Gaussian charges, each source instead carries its own Fourier form factor $`e^{-s_j^2 k^2/2}`$ in the reciprocal Gram construction. The [boundary conditions](PHYSICS.md#boundary-conditions-from-a-molecule-to-a-crystal) also select wire, slab and mixed open-space kernels.

A dipole interacts with its neighbors through a damped tensor T. For isotropic polarizability volumes $`\alpha_i`$, define $`t=a r_{ij}^3/\sqrt{\alpha_i\alpha_j}`$. The Thole factors and off-site tensor are

```math
\begin{aligned}
f_3&=1-e^{-t},\qquad f_5=1-(1+t)e^{-t},\\
T_{ij}&=\frac{k_e}{r_{ij}^3}
    \left(3f_5\mathbf u_{ij}\mathbf u_{ij}^{\mathsf T}-f_3 I\right).
\end{aligned}
```

Let $`A=LL^{\mathsf T}`$ contain the atomic responses in consistent field units. Substitution into $`p=A(E_{\rm drv}+Tp)`$ yields the symmetric equilibrium equation. Including a diagonal stability shift δ gives

```math
\begin{aligned}
[(1+\delta)I-L^{\mathsf T}TL]x&=L^{\mathsf T}E_{\rm drv},\\
p&=Lx,\qquad U_{\rm ind}=-\tfrac12 p^{\mathsf T}E_{\rm drv}.
\end{aligned}
```

The energy on the second line is the stationary value of the shifted quadratic form. It gives the direct induction term of equation 9 in the uncoupled, unshifted limit.

### 13. Response loss

For a fully observed structure with quadratic loss, define $`r_t=\widehat y_t-y_t`$. The basic mechanical and electric terms have the form

```math
\begin{aligned}
L_{\rm mech}&=w_U r_U^2+w_F\|r_F\|^2+w_\sigma\|r_\sigma\|^2,\\
L_{\rm elec}&=w_Z\|r_{Z^*}\|^2+w_\mu\|r_\mu\|^2+
    w_\alpha\|r_\alpha\|^2.
\end{aligned}
```

A squared force error couples the optimizer to the mixed derivative $`\partial_\theta\partial_{\mathbf r}U`$. A squared error in a field-derived polarizability adds a second field derivative before the parameter derivative. Section 19 gives the component counts, masks and Huber reduction.

### 14. Short-range bonding and interacting fields

The [energy assembly](../kernel/04_geometry/03_registry.py#L196) separates local bonding from charge, dispersion, magnetic and electric contributions. The last five terms can share variables with the first through feedback.

```math
\begin{aligned}
U={}&U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}\\
&+U_{\rm disp}+U_{\rm spin}+U_{\rm resp},\\
U_{\rm short}={}&\sum_i [b_{z_i}+\Delta b_{s,z_i}+f_E(s_i)]
\end{aligned}
```

The local expression shows a common reference b, an optional source offset and a site network. Equation 21 adds charge conditioning. A configured moment expansion supplies an additional local term. When charges have equilibrated in an external potential, the site term contains their field work. The remaining electric work accounts for permanent atomic moments and induction.

For charge-dependent dispersion, the pair contribution with Becke–Johnson damping is

```math
U_{\rm disp}^{(2)}
=-\frac12\sum_{ij\mathbf R}' w(r)
\sum_{n\in\{6,8\}}
\frac{s_n C_n^{ij}}{r^n+(a_1R_0^{ij}+a_2)^n},
\qquad r=\|\mathbf r_j+\mathbf R-\mathbf r_i\|.
```

The prime removes the zero-translation self term. In the periodic D4 calculation, w switches off the pair contribution at the outer radius. The [molecular and periodic routes](PHYSICS.md#dft-d4-dispersion) evaluate coordination and image sums for their respective boundary conditions.

### 14a. Conservative force and cell stress

Let A contain lattice vectors as rows and let P project onto the periodic span. Under the infinitesimal deformation $`B=I+P\,\mathrm{sym}(\varepsilon)P`$,

```math
\mathbf r_i'=B\mathbf r_i,\qquad
 A'=AB^{\mathsf T},\qquad \mathbf L_{ij}'=B\mathbf L_{ij}.
```

The energy then gives the force and tensile-positive stress,

```math
\mathbf F_i=-\nabla_iU,\qquad
\sigma^{(d)}=\frac{c_d}{M_d}\,
\mathrm{sym}\left(\frac{\partial U}{\partial\varepsilon}\right).
```

The projection is inside the deformation. Wires, sheets and bulk use $`(M_d,c_d)=(L,1),(A_{\rm sheet},16.02176634),(V,1)`$, respectively. For bulk, the [component stress calculation](../kernel/11_energy/10_coupled_model.py#L1121-L1135) groups the local potential, both charge terms plus electric response, the spin term and dispersion,

```math
\sigma=\sigma_{\rm L1}+\sigma_{\rm L2}+\sigma_{\rm L3}+\sigma_{\rm disp}.
```

These are derivatives of energy terms evaluated at the same final state. Disabling a module and repeating the calculation can change several terms through the feedback path.

### 14b. Clamped-ion electromechanical response

For symmetric strain at fixed reference volume and fixed fractional coordinates, the energy-derived part of the bulk response is

```math
e_{a,bc}=\frac{1}{V_0}\frac{\partial\mu_a}{\partial\varepsilon_{bc}}
=-\frac{1}{V_0}\frac{\partial^2 U}
{\partial\mathcal E_a\,\partial\varepsilon_{bc}}.
```

The explicit [periodic charge-flow correction](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) adds the strain derivative of the local charge moment. This reference-volume convention differentiates the numerator before division by $`V_0`$.

### 14c. Magnetoelastic response

At identical structure, field, charge and reference method, the paired spin stress is

```math
\Delta\sigma_{\rm mag}=\frac{1}{V_0}
 \partial_\varepsilon[U(S)-U(S_{\rm ref})].
```

Each spin state has its own electronic and magnetic relaxation. A total-stress label provides one member of the difference. A magnetoelastic label also needs the reference spin state and a matched second stress.

### 15. Charge equilibrium

At fixed atomic features the charge energy is quadratic. Let K be the appropriate Coulomb kernel, η the hardness, χ the electronegativity and φ the applied potential. Include any stability term in A.

```math
\begin{aligned}
A&=\mathrm{diag}(\eta)+K+\delta I,\qquad b=\chi+\phi,\\
U_q&=b^{\mathsf T}q+\tfrac12 q^{\mathsf T}Aq,
\qquad \mathbf1^{\mathsf T}q=Q,\\
Aq+b&=\bar\chi\,\mathbf1 .
\end{aligned}
```

The common electrochemical potential $`\bar\chi`$ enforces equilibrium under charge transfer. Let B be the orthonormal Helmert basis with $`B^{\mathsf T}\mathbf1=0`$ and $`q_0=(Q/N)\mathbf1`$. Elimination gives

```math
\begin{aligned}
q&=q_0+Bz,\qquad A_N=B^{\mathsf T}AB,\\
A_N z&=-B^{\mathsf T}(Aq_0+b),\\
dq&=-BA_N^{-1}B^{\mathsf T}\left[(dA)q+db\right].
\end{aligned}
```

The last line holds at fixed Q. A spatially uniform change of site potential gives $`dq=0`$. In the [two-site example](COUPLING.md) a potential difference along the bond produces a finite longitudinal response.

### 16a. Spin-pair readout

For each distinct bond, let $`s_{ij},v_{ij}`$ denote the scalar and polar edge features and $`\rho(r)`$ the radial basis. The [exchange head](../kernel/11_energy/10_coupled_model.py#L405) reads scalar inputs. Denote the smoothed vector norm by n and the magnetic envelope by f.

```math
J_{ij}=f(r_{ij})\,g_J\bigl(s_{ij},n(v_{ij}),\rho(r_{ij})\bigr).
```

The exchange-odd [Dzyaloshinskii–Moriya term](../kernel/04_geometry/04_elasticity.py#L60) uses the difference of axial features and an antisymmetrized cross product of two polar mixtures. For hidden width H and scalar gates $`g_{ijh}`$,

```math
\begin{aligned}
c_{ijh}&=\tfrac12(p_{ih}\times q_{jh}-p_{jh}\times q_{ih}),\\
\mathbf D_{ij}&=f(r_{ij})\sum_h
  \left[g_{ijh}(a_{ih}-a_{jh})+c_{ijh}/H\right].
\end{aligned}
```

Here p and q denote polar features. Reversing the pair changes the sign of the axial coefficient. The product with spin chirality is invariant.

### 16b. Spin Hamiltonian and effective field

Let $`\mathcal B`$ contain one representative of each bond and its periodic reverse. The site anisotropy tensor $`D_i`$ is symmetric and traceless.

```math
\begin{aligned}
U_{\rm spin}={}&\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
&+\sum_{(i,j)\in\mathcal B}\left[
  -J_{ij}\mathbf S_i\cdot\mathbf S_j+
  \mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)\right],\\
\mathbf H_i^{\rm eff}={}&-\partial_{\mathbf S_i}U.
\end{aligned}
```

The spin derivative acts on the complete energy. A common spin reversal leaves U unchanged and reverses the effective fields. For a fixed-length spin, only the transverse part contributes to the torque $`\mathbf S_i\times\mathbf H_i^{\rm eff}`$.

### 17. Conditioned message update

Each outer iteration uses the previous charge and potential and a pair statistic evaluated on the specified spins. With $`b_L(x)=x/\sqrt{1+(x/L)^2}`$ and cutoff weight $`f_{ij}`$, the active condition is

```math
\begin{aligned}
p_i&=\frac{\sum_j f_{ij}\mathbf S_i\cdot\mathbf S_j}
             {\sqrt{1+(\sum_j f_{ij})^2}},\\
c_i&=(\tanh q_i,\tanh(\phi_i/10),b_4(\|\mathbf S_i\|^2),b_4(p_i)).
\end{aligned}
```

Activity masks separately control the electric and spin entries. For a layer l, write $`\tilde h_i=M_l(h_i,c_i)`$ for the modulated site features. The ensuing interaction has the form

```math
h_i^{l+1}=\mathcal U_l\!\left(\tilde h_i,
   \frac{\sum_j m_l(\tilde h_j,\mathbf d_{ij})}
   {\sqrt{1+(\sum_j f_{ij})^2}}\right).
```

This fixed sequence of updates makes the charge–spin dependence differentiable through the final pass. The [reciprocal derivative experiment](assets/generated/coupled-reciprocity.json) distinguishes a geometry-dependent exchange contribution from the electric response induced by the alignment input.

### 18. Feature-wise linear modulation

For activity $`a_i`$, affine weights $`W_l`$ and bias $`b_l`$, set $`(g_s,h_s,g_T)=a_i(W_l c_i+b_l)`$. Feature-wise linear modulation (FiLM) acts componentwise,

```math
\begin{aligned}
\tilde s&=(1+0.25\tanh g_s)\odot s+b_5(h_s),\\
\tilde T&=(1+0.25\tanh g_T)\odot T.
\end{aligned}
```

Each gain multiplies the entire angular multiplet. The tensor update commutes with a change of spatial frame. A zero activity mask acts after projection and gives an identity update even for a nonzero affine bias.

## Supervision and model selection

### 19. Masked objective and validation score

For observations k and components c of target t, let $`m_{tkc}`$ include both availability and confidence. The active set contains the observed, enabled terms with positive weight. An ordinary squared-error term and the full objective are

```math
\begin{aligned}
M_t&=\sum_{k,c}m_{tkc},\qquad
L_t=\frac{\sum_{k,c} m_{tkc}|r_{tkc}|^2}{M_t},\\
L_{\rm train}&=\sum_{t\in\mathcal T} w_t L_t .
\end{aligned}
```

Energies enter per atom. The [mechanical reduction](../kernel/02_archives/08_reductions.py#L424) uses the root-mean-square residual of a force vector or a Mandel stress block. Its scaled Huber function is

```math
\rho_\delta(r)=
\begin{cases}
r^2&r\leq\delta,\\
2\delta r-\delta^2&r\gt\delta .
\end{cases}
```

Electric, magnetic, elastic, band and spectral labels add terms with their own normalizations. The [training chapter](TRAINING_AND_VALIDATION.md#mask-aware-objective) gives the unit scales and observed populations. The [selection rule](../kernel/13_training/01_configuration.py#L558) counts one dimensionless error per eligible observable,

```math
S_{\rm val}=\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V} d_t,\qquad
d_t=\frac{\mathrm{MAE}_t}{s_t}
```

for a mean absolute error (MAE) with reference scale $`s_t`$. A finite dimensionless selection metric takes precedence over the raw error for the same observable. Increasing a training weight changes the gradient while leaving the multiplicity of that observable in the validation score unchanged.

### 19a. Wavefunction alignment loss

For a fixed K-dimensional orbital basis, reference eigenvectors $`U_g^*`$ and positive total graph weight $`W=\sum_g m_g`$, write the aligned residual as

```math
D_g=(U_g^*)^\dagger(\widehat H_g-H_g^*)U_g^* .
```

The diagonal and strict upper triangle have separate populations,

```math
\begin{aligned}
L_{\rm d}&=\frac{1}{WK}\sum_g m_g\sum_i|D_{g,ii}|^2,\\
L_{\rm o}&=\frac{2}{WK(K-1)}\sum_g m_g\sum_{i\lt j}|D_{g,ij}|^2,\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm d}+\lambda_{\rm o}L_{\rm o}.
\end{aligned}
```

The single-orbital case has zero off-diagonal loss. Reference eigenvectors remain fixed during differentiation. The [two-orbital calculation](PHYSICS.md#orbital-energy-and-orbital-mixing) shows how errors of equal norm affect energies and eigenstates differently.

## Mechanics, optical spectra, bands and calibration

### 20. Periodic measure and reduced polarizability

With $`\alpha`$ in volume units, the [projection](../kernel/05_response/04_optical_kernel.py) preserves all Cartesian components. For periodic ranks zero through two the reduced polarizability is

```math
\alpha^{(0)}=\alpha,\qquad \alpha^{(1)}=\frac{\alpha}{L},\qquad
\alpha^{(2)}=\frac{\alpha}{A}.
```

For a bulk crystal, the dielectric tensor is $`\varepsilon=I+4\pi\alpha/V`$. The corresponding dielectric increment is $`\varepsilon-I`$.

### 21. Charge per atom

The [local energy readout](../kernel/11_energy/01_potential.py) uses the scalar features after message passing. The projection `charge_head` has two input components and starts with zero weights.

```math
\widetilde{\mathbf s}_i=\mathbf s_i+W_q
\begin{pmatrix} Q_g/N_g\\1\end{pmatrix},
\qquad E_i^{\mathrm{local}}=f_E(\widetilde{\mathbf s}_i).
```

Replicating the structure and its charge leaves both inputs unchanged. The first component distinguishes charge states and the second supplies a learned offset.

### 22. Elemental references across data sources

For a reference group $`s`$, $`X_s`$ contains atomic fractions $`n_{gZ}/N_g`$ and $`y_s`$ contains cell energies divided by atom count. Write $`b`$ for the shared elemental references. The [alignment calculation](MULTISOURCE_AND_CALIBRATION.md#aligning-energies-at-fixed-composition) first measures the common shift across $`m_s`$ structures,

```math
d_s=m_s^{-1}\mathbf 1^{\mathsf T}(y_s-X_s b).
```

The deviations for the represented elements solve a regularized least-squares problem,

```math
(X_s^{\mathsf T} X_s+\lambda_s I)u_s=X_s^{\mathsf T}[y_s-X_s(b+d_s\mathbf 1)].
```

The mathematical offset $`\Delta E_{s,Z}=d_s+u_{sZ}`$ uses $`u_{sZ}=0`$ for an element absent from the fitted group. A group with only one example supplies the common shift alone.

The stored coefficient for a fitted species is the absolute energy $`b_Z+d_s+u_{sZ}`$. Only the fallback entry stores the common shift alone. In the [synthetic transfer calculation](MULTISOURCE_AND_CALIBRATION.md#a-controlled-test-with-an-unseen-element), this distinction controls the energy of a structure containing an element absent from one source.

### 22a. Training-set classification threshold

Let p be the predicted probability of the metallic class and g the positive gap estimate. For a threshold τ, write TPR and FPR for the true- and false-positive rates on the training sample. The decision and the fitted threshold obey

```math
\begin{aligned}
\tau_*&\in\underset{\tau\in\mathcal G}{\mathrm{arg\,max}}\,
   [\mathrm{TPR}(\tau)-\mathrm{FPR}(\tau)],\\
\widehat E_g&=
\begin{cases}
0&p\geq \tau_*,\\
g&p\lt\tau_*.
\end{cases}
\end{aligned}
```

The [calibration grid](../kernel/13_training/07_elastic_losses.py#L606-L641) spans 0.15 to 0.85 at intervals of 0.01. With both classes present, balanced accuracy is one half of one plus the maximized difference. Validation applies the training threshold unchanged. The continuous intraband response has its own carrier parameters.

### 23. Sheet stiffness and internal relaxation

The [elastic tensor](../kernel/04_geometry/04_elasticity.py#L135) contains two scalars, two traceless second-rank tensors and one fourth-order harmonic. The [sheet projection](../kernel/04_geometry/04_elasticity.py#L3) restricts all four indices to the periodic plane and divides by its area $`A`$. For orthonormal in-plane vectors $`u,v`$, the Mandel basis is

```math
B_1=u\otimes u,\qquad B_2=v\otimes v,\qquad
B_3=(u\otimes v+v\otimes u)/\sqrt{2}.
```

The sheet matrix in N/m is $`C_{ab}=16.02176634\, B_a:\mathcal C:B_b`$ for $`\mathcal C`$ in eV/Å². Its eigenvalues measure the stiffness along orthogonal strain modes. The [stability test](../kernel/13_training/06_elastic_systems.py#L500) selects reference labels for a stress–strain consistency calculation. For complete labels it tests the symmetry and the minimum eigenvalue of the symmetric part. Partial labels supply diagonal checks in fully observed rows.

A separate [energy calculation](../kernel/13_training/05_force_weights.py#L272) eliminates the internal displacements $`x`$ at a stable stationary point. With $`U`$ the cell energy, $`K=U_{xx}`$ and $`\Xi=U_{x\varepsilon}`$, the relaxed stiffness in energy per periodic measure is

```math
C_{\mathrm{rel}}=C_{\mathrm{cl}}-\frac{\Xi^{\mathsf T} K^+\Xi}{M_d},
\qquad C_{\mathrm{cl}}=\frac{U_{\varepsilon\varepsilon}}{M_d}.
```

The inverse acts on the stable internal modes after projection of rigid translations. Their relaxation lowers the strain energy by a nonnegative quadratic form.

For a trial strain v, the internal load $`Bv`$ with $`B=U_{u\varepsilon}`$ gives the decrease in stiffness,

```math
v^{\mathsf T}(C_{\rm cl}-C_{\rm rel})v
=\frac{(Bv)^{\mathsf T}K^+(Bv)}{M_d}\geq 0 .
```

Equality holds when the strain produces no force on any active internal coordinate. The [field and strain calculation](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) derives the corresponding dielectric and piezoelectric increments.

### 24. Interband onset and linewidth

Write $`z=\omega+i\eta`$ in photon-energy units. The [retarded threshold](../kernel/05_response/03_causal_response.py#L3) averages a square root over the interval $`[l,h]`$ of squared onset energies. The roots $`a=\sqrt{z^2-l}`$ and $`b=\sqrt{z^2-h}`$ have positive imaginary parts for $`\mathrm{Im}z>0`$. Integration gives

```math
V(z)=\frac{1}{h-l}\int_l^h \sqrt{z^2-t}\,dt
=\frac{2}{3}\left(a+b-\frac{ab}{a+b}\right).
```

For a pole of energy $`\Omega_p`$ and width $`\gamma_p`$, let m be the metal fraction. In this section $`U(z)`$ denotes the continuum function. The [oscillator](../kernel/05_response/03_causal_response.py#L27) combines Ohmic damping with the threshold contribution,

```math
\begin{aligned}
U(z)&=mz+(1-m)V(z),\qquad
B_p=1+(\gamma_p/\Omega_p)^2,\\
K_p(z)&=\frac{N_p}{B_p-(z/\Omega_p)^2-i b_pU(z)} .
\end{aligned}
```

The [coefficients](../kernel/05_response/02_residues.py#L390) set the damping at resonance and the intrinsic static weight $`d_p=K_p(0)`$,

```math
b_p=\frac{2\gamma_p}{\Omega_p\,\mathrm{Re}\,U(\Omega_p+i0^+)},
\qquad N_p=d_p[B_p+b_p\,\mathrm{Im}\,U(0)] .
```

For $`m=0`$ and $`0\lt\omega\lt\sqrt l`$, $`V(\omega+i0^+)`$ is imaginary and the continuum contributes a real shift. A finite observation width samples the response above the real frequency axis.

In a reciprocal component with no zero-frequency pole, causality fixes the static response through the absorptive part,

```math
\mathrm{Re}\,\alpha(0)=\frac{2}{\pi}\int_0^\infty
 \frac{\mathrm{Im}\,\alpha(\omega+i0^+)}{\omega}\,d\omega .
```

The [continuum example](OPTICAL_RESPONSE.md#retarded-continuum) distinguishes the intrinsic edge from a broadened observation.

### 25. Spectral weight and the electron count

The Thomas–Reiche–Kuhn sum rule sets the all-electron scale $`C=N_e k_e\hbar^2/m_e`$ with $`k_e=e^2/(4\pi\epsilon_0)`$. The electron count is $`N_e=\max(\sum_i Z_i-Q,0)`$. Let $`M`$ be the positive semidefinite coefficient of $`-1/z^2`$ in the cell polarizability. The optional [common scale factor](../kernel/05_response/02_residues.py#L415) for $`C>0`$ is

```math
f(M)=\frac{C}{[C^8+\mathrm{Tr}(M^8)]^{1/8}},
\qquad f(M)\lambda_{\max}(M)\le C.
```

The inequality follows from $`\mathrm{Tr}(M^8)\ge\lambda_{\max}(M)^8`$. Unresolved transitions may carry the remaining spectral weight. For zero capacity the implementation sets the factor to zero.

### 26. Screening by the local electric field

The independent-particle response is $`A(z)=\sum_p K_p(z)R_p`$. Let $`D\succeq0`$ be the static local-field kernel. With a common charge vertex, the screened response in the random phase approximation is

```math
A_{\mathrm{scr}}(z)=A(z)[I+D A(z)]^{-1}.
```

For real [mode-dependent vertices](../kernel/05_response/03_causal_response.py#L843) $`v_p`$, the mixed response $`L`$ and charge response $`M_q`$ enter the [Dyson equation](../kernel/05_response/03_causal_response.py#L866) in a fixed matrix order,

```math
\begin{aligned}
L&=\sum_p v_p K_p R_p,\qquad M_q=\sum_p v_p^2 K_p R_p,\\
A_{\mathrm{scr}}&=A-L(I+D M_q)^{-1}D L .
\end{aligned}
```

At zero frequency, $`A_{\mathrm{scr}}(0)\preceq A(0)`$. At high frequencies the correction is of order $`z^{-4}`$, which leaves the leading oscillator moment unchanged.

For a scalar pole $`A=f/(\Omega^2-z^2)`$ and positive D, elimination of the local field gives $`A_{\rm scr}=f/(\Omega^2+Df-z^2)`$. The resonance moves upward while the static susceptibility decreases. This example explains the direction of the shift in the [screening calculation](OPTICAL_RESPONSE.md#screening-a-pair-of-transitions).

### 27. Absorption below the interband edge

The [spectral loss](../kernel/13_training/08_optical_losses.py#L112) compares the imaginary part of the calculated response with the tail of a broadened reference. Write $`w_{ia}`$ for the trapezoidal weight of energy $`\omega_i`$ along direction $`a`$. Only intervals observed at both endpoints contribute. A smooth window concentrates the sum below onset $`E_g`$,

```math
s_i=\mathrm{sigmoid}[(E_g-\delta_m-\omega_i)/\delta_w].
```

For one eligible sample, the uncapped loss is

```math
\mathcal L_{\mathrm{gap}}=
\frac{1-m}{\mathcal N}
\sum_i\left[\sum_a w_{ia}s_i
  \left(\mathrm{Im}\chi_{aa}(\omega_i)-b_{ia}\right)\right]_+ .
```

The baseline $`b_{ia}`$ equals the observed tail when the weighted sum over observed axes at that energy is positive. Otherwise it is zero. The normalization $`\mathcal N`$ contains the weighted window width and a static response scale. The window and scale remain fixed in the backward pass.

### 28. Excitonic oscillator strength

The Bethe–Salpeter equation (BSE) branch [transforms](../kernel/05_response/03_causal_response.py#L624) a positive residue $`R_p`$ using learned scalars $`g_p,h_p`$ and the transverse projector $`P_\perp`$,

```math
\begin{aligned}
T_p&=I+\left[\exp(2\tanh(h_p/4))-1\right]P_\perp,\\
R_p^{\mathrm{BSE}}&=\exp[4\tanh(g_p/4)]\,T_p R_p T_p^{\mathsf T} .
\end{aligned}
```

The congruence preserves positive semidefiniteness and retains the mixed longitudinal and transverse components.

For an arbitrary probe u, the projected strength is proportional to $`(T_p^{\mathsf T}u)^{\mathsf T}R_p(T_p^{\mathsf T}u)`$. Thus the transformation can change the polarization of the resonance while preserving nonnegative absorption. A shift in the energy reference changes the abscissa, as in the [exciton example](OPTICAL_RESPONSE.md#a-spectrum-on-a-shifted-energy-axis).

### 29a–c. Second-harmonic generation

In the [three-propagator model](../kernel/05_response/03_causal_response.py#L424), $`J`$ is the normalized virtual transition amplitude with $`J(0)=1`$. The output and input placements of pole $`p`$ give $`A_p=K_p(2z)J(z)^2`$ and $`B_p=K_p(z)J(z)J(2z)`$. The fully symmetric and mixed components have weights

```math
W_{\mathrm{sym},p}=\frac{d_p^2}{3}(A_p+2B_p),\qquad
W_{\mathrm{mix},p}=d_p(A_p-B_p).
```

At $`z=0`$, both placements reduce to $`d_p`$. Only the fully symmetric term survives, with weight $`d_p^3`$. The incident legs have width $`\eta`$ and the outgoing leg has width $`2\eta`$.

In the [bond term](../kernel/05_response/02_residues.py#L37), exchanging endpoints reverses both the learned bond coefficient and the odd directional tensor. Their product is independent of the bond orientation convention. Spatial inversion of the material reverses the polar third-rank tensor. Inversion-related contributions cancel in a centrosymmetric structure.

The [orthogonal decomposition](../kernel/05_response/05_objectives.py#L523) resolves the 18 input-symmetric components into blocks of dimension 3, 7, 3 and 5. A further nine coordinates record the part antisymmetric under exchange of the two incident fields. For an arbitrary measured tensor $`X`$ the five projections satisfy

```math
\|X\|_F^2=\sum_{s=1}^5\|P_s X\|_F^2 .
```

For the [inversion test](OPTICAL_RESPONSE.md#symmetry-controls-on-model-sheets), the tensor law is $`X'_{abc}=R_{ai}R_{bj}R_{ck}X_{ijk}`$ with repeated indices summed. Setting $`R=-I`$ gives $`X'=-X`$. A centrosymmetric structure requires $`X'=X`$, so its bulk electric-dipole second harmonic vanishes. The argument holds at every frequency.

### 30. Electronic and lattice contributions at zero frequency

The [static matching calculation](../kernel/06_orbitals/01_angular_couplings.py#L215) applies to the bound-electron spectrum. In the intrinsic zero-width limit,

```math
A_{\mathrm{el}}^{\mathrm{red}}=\lim_{\omega\to0}\mathrm{Re}A_{\mathrm{inter}}^{\mathrm{red}}(\omega),
\qquad A_{\mathrm{rel}}^{\mathrm{red}}=A_{\mathrm{el}}^{\mathrm{red}}+\Delta A_{\mathrm{ion}}^{\mathrm{red}} .
```

The [ionic model](../kernel/05_response/02_residues.py#L263) constructs a cell polarizability $`\sum_i L_i L_i^{\mathsf T}`$ from internal displacement factors. In three dimensions the electronic term includes the vacuum identity and the ionic contribution is an increment. A free-carrier pole has a singular static susceptibility and is treated separately.

For the alternative [internal-mode calculation](../kernel/09_hamiltonian/04_supercells.py#L462), a stable mode ν with effective charge vector $`z_\nu`$ and mass-weighted stiffness $`\lambda_\nu`$ contributes

```math
\Delta\alpha_\nu=
 \frac{z_\nu z_\nu^{\mathsf T}}{c_\alpha\lambda_\nu}.
```

The calculation uses a smooth compliance for modes in the low-frequency window. Equation 20 converts the sum of these volumes to a reduced increment. Only the full bulk dielectric tensor receives a vacuum identity.

### 31a–c. Bands and optical matrix elements

For Cartesian wave vectors and lattice translations, the Bloch sums and generalized eigenproblem are

```math
H(\mathbf k)=\sum_{\mathbf R}H(\mathbf R)e^{i\mathbf k\cdot\mathbf R},
\qquad S(\mathbf k)=\sum_{\mathbf R}S(\mathbf R)e^{i\mathbf k\cdot\mathbf R},
```

```math
H(\mathbf k)C_n(\mathbf k)=\varepsilon_n(\mathbf k)S(\mathbf k)C_n(\mathbf k),\qquad C^\dagger S C=I.
```

The [band calculation](QUANTUM_BAND_AND_EPC.md) uses the occupied and empty states to construct velocity and position matrix elements. The [optical solver](../kernel/08_screening/06_baseline.py) evaluates the linear and second-harmonic response in this basis.

In the orbital-center gauge, let $`H_a,S_a`$ be the Cartesian derivatives including the intra-cell displacement. With residual position matrix $`B^a`$ in the eigenframe, the [covariant velocity calculation](../kernel/07_transitions/01_band_edges.py#L598) gives

```math
\begin{aligned}
\hbar v^a_{mn}={}&C_m^\dagger
 [H_a-\tfrac12(\epsilon_m+\epsilon_n)S_a]C_n\\
 &+i(\epsilon_m-\epsilon_n)B^a_{mn},\\
r^a_{cv}={}&-i\hbar v^a_{cv}/T_{cv},\qquad
 T_{cv}=\epsilon_c-\epsilon_v .
\end{aligned}
```

For an insulating independent-particle spectrum, let $`w_{\mathbf k}`$ be the integration weight and g the spin multiplicity. Pairing the positive and negative frequency poles gives the reciprocal polarizability volume,

```math
\alpha_{ab}(z)=k_e g
\sum_{\mathbf k,cv}w_{\mathbf k}
\mathrm{Re}\!\left[(r^a_{cv})^*r^b_{cv}\right]
\frac{2T_{cv}}{T_{cv}^2-z^2}.
```

The occupied states v and empty states c belong to the same wave vector. The factor $`2/T_{cv}`$ at zero frequency recovers the perturbative denominators of equation 8. The [optical calculation](QUANTUM_BAND_AND_EPC.md#optical-transitions-in-the-orbital-basis) also retains the occupations and possible intraband weight in a metal.

### 32a–b. Lattice dynamics and polar scattering

For the image convention of the cell-periodic basis, write $`\Phi_{0a\alpha,\mathbf T b\beta}`$ for a force constant between atoms in cells $`0`$ and $`\mathbf T`$. The short-range dynamical matrix is

```math
D^{\mathrm{SR}}_{a\alpha,b\beta}(\mathbf q)=
\sum_{\mathbf T}
\frac{\Phi_{0a\alpha,\mathbf T b\beta}}{\sqrt{m_a m_b}}\,
 e^{i\mathbf q\cdot\mathbf T}.
```

For a mode displacement $`\partial_\nu`$, the short-range matrix element uses the derivative of both the Hamiltonian and the overlap. The electronic factor between states at $`\mathbf k`$ and $`\mathbf k+\mathbf q`$ is

```math
C_m^\dagger\left[\partial_\nu H-\frac{\varepsilon_m+\varepsilon_n}{2}\partial_\nu S\right]C_n .
```

The [polar term](../kernel/10_scattering/01_polar_response.py#L310) uses the Born charges and the electronic response with a Coulomb kernel for the periodic dimension. Its amplitude contains $`1-p_{\mathrm{metal}}`$. An optional free-carrier contribution also enters the screening denominator.

For the nonzero Cartesian momentum transfer $`\mathbf Q=\mathbf q+\mathbf G`$, a dipole source is linear in Q. At fixed direction and without free-carrier screening, the Coulomb kernel can cancel or enhance this factor. With wire radius R and $`Q=\|\mathbf Q\|`$, the long-wavelength dependence for a nonzero mode charge is

```math
Q V_d(Q)\ \sim\
\begin{cases}
Q|\log(QR)|&d=1,\\
\mathrm{constant}&d=2,\\
1/Q&d=3.
\end{cases}
```

These limits follow from the [dimensional Green functions](QUANTUM_BAND_AND_EPC.md#the-macroscopic-electric-field). The [chain and screening calculation](QUANTUM_BAND_AND_EPC.md#reciprocal-space-limits-in-the-model-calculations) evaluates the kernels at finite momenta. The intrinsic electronic response enters their denominators. The displacement that generates the macroscopic field already accounts for the moving ions.
