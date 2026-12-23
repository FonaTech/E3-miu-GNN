# Equations and implementation

Energies in electron volts refer to one finite structure or one periodic cell, with positions in ångströms and charges in units of the elementary charge. The electronic reference equations define the observables used for supervision. The index pairs each model equation with its physical derivation and the routine that evaluates it.

## Equation index

**Table 1. Equation index and source locations.** Each row links the equation below to the derivation and to the routines that use it.

| Equation | Derivation | Implementation |
| --- | --- | --- |
| [1. Electronic-structure foundation](#1-electronic-structure-foundation) | [Density and orbital energies](SCIENTIFIC_BACKGROUND.md#density-and-orbital-energies) | Reference theory |
| [2. Fundamental, orbital and optical gaps](#2-fundamental-orbital-and-optical-gaps) | [Energy differences and optical thresholds](SCIENTIFIC_BACKGROUND.md#distinct-meanings-of-the-gap) | [`_electronic_references`](../kernel/05_response/01_electronic_prior.py#L199) |
| [3. Localized orbitals and DFT+U](#3-localized-orbitals-and-dftu) | [Occupation matrices and projectors](SCIENTIFIC_BACKGROUND.md#localized-electrons-and-the-source-of-a-label) | Reference theory |
| [4. Hessian and dynamical matrix](#4-hessian-and-dynamical-matrix) | [Lattice vibrations](QUANTUM_BAND_AND_EPC.md#lattice-vibrations-and-electrical-boundary-conditions) | [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) · [`ExactADSupercellEngine.dynamical_matvec`](../kernel/09_hamiltonian/06_differentiation.py#L327-L352) |
| [5. Equivariant message passing](#5-equivariant-message-passing) | [Tensor channels](ARCHITECTURE.md#tensor-channels-and-inversion-parity) | [`FastEquivariantBlockO3.forward`](../kernel/03_backbone/05_interaction.py#L64-L80) · [`EquivariantEdgeReadout.forward`](../kernel/04_geometry/02_state.py#L128) |
| [6. Born–Oppenheimer field perturbation](#6-bornoppenheimer-field-perturbation) | [Electronic ground states](SCIENTIFIC_BACKGROUND.md#electronic-ground-states-and-atomic-forces) | [`_permanent_field_energy`](../kernel/04_geometry/03_registry.py#L201-L205) |
| [7. Second-order expansion](#7-second-order-expansion) | [Field expansion](PHYSICS.md#electric-perturbation-response) | [`_induced_energy`](../kernel/04_geometry/03_registry.py#L208-L213) |
| [8. Perturbation terms](#8-perturbation-terms) | [Permanent and induced moments](PHYSICS.md#permanent-and-induced-dipoles) | Reference theory |
| [9. Effective field energy and response heads](#9-effective-field-energy-and-response-heads) | [Local and spectral tensors](PHYSICS.md#two-tensor-constructions) | [`StaticEMSocket._gram`](../kernel/04_geometry/05_energy_sockets.py#L270-L274) · [`UniversalRank2Residue`](../kernel/05_response/01_electronic_prior.py#L451) |
| [10. Force under an electric field](#10-force-under-an-electric-field) | [Mechanical and field derivatives](PHYSICS.md#energy-and-its-derivatives) | [`_conservative_geometry_derivatives`](../kernel/11_energy/02_derivatives.py#L631) |
| [11. Born effective charge](#11-born-effective-charge) | [Polarization branches](PHYSICS.md#electric-work-in-a-periodic-cell) | [`_charge_coordinates`](../kernel/11_energy/02_derivatives.py#L275-L299) · [`_epc_physical_born`](../kernel/10_scattering/01_polar_response.py#L243-L259) |
| [12. Long-range field and equilibrium response](#12-long-range-field-and-equilibrium-response) | [Bulk and reduced-dimensional image sums](PHYSICS.md#electrostatic-boundaries-and-periodicity) | [`_point_ewald_plan`](../kernel/11_energy/03_electrostatics.py#L228-L247) · [`_point_ewald_matrix`](../kernel/11_energy/03_electrostatics.py#L250) · [`_gaussian_qeq_gram`](../kernel/11_energy/03_electrostatics.py#L294-L315) · [`_gaussian_open_green`](../kernel/11_energy/03_electrostatics.py#L420) · [`_wire_ewald`](../kernel/11_energy/03_electrostatics.py#L139) |
| [12. Long-range field and equilibrium response](#12-long-range-field-and-equilibrium-response) | [Induction at equilibrium](PHYSICS.md#symmetric-exact-equilibrium) | [`_thole_response`](../kernel/04_geometry/04_elasticity.py#L117-L125) · [`_scp_atomic_factor`](../kernel/11_energy/03_electrostatics.py#L777-L803) · [`SelfConsistentPolarization.forward`](../kernel/11_energy/04_polarization.py#L80) |
| [13. Response loss](#13-response-loss) | [Masked supervision](TRAINING_AND_VALIDATION.md#mask-aware-objective) | [`_configured_force_loss`](../kernel/02_archives/08_reductions.py#L455-L473) · [`_born_tensor_loss`](../kernel/13_training/02_losses.py#L749-L775) · [`_additional_physics_loss`](../kernel/13_training/02_losses.py#L778) |
| [14. Short-range bonding and interacting fields](#14-short-range-bonding-and-interacting-fields) | [Charge and dispersion](PHYSICS.md#dft-d4-dispersion) | [`_hamiltonian_energy`](../kernel/04_geometry/03_registry.py#L196-L198) · [`UniversalL1Potential.read_energy`](../kernel/11_energy/01_potential.py#L263-L284) · [`_periodic_d4_energy`](../kernel/11_energy/06_dispersion.py#L99) · [`D4DispersionLayer.forward`](../kernel/11_energy/06_dispersion.py#L211) |
| [14a. Conservative force and cell stress](#14a-conservative-force-and-cell-stress) | [Strain and normalization](PHYSICS.md#mechanical-normalization) | [`_prepare_differentiable_geometry`](../kernel/11_energy/02_derivatives.py#L381) · [`PeriodicGeometry.project_stress`](../kernel/04_geometry/01_geometry.py#L157-L159) · [`_stress_from_energy_component`](../kernel/11_energy/02_derivatives.py#L553-L570) |
| [14b. Clamped-ion electromechanical response](#14b-clamped-ion-electromechanical-response) | [Clamped-ion piezoelectricity](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) | [`_piezoelectric_from_dipole`](../kernel/11_energy/02_derivatives.py#L573) |
| [14c. Magnetoelastic response](#14c-magnetoelastic-response) | [Paired spin states](PHYSICS.md#magnetoelastic-stress) | [`MixedGranularityE3GNN._forward_coupled_torch`](../kernel/11_energy/10_coupled_model.py#L643) |
| [15. Charge equilibrium](#15-charge-equilibrium) | [Constrained equilibrium](PHYSICS.md#exact-constrained-solve) | [`DifferentiableQEq._neutral_helmert_basis`](../kernel/11_energy/03_electrostatics.py#L551-L566) · [`DifferentiableQEq.forward`](../kernel/11_energy/03_electrostatics.py#L670) |
| [15. Charge equilibrium](#15-charge-equilibrium) | [Curvature and the smooth shift](PHYSICS.md#curvature-and-numerical-stability) | [`_smooth_stability_shift`](../kernel/11_energy/03_electrostatics.py#L41) · [`_gaussian_stability_shift`](../kernel/11_energy/03_electrostatics.py#L16-L38) · [`_stability_loading`](../kernel/11_energy/03_electrostatics.py#L6-L13) |
| [16a. Spin-pair readout](#16a-spin-pair-readout) | [Antisymmetric exchange](PHYSICS.md#dzyaloshinskiimoriya-interaction) | [`_bond_dmi`](../kernel/04_geometry/04_elasticity.py#L60-L63) · [`_spin_exchange`](../kernel/04_geometry/04_elasticity.py#L66-L79) |
| [16b. Spin Hamiltonian and effective field](#16b-spin-hamiltonian-and-effective-field) | [Virtual work](PHYSICS.md#virtual-work-and-torque-balance) | [`_spin_site`](../kernel/04_geometry/04_elasticity.py#L49-L57) · [`TimeReversalSpinHamiltonian.forward`](../kernel/11_energy/07_magnetism.py#L66) |
| [17. Conditioned message update](#17-conditioned-message-update) | [Finite feedback](PHYSICS.md#finite-feedback-and-response) | [`MixedGranularityE3GNN._spin_condition`](../kernel/11_energy/10_coupled_model.py#L431-L440) · [`FastEquivariantBlockO3.update_sites`](../kernel/03_backbone/05_interaction.py#L217) |
| [18. Feature-wise linear modulation](#18-feature-wise-linear-modulation) | [Conditioned tensor features](PHYSICS.md#scalar-conditioning-of-directional-features) | [`FastEquivariantCoreO3.forward`](../kernel/03_backbone/06_propagation.py#L123) |
| [19. Masked objective and validation score](#19-masked-objective-and-validation-score) | [Checkpoint selection](TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) | [`_mechanical_norm_loss`](../kernel/02_archives/08_reductions.py#L424-L452) · [`_validation_score_terms`](../kernel/13_training/01_configuration.py#L558-L585) |
| [19a. Wavefunction alignment loss](#19a-wavefunction-alignment-loss) | [Orbital frame convention](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) | [`wavefunction_alignment_loss`](../kernel/02_archives/08_reductions.py#L114) |
| [20. Periodic measure and reduced polarizability](#20-periodic-measure-and-reduced-polarizability) | [Dimensional reduction](OPTICAL_RESPONSE.md#dimensional-reduction) | [`PeriodicGeometry.measure`](../kernel/04_geometry/01_geometry.py#L146-L155) · [`UniversalOpticalKernel.project`](../kernel/05_response/04_optical_kernel.py#L300-L315) |
| [21. Charge per atom](#21-charge-per-atom) | [Charge and replication](MULTISOURCE_AND_CALIBRATION.md#charge-and-cell-replication) | [`UniversalL1Potential.read_energy`](../kernel/11_energy/01_potential.py#L263-L284) |
| [22. Elemental references across data sources](#22-elemental-references-across-data-sources) | [Shared and source-specific energies](MULTISOURCE_AND_CALIBRATION.md#common-shifts-and-source-specific-corrections) | [`_solve_reference_offset_table`](../kernel/02_archives/01_energy_references.py#L77) · [`UniversalL1Potential.reference_energy_delta`](../kernel/11_energy/01_potential.py#L246-L261) |
| [22a. Training-set classification threshold](#22a-training-set-classification-threshold) | [Calibration and scoring](MULTISOURCE_AND_CALIBRATION.md#training-scores-and-the-decision-rule) | [`_gap_validation_report`](../kernel/13_training/07_elastic_losses.py#L607) |
| [23. Sheet stiffness and internal relaxation](#23-sheet-stiffness-and-internal-relaxation) | [Elastic response](PHYSICS.md#elastic-symmetry-and-internal-stability) | [`ElasticTensorKernel`](../kernel/04_geometry/04_elasticity.py#L159) · [`_stiffness_label_is_stable`](../kernel/13_training/06_elastic_systems.py#L505-L527) · [`_relaxed_stiffness`](../kernel/13_training/05_force_weights.py#L284-L296) |
| [24. Interband onset and linewidth](#24-interband-onset-and-linewidth) | [Retarded continuum](OPTICAL_RESPONSE.md#retarded-continuum) | [`_retarded_threshold`](../kernel/05_response/03_causal_response.py#L3-L26) · [`_interband_coefficients`](../kernel/05_response/02_residues.py#L390-L413) · [`_causal_interband_kernel`](../kernel/05_response/03_causal_response.py#L29-L55) · [`_retarded_drude`](../kernel/05_response/03_causal_response.py#L668-L684) |
| [25. Spectral weight and the electron count](#25-spectral-weight-and-the-electron-count) | [Spectral moments](OPTICAL_RESPONSE.md#spectral-weight-and-the-observed-tail) | [`_electron_capacity`](../kernel/05_response/02_residues.py#L461-L467) · [`_oscillator_factor`](../kernel/05_response/02_residues.py#L422) |
| [26. Screening by the local electric field](#26-screening-by-the-local-electric-field) | [Elimination of the induced field](OPTICAL_RESPONSE.md#transition-dependent-charge-vertices) | [`_ipa_material_field`](../kernel/05_response/03_causal_response.py#L887-L908) · [`_ipa_modal_vertices`](../kernel/05_response/03_causal_response.py#L911-L923) · [`_ipa_material_screen`](../kernel/05_response/03_causal_response.py#L934-L954) |
| [27. Absorption below the interband edge](#27-absorption-below-the-interband-edge) | [Finite resolution](OPTICAL_RESPONSE.md#subgap-absorption-with-finite-resolution) | [`_subgap_interband_absorption_loss`](../kernel/13_training/08_optical_losses.py#L112) |
| [28. Excitonic oscillator strength](#28-excitonic-oscillator-strength) | [Bound and unbound transitions](OPTICAL_RESPONSE.md#a-bound-line-and-an-unbound-continuum) | [`_exciton_channel`](../kernel/05_response/03_causal_response.py#L259) · [`_bse_residues`](../kernel/05_response/03_causal_response.py#L692-L699) · [`_bse_resonant_grid`](../kernel/05_response/03_causal_response.py#L208-L222) |
| [29a–c. Second-harmonic generation](#29ac-second-harmonic-generation) | [Resonances and tensor projections](OPTICAL_RESPONSE.md#two-resonances-and-the-static-limit) | [`_shg_frequency_products`](../kernel/05_response/03_causal_response.py#L481) · [`_shg_bond_response`](../kernel/05_response/02_residues.py#L37) · [`_shg_sector_basis`](../kernel/05_response/05_objectives.py#L523-L542) |
| [30. Electronic and lattice contributions at zero frequency](#30-electronic-and-lattice-contributions-at-zero-frequency) | [Ionic response](OPTICAL_RESPONSE.md#motion-of-the-ions) | [`_close_static`](../kernel/06_orbitals/01_angular_couplings.py#L231) · [`_ionic_inverse_weights`](../kernel/09_hamiltonian/04_supercells.py#L356-L377) · [`IonicPolarizabilityHead`](../kernel/05_response/02_residues.py#L263) |
| [31a–c. Bands and optical matrix elements](#31ac-bands-and-optical-matrix-elements) | [Bloch velocities and transitions](QUANTUM_BAND_AND_EPC.md#position-metric-and-velocity) | [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) · [`_inline_velocity`](../kernel/07_transitions/01_band_edges.py#L96-L114) · [`BandOpticalBaselineSolver`](../kernel/08_screening/06_baseline.py#L3) · [`CollectiveOpticalResidues`](../kernel/07_transitions/03_collective_residues.py#L4) |
| [32a–b. Lattice dynamics and polar scattering](#32ab-lattice-dynamics-and-polar-scattering) | [Moving orbital bases](QUANTUM_BAND_AND_EPC.md#displacement-derivative-in-a-nonorthogonal-basis) | [`ExactADSupercellEngine.compute_bloch_gS_jvp`](../kernel/09_hamiltonian/06_differentiation.py#L271-L285) · [`_epc_short_blocks`](../kernel/10_scattering/03_short_range.py#L576) · [`_epc_amplitudes`](../kernel/10_scattering/01_polar_response.py#L635-L640) |
| [32a–b. Lattice dynamics and polar scattering](#32ab-lattice-dynamics-and-polar-scattering) | [Normal and longitudinal fields](QUANTUM_BAND_AND_EPC.md#normal-dipoles-in-a-sheet) | [`_epc_coulomb`](../kernel/10_scattering/01_polar_response.py#L328) · [`_epc_odd_sheet`](../kernel/10_scattering/01_polar_response.py#L461-L489) · [`_epc_carrier_fit`](../kernel/10_scattering/01_polar_response.py#L364) · [`_epc_nonanalytic`](../kernel/10_scattering/01_polar_response.py#L574-L578) · [`_epc_long_range`](../kernel/10_scattering/01_polar_response.py#L581) |

**Table 2. Symbols and units.** A superscript $`(f)`$ denotes a derivative taken in the input field coordinates.

| Symbol | Definition | Unit or convention |
| --- | --- | --- |
| $`U,\mathbf r_i,\mathbf F_i`$ | Total energy, position, and force on atom $`i`$ | eV, Å, eV/Å |
| $`A,\mathbf L_{ij}`$ | Lattice matrix and image shift | Lattice vectors are rows, positions are columns |
| $`Q,q_i,\mathbf S_i`$ | Total charge, site charge, and Cartesian spin | Elementary charges and dimensionless spin coordinates |
| $`\boldsymbol{\mathcal E}=s\mathbf f`$ | Physical electric field, `field_scale`, and input field | V/Å for the physical field |
| $`\boldsymbol\mu,\alpha`$ | Dipole and polarizability volume | e Å and Å³ |
| $`k_e,c_\alpha`$ | Coulomb and field conversion coefficients | $`c_\alpha\simeq 1/k_e`$ in the [electric units](PHYSICS.md#units-and-conventions) |
| $`z=E+i\eta`$ | Complex photon energy | eV, retarded convention |
| $`\mathbf k,\mathbf q`$ | Electron and phonon wave vectors | Cartesian inverse lengths in phase products |
| $`\dagger,\otimes,\odot`$ | Adjoint, tensor product, and componentwise multiplication | Complex conjugation is included in the adjoint |

## Electronic reference and representation

### 1. Electronic-structure foundation

The total Hamiltonian acts on electronic coordinates $`r`$ and nuclear coordinates $`R`$. Holding the nuclei fixed defines the electronic problem, with Kohn–Sham orbitals occupied according to $`f_i`$ in the chosen spin convention.

```math
\begin{aligned}
\widehat H_{\rm tot}\Psi(r,R)&=E\Psi(r,R),\\
\left[-\frac{\hbar^2}{2m_e}\nabla^2+V_{\rm eff}(\mathbf x)\right]
\phi_i(\mathbf x)&=\epsilon_i\phi_i(\mathbf x),\\
n(\mathbf x)&=\sum_i f_i|\phi_i(\mathbf x)|^2,\\
V_{\rm eff}&=V_{\rm n}+V_{\rm H}+V_{\rm xc},\\
V_{\rm xc}(\mathbf x)&=\frac{\delta E_{\rm xc}[n]}{\delta n(\mathbf x)} .
\end{aligned}
```

The local density and generalized gradient approximations differ in which derivatives of the density enter the exchange and correlation energy.

```math
\begin{aligned}
E_{\rm xc}^{\rm LDA}&=\int n(\mathbf x)
  \epsilon_{\rm xc}^{\rm hom}(n(\mathbf x))\,d^3x,\\
E_{\rm xc}^{\rm GGA}&=\int f(n(\mathbf x),\nabla n(\mathbf x))\,d^3x .
\end{aligned}
```

### 2. Fundamental, orbital and optical gaps

The vertical fundamental gap uses ground-state energies at three particle numbers with all nuclei held fixed. In exact Kohn–Sham theory the derivative discontinuity $`\Delta_{\rm xc}`$ connects this gap to the orbital gap.

```math
\begin{aligned}
I&=E(N-1)-E(N),\qquad A=E(N)-E(N+1),\\
E_g^{\rm fund}&=I-A=E(N+1)+E(N-1)-2E(N),\\
E_g^{\rm KS}&=\epsilon_{\rm CBM}-\epsilon_{\rm VBM},\\
E_g^{\rm fund}&=E_g^{\rm KS}+\Delta_{\rm xc}.
\end{aligned}
```

For a bound bright excitation with a matching direct continuum edge $`E_0`$, the binding energy is $`E_b=E_0-E_X`$.

### 3. Localized orbitals and DFT+U

The rotationally invariant effective interaction $`U_{\rm eff}`$ penalizes fractional eigenvalues of the occupation matrix in a specified localized subspace.

```math
E_{\rm DFT+U}=E_{\rm DFT}
+\frac{U_{\rm eff}}{2}\sum_{I,\sigma}
\mathrm{Tr}\!\left[n_{I\sigma}(I_d-n_{I\sigma})\right].
```

### 4. Hessian and dynamical matrix

A force constant is the negative displacement derivative of a force, with the second site indexed by its lattice translation. The Fourier phase below uses the cell convention for the dynamical matrix.

```math
\Phi_{ia,jb}=\frac{\partial^2 U}{\partial r_{ia}\partial r_{jb}}
=-\frac{\partial F_{ia}}{\partial r_{jb}}.
```

```math
D_{ia,jb}(\mathbf q)=
\frac{1}{\sqrt{m_i m_j}}\sum_{\mathbf R}
\Phi_{0ia,\mathbf R jb}e^{i\mathbf q\cdot\mathbf R}.
```

### 5. Equivariant message passing

An orthogonal transformation $`R`$ acts on the relative displacement and on features of definite spatial parity. The default angular cutoff of two leaves three contractions in the scalar message of each feature channel.

```math
\begin{aligned}
\mathbf d_{ij}&=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,\qquad
\mathbf u_{ij}=\mathbf d_{ij}/\|\mathbf d_{ij}\|,\\
s'&=s,\quad \mathbf v'=R\mathbf v,\quad
\mathbf a'=\det(R)R\mathbf a,\quad
T_\ell'=R^{\otimes\ell}T_\ell,\\
m^{s}_{ij}&=w_0s_j+w_1\mathbf v_j\cdot\mathbf u_{ij}
+w_2 T_{2,j}:(\mathbf u_{ij}\otimes\mathbf u_{ij}),\\
X^\pm_{ij}&=\tfrac12(X_{ij}\pm X_{ji}).
\end{aligned}
```

The radial weights include the cutoff envelope. Enabling the rank-three channel adds the contraction $`w_3 T_{3,j}:\mathbf u_{ij}^{\otimes 3}`$ to the scalar message. The reverse edge in $`X^\pm_{ij}`$ uses the opposite image shift in the same Cartesian frame.

## Fields, energy and derivatives

### 6. Born–Oppenheimer field perturbation

For an isolated system in the Born–Oppenheimer approximation, a uniform field couples linearly to the electric dipole operator.

```math
\begin{aligned}
\Psi(r,R)&\simeq\psi_{\rm e}(r;R)\chi_{\rm n}(R),\\
\widehat V_{\rm ext}&=-\widehat{\boldsymbol\mu}\cdot\boldsymbol{\mathcal E},\\
\widehat H(\boldsymbol{\mathcal E})&=\widehat H_0+\widehat V_{\rm ext}.
\end{aligned}
```

### 7. Second-order expansion

The negative field gradient evaluated at zero field gives the permanent dipole for the specified nuclear positions. The negative field Hessian gives the electronic polarizability, with $`c_\alpha`$ converting the polarizability volume to field units.

```math
U(\boldsymbol{\mathcal E})=
 U_0+U^{(1)}+U^{(2)}+O(\|\boldsymbol{\mathcal E}\|^3).
```

### 8. Perturbation terms

For a nondegenerate reference state, the second-order coefficient contains transitions to excited states $`m`$ with dipole matrix elements $`\mu_{0m}`$.

```math
\begin{aligned}
U^{(1)}&=-\boldsymbol\mu_0\cdot\boldsymbol{\mathcal E},\\
U^{(2)}&=-\tfrac12 c_\alpha
     \boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E},\\
c_\alpha\alpha_{ab}&=2\,\mathrm{Re}\sum_{m\ne0}
        \frac{\mu^a_{0m}\mu^b_{m0}}{E_m-E_0}.
\end{aligned}
```

### 9. Effective field energy and response heads

An isolated molecule with centered coordinates and uncoupled local polarizabilities has the following permanent moment and induced energy.

```math
\begin{aligned}
\boldsymbol\mu_{\rm perm}&=\sum_i
  [\boldsymbol\mu_i^{\rm atom}+q_i(\mathbf r_i-\mathbf r_c)],\\
\alpha_{\rm loc}&=\sum_i\alpha_i,\qquad
U_{\rm ind}=-\tfrac12 c_\alpha
 \boldsymbol{\mathcal E}^{\mathsf T}\alpha_{\rm loc}\boldsymbol{\mathcal E}.
\end{aligned}
```

A Gram factor $`L_p`$ gives a positive semidefinite optical residue for transition $`p`$. In wires and sheets, $`P_\perp`$ selects the open directions. The anisotropic correction $`T_p`$ transforms as a symmetric traceless tensor.

```math
L_p=a_pI+b_pP_\perp+T_p,\qquad R_p=L_pL_p^{\mathsf T}.
```

The standalone static head uses a related Gram construction with an isotropic increment of $`10^{-6}I`$. The [static optical response](OPTICAL_RESPONSE.md#electronic-and-ionic-response) contracts spectral residues with the propagators evaluated at zero frequency.

### 10. Force under an electric field

Differentiating the field expansion in the atomic positions gives the force through quadratic order in the applied field.

```math
\begin{aligned}
\mathbf F_i(\boldsymbol{\mathcal E})={}&-\nabla_i U_0+
   (\partial_{\mathbf r_i}\boldsymbol\mu_0)^{\mathsf T}\boldsymbol{\mathcal E}\\
 &+\tfrac12 c_\alpha\nabla_i
   (\boldsymbol{\mathcal E}^{\mathsf T}\alpha\boldsymbol{\mathcal E})
   +O(\|\boldsymbol{\mathcal E}\|^3).
\end{aligned}
```

### 11. Born effective charge

The position derivative of the dipole equals the field derivative of the force when both variations preserve the electric branch. The axes of the Born tensor specify the polarization direction first and the displacement direction second.

```math
\begin{aligned}
Z^*_{i,ab}&=\frac{\partial \mu_a}{\partial r_{ib}}=\frac{\partial F_{ib}}{\partial\mathcal E_a},
&Z^{(f)}_{i,ab}&=sZ^*_{i,ab},\\
\mathbf u_j&=\mathbf r_j-A^{\mathsf T}o_j,
&\mathbf d_j&=\mathbf u_j-\tfrac1N\sum_l\mathbf u_l .
\end{aligned}
```

The fractional origins $`o_j`$ specify the atomic representatives of one continuous branch. The derivative of the charge moment $`\sum_jq_j\mathbf d_j`$ then separates rigid transport and charge redistribution at fixed cell,

```math
Z^{q}_{i,ab}=(q_i-Q/N)\delta_{ab}
+\sum_j d_{j,a}\,\partial_{r_{ib}}q_j .
```

Without explicit origins, the default charge moment uses $`P_\perp(\mathbf r_j-\bar{\mathbf r})`$ and replaces $`\delta_{ab}`$ by $`P_{\perp,ab}`$. Centering the coordinates enforces $`\sum_i Z^q_{i,ab}=0`$ at fixed total charge. The complete tensor differentiates the full field response, including the change in dipole equilibrium.

For polar electron–phonon coupling, a positive scale $`s`$ converts the internal derivative to $`Z^{(f)}/s`$. External tensors in `epc_born_input` already use elementary charges. The acoustic projection subtracts the site mean from either tensor before the long-range calculation.

### 12. Long-range field and equilibrium response

For point charges in a three-dimensional cell, write $`r_{ij\mathbf T}=\|\mathbf r_j+\mathbf T-\mathbf r_i\|`$ and $`S(\mathbf k)=\sum_j q_j e^{i\mathbf k\cdot\mathbf r_j}`$. The Ewald splitting parameter $`\kappa=1/(\sqrt{2}\sigma)`$ sets the width $`\sigma`$ of the auxiliary Gaussian.

```math
\begin{aligned}
U_{\rm real}&=\frac{k_e}{2}\sum_{ij\mathbf T}'q_iq_j
\frac{\operatorname{erfc}(\kappa r_{ij\mathbf T})}{r_{ij\mathbf T}},\\
U_{\rm rec}&=\frac{2\pi k_e}{V}
\sum_{\mathbf k\ne0}\frac{e^{-k^2/(4\kappa^2)}}{k^2}|S(\mathbf k)|^2,\\
U_{q,\rm Coul}&=U_{\rm real}+U_{\rm rec}
-\frac{k_e\kappa}{\sqrt{\pi}}\sum_i q_i^2
-\frac{\pi k_e}{2\kappa^2 V}Q^2 .
\end{aligned}
```

The prime excludes $`i=j,\mathbf T=0`$, retaining translated images of each site. The last two terms remove the auxiliary self interaction and set the uniform-background convention for a charged cell.

For physical Gaussian densities of widths $`s_i`$, the free-space kernel retains a finite diagonal. The current metric formulation of the direct pair interaction uses a softening length $`s_{\rm pair}`$. For an isolated pair the two kernels are

```math
\begin{aligned}
K^{\rm G}_{ij}&=\frac{k_e}{r_{ij}}
  \operatorname{erf}\!\left(\frac{r_{ij}}{\sqrt{2(s_i^2+s_j^2)}}\right),\quad
K^{\rm G}_{ii}=\frac{k_e}{\sqrt{\pi}\,s_i},\\
K^{\rm dir}_{ij}&=\frac{k_e}{\sqrt{r_{ij}^2+s_{\rm pair}^2}},\quad K^{\rm dir}_{ii}=\frac{k_e}{s_{\rm pair}} .
\end{aligned}
```

For local dipole interactions, let $`\mathbf R_{ij}=\mathbf r_i-\mathbf r_j`$ point from source to probe and let $`v_i`$ denote the atomic damping volume. Thole damping gives the charge field $`E_q`$ and pair tensor $`T`$ for a single image,

```math
\begin{aligned}
t&=\frac{a r_{ij}^3}{\sqrt{v_i v_j}},\qquad
f_3=1-e^{-t},\quad f_5=1-(1+t)e^{-t},\\
E_{q,i}&=k_e\sum_{j\ne i}\frac{q_j f_3}{r_{ij}^3}\mathbf R_{ij},\\
T_{ij}&=\frac{k_e}{r_{ij}^3}
\left(3f_5\widehat{\mathbf R}_{ij}\widehat{\mathbf R}_{ij}^{\mathsf T}-f_3 I\right),
\quad i\ne j .
\end{aligned}
```

In periodic `gaussian_open` calculations, the corresponding fields follow from derivatives of the lattice Green function. In the full dipole equilibrium calculation, the applied field $`E`$ and permanent moments $`p^0`$ enter the energy through

```math
\begin{aligned}
U_{\rm perm}&=-(p^0)^{\mathsf T}(E+E_q)-\tfrac12(p^0)^{\mathsf T}T p^0,\\
E_{\rm drv}&=E+E_q+Tp^0,\qquad LL^{\mathsf T}=c_\alpha\operatorname{diag}_i(\alpha_i),\\
M_p&=(1+\delta_p)I-\operatorname{sym}(L^{\mathsf T}TL),\\
M_p x&=L^{\mathsf T}E_{\rm drv},\qquad p=Lx,\qquad
U_{\rm ind}=-\tfrac12 p^{\mathsf T}E_{\rm drv}.
\end{aligned}
```

Here $`\alpha_i`$ is the stabilized site polarizability in volume units. Direct interactions use the curvature bound in [entry 15](#15-charge-equilibrium), while periodic Gaussian widths give $`M_p\succeq 0.2 I`$ at $`\delta_p=0`$.

### 13. Response loss

For quadratic supervision, let $`r_t`$ denote the normalized prediction error and $`\lVert r_t\rVert^2`$ its observed mean square. A force residual differentiates the energy in both positions and learned parameters during optimization.

```math
\begin{aligned}
L_{\rm mech}&=w_U r_U^2+w_F\|r_F\|^2+w_\sigma\|r_\sigma\|^2,\\
L_{\rm elec}&=w_Z\|r_{Z^*}\|^2+w_\mu\|r_\mu\|^2+
    w_\alpha\|r_\alpha\|^2.
\end{aligned}
```

### 14. Short-range bonding and interacting fields

The short-range energy combines elemental references for source $`s`$, an atomic readout, and an optional moment contribution $`p_i`$. The reference slot $`\ell`$ selects the readout, and [entry 21](#21-charge-per-atom) defines the optional intensive charge shift $`c_g`$.

```math
\begin{aligned}
U={}&U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}\\
&+U_{\rm disp}+U_{\rm spin}+U_{\rm resp},\\
U_{\rm short}={}&\sum_i [b_{z_i}+\Delta b_{s,z_i}+f_{E,\ell}(s_i+c_g)+p_i].
\end{aligned}
```

The periodic D4 pair energy uses damping radius $`R_0^{ij}=\sqrt{C_8^{ij}/C_6^{ij}}`$ and cutoff envelope $`w`$. The prime excludes the zero-translation self pair and retains all its periodic images within the cutoff.

```math
\begin{aligned}
U_{\rm disp}^{(2)}&=-\frac12\sum_{ij\mathbf R}' w(r)
\sum_{n\in\{6,8\}}\frac{s_n C_n^{ij}}{r^n+(a_1R_0^{ij}+a_2)^n},\\
r&=\|\mathbf r_j+\mathbf R-\mathbf r_i\|.
\end{aligned}
```

### 14a. Conservative force and cell stress

The strain acts through $`B=I+P\operatorname{sym}(\varepsilon)P`$ with $`P`$ projecting onto the periodic directions. The tensile stress divides the strain derivative by the measure $`M_d`$ of those directions.

```math
\begin{aligned}
\mathbf r_i'&=B\mathbf r_i,\quad
A'=AB^{\mathsf T},\quad \mathbf L_{ij}'=B\mathbf L_{ij},\\
\mathbf F_i&=-\nabla_iU,\qquad
\sigma^{(d)}=\frac{c_d}{M_d}\operatorname{sym}\partial_\varepsilon U,\\
\sigma&=\sigma_{\rm L1}+\sigma_{\rm L2}+\sigma_{\rm L3}+\sigma_{\rm disp}.
\end{aligned}
```

The pairs $`(M_d,c_d)`$ are $`(L,1)`$ for wires in eV/Å, $`(A_{\rm sheet},16.02176634)`$ for sheets in N/m, and $`(V,1)`$ for bulk in eV/Å³. The first three stress terms differentiate the local energy, the combined charge and dipole energy, and the spin energy, respectively.

### 14b. Clamped-ion electromechanical response

Under homogeneous strain, the atomic positions and their chosen origins retain their fractional coordinates. The bulk dipole derivative uses the reference volume $`V_0`$ and the conversion $`C_e=16.02176634`$ from e/Å² to C/m².

```math
\begin{aligned}
e^{(f)}_{a,bc}
&=\frac{C_e}{V_0}\operatorname{sym}_{bc}\frac{\partial\mu_{f,a}}{\partial\varepsilon_{bc}}
=-C_e\frac{\partial\sigma_{bc}}{\partial f_a},\\
e^{\rm proper}_{a,bc}
&=e^{(f)}_{a,bc}/s-\tfrac12(\delta_{ab}\mathcal P_c+\delta_{ac}\mathcal P_b).
\end{aligned}
```

The proper tensor on a continuous insulating branch subtracts the affine transport of the zero-field polarization $`\boldsymbol{\mathcal P}=C_e\boldsymbol\mu/V_0`$. The dipole and stress derivatives use the same strained cell and fractional origins throughout the perturbation.

### 14c. Magnetoelastic response

In a bulk crystal, magnetoelastic stress compares two spin states at the same positions, cell, electric field, and total charge.

```math
\Delta\sigma_{\rm mag}=\frac{1}{V_0}
 \partial_\varepsilon[U(S)-U(S_{\rm ref})].
```

### 15. Charge equilibrium

The site hardnesses $`\eta_i`$, electronegativities $`\chi_i`$, and external potentials $`\phi_i`$ define a quadratic functional at fixed atomic features.

```math
\begin{aligned}
A&=\mathrm{diag}(\eta)+K+\delta_q I,\qquad b=\chi+\phi,\\
U_q&=b^{\mathsf T}q+\tfrac12 q^{\mathsf T}Aq,
\qquad \mathbf1^{\mathsf T}q=Q,\\
Aq+b&=-\lambda\,\mathbf1 .
\end{aligned}
```

The orthonormal columns of $`B`$ span the neutral subspace, and $`q_0=(Q/N)\mathbf 1`$ enforces the prescribed total charge. Differentiation at fixed $`Q`$ gives

```math
\begin{aligned}
q&=q_0+Bz,\qquad A_N=B^{\mathsf T}AB,\\
A_N z&=-B^{\mathsf T}(Aq_0+b),\\
dq&=-BA_N^{-1}B^{\mathsf T}\left[(dA)q+db\right].
\end{aligned}
```

For a numerical diagonal increment $`\epsilon`$, the factorization and differential use $`A_N+\epsilon I`$ in place of $`A_N`$. The differential of the original quadratic at that solution retains a projected residual,

```math
dU_q=q^{\mathsf T}db+\tfrac12q^{\mathsf T}(dA)q-\epsilon z^{\mathsf T}dz.
```

Gaussian charge densities give $`B^{\mathsf T}KB\succeq0`$, since a spatially uniform potential reference drops out of neutral variations. For $`1<N\le D_{\max}=2^{24}`$, a smooth hardness bound uses $`\tau_q=10^{-5}`$ eV/e²,

```math
\ell_q=-\tau_q\log\!\left[\frac{D_{\max}}{N}
 \sum_i e^{-\eta_i/\tau_q}\right]\le\min_i\eta_i.
```

For point-charge Ewald sums and softened direct pairs, set $`M=B^{\mathsf T}[\operatorname{diag}(\eta)+K]B`$. For local dipole equilibration, use $`M=I-\operatorname{sym}(L^{\mathsf T}TL)`$. With curvature target $`f`$ and active dimension $`d\le D_{\max}`$, the normalized moments give a lower bound in the native matrix units,

```math
\begin{aligned}
m&=\operatorname{tr}(M)/d,\qquad C=M-mI,\qquad p=2^{24},\\
R^{16}&=\frac{D_{\max}}{d}\operatorname{tr}[(C^2+10^{-8}I)^8],\\
S&=R+p(10^{-8}+0.002|f|),\qquad X=I-C/S,\\
u_p&=\left[\frac{D_{\max}}d\operatorname{tr}(X^p)\right]^{1/p},\\
\ell&=m-S(u_p-1)\le \lambda_{\min}(M).
\end{aligned}
```

The traces per active coordinate and the hardness average remain invariant under direct sums of identical copies. For either bound, the curvature deficit $`g=f-\ell`$ (or $`f-\ell_q`$ for Gaussian charges) determines a shift $`\delta=\rho_w(g)`$ with $`w=10^{-3}`$ and $`t=(1+g/w)/2`$,

```math
\rho_w(g)=
\begin{cases}
0 & g\le -w,\\
w t^4(5-6t+2t^2) & -w<g<w,\\
g & g\ge w .
\end{cases}
```

The default targets are $`f=0.1`$ eV/e² for charges and $`f=0.05`$ for the scaled dipole Hessian. The differential of the charge energy includes $`\|q\|^2d\delta_q/2`$ through $`dA`$. Dispersion, induction, and feedback retain their explicit derivatives through the charge solution.

### 16a. Spin-pair readout

A scalar exchange gate reads symmetric bond scalars, vector norms, and radial functions. The exchange-odd axial vector combines site differences, two polar mixtures $`\mathbf p,\mathbf q`$, and the oriented bond within the cutoff envelope $`f`$.

```math
J_{ij}=f(r_{ij})\,g_J\bigl(s_{ij},n(v_{ij}),\rho(r_{ij})\bigr).
```

```math
\begin{aligned}
c_{ijh}&=\tfrac12(\mathbf p_{ih}\times\mathbf q_{jh}
 -\mathbf p_{jh}\times\mathbf q_{ih}),\\
\mathbf P_{ij}&=\sum_h b_h(\mathbf v_{ih}+\mathbf v_{jh}),\\
\mathbf D_{ij}&=f(r_{ij})\left[
\sum_h g_{ijh}(\mathbf a_{ih}-\mathbf a_{jh})+
\frac1C\sum_h c_{ijh}+\mathbf P_{ij}\times\mathbf u_{ij}\right].
\end{aligned}
```

A transverse polar component in any of the $`C`$ channels can survive on equivalent sites and couple to the oriented bond. Reversing the bond exchanges its endpoints and reverses the image shift, so $`\mathbf D_{ji}=-\mathbf D_{ij}`$.

### 16b. Spin Hamiltonian and effective field

Each physical bond has one representative $`(i,j,\mathbf T)`$ in $`\mathcal B`$, with the translation implicit in $`J_{ij}`$ and $`\mathbf D_{ij}`$. The single-ion term uses the symmetric traceless anisotropy matrix $`D_i`$.

```math
\begin{aligned}
U_{\rm spin}={}&\sum_i\mathbf S_i^{\mathsf T}D_i\mathbf S_i\\
&+\sum_{(i,j,\mathbf T)\in\mathcal B}\left[
  -J_{ij}\mathbf S_i\cdot\mathbf S_j+
  \mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)\right],\\
\mathbf H_i^{\rm eff}={}&-\partial_{\mathbf S_i}U.
\end{aligned}
```

The effective field differentiates the complete energy, including the contribution of spin alignment to the local features. The torque for a rotation of a fixed-length spin is $`\mathbf S_i\times\mathbf H_i^{\rm eff}`$.

### 17. Conditioned message update

For a site with active electric and magnetic feedback, $`b_c(x)=x/\sqrt{1+(x/c)^2}`$ bounds the two spin descriptors. The default updates mix the charge and electrostatic potential $`z\in\{q,Kq\}`$ before the next pass,

```math
\begin{aligned}
\bar z^{(0)}&=z^{(0)},\qquad
\bar z^{(k+1)}=\tfrac12(\bar z^{(k)}+z^{(k+1)}),\\
a_i&=\frac{\sum_j f_{ij}\mathbf S_i\cdot\mathbf S_j}
             {\sqrt{1+(\sum_j f_{ij})^2}},\\
\xi_i&=(\tanh\bar q_i,\tanh(\bar\phi_i/10),b_4(\|\mathbf S_i\|^2),b_4(a_i)).
\end{aligned}
```

Here $`\bar\phi_i`$ denotes the mixed potential at site $`i`$. The smooth neighbor normalization uses the same cutoff weights $`f_{ij}`$ in the spin descriptor and the feature update.

```math
h_i^{l+1}=\mathcal U_l\!\left(\tilde h_i,
   \frac{\sum_j m_l(\tilde h_j,\mathbf d_{ij})}
   {\sqrt{1+(\sum_j f_{ij})^2}}\right).
```

### 18. Feature-wise linear modulation

An affine map of $`\xi_i`$ supplies two scalar coefficients and a gain shared by all directional components within a channel. Applying the smooth bounds preserves the transformation law of each tensor $`T`$.

```math
\begin{aligned}
\tilde s&=(1+0.25\tanh g_s)\odot s+b_5(h_s),\\
\tilde T&=(1+0.25\tanh g_T)\odot T.
\end{aligned}
```

## Supervision and model selection

### 19. Masked objective and validation score

A nonnegative weight $`m_{tkc}`$ selects component $`c`$ of property $`t`$ on sample $`k`$. For each property with positive total weight, the quadratic objective averages normalized squared residuals over its own observations.

```math
\begin{aligned}
M_t&=\sum_{k,c}m_{tkc},\qquad
L_t=\frac{\sum_{k,c} m_{tkc}|r_{tkc}|^2}{M_t},\\
L_{\rm train}&=\sum_{t\in\mathcal T} w_t L_t .
\end{aligned}
```

The mechanical Huber objective acts on the root mean square residual of each force vector or Mandel stress block. The quadratic and Huber objectives coincide below the selected transition scale $`\delta`$.

```math
\rho_\delta(r)=
\begin{cases}
r^2&r\leq\delta,\\
2\delta r-\delta^2&r\gt\delta .
\end{cases}
```

For a validation set with observed properties $`\mathcal V`$, scale $`s_t`$ converts each ordinary mean absolute error to a dimensionless contribution. Optical spectra enter the same average through a dimensionless spectral error computed on the observed energy grid.

```math
S_{\rm val}=\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V} d_t,\qquad
d_t=\frac{\mathrm{MAE}_t}{s_t}\quad\text{for ordinary errors}.
```

### 19a. Wavefunction alignment loss

For reference eigenvectors $`U_g^{\rm ref}`$, the aligned residual separates the diagonal energies and the independent couplings.

```math
D_g=(U_g^{\rm ref})^\dagger(\widehat H_g-H_g^{\rm ref})U_g^{\rm ref} .
```

```math
\begin{aligned}
W&=\sum_g m_g,\quad n_{\rm d}=K,\quad n_{\rm o}=K(K-1)/2,\\
L_{\rm d}&=\frac{\sum_g m_g\sum_i|D_{g,ii}|^2}{\max(W n_{\rm d},10^{-12})},\\
L_{\rm o}&=\frac{\sum_g m_g\sum_{i\lt j}|D_{g,ij}|^2}{\max(W n_{\rm o},10^{-12})},\\
L_{\rm WA}&=\lambda_{\rm d}L_{\rm d}+\lambda_{\rm o}L_{\rm o}.
\end{aligned}
```

The basis dimension $`K`$ sets both populations, with an empty coupling sum for a single orbital. The [orbital analysis](PHYSICS.md#gauge-degeneracy-and-the-orbital-basis) treats the dependence of these two terms on the choice of eigenvectors.

## Mechanics, optical spectra, bands and calibration

### 20. Periodic measure and reduced polarizability

Dimensional reduction converts a polarizability volume per cell to the optical response of the periodic object. A bulk electronic response includes the vacuum identity once.

```math
\alpha^{(0)}=\alpha,\quad \alpha^{(1)}=\frac{\alpha}{L},\quad
\alpha^{(2)}=\frac{\alpha}{A_{\rm sheet}},\quad
\epsilon^{(3)}=I+\frac{4\pi}{V}\alpha .
```

### 21. Charge per atom

Charge conditioning uses a bias-free linear map to add the same feature vector $`c_g`$ to every site in structure $`g`$. Replicating the cell and its charge in the same proportion preserves this intensive input.

```math
c_g=W_q
\begin{pmatrix} Q_g/N_g\\1\end{pmatrix},
\qquad E_i^{\mathrm{local}}=f_{E,\ell}(\mathbf s_i+c_g).
```

### 22. Elemental references across data sources

Let $`X_s`$ contain composition fractions and $`y_s`$ energies per atom for $`m_s`$ structures in source $`s`$. The shared reference $`b`$ is augmented by a common shift and regularized elemental corrections.

```math
d_s=m_s^{-1}\mathbf 1^{\mathsf T}(y_s-X_s b).
```

```math
(X_s^{\mathsf T} X_s+\lambda_s I)u_s=X_s^{\mathsf T}[y_s-X_s(b+d_s\mathbf 1)].
```

The reference for element $`Z`$ is $`b_Z+d_s+u_{sZ}`$, with $`u_{sZ}=0`$ for an element absent from the fitted group.

### 22a. Training-set classification threshold

When the training records contain both classes, the calibration procedure compares thresholds $`\tau=j/100`$ for integers $`15\le j\le 85`$. The positive class consists of records with a vanishing gap. Its probability $`p`$ and the conditional insulating gap $`g`$ determine the point estimate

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

Ties favor fewer false positives for reference gaps strictly between zero and 0.25 eV, then proximity to 0.50, then the larger threshold. Validation and test predictions use the threshold selected on the training records.

### 23. Sheet stiffness and internal relaxation

The in-plane Mandel basis of a sheet with orthonormal axes $`u,v`$ preserves the norm of a symmetric strain tensor.

```math
B_1=u\otimes u,\qquad B_2=v\otimes v,\qquad
B_3=(u\otimes v+v\otimes u)/\sqrt{2}.
```

For internal displacements $`x`$, the Hessian $`K=U_{xx}`$ and strain coupling $`\Xi=U_{x\varepsilon}`$ enter the correction to the clamped stiffness. The pseudoinverse acts on the stable internal subspace after projection of the rigid translations.

```math
C_{\mathrm{rel}}=C_{\mathrm{cl}}-\frac{\Xi^{\mathsf T} K^+\Xi}{M_d},
\qquad C_{\mathrm{cl}}=\frac{U_{\varepsilon\varepsilon}}{M_d}.
```

```math
v^{\mathsf T}(C_{\rm cl}-C_{\rm rel})v
=\frac{(\Xi v)^{\mathsf T}K^+(\Xi v)}{M_d}\geq 0 .
```

Eliminating stable internal modes can only soften the energy curvature along a prescribed strain direction. In a direct stiffness prediction, the eigenvalues of the symmetric tensor determine mechanical stability. The expression above gives energy per area for a sheet, with the conversion to N/m in [entry 14a](#14a-conservative-force-and-cell-stress).

### 24. Interband onset and linewidth

For a continuum onset $`E_-`$ in eV, set $`E_+=E_-+\min(0.35,\max(0.04,0.15E_-))`$, $`l=E_-^2`$, and $`h=E_+^2`$. The retarded roots $`a=\sqrt{z^2-l}`$ and $`b=\sqrt{z^2-h}`$ have positive imaginary parts for $`\operatorname{Im}z>0`$.

```math
V(z)=\frac{1}{h-l}\int_l^h \sqrt{z^2-t}\,dt
=\frac{2}{3}\left(a+b-\frac{ab}{a+b}\right).
```

For $`v(E)=\operatorname{Re}V(E+i0^+)`$, the width coefficient samples the continuum at the resonance and one linewidth above the onset.

```math
\begin{aligned}
U(z)&=mz+(1-m)V(z),\qquad B_p=1+(\gamma_p/\Omega_p)^2,\\
v_{\rm eff,p}&=\sqrt{v(\Omega_p)^2+v(E_-+\gamma_p)^2},\\
\kappa_p&=\frac{2\gamma_p}{\Omega_p[m\Omega_p+(1-m)v_{\rm eff,p}]},\\
K_p(z)&=\frac{d_p[B_p+\kappa_p\operatorname{Im}U(0)]}
 {B_p-(z/\Omega_p)^2-i\kappa_pU(z)} .
\end{aligned}
```

Here $`m`$ is the metallic fraction and $`d_p`$ is the static weight of pole $`p`$. At $`m=0`$, the intrinsic continuum has zero absorption below $`E_-`$. A separate Drude pole carries the intraband current, and the static dispersion integral uses the regular bound-electron response $`\alpha_{\rm b}`$.

```math
\begin{aligned}
A_D(z)&=-\frac{W_D P_\parallel}{z(z+i\gamma_D)},\\
\operatorname{Re}\alpha_{\rm b}(0)&=\frac{2}{\pi}\int_0^\infty
  \frac{\operatorname{Im}\alpha_{\rm b}(E+i0^+)}{E}\,dE .
\end{aligned}
```

For the intrinsic Drude term, $`E\,\operatorname{Im}A_D(E+i0^+)`$ tends to $`W_D P_\parallel/\gamma_D`$ as $`E\to0^+`$. The grid value at exactly zero records the regular Laurent coefficient $`-W_D P_\parallel/\gamma_D^2`$. A finite observation width instead gives $`A_D(i\eta)=W_D P_\parallel/[\eta(\eta+\gamma_D)]`$.

### 25. Spectral weight and the electron count

For a positive electron count, let $`M`$ be the coefficient of $`-1/z^2`$ in the high-energy expansion of the cell response. The available all-electron oscillator strength $`C`$ and the eigenvalues of $`M`$ have units of eV² Å³.

```math
\begin{aligned}
C&=k_e\,\frac{\hbar^2}{m_e}\left[\sum_i Z_i-Q\right]_+,\\
M&=\sum_p d_p[B_p+\kappa_p\operatorname{Im}U(0)]\Omega_p^2 R_p
  +W_D P_\parallel .
\end{aligned}
```

A trace normalization makes the moment dimensionless before eight successive squarings. With the smooth positive part $`\rho_w`$ of [entry 15](#15-charge-equilibrium), a common multiplier $`f`$ bounds all principal strengths,

```math
\begin{aligned}
\sigma&=C+\operatorname{tr}M,\qquad c=C/\sigma,\\
B&=\left[(M+C I)/\sigma\right]^{256},\qquad b=\operatorname{tr}(B)/3,\\
\Lambda&=\left[b+\sqrt{\tfrac23\lVert B-bI\rVert_F^2+10^{-14}b^2}\right]^{1/256},\\
f&=\frac{c}{c+\rho_{10^{-5}}(\Lambda-2c)},\qquad f M\preceq C I .
\end{aligned}
```

The same bound acts on the excitonic spectrum with the high-energy moment of its bound line and continuum. Each spectrum accounts for the same electrons in the cell.

### 26. Screening by the local electric field

A common reaction field $`D`$ screens the bare response $`A=\sum_p K_p R_p`$. Transition-dependent real vertices $`v_p`$ weight each pole separately in the induced field, giving the second expression below.

```math
A_{\mathrm{scr}}(z)=A(z)[I+D A(z)]^{-1}.
```

```math
\begin{aligned}
L&=\sum_p v_p K_p R_p,\qquad M_q=\sum_p v_p^2 K_p R_p,\\
A_{\mathrm{scr}}&=A-L(I+D M_q)^{-1}D L .
\end{aligned}
```

### 27. Absorption below the interband edge

The window $`s_j`$ selects observed trapezoid intervals at nonnegative energies with quadrature weights $`t_{ja}`$. For predicted and reference absorption $`y_{ja}`$ and $`b_{ja}`$ along axis $`a`$, the uncapped penalty is

```math
\begin{aligned}
s_j&=\operatorname{sigmoid}\left[(E_g-0.25-E_j)/0.05\right],\qquad c_{ja}=s_jt_{ja},\\
\mathcal N&=S\max\left(\sum_{ja}c_{ja},\,0.05n_{\rm axes}\right),\\
L_{\rm edge}&=\frac{1-m}{\mathcal N}
 \sum_j\left[\sum_a c_{ja}y_{ja}
 -\left[\sum_a c_{ja}b_{ja}\right]_+\right]_+ .
\end{aligned}
```

Energies and interval widths are in eV, and the static response scale $`S`$ has a lower bound of one. For a positive cap $`c`$, each eligible spectrum contributes $`c\tanh(L_{\rm edge}/c)`$ to the average.

### 28. Excitonic oscillator strength

The causal pole model places the bound poles at $`\pm E_X-i\gamma_X`$ and the continuum onset at $`E_X+E_b`$. The onset recovers the quasiparticle edge when the bound-state energy floor is inactive. A congruence changes each positive semidefinite residue with independent gains for the periodic and open directions.

```math
\begin{aligned}
K_X(z)&=\frac{d_X(E_X^2+\gamma_X^2)}{E_X^2-(z+i\gamma_X)^2},\\
T_p&=I+(\sqrt{h_p}-1)P_\perp,\quad R_p^X=g_pT_pR_pT_p^{\mathsf T},\\
A_X(z)&=K_X(z)R_X+\sum_{p>1}K_p(z)R_p^X .
\end{aligned}
```

### 29a–c. Second-harmonic generation

For the second harmonic of a pump at $`z`$, the two incident fields sample the same complex propagator. The causal oscillator model combines their amplitudes with the emitted field at $`2z`$ through a normalized intermediate response $`J(0)=1`$.

```math
\begin{aligned}
J(z)&=\frac{\sum_p m_p K_p(z)/d_p}{\sum_p m_p},\\
A_p(z)&=K_p(2z)J(z)^2,\qquad B_p(z)=K_p(z)J(z)J(2z),\\
W_{\mathrm{sym},p}&=\tfrac13 d_p^2(A_p+2B_p),\qquad
W_{\mathrm{mix},p}=d_p(A_p-B_p).
\end{aligned}
```

The weights $`m_p`$ select the intermediate transitions. The two placements coincide at zero frequency, leaving only the fully symmetric tensor with coefficient $`d_p^3`$. Five orthogonal sectors partition the squared norm of the finite-frequency response symmetric in its two input indices.

```math
\|X\|_F^2=\sum_{s=1}^5\|P_s X\|_F^2 .
```

### 30. Electronic and lattice contributions at zero frequency

At fixed strain, the interband tensor at zero frequency supplies the electronic part of the short-circuit response. Each stable mass-weighted mode above the softening interval contributes through its mode charge $`z_\nu`$ and curvature $`\lambda_\nu`$.

```math
A_{\mathrm{el}}^{\mathrm{red}}=\lim_{\omega\to0}\mathrm{Re}A_{\mathrm{inter}}^{\mathrm{red}}(\omega),
\qquad A_{\mathrm{rel}}^{\mathrm{red}}=A_{\mathrm{el}}^{\mathrm{red}}+\Delta A_{\mathrm{ion}}^{\mathrm{red}} .
```

```math
z_\nu=\sum_i Z_i^*\frac{e_{i\nu}}{\sqrt{m_i}},\qquad
\Delta\alpha_\nu=\frac{z_\nu z_\nu^{\mathsf T}}{c_\alpha\lambda_\nu}.
```

The eigenvector $`e_\nu`$ has unit norm in mass-weighted coordinates. Bulk dielectric increments use $`4\pi\Delta\alpha_\nu/V`$, since the electronic term already contains the identity. The [compliance filter](PHYSICS.md#mode-charges-and-the-optical-limit) acts on curvatures in eV/(Å² u), where u is the unified atomic mass unit. Dimensional reduction follows [entry 20](#20-periodic-measure-and-reduced-polarizability).

### 31a–c. Bands and optical matrix elements

In the cell convention, the phase of each orbital block depends on the translation $`\mathbf R`$ of the neighbor cell.

```math
H(\mathbf k)=\sum_{\mathbf R}H(\mathbf R)e^{i\mathbf k\cdot\mathbf R},
\qquad S(\mathbf k)=\sum_{\mathbf R}S(\mathbf R)e^{i\mathbf k\cdot\mathbf R},
```

```math
H(\mathbf k)C_n(\mathbf k)=\varepsilon_n(\mathbf k)S(\mathbf k)C_n(\mathbf k),\qquad C^\dagger S C=I.
```

For $`X=H,S`$, a wave vector derivative in the position gauge brings down the full displacement between orbital centers $`\boldsymbol\tau_i`$ and $`\boldsymbol\tau_j+\mathbf R`$. The residual position matrix $`B^a_{mn}`$ in the eigenstate basis accounts for dipoles beyond the orbital centers.

```math
\begin{aligned}
(X_a)_{ij}={}&\sum_{\mathbf R}\mathrm{i}(\mathbf R+\boldsymbol\tau_j-\boldsymbol\tau_i)_a
  X_{ij}(\mathbf R)e^{i\mathbf k\cdot\mathbf R},\\
\hbar v^a_{mn}={}&C_m^\dagger
 [H_a-\tfrac12(\varepsilon_m+\varepsilon_n)S_a]C_n\\
 &+i(\varepsilon_m-\varepsilon_n)B^a_{mn},\\
r^a_{cv}={}&-i\hbar v^a_{cv}/T_{cv},\qquad
 T_{cv}=\varepsilon_c-\varepsilon_v .
\end{aligned}
```

Under $`H\mapsto H+\Delta S`$, the change in $`H_a`$ cancels the change in the mean eigenvalue multiplying $`S_a`$. For a gapped system with spin degeneracy $`g`$ and normalized integration weights $`w_{\mathbf k}`$, vertical transitions give the independent-particle polarizability volume

```math
\alpha_{ab}(z)=k_e g
\sum_{\mathbf k,cv}w_{\mathbf k}
\mathrm{Re}\!\left[(r^a_{cv})^*r^b_{cv}\right]
\frac{2T_{cv}}{T_{cv}^2-z^2}.
```

### 32a–b. Lattice dynamics and polar scattering

For a normal mode $`\nu`$ of the [dynamical matrix](#4-hessian-and-dynamical-matrix), $`\partial_\nu`$ includes the displacement amplitude of the zero-point vibration. For states $`m`$ at $`\mathbf k+\mathbf q`$ and $`n`$ at $`\mathbf k`$, the short-range vertex in the comoving frame uses the symmetric metric derivative.

```math
\begin{aligned}
g^{\rm SR}_{mn\nu}
&=C_m^\dagger[\partial_\nu H-\tfrac12(\varepsilon_m+\varepsilon_n)\partial_\nu S]C_n,\\
\delta g_{mn\nu}&=-(\varepsilon_m-\varepsilon_n)C_m^\dagger K_\nu C_n .
\end{aligned}
```

An inelastic transition in a fixed electronic frame also probes the orbital connection $`K_\nu`$ through $`\delta g`$. For `epc_lab_frame=1`, the translational generator $`T_\nu`$ supplies the approximation

```math
K_\nu^{\rm tr}=\tfrac12\left[S(\mathbf k+\mathbf q)T_\nu+T_\nu S(\mathbf k)\right].
```

The adjoint of a complex-mode perturbation exchanges the electronic endpoints and reverses the phonon wave vector. The connection correction vanishes at equal energies, while a general inelastic transition also depends on deformation of the orbitals.

In the absence of mobile carriers, the small-wave-number behavior of the longitudinal potential depends on the periodic dimension. For wire radius $`R`$ and wave number $`Q`$, the dipole factor multiplying the Green function gives

```math
Q V_d(Q)\ \sim\
\begin{cases}
Q|\log(QR)|&d=1,\\
\mathrm{constant}&d=2,\\
1/Q&d=3.
\end{cases}
```

For a sheet with normal $`\hat{\mathbf n}`$, define $`\mathbf Q=\mathbf q+\mathbf G`$, $`Q=\|\mathbf Q\|>0`$ and $`z_i=\hat{\mathbf n}\cdot(\boldsymbol\tau_i-\overline{\boldsymbol\tau})`$. In the dipole approximation with scalar range $`\xi`$, the source of a normal field and its value at an orbital center carry opposite phases,

```math
\begin{aligned}
s^\perp_{a\beta}&=iQ(\hat{\mathbf n}^{\mathsf T} Z_a^*)_\beta
  e^{-i\mathbf Q\cdot\boldsymbol\tau_a},\\
b_i^\perp&=Qz_i e^{i\mathbf Q\cdot\boldsymbol\tau_i},\\
W^\perp&=-\frac{2\pi k_e}{A_{\rm sheet} Q}e^{-Q^2/(4\xi)} .
\end{aligned}
```

The negative weight lowers the squared frequency of a mode carrying a normal dipole. An orbital centered on the mean plane samples zero odd potential even when the normal term changes the vibrational curvature. The [full contraction](QUANTUM_BAND_AND_EPC.md#normal-dipoles-in-a-sheet) uses the same projected source for the force constants and the scattering potential.
