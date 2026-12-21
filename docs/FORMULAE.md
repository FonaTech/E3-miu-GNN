# Equations and implementation

**Yufeng Zhan and Guohua Hu**

The equations below relate the [physical observables](PHYSICS.md) to the corresponding functions and classes. The [source map](SOURCE_MAP.md) locates each implementation in the full kernel and in the topic directories.

---

## Equation index

| Section | Physical quantity or operation | Source definitions |
| --- | --- | --- |
| 1–2 | Euclidean symmetry and bond directions | [`FastEquivariantBlockO3`](../kernel/03_backbone/05_interaction.py#L3) · [`EquivariantEdgeReadout`](../kernel/04_geometry/02_state.py#L70) |
| 3–4 | Local energy and conservative forces | [`PESCoreSocket`](../kernel/04_geometry/05_energy_sockets.py#L3) · [`_hamiltonian_energy`](../kernel/04_geometry/03_registry.py#L196) |
| 5–6 | Stress in a wire, sheet or bulk crystal | [`PeriodicGeometry.project_stress`](../kernel/04_geometry/01_geometry.py#L157) · [`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L516) |
| 7–8 | Dipole and polarizability in an electric field | [`_permanent_field_energy`](../kernel/04_geometry/03_registry.py#L201) · [`_induced_energy`](../kernel/04_geometry/03_registry.py#L208) |
| 9 | Positive semidefinite polarizabilities | [`StaticEMSocket._gram`](../kernel/04_geometry/05_energy_sockets.py#L270) · [`UniversalRank2Residue`](../kernel/05_response/01_electronic_prior.py#L451) |
| 10–11 | Dipole and Born effective charges | [`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L516) |
| 12 | Charge redistribution under different boundary conditions | [`DifferentiableQEq`](../kernel/11_energy/03_electrostatics.py#L383) · [`_gaussian_open_green`](../kernel/11_energy/03_electrostatics.py#L285) · [`_wire_ewald`](../kernel/11_energy/03_electrostatics.py#L72) |
| 13 | Total charge constraint | [`DifferentiableQEq._neutral_helmert_basis`](../kernel/11_energy/03_electrostatics.py#L411) |
| 14 | Induced dipoles and Thole damping | [`SelfConsistentPolarization`](../kernel/11_energy/04_polarization.py#L3) |
| 15 | Charge-dependent dispersion | [`D4DispersionSocket`](../kernel/04_geometry/05_energy_sockets.py#L129) · [`_periodic_d4_energy`](../kernel/11_energy/06_dispersion.py#L99) |
| 16a–b | Exchange, magnetic anisotropy and spin–orbit coupling | [`SpinHamiltonianSocket`](../kernel/05_response/06_response_sockets.py#L135) |
| 17–18 | Coupling through invariant feature modulation | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186) · [`MixedGranularityE3GNN.forward`](../kernel/11_energy/10_coupled_model.py#L516) |
| 19–19a | Observation masks, training loss and checkpoint selection | [`_train_dual_layer_impl`](../kernel/15_execution/03_training_loop.py#L3) · [`_validation_score_terms`](../kernel/13_training/01_configuration.py#L558) · [`WavefunctionHamiltonianHead`](../kernel/11_energy/07_magnetism.py#L136) |
| 20 | Periodic measure and polarizability | [`PeriodicGeometry.measure`](../kernel/04_geometry/01_geometry.py#L146) · [`UniversalOpticalKernel.project`](../kernel/05_response/04_optical_kernel.py#L300) |
| 21 | Charge per atom and cell replication | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186) |
| 22 | Reference energies for multiple data sources | [`_solve_reference_offset_table`](../kernel/02_archives/01_energy_references.py#L77) · [`UniversalL1Potential.reference_energy_delta`](../kernel/11_energy/01_potential.py#L246) |
| 23 | Mandel stiffness and internal relaxation | [`ElasticTensorKernel`](../kernel/04_geometry/04_elasticity.py#L135) · [`_stiffness_label_is_stable`](../kernel/13_training/06_elastic_systems.py#L500) · [`_relaxed_stiffness`](../kernel/13_training/05_force_weights.py#L272) |
| 24 | Interband onset and spectral broadening | [`_retarded_threshold`](../kernel/05_response/03_causal_response.py#L3) · [`_causal_interband_kernel`](../kernel/05_response/03_causal_response.py#L27) |
| 25 | All-electron bound on oscillator strength | [`_electron_capacity`](../kernel/05_response/02_residues.py#L437) · [`_oscillator_factor`](../kernel/05_response/02_residues.py#L415) |
| 26 | Local-field screening | [`_ipa_material_field`](../kernel/05_response/03_causal_response.py#L819) · [`_ipa_modal_vertices`](../kernel/05_response/03_causal_response.py#L843) · [`_ipa_material_screen`](../kernel/05_response/03_causal_response.py#L866) |
| 27 | Excess absorption below the onset | [`_subgap_interband_absorption_loss`](../kernel/13_training/08_optical_losses.py#L112) |
| 28 | Excitonic response and resonant reference frames | [`ExcitonBSESocket`](../kernel/05_response/06_response_sockets.py#L74) · [`_bse_residues`](../kernel/05_response/03_causal_response.py#L624) · [`_bse_resonant_grid`](../kernel/05_response/03_causal_response.py#L206) |
| 29a–c | Second-harmonic response and tensor symmetry | [`UniversalRank3Residue`](../kernel/05_response/02_residues.py#L76) · [`_shg_bond_response`](../kernel/05_response/02_residues.py#L37) · [`_shg_frequency_products`](../kernel/05_response/03_causal_response.py#L424) · [`_shg_sector_basis`](../kernel/05_response/05_objectives.py#L523) |
| 30 | Static electronic and ionic response | [`_close_static`](../kernel/06_orbitals/01_angular_couplings.py#L215) · [`IonicPolarizabilityHead`](../kernel/05_response/02_residues.py#L263) |
| 31a–c | Bloch states, interband transitions and optical spectra | [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) · [`BandOpticalBaselineSolver`](../kernel/08_screening/06_baseline.py#L3) · [`CollectiveOpticalResidues`](../kernel/07_transitions/03_collective_residues.py#L4) |
| 32a–b | Phonons and electron–phonon scattering | [`ExactADSupercellEngine`](../kernel/09_hamiltonian/06_differentiation.py#L3) · [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) · [`ElectronPhononSocket`](../kernel/05_response/06_response_sockets.py#L184) |

---

## Atomic interactions and energy derivatives

### 1–2. Relative displacements and tensor channels

A bond to a periodic image carries a displacement $`\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i`$. Under a Euclidean motion $`\mathbf r\mapsto R\mathbf r+\mathbf t`$, the bond transforms as $`\mathbf d_{ij}\mapsto R\mathbf d_{ij}`$. The atomic state transforms by

```math
s\mapsto s,\quad \mathbf v\mapsto R\mathbf v,\quad
\mathbf a\mapsto\det(R)R\mathbf a,\quad
T^{(\ell)}\mapsto R^{\otimes\ell}T^{(\ell)} .
```

The last rule applies to the even rank-two tensor and the optional odd rank-three tensor. The [interaction block](../kernel/03_backbone/05_interaction.py) uses radial functions and invariant gates. The default cutoff and its first two derivatives vanish at the interaction radius. [Directed-edge reversal](../kernel/04_geometry/02_state.py) separately exchanges the two sites of a bond.

### 3–6. Total energy, forces and stress

The function `_hamiltonian_energy` sums the active contributions. In the branch with source-specific reference offsets, the local term and its contribution to the total energy take the following form.

```math
E_{\mathrm{tot}}
= E_{\mathrm{PES}}
+ E_{\mathrm{QEq,local}}
+ E_{\mathrm{Coulomb/Ewald}}
+ E_{\mathrm{D4}}
+ E_{\mathrm{spin}}
+ E_{\mathrm{resp}},
```

```math
E_{\mathrm{PES}}
= \sum_i \left[E_{z_i}^{(0)} + \Delta E_{s, z_i} + f_E(\mathbf{s}_i)\right],
\qquad
\mathbf{F}_i = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{R}_i},
```

```math
\boldsymbol{\sigma}^{(d)}
= \frac{c_d}{M_d}\,\mathbf{P}_{\parallel}\,
\mathrm{sym}\!\left(\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}}\right)\mathbf{P}_{\parallel}.
```

The [stress units](PHYSICS.md#mechanical-normalization) follow from the pair $`(M_d,c_d)`$. Bulk crystals use $`(V,1)`$, sheets use $`(A,16.02176634)`$ and wires use $`(L,1)`$.

### 7–11. Electric field, polarizability, dipole and Born effective charge

The expansion in a static electric field $`\boldsymbol{\mathcal E}`$ uses a polarizability in energy per squared field. For the volume convention, the conversion factor is `ALPHA_VOLUME_TO_EV_PER_FIELD2`.

```math
E(\mathbf{R}, \boldsymbol{\mathcal{E}})
= E_{\mathrm{tot}}(\mathbf{R},\mathbf 0)
- \boldsymbol{\mu}^{(0)}(\mathbf{R})\cdot\boldsymbol{\mathcal{E}}
- \frac{1}{2}\boldsymbol{\mathcal{E}}^{\mathsf{T}}\boldsymbol{\alpha}(\mathbf{R})\boldsymbol{\mathcal{E}}
+ \mathcal{O}\!\left(\|\boldsymbol{\mathcal{E}}\|^3\right).
```

The Gram factorization in `StaticEMSocket` gives positive semidefinite local polarizabilities. The cell sum below describes the local contribution before charge redistribution and mutual induction.

```math
\mathbf{L}_i = a_i\,\mathbf{I} + b_i\,\mathbf{P}_{\perp} + c_i\,\mathbf{T}_i^{(2)},
\qquad
\boldsymbol{\alpha}_i = \mathbf{L}_i \mathbf{L}_i^{\mathsf{T}} \succeq 0,
\qquad
\boldsymbol{\alpha}_{\mathrm{local}} = \sum_i \boldsymbol{\alpha}_i.
```

The total dipole follows from the electric-field derivative. The expression for the Born effective charge uses the same choice of polarization branch.

```math
\boldsymbol{\mu}=-\frac{\partial E_{\mathrm{tot}}}{\partial\boldsymbol{\mathcal E}},
\qquad
Z^*_{i,\alpha\beta} = \frac{\partial \mu_\alpha}{\partial R_{i\beta}}.
```

### 12–13. Charge equilibration in a neutral basis

For each graph, QEq minimizes

```math
E_{\mathrm{QEq}}(\mathbf{q})
= \boldsymbol{\chi}^{\mathsf{T}}\mathbf{q}
+ \frac{1}{2}\mathbf{q}^{\mathsf{T}}\mathbf{H}\mathbf{q}
+ \boldsymbol{\phi}_{\mathrm{ext}}^{\mathsf{T}}\mathbf{q},
\qquad
\mathbf{H} = \mathrm{diag}(\boldsymbol{\eta}) + \mathbf{K}^{(d)},
\qquad
\mathbf{1}^{\mathsf{T}}\mathbf{q} = Q_{\mathrm{tot}}.
```

The columns of the Helmert matrix $`B`$ span the charge-neutral subspace. They obey $`\mathbf 1^\mathsf T B=0`$ and $`B^\mathsf T B=I`$. A uniform reference charge $`\mathbf q_0=(Q_{\mathrm{tot}}/N)\mathbf 1`$ gives the reduced system

```math
\mathbf{q}^* = \mathbf{q}_0 + \mathbf{B}\mathbf{z}^*,
\qquad
\left(\mathbf{B}^{\mathsf{T}}\mathbf{H}\mathbf{B}\right)\mathbf{z}^*
= -\mathbf{B}^{\mathsf{T}}\left(\mathbf{H}\mathbf{q}_0 + \boldsymbol{\chi} + \boldsymbol{\phi}_{\mathrm{ext}}\right).
```

The [electrostatic kernel](../kernel/11_energy/03_electrostatics.py) depends on the number of periodic lattice directions. The available paths include an open Gaussian kernel, a wire sum, a slab correction and bulk Ewald summation.

### 14. Thole damping and induced dipoles

The reduced separation is $`u_{ij} = r_{ij}/(\alpha_i \alpha_j)^{1/6}`$. The damping factors $`f_3 = 1 - e^{-a u_{ij}^3}`$ and $`f_5 = 1 - (1 + a u_{ij}^3)e^{-a u_{ij}^3}`$ enter the dipole interaction tensor $`\mathbf{T}_{ij} = \frac{k_e}{r_{ij}^3}(3 f_5 \hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}^{\mathsf{T}} - f_3 \mathbf{I})`$. The solution of $`\mathbf{p} = \mathbf{A}(\mathbf{E}_{\mathrm{drv}} + \mathbf{T}\mathbf{p})`$ follows from the symmetric system

```math
\left(\mathbf{I} - \mathbf{A}^{1/2}\mathbf{T}\mathbf{A}^{1/2}\right)\mathbf{x}
= \mathbf{A}^{1/2}\mathbf{E}_{\mathrm{drv}},
\qquad
\mathbf{p} = \mathbf{A}^{1/2}\mathbf{x}.
```

### 15. Molecular and periodic dispersion

With charge equilibration active, the dispersion coefficients use the site charges $`q_i^*`$. The molecular pair sum in `tad-dftd4` extends to lattice images in `_periodic_d4_energy`. The prime excludes each atom’s interaction with itself in the same cell.

```math
E_{\mathrm{D4}}^{(2)}
= -\frac{1}{2}\sum_{A, B, \mathbf{R}}' \sum_{n \in \{6, 8\}}
s_n \frac{C_n^{AB}(q_A^*, q_B^*)}{R_{AB,\mathbf{R}}^n + \left(a_1 R_0^{AB} + a_2\right)^n}.
```

### 16a–b. Pair exchange, anisotropy and time reversal

```math
E_{\mathrm{spin}}
= -\sum_{i < j} J_{ij}\,\mathbf{S}_i\cdot\mathbf{S}_j
+ \sum_i \mathbf{S}_i^{\mathsf{T}}\mathbf{D}_i\mathbf{S}_i
+ \sum_{i < j} \mathbf{D}_{ij}^{\mathrm{DMI}}\cdot\left(\mathbf{S}_i \times \mathbf{S}_j\right),
\qquad
\mathbf{H}_i^{\mathrm{eff}} = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{S}_i}.
```

Here $`\mathbf D_i`$ is symmetric and traceless. With `dmi_exchange_odd` enabled, $`\mathbf D_{ij}^{\mathrm{DMI}}=-\mathbf D_{ji}^{\mathrm{DMI}}`$. The effective field includes the dependence of the local bonding energy on the spins through feedback.

### 17–18. Bounded feature modulation

The [feedback calculation](COUPLING.md) maps the charge, potential and spin invariants to coefficients $`g_s,h_s,g_t`$. For $`b_c(x)=x/\sqrt{1+(x/c)^2}`$ the active update is

```math
s\leftarrow(1+0.25\tanh g_s)s+b_5(h_s),\qquad
X\leftarrow(1+0.25\tanh g_t)X .
```

One directional gain acts on every component of the channel. The physical activity mask selects the update or the identity map. An independent observation mask selects the components that enter the training loss.

### 19–19a. Training loss and model selection

Let $`m_t`$ select the observed entries for target $`t`$ in a batch. Write $`\mathcal T`$ for the active training terms and $`\mathcal V`$ for the terms used to select a checkpoint. The weighted loss and the validation score are

```math
\mathcal L_{\mathrm{train}}=\sum_{t\in\mathcal T} w_t\mathcal L_t(\hat y_t,y_t;m_t),
\qquad
S_{\mathrm{val}}=\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V}d_t .
```

For an ordinary mean absolute error, $`d_t=\mathrm{MAE}_t/s_t`$ with fixed scale $`s_t`$ from `VALIDATION_MAE_SCALES`. The [selection rule](../kernel/13_training/01_configuration.py#L558) uses a dimensionless robust error where available. Each selected quantity contributes once, independently of the size of its training weight.

With `legacy_wf_head=True`, the wavefunction loss expresses the predicted Hamiltonian in the reference eigenbasis $`U_g^{\mathrm{ref}}`$,

```math
\widetilde H_g=(U_g^{\mathrm{ref}})^\dagger \widehat H_g U_g^{\mathrm{ref}}.
```

The diagonal and strict upper triangle have separate error normalizations.

---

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
d_s=m_s^{-1}\mathbf 1^\mathsf T(y_s-X_s b).
```

The deviations for the represented elements solve a regularized least-squares problem,

```math
(X_s^\mathsf T X_s+\lambda_s I)u_s=X_s^\mathsf T[y_s-X_s(b+d_s\mathbf 1)].
```

The offset $`\Delta E_{s,Z}=d_s+u_{sZ}`$ uses $`u_{sZ}=0`$ for an element absent from the fitted group. A group with only one example supplies the common shift alone.

### 23. Sheet stiffness and internal relaxation

The [elastic tensor](../kernel/04_geometry/04_elasticity.py#L135) contains two scalars, two traceless second-rank tensors and one fourth-order harmonic. The [sheet projection](../kernel/04_geometry/04_elasticity.py#L3) restricts all four indices to the periodic plane and divides by its area $`A`$. For orthonormal in-plane vectors $`u,v`$, the Mandel basis is

```math
B_1=u\otimes u,\qquad B_2=v\otimes v,\qquad
B_3=(u\otimes v+v\otimes u)/\sqrt{2}.
```

The sheet matrix in N/m is $`C_{ab}=16.02176634\, B_a:\mathcal C:B_b`$ for $`\mathcal C`$ in eV/Å². Its eigenvalues measure the stiffness along orthogonal strain modes. The [stability test](../kernel/13_training/06_elastic_systems.py#L500) selects reference labels for a stress–strain consistency calculation. For complete labels it tests the symmetry and the minimum eigenvalue of the symmetric part. Partial labels supply diagonal checks in fully observed rows.

A separate [energy calculation](../kernel/13_training/05_force_weights.py#L272) eliminates the internal displacements $`x`$ at a stable stationary point. With $`U`$ the cell energy, $`K=U_{xx}`$ and $`\Xi=U_{x\varepsilon}`$, the relaxed stiffness in energy per periodic measure is

```math
C_{\mathrm{rel}}=C_{\mathrm{cl}}-\frac{\Xi^\mathsf T K^+\Xi}{M_d},
\qquad C_{\mathrm{cl}}=\frac{U_{\varepsilon\varepsilon}}{M_d}.
```

The inverse acts on the stable internal modes after projection of rigid translations. Their relaxation lowers the strain energy by a nonnegative quadratic form.

### 24. Interband onset and linewidth

Write $`z=\omega+i\eta`$ in photon-energy units. The [retarded threshold](../kernel/05_response/03_causal_response.py#L3) averages a square root over the interval $`[l,h]`$ of squared onset energies. The roots $`a=\sqrt{z^2-l}`$ and $`b=\sqrt{z^2-h}`$ have positive imaginary parts for $`\operatorname{Im}z>0`$. Integration gives

```math
V(z)=\frac{1}{h-l}\int_l^h \sqrt{z^2-t}\,dt
=\frac{2}{3}\left(a+b-\frac{ab}{a+b}\right).
```

For pole $`p`$ of energy $`E_p`$ and width $`\Gamma_p`$, denote the metal fraction by $`m`$. The [oscillator](../kernel/05_response/03_causal_response.py#L27) combines Ohmic damping with the continuum,

```math
K_p(z)=\frac{N_p}
{\beta_p-(z/E_p)^2-i d_p[mz+(1-m)V(z)]},\qquad
\beta_p=1+(\Gamma_p/E_p)^2 .
```

The [coefficients](../kernel/05_response/02_residues.py#L390) fix the damping at the pole and the intrinsic static weight $`D_p=K_p(0)`$,

```math
d_p=\frac{2\Gamma_p}{E_p[mE_p+(1-m)\operatorname{Re}V(E_p+i0^+)]},
\qquad
N_p=D_p[\beta_p+d_p(1-m)\operatorname{Im}V(0)] .
```

For $`m=0`$ and $`0<\omega<\sqrt l`$, $`V(\omega+i0^+)`$ is imaginary and the continuum contributes a real shift. A finite observation width samples the response above the real frequency axis.

### 25. Spectral weight and the electron count

The Thomas–Reiche–Kuhn sum rule sets the all-electron scale $`C=N_e e^2\hbar^2/m_e`$ in the code’s electrostatic units. The electron count is $`N_e=\max(\sum_i Z_i-Q,0)`$. Let $`M`$ be the positive semidefinite coefficient of $`-1/z^2`$ in the cell polarizability. The [common scale factor](../kernel/05_response/02_residues.py#L415) for $`C>0`$ is

```math
f(M)=\frac{C}{[C^8+\operatorname{Tr}(M^8)]^{1/8}},
\qquad f(M)\lambda_{\max}(M)\le C.
```

The inequality follows from $`\operatorname{Tr}(M^8)\ge\lambda_{\max}(M)^8`$. Unresolved transitions may carry the remaining spectral weight. For zero capacity the implementation sets the factor to zero.

### 26. Screening by the local electric field

The independent-particle response is $`A(z)=\sum_p K_p(z)R_p`$. Let $`D\succeq0`$ be the static local-field kernel. With a common charge vertex, the screened response in the random phase approximation is

```math
A_{\mathrm{scr}}(z)=A(z)[I+D A(z)]^{-1}.
```

For real [mode-dependent vertices](../kernel/05_response/03_causal_response.py#L843) $`v_p`$, the mixed response $`L`$ and charge response $`M_q`$ enter the [Dyson equation](../kernel/05_response/03_causal_response.py#L866) in a fixed matrix order,

```math
L=\sum_p v_p K_p R_p,\qquad M_q=\sum_p v_p^2 K_p R_p,
\qquad A_{\mathrm{scr}}=A-L(I+D M_q)^{-1}D L .
```

At zero frequency, $`A_{\mathrm{scr}}(0)\preceq A(0)`$. At high frequencies the correction is of order $`z^{-4}`$, which leaves the leading oscillator moment unchanged.

### 27. Absorption below the interband edge

The [spectral loss](../kernel/13_training/08_optical_losses.py#L112) compares the imaginary part of the calculated response with the tail of a broadened reference. Write $`w_{ia}`$ for the trapezoidal weight of energy $`\omega_i`$ along direction $`a`$. Only intervals observed at both endpoints contribute. A smooth window concentrates the sum below onset $`E_g`$,

```math
s_i=\operatorname{sigmoid}[(E_g-\delta_m-\omega_i)/\delta_w].
```

For one eligible sample, the uncapped loss is

```math
\mathcal L_{\mathrm{gap}}=
\frac{1-m}{\mathcal N}
\sum_i\left[\sum_a w_{ia}s_i
  \left(\operatorname{Im}\chi_{aa}(\omega_i)-b_{ia}\right)\right]_+ .
```

Here $`b_{ia}`$ is the measured tail when the observed trace is positive, and zero otherwise. The normalization $`\mathcal N`$ contains the weighted window width and a static response scale. The window and scale remain fixed in the backward pass.

### 28. Excitonic oscillator strength

The Bethe–Salpeter equation (BSE) branch [transforms](../kernel/05_response/03_causal_response.py#L624) a positive residue $`R_p`$ using learned scalars $`g_p,h_p`$ and the transverse projector $`P_\perp`$,

```math
T_p=I+\left[\exp(2\tanh(h_p/4))-1\right]P_\perp,\qquad
R_p^{\mathrm{BSE}}=\exp[4\tanh(g_p/4)]\,T_p R_p T_p^\mathsf T .
```

The congruence preserves positive semidefiniteness and retains the mixed longitudinal and transverse components.

### 29a–c. Second-harmonic generation

In the [three-propagator model](../kernel/05_response/03_causal_response.py#L424), $`J`$ is the normalized virtual transition amplitude with $`J(0)=1`$. The output and input placements of pole $`p`$ give $`A_p=K_p(2z)J(z)^2`$ and $`B_p=K_p(z)J(z)J(2z)`$. The fully symmetric and mixed components have weights

```math
W_{\mathrm{sym},p}=\frac{D_p^2}{3}(A_p+2B_p),\qquad
W_{\mathrm{mix},p}=D_p(A_p-B_p).
```

At $`z=0`$, both placements reduce to $`D_p`$. Only the fully symmetric term survives, with weight $`D_p^3`$. The incident legs have width $`\eta`$ and the outgoing leg has width $`2\eta`$.

In the [bond term](../kernel/05_response/02_residues.py#L37), exchanging endpoints reverses both the learned bond coefficient and the odd directional tensor. Their product is independent of the bond orientation convention. Spatial inversion of the material reverses the polar third-rank tensor. Inversion-related contributions cancel in a centrosymmetric structure.

The [orthogonal decomposition](../kernel/05_response/05_objectives.py#L523) resolves the 18 input-symmetric components into blocks of dimension 3, 7, 3 and 5. A further nine coordinates record the part antisymmetric under exchange of the two incident fields. For an arbitrary measured tensor $`X`$ the five projections satisfy

```math
\|X\|_F^2=\sum_{s=1}^5\|P_s X\|_F^2 .
```

### 30. Electronic and lattice contributions at zero frequency

The [static matching calculation](../kernel/06_orbitals/01_angular_couplings.py#L215) applies to the bound-electron spectrum. In the intrinsic zero-width limit,

```math
A_{\mathrm{el}}^{\mathrm{red}}=\lim_{\omega\to0}\operatorname{Re}A_{\mathrm{inter}}^{\mathrm{red}}(\omega),
\qquad A_{\mathrm{rel}}^{\mathrm{red}}=A_{\mathrm{el}}^{\mathrm{red}}+\Delta A_{\mathrm{ion}}^{\mathrm{red}} .
```

The [ionic model](../kernel/05_response/02_residues.py#L263) constructs a cell polarizability $`\sum_i L_i L_i^\mathsf T`$ from internal displacement factors. In three dimensions the electronic term includes the vacuum identity and the ionic contribution is an increment. A free-carrier pole has a singular static susceptibility and is treated separately.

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
