# Electronic bands, optical transitions and electron–phonon scattering

**Yufeng Zhan and Guohua Hu**

A displacement changes the orbital overlap between neighbouring atoms. The same displacement also changes the local energy and the forces on surrounding atoms. E3-miu-GNN uses the first change to describe the electronic transition and the second to determine the vibration that drives it.

The [E(3)-equivariant backbone](WHY_E3_MIU_GNN.md) supplies both calculations with atomic and bond features. The orbital matrix elements and the force constants describe different derivatives and obey different symmetry conditions. They meet in a scattering amplitude between two electronic states.

![Bond orbitals supply the upper electronic path and a supercell calculation supplies vibrational modes along the lower path.](assets/proposal/quantum-band-epc-supercell.png)

*Electronic states and lattice motion.* The upper path forms orbital matrices, Bloch eigenstates and optical transition amplitudes. The lower path follows the atomic displacements into the force constants and normal modes. The final vertex connects electron states whose crystal momenta differ by the phonon wave vector. The gold symbol represents screening by mobile carriers.

## From bond geometry to electronic states

The [band Hamiltonian](../kernel/09_hamiltonian/03_band_socket.py#L3) acts on localized orbitals. An orbital block connects site $`i`$ in a reference cell to site $`j`$ translated by integer lattice coordinates $`\mathbf n`$. The [angular coupling tables](../kernel/06_orbitals/01_angular_couplings.py#L52) use real Clebsch–Gordan coefficients to assemble the blocks in the chosen orbital basis.

Reversing the edge exchanges the sites and reverses the translation. The Hamiltonian $`H`$ and overlap $`S`$ satisfy

```math
H_{ij}(\mathbf n)=H_{ji}^{\dagger}(-\mathbf n),\qquad
S_{ij}(\mathbf n)=S_{ji}^{\dagger}(-\mathbf n).
```

The default shell order `spd` gives one scalar, three polar orbitals and five real quadrupolar orbitals per site. Spin–orbit coupling doubles the basis by including two spinor components. Orthogonal Wannier orbitals have $`S(\mathbf k)=I`$. A nonorthogonal basis requires a metric in both the eigenproblem and the displacement derivative.

The hopping graph has its own [cutoff](../kernel/04_geometry/02_state.py#L279). In an orthonormal reference frame, [restrict_operator](../kernel/09_hamiltonian/03_band_socket.py#L9) can taper longer-range reference blocks while retaining low-order Bloch moments. The shell sequence and coordinate frame must agree between the reference blocks and the model.

### Bloch phases and occupied states

The code uses fractional reciprocal coordinates for $`\mathbf k`$ and $`\mathbf q`$. The [Bloch phase](../kernel/06_orbitals/03_bloch_frames.py#L262) contains $`2\pi`$ when paired with integer lattice offsets,

```math
H(\mathbf k)=\sum_{\mathbf n}H(\mathbf n)e^{2\pi i\mathbf k\cdot\mathbf n},
\qquad
S(\mathbf k)=\sum_{\mathbf n}S(\mathbf n)e^{2\pi i\mathbf k\cdot\mathbf n}.
```

For a positive definite overlap, the generalized Hermitian problem admits an orthonormal eigenframe in the overlap metric,

```math
H(\mathbf k) C_n(\mathbf k) = \varepsilon_n(\mathbf k) S(\mathbf k) C_n(\mathbf k),
\qquad C^\dagger S C=I .
```

A path through high-symmetry points shows how bands disperse. An electron count requires a Brillouin-zone quadrature with normalized weights $`w_{\mathbf k}`$. For occupation function $`f`$ and spin multiplicity $`g_s`$, the [chemical potential](../kernel/10_scattering/09_quantum_window.py#L121) satisfies

```math
N_e=g_s\sum_{\mathbf k,n} w_{\mathbf k}
f[\varepsilon_n(\mathbf k)-\mu].
```

The minimum gap on a restricted path may exceed the gap over the full zone. The [distillation loss](../kernel/09_hamiltonian/03_band_socket.py#L34) can treat a sampled gap as an upper bound. It uses the fundamental gap, direct gap and zero-gap logit to train the [electronic prior](OPTICAL_RESPONSE.md#transition-energies-and-electronic-character).

## Optical transitions in the orbital basis

A vertical transition connects an occupied band $`v`$ and an empty band $`c`$ at the same $`\mathbf k`$. The transition energy is $`\varepsilon_c-\varepsilon_v`$. The dipole matrix elements determine which polarizations excite that transition. A phase change of either eigenstate changes an individual amplitude. The product $`r^\alpha_{vc}r^\beta_{cv}`$ cancels the phase in linear response.

The [optical baseline](../kernel/08_screening/06_baseline.py#L3) calculates the linear response in the Kubo–Greenwood formulation. Its [second-harmonic calculation](../kernel/08_screening/06_baseline.py#L127) uses the Aversa–Sipe length gauge. A finite molecular basis can supply full position matrices through [from_position_matrices](../kernel/08_screening/06_baseline.py#L139). Periodic calculations integrate transitions over a wave-vector mesh.

| Representation | Information carried into the spectrum |
| --- | --- |
| [FrozenOpticalTransitions](../kernel/07_transitions/06_frozen_transitions.py#L4) | Transition energies, occupations and matrix elements reusable at different photon energies |
| [ElectronHoleTransitions](../kernel/08_screening/03_electron_hole_pairs.py#L205) | Electron–hole pairs in the active energy window |
| [CollectiveOpticalResidues](../kernel/07_transitions/03_collective_residues.py#L4) | Collective poles and residues for an insulating reference including local fields |
| [BandInlineContext](../kernel/07_transitions/01_band_edges.py#L9) | Electronic features that modify the optical readout during the model evaluation |

Collective residues already include the selected screening interaction. The [optical calculation](../kernel/05_response/04_optical_kernel.py#L387) assembles the cell response before reducing it by the periodic measure. The resulting sheet polarizability refers to area and the bulk dielectric tensor refers to volume.

## From force constants to lattice vibrations

A displacement in one cell changes the forces in other cells. The mixed displacement derivative of the energy is the image-resolved force constant,

```math
\Phi_{0a\alpha,\mathbf n b\beta}
=\frac{\partial^2 E}
{\partial u_{0a\alpha}\,\partial u_{\mathbf n b\beta}} .
```

Here $`a,b`$ label atoms and $`\alpha,\beta`$ are Cartesian directions. A mass-weighted Fourier sum gives the dynamical matrix,

```math
D_{a\alpha,b\beta}(\mathbf q)
=\sum_{\mathbf n}
\frac{\Phi_{0a\alpha,\mathbf n b\beta}}{\sqrt{m_a m_b}}\,
e^{2\pi i\mathbf q\cdot\mathbf n}.
```

An eigenvector gives a normal mode and the eigenvalue gives its squared angular frequency in consistent units. The acoustic sum rule follows from translation invariance. At the zone centre a uniform translation leaves all internal distances unchanged.

### Short-range and coupled derivatives

The [supercell differentiation engine](../kernel/09_hamiltonian/06_differentiation.py#L3) resolves the local interaction across lattice images. A mode calculation can apply derivatives to selected displacements without storing every component of a supercell Hessian.

The [coupled force constants](../kernel/09_hamiltonian/05_force_constants.py#L148) include the response of the active energy terms to the displacement. For example, charge equilibration allows site charges to redistribute under the same total-charge constraint. A finite-displacement comparison must use the same supercell, electrostatic boundary condition and charge.

In a polar bulk insulator, the longitudinal limit at the zone centre depends on the direction of approach. At $`\mathbf q=0`$, the [direction argument](../kernel/09_hamiltonian/05_force_constants.py#L225) selects this boundary term for the three-dimensional short-circuit calculation. The Born charges and electronic dielectric tensor determine its magnitude.

A [curvature objective](../kernel/14_quantum_training/04_phonon_losses.py#L3) can compare the action of the dynamical matrix on probe displacements. The trace $`\operatorname{Tr}D=\sum_\nu\omega_\nu^2`$ constrains a spectral moment. Different mode distributions can share that moment.

## Electron–phonon matrix elements

A phonon of wave vector $`\mathbf q`$ connects an initial state $`(n,\mathbf k)`$ to a final state $`(m,\mathbf k+\mathbf q)`$. The amplitude contains a short-range deformation term and a long-range electric field. Their relative phase matters because the [scattering calculation](../kernel/10_scattering/07_scattering_matrix.py#L3) combines the amplitudes before taking the squared modulus.

### Displacement derivative in a nonorthogonal basis

Let $`e_{a\alpha,\nu}`$ be a mass-weighted normal-mode eigenvector for a mode of positive angular frequency $`\omega_\nu`$. Define the derivative along its zero-point displacement as

```math
\partial_\nu=\sum_{a\alpha}
\sqrt{\frac{\hbar}{2m_a\omega_\nu(\mathbf q)}}\,
e_{a\alpha,\nu}(\mathbf q)\frac{\partial}{\partial u_{a\alpha}(\mathbf q)} .
```

Write $`C_m`$ and $`C_n`$ for the outgoing and incoming electronic eigenvectors. In the symmetric convention for the overlap derivative, the short-range electronic matrix element is

```math
g^{\mathrm{SR}}_{mn\nu}
=C_m^\dagger\left[
\partial_\nu H-\frac{\varepsilon_m+\varepsilon_n}{2}\partial_\nu S
\right] C_n .
```

The overlap term accounts for the changing basis. It vanishes in a fixed orthonormal frame. A common shift $`H\mapsto H+\Delta S`$ adds $`\Delta\partial_\nu S`$ to the first term. The energy shift in the second term cancels it, leaving the matrix element independent of the energy zero.

The [differentiation routine](../kernel/09_hamiltonian/06_differentiation.py#L271) acts separately on the real and imaginary displacement patterns. Two Jacobian–vector products recover the complex response. The argument `include_overlap=True` returns both derivatives.

| `epc_ad_mode` | Training | Inference of the short-range vertex |
| --- | --- | --- |
| `head` or `None` | Fit the three-centre readout | Evaluate the fitted readout |
| `hybrid` | Fit the three-centre readout | Differentiate the orbital blocks |
| `exact` | Inference only | Differentiate the orbital blocks |

The [execution plan](../kernel/10_scattering/06_scattering_plan.py#L3) also distinguishes a request for phonon frequencies alone. Training can use occasional derivative probes to constrain the fitted readout. The settings `epc_warmup_epochs`, `epc_q_samples` and `epc_anchor_interval` control the schedule.

### The macroscopic electric field

Polar motion induces charge through the Born effective charges. The associated interaction depends on the dimension of the periodic subspace. Write $`\mathbf Q`$ for a **Cartesian** reciprocal vector, $`Q=\|\mathbf Q\|`$ and $`\kappa_d`$ for the free-carrier contribution to the inverse interaction. For nonzero $`Q`$, the [Coulomb factors](../kernel/10_scattering/01_polar_response.py#L310) before the common electrostatic and range factors are

```math
\begin{aligned}
V_3&=\frac{4\pi}{\mathbf Q^\mathsf T\varepsilon_\infty\mathbf Q+\kappa_3},\\
V_2&=\frac{2\pi}{Q+2\pi\mathbf Q^\mathsf T\alpha^{(2)}\mathbf Q+\kappa_2},\\
V_1&=\frac{2K_0(QR)}
{1+2K_0(QR)(\mathbf Q^\mathsf T\alpha^{(1)}\mathbf Q+\kappa_1)} .
\end{aligned}
```

Here $`R`$ is the effective wire radius and $`K_0`$ is the modified Bessel function of the second kind. The [electronic response](OPTICAL_RESPONSE.md#electronic-and-ionic-response) enters as a dielectric tensor in bulk, polarizability per area in a sheet and polarizability per length in a wire.

In an insulator without mobile carriers, the dipole numerator supplies one power of $`Q`$. The bulk Fröhlich amplitude can grow as $`1/Q`$, while the sheet amplitude approaches a finite directional limit. The zero reciprocal component is set to zero at the zone centre. Small nonzero wave vectors resolve the limit.

The macroscopic potential contains the amplitude factor $`1-p_{\mathrm{metal}}`$. The setting `frohlich_metal_gate` controls the additional carrier contribution in the denominator. An explicit [density derivative](../kernel/10_scattering/01_polar_response.py#L282) $`\partial n/\partial\mu`$ can supply the carrier response of a doped semiconductor.

## Evaluation on a wave-vector mesh

[QuantumWindowEngine](../kernel/10_scattering/09_quantum_window.py#L3) works with one structure in evaluation mode. Activate `band_hamiltonian` for electronic states and `epc_socket` for scattering before constructing the engine.

| Calculation | Method and inputs |
| --- | --- |
| Occupation | [fermi_level](../kernel/10_scattering/09_quantum_window.py#L121) uses a mesh, electron count and temperature |
| Selected states | [bands](../kernel/10_scattering/09_quantum_window.py#L165) selects band indices or an energy interval |
| Repeated phonon calculations | [prepare_force_constants](../kernel/10_scattering/09_quantum_window.py#L202) reuses force constants for the same geometry |
| Displacement response | [harmonic_response](../kernel/10_scattering/09_quantum_window.py#L233) applies the operator at a specified wave vector |
| Mode selection | [phonons](../kernel/10_scattering/09_quantum_window.py#L289) evaluates the requested number of modes |

The [prediction interface](INTERFACES.md#electronic-bands-phonons-and-scattering) reports `g_mnnu_sq` in eV². Its axes are electronic wave vector, phonon wave vector, final band, initial band and mode. The error metric `epc_g_mev` compares magnitudes in meV. The conversion from a squared matrix element is $`10^3\sqrt{|g|^2}`$ when the input uses eV².

## Settings and validation scales

The [model configuration](../kernel/03_backbone/01_configuration.py) specifies the orbital and optical conventions. The [training configuration](../kernel/13_training/01_configuration.py) assigns the weights of observed targets.

| Setting | Constructor default | Interpretation |
| --- | --- | --- |
| `band_cutoff` | `None` | Resolves to a hopping radius of 7.5 Å |
| `orbital_basis_spec`, `orbital_basis` | `None` | [Shell sequence](../kernel/06_orbitals/01_angular_couplings.py#L18), with `spd` as the fallback |
| `enable_soc` | `None` | Spinor blocks when enabled |
| `orthogonal_wannier` | `None` | Identity overlap when enabled |
| `enable_band_optical_baseline` | `False` | Optical calculation from orbital matrix elements |
| `optical_band_inline` | `False` | Electronic features in the optical readout |
| `optical_k_grid`, `optical_band_window_ev` | `6`, `8.0` | Optical mesh and transition energy window |
| `optical_eta_ipa_ev` | `0.08` | One-particle observation width in eV |
| `epc_ad_mode` | `None` | Resolves to `head` |
| `frohlich_metal_gate` | `None` | Additional carrier screening enabled unless explicitly disabled |
| `w_band_hamiltonian`, `w_band_distillation` | `None` | Orbital and gap supervision |
| `w_epc`, `w_epc_gamma` | `None` | Coupling magnitude and linewidth supervision |
| `w_dynamical_matrix`, `w_phonon_trace` | `0.0` | Matrix and spectral-moment supervision |

The [validation scales](../kernel/13_training/01_configuration.py#L290) convert errors in different units to dimensionless contributions for model selection. The following entries are normalization constants.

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

The [dataset guide](DATASETS.md) identifies available labels and their units. The [regression suite](../tests/test_kernel_regression.py) compares Bloch matrices, wave-vector phases, supercell derivatives and polar limits on specified geometries.
