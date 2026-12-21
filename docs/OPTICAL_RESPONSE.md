# Optical response from the static limit to the second harmonic

**Yufeng Zhan and Guohua Hu**

An electric field displaces the electrons of an insulating layer even when its photon energy lies below the absorption edge. The electronic polarizability measures the induced dipole per unit field when all ions remain at their equilibrium positions. Near a resonance, the phase lag of the induced dipole also measures the energy transferred to the electrons. A retarded response connects these observations.

The [`UniversalOpticalKernel`](../kernel/05_response/04_optical_kernel.py#L3) assigns a transition energy, a width and a tensor residue to each group of excitations. The [E(3)-equivariant atomic state](WHY_E3_MIU_GNN.md) determines how these quantities change when the atomic environment deforms or the sample rotates. In Figure 1 the time traces at lower left and the absorption curves at upper right describe the same elementary response. Causality makes each trace vanish before the pulse and links the dispersive and absorptive parts of the spectrum.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

*Figure 1. Optical pathways from an electronic transition.* The independent-particle approximation (IPA) gives the bare spectrum in blue. The random phase approximation (RPA) branch illustrates the change in spectral weight as induced dipoles screen the field. A bound electron–hole pair shifts strength below the continuum in the Bethe–Salpeter equation (BSE) branch. The coral waves illustrate second-harmonic generation (SHG) under identical illumination in structures with different spatial symmetries. Restoring inversion symmetry cancels the electric-dipole signal. The gold line marks the optional constraint on linear spectral weight set by the number of electrons.

## A cell dipole and an optical spectrum

The horizontal axis of each damped trace in Figure 1 measures time since the perturbation began. Take the field to be the real part of a complex amplitude with time dependence exp(−iωt) and photon energy E = ℏω. A causal dipole response vanishes before the perturbation and has the following transform in the upper half of the complex energy plane.

```math
\begin{aligned}
p_i(t)&=\sum_j\int_0^\infty a_{ij}(s)\mathcal{E}_j(t-s)\,ds,\\
A_{ij}(z)&=\int_0^\infty a_{ij}(s)e^{izs/\hbar}\,ds,
\qquad z=E+i\eta .
\end{aligned}
```

Here **p** denotes the induced electric dipole of one cell divided by 4πε₀, where ε₀ is the vacuum permittivity. This convention gives the response tensor A units of volume. [Kubo's formulation of linear response](https://www.jstage.jst.go.jp/article/jpsj1946/12/6/12_6_570/_article) relates complex susceptibilities to fluctuations of the underlying degrees of freedom. The pole model represents this susceptibility by a sum of damped transitions whose energies and strengths depend on the local structure.

For a real response in time, complex conjugation relates each positive photon energy to its negative counterpart. At zero magnetic bias the reciprocal electric response has symmetric Cartesian indices, including its absorptive part. Replacing the transpose with a Hermitian adjoint during symmetrization would remove the absorptive part of a reciprocal spectrum. For incident light with unit polarization vector **e** and positive photon energy E, the dissipated power is proportional to

```math
E\,\mathbf e^\dagger
\frac{A(E)-A(E)^\dagger}{2i}
\mathbf e .
```

Throughout the continuum calculation, the extensive response of a cell scales with the number of identical copies under replication. The local field acts on that cell before the model converts its response to a sheet polarizability or a bulk dielectric tensor.

## Transition energies and electronic character

The highest occupied and lowest empty states that define the fundamental gap occur at different wave vectors in an indirect semiconductor. An optical photon supplies little crystal momentum, restricting a vertical transition to bands at the same wave vector. The lowest vertical transition can therefore cost more energy than the fundamental gap. At an indirect onset, a [phonon can supply the missing momentum](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements).

The [`UnifiedElectronicPrior`](../kernel/05_response/01_electronic_prior.py#L252) assigns separate energies to vertical excitation and the subsequent binding of the electron and hole. The metal probability controls the reported fundamental gap, while the direct gap sets a reference for absorption (Table 1).

| Prior field | Physical interpretation |
| --- | --- |
| `fundamental_gap_pos_ev` | Positive gap conditional on an insulating state |
| `zero_gap_logit`, `zero_gap_prob` | Classification logit and probability after temperature scaling |
| `fundamental_gap_ev`, `band_gap` | Gap after applying the reporting threshold |
| `fundamental_gap_expected_ev` | Positive gap weighted by the insulating probability |
| `direct_gap_ev` | Lowest vertical energy on the primary one-electron axis |
| `ipa_direct_gap_ev`, `optical_onset_ev` | Bare vertical energy used by the continuum branch |
| `qp_direct_gap_ev`, `qp_correction_ev` | Quasiparticle energy and its signed change from the direct gap |
| `exciton_edge_ev`, `bse_native_edge_ev` | Bound-state edge on the quasiparticle and archive axes |

*Table 1. Energies and probabilities in the electronic prior.* Energies are in electronvolts. The independent-particle approximation (IPA) can refer to a different one-electron Hamiltonian from the primary band-gap target.

### Ordering within one Hamiltonian

Let s(x) denote the softplus function and let f and d be scalar outputs in the prior's numerical energy coordinates. In a prior without external band energies, the [positive increment](../kernel/05_response/01_electronic_prior.py#L78) t determines how far the vertical transition lies above the fundamental gap. For negative d, the equivalent expression 2a²/(√(d² + 4a²) − d) avoids subtraction of nearly equal numbers.

```math
\begin{aligned}
s(x)&=\log(1+e^x),\qquad a=\log(2^{1.02}-1),\\
t(t-d)&=a^2,\qquad t=\tfrac12(d+\sqrt{d^2+4a^2}),\\
E_g^+&=s(f)+\epsilon_g,\qquad
E_{\mathrm{dir}}=s(f+t)+\epsilon_g .
\end{aligned}
```

The [gap floor](../kernel/05_response/01_electronic_prior.py#L14) of 0.0001 eV keeps the conditional insulating gap positive even when the softplus output approaches zero. At f = d = 0 the constant a sets the initial direct excess to 0.02 ln 2 eV. The monotonicity of s then preserves the ordering of the two one-electron gaps for any f and d.

A signed correction c acts on the direct coordinate before the softplus map determines the quasiparticle energy. For a sigmoid output r between zero and one, the [transition axis](../kernel/05_response/01_electronic_prior.py#L199) separates the binding energy Eᵦ from the bound-state threshold Eₓ.

```math
\begin{aligned}
E_{\mathrm{QP}}&=s(f+t+c)+\epsilon_g,\\
E_b&=(1-r)E_{\mathrm{QP}},\\
E_X&=\max(E_{\mathrm{QP}}-E_b,\epsilon_X).
\end{aligned}
```

The excitonic floor εₓ of 0.001 eV limits the threshold while leaving the reported binding energy unchanged. A reference calculation with an additional rigid shift can have a different onset even at the same binding energy. For a [band-derived reference](../kernel/05_response/01_electronic_prior.py#L142) the prior starts from the transition energies of the orbital Hamiltonian on its integration mesh. Earlier checkpoints retain their recorded gap convention.

A scalar-relativistic band calculation and one with spin–orbit coupling can disagree even on the presence of a gap. Enabling `independent_ipa` adds opposite increments to the gap coordinates and metal logits assigned to the two Hamiltonians. Within each Hamiltonian the direct-gap constraint holds independently, allowing a gap to open or close between the two descriptions.

### Classifying a metal and driving a current

For a logit u and positive temperature T, the zero-gap probability is the sigmoid of u/T. The [training calibration](MULTISOURCE_AND_CALIBRATION.md) supplies the probability threshold at which the reported gap switches from its positive value to zero. Below that threshold the reported value is the full positive gap, whereas the expectation weights it by the insulating probability.

Changing the reporting threshold alters the class assigned to a borderline structure without changing its optical response. The [carrier gate](../kernel/05_response/01_electronic_prior.py#L355) uses the probability p on the independent-particle axis and a separate carrier threshold. The default carrier threshold is 0.5. The resulting oscillator strength also depends on a positive learned amplitude and the number of atoms in the cell.

```math
g_{\mathrm{car}}=p\,\mathrm{sigmoid}\bigl[12(p-\tau_{\mathrm{car}})\bigr],
\qquad
A_D(z)=-\frac{W_D P_\parallel}{z(z+i\gamma_D)} .
```

The projector P∥ restricts free motion to periodic directions, leaving an isolated molecule without a Drude term. The [finite-resolution evaluation](../kernel/05_response/04_optical_kernel.py#L500) samples the carrier pole at a fixed positive imaginary energy, which regularizes its contribution at zero grid energy. Refining the photon grid changes the sampling of the peak while preserving both the resolution and the carrier relaxation rate. The bound-electron static limit excludes the singular carrier term.

## Absorption at the continuum edge

A single oscillator with frequency-independent damping would absorb even below the onset of a gapped electronic continuum. The [`ScaleInvariantPoleBank`](../kernel/05_response/01_electronic_prior.py#L393) sets the resonance energies, while a common threshold determines the available decay channels.

### Resonance positions, resolution and static weight

Starting from the transition reference E₀, successive positive energy increments place the poles in strictly increasing order. For raw outputs u and v and initial offsets b, the [parameter map](../kernel/04_geometry/04_elasticity.py#L74) uses the following numerical values in electronvolts.

```math
\begin{aligned}
\Omega_p&=E_0+\sum_{j\le p}\bigl[10^{-5}+s(u_j+b_j)\bigr],\\
h_p&=\Omega_p\,s(v_p)/Q_0,\\
\gamma_p&=h_p+\max(\gamma_0,1.5\,\Delta E),\\
d_p&=\left[1+\left((h_p+\gamma_0)/\Omega_p\right)^2\right]^{-1}.
\end{aligned}
```

The upper-case Ω denotes a resonance energy. The static weight d uses the intrinsic floor γ₀, even when the smallest grid spacing ΔE broadens the sampled resonance. This distinction prevents a change in the sampling density from altering the static response of an otherwise identical material. Enabling the oscillator bound also decouples the damping used in its moment calculation from the spectral mesh.

The [linear bank](../kernel/05_response/04_optical_kernel.py#L13) starts with logarithmically spaced increments from 0.10 to 1.60 eV, Q₀ = 6 and γ₀ = 0.08 eV. Smaller steps for the first bound states give the exciton spectrum finer resolution near its edge. The exciton bank uses increments from 0.06 to 1.40 eV and a quality factor 1.5 times the linear value. The second-harmonic bank uses 1.25 times the linear quality factor before training adjusts the individual increments and damping rates.

### Retarded continuum

The [threshold interval](../kernel/05_response/02_residues.py#L390) has half-width σ equal to 15% of the onset energy E₀, clipped to the range 0.04–0.35 eV. Its lower endpoint is E₋ = max(E₀ − σ, 0), while the upper endpoint is E₊ = E₀ + σ. The continuum average over squared onset energies uses the branch with positive imaginary part throughout the upper half-plane.

```math
\begin{aligned}
V(z)&=\frac{1}{E_+^2-E_-^2}
        \int_{E_-^2}^{E_+^2}\sqrt{z^2-t}\,dt,\\
a&=\sqrt{z^2-E_-^2},\qquad b=\sqrt{z^2-E_+^2},\\
V(z)&=\frac{2}{3}\left(a+b-\frac{ab}{a+b}\right).
\end{aligned}
```

Factoring the difference of the endpoint cubes gives the [last expression](../kernel/05_response/03_causal_response.py#L3) without subtracting two large quantities far above threshold. Below E₋ the square root is imaginary throughout the integration interval on the positive real energy axis. Above that edge an increasing fraction of the interval contributes a real part to V, opening the absorptive channel continuously.

The metallic fraction m on the selected energy axis mixes the continuum and Ohmic contributions to U(z). The constants below set the damping at resonance and the normalization at zero frequency.

```math
\begin{aligned}
U(z)&=m z+(1-m)V(z),\\
B_p&=1+(\gamma_p/\Omega_p)^2,\\
b_p&=\frac{2\gamma_p}{\Omega_p\,\mathrm{Re}\,U(\Omega_p)},\\
N_p&=d_p\bigl[B_p+b_p\,\mathrm{Im}\,U(0)\bigr].
\end{aligned}
```

Each pole p in the [interband propagator](../kernel/05_response/03_causal_response.py#L27) uses both quadratures of the same continuum response U.

```math
K_p(z)=\frac{N_p}{B_p-(z/\Omega_p)^2-i b_p U(z)} .
```

Substitution gives Kₚ(0) = dₚ. For an insulator with m = 0 and zero observation width, the continuum contributes a real shift below E₋. At positive frequencies the absorptive numerator has the sign of Re U. At high energy the leading term is −NₚΩₚ²/z². These limits constrain the static polarizability, spectral sign and oscillator strength with the same parameters.

A causal response that vanishes sufficiently rapidly at large complex energy satisfies a dispersion relation. For each reciprocal component, the zero-energy form of the Kramers–Kronig relation is

```math
\mathrm{Re}\,A_{ij}(0)=
\frac{2}{\pi}\int_0^\infty
\frac{\mathrm{Im}\,A_{ij}(E)}{E}\,dE .
```

Restricting the spectral window omits part of that integral, while broadening shifts the evaluation away from the real axis. The [observation rule](../kernel/05_response/03_causal_response.py#L64) accepts zero or a width of at least 0.00001 eV. The first grid sample at E = 0 and nonzero η belongs to z = iη.

## Screening a pair of transitions

A linearly polarized field samples only the projection of the transition dipole along its direction, so a bright transition can vanish upon rotation. The rank-two readout [`UniversalRank2Residue`](../kernel/05_response/01_electronic_prior.py#L451) constructs the Cartesian factor F from learned scalar coefficients, the transverse projector and traceless quadrupoles. The indices i, p and h denote atom, pole and feature channel, respectively.

```math
\begin{aligned}
F_{ip}&=a_{ip}I+b_{ip}P_\perp+\tfrac14\sum_h w_{iph}T_{ih},\\
R_p&=a_{\mathrm{cell}}\sum_iF_{ip}F_{ip}^{\mathsf T},\\
A(z)&=\sum_p K_p(z)R_p .
\end{aligned}
```

Since the cell amplitude is positive, contracting Rₚ along any real direction gives a nonnegative sum of squares. The tensor can carry anisotropy and off-diagonal terms while its absorption along a fixed direction remains nonnegative. Summing over sites makes the polarizability extensive under exact replication.

### Eliminating the induced field

Suppose a cell dipole **p** generates a reaction field −D**p**. The bare response acts on the total local field. Eliminating the induced dipole gives the Dyson equation in the [common-vertex model](../kernel/05_response/03_causal_response.py#L819).

```math
\begin{aligned}
\mathbf p&=A(\boldsymbol{\mathcal E}-D\mathbf p),\\
A_{\mathrm{scr}}&=(I+AD)^{-1}A=A(I+DA)^{-1}.
\end{aligned}
```

This expression also applies to a singular bare polarizability. For a positive semidefinite D, set B equal to the positive square root of A(0). The static expression makes the reduction in each polarization direction explicit.

```math
A_{\mathrm{scr}}(0)=B(I+BDB)^{-1}B
\preceq B^2=A(0).
```

The same matrix calculation preserves the sign of the power absorbed from an external field. Write P = I + DA and let H(X) denote the anti-Hermitian part of X divided by i. For real symmetric D, multiplication by P and its adjoint gives

```math
\begin{aligned}
H(X)&=\frac{X-X^\dagger}{2i},\\
P^\dagger A_{\mathrm{scr}}P&=A+A^\dagger DA,\\
H(A_{\mathrm{scr}})&=P^{-\dagger}H(A)P^{-1}.
\end{aligned}
```

The second term on the middle line is Hermitian, so it drops out of the power balance. A positive semidefinite absorptive part remains positive semidefinite after this change of the local field.

The leading correction to A at high energy is −ADA. It falls as the inverse fourth power of z and leaves the leading oscillator moment unchanged. The learned D scales inversely with cell size. Replicating a sheet in plane scales A and D in opposite directions, preserving DA before any area division.

### Transition-dependent charge vertices

An external electric field and an induced charge fluctuation can couple differently to the same transition. The [modal option](../kernel/05_response/03_causal_response.py#L843) assigns that transition a charge vertex 1 + uₚ. Centering uₚ with static trace weights dₚ Tr Rₚ removes the arbitrary common shift of the vertex.

```math
\begin{aligned}
L(z)&=\sum_p(1+u_p)K_p(z)R_p,\\
M(z)&=\sum_p(1+u_p)^2K_p(z)R_p,\\
A_{\mathrm{scr}}&=A-L(I+DM)^{-1}DL .
\end{aligned}
```

L connects an external dipole to the charge fluctuation and M describes the response in the charge channel. Setting every uₚ to zero recovers the common-vertex equation. The [matrix implementation](../kernel/05_response/03_causal_response.py#L866) retains the order of the factors. It rearranges the difference to preserve precision when screening nearly cancels the bare response.

### A two-pole calculation

Figure 2 uses a [controlled spectrum](assets/scripts/generate_kernel_figures.py#L533) with pole energies of 2.6 and 3.8 eV, widths of 0.18 and 0.25 eV and static weights of 0.65 and 0.35. The nominal edge of 1.8 eV gives a threshold interval from 1.53 to 2.07 eV. The dashed vertical line in panel a marks the lowest allowed continuum energy, well below the first resonance. The gold and purple curves extend into the shaded region as the observation width grows.

![Interband onset, screened resonance shifts, a spectral-weight bound and the absorption loss on a broadened reference.](assets/generated/optical-causal-kernel-and-dyson.png)

*Figure 2. Absorption and screening in a simulated insulator.* Panel a separates the intrinsic absorption threshold from the low-energy tails induced by a finite observation width. Panel b compares the independent-particle approximation (IPA) with two screened random phase approximation (RPA) spectra at a common width of 0.05 eV. In panel c, the largest eigenvalue approaches the Thomas–Reiche–Kuhn (TRK) bound differently for isotropic and strongly anisotropic moments. The shaded region in panel d marks excess absorption relative to a broadened reference, with the dashed window on the right axis.

The static weights sum to unity, so the intrinsic response equals the [in-plane factor](assets/scripts/generate_kernel_figures.py#L583) of 5.5 in model units. For a scalar reaction coefficient D, the exact screened value is 5.5/(1 + 5.5D). Table 2 compares this calculation with the [sampled values](assets/generated/figure_provenance.json).

| D | Intrinsic static response | Real part at zero grid energy with 0.05 eV width | Absorption maximum (eV) |
| ---: | ---: | ---: | ---: |
| 0 | 5.50000 | 5.49832 | 2.60 |
| 0.08 | 3.81944 | 3.81863 | 4.17 |
| 0.22 | 2.48869 | 2.48834 | 4.94 |

*Table 2. Intrinsic and observed in-plane response of the two-pole model.* D has inverse response units. The peak is the grid maximum of the imaginary part on a 0–6 eV mesh with 0.01 eV spacing.

The dashed teal curve in panel b of Figure 2 already has a stronger high-energy peak than its low-energy partner. Increasing D both suppresses the static response and transfers the dominant maximum to a different resonance. Following a single excitation through this change requires tracking its pole and oscillator strength, since the position of the largest peak changes branches.

### Spectral weight and the observed tail

The Thomas–Reiche–Kuhn sum sets an all-electron scale for the coefficient of −1/z². The [electronic moment](../kernel/05_response/02_residues.py#L409) sums the actual high-energy numerators, including the free-carrier coefficient when active. For total charge Q in elementary-charge units, the kernel uses

```math
\begin{aligned}
M_\infty&=\sum_p N_p\Omega_p^2 R_p+W_D P_\parallel,\\
N_e&=\max\left(\sum_i Z_i-Q,0\right),\\
C&=N_e\,\frac{e^2}{4\pi\epsilon_0}\frac{\hbar^2}{m_e}.
\end{aligned}
```

Here C has units of eV² Å³ per cell. A finite band window can omit core and high-energy transitions. The [optional bound](../kernel/05_response/02_residues.py#L415) allows this missing strength by applying a common scale factor to the residues and carrier weight.

```math
f=\frac{C}{\left(C^8+\mathrm{Tr}\left[M_\infty^8\right]\right)^{1/8}} .
```

For positive capacity, the trace of the eighth power bounds the eighth power of the largest moment eigenvalue. This inequality places each scaled eigenvalue below the all-electron limit C, while repeated squaring of rescaled inputs avoids overflow. A strongly anisotropic moment can concentrate almost all its strength in one direction. An isotropic moment shares the constraint between three equal eigenvalues, so the navy curve in Figure 2c approaches 3⁻¹ᐟ⁸, approximately 0.872.

The exciton branch evaluates its own bound after modifying the transition energies and residues. The nonlinear tensor carries other physical units, so a bound on the linear oscillator moment applies only to the linear channels.

The gold and purple tails in Figure 2a illustrate how finite resolution alone produces a signal below the onset. The [excess absorption objective](../kernel/13_training/08_optical_losses.py#L112) compares the interband prediction with the measured or simulated reference at the corresponding resolution. A detached window gives greatest weight to energies below the onset. For a gap estimate G the default profile is

```math
s_j=\mathrm{sigmoid}\left(\frac{G-0.25\,\mathrm{eV}-E_j}{0.05\,\mathrm{eV}}\right).
```

Each diagonal component contributes trapezoids only where both endpoints are observed. Let tⱼₐ sum the half-widths of such intervals touching energy j for Cartesian direction a. The [quadrature coefficients](../kernel/13_training/08_optical_losses.py#L144) include the window sⱼ at nonnegative energies and vanish elsewhere. Write y and b for the predicted and reference absorptive components. The reference enters the loss where its weighted diagonal sum is positive.

```math
\begin{aligned}
c_{ja}&=s_j t_{ja},\qquad M=\sum_{j,a}c_{ja},\\
L_{\mathrm{edge}}&=
\frac{1-p_{\mathrm{metal}}}
{S\max(M,n_{\mathrm{axes}}w)}
\sum_j\left[\sum_a c_{ja}(y_{ja}-b_{ja})\right]_+ .
\end{aligned}
```

Here the positive part acts on the sum over directions. For complete observations this sum measures excess absorption in the trace and is invariant under a rotation. The count of observed axes times the window width w = 0.05 eV sets a lower bound on the normalization interval. The factor S is the magnitude of the mean static diagonal after removal of the vacuum identity in bulk, with a floor of one. A single observation at zero energy carries no information about absorption below the gap.

The [model spectrum in Figure 2d](assets/scripts/generate_kernel_figures.py#L647) contains a Gaussian peak at 1.05 eV with a standard deviation of 0.22 eV. The prediction coincides with the reference near the main resonance but exceeds it throughout the shaded region. For a gap of 2.0 eV the additional peak raises the dimensionless penalty from zero to 0.0996. Differentiation keeps the reference, classification weights and integration window fixed, so the loss acts directly on the predicted excess.

## Bound electron–hole pairs

The purple trace in Figure 1 places several sharp excitations below the dashed continuum onset. Attraction between an excited electron and the hole it leaves behind can bind a pair at these lower energies. The [`ExcitonBSESocket`](../kernel/05_response/06_response_sockets.py#L74) represents this redistribution using a separate sequence of poles above the excitonic edge. This edge is a threshold parameter. The first maximum also depends on transition increments, damping and oscillator strengths.

### Changes in polarization

The [transverse transformation](../kernel/05_response/03_causal_response.py#L624) applies a positive gain gₚ to each residue and a further gain hₚ to motion perpendicular to the periodic subspace. For a sheet or wire,

```math
T_p=I+(\sqrt{h_p}-1)P_\perp,\qquad
R_p^X=g_p T_p R_p T_p^{\mathsf T}.
```

The gains of the in-plane, normal and mixed blocks in a sheet are gₚ, gₚhₚ and gₚ√hₚ, respectively. This congruence preserves positive semidefiniteness even for a tilted layer. Molecules and bulk crystals have no separate transverse rescaling. The [explicit electron–hole calculation](QUANTUM_BAND_AND_EPC.md#electronic-input-to-the-optical-kernel) instead starts from a selected transition basis when the requisite orbital data are available.

### A Hamiltonian for an electron and a hole

An optical dipole can vanish for the lowest bound state of an electron and a hole. A measurement of the binding energy then constrains a state that contributes no peak to the absorption spectrum. Separating the transition energies from the dipole matrix elements lets the model represent this distinction explicitly.

The [electronic basis](../kernel/08_screening/03_electron_hole_pairs.py#L205) contains independent transition energies and extensive Cartesian dipole dyads. The electronic calculation can use a different spin treatment and mesh from the reference for the independent-particle spectrum. Coupling the pairs requires a frozen frame with `optical_axis_policy` set to `electronic` or `calibrate`. The [pair calculation](../kernel/08_screening/06_baseline.py#L23) then has a fixed reference for both the gap and the binding energy.

For `optical_pair_model="ladder"` the [Tamm–Dancoff approximation](../kernel/08_screening/04_excitons.py#L132) retains the forward transitions in a pair Hamiltonian H. Let T be diagonal in the independent transitions, X the matrix of weighted dipoles and D a positive semidefinite exchange interaction. An attractive interaction with strength g couples the columns of Y.

```math
\begin{aligned}
H_0&=T+X D X^{\mathsf T},\\
H&=H_0-gYY^{\mathsf T},\\
Y_{j a}&=X_{j a}\,\frac{b}{b+T_j-T_{\mathrm{dir}}}.
\end{aligned}
```

The [transition weights](../kernel/08_screening/03_electron_hole_pairs.py#L458) use the direct edge of the pair reference on the same energy axis as T. The energy span b is set by `optical_pair_span_ev` and defaults to 0.1 eV. The factor multiplying X approaches unity at the edge and falls to one half at a separation b above it. In the reciprocal representation the real and imaginary parts of the dipoles contribute separate real vectors.

The optical response involves a projection of the resolvent onto the dipole directions. Factoring out the exchange contribution gives

```math
\begin{aligned}
G_0&=(H_0-zI)^{-1},\quad C=Y^{\mathsf T}G_0Y,\\
P&=X^{\mathsf T}G_0X,\quad V=X^{\mathsf T}G_0Y,\\
X^{\mathsf T}(H-zI)^{-1}X
&=P+gV(I-gC)^{-1}V^{\mathsf T}.
\end{aligned}
```

The inverse on the last line acts in three Cartesian dimensions regardless of the number of transitions. A second application of the same identity evaluates the exchange contribution from diagonal denominators. Both factors V use the same complex energy z. Conjugating the transpose would mix the retarded and advanced responses.

For an energy s below the lowest independent transition, H₀ − sI is positive definite. Congruence by its inverse square root gives a sufficient condition for a lower bound on the pair spectrum.

```math
H\succeq sI\quad\mathrm{if}\quad
g\,\lambda_{\max}\left[Y^{\mathsf T}(H_0-sI)^{-1}Y\right]\le 1 .
```

The [interaction strength](../kernel/08_screening/04_excitons.py#L110) uses a smooth upper bound on this eigenvalue from the Schatten norm of order 64. The `projected` option bounds the attractive operator directly, allowing a dark state to set the binding energy. The [orbital option](../kernel/08_screening/04_excitons.py#L281) instead uses a screened operator constructed in the orbital frame.

The [dense comparison](../tests/test_kernel_regression.py#L12315) starts from 17 simulated complex transitions, including a pair at 2.1 eV. It doubles the dimension to represent both real and imaginary parts, then directly solves the full pair system. On 45 energies between 0 and 6 eV, the relative norm difference was 1.82 × 10⁻¹⁵ for the two-sided response at a width of 0.074 eV. For the positive-energy projection alone, the difference was 2.16 × 10⁻¹⁵ at a width of 0.093 eV. The reduction preserves the spectrum of the same optically active pairs under both observation conventions. The [regression report](../tests/test_kernel_regression.py#L12361) identifies these comparisons as `v24_pair_dense_full` and `v24_pair_dense_resonant`.

### A spectrum on a shifted energy axis

Some reference calculations apply a rigid shift to transition energies. The [resonant sampling rule](../kernel/05_response/03_causal_response.py#L206) accepts `bse_resonant_reference` values `kernel`, `direct` and `ipa`. They select the quasiparticle, primary direct or independent-particle reference, respectively. For a reference energy Eᵣ the observation samples the underlying kernel at

```math
E_{\mathrm{sample}}=E_{\mathrm{archive}}+E_{\mathrm{QP}}-E_r .
```

A resonant-only spectrum also omits the negative-energy counterpart. Keeping only half the real or imaginary part would give an incorrect line shape. The [positive-energy projection](../kernel/05_response/03_causal_response.py#L361) uses the same analytic kernel on the imaginary axis.

```math
K_+(z)=\frac{K(z)}{2}
+\frac{z}{\pi}\int_0^\infty
\frac{K(z)-K(ix)}{x^2+z^2}\,dx .
```

The divided difference has a removable singularity at z = iη and x = η. The quadrature shifts its mesh away from this point using the observation width. The intrinsic two-sided spectrum keeps its original static sum.

The [observation width](../kernel/05_response/03_causal_response.py#L223) distinguishes full spectra from resonant data. Zero selects the full kernel, while a positive value of at least 0.00001 eV selects the broadened resonant projection. The training default of −1 requests width inference from training data. The returned `bse_spectrum` and optional `bse_observable_spectrum` preserve the two conventions separately.

## Second-harmonic generation

Two photons of energy E can drive a polarization at 2E. In the electric-dipole approximation the first Cartesian index of the susceptibility selects the emitted polarization. The other indices refer to the two incident fields. At equal input frequencies only their symmetric combination contributes. In a bulk crystal the induced polarization at the second harmonic obeys

```math
\frac{P_i^{(2)}(2\omega)}{\epsilon_0}=\sum_{jk}
\chi^{(2)}_{ijk}(-2\omega,\omega,\omega)
\mathcal E_j(\omega)\mathcal E_k(\omega) .
```

The [`NonlinearSHGSocket`](../kernel/05_response/06_response_sockets.py#L107) predicts this tensor with the spatial parity required by the electric-dipole approximation. Spatial inversion reverses the outgoing polarization. The product of incident fields retains its sign. In a centrosymmetric crystal the inverted structure is equivalent to the original one, forcing the electric-dipole tensor to vanish. Surfaces, an applied symmetry-breaking field or higher electromagnetic multipoles require separate physical models.

### Directed bonds and inversion

The third-rank readout [`UniversalRank3Residue`](../kernel/05_response/02_residues.py#L76) resolves each pole into a fully symmetric tensor S and a mixed tensor T. A local cubic moment of the bond direction contributes to S. A product of a polar vector with a quadrupole supplies an input-symmetric tensor. Subtracting its full permutation average leaves the mixed part.

```math
\begin{aligned}
X_{ijk}&=X_{ikj},\\
S_{ijk}&=(X_{ijk}+X_{jik}+X_{kij})/3,\\
T_{ijk}&=X_{ijk}-S_{ijk},\\
T_{ijk}+T_{jik}+T_{kij}&=0 .
\end{aligned}
```

An optional [bond polarization term](../kernel/05_response/02_residues.py#L37) pairs an exchange-odd chemical coefficient with odd angular moments. A representative term has the form

```math
B=\frac12\sum_{i\to j}
c_{ij} f(r_{ij})\,\hat{\mathbf u}_{ij}^{\otimes 3},
\qquad c_{ji}=-c_{ij}.
```

Reversing a directed edge preserves the contribution by changing the signs of both the coefficient and the direction. Inverting the entire geometry without exchanging the site labels changes only the direction. Inversion partners therefore cancel in the cell sum. The distinction between relabeling a bond and inverting a crystal fixes the parity of the result.

### Two resonances and the static limit

A transition of energy Ωₚ can contribute near incident energies Ωₚ/2 and Ωₚ. In the [three-propagator model](../kernel/05_response/03_causal_response.py#L424) the virtual intermediate states form a weighted sum J. For positive masses mₚ the normalization uses the zero-energy weights dₚ.

```math
\begin{aligned}
J(z)&=\frac{\sum_p m_p K_p(z)/d_p}{\sum_p m_p},
\qquad J(0)=1,\\
A_p(z)&=K_p(2z)J(z)^2,\\
B_p(z)&=K_p(z)J(z)J(2z).
\end{aligned}
```

The outgoing transition contributes through Aₚ, while Bₚ describes the two equivalent placements on the input legs. The cyclic identity for T leaves a difference between the outgoing and incoming products. The [frequency weights](../kernel/05_response/03_causal_response.py#L450) are

```math
\begin{aligned}
W_{p,S}(z)&=d_p^2\,[A_p(z)+2B_p(z)]/3,\\
W_{p,T}(z)&=d_p\,[A_p(z)-B_p(z)].
\end{aligned}
```

At z = 0 the symmetric weight equals dₚ³ and the mixed weight vanishes, giving the static [Kleinman symmetry](https://doi.org/10.1103/PhysRev.126.1977). Near resonance only the exchange of identical inputs is required. The two incident legs use the same complex energy, with no phase conjugation. A pump width η places the outgoing leg at imaginary energy 2η.

The [virtual-moment option](../kernel/05_response/03_causal_response.py#L572) reweights the same positive measure by Ωₚ⁻² and Ωₚ². It subtracts the primary path from each reweighted path. Both differences vanish in the intrinsic static limit. Their finite-energy contributions can change the line shape without changing that limit.

### Symmetry controls on model sheets

Figure 3 separates the variation of the propagators with photon energy from the effect of changing the atomic structure. The [frequency calculation](assets/scripts/generate_kernel_figures.py#L717) uses poles at 2.4 and 3.5 eV with widths of 0.16 and 0.22 eV. The [geometry calculation](assets/scripts/generate_kernel_figures.py#L767) holds one network fixed while moving an outer atomic site to its inversion partner.

![Two resonance conditions, polar and centrosymmetric sheets, and symmetry components of the optical response in a Janus sheet.](assets/generated/shg-bond-and-sectors.png)

*Figure 3. Second-harmonic generation in model sheets.* Panel a shows the magnitudes of propagator products at a pump width of 0.06 eV. The vertical lines mark the two-photon and one-photon conditions for the lower pole. Panel b compares tensor norms on a logarithmic scale for trigonal-prismatic and centrosymmetric octahedral geometries. Panel c resolves the response of a Janus sheet with chemically distinct outer layers. The symmetric traceless rank-three (STF3) component is teal, while the dashed coral curve follows a mixed-symmetry vector.

In Figure 3a the first navy peak lies near half the lower pole energy, where the outgoing field is resonant. The coral curve rises more slowly because the outgoing and incoming propagator products nearly cancel at low energy. The [recorded mixed weight](assets/generated/figure_provenance.json) vanishes at the intrinsic static point. Its broadened sum at the first grid point has magnitude 0.0001174 for imaginary pump and output energies of 0.06 and 0.12 eV.

The structural calculation in panel b of Figure 3 uses double precision, random seed 11 and eight poles on a common grid of incident energies. The trigonal prism permits a signal, while the inversion partners of the octahedral model cancel to numerical precision. Across 161 energies from 0 to 4 eV, their peak tensor norms are 5.33 × 10⁻³ and 5.05 × 10⁻¹⁸ in model units, respectively. This comparison tests the selection rule with the same untrained parameters for both geometries.

### Tensor projections

In Figure 3c, the dashed coral component becomes the dominant contribution near a pump energy of 2 eV. At zero energy only the navy and teal curves have appreciable weight. Their separation follows from the decomposition of a polar tensor with three output components and six symmetric input pairs. Its 18 independent entries divide into a ten-dimensional fully symmetric part and an eight-dimensional mixed part. The [orthogonal projection](../kernel/05_response/05_objectives.py#L523) retains the remaining nine Cartesian directions to diagnose input-odd reference data. Table 3 shows how the dimensions arise.

| Sector | Dimension | Construction |
| --- | ---: | --- |
| Symmetric vector | 3 | Trace of the fully symmetric part |
| Symmetric traceless tensor | 7 | Remainder after subtracting its vector trace |
| Mixed vector | 3 | Trace of the mixed part |
| Mixed rank-two sector | 5 | Remaining input-symmetric anisotropy |
| Input-odd residual | 9 | Antisymmetry between incident fields |

*Table 3. Rotation sectors of the second-harmonic tensor.* The first four blocks are symmetric under exchange of incident fields. The input-odd block is a diagnostic subspace.

For example, define the vector v by tracing the final two indices of S. Its contribution to S is

```math
S^{(1)}_{ijk}=
\frac{v_i\delta_{jk}+v_j\delta_{ik}+v_k\delta_{ij}}{5}.
```

The denominator of five accounts for the three equal diagonal terms and the two additional permutations in the trace. Orthogonality makes the squared Cartesian norm equal to the sum of the squared sector norms, separately for real and imaginary parts. In the Janus simulation the largest discrepancy across the grid was 1.74 × 10⁻¹⁸. The [sector objective](../kernel/05_response/05_objectives.py#L552) projects a tensor only at frequencies where all required complex components have been observed.

## Electronic and ionic response

The right-hand column of Figure 1 separates the displacement of the electron cloud from the subsequent motion of the ions. With the ions fixed, spectroscopy and a static field calculation probe the same electronic response through different observables. One measures the bound-electron limit of the spectrum, the other the curvature of the total energy. The default optical calculation evaluates the screened static sum using the same pole residues as its interband spectrum. Equating that sum with a separate energy curvature requires a specified coupling mode.

### Static matching at fixed positions

The first two energy derivatives in a uniform electric field give the electric dipole and its linear response. The negative sign follows from the coupling of the dipole to the applied field.

```math
\mu_i=-\frac{\partial E_{\mathrm{tot}}}{\partial\mathcal E_i},
\qquad
\alpha^{\mathrm{field}}_{ij}
=-\frac{\partial^2 E_{\mathrm{tot}}}
{\partial\mathcal E_i\,\partial\mathcal E_j}.
```

For energy in electronvolts and field in volts per ångström, a [conversion factor](../kernel/01_foundations/01_imports.py#L282) of 0.0694461542 converts a polarizability in Å³ to this curvature. The [static response calculation](../kernel/06_orbitals/01_angular_couplings.py#L215) divides the curvature by this factor to recover the polarizability volume. A rescaling of the input field requires division by the square of the field scale as well.

The [coupled calculation](../kernel/11_energy/10_coupled_model.py#L1246) uses `static_em_closure_mode` to select the target electronic tensor in the zero-energy limit of the interband response. The default `legacy` retains the optical sum, while `coupled_exact` matches the tensor obtained from the converted field curvature. The `coupled_delta` option applies a bounded congruence correction to the curvature target before the static matching step.

For a source tensor A and target B at zero energy, a frequency-independent map T transports the spectral tensors. If the source lacks a target direction, the [matching calculation](../kernel/06_orbitals/01_angular_couplings.py#L243) supplies a residual spectral profile h with unit static value.

```math
\begin{aligned}
R&=B-T A(0)T^{\mathsf T},\\
A_{\mathrm{new}}(z)&=T A(z)T^{\mathsf T}+h(z)R .
\end{aligned}
```

After removal of the vacuum background, direct substitution gives the target cell tensor B at zero energy. Both quadratures undergo the same transformation, and the free-carrier term remains separate.

### Motion of the ions

A static field also shifts the equilibrium ionic positions. At fixed strain and short circuit, let u collect internal displacements, K be their force-constant matrix and Z the derivative of the dipole along those displacements. Near a stable stationary structure the field-dependent energy contains

```math
\Delta E=\tfrac12\mathbf u^{\mathsf T}K\mathbf u
-\boldsymbol{\mathcal E}^{\mathsf T} Z\mathbf u .
```

Minimizing the energy over internal coordinates gives the ionic contribution ZK⁻¹Zᵀ in the same field units as the electronic term. The inverse acts only on internal modes because rigid translations have zero restoring force throughout the cell. The [internal-coordinate calculation](../kernel/09_hamiltonian/04_supercells.py#L462) centers the Born effective charges and projects the mass-weighted Hessian onto internal motion. The resulting quadratic form gives a polarizability volume after conversion by the same factor as the electronic curvature.

The default `ionic_closure` uses the [`IonicPolarizabilityHead`](../kernel/05_response/02_residues.py#L263) to predict a positive semidefinite tensor. The `distill` option draws supervision from selected force-constant calculations. The `exact_delta` option evaluates a filtered susceptibility from the internal displacements and allows a bounded tensor correction. An internal vibration with a small positive eigenvalue can dominate the lattice response when its mode charge is large. In this regime the [compliance filter](../kernel/09_hamiltonian/04_supercells.py#L356) replaces the divergent inverse by a smooth interpolation within a narrow interval. For a squared frequency λ, a positive cutoff δ in the same units and x = λ/δ, its weight is

```math
c_\delta(\lambda)=
\begin{cases}
0 & \lambda\le 0,\\
x^3(15-24x+10x^2)/\delta & 0\lt\lambda\lt\delta,\\
1/\lambda & \lambda\ge\delta.
\end{cases}
```

The polynomial matches both the value and the first two derivatives of its neighboring branches at the endpoints. A mode inside the interval contributes a regularized compliance, making the minimum eigenvalue part of the physical interpretation. The status fields `ionic_probed`, `ionic_stable`, `ionic_min_thz2` and `ionic_unstable_modes` identify the tested structures, the lowest curvature and the number of unstable modes.

### Dimensional reduction

Let αₑ and αᵢ denote the electronic and ionic cell tensors in Å³. The [dimensional projection](../kernel/05_response/04_optical_kernel.py#L233) includes the identity tensor of the vacuum once when forming the bulk dielectric response. Table 4 lists the units used by the [spectral metrics](../kernel/13_training/01_configuration.py#L480) for each number of independent periodic directions.

| System | Fixed-ion response | Ionic increment | Linear unit | Second harmonic |
| --- | --- | --- | --- | --- |
| Molecule | Cell polarizability | Ionic cell polarizability | Å³ | nm² Å²/V |
| Wire | Electronic tensor per repeat length | Ionic tensor per repeat length | Å² | nm² Å/V |
| Sheet | Electronic tensor per area | Ionic tensor per area | Å | nm²/V |
| Bulk | Relative electronic permittivity | Ionic dielectric increment | Dimensionless | nm²/(Å V) |

*Table 4. Reduced optical observables.* The fixed-ion column gives the electronic contribution. Adding the ionic increment gives the relaxed response at fixed strain. The last column lists the stored second-harmonic units.

For a bulk cell of volume V, the clamped and relaxed dielectric tensors are related by the ionic increment.

```math
\epsilon_\infty=I+\frac{4\pi}{V}\alpha_e,\qquad
\epsilon_{\mathrm{rel}}=\epsilon_\infty+\frac{4\pi}{V}\alpha_i .
```

The [spectral projection](../kernel/05_response/04_optical_kernel.py#L317) divides the complete sheet tensor by the in-plane area, including its normal and mixed components. Doubling the vacuum spacing in an isolated sheet leaves that area unchanged. Dividing by the enclosing cell volume would halve the reported response without changing the material.

## Model and training settings

The [spectral objective](../kernel/05_response/05_objectives.py#L994) integrates complex residuals over observed energies, combining a line-shape error with envelope and peak terms. A nonuniform grid needs interval weights. Otherwise a densely sampled exciton peak can dominate the objective simply through its sampling density.

The [physical windows](../kernel/05_response/05_objectives.py#L413) can emphasize the absorption edge, the bound-state region and the one- and two-photon resonances. The [quadrature](../kernel/05_response/05_objectives.py#L445) normalizes the energy weights separately over the observed support of each complex component. The physical error and spectral moments retain their original integration measures.

The [mask handling](../kernel/05_response/05_objectives.py#L1040) routes incomplete nonlinear tensors to Cartesian comparisons even when other samples use the orthogonal sectors. For a positive cap c the [per-structure loss](../kernel/13_training/08_optical_losses.py#L9) becomes c tanh(loss/c). This transformation limits the influence of large residuals while preserving the small-error slope.

Table 5 gives the constructor settings of [ModelConfig](../kernel/03_backbone/01_configuration.py) and [TrainConfig](../kernel/13_training/01_configuration.py). A checkpoint, data-driven configuration or training preset can select a different combination.

| Setting | Default | Effect |
| --- | --- | --- |
| `optics_poles`, `optical_pole_model` | `16`, `continuum` | Size and type of the pole representation |
| `optics_enable_drude` | `True` | Free-carrier response in periodic directions |
| `independent_ipa` | `None` | Option for separate single-particle reference axes |
| `learn_ipa_response` | `False` | Learned reaction field for paired bare and screened spectra |
| `ipa_modal_screening` | `False` | Transition-specific microscopic charge vertices |
| `optical_sum_budget` | `False` | Upper bound on the electronic oscillator moment |
| `shg_energy_reference` | `ipa` | Select the bare or excitonic energy axis for nonlinear poles |
| `shg_bond_response`, `shg_virtual_moments` | `False` | Independent bond and intermediate-state options |
| `linear_normalize_multipoles`, `shg_normalize_multipoles` | `False` | Rescale local angular components before constructing residues |
| `static_em_closure_mode`, `ionic_closure` | `legacy` | Optical static sum and learned ionic response |
| `ionic_soft_thz2` | `0.001` | Upper edge of the softened compliance interval in THz² |
| `w_ipa`, `w_rpa`, `w_bse`, `w_shg`, `w_alpha_static` | `0.0` | Spectral and electronic static target weights |
| `w_exciton_binding`, `w_ionic_dielectric`, `w_relaxed_dielectric` | `0.0` | Binding and lattice-response target weights |
| `w_gap_pos`, `w_zero_gap`, `w_optical_onset_consistency` | `0.6`, `0.8`, `0.2` | Gap regression, metal classification and excess absorption |
| `bse_resonant_eta_ev` | `-1.0` | Infer the resonant observation width on training data |
| `shg_irrep_loss`, `enable_optical_phys_window` | `False` | Sector comparisons and transition-specific weighting |
| `w_win_rpa_edge`, `w_win_rpa_sub` | `2.2`, `0.65` | [Window coefficients](../kernel/13_training/01_configuration.py#L235) near and below the absorption edge |
| `w_win_bse_exc`, `w_win_bse_qp`, `w_win_bse_band` | `2.6`, `1.4`, `0.9` | Exciton, quasiparticle and intervening energy windows |
| `w_win_shg_2p`, `w_win_shg_1p`, `w_win_shg_dc` | `2.8`, `2.0`, `1.2` | Two-photon, one-photon and static windows |
| `w_win_metal_drude` | `1.0` | Intraband window for the total response of periodic systems |
| `optical_sample_loss_cap` | `20.0` | Smooth scale for limiting large per-sample losses |

*Table 5. Optical settings and supervision.* IPA denotes the independent-particle approximation, RPA the random phase approximation, BSE the Bethe–Salpeter equation and SHG second-harmonic generation. A zero target weight removes the corresponding contribution from the training loss even when the archive contains that observable.

### Checks for a new optical archive

A reproducible reference calculation records the electronic Hamiltonian, spin treatment, grid, observation width, periodic measure and orientation. For a sheet, rotating its normal also rotates the mixed tensor components. The [interface guide](INTERFACES.md) gives the output names and Cartesian axis order, and the [dataset guide](DATASETS.md) identifies the masks attached to each observation.

A comparison of bare and screened spectra uses the same one-electron Hamiltonian, frequency grid and observation width for both curves. The zero-width interband limit can then be tested separately before adding the singular response of mobile carriers. For a bound excitation the reference transition determines which energy difference measures the binding. Nonlinear data allow separate tests of input exchange, spatial inversion and full permutation symmetry in the static limit.

The [resonant projection checks](../tests/test_kernel_regression.py#L3361) compare the sampled branch with an independent integral near the removable singularity. One symmetry test changes the indexing of a directed bond while preserving every position and atomic identity in the material. Reversing directed pairs in the [bond tests](../tests/test_kernel_regression.py#L7699) isolates the change of sign associated with exchanging the chemical environments. The [static tests](../tests/test_kernel_regression.py#L18679) compare the coupled optical response with independent Cartesian derivatives of the field-dependent total energy.

The [reproduction commands](REPRODUCIBILITY.md#calculations-behind-the-figures) regenerate the numerical panels and their [source record](assets/generated/figure_provenance.json), including the input energies, peak positions, symmetry residuals and observation widths.
