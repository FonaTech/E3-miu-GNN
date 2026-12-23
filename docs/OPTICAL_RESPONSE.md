# Causal optical response and second-harmonic generation

An insulating sheet polarizes even when the photon energy is too low to create a free electron and hole. Near an optical resonance, the induced dipole acquires a phase lag and the field transfers energy to the electrons. The same spectrum of electronic excitations determines both the static displacement of charge and the power absorbed by the sheet.

The [electronic representation](WHY_E3_MIU_GNN.md) supplies transition energies, widths and Cartesian dipole strengths to the [optical kernel](../kernel/05_response/04_optical_kernel.py#L3). Local electric fields screen the induced dipoles, while electron–hole attraction can place a resonance below the free-pair continuum. A second field factor probes a different aspect of the crystal, since inversion symmetry forbids an electric-dipole response at twice the incident frequency.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

**Figure 1. Optical excitations in an atomic layer.** The independent-particle approximation (IPA) supplies the bare susceptibility for local-field screening in a reduced random phase approximation (RPA). The exciton branch represents spectral features of a Bethe–Salpeter equation (BSE) calculation with an effective bound line and a continuum. In second-harmonic generation, dipoles on inversion-related units cancel under a spatially uniform pump. The electron count sets an optional upper bound on linear spectral weight.

## A cell dipole and an optical spectrum

For a monochromatic field with time dependence $`\exp(-i\omega t)`$, let $`E=\hbar\omega`$ denote photon energy. A pulse at time zero can induce a dipole only at later times. The support of the response in time fixes the sign of the imaginary energy in its Fourier transform.

```math
\begin{aligned}
\frac{p_i(t)}{4\pi\epsilon_0}&=\sum_j\int_0^\infty a_{ij}(s)\mathcal{E}_j(t-s)\,ds,\\
A_{ij}(z)&=\int_0^\infty a_{ij}(s)e^{izs/\hbar}\,ds,
\qquad z=E+i\eta .
\end{aligned}
```

Here $`p_i`$ is the induced cell dipole in SI units and $`\epsilon_0`$ is the vacuum permittivity. The field derivative of the dipole divided by $`4\pi\epsilon_0`$ gives $`A`$ in units of volume. Doubling the cell at fixed field doubles the dipole and hence the trace of $`A`$. The microscopic correlations in [Kubo's linear response theory](https://www.jstage.jst.go.jp/article/jpsj1946/12/6/12_6_570/_article) enter the model through the energies, widths and dipole tensors of the electronic transitions.

A real response to a real pulse requires the frequency components at opposite energies to satisfy $`A(-E)=A(E)^*`$. Reciprocity at zero magnetic bias also gives $`A^{\mathsf T}=A`$, a symmetry that allows a nonzero imaginary part. For a complex unit polarization $`\mathbf e`$, the power absorbed at positive energy is proportional to

```math
E\,\mathbf e^\dagger
\frac{A(E)-A(E)^\dagger}{2i}
\mathbf e .
```

Symmetrization by transposition preserves the power absorbed by a reciprocal medium, while averaging with the Hermitian adjoint would erase it. The induced field couples to the entire dipole of the cell before normalization converts the response to a dielectric tensor or sheet polarizability.

## Transition energies and electronic character

In an indirect semiconductor the lowest electron addition and removal energies occur at different wave vectors. A vertical excitation typically costs more energy than the fundamental gap because a photon transfers little crystal momentum. Absorption near the indirect edge can proceed through a [phonon](QUANTUM_BAND_AND_EPC.md#electronphonon-matrix-elements) that supplies the difference in crystal momentum.

The [electronic prior](../kernel/05_response/01_electronic_prior.py#L252) assigns separate energies to a vertical excitation and to the binding of its electron and hole. The probability of a metallic state enters the reported fundamental gap and the optical broadening through different functions.

**Table 1. Energies and probabilities in the electronic prior.** The independent-particle approximation (IPA) can use a different electronic Hamiltonian than the supplied band calculation. All energies are in electronvolts.

| Prior field | Physical interpretation |
| --- | --- |
| `fundamental_gap_pos_ev` | Positive gap conditional on an insulating state |
| `zero_gap_logit`, `zero_gap_prob` | Raw logit $`u`$ and temperature-scaled probability $`\operatorname{sigmoid}(u/T)`$ |
| `fundamental_gap_ev`, `band_gap` | Gap after applying the reporting threshold |
| `fundamental_gap_expected_ev` | Positive gap weighted by the insulating probability |
| `direct_gap_ev` | Lowest vertical energy on the primary one-electron axis |
| `ipa_direct_gap_ev`, `optical_onset_ev` | Bare vertical energy used by the continuum branch |
| `qp_direct_gap_ev`, `qp_correction_ev` | Quasiparticle energy and its signed change from the direct gap |
| `exciton_edge_ev`, `bse_native_edge_ev` | Bound-state edge on the quasiparticle and archive axes |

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

A signed shift $`c`$ on the direct-gap coordinate accounts for a quasiparticle correction of either sign. A separate sigmoid output $`0<r<1`$ sets the fraction of that gap retained by the optically excited pair. The corresponding [transition energies](../kernel/05_response/01_electronic_prior.py#L199) satisfy

```math
\begin{aligned}
E_{\mathrm{QP}}&=s(f+t+c)+\epsilon_g,\\
E_b&=(1-r)E_{\mathrm{QP}},\\
E_X&=\max(E_{\mathrm{QP}}-E_b,\epsilon_X).
\end{aligned}
```

For a strongly bound pair, the floor $`\epsilon_X=0.001`$ eV acts only on the energy of the bound state. Shifting the entire spectrum by a common amount moves the line and its continuum together, preserving the inferred binding energy. A [band reference](../kernel/05_response/01_electronic_prior.py#L142) places these transitions on the energy axis of the orbital Hamiltonian for the chosen reciprocal mesh.

Spin–orbit coupling can close a gap that appears in a scalar-relativistic band calculation. With `independent_ipa`, the primary and independent-particle Hamiltonians receive opposite increments to their gap coordinates and metal logits. Monotonicity fixes the order of the fundamental and vertical gaps *within* each Hamiltonian, allowing either spectrum to be metallic.

### Classifying a metal and driving a current

For logit $`u`$ and positive temperature $`T`$, the prior assigns a probability to a vanishing band gap, $`p=\operatorname{sigmoid}(u/T)`$. A threshold [calibrated on the training records](MULTISOURCE_AND_CALIBRATION.md) determines when the reported gap takes the value zero. Below that threshold the reported gap equals the conditional insulating value, while its expectation weights the same value by $`1-p`$.

A separate [carrier gate](../kernel/05_response/01_electronic_prior.py#L355) uses the independent-particle probability $`p_{\mathrm{IPA}}`$ and a carrier threshold $`\tau_{\mathrm{car}}`$ that defaults to 0.5. The gate varies continuously, so a structure below the reporting threshold can still carry a finite spectral weight. A positive amplitude and the number of atoms convert this weight into the Drude coefficient $`W_D`$.

```math
g_{\mathrm{car}}=p_{\mathrm{IPA}}\,\mathrm{sigmoid}\bigl[12(p_{\mathrm{IPA}}-\tau_{\mathrm{car}})\bigr],
\qquad
A_D(z)=-\frac{W_D P_\parallel}{z(z+i\gamma_D)} .
```

The projector $`P_\parallel`$ permits current along the periodic axes and vanishes for an isolated molecule. Along an active direction, the [Drude response](../kernel/05_response/04_optical_kernel.py#L501-L512) at real positive photon energy has the two quadratures

```math
\operatorname{Re} A_D=-\frac{W_D}{E^2+\gamma_D^2},\qquad
\operatorname{Im} A_D=\frac{W_D\gamma_D}{E(E^2+\gamma_D^2)} .
```

The product $`E\operatorname{Im} A_D`$ tends to $`W_D/\gamma_D`$, the low-frequency transport weight in this convention. A conductor therefore has a singular dipole response even for a finite scattering rate. At exactly zero grid energy the intrinsic output stores the regular term of the Laurent expansion,

```math
A_D(z)=\frac{iW_D}{\gamma_D z}-\frac{W_D}{\gamma_D^2}+O(z).
```

The fixed-ion interband tensor excludes the entire Drude contribution, including its regular term at the origin. An observation width $`\eta>0`$ instead samples the analytic function at $`z=E+i\eta`$, giving $`W_D/[\eta(\eta+\gamma_D)]`$ at the first grid point. Sampling the imaginary axis and taking the finite part on the real axis thus yield values of opposite sign.

## Absorption at the continuum edge

A single oscillator with frequency-independent damping would absorb even below the onset of a gapped electronic continuum. The [`ScaleInvariantPoleBank`](../kernel/05_response/01_electronic_prior.py#L393) sets the resonance energies, while a common threshold determines the available decay channels.

### Resonance positions, resolution and static weight

Starting from the transition reference $`E_0`$, successive positive increments place the resonances in order of increasing energy. For network outputs $`u_j,v_j`$ and initial offsets $`b_j`$, the [parameter map](../kernel/04_geometry/04_elasticity.py#L82) expresses all energies in electronvolts.

```math
\begin{aligned}
\widetilde\Omega_p&=E_0+\sum_{j\le p}\bigl[10^{-5}+s(u_j+b_j)\bigr],\\
\Omega_p&=\max(\widetilde\Omega_p,10^{-3}),\qquad
h_p=\widetilde\Omega_p\,s(v_p)/Q_0,\\
\gamma_p^{\mathrm{int}}&=h_p+\gamma_0,\\
\gamma_p&=h_p+\max(\gamma_0,1.5\,\Delta E),\\
d_p&=\left[1+\left(\gamma_p^{\mathrm{int}}/\Omega_p\right)^2\right]^{-1}.
\end{aligned}
```

The softplus function $`s`$ orders the unrounded centers, which set the damping through the scale $`Q_0`$. The denominator uses a minimum resonance energy of 1 meV. Finite grid spacing $`\Delta E`$ can broaden an unresolved peak, while the static weight $`d_p`$ depends only on the intrinsic width. Enabling the oscillator bound also removes the spectral mesh from the damping used to evaluate the high-energy moment.

The [linear bank](../kernel/05_response/04_optical_kernel.py#L13) begins with logarithmically spaced increments of 0.10–1.60 eV, a damping scale of six and an intrinsic width floor of 0.08 eV. The exciton bank places its initial transitions closer together to resolve spectral changes near the bound line. Its increments span 0.06–1.40 eV, and the damping scales for excitons and second-harmonic generation are 1.5 and 1.25 times the linear value, respectively. Training adjusts both the increments and the widths.

### Retarded continuum

A transition can decay into several channels whose thresholds lie above the absorption edge. To describe their gradual opening, the kernel averages a square-root response over a uniform distribution of squared threshold energies. The lowest threshold coincides with the assigned gap $`E_0`$, and the [last threshold](../kernel/05_response/02_residues.py#L390) determines the energy range over which new channels open. With all energies in electronvolts, the endpoints are

```math
E_-=E_0,\qquad E_+=E_0+\sigma,\qquad
\sigma=\min(0.35,\max(0.04,0.15E_0))
```

The retarded branch of each square root has a positive imaginary part throughout the open upper half-plane. Integrating over the available thresholds gives a single function of the complex photon energy,

```math
\begin{aligned}
V(z)&=\frac{1}{E_+^2-E_-^2}
        \int_{E_-^2}^{E_+^2}\sqrt{z^2-t}\,dt,\\
a&=\sqrt{z^2-E_-^2},\qquad b=\sqrt{z^2-E_+^2},\\
V(z)&=\frac{2}{3}\left(a+b-\frac{ab}{a+b}\right).
\end{aligned}
```

Factoring the difference of two cubes in this integral avoids subtracting two large terms far above threshold. Below $`E_-`$ the retarded roots remain purely imaginary on the positive real axis. Once the photon energy enters the interval $`E_-<E<E_+`$, only a fraction of them contributes to the [real part](../kernel/05_response/03_causal_response.py#L3),

```math
\operatorname{Re} V(E+i0^+)=
\frac{2(E^2-E_-^2)^{3/2}}{3(E_+^2-E_-^2)} .
```

The exponent of this continuum envelope combines the square-root onset of one channel with the increasing fraction of open channels. In a crystal, band curvatures, dimensionality and selection rules determine the actual joint density of states and its optical weight. The [orbital calculation](QUANTUM_BAND_AND_EPC.md#optical-transitions-in-the-orbital-basis) resolves those effects through transition energies and matrix elements on a wave-vector mesh.

The metallic fraction $`m`$ mixes the continuum with an Ohmic damping term. Close to the edge, normalizing a width by the velocity at resonance alone would amplify a pole with vanishing phase space. Writing $`v(E)=\operatorname{Re}V(E+i0^+)`$, the normalization includes the available phase space one linewidth above the edge in quadrature,

```math
\begin{aligned}
U(z)&=m z+(1-m)V(z),\\
B_p&=1+(\gamma_p/\Omega_p)^2,\\
v_{\mathrm{eff},p}&=\sqrt{v(\Omega_p)^2+v(E_-+\gamma_p)^2},\\
\kappa_p&=\frac{2\gamma_p}{\Omega_p[m\Omega_p+(1-m)v_{\mathrm{eff},p}]},\\
N_p&=d_p\bigl[B_p+\kappa_p\operatorname{Im}U(0)\bigr].
\end{aligned}
```

The [propagator](../kernel/05_response/03_causal_response.py#L29) uses the real and imaginary parts of this same function.

```math
K_p(z)=\frac{N_p}{B_p-(z/\Omega_p)^2-i \kappa_p U(z)} .
```

The numerator fixes $`K_p(0)=d_p`$, and the leading term at large energy is $`-N_p\Omega_p^2/z^2`$. For a purely insulating channel with $`m=0`$, the undisturbed continuum produces a real shift and zero absorption below $`E_-`$. A nonzero metallic fraction introduces low-energy loss even in the absence of instrumental broadening.

The sign of the imaginary part of $`D_p(z)/z`$ determines whether a pole can enter the upper half-plane. For $`z=x+iy`$ with $`y>0`$, each retarded root has positive imaginary part and a real part with the sign of $`x`$. The ratio $`U(z)/z`$ therefore has a positive real part, which fixes the sign of the last term in

```math
\operatorname{Im}\frac{D_p(z)}{z}
=-\frac{B_p y}{|z|^2}-\frac{y}{\Omega_p^2}
-\kappa_p\operatorname{Re}\frac{U(z)}{z}<0 .
```

A strictly negative imaginary part excludes any zero of $`D_p`$ in the upper half-plane. On the positive real axis $`\operatorname{Im}K_p`$ has the sign of $`\operatorname{Re}U`$, so each pole contributes nonnegative absorption. For a reciprocal interband tensor decaying at high frequency, the dispersion relation connects this absorption to the static response.

```math
\mathrm{Re}\,A_{ij}(0)=
\frac{2}{\pi}\int_0^\infty
\frac{\mathrm{Im}\,A_{ij}(E)}{E}\,dE .
```

A finite integration window omits the unmeasured high-energy tail of this Kramers–Kronig integral. The [observation rule](../kernel/05_response/03_causal_response.py#L66) accepts zero width or a width of at least 0.00001 eV. A comparison with the static tensor uses the intrinsic zero-energy response, while an instrument with nonzero width samples $`A(i\eta)`$.

## Screening a pair of transitions

A linearly polarized field samples only the projection of the transition dipole along its direction, so a bright transition can vanish upon rotation. The rank-two readout [`UniversalRank2Residue`](../kernel/05_response/01_electronic_prior.py#L451) constructs the Cartesian factor F from learned scalar coefficients, the transverse projector and traceless quadrupoles. The indices i, p and h denote atom, pole and feature channel, respectively.

```math
\begin{aligned}
F_{ip}&=a_{ip}I+b_{ip}P_\perp+\tfrac14\sum_h w_{iph}T_{ih},\\
R_p&=a_{\mathrm{cell}}\sum_iF_{ip}F_{ip}^{\mathsf T},\\
A(z)&=\sum_p K_p(z)R_p .
\end{aligned}
```

For any polarization $`\mathbf e`$ the contraction $`\mathbf e^\dagger R_p\mathbf e`$ is a positive amplitude times a sum of squared norms. Tilting a dipole toward a second Cartesian axis introduces off-diagonal terms while preserving the sign of the absorption. Replication of a cell adds another copy of each term, making the bare response extensive.

### Eliminating the induced field

In a uniform local-field approximation, the dipole $`\mathbf p`$ driven by the external field produces a reaction field $`-D\mathbf p`$. Solving for the dipole in the sum of these two fields gives the Dyson equation

```math
\begin{aligned}
\mathbf p&=A(\boldsymbol{\mathcal E}-D\mathbf p),\\
A_{\mathrm{scr}}&=(I+AD)^{-1}A=A(I+DA)^{-1}.
\end{aligned}
```

A crystal can have vanishing oscillator strength along one direction, making the bare response singular at zero energy. Writing $`B`$ for the positive semidefinite square root of $`A(0)`$ avoids inverting this tensor. For a positive semidefinite reaction matrix, screening can only reduce the static response along any polarization,

```math
A_{\mathrm{scr}}(0)=B(I+BDB)^{-1}B
\preceq B^2=A(0).
```

Screening can still increase absorption in a narrow interval of positive energies by moving a transition into resonance. To determine the sign of the absorbed power, define $`P=I+DA`$ and resolve the Dyson equation into its Hermitian and anti-Hermitian parts. A real symmetric $`D`$ then gives the identities

```math
\begin{aligned}
H(X)&=\frac{X-X^\dagger}{2i},\\
P^\dagger A_{\mathrm{scr}}P&=A+A^\dagger DA,\\
H(A_{\mathrm{scr}})&=P^{-\dagger}H(A)P^{-1}.
\end{aligned}
```

The quadratic term $`A^\dagger DA`$ is Hermitian and drops out of the power balance. The final congruence preserves nonnegative absorption while changing the polarization that samples the bare spectrum.

At high energy the leading correction $`-ADA`$ falls as $`z^{-4}`$, leaving the coefficient of $`z^{-2}`$ unchanged. In-plane replication multiplies the dipole response of a sheet by the number of copies and divides the reaction tensor by the same factor. The resulting dimensionless product $`DA`$ has the same eigenvalues before and after replication.

### Transition-dependent charge vertices

An external electric field and the induced charge can couple differently to the same transition. The [modal option](../kernel/05_response/03_causal_response.py#L911) assigns each transition a charge vertex $`1+u_p`$. The bounded corrections $`u_p`$ have zero mean under the static weights $`d_p\operatorname{Tr}R_p`$, fixing the mean charge vertex at unity.

```math
\begin{aligned}
L(z)&=\sum_p(1+u_p)K_p(z)R_p,\\
M(z)&=\sum_p(1+u_p)^2K_p(z)R_p,\\
A_{\mathrm{scr}}&=A-L(I+DM)^{-1}DL .
\end{aligned}
```

Here $`L`$ couples the external dipole to a charge fluctuation and $`M`$ describes the response of that charge to its own field. The [matrix calculation](../kernel/05_response/03_causal_response.py#L934) preserves the order of these factors when induced and external fields nearly cancel. Setting every $`u_p`$ to zero gives $`L=M=A`$ and recovers the common-vertex equation.

The joint dipole and charge response places the three tensors in a single block matrix. A pole with vertex $`c_p=1+u_p`$ contributes the following residue to that matrix,

```math
\begin{pmatrix}1&c_p\\c_p&c_p^2\end{pmatrix}\otimes R_p .
```

The outer product of $`(1,c_p)`$ with itself makes the enlarged residue positive semidefinite for every real vertex. Applying the preceding power balance with a reaction field confined to the charge block establishes passivity of the externally measured response.

### A two-pole calculation

The [two-pole example](assets/scripts/generate_kernel_figures.py#L564-L577) assigns a static weight of 0.65 to a transition at 2.6 eV and the remaining 0.35 to one at 3.8 eV. The higher transition has the larger width, 0.25 eV compared with 0.18 eV for the lower transition. Decay into the continuum begins at 1.8 eV and all channels contribute above 2.07 eV. Finite observation width broadens the spectrum below this onset even where the intrinsic absorption vanishes.

![Interband onset, screened resonance shifts, a spectral-weight bound and the absorption loss on a broadened reference.](assets/generated/optical-causal-kernel-and-dyson.png)

**Figure 2. Threshold, screening and spectral weight in a simulated insulator.** (a) The real and imaginary parts of a retarded continuum change together as the observation width increases. (b) Local-field screening redistributes absorption between transitions of the independent-particle approximation (IPA) in a reduced random phase approximation (RPA). (c) A common scale factor preserves the ratio of principal oscillator strengths up to the all-electron bound. (d) An added peak below the gap increases the positive excess over a broadened spectrum. The [numerical record](assets/generated/figure_provenance.json) contains the line positions and the integrated loss.

At zero energy the dipole strengths sum to one, so the intrinsic in-plane response equals the [input amplitude](assets/scripts/generate_kernel_figures.py#L609-L618) of 5.5 in reduced units. A scalar reaction coefficient $`D`$ changes this value to $`5.5/(1+5.5D)`$.

**Table 2. Simulated in-plane polarizability with a scalar reaction field.** The coefficient $`D`$ has inverse response units. The observed column samples $`z=i\,0.05`$ eV. The peak of the dissipative quadrature uses a grid between 0 and 6 eV in steps of 0.01 eV.

| $`D`$ | Intrinsic static value | Observed real part at zero | Peak of $`\operatorname{Im}A_{xx}`$ (eV) |
| ---: | ---: | ---: | ---: |
| 0 | 5.50000 | 5.49835 | 2.60 |
| 0.08 | 3.81944 | 3.81865 | 4.18 |
| 0.22 | 2.48869 | 2.48835 | 4.95 |

Between $`D=0`$ and $`D=0.08`$ the upper resonance overtakes the lower one in peak height. The change in the position of the global maximum therefore includes a transfer of spectral weight between branches. Tracking a single excitation requires following both peaks through the change of screening.

### Spectral weight and the observed tail

The Thomas–Reiche–Kuhn sum sets the oscillator strength available to all electrons in the cell. The coefficient of $`-1/z^2`$ combines the interband numerators with the free-carrier weight. For net charge $`Q`$ in units of the elementary charge and atomic numbers $`Z_i`$,

```math
\begin{aligned}
M_\infty&=\sum_p N_p\Omega_p^2 R_p+W_D P_\parallel,\\
N_e&=\max\left(\sum_i Z_i-Q,0\right),\\
C&=N_e\,\frac{e^2}{4\pi\epsilon_0}\frac{\hbar^2}{m_e}.
\end{aligned}
```

A spectrum restricted to valence transitions can exhaust only part of the all-electron budget $`C`$, expressed in eV² Å³ per cell. The [oscillator constraint](../kernel/05_response/02_residues.py#L422) imposes $`f M_\infty\preceq C I`$ with one nonnegative multiplier, preserving the ratios of the principal strengths.

For a real symmetric matrix $`B`$ in three dimensions, its mean eigenvalue $`b`$ and the norm of its traceless part bound the largest eigenvalue. Write $`\delta`$ for the largest deviation above $`b`$. The remaining deviations have sum $`-\delta`$, so their squares add to at least $`\delta^2/2`$. Applying this result to a power of the shifted moment gives

```math
\begin{aligned}
B&=(M_\infty+C I)^{256},\qquad b=\operatorname{Tr}(B)/3,\\
\Lambda&=\left[b+\sqrt{2/3}\,\lVert B-bI\rVert_F\right]^{1/256}-C,\\
\lambda_{\max}(M_\infty)&\le\Lambda,\qquad
f=\frac{C}{\max(C,\Lambda)}\quad(C>0).
\end{aligned}
```

Eight squarings with trace normalization compute this bound without forming a large power in physical units. At equal eigenvalues the analytical bound reduces to their common value, so an isotropic spectrum can approach the full budget. The implementation smooths the norm at degeneracy and rounds the maximum over a narrow dimensionless interval. The [principal-axis test](../tests/test_optical_limits.py) includes isotropic saturation, anisotropic spectra and second derivatives at a repeated eigenvalue.

The bound applies separately to the learned electronic and excitonic residues, before mixing in an external spectrum or matching a static field curvature. Adding the independent-particle and excitonic moments would count the same electrons twice. The nonlinear susceptibility has different dimensions and a different asymptotic expansion.

### Subgap absorption with finite resolution

Figure 2a illustrates why an absorption penalty must account for the resolution of the reference spectrum. The [excess absorption objective](../kernel/13_training/08_optical_losses.py#L112) compares the predicted interband absorption with this reference on the same grid. For gap $`G`$ and photon energy $`E_j`$, the window is

```math
s_j=\mathrm{sigmoid}\left(\frac{G-0.25\,\mathrm{eV}-E_j}{0.05\,\mathrm{eV}}\right).
```

On a nonuniform mesh, each observed interval contributes half its width to the trapezoidal weight $`t_{ja}`$ of either endpoint along direction $`a`$. The [quadrature](../kernel/13_training/08_optical_losses.py#L139-L155) includes the window $`s_j`$ at nonnegative energies and assigns zero weight elsewhere. Let $`y_{ja}`$ and $`b_{ja}`$ denote the predicted and reference absorptive components. For each eligible spectrum the uncapped penalty is

```math
\begin{aligned}
c_{ja}&=s_j t_{ja},\qquad M=\sum_{j,a}c_{ja},\\
L_{\mathrm{edge}}&=
\frac{1-p_{\mathrm{metal}}}
{S\max(M,n_{\mathrm{axes}}w)}
\sum_j\left[\sum_a c_{ja}y_{ja}-\left[\sum_a c_{ja} b_{ja}\right]_+\right]_+ .
\end{aligned}
```

At each frequency the inner positive part removes a negative reference sum arising from noise. The outer positive part measures the excess above this baseline. Complete diagonal data give a trace comparison that is invariant under rotation. Each observed axis contributes at least $`w=0.05`$ eV to the minimum normalization interval. The scale $`S`$ equals the magnitude of the mean static diagonal after subtracting the bulk vacuum contribution, with a lower bound of one.

An eligible spectrum contains an observed interval with at least one endpoint strictly between zero and the gap. Differentiation holds the reference, the metallic fraction and the window fixed while varying the predicted excess. With a positive cap $`c`$, the loss averages $`c\tanh(L_{\mathrm{edge}}/c)`$ over eligible spectra.

Adding a Gaussian peak at 1.05 eV to the [broadened spectrum](assets/scripts/generate_kernel_figures.py#L674-L686) places weight where the reference has only a weak tail. With amplitude 0.95 and a standard deviation of 0.22 eV, the extra line raises the dimensionless loss from zero to 0.11064. Raising the window threshold from 1.8 to 2.0 eV at fixed spectra lowers the loss to 0.09962. The wider interval increases the normalization more than the integrated excess because most of the added line lies below both thresholds.

## Bound electron–hole pairs

Electron–hole attraction can lower the optical excitation energy below the cost of creating a widely separated pair. The [exciton socket](../kernel/05_response/06_response_sockets.py#L74) uses a phenomenological response with one bound line and a separate continuum. An orbital calculation supplies an alternative description in a space of electronic transitions.

### A bound line and an unbound continuum

The damped bound line has poles at $`\pm E_X-i\gamma_X`$. Its static weight $`d_X`$ fixes the numerator, and its high-energy coefficient enters the oscillator budget together with the continuum,

```math
K_X(z)=\frac{d_X(E_X^2+\gamma_X^2)}
{E_X^2-(z+i\gamma_X)^2},\qquad
A_X(z)=K_X(z)R_X+\sum_{p>1}K_p(z)R_p^X .
```

The first decay threshold $`E_X+E_b`$ recovers the quasiparticle gap when the energy floor is inactive and both energies use the same reference. The continuum centers move upward by the binding energy relative to their positions on the exciton axis. The linewidth of the bound state can leave a low-energy tail even when the unbound continuum has no support there.

The energy of a pole, the maximum of the broadened spectrum and the onset of unbound absorption are three distinct experimental quantities. A spectrum containing several resolved bound states calls for a transition basis that can distinguish them. Their relative intensities depend on dipole projections as well as binding energies.

### Changes in polarization

The [transverse transformation](../kernel/05_response/03_causal_response.py#L692) applies a positive gain gₚ to each residue and a further gain hₚ to motion perpendicular to the periodic subspace. For a sheet or wire,

```math
T_p=I+(\sqrt{h_p}-1)P_\perp,\qquad
R_p^X=g_p T_p R_p T_p^{\mathsf T}.
```

The gains of the in-plane, normal and mixed blocks in a sheet are gₚ, gₚhₚ and gₚ√hₚ, respectively. This congruence preserves positive semidefiniteness even for a tilted layer. Molecules and bulk crystals have no separate transverse rescaling. The [explicit electron–hole calculation](QUANTUM_BAND_AND_EPC.md#electronic-input-to-the-optical-kernel) instead starts from a selected transition basis when the requisite orbital data are available.

### A Hamiltonian for an electron and a hole

In a transition basis the eigenvalue of a bound state and its oscillator strength depend on different matrix elements. The intensity probes the projection of its eigenvector onto the optical dipoles. A state orthogonal to those dipoles has zero weight at electric-dipole order.

The [electronic basis](../kernel/08_screening/03_electron_hole_pairs.py#L205) stores independent transition energies and extensive Cartesian dipole dyads. The mesh and spin treatment can differ from those of the bare optical reference. The [pair calculation](../kernel/08_screening/06_baseline.py#L23) uses a frozen electronic frame with `optical_axis_policy` set to `electronic` or `calibrate`. This choice fixes the reference for the gap and the binding energy.

The `ladder` option retains forward transitions in a [Tamm–Dancoff model](../kernel/08_screening/04_excitons.py#L132). Stacking the real and imaginary parts of the weighted Cartesian transition dipoles gives a real matrix $`X`$ with three columns. Each diagonal entry of $`T`$ supplies the transition energy for the corresponding row. The exchange matrix $`D`$ is positive semidefinite, while an attraction of strength $`g`$ acts on the columns of $`Y`$.

```math
\begin{aligned}
H_0&=T+X D X^{\mathsf T},\\
H&=H_0-gYY^{\mathsf T},\\
Y_{j a}&=X_{j a}\,\frac{b}{b+T_j-T_{\mathrm{dir}}}.
\end{aligned}
```

The [attractive kernel](../kernel/08_screening/03_electron_hole_pairs.py#L458) gives the greatest weight to transitions within an energy $`b`$ of the direct edge, with `optical_pair_span_ev` initially 0.1 eV. Its rank never exceeds three, even for a densely sampled band structure. The resolvent identity reduces the interacting inverse to a small correction in the space spanned by the columns of $`Y`$.

```math
\begin{aligned}
G_0&=(H_0-zI)^{-1},\quad C=Y^{\mathsf T}G_0Y,\\
P&=X^{\mathsf T}G_0X,\quad V=X^{\mathsf T}G_0Y,\\
X^{\mathsf T}(H-zI)^{-1}X
&=P+gV(I-gC)^{-1}V^{\mathsf T}.
\end{aligned}
```

The last inverse acts on the three Cartesian components. A second application of the same identity recovers the exchange contribution using the diagonal resolvent of $`T`$. A transition subspace orthogonal to both $`X`$ and $`Y`$ has no direct interaction through either of these separable terms.

For an energy $`s`$ below all independent transitions, $`H_0-sI`$ is positive definite. Multiplying on both sides by its inverse square root gives a lower bound on the interacting spectrum,

```math
H\succeq sI\quad\mathrm{if}\quad
g\,\lambda_{\max}\left[Y^{\mathsf T}(H_0-sI)^{-1}Y\right]\le 1 .
```

The [ladder solver](../kernel/08_screening/04_excitons.py#L110) uses a Schatten norm of order 64 to bound this eigenvalue. The `projected` option bounds the attractive operator directly. The [orbital option](../kernel/08_screening/04_excitons.py#L281) constructs screened interactions in an orbital frame that can resolve pair amplitudes outside the three dipole channels. A microscopic Bethe–Salpeter calculation requires a specified transition space and screened kernel coupling its wave vectors.

The [dense comparison](../tests/test_kernel_regression.py#L12374-L12421) uses 17 simulated complex transitions, including two at 2.1 eV. Separating real and imaginary parts doubles the dimension of the matrix. A dense linear solve and the reduced resolvent agree over 45 energies between 0 and 6 eV. The relative norm differences are $`1.82\times10^{-15}`$ for the two-sided response at 0.074 eV width and $`2.16\times10^{-15}`$ for the resonant projection at 0.093 eV.

### A spectrum on a shifted energy axis

Some reference calculations apply a rigid shift to transition energies. The [resonant sampling rule](../kernel/05_response/03_causal_response.py#L208) accepts `bse_resonant_reference` values `kernel`, `direct` and `ipa`. They select the quasiparticle, primary direct or independent-particle reference, respectively. For a reference energy Eᵣ the observation samples the underlying kernel at

```math
E_{\mathrm{sample}}=E_{\mathrm{archive}}+E_{\mathrm{QP}}-E_r .
```

A resonant-only calculation retains the positive-energy part of the spectrum. The negative-energy partner also contributes to dispersion at positive energies, so halving either quadrature misses part of the response. The [resonant projection](../kernel/05_response/03_causal_response.py#L418) evaluates the analytic kernel on the imaginary axis,

```math
K_+(z)=\frac{K(z)}{2}
+\frac{z}{\pi}\int_0^\infty
\frac{K(z)-K(ix)}{x^2+z^2}\,dx .
```

The pole at $`x=\eta`$ for $`z=i\eta`$ is removable, so the quadrature offsets its sampling points using the specified observation width. This change of integration nodes leaves the static sum of the intrinsic two-sided spectrum unchanged.

The [observation convention](../kernel/05_response/03_causal_response.py#L225) assigns zero width to the full response and a positive width of at least 0.00001 eV to the broadened resonant projection. A training value of −1 requests estimation from training records. The outputs `bse_spectrum` and `bse_observable_spectrum` keep the intrinsic response and the corresponding observation separate.

## Second-harmonic generation

A monochromatic field drives an electric dipole at twice the incident frequency when the electronic restoring force contains a quadratic term. With identical input frequencies, the incident field product selects the part of the susceptibility symmetric in its last two indices. For a bulk crystal the first index selects the Cartesian component of the induced nonlinear polarization.

```math
\frac{P_i^{(2)}(2\omega)}{\epsilon_0}=\sum_{jk}
\chi^{(2)}_{ijk}(-2\omega,\omega,\omega)
\mathcal E_j(\omega)\mathcal E_k(\omega) .
```

An inversion center forces the bulk electric-dipole tensor to vanish because inversion reverses the polarization but preserves the applied field product. A surface can break this symmetry even when the underlying crystal has an inversion center. The [nonlinear response](../kernel/05_response/06_response_sockets.py#L107) applies the selection rule to the atomic geometry supplied to the calculation.

### Directed bonds and inversion

For each pole, the [residue calculation](../kernel/05_response/02_residues.py#L76) combines a cubic bond moment with products of polar vectors and quadrupoles. The full permutation average of an input-symmetric tensor $`X`$ gives its symmetric part $`S`$. Subtracting that average leaves a mixed tensor $`T`$ with a vanishing cyclic sum.

```math
\begin{aligned}
X_{ijk}&=X_{ikj},\\
S_{ijk}&=(X_{ijk}+X_{jik}+X_{kij})/3,\\
T_{ijk}&=X_{ijk}-S_{ijk},\\
T_{ijk}+T_{jik}+T_{kij}&=0 .
\end{aligned}
```

A [bond contribution](../kernel/05_response/02_residues.py#L37) can distinguish the two chemical environments at opposite ends of a bond. For an exchange-odd coefficient $`c_{ij}`$ and radial envelope $`f`$, one such term is

```math
B=\frac12\sum_{i\to j}
c_{ij} f(r_{ij})\,\hat{\mathbf u}_{ij}^{\otimes 3},
\qquad c_{ji}=-c_{ij}.
```

Reversing the order of a directed pair changes the signs of both $`c_{ij}`$ and the bond direction, preserving their product. Inverting the positions at fixed atomic identities changes only the direction. Summing over a centrosymmetric cell then cancels every contribution against its inversion partner.

### Two resonances and the static limit

The pump and the emitted field sample the material at different energies. Consider a unit-mass oscillator with potential $`V(x)=\Omega^2x^2/2+gx^3/3`$ and linear damping. Its first-order displacement is proportional to the retarded propagator $`G(z)`$. The quadratic force drives an oscillation at $`2z`$, giving a response proportional to $`-gG(2z)G(z)^2`$ [Bassani and Lucarini, Eq. 7](https://doi.org/10.1007/bf03185520). The repeated pump factor can enhance a one-photon resonance even when the outgoing field is far off resonance.

The [three-propagator model](../kernel/05_response/03_causal_response.py#L481) replaces the intermediate displacement by a collective coordinate $`J`$. Positive spectral weights $`m_p`$ and the static values $`d_p=K_p(0)`$ fix its normalization.

```math
\begin{aligned}
J(z)&=\frac{\sum_p m_p K_p(z)/d_p}{\sum_p m_p},
\qquad J(0)=1,\\
A_p(z)&=K_p(2z)J(z)^2,\\
B_p(z)&=K_p(z)J(z)J(2z).
\end{aligned}
```

Placing transition $`p`$ on the outgoing leg gives $`A_p`$, while either incident leg gives $`B_p`$. The symmetric part averages all three placements, with equal weight for the two indistinguishable pump fields. For the mixed tensor, the cyclic identity makes the incident terms enter the [frequency weights](../kernel/05_response/03_causal_response.py#L500-L517) with the opposite sign.

```math
\begin{aligned}
W_{p,S}(z)&=d_p^2\,[A_p(z)+2B_p(z)]/3,\\
W_{p,T}(z)&=d_p\,[A_p(z)-B_p(z)].
\end{aligned}
```

At zero energy $`W_{p,S}=d_p^3`$ and $`W_{p,T}=0`$, which enforces static [Kleinman symmetry](https://doi.org/10.1103/PhysRev.126.1977). Both incident amplitudes enter without conjugation. A finite pump width $`\eta`$ places each of them at $`E+i\eta`$ and the emitted leg at $`2E+2i\eta`$.

Two optional [spectral moments](../kernel/05_response/03_causal_response.py#L629-L646) weight the intermediate states by $`\Omega_p^{-2}`$ and $`\Omega_p^2`$. Subtracting the primary contribution after normalization preserves the static susceptibility and changes the dispersion. This causal oscillator representation learns its residues from local geometry. The microscopic [length-gauge theory of Aversa and Sipe](https://doi.org/10.1103/PhysRevB.52.14636) resolves the phases and interference of interband and intraband matrix elements over the Brillouin zone.

### Symmetry controls on model sheets

At a pump energy of 1.2 eV the emitted light is resonant with a transition at twice that energy. The [frequency calculation](assets/scripts/generate_kernel_figures.py#L745) pairs this 2.4 eV transition with a second resonance at 3.5 eV, assigning widths of 0.16 and 0.22 eV, respectively. The input and output resonance conditions identify the same transition at two different pump energies. Damping and the contribution of the second oscillator shift the first two maxima of the symmetric amplitude to 1.18 and 2.30 eV on the sampled grid.

![Two resonance conditions, polar and centrosymmetric sheets, and symmetry components of the optical response in a Janus sheet.](assets/generated/shg-bond-and-sectors.png)

**Figure 3. Resonance and inversion in second-harmonic generation.** (a) The two frequency conditions for the lower oscillator occur at half and all of its transition energy. The pump width is 0.06 eV. (b) Moving one outer site in a trigonal prism creates an inversion partner in an octahedral layer. (c) Chemically distinct outer planes in a Janus layer permit both symmetric and mixed contributions. STF3 denotes the symmetric traceless rank-three tensor.

In the [frequency record](assets/generated/figure_provenance.json) the mixed weight vanishes at the intrinsic static point. The magnitude of the complex sum $`\lvert\sum_p W_{p,T}\rvert`$ is $`1.134\times10^{-4}`$ at the zero-energy grid point with the observation width applied. This difference results from evaluating the response above the real axis.

The [structural calculation](assets/scripts/generate_kernel_figures.py#L796-L835) holds eight poles and one set of initial network parameters fixed in double precision (seed 11). Across 161 energies between 0 and 4 eV, the maximum tensor norm falls from $`5.45\times10^{-3}`$ to $`5.17\times10^{-18}`$ in model units when the structure acquires an inversion center.

### Tensor projections

Figure 3c uses a separate three-species model with fixed polar, mixed and bond weights. The Janus layer has weight in the two fully symmetric sectors at zero frequency, yet the mixed vector dominates near 2 eV. Three output directions and six symmetric input pairs give eighteen independent entries, ten fully symmetric and eight of mixed symmetry. The [orthogonal projection](../kernel/05_response/05_objectives.py#L523) also resolves nine directions that change sign under interchange of the incident fields.

**Table 3. Rotation sectors of a polar third-rank tensor.** The first four sectors span the response to two identical incident fields.

| Sector | Dimension | Construction |
| --- | ---: | --- |
| Symmetric vector | 3 | Trace of the fully symmetric part |
| Symmetric traceless tensor | 7 | Remainder after subtracting its vector trace |
| Mixed vector | 3 | Trace of the mixed part |
| Mixed rank-two sector | 5 | Remaining input-symmetric anisotropy |
| Input-odd residual | 9 | Antisymmetry between incident fields |

Tracing the last two indices of $`S`$ isolates a vector $`v_i=\sum_j S_{ijj}`$ whose contribution to the fully symmetric tensor is

```math
S^{(1)}_{ijk}=
\frac{v_i\delta_{jk}+v_j\delta_{ik}+v_k\delta_{ij}}{5}.
```

The trace of the first term contains three copies of the vector and the two permutations supply one each. Orthogonality preserves the squared norm separately for each quadrature. Summing the five squared norms over both quadratures reproduced the Cartesian result to $`8.67\times10^{-19}`$ across the Janus grid. The [sector loss](../kernel/05_response/05_objectives.py#L551-L609) applies this decomposition at frequencies where all complex components are available.

## Electronic and ionic response

Above the vibrational frequencies and below the electronic absorption edge, a field displaces the electronic cloud while the nuclei remain nearly stationary. As the field varies more slowly, polar vibrations acquire time to follow it. The two limits differ by the susceptibility of the internal coordinates at fixed macroscopic strain.

### Static matching at fixed positions

For a crystal with fixed nuclei, the coupling $`-\boldsymbol{\mathcal E}\cdot\boldsymbol\mu`$ sets the signs of the dipole and the field curvature.

```math
\mu_i=-\frac{\partial E_{\mathrm{tot}}}{\partial\mathcal E_i},
\qquad
\alpha^{\mathrm{field}}_{ij}
=-\frac{\partial^2 E_{\mathrm{tot}}}
{\partial\mathcal E_i\,\partial\mathcal E_j}.
```

For an energy in electronvolts and a physical field in volts per ångström, one cubic ångström of polarizability contributes [0.0694461542](../kernel/01_foundations/01_imports.py#L276) to the curvature in these units. The [static calculation](../kernel/06_orbitals/01_angular_couplings.py#L231) divides the curvature by this factor and, for a scaled input, by the square of the field scale.

The [coupled calculation](../kernel/11_energy/10_coupled_model.py#L1269) uses the interband sum for its fixed-ion target when `static_em_closure_mode` retains the default `legacy`. The `coupled_exact` setting uses the converted field curvature, while `coupled_delta` allows a bounded congruence correction to that target.

A frequency-independent map $`T`$ transports the interband spectrum $`A(z)`$ toward the target $`B`$. The [matching calculation](../kernel/06_orbitals/01_angular_couplings.py#L260) assigns residual spectral weight to directions that the transport misses, with a profile normalized to $`h(0)=1`$.

```math
\begin{aligned}
R&=B-T A(0)T^{\mathsf T},\\
A_{\mathrm{new}}(z)&=T A(z)T^{\mathsf T}+h(z)R .
\end{aligned}
```

The electronic cell tensor then satisfies $`A_{\rm new}(0)=B`$ before the addition of the vacuum background. The same transformation acts on both quadratures, leaving the intraband response of mobile carriers separate.

Static matching fixes an inverse energy moment of the absorption, whereas the electron count bounds its first energy moment. If $`M`$ and $`M_h`$ are the high-frequency coefficients of $`A`$ and $`h`$, the transformation gives

```math
M_{\rm new}=T M T^{\mathsf T}+M_h R .
```

A target three times the original isotropic polarizability triples the moment when the profile follows the original line shape. Thus the [oscillator budget](#spectral-weight-and-the-observed-tail) on the input poles need not survive static matching. A passive interband spectrum with onset $`E_g>0`$ and a fixed total electron budget imposes two bounds on the target,

```math
E_g^2 B \preceq M_{\rm new},\qquad
M_{\rm new}+W_D P_\parallel\preceq C I .
```

The first inequality follows by replacing $`E^2`$ with $`E_g^2`$ inside the first moment written as an integral over $`\operatorname{Im} A(E)/E`$. These inequalities test whether a measured onset, a field curvature and an assigned carrier weight can describe the same spectrum.

Static field matching changes the oscillator strengths even when it leaves every transition energy fixed. With `optical_sum_budget=True`, the native continuum calculation therefore tests the upper bound again. For a nonzero interband trace, the residual profile carries $`M_h=\operatorname{tr}M/\operatorname{tr}A(0)`$. If the trace vanishes, the [unit-static fallback pole](../tests/test_optical_limits.py) supplies the high-frequency numerator. A negative eigenvalue of $`CI-M_{\rm new}-W_D P_\parallel`$ beyond roundoff identifies an incompatible target and stops the calculation. An external transition basis requires an independent sum over its retained states.

### Motion of the ions

A soft vibrational mode contributes to the static dielectric response when its displacement transports charge. The same [internal relaxation](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) that softens the elastic tensor adds $`Z K^{-1}Z^{\mathsf T}`$ to the fixed-ion field response. Here $`K`$ acts on internal displacements at fixed strain, and $`Z`$ maps those displacements to a dipole. Modes with opposite effective charges can draw strength from different collective coordinates even at nearly equal frequencies.

The default `ionic_closure` predicts a [positive semidefinite ionic tensor](../kernel/05_response/02_residues.py#L263), with selected force-constant calculations providing targets in `distill` mode. The `exact_delta` route instead applies a bounded tensor correction to the sum over modes weighted by the [compliance filter](PHYSICS.md#mode-charges-and-the-optical-limit) $`f_h(\lambda)`$. Its first two derivatives match those of the inverse eigenvalue at $`h`$. Before filtering, `ionic_probed`, `ionic_stable`, `ionic_min_thz2` and `ionic_unstable_modes` record the stability of the sampled modes.

### Dimensional reduction

The [dimensional projection](../kernel/05_response/04_optical_kernel.py#L233) divides each extensive cell tensor by the measure of the periodic domain. For an isolated sheet, doubling the vacuum spacing preserves the in-plane area, including when the measured tensor index points along the normal. Normalization by the enclosing volume would halve the apparent response.

**Table 4. Assembly of the reduced tensors at fixed strain.** Here $`m`$ is the [physical measure](PHYSICS.md#mechanical-normalization), and $`\alpha_e`$ and $`\alpha_i`$ are electronic and ionic polarizability volumes. The coefficients $`w`$ and $`D`$ equal $`1/m`$ and zero below rank three. In bulk they equal $`4\pi/V`$ and the identity.

| Output | Tensor | Measurement |
| --- | --- | --- |
| `static_polarizability_reduced` | $`D+w\alpha_e`$ | Fixed ions |
| `ionic_polarizability_reduced` | $`w\alpha_i`$ | Change as the internal coordinates relax |
| `relaxed_polarizability_reduced` | $`D+w(\alpha_e+\alpha_i)`$ | Static field at fixed strain |

For a bulk cell of volume $`V`$, the electronic and ionic polarizability volumes $`\alpha_e`$ and $`\alpha_i`$ enter the dielectric response with the [vacuum term](../kernel/05_response/04_optical_kernel.py#L317) counted once.

```math
\epsilon_\infty=I+\frac{4\pi}{V}\alpha_e,\qquad
\epsilon_{\mathrm{rel}}=\epsilon_\infty+\frac{4\pi}{V}\alpha_i .
```

## Model and training settings

Spectra on a nonuniform energy grid often sample an exciton peak much more densely than the neighboring continuum. Integrating complex residuals with interval weights keeps the sampling density from setting the importance of that peak. A separate line-shape objective measures deviations in both the smooth envelope and the positions of the dominant peaks.

Physical windows can emphasize the absorption edge, the bound state and the one- and two-photon resonances. The quadrature normalizes these weights on the observed energies of each component, retaining a Cartesian comparison for partially observed nonlinear tensors. With a positive cap $`c`$, a per-structure loss $`L`$ contributes $`c\tanh(L/c)`$. This limits the influence of a sharp, poorly fitted resonance on the parameter update.

The [optical configuration](API.md#optical-and-static-response) specifies the pole bank, carrier response and screening. The independent-particle approximation and the random phase approximation can share a pole bank. The excitonic and second-harmonic calculations select their energy references separately. The parameter `optical_pole_model` selects the continuum representation by default.

**Table 5. Ionic regularization and optical fitting weights.** IPA denotes the independent-particle approximation, RPA the random phase approximation, BSE the Bethe–Salpeter equation and SHG second-harmonic generation. Zero target weights exclude their terms from the objective.

| Setting | Default | Effect |
| --- | --- | --- |
| `ionic_soft_thz2` | `0.001` | Upper edge of the softened compliance interval in THz² |
| `w_ipa`, `w_rpa`, `w_bse`, `w_shg`, `w_alpha_static` | `0.0` | Spectral and electronic static target weights |
| `w_exciton_binding`, `w_ionic_dielectric`, `w_relaxed_dielectric` | `0.0` | Binding and lattice-response target weights |
| `w_gap_pos`, `w_zero_gap`, `w_optical_onset_consistency` | `0.6`, `0.8`, `0.2` | Gap regression, metal classification and consistency of gap ordering and subgap absorption |
| `bse_resonant_eta_ev` | `-1.0` | Infer the resonant observation width on training data |
| `shg_irrep_loss`, `enable_optical_phys_window` | `False` | Sector comparisons and transition-specific weighting |
| `w_win_rpa_edge`, `w_win_rpa_sub` | `2.2`, `0.65` | [Window coefficients](../kernel/13_training/01_configuration.py#L235) near and below the absorption edge |
| `w_win_bse_exc`, `w_win_bse_qp`, `w_win_bse_band` | `2.6`, `1.4`, `0.9` | Exciton, quasiparticle and intervening energy windows |
| `w_win_shg_2p`, `w_win_shg_1p`, `w_win_shg_dc` | `2.8`, `2.0`, `1.2` | Two-photon, one-photon and static windows |
| `w_win_metal_drude` | `1.0` | Intraband window for the total response of periodic systems |
| `optical_sample_loss_cap` | `20.0` | Smooth scale for limiting large per-sample losses |

### Optical reference data

A reference spectrum specifies the one-electron Hamiltonian, spin treatment, energies, observation width, periodic measure and Cartesian frame. A paired bare and screened calculation keeps the electronic reference and observation width fixed, isolating the reaction field. For a bound excitation, the choice of free-pair reference sets the inferred binding energy. The [tensor order](INTERFACES.md) and [observation masks](DATASETS.md) retain the orientation and measured support of each spectrum.

An independent [integral](../tests/test_kernel_regression.py#L3385-L3418) resolves the resonant projection near its removable singularity. Reversing [directed pairs](../tests/test_kernel_regression.py#L7746-L7782) changes the ordering of the chemical environments while leaving the positions and identities of the atoms fixed. A [comparison with derivatives of the field energy](../tests/test_kernel_regression.py#L18738-L18761) checks the low-frequency limit through a calculation independent of the optical sum.

The [figure calculations](REPRODUCIBILITY.md#calculations-behind-the-figures) record the input energies, peak locations, observation widths and symmetry residuals in [machine-readable form](assets/generated/figure_provenance.json).
