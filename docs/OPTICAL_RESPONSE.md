# Optical response from the static limit to the second harmonic

**Yufeng Zhan and Guohua Hu**

An electric field polarizes the electrons in a crystal. At frequencies far below the first electronic excitation, the electrons follow a slowly varying field. At resonance, the timing of their motion relative to the field determines how much energy they absorb. The real and imaginary parts of a retarded response describe both effects.

The [optical kernel](../kernel/05_response/04_optical_kernel.py#L3) uses this connection to match the bound-electron spectrum to the static polarizability at fixed ionic positions. The optical and static calculations share the [E(3)-equivariant atomic state](WHY_E3_MIU_GNN.md). The tensor order of the response determines how the polarization transforms when the material rotates or reflects.

![A shared electronic prior feeds screened spectra, bound excitons and a symmetry test for second-harmonic generation.](assets/proposal/optical-dyson-bse-shg-pipeline.png)

*Optical response pathways.* The independent-particle approximation (IPA) gives the bare transition spectrum. Local fields modify this spectrum in the random phase approximation (RPA). The Bethe–Salpeter equation (BSE) branch represents electron–hole attraction. The bottom path illustrates second-harmonic generation (SHG) and the cancellation of the electric-dipole signal in a centrosymmetric material.

## Transition energies and electronic character

The fundamental gap is the separation of the valence maximum and conduction minimum. A photon carries little crystal momentum, so a vertical transition connects two states at the same wave vector. The lowest such transition can cost more energy than the fundamental gap.

The [electronic prior](../kernel/05_response/01_electronic_prior.py#L252) predicts these energies from pooled atomic features. It orders the fundamental and direct gaps within a single-particle Hamiltonian. A signed quasiparticle correction changes the vertical excitation energy. A binding energy then sets the lowest excitonic energy, subject to a positive onset floor.

| Quantity | Output of the electronic prior | Role |
| --- | --- | --- |
| Positive gap estimate | `fundamental_gap_pos_ev` | Conditional gap on the insulating branch |
| Zero-gap probability | `zero_gap_prob` | Probability used for the reported gap |
| Direct transition | `direct_gap_ev` | Lowest vertical gap for the primary Hamiltonian |
| Independent-particle transition | `ipa_direct_gap_ev` | Reference energy for the bare spectrum |
| Quasiparticle gap | `qp_direct_gap_ev` | Direct gap after the signed correction |
| Excitonic onset | `exciton_edge_ev` | Energy after electron–hole binding |

A scalar-relativistic calculation and a calculation with spin–orbit coupling can have different gaps. With separate reference axes, the [energy mapping](../kernel/05_response/01_electronic_prior.py#L199) allows the gap to open or close between Hamiltonians. The [training-set threshold](MULTISOURCE_AND_CALIBRATION.md) converts a probability into a reported zero or positive gap. The Drude weight uses a continuous carrier gate and vanishes for isolated molecules.

## Absorption at the continuum edge

The [pole bank](../kernel/05_response/01_electronic_prior.py#L393) builds an increasing sequence of transition energies from positive increments above a reference edge. Each pole has an intrinsic width and a static weight. The linear, excitonic and second-harmonic branches use separate pole banks with the same parameterization.

Throughout this guide, $`\omega`$ denotes photon energy. An observation width $`\eta`$ places the evaluation point at $`z=\omega+i\eta`$. The [continuum term](../kernel/05_response/03_causal_response.py#L3) averages the retarded square root over squared onset energies,

```math
V(z)=\frac{1}{E_{\mathrm{hi}}^2-E_{\mathrm{lo}}^2}
\int_{E_{\mathrm{lo}}^2}^{E_{\mathrm{hi}}^2}\sqrt{z^2-t}\,dt .
```

For an insulating material with zero metallic weight, the root is imaginary below $`E_{\mathrm{lo}}`$ on the real frequency axis. The factor $`-iV`$ then contributes only a real shift to the denominator. Absorption opens as the real part of $`V`$ grows above the lower edge. This construction ties dispersion to absorption through the same analytic response.

The [observation model](../kernel/05_response/03_causal_response.py#L510) evaluates a spectrum at finite width when the reference includes broadening. A broadened spectrum can have intensity below the edge. Its first sample at $`\omega=0`$ evaluates the response at $`i\eta`$. The intrinsic static calculation uses $`z=0`$.

## Screening a pair of transitions

For each transition $`p`$, the [rank-two readout](../kernel/05_response/01_electronic_prior.py#L451) forms a tensor $`F_{ip}`$ from atomic scalars, the transverse projector and traceless second-rank features. The residue $`R_p=a\sum_i F_{ip}F_{ip}^{\mathsf T}`$ is positive semidefinite for positive amplitude $`a`$. The independent-particle response is $`A(z)=\sum_p K_p(z)R_p`$.

A polarization induces a local field that acts back on the electrons. For a positive semidefinite interaction $`D`$ and a common charge vertex, the screened response is

```math
A_{\mathrm{scr}}(z)=A(z)[I+D A(z)]^{-1}.
```

At zero frequency the local field reduces the static response in the sense that $`A_{\mathrm{scr}}(0)\preceq A(0)`$. At high frequency the leading $`1/z^2`$ coefficient is unchanged. The [mode-dependent calculation](../kernel/05_response/03_causal_response.py#L843) also allows each transition to couple differently to the charge density. Both calculations operate on cell polarizabilities before division by the periodic measure.

![Interband onset, screened resonance shifts, a spectral-weight bound and the absorption loss on a broadened reference.](assets/generated/optical-causal-kernel-and-dyson.png)

*Two-pole calculation.* The pole energies are 2.6 and 3.8 eV. The lower continuum edge is 1.53 eV. The screening coefficients are 0, 0.08 and 0.22 in inverse response units. At an observation width of 0.05 eV, the largest absorption peak occurs at 2.60, 4.17 and 4.94 eV, respectively. The lower panels show the all-electron bound and the effect of an added absorption peak below the gap.

### Spectral weight and the observed tail

The optional [oscillator-strength constraint](../kernel/05_response/02_residues.py#L415) uses the Thomas–Reiche–Kuhn sum rule. For a cell with electron count $`N_e=\max(\sum_i Z_i-Q,0)`$, the capacity is $`C=N_e e^2\hbar^2/m_e`$ in the kernel’s electrostatic units. With positive capacity and raw spectral moment $`M`$, the factor

```math
f=\frac{C}{(C^8+\operatorname{Tr}M^8)^{1/8}}
```

keeps every eigenvalue of $`fM`$ below the bound. The linear branch includes the carrier contribution when active. The excitonic branch recomputes its moment after changing the residues. The electron count supplies both branches with the same physical scale.

The [absorption loss](../kernel/13_training/08_optical_losses.py#L112) integrates excess intensity above the observed tail. Trapezoidal weights use intervals observed at both endpoints. The onset window stays fixed during differentiation. In the example above, the loss is zero for the reference spectrum and 0.0996 after adding the low-energy peak.

## Bound electron–hole pairs

Electron–hole attraction can place an optically active excitation below the quasiparticle continuum. The [exciton branch](../kernel/05_response/06_response_sockets.py#L74) centres its pole sequence on the excitonic onset. A positive gain rescales each linear residue. In a wire or sheet, a [transverse transformation](../kernel/05_response/03_causal_response.py#L624) also changes the polarization perpendicular to the periodic subspace while retaining mixed tensor components.

A reference spectrum may use a rigid shift of the transition energies. The field `bse_resonant_reference` specifies the reference as `kernel`, `direct` or `ipa`. For a declared reference energy $`E_{\mathrm{ref}}`$, the [resonant grid](../kernel/05_response/03_causal_response.py#L206) samples the model at $`\omega+E_{\mathrm{QP}}-E_{\mathrm{ref}}`$. The pole residues and the intrinsic two-sided spectrum retain the quasiparticle convention.

## Second-harmonic generation

A monochromatic field produces a polarization at twice the incident frequency through the third-rank tensor $`\chi^{(2)}_{ijk}(-2\omega,\omega,\omega)`$. The first index selects the outgoing polarization. Exchanging the two incident fields leaves the response unchanged.

Spatial inversion reverses the polarization and both incident fields. Their product is even, so the electric-dipole tensor changes sign. In a centrosymmetric crystal the inverted structure is equivalent to the original one. The two conditions require the bulk electric-dipole signal to vanish.

The [third-rank readout](../kernel/05_response/02_residues.py#L76) combines a fully symmetric tensor with a mixed component. Its optional [bond contribution](../kernel/05_response/02_residues.py#L37) couples an exchange-odd chemical coefficient to odd moments of the bond direction. Reversing the edge convention changes both signs. Inverting the crystal changes only the spatial factor.

### Two resonances and the static limit

The [frequency factors](../kernel/05_response/03_causal_response.py#L424) place one transition on the outgoing leg or on either incident leg. With virtual amplitude $`J(0)=1`$, these placements give

```math
A_p(z)=K_p(2z)J(z)^2,\qquad
B_p(z)=K_p(z)J(z)J(2z).
```

The symmetric weight contains $`A_p+2B_p`$ and the mixed weight contains $`A_p-B_p`$. A resonance at photon energy $`E_p`$ can contribute at both $`E_p/2`$ and $`E_p`$. At $`z=0`$, the mixed weight vanishes and the response has full permutation symmetry, the static Kleinman limit. Optional virtual moments emphasize the low- and high-energy parts of the intermediate spectrum while preserving this limit.

![Two resonance conditions, polar and centrosymmetric sheets, and symmetry components of the optical response in a Janus sheet.](assets/generated/shg-bond-and-sectors.png)

*Second-harmonic generation in model sheets.* The two-pole calculation on the left uses an incident width of 0.06 eV. The intrinsic mixed weight is zero at zero frequency. For ideal trigonal-prismatic and octahedral sheets, the largest response norms were $`5.33\times10^{-3}`$ and $`5.05\times10^{-18}`$ in model units. The two structures share the same fixed network parameters. The Janus example replaces one outer atomic layer and breaks the horizontal mirror symmetry.

### Tensor projections

For two identical incident fields, the last two indices span six symmetric pairs. The [orthogonal basis](../kernel/05_response/05_objectives.py#L523) resolves the resulting 18 components into four rotation sectors. A separate projection measures the part of a supplied tensor that is odd under exchange of the input fields.

| Component | Dimension | Physical interpretation |
| --- | ---: | --- |
| Symmetric vector | 3 | Trace of the fully symmetric tensor |
| Symmetric traceless tensor | 7 | Third-order angular dependence |
| Mixed vector | 3 | Dispersive vector contribution |
| Mixed rank-two sector | 5 | Dispersive anisotropy |
| Input-odd residual | 9 | Departure from identical-input symmetry |

For the simulated Janus sheet, the sum of squared projection norms agreed with the squared Cartesian norm to within $`1.74\times10^{-18}`$. The [numerical record](assets/generated/figure_provenance.json) gives the individual static projections, the observation width and the intrinsic mixed weight.

## Electronic and ionic response

The [static matching step](../kernel/06_orbitals/01_angular_couplings.py#L215) takes the zero-frequency bound-electron response at fixed ionic positions. A conductor also has an intraband contribution whose susceptibility is singular in the static limit. The kernel treats that contribution separately.

The [ionic readout](../kernel/05_response/02_residues.py#L263) supplies an additive lattice polarizability. If the electronic and ionic cell polarizabilities are $`\alpha_e`$ and $`\alpha_i`$, the [dimensional projection](../kernel/05_response/04_optical_kernel.py#L233) gives

| System | Fixed ions | Relaxed ions |
| --- | --- | --- |
| Molecule | $`\alpha_e`$ | $`\alpha_e+\alpha_i`$ |
| Wire of repeat length $`L`$ | $`\alpha_e/L`$ | $`(\alpha_e+\alpha_i)/L`$ |
| Sheet of area $`A`$ | $`\alpha_e/A`$ | $`(\alpha_e+\alpha_i)/A`$ |
| Bulk cell of volume $`V`$ | $`I+4\pi\alpha_e/V`$ | $`I+4\pi(\alpha_e+\alpha_i)/V`$ |

A sheet retains its out-of-plane response when the vacuum height changes. In a bulk crystal the vacuum contribution enters the dielectric tensor once.

## Model and training settings

The table gives constructor defaults for [ModelConfig](../kernel/03_backbone/01_configuration.py) and [TrainConfig](../kernel/13_training/01_configuration.py). A training preset or checkpoint can select a different combination.

| Setting | Default | Effect |
| --- | --- | --- |
| `optics_poles` | `16` | Number of poles per bank |
| `optics_enable_drude` | `True` | Free-carrier response in periodic directions |
| `independent_ipa` | `None` | Separate single-particle reference axes |
| `learn_ipa_response` | `False` | Paired bare and screened spectra with a learned reaction field |
| `ipa_modal_screening` | `False` | Transition-dependent charge vertices |
| `optical_sum_budget` | `False` | All-electron bound on the linear oscillator moment |
| `shg_bond_response` | `False` | Directional bond moments with exchange-odd coefficients |
| `shg_virtual_moments` | `False` | Two additional virtual-energy moments |
| `linear_normalize_multipoles`, `shg_normalize_multipoles` | `False` | Normalize local angular components |
| `shg_irrep_loss` | `False` | Evaluate the spectral error in the projected tensor basis |
| `w_ipa`, `w_rpa`, `w_bse`, `w_shg`, `w_alpha_static` | `0.0` | Weights of the corresponding optical targets |
| `w_gap_pos`, `w_zero_gap`, `w_optical_onset_consistency` | `0.6`, `0.8`, `0.2` | Positive-gap error, zero-gap classification and excess absorption |
| `enable_optical_phys_window` | `False` | Spectral weights near selected transitions |
| `optical_sample_loss_cap` | `20.0` | Robust per-sample loss scale |

The [interface guide](INTERFACES.md) lists the returned tensors and axis order. The [equation index](FORMULAE.md#equation-index) links each operation to its source. The [calculation guide](REPRODUCIBILITY.md#calculations-behind-the-figures) gives the commands and parameters for the figures.
