# Energy, symmetry and material response

**Yufeng Zhan and Guohua Hu**

E3-miu-GNN evaluates the energy of atoms at specified positions, charge, spins and applied electric field. Derivatives of that energy describe the response to displacement, strain, spin rotation and electric perturbation. Frequency-dependent spectra also require electronic transition energies and amplitudes.

## Spatial and magnetic symmetry

Let $`R`$ be an orthogonal transformation and $`\mathbf t`$ a translation. In a neutral cluster the scalar energy of the coupled system satisfies

```math
E(\{R\mathbf r_i+\mathbf t\},\{\det(R)R\mathbf S_i\},R\boldsymbol{\mathcal E})
=E(\{\mathbf r_i\},\{\mathbf S_i\},\boldsymbol{\mathcal E}).
```

In a periodic structure, the cell and image shifts transform with the atoms. The graph uses relative displacements. Its polar and axial features follow distinct transformation laws under reflection. This gives the [default backbone](WHY_E3_MIU_GNN.md) E(3) equivariance.

The electric field is polar and even under time reversal. Spin is axial and odd under time reversal. Simultaneous reversal of all spins preserves the exchange, anisotropy and Dzyaloshinskii–Moriya energies. The effective magnetic fields reverse with the spins.

## Energy and its derivatives

The [coupled model](../kernel/11_energy/10_coupled_model.py) sums contributions from local bonding, charge redistribution, dispersion, magnetic interactions and the electric field. Its mechanical and magnetic observables have the common form

```math
\mathbf F_i=-\nabla_{\mathbf r_i}E_{\mathrm{tot}},\qquad
\mathbf H_i^{\mathrm{eff}}=-\nabla_{\mathbf S_i}E_{\mathrm{tot}},\qquad
\Phi_{i\alpha,j\beta}=\frac{\partial^2 E_{\mathrm{tot}}}
{\partial r_{i\alpha}\partial r_{j\beta}}.
```

The force constants $`\Phi`$ describe how neighbouring atoms respond to a displacement. Mixed derivatives with respect to position and spin give the [reciprocal magnetic and mechanical response](COUPLING.md#mechanical-and-magnetic-response).

The electric dipole follows from $`\boldsymbol\mu=-\partial E_{\mathrm{tot}}/\partial\boldsymbol{\mathcal E}`$. At fixed ionic positions, the field derivative of this dipole gives the electronic polarizability. The [unit conversion](FORMULAE.md) expresses polarizability as a volume. A displacement derivative gives the Born effective charge $`Z^{*}_{i,\alpha\beta}=\partial\mu_\alpha/\partial r_{i\beta}`$ in a consistent polarization convention.

The field coupling of an isolated cluster uses positions relative to its centre. For a periodic system the default charge-flow calculation uses local displacements in the lattice metric. A uniform translation of a charged cluster changes the raw, origin-dependent charge moment by $`Q\mathbf t`$.

## Mechanical normalization

Write $`P_d`$ for the projector onto the periodic subspace. For a cell of rank $`d>0`$, the [stress](../kernel/11_energy/02_derivatives.py) is

```math
\sigma^{(d)}=\frac{c_d}{M_d}P_d
\,\operatorname{sym}\!\left(\frac{\partial E_{\mathrm{tot}}}{\partial\varepsilon}\right)P_d .
```

| System | Measure $`M_d`$ | Conversion $`c_d`$ | Output |
| --- | --- | ---: | --- |
| Wire | Repeat length | 1 | `stress_wire` in eV/Å |
| Sheet | In-plane area | 16.02176634 | `stress_sheet` in N/m |
| Bulk crystal | Volume | 1 | `stress` in eV/Å³ |

Projection removes the non-periodic strain components from the wire and sheet stresses. The in-plane area of a sheet stays fixed as the vacuum height increases.

![Sheet response under vacuum expansion, the lowest stiffness eigenvalue under distortion and classification thresholds from training data.](assets/generated/dimensional-mechanics-and-calibration.png)

*Dimensional response and calibration.* The area-normalized sheet response stays fixed as the height of the vacuum region increases. At fixed model weights, the smallest Mandel eigenvalue ranges from 7.91 to 9.43 N/m across twelve distorted sheets. The final panel applies the [threshold fitted on synthetic training scores](MULTISOURCE_AND_CALIBRATION.md) to an independent sample.

The clamped-ion piezoelectric tensor uses $`e_{\alpha\beta\gamma}=V_0^{-1}\partial\mu_\alpha/\partial\varepsilon_{\beta\gamma}`$. The reference volume $`V_0`$ is held fixed in this convention. The output axes follow polarization first and strain last.

## Electrostatics and polarization

[Charge equilibration](../kernel/11_energy/03_electrostatics.py) assigns site electronegativities $`\chi_i`$ and hardnesses $`\eta_i`$. The Coulomb matrix $`K^{(d)}`$ depends on the periodic directions. The site charges minimize

```math
E_q=(\boldsymbol\chi+\boldsymbol\phi_{\mathrm{ext}})^\mathsf T\mathbf q+
\frac12\mathbf q^\mathsf T
[\operatorname{diag}(\boldsymbol\eta)+K^{(d)}]\mathbf q,
\qquad \mathbf 1^\mathsf T\mathbf q=Q.
```

An orthonormal basis of the neutral subspace preserves the total charge during the solve. The open-boundary kernel can use Gaussian site charges. Periodic calculations use a wire sum, a slab correction or a three-dimensional Ewald calculation according to the cell and model configuration.

[Induced polarization](../kernel/11_energy/04_polarization.py) couples local polarizabilities through a damped dipole interaction. For the block polarizability $`A`$, interaction matrix $`T`$ and driving field $`\mathbf E_{\mathrm{drv}}`$, a symmetric linear solve gives

```math
(I-A^{1/2}TA^{1/2})\mathbf x=A^{1/2}\mathbf E_{\mathrm{drv}},
\qquad \mathbf p=A^{1/2}\mathbf x .
```

The [dispersion calculation](../kernel/11_energy/06_dispersion.py) uses the charge distribution to determine the D4 coefficients. Its periodic form includes translated image pairs. The [charge-conditioned energy readout](../kernel/11_energy/01_potential.py) separately uses $`Q/N`$, which stays constant under replication of the cell and its charge.

## Magnetic interactions

For a set of distinct interacting pairs, the [spin Hamiltonian](../kernel/11_energy/07_magnetism.py) takes the form

```math
E_{\mathrm{spin}}
=-\sum_{i<j}J_{ij}\mathbf S_i\cdot\mathbf S_j
+\sum_i\mathbf S_i^\mathsf T D_i\mathbf S_i
+\sum_{i<j}\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j).
```

The symmetric traceless tensor $`D_i`$ describes single-ion anisotropy. Exchange of the two sites reverses the spin cross product. In the exchange-odd parameterization the axial vector $`\mathbf D_{ij}`$ reverses as well, preserving the pair energy. Feedback through the [atomic features](COUPLING.md) allows spin order to influence the other energy terms.

## Relaxed ions and optical response

At a stable equilibrium the harmonic relaxation of the internal coordinates reduces the clamped-ion stiffness. Let $`U`$ be the cell energy, $`u`$ the internal displacements and $`K=U_{uu}`$ the force-constant matrix. The relaxed stiffness at fixed cell measure $`M_d`$ is

```math
C_{\mathrm{rel}}=\frac{1}{M_d}\left(U_{\varepsilon\varepsilon}-
U_{\varepsilon u}K^+U_{u\varepsilon}\right).
```

The inverse acts on the internal subspace after removal of rigid translations. In the harmonic approximation, force constants and Born effective charges determine the lattice contribution to the static dielectric response. The [ionic readout](../kernel/05_response/02_residues.py#L263) models this contribution with a sum of positive semidefinite tensors. The [optical kernel](OPTICAL_RESPONSE.md) matches the zero-frequency interband response to the electronic polarizability.

The [band and phonon calculation](QUANTUM_BAND_AND_EPC.md) combines these responses in polar scattering. The [equation reference](FORMULAE.md) maps the individual terms to their source definitions.
