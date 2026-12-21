# Charge and spin feedback in the atomic graph

**Yufeng Zhan and Guohua Hu**

Two atoms can have the same nearest neighbors and experience different electric potentials. The charge and potential at each site carry that distinction into the local interaction. Magnetic order provides a second route through the alignment of neighboring spins. This exchange between physical descriptions gives [*miu* its meaning](WHY_E3_MIU_GNN.md).

The central column below follows one atomic environment from the neighbor cutoff to the short-range energy. The blue and coral paths split where their energy terms enter the total. Electric and magnetic information also returns through the lower panel to the next atomic update. The three numbered layers describe distinct physical contributions within the energy stage of [Socket-v6](ARCHITECTURE.md).

![Charge equilibration and a spin Hamiltonian supply four scalar inputs to the graph. Energy derivatives give forces and magnetic fields.](assets/proposal/mixed-granularity-charge-spin-film.png)

*Electric and magnetic contributions to a common energy.* Charge equilibration (QEq) constrains the sum of the site charges. The magnetic branch calculates exchange, anisotropy and, when enabled, the Dzyaloshinskii–Moriya interaction (DMI). Feature-wise linear modulation (FiLM) returns scalar information from both branches to the graph.

[Local fields](#from-a-graph-to-its-local-fields) · [Feedback](#feedback-steps-and-residuals) · [Energy decomposition](#energy-decomposition) · [Mixed derivatives](#mechanical-and-magnetic-response) · [Simulation](#ase) · [Phonons](#finite-displacement-phonons) · [Export](#sevennet-style-interoperability)

## From a graph to its local fields

The [first evaluation](../kernel/11_energy/10_coupled_model.py#L775) computes the atomic features and the local energy. The same features determine the electronegativity and hardness used in charge equilibration. The magnetic calculation draws its site tensors and bond features from the same geometry and species assignment.

### Charge transfer at fixed total charge

Write K for the Coulomb kernel and h for the site hardness including the stabilizing shift. The linear term b combines the electronegativity and the external potential. For one structure with total charge Q, the [charge calculation](../kernel/11_energy/03_electrostatics.py#L614-L654) minimizes

```math
E_q(\mathbf q)=\mathbf b^{\mathsf T}\mathbf q
 +\tfrac12\mathbf q^{\mathsf T} H\mathbf q,
\qquad H=K+\mathrm{diag}(\mathbf h),
\qquad \mathbf 1^{\mathsf T}\mathbf q=Q .
```

The charge constraint leaves one fewer variable than the number of sites. For N sites, choose a matrix B whose orthonormal columns span the subspace perpendicular to the uniform vector. Every charge vector in the following parameterization satisfies the prescribed total.

```math
\mathbf q=\mathbf q_0+B\mathbf z,
\qquad \mathbf q_0=(Q/N)\mathbf 1,
\qquad B^{\mathsf T}\mathbf 1=0 .
```

The stationarity condition in this subspace gives a symmetric system.

```math
(B^{\mathsf T}HB)\mathbf z
=-B^{\mathsf T}(H\mathbf q_0+\mathbf b).
```

The reduced matrix receives a precision-dependent diagonal regularizer before Cholesky factorization. A regularizer confined to these coordinates leaves the total charge constraint intact. For a single site the charge is Q and there are no internal transfer coordinates. The electric signal returned to the atomic graph consists of the charges and the potential `Kq`. The choice of K follows the [boundary conditions](PHYSICS.md) of each structure.

### A neutral pair in a uniform field

A neutral pair has a single charge-transfer coordinate x, with site charges x and −x. Let d point from the second site to the first, and hold the atomic features fixed during one solve. The uniform field changes the electronegativity difference by the potential drop along d. For symmetric H, the energy reduces to

```math
\begin{aligned}
\kappa &= H_{11}+H_{22}-2H_{12},\\
E_q(x) &= (\chi_1-\chi_2-\mathbf d\cdot\boldsymbol{\mathcal E})\,x
+\tfrac12\kappa x^2 .
\end{aligned}
```

The curvature κ measures the cost of moving charge between the sites. For positive curvature the equilibrium charge and the field derivative of the charge dipole are

```math
x=\frac{\mathbf d\cdot\boldsymbol{\mathcal E}-(\chi_1-\chi_2)}{\kappa},
\qquad
\frac{\partial(x\mathbf d)}{\partial\boldsymbol{\mathcal E}}
=\frac{\mathbf d\mathbf d^{\mathsf T}}{\kappa}.
```

This response has rank one because the field enters only through its projection along the bond. A longitudinal field changes the two charges by equal and opposite amounts. A transverse field can induce local dipoles at equal site potentials.

In the following double-precision calculation, two sites separated by 2 Å have the same Gaussian width, taken from the carbon entry. Assigning unequal values of `chi` breaks the equivalence of the two sites while keeping their electrostatic kernels symmetric under exchange. The difference is 1 eV per elementary charge. The [molecular solver](../kernel/11_energy/03_electrostatics.py#L383) adds the same molecular hardness correction to both sites.

```python
from types import SimpleNamespace
import torch
from E3_miu_GNN import DifferentiableQEq, ModelConfig

r = torch.tensor([[-1., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
pair = SimpleNamespace(
    positions=r, atomic_numbers=torch.tensor([6, 6]),
    batch=torch.zeros(2, dtype=torch.long),
    cell=r.new_zeros(3, 3), pbc=torch.zeros(3, dtype=torch.bool)
)
solve = DifferentiableQEq(ModelConfig(enable_qeq=True, dtype="float64"))
field = r.new_zeros(1, 3, requires_grad=True)
state = solve(
    batch=pair, field=field, total_charge=r.new_zeros(1),
    chi=r.new_tensor([2., 1.]), hardness=r.new_tensor([2., 2.])
)
q = state["charges"]
dipole = q @ r
slope, = torch.autograd.grad(dipole[0], field)
torch.testing.assert_close(q.sum(), r.new_zeros(()))
print(q.detach().tolist(), dipole.detach().tolist(), slope.tolist())
```

The charge-transfer curvature is 21.3835 eV per squared elementary charge. At zero field the more electronegative site gains electron density and the dipole points along positive x. The calculated slope gives the dipole derivative in field units, before conversion to the polarizability volume reported by the default model.

| Quantity at zero applied field | Calculated value |
| --- | ---: |
| First and second site charges | −0.046765 e and +0.046765 e |
| Dipole along x | 0.093530 e Å |
| Change in x dipole per unit x field | 0.187060 e Å² V⁻¹ |
| Change in x dipole per unit y or z field | 0 e Å² V⁻¹ |

### Magnetic order on a bond

For a pair with fixed exchange coefficient J and Dzyaloshinskii–Moriya vector D, the [pair energy](../kernel/04_geometry/04_elasticity.py#L60) is

```math
E_{ij}=-J_{ij}\,\mathbf S_i\cdot\mathbf S_j
+\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j).
```

A positive value of J favors parallel spins under this sign convention. The cross product distinguishes opposite senses of rotation between two noncollinear spins. In the exchange-odd convention, reversing a bond reverses D as well as the cross product. The energy of the pair is independent of its chosen orientation.

The [spin Hamiltonian](../kernel/11_energy/07_magnetism.py#L7) counts one representative of each bond and adds a site term for single-ion anisotropy. A periodic bond from a site to its own image has equal endpoint indices. Opposite orientations of the same interaction carry opposite image translations.

### Neighbor alignment

The spin quantity that returns to the local representation measures the alignment at each site. In the [smooth-cutoff model](../kernel/11_energy/10_coupled_model.py#L412) the numerator sums the weighted pair correlations and the denominator controls the dependence on coordination.

```math
m_i=\frac{\sum_j f_c(r_{ij})\,\mathbf S_i\cdot\mathbf S_j}
{\sqrt{1+\left(\sum_j f_c(r_{ij})\right)^2}} .
```

A neighbor leaving the interaction region loses its influence continuously. In the limit of vanishing coordination, the denominator tends to one and the alignment tends to zero. Earlier checkpoints with discrete neighbor counts use the arithmetic mean of the pairwise dot products.

## Modulation of the atomic features

Each site supplies FiLM with two invariant scalars for the electric state and two for the magnetic state. The magnetic inputs encode the length of the spin and its orientation relative to neighboring spins. The [smooth bound](../kernel/03_backbone/03_radial_filters.py#L136) scales a large input continuously while preserving unit slope at the origin.

```math
b_c(x)=\frac{x}{\sqrt{1+(x/c)^2}} .
```

Let the electric and magnetic activity factors be a and d. In the internal units of the model the input to an interaction block is

```math
\mathbf c_i =
\bigl(
a_i\tanh q_i,\,
a_i\tanh(\phi_i/10),\,
d_i b_4(\mathbf S_i\cdot\mathbf S_i),\,
d_i b_4(m_i)
\bigr).
```

Reversing every spin preserves both magnetic inputs. Under an orthogonal transformation R an axial vector transforms as det(R) times R acting on the vector. The two determinant factors in each dot product cancel, so both inputs preserve their values under reflection as well as rotation.

### Channel gains and scalar shifts

Before each [interaction block](../kernel/03_backbone/06_propagation.py#L185), a learned affine map takes the four inputs to three scalars per feature channel. Denote its outputs for one channel by g, h and u. The scalar feature receives a gain and a shift.

```math
s'=\bigl(1+0.25\tanh g\bigr)s+b_5(h).
```

Each directional feature receives a gain shared by all its components.

```math
X'=\bigl(1+0.25\tanh u\bigr)X,
\qquad X\in\{\mathbf v,\mathbf a,T^{(2)},T^{(3)}\}.
```

The gain in each channel lies between 0.75 and 1.25 and multiplies the polar vector, axial vector and available tensor orders. This scalar multiplication commutes with every orthogonal transformation acting on a given tensor. The additive term acts only on the scalar channel because a fixed vector offset would select a preferred direction.

The zero condition vector at the [initial evaluation](../kernel/11_energy/10_coupled_model.py#L754) leaves the learned bias of the affine map intact. Setting the activity of the entire modulation to zero after projection gives the identity. Suppressing only the magnetic inputs leaves charge and potential feedback intact.

## Feedback steps and residuals

With `enable_film=True`, the coupled calculation performs an initial evaluation followed by `max(1, coupling_iterations)` updates when the electric or magnetic mechanism is active. A fresh [configuration](../kernel/03_backbone/01_configuration.py#L93) specifies two updates. Each update recomputes the site features, bond features, local energy, charge solution and active magnetic observables.

The charge used to condition the next pass is the equal-weight average of the previous input and the new charge solution. Writing a bar over the conditioning state gives

```math
\overline{\mathbf q}^{\,k+1}=
\tfrac12\overline{\mathbf q}^{\,k}+\tfrac12\mathbf q^{k+1}.
```

Both terms have total charge Q, so the interpolated state does as well. The reference moment used to calculate the next residual follows the same rule. The potential follows this averaging rule when `periodic_charge_flow` is enabled and otherwise takes the value from the latest solve. The final energy uses the charge solution at the last pass.

The inner charge and dipole solutions answer different numerical questions from the change between feedback passes. The [reported residuals](../kernel/11_energy/10_coupled_model.py#L845-L866) separate these effects.

| Diagnostic | Calculation on one structure |
| --- | --- |
| `qeq_residual` | Larger numerical value of the maximum absolute stationarity residual and the absolute total-charge error in the QEq solve |
| `qeq_stability_shift` | Shift applied to the site hardness before the charge solve |
| `deq_residual` | Maximum absolute residual of the scaled induced-dipole linear system |
| `deq_iterations`, `deq_stability_shift` | The direct induced-dipole solve records one solve and the applied stability shift |
| `coupling_residual_electric` | Mean absolute change from the previous conditioning charges to the new solution |
| `coupling_residual_spin` | Mean norm of the change in the site moments from their previous reference |
| `coupling_residual` | Larger numerical value of the two feedback changes |

The update count fixes the depth of the outer loop independently of `coupling_tol`. The charge and spin changes have distinct physical scales, and their numerical maximum serves as a training diagnostic. A positive `w_coupling_consistency` penalizes the [squared residual](../kernel/13_training/02_losses.py#L930) on graphs carrying the relevant supervision.

### The role of an applied field

For `film_zero_field=True` with QEq active, the feedback calculation uses the zero-field charge state. After the final update, the charge solver evaluates the applied field on the resulting representation. The [induced-dipole and dispersion calculations](../kernel/11_energy/10_coupled_model.py#L870-L876) use the same baseline charges, with the applied field entering the dipole calculation separately.

With `film_zero_field=False` the applied field participates in the feedback itself. A field derivative can then propagate through the charge and potential inputs at earlier updates. This choice forms part of the saved physical convention. The [checkpoint loader](../kernel/11_energy/08_field_model.py#L327) reconstructs the earlier finite-field convention for files that predate this setting.

### Mechanism selection and supervision

The [active sockets](ARCHITECTURE.md) and the selected Hamiltonian determine which interactions enter the calculation. The arguments `use_domain_terms`, `use_spin_terms`, `use_dispersion_terms` and `use_polarization_terms` can restrict individual terms. A spin-only update suppresses both electric inputs even when a fallback charge readout exists. A ground-only call follows the local potential.

An archive can contain the same structure twice, with forces on one record and an electric response on the other. Given identical physical inputs and the same active calculation, the two records describe one state. Their masks select different terms of the loss. The [forward interface](../kernel/11_energy/10_coupled_model.py#L530-L541) accepts `label_aware_coupling` for checkpoint compatibility and keeps the reference labels out of the physical calculation.

The force, stress, dipole and effective-field calculations retain the derivative path through all feedback updates. During direct response training, `response_phantom_gradient` can detach preceding states when multiple updates are active and the calculation requests no physical derivative. The [training code](../kernel/15_execution/03_training_loop.py#L886) selects this approximation in response mode, truncating the parameter gradient through the earlier updates.

## Energy decomposition

The kernel collects six terms in the [total energy](../kernel/04_geometry/03_registry.py#L196) before differentiating it. Each term also has a separate entry in the output dictionary for a direct check of the sum.

```math
E=E_{\mathrm{short}}+E_{\mathrm{local}}+E_{\mathrm{Coul}}
+E_{\mathrm{D4}}+E_{\mathrm{spin}}+E_{\mathrm{response}} .
```

The local charge contribution contains the electronegativity, the on-site hardness and the external potential acting on the charges. The Coulomb contribution equals half the contraction of charge with its internal potential. When QEq accounts for the work of the field on the charges, the response term adds the permanent dipole work and induction energy.

The [polarization solver](../kernel/11_energy/04_polarization.py#L139-L168) expresses the Thole-damped equilibrium in scaled variables. Let A be the stabilized symmetric matrix, y the transformed dipole and b the driving term. The induced dipoles contribute the following energy to the Hamiltonian.

```math
E_{\mathrm{ind}}=\tfrac12\mathbf y^{\mathsf T}A\mathbf y
-\mathbf y^{\mathsf T}\mathbf b,\qquad A\mathbf y=\mathbf b .
```

At equilibrium this gives minus half the contraction of y with b. Fields generated by neighboring charges and permanent dipoles can induce a moment even at zero applied field. The following calculation shows a finite induction contribution in the neutral copper cluster.

```python
import math
import torch
from ase.io import read
import e3mu

torch.manual_seed(41)
model = e3mu.load_checkpoint("models/base model with E-MAE 0.1428eV_atoms.pt")
atoms = read("coupling/cu4.xyz")
terms = ("energy_short", "energy_qeq", "energy_pme",
         "energy_d4", "energy_spin", "energy_response")
for mode in ("ground_only", "full_coupled"):
    out = e3mu.predict(model, atoms, device="cpu", model_mode=mode,
                       total_charge=0.0, electric_field=(0., 0., 0.),
                       spin_policy="off", properties=["energy", "forces"])
    parts = out["components"]
    total = math.fsum(parts[key] for key in terms)
    assert abs(total - out["results"]["energy"]) < 2e-6
    print(mode, out["results"]["energy"], parts)
```

| Energy in eV | `ground_only` | `full_coupled` |
| --- | ---: | ---: |
| `energy_short` | −4.306935 | 5.219127 |
| `energy_qeq` | 0 | 0.104583 |
| `energy_pme` | 0 | −0.107896 |
| `energy_d4` | 0 | 0 |
| `energy_spin` | 0 | 0 |
| `energy_response` | 0 | −10.412257 |
| Total | −4.306935 | −5.196444 |

This single-precision CPU example uses the same checkpoint and geometry in both columns. The change in `energy_short` reflects the different atomic features after feedback. The energy difference includes both the direct electric terms and the change in local bonding. For this open cluster, `energy_pme` holds the Coulomb contribution evaluated with the molecular kernel. The residual entries in `components` are diagnostics and carry no additive energy.

## Isolating the effect of spin alignment

The [four-site example](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) holds the positions, applied field and total charge fixed. Reversing the second spin preserves its length and changes its alignment with its neighbors. Reversing all four spins preserves every pairwise dot product.

The [model constructor](../kernel/11_energy/10_coupled_model.py#L26-L30) initializes the two spin columns of each modulation map to zero. The reference calculation holds the magnetic heads at fixed nonzero weights. Reversing one spin changes the energy while the site charges stay fixed. Activating spin feedback changes only the column multiplying the neighbor alignment. Its 24 entries in each interaction block run uniformly from −0.08 to 0.08.

| Site | Change in charge on reversing spin 2, in elementary charges |
| ---: | ---: |
| 1 | +4.08528 × 10⁻⁶ |
| 2 | +1.78337 × 10⁻⁵ |
| 3 | −1.01518 × 10⁻⁵ |
| 4 | −1.17672 × 10⁻⁵ |

The changes before rounding sum to 4.61 × 10⁻¹⁹ elementary charges. Spin alignment redistributes charge among the four sites while the charge constraint fixes the total. Under global spin reversal, the effective magnetic fields reverse while the energy, charges, forces, dipole and polarizability remain unchanged.

## Mechanical and magnetic response

A spin variation affects the explicit spin energy and can also change local bonding through the modulation. Both contributions enter the effective field. The conservative force and magnetic field follow from the same scalar energy.

```math
\mathbf F_i=-\nabla_{\mathbf r_i}E,\qquad
\mathbf H_j^{\mathrm{eff}}=-\nabla_{\mathbf S_j}E .
```

For a twice continuously differentiable energy, interchanging the derivatives gives

```math
\frac{\partial F_{i\alpha}}{\partial S_{j\beta}}
=-\frac{\partial^2 E}{\partial S_{j\beta}\,\partial r_{i\alpha}}
=\frac{\partial H^{\mathrm{eff}}_{j\beta}}{\partial r_{i\alpha}} .
```

The diagonal in panel c compares all 144 pairs of Cartesian spin and position components in the four-site model. Panel a records the accompanying redistribution of charge for a single spin reversal. The initial spin energy already couples forces to spins through its dependence on the atomic positions. Activating the alignment input gives the electric response an additional dependence on the spin state.

![Charge transfer after a single spin reversal, the electric response of each magnetic field, reciprocal force and spin derivatives, and a finite-difference step scan.](assets/generated/coupled-reciprocity.png)

*Mixed responses of a neutral four-site model.* Open circles mark the initial coefficients and filled symbols the calculation with spin alignment active. The color map resolves the effective-field response by site and Cartesian direction. The dashed guide in panel d shows quadratic dependence on the increment.

In panel b, an electric field along x produces effective-field responses of opposite sign at different sites. Each entry has a reciprocal measurement in the change of the dipole under a spin perturbation. The [full matrices](assets/generated/coupled-reciprocity.json) give a maximum absolute response of 1.51 × 10⁻³ e Å with alignment active. The maximum difference between the two routes over all 36 entries is 1.06 × 10⁻¹² e Å. With the initial coefficients this mixed response vanishes.

The [mixed derivative experiment](../tests/test_euclidean_symmetry.py#L213) perturbs the y component of spin 2 to measure the x force on site 1. The reciprocal calculation applies a displacement along x and measures the y component of the effective field. Both calculations use double precision and the same model initialized with seed 37. The centered differences use increments of 10⁻⁵ in the spin component and 10⁻⁵ Å in position.

| Spin input to the modulation | Force derivative | Field derivative | Absolute difference |
| --- | ---: | ---: | ---: |
| Initial weights | 3.083908797817 × 10⁻⁵ | 3.083908805407 × 10⁻⁵ | 7.59 × 10⁻¹⁴ |
| Neighbor alignment active | −3.721184461562 × 10⁻⁴ | −3.721184461264 × 10⁻⁴ | 2.98 × 10⁻¹⁴ |

Both derivatives have units of eV Å⁻¹ per unit spin. Activating the alignment coefficient reverses the sign of the mixed response while preserving agreement between the two independent estimates. Panel d shows how the discrepancy decreases approximately quadratically as the perturbation shrinks. Below 10⁻⁵, cancellation between closely spaced evaluations becomes important. The [measurement script](assets/scripts/measure_reciprocity.py) computes the full matrices and the step series.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py \
  -k 'spin_alignment_redistributes_charge or mixed_spin_displacement_response'
```

### Magnetic stress at fixed geometry

For paired magnetic states, the [reference calculation](../kernel/11_energy/10_coupled_model.py#L1040-L1098) repeats the coupled evaluation with the same strained coordinates and a different spin array. The derivative acts on the difference of total energies.

```math
\Delta\sigma_{\alpha\beta}=
\frac{1}{V}
\frac{\partial [E(\mathbf S)-E(\mathbf S_{\mathrm{ref}})]}
     {\partial\varepsilon_{\alpha\beta}} .
```

A spin-dependent change in the charge distribution can contribute to the measured stress difference. The component `stress_l3` differentiates the explicit spin energy at the target state. For a bulk crystal, the sum of `stress_l1`, `stress_l2`, `stress_l3` and `stress_dispersion` recovers the total stress. The second term groups the local charge, Coulomb and field response contributions. The [paired-state example](INTERFACES.md#spin-states) supplies both spin arrays to a single model instance.

## Connections to response calculations

The charge and spin updates end before the optical and vibrational calculations begin. Subsequent sockets use the resulting electronic state, tensor features or energy derivatives. A connection between two observables can enter the forward calculation directly or supply a consistency objective during training.

| Source | Use of the shared state | Operation |
| --- | --- | --- |
| [Equilibrated charge](../kernel/11_energy/10_coupled_model.py#L908-L948) | Induced dipoles and molecular or periodic D4 energies | Both consume the baseline site charges |
| [Potential energy surface](../kernel/13_training/07_elastic_losses.py) | Elastic response at fixed or relaxed internal coordinates | `w_elastic_consistency` weights the comparison with strain derivatives. Internal relaxation uses a Schur complement or Hessian products. |
| [Static electronic response](OPTICAL_RESPONSE.md) | Zero-frequency limit of the retarded optical response | The selected closure convention relates the electronic static tensor to the causal spectrum |
| Born effective charges and harmonic stiffness | Ionic contribution to relaxed polarizability | `ionic_closure` selects the ionic calculation. `w_ionic_anchor` weights the corresponding training constraint. |
| [Bloch energies and orbitals](QUANTUM_BAND_AND_EPC.md) | Electronic gap, metallic probability and microscopic optical baseline | `w_band_distillation` weights the electronic comparison. The optical baseline can supply the starting spectrum for a residual model. |
| [Electronic states and lattice modes](QUANTUM_BAND_AND_EPC.md) | Electron–phonon matrix elements | The scattering calculation combines orbital derivatives with phonon eigenvectors. Born charges, electronic screening and the metallic gate enter the polar term. |

An elastic readout estimates a stiffness tensor in one forward pass, while two strain derivatives measure the curvature of the selected energy. Comparing these quantities relates a learned response to a thermodynamic derivative at the same structure. The [training configuration](API.md#training-configuration) sets the frequency and weight of that comparison.

## ASE

The Atomic Simulation Environment (ASE) connects the same Hamiltonian to a trajectory, optimizer or finite-displacement calculation. The [calculator](../e3mu/calculator.py) checks the chemical species, rebuilds the neighbor graph and evaluates forces together with the energy. Its cache keeps the force associated with that geometry. Recalculate explicitly when changing custom spin arrays outside the usual ASE geometry controls.

```bash
python3 coupling/ase_example.py \
  "models/base model with E-MAE 0.43eV_atoms.pt" coupling/cu4.xyz \
  --model-mode ground_only --device cpu
```

The [standalone example](../coupling/ase_example.py) accepts `--stress` for a fully periodic structure. The calculator returns tensile stress in eV Å⁻³ with Voigt order `xx, yy, zz, yz, xz, xy`. The next example requests a full matrix for a direct comparison with the energy derivative.

### Strain derivative in a periodic cell

A uniaxial strain changes the lattice and atomic positions at fixed fractional coordinates. The [strain construction](../kernel/11_energy/02_derivatives.py#L325) also deforms the translations of periodic neighbors. Let V be the undeformed volume. For a small dimensionless strain h along x, the centered difference is

```math
\sigma_{xx}=\frac{E(+h)-E(-h)}{2hV}+O(h^2).
```

The prescribed lattice constant gives a nonzero stress. The following calculation uses the same ground-state potential for the analytic derivative and both strained structures.

```python
import numpy as np
from ase.build import bulk
from e3mu import E3MUCalculator

atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
calc = E3MUCalculator(
    "models/base model with E-MAE 0.43eV_atoms.pt",
    device="cpu", model_mode="ground_only", log=lambda _: None
)
atoms.calc = calc
sigma = atoms.get_stress(voigt=False)[0, 0]
print("Volume and stress", atoms.get_volume(), sigma)
for h in (0.01, 0.005, 0.001, 0.0001):
    energy = []
    for sign in (-1., 1.):
        trial = atoms.copy()
        change = np.diag([1. + sign*h, 1., 1.])
        trial.set_cell(atoms.cell.array @ change, scale_atoms=True)
        trial.calc = calc
        energy.append(trial.get_potential_energy())
    estimate = (energy[1] - energy[0]) / (2*h*atoms.get_volume())
    print(h, estimate, abs(estimate - sigma))
```

The four-atom cell has a volume of 47.045881 Å³. PyTorch in single precision on the CPU gave −0.01959910 eV Å⁻³ for the analytic derivative. The negative sign indicates compression under the tensile convention.

| Strain magnitude | Centered stress estimate (eV Å⁻³) | Absolute difference (eV Å⁻³) |
| ---: | ---: | ---: |
| 0.01 | −0.01959714 | 1.96 × 10⁻⁶ |
| 0.005 | −0.01959815 | 9.50 × 10⁻⁷ |
| 0.001 | −0.01961234 | 1.32 × 10⁻⁵ |
| 0.0001 | −0.01966302 | 6.39 × 10⁻⁵ |

Halving the first increment reduces the discrepancy. At the two smallest increments, single-precision subtraction discards digits shared by the two energies. The step series distinguishes the effect of finite deformation from cancellation in the subtraction.

## Finite-displacement phonons

[Phonopy](../Verify_Program_Phonon.py#L926) constructs displaced supercells and obtains the forces from the same ASE calculator. For an integer supercell matrix P the number of copies of the input cell is the absolute determinant of P. Multiplying the input charge by this number preserves charge per atom at fixed external field. The [spin mapping](../Verify_Program_Phonon.py#L1003) assigns the corresponding unit-cell directions to the supercell sites and holds them fixed during the displacements.

A residual force at the reference geometry can bias a finite difference. The default calculation subtracts the forces of the undisplaced supercell from every displaced set. For a displacement of site j along direction β by a small distance u, the harmonic relation is

```math
F_{i\alpha}(u)-F_{i\alpha}(0)=
-\Phi_{i\alpha,j\beta}\,u+O(u^2).
```

Phonopy reconstructs the force constants from these observations. The driver requests symmetrization and checks the resulting array for finite values. For an energy invariant under translation, the sum of the force changes vanishes for every displacement. The report's `max_corrected_force_drift_eV_per_A` gives the largest norm of the mean force change across displaced supercells.

```python
from pathlib import Path
from ase.build import bulk
from ase.io import write

folder = Path("build/phonons")
folder.mkdir(parents=True, exist_ok=True)
write(folder / "cu.extxyz", bulk("Cu", "fcc", a=3.61, cubic=True))
```

```bash
python3 -m e3mu phonon \
  "models/base model with E-MAE 0.43eV_atoms.pt" build/phonons/cu.extxyz \
  --model-mode ground_only --device cpu \
  --supercell 2 2 2 --displacement 0.01 \
  --dos-mesh 10 10 10 --band-npoints 101 \
  --output build/phonons/report.json
```

The 2 × 2 × 2 replication of the conventional cell contains 32 atoms. With Phonopy 4.0.1 and the single-precision CPU calculator, the maximum corrected drift was 1.05 × 10⁻⁹ eV Å⁻¹. The band report records the path selected by SeeK-path or the fallback path in reciprocal-basis fractions. The mesh controls the density of states independently of the plotted band path.

The [thermal calculation](API.md#phonon-workflow) uses the Python argument `thermal_temperatures_K` with at least two evenly spaced temperatures. The report gives vibrational free energy, entropy, heat capacity and enthalpy. Its `thermal.pretend_real` flag records any retry that treats imaginary frequencies as real in the thermal integrals. A vibrational stability assessment uses the signed spectrum before this transformation.

For mode-resolved electron–phonon scattering, [supercell differentiation](QUANTUM_BAND_AND_EPC.md) computes the harmonic matrix from energy derivatives. Comparing it with finite displacements requires the same lattice, masses, spin state, supercell, charge and Hamiltonian. The finite-displacement report gives frequencies in THz, while the scattering interface reports the corresponding phonon energies in meV.

## SevenNet-style interoperability

The [TorchScript wrapper](../kernel/12_mlx/11_torchscript.py#L286) presents the local ground model to programs that supply a SevenNet-style graph. The native checkpoint retains the coupled interactions, response calculations and derivatives. The comparison uses `ground_only` for the same neutral structure on both paths.

| Observable or interaction | Native checkpoint | TorchScript export |
| --- | --- | --- |
| Local energy and forces | Ground mode or local contribution in coupled mode | Ground energy and forces |
| Charge equilibration, long-range electrostatics, induced dipoles and D4 | Enabled coupled terms | Outside the exported graph |
| Dipoles, polarizability and Born charges | Field and mixed derivatives | Outside the exported graph |
| Spin interactions and feedback | Selected coupled calculation with its physical spin input | Outside the exported graph |
| Electronic Hamiltonian | Fixed-basis head or periodic orbital blocks with the corresponding trained weights | Outside the exported graph |
| Cauchy stress | Native strain derivative | Six zero entries for interface compatibility |
| Virial | No separate virial output | No separate virial output |

The export report names the file and records its digest. The following commands work on a copy of the checkpoint because the [export routine](../e3mu/api.py#L437) installs the generated model alongside its input.

```bash
mkdir -p build/export
cp "models/base model with E-MAE 0.43eV_atoms.pt" build/export/local.pt
python3 -m e3mu export-sevennet build/export/local.pt \
  --output build/export/export-report.json
```

### Reconstructing the periodic input

The file contains the species order and the cutoff used in training. Map each chemical symbol to its index in that order. The wrapper converts the integer image `pbc_shift` into a Cartesian translation by multiplying it once by `cell_lattice_vectors`.

The first atom below moves 0.07 Å along x to produce nonzero forces. The test exercises both the periodic image convention and the negative energy gradient.

```python
import json
from pathlib import Path
import numpy as np
import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list
from e3mu import E3MUCalculator

root = Path("build/export")
report = json.loads((root / "export-report.json").read_text())
extra = {"chemical_symbols_to_index": b"", "cutoff": b""}
scripted = torch.jit.load(report["output"], map_location="cpu", _extra_files=extra)
symbols = extra["chemical_symbols_to_index"].decode().split()
dtype = next(scripted.parameters()).dtype
atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.positions[0, 0] += 0.07
i, j, images = neighbor_list("ijS", atoms, float(extra["cutoff"]))
inputs = {
    "x": torch.tensor([symbols.index(s) for s in atoms.get_chemical_symbols()]),
    "pos": torch.tensor(atoms.positions, dtype=dtype),
    "edge_index": torch.tensor(np.stack([i, j]), dtype=torch.long),
    "pbc_shift": torch.tensor(images),
    "cell_lattice_vectors": torch.tensor(atoms.cell.array, dtype=dtype),
    "num_atoms": torch.tensor([len(atoms)]),
}
with torch.enable_grad():
    predicted = scripted(inputs)
atoms.calc = E3MUCalculator(
    root / "local.pt", device="cpu", model_mode="ground_only", log=lambda _: None
)
energy = predicted["inferred_total_energy"].item()
force = predicted["inferred_force"].detach().numpy()
print(len(i), energy, abs(energy - atoms.get_potential_energy()))
print(np.max(np.abs(force - atoms.get_forces())))
```

The 5 Å cutoff gives 168 directed edges in the displaced cell. Both single-precision CPU calculations returned −15.677528 eV for that graph. The force comparison tests the derivative of the local energy after serialization. The largest absolute difference in a force component was 6.52 × 10⁻⁹ eV Å⁻¹. A molecular dynamics calculation that evolves the cell also needs the native stress derivative.

## Workflow engines and services

A workflow can validate the [request](../coupling/task_request.schema.json), inspect the [checkpoint](../coupling/model_manifest.schema.json), execute the calculation and validate the [prediction](../coupling/prediction_result.schema.json). The request records the physical controls. The manifest identifies the weights and the result records the realized calculation.

The example uses the supplied draft 2020-12 schemas and the optional `jsonschema` package, installed with `python3 -m pip install jsonschema`. It also checks the force shape and element order against the input structure.

```python
import json
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator
from ase.io import read
import e3mu

def validate(data, name):
    schema = json.loads(Path("coupling", name + ".schema.json").read_text())
    Draft202012Validator(schema).validate(data)

task = json.loads(Path("coupling/task_example.json").read_text())
validate(task, "task_request")
manifest = e3mu.inspect_checkpoint(task["checkpoint"])
validate(manifest, "model_manifest")
result = e3mu.execute_task(task)
validate(result, "prediction_result")
record = result["structure"]
assert record["atomic_numbers"] == read(task["structure"], index=0).numbers.tolist()
assert set(record["atomic_numbers"]) <= set(manifest["model"]["elements"])
forces = np.asarray(result["results"]["forces"])
assert forces.shape == (record["atom_count"], 3)
assert np.isfinite(forces).all()
e3mu.write_json("build/coupling/manifest.json", manifest)
e3mu.write_json("build/coupling/prediction.json", result)
```

For a trajectory, validate the individual predictions inside the batch response. Preserve the structure files as well as their records when custom spin arrays are present. The [task guide](INTERFACES.md#declarative-task-interface) lists the action-specific fields and the command-line form.

## Cross-platform behavior

The loader reconstructs the checkpoint on the CPU before placing its tensors. The local paths in a task file follow the working directory on macOS, Linux or Windows. Automatic selection checks CUDA and then Metal Performance Shaders for compatible precision. An explicit `mlx` request selects the [MLX execution path](MLX_BACKEND_AND_PARITY.md) for supported native calculations.

The calculator uses eager evaluation for Metal Performance Shaders and MLX. The finite-displacement driver passes the resolved PyTorch device to its own calculator. The [installation options](API.md#installation) supply the additional solvers needed to reconstruct the selected model and process the requested observables.
