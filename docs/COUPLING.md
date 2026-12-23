# Coupled calculations and atomistic simulation

In a structural relaxation, each change in the atomic coordinates alters the forces driving the next step. A coupled calculation also redistributes charge, updates induced dipoles and evaluates the magnetic interaction at the new geometry. The checkpoint determines which of these processes contribute to the energy sampled by the optimizer.

## ASE

The [four-atom copper example](../examples/relax_cu4.py) uses the Atomic Simulation Environment (ASE) to relax a displacement in a periodic crystal. Run the example from the repository root after [installing the package](API.md#installation).

```bash
mkdir -p build/coupling
python3 examples/relax_cu4.py --out build/coupling/relaxation.json
```

The initial displacement of $`(0.040,-0.025,0.015)`$ Å moves one atom away from its ideal site in face-centered cubic copper. The Broyden–Fletcher–Goldfarb–Shanno (BFGS) optimizer starts from this distortion of the conventional cell at a lattice constant of 3.61 Å. The lattice remains fixed while all four positions relax, with a maximum step of 0.06 Å and a force threshold of $`10^{-4}`$ eV/Å.

**Table 1. Displaced copper cell before and after six BFGS steps.**

| Quantity | Initial | Relaxed |
| --- | ---: | ---: |
| Cell energy (eV) | −14.900909 | −14.908712 |
| Largest force norm (eV/Å) | 0.316281 | 0.00008670 |
| Largest displacement from the ideal sites after removing uniform translation (Å) | 0.037123 | 0.00001140 |

The `base model with E-MAE 0.1428eV_atoms.pt` checkpoint selects `ground_only` for the entire trajectory. ASE 3.28.0 and PyTorch 2.10.0 evaluated the forces in single precision on two CPU threads. Removing the mean displacement in each frame measures the distortion of the lattice independently of a translation of the entire crystal.

### An isolated cluster

The four atoms in [`cu4.xyz`](../coupling/cu4.xyz) form an isolated cluster whose neighbor list contains only the atoms in the file. The [ASE example](../coupling/ase_example.py) evaluates their energy and largest force at these coordinates. For a fully periodic crystal the option `--stress` also returns six tensile stress components.

```bash
for model in models/*.pt
do
  printf '%s\n' "$model"
  python3 coupling/ase_example.py "$model" coupling/cu4.xyz \
    --model-mode auto --device cpu
done
```

**Table 2. Single-precision CPU evaluations of the neutral cluster at zero field.**

| Checkpoint filename | Energy (eV) | Largest force norm (eV/Å) |
| --- | ---: | ---: |
| `base model with E-MAE 0.1428eV_atoms.pt` | −4.306935 | 1.155246 |
| `base model with E-MAE 0.43eV_atoms.pt` | −10.766955 | 1.373971 |

The local potentials share the same chemical species but can have different atomic reference offsets. To calculate a binding energy, subtract the energies of the isolated constituents evaluated with the same checkpoint and charge convention.

### Reusing a calculator

An [`E3MUCalculator`](../e3mu/calculator.py) attached to `atoms.calc` verifies the element table, rebuilds the directed neighbor graph and evaluates the requested observables. A call to `atoms.get_potential_energy()` also evaluates the forces, so `atoms.get_forces()` can reuse the same energy gradient at fixed coordinates.

A change in the cell, positions, species or periodicity invalidates the cached state. The calculator also tracks the total charge, applied field, spin policy, target and reference spins, polarization origins, model mode and active sockets. After changing fitted parameters in memory, call `calc.reset()` before requesting another result.

## Selecting the physical interactions

Use `model_mode="auto"` for a saved checkpoint and retain `model.mode` and `model.mode_reason` from the prediction record. The [mode selection rules](INTERFACES.md#checkpoint-modes) use the recorded stage and supervision when a checkpoint lacks an explicit recommendation. A calculation on a model assembled in memory can specify the intended mode directly.

The `ground_only` mode evaluates the local potential and its mechanical derivatives. For coupled calculations, `full_coupled` uses the modules present in the model and enabled in its [socket plan](ARCHITECTURE.md#execution-by-physical-dependency). A request for a Born charge or magnetic moment in `ground_only` raises an error.

**Table 3. Controls for a new mixed-granularity model.**

| Physical calculation | `ModelConfig` choices | Inputs and effects |
| --- | --- | --- |
| Local bonding | `r_max`, `num_radial_basis`, `num_interactions`, `num_channels` | The `pes_core` socket evaluates the local energy and site features at the neighbor cutoff |
| Charge equilibration (QEq) | `enable_qeq=True` | `electrostatics_qeq` solves for all site charges at prescribed total charge |
| Electrostatic boundaries | `periodic_response`, `enable_pme`, `qeq_gaussian_pme`, `qeq_ew3dc` | Lattice rank and the Green function determine the interaction between charges |
| Induced dipoles | `enable_deq=True`, `deq_damping`, `deq_alpha_max` | Permanent moments, charges and the applied field drive a damped dipole equilibrium |
| Dispersion | `enable_d4=True`, `d4_functional` | `d4_dispersion` uses the charge state and coordination for the selected functional |
| Magnetic order | `enable_spin=True`, `spin_cutoff`, `enable_dmi` | `spin_hamiltonian` needs spin directions for the target state |
| Feature-wise linear modulation (FiLM) | `enable_film=True`, `coupling_iterations`, `film_zero_field` | Electric and magnetic inputs condition the next local interaction |
| Electromechanical response | `field_scale`, `polarizability_unit`, `periodic_charge_displacement` | The field convention and site representatives determine the electric work differentiated by the model |

After the constructor allocates the selected mechanisms, `model.set_active_sockets(...)` determines which calculations receive the [atomic features](../kernel/11_energy/10_coupled_model.py#L809-L831) in the next pass. For a controlled change in one mechanism, the native forward call accepts `use_domain_terms`, `use_spin_terms`, `use_dispersion_terms` and `use_polarization_terms`.

### Electrostatics and dipole equilibrium

For an isolated molecule the default charge calculation uses finite Gaussian densities in free space. In a periodic calculation the [boundary selector](PHYSICS.md#electrostatic-boundaries-and-periodicity) first considers `periodic_response`. The `gaussian_open` setting sums periodic images along the physical lattice vectors while leaving transverse directions open.

The other periodic routes use `enable_pme` to select explicit lattice sums in a dense charge matrix. In bulk, `qeq_gaussian_pme=True` selects a reciprocal Gaussian sum and `False` selects the point-charge Ewald sum. The wire calculation uses axial periodicity, while the slab correction `qeq_ew3dc` requires a cell with nonzero volume. The [charge solve](PHYSICS.md#exact-constrained-solve) preserves the total charge independently of the chosen boundary.

The short-range Thole interaction uses the dimensionless damping parameter `deq_damping`, initialized to 0.5 in a new model. The upper bound `deq_alpha_max` on the atomic polarizability defaults to 100 Å³ in the volume convention. With `deq_permanent_interactions=True`, the energy includes the [permanent charge–dipole and dipole–dipole terms](PHYSICS.md#permanent-electrostatic-interactions) as well as the energy of induction.

### A neutral pair in a uniform field

A neutral pair of carbon sites separated by 2 Å provides a direct check of the field sign. The sites have equal hardness and Gaussian width, while their prescribed electronegativities differ by 1 eV/e. The more electronegative site lies at negative $`x`$, so transferring electron density to it creates a dipole along positive $`x`$.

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

**Table 4. Charge-transfer response of the pair at zero applied field in double precision.**

| Quantity | Calculated value |
| --- | ---: |
| Charge on the first and second sites | −0.084150 e and +0.084150 e |
| Dipole along the bond | +0.168300 e Å |
| Longitudinal dipole derivative | 0.336600 e Å²/V |
| Derivative of the longitudinal dipole under either transverse field | 0 e Å²/V |

For the [molecular kernel](../kernel/11_energy/03_electrostatics.py#L318-L328) and hardness in this example, the curvature along the charge-transfer coordinate is 11.88353 eV/e². A longitudinal field drives equal and opposite charge changes at the two sites, while a transverse field leaves their potential difference unchanged. The table reports the [rank-one charge response](PHYSICS.md#charge-transfer-at-large-separation) in field units before conversion to a polarizability volume. Including local dipoles introduces a separate response to fields perpendicular to the bond.

## Applied fields and polarization branches

The calculator takes `total_charge` in elementary charges and `electric_field` as three Cartesian components in V/Å. Multiplying this vector by the checkpoint parameter $`s`$ gives the physical field used in the interaction energy. The examples use `field_scale=1`, so the energy derivatives refer directly to the field values passed to the calculator.

A periodic site may have several equivalent images in the stored coordinates. The coordinate part of the charge dipole needs a consistent choice throughout a field scan, strain series or trajectory. With the default `periodic_charge_displacement=False` and no explicit origins, the model keeps the centered coordinates along open directions. A wire retains its two transverse components, a sheet its normal component and a bulk crystal only the independent atomic and induced moments. The permanent atomic dipoles and the induced moments retain all three Cartesian components at every lattice rank.

A checkpoint with `periodic_charge_displacement=True` retains the earlier image convention when the structure omits its origins. An explicit array takes precedence in either convention. The [batch format](INTERFACES.md#polarization-origins-in-a-structure-file) keeps the origin selection with each structure.

### A finite-field cell with explicit origins

Run the following three blocks in one Python session to evaluate a neutral three-atom cell at a fixed external field. The model uses a reproducible set of double-precision initial parameters to test the field, image and tensor conventions. The supplied zero array selects the actual coordinates as the charge representatives, including their periodic components.

```python
import math
import numpy as np
import torch
from ase import Atoms
from E3_miu_GNN import AtomicNumberTable, MixedGranularityE3GNN, ModelConfig
from e3mu import predict

torch.set_default_dtype(torch.float64)
torch.manual_seed(3141)
cfg = ModelConfig(
    dtype="float64", num_channels=8, num_interactions=2,
    num_radial_basis=4, r_max=3.0, enable_qeq=True, enable_pme=True,
    enable_deq=True, enable_film=True, film_zero_field=True,
    coupling_iterations=2
)
model = MixedGranularityE3GNN(
    z_table=AtomicNumberTable([1, 8]), atomic_energies_1d=[0., 0.], cfg=cfg
).eval()
model.set_active_sockets(["pes_core", "electrostatics_qeq", "static_em"])
atoms = Atoms(
    "HOH", positions=[[.22, .42, .1], [1.18, .42, .1], [1.42, 1.35, .1]],
    cell=[[7., 0., 0.], [.25, 7.4, 0.], [.15, .4, 7.8]], pbc=True
)
atoms.set_array("polarization_origins", np.zeros((len(atoms), 3)))
field = np.array([.03, -.01, .02])

def evaluate(system, applied):
    return predict(
        model, system, device="cpu", model_mode="full_coupled",
        total_charge=0., electric_field=applied, spin_policy="off",
        properties=["energy", "forces", "stress", "charges",
                    "dipole", "bec", "piezoelectric"]
    )

record = evaluate(atoms, field)
values = record["results"]
np.testing.assert_allclose(sum(values["charges"]), 0., atol=1e-12)
print(values["energy"], values["dipole"])
```

For a cell matrix $`A`$ with lattice vectors in rows, the fractional origin $`o_i`$ selects the representative $`r_i-o_i A`$. Centering these representatives leaves the dipole of a neutral cell unchanged because the net charge vanishes. In a charged calculation the internal moment uses $`q_i-Q/N`$ on each site, removing translation of the net charge from the response.

Store one finite fractional three-vector per atom, with zero entries along every nonperiodic cell row. When an atom moves by an integer image $`n_i A`$ during wrapping, add $`n_i`$ to its origin. Under strain, leave the fractional origins fixed so their Cartesian positions deform with the lattice.

```python
wrapped = atoms.copy()
wrapped.positions[1] += wrapped.cell[0]
wrapped.arrays["polarization_origins"][1, 0] += 1.
again = evaluate(wrapped, field)["results"]
for key in values:
    np.testing.assert_allclose(again[key], values[key], atol=1e-10, rtol=1e-9)

h = 1.e-5
step = np.array([h, 0., 0.])
plus = evaluate(atoms, field + step)["results"]
minus = evaluate(atoms, field - step)["results"]
slope = np.subtract(plus["forces"], minus["forces"]) / (2. * h)
born = np.asarray(values["bec"])
np.testing.assert_allclose(slope, born[:, 0, :], atol=1e-9, rtol=1e-7)
from ase.stress import voigt_6_to_full_3x3_stress

ds = np.subtract(plus["stress"], minus["stress"]) / (2. * h)
mixed = -16.02176634 * voigt_6_to_full_3x3_stress(ds)
piezo = np.asarray(values["piezoelectric"])
np.testing.assert_allclose(mixed, piezo[0], atol=1e-10, rtol=1e-7)
print(np.max(np.abs(slope - born[:, 0, :])), np.max(np.abs(mixed - piezo[0])))
```

The second call moves the oxygen to an equivalent image and checks every requested property. A centered field increment of $`10^{-5}`$ V/Å then probes the force and tensile stress along the first field axis. The [mixed derivatives](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) have opposite stress and force signs because stress is the positive strain derivative of energy.

**Table 5. Largest absolute discrepancies over the Cartesian components in the field test.**

| Compared quantities | Maximum difference |
| --- | ---: |
| Force derivative and first field slice of the Born effective charge | 6.08 × 10⁻¹⁴ e |
| Negative stress derivative after unit conversion and first polarization slice of the piezoelectric tensor | 2.06 × 10⁻¹⁵ C/m² |

The returned piezoelectric tensor uses the reference volume and includes the affine change in the cell dipole. The conversion to the proper current response removes that affine term for a continuous insulating polarization branch. When $`s`$ differs from unity and is nonzero, divide the input-field derivatives of force and stress by $`s`$ to recover the physical derivatives.

## Energy decomposition

The [total energy](../kernel/04_geometry/03_registry.py#L196) in a coupled evaluation contains six additive terms. The final block uses the original cell at the specified field and sums only those terms.

```python
terms = ("energy_short", "energy_qeq", "energy_pme",
         "energy_d4", "energy_spin", "energy_response")
parts = record["components"]
total = math.fsum(parts[key] for key in terms)
np.testing.assert_allclose(total, values["energy"], atol=1e-12, rtol=0)
print({key: parts[key] for key in terms})
```

**Table 6. Energy of the finite-field cell with fixed model parameters.**

| Output | Physical contribution | Energy (eV) |
| --- | --- | ---: |
| `energy_short` | Local bonding on the conditioned features | +0.660677615 |
| `energy_qeq` | Site electronegativity, hardness and external potential | −0.000910706 |
| `energy_pme` | Coulomb interaction for the selected boundary | +0.000320630 |
| `energy_d4` | Dispersion, disabled here | 0 |
| `energy_spin` | Spin interaction, disabled here | 0 |
| `energy_response` | Permanent moments, applied field work on the moments and induction | +0.001789143 |
| `energy` | Sum before rounding | +0.661876682 |

The charge solver assigns the external field work to `energy_qeq` and half the internal charge–potential contraction to `energy_pme`. This convention for the Coulomb contribution also applies to a molecular calculation in free space. The [dipole equilibrium](../kernel/11_energy/04_polarization.py#L122-L167) also responds to the internal fields of neighboring sites at zero applied field.

## Feedback steps and residuals

The [initial pass](../kernel/11_energy/10_coupled_model.py#L793-L831) establishes the local features and charge state at the prescribed geometry. When FiLM and either electric or magnetic coupling are active, the model makes `max(1, coupling_iterations)` additional passes. Each pass recomputes the site and bond features, local energy, charges and active magnetic observables.

The second of the two default updates receives the mean of the initial and first updated charges. Since both distributions have the prescribed total charge, averaging conserves it without a further correction. The corresponding potential also follows equal-weight mixing when `periodic_charge_flow=True` and otherwise takes its latest value. The energy uses the final solved charges, with a separate field evaluation when `film_zero_field=True`.

**Table 7. Choosing a diagnostic for a coupled calculation.**

| Observation | Fields to inspect | Quantity isolated |
| --- | --- | --- |
| Charge changes under a field perturbation | `qeq_residual`, `qeq_stability_shift` | Accuracy and added curvature of each charge solve |
| Strong induced moments | `deq_residual`, `deq_stability_shift`, `deq_iterations` | Stationarity and stabilization of the transformed dipole system, with one direct solve |
| Variation between feedback passes | `coupling_residual_electric`, `coupling_residual_spin` | Mean absolute change in charge and mean norm of the moment change |
| Training penalty on feedback changes | `coupling_residual`, `w_coupling_consistency` | Larger numerical change and weight on its square |

The [feedback diagnostics](../kernel/11_energy/10_coupled_model.py#L887-L910) compare the new state with the preceding mixed input, while the [linear-system residuals](PHYSICS.md#solver-diagnostics) measure stationarity within each pass. Their magnitudes can differ even at the same geometry because a change in local bonding changes the coefficients of the next charge problem.

The update count fixes the computational depth independently of `coupling_tol`. A positive `w_coupling_consistency` adds the [squared feedback change](../kernel/13_training/02_losses.py#L942-L952) on eligible training records. In a spin-only calculation the electric inputs to FiLM vanish and the prescribed spins determine the alignment signal.

### Electric field during feedback

The default `film_zero_field=True` evaluates the charge inputs to FiLM at zero field. After the last update the charge solver applies the requested field to the resulting representation. The [dipole and dispersion modules](../kernel/11_energy/10_coupled_model.py#L950-L990) receive the baseline charges, and the external field also drives dipole induction.

Setting `film_zero_field=False` allows the external field to modify the charge and potential used in each update. Its effect on earlier site features can then contribute to the electric derivative of the local bonding energy. The [checkpoint loader](../kernel/11_energy/08_field_model.py#L346-L358) retains the finite-field convention for models trained before this option was introduced.

### Physical derivatives and supervision

The physical state depends on the inputs and interactions selected for the [forward calculation](../kernel/11_energy/10_coupled_model.py#L549-L560). Two archive records can describe this same state while carrying distinct observations, such as forces and a dipole. The observation masks select the losses, and `label_aware_coupling` remains a compatibility argument.

The energy gradients for force, stress, dipole and effective magnetic field propagate through the [finite feedback sequence](PHYSICS.md#finite-feedback-and-response). During direct response training with multiple updates and no physical derivative request, `response_phantom_gradient` can detach preceding states. This [training option](../kernel/15_execution/03_training_loop.py#L886) truncates the parameter gradient through the earlier passes.

## Isolating the effect of spin alignment

The [four-site calculation](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) changes one magnetic input at fixed positions, total charge and electric field. Under the [smooth cutoff](../kernel/11_energy/10_coupled_model.py#L431-L440), a neighbor loses its influence continuously as it leaves the interaction sphere. Older checkpoints with discrete counts average the spin dot products over the neighbors inside the cutoff.

The [constructor](../kernel/11_energy/10_coupled_model.py#L26-L30) starts the two magnetic columns of the modulation maps at zero. The comparison gives only the neighbor-alignment column nonzero values, with the same 24 coefficients in each interaction block.

Reversing spin 2 changes its alignment with its neighbors while preserving its length. The initial model has a magnetic energy but no change in site charge under this reversal. With alignment active, the [recorded charge differences](assets/generated/coupled-reciprocity.json) on sites 1 through 4 are $`(+1.63536,+5.42492,-3.83406,-3.22622)\times10^{-5}`$ e. The unrounded sum is $`-2.30\times10^{-19}`$ e.

A global reversal preserves every neighbor dot product and reverses the effective fields. The [spin Hamiltonian](../kernel/11_energy/07_magnetism.py#L7) counts each bond once, including bonds to periodic images. Positive exchange favors parallel spins, while the [Dzyaloshinskii–Moriya interaction](PHYSICS.md#dzyaloshinskiimoriya-interaction) resolves the sense of rotation of a noncollinear pair.

## Mechanical and magnetic response

The [mixed-derivative test](../tests/test_euclidean_symmetry.py#L213) varies the second spin along $`y`$ and measures the force on site 1 along $`x`$. Its reciprocal experiment displaces site 1 and measures the change in the effective field acting on spin 2. Each perturbation acts on a Cartesian graph component at fixed parameters, so the spin length can vary. The [measurement script](assets/scripts/measure_reciprocity.py) initializes the two calculations with seed 37 and retains the same geometry and external field.

```bash
python3 -m pytest -q -s tests/test_euclidean_symmetry.py \
  -k 'spin_alignment_redistributes_charge or mixed_spin_displacement_response'
```

**Table 8. Centered differences with increments of 10⁻⁵ in spin and 10⁻⁵ Å in position, in eV/Å per unit spin.**

| Modulation | Force derivative | Effective-field derivative | Absolute difference |
| --- | ---: | ---: | ---: |
| Initial weights | +3.085844375709 × 10⁻⁵ | +3.085844375167 × 10⁻⁵ | 5.42 × 10⁻¹⁵ |
| Neighbor alignment active | −3.724504627346 × 10⁻⁴ | −3.724504624852 × 10⁻⁴ | 2.49 × 10⁻¹³ |

Changing the alignment coefficient reverses the sign of this response. The step scan resolves the quadratic error of the centered difference at large increments and subtraction error at small increments. The same script compares the full force–spin, force–field and magnetic–electric response matrices.

### Magnetic stress at fixed geometry

Supply the target and reference [spin arrays](INTERFACES.md#spin-states) on the same bulk structure. The [reference evaluation](../kernel/11_energy/10_coupled_model.py#L1061-L1103) uses the same strained coordinates, so `magnetoelastic_stress` is the target stress minus the reference stress. It includes the effect of changes in local bonding and charge distribution.

For a single state, the component stress `stress_l3` isolates the strain derivative of the explicit spin energy. The total tensile stress combines this derivative with the contributions of local bonding, electrostatics and dispersion. The corresponding keys are `stress_l1`, `stress_l2` and `stress_dispersion`, with electric field work included in the electrostatic contribution.

## Response calculations on the coupled state

The final local features, electronic states and energy derivatives supply inputs to later calculations of mechanical, optical and vibrational properties. Additional training terms can constrain two independently calculated responses that describe the same perturbation.

**Table 9. Physical inputs and consistency weights.**

| Calculation | Inputs | Model or training control |
| --- | --- | --- |
| [Induction and dispersion](../kernel/11_energy/10_coupled_model.py#L950-L990) | Baseline charges, positions and local features | `film_zero_field` selects the field used in the baseline |
| [Elasticity](../kernel/13_training/07_elastic_losses.py) | Direct stiffness readout and energy curvature under strain | `w_elastic_consistency` weights their comparison at fixed or relaxed internal coordinates |
| [Electronic static response](OPTICAL_RESPONSE.md) | Static tensor and retarded interband spectrum | `static_em_closure_mode` sets the zero-frequency relation |
| [Ionic response](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) | Born effective charges and harmonic force constants | `ionic_closure` selects the ionic calculation and `w_ionic_anchor` weights the training constraint |
| [Band structure](QUANTUM_BAND_AND_EPC.md) | Orbital blocks, electronic gap and optical transitions | `w_band_distillation` weights the gap and metallicity comparison |
| [Electron–phonon scattering](INTERFACES.md#electronic-bands-phonons-and-scattering) | Orbital derivatives and phonon modes | The polar vertex also uses Born charges, electronic screening and the metallic gate |

### Strain derivative in a periodic cell

A longitudinal strain deforms the lattice and [translation vectors of the periodic neighbors](../kernel/11_energy/02_derivatives.py#L453-L465) along with the atomic positions. For a centered strain increment $`h`$ at fixed fractional coordinates and reference volume $`V_0`$, the tensile stress is

```math
\sigma_{xx}=\frac{U(+h)-U(-h)}{2hV_0}+O(h^2).
```

The following comparison uses the second copper checkpoint at the same prescribed lattice constant, with a nonzero compressive stress.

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

**Table 10. Finite strain on a cell of volume 47.045881 Å³, compared with the analytic stress of −0.01959910 eV/Å³.**

| Strain magnitude | Centered stress (eV/Å³) | Absolute difference (eV/Å³) |
| ---: | ---: | ---: |
| 0.01 | −0.01959714 | 1.96 × 10⁻⁶ |
| 0.005 | −0.01959815 | 9.50 × 10⁻⁷ |
| 0.001 | −0.01961234 | 1.32 × 10⁻⁵ |
| 0.0001 | −0.01966302 | 6.39 × 10⁻⁵ |

Reducing the strain from 0.01 to 0.005 improves agreement with the energy gradient at the reference cell. At the two smallest increments the single-precision energies share so many leading digits that subtraction loses precision. The [rank-specific stress interfaces](INTERFACES.md#derivative-requests-and-ase-conventions) use length and area for wires and sheets.

## Finite-displacement phonons

[Phonopy](../Verify_Program_Phonon.py#L967) creates the displaced supercells and the ASE calculator evaluates all atomic forces for each displacement. For an integer replication matrix $`P`$, the supercell contains $`|\det P|`$ copies of the input cell. The driver multiplies the charge by this factor, holds the external field fixed and maps the [site spins](../Verify_Program_Phonon.py#L366-L373) to their corresponding images.

For a supercell with row vectors $`A'=PA`$, the fractional origin of a site in tile $`t`$ becomes $`(o_i+t)P^{-1}`$. The [branch transformation](PHYSICS.md#continuity-under-wrapping-and-replication) follows the actual image in each displaced structure, so crossing a cell face leaves the imposed displacement unchanged.

The default workflow subtracts the undisplaced forces from each displaced set. For a small displacement $`u`$ of site $`j`$ along $`\beta`$, the corrected force on site $`i`$ obeys

```math
F_{i\alpha}(u)-F_{i\alpha}(0)
=-\Phi_{i\alpha,j\beta}u+O(u^2).
```

The residual force at the reference geometry cancels from this estimate. Phonopy reconstructs and symmetrizes the force constants, and the driver checks their finiteness. The largest norm of the mean force change across displacements is reported as `max_corrected_force_drift_eV_per_A`.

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

**Table 11. Phonopy 4.0.1 with 32 atoms, a displacement of 0.01 Å and the single-precision CPU calculator.**

| Copper checkpoint in `ground_only` | Maximum corrected drift (eV/Å) | Highest frequency along the band path (THz) |
| --- | ---: | ---: |
| `base model with E-MAE 0.43eV_atoms.pt` | 8.38 × 10⁻¹⁰ | 1.23412 |
| `base model with E-MAE 0.1428eV_atoms.pt` | 1.38 × 10⁻⁸ | 7.04804 |

Repeat the command with the second filename and a distinct output path for the second row. The band path follows SeeK-path when available or the reported reciprocal-basis coordinates. The mesh for the density of states is independent of the number of points along this path.

A frozen spin pattern or finite applied field can lower the symmetry of the physical state. For an active magnetic calculation or a coupled model under a field, the driver retains the supplied translational cell and uses paired positive and negative displacements. The report records `displacement_symmetry="translations_only"` and the input reciprocal basis, and the mesh retains every wave vector.

For [thermal properties](API.md#phonon-workflow), supply `thermal_temperatures_K` as at least two evenly spaced temperatures in the Python call. The report contains vibrational free energy, entropy, heat capacity and enthalpy. Its `thermal.pretend_real` flag records a retry with absolute frequencies in the thermal integrals. Use the signed frequencies in the original spectrum to assess dynamical stability.

For comparison with [supercell differentiation](QUANTUM_BAND_AND_EPC.md), match the lattice, masses, supercell, charge, field, polarization branch, spins and Hamiltonian. The finite-displacement report gives frequencies in THz, while the scattering calculation supplies phonon energies in meV.

## SevenNet-style interoperability

The [TorchScript wrapper](../kernel/12_mlx/11_torchscript.py#L286) accepts a SevenNet-style graph and returns the local energy and forces. Use the same neutral structure and `ground_only` mode for a comparison with native inference. Coupled charge, spin, dispersion and field responses, orbital matrices and strain derivatives require the native checkpoint.

The exported `inferred_stress` consists of six compatibility zeros. A simulation that evolves the cell needs the native stress derivative. Neither route supplies a separate virial tensor.

The [export command](../e3mu/api.py#L486) places the model beside its input by default. This example works on a copy and saves the filename and digest in a separate report. Specify `--model-output` to choose another binary destination.

```bash
mkdir -p build/export
cp "models/base model with E-MAE 0.43eV_atoms.pt" build/export/local.pt
python3 -m e3mu export-sevennet build/export/local.pt \
  --output build/export/export-report.json
```

### Reconstructing the periodic input

The file contains the species order and the cutoff used by the local model. Convert each chemical symbol to its index in that order and pass the integer images directly as `pbc_shift`. The wrapper multiplies those images by `cell_lattice_vectors` once to obtain Cartesian translations.

The first atom moves 0.07 Å along $`x`$ to create finite forces. The serialized calculation keeps gradient tracking active because the forces follow from position derivatives of the local energy.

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

The 5 Å cutoff produced 168 directed edges in the displaced cell. Both single-precision CPU calculations returned −15.677528 eV, with a largest absolute force-component difference of 6.52 × 10⁻⁹ eV/Å.

## Workflow engines and services

A [task request](../coupling/task_request.schema.json) records the physical controls, a [manifest](../coupling/model_manifest.schema.json) identifies the checkpoint, and a [prediction](../coupling/prediction_result.schema.json) records the resulting state. Install the optional validator with `python3 -m pip install jsonschema` to use the supplied 2020-12 schemas.

The following example checks the request and both returned records. The comparison with the input file also verifies the order of the chemical elements and the shape of the force array.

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

For a trajectory, validate the individual predictions inside the [batch response](INTERFACES.md#declarative-task-interface). Keep the original structure files alongside these records to preserve custom spin arrays and fractional polarization origins.

### Execution across platforms

Task paths resolve from the process working directory on macOS, Linux and Windows. The checkpoint loads on the CPU before device placement. Automatic selection considers CUDA and then Metal Performance Shaders at compatible precision, while a request for `mlx` selects the [Apple MLX backend](MLX_BACKEND_AND_PARITY.md) for supported native calculations.

The calculator uses eager evaluation for Metal Performance Shaders and MLX. The finite-displacement driver passes the resolved PyTorch device to its own calculator. The [installation options](API.md#installation) cover the solvers required by the selected physical model.
