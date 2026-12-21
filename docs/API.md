# Python interfaces and configuration

**Yufeng Zhan and Guohua Hu**

Use [e3mu](../e3mu/api.py) to inspect a checkpoint or evaluate a structure. The lower-level [model](../kernel/11_energy/10_coupled_model.py) accepts a graph batch and returns tensors for the requested observables. Both entry points use the definitions in [E3_miu_GNN.py](../E3_miu_GNN.py).

## Calculate an energy and atomic forces

This example reads the included four-atom copper cluster with the Atomic Simulation Environment (ASE). Run it from the repository root after [installation](../README.md#installation-and-first-calculation).

```python
import e3mu
from ase.io import read

checkpoint = "models/base model with E-MAE 0.1428eV_atoms.pt"
atoms = read("coupling/cu4.xyz")
manifest = e3mu.inspect_checkpoint(checkpoint)
prediction = e3mu.predict(
    checkpoint, atoms, device="cpu", properties=["energy", "forces"]
)
print(manifest["inference"]["recommended_mode"])
print(prediction["results"]["energy"], prediction["units"]["energy"])
for atom, force in zip(atoms, prediction["results"]["forces"]):
    print(atom.symbol, *force)
```

The [task file](../coupling/task_example.json) requests the same calculation through the command line. The [prediction schema](../coupling/prediction_result.schema.json) describes the JSON response. For geometry optimization, `e3mu.create_calculator(checkpoint, device="cpu")` returns an ASE calculator.

---

## Model configuration

The tables give selected defaults from [ModelConfig](../kernel/03_backbone/01_configuration.py#L4). A saved configuration or a training preset can select different options. The [symmetry guide](WHY_E3_MIU_GNN.md) explains the physical meaning of the angular channels.

### Atomic features and boundary conditions

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `r_max` | `float` | `5.0` | Radial neighbour cutoff (Å) |
| `num_radial_basis` | `int` | `8` | Number of radial basis functions (`rbf_type="gaussian"`) |
| `num_interactions` | `int` | `2` | Number of E(3)-equivariant message-passing blocks in `UniversalL1Potential` |
| `num_channels` | `int` | `64` | Channel width per irreducible representation (`s, v, a, t2, [t3]`) |
| `dtype` | `str` | `"float32"` | Floating-point precision (`"float32"` or `"float64"`) |
| `e3mu_use_parity` | `bool` | `True` | Explicit polar (`v`) vs axial (`a`) parity separation |
| `e3mu_use_l3` | `bool` | `False` | Enables traceless symmetric rank-3 (`t3`) backbone channels |
| `cutoff_c2` | `bool` | `True` | Smooth $`C^2`$ radial cutoff envelope |
| `condition_charge` | `Optional[bool]` | `None` | At `None`, the trainer checks for $`\lvert Q\rvert>10^{-6}`$ in training data. The energy readout uses $`Q/N`$ when enabled. |
| `energy_reference_offsets` | `Dict[str, Dict[str, float]]` | `{}` | Fitted or supplied per-source atomic energy shifts (`"__default_shift__"` fallback) |
| `enable_continuous_chem` | `bool` | `False` | Continuous periodic-table embedding (`chem_max_z=96`, optional alchemical augmentation) |
| `pes_moment_cutoff` | `Optional[float]` | `None` | Optional radial cutoff for short-range PES curvature moments |
| `physics_revision` / `m2d_optics_revision` | `int` | `3` / `6` | Internal physics and optical schema revision tags |

### Charge, polarization, dispersion, spin and feedback

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_qeq` | `bool` | `False` | Activates `ElectrostaticsQEqSocket` (Helmert-projected QEq) |
| `enable_pme` | `bool` | `False` | Activates periodic Ewald/PME electrostatics (`qeq_gaussian_pme=True`, `qeq_pme_smearing=1.0`, `qeq_pme_lr_wavelength=0.8`) |
| `qeq_ew3dc` | `bool` | `True` | Enables Yeh–Berkowitz 2D slab dipole correction for 2D sheets |
| `qeq_gaussian_molecular` | `bool` | `True` | Uses softened Gaussian open Green's function for 0D molecules (`qeq_molecular_hardness_min=5.0`) |
| `qeq_smearing` / `qeq_hardness_min` / `qeq_stability_floor` | `float` | `0.35` / `0.25` / `0.1` | Electrostatic kernel smearing and Cholesky positive-definiteness floors |
| `periodic_charge_flow` / `periodic_charge_displacement` | `bool` | `True` / `False` | Periodic dipole and charge-flow boundary conventions |
| `enable_deq` | `bool` | `False` | [Induced dipoles](../kernel/11_energy/04_polarization.py) from a symmetric linear solve with Thole damping |
| `enable_d4` | `bool` | `False` | Activates `D4DispersionSocket` (`d4_functional="pbe"`, `d4_periodic_mode="auto"`) |
| `enable_spin` / `enable_dmi` | `bool` | `False` / `False` | Activates `SpinHamiltonianSocket` (`spin_cutoff=5.0`, `dmi_exchange_odd=True`) |
| `enable_film` | `bool` | `False` | Bounded feature-wise linear modulation (FiLM) from site charge, potential and two spin invariants |
| `coupling_iterations` | `int` | `2` | Fixed feedback count with at least one update when active. The residual is a diagnostic. |
| `response_phantom_gradient` | `bool` | `True` | In response training, prior iterates may detach for multiple feedback steps when no physical derivative is requested. |

### Optical and static response

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `optics_poles` | `int` | `16` | Number of log-progressive continuum poles in `ScaleInvariantPoleBank` |
| `optics_enable_drude` | `bool` | `True` | Enables Drude intraband response gated by `p_metal` along periodic axes |
| `polarizability_unit` | `str` | `"angstrom3"` | Base extensive polarizability unit before 0D–3D dimensional projection |
| `independent_ipa` | `Optional[bool]` | `None` | Enables dual SOC vs scalar-IPA gap axis (`ipa_contrast`) |
| `learn_ipa_response` | `bool` | `False` | Enables paired bare-IPA $`\to`$ Dyson local-field RPA screening (`_ipa_material_screen`) |
| `ipa_modal_screening` | `bool` | `False` | Mode-resolved microscopic charge vertices ($`\mathbf{L}, \mathbf{M}`$) in Dyson screening |
| `optical_sum_budget` | `bool` | `False` | All-electron TRK (f-sum) smooth $`L_8`$ oscillator envelope (`_oscillator_factor`) |
| `linear_normalize_multipoles` | `bool` | `False` | `_optical_local_frame` multipole normalization in `UniversalRank2Residue` |
| `shg_energy_reference` | `str` | `"ipa"` | SHG pole energy reference (`"ipa"` or `"bse"`) |
| `shg_bond_response` | `bool` | `False` | Exchange-odd chemical-shell bond polarizability (`_shg_bond_response`) |
| `shg_virtual_moments` | `bool` | `False` | Normalized $`E^{\pm 2}`$ virtual-state spectral moments in retarded SHG dispersion |
| `shg_normalize_multipoles` | `bool` | `False` | `_optical_local_frame` multipole normalization in `UniversalRank3Residue` |
| `static_em_closure_mode` / `ionic_closure` | `str` | `"legacy"` / `"legacy"` | Controls static electronic & ionic closure coupling (`ionic_soft_thz2=0.001`) |
| `elastic_eval_mode` / `elastic_eval_ions` | `str` | `"head"` / `"clamped"` | Selects elastic head vs exact PES evaluation and clamped vs relaxed ions |

### Electronic structure and electron–phonon interactions

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `band_cutoff` | `Optional[float]` | `None` | Real-space cutoff for two-centre $`H(\mathbf{R}), S(\mathbf{R})`$ blocks |
| `orbital_basis_spec` / `orbital_basis` | `Optional[str]` | `None` | Per-element angular-momentum basis definition |
| `enable_soc` / `orthogonal_wannier` | `Optional[bool]` | `None` | Enables $`2\times 2`$ spinor SOC or orthogonal Wannier $`S=\mathbf{I}`$ mode |
| `enable_band_optical_baseline` | `bool` | `False` | Activates `BandOpticalBaselineSolver` (Kubo–Greenwood / Aversa–Sipe) |
| `optical_band_inline` | `bool` | `False` | Enables inline Löwdin band-to-optics bridge on `BackboneState` |
| `optical_k_grid` / `optical_band_window_ev` / `optical_eta_ipa_ev` | `int` / `float` / `float` | `6` / `8.0` / `0.08` | Brillouin-zone mesh, energy window, and broadening for microscopic optics |
| `optical_field_model` / `optical_mixing_rule` / `optical_pole_model` | `str` | `"legacy"` / `"additive"` / `"continuum"` | Selects microscopic local-field, baseline fusion, and pole formulation |
| `epc_ad_mode` / `frohlich_metal_gate` | `Optional[str]` / `Optional[bool]` | `None` / `None` | EPC differentiation strategy and metallic Fröhlich screening gate |
| `epc_ewald` / `epc_wire_radius` / `epc_lab_frame` | `Optional[float]` / `Optional[float]` / `Optional[bool]` | `None` | Dimensional Fröhlich Ewald/wire regularization and frame convention |
| `phonon_eval_mode` | `str` | `"short_polar"` | Phonon dynamical matrix assembly mode |
| `enable_waloss` / `waloss_dim` / `legacy_wf_head` | `bool` / `int` / `Optional[bool]` | `False` / `0` / `None` | Legacy fixed-$`K`$ real-symmetric `WavefunctionHamiltonianHead` (`WALoss`) |

---

## Training configuration

[TrainConfig](../kernel/13_training/01_configuration.py) stores the model, data sources, optimizer, target weights and validation controls. The [training guide](TRAINING_AND_VALIDATION.md) describes how each mode selects trainable parameters.

### Mode, optimization and data access

| Field | Default | Description |
| --- | --- | --- |
| `mode` / `training_stage` | required / `None` | The `train` command accepts `base`, `response` and `joint`. The optional stage selects a set of physics modules. |
| `device` | `"auto"` | Backend selector (`"auto"`, `"mlx"`, `"mps"`, `"cuda"`, `"cpu"`) |
| `epochs` / `batch_size` / `lr` / `weight_decay` / `ema_decay` | `50` / `4` / `1e-3` / `1e-4` / `0.98` | Core AdamW + EMA optimization hyperparameters |
| `lr_ground` / `lr_response` / `joint_lr_ground_scale` | `None` / `None` / `0.1` | Per-branch learning rates during Joint fine-tuning |
| `lr_scheduler` / `warmup_freeze_epochs` | `"flat"` / `0` | Learning-rate schedule and initial ground-freeze warmup |
| `stream_hdf5` / `cache_neighbor_graphs` / `subset_fraction` | `True` / `True` / `1.0` | Streaming HDF5 loader, shift-dictionary graph cache, and stratified subsampling |
| `active_sockets` / `auto_quantum_sockets` | `()` / `None` | Explicit socket overrides or automatic dataset-driven quantum socket activation |
| `grad_clip_norm` / `nonfinite_recovery_attempts` / `skip_bad_samples` | `100.0` / `3` / `True` | Gradient clipping, automatic step rollback, and malformed-row protection |

### Energy alignment, sampling and calibration

| Field | Default | Description |
| --- | --- | --- |
| `fit_energy_reference_offsets` | `True` | Fits hierarchical empirical-Bayes per-source atomic energy offsets with `"__default_shift__"` fallback |
| `balance_force_stress_batches` | `True` | Ensures force/stress-labelled structures appear evenly across mixed-label batches |
| `stratify_force_weights` | `None` | Decouples per-sample force-strata reweighting from batch balancing |
| `gap_threshold_mode` / `gap_fixed_threshold` | `"calibrated"` / `0.5` | Estimate the metal threshold from training scores or supply a fixed probability. |
| `polarizability_asinh_scales` | `None` | Rank-resolved `asinh` scales (`static`/`ionic`/`relaxed` × `0D–3D`; default 2D ionic scale `5.0`) |
| `label_aware_coupling` | `True` | Compatibility field. Supervision masks select observed targets in the loss. The physical forward calculation uses the requested interactions. |
| `joint_pes_anchor_multiplier` | `2.5` | Stabilizes conservative PES retention during multi-task Joint fine-tuning |

### Loss weights

The [loss implementation](../kernel/13_training/02_losses.py) combines the supervised properties of each batch. The table lists starting weights. Changes in training stage, label coverage or calibration can change the active terms.

| Targets | Configuration |
| --- | --- |
| Energy and forces | `w_energy=1.0`, `w_forces=25.0`, `force_loss="huber"`, `force_huber_delta=0.05` |
| Stress, elasticity and binding | `w_stress`, `w_stress_sheet`, `w_stress_wire`, `w_stiffness_sheet` and `w_binding_energy_areal` start at zero. |
| Coupled fields | `w_dipole`, `w_polarizability`, `w_charges`, `w_bec`, `w_bec_sum_rule`, `w_magnetic_moments`, `w_effective_field`, `w_j`, `w_di` and `w_dmi` |
| Spectra | `w_ipa`, `w_rpa`, `w_bse` and `w_shg` start at zero. The optical loss cap per sample is `optical_sample_loss_cap=20.0`. |
| Electronic gaps | `w_gap_pos=0.6`, `w_zero_gap=0.8` and `w_optical_onset_consistency=0.2` |
| Elastic and vibrational response | `w_elastic_consistency=0.05`, `elastic_consistency_interval=32`, `w_dynamical_matrix=0.0` and `w_phonon_trace=0.0` |
| Electronic and vibrational states | `w_band_hamiltonian`, `w_band_distillation`, `w_epc` and `w_epc_gamma` use `None` for automatic selection. |

## Graph and response calculations

The following example builds a nonperiodic graph from the same geometry. It initializes a small model with a fixed seed to show how to request a derivative directly. The output shapes are one energy and four three-component force vectors.

```python
import numpy as np
import torch
from ase.io import read
import E3_miu_GNN as kernel

torch.manual_seed(7)
atoms = read("coupling/cu4.xyz")
elements = kernel.AtomicNumberTable([29])
cfg = kernel.ModelConfig(num_channels=8, num_radial_basis=4, num_interactions=2)
sample = kernel.Configuration(
    atomic_numbers=atoms.numbers,
    positions=atoms.positions,
    cell=atoms.cell.array,
    pbc=tuple(atoms.pbc),
    properties={"total_charge": 0.0, "field": np.zeros(3)},
    property_weights={},
)
graph = kernel.AtomicData.from_config(sample, z_table=elements, cutoff=cfg.r_max)
batch = kernel._TGBatch.from_data_list([graph])
model = kernel.MixedGranularityE3GNN(
    z_table=elements, atomic_energies_1d=np.zeros(1), cfg=cfg
).eval()
model.set_active_sockets(("pes_core",))
out = model(batch, training=False, compute_forces=True, use_response_terms=False)
assert tuple(out["energy"].shape) == (1,)
assert tuple(out["forces"].shape) == (4, 3)
```

[MixedGranularityE3GNN.forward](../kernel/11_energy/10_coupled_model.py#L516) accepts flags for forces, stress, Born effective charges and magnetic fields. A dictionary of photon energy grids passed as `optics_grids` requests spectra from the active optical modules. The [tensor reference](INTERFACES.md) lists the output axes and units.

| Calculation | Entry point |
| --- | --- |
| Forward pass through Apple MLX | [MLXEngine](../kernel/12_mlx/10_engine.py#L3) uses `MLXEngine(model).forward(model, batch, compute_forces=True)`. |
| Supercell derivatives | [ExactADSupercellEngine](../kernel/09_hamiltonian/06_differentiation.py#L3) accepts `model, batch` and resolves derivatives by periodic image. |
| Force constants | [CoupledForceConstants](../kernel/09_hamiltonian/05_force_constants.py#L148) evaluates `dynamical_matrix(q, masses, direction=direction)` for a specified wave vector and atomic masses. |
| Selected vibrational modes | [QuantumWindowEngine](../kernel/10_scattering/09_quantum_window.py#L3) evaluates `phonons(q_points, count=count)` for the requested mode count. |

## Commands

```bash
python3 -m e3mu --help
python3 E3_miu_GNN.py train --help
python3 E3_miu_GNN.py evaluate --help
python3 E3_miu_GNN.py self-test --help
```

The [public command line](../e3mu/cli.py) works with checkpoints and structures. The [kernel commands](../kernel/17_interfaces/10_cli.py) expose training, dataset evaluation and self-tests.
