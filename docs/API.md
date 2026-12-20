# API and Configuration Reference

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

This reference documents the public Python configuration dataclasses, model interfaces, socket registry, execution engines, and CLI/GUI controls implemented in `E3_miu_GNN.py` (87,856-line release-candidate runtime kernel). All defaults below are extracted directly from the live source definitions.

---

## 1. `ModelConfig` Reference

### 1.1 Shared O(3) Backbone, 0D–3D Mechanics & Charge Conditioning

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `r_max` | `float` | `5.0` | Radial neighbor cutoff (Å) |
| `num_radial_basis` | `int` | `8` | Number of radial basis functions (`rbf_type="gaussian"`) |
| `num_interactions` | `int` | `2` | Number of O(3)-equivariant message-passing blocks in `UniversalL1Potential` |
| `num_channels` | `int` | `64` | Channel width per irreducible representation (`s, v, a, t2, [t3]`) |
| `dtype` | `str` | `"float32"` | Floating-point precision (`"float32"` or `"float64"`) |
| `e3mu_use_parity` | `bool` | `True` | Explicit polar (`v`) vs axial (`a`) parity separation |
| `e3mu_use_l3` | `bool` | `False` | Enables traceless symmetric rank-3 (`t3`) backbone channels |
| `cutoff_c2` | `bool` | `True` | Smooth $`C^2`$ radial cutoff envelope |
| `condition_charge` | `Optional[bool]` | `None` | Intensive $`Q/N`$ charge conditioning (`None` = auto-enable whenever training data contains $`|Q| > 10^{-6}`$) |
| `energy_reference_offsets` | `Dict[str, Dict[str, float]]` | `{}` | Learned/configured per-source atomic energy shifts (`"__default_shift__"` fallback) |
| `enable_continuous_chem` | `bool` | `False` | Continuous periodic-table embedding (`chem_max_z=96`, optional alchemical augmentation) |
| `pes_moment_cutoff` | `Optional[float]` | `None` | Optional radial cutoff for short-range PES curvature moments |
| `physics_revision` / `m2d_optics_revision` | `int` | `3` / `6` | Internal physics and optical schema revision tags |

### 1.2 Stage-1 Electrostatics, Polarization, Dispersion, Spin & FiLM

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_qeq` | `bool` | `False` | Activates `ElectrostaticsQEqSocket` (Helmert-projected QEq) |
| `enable_pme` | `bool` | `False` | Activates periodic Ewald/PME electrostatics (`qeq_gaussian_pme=True`, `qeq_pme_smearing=1.0`, `qeq_pme_lr_wavelength=0.8`) |
| `qeq_ew3dc` | `bool` | `True` | Enables Yeh–Berkowitz 2D slab dipole correction for 2D sheets |
| `qeq_gaussian_molecular` | `bool` | `True` | Uses softened Gaussian open Green's function for 0D molecules (`qeq_molecular_hardness_min=5.0`) |
| `qeq_smearing` / `qeq_hardness_min` / `qeq_stability_floor` | `float` | `0.35` / `0.25` / `0.1` | Electrostatic kernel smearing and Cholesky positive-definiteness floors |
| `periodic_charge_flow` / `periodic_charge_displacement` | `bool` | `True` / `False` | Periodic dipole and charge-flow boundary conventions |
| `enable_deq` | `bool` | `False` | Activates Thole self-consistent induced polarization (`deq_max_iter=50`, `deq_tol=1e-6`, `deq_damping=0.5`, `deq_alpha_max=100.0`) |
| `enable_d4` | `bool` | `False` | Activates `D4DispersionSocket` (`d4_functional="pbe"`, `d4_periodic_mode="auto"`) |
| `enable_spin` / `enable_dmi` | `bool` | `False` / `False` | Activates `SpinHamiltonianSocket` (`spin_cutoff=5.0`, `dmi_exchange_odd=True`) |
| `enable_film` | `bool` | `False` | Activates closed-loop bounded FiLM feedback (`coupling_iterations=2`, `coupling_tol=1e-5`, `film_zero_field=True`) |
| `response_phantom_gradient` | `bool` | `True` | Equilibrium phantom-gradient mode for inner response loops |

### 1.3 Stage-2 Optical, Nonlinear Optical & Static Closure (`UniversalOpticalKernel`)

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `optics_poles` | `int` | `16` | Number of log-progressive continuum poles in `ScaleInvariantPoleBank` |
| `optics_enable_drude` | `bool` | `True` | Enables Drude intraband response gated by `p_metal` along periodic axes |
| `polarizability_unit` | `str` | `"angstrom3"` | Base extensive polarizability unit before 0D–3D dimensional projection |
| `independent_ipa` | `Optional[bool]` | `None` | Enables dual SOC vs scalar-IPA gap axis (`ipa_contrast`) |
| `learn_ipa_response` | `bool` | `False` | Enables paired bare-IPA $`\to`$ Dyson local-field RPA screening (`_ipa_material_screen`) |
| `ipa_modal_screening` | `bool` | `False` | **Opt-in**: Mode-resolved microscopic charge vertices ($`\mathbf{L}, \mathbf{M}`$) in Dyson screening |
| `optical_sum_budget` | `bool` | `False` | **Opt-in**: All-electron TRK (f-sum) smooth $`L_8`$ oscillator envelope (`_oscillator_factor`) |
| `linear_normalize_multipoles` | `bool` | `False` | **Opt-in**: `_optical_local_frame` multipole normalization in `UniversalRank2Residue` |
| `shg_energy_reference` | `str` | `"ipa"` | SHG pole energy reference (`"ipa"` or `"bse"`) |
| `shg_bond_response` | `bool` | `False` | **Opt-in**: Exchange-odd chemical-shell bond polarizability (`_shg_bond_response`, upgrades `UniversalRank3Residue` to v4) |
| `shg_virtual_moments` | `bool` | `False` | **Opt-in**: Normalized $`E^{\pm 2}`$ virtual-state spectral moments in retarded SHG dispersion |
| `shg_normalize_multipoles` | `bool` | `False` | **Opt-in**: `_optical_local_frame` multipole normalization in `UniversalRank3Residue` |
| `static_em_closure_mode` / `ionic_closure` | `str` | `"legacy"` / `"legacy"` | Controls static electronic & ionic closure coupling (`ionic_soft_thz2=0.001`) |
| `elastic_eval_mode` / `elastic_eval_ions` | `str` | `"head"` / `"clamped"` | Selects elastic head vs exact PES evaluation and clamped vs relaxed ions |

### 1.4 Stage-2/3 Quantum Band Hamiltonian, Microscopic Optics & EPC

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
| `epc_ewald` / `epc_wire_radius` / `epc_lab_frame` | `Optional[float]` / `Optional[bool]` | `None` | Dimensional Fröhlich Ewald/wire regularization and frame convention |
| `phonon_eval_mode` | `str` | `"short_polar"` | Phonon dynamical matrix assembly mode |
| `enable_waloss` / `waloss_dim` / `legacy_wf_head` | `bool` / `int` / `Optional[bool]` | `False` / `0` / `None` | Legacy fixed-$`K`$ real-symmetric `WavefunctionHamiltonianHead` (`WALoss`) |

---

## 2. `TrainConfig` Reference

### 2.1 Execution Mode, Optimization & Data Streaming

| Field | Default | Description |
| --- | --- | --- |
| `mode` / `training_stage` | required / `None` | Training mode (`"base"`, `"response"`, `"joint"`, `"full_chain"`, `"pretrain"`) |
| `device` | `"auto"` | Backend selector (`"auto"`, `"mlx"`, `"mps"`, `"cuda"`, `"cpu"`) |
| `epochs` / `batch_size` / `lr` / `weight_decay` / `ema_decay` | `50` / `4` / `1e-3` / `1e-4` / `0.98` | Core AdamW + EMA optimization hyperparameters |
| `lr_ground` / `lr_response` / `joint_lr_ground_scale` | `None` / `None` / `0.1` | Per-branch learning rates during Joint fine-tuning |
| `lr_scheduler` / `warmup_freeze_epochs` | `"flat"` / `0` | Learning-rate schedule and initial ground-freeze warmup |
| `stream_hdf5` / `cache_neighbor_graphs` / `subset_fraction` | `True` / `True` / `1.0` | Streaming HDF5 loader, shift-dictionary graph cache, and stratified subsampling |
| `active_sockets` / `auto_quantum_sockets` | `()` / `None` | Explicit socket overrides or automatic dataset-driven quantum socket activation |
| `grad_clip_norm` / `nonfinite_recovery_attempts` / `skip_bad_samples` | `100.0` / `3` / `True` | Gradient clipping, automatic step rollback, and malformed-row protection |

### 2.2 Multi-Source Alignment, Balancing & Calibration (P0–P3 Contract)

| Field | Default | Description |
| --- | --- | --- |
| `fit_energy_reference_offsets` | `True` | Fits hierarchical empirical-Bayes per-source atomic energy offsets with `"__default_shift__"` fallback |
| `balance_force_stress_batches` | `True` | Ensures force/stress-labelled structures appear evenly across mixed-label batches |
| `stratify_force_weights` | `None` | Decouples per-sample force-strata reweighting from batch balancing |
| `gap_threshold_mode` / `gap_fixed_threshold` | `"calibrated"` / `0.5` | Zero-leakage train-split Youden-$`J`$ threshold calibration vs fixed threshold |
| `polarizability_asinh_scales` | `None` | Rank-resolved `asinh` scales (`static`/`ionic`/`relaxed` × `0D–3D`; default 2D ionic scale `5.0`) |
| `label_aware_coupling` | `True` | Masks inactive Stage-1 mechanisms per graph during mixed-label training |
| `joint_pes_anchor_multiplier` | `2.5` | Stabilizes conservative PES retention during multi-task Joint fine-tuning |

### 2.3 Supervision Weights

- **Mechanics & PES**: `w_energy=1.0`, `w_forces=25.0`, `w_stress=0.0`, `w_stress_sheet=0.0`, `w_stress_wire=0.0`, `w_stiffness_sheet=0.0`, `w_binding_energy_areal=0.0`, `w_piezoelectric=0.0`, `w_magnetoelastic=0.0`, `force_loss="huber"` (`force_huber_delta=0.05`), `stress_loss="huber"`.
- **Electrostatics, Polarization, Dispersion & Spin**: `w_dipole`, `w_polarizability`, `w_charges`, `w_atomic_dipoles`, `w_atomic_polarizability`, `w_c6`, `w_bec`, `w_bec_sum_rule`, `w_magnetic_moments`, `w_effective_field`, `w_j`, `w_di`, `w_dmi`, `w_coupling_consistency`.
- **Optical & Electronic Prior**: `w_ipa=0.0`, `w_rpa=0.0`, `w_bse=0.0`, `w_shg=0.0`, `w_alpha_static=0.0`, `w_ionic_dielectric=0.0`, `w_ionic_anchor=0.1`, `w_relaxed_dielectric=0.0`, `w_exciton_binding=0.0`, `w_gap_pos=0.6`, `w_zero_gap=0.8`, `w_optical_onset_consistency=0.2`, `shg_irrep_loss=False`, `enable_optical_phys_window=False`, `optical_sample_loss_cap=20.0`, `w_optical_ipa_pretrain=0.0`.
- **Elastic Consistency & Harmonic Curvature**: `w_elastic_consistency=0.05` (`elastic_consistency_interval=32`, `elastic_ion_mode="auto"`, `elastic_cg_max_iter=16`), `w_dynamical_matrix=0.0`, `w_phonon_trace=0.0`.
- **Quantum Band & EPC**: `w_band_hamiltonian`, `w_band_distillation`, `w_epc`, `w_epc_gamma`, `enable_band_optical_grad=False`, `detach_l1_from_band_optics=True`.

---

## 3. Core Programmatic Interfaces

### 3.1 Model Forward & Socket Control

```python
from E3_miu_GNN import (
    AtomicData, AtomicNumberTable, Configuration,
    MixedGranularityE3GNN, ModelConfig, MLXEngine, _TGBatch,
)

cfg = ModelConfig(
    num_channels=64,
    num_interactions=2,
    enable_qeq=True,
    qeq_ew3dc=True,
    condition_charge=True,
    optics_poles=16,
    optical_sum_budget=True,
    shg_bond_response=True,
    shg_virtual_moments=True,
)
model = MixedGranularityE3GNN(
    z_table=AtomicNumberTable([14, 16]),
    atomic_energies_1d=[0.0, 0.0],
    cfg=cfg,
)
model.set_active_sockets((
    "pes_core", "electrostatics_qeq", "elastic_mechanics",
    "static_em", "linear_optics_rpa", "exciton_bse", "nonlinear_shg",
))

out = model(
    batch,
    training=False,
    compute_forces=True,
    compute_stress=True,
    optics_grids={"rpa": w_rpa, "bse": w_bse, "shg": w_shg},
)
```

### 3.2 Native MLX Execution (Apple Silicon)

```python
engine = MLXEngine(model)
out_mlx = engine.forward(
    model,
    batch,
    training=False,
    compute_forces=True,
    optics_grids={"rpa": w_rpa, "shg": w_shg},
)
```

### 3.3 Quantum Window & Supercell Phonon Engines

- `ExactADSupercellEngine(model, config)` — Image-resolved short-range Hessian-vector products (`.dynamical_matvec`), thick-restart block Lanczos (`.partial_modes`, `.stability_probe`), and two-JVP Bloch orbital/Pulay derivatives (`.compute_bloch_gS_jvp`).
- `CoupledForceConstants(model, config)` — Complete total-energy Hessian including constrained QEq response (`.dynamical_matrix(q, direction=...)` with LO–TO splitting and `.elasticity()`).
- `QuantumWindowEngine(model, config)` — Memory-bounded k-tiled `.bands()`, neutral `.fermi_level()`, and amortized `.phonons()` sharing native block actions across PyTorch and MLX.
- `run_physics_self_tests(seed=7)` — Runs the deterministic Float64 invariance, conservation, and finite-difference verification suite.
