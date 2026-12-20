# External Interfaces, Calculators, GUI Panels, and Export Contracts

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

`E3_miu_GNN.py` integrates into atomistic simulation pipelines, interactive laboratory GUIs, and automated verification harnesses through clean input/output tensor contracts and declarative socket discovery.

---

## 1. Input Configuration Contract (`Configuration` & `AtomicData`)

Every atomistic structure entering PyTorch or Apple Silicon MLX passes through `Configuration` $`\to`$ `AtomicData.from_config` $`\to`$ `_TGBatch.from_data_list`:

| Field | Shape / Type | Units / Semantics |
| --- | --- | --- |
| `atomic_numbers` | `(N,)` int | Atomic numbers $`Z \in [1, 96]`$ (mapped via `AtomicNumberTable` or continuous chemistry encoder) |
| `positions` | `(N, 3)` float | Cartesian coordinates in Å |
| `cell` | `(3, 3)` float | Row-vector lattice matrix in Å (`np.eye(3)*20` or zeros for 0D open boundaries) |
| `pbc` | 3-tuple bool | Periodic boundary flags `(px, py, pz)` defining lattice rank $`d \in \{0, 1, 2, 3\}`$ (`PeriodicGeometry`) |
| `properties["total_charge"]` | scalar float | Net system charge $`Q_{\mathrm{tot}}`$ in $`e`$ (drives both QEq constraint and intensive $`Q/N`$ PES conditioning) |
| `properties["field"]` | `(3,)` float | Static uniform external electric field $`\boldsymbol{\mathcal{E}}`$ in V/Å |
| `properties["spins"]` | `(N, 3)` float | Classical atomic spin vectors $`\mathbf{S}_i`$ (axial, time-reversal-odd) |
| `optics_grids` *(forward kwarg)* | `Dict[str, Tensor]` | Optional photon energy grids in eV keyed by `"ipa"`, `"rpa"`, `"bse"`, `"shg"` |

---

## 2. Output Tensor Dictionary Contract

`MixedGranularityE3GNN.forward` and `MLXEngine.forward` return identical dictionary keys and tensor shapes for all active sockets:

| Key | Shape | Units | Active Socket(s) |
| --- | --- | --- | --- |
| `energy` | `(G,)` | eV | `pes_core` (+ active Stage-1 energies) |
| `forces` | `(N, 3)` | eV/Å | Exact $`-\partial E_{\mathrm{tot}} / \partial \mathbf{R}`$ |
| `stress` | `(G, 3, 3)` | eV/Å³ | 3D Cauchy stress (`compute_stress=True`) |
| `stress_sheet` | `(G, 3, 3)` | N/m | 2D sheet stress ($`\mathbf{P}_{\parallel}`$-projected) |
| `stress_wire` | `(G, 3, 3)` | eV/Å | 1D wire tension ($`\mathbf{P}_{\parallel}`$-projected) |
| `stiffness_sheet` | `(G, 3, 3)` | N/m | `elastic_mechanics` (Mandel PSD-guarded) |
| `binding_energy_areal` | `(G,)` | meV/Å² | `pes_core` binding head |
| `charges`, `qeq_residual`, `qeq_stability_shift` | `(N,)`, `(G,)`, `(G,)` | $`e`$, eV/$`e`$, eV | `electrostatics_qeq` |
| `dipole`, `polarizability`, `bec` | `(G, 3)`, `(G, 3, 3)`, `(N, 3, 3)` | $`e\cdot\mathrm{\AA}`$, $`\mathrm{\AA}^3`$, $`e`$ | `static_em` / finite-field derivatives |
| `static_polarizability_reduced`, `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` | Rank-resolved ($`\mathrm{\AA}^3/\mathrm{\AA}^2/\mathrm{\AA}/\text{dim.}`$) | `static_em` / `linear_optics_rpa` |
| `optical_prior_egap`, `optical_prior_metal`, `optical_prior_exciton`, `optical_binding` | `(G,)` | eV, prob, eV, eV | `linear_optics_rpa` / `exciton_bse` |
| `ipa_spectrum`, `optical_spectrum` (`rpa`), `bse_spectrum` | `(G, F, 3, 3, 2)` | Reduced (real, imag) | `linear_optics_rpa`, `exciton_bse` |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Reduced SHG (real, imag) | `nonlinear_shg` |
| `magnetic_moments`, `effective_field`, `j_exchange`, `d_anisotropy`, `dmi` | `(N, 3)`, `(N, 3)`, edges/nodes | $`\mu_B`$, eV, eV | `spin_hamiltonian` |
| `H_realspace`, `S_realspace`, `eigenvalues_k`, `eigenvectors_k` | Orbital blocks / `(G, N_k, N_b)` | eV / dim. | `band_hamiltonian` |
| `epc_g_mev`, `electron_linewidth`, `phonon_freq_mev` | `(k, q, m, n, nu)` | meV | `epc_socket` |

---

## 3. Declarative GUI Panels (`DynamicSocketPanel` / `TkDynamicSocketPanel`)

`GUI_CONFIG_VERSION = 6` drives both the PySide/Qt (`DynamicSocketPanel`) and Tkinter (`TkDynamicSocketPanel`) desktop interfaces directly from `SocketRegistry` metadata (`SocketUISpec` and `ControlSpec`):

- When a user loads any HDF5, Composite, Mixed2D, or extXYZ archive, `SocketRouter` inspects its masks, periodicity, and label shapes and automatically tags every socket as `AUTO_ACTIVE`, `OPTIONAL_COMPAT`, or `UNAVAILABLE`.
- Controls that depend on an inactive socket (for example, `enable_pme` without `electrostatics_qeq`, `enable_dmi` without `spin_hamiltonian`, or 2D vacuum padding on 3D bulk) are cleanly gated in the UI while preserving full programmatic control.
- Auto Research locks the selected architecture, prunes inactive loss dimensions based on observed dataset masks, and applies winning hyperparameters only on explicit user confirmation.

---

## 4. ASE Interoperability, SevenNet Export, and Companion Artifacts

- **ASE Trajectory & extXYZ I/O**: `DatasetAdapter` reads and writes standard ASE `.traj` and extended XYZ files, preserving per-structure `total_charge`, `field`, `spins`, `pbc`, and source metadata for multi-reference offset alignment.
- **Checkpoint & SevenNet Export (`export_sevennet=True`)**: Training checkpoints serialize `ModelConfig`, `TrainConfig`, active socket IDs, per-source `energy_reference_offsets` (including `"__default_shift__"`), and train-calibrated gap threshold `tau*` (`UnifiedElectronicPrior.set_calibration`) into one self-contained `.pt` artifact.
- **Epoch Diagnostic Artifacts (`save_epoch_artifacts=True`, `save_epoch_plots=True`)**: Each training run emits JSON epoch logs, normalized validation scores, parity curves, and optional optical spectrum overlays for transparent auditing.
