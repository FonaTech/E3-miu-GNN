# Architecture

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

`E3-miu-GNN` implements a **Unified Single-Backbone, Declarative Socket-v6** equivariant atomistic architecture inside `E3_miu_GNN.py` (87,856-line runtime kernel; companion regression suite in `tests/test_kernel_regression.py`). Rather than maintaining separate Layer-1 ground-state and Layer-2 response message-passing stacks (`BackupGroundModel` in earlier 2026 releases), the current kernel computes **one shared O(3)-equivariant `BackboneState`** (`UniversalL1Potential` + `EquivariantEdgeReadout` + lightweight `EquivariantAdapter`) and dispatches **11 declarative `PhysicsSocket` modules** across 3 ordered execution stages over 0D molecules, 1D wires, 2D sheets, and 3D crystals.

![Four atomic environments enter a shared backbone that supplies energy, response and electron-phonon calculations.](assets/proposal/socket-v6-unified-backbone.png)

**One backbone across dimensions.** The planes show how the same atomic sites contribute to scalar, polar vector, axial vector and tensor channels. The gold loop carries a bounded update from the charge and spin calculations back to the shared features. The response stage supplies both electronic band states and the static response needed for polar electron-phonon coupling.

The [original mixed-granularity diagram](assets/proposal/mixed-granularity-core.png) shows the earlier design.

---

## 1. Unified Backbone & Declarative Socket Registry v6

```mermaid
flowchart TB
    IN["0D-3D Atomistic Batch\nZ, R, cell, pbc, Q_tot, E_ext, S"] --> GEO["PeriodicGeometry\nRank d in {0,1,2,3}, P_par, P_perp, Measure M_d"]
    IN --> CHG["Intensive Charge Input\nQ / N -> charge_head (auto when Q != 0)"]
    GEO --> L1["UniversalL1Potential\nShared O(3)-Equivariant Message Passing\n(s, v, a, t2, optional t3)"]
    CHG --> L1
    L1 --> EER["EquivariantEdgeReadout\nParity-Split Bond Features"]
    L1 --> BS["BackboneState\nSingle Shared Representation"]
    EER --> BS

    BS --> AD["EquivariantAdapter\nLightweight Response Bottleneck\n(No Second MPNN Stack)"]

    subgraph S1["Stage 1: Conservative Energy & Long-Range Feedback"]
        direction LR
        P1["pes_core\nShort-range E + Binding"]
        P2["electrostatics_qeq\n0D/1D/2D ew3dc/3D Ewald QEq"]
        P3["polarization_deq\nThole Induced Dipoles"]
        P4["d4_dispersion\nMolecular & Periodic D4"]
        P5["spin_hamiltonian\nJ, Di, Exchange-Odd DMI"]
    end

    subgraph S2["Stage 2: Mechanical, Optical & Electronic Response"]
        direction LR
        R1["elastic_mechanics\n2D/3D Mandel Stiffness + PSD"]
        R2["static_em\nDipole, Electronic & Ionic Alpha"]
        R3["linear_optics_rpa\nIPA / Dyson RPA / Drude"]
        R4["exciton_bse\nBSE Exciton Ladder"]
        R5["nonlinear_shg\nRank-3 SHG + Kleinman + Bond"]
        R6["band_hamiltonian\nReal-Space H(R), S(R) + SOC"]
    end

    subgraph S3["Stage 3: Coupled Lattice Dynamics"]
        Q1["epc_socket\n3-Center Short + Polar Frohlich EPC"]
    end

    BS --> S1
    AD --> S2
    BS --> R6
    S1 -.->|"Bounded FiLM Feedback\n(charge, potential, TR-even spin)"| L1
    R6 -->|"Distillation / Liouville Baseline"| R3
    R6 --> Q1
    R2 -->|"Static response for polar coupling"| Q1
    S1 -->|"ExactADSupercellEngine /\nCoupledForceConstants"| Q1

    S1 --> E["Single Unified Energy Ledger\n_hamiltonian_energy(E_tot)"]
    E --> D["Exact Autograd Derivatives\nForces, 1D/2D/3D Stress, BEC, H_eff, Hessians"]
```

---

## 2. Core Data Structures and Backbone Components

### 2.1 `PeriodicGeometry` (0D–3D Canonical Subspace Representation)

Every graph in a mixed-dimensional batch is classified into rank $`d \in \{0, 1, 2, 3\}`$ (`molecule`, `wire`, `sheet`, `crystal`) directly from its `pbc` flags and non-degenerate lattice vectors. `PeriodicGeometry` provides:

- Canonical orthogonal projectors $`\mathbf{P}_{\parallel}`$ (spanning periodic directions) and $`\mathbf{P}_{\perp} = \mathbf{I} - \mathbf{P}_{\parallel}`$ (out-of-plane / non-periodic directions).
- Canonical conjugate measure $`M_d`$: $`1`$ (0D), wire length $`L`$ (1D), sheet area $`A`$ (2D), or cell volume $`V`$ (3D).
- Strain-conjugate projection `.project_stress` and rank-2 subspace projection `.project_tensor`, guaranteeing exact vacuum-padding invariance for 2D sheets and 1D wires.

### 2.2 `UniversalL1Potential`, `BackboneState`, and `EquivariantEdgeReadout`

The single O(3)-equivariant interaction backbone builds explicit parity-separated irreducible tensor channels on every atom:

| Field in `BackboneState` | Representation | Parity ($`\mathbf{r} \mapsto -\mathbf{r}`$) | Time Reversal ($`\mathbf{S} \mapsto -\mathbf{S}`$) |
| --- | --- | --- | --- |
| `s` | Scalar ($`L=0, +`$) | Even | Even |
| `v` | Polar vector ($`L=1, -`$) | Odd | Even |
| `a` | Axial vector ($`L=1, +`$) | Even | Even (geometric) |
| `t2` | Traceless symmetric rank-2 ($`L=2, +`$) | Even | Even |
| `t3` *(optional, `e3mu_use_l3`)* | Traceless symmetric rank-3 ($`L=3, -`$) | Odd | Even |

Key backbone capabilities added in the unified kernel:

- **Smooth $`C^2`$ radial cutoff (`cutoff_c2=True`)** and configurable RBF basis (`rbf_type`, `pes_moment_cutoff`).
- **Continuous chemistry embeddings (`enable_continuous_chem`, `chem_max_z=96`)** with optional training-time alchemical augmentation (`chem_aug_prob`, `chem_aug_noise_std`, `chem_aug_mix_max`).
- **Intensive charge conditioning (`condition_charge`)**: Injects $`Q_{\mathrm{tot}}/N`$ into initial scalar embeddings via a zero-initialized projection, preserving exact supercell extensivity and backwards compatibility with neutral checkpoints (see [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md)).
- **`EquivariantEdgeReadout`**: Extracts learnable last-layer parity-split bond features (`edge_s`, `edge_s_anti`, `edge_v`, `edge_v_sym`, `edge_a`, `edge_a_sym`, `edge_t2`, `edge_t2_sym`, `edge_t3`, `edge_t3_anti`) directly from the final node representation and reverse-edge topology (`edge_rev_index`), serving `BandHamiltonianSocket`, `ElectronPhononSocket`, `SpinHamiltonianSocket`, and `UniversalRank3Residue` in one pass.
- **`EquivariantAdapter`**: Lightweight response bottleneck over `BackboneState` that mixes invariant scalar channels and outputs per-channel multiplicative tensor scales without duplicating message-passing layers.

---

## 3. Declarative Socket Registry v6 (`SocketRegistry` & `_SocketPlan`)

All physical heads and solvers inherit from `PhysicsSocket` and register metadata via `SocketUISpec` (socket ID, stage, target observables, supported 0D–3D domains, prerequisite sockets, UI controls, and loss-weight bindings). `SocketRouter` automatically resolves each socket into one of three declarative states from dataset masks and configuration: `AUTO_ACTIVE`, `OPTIONAL_COMPAT`, or `UNAVAILABLE`.

`_SocketPlan` compiles the dependency DAG into a pure-metadata execution order (retaining no parameters, devices, or autograd tapes) across three stages:

| Stage | Socket ID | Class | Depends On | Primary Observables & Physics |
| :---: | --- | --- | --- | --- |
| 1 | `pes_core` | `PESCoreSocket` | — | Short-range PES energy, forces, 1D/2D/3D stresses, areal binding energy |
| 1 | `electrostatics_qeq` | `ElectrostaticsQEqSocket` | `pes_core` | Helmert-projected QEq charges (`0D` open Gaussian, `1D` wire Ewald, `2D` Yeh–Berkowitz `ew3dc`, `3D` Ewald/PME) |
| 1 | `polarization_deq` *(plan stage)* | Thole DEQ sublayer | `electrostatics_qeq` | Exact symmetric-solve Thole induced dipoles & polarization energy |
| 1 | `d4_dispersion` | `D4DispersionSocket` | `polarization_deq` | Charge-dependent DFT-D4 dispersion (molecular `tad-dftd4` & periodic lattice D4) |
| 1 | `spin_hamiltonian` | `SpinHamiltonianSocket` | `pes_core` | Heisenberg $`J_{ij}`$, traceless anisotropy $`\mathbf{D}_i`$, exchange-odd axial DMI, $`\mathbf{m}_i`$, $`\mathbf{H}_i^{\mathrm{eff}}`$ |
| 2 | `elastic_mechanics` | `ElasticMechanicsSocket` | `pes_core` | 2D/3D Mandel stiffness (`stiffness_sheet`), Mandel PSD guard, Schur/Krylov/adjoint strain consistency |
| 2 | `static_em` | `StaticEMSocket` | `pes_core`, (`band_hamiltonian`) | Zero-field dipole, electronic static $`\boldsymbol{\alpha}_\infty = \mathbf{L}\mathbf{L}^{\mathsf{T}}`$, ionic & relaxed polarizability, BEC |
| 2 | `linear_optics_rpa` | `LinearOpticsRPASocket` | `pes_core`, `static_em` | `UnifiedElectronicPrior`, causal continuum poles, TRK budget, bare IPA, Dyson local-field RPA, Drude intraband |
| 2 | `exciton_bse` | `ExcitonBSESocket` | `linear_optics_rpa` | Transverse-congruence BSE exciton ladder, rigid-scissors frames, exciton binding energy |
| 2 | `nonlinear_shg` | `NonlinearSHGSocket` | `linear_optics_rpa` | Rank-3 parity-odd SHG, exact static Kleinman limit, exchange-odd bond polarizability, $`E^{\pm 2}`$ moments, SO(3) 5-sector loss |
| 2 | `band_hamiltonian` | `BandHamiltonianSocket` | `pes_core` | Real-space $`H(\mathbf{R}), S(\mathbf{R})`$, SOC, Bloch bands, band distillation, Kubo–Greenwood / Aversa–Sipe / Liouville optics |
| 3 | `epc_socket` | `ElectronPhononSocket` | `band_hamiltonian`, `static_em` | Three-centre short-range EPC + metal-gated polar Fröhlich coupling + `ExactADSupercellEngine` phonons |

![A pair representation supplies electronic bands and supercell phonons that meet at a scattering vertex.](assets/proposal/quantum-band-epc-supercell.png)

**Shared electronic states.** The same Bloch states determine the optical transitions and the electronic part of the scattering vertex. The normalized honeycomb example uses one reciprocal-space path for the electronic bands and phonon frequencies. The lower right sketch illustrates how mobile carriers screen the electric field of a polar vibration.

---

## 4. Single Energy Ledger and Derivative Interface

All Stage-1 energy contributions combine in exactly one function, `_hamiltonian_energy`:

```math
E_{\mathrm{tot}}
= E_{\mathrm{PES}}
+ E_{\mathrm{QEq, local}}
+ E_{\mathrm{Coulomb/Ewald}}
+ E_{\mathrm{D4}}
+ E_{\mathrm{spin}}
+ E_{\mathrm{resp}},
```

guaranteeing that forces, 1D/2D/3D stresses, Born effective charges, piezoelectric tensors, magnetoelastic stresses, elastic stiffness Hessians, and dynamical matrices are exact derivatives of one conservative energy surface without double-counting field-charge work (`_permanent_field_energy`, `_induced_energy`).

![The atomic representation supplies charge and spin calculations. Bounded feedback returns to the shared features, while forces, force constants and effective fields follow from one energy.](assets/proposal/mixed-granularity-charge-spin-film.png)

**Coupled contributions to a single energy.** The layer numbers identify the atomic, electric and magnetic contributions within the energy stage. The gold path returns charge, potential and spin information to the shared features through feature-wise linear modulation (FiLM). The model differentiates the total energy in position and spin coordinates to obtain forces, force constants and effective fields.

---

## 5. Dual-Backend Execution & Subsystem Composition

`MixedGranularityE3GNN` executes natively in PyTorch (CPU / CUDA / MPS) and transparently binds to **`MLXEngine`** on Apple Silicon unified memory (Metal GPU FP32 + native CPU FP64) through `_MLXBridgeFunction` with verified forward and second-order gradient parity (see [MLX_BACKEND_AND_PARITY.md](MLX_BACKEND_AND_PARITY.md)).

![Kernel subsystem architecture breakdown and 11-socket 0D-3D / dual-backend coverage matrix](assets/generated/kernel-architecture-scale.png)

---

## 6. Checkpoint Compatibility & Schema Versioning

The unified kernel maintains strict forward-compatible state-dict migration (`_load_from_state_dict`) across every versioned module:

- `UniversalOpticalKernel` (`_version = 12`), `UniversalRank3Residue` (`_version = 3` / `4` with `shg_bond_response`), `StaticEMSocket` (`_version = 2`), `BandHamiltonianSocket` (`_version = 6`), `ElectronPhononSocket` (`_version = 8`), and `GUI_CONFIG_VERSION = 6`.
- Opt-in physics upgrades (`condition_charge`, `shg_bond_response`, `shg_virtual_moments`, `ipa_modal_screening`, `optical_sum_budget`, `linear/shg_normalize_multipoles`) initialize cleanly to identity/zero perturbations when loading earlier checkpoints, preserving exact backward reproducibility while allowing seamless warm-start upgrades.
- Legacy fixed-dimension `WavefunctionHamiltonianHead` (`WALoss`) remains supported via `ModelConfig.legacy_wf_head=True` without colliding with `BandHamiltonianSocket`.
