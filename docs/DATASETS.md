# Datasets, Multi-Source Archives, and Schema Contracts

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

`E3-miu-GNN` ingests heterogeneous 0D–3D atomistic corpora through a unified **`DatasetAdapter`** layer (`E3_miu_GNN.py`) that separates archive storage from physical supervision. Training and evaluation never infer missing targets from sentinel zeros: **explicit per-target boolean or float masks** determine which physical sockets activate (`SocketRouter`) and which rows contribute to each loss term.

![Four archives feed aligned energy references, per-atom charge conditioning, mask-aware supervision and one-way threshold transfer.](assets/proposal/multisource-0d-3d-contract.png)

**Calibration without validation leakage.** Only observed targets enter the loss. The curves on the right show the class distributions of the metal score in the synthetic calibration example. The vertical line marks the decision threshold fitted on training scores and held fixed for evaluation.

---

## 1. Unified Archive Ingestion Flow

```mermaid
flowchart LR
    U["Upstream Quantum Archives\nMPtrj, OMat24, JARVIS, QM7-X,\nC2DB, QPOD, MC2D, SCFNN, DeepSPIN"] --> C["Source Conversion &\nUnit / Finite-Value Audit"]
    C --> G["Physical Parent Grouping\n(Zero Cross-Split Leakage)"]
    G --> S["Fixed Train / Val / Test Split\n+ Stratification Metadata"]
    S --> A["DatasetAdapter Layer"]

    A --> H1["e3mu-hdf5-v1\nCanonical Packed HDF5"]
    A --> H2["e3mu-composite-hdf5-v1\nEmbedded Response + OMat24"]
    A --> H3["Mixed2DArchive\n0D-3D Mechanics + Optics HDF5"]
    A --> H4["extXYZ / ASE .traj / Parquet\nDirect Interop Loaders"]

    H1 --> PLAN["HDF5StreamPlan\nMasks, Optical Grids,\nGap Classes, Source Identity"]
    H2 --> PLAN
    H3 --> PLAN
    H4 --> PLAN
    PLAN --> SR["SocketRouter\nAUTO_ACTIVE / OPTIONAL / UNAVAILABLE"]
```

---

## 2. Supported Storage Formats and Schema Versions

| Format / Adapter | Schema Version Constant | Intended Role |
| --- | --- | --- |
| Canonical Neo HDF5 | `HDF5_SCHEMA_VERSION = "e3mu-hdf5-v1"` | Self-contained 0D–3D multi-label atomistic corpus (`structures/atom_ptr`, `labels/`, `masks/`, `metadata/`) |
| Composite Neo + OMat24 HDF5 | `COMPOSITE_HDF5_SCHEMA_VERSION = "e3mu-composite-hdf5-v1"` | Embeds complete Standard or Large response corpus alongside packed float64 OMat24 foundation shards (`sources/omat24/packed/`, `selection/`, `atomic_reference/`) |
| Mixed-Dimensional Optical & Elastic Archive | `Mixed2DArchive` (extends `e3mu-hdf5-v1`) | High-throughput 2D/0D–3D corpora carrying sheet stresses, Mandel stiffness, areal binding energy, gap classes, ionic/relaxed polarizability, and frequency-resolved IPA/RPA/BSE/SHG spectra |
| Direct File Loaders | `DatasetAdapter` (`extXYZ`, ASE `.traj`, Parquet) | Direct ingestion of single- or multi-source trajectory and benchmark archives with automatic source-offset fitting and charge detection |
| Topology Cache | `HDF5_TOPOLOGY_CACHE_VERSION = "e3mu-topology-cache-v5-shift-dictionary"` | On-disk periodic neighbor-graph shift cache (`cache_neighbor_graphs=True`) avoiding redundant neighbor searches across epochs |

---

## 3. Canonical & Composite Neo Seven-Tier Inventory

The table describes the external Neo tiers. The [release inventory](../datasets/README.md) identifies the separate Neo Tiny snapshot examined for this branch. Its source labels include three groups listed in the [release notice](../NOTICE.md) as pending redistribution clearance. The branch omits this HDF5 file while those source groups remain under review.

The portable and foundation Neo dataset tiers distributed via the [FonaTech/E3-miu-GNN Hugging Face dataset](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) retain their exact verified structure counts and float64 geometry/energy/force/stress precision:

| Tier | Schema | Embedded Neo response | OMat24 foundation | Total structures | Total atoms | On-disk size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | canonical | 5,780 | 0 | 5,780 | 394,755 | 20.011 MiB |
| Small | canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.218 MiB |
| Standard | canonical | 46,414 | 0 | 46,414 | 2,316,736 | 0.120772 GiB |
| SE | composite | Standard: 46,414 | 559,279 | 605,693 | 12,767,209 | 0.690297 GiB |
| Large | canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.219244 GiB |
| Plus | composite | Large: 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 38.237181 GiB |
| Max | composite | Large: 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 128.559024 GiB |

### Mask-Derived Response Coverage (Neo Canonical Tiers)

| Target family | Tiny | Small | Standard | Large |
| --- | ---: | ---: | ---: | ---: |
| Energy and forces | 1,912 | 8,131 | 22,761 | 505,736 |
| Cauchy stress | 2,024 | 8,243 | 22,873 | 505,848 |
| Field and total charge | 3,768 | 8,472 | 23,553 | 107,431 |
| Dipole | 3,145 | 7,810 | 22,891 | 106,769 |
| Charges and atomic dipoles | 2,011 | 4,844 | 18,130 | 101,993 |
| Molecular/atomic polarizability and C6 | 302 | 406 | 4,060 | 43,430 |
| Born effective charge | 623 | 662 | 662 | 662 |
| Clamped-ion piezoelectric tensor | 112 | 112 | 112 | 112 |
| Spins and magnetic moments | 1,074 | 4,320 | 12,100 | 73,029 |
| Effective spin field | 100 | 100 | 100 | 100 |
| Stress + spins | 974 | 4,220 | 12,000 | 72,929 |
| Paired magnetoelastic stress | 0 | 0 | 0 | 0 |
| Paired WALoss matrices | 0 | 0 | 0 | 0 |

![Neo dataset tiers](assets/generated/dataset-tiers.png)

---

## 4. Socket-v6 Extended Physical Target Schema

In addition to the Stage-1 Neo targets above, `HDF5StreamPlan` and `Mixed2DArchive` natively recognize the complete Socket-v6 0D–3D mechanical, optical, electronic-band, and EPC schema families:

### 4.1 Dimensional Mechanics & Electrostatics (`0D–3D`)

| Label Key | Shape | Units | Dimensional Scope |
| --- | --- | --- | --- |
| `energy`, `forces` | `(G,)`, `(N, 3)` | eV, eV/Å | 0D–3D |
| `stress` | `(G, 3, 3)` | eV/Å³ | 3D bulk (`pbc=(T,T,T)`) |
| `stress_sheet` | `(G, 3, 3)` | N/m | 2D sheet (`P_par` projected) |
| `stress_wire` | `(G, 3, 3)` | eV/Å | 1D wire (`P_par` projected) |
| `stiffness_sheet` | `(G, 3, 3)` | N/m | 2D Mandel symmetric elastic stiffness |
| `binding_energy_areal` | `(G,)` | meV/Å² | Layered / 2D exfoliation & binding energy |
| `total_charge`, `field` | `(G,)`, `(G, 3)` | $`e`$, V/Å | Auto-triggers `condition_charge` if $`|Q| > 10^{-6}`$ |

### 4.2 Electronic Prior, Linear/Nonlinear Optics, and Ionic Polarizability

| Label Key | Shape / Metadata | Physical Meaning |
| --- | --- | --- |
| `band_gap`, `ipa_band_gap` | `(G,)` (eV) + `gap_classes`, `ipa_gap_classes` | Primary (SOC/DFT) and paired scalar-IPA gaps driving metal/insulator classification & balancing |
| `direct_gap_ev`, `qp_direct_gap_ev`, `exciton_binding` | `(G,)` (eV) | Ordered transition ladder & BSE exciton binding energy $`E_b = E_{\mathrm{QP,dir}} - E_{\mathrm{exc}}`$ |
| `static_polarizability_reduced`, `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` | Rank-resolved reduced electronic, ionic, and total static polarizabilities ($`\mathrm{\AA}^3 / \mathrm{\AA}^2 / \mathrm{\AA} / \text{dim.}`$) |
| `ipa_spectrum`, `optical_spectrum` (`rpa`), `bse_spectrum` | `(G, F, 3, 3, 2)` + `optical_grids` + optional `eta` | Complex real/imag susceptibility spectra on archive photon grids (with optional finite instrument width $`\eta`$) |
| `shg` | `(G, F, 3, 3, 3, 2)` + `optical_grids["shg"]` | Complex rank-3 second-harmonic susceptibility $`\chi^{(2)}_{ijk}(-2\omega; \omega, \omega)`$ |

### 4.3 Quantum Electronic Band Structure, Phonons, and Electron-Phonon Coupling

| Label Key | Schema / Contract | Notes |
| --- | --- | --- |
| `hamiltonian_realspace_ev`, `overlap_realspace` | Edge/pair orbital blocks + `orbital_basis_spec` | Must share one canonical spherical-harmonic ordering and energy zero per training domain |
| `band_eigenvalues_ev`, `band_gap_ev`, `band_direct_gap_ev` | `(G, N_k, N_b)` (eV) + fractional `k_path` | Supervises Bloch eigenvalues and gap distillation into `UnifiedElectronicPrior` |
| `dynamical_matrix`, `phonon_freq_mev` | `(G, N_q, 3N, 3N, 2)` or directional HVP probes | Supervises conservative harmonic curvature (`w_dynamical_matrix`, `w_phonon_trace`) |
| `epc_g_mev`, `electron_linewidth_mev` | `(G, k, q, m, n, nu)` (meV) | Activates Stage-3 `ElectronPhononSocket` (`w_epc`, `w_epc_gamma`) |
| `orbital_hamiltonian`, `orbital_eigenvectors` | Fixed `(G, K, K)` (legacy `WALoss`) | Supported only when `ModelConfig.legacy_wf_head=True` and paired masks are active |

---

## 5. Multi-Source Energy-Reference Policy and Split Integrity

1. **Multi-source reference alignment (`fit_energy_reference_offsets=True`)**: Rather than dropping non-MPtrj energy labels whenever multiple DFT codes coexist (`C2DB`, `MPtrj`, `JARVIS-DFT`, `QPOD`, `OMat24`), the trainer reads `HDF5StreamPlan.source_identity` (or extXYZ/ASE source tags) and fits a hierarchical ridge-regularized per-source atomic energy offset table with zero-shot `"__default_shift__"` fallback for unseen species (see [MULTISOURCE_AND_CALIBRATION.md](MULTISOURCE_AND_CALIBRATION.md)). Conservative forces, stresses, and elastic curvatures remain strictly invariant under these composition constants.
2. **Physical parent grouping & prototype holdout**: Related trajectory frames, conformers, external-field perturbations, strain perturbations, and magnetic configurations share one physical parent group ID and never cross train/val/test split boundaries. For 2D materials generalization testing, `TrainConfig.mixed2d_prototype_holdout=True` additionally holds out entire structural prototypes.
3. **Explicit data-hygiene transparency**: Born effective charges are retained as published without silent acoustic-sum projection; corrupted or non-finite archive rows are logged and skipped transparently (`skip_bad_samples=True`, bounded by `max_bad_sample_fraction=0.01`); and datasets lacking a label family leave its mask strictly false so `SocketRouter` marks that socket `UNAVAILABLE` instead of training on placeholder zeros.
