# Implementation Status

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

**Last updated:** December 2026

**Authoritative implementation:** `E3_miu_GNN.py` (87,856-line Socket-v6 runtime kernel + 19,403-line standalone regression suite `tests/test_kernel_regression.py`)

This page records the exact verification state of every subsystem in `E3-miu-GNN`, separating **structurally proven and deterministically verified capabilities** from **empirical multi-material predictive accuracy** that depends on large-scale training campaigns.

---

## 1. Socket Registry v6 Capability Matrix

| Stage | Socket / Subsystem | Status | Deterministic Verification | Empirical Calibration Status |
| :---: | --- | --- | --- | --- |
| Core | `UniversalL1Potential` + `BackboneState` + `EquivariantEdgeReadout` + `EquivariantAdapter` | Implemented & verified | O(3) rotation error $`0`$–$`4.4\times 10^{-16}`$; parity reflection exact $`0`$; 2×2 supercell $`Q\neq 0`$ error exact $`0`$ | Short smoke baselines + active multi-source campaigns |
| 1 | `pes_core` (`PESCoreSocket`, 0D–3D stresses, areal binding, `condition_charge`) | Implemented & verified | Force FD exact $`0`$; 2D sheet stress FD $`6.1\times 10^{-12}\;\mathrm{N/m}`$; smooth `asinh(x/50)` binding loss | Production pretraining in progress |
| 1 | `electrostatics_qeq` (0D Gaussian, 1D wire, 2D `ew3dc`, 3D Ewald/PME) | Implemented & verified | Charge conservation exact $`0`$; QEq stationarity residual $`1.2\times 10^{-13}`$ | Functional baselines; full hardness calibration ongoing |
| 1 | `polarization_deq` (Thole symmetric-solve induced dipoles) | Implemented & verified | Exact equilibrium derivative & PSD stability shift | Functional baselines on molecular/bulk dipoles |
| 1 | `d4_dispersion` (molecular `tad-dftd4` & periodic lattice D4) | Implemented & verified | Shares QEq charges; periodic lattice D4 & MLX bridge verified | Functional verification complete |
| 1 | `spin_hamiltonian` ($`J_{ij}, \mathbf{D}_i`$, exchange-odd DMI) + FiLM coupling | Implemented & verified | Time-reversal spin energy & $`\mathbf{H}^{\mathrm{eff}}`$ error exact $`0`$ | Direct $`J, D_i`$, DMI labels absent in portable Neo tiers |
| 2 | `elastic_mechanics` (2D/3D Mandel stiffness + PSD guard + Schur/Krylov strain consistency) | Implemented & verified | 75/75 strain-consistency checks PASS; Mandel PSD eigenvalues strictly $`> 0`$ (`7.91–9.43 N/m` across distorted sheets); vacuum spread $`0`$ | Active 2D stiffness training campaigns |
| 2 | `static_em` (zero-field dipole, electronic $`\mathbf{L}\mathbf{L}^{\mathsf{T}}`$, ionic & relaxed $`\boldsymbol{\alpha}`$) | Implemented & verified | Static-optical $`\omega \to 0`$ closure error $`3.5\times 10^{-18}`$ (14/14 checks PASS); 2D vacuum spread exact $`0`$ | Active 2D/3D polarizability training |
| 2 | `linear_optics_rpa` (`UniversalOpticalKernel` v12: prior, causal poles, TRK budget, bare IPA, Dyson RPA, Drude) | Implemented & verified | 115/115 FP64 & 102/102 FP32 optical self-checks PASS; exact sub-gap transparency & Loewner bound $`\mathbf{A}_{\mathrm{scr}}(0)\preceq \mathbf{A}(0)`$ | Active 2D optical training campaigns (`Mixed2DArchive`) |
| 2 | `exciton_bse` (transverse congruence, dynamic BSE grid, rigid-scissors frames) | Implemented & verified | PSD residue congruence & binding-energy anchor verified | Active 2D excitonic training campaigns |
| 2 | `nonlinear_shg` (`UniversalRank3Residue`, exchange-odd bond polarizability, $`E^{\pm 2}`$ moments, SO(3) 5-sector basis) | Implemented & verified | 12/12 SHG bond checks PASS; centrosymmetric SHG $`2.7\times 10^{-24}`$ (1T monolayer $`3.3\times 10^{-18}`$ vs 2H $`5.3\times 10^{-3}`$); static Kleinman $`8.5\times 10^{-22}`$; Parseval error $`8.7\times 10^{-19}`$ | Active 2D SHG training campaigns |
| 2 | `band_hamiltonian` + `BandOpticalBaselineSolver` + `CollectiveOpticalResidues` | Implemented & verified | Real-space Hermiticity, O(3) orbital block covariance, covariant velocities, Kubo–Greenwood/Aversa–Sipe & Liouville checks verified | No aligned $`H(\mathbf{R}), S(\mathbf{R})`$ labels in portable Neo tiers yet |
| 3 | `epc_socket` + `ExactADSupercellEngine` + `CoupledForceConstants` + `QuantumWindowEngine` | Implemented & verified | Two-JVP Pulay overlap derivatives, block Lanczos signed phonon modes, LO–TO splitting, metal-gated Fröhlich verified | Dedicated EPC dataset benchmarks pending |
| Engine | Apple Silicon `MLXEngine` (Metal GPU FP32 + CPU FP64, `_MLXBridgeFunction`) | Implemented & verified | FP64 forward/grad parity $`5.5\times 10^{-16}`$–$`3.7\times 10^{-12}`$; FP32 Metal parity $`2.5\times 10^{-7}`$–$`2.3\times 10^{-3}`$ (`MLX_ENABLE_TF32=0`) | Two FP32 results exceed the plotted target |
| Trainer | Multi-source 0D–3D P0–P3 calibration contract | Implemented & verified | Hierarchical offset alignment (`__default_shift__` reduces unseen-element error from $`1.13`$ to $`0.0013\;\mathrm{eV/atom}`$); zero-leakage train-calibrated $`\tau^*`$; single-class `w_zero_gap` circuit breaker | Default-on across HDF5, Composite, Mixed2D, extXYZ, `.traj`, Parquet |

---

## 2. Verification of the release kernel

The [figure generator](docs/assets/scripts/generate_kernel_figures.py) records the residuals and backend comparisons in [figure_provenance.json](docs/assets/generated/figure_provenance.json).

![Deterministic Float64 physics checks and PyTorch vs MLX Metal GPU parity](docs/assets/generated/physics-self-tests.png)

### Key Measured Float64 Invariants (`seed = 7`)

- **O(3) spatial equivariance**: energy `0`, force `8.67e-19`, dipole `2.17e-19`, polarizability `4.44e-16`, reflection (all tensors) `0`.
- **Time reversal & electrostatics**: spin energy & $`\mathbf{H}^{\mathrm{eff}}`$ `0`, QEq charge conservation `0`, QEq stationarity residual `1.17e-13`.
- **Conservative derivatives & extensivity**: force FD `1.31e-11`, 2D sheet stress FD `6.13e-12 N/m`, $`2\times 2`$ charged supercell ($`Q \neq 0`$) `0` (and `1.11e-16 eV` across $`Q \in [-2, +3]`$ with seeded `charge_head`).
- **Optical & nonlinear closures**: centrosymmetric SHG `2.69e-24`, static Kleinman ($`\omega \to 0`$) `8.47e-22`, static-optical $`\omega \to 0`$ closure `3.47e-18`, SO(3) 5-sector Parseval identity `8.67e-19`.

### Key PyTorch vs Apple Silicon MLX Parity (Apple M5 Max, `MLX_ENABLE_TF32=0`)

| Test Suite | FP64 Forward Rel. Err | FP64 VJP Grad Rel. Err | FP32 Metal Forward Rel. Err | FP32 Metal VJP Grad Rel. Err |
| --- | ---: | ---: | ---: | ---: |
| Base PES (2D sheet) | `2.45e-15` | `8.86e-16` | `9.40e-07` | `4.88e-07` |
| Joint QEq + Spin + FiLM | `4.52e-15` | `3.72e-12` | `2.51e-06` | `2.34e-03` |
| Charge-Conditioned PES ($`Q\neq 0`$) | `2.24e-14` | `5.45e-16` | `1.03e-05` | `2.51e-07` |
| Optics RPA + SHG + TRK | `7.78e-13` | `2.26e-15` | `3.68e-04` | `1.63e-06` |

Two single-precision (FP32) measurements exceed the common reference line of `1e-4` in the figure. The relative errors reach `2.34e-03` for the joint charge and spin gradient with FiLM and `3.68e-04` for the optical forward pass. The regression suite evaluates each observable against the tolerance defined for that calculation.

---

## 3. Open Scientific & Data Boundaries

The following boundaries remain explicitly open and must not be overstated as solved:

1. **Production pretrained weights**: Large-scale multi-source pretraining across the full 0D–3D and 2D optical corpora is ongoing; validated public pretrained checkpoints will be released separately with full benchmark tables.
2. **Electronic band & EPC datasets**: Portable Neo tiers (`Tiny`–`Max`) do not bundle aligned real-space $`H(\mathbf{R}), S(\mathbf{R})`$, `WALoss` pairs, or $`g_{mn\nu}(\mathbf{k}, \mathbf{q})`$ matrices; `BandHamiltonianSocket` and `ElectronPhononSocket` are verified structurally and ready for dedicated quantum archives.
3. **Direct magnetic exchange labels**: Portable Neo tiers contain spins, magnetic moments, and effective spin fields, while direct aggregate $`J_{ij}`$, $`D_i`$, and DMI masks remain false until paired magnetic-parameter corpora are attached.
4. **Upstream BEC redistribution**: Redistribution rights for the locally supplied BEC archive remain under review; the [inventory](datasets/README.md) records the affected sources in the omitted Neo Tiny file.
