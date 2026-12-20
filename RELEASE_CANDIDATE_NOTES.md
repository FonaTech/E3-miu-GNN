# E(3)-mu-GNN Socket-v6 Release Candidate Notes

**Advanced Release** · Revised December 21, 2026 from the supplied Socket-v6 release candidate.

**Software attribution:** Yufeng Zhan and Guohua Hu

**Presentation:** [Yufeng Zhan](docs/assets/publication/pdf/E3-miu-GNN-slides.pdf)

**License:** E3-miu-GNN Research and Non-Commercial License v1.0 ([LICENSE](LICENSE))

---

## 1. Runtime kernel and companion tests

Moving the extended checks into a companion file reduced the runtime kernel by 19,763 lines.

| Artifact | Lines | Size | Description |
| --- | ---: | ---: | --- |
| Original development kernel | `107,619` | `5.25 MiB` | Monolithic kernel with 255 extracted checks and helpers, plus legacy stubs |
| **RC Runtime Kernel (`E3_miu_GNN.py`)** | **`87,856`** | **`4.20 MiB`** | **-19,763 lines (-20.0% size)**; full Socket-v6 0D–3D physics + PyTorch & MLX engines + CLI + PyQt6/Tk GUIs |
| **Companion Regression Suite (`tests/test_kernel_regression.py`)** | **`19,403`** | **`1.04 MiB`** | 255 extracted checks and helpers for physics, optics, bands, EPC, strain, checkpoints and pipeline tests |

### Pruned Obsolete / Zero-Caller Symbols (28 definitions removed)

- Retired legacy model/checkpoint shims with zero callers: `BackupGroundModel`, `LegacyCheckpoint`, `load_legacy_checkpoint`, `_flatten_state_dict`, `ScaledRadialBasis`.
- Unused data/batching/loss stubs: `merge_dataset_capabilities`, `batch_plan_summary`, `_count_windowed_structure_batches`, `_loss_mse`.
- Unused internal optical/MLX/2D helpers with zero callers or decorators: `_ipa_kg`, `_ipa_as_evaluate`, `_ipa_as_sparse`, `_mlx_peak_memory`, `_mlx_reset_peak_memory`, `_mlx_tf32_active`, `_mlx_gather`, `_mlx_segment_kernel_available`, `_mlx_clamp_min_array`, `_mlx_relu`, `_mlx_cpu_cast`, `_mlx_inverse_no_grad`, `_mlx_optical_kernel`, `_m2d_is_sheet_only`, `_m2d_l1_symmetry_name`, `_m2d_checkpoint_header`, `_m2d_detect_gui_dataset`, `_m2d_available_targets`, `_m2d_search_weights`, `_m2d_apply_search_parameters`.
- Stale internal development stage-marker comments (`# [Stage C1] retired legacy ...`) and redundant multi-blank-line runs removed.

---

## 2. GUI, CLI, and `e3mu` Public Interface Completions

| Interface | Completed Alignment |
| --- | --- |
| **CLI (`E3_miu_GNN.py train` & `train-2d`)** | Added `--condition-charge` / `--no-condition-charge` (tri-state auto-detect default), `--stratify-force-weights` / `--no-stratify-force-weights`, `--learn-ipa-response` / `--no-learn-ipa-response`; added `--w-ipa` to `train-2d` with full forwarding in `_legacy_namespace_to_train_config`; added `self-test --quick` (~2s core physics check) while preserving full `self-test` and `self-test --data-pipeline` via lazy loading of `tests/test_kernel_regression.py`. |
| **GUI (`ModernE3MUGui` PyQt6 & `App` Tkinter)** | Registered `condition_charge` (`auto`/`on`/`off`) and `stratify_force_weights` (`auto`/`on`/`off`) on `PESCoreSocket`; registered `learn_ipa_response` on `LinearOpticsRPASocket`; added `w_ipa` to `GuiFieldRegistry.SUPPLEMENT_WEIGHT_FIELDS`; verified exact JSON config round-trip across `_train_payload_from_gui_values` and `_extract_gui_values_from_config`. |
| **Public Package (`e3mu/`)** | Enabled `--device mlx` in `e3mu/cli.py` (`predict`, `relax`, `evaluate`, `phonon`); exposed Socket-v6 outputs (`stress_sheet`, `stress_wire`, `stiffness_sheet`, `binding_energy_areal`, `static_polarizability_reduced`, `rpa/bse/shg` spectra) in `e3mu/calculator.py` and `e3mu/api.py`, with eager Metal execution guard on MLX/MPS. |

---

## 3. Code Comment & Docstring Standards Audit

- **100% public top-level docstring coverage**: Added accurate PEP-257/Google-style docstrings to all 26 previously undocumented public classes, functions, and CLI entry points (`main`, `_build_cli_parser`, `_cli_train`, `resolve_device`, `compute_engine`, `export_sevennet_torchscript`, `universal_spectral_loss`, `build_local_unfolded_graph`, `load_configurations_auto`, `split_configurations_grouped`, `subsample_configurations_grouped`, `scatter_sum`, `scatter_mean`, `minimal_image_relative_positions`, `CosineCutoff`, `PolynomialCutoff`, `GaussianRBF`, `ParameterInfo`, `Card`, `ParameterToolTipFilter`, `register_dataset_adapter`, `dataset_adapter`, `mlx_unbind_engine`, `mlx_engine_of`, `sha256_file`, `stable_split`).
- **Live Top-of-File Navigation Header**: Replaced the stale pre-Socket-v6 module docstring with a complete Socket-v6 architecture guide and an exact AST-verified line-number index covering all 11 sockets, MLX engine, CLI, and GUI entry points.

---

## 4. Documentation & Integrated Publication Artwork (`docs/`)

- **Updated technical documentation** (including 4 new monographs: `OPTICAL_RESPONSE.md`, `QUANTUM_BAND_AND_EPC.md`, `MULTISOURCE_AND_CALIBRATION.md`, `MLX_BACKEND_AND_PARITY.md`, Formula Map extended to Formulas 1–32, updated `README.md`, `IMPLEMENTATION_STATUS.md`, `PAPER.md`, and `docs/assets/publication/README.md`).
- **Documentation figures and presentation materials**:
  - **6 integrated 2K PNG publication concept illustrations** (`docs/assets/proposal/`): `socket-v6-unified-backbone.png`, `optical-dyson-bse-shg-pipeline.png`, `quantum-band-epc-supercell.png`, `multisource-0d-3d-contract.png`, `mlx-metal-dual-backend.png`, and the redesigned portrait `mixed-granularity-charge-spin-film.png` (also updating `system-overview-core.png`), all verified bit-for-bit against the latest `Publication/` master exports.
  - **Print vector, SVG, Atlas & Slide suite** (`docs/assets/publication/`): 6 standalone **180 mm print-ready vector PDFs** (`pdf/Figures/*.pdf`), 6 **scalable vector SVGs** (`svg/*.svg`), the bookmarked **12-page visual atlas** (`pdf/E3-miu-GNN-atlas.pdf`), the **15-slide widescreen presentation deck** (`pdf/E3-miu-GNN-slides.pdf` + `slides/slide-01.png`–`slide-15.png`), manuscript `Captions.md`, physical `Reading-notes.md`, and source verification records (`verification/Figure-facts.json`, `Plates.json`, `integration.json` mapping **74/74 source anchors** onto the `87,856`-line RC `E3_miu_GNN.py`).
  - **6 regenerated 300-DPI Matplotlib physics and backend figures** (`docs/assets/generated/`) generated from the release kernel via `docs/assets/scripts/generate_kernel_figures.py` with full JSON provenance (`figure_provenance.json`), alongside `dataset-tiers.png` and `memory-profile.png`.
  - **10 Mermaid architecture/sequence/workflow diagrams**.

---

## 5. Verification reported with the original candidate

Original release-candidate checks reported on Apple M5 Max (`MLX_ENABLE_TF32=0`):

- Bytecode compilation (`py_compile`): `E3_miu_GNN.py`, `tests/test_kernel_regression.py`, `e3mu/*.py` — **PASS**
- CLI & `e3mu` round-trip (`train`, `train-2d`, `e3mu predict/evaluate --device mlx`) — **PASS**
- GUI `GuiFieldRegistry` & Socket-v6 JSON config round-trip — **PASS**
- Core physics self-test (`self-test --quick`, with MLX active) — **PASS**
- Extracted regression suites (`tests/test_kernel_regression.py`):
  - `_shg_bond_self_checks`: **12/12 PASS** (`max = 4.33e-16`)
  - `_optical_forward_self_checks(float64)`: **115/115 PASS**
  - `_optical_forward_self_checks(float32)`: **102/102 PASS**
  - `_optical_selection_self_checks`: **6/6 PASS** (`max = 0.00`)
  - `_carrier_score_checks`: **10/10 PASS** (`max = 5.55e-17`)
  - `_strain_consistency_self_checks`: **75/75 PASS**
  - `test_static_optical_closure`: **14/14 PASS**
  - `_pipeline_regression_checks`: **PASS**
- Markdown, LaTeX/KaTeX, Mermaid & image link QA across all documentation — **0 errors**

## Changes and verification on the Advanced-Release branch

The extended suite completed on an Apple M5 Max with Python 3.10.20 and PyTorch 2.10.0. The second run enabled MLX 0.32.4 with `MLX_ENABLE_TF32=0`. The two runs share checks, so their counts overlap.

| Configuration | Numerical checks passed | Data pipeline result groups |
| --- | ---: | ---: |
| PyTorch CPU | 3,105 / 3,105 | 17 |
| PyTorch with MLX and Metal available | 5,286 / 5,286 | 17 |

Both distributed checkpoints returned finite energies and forces for a four-atom copper input on CPU and MLX. This small calculation checks the inference interface. Predictive accuracy requires a separate comparison against reference data.

Yufeng Zhan appears on the presentation cover and in the author metadata for the slide PDF and individual PNGs. The documentation retains the shared software attribution in [NOTICE.md](NOTICE.md). The [license history](docs/licensing/README.md) restores the earlier notice referenced by the package configuration.

The runtime kernel and model weights match the supplied candidate byte for byte. The [data inventory](datasets/README.md) identifies the omitted HDF5 file and the source groups flagged in the release notice.

The regression loader now reuses the running kernel when the CLI or plotting script imports the checks. This keeps the MLX handle and active engine in the same module. All original check functions and thresholds are unchanged. Pytest runs the full driver with its designated precision, seed and callback arguments.

The figure generator now raises an error when the self-test report omits a required residual. The measured rotation error for polarizability is `4.44e-16`, and the conservative force finite-difference error is `1.31e-11`. The [numerical record](docs/assets/generated/figure_provenance.json) includes both results.

Two single-precision (FP32) measurements exceed the common reference line of `1e-4` in the figure. The relative errors reach `2.34e-03` for the joint charge and spin gradient with FiLM and `3.68e-04` for the optical forward pass. The regression suite evaluates each observable against the tolerance defined for that calculation.

The [reproducibility guide](docs/REPRODUCIBILITY.md) covers both test entry points and the commands for regenerating figures. Run `shasum -a 256 -c SHA256SUMS.txt` from the repository root to check every distributed file except the checksum list itself.
