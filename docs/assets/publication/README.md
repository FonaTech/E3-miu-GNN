# Figures, atlas and presentation

The [widescreen presentation](pdf/E3-miu-GNN-slides.pdf) by **Yufeng Zhan** follows an atomic configuration from graph construction to forces and fields. The [figure atlas](pdf/E3-miu-GNN-atlas.pdf) pairs each full figure with a page of enlarged details.

[Article PDF](pdf/E3-miu-GNN-paper.pdf) · [Captions](Captions.md) · [Physical interpretation](Reading-notes.md) · [Individual slides](slides/) · [Source map](../../SOURCE_MAP.md)

## Diagrams in the presentation

**Table 1. Presentation pages, atlas pages and figure files.**

| Plate | Slides | Atlas | Print PDF (180 mm) | Scalable SVG | PNG |
| --- | :---: | :---: | --- | --- | --- |
| Equivariant features and staged observables | 2–3 | 1–2 | [PDF](pdf/Figures/socket-v6-unified-backbone.pdf) | [SVG](svg/socket-v6-unified-backbone.svg) | [PNG](../proposal/socket-v6-unified-backbone.png) |
| Screening, excitons and second harmonics | 4–5 | 3–4 | [PDF](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) | [SVG](svg/optical-dyson-bse-shg-pipeline.svg) | [PNG](../proposal/optical-dyson-bse-shg-pipeline.png) |
| Bloch states, phonons and polar scattering | 6–7 | 5–6 | [PDF](pdf/Figures/quantum-band-epc-supercell.pdf) | [SVG](svg/quantum-band-epc-supercell.svg) | [PNG](../proposal/quantum-band-epc-supercell.png) |
| Data alignment and calibration | 8–9 | 7–8 | [PDF](pdf/Figures/multisource-0d-3d-contract.pdf) | [SVG](svg/multisource-0d-3d-contract.svg) | [PNG](../proposal/multisource-0d-3d-contract.png) |
| PyTorch and MLX execution | 10–11 | 9–10 | [PDF](pdf/Figures/mlx-metal-dual-backend.pdf) | [SVG](svg/mlx-metal-dual-backend.svg) | [PNG](../proposal/mlx-metal-dual-backend.png) |
| Atomic, electric and magnetic interactions (Portrait) | 12–15 | 11–12 | [PDF](pdf/Figures/mixed-granularity-charge-spin-film.pdf) | [SVG](svg/mixed-granularity-charge-spin-film.svg) | [PNG](../proposal/mixed-granularity-charge-spin-film.png) |

The first five figures pair a wide diagram with a closer view of a physical mechanism. The final figure follows the charge, spin and energy calculation across four slides. The portrait PDF preserves the entire calculation on one page.

## Physical questions in the figures

The [article](../../PAPER.md) uses the six diagrams to introduce the physical variables. Each numerical figure follows a change in one or more of those variables. In the honeycomb example the electronic and vibrational branches share a reciprocal path. The chain calculation below isolates the role of overlap in a simpler geometry.

**Table 2. Physical perturbations, calculations and data records.** Figure numbers follow the article.

| Physical change | Physical model | Numerical result | Data and method |
| --- | --- | --- | --- |
| Bend a pair of bonds | [Atomic features, Fig. 1](../../PAPER.md#2-coupling-across-physical-scales) | [Angular channels, Fig. 10](../generated/angular-messages.png) | [Values](../generated/angular-messages.json) · [Calculation](../../REPRODUCIBILITY.md#bond-angle-at-fixed-edge-lengths) |
| Reverse a local spin | [Coupled energy, Fig. 2](../../PAPER.md#33-electric-field-response) | [Mixed derivatives, Fig. 11](../generated/coupled-reciprocity.png) | [Matrices](../generated/coupled-reciprocity.json) · [Perturbations](../../REPRODUCIBILITY.md#spin-and-displacement-reciprocity) |
| Allow internal motion under a field | [Static limit, Fig. 4](../../PAPER.md#310-causal-linear-and-nonlinear-optical-response) | [Mode cancellation, Fig. 3](../generated/internal-relaxation.png) | [Curvatures](../generated/internal-relaxation.json) · [Two modes](../../PHYSICS.md#how-two-polar-modes-cancel) |
| Change the local field or inversion symmetry | [Optical excitations, Fig. 4](../../PAPER.md#310-causal-linear-and-nonlinear-optical-response) | [Screening, Fig. 14](../generated/optical-causal-kernel-and-dyson.png) · [Second harmonics, Fig. 15](../generated/shg-bond-and-sectors.png) | [Screened poles](../../OPTICAL_RESPONSE.md#screening-a-pair-of-transitions) · [Tensor projections](../../OPTICAL_RESPONSE.md#tensor-projections) |
| Vary wave vector and dimension | [Bloch states, Fig. 5](../../PAPER.md#311-real-space-orbitals-bloch-states-and-collective-transitions) | [Chain and polar scattering, Fig. 16](../generated/quantum-chain-and-screening.png) | [Values](../generated/quantum-chain-and-screening.json) · [Derivation](../../QUANTUM_BAND_AND_EPC.md#reciprocal-space-limits-in-the-model-calculations) |
| Sample different targets or electronic references | [Source alignment, Fig. 6](../../PAPER.md#41-mixed-observations-in-a-common-structure-record) | [Coverage, Fig. 7](../generated/dataset-tiers.png) · [Calibration, Fig. 12](../generated/dimensional-mechanics-and-calibration.png) · [Energy and charge, Fig. 13](../generated/multisource-alignment-and-charge.png) | [Labels](../../DATASETS.md#observations-by-target) · [Reference fit](../../MULTISOURCE_AND_CALIBRATION.md) |
| Apply an electric field to periodic water | [Dipole lattice](../../PAPER.md#paired-dipoles-in-periodic-water) | [Paired response, Fig. 8](../generated/paired-water-response.png) | [Statistics](../generated/paired-water-response.json) · [Field pairs](../../REPRODUCIBILITY.md#finite-field-response-of-periodic-water) |
| Expand an argon tetrahedron | [Radial force](../../TRAINING_AND_VALIDATION.md#the-energy-minimum-and-the-radial-force) | [Model selection](../generated/cluster-selection.png) | [Training history and radial scan](../generated/cluster-selection.json) · [Calculation](../../REPRODUCIBILITY.md#validation-and-radial-forces-in-an-argon-cluster) |
| Fit energies, forces and electric response | [Benchmark protocols](../../BENCHMARKS.md) | [Held-out errors, Fig. 18](../generated/benchmark-errors.png) | [Validation and selection](../../TRAINING_AND_VALIDATION.md#how-the-trainer-selects-a-checkpoint) |
| Change the numerical implementation | [Backend execution, Fig. 9](../../PAPER.md#46-differentiating-the-energy-on-two-backends) | [Numerical tests, Fig. 17](../generated/physics-self-tests.png) · [Step time, Fig. 19](../generated/backend-scaling.png) | [Gradient comparison](../../MLX_BACKEND_AND_PARITY.md#measured-differences) · [Computational cost](../../MLX_BACKEND_AND_PARITY.md#computational-cost-and-scaling) |

The [reproducibility chapter](../../REPRODUCIBILITY.md#calculations-behind-the-figures) identifies the [simulation program](../scripts/generate_kernel_figures.py), the [numerical record](../generated/figure_provenance.json) and the programs for the individual experiments. The [source map](../../SOURCE_MAP.md) connects the modules in the [dependency matrix](../generated/kernel-architecture-scale.png) to their original definitions.
