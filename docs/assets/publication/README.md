# Figures, atlas and presentation

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu**

The [widescreen presentation](pdf/E3-miu-GNN-slides.pdf) by **Yufeng Zhan** follows an atomic configuration from graph construction to forces and fields. The [figure atlas](pdf/E3-miu-GNN-atlas.pdf) pairs each full figure with a page of enlarged details.

[Captions](Captions.md) · [Physical interpretation](Reading-notes.md) · [Individual slides](slides/) · [Source map](../../SOURCE_MAP.md)

## Figures in order of appearance

| Plate | Slides | Atlas | Print PDF (180 mm) | Scalable SVG | PNG |
| --- | :---: | :---: | --- | --- | --- |
| Equivariant features and staged observables | 2–3 | 1–2 | [PDF](pdf/Figures/socket-v6-unified-backbone.pdf) | [SVG](svg/socket-v6-unified-backbone.svg) | [PNG](../proposal/socket-v6-unified-backbone.png) |
| Screening, excitons and second harmonics | 4–5 | 3–4 | [PDF](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) | [SVG](svg/optical-dyson-bse-shg-pipeline.svg) | [PNG](../proposal/optical-dyson-bse-shg-pipeline.png) |
| Bloch states, phonons and polar scattering | 6–7 | 5–6 | [PDF](pdf/Figures/quantum-band-epc-supercell.pdf) | [SVG](svg/quantum-band-epc-supercell.svg) | [PNG](../proposal/quantum-band-epc-supercell.png) |
| Data alignment and calibration | 8–9 | 7–8 | [PDF](pdf/Figures/multisource-0d-3d-contract.pdf) | [SVG](svg/multisource-0d-3d-contract.svg) | [PNG](../proposal/multisource-0d-3d-contract.png) |
| PyTorch and MLX execution | 10–11 | 9–10 | [PDF](pdf/Figures/mlx-metal-dual-backend.pdf) | [SVG](svg/mlx-metal-dual-backend.svg) | [PNG](../proposal/mlx-metal-dual-backend.png) |
| Atomic, electric and magnetic interactions (Portrait) | 12–15 | 11–12 | [PDF](pdf/Figures/mixed-granularity-charge-spin-film.pdf) | [SVG](svg/mixed-granularity-charge-spin-film.svg) | [PNG](../proposal/mixed-granularity-charge-spin-film.png) |

The first five figures pair a wide diagram with a closer view of a physical mechanism. The final figure follows the charge, spin and energy calculation across four slides. The portrait PDF preserves the entire calculation on one page.

## Physical examples

The electronic and phonon dispersions illustrate a normalized honeycomb model. The example of polar scattering uses a distinct polar interaction. The calibration curves use synthetic class distributions. The [model equations](../../FORMULAE.md) give the normalization of the physical quantities.

The [numerical figures](../generated/) use a separate [calculation script](../scripts/generate_kernel_figures.py). Its [output record](../generated/figure_provenance.json) gives the inputs, residuals, precision and source digests for those calculations.
