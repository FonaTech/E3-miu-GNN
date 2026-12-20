# E(3)-mu-GNN Publication Figure Suite (Vector PDF, SVG, Atlas & Slides)

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Presentation](pdf/E3-miu-GNN-slides.pdf) by **Yufeng Zhan**.

This directory contains the print-ready vector PDFs, scalable SVGs, visual reading atlas, widescreen presentation slides, figure captions, physical reading notes, and source-anchor verification records paired with the six rasterized 2K PNG illustrations in [`../proposal/`](../proposal/).

- **Present the widescreen deck:** [E3-miu-GNN-slides.pdf](pdf/E3-miu-GNN-slides.pdf) (15 slides, embedded searchable fonts)
- **Read the figure atlas:** [E3-miu-GNN-atlas.pdf](pdf/E3-miu-GNN-atlas.pdf) (12 pages with bookmarks & enlarged detail plates)
- **Browse individual 2048×1152 slide PNGs:** [`slides/`](slides/) (`slide-01.png`–`slide-15.png`)
- **Manuscript captions & reading notes:** [Captions (`Captions.md`)](Captions.md) | [Physical reading notes (`Reading-notes.md`)](Reading-notes.md)

---

## Publication Plate Index

Each figure is provided at a print width of **180 mm** as a standalone vector PDF with embedded searchable English typography, paired with a scalable SVG and the 2K PNG embedded across the repository documentation:

| Plate | Slides | Atlas | Print PDF (180 mm) | Scalable SVG | Embedded 2K PNG |
| --- | :---: | :---: | --- | --- | --- |
| Equivariant features and staged observables | 2–3 | 1–2 | [PDF](pdf/Figures/socket-v6-unified-backbone.pdf) | [SVG](svg/socket-v6-unified-backbone.svg) | [PNG](../proposal/socket-v6-unified-backbone.png) |
| Screening, excitons and second harmonics | 4–5 | 3–4 | [PDF](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) | [SVG](svg/optical-dyson-bse-shg-pipeline.svg) | [PNG](../proposal/optical-dyson-bse-shg-pipeline.png) |
| Bloch states, phonons and polar scattering | 6–7 | 5–6 | [PDF](pdf/Figures/quantum-band-epc-supercell.pdf) | [SVG](svg/quantum-band-epc-supercell.svg) | [PNG](../proposal/quantum-band-epc-supercell.png) |
| Data alignment and calibration | 8–9 | 7–8 | [PDF](pdf/Figures/multisource-0d-3d-contract.pdf) | [SVG](svg/multisource-0d-3d-contract.svg) | [PNG](../proposal/multisource-0d-3d-contract.png) |
| PyTorch and MLX execution | 10–11 | 9–10 | [PDF](pdf/Figures/mlx-metal-dual-backend.pdf) | [SVG](svg/mlx-metal-dual-backend.svg) | [PNG](../proposal/mlx-metal-dual-backend.png) |
| Atomic, electric and magnetic interactions (Portrait) | 12–15 | 11–12 | [PDF](pdf/Figures/mixed-granularity-charge-spin-film.pdf) | [SVG](svg/mixed-granularity-charge-spin-film.svg) | [PNG](../proposal/mixed-granularity-charge-spin-film.png) |

---

## Deck & Atlas Structure

- **Widescreen presentation ([`E3-miu-GNN-slides.pdf`](pdf/E3-miu-GNN-slides.pdf))**: Opens with the presentation credit for Yufeng Zhan ([cover](slides/slide-01.png)) and pairs each horizontal plate with a dedicated enlarged-detail interpretation slide (`slide-02.png`–`slide-11.png`). Slides 12–14 step through the Stage-1 portrait from the neighbor graph through FiLM feedback to conservative total-energy derivatives, and Slide 15 details charge conservation, exchange fields, and time-reversal symmetry of the feature update.
- **Visual atlas ([`E3-miu-GNN-atlas.pdf`](pdf/E3-miu-GNN-atlas.pdf))**: Bookmarked 12-page print reference pairing full plates with magnified panels; page 11 preserves the full Stage-1 portrait and page 12 enlarges the electric field lines, exchange pair, and FiLM modulation curves.

---

## Provenance, Scope & Source Verification

- **Evidence record ([`verification/Figure-facts.json`](verification/Figure-facts.json))**: Lists every scientific claim, simulation/analytic scope boundary, and code anchor behind each plate. The optical screening curves come from the project simulator. The band and phonon panels use a normalized honeycomb reference; the calibration distributions illustrate a synthetic training/held-out split; and the backend parity symbols reflect archived dual-backend test families.
- **Original source map ([`verification/Plates.json`](verification/Plates.json))**: Records the original 107,619-line development snapshot (`sha256: 850188d25d3a9b03...`) used during plate drafting.
- **Release-candidate integration audit ([`verification/integration.json`](verification/integration.json))**: Audits the release-candidate `E3_miu_GNN.py` (`87,856` lines, `sha256: 12a0e4c8cb036739...`), mapping all **74 source anchors** to exact matching lines in the RC kernel and verifying all **16 image placements across 12 Markdown documents** against the SHA-256 digests of the 6 integrated 2K PNGs.

> [!NOTE]
> Editable native Pixelmator Pro (`.pxd`) master packages, 4K raster exports, text-free journal variants, seven-label drafts, and AppleScript/Python geometry rebuild scripts are archived externally in the master artwork bundle (`E3-miu-GNN-English-Figures.zip`) to keep the code and documentation distribution lightweight.
