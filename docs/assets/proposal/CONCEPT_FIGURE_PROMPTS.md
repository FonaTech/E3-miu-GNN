# Concept Figure Prompt Book (Nano Banana Pro / Gemini 3 Pro Image)

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

The [published illustrations](../publication/README.md) use editable Pixelmator Pro paths. [Yufeng Zhan’s slides](../publication/pdf/E3-miu-GNN-slides.pdf) pair each figure with a physical interpretation. The original design prompts follow below.

This document provides publication-grade image-generation prompts for five new conceptual illustrations aligned with the unified Socket-v6, 0D–3D optical/quantum, multi-source calibration, and Apple Silicon MLX architecture of `E3-miu-GNN`.

All prompts follow a strict top-journal visual standard designed for **Nano Banana Pro (Gemini 3 Pro Image)** so that:

- Every figure shares the exact Nature/Science-style color system used by the repository's code-drawn Matplotlib figures (`#153B50` deep navy, `#18757E` teal, `#2C78A0` cyan, `#4B987B` sage green, `#D98262` warm coral, `#7B6A9B` muted purple, `#C9A227` muted gold, `#F2F6F8` pale card fills on pure `#FFFFFF` white).
- Every prompt restricts visible text to a short quoted whitelist (6–8 concise 1–3 word labels, zero equations, zero units, zero numbers, zero panel letters) to eliminate typographic distortion.
- Every figure includes a **text-free fallback prompt** (if you prefer adding typography externally) and **single-change edit templates** for rapid multi-turn refinement.

---

## Integration Checklist

All six publication concept figures (CF-1 through CF-5 plus the redesigned Stage-1 coupling portrait `mixed-granularity-charge-spin-film.png`) have been rendered, audited against the release-candidate kernel (`74/74` source anchors verified in [`integration.json`](../publication/verification/integration.json)), and integrated across both the Markdown documentation (2K PNGs) and the companion publication suite ([`docs/assets/publication/README.md`](../publication/README.md): 180 mm print vector PDFs, scalable SVGs, [12-page Atlas PDF](../publication/pdf/E3-miu-GNN-atlas.pdf), and [15-slide presentation deck](../publication/pdf/E3-miu-GNN-slides.pdf)):

| ID | Embedded 2K PNG | Print PDF & Vector SVG | Status | Primary Docs Using This Figure |
| --- | --- | --- | :---: | --- |
| CF-1 | [`socket-v6-unified-backbone.png`](socket-v6-unified-backbone.png) | [PDF](../publication/pdf/Figures/socket-v6-unified-backbone.pdf) / [SVG](../publication/svg/socket-v6-unified-backbone.svg) | Integrated | `README.md`, `docs/ARCHITECTURE.md`, `docs/PAPER.md` |
| CF-2 | [`optical-dyson-bse-shg-pipeline.png`](optical-dyson-bse-shg-pipeline.png) | [PDF](../publication/pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) / [SVG](../publication/svg/optical-dyson-bse-shg-pipeline.svg) | Integrated | `docs/OPTICAL_RESPONSE.md`, `docs/PHYSICS.md`, `docs/PAPER.md` |
| CF-3 | [`quantum-band-epc-supercell.png`](quantum-band-epc-supercell.png) | [PDF](../publication/pdf/Figures/quantum-band-epc-supercell.pdf) / [SVG](../publication/svg/quantum-band-epc-supercell.svg) | Integrated | `docs/QUANTUM_BAND_AND_EPC.md`, `docs/ARCHITECTURE.md` |
| CF-4 | [`multisource-0d-3d-contract.png`](multisource-0d-3d-contract.png) | [PDF](../publication/pdf/Figures/multisource-0d-3d-contract.pdf) / [SVG](../publication/svg/multisource-0d-3d-contract.svg) | Integrated | `docs/MULTISOURCE_AND_CALIBRATION.md`, `docs/DATASETS.md`, `docs/TRAINING_AND_VALIDATION.md` |
| CF-5 | [`mlx-metal-dual-backend.png`](mlx-metal-dual-backend.png) | [PDF](../publication/pdf/Figures/mlx-metal-dual-backend.pdf) / [SVG](../publication/svg/mlx-metal-dual-backend.svg) | Integrated | `docs/MLX_BACKEND_AND_PARITY.md`, `docs/REPRODUCIBILITY.md` |
| Portrait | [`mixed-granularity-charge-spin-film.png`](mixed-granularity-charge-spin-film.png) (also `system-overview-core.png`) | [PDF](../publication/pdf/Figures/mixed-granularity-charge-spin-film.pdf) / [SVG](../publication/svg/mixed-granularity-charge-spin-film.svg) | Integrated | `docs/ARCHITECTURE.md`, `docs/COUPLING.md`, `docs/PAPER.md` |

---

## CF-1: Unified O(3) Single Backbone & Declarative Socket Registry v6

**Target file:** `docs/assets/proposal/socket-v6-unified-backbone.png`

### Primary Prompt (Nano Banana Pro)

> Draw a 16:9 landscape scientific schematic at 2K resolution illustrating a unified equivariant atomistic neural architecture connecting 0D–3D structures through one shared backbone into staged physics sockets.
>
> Arrange four clean left-to-right zones on a pure white `#FFFFFF` background. On the far left, stack four small isometric atomic motifs inside pale `#F2F6F8` rounded cards: a compact molecule, a 1D atomic chain, a hexagonal 2D monolayer sheet, and a 3D cubic crystal lattice. Thin `#153B50` arrows converge from all four structures into a vertical teal `#18757E` central pillar representing the shared equivariant backbone, decorated internally with four neat parallel horizontal ribbons symbolizing scalar, polar vector, axial vector, and rank-2 tensor channels. From the central pillar, clean orthogonal routing lines branch rightward into three vertically stacked, color-coded stage columns inside subtle dashed `#C9CFD4` frames: a sage green `#4B987B` column for energy and long-range coupling modules (PES, electrostatics, dispersion, spin) with a curved muted-gold `#C9A227` feedback arc looping back to the central pillar; a warm coral `#D98262` column for mechanical and optical response modules (elasticity, static response, linear optics, excitons, nonlinear optics); and a muted purple `#7B6A9B` column for electronic band and electron-phonon modules. On the far right, arrows merge into a crisp navy `#153B50` vertical bar depicting the unified energy and derivative observables.
>
> Include only these exact quoted labels in clean sans-serif font, sentence case: "Atomic inputs", "Shared backbone", "Energy stage", "Response stage", "Quantum stage", "Feedback loop", "Unified observables".
>
> Style: flat modern scientific vector illustration suitable for Nature Physics, crisp uniform thin strokes, subtle light shading only on atomic spheres, generous white space, strict color palette `#153B50`, `#18757E`, `#4B987B`, `#D98262`, `#7B6A9B`, `#C9A227`, `#F2F6F8`, pure `#FFFFFF` background.
>
> Prohibitions: no figure title, no panel letters, no equations, no Greek symbols, no numbers or units, no glowing effects or neon gradients, no 3D glossy plastic textures, no robots or brains, no extra words outside the quoted label list, and do not repeat any label.

### Text-Free Fallback Prompt

> Draw a 16:9 landscape scientific schematic at 2K resolution on a pure white `#FFFFFF` background with zero text anywhere in the image. Left column: four small isometric atomic motifs (molecule, 1D atomic chain, hexagonal 2D monolayer, 3D crystal cube) inside `#F2F6F8` rounded cards. Center-left: one tall vertical `#18757E` rounded backbone column containing four horizontal channel bands (`#2C78A0` and `#18757E`). Center-right: three stacked module groups inside thin `#C9CFD4` dashed boxes—sage green `#4B987B` energy modules with a `#C9A227` curved feedback arrow returning to the backbone, warm coral `#D98262` optical and elastic response modules, and muted purple `#7B6A9B` quantum band and phonon modules. Far right: a vertical `#153B50` collector bar. Flat vector Nature-journal style, clean thin strokes, no text, no letters, no numbers, no glow, no gradients.

### Single-Change Edit Templates

- *If labels drift:* `Keep the exact layout and colors, remove all text outside the seven quoted labels, and render "Shared backbone" centered above the teal vertical column.`
- *If arrows look tangled:* `Simplify all connecting arrows into strictly orthogonal horizontal and vertical lines with rounded 90-degree corners and small crisp arrowheads.`

### Planned Caption

> **Architecture of the unified Socket-v6 E(3)-mu-GNN kernel.** Atomistic configurations spanning 0D molecules, 1D wires, 2D sheets, and 3D crystals are encoded by a single shared O(3)-equivariant backbone (`BackboneState`) with explicit parity-separated tensor channels. A declarative dependency graph (`SocketRegistry`) dispatches Stage 1 energy and long-range coupling sockets (with bounded FiLM feedback), Stage 2 elastic, static electromagnetic, optical, and electronic-band sockets, and Stage 3 electron-phonon sockets onto a single consistent Hamiltonian and derivative interface.

---

## CF-2: Universal Optical & Nonlinear Response Kernel (Dyson, BSE & SHG)

**Target file:** `docs/assets/proposal/optical-dyson-bse-shg-pipeline.png`

### Primary Prompt (Nano Banana Pro)

> Draw a 16:9 landscape scientific mechanism schematic at 2K resolution depicting a unified causal linear and nonlinear optical response pipeline for crystals and 2D materials.
>
> Layout four ordered horizontal bands flowing left to right on a pure white `#FFFFFF` background. On the left, a compact hexagonal crystal motif connects to a teal `#18757E` vertical card depicting an ordered energy-level ladder (conduction band above valence band with a clean vertical gap arrow) feeding a row of smooth damped wavelets representing causal continuum poles. From the causal pole bank, pathways split cleanly into three horizontal lanes in the center: (top lane, cyan `#2C78A0`) a bare susceptibility curve passing through a compact circular local-field screening node to produce a blue-shifted damped RPA spectrum; (middle lane, muted purple `#7B6A9B`) a bound electron-hole pair orbital icon feeding sharp sub-gap excitonic peaks in a BSE spectrum; (bottom lane, warm coral `#D98262`) two incoming wavy photon arrows combining inside a non-centrosymmetric triangular crystal unit to emit one doubled-frequency outgoing photon arrow, beside a small crossed-out symmetric crystal icon showing inversion cancellation. Along the bottom edge, a subtle muted-gold `#C9A227` horizontal envelope bar bounds total oscillator strength across all lanes. On the far right, the zero-frequency limit of the top lane connects down to a navy `#153B50` static polarizability and ionic closure block.
>
> Include only these exact quoted labels in crisp sans-serif font, sentence case: "Electronic prior", "Causal poles", "Local-field screening", "Exciton ladder", "Second harmonic", "Oscillator budget", "Static closure".
>
> Style: flat modern scientific vector illustration for Nature Photonics / Physical Review X, crisp uniform `#153B50` linework, subtle pale `#F2F6F8` lane panels, clean minimalist mini-spectra silhouettes with no axis ticks or numbers, palette `#153B50`, `#18757E`, `#2C78A0`, `#7B6A9B`, `#D98262`, `#C9A227`, pure `#FFFFFF` background.
>
> Prohibitions: no figure title, no panel letters, no equations, no Greek letters, no axis numbers or units, no glowing lasers or lens flares, no dark backgrounds, no extra text outside the quoted label list, and do not repeat any label.

### Text-Free Fallback Prompt

> Draw a 16:9 landscape scientific schematic at 2K resolution on a pure white `#FFFFFF` background with zero text anywhere in the image. Left: hexagonal crystal motif into a `#18757E` band-ladder icon and damped continuum wavelets. Center: three parallel horizontal lanes on `#F2F6F8` strips—top `#2C78A0` lane transforming a bare spectrum curve through a circular screening node into a blue-shifted curve; middle `#7B6A9B` lane with a bound electron-hole pair icon generating sharp pre-edge peaks; bottom `#D98262` lane showing two incoming red-orange waves entering an asymmetric triangle lattice and exiting as one higher-frequency wave alongside a dimmed crossed-out inversion-symmetric lattice. Bottom bar: a `#C9A227` horizontal budget rail. Right: a `#153B50` static closure block receiving the zero-frequency arrow. Flat clean vector style, no text, no letters, no numbers, no lens flares.

### Single-Change Edit Templates

- *If mini-spectra look cluttered:* `Replace every mini-spectrum with a single clean smooth colored curve over a simple L-shaped axis with zero tick marks and zero numbers.`
- *If photon waves look neon:* `Render the incoming and outgoing optical waves as thin flat uniform-width `#D98262` sinusoidal vector lines with small triangular arrowheads, without any glow.`

### Planned Caption

> **Unified optical and nonlinear response architecture (`UniversalOpticalKernel`).** A shared electronic prior and retarded continuum pole bank generate paired bare-IPA and Dyson local-field screened RPA spectra, excitonic BSE spectra, and second-harmonic generation (`SHG`) tensors with exact spatial inversion selection and static Kleinman symmetry. All channels share one all-electron oscillator budget and close consistently onto the static electronic and ionic polarizability at zero frequency.

---

## CF-3: Real-Space Band Hamiltonian, Collective Liouville Optics & Exact-AD EPC Supercell

**Target file:** `docs/assets/proposal/quantum-band-epc-supercell.png`

### Primary Prompt (Nano Banana Pro)

> Draw a 16:9 landscape scientific architecture diagram at 2K resolution showing how one equivariant real-space representation drives both electronic band structure with collective optics and exact-autodiff phonon electron-phonon coupling.
>
> Divide the pure white `#FFFFFF` canvas into a shared left input hub and two clean horizontal upper and lower tracks. On the far left, a vertical teal `#18757E` hub shows an atomic pair bond with angular lobe orbitals (s, p, d dumbbell and clover glyphs) oriented along the bond axis. The upper track (muted purple `#7B6A9B` and cyan `#2C78A0`) flows left to right across three neat rounded `#F2F6F8` cards: a block-structured real-space matrix grid (Hamiltonian and overlap blocks), a hexagonal Brillouin zone with a clean high-symmetry path showing smooth electronic dispersion curves, and a collective electron-hole transition matrix feeding a first-principles optical baseline. The lower track (sage green `#4B987B` and warm coral `#D98262`) flows left to right across three neat rounded `#F2F6F8` cards: a replicated 2x2 supercell atomic lattice with small displacement arrows, a symmetric dynamical Hessian matrix with propagating sinusoidal phonon dispersion branches, and a polar electron-phonon scattering diagram showing an electron trajectory deflected by a wavy phonon line with a muted-gold `#C9A227` metallic screening gate. On the far right, a crisp vertical `#153B50` bracket links the upper electronic states and lower lattice vibrations into a coupled scattering output node.
>
> Include only these exact quoted labels in crisp sans-serif font, sentence case: "Orbital pairs", "Real-space blocks", "Bloch bands", "Optical baseline", "Supercell lattice", "Phonon modes", "Polar coupling".
>
> Style: flat modern scientific vector illustration for Nature Computational Science, clean geometric orbital lobes, uniform thin `#153B50` outlines, generous spacing, palette `#153B50`, `#18757E`, `#2C78A0`, `#7B6A9B`, `#4B987B`, `#D98262`, `#C9A227`, `#F2F6F8`, pure `#FFFFFF` background.
>
> Prohibitions: no figure title, no panel letters, no mathematical equations, no bra-ket notation, no numbers or axis ticks, no Greek letters, no glowing spheres or gradients, no extra text outside the quoted label list, and do not repeat any label.

### Text-Free Fallback Prompt

> Draw a 16:9 landscape scientific schematic at 2K resolution on a pure white `#FFFFFF` background with zero text anywhere in the image. Far left: a `#18757E` vertical card showing a two-atom bond with geometric s, p, and d orbital lobes. Upper track (`#7B6A9B` / `#2C78A0`) across three `#F2F6F8` cards: a checkerboard matrix grid, a hexagonal Brillouin zone with smooth band dispersion curves, and a transition diagram feeding a clean optical curve. Lower track (`#4B987B` / `#D98262`) across three `#F2F6F8` cards: a tiled 2x2 supercell grid of atoms with displacement arrows, a symmetric matrix icon beside smooth phonon curves, and a scattering vertex where a straight arrow emits a wavy `#D98262` line gated by a small `#C9A227` switch. Right: vertical `#153B50` connector linking both tracks. Flat vector style, no text, no symbols, no numbers, no glow.

### Single-Change Edit Templates

- *If orbital lobes look too organic:* `Redraw the s, p, and d orbitals as crisp symmetric geometric vector lobes in solid #18757E and white-outlined #2C78A0 with clean thin borders.`
- *If tracks feel crowded:* `Increase the vertical white gap between the upper electronic track and the lower phonon track, and align all three cards in each row on an exact horizontal grid.`

### Planned Caption

> **Quantum electronic-band and electron-phonon coupling architecture.** Equivariant bond features construct real-space Hamiltonian and overlap blocks (`BandHamiltonianSocket`), which transform via Bloch summation into electronic bands and collective Liouville optical baselines (`BandOpticalBaselineSolver`). In parallel, conservative supercell differentiation (`ExactADSupercellEngine`) yields force constants and phonon eigenmodes that couple with electronic states through short-range deformation potentials and metal-gated polar Fröhlich interactions (`ElectronPhononSocket`).

---

## CF-4: Multi-Source 0D–3D Generalization & Physical Calibration Contract

**Target file:** `docs/assets/proposal/multisource-0d-3d-contract.png`

### Primary Prompt (Nano Banana Pro)

> Draw a 16:9 landscape scientific workflow diagram at 2K resolution illustrating how heterogeneous 0D–3D atomistic datasets from different electronic-structure codes are unified without leakage or bias into a generalizable physical training pipeline.
>
> Arrange four crisp left-to-right columns on a pure white `#FFFFFF` background. Column 1 (left) stacks four compact `#F2F6F8` data archive tiles in distinct accent borders (`#2C78A0`, `#4B987B`, `#D98262`, `#7B6A9B`) containing small icons of a molecule, a 1D ribbon, a 2D sheet, and a 3D bulk crystal, each accompanied by staggered horizontal energy-baseline markers showing mismatched reference zeros and sparse binary mask strips (filled and hollow squares). Column 2 (center-left) shows three stacked conditioning gates in teal `#18757E` and gold `#C9A227`: an alignment gate snapping the staggered baseline markers onto one clean horizontal level, an intensive charge-per-atom conditioning badge scaling identically for small and replicated cells, and a balanced sampler icon interleaving metallic and insulating classes equally. Column 3 (center-right) shows a mask-aware socket router directing only active observed channels into the unified `#153B50` physics kernel while bypassed missing channels stay muted light grey `#C9CFD4`. Column 4 (far right) splits cleanly into a solid sage-green `#4B987B` training calibration box that computes the classification threshold and passes a single one-way arrow downward to a locked navy `#153B50` held-out validation box, showing zero reverse leakage.
>
> Include only these exact quoted labels in crisp sans-serif font, sentence case: "Heterogeneous archives", "Reference alignment", "Charge conditioning", "Class balancing", "Mask-aware routing", "Train calibration", "Held-out evaluation".
>
> Style: flat modern scientific vector infographic for Nature Machine Intelligence, crisp geometric icons, clean thin `#153B50` borders, ample negative space, palette `#153B50`, `#18757E`, `#2C78A0`, `#4B987B`, `#D98262`, `#7B6A9B`, `#C9A227`, `#C9CFD4`, `#F2F6F8`, pure `#FFFFFF` background.
>
> Prohibitions: no figure title, no panel letters, no numbers, no percentages, no equations, no database cylinder clip art, no glossy gradients, no extra words outside the quoted label list, and do not repeat any label.

### Text-Free Fallback Prompt

> Draw a 16:9 landscape scientific workflow schematic at 2K resolution on a pure white `#FFFFFF` background with zero text anywhere in the image. Left column: four `#F2F6F8` cards with molecule, 1D wire, 2D sheet, and 3D crystal icons beside misaligned horizontal level bars and sparse dotted mask strips. Second column: three `#18757E`/`#C9A227` alignment and balancing gates snapping level bars into alignment and pairing two color-coded class streams equally. Third column: a clean switchboard routing colored active lines into a `#153B50` kernel block while inactive lines remain `#C9CFD4`. Right column: a `#4B987B` upper box sending one downward arrow to a locked `#153B50` lower box with a small one-way check mark. Flat vector style, no text, no numbers, no equations, no glow.

### Single-Change Edit Templates

- *If mask strips are unclear:* `Draw each mask strip as a neat horizontal row of five crisp small squares, alternating solid teal filled squares for observed labels and light grey outlined empty squares for unobserved labels.`
- *If the zero-leakage separation needs emphasis:* `Place a thin vertical dashed #C9CFD4 firewall line between the training calibration box and the held-out evaluation box, crossed only by a single one-way threshold arrow.`

### Planned Caption

> **Multi-source 0D–3D physical training and zero-leakage calibration contract.** Heterogeneous molecular and periodic archives with incompatible energy zeros, mixed charge states, and sparse response masks pass through hierarchical empirical-Bayes reference alignment, intensive per-atom charge conditioning, and class-balanced sampling. Mask-aware socket routing supervises only observed physical channels, while metal/insulator decision thresholds are calibrated strictly on training data before held-out validation.

---

## CF-5: Dual-Backend PyTorch Autograd & Apple Silicon MLX Metal GPU Bridge

**Target file:** `docs/assets/proposal/mlx-metal-dual-backend.png`

### Primary Prompt (Nano Banana Pro)

> Draw a 16:9 landscape systems-architecture diagram at 2K resolution illustrating a dual-backend execution engine running the same equivariant physics checkpoint on either PyTorch autograd or an Apple Silicon MLX Metal GPU bridge with verified numerical parity.
>
> Organize the pure white `#FFFFFF` canvas horizontally from left to right. On the far left, a single compact `#153B50` card holds a unified checkpoint emblem and a miniature socket-plan DAG icon. Two symmetric horizontal lanes branch cleanly from the left card into the center. The upper lane (warm coral `#D98262` outline on pale `#F2F6F8` fill) traces the reference PyTorch execution path through three clean horizontal blocks: dynamic graph dispatch, tensor autograd forward pass, and exact reverse-mode second-order differentiation on CPU or CUDA. The lower lane (teal `#18757E` outline on pale `#F2F6F8` fill) traces the Apple Silicon MLX Metal GPU path through four tight blocks: zero-copy unified-memory tensor bridge, custom Metal kernel & fused vectorization with strict precision guard (a small `#C9A227` shield icon), native MLX forward execution, and custom VJP pullback returning gradients to the PyTorch optimizer. On the far right, both lanes converge symmetrically onto a sage-green `#4B987B` parity verification badge containing an aligned balance/comparison icon linking forward observables and parameter gradients.
>
> Include only these exact quoted labels in crisp sans-serif font, sentence case: "Shared checkpoint", "PyTorch autograd", "Unified memory", "Metal kernels", "Precision guard", "VJP pullback", "Backend parity".
>
> Style: flat modern scientific systems diagram for Computer Physics Communications / Nature Computational Science, crisp rounded rectangles, uniform thin strokes, orthogonal arrows, palette `#153B50`, `#18757E`, `#2C78A0`, `#4B987B`, `#D98262`, `#C9A227`, `#F2F6F8`, pure `#FFFFFF` background.
>
> Prohibitions: no figure title, no panel letters, no brand logos (no Apple, PyTorch, or NVIDIA logos), no numbers or benchmark scores, no equations, no glowing chips or circuit-board clichés, no extra words outside the quoted label list, and do not repeat any label.

### Text-Free Fallback Prompt

> Draw a 16:9 landscape systems-architecture schematic at 2K resolution on a pure white `#FFFFFF` background with zero text anywhere in the image. Left: one `#153B50` checkpoint card with a tiny 3-node graph icon. Center: two parallel symmetric horizontal pipelines on `#F2F6F8` strips—upper `#D98262` pipeline with three forward-and-reverse arrow blocks; lower `#18757E` pipeline with four blocks including a small `#C9A227` shield icon and a looping reverse gradient arrow returning leftward. Right: both lanes merge into a `#4B987B` verification node containing an equality-balance symbol. Flat crisp vector style, no brand logos, no text, no numbers, no glow.

### Single-Change Edit Templates

- *If brand logos accidentally appear:* `Remove all third-party logos and replace them with simple abstract geometric icons in solid #153B50 and #18757E.`
- *If the reverse pullback arrow is unclear:* `Show forward execution along solid left-to-right arrows and backward gradient pullback along clean dashed right-to-left arrows underneath each lane.`

### Planned Caption

> **Dual-backend PyTorch and Apple Silicon MLX Metal GPU execution bridge (`MLXEngine`).** One serialized checkpoint and declarative socket plan executes seamlessly through either reference PyTorch autograd (CPU/CUDA/MPS) or custom Metal-accelerated MLX kernels with disabled TF32 truncation on Apple Silicon NAX GPUs (`MLX_ENABLE_TF32=0`). A custom `torch.autograd.Function` bridge (`_MLXBridgeFunction`) returns exact MLX vector-Jacobian products to PyTorch optimizers while maintaining verified forward and second-order gradient parity across all physics sockets.
