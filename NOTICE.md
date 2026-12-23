# Licensing and Release Notice

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

Copyright (c) 2026 Yufeng Zhan (Fona). Existing third-party and contributor
copyright notices continue to apply. Author attribution does not assign
copyright or establish ownership of another person's contribution.

## Current license and scope

The [E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE) governs the project's original code and documentation. Its identifier is `LicenseRef-E3-miu-GNN-Research-NonCommercial-1.0`. The grant covers qualifying noncommercial research, teaching, study, evaluation, modification, and redistribution.

Distribute the license and this notice with the software. Preserve the attribution to **Yufeng Zhan and Guohua Hu**, copyright notices, and applicable third-party notices. Section 4 requires modified distributions to identify the changes, provide the corresponding source, and carry the same license.

## Commercial authorization

Commercial use requires prior written authorization from the relevant rightsholders. Section 1 covers corporate research, commercial model training, paid services, and software sales. Contact the maintainers through the [repository](https://github.com/FonaTech/E3-miu-GNN) or a [licensing inquiry](https://github.com/FonaTech/E3-miu-GNN/issues). Describe the intended use, parties, version, hosting arrangement, and external dependencies. Share confidential details privately.

## Dataset boundary

The Neo corpus is an aggregate of independently licensed sources. Its public
metadata must use `license: other`, and every upstream license and attribution
continues to apply. In particular:

- MPtrj is distributed under MIT terms.
- JARVIS-DFT, QM7-X, SO3LR, and SCFNN data are distributed under CC BY 4.0.
- The identifiable DeepSPIN component is subject to GPL-3.0 conditions.
- The transformed `BEC/H2O`, `BEC/MAPbI3`, and `BEC/dimer` records remain
  blocked from public redistribution until archive-level rights are confirmed.

The [source ledger](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/LICENSES_AND_ATTRIBUTION.md) gives the attribution and distribution conditions for each collection. The [dataset guide](docs/DATASETS.md) describes the corresponding physical quantities.

## Data, checkpoints, and output files

The [dataset inventory](datasets/README.md) records the Neo Tiny source counts.
The [models](models/) directory contains checkpoints and numerical results.
Raw source archives, HDF5 corpora, checkpoints, VASP outputs, POTCAR files and
other external material retain their own applicable rights and notices.
The root software license grants no additional rights to these materials.

## Dependencies

Runtime libraries retain their respective licenses. [Riverbank distributes PyQt6](https://www.riverbankcomputing.com/software/pyqt/intro) under the GNU GPL v3 and a commercial license. A distribution incorporating PyQt6 requires terms compatible with both the library and the project. The project's noncommercial restriction precludes distribution of a combined work under the GNU GPL.
