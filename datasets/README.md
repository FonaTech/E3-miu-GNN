# Atomic structures and observations in Neo Tiny

**Yufeng Zhan and Guohua Hu**

The [Neo Tiny collection](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) contains 5,780 structures and 394,755 atoms in 5,017 physical groups. Each group belongs to one partition. A single group can contain structures recorded under different applied fields.

## Source populations

| Source in `metadata/source` | Structures | Atoms | Training | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BEC/H2O` | 100 | 19,200 | 78 | 12 | 10 |
| `BEC/MAPbI3` | 261 | 25,056 | 212 | 27 | 22 |
| `BEC/dimer` | 150 | 900 | 120 | 19 | 11 |
| `DES15K` | 686 | 13,025 | 528 | 76 | 82 |
| `DeepSPIN-NiO` | 100 | 3,200 | 80 | 20 | 0 |
| `JARVIS-DFT-DFPT-v2025.09` | 112 | 2,469 | 92 | 6 | 14 |
| `MPtrj-static-recovered` | 938 | 36,330 | 711 | 120 | 107 |
| `MPtrj-v2022.9-magnetic` | 974 | 37,446 | 741 | 112 | 121 |
| `QM7-X` | 302 | 3,806 | 246 | 24 | 32 |
| `SCFNN/finite-field` | 674 | 129,408 | 537 | 67 | 70 |
| `SCFNN/zero-field` | 460 | 88,320 | 369 | 44 | 47 |
| `SPICE_dipeptides` | 549 | 24,189 | 446 | 53 | 50 |
| `TorsionNet500` | 474 | 11,406 | 379 | 47 | 48 |
| **All sources** | **5,780** | **394,755** | **4,539** | **627** | **614** |

*Table 1. Structure counts by source and partition.* Atom counts include every structure in the corresponding row. The [inventory calculation](../docs/REPRODUCIBILITY.md#physical-groups-in-neo-tiny) reads group identities and partition assignments from the structure records.

## Observations within a group

Water configurations from the self-consistent field neural network study share 127 group identifiers between the finite-field and zero-field collections. Assigning both measurements to one partition keeps the [change of dipole under an applied field](../docs/DATASETS.md#dipole-changes-in-periodic-water) within that partition.

The 100 nickel oxide configurations form five groups of twenty. Four groups contribute to training and one to validation. The 20 configurations in the validation group measure the effective spin field on a common family of atomic environments.

Born effective charges measure the change of dipole under an atomic displacement. The water, methylammonium lead iodide and dimer collections contribute 511 structures with these labels. The 112 additional structures from JARVIS carry stress and clamped-ion piezoelectric tensors as well. Together they account for all 623 structures with Born charges in Tiny.

The [dataset guide](../docs/DATASETS.md#source-families-and-physical-observations) identifies the physical quantities and units associated with each source. The [release notice](../NOTICE.md#dataset-boundary) lists the attribution and distribution terms. The [regression suite](../tests/test_kernel_regression.py) builds its own small structures for testing data flow.
