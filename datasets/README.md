# Atomic structures and observations in Neo Tiny

The same periodic water cell can yield several observations when the applied electric field changes. [Neo Tiny](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) keeps measurements of that cell together by assigning them to one physical group. Every group belongs to a single partition even when its observations come from different sources (Table 1).

[Archive and units](../docs/DATASETS.md#storage-and-units) · [Download and inventory](../docs/REPRODUCIBILITY.md#neo-tiny) · [Coverage of the eleven modules](../docs/DATASETS.md#direct-supervision-of-the-physical-modules) · [Source terms](../NOTICE.md#dataset-boundary)

## Source populations

**Table 1. Structures, atoms and distinct physical groups in Neo Tiny.** Source names reproduce `metadata/source` in the archive. The three partition columns count structures. Each row counts groups within its own source, and the final row counts each identifier once across all sources.

| Source | Structures | Atoms | Groups | Training | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BEC/H2O` | 100 | 19,200 | 100 | 78 | 12 | 10 |
| `BEC/MAPbI3` | 261 | 25,056 | 261 | 212 | 27 | 22 |
| `BEC/dimer` | 150 | 900 | 150 | 120 | 19 | 11 |
| `DES15K` | 686 | 13,025 | 612 | 528 | 76 | 82 |
| `DeepSPIN-NiO` | 100 | 3,200 | 5 | 80 | 20 | 0 |
| `JARVIS-DFT-DFPT-v2025.09` | 112 | 2,469 | 112 | 92 | 6 | 14 |
| `MPtrj-static-recovered` | 938 | 36,330 | 938 | 711 | 120 | 107 |
| `MPtrj-v2022.9-magnetic` | 974 | 37,446 | 974 | 741 | 112 | 121 |
| `QM7-X` | 302 | 3,806 | 177 | 246 | 24 | 32 |
| `SCFNN/finite-field` | 674 | 129,408 | 603 | 537 | 67 | 70 |
| `SCFNN/zero-field` | 460 | 88,320 | 460 | 369 | 44 | 47 |
| `SPICE_dipeptides` | 549 | 24,189 | 407 | 446 | 53 | 50 |
| `TorsionNet500` | 474 | 11,406 | 345 | 379 | 47 | 48 |
| **All sources** | **5,780** | **394,755** | **5,017** | **4,539** | **627** | **614** |

Summing the source rows gives 5,144 group memberships. The 127 water geometries that occur under both field conditions account for the difference between this sum and the 5,017 distinct groups. The [inventory calculation](../docs/REPRODUCIBILITY.md#physical-groups-in-neo-tiny) counts each atom once per configuration and checks the partition of every group.

## Observations within a group

**Electric polarization.** The [paired water calculation](../docs/DATASETS.md#dipole-changes-in-periodic-water) compares cell dipoles at the same nuclear coordinates and lattice vectors. With the atom order fixed, expressing both observations on a common polarization branch isolates the electronic response to the applied field.

**Magnetic order.** The 100 [nickel oxide configurations](../docs/DATASETS.md#atomic-and-magnetic-forces-in-nickel-oxide) form five groups of twenty, each carrying spin directions and effective fields. Neo Tiny assigns four groups to training and one to validation. The [spin torque experiment](../docs/BENCHMARKS.md#spin-and-lattice-motion-in-nickel-oxide) fits the first three blocks in the source sequence, selects a checkpoint on the fourth, and tests it on the fifth.

**Atomic displacements.** A Born effective charge relates a small change in the cell dipole to a displacement of one nucleus. The three `BEC/` sources contribute 511 structures with these tensors under [source-specific distribution terms](../NOTICE.md#dataset-boundary). Another 112 structures from JARVIS include stress and clamped-ion piezoelectricity alongside the Born charges. These joint observations connect [electric and mechanical responses](../docs/DATASETS.md#stress-and-electric-response-in-the-same-crystal) in the same crystals.

The [larger collections](../docs/DATASETS.md#observations-by-target) each include 39 additional methylammonium lead iodide cells with Born charge tensors. Their inclusion raises the number of labeled structures from 623 in Tiny to 662 in each larger collection.
