# Neo Tiny data inventory

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

The Neo Tiny archive contains 5,575 structures. Its `metadata/source` column assigns 423 structures to the three Born effective charge collections listed below. The [redistribution terms](../NOTICE.md) exclude this mixed archive from the software distribution.

| Source label | Records |
| --- | ---: |
| `BEC/H2O` | 100 |
| `BEC/MAPbI3` | 189 |
| `BEC/dimer` | 134 |

The original `neo_tiny_l1_l2_l3.h5` file has SHA-256 digest `8dc49941a4114618233b396f00629fc49a3198813711c71c7655273bd2591667`. This digest identifies the inspected file and distinguishes it from the external tiers in the [dataset guide](../docs/DATASETS.md).

The [regression tests](../tests/test_kernel_regression.py) create temporary examples for the data pipeline. They run without this archive.
