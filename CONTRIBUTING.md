# Contributing

Contributions are welcome when they preserve the physical and provenance
contracts of the project.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python tools/split_kernel.py --check
```

## Required checks

Before opening a pull request:

1. Run `pytest -q` and the deterministic `self-test` command.
2. Add focused tests for changed symmetry, solver, dataset, or checkpoint logic.
3. Edit the kernel in `E3_miu_GNN.py`. Run `python tools/split_kernel.py --write` to refresh the [source browser](kernel/README.md). The check compares its combined contents with the executable source.
4. Do not commit raw datasets, HDF5 corpora, checkpoints, VASP outputs, POTCAR
   files, local absolute paths, credentials, proxy settings, or generated
   training artifacts.
5. Do not synthesize missing physical labels. Extend the canonical HDF5 masks
   and provenance records when introducing a new target or source.
6. Document units, electronic-structure reference, grouping key, split policy,
   source checksum, license, and redistribution status for every new dataset.

## Scientific changes

A new energy term must document its Hamiltonian contribution and demonstrate
conservative forces when positions are differentiated. A new tensor or vector
output must include the relevant rotation, reflection, parity, or time-reversal
test. A new long-range solver must report convergence and stability residuals.

## Licensing

Submit original software and documentation under the [E3-miu-GNN Research and Non-Commercial License v1.0](LICENSE). Confirm that you hold the necessary rights and permissions. Contributors retain copyright in their work.

Preserve the attribution to Yufeng Zhan and Guohua Hu and identify the contributors to each change. Check the [release notice](NOTICE.md) before including any external code, data, or model weights.
