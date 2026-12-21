# Predictions with ASE and JSON

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

The examples evaluate [four copper atoms](cu4.xyz) at fixed positions. Both use the same checkpoint, an isolated cluster, zero net charge and zero applied field. Run them from the repository root after [installation](../README.md#installation-and-first-calculation).

```bash
model="models/base model with E-MAE 0.1428eV_atoms.pt"
python3 -m e3mu inspect "$model" --output manifest.json
python3 coupling/ase_example.py "$model" coupling/cu4.xyz --device cpu
python3 -m e3mu run-task coupling/task_example.json --output prediction.json
```

The [Atomic Simulation Environment (ASE) example](ase_example.py) reports the total energy and the largest force magnitude. The [task file](task_example.json) returns the energy and all four Cartesian force vectors. Paths in a task file are relative to the working directory.

| Record | Contents |
| --- | --- |
| [Checkpoint manifest](model_manifest.schema.json) | Model configuration, element list, training metadata and inference mode |
| [Task request](task_request.schema.json) | Action, input paths and options |
| [Prediction](prediction_result.schema.json) | Atomic geometry, model mode, units, energy components and requested observables |

The native model obtains stress from the strain derivative of energy in a fully periodic cell of nonzero volume. The training weight `w_stress` records whether stress entered the loss. The SevenNet TorchScript export evaluates the ground-state energy and forces. See [tensor conventions](../docs/INTERFACES.md) for the full model.
