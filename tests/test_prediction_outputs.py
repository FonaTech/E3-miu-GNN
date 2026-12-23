"""The tensor exporter and ASE use the checkpoint's active response and sheet readouts."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write

import E3_miu_GNN as kernel
import e3mu


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample(tmp_path):
    with kernel._isolated_torch_runtime(), torch.random.fork_rng(devices=[]), kernel.compute_engine_scope("torch"):
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        torch.random.default_generator.manual_seed(402)
        cfg = kernel.ModelConfig(num_channels=6, num_radial_basis=4, num_interactions=2,
                                 r_max=3.1, dtype="float64", optics_poles=4)
        model = kernel.MixedGranularityE3GNN(
            z_table=kernel.AtomicNumberTable([29]), atomic_energies_1d=[0.], cfg=cfg,
        ).eval()
        atoms = Atoms("Cu3", positions=[[0., 0., 2.], [1.5, .05, 2.1], [.23, 1.45, 3.5]],
                      cell=[4., 5., 10.], pbc=[True, True, False])
        yield model, atoms, tmp_path / "model.pt"


def export(checkpoint, atoms, tmp_path, *observables, flags=()):
    source, destination = tmp_path / "sheet.extxyz", tmp_path / "tensors.npz"
    write(source, atoms)
    argv = ["predict", str(checkpoint), "--structure", str(source), "--device", "cpu",
            "--cpu-threads", "1", "--out", str(destination), *flags]
    for observable in observables:
        argv.extend(("--observable", observable))
    args = kernel._build_cli_parser().parse_args(argv)
    kernel.predict_structures(args)
    with np.load(destination, allow_pickle=False) as archive:
        results = {key: archive[key] for key in archive.files if key != "metadata_json"}
        return json.loads(archive["metadata_json"].item()), results


@pytest.mark.parametrize("mode", ["base", "response", "joint"])
def test_sheet_stress_matches_ase(sample, mode):
    model, atoms, checkpoint = sample
    model.set_active_sockets(["pes_core"])
    model.save(checkpoint, extra={"training_mode": mode})
    header, arrays = export(checkpoint, atoms, checkpoint.parent, "stress_sheet")
    expected = e3mu.predict(checkpoint, atoms, properties=["stress_sheet"], device="cpu")
    assert header["inference_runtime"]["model_mode"] == expected["model"]["mode"]
    assert set(arrays) == {"energy", "forces", "stress_sheet"}
    assert np.max(np.abs(arrays["stress_sheet"])) > 1.e-10
    np.testing.assert_allclose(arrays["stress_sheet"][0], expected["results"]["stress_sheet"], atol=1.e-10)
    atoms.pbc = True
    with pytest.raises(ValueError, match="two periodic axes"):
        export(checkpoint, atoms, checkpoint.parent, "stress_sheet")


@pytest.mark.parametrize("mode", ["response", "joint"])
def test_static_and_optical_export_names(sample, mode):
    model, atoms, checkpoint = sample
    model.set_active_sockets(["pes_core", "elastic_mechanics", "static_em", "linear_optics_rpa", "exciton_bse"])
    model.save(checkpoint, extra={"training_mode": mode})
    targets = ["electronic", "ionic", "relaxed", "exciton_binding", "stiffness_sheet", "binding_energy_areal"]
    header, arrays = export(checkpoint, atoms, checkpoint.parent, *targets, "bse", flags=("--points", "5"))
    assert set(header["optics"]["channels"]) == {"bse"}
    assert "shg_spectrum" not in arrays and "rpa_spectrum" not in arrays
    assert arrays["bse_spectrum"].shape == (1, 5, 3, 3, 2)
    keys = ["static_polarizability_reduced", "ionic_polarizability_reduced",
            "relaxed_polarizability_reduced", "optical_binding", "stiffness_sheet", "binding_energy_areal"]
    expected = e3mu.predict(checkpoint, atoms, properties=keys, device="cpu")["results"]
    for key in keys:
        np.testing.assert_allclose(arrays[key], expected[key], atol=1.e-10)
    np.testing.assert_allclose(arrays[keys[2]], arrays[keys[1]] + arrays[keys[0]], atol=1.e-10)
    np.testing.assert_array_equal(arrays["stiffness_sheet"], np.zeros((1, 3, 3)))
    assert np.isfinite(arrays["optical_binding"]).all()
    assert set(header["observables"]) == set(arrays)


def test_disconnected_readouts_are_rejected(sample):
    model, atoms, checkpoint = sample
    model.set_active_sockets(["pes_core"])
    model.save(checkpoint, extra={"training_mode": "joint"})
    header, arrays = export(checkpoint, atoms, checkpoint.parent, flags=("--points", "7"))
    assert header["optics"]["channels"] == {} and header["photon_energy_eV"] == []
    assert set(arrays) == {"energy", "forces"}
    for key, requirement in [("rpa", "linear_optics_rpa"), ("ipa", "learn_ipa_response"),
                             ("bse", "exciton_bse"), ("shg", "nonlinear_shg"),
                             ("electronic", "static_em"), ("ionic", "static_em"),
                             ("relaxed", "static_em"), ("exciton_binding", "exciton_bse"),
                             ("stiffness_sheet", "elastic_mechanics")]:
        with pytest.raises(ValueError, match=requirement):
            export(checkpoint, atoms, checkpoint.parent, key)
    model.set_active_sockets(["pes_core", "static_em"])
    model.save(checkpoint, extra={"training_mode": "response"})
    header, arrays = export(checkpoint, atoms, checkpoint.parent, "ionic")
    assert "ionic_polarizability_reduced" in arrays and "rpa_spectrum" not in arrays
    with pytest.raises(ValueError, match="exciton_bse"):
        export(checkpoint, atoms, checkpoint.parent, "exciton_binding")


@pytest.mark.parametrize("target,other", [("stiffness_sheet", "binding_energy_areal"),
                                          ("binding_energy_areal", "stiffness_sheet")])
def test_base_readout_survives_save_and_reload(sample, target, other):
    model, atoms, checkpoint = sample
    with torch.no_grad():
        model.socket_modules["elastic_mechanics"].kernel.scalar[-1].bias.fill_(.4)
    model._ground_auxiliary_heads = True
    model._ground_auxiliary_outputs = frozenset([target])
    model.save(checkpoint, extra={"training_mode": "base"})
    loaded = kernel.MixedGranularityE3GNN.load(checkpoint)
    assert loaded.ground_auxiliary_outputs() == {target}
    header, arrays = export(checkpoint, atoms, checkpoint.parent, target, "stress_sheet")
    expected = e3mu.predict(model, atoms, device="cpu", model_mode="ground_only", properties=[target])
    actual = e3mu.predict(loaded, atoms, device="cpu", properties=[target])
    assert header["inference_runtime"]["model_mode"] == "ground_only"
    np.testing.assert_allclose(arrays[target], expected["results"][target], atol=1.e-10)
    np.testing.assert_allclose(arrays[target], actual["results"][target], atol=1.e-10)
    assert np.max(np.abs(arrays[target])) > 1.e-10
    with pytest.raises(ValueError, match=other):
        export(checkpoint, atoms, checkpoint.parent, other)
    with pytest.raises(ValueError, match=other):
        e3mu.predict(loaded, atoms, properties=[other], device="cpu")
    with pytest.raises(ValueError, match="full_coupled"):
        export(checkpoint, atoms, checkpoint.parent, "electronic")


def test_legacy_base_sheet(sample):
    _, atoms, path = sample
    checkpoint = ROOT / "models" / "base model with E-MAE 0.43eV_atoms.pt"
    header, arrays = export(checkpoint, atoms, path.parent, "stress_sheet")
    assert header["inference_runtime"]["model_mode"] == "ground_only"
    assert np.max(np.abs(arrays["stress_sheet"])) > 1.e-10
    with pytest.raises(ValueError, match="stiffness_sheet"):
        export(checkpoint, atoms, path.parent, "stiffness_sheet")
    with pytest.raises(ValueError, match="static_em"):
        export(checkpoint, atoms, path.parent, "ionic", flags=("--model-mode", "full_coupled"))
    header, arrays = export(checkpoint, atoms, path.parent, flags=("--model-mode", "full_coupled"))
    assert header["optics"]["channels"] == {}
    assert set(arrays) == {"energy", "forces"}



@pytest.mark.parametrize("label", ["0.1428", "0.43"])
def test_copy_of_legacy_base_preserves_inference_surface(tmp_path, label):
    old = ROOT / "models" / f"base model with E-MAE {label}eV_atoms.pt"
    copy = tmp_path / "renamed.pt"
    model = kernel.DualLayerFieldModel.load(old)
    model.save(copy)
    assert e3mu.inspect_checkpoint(copy)["inference"]["recommended_mode"] == "ground_only"


@pytest.mark.parametrize("mixed", [True, False])
def test_plain_copy_keeps_stage_but_new_training_takes_precedence(sample, mixed):
    model, _, checkpoint = sample
    if not mixed:
        model = kernel.DualLayerFieldModel(z_table=kernel.AtomicNumberTable([29]), atomic_energies_1d=[0.],
                                           cfg=model.cfg)
    model.save(checkpoint, extra={"training_mode": "base"})
    source = kernel.DualLayerFieldModel.load(checkpoint)
    target = checkpoint.with_name("renamed.pt")
    source.save(target, extra={"sample": "Cu"})
    loaded = kernel.DualLayerFieldModel.load(target)
    assert loaded.checkpoint_metadata["training_mode"] == "base"
    assert loaded.checkpoint_metadata["sample"] == "Cu"
    assert kernel.checkpoint_model_mode(loaded)[0] == "ground_only"
    source.save(target, extra={"training_mode": "response"})
    assert kernel.checkpoint_model_mode(kernel.DualLayerFieldModel.load(target))[0] == "full_coupled"
