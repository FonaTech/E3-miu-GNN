"""The recorded training surface is shared by CLI, ASE, and phonon tools."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.io import read

import E3_miu_GNN as kernel
from e3mu.calculator import E3MUCalculator, recommended_model_mode


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("stem, metadata, mode", [
    ("base model with spaces", {}, "ground_only"),
    ("model-BASE-v2", {}, "ground_only"),
    ("pre_base.ema", {}, "ground_only"),
    ("database", {}, "full_coupled"),
    ("base v1", {"training_mode": "joint"}, "full_coupled"),
    ("joint", {"training_mode": "base"}, "ground_only"),
    ("base", {"loss_weights": {"w_bec": .2}}, "full_coupled"),
    ("base", {"training_mode": "base", "recommended_inference_mode": "full_coupled"}, "full_coupled"),
])
def test_surface_metadata_precedes_legacy_names(stem, metadata, mode):
    net = SimpleNamespace(checkpoint_path=stem + ".pt", checkpoint_metadata=metadata)
    assert kernel.checkpoint_model_mode(net)[0] == mode
    assert recommended_model_mode(net)[0] == mode


@pytest.mark.parametrize("label", ["0.1428", "0.43"])
def test_shipped_copper_checkpoints(label, tmp_path):
    model = ROOT / "models" / f"base model with E-MAE {label}eV_atoms.pt"
    path = ROOT / "coupling" / "cu4.xyz"
    atoms = read(path)
    with kernel._isolated_torch_runtime(), kernel.compute_engine_scope("torch"):
        torch.set_num_threads(2)
        atoms.calc = E3MUCalculator(model, device="cpu", log=lambda _: None)
        assert atoms.calc.model_mode == "ground_only"
        forces = atoms.get_forces()
        energy = atoms.get_potential_energy()
        atoms.calc = E3MUCalculator(model, device="cpu", model_mode="ground_only", log=lambda _: None)
        np.testing.assert_allclose(atoms.get_forces(), forces, atol=1.e-6)
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1.e-6)
        target = tmp_path / "cu.json"
        kernel.predict_structures(SimpleNamespace(
            structure=str(path), checkpoint=str(model), frame=0, cpu_threads=2,
            device="cpu", out=str(target), sample_id=None, charge=None,
            energy_reference=None, as_xy_slab=False, allow_unseen_elements=False,
            observable=["energy", "forces"]
        ))
    data = json.loads(target.read_text())
    assert data["metadata"]["inference_runtime"]["model_mode"] == "ground_only"
    assert set(data) == {"metadata", "energy", "forces"}
    np.testing.assert_allclose(data["forces"], forces, atol=4.e-6)
    np.testing.assert_allclose(data["energy"], [energy], atol=4.e-6)



@pytest.mark.parametrize("weight", ["w_rpa", "w_bse", "w_shg", "w_band_hamiltonian", "w_epc"])
def test_recorded_optical_or_quantum_labels_take_precedence(weight):
    model = SimpleNamespace(checkpoint_path="base potential.pt",
                            checkpoint_metadata={"loss_weights": {"w_dipole": 0., weight: 1.}})
    assert recommended_model_mode(model)[0] == "full_coupled"


def test_sevennet_explicit_output_is_atomic_and_distinct(tmp_path, monkeypatch):
    import shutil
    import e3mu
    from e3mu.cli import main
    source = tmp_path / "base potential.pt"
    target = tmp_path / "result" / "local.pt"
    other = tmp_path / "base potential_compat_sevennet.pt"
    other.write_bytes(b"existing export")
    shutil.copy2(ROOT / "models/base model with E-MAE 0.43eV_atoms.pt", source)
    before = source.read_bytes()
    result = e3mu.export_sevennet(source, output=target)
    assert result["scope"] == "ground_only" and result["output"] == str(target.resolve())
    torch.jit.load(str(target), map_location="cpu")
    assert other.read_bytes() == b"existing export"
    with pytest.raises(ValueError, match="distinct"):
        e3mu.export_sevennet(source, output=source)
    assert main(["export-sevennet", str(source), "--model-output", str(target), "--output", str(target)]) == 1
    assert main(["inspect", str(source), "--output", str(source)]) == 1
    assert source.read_bytes() == before
    previous = target.read_bytes()

    def failed_readback(*args, **kwargs):
        raise RuntimeError("Test failure during reload")
    monkeypatch.setattr(torch.jit, "load", failed_readback)
    with pytest.raises(RuntimeError, match="Test failure"):
        e3mu.export_sevennet(source, output=target)
    assert target.read_bytes() == previous


def test_write_json_preserves_neighboring_temporaries(tmp_path):
    from e3mu import write_json
    target = tmp_path / "report.json"
    other = tmp_path / "report.json.tmp"
    other.write_text("unrelated", encoding="utf-8")
    write_json(target, {"result": 1})
    with pytest.raises(ValueError):
        write_json(target, {"invalid": float("nan")})
    assert json.loads(target.read_text()) == {"result": 1}
    assert other.read_text() == "unrelated"


def test_calibration_ranks_exact_ties_on_integer_grid():
    def calibrate(target, score):
        records = [np.asarray([target, target, score], dtype=float)]
        return kernel._gap_validation_report(records, threshold=.43, calibrate=True)["gap_threshold"]
    # Both extreme assignments get one of two classes right. The closest
    # grid points to the center are equally far apart, so prefer the larger.
    assert calibrate([0., 1.], [.305, .695]) == .70
    assert calibrate([0., 1.], [.349, .738]) == .34
    assert calibrate([0., .18], [.349, .738]) == .74
    assert calibrate([0., .18], [.8, .2]) == .5
    assert calibrate([0., 0.], [.31, .75]) == .43


def test_legacy_module_and_bundle_preserve_polar_and_spin_conventions(tmp_path):
    with torch.random.fork_rng(devices=[]), kernel._temporary_default_dtype(torch.float64):
        torch.manual_seed(728)
        cfg = kernel.ModelConfig(num_channels=6, num_radial_basis=4, num_interactions=2,
                                 r_max=3., enable_spin=True, enable_dmi=True, enable_film=True,
                                 enable_qeq=True, enable_deq=True, dtype="float64")
        table = kernel.AtomicNumberTable([8, 26])
        model = kernel.MixedGranularityE3GNN(z_table=table, atomic_energies_1d=np.zeros(2), cfg=cfg)
        model.set_active_sockets(["pes_core", "electrostatics_qeq", "spin_hamiltonian"])
        path = tmp_path / "parameters.pt"
        model.save(path)
        bundle = torch.load(path, weights_only=True)
        for name in ("epc_sheet_dipoles", "deq_permanent_interactions"):
            bundle["model_config"].pop(name)
            delattr(model.cfg, name)
        bundle["state_dict"].pop("spin_layer.bond_dmi")
        if hasattr(bundle["state_dict"], "_metadata"):
            bundle["state_dict"]._metadata["spin_layer"]["version"] = 1
        torch.save(bundle, path)
        del model.spin_layer.bond_dmi
        del model.polarization_solver.permanent_interactions
        model.requires_grad_(False)
        obj = tmp_path / "older-module.pth"
        torch.save(model, obj)
        reader = kernel.MixedGranularityE3GNN.load
        with pytest.raises(ValueError, match="trusted legacy"):
            reader(obj)
        restored = reader(obj, allow_unsafe_legacy=True)
        assert not restored.spin_layer.bond_dmi.requires_grad
        converted = tmp_path / "converted.pt"
        restored.save(converted)
        reference = reader(path)
        config = kernel.Configuration(
            atomic_numbers=np.array([26, 26, 8]),
            positions=np.array([[0., 0., 0.], [1.8, .8, .1], [.3, 1.8, .6]]),
            pbc=(False,)*3, cell=9.*np.eye(3),
            properties={"spins": np.array([[0., 0., 1.], [.3, .2, -.8], [0., 0., 0.]]), "total_charge": 0.},
            property_weights={"spins": 1.})
        data = kernel.AtomicData.from_config(config, z_table=table, cutoff=cfg.r_max)
        batch = kernel._TGBatch.from_data_list([data])
        def predict(net):
            assert vars(net.cfg)["epc_sheet_dipoles"] is False
            assert vars(net.cfg)["deq_permanent_interactions"] is False
            assert not net.polarization_solver.permanent_interactions
            assert torch.count_nonzero(net.spin_layer.bond_dmi) == 0
            return net.eval()(batch.clone(), training=False, compute_forces=True,
                              compute_effective_field=True, compute_dipole=True)
        expected = predict(reference)
        for candidate in (restored, reader(converted)):
            out = predict(candidate)
            for field in ("energy", "forces", "dipole", "effective_field"):
                torch.testing.assert_close(out[field], expected[field], atol=1.e-11, rtol=1.e-10)


def test_legacy_sheet_has_only_in_plane_born_response(tmp_path):
    from test_kernel_regression import _epc_fixture, _epc_check_forward
    with torch.random.fork_rng(devices=[]), kernel._temporary_default_dtype(torch.float64):
        torch.manual_seed(7)
        net, batch = _epc_fixture(2)
        n = np.cross(*batch.cell.numpy().reshape(3, 3)[:2])
        normal = torch.tensor(n / np.linalg.norm(n))
        dipole = torch.outer(normal, normal)
        batch.epc_born_input = torch.stack([dipole, -dipole])
        batch.epc_metal_input = torch.tensor(0.)
        batch.epc_screening_input = torch.eye(3)
        batch.epc_anchor = False

        def amplitude(model):
            with torch.no_grad():
                return _epc_check_forward(model.eval(), batch)["g_long_bloch"].abs().max().item()
        assert amplitude(net) > 1.e-4
        file = tmp_path / "sheet.pth"
        torch.save(net, file)
        read_legacy = kernel.MixedGranularityE3GNN.load
        assert amplitude(read_legacy(file, allow_unsafe_legacy=True)) == pytest.approx(amplitude(net))
        del net.cfg.epc_sheet_dipoles
        torch.save(net, file)
        old = read_legacy(file, allow_unsafe_legacy=True)
        assert amplitude(old) < 1.e-12
        old.save(file)
        assert amplitude(read_legacy(file)) < 1.e-12
