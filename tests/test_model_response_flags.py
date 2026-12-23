"""Field conventions across material, workflow and checkpoint inputs."""
import copy
from runpy import run_path
from pathlib import Path

import numpy as np
import pytest
import torch

import E3_miu_GNN as kernel


@pytest.mark.parametrize("key", ["epc_sheet_dipoles", "deq_permanent_interactions"])
def test_response_flags(key):
    for disabled in (False, "false", 0):
        for values in ({key: disabled}, {"model": {key: disabled}},
                       {"model_config": {key: disabled}}, {"train_config": {key: disabled}},
                       {"values": {key: disabled}}, {"model": {key: disabled}, key: False},
                       {"sockets": {"epc_socket": {"controls": {key: disabled}}}},
                       {"train_config": {"model_config": {key: disabled}}, "values": {"r_max": 3.}},
                       {"train_config": {key: disabled}, "workflow": {"train_config_basis": "resolved"}}):
            initial = copy.deepcopy(values)
            cfg = kernel.train_config_from_dict(values)
            assert getattr(cfg.model, key) is False
            assert kernel._extract_gui_values_from_config(values)[key] is False
            assert values == initial
    with pytest.raises(ValueError, match=key):
        kernel.train_config_from_dict({"model": {key: False}, key: True})
    with pytest.raises(ValueError, match=key):
        kernel.train_config_from_dict({"model_config": {key: "false"}, "model": {key: True}})
    assert getattr(kernel.train_config_from_dict({}).model, key) is True
    cfg = kernel.train_config_from_dict({"train_config": {"model": {key: True}}, "values": {key: False}})
    assert getattr(cfg.model, key) is False


def test_sheet_field_checkpoint(tmp_path):
    """A pure normal Born tensor produces no longitudinal signal."""
    assert kernel._quantum_model_options({"epc_sheet_dipoles": "false"}) == {"epc_sheet_dipoles": False}
    assert kernel.ModelConfig(epc_sheet_dipoles="false").epc_sheet_dipoles is False
    suite = run_path(str(Path(__file__).with_name("test_kernel_regression.py")))
    with torch.random.fork_rng(devices=[]), kernel._temporary_default_dtype(torch.float64):
        torch.manual_seed(7)
        net, batch = suite["_epc_fixture"](2)
        normal = np.cross(*batch.cell.numpy().reshape(3, 3)[:2])
        normal /= np.linalg.norm(normal)
        z = np.outer(normal, normal)
        batch.epc_born_input = torch.tensor(np.stack((z, -z)))
        batch.epc_metal_input = torch.tensor(.0)
        batch.epc_screening_input = torch.eye(3)
        batch.epc_anchor = False
        path = tmp_path / "field.pt"

        def vertex(model):
            with torch.no_grad():
                return suite["_epc_check_forward"](model, batch)["g_long_bloch"].abs().max()

        net.save(path)
        restored = kernel.MixedGranularityE3GNN.load(path)
        assert restored.cfg.epc_sheet_dipoles and vertex(restored) > .1
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        ckpt["model_config"].pop("epc_sheet_dipoles")
        torch.save(ckpt, path)
        legacy = kernel.MixedGranularityE3GNN.load(path)
        assert not legacy.cfg.epc_sheet_dipoles and vertex(legacy) < 1.e-12
        legacy.save(path)
        assert not kernel.MixedGranularityE3GNN.load(path).cfg.epc_sheet_dipoles
