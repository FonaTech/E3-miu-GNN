"""Charge-resolved molecular dispersion, including supervision of the atomic coefficients."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as k

pytestmark = pytest.mark.skipif(not k.HAS_TAD_DFTD4, reason="Molecular D4 is optional.")


@pytest.fixture()
def pair():
    with k._temporary_default_dtype(torch.float64):
        layer = k.D4DispersionLayer(k.ModelConfig(enable_d4=True, dtype="float64"), [6, 8])
        coords = torch.tensor([[.1, .2, .3], [.4, 1.39, .53]])
        frame = SimpleNamespace(positions=coords, cell=32.*torch.eye(3), pbc=torch.zeros((1, 3), dtype=torch.bool),
                                atomic_numbers=torch.tensor([6, 8]), num_graphs=1, batch=torch.zeros(2, dtype=torch.long))
        yield layer, frame, torch.tensor([.12, -.12])


def test_dispersion_uses_the_same_charges_as_the_pair_energy(pair):
    layer, frame, charges = pair
    out = layer(batch=frame, charges=charges)
    energy = k.tad_dftd4.dftd4(frame.atomic_numbers, frame.positions / layer.BOHR_TO_ANGSTROM,
                              charges.sum(), layer.params, q=charges).sum() * layer.HARTREE_TO_EV
    torch.testing.assert_close(energy, out["energy"][0], atol=2.e-12, rtol=0.)
    frame.pbc[:] = True
    periodic = layer(batch=frame, charges=charges)
    for key in ("energy", "atomic_c6", "atomic_polarizability"):
        torch.testing.assert_close(out[key], periodic[key], atol=1.e-10, rtol=1.e-11)
    frame.pbc[:] = False
    x = torch.tensor(1., requires_grad=True)
    for key in ("atomic_c6", "atomic_polarizability"):
        observable = lambda t: layer(batch=frame, charges=charges*t)[key][0]
        slope, = torch.autograd.grad(observable(x), x)
        h = 1.e-5
        assert abs(slope) > 1.e-3
        torch.testing.assert_close(slope, (observable(1.+h)-observable(1.-h))/(2*h), rtol=1.e-7, atol=1.e-8)


def test_unavailable_dispersion_properties_are_not_observed_zeros(pair, monkeypatch):
    layer, frame, charges = pair

    def missing_site_data(*args, **kwargs):
        raise ValueError("No polarizability for the reference state.")

    monkeypatch.setattr(k.tad_dftd4.D4Model, "get_polarizabilities", missing_site_data)
    with pytest.raises(RuntimeError, match="atomic C6 and polarizability for graph 0"):
        layer(batch=frame, charges=charges)


@pytest.mark.parametrize("width", [64, 32])
def test_mlx_molecular_site_derivatives(pair, width):
    if not k._mlx_is_available():
        pytest.skip("MLX unavailable")
    layer, frame, charges = pair
    mx = k.mx
    X = SimpleNamespace(n_atoms=2, n_graphs=1, graph_any_pbc=[False], batch_np=frame.batch.numpy(),
                        atomic_numbers_np=frame.atomic_numbers.numpy())
    bridge = k._MLXD4Bridge(layer, None)
    x = torch.tensor(1., requires_grad=True)
    # Vary bond length and transfer charge together. Contract all outputs and
    # differentiate three times along this direction, as in field-curvature fitting.
    frame.positions = frame.positions * x
    out = layer(batch=frame, charges=charges*x, c6_scale=charges*x+1.)
    y = out["atomic_c6"][0] + .8*out["atomic_polarizability"][1] - 100.*out["energy"][0]
    with mx.stream(mx.cpu if width == 64 else mx.default_device()):
        ctx = SimpleNamespace(X=X, dtype=mx.float64 if width == 64 else mx.float32)
        p, q = [mx.array(t.detach().numpy(), dtype=ctx.dtype) for t in (frame.positions, charges)]
        def objective(t):
            ans = bridge(ctx, p*t, q*t, q*t + 1.)
            return ans["atomic_c6"][0] + .8*ans["atomic_polarizability"][1] - 100.*ans["energy"][0]

        t = mx.array(1., dtype=ctx.dtype)
        tol = 5.e-9 if width == 64 else 1.e-4
        for order in range(4):
            if order:
                objective = mx.grad(objective)
                y, = torch.autograd.grad(y, x, create_graph=True)
            np.testing.assert_allclose(objective(t).item(), y.item(), atol=tol, rtol=tol)
