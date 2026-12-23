"""Charged wires at a fixed transverse electrostatic reference."""
import math
from contextlib import nullcontext

import numpy as np
import pytest
import torch

import E3_miu_GNN as core


def _geometry():
    axis = torch.tensor([4., .7, math.sqrt(4.1**2 - 4.**2 - .7**2)], dtype=torch.float64)
    return axis, axis.new_tensor([[.6, .3, .5], [2., .7, 1.8]]), axis.new_tensor([.47, -.12])


@pytest.mark.parametrize("gaussian", [True, False])
def test_charged_wire_strain_and_replication(gaussian):
    """A finite difference must include any dependence on the chosen split."""
    a, x, q = _geometry()
    n = a / a.norm()
    pbc = torch.tensor([True, False, False])
    op = core.DifferentiableQEq(core.ModelConfig(
        periodic_response="legacy", enable_pme=True, qeq_gaussian_pme=gaussian))

    def evaluate(strain, copies=1):
        image = a*(1.+strain)
        cell = torch.stack((copies*image, a.new_tensor([.1, 8., .1]), a.new_tensor([1., .2, 9.])))
        positions = torch.cat([x + strain*((x@n)[:, None]*n) + i*image for i in range(copies)])
        charge = q.repeat(copies)
        return .5*charge @ op._kernel(positions, cell, pbc) @ charge / copies

    t = a.new_zeros((), requires_grad=True)
    energy = evaluate(t)
    g, = torch.autograd.grad(energy, t, create_graph=True)
    h, = torch.autograd.grad(g, t)
    step = .0002
    plus, minus = evaluate(step), evaluate(-step)
    torch.testing.assert_close(energy, evaluate(t, 3), rtol=0., atol=2.e-12)
    torch.testing.assert_close(g, (plus-minus)/(2.*step), rtol=0., atol=8.e-8)
    torch.testing.assert_close(h, (plus+minus-2.*energy)/(step*step), rtol=0., atol=2.e-7)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_charged_wire_zero_mode(backend):
    """The split and the mixed-dimensional integral use a_ref = 1 Å²."""
    if backend == "mlx" and not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    a, x, _ = _geometry()
    base = torch.stack((a, torch.zeros_like(a), torch.zeros_like(a)))
    pbc = torch.tensor([True, False, False])
    reference = core._torch_open_green(x, base, pbc, None).numpy()
    xp = torch if backend == "torch" else core.mx
    with nullcontext() if backend == "torch" else core.MLXEngine._Scope(xp.cpu):
        asarray = torch.as_tensor if backend == "torch" else lambda t: xp.array(t.numpy(), dtype=xp.float64)
        positions, lattice, widths = asarray(x), asarray(a), asarray(a.new_full((2,), .8))
        for ratio in (.8, 1., 1.6):
            K = core._wire_ewald(positions, lattice, xp.sqrt(xp.sum(lattice*lattice)), 4.1,
                                 widths, xp, alpha_override=ratio*math.sqrt(math.pi)/4.1)
            np.testing.assert_allclose(core._mlx_numpy_of(K), reference, rtol=0., atol=2.e-10)
