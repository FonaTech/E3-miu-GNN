"""Limits of the dense electrostatic kernels in physical coordinates."""
import math

import numpy as np
import pytest
import torch

import E3_miu_GNN as core


def _point(sigma):
    return core.DifferentiableQEq(core.ModelConfig(
        enable_pme=True, periodic_response="legacy", qeq_gaussian_pme=False,
        qeq_pme_smearing=sigma, qeq_pme_lr_wavelength=1.2))


def _matrix(positions, cell, sigma):
    return _point(sigma)._kernel(positions, cell, torch.ones(3, dtype=torch.bool))


def _cscl_constant():
    """Integrate the alternating theta lattice independently of Ewald lists.

    The unit cell has two sublattices displaced by (1/2,1/2,1/2).
    Subtract the origin before the Gaussian integral of 1/r. At small
    t, Poisson summation leaves only odd sums of reciprocal indices.
    """
    nodes, weights = np.polynomial.legendre.leggauss(96)
    m = np.arange(-12., 13.)[None]
    x = (nodes[:, None] + 1.) / 2.
    small = np.pi / x
    s = np.exp(-small * m**2)
    low = ((s.sum(1)**3 - (s * (-1.)**m).sum(1)**3) / x[:, 0]**1.5 - 1.)
    high = (s.sum(1)**3 - 1. - np.exp(-small * (m + .5)**2).sum(1)**3)
    # Integrate the constant -1 analytically at t=0.
    integral = -2. + .5 * weights @ ((low + 1.) / x[:, 0]**.5 + high / x[:, 0]**1.5)
    return -math.sqrt(3.) / 2. * integral


@pytest.mark.parametrize("sigma", [.68, 1.1, 1.67])
def test_all_images_and_reciprocal_normalization(sigma):
    """A two-site CsCl cell includes all eight nearest unlike images."""
    a = 3.8
    cell = a * torch.eye(3, dtype=torch.float64)
    pos = cell.new_tensor([[0., 0., 0.], [.5, .5, .5]]) @ cell
    q = cell.new_tensor([1., -1.])
    kernel = _matrix(pos, cell, sigma)
    per_pair = .5 * q @ kernel @ q
    scaled = -per_pair * math.sqrt(3.) * a / (2. * core.COULOMB_EV_ANGSTROM)
    assert abs(float(scaled) - _cscl_constant()) < 2.e-11
    doubled = torch.cat((pos, pos + cell[0]))
    k2 = _matrix(doubled, cell * cell.new_tensor([[2.], [1.], [1.]]), sigma)
    torch.testing.assert_close(k2 @ q.repeat(2), (kernel @ q).repeat(2), rtol=1.e-11, atol=1.e-11)


def test_single_site_and_skew_cell():
    """A single ion plus background retains nonzero self images."""
    fcc = torch.tensor([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]], dtype=torch.float64) * 1.8
    one = fcc.new_zeros((1, 3))
    sigma1 = _matrix(one, fcc, .8)
    sigma2 = _matrix(one, fcc, 1.6)
    torch.testing.assert_close(sigma1, sigma2, rtol=1.e-11, atol=1.e-11)
    pos = fcc.new_tensor([[0., 0., 0.], [.83, .8, .2]]).requires_grad_()
    cell = fcc.requires_grad_()
    moved = pos + torch.stack((cell[0] - 2 * cell[1], cell[2]))
    d = torch.autograd.grad(_matrix(pos, cell, 1.1)[0, 1], (pos, cell), create_graph=True)
    dd = torch.autograd.grad(_matrix(moved, cell, .75)[0, 1], (pos, cell), create_graph=True)
    for expected, got in zip(d, dd):
        torch.testing.assert_close(expected, got, rtol=2.e-10, atol=2.e-10)
    assert torch.autograd.grad(d[0][0, 0], pos)[0].isfinite().all()


@pytest.mark.parametrize("lowest", [.8, -.35])
def test_spectral_loading_is_intensive_and_conservative(lowest):
    x = torch.tensor([[lowest, .024], [.024, 1.2]], dtype=torch.float64, requires_grad=True)

    def loading(a):
        a = .5 * (a + a.T)
        return core._smooth_stability_shift(a, torch.ones_like(a[0]), .05, torch)

    original = loading(x)
    for n in [2, 12, 96]:
        larger = loading(torch.block_diag(*([x] * n)))
        torch.testing.assert_close(larger, original, rtol=1.e-12, atol=1.e-12)
        grads = [torch.autograd.grad(z, x, retain_graph=True)[0] for z in (larger, original)]
        torch.testing.assert_close(*grads, rtol=1.e-11, atol=1.e-11)
    assert (original == 0.) if lowest > .05 else (original + torch.linalg.eigvalsh(x)[0] >= .05)
    assert torch.autograd.gradcheck(loading, x)
    assert torch.autograd.gradgradcheck(loading, x)


def test_active_space_excludes_padding_and_degenerate_modes_are_regular():
    eye = torch.eye(3, dtype=torch.float64)
    x = torch.stack([-.4 * eye, eye, eye]).requires_grad_()
    mask = eye.new_tensor([[1., 1., 1.], [0., 0., 0.], [1., 0., 0.]])
    result = core._smooth_stability_shift(x, mask, .05, torch)
    assert result[0] >= .45
    assert torch.equal(result[1:], torch.zeros_like(result[1:]))
    d = torch.autograd.grad(result.sum(), x, create_graph=True)[0]
    h = torch.autograd.grad(d[0, 0, 0], x)[0]
    assert h.isfinite().all()
    torch.testing.assert_close(d[0], -eye / 3.)
    assert torch.count_nonzero(d[1:]) == 0


@pytest.mark.parametrize("engine,precision", [("torch", 32), ("torch", 64), ("mlx", 32), ("mlx", 64)])
def test_thole_contact_limit(engine, precision):
    """Compare f3 and f5 to their independent integral forms over [0, x]."""
    from contextlib import nullcontext

    x = np.array([0., 1.e-12, 1.e-8, 1.e-5, .01, .12, .24, .25, .26, .5, 1., 15., 50.])
    t, w = np.polynomial.legendre.leggauss(64)
    nodes = x[:, None]*(t+1.)/2.
    reference = (x/2.*(np.exp(-nodes) @ w), x/2.*((nodes*np.exp(-nodes)) @ w))
    if engine == "mlx" and not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    xp = torch if engine == "torch" else core.mx
    dtype = getattr(xp, f"float{precision}")
    context = nullcontext() if xp is torch else core.MLXEngine._Scope(xp.cpu if precision == 64 else xp.gpu)
    with context:
        u = torch.tensor(x, dtype=dtype) if xp is torch else xp.array(x, dtype=dtype)
        result = core._thole_damping(u, xp)
        for y, exact in zip(result, reference):
            np.testing.assert_allclose(core._mlx_numpy_of(y), exact, atol=0.,
                                       rtol=6.e-6 if precision == 32 else 5.e-14)


def test_thole_contact_curvature():
    x = torch.tensor([0., 1.e-16, .1, .25, .75], dtype=torch.float64, requires_grad=True)
    f3, f5 = core._thole_damping(x, torch)
    for y, slope, curvature in ((f3, 1., -1.), (f5, x, 1.-x)):
        first, = torch.autograd.grad(y.sum(), x, create_graph=True, retain_graph=True)
        second, = torch.autograd.grad(first.sum(), x, retain_graph=True)
        torch.testing.assert_close(first, slope*torch.exp(-x), rtol=2e-14, atol=0.)
        torch.testing.assert_close(second, curvature*torch.exp(-x), rtol=2e-14, atol=0.)
