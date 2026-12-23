"""Retarded optical response in the limits of zero damping, field and wave vector."""
from contextlib import nullcontext

import numpy as np
import pytest
import torch

import E3_miu_GNN as kernel


@pytest.fixture(params=["torch", "mlx"])
def arrays(request):
    if request.param == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    xp = torch if request.param == "torch" else kernel.mx
    with nullcontext() if xp is torch else kernel.MLXEngine._Scope(xp.cpu):
        yield xp, (lambda x: torch.as_tensor(x, dtype=torch.float64)
                   if xp is torch else xp.array(x, dtype=xp.float64))


def test_drude_pole_and_laurent_coefficient(arrays):
    xp, array = arrays
    w = np.array([0., 1.e-9, 1.e-4, .02, .08, .2, 3., -.02])
    gamma, weight = .17, 1.3
    for eta in (0., .031):
        r, i = kernel._retarded_drude(array(w), array([gamma]), array([weight]), eta)
        y = kernel._mlx_numpy_of(r)[0] + 1j*kernel._mlx_numpy_of(i)[0]
        idx = 0 if eta else 1
        z = w[idx:] + 1j*eta
        np.testing.assert_allclose(y[idx:], -weight/(z*(z+1j*gamma)), rtol=1.e-12, atol=1.e-12)
        if not eta:
            assert np.all(y.real < 0.)
            assert y[0] == pytest.approx(-weight/gamma**2)
            assert w[1]*y[1].imag == pytest.approx(weight/gamma)


def test_gap_support_bound_line_and_continuum(arrays):
    xp, array = arrays
    edge = array([1.8])
    binding = array([.6])
    width = array([[.03, .13, .24]])
    centers = array([[1.86, 2.16, 2.35]])
    dc = array([[.91, .83, .74]])
    residues = array(np.tile(np.eye(3), (1, 3, 1, 1)))
    grid = array([0., 1., 1.8, 2., 2.399999, 2.405, 2.8])
    (r, i), _, _ = kernel._exciton_channel(
        centers, width, dc, grid, edge, binding, array([0.]), residues, None, xp)
    np.testing.assert_allclose(kernel._mlx_numpy_of(r)[0, 0], kernel._mlx_numpy_of(dc)[0], atol=1.e-12)
    absorption = kernel._mlx_numpy_of(i)[0]
    assert absorption[:, 0].argmax() == 2
    np.testing.assert_array_equal(absorption[:5, 1:], 0.)
    assert (absorption[5:, 1:] > 0.).all()
    w = kernel._mlx_numpy_of(grid)
    line = .91*(1.8**2+.03**2)/(1.8**2 - (w+1j*.03)**2)
    np.testing.assert_allclose(absorption[:, 0], line.imag, atol=1.e-11)


def test_trk_budget_isotropic_saturation_and_anisotropy(arrays):
    xp, array = arrays
    M = np.stack([70.*np.eye(3), np.diag([1., 3., 100.]), np.diag([0., 90., 90.]),
                  np.eye(3), np.zeros((3, 3))])
    cap = np.array([10., 20., 4., 3., 0.])
    ratio = kernel._mlx_numpy_of(kernel._oscillator_factor(array(M), array(cap), xp))
    assert np.all(ratio >= 0.)
    assert np.all(ratio*np.linalg.eigvalsh(M)[:, -1] <= cap + 1.e-9)
    assert ratio[0]*70. == pytest.approx(cap[0], rel=1.e-8)
    assert ratio[3] == 1. and ratio[4] == 0.
    assert 89.8 < cap[2]/ratio[2] < 90.25


def test_budget_hessian_is_finite_at_equal_principal_moments():
    m = (10.*torch.eye(3, dtype=torch.float64)).requires_grad_()
    cap = torch.tensor([3.], dtype=torch.float64)
    g = torch.autograd.grad(kernel._oscillator_factor(m[None], cap, torch).sum(), m, create_graph=True)[0]
    h = torch.autograd.grad(g.sum(), m)[0]
    assert torch.isfinite(g).all() and torch.isfinite(h).all()
    assert g.trace().item() == pytest.approx(-.03, rel=2.e-8)



@pytest.mark.parametrize("omega,lower,upper", [
    (.0, .0625, .09), (.3125, .0625, .09), (-.3125, .0625, .09), (.3125, .04, .0625)
])
def test_broadened_endpoint_derivatives(arrays, omega, lower, upper):
    """At finite resolution both roots are analytic even on Re(z²) = t."""
    xp, array = arrays
    eta = .1875
    x = array([omega, eta, lower, upper])

    def threshold(y, component):
        pair = kernel._retarded_threshold(y[0:1, None], y[1:2, None], y[2:3], y[3:4], xp)
        return pair[component].sum()

    if xp is torch:
        x.requires_grad_(True)
        slopes = [torch.autograd.grad(threshold(x, i), x)[0].numpy() for i in (0, 1)]
    else:
        slopes = [np.asarray(xp.grad(lambda y: threshold(y, i))(x)) for i in (0, 1)]

    # Independent quadrature of the derivative under the original integral.
    t, w = np.polynomial.legendre.leggauss(64)
    t, w = (1.+t)/2., w/2.
    z = complex(omega, eta)
    root = np.sqrt(z*z - ((1.-t)*lower + t*upper))
    root = np.where(root.imag < 0., -root, root)
    dz = w @ (z/root)
    exact = [dz, 1j*dz, w @ ((t-1.)/(2.*root)), w @ (-t/(2.*root))]
    np.testing.assert_allclose(slopes[0] + 1j*slopes[1], exact, rtol=1.e-11, atol=1.e-12)


def test_broadened_continuum_curvature():
    def signal(x):
        shape = lambda v: x.new_tensor([[v]])
        pair = kernel._causal_interband_kernel(
            shape(.38), shape(.09), shape(.91), x[:1], x[2:3], x.new_tensor([.13]),
            torch, sensor=x[1:2])
        return torch.stack(pair).reshape(-1)

    for omega in (.0, .3125, -.3125):
        p = torch.tensor([omega, .1875, .25], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(signal, p)
        assert torch.autograd.gradgradcheck(signal, p)


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_static_transport_rechecks_oscillator_strength(arrays, rank):
    xp, array = arrays
    eye = np.eye(3)[None]
    old = eye.copy()
    old[:, rank:, rank:] = 0.
    source = dict(alpha_static=array(old), ionic_polarizability_reduced=array(0.*eye),
                  optical_prior_egap=array([1.]), optical_prior_metal=array([0.]),
                  _closure_interband=array(old*4.), _closure_carrier=array(.5*eye),
                  _closure_capacity=array([5.]))
    def apply(amplitude):
        out = kernel._close_static(source, array(amplitude*eye), kernel.ALPHA_VOLUME_TO_EV_PER_FIELD2,
                                   1., array([1.]), array([0.]), None, xp)
        if xp is not torch:
            kernel._check_closure_slack(torch.from_numpy(np.array(out.pop("_closure_slack"))))
        assert not any(key.startswith("_closure") for key in out)
        np.testing.assert_allclose(np.asarray(out["alpha_static"]), amplitude*eye)
    apply(.5)
    with pytest.raises(ValueError, match="oscillator budget"):
        apply(2.)
