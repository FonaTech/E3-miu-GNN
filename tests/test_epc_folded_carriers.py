"""Phase, replication and sum rules for the screened displacement vertex."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as kernel


def _folded(q, repeats=1, *, quad=True, origin=None, normal=True, xp=torch):
    rng = np.random.default_rng(9017)
    base = np.array([[3.45, .35, 0.], [.20, 3.18, 0.], [.4, 3.2, 18.]])
    sites = np.array([[.33, .28, .65], [1.17, 1.82, -.28], [1.92, .23, -.18]])
    charges = rng.standard_normal((3, 3, 3))
    charges -= charges.mean(0)
    moments = rng.standard_normal((3, 3, 3, 3))*.17
    moments = (moments+moments.swapaxes(-1, -2))*.5
    axis = np.array([True, True, False])
    cell = np.diag([repeats, 1, 1])@base
    point = q*np.array([repeats, 1., 1.])
    grid = kernel._epc_wave_grid(cell, axis, .12)
    waves = kernel._epc_waves(cell, axis, point, .12, grid=grid)
    row = SimpleNamespace(dimension=2, measure=np.linalg.norm(np.cross(*cell[axis])),
                          masses=np.tile([3., 4., 7.], repeats), ewald=.12, radius=1.,
                          metal_gate=False, sheet_normal=np.array([0., 0., 1.]) if normal else None,
                          asr_radius=grid[-1], phase_origin=origin)
    positions = np.vstack([sites+i*base[0] for i in range(repeats)])

    def array(x):
        return torch.tensor(x, dtype=torch.float64) if xp is torch else xp.array(x, dtype=xp.float64)

    def value(x):
        t = kernel._mlx_numpy_of(x)
        return t[..., 0]+1j*t[..., 1]

    fields, vertex = kernel._epc_polar_fields(
        waves, array(positions), array(np.tile(charges, (repeats, 1, 1))),
        array(np.diag([4.2, 2.2, .07])), array(0.), row, xp, split_vertex=True,
        quadrupole=np.tile(moments, (repeats, 1, 1, 1)) if quad else None,
        gamma=bool(np.all(point == np.rint(point))))
    n = len(positions)
    overlap = array(np.stack((np.eye(n), np.zeros((n, n))), -1)[None])
    v, _ = kernel._epc_long_range(vertex, array(np.zeros((1, n, 3, 2))), overlap, overlap, xp,
                                   orthogonal=True)
    return value(kernel._epc_nonanalytic(fields, row.masses, xp)), value(v).reshape(n, 3*n)


@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("normal", [False, True])
def test_epc_repeated_sheet(quad, normal):
    """A Bloch displacement and the force it induces must fold with the same phase."""
    for q in (np.array([.088, -.017, 0.]), np.array([.28, 0., 0.]), np.zeros(3)):
        d, v = _folded(q, quad=quad, normal=normal)
        dm, vm = _folded(-q, quad=quad, normal=normal)
        np.testing.assert_allclose(dm, d.conj(), atol=2.e-12, rtol=1.e-12)
        np.testing.assert_allclose(vm, v.conj(), atol=2.e-12, rtol=1.e-12)
        for repeats in (2, 8):
            d2, v2 = _folded(q, repeats, quad=quad, normal=normal)
            phase = np.exp(2j*np.pi*q[0]*np.arange(repeats))
            action = np.kron(phase[:, None], np.eye(9))
            sites = np.kron(phase[:, None], np.eye(3))
            np.testing.assert_allclose(d2@action, action@d, atol=2.e-12, rtol=1.e-12)
            np.testing.assert_allclose(v2@action, sites@v, atol=2.e-12, rtol=1.e-12)


def test_epc_reference_site():
    for n in (1, 8):
        for q in (np.zeros(3), np.array([1.e-7, 0., 0.]), np.array([.088, -.017, 0.])):
            d, v = _folded(q, n)
            d0, v0 = _folded(q, n, origin=0)
            np.testing.assert_allclose(d0, d, atol=2.e-12)
            np.testing.assert_allclose(v0[0], v[0], atol=2.e-12)
            # At a common in-plane phase each column is affine in site height.
            z = np.tile([.65, -.28, -.18], n)
            slope = (v0[1] - v0[0]) / (z[1] - z[0])
            np.testing.assert_allclose(v0, v0[:1] + (z-z[0])[:, None]*slope, atol=2.e-12)
            if q[0]:
                assert np.linalg.norm(slope) > 1.e-9
            _, even = _folded(q, n, origin=0, normal=False)
            np.testing.assert_allclose(even, np.broadcast_to(even[:1], even.shape), atol=2.e-12)
            if not q.any():
                np.testing.assert_allclose(v@np.tile(np.eye(3), (3*n, 1)), 0., atol=2.e-12)


def test_epc_folded_mlx():
    if not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    with kernel.MLXEngine._Scope(kernel.mx.cpu):
        for q in (np.zeros(3), np.array([.088, -.017, 0.])):
            for a, b in zip(_folded(q, 8), _folded(q, 8, xp=kernel.mx)):
                np.testing.assert_allclose(a, b, atol=2.e-12, rtol=1.e-12)



@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("length", [5., 22.])
def test_epc_folded_window(dimension, length):
    """The tiled and scalar paths use the same anisotropic stencil and test site."""
    axes = np.arange(3) < dimension
    cell = np.array([[length, .4, 0.], [.8, 3.19, .03], [.04, .06, 3.81]])
    tensor = np.array([[1.37, .21, .02], [.21, 2.11, .22], [.02, .22, 1.67]])
    width, tensor = kernel._epc_range_parameters(cell, axes, .12, tensor)
    grid = kernel._epc_wave_grid(cell, axes, width)
    cfg = SimpleNamespace(epc_sheet_dipoles=True)
    measure = np.prod(np.linalg.svd(cell[axes], compute_uv=False))
    row = kernel._EPCRow(*([None]*8), dimension=dimension, measure=measure, masses=np.ones(2),
                          ewald=width, radius=1.07, metal_gate=False, asr_radius=grid[-1],
                          phase_origin=1, sheet_normal=kernel._epc_sheet_axis(cell, axes, cfg),
                          range_tensor=tensor)
    win = object.__new__(kernel.QuantumWindowEngine)
    win.cell, win.pbc, win.epc, win.xp, win.grid = cell, axes, row, torch, grid
    win.positions = torch.tensor([[.33, .28, .65], [1.17, 1.82, -.28]], dtype=torch.float64)
    win.alpha = torch.eye(3, dtype=torch.float64)
    win.born = torch.stack((win.alpha, -win.alpha))
    win.metal, win.q_tf = win.alpha.new_zeros(()), 1.
    q = np.array([.63, .25, -.3])*axes
    points = np.array([q, -q, q+[1., 0., 0.], np.zeros(3), [.5, 0., 0.], q*1.e-5])
    packed = kernel._epc_window_fields(win, points)
    for i, point in enumerate(points):
        direct = win._fields(point, split_vertex=True)
        for section, expected in zip(packed, direct):
            if expected is None:
                assert not section[2][i].count_nonzero()
                continue
            n = len(expected[2])
            for batch, ref in zip(section, expected):
                torch.testing.assert_close(batch[i, :n], ref, atol=2.e-12, rtol=1.e-12)
            assert not section[2][i, n:].count_nonzero()
        torch.testing.assert_close(packed[0][1][i], packed[1][1][i])


def test_carrier_same_wave_and_gradient():
    """A nonzero sum of quadrupoles must not be mistaken for rigid motion."""
    waves = np.array([[.015, 0., 0.], [.11, 0., 0.], [-.08, 0., 0.], [.84, 0., 0.]])
    sites = torch.tensor([-.23, 1.61, 2.11], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([.6, .2, -.8], dtype=sites.dtype)
    moment = torch.tensor([2., -.3, -.12], dtype=sites.dtype)
    q = torch.tensor(waves[:, 0], dtype=sites.dtype)
    r = .34

    def source(x):
        p = torch.exp(1j*q[:, None]*x[None, :])
        s = p.conj()*(q[:, None]*z-.5j*q[:, None]**2*moment)
        return p, s

    def project(x):
        p, s = source(x)
        charge = torch.view_as_real(s[..., None].expand(-1, -1, 3))
        y = kernel._epc_comoving_sources(charge, waves, torch.view_as_real(p), r, False, torch)
        return torch.view_as_complex(y.contiguous())[..., 0]

    p, s = (t.detach().numpy() for t in source(sites))
    ratio = np.abs(waves[:3, 0])/r
    weights = 1.-10.*ratio**3+15.*ratio**4-6.*ratio**5
    carriers = p[:3].T*np.sqrt(weights/3.)
    drive = s@carriers
    assert np.min(np.abs(drive.diagonal())) > 1.e-5
    scaled = ratio/(1.-ratio)
    t = np.minimum(1., scaled[None, :]/scaled[:, None])
    drive[:3] *= 1.-10.*t**3+15.*t**4-6.*t**5
    reference = s-drive@np.linalg.solve(np.diag(1.-weights)+carriers.conj().T@carriers,
                                         carriers.conj().T)
    np.testing.assert_allclose(project(sites).detach().numpy(), reference, atol=1.e-13, rtol=1.e-12)
    # The smallest wave vector is the macroscopic source. Preserve its
    # phase and both multipole coefficients in a large primitive cell.
    np.testing.assert_allclose(reference[0], s[0], rtol=0., atol=1.e-15)
    assert torch.autograd.gradcheck(project, sites, fast_mode=True)
    assert torch.autograd.gradgradcheck(project, sites, fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_carrier_low_precision(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    # Near-parallel carriers straddle Gamma. The tiny separation makes a
    # native single-precision Gram matrix lose the regularization.
    waves = np.array([[.0001, 0., 0.], [-.0001, 0., 0.], [.73, 0., 0.]])
    phase = torch.tensor(np.exp(1j*waves[:, :1]*np.array([-.2, .7, 1.4])), dtype=torch.complex64)
    phase = torch.view_as_real(phase).contiguous()
    source = torch.linspace(-.4, .7, 54, dtype=torch.float32).reshape(3, 3, 3, 2)

    def evaluate(a, p):
        result = kernel._epc_comoving_sources(a, waves, p, .35, False, torch)
        grad, = torch.autograd.grad(result.square().mean(), a)
        return result.detach().cpu(), grad.cpu()

    reference = evaluate(source.double().requires_grad_(), phase.double())
    actual = evaluate(source.to(device).requires_grad_(), phase.to(device))
    for x, y in zip(actual, reference):
        torch.testing.assert_close(x, y.float(), atol=3.e-6, rtol=3.e-6)



def test_sheet_mirror_and_quadrupole_trace():
    """Rotate the entire slab, including all three quadrupole axes."""
    axes = np.array([True, False, True])
    base = np.array([[23., .35, 0.], [1., 3.2, 18.], [.20, 3.18, .0]])
    sites = np.array([[.33, .28, .65], [1.17, 1.82, -.28], [1.92, .23, -.18]])
    rng = np.random.default_rng(104)
    born = rng.standard_normal((3, 3, 3))
    born -= born.mean(0)
    moments = rng.standard_normal((3, 3, 3, 3))
    moments = .5*(moments+moments.swapaxes(-1, -2))
    screen = np.diag([4.2, 2.2, .07])
    q = np.array([.078, 0., -.017])

    def evaluate(r, tensor, reflected=False):
        cell, point = base@r.T, q
        if reflected:
            cell, point = cell[::-1], point[::-1]
        grid = kernel._epc_wave_grid(cell, axes, .12)
        waves = kernel._epc_waves(cell, axes, point, .12, grid=grid)
        area = np.linalg.norm(np.cross(*cell[axes]))
        row = SimpleNamespace(dimension=2, measure=area, ewald=.12, radius=1., metal_gate=False,
                              sheet_normal=kernel._epc_sheet_axis(cell, axes, SimpleNamespace()),
                              asr_radius=grid[-1])
        fields = kernel._epc_polar_fields(waves, torch.tensor(sites@r.T+np.array([3., -12., 6.])),
            torch.tensor(r@born@r.T), torch.tensor(r@screen@r.T), torch.tensor(0.), row, torch,
            quadrupole=np.einsum("ia,jb,kc,nabc->nijk", r, r, r, tensor))
        d = kernel._epc_nonanalytic(fields, np.ones(3), torch)
        eye = torch.view_as_real(torch.eye(3, dtype=torch.complex128)[None])
        v, _ = kernel._epc_long_range(fields, eye.new_zeros((1, 3, 3, 2)), eye, eye, torch, orthogonal=True)
        return (torch.view_as_complex(d.contiguous()).numpy(),
                torch.view_as_complex(v.contiguous()).numpy())

    d, v = evaluate(np.eye(3), moments)
    trace = rng.normal(size=(3, 3, 1, 1))*np.eye(3)
    for sign in (1., -1.):
        r = sign*np.linalg.qr(rng.standard_normal((3, 3)))[0]
        for flip in (True, False):
            d1, v1 = evaluate(r, moments+trace, reflected=flip)
            block = np.kron(np.eye(3), r)
            np.testing.assert_allclose(d1, block@d@block.T, rtol=1.e-12, atol=2.e-12)
            np.testing.assert_allclose(v1, v@r.T, rtol=1.e-12, atol=2.e-12)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_folded_long_wave_limit(dimension):
    """The microscopic average is smooth. The macroscopic row has the bare slope."""
    cell = np.diag([22., 3.5, 3.8])
    axes = np.arange(3) < dimension
    grid = kernel._epc_wave_grid(cell, axes, .12)
    area = np.prod(np.diag(cell)[axes])
    row = SimpleNamespace(dimension=dimension, measure=area, ewald=.12, radius=1., metal_gate=False,
                          sheet_normal=kernel._epc_sheet_axis(cell, axes, SimpleNamespace()),
                          asr_radius=grid[-1])
    sites = torch.tensor([[.32, .6, .45], [1.3, .2, -.45]], dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64)
    born = torch.stack((eye, -eye))
    modes = np.vstack((np.eye(3), -np.eye(3)))/np.sqrt(2.)

    def evaluate(q):
        waves = kernel._epc_waves(cell, axes, np.array([q*22./(2.*np.pi), 0., 0.]), .12, grid=grid)
        assert np.count_nonzero(np.linalg.norm(waves, axis=1) < grid[-1]) >= 2
        fields = kernel._epc_polar_fields(waves, sites, born, 3.*eye, eye.new_zeros(()), row, torch,
                                          gamma=q == 0.)
        mat = kernel._epc_nonanalytic(fields, np.ones(2), torch)
        return modes.T@torch.view_as_complex(mat.contiguous()).numpy()@modes

    q = 1.e-6
    correction = (.5*(evaluate(q)+evaluate(-q))-evaluate(0.)).real
    prefactor = 2.*kernel.COULOMB_EV_ANGSTROM/area
    if dimension == 3:
        assert correction[0, 0] == pytest.approx(prefactor*4.*np.pi/3., rel=1.e-8)
    elif dimension == 2:
        assert correction[0, 0]/q == pytest.approx(prefactor*2.*np.pi, rel=3.e-5)
        assert correction[2, 2]/q == pytest.approx(-prefactor*2.*np.pi, rel=3.e-5)
    else:
        # Remove the smooth q² remainder by taking a logarithmic difference.
        twice = (.5*(evaluate(2.*q)+evaluate(-2.*q))-evaluate(0.)).real
        slope = (correction[0, 0]-.25*twice[0, 0])/(q*q*np.log(2.))
        assert slope == pytest.approx(2.*prefactor, rel=3.e-3)


@pytest.mark.parametrize("origin", [0, 1, 2])
@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_midplane_reference_preserves_odd_transition(origin, backend):
    if backend == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    xp = kernel.mx if backend == "mlx" else torch
    def arr(x):
        return (torch.tensor(x, dtype=torch.float64) if xp is torch else
                xp.array(np.asarray(x, dtype=np.float64), dtype=xp.float64))
    row = SimpleNamespace(dimension=2, measure=10., masses=np.ones(3), radius=1.,
                          ewald=.12, metal_gate=False, sheet_normal=np.eye(3)[2],
                          asr_radius=None, phase_origin=origin)
    waves = np.array([[.16, .08, 0.]])
    sites = np.array([[0., 0., 3.], [1., 1., 4.5], [1., 1., 1.5]])
    charges = np.zeros((3, 3, 3))
    charges[:, 2, 2] = [-2., 1., 1.]
    from contextlib import nullcontext
    with (kernel.MLXEngine._Scope(xp.cpu) if backend == "mlx" else nullcontext()):
        _, vertex = kernel._epc_polar_fields(waves, arr(sites), arr(charges), arr(np.eye(3)),
                                              arr(0.), row, xp, split_vertex=True)
        phase, source, scale = map(kernel._mlx_numpy_of, vertex)
    odd = phase[1, :, 0]+1j*phase[1, :, 1]
    expected = np.linalg.norm(waves)*(sites[:, 2]-3.)*np.exp(1j*waves[0]@sites[origin])
    np.testing.assert_allclose(odd, expected, atol=1.e-12)
    assert np.linalg.norm(source[1])*abs(scale[1]) > 0.
    # Diagonal in mirror parity vanishes, opposite-parity matrix element survives.
    assert abs(odd[1]+odd[2]) < 1.e-12 and abs(odd[1]-odd[2]) > .1
