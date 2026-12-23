"""Charge-conserving curvature, smooth loading and electrostatic references."""
import math
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as core


@pytest.fixture(autouse=True)
def _precision():
    with torch.random.fork_rng(devices=[]), core._temporary_default_dtype(torch.float64):
        torch.random.default_generator.manual_seed(1531)
        yield


def _jet(fun, point):
    x = torch.tensor(point, requires_grad=True)
    y = fun(x)
    values = [y]
    for _ in range(3):
        y, = torch.autograd.grad(y, x, create_graph=True)
        values.append(y)
    return torch.stack(values).detach()


def _block(t, repeats, top=1117.):
    """Rotate a nearly degenerate lower pair against a stiff third mode."""
    low = -.1005 + .24*t + .002*t*t
    mid = -.1001 - .15*t + .008*t*t - .041*t**3
    high = top - .15*t + .018*t*t - .082*t**3
    lam = torch.stack([low, mid, high])
    angle = .43 + .186*t
    c, s, z = torch.cos(angle), torch.sin(angle), 0.*angle
    U = torch.stack([c, z, s, z, 1.+z, z, -s, z, c]).reshape(3, 3)
    A = U @ torch.diag(lam) @ U.T
    return lam, torch.block_diag(*[A]*repeats)


def _exact_moment(t, top):
    """Independent scalar log-trace formula on the analytic eigenvalues."""
    vals, _ = _block(t, 1, top)
    m = vals.mean()
    capacity, p = 2**24, 2**24
    radius = (capacity*(((vals-m)**2 + 1.e-8)**8).mean())**(1./16.)
    scale = radius + p*(1.e-8 + 2.e-3*.1)
    log_sum = torch.logsumexp(p*torch.log1p((m-vals)/scale), dim=0)
    return .1-m+scale*torch.expm1((math.log(capacity/len(vals))+log_sum)/p)


@pytest.mark.parametrize("top", [1.2, 1117.])
def test_third_derivatives_of_conservative_loading(top):
    reference = _jet(lambda t: _exact_moment(t, top), 0.)
    for copies in (1, 4):
        def load(t):
            eigenvalues, a = _block(t, copies, top)
            kept = torch.nn.functional.pad(a, (0, 2, 0, 2), value=-12.)
            mask = torch.arange(len(kept)) < len(a)
            shift = core._smooth_stability_shift(kept, mask, .1, torch)
            assert shift + eigenvalues.min() >= .1
            return shift
        torch.testing.assert_close(_jet(load, 0.), reference, atol=1.e-8, rtol=1.e-7)


@pytest.mark.parametrize("precision", [32, 64])
@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_power_bound_and_gaussian_ties(engine, precision):
    if engine == "mlx" and not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    xp = torch if engine == "torch" else core.mx
    scope = nullcontext() if xp is torch else core.MLXEngine._Scope(xp.cpu if precision == 64 else xp.gpu)
    with scope:
        dtype = getattr(xp, f"float{precision}")
        array = (lambda t: torch.as_tensor(t, dtype=dtype)) if xp is torch else lambda t: xp.array(t, dtype=dtype)
        mask = array([[1., 1., 1.], [1., 1., 0.], [0., 0., 0.], [1., 0., 0.]])
        spectra = array([[.8, 1., 1117.], [-.3, 1117., -9.], [-9.]*3, [1.]*3])
        diagonal = spectra[:, :, None]*xp.eye(3, dtype=dtype)
        shift = core._mlx_numpy_of(core._smooth_stability_shift(diagonal, mask, array([.1]*4), xp))
        assert shift[0] == 0. and .4 <= shift[1] < .42
        np.testing.assert_equal(shift[2:], 0.)

        def loading(t):
            h = array([[.2, .2, .2], [.04, .04, -1.], [-1.]*3, [.05, -1., -1.]])
            slope = array([1., -.5, .3])
            return core._gaussian_stability_shift(h+t*slope, mask, .1, xp).sum()

        t = array(0.)
        if xp is torch:
            t.requires_grad_()
            value = loading(t)
            first, = torch.autograd.grad(value, t, create_graph=True)
            second, = torch.autograd.grad(first, t)
        else:
            value = loading(t)
            first = xp.grad(loading)(t)
            second = xp.grad(xp.grad(loading))(t)
        values = [float(np.asarray(core._mlx_numpy_of(x))) for x in (value, first, second)]
        np.testing.assert_allclose(values, [.06+1.e-5*math.log(2**24), -.25, .75**2/1.e-5],
                                   rtol=3.e-5 if precision == 32 else 2.e-10)


def _cell(pos, cell, z, rank):
    return SimpleNamespace(positions=pos, cell=cell, pbc=torch.arange(3)<rank,
                           atomic_numbers=z, batch=torch.zeros(len(pos), dtype=torch.long))


def _solve(op, batch, chi, eta, charge):
    return op(batch=batch, chi=chi, hardness=eta, total_charge=chi.new_tensor([charge]),
              field=chi.new_zeros((1, 3)))


@pytest.mark.parametrize("rank,gaussian,hardness", [(2, True, .5), (2, False, 10.), (3, False, 10.)])
def test_stretched_periodic_supercell(rank, gaussian, hardness):
    """A long-wavelength Coulomb mode must leave a healthy lower edge intact."""
    op = core.DifferentiableQEq(core.ModelConfig(
        periodic_response="legacy", enable_pme=True, qeq_gaussian_pme=gaussian,
        qeq_pme_smearing=1., qeq_pme_lr_wavelength=1.4))
    def solve(n):
        p = torch.zeros(n, 3)
        p[:, 0] = torch.arange(n)*2.4
        p[:, 2] = torch.tensor([.12, -.12]).repeat(n//2)
        box = torch.diag(p.new_tensor([2.4*n, 3.4, 12.]))
        data = _cell(p, box, torch.tensor([29, 47]).repeat(n//2), rank)
        chi = p.new_tensor([.5, -.5]).repeat(n//2)
        result = _solve(op, data, chi, torch.full_like(chi, hardness), 0.)
        assert result["stability_shift"].item() == 0.
        assert result["residual"].item() < 1.e-9
        return (result["energy_local"] + result["energy_coulomb"])/n
    torch.testing.assert_close(solve(2), solve(64), rtol=0., atol=2.e-12)


def _charged(rank, mode, t, copies=1):
    cfg = core.ModelConfig(periodic_response=mode, enable_pme=True, qeq_gaussian_pme=True)
    cell = torch.tensor([[3.8, .35, .2], [-.3, 4.35, .15], [-.31, .1, 5.88]])
    xyz = torch.tensor([[.1, .2, .15], [1.38, .86, .52], [2.03, 1.93, -.27]])
    F = torch.eye(3)+t*torch.tensor([[.91, .1, .15], [.1, .08, -.16], [.15, -.16, .31]])
    pos = torch.cat([xyz+i*cell[0] for i in range(copies)]) @ F.T
    lattice = torch.diag(torch.tensor([float(copies), 1., 1.])) @ cell @ F.T
    b = _cell(pos, lattice, torch.tensor([6, 8, 14]).repeat(copies), rank)
    chi = pos.new_tensor([.4, -.17, -.31]).repeat(copies)
    eta = pos.new_tensor([.55, .61, .44]).repeat(copies)
    return b, chi, eta, cfg


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("mode", ["gaussian_open", "legacy"])
def test_charge_reference_at_fixed_total_charge(rank, mode):
    b, chi, eta, cfg = _charged(rank, mode, 0.)
    op = core.DifferentiableQEq(cfg)
    K = op._kernel(b.positions, b.cell, b.pbc, b.atomic_numbers)
    B = op._neutral_helmert_basis(len(chi), dtype=chi.dtype, device=chi.device)
    assert torch.linalg.eigvalsh(B.T@K@B).min() > 0.
    old = _solve(op, b, chi, eta, .35)
    c = -7.2
    op._kernel = lambda *args: K+c
    new = _solve(op, b, chi, eta, .35)
    assert old["stability_shift"].item() == new["stability_shift"].item() == 0.
    torch.testing.assert_close(old["charges"], new["charges"], atol=1.e-12, rtol=0.)
    torch.testing.assert_close(new["potential"] - old["potential"], torch.full_like(chi, .35*c))
    torch.testing.assert_close(new["energy_coulomb"] - old["energy_coulomb"], chi.new_tensor([.35**2*c/2.]))


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_open_charge_and_dipole_strain_derivatives_replicate(rank):
    def energy(t, copies):
        b, chi, eta, cfg = _charged(rank, "gaussian_open", t, copies)
        q = _solve(core.DifferentiableQEq(cfg), b, chi, eta, .35*copies)
        dipoles = chi.new_tensor([[.03, .01, .04], [-.03, .015, .085], [.01, -.03, .04]])
        pol = core.SelfConsistentPolarization(cfg)(
            batch=b, field=chi.new_zeros((1, 3)), charges=q["charges"],
            permanent_dipoles=dipoles.repeat(copies, 1), atomic_alpha=torch.eye(3)[None].repeat(len(chi), 1, 1))
        assert q["stability_shift"].item() == pol["stability_shift"].item() == 0.
        return (q["energy_local"] + q["energy_coulomb"] + pol["energy"]).sum()/copies
    unit = _jet(lambda t: energy(t, 1), 0.)
    twice = _jet(lambda t: energy(t, 2), 0.)
    torch.testing.assert_close(unit, twice, atol=1.e-10, rtol=1.e-9)


def test_ewald_rejects_zero_periodic_vector():
    b, chi, eta, cfg = _charged(1, "legacy", 0.)
    b.cell[0].zero_()
    with pytest.raises(ValueError, match="periodic Ewald axis"):
        _solve(core.DifferentiableQEq(cfg), b, chi, eta, .35)
