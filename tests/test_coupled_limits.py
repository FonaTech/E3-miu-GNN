"""Finite-field, magnetic and polar scattering limits in physical units."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as kernel


@pytest.fixture(autouse=True)
def _double_precision():
    with torch.random.fork_rng(devices=[]), kernel._temporary_default_dtype(torch.float64):
        torch.manual_seed(13)
        yield


def test_permanent_work_and_pair_force():
    """Two collinear permanent moments at a distance beyond Thole damping."""
    cfg = kernel.ModelConfig()
    assert cfg.qeq_molecular_hardness_min == 0.
    solver = kernel.SelfConsistentPolarization(cfg)
    x = torch.tensor(7., requires_grad=True)
    sites = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    frame = SimpleNamespace(positions=x*sites, batch=torch.zeros(2, dtype=torch.long),
                            cell=10.*torch.eye(3), pbc=torch.zeros(3, dtype=torch.bool))
    p, m, charge = .46, -.24, .32
    args = dict(atomic_alpha=.3*torch.eye(3).repeat(2, 1, 1), batch=frame,
                permanent_dipoles=torch.tensor([[p, 0., 0.], [m, 0., 0.]]),
                field=torch.zeros(1, 3), charges=torch.tensor([charge, -charge]))
    result = solver(**args)
    solver.permanent_interactions = False
    induction = solver(**args)
    work = result["energy"] - induction["energy"]
    analytic = -kernel.COULOMB_EV_ANGSTROM*(charge*(p+m)/x**2 + 2.*p*m/x**3)
    torch.testing.assert_close(work[0], analytic, atol=1.e-13, rtol=0.)
    torch.testing.assert_close(torch.autograd.grad(work, x)[0], torch.autograd.grad(analytic, x)[0],
                               atol=1.e-13, rtol=0.)


def test_interface_dmi_for_equivalent_sites_and_periodic_images():
    """A polar z environment and an x bond select a y-directed axial exchange."""
    layer = kernel.TimeReversalSpinHamiltonian(2, 3, 4., True)

    def evaluate(image, mirror=1., swap=False):
        n = 1 if image else 2
        positions = torch.tensor([[0., 0., 0.], [2., 0., 0.]])[:n]
        shifts = torch.tensor([[2., 0., 0.], [-2., 0., 0.]]) if image else None
        pairs = torch.tensor([[0, 1], [1, 0]]) % n
        if swap:
            positions = positions.flip(0)
        frame = SimpleNamespace(positions=positions, shifts=shifts,
                                batch=torch.zeros(n, dtype=torch.long), edge_index=pairs)
        spins = torch.tensor([[0., 0., 1.], [1., 0., 0.]])[:n]
        return layer(batch=frame, scalar_features=torch.ones(n, 2),
                     polar_features=torch.tensor([[[0., 0., 1.], [0., 0., 0.]]]).repeat(n, 1, 1)*mirror,
                     axial_features=torch.zeros(n, 2, 3), tensor_features=torch.zeros(n, 2, 5),
                     spins=spins.flip(0) if swap else spins)

    zero = evaluate(False)
    derivative = torch.autograd.grad(zero["energy"].sum(), layer.bond_dmi)[0]
    assert derivative[0] > 0.
    with torch.no_grad():
        layer.bond_dmi[0] = .15
    direct, shift, reverse = evaluate(False), evaluate(True), evaluate(False, swap=True)
    value = direct["DMIij"]
    torch.testing.assert_close(value, torch.tensor([[0., .30, 0.]])*layer.cutoff(torch.tensor(2.)))
    torch.testing.assert_close(shift["DMIij"], value)
    torch.testing.assert_close(reverse["DMIij"], -value)
    torch.testing.assert_close(reverse["energy"], direct["energy"])
    torch.testing.assert_close(evaluate(True, -1.)["DMIij"], -value)
    assert evaluate(True, 0.)["DMIij"].abs().max() == 0.
    assert shift["energy"].item() == 0.  # Uniform spin on periodic images.
    old = {k: v for k, v in layer.state_dict().items() if k != "bond_dmi"}
    layer.load_state_dict(old, strict=True)
    assert not bool(layer.bond_dmi.any())


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_epc_born_scale_and_window(engine):
    if engine == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    suite = kernel._load_regression_suite()
    model, batch = suite._epc_fixture(3)
    batch.epc_metal_input = torch.tensor(0.)
    batch.epc_screening_input = 1.6*torch.eye(3)
    batch._epc_no_born = True
    batch.epc_anchor = False
    with kernel.compute_engine_scope(engine):
        values = []
        for scale in (1., 2.7):
            model.cfg.field_scale = scale
            result = suite._epc_check_forward(model, batch)
            values.append(result)
            reference = result["born_neutral"].detach().cpu().numpy()
            assert abs(reference).max() > 1.e-4
            window = kernel.QuantumWindowEngine(model, batch, engine=engine, epc=True)
            np.testing.assert_allclose(kernel._mlx_numpy_of(window.born), reference, atol=2.e-10)
        torch.testing.assert_close(values[0]["bec"]*2.7, values[1]["bec"])
        for key in ("born_neutral", "g_mnnu_sq"):
            torch.testing.assert_close(values[0][key], values[1][key], rtol=1.e-8, atol=1.e-10)
        batch.epc_born_input = .8*torch.stack((torch.eye(3), -torch.eye(3)))
        result = suite._epc_check_forward(model, batch)
        torch.testing.assert_close(result["born_neutral"].squeeze(), batch.epc_born_input)


def _sheet(h, normal=1.):
    row = SimpleNamespace(dimension=2, measure=12., ewald=.12, radius=1., metal_gate=False,
                          masses=np.ones(2), sheet_normal=np.array([0., 0., normal]), screening=None)
    sites = torch.tensor([[0., 0., h], [0., 0., -h]])
    born = torch.zeros(2, 3, 3)
    born[:, 2, 2] = torch.tensor([1., -1.])
    return row, sites, born


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_odd_sheet_green_function(engine):
    """Nonanalytic ZO slope and site potential for two oppositely charged planes."""
    if engine == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    xp = torch if engine == "torch" else kernel.mx

    def convert(x):
        return x if xp is torch else xp.array(x.numpy(), dtype=xp.float64)

    with nullcontext() if xp is torch else kernel.MLXEngine._Scope(xp.cpu):
        for h, offset, q, normal in ((.7, 0., 1.e-5, 1.), (.7, 21., -.013, -1.), (0., 4., .002, 1.)):
            row, sites, born = _sheet(h, normal)
            sites[:, 2] += offset
            wave = np.array([[q, 0., 0.]])
            fields = kernel._epc_polar_fields(wave, convert(sites), convert(born), convert(torch.eye(3)),
                                              convert(torch.tensor(0.)), row, xp, carriers=0.)
            d = kernel._epc_nonanalytic(fields, row.masses, xp)
            rho = 2.*np.pi*kernel.COULOMB_EV_ANGSTROM/row.measure*abs(q)*np.exp(-q*q/(4.*row.ewald))
            v = np.array([0., 0., 1., 0., 0., -1.])
            expected = -rho*np.outer(v, v)
            np.testing.assert_allclose(kernel._mlx_numpy_of(d)[..., 0], expected, atol=2.e-12)
            assert abs(kernel._mlx_numpy_of(d)[..., 1]).max() < 1.e-14
            overlap = convert(torch.stack((torch.eye(2), torch.zeros(2, 2)), -1)[None])
            amplitude, _ = kernel._epc_long_range(fields, convert(torch.zeros(1, 2, 3, 2)),
                                                   overlap, overlap, xp, orthogonal=True)
            np.testing.assert_allclose(kernel._mlx_numpy_of(amplitude)[..., 0].reshape(2, 6),
                                       rho*h*np.outer([1., -1.], v), atol=2.e-12)
            offsets, operators = [], []
            ceiling = kernel._phonon_polar_ceiling(row, sites, born, wave, False,
                                                   operators=operators, offsets=offsets)
            assert ceiling == 0.
            assert offsets[0][0] == pytest.approx(expected.trace()*(1000.*kernel._PHONON_EV)**2/6.)
            np.testing.assert_allclose(offsets[0][1][..., 0].numpy(), expected, atol=2.e-12)


def _film_strain_case(phantom):
    torch.manual_seed(703)
    zt = kernel.AtomicNumberTable([8, 26])
    cfg = kernel.ModelConfig(num_channels=6, num_radial_basis=4, num_interactions=2, r_max=3.,
                             enable_spin=True, enable_qeq=True, enable_film=True,
                             coupling_iterations=2, dtype="float64")
    net = kernel.MixedGranularityE3GNN(z_table=zt, atomic_energies_1d=np.zeros(2), cfg=cfg)
    net.set_active_sockets(["pes_core", "electrostatics_qeq", "spin_hamiltonian"])
    net._response_phantom_active = phantom
    with torch.no_grad():
        for layer in net.ground.core.film_layers:
            layer.weight.normal_(std=.45)
        net.spin_layer.j_head[-1].weight.normal_(std=.15)
    spin = np.array([[0., 0., 1.], [.3, .2, -.8], [.0, .0, .0]])
    flipped = spin.copy()
    flipped[0] *= -1.

    def run(active, ref):
        config = kernel.Configuration(atomic_numbers=np.array([26, 26, 8]),
            positions=np.array([[0., 0., 0.], [1.8, .8, .1], [.3, 1.8, .6]]),
            pbc=(True,)*3, cell=6.1*np.eye(3),
            properties={"spins": active, "reference_spins": ref, "total_charge": 0.},
            property_weights={"spins": 1., "reference_spins": 1.})
        data = kernel.AtomicData.from_config(config, z_table=zt, cutoff=cfg.r_max)
        batch = kernel._TGBatch.from_data_list([data])
        return net(batch, training=True, compute_forces=False, compute_magnetoelastic=True,
                   compute_stress=True, compute_dipole=False, compute_bec=False,
                   compute_effective_field=False, compute_polarizability=False)
    return net, run, spin, flipped


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_magnetoelastic_two_complete_paths(engine):
    """The two strain derivatives coincide for identical spins, also during response training."""
    if engine == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")

    def derivatives(backend, phantom):
        with kernel.compute_engine_scope(backend):
            net, run, spin, ref = _film_strain_case(phantom)
            equal, changed, baseline = run(spin, spin), run(spin, ref), run(ref, ref)
            stress = changed["magnetoelastic_stress"]
            assert stress.abs().max().item() > 1.e-5
            assert equal["magnetoelastic_stress"].abs().max().item() < 2.e-14
            torch.testing.assert_close(stress, equal["stress"]-baseline["stress"], rtol=1.e-9, atol=1.e-13)
            signal = (changed["stress"] + stress).sum()
            grad, = torch.autograd.grad(signal, net.ground.core.film_layers[0].weight)
            return stress.detach(), grad

    full = derivatives("torch", False)
    active = derivatives(engine, True)
    for value, reference in zip(active, full):
        torch.testing.assert_close(value, reference, rtol=2.e-9, atol=2.e-12)
