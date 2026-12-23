"""Charge moments, spin derivatives and optical selection in standalone physics sockets."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as core


CELL = np.array([[4.2, .7, -.2], [.5, 4.7, .8], [-.3, .4, 5.1]])
POS = np.array([[.1, -.2, .3], [1.1, .3, -.25], [.3, .9, .5]])
Q = np.array([.7, -.1, -.3])
ZERO = np.zeros_like(POS)


@pytest.fixture(autouse=True)
def double_precision():
    with torch.random.fork_rng(devices=[]), core._temporary_default_dtype(torch.float64), core.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(237)
        yield


def sample(rank, origins=None, *, pos=POS, cell=CELL, q=Q):
    props = {"total_charge": float(q.sum()), "field": np.zeros(3)}
    if origins is not None:
        props["polarization_origins"] = origins
    config = core.Configuration(atomic_numbers=np.ones(len(q), dtype=int), positions=pos, cell=cell,
                                pbc=tuple(np.arange(3) < rank), properties=props, property_weights={})
    return core.AtomicData.from_config(config, z_table=core.AtomicNumberTable([1]), cutoff=2.5)


def inputs(*samples):
    batch = core._TGBatch.from_data_list(list(samples))
    batch.positions.requires_grad_(True)
    cfg = core.ModelConfig(num_channels=4, num_interactions=1, num_radial_basis=3, r_max=2.5,
                           enable_qeq=True, dtype="float64")
    backbone = core.FastEquivariantCoreO3(num_elements=1, cfg=cfg, hidden=4, num_layers=1, rbf_dim=3, r_max=2.5)
    state = backbone.forward_state(batch)
    context = core.SocketContext(cfg, batch.field, batch.total_charge)
    return state, batch, context


def moment(state, batch, context):
    return core.StaticEMSocket(hidden=4).energy(state, batch, context)["dipole"]


def test_mixed_periodic_ranks_and_position_derivative():
    # The open directions of a tilted sheet and a tilted wire are different.
    rows = [sample(d) for d in range(4)] + [sample(3, ZERO)]
    state, batch, context = inputs(*rows)
    context.cache["qeq_charges"] = torch.tensor(np.tile(Q, len(rows)))
    mu = moment(state, batch, context)
    axis = CELL[0] / np.linalg.norm(CELL[0])
    normal = np.cross(CELL[0], CELL[1])
    normal /= np.linalg.norm(normal)
    projectors = np.array([np.eye(3), np.eye(3) - np.outer(axis, axis),
                           np.outer(normal, normal), np.zeros((3, 3)), np.eye(3)])
    centered = Q - Q.mean()
    torch.testing.assert_close(mu, torch.tensor(projectors @ (centered @ POS)), atol=2.e-14, rtol=0.)
    probe = torch.tensor([.5, -.1, -.9])
    grad, = torch.autograd.grad((mu @ probe).sum(), batch.positions)
    expected = centered[None, :, None] * (projectors @ probe.numpy())[:, None, :]
    torch.testing.assert_close(grad, torch.tensor(expected.reshape(-1, 3)), atol=2.e-14, rtol=0.)


@pytest.mark.parametrize("total", [0., .6])
def test_common_translation_and_wrapping(total):
    origin = np.array([[.25, 0., 0.], [0., .5, 0.], [.25, 0., 0.]])
    shifts = np.array([[1, -1, 0], [0, 0, 0], [-1, 0, 0]])
    charges = np.array([.5, -.1, total - .4])
    state, batch, context = inputs(
        sample(2, origin, q=charges),
        sample(2, origin + shifts, q=charges, pos=POS + shifts @ CELL + [2., -.2, .4]),
        sample(2, origin + [.25, .125, 0.], q=charges),
    )
    context.cache["qeq_charges"] = torch.tensor(np.tile(charges, 3))
    expected = (charges - charges.mean()) @ (POS - origin @ CELL)
    torch.testing.assert_close(moment(state, batch, context), torch.tensor(np.tile(expected, (3, 1))),
                               atol=2.e-14, rtol=0.)


def test_charge_moment_per_repeat():
    cell = CELL.copy()
    cell[0] *= 2
    folded = np.repeat([[0., 0., 0.], [.5, 0., 0.]], len(Q), axis=0)
    state, batch, context = inputs(
        sample(1, ZERO),
        sample(1, folded, pos=np.vstack((POS, POS + CELL[0])), cell=cell, q=np.tile(Q, 2)),
    )
    context.cache["qeq_charges"] = torch.tensor(np.tile(Q, 3))
    expected = torch.tensor((Q - Q.mean()) @ POS)
    mu = moment(state, batch, context)
    torch.testing.assert_close(mu, torch.stack((expected, 2 * expected)), atol=2.e-14, rtol=0.)


def test_equilibrated_charge_moment_matches_field_work():
    state, batch, context = inputs(sample(0), sample(2), sample(3), sample(3, ZERO))
    context.field = torch.tensor([[.04, .02, -.03]] * state.num_graphs, requires_grad=True)
    context.cache.update(chi=torch.tensor([-.5, .2, .3] * state.num_graphs),
                         hardness=torch.full((state.num_nodes,), 4.))
    charge = core.ElectrostaticsQEqSocket(core.DifferentiableQEq(context.cfg), hidden=4)
    energy = charge.energy(state, batch, context)["energy"]
    derivative, = torch.autograd.grad(energy.sum(), context.field)
    # The numerical increment to the reduced charge Hessian is 1e-10 in double precision.
    torch.testing.assert_close(moment(state, batch, context), -derivative, atol=1.e-10, rtol=0.)


def test_spin_curvature_at_zero_bond_feature():
    state, batch, context = inputs(sample(0))
    batch.spins = torch.tensor([[.75, .5, -.1], [-.6, -.4, -.3], [.3, -.1, .7]])
    state.edge_v = torch.zeros_like(state.edge_v, requires_grad=True)
    layer = core.TimeReversalSpinHamiltonian(4, 3, 2.5, True)
    with torch.no_grad():
        layer.j_head[-1].weight.fill_(.5)
    socket = core.SpinHamiltonianSocket(layer)
    energy = socket.energy(state, batch, context)["energy"].sum()
    grad, = torch.autograd.grad(energy, state.edge_v, create_graph=True)
    curvature, = torch.autograd.grad(grad.sum(), state.edge_v)
    torch.testing.assert_close(grad, torch.zeros_like(grad))
    torch.testing.assert_close(curvature, torch.zeros_like(curvature))


def test_shg_group_projection_and_adjoint():
    # Inversion forbids every component. A mirror forbids an odd number of normal indices.
    identity = np.eye(3)
    rotations = [np.stack((identity, -identity)), np.stack((identity, np.diag([1., 1., -1.])))]
    groups = np.stack([core._electric_dipole_space(group.astype("<f8").tobytes()) for group in rotations])
    source = torch.linspace(.1, 1.3, 2 * 3 * 27 * 2).reshape(2, 3, 3, 3, 3, 2).requires_grad_()
    amplitudes = {"shg_spectrum": 1., "shg_observable_spectrum": .7, "target_shg_ipa": 1.8}
    projected = core._equilibrium_shg({k: w * source for k, w in amplitudes.items()}, groups, torch)
    axes = np.indices((3, 3, 3))
    mirror = torch.tensor(((axes == 2).sum(axis=0) % 2) == 0)
    keep = torch.stack((torch.zeros_like(mirror), mirror))[:, None, :, :, :, None]
    probe = torch.linspace(-.7, 1.1, source.numel()).reshape_as(source)
    for key, scale in amplitudes.items():
        actual = projected[key]
        assert actual[1, 0, 0, 0, 0, 0] > 0
        torch.testing.assert_close(actual, scale * source * keep)
        gradient, = torch.autograd.grad((actual * probe).sum(), source, retain_graph=True)
        torch.testing.assert_close(gradient, scale * probe * keep)


def test_standalone_shg_respects_certified_rows():
    # A nonzero response on both rows isolates the group selection in the socket.
    pos = np.array([[0., 0., 0.], [1., .2, -.3]])
    state, batch, context = inputs(*(sample(0, pos=pos, q=np.zeros(2)) for _ in range(2)))
    pose = core.FrozenOpticalTransitions.geometry(
        np.ones(2, dtype=int), pos, CELL, np.zeros(3, dtype=bool))
    certificate = core._EquilibriumSHG(pose, np.stack([np.eye(3), -np.eye(3)])).verify()
    batch.quantum_record = [SimpleNamespace(shg_symmetry=certificate), SimpleNamespace(shg_symmetry=None)]
    batch.shg_retarded_eta_ev = torch.tensor([.12, .12])
    context.cache["optics_grids"] = {"shg": torch.tensor([.5, 1.])}
    source = torch.ones((2, 2, 3, 3, 3, 2), requires_grad=True)

    class OpticalProbe:
        def shg_spectra(self, state, grid, batch):
            width = torch.as_tensor(core._shg_retarded_width(batch)).reshape(-1, 1, 1, 1, 1, 1)
            return {"shg_spectrum": source, "shg_observable_spectrum": source / (1. + width)}

    socket = core.NonlinearSHGSocket(OpticalProbe())
    output = socket.energy(state, batch, context)
    scale = torch.tensor([0., 1. / 1.12])[:, None, None, None, None, None]
    actual = output["shg_observable_spectrum"]
    torch.testing.assert_close(actual, scale * source)
    torch.testing.assert_close(output["shg_spectrum"], torch.cat((source[:1] * 0., source[1:])))
    gradient, = torch.autograd.grad(actual.sum(), source)
    torch.testing.assert_close(gradient, scale.expand_as(source))
