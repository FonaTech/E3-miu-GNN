"""Check the E(3) transformation laws of the shared features and coupled energy."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import E3_miu_GNN as kernel


@pytest.fixture
def fp64():
    """Build the Cartesian bases in double precision and preserve the caller's state."""
    dtype = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_default_dtype(torch.float64)
            torch.random.default_generator.manual_seed(37)
            yield
        finally:
            torch.set_default_dtype(dtype)


def motions():
    # An oblique axis exercises all Cartesian components of every tensor.
    axis = torch.tensor([1., -2., 3.])
    axis /= axis.norm()
    x, y, z = axis
    skew = torch.tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = torch.matrix_exp(0.81 * skew)
    mirror = torch.eye(3) - 2 * torch.outer(axis, axis)
    shift = torch.tensor([1.5, -2.4, 0.7])
    zero = torch.zeros(3)
    yield "translation", torch.eye(3), shift
    yield "rotation", rotation, zero
    yield "reflection", mirror, zero
    yield "inversion", -torch.eye(3), zero
    yield "improper motion", rotation @ mirror, shift


def compare(name, observed, expected):
    assert observed.keys() == expected.keys()
    for key, target in expected.items():
        torch.testing.assert_close(
            observed[key], target, rtol=1e-10, atol=1e-11,
            msg=lambda detail: f"{name}, {key}\n{detail}",
        )


@pytest.mark.parametrize("rank_three", [False, True])
@pytest.mark.parametrize("feedback", [False, True])
def test_backbone(fp64, rank_three, feedback):
    """Follow node tensors through a boundary crossing on a fixed periodic graph."""
    cfg = kernel.ModelConfig(e3mu_use_l3=rank_three, enable_film=feedback, dtype="float64")
    assert cfg.e3mu_use_parity
    core = kernel.FastEquivariantCoreO3(
        num_elements=3, hidden=8, num_layers=3, rbf_dim=5, r_max=4., cfg=cfg,
    ).eval()
    pos = torch.tensor([[0.2, 0.1, 0.3], [1.1, 1.4, 0.1],
                        [5.3, 0.7, 1.2], [0.9, 0.2, 2.0]])
    cell = torch.diag(torch.tensor([6., 7., 8.]))
    images = torch.tensor([[0., 0., 0.], [0., 0., 0.], [-1., 0., 0.], [0., 0., 0.]])
    edges = torch.nonzero(~torch.eye(4, dtype=torch.bool)).T.contiguous()
    offsets = images[edges[1]] - images[edges[0]]
    invariant_input = torch.randn(4, 4) if feedback else None

    @torch.no_grad()
    def features(positions, lattice):
        graph = SimpleNamespace(
            atom_types=torch.tensor([0, 1, 2, 1]), positions=positions,
            edge_index=edges, shifts=offsets @ lattice, film_condition=invariant_input,
        )
        s, v, a, t2, t3, bond, distance, cutoff = core(graph)
        result = dict(s=s, v=v, a=a, bond=bond, distance=distance, cutoff=cutoff)
        basis = core.layers[0]
        result["t2"] = torch.einsum("nhm,mij->nhij", t2, basis.st_basis)
        if rank_three:
            result["t3"] = torch.einsum("nhm,mijk->nhijk", t3, basis.st3_basis)
        else:
            assert torch.count_nonzero(t3) == 0
        return result

    base = features(pos, cell)
    for key, tensor in base.items():
        assert tensor.abs().max() > 1e-9, key
    for name, r, shift in motions():
        observed = features(pos @ r.T + shift, cell @ r.T)
        expected = dict(base)
        expected["bond"] = base["bond"] @ r.T
        expected["v"] = base["v"] @ r.T
        expected["a"] = torch.linalg.det(r) * (base["a"] @ r.T)
        expected["t2"] = r @ base["t2"] @ r.T
        if rank_three:
            expected["t3"] = torch.einsum("ia,jb,kc,nhabc->nhijk", r, r, r, base["t3"])
        compare(name, observed, expected)


def test_bond_angle_at_fixed_distances(fp64):
    """Hold both radial environments fixed while changing the central bond angle."""
    core = kernel.FastEquivariantCoreO3(
        num_elements=2, hidden=8, num_layers=2, rbf_dim=5, r_max=4.,
        cfg=kernel.ModelConfig(dtype="float64"),
    ).eval()
    edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])

    @torch.no_grad()
    def central_features(end):
        xyz = torch.tensor([[0., 0., 0.], [3., 0., 0.], end])
        # The outer pair lies outside the 4 Å cutoff in both geometries.
        assert torch.linalg.vector_norm(xyz[2] - xyz[1]) > 4.
        graph = SimpleNamespace(
            atom_types=torch.tensor([0, 1, 1]), positions=xyz,
            edge_index=edges, shifts=torch.zeros(4, 3),
        )
        central = []

        def collect(module, args, features):
            scalar, polar = features[:2]
            central.append((scalar[0].clone(), polar[0].clone()))

        hooks = [layer.register_forward_hook(collect) for layer in core.layers]
        try:
            core(graph)
        finally:
            for hook in hooks:
                hook.remove()
        return central

    bent = central_features([0., 3., 0.])
    straight = central_features([-3., 0., 0.])
    torch.testing.assert_close(bent[0][0], straight[0][0], atol=1e-12, rtol=0.)
    assert straight[0][1].norm() < 1e-12
    assert bent[0][1].norm() > 1e-8
    change = (bent[1][0] - straight[1][0]).abs().max()
    print(f"First polar norms = {bent[0][1].norm():.12e}, {straight[0][1].norm():.12e}, "
          f"second scalar difference = {change:.12e}")
    assert change > 1e-9


@pytest.fixture
def cluster(fp64):
    """A neutral cluster in an electric field with non-collinear spins."""
    elements = kernel.AtomicNumberTable([26])
    cfg = kernel.ModelConfig(
        num_channels=8, num_radial_basis=4, num_interactions=2, dtype="float64",
        enable_spin=True, enable_dmi=True, enable_qeq=True, enable_film=True,
        coupling_iterations=2,
    )
    model = kernel.MixedGranularityE3GNN(
        z_table=elements, atomic_energies_1d=np.zeros(1), cfg=cfg,
    ).eval()
    # The magnetic heads normally start at zero. Exercise all three here.
    with torch.no_grad():
        spin = model.spin_layer
        for head in (spin.j_head, spin.di_gate, spin.dmi_gate):
            weight = head[-1].weight
            weight.copy_(torch.linspace(0.01, 0.08, weight.numel()).reshape_as(weight))
            head[-1].bias.fill_(0.03)
    pos = torch.tensor([[0., 0., 0.], [2., 0.2, 0.1], [0.3, 1.8, -0.5], [-0.1, 0.7, 2.1]])
    spins = torch.tensor([[0., 0., 1.], [0.3, 0., -0.9], [-0.5, 0.8, 0.2], [0.1, 0.8, 0.3]])
    field = torch.tensor([0.01, -0.02, 0.005])

    def predict(positions, moments, electric_field):
        config = kernel.Configuration(
            atomic_numbers=np.full(4, 26), positions=positions.numpy(),
            properties={
                "field": electric_field.numpy(), "total_charge": 0.,
                "spins": moments.numpy(),
            },
            property_weights={"spins": 1.}, cell=np.eye(3) * 20, pbc=(False,) * 3,
        )
        graph = kernel.AtomicData.from_config(config, z_table=elements, cutoff=cfg.r_max)
        output = model(
            kernel._TGBatch.from_data_list([graph]), training=False, compute_forces=True,
            compute_bec=True, compute_effective_field=True, retain_graph=False,
        )
        keys = ("energy", "charges", "forces", "dipole", "polarizability", "effective_field")
        return {key: output[key].detach() for key in keys}

    def activate_alignment():
        # Vary only the coefficient of the fourth, pair-alignment input.
        # This fixture has a fresh model for each test.
        with torch.no_grad():
            for layer in model.ground.core.film_layers:
                assert torch.count_nonzero(layer.weight[:, 2:]) == 0
                layer.weight[:, 3].copy_(torch.linspace(-0.08, 0.08, layer.out_features))

    return predict, pos, spins, field, activate_alignment


@pytest.mark.parametrize("alignment", [False, True], ids=["initial", "alignment"])
def test_coupled_observables(cluster, alignment):
    """Transform the atomic positions, applied field and spins together."""
    predict, pos, spins, field, activate_alignment = cluster
    if alignment:
        activate_alignment()
    base = predict(pos, spins, field)
    for key, tensor in base.items():
        assert tensor.abs().max() > 1e-9, key
    for name, r, shift in motions():
        expected = dict(base)
        for key in ("forces", "dipole"):
            expected[key] = base[key] @ r.T
        expected["effective_field"] = torch.linalg.det(r) * (base["effective_field"] @ r.T)
        expected["polarizability"] = r @ base["polarizability"] @ r.T
        observed = predict(
            pos @ r.T + shift, torch.linalg.det(r) * (spins @ r.T), field @ r.T,
        )
        compare(name, observed, expected)


@pytest.mark.parametrize("alignment", [False, True], ids=["initial", "alignment"])
def test_mixed_spin_displacement_response(cluster, alignment):
    """Differentiate each observable independently along the conjugate coordinate."""
    predict, pos, spins, field, activate_alignment = cluster
    if alignment:
        activate_alignment()
    h = 1e-5
    dr, ds = torch.zeros_like(pos), torch.zeros_like(spins)
    dr[0, 0], ds[1, 1] = h, h
    force = [predict(pos, spins + sign * ds, field)["forces"][0, 0] for sign in (1, -1)]
    magnetic = [predict(pos + sign * dr, spins, field)["effective_field"][1, 1] for sign in (1, -1)]
    d_force = (force[0] - force[1]) / (2 * h)
    d_field = (magnetic[0] - magnetic[1]) / (2 * h)
    print(f"alignment={alignment}, dF/dS = {d_force.item():.12e}, dH/dr = {d_field.item():.12e}, "
          f"absolute difference = {(d_force - d_field).abs().item():.6e}")
    assert d_force.abs() > 1e-7
    torch.testing.assert_close(d_force, d_field, rtol=1e-6, atol=1e-9)


def test_spin_alignment_redistributes_charge(cluster):
    """Isolate the charge response to pair alignment at unchanged spin lengths."""
    predict, pos, spins, field, activate_alignment = cluster
    flipped = spins.clone()
    flipped[1].neg_()
    initial = predict(pos, spins, field)
    single = predict(pos, flipped, field)
    torch.testing.assert_close(initial["charges"], single["charges"], atol=1e-12, rtol=0.)
    assert (initial["energy"] - single["energy"]).abs().max() > 1e-8

    activate_alignment()
    base = predict(pos, spins, field)
    changed = predict(pos, flipped, field)
    reversed_all = predict(pos, -spins, field)
    delta = changed["charges"] - base["charges"]
    print(f"Charge changes = {delta.flatten().tolist()}, net change = {delta.sum():.6e}")
    assert delta.min() < -1e-9 and delta.max() > 1e-9
    for row in (base, changed, reversed_all):
        assert row["charges"].sum().abs() < 1e-12
    for key in ("energy", "charges", "forces", "dipole", "polarizability", "effective_field"):
        sign = -1 if key == "effective_field" else 1
        torch.testing.assert_close(reversed_all[key], sign * base[key], rtol=1e-10, atol=1e-11)
