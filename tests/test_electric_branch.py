"""Test the field, position and strain derivatives of one branch-resolved energy."""
from dataclasses import replace

import numpy as np
import pytest
import torch

import E3_miu_GNN as core


POS = np.array([[0., 0., 0.], [1.2, .05, .03], [.23, .745, .31]])
CELL = np.array([[4., .5, .1], [.35, 5., .15], [.1, .2, 5.5]])
FIELD = np.array([.005, .004, -.003])
ZERO = np.zeros_like(POS)
SCALE = 1.7


@pytest.fixture(autouse=True)
def double_precision():
    with torch.random.fork_rng(devices=[]), core._temporary_default_dtype(torch.float64), core.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(3141)
        yield


def model(kind="qeq", **options):
    cfg = core.ModelConfig(num_channels=6, num_interactions=2, num_radial_basis=4,
                           dtype="float64", r_max=3., enable_qeq=kind == "qeq",
                           field_scale=SCALE, **options)
    cls = core.DualLayerFieldModel if kind == "dual" else core.MixedGranularityE3GNN
    net = cls(z_table=core.AtomicNumberTable([1, 8]), atomic_energies_1d=[0., 0.], cfg=cfg).eval()
    if kind != "dual":
        net.set_active_sockets(["pes_core", "static_em"] + (["electrostatics_qeq"] if kind == "qeq" else []))
    return net


def frame(rank=3, origins=None, *, pos=POS, cell=CELL, field=FIELD, charge=0.):
    props = {"field": field, "total_charge": charge}
    if origins is not None:
        props["polarization_origins"] = origins
    return core.Configuration(atomic_numbers=np.tile([1, 8, 1], len(pos) // 3),
                              positions=pos, cell=cell, pbc=tuple(np.arange(3) < rank),
                              properties=props, property_weights={})


def graphs(*configs):
    table = core.AtomicNumberTable([1, 8])
    return core._TGBatch.from_data_list([
        core.AtomicData.from_config(cfg, z_table=table, cutoff=3.) for cfg in configs
    ])


def evaluate(net, batch, *, engine="torch", response=True, training=False):
    with core.compute_engine_scope(engine):
        return net(batch, training=training, compute_forces=True, compute_stress=True,
                   compute_bec=response, compute_piezoelectric=response)


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_charge_span_and_branch(rank):
    # A tilted wire has two open directions. A tilted sheet has one.
    batch = graphs(frame(rank), frame(rank, ZERO))
    rows = torch.tensor(CELL[:rank])
    parallel = torch.linalg.pinv(rows) @ rows if rank else torch.zeros(3, 3)
    centered = torch.tensor(POS - POS.mean(0))
    expected = torch.cat([centered @ (torch.eye(3) - parallel), centered])
    torch.testing.assert_close(core._electric_charge_coordinates(batch, 2, False), expected, atol=1.e-14, rtol=0.)
    weight = core._absolute_dipole_weights(batch, torch.ones(2), core.ModelConfig())
    torch.testing.assert_close(weight, torch.tensor([float(rank == 0), 1.]))


@pytest.mark.parametrize("kind", ["dual", "raw", "qeq"])
def test_mixed_derivatives(kind):
    net = model(kind)
    h = 1.e-4
    def probe(field, response):
        return evaluate(net, graphs(frame(3, field=field), frame(3, ZERO, field=field),
                                    frame(1, field=field), frame(2, field=field)), response=response)
    center = probe(FIELD, True)
    assert center["bec"].abs().max().item() > 1.e-6
    torch.testing.assert_close(center["bec"].view(4, 3, 3, 3).sum(1), torch.zeros(4, 3, 3),
                               atol=1.e-12, rtol=0.)
    for axis, unit in enumerate(np.eye(3)):
        plus, minus = (probe(FIELD + delta * unit, False) for delta in (h, -h))
        def slope(key):
            return (plus[key] - minus[key]) / (2 * h)
        torch.testing.assert_close(center["dipole"][:, axis], -slope("energy"), atol=1.e-9, rtol=1.e-8)
        torch.testing.assert_close(center["bec"][:, axis], slope("forces"), atol=1.e-9, rtol=1.e-8)
        torch.testing.assert_close(center["piezoelectric"][:, axis],
                                   -core.E_PER_ANGSTROM2_TO_C_PER_M2 * slope("stress"),
                                   atol=1.e-9, rtol=1.e-8)


def test_branch_follows_cell_and_atomic_images():
    net = model()
    origins = ZERO.copy()
    origins[1, 0] = .25
    moved = POS.copy()
    moved[1] += CELL[1]
    shifted = origins.copy()
    shifted[1, 1] += 1.
    # A charged cell uses its internal dipole relative to a uniform Q/N background.
    cfg = frame(3, origins, charge=.25)
    original = evaluate(net, graphs(cfg))
    wrapped = evaluate(net, graphs(frame(3, shifted, pos=moved + [.3, -.4, .8], charge=.25)))
    for name in ("energy", "forces", "stress", "charges", "dipole", "bec", "piezoelectric"):
        torch.testing.assert_close(wrapped[name], original[name], atol=1.e-11, rtol=1.e-10)
    torch.testing.assert_close(original["bec"].sum(0), torch.zeros(3, 3), atol=1.e-12, rtol=0.)
    torch.testing.assert_close(original["charges"].sum(), torch.tensor(.25))
    h = 1.e-5
    strain = np.array([[.12, -.25, .19], [-.25, .51, -.37], [.19, -.37, .45]])
    def dipole(delta):
        change = np.eye(3) + delta * strain
        deformed = replace(cfg, positions=POS @ change, cell=CELL @ change)
        return evaluate(net, graphs(deformed), response=False)["dipole"]
    difference = (dipole(h) - dipole(-h)) / (2 * h)
    measured = difference * (core.E_PER_ANGSTROM2_TO_C_PER_M2 / np.linalg.det(CELL))
    expected = torch.einsum("baij,ij->ba", original["piezoelectric"], torch.tensor(strain))
    torch.testing.assert_close(measured, expected, atol=1.e-9, rtol=1.e-8)


@pytest.mark.parametrize("kind", ["dual", "qeq"])
def test_translated_supercell(kind):
    net = model(kind, enable_pme=kind == "qeq", qeq_gaussian_pme=True)
    primitive = graphs(frame(3, ZERO))
    transform = np.diag([2, 1, 1])
    offsets = np.array([[0, 0, 0], [1, 0, 0]])
    image = core._coupled_image(net, primitive, transform, offsets)
    expected = torch.zeros(6, 3)
    expected[3:, 0] = .5
    torch.testing.assert_close(image.polarization_origins, expected)
    one = evaluate(net, primitive)
    two = evaluate(net, image)
    for key in ("energy", "dipole"):
        torch.testing.assert_close(two[key] / 2, one[key], atol=2.e-9, rtol=1.e-8)
    for key in ("stress", "piezoelectric"):
        torch.testing.assert_close(two[key], one[key], atol=2.e-9, rtol=1.e-8)
    for key in ("charges", "bec", "forces"):
        torch.testing.assert_close(two[key], torch.cat([one[key], one[key]]), atol=2.e-9, rtol=1.e-8)


@pytest.mark.parametrize("origins", [np.ones((3, 2)), np.full((3, 3), np.nan), np.ones((3, 3)),
                                     np.ones((3, 3), complex)])
def test_branch_validation(origins):
    with pytest.raises(ValueError, match="polarization_origins"):
        graphs(frame(2, origins))
    batch = graphs(frame(2, ZERO))
    batch.polarization_origins = torch.tensor(origins)
    with pytest.raises(ValueError, match="polarization_origins"):
        core._electric_charge_coordinates(batch, 1, False)


def test_hdf5_branch_roundtrip(tmp_path):
    h5py = pytest.importorskip("h5py")
    import Datasets_Preparation as prep

    origins = ZERO.copy()
    origins[1, 0] = .5
    records = [frame(), frame(3, ZERO), frame(2, origins), frame(1), frame(0)]
    for i, cfg in enumerate(records):
        cfg.properties.update(energy=float(-i), sample_id=f"branch-{i}", group_id=f"g-{i}",
                              split="val" if i == 1 else "train")
    path = prep.write_hdf5_dataset_stream(iter(records), tmp_path / "branch.h5", chunk_structures=1)
    report = prep.validate_neo_hdf5(path)
    assert report["valid"], report["errors"]
    plan = core.prepare_hdf5_stream_plan(path, val_fraction=.2, seed=7)
    order = [3, 2, 0, 1, 2, 4]
    eager = list(core.iter_hdf5_configurations(path))
    with h5py.File(path) as h:
        assert "polarization_origins" not in h["labels"]
        np.testing.assert_array_equal(h["structures/has_polarization_origins"], [False, True, True, False, False])
        batch = core._read_hdf5_configurations_at(h, plan, order, include_labels=False)
        single = [core._read_hdf5_configuration_at(h, plan, i, include_labels=False) for i in order]
    for i, row, item in zip(order, batch, single):
        for cfg in (row, item, eager[i]):
            key = "polarization_origins"
            assert (key in cfg.properties) == (key in records[i].properties)
            if key in cfg.properties:
                np.testing.assert_array_equal(cfg.properties[key], records[i].properties[key])
    with h5py.File(path, "r+") as h:
        del h["structures/has_polarization_origins"]
    with pytest.raises(ValueError, match="has_polarization_origins"):
        list(core.iter_hdf5_configurations(path))


def test_ase_and_extxyz_branch(tmp_path):
    from ase import Atoms
    from ase.io import write
    from e3mu.calculator import E3MUCalculator

    net = model()
    atoms = Atoms(numbers=[1, 8, 1], positions=POS, cell=CELL, pbc=True)
    calc = E3MUCalculator(net, device="cpu", model_mode="full_coupled", electric_field=FIELD, compute_bec=True)
    atoms.calc = calc
    natural = atoms.get_potential_energy()
    atoms.set_array("polarization_origins", ZERO.copy())
    branch = atoms.get_potential_energy()
    assert abs(branch - natural) > 1.e-9
    assert calc.calculation_count == 2
    expected = evaluate(net, graphs(frame(3, ZERO)))
    np.testing.assert_allclose(calc.results["bec"], expected["bec"].detach().numpy(), atol=1.e-11)
    atoms.arrays["polarization_origins"][1, 0] = .5
    assert abs(atoms.get_potential_energy() - branch) > 1.e-9
    atoms.calc = None
    path = tmp_path / "branch.xyz"
    write(path, atoms, format="extxyz")
    configs, _ = core.load_extxyz_configurations(str(path), core.DatasetKeys(), require_energy=False,
                                                require_forces=False, require_field=False)
    np.testing.assert_array_equal(configs[0].properties["polarization_origins"], atoms.arrays["polarization_origins"])


@pytest.mark.parametrize("kind", ["dual", "raw", "qeq"])
def test_mlx_branch_gradients(kind):
    if not core._mlx_is_available():
        pytest.skip("MLX is unavailable")
    net = model(kind)
    origins = ZERO.copy()
    origins[1, 1] = .5
    def probe(engine):
        net.zero_grad(set_to_none=True)
        batch = graphs(frame(2), frame(3, origins), frame(1), frame(3))
        out = evaluate(net, batch, engine=engine, training=True)
        loss = out["bec"].square().sum() + out["piezoelectric"].square().sum()
        loss.backward()
        grad = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                          for p in net.parameters() if p.requires_grad])
        assert grad.norm() > 1.e-8
        return out, grad
    torch_out, torch_grad = probe("torch")
    mlx_out, mlx_grad = probe("mlx")
    for name in ("energy", "charges", "forces", "stress", "dipole", "bec", "piezoelectric"):
        torch.testing.assert_close(mlx_out[name], torch_out[name], atol=1.e-10, rtol=1.e-9)
    torch.testing.assert_close(mlx_grad, torch_grad, atol=1.e-10, rtol=1.e-9)


def test_ase_requested_derivatives_and_cache():
    from ase import Atoms
    from e3mu import predict
    from e3mu.calculator import E3MUCalculator

    net = model()
    atoms = Atoms(numbers=[1, 8, 1], positions=POS, cell=CELL, pbc=True)
    atoms.set_array("polarization_origins", ZERO.copy())
    calc = E3MUCalculator(net, device="cpu", model_mode="full_coupled", electric_field=FIELD.copy())
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    atoms.get_forces()
    assert calc.calculation_count == 1
    for key in ("bec", "piezoelectric", "stress", "stress_l1", "magnetoelastic_stress"):
        assert key not in calc.results and key not in calc.last_outputs
    reference = evaluate(net, graphs(frame(3, ZERO)))
    born = calc.get_property("bec", atoms)
    piezo = calc.get_property("piezoelectric", atoms)
    assert calc.calculation_count == 3
    np.testing.assert_allclose(born, reference["bec"].detach().numpy(), atol=1.e-11)
    np.testing.assert_allclose(piezo, reference["piezoelectric"][0].detach().numpy(), atol=1.e-11)
    assert np.max(np.abs(born)) > 1.e-6 and np.max(np.abs(piezo)) > 1.e-6
    calc.get_property("bec", atoms)
    assert calc.calculation_count == 3
    calc.electric_field[0] += .01
    assert abs(atoms.get_potential_energy() - energy) > 1.e-8
    assert "bec" not in calc.results and "piezoelectric" not in calc.results
    calc.total_charge = .25
    np.testing.assert_allclose(calc.get_property("charges", atoms).sum(), .25, atol=1.e-12)
    result = predict(net, atoms, device="cpu", model_mode="full_coupled",
                     electric_field=FIELD, properties=["bec", "piezoelectric"])
    assert result["units"]["bec"].startswith("e ")
    np.testing.assert_allclose(result["results"]["bec"], born, atol=1.e-11)


def test_ase_ground_mode_requested_response():
    from ase import Atoms
    from e3mu.calculator import E3MUCalculator

    net = model()
    atoms = Atoms(numbers=[1, 8, 1], positions=POS, cell=CELL, pbc=True)
    calc = E3MUCalculator(net, device="cpu", model_mode="ground_only")
    atoms.calc = calc
    atoms.get_potential_energy()
    for key in ("bec", "piezoelectric", "dipole", "charges", "magnetoelastic_stress", "stress_l2",
                "effective_field", "polarizability"):
        assert key not in calc.results and key not in calc.last_outputs
        with pytest.raises(ValueError, match="ground_only"):
            calc.get_property(key, atoms)
    calc = E3MUCalculator(net, device="cpu", model_mode="ground_only", compute_bec=True)
    with pytest.raises(ValueError, match="ground_only"):
        calc.calculate(atoms)


@pytest.mark.parametrize("mode", ["full_coupled", "ground_only"])
@pytest.mark.parametrize("rank,name", [(1, "stress_wire"), (2, "stress_sheet")])
def test_ase_dimension_specific_stress(rank, name, mode):
    from ase import Atoms
    from e3mu import predict
    from e3mu.calculator import E3MUCalculator

    net = model()
    cell = CELL.copy()
    cell[rank:] = 0.
    pbc = np.arange(3) < rank
    atoms = Atoms(numbers=[1, 8, 1], positions=POS, cell=cell, pbc=pbc)
    calc = E3MUCalculator(net, device="cpu", model_mode=mode, electric_field=FIELD)
    atoms.calc = calc
    atoms.get_potential_energy()
    assert name not in calc.results
    stress = calc.get_property(name, atoms)
    assert stress.shape == (3, 3) and np.abs(stress).max() > 1.e-9
    assert "stress" not in calc.results
    with pytest.raises(ValueError, match="3D stress"):
        atoms.get_stress()
    result = predict(net, atoms, device="cpu", model_mode=mode, electric_field=FIELD, properties=[name])
    np.testing.assert_allclose(result["results"][name], stress, atol=1.e-11)
    assert result["units"][name].startswith("eV/Angstrom " if rank == 1 else "N/m ")
    projector = np.linalg.pinv(cell[:rank]) @ cell[:rank]
    h = 1.e-5
    def energy(delta):
        change = np.eye(3) + delta * projector
        atoms.set_cell(cell @ change)
        atoms.positions = POS @ change
        return atoms.get_potential_energy()
    slope = (energy(h) - energy(-h)) / (2. * h)
    if rank == 1:
        target = slope / np.linalg.norm(cell[0])
    else:
        target = slope * core.E_PER_ANGSTROM2_TO_C_PER_M2 / np.linalg.norm(np.cross(cell[0], cell[1]))
    np.testing.assert_allclose(np.trace(stress), target, atol=3.e-9, rtol=1.e-7)
    if rank == 2:
        atoms.cell[1] = 2. * atoms.cell[0]
        with pytest.raises(ValueError, match="linearly independent"):
            atoms.get_potential_energy()



@pytest.mark.parametrize("engine", ["torch", "mlx"])
@pytest.mark.parametrize("periodic", [False, True])
def test_checkpoint_score_matches_active_graphs_and_model_dtype(tmp_path, engine, periodic):
    """The evaluator matches the trained surface and labels, even with a different caller dtype."""
    if engine == "mlx" and not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    import Datasets_Preparation as prep
    net = model(enable_spin=True, enable_d4=True, d4_periodic_mode="bj2" if periodic else "legacy")
    active = {"pes_core", "electrostatics_qeq", "d4_dispersion"}
    if periodic:
        active.add("spin_hamiltonian")
    net.set_active_sockets(active)
    records = []
    for i in range(2):
        example = frame(3, ZERO if i else None)
        example.properties.update(
            energy=0., split="test", spins=np.eye(3), reference_spins=np.eye(3),
            dipole=np.zeros(3), magnetic_moments=np.ones((3, 3)), c6=np.ones(3),
            magnetoelastic_stress=np.zeros((3, 3)), piezoelectric=np.zeros((3, 3, 3)),
        )
        records.append(example)
    path = prep.write_hdf5_dataset(records, tmp_path / "validation.h5")
    with core._temporary_default_dtype(torch.float32), core.compute_engine_scope(engine):
        out = core._evaluate_loaded_checkpoint(net, torch.device("cpu"), "sample.pt", str(path),
                                               batch_size=2, split="test", mode="joint")
        assert torch.get_default_dtype() == torch.float32
    metrics = out["metrics"]
    assert metrics["piezoelectric"]["components"] == 54
    assert metrics["dipole"]["components"] == 3
    assert metrics["piezoelectric"]["mae"] > 0.
    assert metrics.keys().isdisjoint({"DMI_effective"})
    if periodic:
        assert metrics["c6"]["components"] == 6
        assert metrics["magnetic_moments"]["components"] == 18
        assert metrics["magnetoelastic_stress"]["components"] == 18
        assert metrics["magnetoelastic_stress"]["mae"] < 1.e-12
    else:
        assert metrics.keys().isdisjoint({"c6", "magnetic_moments", "magnetoelastic_stress"})
    with core.compute_engine_scope(engine):
        batch = graphs(*records)
        result = net(batch, training=False, compute_forces=False)
        if not periodic:
            with pytest.raises(ValueError, match="active D4"):
                core._additional_physics_loss(result, batch, core.TrainConfig(mode="joint", model=net.cfg, w_c6=1.))
        else:
            assert (result["dispersion_activity"] == 1).all()
            assert metrics["c6"]["mae"] == pytest.approx(float((result["c6"]-1.).abs().mean().detach()), abs=1.e-9)


@pytest.mark.parametrize("key", ["bec", "piezoelectric", "polarizability"])
def test_legacy_feedback_gradient(key):
    net = model(enable_film=True, film_zero_field=False, static_em_closure_mode="legacy")
    net.train()
    with torch.no_grad():
        for name, weight in net.named_parameters():
            if "film" in name and weight.ndim == 2:
                weight.normal_(0., .15)
    def loss(training):
        out = evaluate(net, graphs(frame(3, ZERO)), training=training)
        y = out[key]
        return (y * torch.linspace(.1, 1., y.numel()).reshape_as(y)).sum()
    params = [v for name, v in net.named_parameters() if "film" in name and v.ndim == 2]
    grad = torch.autograd.grad(loss(True), params, allow_unused=True)
    active = [(g, p) for g, p in zip(grad, params) if g is not None]
    norm = sum(g.square().sum() for g, _ in active).sqrt()
    assert norm > 1.e-8
    def shifted(s):
        with torch.no_grad():
            for g, p in active:
                p.add_(g * (s / norm))
    h = 2.e-5
    shifted(h)
    a = loss(False).detach()
    shifted(-2.*h)
    b = loss(False).detach()
    shifted(h)
    torch.testing.assert_close((a-b)/(2.*h), norm, rtol=3.e-5, atol=2.e-9)


def test_scalar_induction_unit_and_damping():
    batch = graphs(frame(0))
    def solve(unit, value):
        layer = core.SelfConsistentPolarization(core.ModelConfig(
            scp_tensor=False, polarizability_unit=unit))
        return layer(atomic_alpha=torch.eye(3).expand(3, -1, -1)*value,
                     charges=torch.tensor([.02, -.03, .01]), permanent_dipoles=torch.zeros(3, 3),
                     batch=batch, field=torch.tensor(FIELD)[None])
    a = solve("angstrom3", .48)
    b = solve("energy", .48*core.ALPHA_VOLUME_TO_EV_PER_FIELD2)
    for k in ["induced_dipoles", "energy", "stability_shift"]:
        torch.testing.assert_close(a[k], b[k], rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("charge", [[1., 0.], [.3, -.3], [.7, .3]])
@pytest.mark.parametrize("gaussian", [False, True])
def test_slab_surface_charge_background(charge, gaussian):
    layer = core.DifferentiableQEq(core.ModelConfig(enable_qeq=True, enable_pme=True,
                                                   qeq_gaussian_pme=gaussian))
    pos = torch.tensor([[0., 0., 5.], [0., 0., 7.]], requires_grad=True)
    cell = torch.diag(torch.tensor([10., 10., 20.]))
    q = torch.tensor(charge)
    numbers = torch.tensor([1, 8])
    k = layer._ew3dc_rank1(pos, cell, torch.tensor([True, True, False]), numbers)
    e = .5*q @ k @ q
    f = -torch.autograd.grad(e, pos)[0][:, 2]
    z = pos.detach()[:, 2]
    factor = 2*np.pi*core.COULOMB_EV_ANGSTROM/2000
    variance = torch.tensor(core._gaussian_qeq_widths(numbers.numpy()))**2 if gaussian else 0.
    ref = factor*((q@z)**2-q.sum()*(q@(z.square()+variance))-q.sum()**2*400/12)
    torch.testing.assert_close(e, ref, atol=1.e-13, rtol=1.e-13)
    torch.testing.assert_close(f, -2*factor*q*(q@z-q.sum()*z), atol=1.e-13, rtol=1.e-13)
    if charge[1] == 0.:
        assert not f.count_nonzero()


def test_wire_relaxation_dense_and_krylov():
    axes = np.array([[3., .5, .1]])
    rot = core._wire_rotation(POS, axes)
    assert rot is not None
    U = core._internal_displacements(len(POS), POS, axes)
    assert U.shape == (9, 5)
    np.testing.assert_allclose(U.T @ rot.numpy(), 0., atol=1.e-14)
    K = U @ np.diag(np.arange(1., 6.)) @ U.T
    b = U[:, 1] + .4*rot.numpy()
    dense = core._relaxed_stiffness(np.array([[2.]]), K, b[:, None], 1., POS, axes)
    np.testing.assert_allclose(dense, [[1.5]], atol=1.e-13)
    action = lambda x: torch.from_numpy(K) @ x
    v, status, _, _ = core._elastic_cg(action, torch.from_numpy(b), max_iter=9,
                                       rtol=1.e-10, rotation=rot)
    assert status == "converged"
    np.testing.assert_allclose(v.numpy(), .5*U[:, 1], atol=1.e-13)
    assert core._elastic_stability_probe(action, POS, axes, 9)[0]
    assert core._internal_displacements(2, np.vstack([np.zeros(3), axes]), axes).shape == (6, 3)


@pytest.mark.parametrize("unit", ["energy", "angstrom3"])
def test_scalar_induction_charged_sheet_mlx(unit):
    if not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    net = model(enable_pme=True, enable_deq=True, scp_tensor=False, polarizability_unit=unit)
    assert net.polarization_solver is not None
    def run(backend):
        return evaluate(net, graphs(frame(2, charge=.5), frame(0)), engine=backend, response=False)
    reference, actual = run("torch"), run("mlx")
    for key in ("energy", "forces", "charges", "dipole"):
        torch.testing.assert_close(actual[key], reference[key], atol=3.e-9, rtol=1.e-8)


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_oscillator_budget_and_field_curvature(engine, monkeypatch):
    if engine == "mlx" and not core._mlx_is_available():
        pytest.skip("MLX unavailable")
    net = model(enable_deq=True, optics_poles=5, optical_sum_budget=True,
                static_em_closure_mode="coupled_exact")
    net.set_active_sockets(["pes_core", "static_em", "electrostatics_qeq", "linear_optics_rpa"])
    def solve(training):
        with core.compute_engine_scope(engine):
            result = net(graphs(frame(0)), training=training, compute_forces=False, compute_dipole=True,
                         optics_grids={"rpa": torch.tensor([0., .6])})
            assert not any(k.startswith("_closure") for k in result)
            torch.testing.assert_close(result["rpa_interband_spectrum"][:,0,...,0],
                                       result["alpha_static"], atol=2.e-8, rtol=1.e-8)
            if training:
                result["rpa_interband_spectrum"].sum().backward()
                assert any(p.grad is not None and p.grad.norm() > 0. for p in net.parameters())
    solve(False)
    solve(True)
    # An electron budget tending to zero cannot support finite field curvature.
    native = core._electron_capacity
    monkeypatch.setattr(core, "_electron_capacity", lambda *a: native(*a)*1.e-12)
    with pytest.raises(ValueError, match="oscillator budget"):
        solve(False)


def test_proper_piezoelectric_reduced_moment():
    net = model()
    origins = np.array([[0., 0., 0.], [.2, .4, .6], [.5, .1, .3]])
    cfg = frame(3, origins, field=np.zeros(3))
    result = evaluate(net, graphs(cfg))
    scale = core.E_PER_ANGSTROM2_TO_C_PER_M2/(abs(np.linalg.det(CELL))*SCALE)
    p = scale*result["dipole"]
    proper = core.proper_piezoelectric(result["piezoelectric"], p, field_scale=SCALE)
    strain = np.array([[.3, -.2, .1], [-.2, .6, .4], [.1, .4, -.2]])
    def reduced(t):
        F = np.eye(3) + t*strain
        geom = replace(cfg, positions=POS @ F, cell=CELL @ F)
        mu = evaluate(net, graphs(geom), response=False)["dipole"]
        return scale*mu @ torch.tensor(np.linalg.inv(F))
    h = 1.e-5
    expected = (reduced(h)-reduced(-h))/(2*h)
    torch.testing.assert_close(torch.einsum("baij,ij->ba", proper, torch.tensor(strain)),
                               expected, atol=2.e-9, rtol=2.e-6)
    with pytest.raises(ValueError, match="field_scale"):
        core.proper_piezoelectric(result["piezoelectric"], p, field_scale=0.)
