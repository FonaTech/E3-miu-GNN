"""Only observables evaluated on the active Hamiltonian enter public predictions."""
import numpy as np
import pytest
import torch
from ase import Atoms

import E3_miu_GNN as core
import e3mu


@pytest.fixture()
def sample():
    with torch.random.fork_rng(devices=[]), core._temporary_default_dtype(torch.float64), core.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(3141)
        cfg = core.ModelConfig(num_channels=6, num_radial_basis=4, num_interactions=2,
                               r_max=3., dtype="float64", enable_qeq=True, enable_spin=True)
        model = core.MixedGranularityE3GNN(z_table=core.AtomicNumberTable([26]),
                                            atomic_energies_1d=[0.], cfg=cfg).eval()
        model.set_active_sockets(["pes_core", "electrostatics_qeq"])
        atoms = Atoms("Fe3", positions=[[0., 0., 0.], [1.2, .05, .03], [.23, .745, .31]],
                      cell=[4., 5., 5.5], pbc=True)
        atoms.set_array("e3mu_spins", np.eye(3))
        yield model, atoms


def test_required_spin_follows_the_active_plan(sample):
    model, atoms = sample
    options = dict(model_mode="full_coupled", device="cpu", spin_policy="required")
    with pytest.raises(ValueError, match="spin_hamiltonian"):
        e3mu.predict(model, atoms, properties=["energy"], **options)
    assert "Jij" not in e3mu.api._model_outputs(model, "full_coupled")["recommended"]
    model.set_active_sockets(["pes_core", "spin_hamiltonian"])
    calc = atoms.calc = e3mu.E3MUCalculator(model, **options)
    atoms.get_potential_energy()
    assert "J_effective" in calc.last_outputs
    assert "DMI_effective" not in calc.last_outputs
    assert "Jij" in e3mu.api._model_outputs(model, "full_coupled")["recommended"]
    model.set_active_sockets(["pes_core"])
    with pytest.raises(ValueError, match="spin_hamiltonian"):
        atoms.get_potential_energy()


def test_inactive_readouts_never_fall_through_to_zero_schema(sample):
    model, atoms = sample
    options = dict(model_mode="full_coupled", device="cpu", spin_policy="off")
    names = ("alpha_static", "ionic_polarizability_reduced", "relaxed_polarizability_reduced",
             "optical_prior_metal", "band_gap", "rpa_spectrum", "shg_spectrum", "bse_spectrum",
             "J_effective", "Di_effective", "DMI_effective", "spin_pair_index", "orbital_hamiltonian",
             "elastic_tensor", "elastic_voigt")
    calc = atoms.calc = e3mu.E3MUCalculator(model, **options)
    atoms.get_forces()
    assert set(names).isdisjoint(calc.last_outputs)
    for key in names:
        with pytest.raises((KeyError, ValueError), match=key):
            e3mu.predict(model, atoms, properties=[key], **options)
    model.set_active_sockets(["pes_core", "static_em", "elastic_mechanics", "linear_optics_rpa"])
    atoms.get_forces()
    assert calc.calculation_count == 2
    assert calc.last_outputs["alpha_static"].shape == (1, 3, 3)
    assert "elastic_tensor" in calc.last_outputs
    assert "rpa_spectrum" not in calc.last_outputs
    result = e3mu.predict(model, atoms, properties=["alpha_static", "elastic_tensor"], **options)
    assert np.shape(result["results"]["elastic_tensor"]) == (1, 3, 3, 3, 3)
    assert set(result["model"]["active_sockets"]) == model.active_sockets
    with pytest.raises(ValueError, match="rpa_spectrum"):
        e3mu.predict(model, atoms, properties=["rpa_spectrum"], **options)
