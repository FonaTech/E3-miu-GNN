"""Precision and physical units of independent ASE calculators."""
import numpy as np
import pytest
import torch
from ase import Atoms

import E3_miu_GNN as kernel
import e3mu


def _model(dtype, **kwargs):
    cfg = kernel.ModelConfig(dtype=dtype, num_channels=6, num_radial_basis=4,
                             num_interactions=2, r_max=3.1, optics_poles=4, **kwargs)
    with kernel._temporary_default_dtype(dtype):
        return kernel.MixedGranularityE3GNN(
            z_table=kernel.AtomicNumberTable([26]), atomic_energies_1d=[0.], cfg=cfg,
        ).eval()


def _atoms(rank):
    atoms = Atoms("Fe3", positions=[[0., 0., 0.], [1.2, .05, .03], [.23, .745, .31]],
                  cell=[7., 8., 9.], pbc=[i < rank for i in range(3)])
    atoms.set_array("e3mu_spins", np.eye(3))
    return atoms


@pytest.mark.parametrize("a,b", [("float32", "float64"), ("float64", "float32")])
def test_interleaved_calculator_dtypes(a, b):
    with kernel._isolated_torch_runtime(), kernel.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(121)
        kernel.set_default_dtype(b)
        expected = torch.get_default_dtype()
        x, y = _atoms(0), _atoms(0)
        x.calc = e3mu.E3MUCalculator(_model(a), device="cpu", model_mode="ground_only")
        assert torch.get_default_dtype() == expected
        reference = x.get_forces()
        y.calc = e3mu.E3MUCalculator(_model(b), device="cpu", model_mode="ground_only")
        y.get_forces()
        x.calc.reset()
        np.testing.assert_array_equal(x.get_forces(), reference)
        with pytest.raises(ValueError):
            x.calc.calculate(x, properties=["dipole"])
        assert torch.get_default_dtype() == expected


@pytest.mark.parametrize("rank", range(4))
def test_prediction_units(rank):
    with kernel._isolated_torch_runtime(), kernel.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(122)
        model = _model("float64", enable_spin=True, enable_dmi=True)
        model.set_active_sockets(("pes_core", "spin_hamiltonian", "static_em", "elastic_mechanics"))
        names = ["energy", "forces", "Jij", "Di", "DMIij", "charges", "atomic_dipoles",
                 "induced_dipoles", "atomic_polarizability", "magnetic_moments", "effective_field",
                 "alpha_static", "static_polarizability_reduced", "optical_prior_metal",
                 "qeq_residual", "qeq_stability_shift", "deq_residual", "deq_iterations",
                 "domain_activity", "coupling_residual_electric", "coupling_residual_spin",
                 *kernel._GAP_OUTPUT_FIELDS]
        if rank == 2:
            names.extend(("stress_sheet", "stiffness_sheet", "binding_energy_areal"))
        out = e3mu.predict(model, _atoms(rank), device="cpu", model_mode="full_coupled", properties=names)
        assert set(out["results"]) <= set(out["units"])
        assert out["units"]["static_polarizability_reduced"] == (
            "angstrom^3", "angstrom^2", "angstrom", "dimensionless",
        )[rank]
        assert out["units"]["effective_field"] == "eV/spin"
        assert out["units"]["DMIij"] == "eV"
        assert out["units"]["direct_gap_ev"] == "eV"
        assert out["units"]["zero_gap_prob"] == "dimensionless"
        assert out["units"]["drude_weight"] == "eV^2*Angstrom^3"
        assert out["units"]["deq_residual"] == "sqrt(eV)"


@pytest.mark.parametrize("target", ["mps", "mlx"])
def test_interleaved_apple_backends(target):
    if target == "mps" and not kernel._mps_is_available():
        pytest.skip("MPS unavailable")
    if target == "mlx" and not kernel._mlx_is_available():
        pytest.skip("MLX unavailable")
    with kernel._isolated_torch_runtime(), kernel.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(123)
        model = _model("float64" if target == "mps" else "float32")
        a, b = _atoms(0), _atoms(0)
        a.calc = e3mu.E3MUCalculator(model, device="cpu", model_mode="ground_only")
        baseline = a.get_forces()
        b.calc = e3mu.E3MUCalculator(model, device=target, model_mode="ground_only")
        np.testing.assert_allclose(b.get_forces(), baseline, rtol=3.e-4, atol=2.e-6)
        assert b.calc.summary()["compute_engine"] == ("mlx" if target == "mlx" else "torch")
        assert kernel.compute_engine() == "torch"
        a.calc.reset()
        np.testing.assert_array_equal(a.get_forces(), baseline)
        assert next(model.parameters()).device.type == "cpu"
        assert next(model.parameters()).dtype == a.calc.dtype
