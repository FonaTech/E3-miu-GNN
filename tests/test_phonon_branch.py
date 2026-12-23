"""Charge representatives and symmetry in finite-displacement phonon calculations."""
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write

import E3_miu_GNN as core
import Verify_Program_Phonon as driver
from e3mu import E3MUCalculator

phonopy = pytest.importorskip("phonopy")


def test_origin_transport_in_a_tilted_supercell():
    # Both atoms start outside the reference cell and use fractional origins.
    unit = Atoms("NaCl", scaled_positions=[[-1., 0., 0.], [1.4, .5, .5]], pbc=True,
                 cell=[[4., .4, 0.], [.2, 5., .3], [.1, .2, 5.5]])
    unit.set_array("polarization_origins", np.array([[-1., 0., 0.], [1., .25, 0.]]))
    matrix = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]])
    ph = phonopy.Phonopy(driver._ase_to_phonopy_atoms(unit), supercell_matrix=matrix,
                         primitive_matrix=np.eye(3), is_symmetry=False)
    ph.generate_displacements(distance=.01, is_plusminus=True)
    representatives = unit.positions - unit.arrays["polarization_origins"] @ unit.cell.array
    for sc, displacement in zip([ph.supercell, *ph.supercells_with_displacements],
                                [None, *ph.displacements], strict=True):
        target = driver._phonopy_to_ase_atoms(sc)
        target.wrap()
        driver._attach_polarization_origins(ph, unit, target, displacement)
        coordinates = target.positions - target.arrays["polarization_origins"] @ target.cell.array
        expected = representatives[(target.numbers == 17).astype(int)]
        if displacement is not None:
            site, *step = displacement
            expected[site] += step
        np.testing.assert_allclose(coordinates, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("external", ["electric", "spin"])
def test_frozen_state_reaches_every_displacement(tmp_path, monkeypatch, external):
    with torch.random.fork_rng(devices=[]), core._temporary_default_dtype(torch.float64), core.compute_engine_scope("torch"):
        torch.random.default_generator.manual_seed(3141)
        magnetic = external == "spin"
        cfg = core.ModelConfig(num_channels=6, num_interactions=2, num_radial_basis=4,
                               dtype="float64", r_max=3., enable_qeq=not magnetic,
                               enable_spin=magnetic, enable_film=True)
        z = [26] if magnetic else [1, 8]
        net = core.MixedGranularityE3GNN(z_table=core.AtomicNumberTable(z),
                                          atomic_energies_1d=np.zeros(len(z)), cfg=cfg).eval()
        unit = Atoms("Fe2" if magnetic else "HO", positions=[[0., 0., 0.], [1.2, 1.2, 1.2]],
                     cell=[2.4] * 3, pbc=True)
        if magnetic:
            unit.set_array("e3mu_spins", np.array([[1., 0., 0.], [0., 1., 0.]]))
        else:
            unit.set_array("polarization_origins", np.zeros((len(unit), 3)))
        field = (0., 0., 0.) if magnetic else (.005, .004, -.003)
        options = dict(device="cpu", model_mode="full_coupled", electric_field=field,
                       spin_policy="required" if magnetic else "off", log=lambda _: None)
        unit.calc = E3MUCalculator(net, **options)
        reference = unit.get_forces()
        unit.calc = None
        path = tmp_path / "cell.extxyz"
        write(path, unit)
        monkeypatch.setattr(driver, "_load_model_for_phonon", lambda *a, **kw: net)
        original = E3MUCalculator.calculate
        observed = []

        def capture(self, atoms, *args, **kwargs):
            original(self, atoms, *args, **kwargs)
            observed.append((atoms.copy(), self.results["forces"].copy()))

        monkeypatch.setattr(E3MUCalculator, "calculate", capture)
        result = driver.compute_phonon_thermo_phonopy(
            model_ckpt="in_memory", structure_path=str(path), supercell_matrix=np.eye(3, dtype=int),
            dos_mesh=(3, 3, 3), dos_sigma_THz=.05, band_npoints=5, **options)
        assert result["displacement_symmetry"] == "translations_only"
        assert result["band"]["path_source"] == "input_cell_reciprocal_basis"
        assert len(observed) == 1 + 6 * len(unit)
        assert np.shape(result["mesh"]["frequencies_THz"]) == (27, 3 * len(unit))
        np.testing.assert_allclose(observed[0][1], reference, atol=1e-12, rtol=0)
        for atoms, _ in observed:
            if magnetic:
                np.testing.assert_array_equal(atoms.arrays["e3mu_spins"], unit.arrays["e3mu_spins"])
            else:
                r = atoms.positions - atoms.arrays["polarization_origins"] @ atoms.cell.array
                assert np.max(np.abs(r - unit.positions)) < .011


def test_nonintegral_supercell_rejected():
    with pytest.raises(ValueError, match="integer"):
        driver.compute_phonon_thermo_phonopy(
            model_ckpt="in_memory", structure_path="cell.extxyz", device="cpu",
            supercell_matrix=np.diag([1.5, 1., 1.]))


def test_explicit_native_device_reaches_phonon_calculator(monkeypatch):
    observed = []

    def load(path, device, **kwargs):
        observed.append(("load", device))
        return object()

    class EndOfProbe(Exception):
        pass

    def calculate(model, *, device, **kwargs):
        observed.append(("calculate", device))
        raise EndOfProbe

    monkeypatch.setattr(driver, "_load_model_for_phonon", load)
    monkeypatch.setattr(driver, "_make_pes_calculator", calculate)
    monkeypatch.setattr(driver, "_read_structure_with_metadata",
                        lambda *a, **kw: Atoms("H", cell=[3.] * 3, pbc=True))
    with pytest.raises(EndOfProbe):
        driver.compute_phonon_thermo_phonopy(
            model_ckpt="in_memory", structure_path="cell.extxyz", device="mlx",
            supercell_matrix=np.eye(3, dtype=int))
    assert observed == [("load", "mlx"), ("calculate", "mlx")]


def test_torchscript_requires_torch_device():
    with pytest.raises(ValueError, match="native checkpoint"):
        driver.SevenNetTSCalculator("unused", device="mlx")
