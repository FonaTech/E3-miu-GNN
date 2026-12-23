"""Magnetic forces are derivatives with respect to moments, in eV per Bohr magneton."""
import hashlib

import numpy as np
import pytest

import Datasets_Preparation as prep
import E3_miu_GNN as core


def make_raw(folder, *, radius=.4, interleaved=False):
    types = np.repeat(np.arange(3), 16)
    if interleaved:
        types[[2, 19]] = types[[19, 2]]
    np.savetxt(folder / "type.raw", types[None], fmt="%d")
    xyz = np.array(list(np.ndindex(4, 4, 2)), dtype=float) * 2.0 + .2
    axis = np.array([-.8, .6, 0.])
    site = np.remainder(xyz[:16] + radius * axis, 8.)
    pos = np.vstack([xyz, site]).flatten()
    forces = np.linspace(-.2, .2, 48 * 3)
    for label, arr in [("box", np.eye(3).flatten()*8), ("coord", pos),
                       ("energy", [-42.]), ("force", forces)]:
        np.savetxt(folder / f"{label}.raw", [arr])
    return axis, forces.reshape(48, 3)


def test_spin_variable_and_force(tmp_path):
    axis, forces = make_raw(tmp_path)
    destination = tmp_path / "nio.h5"
    prep.rebuild_deepspin_hdf5(str(tmp_path), str(destination))
    row = next(iter(core.iter_hdf5_configurations(destination)))
    p = row.properties
    for i in range(16):
        np.testing.assert_allclose(p["spins"][i], axis, atol=1.e-13)
        np.testing.assert_allclose(p["magnetic_moments"][i], 1.2737 * axis, atol=1.e-13)
    np.testing.assert_allclose(p["forces"], forces[:32])
    np.testing.assert_allclose(p["effective_field"][:16], forces[32:] * 1.2737)
    np.testing.assert_array_equal(p["effective_field"][16:], 0.)
    # A small rotation about z differentiates the physical magnetic work.
    moment_force = forces[32]
    phi = np.arctan2(axis[1], axis[0])

    def energy(a):
        return -1.2737 * moment_force @ np.array([np.cos(a), np.sin(a), 0.])

    torque = np.cross(p["spins"][0], p["effective_field"][0])[2]
    assert torque == pytest.approx((energy(phi - 1.e-5) - energy(phi + 1.e-5))/2.e-5)


@pytest.mark.parametrize("case", [dict(radius=.27), dict(interleaved=True)])
def test_reject_wrong_geometry_or_site_order(tmp_path, case):
    make_raw(tmp_path, **case)
    with pytest.raises(ValueError, match="DeepSPIN"):
        prep.rebuild_deepspin_hdf5(str(tmp_path), str(tmp_path / "bad.h5"))


def test_source_and_value_guard(monkeypatch):
    a = np.ones((32, 3))
    key = hashlib.sha256(a.astype("<f4").tobytes()).hexdigest()[:16]
    monkeypatch.setattr(core, "_NIO_V1_FIELDS", {key})
    original = dict(source="DeepSPIN-NiO", provenance_id=core.DEEPSPIN_NIO_SOURCE,
                    effective_field=a.copy())
    for change in (dict(source="other"), dict(provenance_id="another"), dict(effective_field=a*2)):
        row = dict(original, **change)
        before = row["effective_field"].copy()
        core._normalize_spin_derivative(row)
        np.testing.assert_array_equal(row["effective_field"], before)
    core._normalize_spin_derivative(original)
    core._normalize_spin_derivative(original)
    np.testing.assert_allclose(original["effective_field"], a * 1.2737/.4)
