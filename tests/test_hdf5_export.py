"""Canonical HDF5 exports as seen by the training, evaluation and graph readers."""
import json
from dataclasses import replace

import numpy as np
import pytest

import Datasets_Preparation as prep
import E3_miu_GNN as core

h5py = pytest.importorskip("h5py")


def structure(i, atoms=2):
    return core.Configuration(
        atomic_numbers=np.full(atoms, 18),
        positions=np.arange(atoms * 3).reshape(atoms, 3) / 2.,
        properties={"energy": -i - 0.25, "forces": np.ones((atoms, 3)) * i,
                    "split": ("train", "val", "test")[i % 3]},
        property_weights={}, config_type="cluster",
    )


def export(rows, path, chunk):
    if chunk:
        return prep.write_hdf5_dataset_stream(iter(rows), path, chunk_structures=chunk)
    return prep.write_hdf5_dataset(rows, path)


def read_all(path):
    result = prep.validate_neo_hdf5(path)
    assert result["valid"], result["errors"]
    plan = core.prepare_hdf5_stream_plan(path, val_fraction=.2, seed=7)
    eager = list(core.iter_hdf5_configurations(path))
    with h5py.File(path) as h:
        order = list(reversed(range(len(eager)))) + [0]
        batch = core._read_hdf5_configurations_at(h, plan, order)
        single = [core._read_hdf5_configuration_at(h, plan, i) for i in order]
        for i, item, other in zip(order, batch, single):
            for cfg in (item, other):
                assert cfg.property_weights == eager[i].property_weights
                assert cfg.config_type == eager[i].config_type
                assert cfg.properties.keys() == eager[i].properties.keys()
                for name, expected in eager[i].properties.items():
                    if name != "quantum_record":
                        np.testing.assert_array_equal(cfg.properties[name], expected, err_msg=name)
                np.testing.assert_array_equal(cfg.positions, eager[i].positions)
    return eager, plan


@pytest.mark.parametrize("chunk", [None, 1, 2, 6])
def test_metadata_and_conditioning_inputs(tmp_path, chunk):
    rows = [structure(i, n) for i, n in enumerate([2, 1, 4, 3, 2])]
    values = dict(energy_reference="shifted", elastic_ion_mode="clamped",
                  shg_energy_reference="ipa", bse_resonant_reference="direct",
                  gap_method="spinor", config_type="displaced", configuration_type="frozen",
                  sample_id="α", group_id="cell", parent_id="base", method_id="pbe")
    rows[0].properties.update(values)
    rows[1].properties.update(field=[0., .2, 0.], total_charge=1.,
                              spins=[[0., 1., 0.]], reference_spins=[[1., 0., 0.]])
    rows[1].property_weights.update(field=0., total_charge=0., spins=0., reference_spins=0.,
                                    energy=0., forces=0.)
    rows[2].properties.update(gap_method=None, elastic_ion_mode=None)
    rows[3].property_weights.update(energy=2.25, forces=.5)
    rows[4] = replace(rows[4], pbc=(True, True, False), cell=np.diag([5., 6., 0.]))
    path = export(rows, tmp_path / "structures.h5", chunk)
    with h5py.File(path) as h:
        assert set(h["metadata"]) == set(core.HDF5_METADATA_FIELDS)
        assert all(ds.shape == (5,) for ds in h["metadata"].values())
        np.testing.assert_array_equal(h["structures/atom_ptr"][:], [0, 2, 3, 7, 10, 12])
        for key in ("energy", "forces"):
            np.testing.assert_array_equal(h["masks"][key][:], [1, 0, 1, 1, 1])
        if chunk:
            report = json.loads(h.attrs["metadata_json"])["writer_summary"]
            assert report["labels"]["energy"] == report["labels"]["forces"] == 4
            assert report["labels"]["spins"] == 0
    saved, plan = read_all(path)
    assert plan.split_info["group_overlap"] == []
    assert plan.train_indices.tolist() == [0, 3]
    assert plan.val_indices.tolist() == [1, 4]
    assert all(saved[0].properties[name] == value for name, value in values.items())
    assert saved[0].config_type == "displaced"
    assert saved[0].properties["response_family_id"] == "base"
    assert saved[0].properties["perturbation_id"] == "α"
    assert saved[0].properties["stress_method_id"] == "pbe"
    assert saved[1].properties["config_type"] == "cluster"
    for name in ("field", "total_charge", "spins", "reference_spins"):
        np.testing.assert_array_equal(saved[1].properties[name], rows[1].properties[name])
        assert saved[1].property_weights[name] == 0.
    assert {"forces", "energy"}.isdisjoint(saved[1].properties)
    assert saved[2].properties["gap_method"] == saved[2].properties["elastic_ion_mode"] == ""
    assert saved[3].property_weights["energy"] == 2.25
    assert saved[3].property_weights["forces"] == .5
    assert saved[4].properties["group_id"] == saved[4].properties["sample_id"] == "structure-4"
    assert saved[4].properties["domain"] == "periodic"
    assert rows[0].cell is None and "source" not in rows[0].properties


@pytest.mark.parametrize("chunk", [None, 2])
def test_mixed_energy_references_match_before_and_after_export(tmp_path, chunk):
    rows = [structure(i) for i in range(13)]
    rows[3].properties["energy_reference"] = "DFT"
    rows[6].properties["energy_reference"] = "DFT"
    rows[9].properties["energy_reference"] = ""
    rows[12].properties["energy_reference"] = "   "
    rows[1].properties["energy_reference"] = "held-out"
    train = [row for row in rows if row.properties["split"] == "train"]
    expected = core._fit_config_reference_offsets(train, [18], [0.])
    assert set(expected) == {"DFT"}
    path = export(rows, tmp_path / "references.h5", chunk)
    saved, plan = read_all(path)
    assert [saved[i].properties["energy_reference"] for i in (0, 9, 12)] == [""] * 3
    assert saved[1].properties["energy_reference"] == "held-out"
    assert core._fit_hdf5_reference_offsets(plan, [18], [0.]) == expected
    reloaded = [saved[i] for i in plan.train_indices]
    assert core._fit_config_reference_offsets(reloaded, [18], [0.]) == expected


@pytest.mark.parametrize("chunk", [None, 1, 2])
def test_late_orbitals_and_sparse_optical_labels(tmp_path, chunk):
    rows = [structure(i) for i in range(4)]
    rows[0].properties["static_polarizability_reduced"] = np.eye(3)
    rows[1].properties["optical_gap"] = 1.2
    rows[2].properties.update(orbital_hamiltonian=np.diag([-1., 2.]),
                              orbital_eigenvectors=np.eye(2), egap=2., egap_mask=False)
    sparse = np.diag([True, True, False])
    rows[3].properties.update(static_polarizability_reduced=np.where(sparse, 2., np.nan),
                              static_polarizability_reduced_mask=sparse, linear_retarded_eta_ev=.02,
                              band_edge_projection=np.array([1., 0.]))
    for channel in core._SUPERVISED_SPECTRA:
        tail = (3, 3, 3, 2) if channel == "shg" else (3, 3, 2)
        rows[3].properties[channel + "_energy"] = [0., .75]
        rows[3].properties[channel + "_spectrum"] = np.ones((2,) + tail)
        rows[3].properties[channel + "_spectrum_mask"] = np.array([True, False])
    rows[3].property_weights["bse_spectrum"] = .6
    path = export(rows, tmp_path / "response.h5", chunk)
    saved, plan = read_all(path)
    assert saved[1].properties["band_gap"] == 1.2 and "band_gap" not in saved[2].properties
    assert saved[0].properties["wavefunction_dim"] == 2
    assert "orbital_hamiltonian" not in saved[0].properties
    for key in core.HDF5_WAVEFUNCTION_LABELS:
        np.testing.assert_array_equal(saved[2].properties[key], rows[2].properties[key])
    for channel in core._SUPERVISED_SPECTRA:
        key = channel + "_spectrum"
        np.testing.assert_array_equal(plan.label_masks[key], [False, False, False, True])
        assert saved[3].properties[key + "_mask"][0].all()
        assert not saved[3].properties[key + "_mask"][1].any()
        np.testing.assert_array_equal(saved[3].properties[channel + "_energy"], [0., .75])
    assert saved[3].properties["linear_retarded_eta_ev"] == .02
    assert saved[0].properties["static_polarizability_reduced_mask"].all()
    np.testing.assert_array_equal(saved[3].properties["static_polarizability_reduced_mask"], sparse)
    assert "band_edge_projection" in saved[3].properties["quantum_record"].inputs
    assert saved[3].property_weights["bse_spectrum"] == .6
    counts = prep.hdf5_dataset_summary(path)["labels"]
    assert counts["static_polarizability_reduced"] == 2
    assert counts["shg_spectrum"] == 1
    assert counts == core.inspect_dataset_capabilities(path)["labels"]
    assert counts == prep.validate_neo_hdf5(path)["label_counts"]
    second = export(saved, tmp_path / "second.h5", 2)
    assert prep.hdf5_dataset_summary(second)["labels"] == counts


def test_extxyz_preserves_group_assignments(tmp_path):
    path = tmp_path / "atoms.extxyz"
    output = tmp_path / "atoms.h5"
    template = '1\nProperties=species:S:1:pos:R:3 energy=-1 group_id={} {} gap_method=spinor\nAr 0 0 0\n'
    path.write_text("".join(template.format(*item) for item in [
        ("g0", "split=train"), ("g1", "split=val"), ("g2", "split=test"), ("g2", ""),
    ]))
    assert prep.main(["dataset-extxyz", str(path), str(output)]) == 0
    saved, plan = read_all(output)
    assert plan.split_values == ("train", "val", "test", "test")
    assert all(row.properties["gap_method"] == "spinor" for row in saved)
    path.write_text(path.read_text() + template.format("g2", "split=train"))
    with pytest.raises(ValueError, match="Conflicting splits"):
        prep.extxyz_to_hdf5(str(path), str(output), overwrite=True)
    assert prep.main(["dataset-extxyz", str(path), str(output), "--overwrite", "--resplit"]) == 0
    assert len(set(read_all(output)[1].split_values[2:])) == 1


@pytest.mark.parametrize("chunk", [None, 1])
def test_write_failure_preserves_destination(tmp_path, chunk):
    path = tmp_path / "existing.h5"
    path.write_bytes(b"original")
    rows = [structure(0), structure(1)]
    rows[1].properties["forces"] = np.array([[1., 2., 3.]])
    with pytest.raises(FileExistsError):
        export(rows, path, chunk)
    with pytest.raises(ValueError, match="forces"):
        if chunk:
            prep.write_hdf5_dataset_stream(iter(rows), path, chunk_structures=chunk, overwrite=True)
        else:
            prep.write_hdf5_dataset(rows, path, overwrite=True)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("key,bad", [
    ("metadata/elastic_ion_mode", np.array([], dtype="S1")),
    ("metadata/config_type", np.array([b"a", b"b"])),
    ("metadata/source", np.arange(3)),
    ("metadata/split", None),
    ("structures/atom_ptr", [0, 2, 2, 6]),
    ("structures/positions", np.ones((5, 3))),
    ("structures/pbc", np.ones((3, 2))),
    ("masks/forces", [True, False]),
    ("masks/energy", [1., np.nan, 1.]),
    ("masks/strain", None),
    ("labels/forces", np.ones((3, 3))),
    ("labels/energy", np.ones((3, 1))),
    ("labels/stress", None),
])
def test_invalid_archive_fails_cli_validation(tmp_path, key, bad):
    path = export([structure(i) for i in range(3)], tmp_path / "invalid.h5", None)
    with h5py.File(path, "r+") as f:
        del f[key]
        if bad is not None:
            f[key] = bad
    report = tmp_path / "report.json"
    assert prep.main(["dataset-validate", path, "--output", str(report)]) != 0
    data = json.loads(report.read_text())
    assert data["valid"] is False and key in " ".join(data["errors"])
    if key.startswith(("metadata/", "structures/")):
        with pytest.raises(ValueError, match=key):
            core.prepare_hdf5_stream_plan(path, val_fraction=.2, seed=7)


def test_legacy_columns_can_be_absent(tmp_path):
    path = export([structure(i) for i in range(3)], tmp_path / "legacy.h5", 2)
    with h5py.File(path, "r+") as f:
        for name in ("gap_method", "bse_resonant_reference", "shg_energy_reference",
                     "config_type", "configuration_type", "elastic_ion_mode"):
            del f["metadata"][name]
    saved, _ = read_all(path)
    assert all(row.config_type == "Default" for row in saved)


def test_masked_input_and_sheet_coordinates(tmp_path):
    cell = np.array([[2., 0., 0.], [1., 2., 2.], [0., 0., 0.]])
    axes = np.array([[1., 0., 0.], [0., 1., 1.]]) / np.sqrt([[1.], [2.]])
    rows = [structure(0), replace(structure(1), cell=cell, pbc=(True, True, False))]
    rows[0].properties.update(field=[0., 1., 0.], field_mask=False)
    rows[1].properties.update(
        stiffness_sheet=np.array([[20., 2., 0.], [np.nan, 22., 0.], [np.nan, np.nan, 7.]]),
        stiffness_sheet_mask=np.triu(np.ones((3, 3), dtype=bool)), stiffness_sheet_frame=axes,
    )
    path = export(rows, tmp_path / "sheets.h5", 1)
    saved, plan = read_all(path)
    assert not plan.label_masks["field"].any()
    np.testing.assert_array_equal(saved[0].properties["field"], [0., 1., 0.])
    props = saved[1].properties
    result, mask = core._stiffness_sheet_to_model_frame(
        props["stiffness_sheet"], cell, rows[1].pbc, props["stiffness_sheet_mask"],
        frame=props["stiffness_sheet_frame"],
    )
    assert mask.all()
    np.testing.assert_allclose(result, [[20., 2., 0.], [2., 22., 0.], [0., 0., 7.]], atol=1.e-12)


def test_photon_grid_and_orbital_dimension_are_shared(tmp_path):
    rows = [structure(i) for i in range(2)]
    for i, cfg in enumerate(rows):
        cfg.properties.update(rpa_spectrum=np.zeros((2, 3, 3, 2)), rpa_energy=[0., 1. + i])
    with pytest.raises(ValueError, match="photon grid"):
        export(rows, tmp_path / "spectra.h5", 1)
    rows[1].properties["rpa_energy"] = [0., 1.]
    for i, cfg in enumerate(rows):
        cfg.properties.update(orbital_hamiltonian=np.eye(2 + i), orbital_eigenvectors=np.eye(2 + i))
    with pytest.raises(ValueError, match="dimension"):
        export(rows, tmp_path / "orbitals.h5", 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["missing_cell", "empty", "out_of_range", "incomplete_pair", "nonfinite"])
def test_failed_exports_leave_no_partial_file(tmp_path, kind):
    cfg = structure(0)
    if kind == "missing_cell":
        cfg.pbc = (True, False, False)
    elif kind == "out_of_range":
        cfg.atomic_numbers[0] = 65537
    elif kind == "incomplete_pair":
        cfg.properties["orbital_hamiltonian"] = np.eye(2)
    elif kind == "nonfinite":
        cfg.properties["energy"] = np.nan
    with pytest.raises(ValueError):
        export([] if kind == "empty" else [cfg], tmp_path / "missing.h5", 1)
    assert not list(tmp_path.iterdir())


def test_core_export_api_uses_the_installed_preparation_module():
    for name in core._DATASET_PREPARATION_EXPORTS:
        assert getattr(core, name) is getattr(prep, name)



def test_composite_retains_observation_axes_and_weights(tmp_path):
    rows = [structure(i) for i in range(3)]
    rows[2].properties.update(
        rpa_energy=np.array([0., 1.]), rpa_spectrum=np.ones((2, 3, 3, 2)),
        rpa_spectrum_mask=[True, False], band_edge_projection=np.array([0., 1.]),
        linear_retarded_eta_ev=.01,
    )
    rows[2].property_weights["forces"] = .25
    single = export(rows, tmp_path / "source.h5", 1)
    composite = tmp_path / "combined.h5"
    with h5py.File(single) as source, h5py.File(composite, "w") as target:
        target.attrs["schema_version"] = core.COMPOSITE_HDF5_SCHEMA_VERSION
        copied = prep._copy_canonical_payload(source, target)
        assert {"grids", "electronic", "weights"} <= set(copied)
    with h5py.File(composite) as handle:
        for i in range(3):
            example = prep._neo_viewer_canonical_example(
                handle, i, tier="tiny", relative_path=single, hdf5_sha256=prep.sha256_file(single),
                viewer_split="test",
            )
            assert ("rpa_spectrum" in example["available_labels"]) == (i == 2)
    restored = list(core.iter_hdf5_configurations(composite))
    assert restored[2].property_weights["forces"] == .25
    np.testing.assert_array_equal(restored[2].properties["rpa_energy"], [0., 1.])
    assert restored[2].properties["linear_retarded_eta_ev"] == .01


def test_boundary_dimensions_match_the_manifest(tmp_path):
    rows = [replace(structure(rank), cell=np.diag([5.] * rank + [0.] * (3 - rank)),
                    pbc=tuple(axis < rank for axis in range(3))) for rank in range(4)]
    rows[1].properties["stress_wire"] = np.diag([1., 0., 0.])
    rows[2].properties["stress_sheet"] = np.diag([1., 1., 0.])
    rows[3].properties.update(stress=np.eye(3), method_id="PBE", stress_convention="tensile")
    path = export(rows, tmp_path / "domains.h5", 2)
    _, plan = read_all(path)
    caps = core.inspect_dataset_capabilities(path)
    manifest = core.inspect_dataset_manifest(path)
    assert caps["domain_counts"] == manifest.domain_counts == dict.fromkeys(range(4), 1)
    assert caps["zero_vacuum_sheet_count"] == manifest.zero_vacuum_sheet_count == 1
    for rank, label in enumerate(("stress_wire", "stress_sheet", "stress"), 1):
        assert caps["labels"][label] == 1
        assert np.flatnonzero(plan.label_masks[label]).tolist() == [rank]



def test_all_fixed_label_shapes_and_optional_columns(tmp_path):
    rows = [replace(structure(i, i + 1), pbc=tuple(axis < i for axis in range(3)),
                    cell=np.diag([5.] * i + [0.] * (3 - i))) for i in range(4)]
    ranks = {"stress_sheet": 2, "stress_wire": 1, "binding_energy_areal": 2, "stiffness_sheet": 2}
    for name, shape in core.HDF5_STRUCTURE_LABELS.items():
        rows[ranks.get(name, 3)].properties[name] = np.ones(shape)
    for name, shape in core.HDF5_ATOM_LABELS.items():
        rows[3].properties[name] = np.zeros((4,) + shape)
    rows[3].properties.update(total_charge=0., spins=np.eye(3)[[0, 1, 2, 0]],
                              reference_spins=np.eye(3)[[2, 1, 0, 2]])
    columns = {key: "probe-" + key for key in core.HDF5_METADATA_FIELDS}
    columns.update(split="train", elastic_ion_mode="clamped", bse_resonant_reference="direct",
                   shg_energy_reference="ipa", stress_convention="tensile")
    rows[3].properties.update(columns)
    path = export(rows, tmp_path / "targets.h5", 2)
    saved, plan = read_all(path)
    for name in core.HDF5_METADATA_FIELDS:
        assert saved[3].properties[name] == columns[name]
    for name in (*core.HDF5_STRUCTURE_LABELS, *core.HDF5_ATOM_LABELS):
        rank = ranks.get(name, 3)
        np.testing.assert_array_equal(saved[rank].properties[name], rows[rank].properties[name])
        np.testing.assert_array_equal(
            plan.label_masks[name], [name in row.properties for row in rows], err_msg=name,
        )


def test_interrupted_stream_does_not_replace_existing_archive(tmp_path):
    path = tmp_path / "run.h5"
    export([structure(0), structure(1)], path, 1)
    original = path.read_bytes()

    def interrupted():
        yield structure(2)
        raise RuntimeError("stream interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        prep.write_hdf5_dataset_stream(interrupted(), path, chunk_structures=1, overwrite=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_validation_finds_cross_partition_identifiers(tmp_path):
    rows = [structure(0), structure(1)]
    for row in rows:
        row.properties.update(sample_id="same", response_family_id="perturbations")
    path = export(rows, tmp_path / "mixed.h5", None)
    report = prep.validate_neo_hdf5(path)
    assert not report["valid"]
    assert any("sample_id" in message for message in report["errors"])
    assert any("response families" in message for message in report["errors"])
