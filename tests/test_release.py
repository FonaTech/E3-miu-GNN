"""Run the complete physics and pipeline checks through the documented CLI."""
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """Use the same data, precision, seed and backend selection as self-test."""
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("kernel") / "results.json"
    command = [
        sys.executable, str(root / "E3_miu_GNN.py"), "self-test",
        "--data-pipeline", "--seed", "7", "--output", str(output),
    ]
    run = subprocess.run(command, cwd=root, check=False, capture_output=True, text=True)
    if not output.is_file():
        pytest.fail(f"Self-test returned {run.returncode} without a report.\n{run.stderr}")
    result = json.loads(output.read_text(encoding="utf-8"))
    failed = {k: result["checks"][k] for k, ok in result["passed"].items() if not ok}
    assert run.returncode == 0 and result["all_passed"] and not failed, (failed, run.stderr)
    return result


def test_complete_physics_report(report):
    """A quick-only invocation must never stand in for the extended suite."""
    required = {
        "rotation_polarizability", "reflection_polarizability", "time_reversal_energy",
        "time_reversal_effective_field", "force_finite_difference", "wire_gaussian_direct_energy",
        "wire_point_relabel_energy", "v3_min_eigenvalue", "v4_exchange_splitting",
        "shg_moment_static_fp64",
    }
    assert required <= report["checks"].keys()
    assert report["passed"].keys() == report["checks"].keys()


def test_every_physics_threshold(report):
    """Check every returned residual, including criteria with a lower bound."""
    lower = set(report["lower_bound_checks"])
    assert lower <= report["checks"].keys()
    for name, value in report["checks"].items():
        limit = report["thresholds"][name]
        assert math.isfinite(value) and math.isfinite(limit), name
        if name in lower:
            assert value >= limit, (name, value, limit)
        else:
            assert value <= limit, (name, value, limit)


def test_pipeline_inputs_and_outputs(report):
    """Compare the two input formats on each backend that the driver used."""
    pipeline = report["data_pipeline"]
    assert pipeline["cli_train_mapping"] and pipeline["elastic_cli_gui_mapping"]
    values = pipeline["canonical_extxyz_and_supplements"]
    assert {"torch.h5", "torch.xyz"} <= values.keys()
    for backend in {key.split(".")[0] for key in values}:
        assert values[f"{backend}.h5"] == pytest.approx(values[f"{backend}.xyz"])
