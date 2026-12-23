"""Check the experimental partitions, interrupted fits and read-only replay."""
import json
import subprocess
import sys

import pytest

from tools.benchmarks import run


def test_plan_without_data(tmp_path):
    result = subprocess.run(
        [sys.executable, str(run.HERE / "run.py"), "--plan"],
        cwd=tmp_path, capture_output=True, text=True, check=True)
    assert not list(tmp_path.iterdir())
    assert len(result.stdout.splitlines()) == 55
    assert "short-ethanol_mace_27" in result.stdout


def test_distinct_fits_and_weights(tmp_path):
    jobs = list(run.steps(run.TASKS, tmp_path, None))
    products = [p for job in jobs for p in job.products]
    assert len(products) == len(set(products))
    assert len([p for p in products if p.endswith("_best.pt")]) == 51
    assert len([p for p in products if p.endswith("_last.pt")]) == 51
    assert len([p for p in products if p.endswith(".pt")]) == 121
    assert sum("short-" in j.label for j in jobs) == 9
    assert all("malonaldehyde" not in j.label for j in jobs if "short-" in j.label)
    assert all(f"water/water-static-{s}.pt" in products for s in (7, 17, 27, 37))


def test_molecular_replay_reads_original_without_training(tmp_path, monkeypatch):
    output, original = tmp_path / "out", tmp_path / "states"
    output.mkdir()
    job = next(run.steps(["qm7x"], tmp_path, original))
    for f in job.products:
        (original / f).parent.mkdir(parents=True, exist_ok=True)
        (original / f).write_bytes(b"{}")
    monkeypatch.setattr(run, "command", lambda *a: pytest.fail("unexpected training"))
    result = run.run_step(job, output, original)
    assert result == {f: run.digest(original / f) for f in job.products}
    (output / job.products[0]).write_bytes(b"changed")
    assert (original / job.products[0]).read_bytes() == b"{}"


def test_periodic_replay_passes_selected_states(tmp_path):
    original = tmp_path / "original"
    water, nickel, crystals = run.steps(["water", "nio", "born"], tmp_path, original)
    assert water.arguments[-3:] == ("--rescore", original / "water-response-fit.json", original / "water")
    for job in (nickel, crystals):
        assert job.arguments[-1] == "--rescore"
        assert len(job.inputs) == 6


def test_interrupted_fit_keeps_earlier_weights(tmp_path, monkeypatch):
    job = next(run.steps(["born"], tmp_path, None))
    previous = tmp_path / "earlier.pt"
    previous.write_bytes(b"existing")

    def interrupted(work, *args):
        (work / "partial.pt").write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "command", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run.run_step(job, tmp_path, None)
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_bytes() == b"existing"


def test_resume_validates_every_finished_product(tmp_path, monkeypatch):
    out = tmp_path / "results"
    argv = ["run.py", "--tasks", "water", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run, "prepare", lambda *args: None)
    attempts = []

    def water(directory, *args):
        attempts.append(True)
        for name in next(run.steps(["water"], tmp_path, None)).products:
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_bytes(b"{}")

    monkeypatch.setattr(run, "command", water)
    run.main()
    with pytest.raises(SystemExit):
        run.main()
    argv.append("--resume")
    run.main()
    assert len(attempts) == 1
    assert "water-response-fit.json" in json.loads((out / "progress.json").read_text())["reports"]
    (out / "water" / "water-static-37.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Saved files changed"):
        run.main()

def test_extended_protocols(tmp_path):
    jobs = list(run.steps(["matched", "standard", "joint"], tmp_path, tmp_path/"source"))
    assert len(jobs) == 19
    assert all("600" in j.arguments and j.program=="rmd17.py" for j in jobs[:12])
    assert all("standard" in j.arguments and j.program=="qm7x.py" for j in jobs[12:18])
    assert "--coupled" in jobs[-1].arguments and "--rescore" in jobs[-1].arguments
    assert len(jobs[-1].inputs) == 3


def test_cross_tier_evaluation_matches_observations(monkeypatch):
    from dataclasses import replace
    import numpy as np
    monkeypatch.syspath_prepend(str(run.HERE))
    import qm7x_summary as summary

    ref = summary.fit.Sample(0, "m", "s", np.array([1, 1]), np.array([[0., 0., 0.], [1., 0., 0.]]),
                             np.zeros(2), np.zeros(3), np.eye(3))
    tiny = {"test": [ref]}
    shared = replace(ref, row=14)
    extra = replace(ref, row=3, sample="another")
    assert summary.shared_test(tiny, {"test": [extra, shared]})[0].row == 14
    for inconsistent in ({"train": [shared]}, {"test": [extra]},
                         {"test": [replace(shared, group="other")]},
                         {"test": [replace(shared, alpha=2 * ref.alpha)]}):
        with pytest.raises(ValueError):
            summary.shared_test(tiny, inconsistent)


def test_timing_plots_preserve_local_comparisons(monkeypatch):
    monkeypatch.syspath_prepend(str(run.PLOT.parent))
    import plot_scaling

    steps = [1., 3., 2.]
    rows = [dict(backend="cpu", stage=stage, task=task, steps_ms=steps,
                 atoms=n, median_ms=2.)
            for n in (32, 128) for task in ("forces", "train") for stage in ("ground", "coupled")]
    data = {"repeats": 3, "rows": rows}
    assert len(plot_scaling.series(data)[0]) == len(rows)
    references = [dict(v, stage="mace") for v in rows if v["stage"] == "ground"]
    rows.extend(references)
    values, _ = plot_scaling.series(data)
    assert ("ground", "forces", "mace", 32) in values
    assert all(stage == "ground" for stage, _, backend, _ in values if backend == "mace")
    rows.pop()
    with pytest.raises(ValueError, match="Missing"):
        plot_scaling.series(data)


def test_validation_windows_are_disjoint(monkeypatch):
    monkeypatch.syspath_prepend(str(run.PLOT.parent))
    import plot_validation

    intervals = [dict(start=i+1, stop=i+50, median_force_mae_eV_A=.125) for i in range(0, 600, 50)]
    fit = {"runs": [dict(seed=seed, validation_windows=intervals) for seed in (7, 17, 27)]}
    x, y = plot_validation.windows(fit)
    assert (x[0], x[-1]) == (25.5, 575.5)
    assert y.shape == (3, 12) and (y == 125).all()
    intervals[-1]["start"] -= 1
    with pytest.raises(ValueError, match="interval"):
        plot_validation.windows(fit)
