"""Fit the models in Section 5.9 or recompute their test results from saved states."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLOT = ROOT / "docs/assets/scripts/plot_benchmarks.py"
CORE = ("rmd17", "qm7x", "water", "nio", "born")
TASKS = CORE + ("matched", "standard", "joint")
SEEDS = (7, 17, 27)


@dataclass(frozen=True)
class Step:
    label: str
    program: str
    arguments: tuple
    products: tuple
    inputs: tuple = ()


def steps(tasks, data, replay):
    """Each subprocess uses the same seed, precision and thread count as the individual commands."""
    archive = data / "neo_tiny_l1_l2_l3.h5"
    for key, targets, models in (
        ("rmd17", ("ethanol", "malonaldehyde"), ("e3_2", "e3_3", "mace")),
        ("short", ("ethanol",), ("e3_2", "e3_3", "mace")),
        ("qm7x", ("qm7x",), ("e3", "mace")),
        ("matched", ("ethanol", "malonaldehyde"), ("e3_3", "mace2")),
        ("standard", ("qm7x",), ("e3", "mace")),
    ):
        task = "rmd17" if key == "short" else key
        if task not in tasks:
            continue
        driver = {"matched": "rmd17", "standard": "qm7x"}.get(task, task)
        for seed in SEEDS:
            for molecule in targets:
                for model in models:
                    tag = f"{molecule}_{model}_{seed}"
                    products = tuple(f"{key}/{tag}{end}" for end in (
                        "_history.json", "_indices.json", "_best.pt", "_last.pt", ".json"))
                    args = ("--data", data, "--out", key, "--models", model, "--seeds", str(seed))
                    if driver == "rmd17":
                        args += ("--molecules", molecule)
                    if key == "matched":
                        args += ("--epochs", "600", "--threads", "1")
                    if key == "standard":
                        args += ("--tier", "standard")
                    if key == "short":
                        args += ("--threads", "1", "--cutoff", "1.8")
                    yield Step(f"{key}-{tag}", f"{driver}.py", args, products)
    if "water" in tasks:
        states = tuple(f"water/water-static-{s}.pt" for s in (7, 17, 27, 37))
        report = "water-response-fit.json"
        args = (archive, "--out", report)
        if replay:
            args += ("--rescore", replay / report, replay / "water")
        else:
            args += ("--save-states", "water")
        yield Step("water", "water.py", args, (report, *states), states if replay else ())
    if "joint" in tasks:
        states = tuple(f"joint/coupled-{s}.pt" for s in SEEDS)
        args = ("--data", data / "nio", "--out", "joint", "--coupled", "--threads", "1")
        if replay:
            args += ("--rescore",)
        yield Step("joint", "nio.py", args, ("joint/nio-coupled.json", *states), states if replay else ())
    for name, modes, args in (
        ("nio", ("spin", "geometry"), ("--data", data / "nio")),
        ("born", ("site", "local"), (archive,)),
    ):
        if name not in tasks:
            continue
        states = tuple(f"{name}/{mode}-{s}.pt" for mode in modes for s in SEEDS)
        args += ("--out", name)
        if replay:
            args += ("--rescore",)
        yield Step(name, name + ".py", args, (f"{name}/{name}.json", *states), states if replay else ())


def prepare(tasks, data, download):
    """Check all required archives before the first optimization step."""
    if "rmd17" in tasks or "matched" in tasks:
        import rmd17
        for filename in rmd17.FILES:
            rmd17.inputs(data, filename, download)
    if set(tasks).intersection(("water", "born", "qm7x", "standard")):
        import qm7x
        qm7x.archive(data, download)
    if "standard" in tasks:
        import qm7x
        qm7x.archive(data, download, "standard")
    if "nio" in tasks or "joint" in tasks:
        import nio
        with tempfile.TemporaryDirectory() as tmp:
            nio.dataset(data / "nio", Path(tmp), download)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def command(directory, log, script, *args):
    with log.open("a", encoding="utf-8") as stream:
        try:
            subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=directory,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{script} failed. See {log}") from error


def run_step(step, out, replay):
    """An interrupted fit leaves no selected weights in the results directory."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        copying = step.products if replay and step.label not in TASKS else step.inputs
        for name in copying:
            (work / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(replay / name, work / name)
        if copying != step.products:
            command(work, out / "logs" / (step.label + ".log"), step.program, *step.arguments)
        hashes = {name: digest(work / name) for name in step.products}
        for name in step.products:
            if name.endswith(".json"):
                json.loads((work / name).read_text(encoding="utf-8"))
        for name in step.products:
            target = out / name
            target.parent.mkdir(exist_ok=True, parents=True)
            (work / name).replace(target)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--download", action="store_true", help="Fetch missing reference inputs")
    parser.add_argument("--plan", action="store_true", help="Show the stages without opening any files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue a training run at a completed fit")
    mode.add_argument("--rescore", type=Path, help="Read saved fits and write results to a new directory")
    args = parser.parse_args()
    out, data = args.out.resolve(), args.data.resolve()
    replay = args.rescore.resolve() if args.rescore else None
    tasks = tuple(t for t in TASKS if t in args.tasks)
    jobs = list(steps(tasks, data, replay))
    if args.plan:
        for i, job in enumerate(jobs, 1):
            print(f"{i}/{len(jobs)} {job.label}")
        return
    if replay and (not replay.is_dir() or out == replay or out.is_relative_to(replay)):
        parser.error("Supply an existing fit directory and a separate destination")
    progress = out / "progress.json"
    sources = sorted(HERE.glob("*.py")) + [ROOT / "E3_miu_GNN.py", ROOT / "Datasets_Preparation.py",
                                          PLOT.with_name("measure_water_response.py"),
                                          PLOT.with_name("plot_validation.py"), PLOT]
    protocol = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    if args.resume:
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state["replay"] or state["sources"] != protocol or state["tasks"] != list(tasks):
            parser.error("Use the same task list and code as the original training run")
    else:
        if out.exists() and any(out.iterdir()):
            parser.error("Choose an empty output directory or resume a training run")
        (out / "logs").mkdir(parents=True)
        state = dict(tasks=tasks, replay=bool(replay), sources=protocol, completed={})
        save(progress, state)
    prepare(tasks, data, args.download)
    for i, job in enumerate(jobs, 1):
        print(f"{i}/{len(jobs)} {job.label}", flush=True)
        previous = state["completed"].get(job.label)
        if previous is not None:
            if previous != {name: digest(out / name) for name in job.products}:
                raise ValueError(f"Saved files changed for {job.label}")
            continue
        state["completed"][job.label] = run_step(job, out, replay)
        save(progress, state)
    for key in ("rmd17", "qm7x"):
        if key in tasks:
            extra = ("--short", "short") if key == "rmd17" else ()
            print(f"Scoring {key}", flush=True)
            command(out, out / "logs" / f"{key}-scores.log", f"{key}_summary.py",
                    "--data", data, "--out", key, *extra)
    for key, script, flags in (("matched", "rmd17", ("--matched",)),
                               ("standard", "qm7x", ("--tier", "standard", "--tiny-test"))):
        if key in tasks:
            command(out, out / "logs" / f"{key}-scores.log", f"{script}_summary.py",
                    "--data", data, "--out", key, *flags)
    if set(CORE).issubset(tasks):
        command(out, out / "logs/figure.log", PLOT, "--results", out,
                "--output", out / "fitted-errors.png")
    if "matched" in tasks:
        command(out, out / "logs/validation-figure.log", PLOT.with_name("plot_validation.py"),
                "--input", "matched/rmd17.json", "--out", "validation-forces.png")
    state["reports"] = {str(p.relative_to(out)): digest(p) for p in (
        out / {"water": "water-response-fit.json", "joint": "joint/nio-coupled.json",
               "matched": "matched/rmd17.json", "standard": "standard/qm7x.json"}.get(key, f"{key}/{key}.json")
        for key in tasks)}
    save(progress, state)
    print(f"Complete. Results in {out}")


if __name__ == "__main__":
    main()
