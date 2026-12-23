"""Selection, force errors and a radial scan of a distorted argon tetrahedron.

    python examples/argon.py --fit --controls --response
    python docs/assets/scripts/measure_cluster.py --run-dir build/cluster-example

Use --record docs/assets/generated/cluster-selection.json to redraw the panels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def criteria(path: Path) -> dict:
    history = json.loads(path.read_text())
    energy = np.asarray(history["energy_mae"], dtype=float)
    force = np.asarray(history["force_mae"], dtype=float)
    loss = np.asarray(history["val_loss"], dtype=float)
    train = np.asarray(history["train_loss"], dtype=float)
    if (np.stack((energy, force, loss, train)) <= 0).any():
        raise ValueError("The logarithmic plots require positive histories")
    if not np.isfinite([energy, force, loss, train]).all():
        raise ValueError("A validation record contains nonfinite entries")
    # The two numerical scales have different units, eV/atom and eV/angstrom.
    score = (energy / 0.05 + force / 0.05) / 2
    return dict(
        epoch=np.arange(1, len(loss)+1).tolist(),
        energy_mae_eV_per_atom=energy.tolist(),
        force_mae_eV_per_angstrom=force.tolist(),
        training_loss=train.tolist(),
        validation_loss=loss.tolist(),
        validation_score=score.tolist(),
        loss_epoch=int(np.argmin(loss))+1,
        score_epoch=int(np.argmin(score))+1,
    )


def measure(run: Path) -> dict:
    import torch
    from ase.calculators.lj import LennardJones
    from ase.io import read

    sys.path.insert(0, str(ROOT))
    from e3mu import E3MUCalculator, load_checkpoint

    torch.set_num_threads(1)
    folder = run / "train" / "model"
    records = criteria(folder / "multitask_metrics_history.json")
    controls = {}
    for schedule in ("flat", "warmup-cosine"):
        comparison = {}
        for kind in ("xyz", "h5"):
            trial = run / f"{kind}-{schedule}" / "train/model"
            trial_record = criteria(trial / "multitask_metrics_history.json")
            loc = trial_record["score_epoch"]-1
            comparison[kind] = {"epoch": loc+1, "score": trial_record["validation_score"][loc]}
        controls[schedule] = comparison
    flat = run / "xyz-flat/train/model"
    control = criteria(flat / "multitask_metrics_history.json")
    frames = read(run / "clusters.extxyz", ":")
    test = [a for a in frames if a.info["split"] == "test"]
    if len(test) != 2 or test[0].get_chemical_formula() != "Ar4":
        raise ValueError("Expected the two held-out Ar4 frames of the cluster example")
    start = test[0].get_positions()
    direction = start - start.mean(axis=0)
    radius = float(np.linalg.norm(direction))
    direction /= radius
    offsets = np.arange(-20, 61) / 200.0
    step = 1.e-4
    sample = test[0].copy()
    separation = start[None, :, :] - start[:, None, :]
    distances = np.linalg.norm(separation, axis=-1)
    if distances.max() * (1.0 + offsets.max()/radius) >= 5.0:
        raise ValueError("The deformation must keep all six pairs within the cutoff")

    def observe(q):
        sample.positions = start + q * direction
        energy = sample.get_potential_energy()
        force = np.sum(sample.get_forces() * direction)
        return float(energy), float(force)

    def scan(calc):
        sample.calc = calc
        energies, forces = np.array([observe(q) for q in offsets]).T
        numerical = (observe(-step)[0] - observe(step)[0]) / (2 * step)
        at_minimum = observe(equilibrium)
        center = int(np.flatnonzero(offsets == 0)[0])
        roots = []
        for i in np.flatnonzero((forces[1:] <= 0.) & (forces[:-1] > 0.)):
            left, right = offsets[i], offsets[i+1]
            for _ in range(22):
                mid = .5*(left + right)
                if observe(mid)[1] > 0.:
                    left = mid
                else:
                    right = mid
            roots.append(float(.5*(left+right)))
        return dict(minima_angstrom=roots, energy_eV=energies.tolist(), radial_force_eV_per_angstrom=forces.tolist(),
                    energy_at_reference_minimum_eV=at_minimum[0],
                    force_at_reference_minimum_eV_per_angstrom=at_minimum[1],
                    central_force_eV_per_angstrom=numerical,
                    difference_eV_per_angstrom=float(abs(numerical - forces[center])))

    # Under uniform dilation every pair length has the same scale factor.
    pairs = distances[np.triu_indices(len(start), 1)]
    a, b = ((3.4 / pairs) ** power for power in (12, 6))
    k12, k6 = float(a.sum()), float(b.sum())
    scale = 1.0 + offsets / radius
    shift = len(pairs) * ((3.4/5.)**12 - (3.4/5.)**6)
    exact = 0.04 * (k12 / scale**12 - k6 / scale**6 - shift)
    radial_force = 0.24 * (2*k12 / scale**13 - k6 / scale**7) / radius
    equilibrium = radius * ((2*k12/k6)**(1./6.) - 1.0)
    results = {"reference": scan(LennardJones(epsilon=0.01, sigma=3.4, rc=5.0))}
    np.testing.assert_allclose(results["reference"]["energy_eV"], exact, rtol=0, atol=1.e-13)
    np.testing.assert_allclose(results["reference"]["radial_force_eV_per_angstrom"],
                               radial_force, rtol=0, atol=1.e-13)
    np.testing.assert_allclose(results["reference"]["force_at_reference_minimum_eV_per_angstrom"],
                               0., rtol=0, atol=1.e-13)
    results["reference"].update(
        radius_angstrom=radius, sum12=k12, sum6=k6, equilibrium_angstrom=equilibrium)
    for criterion, directory, history in (("control", flat, control), ("fit", folder, records)):
        epoch = history["score_epoch"]
        model = load_checkpoint(directory / f"epoch_{epoch:04d}.pt")
        model.cfg.dtype = "float64"
        calculator = E3MUCalculator(model.double(), device="cpu", model_mode="ground_only")
        results[criterion] = scan(calculator)
    metrics = {}
    for name in ("test", "h5test", "control-test", "response-test", "joint-test"):
        path = run / f"{name}.json"
        if path.exists():
            metrics[name] = json.loads(path.read_text())["metrics"]
    baseline = {"forces": float(np.abs(np.concatenate([a.get_forces() for a in test])).mean())}
    if (run / "response.h5").exists():
        import h5py
        with h5py.File(run / "response.h5", "r") as archive:
            mask = archive["metadata/split"].asstr()[:] == "test"
            for key in ("dipole", "charges"):
                values = archive["labels"][key][:].reshape(len(frames), -1)
                keep = mask & (archive["masks"][key][:] > 0)
                baseline[key] = float(np.abs(values[keep]).mean())
    return dict(
        controls=controls, control_history=control, metrics=metrics, zero_mae=baseline,
        kernel_sha256=hashlib.sha256((ROOT/"E3_miu_GNN.py").read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference="ASE Lennard-Jones, epsilon 0.01 eV, sigma 3.4 angstrom, cutoff 5 angstrom",
        group=sample.info["group_id"], positions_angstrom=start.tolist(),
        direction=direction.tolist(), offset_angstrom=offsets.tolist(),
        central_step_angstrom=step, validation=records, scan=results,
    )


def plot(data: dict, target: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    from matplotlib.patches import Rectangle, ConnectionPatch

    navy, teal, coral, purple = "#153B50", "#18757E", "#D98262", "#7B6A9B"
    gray, pale = "#628293", "#E2EBEF"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 10.0, "text.color": navy, "axes.labelcolor": navy,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": navy, "axes.linewidth": .85,
        "xtick.color": navy, "ytick.color": navy, "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.fontsize": 9.0, "legend.handlelength": 2.1,
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })
    fig, grid = plt.subplots(2, 2, figsize=(10.8, 7.3))
    fig.subplots_adjust(left=.102, right=.97, bottom=.092, top=.895, wspace=.33, hspace=.70)
    a, b, c, d = grid.flat
    for ax, letter, title in zip(
        grid.flat, "abcd",
        ("Selection in the compact model", "Validation of the force fit",
         "Uniform expansion", "Radial force and equilibrium"),
        strict=True,
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=pale, linewidth=.72)
        ax.text(-.176, 1.157, letter, transform=ax.transAxes,
                weight="bold", size=13.8, color=teal)
        ax.text(-.068, 1.157, title, transform=ax.transAxes, weight="bold", size=11.9)
    h = data["control_history"]
    epochs = np.asarray(h["epoch"])
    for key, color, line, label in (("loss", purple, "--", "Validation loss"),
                                    ("score", teal, "-", "Selection score")):
        y = np.asarray(h["validation_"+key])
        position = h[key+"_epoch"]
        a.plot(epochs, y / y.min(), lw=1.85, ls=line, color=color, label=label)
        a.axvline(position, ymax=.765, lw=.95, color=color, ls=(0, (2, 2)), zorder=0)
        a.scatter(position, 1., s=53, color=color, ec="white", zorder=4)
        a.annotate(str(position), (position, 1.), xytext=(-7, -2),
                   ha="right", va="center", textcoords="offset points",
                   color=color, weight="bold", size=9.8)
    a.set(yscale="log", ylabel="Value divided by its minimum", ylim=(.68, 83))
    a.set_yticks([1, 2, 5, 10, 20, 50], labels=["1", "2", "5", "10", "20", "50"])
    a.yaxis.set_minor_locator(NullLocator())
    a.legend(loc="upper right", handletextpad=.55)
    h = data["validation"]
    epochs = np.asarray(h["epoch"])
    for key, color, marker, label in (
        ("energy_mae_eV_per_atom", navy, "o", "Energy per atom"),
        ("force_mae_eV_per_angstrom", coral, "D", "Force component"),
    ):
        b.plot(epochs, np.asarray(h[key])/.05, color=color, marker=marker, ms=3.3,
               lw=1.35, markevery=12, label=label)
    b.set(yscale="log", ylabel="Mean absolute error / task scale")
    b.legend(loc="upper right", handletextpad=.55)
    a.set(xlabel="Training epoch", xlim=(0, 51), xticks=[1, 10, 20, 30, 40, 50])
    b.set(xlabel="Training epoch", xlim=(0, 183), xticks=[1, 30, 60, 90, 120, 150, 180])
    q = np.asarray(data["offset_angstrom"])
    for ax in (c, d):
        ax.axvline(0, lw=1, color=gray, ls=(0, (2, 2)))
        ax.set(xlabel=r"Radial displacement  $q$  (Å)", xlim=(-.105, .305))
        ax.xaxis.set_major_locator(FixedLocator([-.1, 0, .1, .2, .3]))
    d.axhline(0., color=gray, lw=.8)
    for kind, color, ls, marker in (("reference", navy, "-", ""),
                                     ("control", purple, "--", "s"),
                                     ("fit", teal, "--", "o")):
        curve = data["scan"][kind]
        label = {"reference": "Lennard–Jones", "control": "Compact model", "fit": "Force fit"}[kind]
        for ax, key in ((c, "energy_eV"), (d, "radial_force_eV_per_angstrom")):
            y = np.asarray(curve[key])*1000.
            ax.plot(q, y, ls=ls, lw=1.85, color=color, label=label, marker=marker,
                    mfc="white", mec=color, mew=1.1, ms=4.1, markevery=10)
    equilibrium = data["scan"]["reference"]["equilibrium_angstrom"]
    fit = data["scan"]["fit"]["minima_angstrom"][0]
    for ax in (c, d):
        ax.axvline(equilibrium, ymin=0, ymax=.46, lw=1., color=navy, ls=(0, (2, 2)), zorder=0)
        ax.axvline(fit, ymin=0, ymax=.46, lw=1., color=teal, ls=(0, (2, 2)), zorder=0)
    for point, color in ((equilibrium, navy), (fit, teal)):
        d.scatter(point, 0., s=36, color=color, ec="white", lw=.9, zorder=5)
    c.set_ylabel("Cluster energy (meV)")
    d.set_ylabel("Projected force (meV/Å)")
    c.legend(loc="upper right", handletextpad=.55)
    zoom = d.inset_axes([.55, .58, .41, .37])
    zoom.set_xlim(.22, .284)
    zoom.set_ylim(-6., 8.)
    zoom.tick_params(labelsize=8., length=2.)
    zoom.set_xticks([.23, .25, .27])
    zoom.set_yticks([-5, 0, 5])
    zoom.axhline(0., color=gray, lw=.65)
    for kind, point, color, line in (("reference", equilibrium, navy, "-"),
                                      ("fit", fit, teal, "--")):
        y = 1000. * np.asarray(data["scan"][kind]["radial_force_eV_per_angstrom"])
        zoom.plot(q, y, c=color, lw=1.65, ls=line)
        zoom.scatter(point, 0., s=36, color=color, ec="white", lw=.85, zorder=5)
    for spine in zoom.spines.values():
        spine.set_visible(True)
        spine.set(edgecolor=gray, linewidth=.65)
    d.add_patch(Rectangle((.22, -6.), .064, 14., lw=.7, edgecolor=gray, facecolor="none"))
    d.add_artist(ConnectionPatch((.284, 8.), (.284, -6.), d.transData,
                                 zoom.transData, lw=.7, color=gray))
    d.set_ylim(-16., 156.)
    fig.savefig(target, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Directory of the extended XYZ example")
    source.add_argument("--record", type=Path, help="Plot the stored measurements")
    parser.add_argument("--out-dir", type=Path, default=Path("build/cluster-selection"))
    args = parser.parse_args()
    if args.record:
        data = json.loads(args.record.read_text())
    else:
        data = measure(args.run_dir)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    stem = args.out_dir / "cluster-selection"
    if not args.record:
        stem.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    plot(data, stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
