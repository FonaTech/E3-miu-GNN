"""Compare checkpoint selection and a radial force in the Ar4 example.

Run after the extended XYZ fit in docs/TRAINING_AND_VALIDATION.md.
    python3 docs/assets/scripts/measure_cluster.py --run-dir build/cluster-example

To plot the supplied measurements without fitting, use
    python3 docs/assets/scripts/measure_cluster.py \
        --record docs/assets/generated/cluster-selection.json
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
        return dict(energy_eV=energies.tolist(), radial_force_eV_per_angstrom=forces.tolist(),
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
    for criterion in ("loss", "score"):
        epoch = records[criterion+"_epoch"]
        model = load_checkpoint(folder / f"epoch_{epoch:04d}.pt")
        model.cfg.dtype = "float64"
        calculator = E3MUCalculator(model.double(), device="cpu", model_mode="ground_only")
        results[criterion] = scan(calculator)
    return dict(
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
        ("Two criteria for the same fit", "Error in energy and force",
         "Energy under uniform expansion", "Force along the expansion"),
        strict=True,
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=pale, linewidth=.72)
        ax.text(-.176, 1.157, letter, transform=ax.transAxes,
                weight="bold", size=13.8, color=teal)
        ax.text(-.068, 1.157, title, transform=ax.transAxes, weight="bold", size=11.9)
    h = data["validation"]
    epochs = np.asarray(h["epoch"])
    for key, color, line, label in (("loss", purple, "--", "Validation loss"),
                                    ("score", teal, "-", "Selection score")):
        y = np.asarray(h["validation_"+key])
        position = h[key+"_epoch"]
        a.plot(epochs, y / y.min(), lw=1.85, ls=line, color=color, label=label)
        for ax in (a, b):
            ax.axvline(position, ymax=.765, lw=.95, color=color, ls=(0, (2, 2)), zorder=0)
        a.scatter(position, 1., s=53, color=color, ec="white", zorder=4)
        a.annotate(str(position), (position, 1.), xytext=(-7, -2),
                   ha="right", va="center", textcoords="offset points",
                   color=color, weight="bold", size=9.8)
    a.set(yscale="log", ylabel="Value divided by its minimum", ylim=(.68, 83))
    a.set_yticks([1, 2, 5, 10, 20, 50], labels=["1", "2", "5", "10", "20", "50"])
    a.yaxis.set_minor_locator(NullLocator())
    a.legend(loc="upper right", handletextpad=.55)
    for key, color, marker, label in (
        ("energy_mae_eV_per_atom", navy, "o", "Energy per atom"),
        ("force_mae_eV_per_angstrom", coral, "D", "Force component"),
    ):
        b.plot(epochs, np.asarray(h[key])/.05, color=color, marker=marker, ms=3.3,
               lw=1.4, markevery=2, label=label)
    b.set(yscale="log", ylabel="Mean absolute error / task scale")
    b.legend(loc="upper right", handletextpad=.55)
    for ax in (a, b):
        ax.set(xlabel="Training epoch", xlim=(0, len(epochs)+1))
        ax.set_xticks([1, 10, 20, 30, 40, 50])
    q = np.asarray(data["offset_angstrom"])
    for ax in (c, d):
        ax.axvline(0, lw=1, color=gray, ls=(0, (2, 2)))
        ax.set(xlabel=r"Radial displacement  $q$  (Å)", xlim=(-.105, .305))
        ax.xaxis.set_major_locator(FixedLocator([-.1, 0, .1, .2, .3]))
    d.axhline(0., color=gray, lw=.8)
    for kind, color, ls, marker in (("reference", navy, "-", ""),
                                     ("loss", purple, "--", "s"),
                                     ("score", teal, "-", "o")):
        curve = data["scan"][kind]
        label = "Lennard–Jones" if kind == "reference" else f"Epoch {h[kind+'_epoch']}"
        for ax, key in ((c, "energy_eV"), (d, "radial_force_eV_per_angstrom")):
            y = np.asarray(curve[key])*1000.
            ax.plot(q, y, ls=ls, lw=1.85, color=color, label=label, marker=marker,
                    mfc="white", mec=color, mew=1.1, ms=4.1, markevery=10)
    equilibrium = data["scan"]["reference"]["equilibrium_angstrom"]
    d.scatter(equilibrium, 0., s=37, color=navy, ec="white", lw=.85, zorder=5)
    for ax in (c, d):
        ax.axvline(equilibrium, ymin=.0, ymax=.565, lw=.95, color=navy, ls=(0, (3, 3)), zorder=0)
        ax.text(equilibrium, .585, r"$q_*$", transform=ax.get_xaxis_transform(),
                va="bottom", ha="center", fontsize=11.5)
    c.set_ylabel("Cluster energy (meV)")
    d.set_ylabel("Projected force (meV/Å)")
    c.legend(loc="upper right", handletextpad=.55)
    d.legend(loc="upper right", handletextpad=.55)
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
