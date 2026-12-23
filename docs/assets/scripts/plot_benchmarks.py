#!/usr/bin/env python3
"""Draw molecular torques and periodic response errors using the released test records.

Run python docs/assets/scripts/plot_benchmarks.py from the repository root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


NAVY, TEAL, CORAL = "#153B50", "#18757E", "#D98262"
GREY, DIM, GRID = "#637383", "#A8B6C1", "#E3E8EC"
WIDTH, HEIGHT = 180., 166.  # millimeters
COLUMNS = (1.5, 92.5)
ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.2, "text.color": NAVY,
        "axes.labelsize": 7.2, "axes.labelcolor": NAVY, "axes.labelpad": 2.4,
        "axes.edgecolor": "#8FA3AE", "axes.linewidth": .56, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 6.7, "ytick.labelsize": 6.7,
        "xtick.color": NAVY, "ytick.color": NAVY,
        "xtick.major.size": 2.1, "ytick.major.size": 2.1,
        "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
        "xtick.major.width": .52, "ytick.major.width": .52,
        "grid.color": GRID, "grid.linewidth": .5,
        "legend.frameon": False, "legend.fontsize": 6.8, "legend.borderaxespad": 0.,
        "legend.borderpad": 0., "legend.handletextpad": .4, "legend.columnspacing": 1.3,
        "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def axes(fig, col, margin, top, height):
    x = COLUMNS[col] + margin
    return fig.add_axes([x / WIDTH, 1 - (top + height) / HEIGHT,
                         (85 - margin) / WIDTH, height / HEIGHT])


def title(fig, col, top, letter, name):
    x = COLUMNS[col]
    fig.text(x / WIDTH, 1 - top / HEIGHT, letter, weight="bold", fontsize=9.5, va="center")
    fig.text((x + 5.5) / WIDTH, 1 - top / HEIGHT, name, weight="bold", fontsize=8.2, va="center")


def legend(fig, x, y, lines, series):
    handles = []
    for label, color, marker in series:
        handles.append(Line2D([], [], marker=marker or "", color=color, label=label,
                              lw=.95, ms=3.6, mec=color, mew=.92, mfc="white",
                              ls="--" if not marker else "-" if lines else "none"))
    fig.legend(handles=handles, ncol=len(series), handlelength=1.8 if lines else .9,
               loc="center", bbox_to_anchor=(x / WIDTH, 1 - y / HEIGHT))


def torque_panels(fig, record):
    series = [("E3-miu-GNN, two layers", TEAL, "o"),
              ("E3-miu-GNN, three layers", CORAL, "s"),
              ("MACE", GREY, "D"), ("Exact prediction", DIM, "")]
    legend(fig, WIDTH / 2, 10.6, True, series)
    ref = None
    for col, block in enumerate((record["short_cutoff"], record)):
        radius = block["cutoff_A"]
        what = "Hydroxyl torque" if col == 0 else "Torque residual"
        title(fig, col, 4., "ab"[col], f"{what} at a {radius:.2f} Å cutoff")
        ax = axes(fig, col, 15.3, 16., 41.8)
        dy = 75 if col == 0 else 20
        ylabel = ("Mean predicted torque" if col == 0 else "Prediction − reference") + " (meV/rad)"
        ax.set(xlim=(-165, 165), ylim=(-2.2 * dy, 2.2 * dy),
               xticks=[-150, -75, 0, 75, 150], yticks=np.arange(-2, 3) * dy,
               xlabel="Mean reference torque (meV/rad)", ylabel=ylabel)
        ax.grid(True)
        ideal = [-165, 165] if col == 0 else [0, 0]
        ax.plot([-165, 165], ideal, "--", color=DIM, lw=.9, zorder=1)
        fits = block["molecules"]["ethanol"]["fits"]
        for name, (_, color, marker) in zip(("e3_2", "e3_3", "mace"), series):
            bins = fits[name]["terminal_OH_bins"]
            if [b["count"] for b in bins] != [99] * 6 + [98] * 4:
                raise ValueError("Expected ten common groups of 986 hydroxyl orientations")
            x = 1000 * np.array([b["reference_eV_rad"] for b in bins])
            if ref is None:
                ref = x
            np.testing.assert_allclose(x, ref, atol=1e-9, rtol=0)
            y, sd = 1000 * np.array([[b["prediction_eV_rad"][k] for b in bins]
                                     for k in ("mean", "sd")])
            if col == 1:
                y = y - x  # The reference mean is common to all three seeds.
            if np.max(abs(x)) > ax.get_xlim()[1] or np.max(abs(y) + sd) > ax.get_ylim()[1]:
                raise ValueError("Torque or uncertainty outside the figure bounds")
            ax.errorbar(x, y, yerr=sd, color=color, ls="-", lw=1.05, marker=marker, ms=3.45,
                        mew=.86, mfc="white", elinewidth=.8, capsize=1.6, capthick=.7, zorder=3)


def values(pairs):
    """Read a vector of test means and one sample standard deviation per component."""
    return np.array([[v["mean"], v["sd"]] for v in pairs])


def fixed(numbers):
    return np.column_stack((numbers, np.zeros(len(numbers))))


def compare(fig, col, row, heading, units, labels, models, xmax, ticks=None):
    top = (72., 120.)[row]
    title(fig, col, top, "cdef"[2 * row + col], heading)
    legend(fig, COLUMNS[col] + 42., top + 6.4, False, [m[:3] for m in models])
    ax = axes(fig, col, 19.5, top + 10.7, 23.8)
    n = len(labels)
    ax.set(xlim=(0, xmax), ylim=(n - .5, -.5), yticks=np.arange(n), yticklabels=labels,
           xlabel=units)
    if ticks is not None:
        ax.set_xticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4.)
    ax.grid(axis="x")
    for y in range(1, n):
        ax.axhline(y - .5, color=GRID, lw=.5, zorder=0)
    gap = .16 if len(models) == 2 else .235
    for dy, (_, color, marker, data) in zip(np.linspace(-gap, gap, len(models)), models):
        mu, sd = data.T
        if np.any(mu + sd > xmax) or np.any(mu - sd < 0) or not np.isfinite(data).all():
            raise ValueError(f"Invalid or clipped interval in {heading}")
        ax.errorbar(mu, np.arange(n) + dy, xerr=sd, marker=marker, color=color, mew=.94,
                    mfc="white", ls="none", ms=3.6, capsize=1.75, elinewidth=1., zorder=4)


def molecular(fig, qm):
    def metrics(model):
        scores = qm["fits"][model]["selected_test"]
        return values([scores[k]["mae"] for k in ("alpha_A3", "isotropic_A3", "traceless_A3")])
    compare(fig, 0, 0, "Molecular polarizability", "Mean absolute error (Å³)",
            ["Full tensor", "Trace / 3", "Traceless"],
            [("E3-miu-GNN", TEAL, "o", metrics("e3")),
             ("AtomicDielectricMACE", GREY, "D", metrics("mace"))], .52, np.arange(6) * .1)


def water_response(fig, water):
    pool = water["splits"]["test"]["fields"]["pooled"]["errors"]
    keys = ("mean_norm", "axial_mae", "transverse_mean_norm")
    learned = np.array([[pool["static_em_mean"][k], pool["static_em_sd"][k]] for k in keys])
    bond = fixed([pool["bond_huber"][k] for k in keys])
    compare(fig, 1, 0, "Field-induced water dipole", "Mean error magnitude (10⁻³ e Å)",
            ["Vector", "Axial", "Transverse"],
            [("E3-miu-GNN", TEAL, "o", 1000 * learned),
             ("O–H bond model", GREY, "D", 1000 * bond)], 35., np.arange(0, 36, 5))


def nickel_oxide(fig, nio):
    def performance(model):
        items = [r for r in nio["runs"] if r["model"] == model]
        samples = np.array([[r["test"]["force_eV_per_A"]["mae"],
                             r["species_force_mae_eV_per_A"]["Ni"],
                             r["species_force_mae_eV_per_A"]["O"]] for r in items])
        np.testing.assert_allclose(samples[:, 1:].mean(axis=1), samples[:, 0], rtol=1e-11)
        return 1000 * np.column_stack((samples.mean(axis=0), samples.std(axis=0, ddof=1)))
    shell = nio["controls"]["shell"]
    ref = fixed([shell["test"]["force_eV_per_A"]["mae"],
                 shell["species_force_mae_eV_per_A"]["Ni"],
                 shell["species_force_mae_eV_per_A"]["O"]])
    compare(fig, 0, 1, "Forces in nickel oxide", "Mean absolute error (meV/Å)",
            ["All ions", "Nickel", "Oxygen"],
            [("Spin model", TEAL, "o", performance("spin")),
             ("Pair model", GREY, "D", 1000 * ref),
             ("Geometry only", CORAL, "s", performance("geometry"))], 14., np.arange(0, 15, 2))


def born_charge(fig, born):
    def metrics(model):
        scores = born["fits"][model]["stats"]["test"]
        return values([scores[k] for k in ("mae", "trace_over_3_mae", "traceless_mae")])
    site, local = metrics("site"), metrics("local")
    xmax = np.ceil(10 * max(site.sum(1).max(), local.sum(1).max())) / 10
    compare(fig, 1, 1, "Born effective charge", "Mean absolute error (e)",
            ["Full tensor", "Trace / 3", "Traceless"],
            [("Dipoles and site charges", TEAL, "o", site),
             ("Dipoles only", GREY, "D", local)], xmax)


def benchmark_files(root, results=None):
    """Locate either the five published records or the outputs of the training commands."""
    if results is None:
        molecular = root / "tools/benchmarks"
        periodic = root / "docs/assets/experiments"
        return (molecular / "rmd17.json", molecular / "qm7x.json",
                periodic / "water-response-fit.json", periodic / "nio.json", periodic / "born.json")
    return (results / "rmd17/rmd17.json", results / "qm7x/qm7x.json",
            results / "water-response-fit.json", results / "nio/nio.json", results / "born/born.json")


def draw(root, results=None):
    configure()
    trajectories, qm, water, nio, born = benchmark_files(root, results)
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    torque_panels(fig, read(trajectories))
    molecular(fig, read(qm))
    water_response(fig, read(water))
    nickel_oxide(fig, read(nio))
    born_charge(fig, read(born))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Local directory containing the five fit summaries")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/assets/generated/benchmark-errors.png")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig = draw(ROOT, args.results)
    fig.savefig(args.output, dpi=450, facecolor="white",
                metadata={"Author": "Yufeng Zhan and Guohua Hu",
                          "Creator": "FonaTech/E3-miu-GNN",
                          "Title": "Torques, forces, and electric response on held-out structures"})
    plt.close(fig)


if __name__ == "__main__":
    main()
