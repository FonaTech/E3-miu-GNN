#!/usr/bin/env python3
"""Plot validation force errors for the two matched-size trajectory models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from plot_benchmarks import ROOT, TEAL, NAVY, configure


def windows(fit):
    """Median within each 50-epoch interval, one row per initialization."""
    intervals = [(i + 1, i + 50) for i in range(0, 600, 50)]
    runs = fit["runs"]
    if sorted(r["seed"] for r in runs) != [7, 17, 27]:
        raise ValueError("Expected three independent initializations")
    values = []
    for run in runs:
        rows = run["validation_windows"]
        if [(w["start"], w["stop"]) for w in rows] != intervals:
            raise ValueError("A validation interval is duplicated or missing")
        values.append([w["median_force_mae_eV_A"] for w in rows])
    y = np.asarray(values) * 1000
    if not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("Logarithmic axes require positive, finite errors")
    return np.mean(intervals, axis=1), y


def render(record, png, pdf=None):
    configure()
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 78/25.4), sharey=True)
    fig.subplots_adjust(left=.105, right=.972, top=.751, bottom=.17, wspace=.21)
    styles = [("e3_3", "E3-miu-GNN, three interactions", TEAL, "o", "-"),
              ("mace2", "MACE, rank-two features", "#7B6A9B", "D", (0, (3, 1.6)))]
    all_values = []
    for i, (ax, molecule) in enumerate(zip(axes, ("ethanol", "malonaldehyde"))):
        ax.set_xlim(0, 600)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(0, 601, 100))
        ax.set_xlabel("Training epoch")
        ax.grid(axis="y")
        ax.tick_params(axis="y", labelleft=True)
        ax.set_title(molecule.capitalize(), loc="left", pad=8, fontsize=8.6,
                     fontweight="bold", color=NAVY)
        ax.text(-.124, 1.092, "ab"[i], transform=ax.transAxes,
                va="center", fontsize=9.6, fontweight="bold")
        fits = record["molecules"][molecule]["fits"]
        for name, label, color, marker, line in styles:
            x, y = windows(fits[name])
            all_values.append(y)
            ax.fill_between(x, y.min(axis=0), y.max(axis=0), lw=0,
                            color=color, alpha=.14)
            ax.plot(x, y.mean(axis=0), lw=1.25, marker=marker, ls=line,
                    markersize=3.5, markeredgewidth=.95, color=color, label=label,
                    markerfacecolor="white")
    axes[0].set_ylabel("Validation force MAE (meV/Å)")
    lo, hi = np.min(all_values)/1.17, np.max(all_values)*1.20
    ticks = [v * 10.**i for i in range(-3, 6) for v in (1, 2, 3, 5, 7)
             if lo < v * 10.**i < hi]
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=2, bbox_to_anchor=(.53,.98), loc="upper center",
               handlelength=2.6, columnspacing=2.4, fontsize=7.4)
    png.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(png, dpi=450, metadata={"Software":"E3-miu-GNN"})
    if pdf:
        pdf.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(pdf, metadata={"Title":"Validation force errors over 600 epochs",
                                   "Author":"Yufeng Zhan", "CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "tools/benchmarks/rmd17-matched.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/assets/generated/validation-forces.png")
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding="utf-8")), args.out, args.pdf)
