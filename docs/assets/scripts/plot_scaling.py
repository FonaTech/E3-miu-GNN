#!/usr/bin/env python3
"""Plot synchronized evaluation and training times from tools/benchmarks/scaling.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
NAVY = "#153B50"
STYLES = {
    "cpu": ("PyTorch CPU", NAVY, "o", "-"),
    "mps": ("PyTorch MPS", "#D98262", "s", (0, (4, 1.7))),
    "mlx": ("MLX Metal", "#18757E", "^", (0, (1, 1.3))),
    "cuda": ("PyTorch CUDA", "#2C78A0", "v", (0, (2, 1))),
    "mace": ("MACE CPU, local", "#7B6A9B", "D", (0, (3, 1, 1, 1))),
}
PANELS = [
    ("a", "Local forces", "forces", "ground"),
    ("b", "Coupled forces", "forces", "coupled"),
    ("c", "Local training step", "train", "ground"),
    ("d", "Coupled training step", "train", "coupled"),
]


def series(record):
    times = {}
    for row in record["rows"]:
        group = (row["stage"], row["task"], row["backend"], row["atoms"])
        if row["stage"] == "mace":
            group = ("ground", row["task"], "mace", row["atoms"])
        x = np.asarray(row["steps_ms"], dtype=float)
        if (group in times or len(x) != record["repeats"] or x.ndim != 1
                or not np.isfinite(x).all() or not (x > 0.).all()
                or not np.isclose(row["median_ms"], np.median(x), rtol=1.e-9)):
            raise ValueError(f"Check the timings for {group}")
        times[group] = x
    sizes = sorted({key[-1] for key in times})
    present = {key[2] for key in times}
    if present - set(STYLES) or not present or present == {"mace"}:
        raise ValueError("Provide a local and coupled series for an E3-miu-GNN backend")
    missing = [(stage, task, backend, n) for _, _, task, stage in PANELS
               for backend in present for n in sizes if (backend != "mace" or stage == "ground")
               and (stage, task, backend, n) not in times]
    if missing or len(sizes) < 2:
        raise ValueError(f"Provide at least two sizes for each timing series. Missing {missing}.")
    return times, np.asarray(sizes)


def ticks(extrema):
    lo, hi = np.floor(np.log10(min(extrema))), np.ceil(np.log10(max(extrema)))
    candidates = [factor * 10.**exp for exp in np.arange(lo-1, hi+1)
                  for factor in ((1, 2, 5) if hi - lo <= 3 else (1, 3))]
    lower, upper = min(extrema) / 1.36, max(extrema) * 1.4
    return lower, upper, [y for y in candidates if lower < y < upper]


def render(record, png, pdf=None):
    times, sizes = series(record)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": "#8FA3AE",
        "xtick.color": NAVY, "ytick.color": NAVY, "axes.linewidth": .6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.major.width": .6, "ytick.major.width": .6, "axes.labelpad": 2.4,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.labelsize": 6.9, "ytick.labelsize": 6.9, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(180/25.4, 131/25.4))
    fig.subplots_adjust(left=.11, right=.977, top=.835, bottom=.093,
                        wspace=.35, hspace=.54)
    styles = {name: line for name, line in STYLES.items() if any(k[2] == name for k in times)}
    handles = [Line2D([0], [0], color=c, lw=1.1, ls=ls, label=name, marker=m,
                      markersize=4., markerfacecolor="white", markeredgewidth=1.1)
               for name, c, m, ls in styles.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .994),
               ncol=len(styles), handlelength=2.2, columnspacing=1.4, fontsize=7.5)
    for idx, (ax, (letter, title, task, stage)) in enumerate(zip(axes.flat, PANELS)):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(sizes[0]/1.25, sizes[-1]*1.25)
        lower, upper, levels = ticks([v for (s, t, b, _), a in times.items()
                                     if s == stage and t == task and b in STYLES for v in a])
        ax.set_ylim(lower, upper)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.yaxis.set_major_locator(FixedLocator(levels))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
            axis.set_minor_locator(NullLocator())
        ax.grid(color="#E3E8EC", linewidth=.47, axis="y")
        ax.set_ylabel("Time (ms)")
        ax.set_xlabel("Atoms per cluster")
        box = ax.get_position()
        fig.text(box.x0 - .093, box.y1 + .029, letter, va="center",
                 weight="bold", fontsize=9.6)
        fig.text(box.x0 - .06, box.y1 + .029, title, weight="bold",
                 fontsize=8.5, va="center")
        for backend, (_, color, marker, style) in styles.items():
            if backend == "mace" and stage != "ground":
                continue
            obs = np.stack([times[stage, task, backend, n] for n in sizes])
            y = np.median(obs, axis=1)
            ax.vlines(sizes, obs.min(axis=1), obs.max(axis=1), colors=color, lw=.85, zorder=3)
            ax.plot(sizes, y, color=color, ls=style, lw=1.2, marker=marker,
                    markerfacecolor="white", markeredgewidth=1.05,
                    markersize=4.5 if marker == "^" else 3.9, zorder=4)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=440, metadata={"Software": "E3-miu-GNN"})
    if pdf:
        pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf, metadata={"Title": "Force evaluation and training time",
                                   "Author": "Yufeng Zhan", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT/"docs/assets/experiments/scaling.json")
    parser.add_argument("--out", type=Path,
                        default=ROOT/"docs/assets/generated/backend-scaling.png")
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding="utf-8")), args.out, args.pdf)
