#!/usr/bin/env python3
"""Plot canonical Neo structures and available labels from the published release tables."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FixedLocator
import numpy as np
import pyarrow.parquet as pq


TIERS = ("tiny", "small", "standard", "large")
LABELS = {
    "energy": "Energy",
    "stress": "Stress",
    "dipole": "Dipole",
    "spins": "Spin",
    "polarizability": "Polarizability",
    "bec": "Born effective charge",
    "piezoelectric": "Piezoelectric response",
    "effective_field": "Effective spin field",
}
NAVY, TEAL, PALE = "#153B50", "#18757E", "#F2F6F8"


def load_counts(manifest_path: Path, coverage_path: Path):
    """Match each coverage row to its tier before computing fractions."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = next(item for item in manifest["files"] if item["path"] == "viewer/label_coverage.parquet")
    if hashlib.sha256(coverage_path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("The label table does not match the release manifest")
    source = {item["name"]: item for item in manifest["tiers"]}
    totals = np.array([source[t]["structures"] for t in TIERS], dtype=np.int64)
    counts = np.full((len(LABELS), len(TIERS)), -1, dtype=np.int64)
    for row in pq.read_table(coverage_path).to_pylist():
        t, k = row["tier"], row["label"]
        if t not in TIERS or k not in LABELS:
            continue
        i, j = tuple(LABELS).index(k), TIERS.index(t)
        if counts[i, j] >= 0 or row["hdf5_sha256"] != source[t]["source_sha256"]:
            raise ValueError(f"Inconsistent source for {t}/{k}")
        counts[i, j] = row["structures_with_label"]
        if not math.isclose(counts[i, j] / totals[j], row["fraction_of_tier"], abs_tol=1e-12):
            raise ValueError(f"Inconsistent coverage for {t}/{k}")
    if (counts < 0).any() or (counts > totals).any():
        raise ValueError("Incomplete or invalid label counts")
    return totals, 100 * counts / totals


def plot(totals, fractions, output: Path):
    """Pair counts with the fraction of structures bearing each target."""
    colors = LinearSegmentedColormap.from_list("coverage", [(0, PALE), (0.565, "#AED4D7"),
                                                            (0.596, TEAL), (1, NAVY)])
    norm = LogNorm(vmin=0.01, vmax=100, clip=True)
    tier_names = [s.title() for s in TIERS]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.3, 4.9), gridspec_kw={"width_ratios": [1.0, 1.19]},
    )
    fig.subplots_adjust(left=0.068, right=0.977, bottom=0.18, top=0.855, wspace=0.54)
    for ax, title in zip((left, right), ("Structures in each collection", "Share of structures with each label")):
        ax.set_title(title, color=NAVY, size=11.5, weight="bold", pad=17)
        ax.tick_params(axis="both", colors=NAVY, labelsize=9, length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)

    xs = np.arange(len(totals))
    left.set_yscale("log")
    left.set_ylim(1e3, 1.65e6)
    left.set_xlim(-0.45, len(totals) - 0.55)
    left.set_xticks(xs, tier_names)
    left.yaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6]))
    left.set_yticklabels(["1,000", "10,000", "100,000", "1,000,000"])
    left.tick_params(which="minor", left=False)
    left.grid(axis="y", color="#DCE5E9", lw=0.8)
    left.vlines(xs, 1e3, totals, color="#A5CFD0", lw=2)
    left.scatter(xs, totals, s=77, c=TEAL, edgecolors="white", linewidths=1.3, zorder=4)
    for i, number in enumerate(totals):
        left.annotate(f"{number:,}", (i, number), xytext=(0, 9), textcoords="offset points",
                      color=NAVY, fontsize=9.4, ha="center", weight="bold")

    right.imshow(np.ma.masked_equal(fractions, 0), norm=norm, cmap=colors, aspect="auto")
    right.set_xticks(xs, tier_names)
    right.set_yticks(range(len(LABELS)), LABELS.values())
    right.set_xticks(xs[1:] - 0.5, minor=True)
    right.set_yticks(np.arange(1, len(LABELS)) - 0.5, minor=True)
    right.tick_params(which="minor", bottom=False, left=False)
    right.grid(which="minor", color="white", lw=1.6)
    for (i, j), fraction in np.ndenumerate(fractions):
        digits = 1 if fraction >= 1 else (2 if fraction >= 0.1 else 3)
        right.text(j, i, f"{fraction:.{digits}f}%", ha="center", va="center",
                   fontsize=9.3, color="white" if fraction >= 2.2 else NAVY)

    fig.text(.015, .903, "a", weight="bold", color=NAVY, size=12)
    fig.text(.481, .903, "b", weight="bold", color=NAVY, size=12)
    fig.text(.5, .038, "Canonical Neo collections, July 2026     ·     The count axis and the colour scale are logarithmic.",
             ha="center", color=NAVY, size=9)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=300, facecolor="white",
                metadata={"Author": "Yufeng Zhan and Guohua Hu", "Source": "FonaTech/E3-miu-GNN, July 2026"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/assets/generated/dataset-tiers.png"))
    args = parser.parse_args()
    plot(*load_counts(args.manifest, args.coverage), args.output)
