"""Compare fixed-geometry dipoles at zero and finite field in periodic water.

Run with the canonical Neo Tiny file
    python3 docs/assets/scripts/measure_water_response.py --archive FILE --out-dir build/water

Water calculations by Ang Gao and Richard C. Remsing, CC BY 4.0,
https://zenodo.org/records/5521328, https://doi.org/10.1038/s41467-022-29243-2.
This analysis matches configurations, expresses dipole changes in a principal
cell of the polarization lattice and plots statistics of the paired observations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ZERO, APPLIED = "SCFNN/zero-field", "SCFNN/finite-field"
FIELDS = (0.1, 0.2)


def read_pairs(path: Path) -> tuple[np.ndarray, ...]:
    """Match the two endpoints by physical group, then verify the geometry."""
    by_group = defaultdict(lambda: defaultdict(list))
    with h5py.File(path, "r") as h:
        meta, st = h["metadata"], h["structures"]
        units = json.loads(h.attrs["units_json"])
        if (units["dipole"], units["cell"], units["field"]) != (
            "e*angstrom", "angstrom", "V/angstrom"
        ):
            raise ValueError("Expected dipoles in e Å, cells in Å and fields in V/Å")
        group = meta["group_id"].asstr()[:]
        source = meta["source"].asstr()[:]
        split = meta["split"].asstr()[:]
        for i, (key, name) in enumerate(zip(group, source, strict=True)):
            if name in (ZERO, APPLIED):
                by_group[key][name].append(i)
        pointers = st["atom_ptr"][:]
        positions = st["positions"][:]
        elements = st["atomic_numbers"][:]
        cell, pbc = st["cell"][:], st["pbc"][:]
        field, dipole = h["labels/field"][:], h["labels/dipole"][:]
        active = h["masks/field"][:].reshape(-1) & h["masks/dipole"][:].reshape(-1)
        pairs = []
        for key in sorted(by_group):
            rows = by_group[key]
            if ZERO not in rows or APPLIED not in rows:
                continue
            if not key or len(rows[ZERO]) != 1:
                raise ValueError("A matched water group requires a unique zero-field state")
            i = rows[ZERO][0]
            for j in rows[APPLIED]:
                if not (active[i] and active[j] and pbc[i].all() and pbc[j].all()):
                    raise ValueError("Each periodic water cell requires two field and dipole labels")
                if split[i] != split[j]:
                    raise ValueError("Paired field observations occupy different partitions")
                np.testing.assert_array_equal(cell[i], cell[j])
                a = slice(pointers[i], pointers[i + 1])
                b = slice(pointers[j], pointers[j + 1])
                np.testing.assert_array_equal(elements[a], elements[b])
                np.testing.assert_array_equal(positions[a], positions[b])
                np.testing.assert_array_equal(field[i], np.zeros(3))
                np.testing.assert_array_equal(field[j, :2], np.zeros(2))
                pairs.append((i, j))
        if not pairs:
            raise ValueError("No matched water groups in the supplied archive")
        i0, i1 = np.asarray(pairs).T
        arrays = cell[i0], dipole[i0], dipole[i1], field[i1, 2]
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Nonfinite field, dipole or cell")
        if not np.isclose(arrays[-1][:, None], FIELDS, rtol=1e-7, atol=1e-10).any(1).all():
            raise ValueError("Expected axial fields of 0.1 or 0.2 V/Å")
        return tuple(np.asarray(a, dtype=np.float64) for a in arrays)


def principal(v: np.ndarray) -> np.ndarray:
    """Choose reduced components in [-1/2, 1/2) in the supplied cell basis."""
    return v - np.floor(v + 0.5)


def analyze(path: Path) -> tuple[dict, tuple]:
    cell, m0, m1, field = read_pairs(path)
    inv = np.linalg.inv(cell)
    u0 = principal(np.einsum("bi,bij->bj", m0, inv))
    u1 = principal(np.einsum("bi,bij->bj", m1, inv))
    raw = u1 - u0
    step = principal(raw)
    delta = np.einsum("bi,bij->bj", step, cell)
    longitudinal = delta[:, 2]
    slope = longitudinal / field

    # Independent reconstruction after adding an integer polarization quantum.
    shift = np.array([2., -1., 3.]) @ cell
    changed = np.linalg.solve(cell.transpose(0, 2, 1), (m1 - m0 + shift)[..., None])
    np.testing.assert_allclose(principal(changed[..., 0]), step, rtol=0., atol=1e-13)
    # Follow one pair across the boundary for the circular construction.
    i = int(np.argmin(raw[:, 2]))
    result = dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source="Ang Gao and Richard C. Remsing, SCFNN, CC BY 4.0, https://zenodo.org/records/5521328",
        collection="Neo Tiny, https://huggingface.co/datasets/FonaTech/E3-miu-GNN",
        sample="Pairs with the same physical group, cell, ordered species and positions",
        convention="Row lattice vectors, reduced endpoint difference in [-1/2, 1/2)",
        pairs=len(field), fields=[],
        example=dict(field_V_per_angstrom=float(field[i]), reduced_zero=float(u0[i, 2]),
                     reduced_applied=float(u1[i, 2]), subtraction=float(raw[i, 2]),
                     principal_difference=float(step[i, 2])),
    )
    for value in FIELDS:
        use = np.isclose(field, value)
        if not use.any():
            raise ValueError("The figure compares two field magnitudes")
        result["fields"].append(dict(
            field_V_per_angstrom=value, pairs=int(use.sum()),
            axial_branch_translations=int(np.count_nonzero(np.floor(raw[use, 2] + 0.5) != 0)),
            median_delta_dipole_z_e_angstrom=float(np.median(longitudinal[use])),
            secant_quartiles_e_angstrom2_per_V=np.quantile(slope[use], [0.25, 0.5, 0.75]).tolist(),
        ))
    return result, (field, u0[:, 2], u1[:, 2], step[:, 2])


def plot(result: dict, data: tuple, path: Path) -> None:
    """Plot every pair and summarize the two field populations independently."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, FancyArrowPatch

    field, u0, u1, step = data
    navy, teal, coral = "#153B50", "#18757E", "#D98262"
    blue, gold, purple, gray = "#2C78A0", "#C9A227", "#7B6A9B", "#77929E"
    colors, marks = (teal, coral), ("o", "D")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 10.35, "text.color": navy, "axes.labelcolor": navy,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .85,
        "xtick.color": navy, "ytick.color": navy, "xtick.labelsize": 9.25,
        "ytick.labelsize": 9.25, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.edgecolor": navy, "pdf.fonttype": 42, "savefig.facecolor": "white",
        "axes.unicode_minus": True, "legend.frameon": False,
    })
    fig = plt.figure(figsize=(10.9, 7.7))
    a = fig.add_axes([.103, .589, .362, .291])
    b = fig.add_axes([.557, .566, .419, .335])
    c = fig.add_axes([.103, .115, .362, .298])
    d = fig.add_axes([.608, .115, .340, .298])
    for x, y, letter, title in [
        (.034, .951, "a", "Paired dipoles at fixed geometry"),
        (.539, .951, "b", "One period of the dipole lattice"),
        (.034, .475, "c", "Change along the field"),
        (.539, .475, "d", "Dipole change per unit field"),
    ]:
        fig.text(x, y, letter, size=13, weight="bold", va="center", color=teal)
        fig.text(x+.037, y, title, size=12.0, weight="bold", va="center")

    for ax in (a, c, d):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.65, color="#DFE8ED")
    for ax in (a, c):
        ax.set_xlim(-.52, .52)
        ax.set_xticks([-.5, -.25, 0, .25, .5])
        ax.set_xlabel(r"Zero-field coordinate  $u_0$")
    a.set_ylim(-.52, .52)
    a.set_yticks([-.5, -.25, 0, .25, .5])
    a.set_ylabel(r"Finite-field coordinate  $u_E$")
    a.plot([-.5, .5], [-.5, .5], ls="--", lw=1, color=gray)
    c.set_ylim(-.525, .415)
    c.set_yticks([-.5, -.25, 0, .25])
    c.axhline(0, lw=.95, color=gray)
    c.set_ylabel(r"Principal difference  $\delta u$")
    moved = np.floor(u1 - u0 + 0.5) != 0
    for ax, yy in [(a, u1), (c, step)]:
        ax.scatter(u0[moved], yy[moved], s=73, facecolors="none",
                   edgecolors=gold, linewidths=1.15, zorder=4)
    for idx, value in enumerate(FIELDS):
        use = np.isclose(field, value)
        for ax, yy in [(a, u1), (c, step)]:
            ax.scatter(u0[use], yy[use], s=19.5, marker=marks[idx], color=colors[idx],
                       edgecolors="#FFFFFF", linewidths=.4, zorder=3,
                       label=f"{value:.2f} V/Å")
    a.legend(loc="upper left", fontsize=9.6, borderpad=.13, handletextpad=.25)
    a.annotate("Across the boundary", xy=(.40, -.432), xytext=(-.06, -.31),
               arrowprops=dict(arrowstyle="-", lw=.9, color=gold), fontsize=9.0)
    c.text(.04, .30, "Each symbol joins two calculations\non the same water configuration.",
           transform=c.transAxes, size=9., color=navy, va="top")

    b.set_aspect("equal")
    b.set_xlim(-1.92, 1.92)
    b.set_ylim(-1.36, 1.39)
    b.axis("off")
    item = result["example"]
    start, stop = item["reduced_zero"], item["reduced_applied"]

    def unit(t):
        return np.array([np.sin(2*np.pi*t), -np.cos(2*np.pi*t)])
    for t in np.arange(-.5, .5, .025):
        xy = np.outer([.89 if np.isclose(t*4, round(t*4)) else .94, 1.], unit(t))
        b.plot(*xy.T, lw=.8, color=gray)
    b.add_patch(Arc((0., 0.), 2, 2, theta1=0, theta2=360, lw=1., color=gray))
    b.plot([0, 0], [.45, 1.18], color=gold, ls=(0, (2, 2)), lw=1.)
    b.text(0, 1.255, "±0.5", ha="center", fontsize=9.25)
    for label, xx, yy in [("0", 0, -1.21), ("−0.25", -1.34, -.08), ("0.25", 1.30, -.08)]:
        b.text(xx, yy, label, ha="center", va="center", color=gray, size=9.2)
    for end, col, width in ((stop, purple, 1.9), (start + item["principal_difference"], teal, 3.2)):
        theta = np.linspace(start, end, 321)
        b.plot(*unit(theta), color=col, lw=width, alpha=.93)
        arrow = FancyArrowPatch(unit(theta[152]), unit(theta[160]), arrowstyle="-|>",
                                mutation_scale=11, color=col, lw=1.2, shrinkA=0, shrinkB=0)
        b.add_patch(arrow)
    for value, style, col, sign, lab in [
        (start, "o", navy, 1, r"$u_0$"), (stop, "s", blue, -1, r"$u_E$"),
    ]:
        point = unit(value)
        b.scatter(*point, s=48, marker=style, color=col, edgecolors="white", lw=.8, zorder=6)
        b.annotate(lab+"\n"+f"{value:+.3f}".replace("-", "−"), xy=point, xytext=(sign*1.53, .81),
                   arrowprops=dict(arrowstyle="-", color=col, lw=.85),
                   ha="center", va="center", fontsize=9.8, color=col)
    b.text(0, .26, "Principal change", ha="center", color=teal, fontsize=9.35)
    b.text(0, .022, f"{item['principal_difference']:+.3f}", ha="center", color=teal,
           weight="bold", fontsize=12)
    b.text(0, -.27, "Direct difference", ha="center", color=purple, fontsize=9.35)
    b.text(0, -.50, f"{item['subtraction']:+.3f}".replace("-", "−"), ha="center",
           color=purple, fontsize=10.35, weight="bold")

    d.grid(False)
    d.grid(axis="x", lw=.65, color="#DFE8ED")
    d.set_xlim(6.56, 7.32)
    d.set_xticks([6.6, 6.8, 7.0, 7.2])
    d.set_ylim(-.28, 1.86)
    d.set_yticks([.28, 1.27], ["0.20 V/Å", "0.10 V/Å"])
    d.tick_params(axis="y", length=0, pad=6)
    d.spines["left"].set_visible(False)
    d.set_xlabel(r"Longitudinal secant  $(e\,\mathrm{\AA}^2/\mathrm{V})$")
    for j, (entry, y) in enumerate(zip(result["fields"], (1.27, .28))):
        lo, mid, hi = entry["secant_quartiles_e_angstrom2_per_V"]
        d.plot([lo, hi], [y, y], color=colors[j], lw=3.2, solid_capstyle="round")
        d.vlines([lo, hi], y-.066, y+.066, lw=1.3, color=colors[j])
        d.scatter(mid, y, color=colors[j], marker=marks[j], edgecolors="white",
                  lw=1, s=85, zorder=4)
        d.text(mid, y+.145, f"{mid:.3f}", ha="center", weight="bold", color=navy)
        d.text(mid, y-.23, f"{entry['pairs']} pairs", ha="center", va="center", fontsize=9.1)
    d.text(.5, .96, "Median and interquartile range", transform=d.transAxes,
           ha="center", va="top", color=navy, fontsize=9.25)
    fig.savefig(path, dpi=360, metadata={"Author":"Yufeng Zhan and Guohua Hu"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compute the paired water response in the Neo Tiny archive.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("build/water"))
    args = parser.parse_args()
    report, data = analyze(args.archive)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    stem = args.out_dir / "paired-water-response"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    plot(report, data, stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
