"""Internal relaxation of a harmonic sheet with two active modes.

Run at the repository root with
    python3 docs/assets/scripts/measure_relaxation.py --out-dir build/relaxation

The force constants and loads are specified in the example. The Schur solvers
and ionic susceptibility use the same projected subspaces as the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import E3_miu_GNN as kernel


class HarmonicCell:
    """Cartesian force constants with three rigid translations."""

    def __init__(self, positions, periodic, matrix):
        self.n = len(positions)
        self.size = 3 * self.n
        self.periodic = periodic
        self.batch = SimpleNamespace(positions=torch.from_numpy(positions))
        self.matrix = torch.from_numpy(matrix)
        self.ops = kernel._ArrayOps(torch, self.matrix)

    def columns(self, first, last):
        return self.matrix[first:last].numpy()

    def hvp(self, rows):
        return rows @ self.matrix


def equilibrium(matrix, translations, load):
    """Solve the linear stationarity equations at fixed center of mass."""
    system = np.block([[matrix, translations],
                       [translations.T, np.zeros((3, 3))]])
    return np.linalg.solve(system, np.r_[load, np.zeros(3)])[:-3]


def calculate():
    pos = np.array([[0.45, 0.55, 0.], [2.05, 1.73, 0.]])
    periodic = np.array([[4., 0., 0.], [0., 3., 0.]])
    frame = kernel._internal_ion_map(pos, periodic, np.ones(2))
    optical = np.vstack([np.eye(3), -np.eye(3)]) / np.sqrt(2.)
    rigid = np.vstack([np.eye(3), np.eye(3)]) / np.sqrt(2.)
    strain = optical @ [1., 1., 0.]
    charge = optical @ [1., -.5, 0.]
    born = np.zeros((2, 3, 3))
    born[:, 0] = charge.reshape(2, 3)
    # Rows of the energy derivative with respect to strain and electric field.
    loads = np.array([strain, -charge])
    curvature = 2. ** np.linspace(-1., 4., 131)
    ca = float(kernel.ALPHA_VOLUME_TO_EV_PER_FIELD2)
    analytic = np.array([1. / curvature + .5,
                         (1. / curvature + .125) / ca,
                         .25 - 1. / curvature]).T
    step = 1.e-4
    dense, krylov, ionic, finite, reciprocal = [], [], [], [], []
    for k in curvature:
        matrix = (optical * [k, 2., 6.]) @ optical.T
        cell = HarmonicCell(pos, periodic, matrix)
        for cutoff, out in ((4, dense), (1, krylov)):
            correction, status = kernel._internal_schur(
                cell, loads, dense_atoms=cutoff, rtol=1.e-12, max_iter=64)
            assert status["solver"] == ("dense" if cutoff == 4 else "hvp_cg")
            out.append([correction[0, 0], correction[1, 1] / ca, correction[0, 1]])
        alpha, lowest, unstable = kernel._ionic_susceptibility(
            cell.matrix, torch.from_numpy(born), frame, 0.01, torch)
        assert float(unstable) == 0 and float(lowest) > 0.01
        ionic.append(float(alpha[0, 0]))

        def derivative(load):
            up = equilibrium(matrix, rigid, step * load)
            down = equilibrium(matrix, rigid, -step * load)
            return (up - down) / (2. * step)

        du_strain, du_field = derivative(-strain), derivative(charge)
        finite.append([-strain @ du_strain, charge @ du_field / ca, charge @ du_strain])
        reciprocal.append(-strain @ du_field)

    results = {}
    errors = {}
    names = ["softening_ev", "ionic_alpha_a3", "dipole_per_strain_ea"]
    for name, values in (("analytical", analytic), ("dense", dense), ("krylov", krylov),
                         ("constrained_differences", finite)):
        array = np.asarray(values)
        results[name] = dict(zip(names, array.T.tolist()))
        if name != "analytical":
            errors[name] = dict(zip(names, np.max(np.abs(array - analytic), axis=0).tolist()))
    errors["ionic_alpha_a3"] = float(np.max(np.abs(analytic[:, 1] - ionic)))
    errors["reciprocal_ea"] = float(np.max(np.abs(np.asarray(reciprocal) - np.array(finite)[:, 2])))
    for vals in errors.values():
        assert (max(vals.values()) if isinstance(vals, dict) else vals) < 1.e-11
    return dict(
        source="Harmonic response of a two-site sheet at fixed strain and short circuit",
        kernel_sha256=hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dtype="float64", device="cpu", torch_version=str(torch.__version__),
        numpy_version=np.__version__, positions_a=pos.tolist(), lattice_a=periodic.tolist(),
        masses_amu=[1., 1.], normalized_internal_basis=optical.tolist(), born_e=born.tolist(),
        internal_strain_ev_per_a=[1., 1., 0.], mode_charge_e=[1., -.5, 0.],
        curvature_x_ev_per_a2=curvature.tolist(), curvature_yz_ev_per_a2=[2., 6.],
        clamped_cell_curvature_ev=6., alpha_conversion=ca, soft_thz2=.01,
        strain_step=step, field_step_v_per_a=step, response=results,
        ionic_solver_a3=ionic, negative_strain_energy_field_derivative_ea=reciprocal,
        max_absolute_errors=errors)


def plot(data, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch
    from matplotlib.ticker import NullLocator

    navy, teal, blue, coral = "#153B50", "#18757E", "#2C78A0", "#D98262"
    grey, pale, gold, purple = "#C9CFD4", "#F2F6F8", "#C9A227", "#7B6A9B"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 10.5,
        "axes.edgecolor": navy, "axes.labelcolor": navy, "axes.linewidth": .8,
        "xtick.color": navy, "ytick.color": navy, "text.color": navy,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3, "legend.frameon": False, "legend.fontsize": 9.2,
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(10.8, 7.8))
    a, b, c, d = [fig.add_axes(box) for box in (
        (.043, .539, .432, .366), (.536, .532, .435, .381),
        (.096, .102, .362, .314), (.60, .102, .358, .314))]
    for (x, y), letter, name in zip(
        ((.032, .955), (.515, .955), (.032, .487), (.515, .487)), "abcd",
        ("Relative motion of two sublattices", "Orthogonal responses at cancellation",
         "Elastic softening and polarizability", "Opposing contributions to the dipole"),
    ):
        fig.text(x, y, letter, color=teal, size=14., weight="bold", va="center")
        fig.text(x+.031, y, name, size=11.8, weight="bold", va="center")

    def arrow(ax, start, end, color, width=1.85, head=13):
        ax.add_patch(FancyArrowPatch(start, end, mutation_scale=head, linewidth=width,
                                     color=color, arrowstyle="-|>", shrinkA=0, shrinkB=0, zorder=5))

    a.set_aspect("equal")
    a.set(xlim=(-2.55, 7.6), ylim=(-3.15, 3.0))
    a.set_axis_off()
    pos = np.array(data["positions_a"])[:, :2]
    pos -= pos.mean(axis=0)
    for j, (label, color, mode) in enumerate((("x mode", blue, [1., 0.]),
                                               ("y mode", purple, [0., 1.]))):
        dx = 5.05*j
        a.text(dx, 2.51, label, weight="bold", color=color, ha="center", va="center")
        a.add_patch(Rectangle((dx-2, -1.50), 4, 3, ec=grey, facecolor=pale, lw=.85))
        a.plot([dx-2, dx+2], [-1.5, -1.5], color=navy, lw=.95)
        a.plot([dx-2, dx-2], [-1.5, 1.5], color=navy, lw=.95)
        points = pos + [dx, 0.]
        a.plot(*points.T, color=navy, lw=2.1)
        for i, point in enumerate(points):
            direction = np.array(mode)*(1-2*i)
            start = point+.29*direction
            end = point+1.11*direction
            arrow(a, start, end, color)
            a.add_patch(Circle(point, .233, fc=teal if i == 0 else gold, ec=navy, lw=1., zorder=4))
            a.add_patch(Circle(point, .147, fc="none", ec="white", lw=.75, zorder=5))
        a.text(dx, 1.90, (r"Variable $k_x$" if j == 0 else r"$k_y$ = 2 eV Å$^{-2}$"),
               ha="center", va="center", size=9.4)
        a.text(dx, -1.97, "Mode charge", size=9.3, ha="center")
        a.text(dx, -2.56, ("+1 e" if j == 0 else "−0.5 e"), color=color,
               size=11., ha="center", weight="bold")

    # In sqrt(K) u coordinates both energy contours and angles have a Euclidean metric.
    b.set_aspect("equal")
    b.set(xlim=(-1.92, 1.92), ylim=(-1.18, 1.16))
    b.set_axis_off()
    for rad in (1., .75, .5, .25):
        b.add_patch(Circle((0., 0.), rad, ec=grey, fc=pale, lw=.65))
    b.plot([-1.19, 1.19], [0., 0.], color=grey, lw=.9)
    b.plot([0., 0.], [-1.09, 1.09], color=grey, lw=.9)
    b.text(1.24, 0., r"$\sqrt{k_x}\,u_x$", va="center", ha="left", size=9.3)
    b.text(.065, 1.01, r"$\sqrt{k_y}\,u_y$", va="center", size=9.3,
           bbox=dict(facecolor="white", edgecolor="none", pad=.2))
    left = np.array([-1., -np.sqrt(2.)])/np.sqrt(3.)
    right = np.array([np.sqrt(2.), -1.])/np.sqrt(3.)
    b.add_patch(Polygon(np.stack([[0.,0.], .18*left, .18*(left+right), .18*right]),
                        closed=True, facecolor="white", edgecolor=navy, lw=.8))
    for direction, name, color in [(left, "Strain", teal), (right, "Electric field", coral)]:
        arrow(b, [0., 0.], direction, color, width=2.25, head=15)
        b.plot([0., -direction[0]], [0., -direction[1]], dashes=(3, 3), lw=1., color=color)
        b.text(direction[0]*1.13, direction[1]*1.13, name, va="center",
               ha="right" if direction[0] < 0 else "left", weight="bold", color=color, size=10.)
    b.scatter([0.], [0.], s=26, color=navy, zorder=7)
    b.text(-1.83, .80, r"$k_x = 4$", size=10.8, weight="bold")
    b.text(-1.83, .58, r"$k_y = 2$", size=10.8, weight="bold")
    b.text(-1.83, .35, r"eV Å$^{-2}$", size=9.2)

    k = np.array(data["curvature_x_ev_per_a2"])
    results = data["response"]
    ref = results["analytical"]
    index = np.flatnonzero(k == 4.)[0]
    for ax in (c, d):
        ax.set_xscale("log", base=2)
        ax.set_xlim(.48, 16.5)
        ax.set_xticks([.5, 1., 2., 4., 8., 16.], labels=["0.5", "1", "2", "4", "8", "16"])
        ax.set_xlabel(r"Curvature $k_x$ (eV Å$^{-2}$)")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EBEF", lw=.8)
        ax.axvline(4., color=gold, dashes=(3, 3), lw=1.1)
    c.set(ylim=(0., 6.), yticks=np.arange(7), ylabel="Normalized response")
    for name, row, marker, color in (
        ("ionic_alpha_a3", data["ionic_solver_a3"], "s", coral),
        ("softening_ev", results["krylov"]["softening_ev"], "o", teal),
    ):
        norm = ref[name][index]
        c.plot(k, np.array(ref[name])/norm, color=color, lw=1.9)
        c.plot(k[::10], np.array(row)[::10]/norm, ls="none", color=color,
               marker=marker, markerfacecolor="white", markersize=4.45, markeredgewidth=1.1)
    c.text(.841, 4.72, "Ionic polarizability", color=coral, size=9.4, weight="bold")
    c.text(.60, 1.11, "Elastic softening", color=teal, size=9.4, weight="bold")
    c.plot([.92, .92], [1.41, 2.11], color=teal, lw=.84)
    c.plot([.82, .71], [4.80, 4.17], color=coral, lw=.84)
    c.text(4.30, 2.17, "Reference", color=navy, size=9.2)

    d.set(ylim=(-2.12, .69), yticks=[-2., -1.5, -1., -.5, 0., .5],
          ylabel=r"Dipole per unit strain (e Å)")
    d.axhline(0., color=navy, lw=.72)
    d.plot(k, -1./k, lw=1.5, color=blue, dashes=(4, 2))
    d.axhline(.25, lw=1.5, color=purple, dashes=(4, 2))
    d.plot(k, ref["dipole_per_strain_ea"], color=navy, lw=2.05)
    d.plot(k[::10], results["constrained_differences"]["dipole_per_strain_ea"][::10],
           marker="o", ls="none", color=navy, markerfacecolor="white", markersize=4.5, markeredgewidth=1.05)
    d.plot(4., 0., marker="o", color=gold, markeredgecolor=navy, markersize=6.4, zorder=8)
    d.text(.62, .36, "y mode", size=9.4, color=purple, weight="bold")
    d.text(.60, -.43, "Total", size=9.4, weight="bold")
    d.plot([.72, .72, .78], [-.51, -.71, -1.02], color=navy, lw=.8)
    d.text(1.14, -1.38, "x mode", size=9.4, color=blue, weight="bold")
    d.plot([1.10, .93], [-1.32, -1.09], color=blue, lw=.9)
    d.text(4.35, -.92, "Cancellation", size=9.2, weight="bold", color=navy)
    d.plot([4.28, 4.04], [-.85, -.10], lw=.9, color=gold)
    fig.savefig(target, dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("build/relaxation"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = calculate()
    stem = args.out_dir / "internal-relaxation"
    record = stem.with_suffix(".json")
    record.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(json.loads(record.read_text(encoding="utf-8")), stem.with_suffix(".png"))
    print(json.dumps(data["max_absolute_errors"], indent=2))


if __name__ == "__main__":
    main()
