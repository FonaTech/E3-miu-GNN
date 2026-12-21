"""Angular message experiment at fixed bond lengths.

From the repository root run
    python3 docs/assets/scripts/measure_angular.py --out-dir build/angle

The graph and weights match test_bond_angle_at_fixed_distances. The probes
observe two interactions in an untrained network. A forward hook can hold a
subset of the second scalar update's inputs at the straight geometry.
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


@torch.no_grad()
def sweep():
    torch.random.default_generator.manual_seed(37)
    width = 8
    model = kernel.FastEquivariantCoreO3(
        num_elements=2, hidden=width, num_layers=2, rbf_dim=5, r_max=4.,
        cfg=kernel.ModelConfig(dtype="float64"),
    ).eval()
    angles = np.linspace(90., 180., 181)
    rad = np.deg2rad(angles)
    cosine, sine = np.cos(rad), np.sin(rad)
    cosine[0], sine[-1] = 0., 0.
    n = len(angles)
    positions = np.zeros((n, 3, 3))
    positions[:, 1, 0] = 3.
    positions[:, 2, :2] = 3.*np.stack([cosine, sine], axis=-1)
    outer = np.linalg.norm(positions[:, 1] - positions[:, 2], axis=-1)
    assert outer.min() > 4.
    edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])
    indices = edges[:, None, :] + 3*torch.arange(n)[None, :, None]
    graph = SimpleNamespace(atom_types=torch.tensor([0, 1, 1]).repeat(n),
                            positions=torch.tensor(positions).reshape(-1, 3),
                            edge_index=indices.reshape(2, -1), shifts=torch.zeros(4*n, 3))

    def probe(frozen):
        capture = {}

        def first(module, args, features):
            for i, label in ((0, "s"), (1, "v"), (3, "t2")):
                capture[label] = features[i][::3].detach().clone()

        def clamp(module, args):
            features = args[0].clone()
            assert features.shape == (3*n, 5*width)
            for block in frozen:
                which = slice(block*width, (block+1)*width)
                features[::3, which] = features[-3, which].clone()
            return (features,)

        def quadrupole_input(module, args):
            capture["t2_before_gate"] = args[0][::3].clone()

        handles = [model.layers[0].register_forward_hook(first),
                   model.layers[0].t2_act_norm.register_forward_pre_hook(quadrupole_input),
                   model.layers[1].update.register_forward_pre_hook(clamp)]
        try:
            capture["final"] = model(graph)[0][::3]
        finally:
            for handle in handles:
                handle.remove()
        return capture

    natural = probe(())
    v, t = natural["v"], natural["t2"]

    def angular_power(p, row):
        # Undo the invariant radial cap y = x/sqrt(1 + |x|^2/100^2).
        raw = (p / (1.-p/10000.)).sum(-1)
        return (raw/raw[row]).numpy()

    polar = angular_power(v.square().sum(-1), 0)
    # The rank-two activation reads sqrt(|T|^2 + 1e-12) before its final gain.
    quadrupole = angular_power(natural["t2_before_gate"].square()-1.e-12, -1)
    modulated = t.square().sum((-2, -1))
    modulated = (modulated / modulated[-1]).numpy()
    p_ref, t_ref = 1.+cosine, .25+.75*cosine**2
    np.testing.assert_allclose(polar, p_ref, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(quadrupole, t_ref, atol=1.e-12, rtol=1.e-12)

    def delta(y):
        return (y-y[-1]).numpy()

    delta_s1 = delta(natural["s"])
    curves = {"full": delta(natural["final"])}
    for name, frozen in (("polar_only", (4,)), ("rank_two_only", (2,)), ("both_fixed", (2, 4))):
        curves[name] = delta(probe(frozen)["final"])
    assert np.max(np.abs(delta_s1)) < 1.e-12
    assert np.max(np.abs(curves["both_fixed"])) < 1.e-12
    assert np.max(np.abs(curves["full"])) > 1.e-9
    return {
        "source": {"file": "E3_miu_GNN.py", "sha256": hashlib.sha256(
            Path(kernel.__file__).read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": str(torch.__version__), "dtype": "float64", "device": "cpu", "seed": 37,
            "width": width, "layers": 2, "radial_basis_size": 5, "cutoff_A": 4., "bond_A": 3.,
            "state": "initial weights", "central_index_in_graph": 0},
        "angle_deg": angles.tolist(), "outer_distance_A": outer.tolist(),
        "first_layer": {"scalar_change": delta_s1.tolist(),
                        "polar_norm": v.square().sum((-2, -1)).sqrt().tolist(),
                        "polar_power": polar.tolist(), "rank_two_power": quadrupole.tolist(),
                        "gated_rank_two_power": modulated.tolist(),
                        "polar_law": p_ref.tolist(), "rank_two_law": t_ref.tolist()},
        "second_layer_change": {name: r.tolist() for name, r in curves.items()},
        "summary": {"max_abs_polar_law_error": float(np.max(np.abs(polar-p_ref))),
                    "max_abs_rank_two_law_error": float(np.max(np.abs(quadrupole-t_ref))),
                    "max_abs_first_scalar_change": float(np.max(np.abs(delta_s1))),
                    "max_abs_second_scalar_change": {name: float(np.max(np.abs(c)))
                                                     for name, c in curves.items()},
                    "peak_second_scalar_at_deg": {name: float(angles[np.argmax(np.max(np.abs(c), axis=1))])
                                                  for name, c in curves.items()}}}


def calculate():
    previous = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_default_dtype(torch.float64)
            return sweep()
    finally:
        torch.set_default_dtype(previous)


def plot(data, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, Wedge
    from matplotlib.ticker import NullLocator

    navy, teal, blue, coral = "#153B50", "#18757E", "#2C78A0", "#D98262"
    grey, pale, gold, purple = "#C9CFD4", "#F2F6F8", "#C9A227", "#7B6A9B"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 10.5,
        "axes.edgecolor": navy, "axes.labelcolor": navy, "axes.linewidth": .8,
        "text.color": navy, "xtick.color": navy, "ytick.color": navy,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 9.4, "ytick.labelsize": 9.4, "legend.fontsize": 9.,
        "legend.frameon": False, "savefig.facecolor": "white", "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(10.8, 7.8))
    a, b, c, d = [fig.add_axes(box) for box in (
        (.060, .555, .398, .348), (.588, .604, .371, .297),
        (.096, .100, .363, .324), (.613, .126, .320, .293))]
    for (x, y), letter, label in zip(
        ((.032, .956), (.515, .956), (.032, .490), (.515, .490)), "abcd",
        ("Two bonds of fixed length", "Angular dependence of the first messages",
         "Scalar changes at the central site", "Contributions to the second update"),
    ):
        fig.text(x, y, letter, color=teal, size=14., weight="bold", va="center")
        fig.text(x+.031, y, label, size=11.65, weight="bold", va="center")

    a.set_aspect("equal")
    a.set(xlim=(-3.66, 3.66), ylim=(-1.15, 3.6))
    a.set_axis_off()
    phi = np.deg2rad(126.)
    u = np.array([1., 0.])
    w = np.array([np.cos(phi), np.sin(phi)])
    origin = np.zeros(2)
    a.add_patch(Wedge(origin, 3., 90., 180., facecolor=pale, edgecolor="none"))
    a.add_patch(Arc(origin, 6., 6., theta1=90, theta2=180, color=blue, lw=1.25))
    for angle in (90., 108., 144., 162., 180.):
        loc = 3.*np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        a.plot(*np.stack([origin, loc]).T, color=grey, lw=.8, dashes=(2, 3))
        a.add_patch(Circle(loc, .12, ec=blue, fc="white", lw=1.05, zorder=3))
    a.text(.23, 3.01, "90°", color=blue, va="center")
    a.text(-3., -.27, "180°", color=blue, va="top", ha="center")
    a.plot(*np.stack([3.*u, 3.*w]).T, ls=(0, (4, 3)), color=purple, lw=1.5)
    a.text(1.98, 2.19, "Outer pair", ha="center", color=purple, weight="bold", size=9.5)
    a.text(1.98, 1.79, "Beyond the cutoff", ha="center", color=purple, size=9.)
    a.plot([1.64, 1.34], [1.59, .88], color=purple, lw=.85)
    for v in (u,w):
        ends = np.stack([origin, 3.*v])
        a.plot(*ends.T, lw=5., color=navy, solid_capstyle="round")
        a.plot(*ends.T, lw=3.3, color="#C5DEE3", solid_capstyle="round")
        a.add_patch(Circle(3.*v, .21, ec=navy, fc=teal, lw=1.1, zorder=4))
        a.add_patch(Circle(3.*v, .13, ec="white", fc="none", lw=.8, zorder=5))
    a.add_patch(Circle(origin, .245, ec=navy, fc=gold, lw=1., zorder=4))
    a.add_patch(Circle(origin, .16, ec="white", fc="none", lw=.8, zorder=5))
    a.add_patch(Arc(origin, 1.64, 1.64, theta1=0., theta2=np.rad2deg(phi), ec=coral, lw=1.7))
    a.text(.46, .52, r"$\theta$", color=navy, ha="center", va="center", size=12)
    a.text(1.56, -.28, "3 Å", ha="center", va="top")
    a.text(-1.54, 1.02, "3 Å", ha="center", va="center", rotation=-54.)
    a.text(0., -.99, "Cutoff radius  4 Å", ha="center", va="center", size=9.6)

    angle = data["angle_deg"]
    first = data["first_layer"]
    for ax in (b, c):
        ax.set(xlim=(90., 180.), xticks=[90, 105, 120, 135, 150, 165, 180],
               xlabel=r"Bond angle $\theta$ (degrees)")
        ax.grid(axis="y", color="#E4EBEF", lw=.9)
        ax.set_axisbelow(True)
    for key, name, color, symbol in (("polar", "Polar vector", teal, "o"),
                                     ("rank_two", "Rank two", purple, "s")):
        b.plot(angle, first[key+"_law"], color=color, lw=1.85)
        b.plot(angle[5::15], first[key+"_power"][5::15], ls="none", color=color, marker=symbol,
               markersize=4.6, markerfacecolor="white", markeredgewidth=1.3)
    b.text(92., .608, "Polar vector", color=teal, weight="bold", size=9.5)
    b.text(140., .967, "Rank two", color=purple, weight="bold", size=9.5)
    b.set(ylim=(-.03,1.06), yticks=[0., .25, .5, .75, 1.], ylabel="Normalized squared norm")

    y = 1.e5*np.asarray(data["second_layer_change"]["full"])
    for i in range(y.shape[1]):
        color = teal if i==y[0].argmax() else purple if i==y[0].argmin() else blue
        c.plot(angle, y[:, i], color=color, lw=1.85 if color!=blue else 1.13,
               alpha=1. if color!=blue else .68)
    c.plot(angle, np.asarray(first["scalar_change"])[:, 0]*1.e5, color=coral, lw=1.9, ls="--")
    c.set(ylim=(-1.21, 2.04), yticks=[-1., 0., 1., 2.], ylabel=r"Change from 180° ($10^{-5}$)")
    c.text(125., 1.43, "Second update", color=teal, weight="bold", size=9.5)
    c.text(142., -.67, "First update", color=navy, size=9.4)
    c.annotate("", xy=(161., 0.), xytext=(157., -.47),
               arrowprops={"arrowstyle":"->", "color":coral, "lw":1.05})

    d.set_xscale("log")
    d.set(xlim=(1.e-17, 1.e-3), ylim=(-.5, 3.55),
          xlabel="Largest absolute scalar change")
    d.spines["left"].set_visible(False)
    d.set_yticks([3, 2, 1, 0], ["Both", "Polar only", "Rank two only", "Both fixed"])
    d.tick_params(axis="y", length=0, pad=5)
    d.set_xticks([1.e-16, 1.e-13, 1.e-10, 1.e-7, 1.e-4])
    d.xaxis.set_minor_locator(NullLocator())
    maxima = data["summary"]["max_abs_second_scalar_change"]
    for y, (key,color) in enumerate((("both_fixed",navy),("rank_two_only",purple),
                                      ("polar_only",teal),("full",blue))):
        val = maxima[key]
        d.plot([1.e-17,1.e-3], [y,y], color="#E4EBEF", lw=.85)
        d.plot([1.e-17,val], [y,y], color=color, lw=1.9)
        d.scatter(val, y, color=color, s=50, zorder=5, edgecolor="white", lw=.85)
        exponent = int(np.floor(np.log10(val)))
        x, align = (val*5., "left") if y==0 else (val/3.05, "right")
        number = r"$%.3f\times10^{%d}$" % (val/10.**exponent, exponent)
        d.text(x, y+.105, number, ha=align, va="bottom", color=navy, size=9.3)
    fig.savefig(filename, dpi=320)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("build/angle"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "angular-messages"
    results = calculate()
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot(results, stem.with_suffix(".png"))
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
