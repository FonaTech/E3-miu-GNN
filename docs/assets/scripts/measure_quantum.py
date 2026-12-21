"""Bloch sums and screening in analytical chain and polar models.

Run from the repository root
    python3 docs/assets/scripts/measure_quantum.py --out-dir build/quantum

The calculation uses the CPU implementation, a single-orbital chain and
the dipole parameters of _epc_polar_checks in tests/test_kernel_regression.py.
It requires no checkpoint or material-specific data.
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


def compare(reference, calculated):
    """Retain the values and discrepancies from each independent evaluation."""
    x, y = np.asarray(reference), np.asarray(calculated)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite response")
    np.testing.assert_allclose(y, x, atol=2e-13, rtol=2e-12)
    return dict(model=x.tolist(), kernel=y.tolist(), max_abs=float(np.max(np.abs(x-y))),
                max_scaled=float(np.max(np.abs(x-y) / np.maximum(1., np.abs(x)))))


def constant(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def chain(kernel):
    """Fourier transform three image blocks of each operator in the cell gauge."""
    grid = np.linspace(-.5, .5, 241)
    points = np.column_stack((grid, np.zeros((len(grid), 2))))
    offsets = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
    row = SimpleNamespace(nodes=slice(0, 1), pairs=np.zeros(3, dtype=np.int64), offset=offsets)

    def transform(values):
        blocks = torch.zeros((3, 1, 1, 2), dtype=torch.float64)
        blocks[:, 0, 0, 0] = constant(values)
        return kernel._bloch_blocks(blocks, row, points, torch)

    hopping, overlap, shift = -1., .10, 3.
    h = transform([hopping, 0., hopping])
    s = transform([overlap, 1., overlap])
    orthogonal = kernel._band_eigh(h, None, torch)[0][:, 0].numpy()
    bands = kernel._band_eigh(h, s, torch)[0][:, 0].numpy()
    moved = kernel._band_eigh(h+shift*s, s, torch)[0][:, 0].numpy()

    stiffness, mass = 1., 1.
    blocks = np.zeros((3, 3, 3))
    blocks[:, 0, 0] = stiffness * np.array([-1., 2., -1.])
    table = kernel.HarmonicForceConstants(
        offsets, blocks, np.array([True, False, False]), "torch", torch.device("cpu"),
    )
    dynamical = torch.cat(list(table.iter_dynamical(points, [mass]))).numpy()
    if np.any(dynamical[..., 1]) or np.min(dynamical[:, 0, 0, 0]) < 0.:
        raise ArithmeticError("Expected a stable real longitudinal branch")
    omega = np.sqrt(dynamical[:, 0, 0, 0] * mass / stiffness)
    phase = 2.*np.cos(2.*np.pi*grid)
    return dict(
        source="One orbital and one longitudinal spring per cell, images -1, 0, +1",
        implementation=["_bloch_blocks", "_band_eigh", "HarmonicForceConstants.iter_dynamical"],
        units="eV for energy, eV/angstrom^2 for stiffness, amu for mass",
        hopping_ev=hopping, overlap=overlap, energy_shift_ev=shift, stiffness=stiffness, mass=mass,
        offsets=offsets.tolist(), fractional_wave_vector=grid.tolist(),
        orthogonal_ev=compare(hopping*phase, orthogonal),
        band_ev=compare(hopping*phase/(1.+overlap*phase), bands),
        change_ev=compare(np.full_like(grid, shift), moved-bands),
        acoustic_scaled=compare(2.*np.abs(np.sin(np.pi*grid)), omega),
        acoustic_tangent_scaled=(2.*np.pi*np.abs(grid)).tolist(),
    )


def integral_k0(x):
    """Independent quadrature of K0(x) = integral exp(-x cosh(t)) dt, t from 0 to infinity."""
    # The smallest argument is 1.3e-5. At the upper boundary x*cosh(t) >= 60.
    upper = np.arccosh(60./np.min(x))
    nodes, weights = np.polynomial.legendre.leggauss(160)
    values = np.exp(-x[:, None]*np.cosh(.5*upper*(1.+nodes)))
    return .5*upper*(values @ weights)


def polar(kernel):
    """One nonzero longitudinal wave, zero metal probability and isotropic tensors."""
    q = np.geomspace(1.e-5, .1, 161)
    axis = np.array([1., -2., 3.]) / np.sqrt(14.)
    cartesian = q[:, None]*axis
    response, measure, ewald, radius = 4.3, 11., .12, 1.3
    alpha = constant(response*np.eye(3))
    ke = float(kernel.COULOMB_EV_ANGSTROM)
    scale = (ke/measure)*np.exp(-q*q/(4.*ewald))
    bessel = integral_k0(radius*q)
    source = {
        "bulk": 4.*np.pi/(response*q),
        "sheet": 2.*np.pi/(1.+2.*np.pi*response*q),
        "wire": 2.*bessel*q/(1.+2.*bessel*response*q*q),
    }
    dipole = {}
    for dim, name in [(3, "bulk"), (2, "sheet"), (1, "wire")]:
        field = kernel._epc_coulomb(
            cartesian, dim, measure, alpha, constant(0.), torch, ewald=ewald, radius=radius,
        ).numpy()
        analytical = scale*source[name]
        numerical = q*field
        dipole[name] = dict(
            ev_per_angstrom=compare(analytical, numerical),
            normalized=compare(analytical/analytical[-1], numerical/numerical[-1]),
        )
    bare = np.asarray(dipole["sheet"]["ev_per_angstrom"]["kernel"])
    screened = []
    for kappa in (1.e-4, 1.e-3, 1.e-2):
        derivative = kappa/(2.*np.pi*ke)
        carrier = kernel._epc_carriers(2, constant(0.), 0., radius, torch, dn_dmu=constant(derivative))
        field = kernel._epc_coulomb(
            cartesian, 2, measure, alpha, constant(0.), torch, ewald=ewald,
            radius=radius, carriers=carrier,
        ).numpy()
        denominator = q*(1.+2.*np.pi*response*q)
        screened.append(dict(kappa_per_angstrom=kappa, dn_dmu_per_ev_a2=derivative,
                             ratio=compare(denominator/(denominator+kappa), q*field/bare)))
    return dict(
        source="tests/test_kernel_regression.py, _epc_polar_checks, longitudinal unit charge",
        implementation=["_epc_coulomb", "_epc_carriers"],
        units="Q in 1/angstrom. Measure in angstrom^d. Response in angstrom^(3-d).",
        longitudinal_axis=axis.tolist(), probability_metal=0., response=response, measure=measure,
        ewald_per_a2=ewald, wire_radius_a=radius, coulomb_ev_a=ke, wave_vector_per_a=q.tolist(),
        reference_wave_vector_per_a=float(q[-1]), dipole=dipole, sheet_screening=screened,
    )


@torch.no_grad()
def calculate(kernel):
    return dict(
        evidence="Analytical model and numerical simulation in double precision on a CPU",
        source="docs/QUANTUM_BAND_AND_EPC.md, chain and macroscopic electric field equations",
        kernel_sha256=hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy_version=np.__version__, torch_version=str(torch.__version__), chain=chain(kernel),
        polar=polar(kernel),
    )


def plot(data, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext

    navy, teal, blue, coral = "#153B50", "#18757E", "#2C78A0", "#D98262"
    sage, purple, gold = "#4B987B", "#7B6A9B", "#C9A227"
    grey, pale = "#8A8F98", "#E1E7EB"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 7.,
        "axes.edgecolor": navy, "axes.labelcolor": navy, "axes.linewidth": .6,
        "text.color": navy, "xtick.color": navy, "ytick.color": navy,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "legend.frameon": False, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(180/25.4, 136/25.4))
    a, b, c, d = [fig.add_axes(box) for box in (
        (.101, .617, .358, .284), (.583, .617, .377, .284),
        (.101, .154, .358, .285), (.583, .154, .377, .285))]
    for (x, y), letter, label in zip(
        ((.032, .956), (.515, .956), (.032, .492), (.515, .492)), "abcd",
        ("Orbital overlap in a chain", "Longitudinal acoustic mode",
         "Polar coupling by dimension", "Carrier screening in a sheet"),
    ):
        fig.text(x, y, letter, color=teal, size=9.5, weight="bold", va="center")
        fig.text(x+.031, y, label, size=8.2, weight="bold", va="center")

    def series(ax, x, pair, color, marker, step, label=None, zorder=3):
        ax.plot(x, pair["model"], color=color, lw=1.45, zorder=zorder, label=label)
        indices = np.arange(step//2, len(x)-1, step)
        ax.plot(x[indices], np.asarray(pair["kernel"])[indices], ls="none", marker=marker,
                markersize=3.45, markeredgewidth=.85, markeredgecolor=color, markerfacecolor="white",
                zorder=zorder+1)

    chain = data["chain"]
    x = np.array(chain["fractional_wave_vector"])
    for ax, symbol in ((a, "k"), (b, "q")):
        ax.set(xlim=(-.50, .50), xlabel=f"Fractional wave vector  ${symbol}$")
        ax.set_xticks([-.5, -.25, 0., .25, .5], ["−½", "−¼", "0", "¼", "½"])
        ax.grid(axis="y", color=pale, lw=.5)
        ax.axvline(0., color=pale, lw=.6)
    series(a, x, chain["band_ev"], purple, "o", 16, "Overlap 0.10")
    a.plot(x, chain["orthogonal_ev"]["model"], color=grey, lw=1.05, ls="--", label="Orthogonal")
    a.set(ylabel="Band energy (eV)", ylim=(-2.28, 2.75), yticks=[-2, -1, 0, 1, 2])
    clean = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.)
    a.legend(loc="upper center", handlelength=2., borderaxespad=.17, labelspacing=.35, **clean)

    tangent = np.asarray(chain["acoustic_tangent_scaled"])
    mid = np.abs(x) <= .265
    b.plot(x[mid], tangent[mid], ls="--", lw=1.0, color=grey)
    series(b, x, chain["acoustic_scaled"], sage, "o", 16)
    b.set(ylabel=r"Scaled frequency  $\omega\sqrt{M/K}$", ylim=(-.05, 2.15),
          yticks=[0., .5, 1., 1.5, 2.])
    bg = dict(facecolor="white", edgecolor="none", pad=1.)
    b.text(.5, .94, "Long-wave limit", ha="center", va="top", size=6.7, transform=b.transAxes, bbox=bg)
    b.text(.5, .84, r"$2\pi |q|$", ha="center", va="top", size=7., transform=b.transAxes, bbox=bg)
    b.annotate("", xy=(.222, 2.*np.pi*.222), xytext=(.056, 1.62),
               arrowprops=dict(arrowstyle="->", lw=.65, color=navy))

    polar = data["polar"]
    q = np.array(polar["wave_vector_per_a"])
    for ax in (c, d):
        ax.set_xscale("log")
        ax.set(xlim=(q[0], q[-1]), xlabel=r"Wave number  $Q$ (Å$^{-1}$)")
        ax.xaxis.set_major_locator(FixedLocator([1.e-5, 1.e-4, 1.e-3, 1.e-2, .1]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.grid(color=pale, lw=.52)
    c.set_yscale("log")
    c.set(ylabel="Relative dipole amplitude", ylim=(5.e-4, 2.6e4))
    c.yaxis.set_major_locator(FixedLocator([1.e-3, .01, .1, 1., 10., 100., 1000., 10000.]))
    c.yaxis.set_minor_locator(FixedLocator([]))
    for name, color, marker in (("bulk", purple, "o"), ("sheet", blue, "s"), ("wire", teal, "^")):
        series(c, q, polar["dipole"][name]["normalized"], color, marker, 16)
    for y, name, color in ((490., "Bulk", purple), (17., "Sheet", blue), (.022, "Wire", teal)):
        c.text(1.38e-5, y, name, color=color, size=7., weight="bold", va="center", bbox=bg)
    d.set(ylabel="Fraction of dipole amplitude", ylim=(-.04, 1.06),
          yticks=[0., .25, .50, .75, 1.])
    for item, color, marker in zip(polar["sheet_screening"], (teal, gold, coral), ("o", "s", "^")):
        exponent = int(round(np.log10(item["kappa_per_angstrom"])))
        series(d, q, item["ratio"], color, marker, 16, rf"$10^{{{exponent}}}$")
    d.legend(loc="upper left", title=r"$\kappa_2$ (Å$^{-1}$)", title_fontsize=6.8,
             labelspacing=.14, handlelength=1.9, borderaxespad=.14, **clean)

    fig.legend([Line2D([], [], color=navy, lw=1.45),
                Line2D([], [], ls="none", marker="o", markerfacecolor="white",
                       markeredgecolor=navy, markersize=4., markeredgewidth=.85)],
               ["Analytical model", "Kernel evaluation"], loc="center", ncol=2,
               columnspacing=3., fontsize=7., bbox_to_anchor=(.52, .030))
    fig.savefig(filename, dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("build/quantum"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3],
                        help="Path to a checkout containing E3_miu_GNN.py")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    import E3_miu_GNN as kernel

    result = calculate(kernel)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "quantum-chain-and-screening"
    raw = stem.with_suffix(".json")
    raw.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(json.loads(raw.read_text(encoding="utf-8")), stem.with_suffix(".png"))
    print("Band energy, maximum difference (eV)", result["chain"]["band_ev"]["max_abs"])
    print("Scaled acoustic frequency, maximum difference", result["chain"]["acoustic_scaled"]["max_abs"])
    for name, row in result["polar"]["dipole"].items():
        print(name, "maximum normalized difference", row["normalized"]["max_abs"])


if __name__ == "__main__":
    main()
