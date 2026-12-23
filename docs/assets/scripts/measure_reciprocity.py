"""Finite differences of the force, effective field and dipole of a four-site cluster.

Run from the repository root
    python3 docs/assets/scripts/measure_reciprocity.py --out-dir build/reciprocity

The two parameter choices match tests/test_euclidean_symmetry.py. Neither requires
a fitted checkpoint. All spin coordinates are Cartesian and dimensionless.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import E3_miu_GNN as kernel


def cluster():
    elements = kernel.AtomicNumberTable([26])
    cfg = kernel.ModelConfig(
        num_channels=8, num_radial_basis=4, num_interactions=2, dtype="float64",
        enable_spin=True, enable_dmi=True, enable_qeq=True, enable_film=True,
        coupling_iterations=2,
    )
    model = kernel.MixedGranularityE3GNN(
        z_table=elements, atomic_energies_1d=np.zeros(1), cfg=cfg,
    ).eval()
    with torch.no_grad():
        spin = model.spin_layer
        for head in (spin.j_head, spin.di_gate, spin.dmi_gate):
            weight = head[-1].weight
            weight.copy_(torch.linspace(0.01, 0.08, weight.numel()).reshape_as(weight))
            head[-1].bias.fill_(0.03)

    def evaluate(r, s, field):
        cfg_row = kernel.Configuration(
            atomic_numbers=np.full(4, 26), positions=r.numpy(),
            properties={"field": field.numpy(), "total_charge": 0., "spins": s.numpy()},
            property_weights={"spins": 1.}, cell=20. * np.eye(3), pbc=(False,) * 3,
        )
        graph = kernel.AtomicData.from_config(cfg_row, z_table=elements, cutoff=cfg.r_max)
        out = model(
            kernel._TGBatch.from_data_list([graph]), training=False, compute_forces=True,
            compute_effective_field=True, compute_bec=True, retain_graph=False,
        )
        return {k: out[k].detach().flatten()
                for k in ("forces", "effective_field", "dipole", "charges", "energy")}

    def activate():
        with torch.no_grad():
            for layer in model.ground.core.film_layers:
                assert torch.count_nonzero(layer.weight[:, 2:]) == 0
                layer.weight[:, 3].copy_(torch.linspace(-0.08, 0.08, layer.out_features))

    r = torch.tensor([[0., 0., 0.], [2., 0.2, 0.1], [0.3, 1.8, -0.5], [-0.1, 0.7, 2.1]])
    s = torch.tensor([[0., 0., 1.], [0.3, 0., -0.9], [-0.5, 0.8, 0.2], [0.1, 0.8, 0.3]])
    field = torch.tensor([0.01, -0.02, 0.005])
    return evaluate, (r, s, field), activate


def column(evaluate, inputs, variable, component, step):
    """Change one coordinate and rebuild the graph and equilibrium at both ends."""
    dv = torch.zeros_like(inputs[variable])
    dv.view(-1)[component] = step
    rows = []
    for sign in (1., -1.):
        args = list(inputs)
        args[variable] = args[variable] + sign * dv
        rows.append(evaluate(*args))
    return {k: (rows[0][k] - rows[1][k]) / (2. * step) for k in rows[0]}


def measure(evaluate, inputs, h):
    r, s, field = inputs
    base = evaluate(*inputs)
    local = s.clone()
    local[1].neg_()
    dq = evaluate(r, local, field)["charges"] - base["charges"]
    reversal = evaluate(r, -s, field)
    signs = {k: -1 if k == "effective_field" else 1 for k in base}
    reversal_errors = {k: (base[k] - signs[k] * reversal[k]).abs().max().item() for k in base}
    f = base["forces"].view_as(r)
    g = base["effective_field"].view_as(s)
    # Rotate the external field together with the specimen.
    torques = torch.stack([torch.linalg.cross(r, f).sum(0), torch.linalg.cross(s, g).sum(0),
                           torch.linalg.cross(field, base["dipole"])])
    result = {
        "base_charges_e": base["charges"].tolist(),
        "single_spin_flip_delta_q_e": dq.tolist(),
        "global_reversal_max_abs_residual": reversal_errors,
        "net_force_eV_per_angstrom": f.sum(0).tolist(),
        "torques_position_spin_field_eV": torques.tolist(),
        "net_torque_eV": torques.sum(0).tolist(),
    }
    names = ("forces", "effective_field", "dipole")
    jac = []
    for k, x in enumerate(inputs):
        cols = [column(evaluate, inputs, k, j, h) for j in range(x.numel())]
        jac.append({name: torch.stack([c[name] for c in cols], dim=1) for name in names})
    pairs = ((0, 1, "F_S", "H_r", "eV/angstrom"), (0, 2, "F_E", "mu_r", "e"),
             (1, 2, "H_E", "mu_S", "e angstrom"))
    for i, j, key, reverse, unit in pairs:
        x, y = jac[j][names[i]], jac[i][names[j]].T
        result[key] = {
            "units": unit, "shape": list(x.shape),
            "direct": x.tolist(), "transpose_of": reverse, "reciprocal": y.tolist(),
            "max_abs_response": x.abs().max().item(),
            "max_abs_difference": (x - y).abs().max().item(),
        }
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-9)
    series = []
    for h0 in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7):
        # S_2y is component 4 in the zero-based, atom-major coordinate order.
        a = column(evaluate, inputs, 1, 4, h0)["forces"][0].item()
        b = column(evaluate, inputs, 0, 0, h0)["effective_field"][4].item()
        series.append(dict(step=h0, dF1x_dS2y=a, dH2y_dr1x=b, difference=abs(a-b)))
    result["step_scan"] = series
    assert max(reversal_errors.values()) < 1e-10
    assert abs(dq.sum()) < 1e-12
    assert f.sum(0).abs().max() < 1e-10 and torques.sum(0).abs().max() < 1e-10
    return result


def calculate():
    previous = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_default_dtype(torch.float64)
            torch.random.default_generator.manual_seed(37)
            evaluate, inputs, activate = cluster()
            h = 1e-5
            initial = measure(evaluate, inputs, h)
            activate()
            aligned = measure(evaluate, inputs, h)
    finally:
        torch.set_default_dtype(previous)
    assert max(map(abs, initial["single_spin_flip_delta_q_e"])) < 1e-12
    assert max(map(abs, aligned["single_spin_flip_delta_q_e"])) > 1e-9
    return dict(
        kernel_sha256=hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model="four Fe sites, controlled output weights, no fit", seed=37,
        torch_version=str(torch.__version__), dtype="float64", device="cpu",
        component_order="atom then Cartesian x, y, z", positions_angstrom=inputs[0].tolist(),
        spins=inputs[1].tolist(), field_V_per_angstrom=inputs[2].tolist(),
        step=dict(position_angstrom=h, spin=h, field_V_per_angstrom=h),
        initial=initial, aligned=aligned,
    )


def plot(data, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import LogLocator

    navy, teal, blue, coral = "#153B50", "#18757E", "#2C78A0", "#D98262"
    grey, pale, gold = "#C9CFD4", "#F2F6F8", "#C9A227"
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
        (.100, .596, .355, .298), (.588, .660, .371, .208),
        (.100, .103, .355, .338), (.588, .103, .371, .338))]
    for (x, y), letter, label in zip(
        ((.032, .956), (.515, .956), (.032, .502), (.515, .502)), "abcd",
        ("Charge transfer after a spin flip", "Magnetic response to an electric field",
         "Reciprocal mechanical response", "Dependence on perturbation size"),
    ):
        fig.text(x, y, letter, color=teal, size=14., weight="bold", va="center")
        fig.text(x+.031, y, label, size=11.7, weight="bold", va="center")

    # The sites are numbered in input order. All panels use the same two parameter sets.
    initial, aligned = data["initial"], data["aligned"]
    sites = np.arange(1, 5)
    a.set_axisbelow(True)
    a.grid(axis="y", color=pale, lw=1.3)
    a.axhline(0., lw=.9, color=navy)
    delta = np.array(aligned["single_spin_flip_delta_q_e"]) * 1e5
    a.vlines(sites, 0., delta, lw=2., color=teal)
    a.scatter(sites, 1e5*np.array(initial["single_spin_flip_delta_q_e"]), s=50,
              facecolor="white", edgecolor=coral, linewidth=1.7, zorder=5, label="Initial")
    a.scatter(sites, delta, color=teal, s=59, zorder=4, label="Alignment active")
    for i, val in zip(sites, delta):
        a.annotate(f"{val:+.2f}".replace("-", "−"),
               xy=(i, val), xytext=(0, 6*np.sign(val)), textcoords="offset points",
               color=teal, ha="center", va="bottom" if val > 0 else "top", size=9.4)
    changes = np.concatenate(([0.], delta, 1e5*np.array(initial["single_spin_flip_delta_q_e"])))
    pad = .16 * max(1., float(np.ptp(changes)))
    a.set(xlim=(.42, 4.58), ylim=(float(changes.min())-pad, float(changes.max())+pad),
          ylabel=r"Charge change ($10^{-5}\,e$)")
    a.set_xticks(sites, ["Site 1", "Site 2", "Site 3", "Site 4"])
    a.tick_params(axis="x", length=0, pad=7)
    a.legend(loc="upper right", borderaxespad=.1, handletextpad=.35)

    response = np.array(aligned["H_E"]["direct"]).T * 1e3
    colormap = LinearSegmentedColormap.from_list("signed", [blue, "#FFFFFF", coral])
    im = b.imshow(response, cmap=colormap, vmin=-1.6, vmax=1.6, aspect="auto", interpolation="none")
    for x in (2.5, 5.5, 8.5):
        b.axvline(x, color="white", lw=3.)
    for i in range(4):
        b.text(3*i+1, -.68, f"Site {i+1}", ha="center", va="bottom", size=9.7)
    for spine in b.spines.values():
        spine.set_visible(False)
    b.set_xticks(range(12), list("xyz"*4))
    b.set_yticks([0, 1, 2], list("xyz"))
    b.set_ylabel("Electric field axis")
    b.tick_params(length=0, pad=4.)
    b.set_xlabel("Effective field component", labelpad=2.)
    bar = fig.colorbar(im, cax=fig.add_axes((.797, .569, .159, .016)), orientation="horizontal",
                       ticks=[-1.5, 0., 1.5])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0., pad=2., labelsize=8.4)
    fig.text(.575, .573, r"$\partial H^{\mathrm{eff}}/\partial \mathcal{E}$ ($10^{-3}\,e$ Å)", fontsize=10.3, va="center")

    c.plot([-5., 5.], [-5., 5.], color=navy, lw=.9, ls="--", zorder=1)
    c.axhline(0, color=grey, lw=.7)
    c.axvline(0, color=grey, lw=.7)
    for case, color, marker, style, label in (
        (initial, coral, "o", "none", "Initial"), (aligned, teal, "s", teal, "Alignment active")
    ):
        x = np.ravel(case["F_S"]["direct"]) * 1e3
        y = np.ravel(case["F_S"]["reciprocal"]) * 1e3
        c.scatter(x, y, s=21, lw=.9, marker=marker, edgecolor=color, facecolor=style,
                  alpha=.83, label=label, zorder=2 if case is aligned else 3)
    c.set(xlim=(-5., 5.), ylim=(-5., 5.),
          xlabel=r"$\partial F/\partial S$ ($10^{-3}$ eV Å$^{-1}$)",
          ylabel=r"$\partial H^{\mathrm{eff}}/\partial r$ ($10^{-3}$ eV Å$^{-1}$)")
    c.legend(loc="upper left", handletextpad=.35)
    c.text(.98, .055, "144 pairs per setting", size=9., transform=c.transAxes, ha="right")

    scan = aligned["step_scan"]
    h, err = np.array([(v["step"], v["difference"]) for v in scan]).T
    d.loglog(h, err, color=teal, lw=1.6, marker="o", ms=6., mec="white", mew=.9, zorder=3)
    # An order-two guide through the largest-step result, displaced for visibility.
    d.loglog(h[:5], 5.*err[0]*(h[:5]/h[0])**2, color=gold, lw=1.45, ls=(0, (4, 2)))
    d.text(2.6e-4, 1.8e-10, r"$h^2$", color=navy, fontsize=11.)
    d.set(xlabel=r"Step $h$ in spin units or Å", ylabel=r"Absolute difference (eV Å$^{-1}$)",
          xlim=(5e-8, 2e-2), ylim=(9e-15, 1e-8))
    d.xaxis.set_major_locator(LogLocator(base=10., numticks=8))
    d.yaxis.set_major_locator(LogLocator(base=10., numticks=8))
    d.minorticks_off()
    d.grid(which="major", color="#E3E8EC", lw=.75)
    d.text(.035, .90, r"$F_{1x}$ and $H^{\mathrm{eff}}_{2y}$", transform=d.transAxes, size=10.5)
    d.text(.035, .813, "Alignment active", transform=d.transAxes, color=teal, size=9.)
    fig.savefig(filename, dpi=260, metadata={"Author": "Yufeng Zhan and Guohua Hu"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("build/reciprocity"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = calculate()
    stem = args.out_dir / "coupled-reciprocity"
    stem.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    plot(result, stem.with_suffix(".png"))
    for case in ("initial", "aligned"):
        for key in ("F_S", "F_E", "H_E"):
            item = result[case][key]
            print(case, key, item["max_abs_response"], item["max_abs_difference"], item["units"])


if __name__ == "__main__":
    main()
