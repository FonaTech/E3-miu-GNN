#!/usr/bin/env python3
"""Generate the physical examples and numerical checks for E3-miu-GNN.

The specified kernel supplies numerical results. The architecture diagram uses the
source map and the dependency plan returned by the model registry.
The numerical records accompany the rendered PNGs in a JSON file.

Usage:
    python3 docs/assets/scripts/generate_kernel_figures.py \
        --kernel E3_miu_GNN.py \
        --out-dir docs/assets/generated
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MLX_ENABLE_TF32", "0")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/e3mu_mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

# Shared colors for the E3-miu-GNN figures
PALETTE = {
    "navy": "#153B50",
    "teal": "#18757E",
    "cyan": "#2C78A0",
    "coral": "#D98262",
    "green": "#4B987B",
    "purple": "#7B6A9B",
    "gold": "#C9A227",
    "crimson": "#B84A4A",
    "grey": "#6E7681",
    "lgrey": "#C9CFD4",
    "pale": "#F2F6F8",
    "grid": "#E3E8EC",
}

DPI = 300


def apply_journal_style(base: float = 9.0) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.titlesize": base + 1.0,
        "axes.titleweight": "bold",
        "axes.labelsize": base,
        "xtick.labelsize": base - 0.8,
        "ytick.labelsize": base - 0.8,
        "legend.fontsize": base - 1.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D8DEE4",
        "legend.framealpha": 0.92,
        "axes.edgecolor": "#4A5560",
        "axes.labelcolor": PALETTE["navy"],
        "axes.titlecolor": PALETTE["navy"],
        "xtick.color": "#4A5560",
        "ytick.color": "#4A5560",
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=PALETTE["navy"],
        va="bottom",
        ha="left",
    )


def load_kernel_module(kernel_path: Path):
    spec = importlib.util.spec_from_file_location("e3_miu_gnn_live", str(kernel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e3_miu_gnn_live"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Figure 1: Deterministic Physics Invariants + Torch vs MLX Metal GPU Parity
# ---------------------------------------------------------------------------
def build_fig1_physics_and_mlx(mod, out_dir: Path, cached_mlx_parity: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    torch.manual_seed(7)
    np.random.seed(7)
    base_results = mod.run_physics_self_tests(seed=7)

    # Extra live Socket-v6 / optical / charge / supercell invariants in FP64
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    extra_checks: Dict[str, Tuple[float, float]] = {}
    mlx_parity: List[Dict[str, Any]] = []

    try:
        # 1) Supercell invariance with nonzero net charge (Q/N intensive conditioning)
        zt = mod.AtomicNumberTable([14, 8])
        cfg_q = mod.ModelConfig(
            num_channels=8, num_radial_basis=4, num_interactions=1,
            condition_charge=True, dtype="float64",
        )
        m_q = mod.MixedGranularityE3GNN(z_table=zt, atomic_energies_1d=np.zeros(2), cfg=cfg_q).double().eval()
        cell1 = np.diag([4.2, 4.2, 16.0])
        pos1 = np.asarray([[0.0, 0.0, 8.0], [2.1, 2.1, 8.3]], dtype=float)
        z1 = np.asarray([14, 8])
        c1 = mod.Configuration(
            atomic_numbers=z1, positions=pos1, cell=cell1, pbc=(True, True, False),
            properties={"total_charge": 0.5, "field": np.zeros(3)}, property_weights={},
        )
        pos2, z2 = [], []
        for ix in range(2):
            for iy in range(2):
                shift = ix * cell1[0] + iy * cell1[1]
                pos2.append(pos1 + shift)
                z2.append(z1)
        pos2 = np.concatenate(pos2, axis=0)
        z2 = np.concatenate(z2, axis=0)
        cell2 = np.diag([8.4, 8.4, 16.0])
        c2 = mod.Configuration(
            atomic_numbers=z2, positions=pos2, cell=cell2, pbc=(True, True, False),
            properties={"total_charge": 2.0, "field": np.zeros(3)}, property_weights={},
        )
        g1 = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c1, z_table=zt, cutoff=cfg_q.r_max)])
        g2 = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c2, z_table=zt, cutoff=cfg_q.r_max)])
        with torch.no_grad():
            e1 = float(m_q(g1, training=False, compute_forces=False, use_response_terms=False)["energy"])
            e2 = float(m_q(g2, training=False, compute_forces=False, use_response_terms=False)["energy"])
        extra_checks["2x2 supercell (Q != 0)"] = (abs(e2 / 4.0 - e1), 1e-10)

        # 2) Centrosymmetric SHG inversion cancellation & non-centrosymmetric nonzero check
        zt_shg = mod.AtomicNumberTable([14, 16])
        cfg_opt = mod.ModelConfig(
            num_channels=8, num_radial_basis=4, num_interactions=1,
            optics_poles=8, shg_bond_response=True, shg_virtual_moments=True,
            optical_sum_budget=True, dtype="float64",
        )
        m_opt = mod.MixedGranularityE3GNN(z_table=zt_shg, atomic_energies_1d=np.zeros(2), cfg=cfg_opt).double().eval()
        # Activate optical sockets
        if hasattr(m_opt, "set_active_sockets"):
            m_opt.set_active_sockets(("pes_core", "static_em", "linear_optics_rpa", "exciton_bse", "nonlinear_shg"))
        # Exact centrosymmetric 4-atom dimer pair around (3,3,9)
        p_cs = np.asarray([
            [2.0, 3.0, 9.0], [4.0, 3.0, 9.0],
            [3.0, 2.1, 10.1], [3.0, 3.9, 7.9],
        ], dtype=float)
        c_cs = mod.Configuration(
            atomic_numbers=np.asarray([14, 14, 16, 16]),
            positions=p_cs, cell=np.diag([6.0, 6.0, 18.0]), pbc=(True, True, False),
            properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
        )
        g_cs = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_cs, z_table=zt_shg, cutoff=cfg_opt.r_max)])
        grid_shg = torch.linspace(0.0, 4.0, 17, dtype=torch.float64)
        with torch.no_grad():
            o_cs = m_opt(g_cs, training=False, compute_forces=False,
                         optics_grids={"rpa": grid_shg, "shg": grid_shg})
        shg_cs_err = float(torch.max(torch.abs(o_cs["shg_spectrum"])))
        extra_checks["Centrosymmetric SHG = 0"] = (shg_cs_err, 1e-12)

        # 3) Static Kleinman symmetry at omega=0 for non-centrosymmetric structure
        p_ncs = np.asarray([
            [0.0, 0.0, 9.0],
            [1.6, 0.92, 10.2],
            [1.6, 0.92, 7.8],
        ], dtype=float)
        c_ncs = mod.Configuration(
            atomic_numbers=np.asarray([14, 16, 16]),
            positions=p_ncs, cell=np.asarray([[3.2, 0.0, 0.0], [1.6, 2.77128, 0.0], [0.0, 0.0, 18.0]]),
            pbc=(True, True, False),
            properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
        )
        g_ncs = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_ncs, z_table=zt_shg, cutoff=cfg_opt.r_max)])
        with torch.no_grad():
            o_ncs = m_opt(g_ncs, training=False, compute_forces=False,
                          optics_grids={
                              "rpa": torch.tensor([0.0, 0.5, 1.5], dtype=torch.float64),
                              "shg": torch.tensor([0.0, 0.5, 1.5], dtype=torch.float64),
                          })
        chi0 = o_ncs["shg_spectrum"][0, 0, :, :, :, 0]  # (3,3,3) real at w=0
        kleinman_err = float(max(
            torch.max(torch.abs(chi0 - chi0.permute(1, 0, 2))),
            torch.max(torch.abs(chi0 - chi0.permute(0, 2, 1))),
        ))
        extra_checks["SHG static Kleinman"] = (kleinman_err, 1e-12)

        # 4) Static-optical omega->0 closure (insulating interband limit: optics_enable_drude=False)
        cfg_iso = mod.ModelConfig(
            num_channels=8, num_radial_basis=4, num_interactions=1,
            optics_poles=8, optics_enable_drude=False, dtype="float64",
        )
        m_iso = mod.MixedGranularityE3GNN(z_table=zt_shg, atomic_energies_1d=np.zeros(2), cfg=cfg_iso).double().eval()
        if hasattr(m_iso, "set_active_sockets"):
            m_iso.set_active_sockets(("pes_core", "static_em", "linear_optics_rpa"))
        with torch.no_grad():
            o_iso = m_iso(g_ncs, training=False, compute_forces=False,
                          optics_grids={"rpa": torch.tensor([0.0, 0.5, 1.5], dtype=torch.float64)})
        rpa_spec = o_iso.get("rpa_spectrum", o_iso.get("optical_spectrum"))
        rpa_dc = rpa_spec[0, 0, :, :, 0]
        static_alpha = o_iso["static_polarizability_reduced"][0]
        extra_checks["Static-optical closure"] = (
            float(torch.max(torch.abs(rpa_dc - static_alpha))), 1e-11
        )

        # 5) 2D sheet stress finite difference
        g_ncs_f = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_ncs, z_table=zt_shg, cutoff=cfg_opt.r_max)])
        o_st = m_opt(g_ncs_f, training=False, compute_forces=False, compute_stress=True, use_response_terms=False)
        eps = 1e-5
        area = float(np.linalg.norm(np.cross(c_ncs.cell[0], c_ncs.cell[1])))
        e_vals = []
        for sgn in (+1.0, -1.0):
            Fmat = np.eye(3)
            Fmat[0, 0] += sgn * eps
            c_def = mod.Configuration(
                atomic_numbers=c_ncs.atomic_numbers,
                positions=c_ncs.positions @ Fmat.T,
                cell=c_ncs.cell @ Fmat.T,
                pbc=(True, True, False),
                properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
            )
            gd = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_def, z_table=zt_shg, cutoff=cfg_opt.r_max)])
            with torch.no_grad():
                e_vals.append(float(m_opt(gd, training=False, compute_forces=False, use_response_terms=False)["energy"]))
        # N/m = (eV/A^2) * 16.02176634
        ev_a2_to_nm = 16.02176634
        fd_sheet_xx = ((e_vals[0] - e_vals[1]) / (2.0 * eps * area)) * ev_a2_to_nm
        pred_sheet_xx = float(o_st["stress_sheet"][0, 0, 0].detach())
        extra_checks["2D sheet stress FD"] = (abs(fd_sheet_xx - pred_sheet_xx), 1e-6)

        # 6) Torch vs MLX Metal GPU parity across suites (FP64 & FP32)
        if cached_mlx_parity is not None:
            mlx_parity.extend(cached_mlx_parity)
        elif mod._mlx_is_available() and mod.MLXEngine is not None:
            def measure_parity(label: str, model_obj, batch_obj, dtype_str: str,
                               use_resp: bool = True, opt_grids: bool = False):
                print(f"    -> Parity check: {label} [{dtype_str}]...", flush=True)
                dt = torch.float64 if dtype_str == "float64" else torch.float32
                saved_dt = torch.get_default_dtype()
                torch.set_default_dtype(dt)
                try:
                    m_copy = copy.deepcopy(model_obj).to(dt).eval()
                    b_copy = copy.deepcopy(batch_obj)
                    for k in list(getattr(b_copy, "keys", lambda: list(vars(b_copy).keys()))()):
                        try:
                            v = b_copy[k]
                        except Exception:
                            v = getattr(b_copy, k, None)
                        if torch.is_tensor(v) and v.is_floating_point():
                            try:
                                b_copy[k] = v.to(dt)
                            except Exception:
                                setattr(b_copy, k, v.to(dt))
                    for k, v in list(vars(b_copy).items()):
                        if torch.is_tensor(v) and v.is_floating_point():
                            setattr(b_copy, k, v.to(dt))
                    kw = dict(training=True, compute_forces=True, use_response_terms=use_resp)
                    if opt_grids:
                        kw["optics_grids"] = {
                            "rpa": torch.linspace(0.0, 4.0, 9, dtype=dt),
                            "shg": torch.linspace(0.0, 3.0, 7, dtype=dt),
                        }

                    # PyTorch reference + param grad
                    for p in m_copy.parameters():
                        p.grad = None
                    out_t = m_copy(b_copy, retain_graph=True, **kw)
                    loss_t = out_t["energy"].sum() + 0.1 * out_t["forces"].pow(2).sum()
                    rpa_k = "rpa_spectrum" if "rpa_spectrum" in out_t else "optical_spectrum"
                    if opt_grids and rpa_k in out_t:
                        loss_t = loss_t + 0.05 * out_t[rpa_k].pow(2).sum() + 0.05 * out_t["shg_spectrum"].pow(2).sum()
                    params_req = [p for p in m_copy.parameters() if p.requires_grad]
                    grads_t = torch.autograd.grad(loss_t, params_req, allow_unused=True)

                    # MLX engine forward + VJP backward via _MLXBridgeFunction
                    eng = mod.MLXEngine(m_copy)
                    out_m = eng.forward(m_copy, b_copy, **kw)
                    loss_m = out_m["energy"].sum() + 0.1 * out_m["forces"].pow(2).sum()
                    if opt_grids and rpa_k in out_m:
                        loss_m = loss_m + 0.05 * out_m[rpa_k].pow(2).sum() + 0.05 * out_m["shg_spectrum"].pow(2).sum()
                    grads_m = torch.autograd.grad(loss_m, params_req, allow_unused=True)

                    def discrepancy(name, reference, observed):
                        if reference.shape != observed.shape or not reference.numel():
                            raise ValueError(f"Missing or inconsistent dimensions for {label} {name}")
                        a, b = reference.detach().double(), observed.detach().double()
                        diff = a - b
                        absolute = float(diff.abs().max())
                        peak = float(a.abs().max())
                        return dict(name=name, reference_max_abs=peak, max_abs=absolute,
                                    relative=absolute / max(peak, 1.e-8),
                                    squared_error=float(diff.square().sum()),
                                    squared_reference=float(a.square().sum()))

                    forward = []
                    keys = ["energy", "forces"]
                    if opt_grids:
                        keys.extend((rpa_k, "shg_spectrum"))
                    if out_t.get("dipole") is not None or out_m.get("dipole") is not None:
                        keys.append("dipole")
                    for key in keys:
                        forward.append(discrepancy(key, out_t[key], out_m[key]))
                    gradients = []
                    names = [name for name, p in m_copy.named_parameters() if p.requires_grad]
                    for name, gt, gm in zip(names, grads_t, grads_m, strict=True):
                        if gt is None and gm is None:
                            continue
                        a = torch.zeros_like(gm) if gt is None else gt
                        b = torch.zeros_like(gt) if gm is None else gm
                        if a.numel() or b.numel():
                            gradients.append(discrepancy(name, a, b))
                    if not gradients or not all(
                        math.isfinite(v) for d in forward + gradients
                        for k, v in d.items() if k != "name"
                    ):
                        raise ValueError(f"Missing or non-finite backend comparisons for {label} ({dtype_str})")
                    fwd = max(forward, key=lambda d: d["relative"])
                    grad = max(gradients, key=lambda d: d["relative"])
                    ref_norm = math.sqrt(math.fsum(d["squared_reference"] for d in gradients))
                    err_norm = math.sqrt(math.fsum(d["squared_error"] for d in gradients))
                    row = {
                        "suite": label,
                        "dtype": dtype_str,
                        "fwd_rel_err": fwd["relative"],
                        "grad_rel_err": grad["relative"],
                        "forward": forward,
                        "gradient_tensors": len(gradients),
                        "gradient_max_relative_tensor": grad,
                        "gradient_max_absolute_tensor": max(gradients, key=lambda d: d["max_abs"]),
                        "gradient_reference_l2": ref_norm,
                        "gradient_error_l2": err_norm,
                        "gradient_relative_l2": err_norm / ref_norm if ref_norm else None,
                    }
                    print(f"       done: fwd={row['fwd_rel_err']:.2e}, grad={row['grad_rel_err']:.2e}", flush=True)
                    mlx_parity.append(row)
                finally:
                    torch.set_default_dtype(saved_dt)

            # Suite A: Base PES (2D sheet)
            measure_parity("Base PES (2D)", m_q, g1, "float64", use_resp=False)
            measure_parity("Base PES (2D)", m_q, g1, "float32", use_resp=False)

            # Suite B: Joint QEq + Spin + FiLM
            zt_j = mod.AtomicNumberTable([26])
            cfg_j = mod.ModelConfig(
                num_channels=8, num_radial_basis=4, num_interactions=1,
                enable_qeq=True, enable_spin=True, enable_dmi=True, enable_film=True,
                coupling_iterations=2, dtype="float64",
            )
            m_j = mod.MixedGranularityE3GNN(z_table=zt_j, atomic_energies_1d=np.zeros(1), cfg=cfg_j).double().eval()
            c_j = mod.Configuration(
                atomic_numbers=np.asarray([26, 26]),
                positions=np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.2, 0.1]]),
                properties={"field": np.asarray([0.01, -0.02, 0.005]), "total_charge": 0.0,
                            "spins": np.asarray([[0.0, 0.0, 1.0], [0.3, 0.0, -math.sqrt(0.91)]])},
                property_weights={"spins": 1.0}, cell=np.eye(3) * 20.0, pbc=(False, False, False),
            )
            g_j = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_j, z_table=zt_j, cutoff=cfg_j.r_max)])
            measure_parity("Joint QEq+Spin+FiLM", m_j, g_j, "float64", use_resp=True)
            measure_parity("Joint QEq+Spin+FiLM", m_j, g_j, "float32", use_resp=True)

            # Suite C: Charge-Conditioned PES (Q != 0)
            measure_parity("Charge-Cond. PES", m_q, g2, "float64", use_resp=False)
            measure_parity("Charge-Cond. PES", m_q, g2, "float32", use_resp=False)

            # Suite D: Optics RPA + SHG + TRK
            measure_parity("Optics RPA+SHG+TRK", m_opt, g_ncs, "float64", use_resp=True, opt_grids=True)
            measure_parity("Optics RPA+SHG+TRK", m_opt, g_ncs, "float32", use_resp=True, opt_grids=True)

    finally:
        torch.set_default_dtype(prev_dtype)

    # Assemble Panel A rows (label, measured_err, tolerance)
    checks_dict = base_results["checks"]
    def get_check_val(key: str) -> float:
        # Missing metrics cannot establish a zero residual.
        value = float(checks_dict[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid residual for {key}: {value}")
        return value

    panel_a_rows = [
        ("Energy under rotation", get_check_val("rotation_energy"), 1e-10),
        ("Force under rotation", get_check_val("rotation_force"), 1e-8),
        ("Dipole under rotation", get_check_val("rotation_dipole"), 1e-8),
        ("Polarizability under rotation", get_check_val("rotation_polarizability"), 1e-8),
        ("Reflection of four outputs", max(
            get_check_val("reflection_energy"), get_check_val("reflection_force"),
            get_check_val("reflection_dipole"), get_check_val("reflection_polarizability")), 1e-8),
        ("Spin reversal, energy and field", max(
            get_check_val("time_reversal_energy"), get_check_val("time_reversal_effective_field")), 1e-10),
        ("QEq charge conservation", get_check_val("charge_conservation"), 1e-10),
        ("QEq stationarity residual", get_check_val("qeq_residual"), 1e-8),
        ("Conservative force FD", get_check_val("force_finite_difference"), 1e-5),
        ("2D sheet stress FD", extra_checks["2D sheet stress FD"][0], extra_checks["2D sheet stress FD"][1]),
        ("2x2 supercell (Q != 0)", extra_checks["2x2 supercell (Q != 0)"][0], extra_checks["2x2 supercell (Q != 0)"][1]),
        ("Centrosymmetric SHG = 0", extra_checks["Centrosymmetric SHG = 0"][0], extra_checks["Centrosymmetric SHG = 0"][1]),
        ("SHG static Kleinman (w->0)", extra_checks["SHG static Kleinman"][0], extra_checks["SHG static Kleinman"][1]),
        ("Static-optical w->0 closure", extra_checks["Static-optical closure"][0], extra_checks["Static-optical closure"][1]),
    ]

    for label, error, tolerance in panel_a_rows:
        if not math.isfinite(error) or error < 0 or not 0 < tolerance < math.inf:
            raise ValueError(f"Invalid residual or tolerance for {label}")
    return plot_physics_checks(panel_a_rows, mlx_parity, out_dir)


def plot_physics_checks(panel_a_rows, mlx_parity, out_dir):
    """Render measured residuals and backend comparisons on separate scales."""
    apply_journal_style(9.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.9), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.34}
    )

    # Display the measured value even when the bar reaches the logarithmic floor.
    labels_a = [r[0] for r in panel_a_rows][::-1]
    errs_a = [r[1] for r in panel_a_rows][::-1]
    tols_a = [r[2] for r in panel_a_rows][::-1]
    y_pos = np.arange(len(labels_a))

    ax1.set_axisbelow(True)
    ax2.set_axisbelow(True)
    ax1.grid(axis="y", visible=False)
    ax2.grid(axis="x", visible=False)
    # Show safety margin = log10(tol / max(err, 1e-19))
    margins = [math.log10(t) - math.log10(max(e, 1e-19)) for e, t in zip(errs_a, tols_a)]
    bar_colors = [
        PALETTE["green"] if i >= 5 else PALETTE["teal"]
        for i in range(len(labels_a))
    ]
    bars = ax1.barh(y_pos, margins, height=0.66, color=bar_colors, edgecolor="none", alpha=0.92)
    ax1.set_yticks(y_pos)
    display = {
        "2x2 supercell (Q != 0)": "2 × 2 supercell (Q ≠ 0)",
        "Static-optical w->0 closure": "Static–optical closure (ω → 0)",
        "SHG static Kleinman (w->0)": "Static SHG symmetry (ω → 0)",
        "Spin reversal, energy and field": "Spin reversal, energy and field",
        "Reflection of four outputs": "Reflection of four observables",
        "Centrosymmetric SHG = 0": "Centrosymmetric SHG",
    }
    ax1.set_yticklabels([display.get(label, label) for label in labels_a])
    ax1.set_xlabel("Orders of magnitude below tolerance (error floor 10⁻¹⁹)")
    ax1.set_title("Symmetry, conservation and response in double precision")
    ax1.set_xlim(min(0, min(margins) - 0.3), max(1.0, max(margins)) * 1.28)
    ax1.axvline(0.0, color=PALETTE["navy"], linewidth=0.9)
    for bar, e in zip(bars, errs_a):
        txt = "0" if e == 0.0 else f"{e:.1e}"
        ax1.text(
            bar.get_width() + 0.18, bar.get_y() + bar.get_height() / 2.0,
            txt, va="center", ha="left", fontsize=7.8, color=PALETTE["navy"],
        )
    ax1.legend(
        handles=[
            Patch(facecolor=PALETTE["green"], label="Core symmetry and energy"),
            Patch(facecolor=PALETTE["teal"], label="Stress, charge and optics"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, -0.165),
        ncol=2,
        frameon=False,
        fontsize=7.6,
    )
    add_panel_label(ax1, "a", x=-0.45, y=1.03)

    # Panel b: Torch vs MLX Metal GPU FP64 & FP32 parity (Forward & 2nd-order VJP)
    if mlx_parity:
        suites = list(dict.fromkeys(r["suite"] for r in mlx_parity))
        x = np.arange(len(suites))
        w = 0.19
        by_key = {(r["suite"], r["dtype"]): r for r in mlx_parity}
        fp64_fwd = [max(by_key[(s, "float64")]["fwd_rel_err"], 1e-16) for s in suites]
        fp64_grd = [max(by_key[(s, "float64")]["grad_rel_err"], 1e-16) for s in suites]
        fp32_fwd = [max(by_key[(s, "float32")]["fwd_rel_err"], 1e-16) for s in suites]
        fp32_grd = [max(by_key[(s, "float32")]["grad_rel_err"], 1e-16) for s in suites]

        ax2.bar(x - 1.5 * w, fp64_fwd, width=w, color=PALETTE["navy"], label="FP64 forward")
        ax2.bar(x - 0.5 * w, fp64_grd, width=w, color=PALETTE["cyan"], label="FP64 gradient")
        ax2.bar(x + 0.5 * w, fp32_fwd, width=w, color=PALETTE["coral"], label="FP32 forward")
        ax2.bar(x + 1.5 * w, fp32_grd, width=w, color=PALETTE["gold"], label="FP32 gradient")
        ax2.set_yscale("log")
        peak = max(max(row["fwd_rel_err"], row["grad_rel_err"]) for row in mlx_parity)
        ax2.set_ylim(1.e-17, max(1.e-2, 10. ** math.ceil(math.log10(max(2. * peak, 1.e-16)))))
        ax2.axhline(1e-11, color=PALETTE["navy"], linestyle="--", linewidth=1,
                    label="FP64 reference 10⁻¹¹")
        ax2.axhline(1e-4, color=PALETTE["coral"], linestyle=":", linewidth=1.2,
                    label="FP32 reference 10⁻⁴")
        names = {
            "Base PES (2D)": "Base PES\n(2D sheet)",
            "Joint QEq+Spin+FiLM": "QEq, spin\nand FiLM",
            "Charge-Cond. PES": "Charge-conditioned\nPES",
            "Optics RPA+SHG+TRK": "RPA, SHG\nand TRK",
        }
        ax2.set_xticks(x)
        ax2.set_xticklabels([names.get(key, key) for key in suites], fontsize=7.7)
        ax2.set_ylabel("Maximum relative discrepancy")
        ax2.set_title("PyTorch and Apple MLX with TF32 disabled")
        handles, labels = ax2.get_legend_handles_labels()
        order = [2, 4, 3, 5, 0, 1]
        ax2.legend([handles[i] for i in order], [labels[i] for i in order],
                   bbox_to_anchor=(0.50, -0.165), loc="upper center", ncol=3,
                   handlelength=1.5, columnspacing=1.2, frameon=False, fontsize=7.5)
    else:
        ax2.text(0.5, 0.5, "MLX backend unavailable on host", ha="center", va="center", transform=ax2.transAxes)
    add_panel_label(ax2, "b", x=-0.135, y=1.03)

    fig.subplots_adjust(left=0.21, right=0.985, top=0.90, bottom=0.235)
    out_path = out_dir / "physics-self-tests.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "seed": 7,
        "error_floor_for_display": 1e-19,
        "panel_b_reference_targets": {"float64": 1e-11, "float32": 1e-4},
        "panel_a": [{"check": r[0], "error": r[1], "tolerance": r[2]} for r in panel_a_rows],
        "panel_b_mlx_parity": mlx_parity,
    }


# ---------------------------------------------------------------------------
# Figure 2: Causal Retarded Continuum Kernel, Dyson Screening, TRK Budget & Sub-gap Window
# ---------------------------------------------------------------------------
def build_fig2_optical_physics(mod, out_dir: Path) -> Dict[str, Any]:
    apply_journal_style(8.8)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # Panel a: Retarded continuum threshold kernel at sharp (eta=0) vs complex broadened (eta=0.05, 0.15 eV)
    grid = torch.linspace(0.0, 6.0, 601, dtype=torch.float64)
    centers = torch.tensor([[2.6, 3.8]], dtype=torch.float64)
    widths = torch.tensor([[0.18, 0.25]], dtype=torch.float64)
    dc = torch.tensor([[0.65, 0.35]], dtype=torch.float64)
    edge = torch.tensor([1.8], dtype=torch.float64)
    metal = torch.tensor([0.0], dtype=torch.float64)

    re0, im0 = mod._causal_interband_kernel(centers, widths, dc, grid, edge, metal, torch, sensor=None)
    re_05, im_05 = mod._causal_interband_kernel(
        centers, widths, dc, grid, edge, metal, torch, sensor=torch.tensor([0.05], dtype=torch.float64)
    )
    re_15, im_15 = mod._causal_interband_kernel(
        centers, widths, dc, grid, edge, metal, torch, sensor=torch.tensor([0.15], dtype=torch.float64)
    )

    w_np = grid.numpy()
    chi_re0 = re0[0].sum(dim=-1).numpy()
    chi_im0 = im0[0].sum(dim=-1).numpy()
    chi_im05 = im_05[0].sum(dim=-1).numpy()
    chi_im15 = im_15[0].sum(dim=-1).numpy()
    chi_re15 = re_15[0].sum(dim=-1).numpy()

    lo, hi = mod._interband_coefficients(centers, widths, dc, edge, metal, torch)[:2]
    lower_edge = math.sqrt(float(lo[0]))
    upper_edge = math.sqrt(float(hi[0]))
    ax_a.axvspan(0.0, lower_edge, color=PALETTE["pale"], zorder=0)
    ax_a.axvline(lower_edge, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
    ax_a.plot(w_np, chi_re0, color=PALETTE["navy"], label="$\\mathrm{Re}\\,K(\\omega)$ ($\\eta=0$)")
    ax_a.plot(w_np, chi_im0, color=PALETTE["coral"], label="$\\mathrm{Im}\\,K(\\omega)$ ($\\eta=0$, sharp onset)")
    ax_a.plot(w_np, chi_im05, color=PALETTE["gold"], linestyle="--", label="$\\mathrm{Im}\\,K(\\omega+i\\eta)$ ($\\eta=0.05$ eV)")
    ax_a.plot(w_np, chi_im15, color=PALETTE["purple"], linestyle=":", linewidth=2.0, label="$\\mathrm{Im}\\,K(\\omega+i\\eta)$ ($\\eta=0.15$ eV)")
    ax_a.plot(w_np, chi_re15, color=PALETTE["cyan"], linestyle="-.", linewidth=1.2, alpha=0.85, label="$\\mathrm{Re}\\,K(\\omega+i\\eta)$ ($\\eta=0.15$ eV)")
    ax_a.annotate("$\\mathrm{Im}\\,K=0$\nfor $\\eta=0$",
                  xy=(0.9, 0.08), xytext=(0.19, 2.35), fontsize=7.6, color=PALETTE["navy"],
                  arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=0.85))
    ax_a.text(lower_edge + .06, max(chi_im0) * 0.96, "$E_{\\mathrm{lo}}$", fontsize=8.0, color=PALETTE["grey"], va="top")
    ax_a.set_ylim(-2.1, 6.2)
    ax_a.set_xlabel("Photon energy $\\hbar\\omega$ (eV)")
    ax_a.set_ylabel("Dimensionless kernel response")
    ax_a.set_title("Interband onset and spectral broadening")
    ax_a.legend(loc="upper right", fontsize=7.2)
    add_panel_label(ax_a, "a")

    # Panel b: Bare-IPA vs Dyson local-field screening A_scr = A (I + D A)^-1
    # Construct isotropic/anisotropic 3x3 causal tensor from kernel
    bare_re = torch.zeros((1, len(grid), 3, 3), dtype=torch.float64)
    bare_im = torch.zeros((1, len(grid), 3, 3), dtype=torch.float64)
    # In-plane xx, yy stronger than out-of-plane zz
    amp_xx, amp_zz = 5.5, 2.0
    bare_re[0, :, 0, 0] = amp_xx * re_05[0].sum(dim=-1)
    bare_im[0, :, 0, 0] = amp_xx * im_05[0].sum(dim=-1)
    bare_re[0, :, 1, 1] = amp_xx * re_05[0].sum(dim=-1)
    bare_im[0, :, 1, 1] = amp_xx * im_05[0].sum(dim=-1)
    bare_re[0, :, 2, 2] = amp_zz * re_05[0].sum(dim=-1)
    bare_im[0, :, 2, 2] = amp_zz * im_05[0].sum(dim=-1)
    bare_stack = torch.stack([bare_re, bare_im], dim=-1)  # (1, W, 3, 3, 2)

    dyson_curves = {}
    for d_val, col, ls, lbl in [
        (0.0, PALETTE["navy"], "-", "Bare IPA ($D=0$)"),
        (0.08, PALETTE["teal"], "--", "Dyson RPA ($D=0.08$)"),
        (0.22, PALETTE["coral"], "-", "Dyson RPA ($D=0.22$)"),
    ]:
        D_mat = torch.eye(3, dtype=torch.float64).unsqueeze(0) * d_val
        scr = mod._ipa_material_screen(bare_stack, D_mat, torch)
        im_xx = scr[0, :, 0, 0, 1].numpy()
        re_dc = float(scr[0, 0, 0, 0, 0])
        peak_w = float(w_np[int(np.argmax(im_xx))])
        dyson_curves[lbl] = {"zero_grid_re_xx": re_dc, "peak_ev": peak_w, "max_im": float(np.max(im_xx))}
        ax_b.plot(w_np, im_xx, color=col, linestyle=ls, label=f"{lbl}    {peak_w:.2f} eV")

        # A marker denotes the global absorption maximum on the observation grid.
        ax_b.plot(peak_w, np.max(im_xx), "o", color="white", mec=col, mew=1.1, ms=4.5)
    ax_b.set_ylim(-0.6, 32.8)
    ax_b.set_xlabel("Photon energy $\\hbar\\omega$ (eV)")
    ax_b.set_ylabel("$\\mathrm{Im}\\,\\chi_{xx}(\\omega)$ (reduced units)")
    ax_b.set_title("Local-field screening of the optical spectrum")
    ax_b.legend(loc="upper right", fontsize=7.3)
    add_panel_label(ax_b, "b")

    # Panel c: All-electron TRK (f-sum) principal oscillator strengths
    ratios = np.logspace(-1.5, 1.3, 250)
    cap = torch.tensor([100.0], dtype=torch.float64)
    eff_iso = []
    eff_aniso = []
    for r in ratios:
        m_iso = torch.eye(3, dtype=torch.float64).unsqueeze(0) * (r * 100.0)
        # Anisotropic tensor with lambda_max = r * 100, other axes 0.25 * r * 100
        m_ani = torch.diag(torch.tensor([r * 100.0, 0.25 * r * 100.0, 0.25 * r * 100.0], dtype=torch.float64)).unsqueeze(0)
        f_iso = float(mod._oscillator_factor(m_iso, cap, torch)[0])
        f_ani = float(mod._oscillator_factor(m_ani, cap, torch)[0])
        eff_iso.append(f_iso * r)
        eff_aniso.append(f_ani * r)

    # One common multiplier acts on all three principal directions.
    ax_c.plot(ratios, ratios, color=PALETTE["grey"], linestyle="--", linewidth=1., label="Unscaled")
    ax_c.axhline(1., color=PALETTE["coral"], linestyle=":", linewidth=1.1)
    ax_c.plot(ratios, eff_aniso, color=PALETTE["teal"], label="Strong axis")
    ax_c.plot(ratios, .25*np.asarray(eff_aniso), color=PALETTE["purple"], label="Weak axes")
    ax_c.plot(ratios, eff_iso, color=PALETTE["navy"], marker="o", ms=3.2, mfc="white",
              markevery=16, ls="none", label="Isotropic")
    ax_c.set_xscale("log")
    ax_c.set_ylim(0.0, 1.25)
    ax_c.set_xlabel("Raw spectral moment ratio $\\lambda_{\\max}(M) / C$")
    ax_c.set_ylabel("Principal moment / electron budget")
    ax_c.set_title("Directional oscillator strength")
    ax_c.legend(loc="upper left", fontsize=7.3, ncol=2, columnspacing=.8)
    add_panel_label(ax_c, "c")

    # Panel d: Sub-gap interband absorption onset window & detached tail-subtracted excess
    e_edge_val = float(edge[0])
    margin, width_ev = 0.25, 0.05
    s_win = 1.0 / (1.0 + np.exp((w_np - (e_edge_val - margin)) / width_ev))
    # Synthetic trace at a fixed observation width, with one added line.
    obs_im = im_15[0].sum(dim=-1).numpy() * 2.5
    extra = 0.95 * np.exp(-0.5 * ((w_np - 1.05) / 0.22) ** 2)
    pred_im = obs_im + extra
    obs_t = torch.zeros((1, len(grid), 3, 3, 2), dtype=torch.float64)
    pred_t = torch.zeros((1, len(grid), 3, 3, 2), dtype=torch.float64)
    for k in range(3):
        obs_t[0, :, k, k, 1] = torch.as_tensor(obs_im) / 3.0
        pred_t[0, :, k, k, 1] = torch.as_tensor(pred_im) / 3.0
    obs_mask = torch.ones_like(obs_t, dtype=torch.bool)
    def penalty(prediction, threshold):
        value, count = mod._subgap_interband_absorption_loss(
            prediction, grid, torch.tensor([threshold], dtype=torch.float64),
            reference=obs_t, observed=obs_mask, static=torch.eye(3, dtype=torch.float64)[None],
            dimension=torch.tensor([2], dtype=torch.long),
        )
        if count != 1 or value is None:
            raise ValueError("The synthetic optical trace requires exactly one observed spectrum")
        return float(value)
    loss_exact = penalty(obs_t, e_edge_val)
    loss_excess = penalty(pred_t, e_edge_val)
    loss_wider = penalty(pred_t, 2.0)

    ax_d.plot(w_np, obs_im, color=PALETTE["teal"], label="Broadened reference")
    ax_d.plot(w_np, pred_im, color=PALETTE["coral"], ls=(0, (4., 2.2)), label="With added line")
    ax_d.fill_between(w_np, obs_im, pred_im, color=PALETTE["coral"], alpha=0.25,
                      label="Excess absorption")
    ax_d_r = ax_d.twinx()
    ax_d_r.plot(w_np, s_win, color=PALETTE["navy"], linestyle="--", linewidth=1.3, label="Loss window")
    ax_d_r.set_ylabel("Weight $s(\\omega)$", color=PALETTE["navy"])
    ax_d_r.set_ylim(-0.05, 1.15)
    ax_d_r.spines["top"].set_visible(False)
    ax_d_r.grid(False)
    ax_d.axvline(e_edge_val, color=PALETTE["grey"], linestyle=":", linewidth=1.0)
    ax_d.set_xlim(0.0, 3.6)
    ax_d.set_ylim(-0.2, 11.5)
    ax_d.set_xlabel("Photon energy $\\hbar\\omega$ (eV)")
    ax_d.set_ylabel("$\\mathrm{Im}\\,\\mathrm{Tr}\\,\\chi(\\omega)$")
    ax_d.set_title("Excess absorption below the gap")
    lines1, labs1 = ax_d.get_legend_handles_labels()
    lines2, labs2 = ax_d_r.get_legend_handles_labels()
    ax_d.legend(lines1 + lines2, labs1 + labs2, loc="upper right", fontsize=7.2)
    add_panel_label(ax_d, "d")

    fig.tight_layout(pad=1.6)
    out_path = out_dir / "optical-causal-kernel-and-dyson.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "continuum_edges_ev": [lower_edge, upper_edge],
        "dyson_observation_width_ev": 0.05,
        "dyson_curves": dyson_curves,
        "principal_weights": {
            "raw_max_over_budget": ratios.tolist(),
            "isotropic": eff_iso, "strong": eff_aniso,
            "weak": (.25*np.asarray(eff_aniso)).tolist(),
        },
        "subgap_loss_exact_obs": loss_exact,
        "subgap_line": dict(center_ev=1.05, amplitude=.95, sigma_ev=.22, observation_width_ev=.15,
                            edge_ev=e_edge_val, loss=loss_excess, loss_at_2ev=loss_wider),
    }


# ---------------------------------------------------------------------------
# Figure 3: SHG Retarded Dispersion, Bond Inversion Selection & SO(3) 5-Sector Decomposition
# ---------------------------------------------------------------------------
def build_fig3_shg_physics(mod, out_dir: Path) -> Dict[str, Any]:
    apply_journal_style(8.8)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Panel a: Retarded SHG 2-photon + 1-photon dispersion & virtual E^{+/-2} moments + Kleinman vanishing
    grid = torch.linspace(0.0, 4.0, 401, dtype=torch.float64)
    centers = torch.tensor([[2.4, 3.5]], dtype=torch.float64)
    widths = torch.tensor([[0.16, 0.22]], dtype=torch.float64)
    dc = torch.tensor([[0.65, 0.35]], dtype=torch.float64)
    edge = torch.tensor([1.9], dtype=torch.float64)
    metal = torch.tensor([0.0], dtype=torch.float64)
    drive = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
    eta = torch.tensor([0.06], dtype=torch.float64)

    (sym_0, mix_0), (sym_lo, mix_lo), (sym_hi, mix_hi) = mod._shg_frequency_products(
        centers, widths, dc, grid, edge, metal, torch, drive=drive, sensor=eta, resolved=True
    )
    w_np = grid.numpy()
    mag_sym0 = torch.sqrt((sym_0[0].sum(dim=1) ** 2).sum(dim=-1)).numpy()
    mag_mix0 = torch.sqrt((mix_0[0].sum(dim=1) ** 2).sum(dim=-1)).numpy()
    # The first point of a broadened curve is at z=i*eta. The static
    # Kleinman limit instead uses the intrinsic propagators at z=0.
    _, mixed_dc = mod._shg_frequency_products(
        centers, widths, dc, grid[:1], edge, metal, torch, drive=drive, sensor=None
    )
    intrinsic_residual = float(mixed_dc.abs().max())
    if intrinsic_residual > 1.e-13:
        raise ValueError("Nonzero mixed intrinsic static SHG weight")
    # Subtracted virtual moments are displayed at the same observation width.
    diff_lo = torch.sqrt(((sym_lo - sym_0)[0].sum(dim=1) ** 2).sum(dim=-1)).numpy()
    diff_hi = torch.sqrt(((sym_hi - sym_0)[0].sum(dim=1) ** 2).sum(dim=-1)).numpy()

    ax_a.plot(w_np, mag_sym0, color=PALETTE["navy"], label="Symmetric $\\mathrm{Sym}^3$ primary")
    ax_a.plot(w_np, mag_mix0, color=PALETTE["coral"], label="Mixed symmetry")
    ax_a.plot(w_np, diff_lo, color=PALETTE["teal"], linestyle="--", label="Virtual $E^{-2}$ moment")
    ax_a.plot(w_np, diff_hi, color=PALETTE["purple"], linestyle=":", linewidth=1.9, label="Virtual $E^{+2}$ moment")
    ax_a.axvline(1.2, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
    ax_a.axvline(2.4, color=PALETTE["grey"], linestyle=":", linewidth=0.8)
    ax_a.text(1.24, max(mag_sym0) * 0.68, "$2\\omega$ res.", fontsize=7.6, color=PALETTE["grey"])
    ax_a.text(2.44, max(mag_sym0) * 0.56, "$1\\omega$ res.", fontsize=7.6, color=PALETTE["grey"])
    ax_a.set_ylim(-0.15, max(mag_sym0) * 1.44)
    ax_a.set_xlabel("Fundamental photon energy $\\hbar\\omega$ (eV)")
    ax_a.set_ylabel("Magnitude of the propagator product")
    ax_a.set_title("Two-photon and one-photon resonances")
    ax_a.legend(loc="upper right", fontsize=7.0)
    add_panel_label(ax_a, "a", x=-0.14)

    # Panel b: Live model SHG spectrum for centrosymmetric vs non-centrosymmetric monolayer
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(11)
        zt = mod.AtomicNumberTable([14, 16])
        cfg = mod.ModelConfig(
            num_channels=12, num_radial_basis=4, num_interactions=1,
            optics_poles=8, shg_bond_response=True, shg_virtual_moments=True,
            shg_normalize_multipoles=True, dtype="float64",
        )
        m = mod.MixedGranularityE3GNN(z_table=zt, atomic_energies_1d=np.zeros(2), cfg=cfg).double().eval()
        if hasattr(m, "set_active_sockets"):
            m.set_active_sockets(("pes_core", "static_em", "linear_optics_rpa", "nonlinear_shg"))

        # Non-centrosymmetric 2H-like MX2 monolayer
        half_a = 1.59
        height = math.sqrt(3.0) * half_a
        cell_2h = np.asarray([[2*half_a, 0.0, 0.0], [half_a, height, 0.0], [0.0, 0.0, 18.0]])
        c_2h = mod.Configuration(
            atomic_numbers=np.asarray([14, 16, 16]),
            positions=np.asarray([[0.0, 0.0, 9.0], [half_a, height/3, 10.55], [half_a, height/3, 7.45]]),
            cell=cell_2h, pbc=(True, True, False),
            properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
        )
        # Centrosymmetric 1T-like monolayer (exact inversion center at M atom)
        c_1t = mod.Configuration(
            atomic_numbers=np.asarray([14, 16, 16]),
            positions=np.asarray([[0.0, 0.0, 9.0], [half_a, height/3, 10.55], [-half_a, -height/3, 7.45]]),
            cell=cell_2h, pbc=(True, True, False),
            properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
        )
        g_2h = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_2h, z_table=zt, cutoff=cfg.r_max)])
        g_1t = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_1t, z_table=zt, cutoff=cfg.r_max)])
        g_eval = torch.linspace(0.0, 4.0, 161, dtype=torch.float64)
        with torch.no_grad():
            o_2h = m(g_2h, training=False, compute_forces=False, optics_grids={"rpa": g_eval, "shg": g_eval})
            o_1t = m(g_1t, training=False, compute_forces=False, optics_grids={"rpa": g_eval, "shg": g_eval})
        shg_2h = o_2h["shg_spectrum"][0]  # (W, 3, 3, 3, 2)
        shg_1t = o_1t["shg_spectrum"][0]
        frob_2h = torch.sqrt((shg_2h ** 2).sum(dim=(1, 2, 3, 4))).numpy()
        frob_1t = torch.sqrt((shg_1t ** 2).sum(dim=(1, 2, 3, 4))).numpy()
        max_1t = float(np.max(frob_1t))
        max_2h = float(np.max(frob_2h))

        # Panel c: Orthogonal projection on a polar Janus C_3v monolayer (SiSSe)
        # so Sym^3 V, STF3, Mix V, and Mix L2 are all symmetry-allowed while jk-odd stays exact 0
        # and Mix V / Mix L2 vanish identically at omega -> 0 (Kleinman limit).
        zt_j = mod.AtomicNumberTable([14, 16, 34])
        m_j = mod.MixedGranularityE3GNN(z_table=zt_j, atomic_energies_1d=np.zeros(3), cfg=cfg).double().eval()
        if hasattr(m_j, "set_active_sockets"):
            m_j.set_active_sockets(("pes_core", "static_em", "linear_optics_rpa", "nonlinear_shg"))
        with torch.no_grad():
            r3 = m_j.optical.rank3
            torch.nn.init.normal_(r3.polar.weight, std=0.05)
            torch.nn.init.normal_(r3.mix[-1].weight, std=0.12)
            if getattr(r3, "bond_response", None) is not None:
                torch.nn.init.normal_(r3.bond_response, std=0.05)
        c_janus = mod.Configuration(
            atomic_numbers=np.asarray([14, 16, 34]),
            positions=np.asarray([[0.0, 0.0, 9.0], [half_a, height/3, 10.50], [half_a, height/3, 7.25]]),
            cell=cell_2h, pbc=(True, True, False),
            properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
        )
        g_janus = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c_janus, z_table=zt_j, cutoff=cfg.r_max)])
        with torch.no_grad():
            o_janus = m_j(g_janus, training=False, compute_forces=False, optics_grids={"rpa": g_eval, "shg": g_eval})
        shg_janus = o_janus["shg_spectrum"][0]
        frob_janus = torch.sqrt((shg_janus ** 2).sum(dim=(1, 2, 3, 4))).numpy()

        basis = mod._shg_sector_basis()  # (27, 45) -> 5 blocks of 9
        shg_flat = shg_janus.reshape(len(g_eval), 27, 2).numpy()  # (W, 27, 2)
        proj = np.einsum("wac,ab->wbc", shg_flat, basis).reshape(len(g_eval), 5, 9, 2)
        sector_norms = np.sqrt((proj ** 2).sum(axis=(2, 3)))  # (W, 5)
        parseval_err = float(np.max(np.abs((sector_norms ** 2).sum(axis=1) - frob_janus ** 2)))
    finally:
        torch.set_default_dtype(prev_dt)

    w_eval = g_eval.numpy()
    ax_b.plot(w_eval, np.maximum(frob_2h, 1e-20), color=PALETTE["teal"], label=f"Trigonal prism ($D_{{3h}}$, max={max_2h:.2e})")
    ax_b.plot(w_eval, np.maximum(frob_1t, 1e-20), color=PALETTE["crimson"], linestyle="--",
              label=f"Octahedron ($D_{{3d}}$, max={max_1t:.1e})")
    ax_b.set_yscale("log")
    ax_b.set_ylim(1e-20, max(max_2h * 20.0, 1e-1))
    ax_b.set_xlabel("Fundamental photon energy $\\hbar\\omega$ (eV)")
    ax_b.set_ylabel("$\\|\\chi^{(2)}(\\omega)\\|_F$ (log scale)")
    ax_b.set_title("Inversion selection rule ($D_{3h}$ vs $D_{3d}$)")
    ax_b.legend(loc="center right", fontsize=7.2)
    add_panel_label(ax_b, "b", x=-0.15)

    sec_names = [
        ("Sym$^3$ $V$ ($L=1$, Kleinman)", PALETTE["navy"], "-"),
        ("STF3 ($L=3$, Kleinman)", PALETTE["teal"], "-"),
        ("Mix $V$ ($L=1$, dispersive)", PALETTE["coral"], "--"),
        ("Mix $L=2$ (dispersive)", PALETTE["purple"], "-."),
        ("$jk$-odd (residual)", PALETTE["grey"], ":"),
    ]
    for k, (sname, scol, sls) in enumerate(sec_names):
        ax_c.plot(w_eval, sector_norms[:, k], color=scol, linestyle=sls, label=sname)
    ax_c.set_ylim(-0.02 * float(np.max(sector_norms)), float(np.max(sector_norms)) * 1.50)
    ax_c.set_xlabel("Fundamental photon energy $\\hbar\\omega$ (eV)")
    ax_c.set_ylabel("Projected norm $\\|P_s\\chi^{(2)}\\|_F$")
    ax_c.set_title(f"Janus $C_{{3v}}$ projection (error {parseval_err:.1e})")
    ax_c.legend(loc="upper right", fontsize=6.8)
    add_panel_label(ax_c, "c", x=-0.14)

    fig.tight_layout(pad=1.5)
    out_path = out_dir / "shg-bond-and-sectors.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "shg_2h_max_frob": max_2h,
        "shg_1t_max_frob": max_1t,
        "kleinman_mixed_at_dc": intrinsic_residual,
        "observation_width_ev": float(eta[0]),
        "broadened_mixed_sum_at_zero_grid": float(mag_mix0[0]),
        "seed": 11,
        "model_geometries": ["trigonal prismatic", "octahedral", "Janus"],
        "parseval_max_error": parseval_err,
        "sector_norms_at_dc": [float(v) for v in sector_norms[0]],
    }


# ---------------------------------------------------------------------------
# Figure 4: Multi-Source Reference Alignment, Charge Conditioning & Smooth Auxiliary Losses
# ---------------------------------------------------------------------------
def build_fig4_multisource_and_charge(mod, out_dir: Path) -> Dict[str, Any]:
    apply_journal_style(8.8)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Same per-atom fit as the trainer, with controlled synthetic energy zeros.
    rng = np.random.default_rng(42)
    elements = [14, 16, 42, 74]  # Si, S, Mo, W
    baseline = np.asarray([-5.42, -4.13, -10.85, -12.96], dtype=float)
    true_shifts = {
        "A": np.asarray([0.00, 0.00, 0.00, 0.00]),
        "B": np.asarray([-0.62, -0.58, -0.66, -0.60]),
        "C": np.asarray([0.38, 0.41, 0.34, 0.39]),
        "D": np.asarray([-1.15, -1.10, -1.22, -1.18]),
    }
    sources = list(true_shifts)
    samples_per_source = 120
    rows = []
    for name, shifts in true_shifts.items():
        for _ in range(samples_per_source):
            counts = rng.integers(0, 4, size=len(elements))
            if name in ("C", "D"):
                counts[3] = 0  # Withhold tungsten from these sources.
            if not counts.any():
                counts[0] = 2
            energy = counts @ (baseline + shifts) + rng.normal(0., 0.03 * counts.sum())
            rows.append(SimpleNamespace(
                atomic_numbers=np.repeat(elements, counts), property_weights={"energy": 1.},
                properties={"energy": float(energy), "energy_reference": name},
            ))
    table = mod._fit_config_reference_offsets(rows, elements, baseline, log=lambda _: None)

    # Use identical fitted coefficients, changing only the unseen-element rule.
    unshifted_err, zero_pad_err, shr_err = [], [], []
    for sname in sources:
        src_entry = table.get(sname, {})
        def_shift = float(src_entry.get("__default_shift__", 0.0))
        pred_vec = np.asarray([
            float(src_entry[str(z)]) - float(baseline[zi]) if str(z) in src_entry else def_shift
            for zi, z in enumerate(elements)
        ])
        zero_vec = np.asarray([
            float(src_entry[str(z)]) - float(baseline[zi]) if str(z) in src_entry else 0.0
            for zi, z in enumerate(elements)
        ])
        # One W atom and two S atoms per formula unit.
        test_comp = np.asarray([0.0, 2.0, 0.0, 1.0])
        true_e = float(test_comp @ true_shifts[sname]) / test_comp.sum()
        unshifted_err.append(abs(0.0 - true_e))
        zero_pad_err.append(abs(float(test_comp @ zero_vec) / test_comp.sum() - true_e))
        shr_err.append(abs(float(test_comp @ pred_vec) / test_comp.sum() - true_e))

    x_s = np.arange(len(sources))
    w_bar = 0.26
    ax_a.bar(x_s - w_bar, unshifted_err, width=w_bar, color=PALETTE["lgrey"], label="Shared reference")
    ax_a.bar(x_s, zero_pad_err, width=w_bar, color=PALETTE["coral"], label="Fitted, zero shift for unseen elements")
    ax_a.bar(x_s + w_bar, shr_err, width=w_bar, color=PALETTE["teal"], label="Fitted, source shift for unseen elements")
    ax_a.set_yscale("symlog", linthresh=1e-3)
    ax_a.set_yticks([0., 1.e-3, 1.e-2, 1.e-1, 1., 10.], labels=["0", "0.001", "0.01", "0.1", "1", "10"])
    ax_a.set_ylim(0., 12.)
    ax_a.set_xticks(x_s)
    ax_a.set_xticklabels(["A\n(all seen)", "B\n(all seen)", "C\n(W unseen)", "D\n(W unseen)"])
    ax_a.set_ylabel("Energy-reference error on $\\mathrm{WS}_2$ (eV/atom)")
    ax_a.set_title("Reference alignment on synthetic energies")
    ax_a.legend(loc="upper left", fontsize=6.9)
    add_panel_label(ax_a, "a", x=-0.15)

    # Panel b: Charge-conditioned PES E(Q) and exact 1x1 vs 2x2 supercell invariance
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(19)
        zt_q = mod.AtomicNumberTable([14, 8])
        cfg_q = mod.ModelConfig(
            num_channels=12, num_radial_basis=4, num_interactions=2,
            condition_charge=True, dtype="float64",
        )
        m_q = mod.MixedGranularityE3GNN(z_table=zt_q, atomic_energies_1d=np.zeros(2), cfg=cfg_q).double().eval()
        # Seed zero-initialized charge_head deterministically to visualize trained Q/N dependence
        with torch.no_grad():
            ch = m_q.ground.charge_head
            ch.weight.copy_(torch.linspace(-0.18, 0.24, ch.weight.numel(), dtype=torch.float64).reshape_as(ch.weight))
        cell1 = np.diag([4.2, 4.2, 16.0])
        pos1 = np.asarray([[0.0, 0.0, 8.0], [2.1, 2.1, 8.3]], dtype=float)
        z1 = np.asarray([14, 8])
        pos2, z2 = [], []
        for ix in range(2):
            for iy in range(2):
                pos2.append(pos1 + ix * cell1[0] + iy * cell1[1])
                z2.append(z1)
        pos2 = np.concatenate(pos2, axis=0)
        z2 = np.concatenate(z2, axis=0)
        cell2 = np.diag([8.4, 8.4, 16.0])

        q_grid = np.linspace(-2.0, 3.0, 21)
        e_1x1, e_2x2_per_cell = [], []
        for qval in q_grid:
            c1 = mod.Configuration(
                atomic_numbers=z1, positions=pos1, cell=cell1, pbc=(True, True, False),
                properties={"total_charge": float(qval), "field": np.zeros(3)}, property_weights={},
            )
            c2 = mod.Configuration(
                atomic_numbers=z2, positions=pos2, cell=cell2, pbc=(True, True, False),
                properties={"total_charge": float(4.0 * qval), "field": np.zeros(3)}, property_weights={},
            )
            g1 = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c1, z_table=zt_q, cutoff=cfg_q.r_max)])
            g2 = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c2, z_table=zt_q, cutoff=cfg_q.r_max)])
            with torch.no_grad():
                e1 = float(m_q(g1, training=False, compute_forces=False, use_response_terms=False)["energy"])
                e2 = float(m_q(g2, training=False, compute_forces=False, use_response_terms=False)["energy"])
            e_1x1.append(e1)
            e_2x2_per_cell.append(e2 / 4.0)
        e_1x1 = np.asarray(e_1x1)
        e_2x2_per_cell = np.asarray(e_2x2_per_cell)
        max_sc_diff = float(np.max(np.abs(e_1x1 - e_2x2_per_cell)))
        e_span = float(np.max(e_1x1) - np.min(e_1x1))
    finally:
        torch.set_default_dtype(prev_dt)

    # Shift by E(Q=0) for clarity
    e0_ref = e_1x1[np.argmin(np.abs(q_grid))]
    ax_b.plot(q_grid, (e_1x1 - e0_ref) * 1000.0, color=PALETTE["navy"], linewidth=2.0, label="1x1 cell: $E(Q)-E(0)$")
    ax_b.scatter(q_grid[::2], (e_2x2_per_cell[::2] - e0_ref) * 1000.0, color=PALETTE["coral"], s=34, zorder=4,
                 facecolors="white", edgecolors=PALETTE["coral"], linewidths=1.4,
                 label=f"2x2 supercell: $E(4Q)/4-E(0)$ (err={max_sc_diff:.1e})")
    ax_b.axhline(0.0, color=PALETTE["lgrey"], linestyle=":", linewidth=1.0)
    ax_b.set_xlabel("Unit-cell net charge $Q$ ($e$)")
    ax_b.set_ylabel("Charge-conditioned $\\Delta E$ (meV/cell)")
    ax_b.set_title("Cell replication at fixed $Q/N$")
    ax_b.legend(loc="best", fontsize=7.0)
    add_panel_label(ax_b, "b", x=-0.16)

    # Panel c: Smooth asinh(x/50) binding loss vs legacy |ref|=150 cliff + 2D ionic gradient retention
    y_bind = np.linspace(0.0, 260.0, 520)
    # Effective loss weight per unit error for small residual around y_bind
    legacy_w = np.where(np.abs(y_bind) <= 150.0, 1.0, 0.0)
    # Smooth asinh(y/50) Jacobian: d/dy [50 * asinh(y/50)] = 1 / sqrt(1 + (y/50)^2)
    smooth_w = 1.0 / np.sqrt(1.0 + (y_bind / 50.0) ** 2)
    # Also show 2D ionic polarizability asinh Jacobian at scale=5.0 vs compressed scale=1.0
    x_ion = np.linspace(0.0, 30.0, 520)
    jac_s5 = 1.0 / np.sqrt(1.0 + (x_ion / 5.0) ** 2)
    jac_s1 = 1.0 / np.sqrt(1.0 + (x_ion / 1.0) ** 2)

    ax_c.plot(y_bind, legacy_w, color=PALETTE["crimson"], linestyle="--", label="Hard cutoff at $|y|=150$")
    ax_c.plot(y_bind, smooth_w, color=PALETTE["teal"], label="Derivative of $50\\,\\mathrm{asinh}(y/50)$")
    ax_c.axvline(150.0, color=PALETTE["crimson"], linestyle=":", linewidth=0.9, alpha=0.7)
    ax_c.set_xlabel("Areal binding energy $|E_b|$ (meV/$\\mathrm{\\AA}^2$)")
    ax_c.set_ylabel("Local gradient sensitivity (normalized)")
    ax_c.set_title("Sensitivity of the transformed targets")
    ax_c.set_ylim(-0.05, 1.18)

    # Clean inset comparing 2D ionic asinh scale=5.0 vs 1.0
    ins = ax_c.inset_axes([0.45, 0.44, 0.51, 0.46])
    ins.plot(x_ion, jac_s5, color=PALETTE["navy"], linewidth=1.4, label="scale=5.0")
    ins.plot(x_ion, jac_s1, color=PALETTE["gold"], linewidth=1.4, linestyle="--", label="scale=1.0")
    ins.set_xlabel("2D $|\\alpha_{\\mathrm{ion}}|$ ($\\mathrm{\\AA}$)", fontsize=6.6, labelpad=1)
    ins.set_ylabel("Grad. sens.", fontsize=6.6, labelpad=1)
    ins.tick_params(labelsize=6.2)
    ins.legend(loc="upper right", fontsize=6.2, frameon=True)
    ins.set_title("Ionic response of a sheet", fontsize=6.8, pad=2)
    ax_c.legend(loc="lower left", fontsize=6.9)
    add_panel_label(ax_c, "c", x=-0.15)

    fig.tight_layout(pad=1.5)
    out_path = out_dir / "multisource-alignment-and-charge.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "reference_experiment": {
            "type": "synthetic", "seed": 42, "samples_per_source": samples_per_source,
            "elements": elements, "noise_sd_ev_per_atom": 0.03, "withheld_W": ["C", "D"],
        },
        "offset_alignment_ws2_mae": {
            "sources": sources,
            "unshifted": unshifted_err,
            "fitted_without_default_shift": zero_pad_err,
            "hierarchical_with_default_shift": shr_err,
        },
        "charge_supercell_max_diff_ev": max_sc_diff,
        "charge_energy_span_ev": e_span,
    }


# ---------------------------------------------------------------------------
# Figure 5: 0D-3D Periodic Geometry, Sheet stiffness eigenvalues & Training-Set Calibration
# ---------------------------------------------------------------------------
def build_fig5_dimensional_and_calibration(mod, out_dir: Path) -> Dict[str, Any]:
    apply_journal_style(8.8)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Panel a: 0D-3D PeriodicGeometry reduced measure & vacuum invariance for 2D sheet
    vac_heights = np.linspace(12.0, 32.0, 9)
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(23)
        zt = mod.AtomicNumberTable([14, 16])
        cfg = mod.ModelConfig(
            num_channels=8, num_radial_basis=4, num_interactions=1,
            optics_poles=8, dtype="float64",
        )
        m = mod.MixedGranularityE3GNN(z_table=zt, atomic_energies_1d=np.zeros(2), cfg=cfg).double().eval()
        if hasattr(m, "set_active_sockets"):
            m.set_active_sockets(("pes_core", "static_em", "linear_optics_rpa", "elastic_mechanics"))
        with torch.no_grad():
            ek = m.socket_modules["elastic_mechanics"].kernel
            ek.scalar[-1].bias.copy_(torch.tensor([2.4, 0.85], dtype=torch.float64))
            torch.nn.init.normal_(ek.scalar[-1].weight, std=0.05)
            torch.nn.init.normal_(ek.l2_channel[-1].weight, std=0.03)

        alpha_2d_reduced = []
        eps_3d_naive = []
        stiff_2d_c11 = []
        for hz in vac_heights:
            cell = np.asarray([[3.18, 0.0, 0.0], [1.59, 2.754, 0.0], [0.0, 0.0, float(hz)]])
            pos = np.asarray([[0.0, 0.0, hz / 2.0], [1.59, 0.918, hz / 2.0 + 1.5], [1.59, 0.918, hz / 2.0 - 1.5]])
            c = mod.Configuration(
                atomic_numbers=np.asarray([14, 16, 16]), positions=pos, cell=cell,
                pbc=(True, True, False), properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
            )
            g = mod._TGBatch.from_data_list([mod.AtomicData.from_config(c, z_table=zt, cutoff=cfg.r_max)])
            with torch.no_grad():
                o = m(g, training=False, compute_forces=False, optics_grids={"rpa": torch.tensor([0.0], dtype=torch.float64)})
            a_xx = float(o["static_polarizability_reduced"][0, 0, 0])
            alpha_2d_reduced.append(a_xx)
            # Naive 3D cell-volume dielectric susceptibility scales as 1/hz
            eps_3d_naive.append(a_xx * (12.0 / hz))
            stiff_2d_c11.append(float(o["stiffness_sheet"][0, 0, 0]))
        vac_spread_alpha = float(np.max(alpha_2d_reduced) - np.min(alpha_2d_reduced))
        vac_spread_stiff = float(np.max(stiff_2d_c11) - np.min(stiff_2d_c11))
    finally:
        torch.set_default_dtype(prev_dt)

    norm_a = np.asarray(alpha_2d_reduced) / alpha_2d_reduced[0]
    norm_naive = np.asarray(eps_3d_naive) / eps_3d_naive[0]
    norm_c11 = np.asarray(stiff_2d_c11) / stiff_2d_c11[0]
    ax_a.plot(vac_heights, norm_a, color=PALETTE["teal"], marker="o", markersize=4.5,
              label=f"2D reduced $\\alpha_{{xx}}^{{\\mathrm{{2D}}}}$ (spread={vac_spread_alpha:.1e})")
    ax_a.plot(vac_heights, norm_c11, color=PALETTE["navy"], linestyle="--", marker="s", markersize=3.8,
              label=f"2D Mandel $C_{{11}}^{{\\mathrm{{2D}}}}$ (spread={vac_spread_stiff:.1e})")
    ax_a.plot(vac_heights, norm_naive, color=PALETTE["crimson"], linestyle=":", linewidth=1.8,
              label="Volume normalization ($\\propto 1/L_z$)")
    ax_a.set_xlabel("Out-of-plane vacuum height $L_z$ ($\\mathrm{\\AA}$)")
    ax_a.set_ylabel("Normalized observable ($X(L_z)/X(12\\,\\mathrm{\\AA})$)")
    ax_a.set_title("Sheet response and vacuum height")
    ax_a.set_ylim(0.32, 1.15)
    ax_a.legend(loc="lower left", fontsize=7.0)
    add_panel_label(ax_a, "a", x=-0.15)

    # Panel b: independent distortions at fixed elastic-head parameters.
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(31)
        zt_e = mod.AtomicNumberTable([14, 16])
        cfg_e = mod.ModelConfig(num_channels=8, num_radial_basis=4, num_interactions=1, dtype="float64")
        m_e = mod.MixedGranularityE3GNN(z_table=zt_e, atomic_energies_1d=np.zeros(2), cfg=cfg_e).double().eval()
        if hasattr(m_e, "set_active_sockets"):
            m_e.set_active_sockets(("pes_core", "elastic_mechanics"))
        with torch.no_grad():
            ek2 = m_e.socket_modules["elastic_mechanics"].kernel
            ek2.scalar[-1].bias.copy_(torch.tensor([2.4, 0.85], dtype=torch.float64))
            torch.nn.init.normal_(ek2.scalar[-1].weight, std=0.05)
            torch.nn.init.normal_(ek2.l2_channel[-1].weight, std=0.03)
        min_eigs_head, sheet_areas = [], []
        for idx in range(12):
            rng_e = np.random.default_rng(100 + idx)
            cell_d = np.asarray([[3.2 + 0.15 * rng_e.normal(), 0.05 * rng_e.normal(), 0.0],
                                 [1.6 + 0.08 * rng_e.normal(), 2.8 + 0.15 * rng_e.normal(), 0.0],
                                 [0.0, 0.0, 18.0]])
            pos_d = np.asarray([[0.0, 0.0, 9.0],
                                [1.5 + 0.12 * rng_e.normal(), 0.9 + 0.12 * rng_e.normal(), 10.4],
                                [1.5 + 0.12 * rng_e.normal(), 0.9 + 0.12 * rng_e.normal(), 7.6]])
            cd = mod.Configuration(
                atomic_numbers=np.asarray([14, 16, 16]), positions=pos_d, cell=cell_d,
                pbc=(True, True, False), properties={"field": np.zeros(3), "total_charge": 0.0}, property_weights={},
            )
            gd = mod._TGBatch.from_data_list([mod.AtomicData.from_config(cd, z_table=zt_e, cutoff=cfg_e.r_max)])
            with torch.no_grad():
                C_mandel = m_e(gd, training=False, compute_forces=False)["stiffness_sheet"][0].numpy()
            eigs = np.linalg.eigvalsh(0.5 * (C_mandel + C_mandel.T))
            min_eigs_head.append(float(np.min(eigs)))
            sheet_areas.append(float(np.linalg.norm(np.cross(cell_d[0], cell_d[1]))))
    finally:
        torch.set_default_dtype(prev_dt)

    ax_b.scatter(sheet_areas, min_eigs_head, marker="o", color=PALETTE["teal"],
                 edgecolors=PALETTE["navy"], linewidths=0.7, s=31, zorder=4)
    # Mark pairs whose centres overlap at print size.
    coords = np.column_stack((sheet_areas, min_eigs_head))
    reduced = (coords - coords.min(axis=0)) / np.ptp(coords, axis=0)
    separation = np.linalg.norm(reduced[:, None] - reduced[None, :], axis=-1)
    for i, j in zip(*np.triu_indices(len(coords), k=1)):
        if separation[i, j] > 0.015:
            continue
        point = (coords[i] + coords[j]) / 2.
        ax_b.annotate("×2", xy=point, xytext=(7, 5), textcoords="offset points",
                      ha="left", va="bottom", color=PALETTE["navy"], fontsize=7.4)
    ax_b.set_title("Stiffness of distorted sheets")
    ax_b.set_xlabel("In-plane cell area ($\\mathrm{\\AA}^2$)")
    ax_b.set_ylabel("Lowest Mandel eigenvalue (N/m)")
    ax_b.margins(x=0.13, y=0.17)
    ax_b.text(0.96, 0.95, f"{len(sheet_areas)} geometries\nFixed model weights",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.8, color=PALETTE["navy"])
    add_panel_label(ax_b, "b", x=-0.15)

    # Panel c: select the decision threshold on synthetic training scores.
    rng_c = np.random.default_rng(7)
    # Synthetic class scores: metals (y=1, ~25%) vs insulators (y=0, ~75%)
    n_tr_m, n_tr_i = 300, 900
    n_va_m, n_va_i = 80, 240
    tr_probs = np.concatenate([
        1.0 / (1.0 + np.exp(-rng_c.normal(1.4, 0.9, n_tr_m))),
        1.0 / (1.0 + np.exp(-rng_c.normal(-1.6, 0.95, n_tr_i))),
    ])
    tr_y = np.concatenate([np.ones(n_tr_m), np.zeros(n_tr_i)])
    va_probs = np.concatenate([
        1.0 / (1.0 + np.exp(-rng_c.normal(1.35, 0.92, n_va_m))),
        1.0 / (1.0 + np.exp(-rng_c.normal(-1.55, 0.98, n_va_i))),
    ])
    va_y = np.concatenate([np.ones(n_va_m), np.zeros(n_va_i)])

    # Use the training routine, including its tie rules. Its input uses a
    # zero gap for metals and a positive gap for insulators.
    calibrate = mod._gap_validation_report
    calibration = calibrate([(1. - tr_y, np.ones_like(tr_y), tr_probs)], calibrate=True)
    tau_star = calibration["gap_threshold"]
    validation = calibrate([(1. - va_y, np.ones_like(va_y), va_probs)], threshold=tau_star)
    taus = np.linspace(0.15, 0.85, 71)
    tr_j, va_j, va_fnr, va_fpr = [], [], [], []
    for t in taus:
        tp_t = ((tr_probs >= t) & (tr_y == 1)).sum()
        fn_t = ((tr_probs < t) & (tr_y == 1)).sum()
        fp_t = ((tr_probs >= t) & (tr_y == 0)).sum()
        tn_t = ((tr_probs < t) & (tr_y == 0)).sum()
        tr_j.append(tp_t / (tp_t + fn_t) - fp_t / (fp_t + tn_t))

        tp_v = ((va_probs >= t) & (va_y == 1)).sum()
        fn_v = ((va_probs < t) & (va_y == 1)).sum()
        fp_v = ((va_probs >= t) & (va_y == 0)).sum()
        tn_v = ((va_probs < t) & (va_y == 0)).sum()
        fnr_v = fn_v / (tp_v + fn_v)
        fpr_v = fp_v / (fp_v + tn_v)
        va_fnr.append(fnr_v)
        va_fpr.append(fpr_v)
        va_j.append(1.0 - fnr_v - fpr_v)

    idx_star = int(np.argmin(np.abs(taus - tau_star)))
    held_out_j = 1. - validation["zero_gap_fnr"] - validation["pos_gap_fpr"]
    if not np.isclose(taus[idx_star], tau_star) or not np.isclose(va_j[idx_star], held_out_j):
        raise ValueError("Threshold plot disagrees with the training or validation calculation")
    ax_c.plot(taus, tr_j, color=PALETTE["navy"], label="Training $J(\\tau)$")
    ax_c.plot(taus, va_j, color=PALETTE["teal"], linestyle="--", label="Validation $J(\\tau)$")
    ax_c.plot(taus, va_fnr, color=PALETTE["coral"], linestyle=":", linewidth=1.6, label="Metal false-negative rate")
    ax_c.plot(taus, va_fpr, color=PALETTE["purple"], linestyle="-.", linewidth=1.4, label="Insulator false-positive rate")
    ax_c.axvline(tau_star, color=PALETTE["gold"], linewidth=1.6, label=f"Train-calibrated $\\tau^*={tau_star:.2f}$")
    ax_c.scatter([tau_star], [va_j[idx_star]], color=PALETTE["gold"], edgecolor=PALETTE["navy"], s=45, zorder=5)
    ax_c.set_xlabel("Metal-gate probability threshold $\\tau$")
    ax_c.set_ylabel("Youden $J$ / Error rate")
    ax_c.set_title("Threshold from synthetic training scores")
    ax_c.set_ylim(-0.04, 1.32)
    ax_c.legend(loc="upper left", fontsize=6.2, ncol=2, columnspacing=0.9, handlelength=1.5)
    add_panel_label(ax_c, "c", x=-0.14)

    fig.tight_layout(pad=1.5)
    out_path = out_dir / "dimensional-mechanics-and-calibration.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "vacuum_spread_alpha_2d": vac_spread_alpha,
        "vacuum_spread_stiff_2d": vac_spread_stiff,
        "distorted_2d_min_mandel_eigs": min_eigs_head,
        "distorted_2d_areas_angstrom2": sheet_areas,
        "distorted_2d_model_seed": 31,
        "distorted_2d_geometry_seeds": list(range(100, 112)),
        "calibration_experiment": {
            "type": "synthetic", "seed": 7, "training": [n_tr_m, n_tr_i],
            "validation": [n_va_m, n_va_i], "order": ["zero gap", "positive gap"],
            "candidate_thresholds": [float(t) for t in taus],
        },
        "train_calibrated_tau": tau_star,
        "val_youden_at_tau_star": float(va_j[idx_star]),
    }


# ---------------------------------------------------------------------------
# Figure 6: Kernel Subsystem Evolution & 11-Socket 0D-3D / Dual-Backend Coverage Matrix
# ---------------------------------------------------------------------------
def build_fig6_architecture_scale(mod, kernel_path: Path, baseline_path: Optional[Path], out_dir: Path) -> Dict[str, Any]:
    # Apply the same definition boundaries as the GitHub source browser.
    module = Path(__file__).resolve().parents[3] / "tools/split_kernel.py"
    spec = importlib.util.spec_from_file_location("e3mu_source_map", module)
    layout = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = layout
    spec.loader.exec_module(layout)

    def count_topics(path: Path) -> Dict[str, int]:
        source = path.read_bytes()
        lines = source.splitlines(keepends=True)
        counts: Dict[str, int] = {}
        for part in layout.partition(source, lines):
            counts[part.topic] = counts.get(part.topic, 0) + part.last - part.first + 1
        if sum(counts.values()) != len(lines):
            raise ValueError("Source map does not cover the supplied file")
        return counts

    cur_buckets = count_topics(kernel_path)
    base_buckets = count_topics(baseline_path) if baseline_path else None
    apply_journal_style(8.6)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.4, 6.15), gridspec_kw={"width_ratios": [1, 1.08], "wspace": 0.43}
    )
    cats = list(cur_buckets)[::-1]
    y = np.arange(len(cats))
    cur_vals = [cur_buckets[c] / 1000.0 for c in cats]
    label = f"Socket-v6 ({sum(cur_buckets.values()):,} lines)"
    h = 0.35 if base_buckets else 0.63
    shift = h / 2 if base_buckets else 0
    limit = max(cur_vals)
    if base_buckets:
        base_vals = [base_buckets[c] / 1000.0 for c in cats]
        limit = max(limit, max(base_vals))
        ax_a.barh(y - shift, base_vals, height=h, color=PALETTE["lgrey"], label="Reference")
    ax_a.barh(y + shift, cur_vals, height=h, color=PALETTE["teal"], label=label)
    for yi, name, width in zip(y, cats, cur_vals):
        ax_a.text(width + 0.19, yi + shift, f"{cur_buckets[name]:,}", va="center",
                  fontsize=7.4, color=PALETTE["navy"])
    ax_a.set_axisbelow(True)
    ax_a.grid(axis="y", visible=False)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(cats, fontsize=7.7)
    ax_a.set_ylim(-0.75, len(cats) - 0.25)
    ax_a.set_xlabel("Source lines (thousands)")
    ax_a.set_title("Kernel source by topic")
    ax_a.set_xlim(0, limit * 1.2)
    ax_a.legend(loc="upper right", fontsize=7.6)
    add_panel_label(ax_a, "a", x=-0.622, y=1.03)

    # Read the plan from a live model. Each column identifies a direct
    # prerequisite or a conditional ordering rule, never a performance score.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = mod.MixedGranularityE3GNN(
            z_table=mod.AtomicNumberTable([1, 8]), atomic_energies_1d=np.zeros(2),
            cfg=mod.ModelConfig(num_channels=8, num_radial_basis=4, num_interactions=1),
        )
    registry = model.sockets
    plan = registry.plan().spec
    parents = {name: list(deps) for name, _, deps in plan}
    stages = {name: stage for name, stage, _ in plan}
    after = {name: list(mod._SOCKET_AFTER.get(name, ())) for name in stages}
    order = []
    for stage in sorted(set(stages.values())):
        current = tuple(k for k in stages if stages[k] == stage)
        order.extend(mod._socket_order(plan, stage, current, tuple(order)))
    short = {"pes_core": "Local\nenergy", "electrostatics_qeq": "Charge",
             "polarization_deq": "Induced\ndipoles", "static_em": "Static\nfield",
             "band_hamiltonian": "Bands", "linear_optics_rpa": "Linear\noptics"}
    columns = [k for k in order if any(k in parents[x] + after[x] for x in order)]
    mat = np.asarray([[2 if k in parents[x] else 1 if k in after[x] else 0
                       for k in columns] for x in order])
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([PALETTE["pale"], "#F9E9CB", PALETTE["teal"]])
    ax_b.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    ax_b.set_xticks(range(len(columns)), [short.get(k, k) for k in columns])
    ax_b.set_yticks(range(len(order)), [f"{k}   S{stages[k]}" for k in order], fontsize=7.8)
    ax_b.set_title("Calculation order and direct dependencies")
    ax_b.grid(False)
    ax_b.set_xticks(np.arange(-.5, len(columns), 1), minor=True)
    ax_b.set_yticks(np.arange(-.5, len(order), 1), minor=True)
    ax_b.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax_b.tick_params(which="both", length=0, pad=6)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    for i, k in enumerate(order):
        if i and stages[k] != stages[order[i-1]]:
            ax_b.axhline(i-.5, color=PALETTE["navy"], lw=1.)
        for j, value in enumerate(mat[i]):
            if value:
                ax_b.text(j, i, "Required" if value == 2 else "If active",
                          ha="center", va="center", fontsize=7.0,
                          color="white" if value == 2 else PALETTE["navy"],
                          fontweight="bold" if value == 2 else "normal")
    add_panel_label(ax_b, "b", x=-.30, y=1.03)

    fig.subplots_adjust(left=0.22, right=0.985, top=0.90, bottom=0.14)
    out_path = out_dir / "kernel-architecture-scale.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    return {
        "file": out_path.name,
        "current_total_lines": sum(cur_buckets.values()),
        "registered_modules": list(registry.ids()),
        "execution_plan": [
            {"operation": k, "stage": stages[k], "requires": parents[k], "after_if_active": after[k]}
            for k in order
        ],
        "current_subsystems": cur_buckets,
        "source_map_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "baseline_total_lines": sum(base_buckets.values()) if base_buckets else None,
        "baseline_subsystems": base_buckets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live Matplotlib physics figures for E3-miu-GNN docs.")
    parser.add_argument("--kernel", type=Path, required=True, help="Path to E3_miu_GNN.py")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional comparison kernel with matching source-map anchors")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets/generated"), help="Output directory for PNGs")
    parser.add_argument("--reuse-mlx-parity", action="store_true",
                        help="Reuse previously measured live MLX parity from existing figure_provenance.json")
    parser.add_argument("--only", type=str, default="",
                        help="Optional comma-separated subset of figures to regenerate (e.g. fig1,fig2)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cached_mlx = None
    prov_path = args.out_dir / "figure_provenance.json"
    old_prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    unknown = selected - {f"fig{i}" for i in range(1, 7)}
    if unknown:
        parser.error("Unknown figure selection: " + ", ".join(sorted(unknown)))
    kernel_digest = hashlib.sha256(args.kernel.read_bytes()).hexdigest()
    generator_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Keep one source revision per numerical record, including partial redraws.
    if old_prov and (selected or args.reuse_mlx_parity):
        if (old_prov.get("kernel_sha256") != kernel_digest or
                old_prov.get("generator_sha256") != generator_digest):
            parser.error("Source files have changed. Regenerate all figures or select a new output directory.")
    if selected and "fig6" not in selected:
        previous = old_prov.get("figures", {}).get("architecture_scale", {})
        source_map = Path(__file__).resolve().parents[3] / "tools/split_kernel.py"
        if previous and previous.get("source_map_sha256") != hashlib.sha256(source_map.read_bytes()).hexdigest():
            parser.error("The source map has changed. Include fig6 when regenerating these figures.")
    if args.reuse_mlx_parity:
        cached_mlx = old_prov.get("figures", {}).get("physics_self_tests", {}).get("panel_b_mlx_parity")
        if not cached_mlx or (selected and "fig1" not in selected):
            parser.error("Reusing MLX measurements requires figure 1 and an existing set of measurements.")
        print(f"Reusing {len(cached_mlx)} MLX measurements from {prov_path}", flush=True)

    def want(tag: str) -> bool:
        return (not selected) or (tag in selected)

    print(f"Loading kernel: {args.kernel}", flush=True)
    mod = load_kernel_module(args.kernel)

    provenance: Dict[str, Any] = {
        "kernel_path": args.kernel.name,
        "kernel_sha256": kernel_digest,
        "kernel_lines": len(args.kernel.read_text(encoding="utf-8").splitlines()),
        "generator_sha256": generator_digest,
        "has_mlx": bool(mod._mlx_is_available()),
        "reused_mlx_parity": cached_mlx is not None if want("fig1") else old_prov.get("reused_mlx_parity", False),
        "figures": dict(old_prov.get("figures", {})) if selected else {},
    }

    if want("fig1"):
        print("[1/6] Generating physics-self-tests.png (Float64 invariants + Torch vs MLX parity)...", flush=True)
        provenance["figures"]["physics_self_tests"] = build_fig1_physics_and_mlx(mod, args.out_dir, cached_mlx)

    if want("fig2"):
        print("[2/6] Generating optical-causal-kernel-and-dyson.png...", flush=True)
        provenance["figures"]["optical_causal_dyson"] = build_fig2_optical_physics(mod, args.out_dir)

    if want("fig3"):
        print("[3/6] Generating shg-bond-and-sectors.png...", flush=True)
        provenance["figures"]["shg_bond_sectors"] = build_fig3_shg_physics(mod, args.out_dir)

    if want("fig4"):
        print("[4/6] Generating multisource-alignment-and-charge.png...", flush=True)
        provenance["figures"]["multisource_charge"] = build_fig4_multisource_and_charge(mod, args.out_dir)

    if want("fig5"):
        print("[5/6] Generating dimensional-mechanics-and-calibration.png...", flush=True)
        provenance["figures"]["dimensional_calibration"] = build_fig5_dimensional_and_calibration(mod, args.out_dir)

    if want("fig6"):
        print("[6/6] Generating kernel-architecture-scale.png...", flush=True)
        provenance["figures"]["architecture_scale"] = build_fig6_architecture_scale(mod, args.kernel, args.baseline, args.out_dir)

    prov_path = args.out_dir / "figure_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved figure provenance to {prov_path}")


if __name__ == "__main__":
    main()
