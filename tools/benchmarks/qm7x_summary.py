"""Audit the selected checkpoints on the molecular test groups and finite fields."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import qm7x as fit
import qm7x_partition

LABELS = ("charge_e", "dipole_eA", "alpha_A3", "isotropic_A3", "traceless_A3")
STEP = 1e-4


def errors(record):
    return {k: {m: record[k][m] for m in ("mae", "rmse")} for k in LABELS}


def dispersion(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def aggregate(runs, part):
    return {
        label: {metric: dispersion([r[part][label][metric] for r in runs])
                for metric in ("mae", "rmse")} for label in LABELS
    }


def field_check(kernel, model, rows, graphs):
    """Independent central differences on all molecules in the batch."""
    def probe(field, alpha=False):
        batch = kernel._TGBatch.from_data_list([graphs[r.row] for r in rows])
        batch.field = field.expand(len(rows), 3).clone()
        values = model(
            batch, training=False, compute_forces=False, compute_stress=False,
            compute_bec=False, compute_piezoelectric=False, compute_effective_field=False,
            compute_dipole=True, compute_polarizability=alpha, use_response_terms=True,
        )
        return [values[k].detach() for k in ("energy", "dipole", "polarizability")]

    _, mu, tensor = probe(torch.zeros(3), alpha=True)
    moments, columns = [], []
    for v in torch.eye(3) * STEP:
        plus, m_plus, _ = probe(v)
        minus, m_minus, _ = probe(-v)
        moments.append((minus - plus).reshape(-1) / (2 * STEP))
        columns.append((m_plus - m_minus) / (2 * STEP * kernel.ALPHA_VOLUME_TO_EV_PER_FIELD2))
    return {
        "dipole_eA": float((torch.stack(moments, dim=-1) - mu).abs().max()),
        "alpha_A3": float((torch.stack(columns, dim=-1) - tensor).abs().max()),
    }


def group_errors(rows, pred):
    """Average absolute errors over components, then conformations within each group."""
    dq, dmu, da = (p - y for p, y in zip(pred, fit.targets(rows)))
    trace = da.diagonal(dim1=1, dim2=2).mean(dim=1)
    traceless = da - torch.eye(3, dtype=da.dtype) * trace[:, None, None]
    groups = np.asarray([r.group for r in rows])
    data = {
        "charge_e": torch.stack([t.abs().mean() for t in dq.split([len(r.z) for r in rows])]),
        "dipole_eA": dmu.abs().mean(dim=1),
        "alpha_A3": da.abs().mean(dim=(1, 2)),
        "isotropic_A3": trace.abs(),
        "traceless_A3": traceless.abs().mean(dim=(1, 2)),
    }
    return {key: np.array([float(values[groups == g].mean()) for g in np.unique(groups)])
            for key, values in data.items()}


def group_mae(rows, pred):
    return {key: float(arr.mean()) for key, arr in group_errors(rows, pred).items()}


def paired_groups(detailed):
    """Compare the same test groups at fixed training sets and selected weights."""
    result = {}
    for label in LABELS:
        means = {name: np.mean([v[label] for v in detailed[name]], axis=0) for name in fit.MODELS}
        diff = means["e3"] - means["mace"]
        remaining = (diff.sum() - diff) / (len(diff) - 1)
        result[label] = {
            "groups": len(diff), "lower_e3": int((diff < 0).sum()),
            "lower_mace": int((diff > 0).sum()), "equal": int((diff == 0).sum()),
            "mean": float(diff.mean()), "median": float(np.median(diff)),
            "omit_one_group_min_mean": float(remaining.min()),
            "omit_one_group_max_mean": float(remaining.max()),
        }
    return result


def shared_test(tiny, standard):
    """Match chemical identities and the original split before selecting any test rows."""
    groups = {x.group: part for part, rows in standard.items() for x in rows}
    by_id = {x.sample: x for rows in standard.values() for x in rows}
    matched = []
    for part, rows in tiny.items():
        for row in rows:
            candidate = by_id.get(row.sample)
            if (candidate is None or candidate.group != row.group
                    or groups.get(row.group) != part):
                raise ValueError(f"Inconsistent molecule or partition for {row.sample}")
            if not all(np.array_equal(getattr(candidate, field), getattr(row, field))
                       for field in ("z", "xyz", "q", "mu", "alpha")):
                raise ValueError(f"Different geometry or labels for {row.sample}")
            if part == "test":
                matched.append(candidate)
    return matched


def replay(kernel, name, seed, out, data, graphs, controls, neighbors, details=None,
           *, tier="tiny", common=None):
    tag = f"qm7x_{name}_{seed}"
    report = json.loads((out / f"{tag}.json").read_text())
    history = json.loads((out / f"{tag}_history.json").read_text())
    rows = data["test"]
    ids = {k: [r.row for r in v] for k, v in data.items()}
    if (len(history) != fit.EPOCHS or report["file_sha256"] != fit.TIERS[tier][1]
            or min(history, key=lambda v: v["loss"]) != report["selected_validation"]
            or history[-1] != report["last_validation"] or report["seed"] != seed
            or report["model"] != name or json.loads((out / f"{tag}_indices.json").read_text()) != ids):
        raise ValueError(f"Inconsistent split, training history or checkpoint selection for {tag}")
    model, _ = fit.build(kernel, name, controls["elements"], neighbors)
    model.load_state_dict(torch.load(out / f"{tag}_best.pt", map_location="cpu", weights_only=True))
    model.eval()
    parts, checks = [], []
    for start in range(0, len(rows), fit.BATCH_SIZE):
        batch = rows[start:start + fit.BATCH_SIZE]
        pred, _ = fit.predict(kernel, model, name, batch, graphs, controls["elements"])
        parts.append(tuple(t.detach() for t in pred))
        if name == "e3":
            checks.append(field_check(kernel, model, batch, graphs))
    values = tuple(torch.cat(v) for v in zip(*parts))
    measured = fit.scores(rows, values, controls["scales"])
    selected = report["selected_test"]
    # The trace and traceless parts are orthogonal in the Frobenius norm.
    np.testing.assert_allclose(
        selected["alpha_A3"]["rmse"] ** 2,
        selected["traceless_A3"]["rmse"] ** 2 + selected["isotropic_A3"]["rmse"] ** 2 / 3.,
        rtol=1e-12, atol=1e-14,
    )
    for key in LABELS:
        for metric in ("mae", "rmse", "count"):
            np.testing.assert_allclose(measured[key][metric], selected[key][metric],
                                       rtol=1e-8, atol=1e-10, err_msg=tag)
    if details is not None:
        details.append(group_errors(rows, values))
    train = fit.evaluate(kernel, model, name, data["train"], graphs, controls)
    run = {
        "selected_train": errors(train),
        "seed": seed, "selected_epoch": report["selected_validation"]["epoch"],
        "validation": errors(report["selected_validation"]),
        "selected_test": errors(selected), "last_validation": errors(report["last_validation"]),
        "last_test": errors(report["last_test"]), "group_mae": group_mae(rows, values),
        "max_net_charge_e": selected["max_net_charge_e"],
    }
    if common:
        run["selected_common_test"] = errors(fit.evaluate(kernel, model, name, common, graphs, controls))
    if checks:
        run["max_finite_field_error"] = {k: max(v[k] for v in checks) for k in checks[0]}
        run["solvers"] = {k: selected[k] for k in fit.DIAGNOSTICS}
        run["max_solver_magnitude_all_partitions"] = {
            k: max(split[k]["max_abs"] for split in (train, report["selected_validation"], selected))
            for k in fit.DIAGNOSTICS
        }
    model.load_state_dict(torch.load(out / f"{tag}_last.pt", map_location="cpu", weights_only=True))
    final = fit.evaluate(kernel, model, name, rows, graphs, controls)
    if common:
        run["last_common_test"] = errors(fit.evaluate(kernel, model, name, common, graphs, controls))
    for key in LABELS:
        for metric in ("mae", "rmse", "count"):
            np.testing.assert_allclose(final[key][metric], report["last_test"][key][metric],
                                       rtol=1.e-8, atol=1.e-10, err_msg=tag)
    print(tag, run["selected_epoch"], run["selected_test"], flush=True)
    return report, run


def summarize(kernel, directory, out, tier="tiny", tiny_test=False):
    data = fit.read_data(fit.archive(directory, False, tier), tier)
    train, test = data["train"], data["test"]
    controls = fit.fit_controls(train)
    graphs = fit.graphs(kernel, data, controls["elements"])
    neighbors = sum(graphs[r.row].edge_index.shape[1] for r in train) / sum(len(r.z) for r in train)
    result = {
        "dataset_paper": "https://doi.org/10.1038/s41597-021-00812-2",
        "mace_package": "https://pypi.org/project/mace-torch/0.3.16/",
        "reference_fields": {"charges": "hCHG", "dipole": "vDIP", "polarizability": "mTPOL"},
        "seeds": list(fit.SEEDS), "device": "CPU",
        "objective": ("Sum of mean squared errors for scaled charge, dipole and polarizability. "
                      "The first two scales use the training RMS of the respective labels. "
                      "The third uses the training RMS of residuals from the elemental tensor fit."),
        "scale_order": ["charge_e", "dipole_eA", "alpha_A3"],
        "selection": "Minimum validation objective over all epochs",
        "errors": "Per atom for charge and per Cartesian component for dipole and tensor quantities",
        "isotropic": "Trace divided by three",
        "traceless": "Full tensor after subtracting the isotropic part",
        "group_mae": "Average absolute component error within each molecule, then across test groups",
        "dispersion": "Sample standard deviation across initializations and minibatch orders",
        "finite_field_step_V_per_A": STEP,
        "identity_audit": qm7x_partition.audit(data),
        "fits": {},
    }
    common = None
    if tiny_test:
        if tier != "standard":
            raise ValueError("The common test partition requires Standard checkpoints")
        tiny = fit.read_data(fit.archive(directory, False, "tiny"), "tiny")
        common = shared_test(tiny, data)
        result["common_test"] = {
            "reference": fit.archive_url("tiny"), "file_sha256": fit.TIERS["tiny"][1],
            "identical_rows_by_partition": {p: len(rows) for p, rows in tiny.items()},
            "groups": len({row.group for row in common}),
            "standard_rows_in_tiny_order": [row.row for row in common],
        }
    details = {name: [] for name in fit.MODELS}
    for name in fit.MODELS:
        runs = []
        for seed in fit.SEEDS:
            report, run = replay(kernel, name, seed, out, data, graphs, controls, neighbors,
                                 details[name], tier=tier, common=common)
            runs.append(run)
        result["fits"][name] = {
            "architecture": report["architecture"],
            "parameters_in_optimizer_state": report["parameters_in_optimizer_state"],
            "max_net_charge_e": max(x["max_net_charge_e"] for x in runs),
            **{part: aggregate(runs, part)
               for part in ("selected_train", "validation", "selected_test", "last_test")},
            "group_mae": {key: dispersion([r["group_mae"][key] for r in runs])
                          for key in runs[0]["group_mae"]},
            "runs": runs,
        }
        if common:
            for part in ("selected_common_test", "last_common_test"):
                result["fits"][name][part] = aggregate(runs, part)
    result["paired_group_definition"] = (
        "E3-miu-GNN minus AtomicDielectricMACE. Average each group's MAE over the fitted seeds, "
        "then compare the paired groups. Omission keeps the weights fixed and drops one test group."
    )
    result["paired_groups"] = paired_groups(details)
    coupled = result["fits"]["e3"]
    coupled["max_test_finite_field_error"] = {
        label: max(r["max_finite_field_error"][label] for r in coupled["runs"])
        for label in ("dipole_eA", "alpha_A3")
    }
    coupled["max_test_solver_magnitude"] = {
        key: max(r["solvers"][key]["max_abs"] for r in coupled["runs"])
        for key in fit.DIAGNOSTICS
    }
    coupled["max_solver_magnitude_all_partitions"] = {
        key: max(r["max_solver_magnitude_all_partitions"][key] for r in coupled["runs"])
        for key in fit.DIAGNOSTICS
    }
    for key in ("dataset", "source", "file_sha256", "sizes", "training", "dtype", "channels",
                "cutoff_A", "depth", "bessel_functions", "numpy", "torch", "h5py", "controls"):
        result[key] = report[key]
    # The archive digest was checked for every fit, including saved runs
    # made from an earlier revision that points to identical HDF5 bytes.
    result["source"] = fit.archive_url(tier)
    zero = tuple(torch.zeros_like(t) for t in fit.targets(test))
    for name, pred in [("zero_test", zero), ("elemental_test", fit.elemental(test, controls))]:
        result[name] = {**errors(report[name]), "group_mae": group_mae(test, pred)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tier", choices=fit.TIERS, default="tiny")
    parser.add_argument("--tiny-test", action="store_true",
                        help="Also evaluate the Standard fits on the identical Neo Tiny test rows")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import E3_miu_GNN as engine
    fit.write(args.out / "qm7x.json", summarize(engine, args.data, args.out, args.tier, args.tiny_test))
