"""Resolve the Neo Standard test error by molecular identity at fixed weights."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "benchmarks"))

import E3_miu_GNN as kernel
import qm7x as fit


def contributions(rows, residuals, scores):
    """Give the unnormalized contribution of each molecule before pooling components."""
    groups = np.array([r.group for r in rows])
    counts = [len(r.z) for r in rows]
    result = {}
    for label, error in zip(("charge_e", "dipole_eA", "alpha_A3"), residuals, strict=True):
        flat = error.detach().numpy().ravel()
        ref = scores[label]
        if len(flat) != ref["count"] or not np.isfinite(flat).all():
            raise ValueError(f"Invalid test residuals for {label}")
        np.testing.assert_allclose([np.abs(flat).mean(), np.sqrt(np.mean(flat**2))],
                                   [ref["mae"], ref["rmse"]], atol=1e-10, rtol=1e-8)
        ownership = np.repeat(groups, counts if label == "charge_e" else error[0].numel())
        by_group = []
        for group in np.unique(groups):
            values = flat[ownership == group]
            by_group.append({"molecule": str(group), "geometries": int(sum(groups == group)),
                             "components": len(values), "absolute_sum": float(np.abs(values).sum()),
                             "squared_sum": float(values @ values)})
        total = sum(row["squared_sum"] for row in by_group)
        for item in by_group:
            item["squared_fraction"] = item["squared_sum"] / total if total else 0.0
        result[label] = sorted(by_group, key=lambda a: -a["squared_sum"])
    return result


def composition(sample):
    return tuple(sorted(int(z) for z in sample.z))


def coverage(data, elements):
    """Count geometries and molecular identities containing each element in every split."""
    result = {}
    for split, samples in data.items():
        counts = {}
        for z in elements:
            subset = [s for s in samples if z in s.z]
            counts[str(z)] = {"geometries": len(subset), "molecules": len({s.group for s in subset})}
        result[split] = counts
    return result


def measure(directory, weights):
    data = fit.read_data(fit.archive(directory, False, "standard"), "standard")
    train, test = data["train"], data["test"]
    elements = fit.fit_controls(train)["elements"]
    graphs = fit.graphs(kernel, data, elements)
    neighbors = sum(graphs[r.row].edge_index.shape[1] for r in train) / sum(len(r.z) for r in train)
    signatures = {s.group: composition(s) for s in test}
    if any(composition(s) != signatures[s.group] for s in test):
        raise ValueError("Inconsistent molecular composition in the test set")
    groups = {key: {"atomic_numbers": numbers,
                    "training_geometries_with_same_formula": sum(composition(s) == numbers for s in train)}
              for key, numbers in sorted(signatures.items())}
    result = {"element_coverage": coverage(data, elements), "test_molecules": groups,
              "metric": "Fraction of the total squared component error per molecular identity",
              "test_geometries": len(test), "runs": []}
    for name in fit.MODELS:
        for seed in fit.SEEDS:
            tag = f"qm7x_{name}_{seed}"
            report = json.loads((weights / f"{tag}.json").read_text())
            if (report["file_sha256"] != fit.TIERS["standard"][1]
                    or report["seed"] != seed or report["model"] != name):
                raise ValueError(f"Inconsistent fit metadata for {tag}")
            model, _ = fit.build(kernel, name, elements, neighbors)
            model.load_state_dict(torch.load(weights / f"{tag}_best.pt", map_location="cpu",
                                             weights_only=True))
            model.eval()
            parts = []
            for start in range(0, len(test), fit.BATCH_SIZE):
                batch = test[start:start + fit.BATCH_SIZE]
                pred, _ = fit.predict(kernel, model, name, batch, graphs, elements)
                parts.append(tuple(p.detach() for p in pred))
            errors = [torch.cat(blocks) - y for blocks, y in
                      zip(zip(*parts, strict=True), fit.targets(test), strict=True)]
            result["runs"].append({"model": name, "seed": seed,
                                   "epoch": report["selected_validation"]["epoch"],
                                   "errors": contributions(test, errors, report["selected_test"])})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Standard fit directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    fit.write(args.out, measure(args.data, args.weights))
