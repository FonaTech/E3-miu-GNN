"""Replay rMD17 checkpoints and summarize the fixed-split force and torque errors."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

import rmd17 as fit

SEEDS = (7, 17, 27)
MODELS = ("e3_2", "e3_3", "mace")
MOLECULES = ("ethanol", "malonaldehyde")


def dispersion(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def aggregate(runs, part):
    return {
        label: {metric: dispersion([r[part][label][metric] for r in runs])
                for metric in ("mae", "rmse")} for label in runs[0][part]
    }


def metrics(errors):
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.mean(errors ** 2) ** .5)}


def geometry(data, dataset):
    """Distances span the supplied training, validation and test structures."""
    with np.load(data / dataset.name, allow_pickle=False) as arrays:
        indices = np.concatenate(list(dataset.ids.values()))
        coords = arrays["coords"][indices]
        distance = np.linalg.norm(coords[:, :, None] - coords[:, None, :], axis=-1)
        maxima = distance.max(axis=(1, 2))
        old = arrays["old_indices"].astype(np.int64)
        gap = abs(old[dataset.ids["test"], None] - old[dataset.ids["train"]][None, :]).min(axis=1)
        stats = {
            "largest_pair_separation_A": float(maxima.max()),
            "complete_graphs": int((maxima < dataset.cutoff).sum()),
            "test_frames_adjacent_to_training": int((gap == 1).sum()),
            "median_nearest_training_frame_gap": float(np.median(gap)),
        }
        if dataset.name != "rmd17_ethanol.npz":
            return stats, None, None

        if (arrays["nuclear_charges"].tolist() != [6, 6, 8, 1, 1, 1, 1, 1, 1]
                or np.any(distance[:, 2, :2].argmin(axis=1) != 0)
                or np.any(distance[:, 2, 3:].argmin(axis=1) + 3 != 8)):
            raise ValueError("Unexpected C–O–H connectivity in the ethanol archive")
        # Rotate H about the C-to-O axis, holding the other atoms fixed.
        x = arrays["coords"][dataset.ids["test"]]
        axis = x[:, 2] - x[:, 0]
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        dr_dphi = np.cross(axis, x[:, 8] - x[:, 2])
        ref = arrays["forces"][dataset.ids["test"], 8] * fit.EV_PER_KCAL_MOL
        # Classify the same test structures at both radii using geometry only.
        bonds = distance[-len(x):] < 1.8
        bonds[:, np.arange(dataset.n), np.arange(dataset.n)] = False
        local = ((bonds[:, 8].sum(axis=1) == 1) & (bonds[:, 2].sum(axis=1) == 2)
                 & bonds[:, 0, 1] & bonds[:, 2, 0] & bonds[:, 2, 8])
        stats["terminal_OH_subset"] = int(local.sum())
        train_co = distance[:len(dataset.ids["train"]), 0, 2]
        test_co = distance[-len(x):, 0, 2]
        short = test_co < train_co.min()
        long = test_co > train_co.max()
        stats["CO_train_interval_A"] = [float(train_co.min()), float(train_co.max())]
        stats["CO_test_interval_A"] = [float(test_co.min()), float(test_co.max())]
        stats["test_CO_below_train"] = int(short.sum())
        stats["test_CO_above_train"] = int(long.sum())
        stats["shortest_CO_archive_row"] = int(dataset.ids["test"][test_co.argmin()])
        subsets = {"shortest_CO": test_co == test_co.min(), "outside_CO_interval": short | long}
        torque = (dr_dphi * ref).sum(axis=-1)
        controls = {"OH_torque_eV_rad": metrics(torque),
                    "terminal_OH_torque_eV_rad": metrics(torque[local])}
    return stats, (dr_dphi, local, torque, x, subsets), controls


def torsion_derivative(dataset, name, state, directions):
    """Repeat the terminal OH test with float64 fixed tensors and the trained parameters."""
    velocity, local, reference, x, _ = directions
    ids = dataset.ids["test"][local]
    base = torch.from_numpy(x[local]).double()
    center = base[:, 2]
    axis = torch.nn.functional.normalize(center - base[:, 0], dim=1)
    oh = base[:, 8] - center

    def rotate(angle):
        points = base.clone()
        parallel = axis * (axis * oh).sum(dim=1, keepdim=True)
        points[:, 8] = (center + parallel + (oh - parallel) * np.cos(angle)
                        + torch.linalg.cross(axis, oh) * np.sin(angle))
        return points

    step = 1.e-5
    shifted = (rotate(-step), rotate(step))
    edges = torch.cdist(base, base) < dataset.cutoff
    if any(not torch.equal(edges, torch.cdist(y, y) < dataset.cutoff) for y in shifted):
        raise ValueError("Angular perturbation crossed the neighbor cutoff")

    # Construct the analytic tensor basis at the evaluation precision.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model, _ = fit.build(name, dataset)
        model.double().eval()
    finally:
        torch.set_default_dtype(previous)
    with torch.no_grad():
        for key, value in model.named_parameters():
            value.copy_(state[key])
        for key, value in model.named_buffers():
            if key in state:
                torch.testing.assert_close(value, state[key].to(value), rtol=1e-6, atol=3e-7)

    forces, differences = [], []
    for i in range(0, len(ids), fit.BATCH_SIZE):
        chunk = slice(i, i + fit.BATCH_SIZE)
        raw, _, _ = dataset.batch(ids[chunk])
        graph = {key: t.double() if t.is_floating_point() else t for key, t in raw.items()}
        graph["positions"] = base[chunk].reshape(-1, 3)
        f = fit.predict(model, name, graph, False)[1].detach().reshape(-1, dataset.n, 3)
        forces.append(f[:, 8].numpy() * dataset.scale)
        energies = []
        for coordinates in shifted:
            graph["positions"] = coordinates[chunk].reshape(-1, 3)
            pred = model(SimpleNamespace(**graph), forces=False, create_graph=False)
            energies.append(pred["energy"].detach().numpy().reshape(-1))
        differences.append((energies[0] - energies[1]) * (dataset.scale / (2 * step)))
    torque = (velocity[local] * np.concatenate(forces)).sum(axis=-1)
    return {
        "count": len(ids), "angular_step_rad": step,
        "predicted_rms_eV_rad": float(np.mean(torque ** 2) ** .5),
        "max_abs_fd_error_eV_rad": float(abs(np.concatenate(differences) - torque).max()),
        "torque_error_eV_rad": metrics(torque - reference[local]),
    }



def torque_bins(reference, prediction, mask):
    """Condition predictions on the same reference-torque intervals after checkpoint selection."""
    ids = np.flatnonzero(mask)
    ordered = ids[np.argsort(reference[ids], kind="stable")]
    return [
        {
            "count": len(chunk),
            "reference_eV_rad": float(reference[chunk].mean()),
            "prediction_eV_rad": float(prediction[chunk].mean()),
        }
        for chunk in np.array_split(ordered, 10)
    ]


def compact(record):
    return {label: {key: record[label][key] for key in ("mae", "rmse")}
            for label in ("energy_eV", "forces_eV_A")}


def replay(out, tag, dataset, directions, epochs=fit.EPOCHS):
    report = json.loads((out / f"{tag}.json").read_text())
    history = json.loads((out / f"{tag}_history.json").read_text())
    indices = out / f"{tag}_indices.json"
    best = min(history, key=lambda record: record["loss"])
    if (len(history) != epochs or report["training"]["epochs"] != epochs or best != report["selected_validation"]
            or history[-1] != report["last_validation"]
            or json.loads(indices.read_text()) != {k: v.tolist() for k, v in dataset.ids.items()}
            or report["file_sha256"] != fit.FILES[dataset.name][1]
            or report["cutoff_A"] != dataset.cutoff
            or tag != f"{report['molecule']}_{report['model']}_{report['seed']}"):
        raise ValueError(f"Inconsistent split, metadata or checkpoint selection for {tag}")

    name = report["model"]
    model, _ = fit.build(name, dataset)
    state = torch.load(out / f"{tag}_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    ids = dataset.ids["test"]
    de, df, predicted_forces = [], [], []
    for start in range(0, len(ids), fit.BATCH_SIZE):
        batch, e, f = dataset.batch(ids[start:start + fit.BATCH_SIZE])
        energy, forces = fit.predict(model, name, batch, False)
        de.append(energy.detach().reshape_as(e) - e)
        df.append(forces.detach().reshape_as(f) - f)
        predicted_forces.append(forces.detach().reshape_as(f))
    errors = torch.cat(de), torch.cat(df)
    measured = fit.metrics(*errors, dataset.scale)
    for key in ("energy_eV", "forces_eV_A"):
        for metric in ("mae", "rmse", "count"):
            np.testing.assert_allclose(measured[key][metric], report["selected_test"][key][metric],
                                       rtol=2e-5, atol=1e-9, err_msg=tag)

    # Re-evaluate the endpoint from its own weights, independently of validation selection.
    selected_state = state
    model.load_state_dict(torch.load(out / f"{tag}_last.pt", map_location="cpu", weights_only=True))
    endpoint = fit.evaluate(model, name, dataset, "test")
    for key in ("energy_eV", "forces_eV_A"):
        for metric in ("mae", "rmse"):
            np.testing.assert_allclose(endpoint[key][metric], report["last_test"][key][metric],
                                       rtol=2.e-5, atol=1.e-9, err_msg=tag)
    model.load_state_dict(selected_state)
    selected = compact(report["selected_test"])
    if directions is not None:
        velocity, local, reference, _, subsets = directions
        forces = torch.cat(predicted_forces).double().numpy().reshape(-1, dataset.n, 3)[:, 8]
        predicted = (velocity * forces * dataset.scale).sum(axis=-1)
        torque_error = predicted - reference
        selected["OH_torque_eV_rad"] = metrics(torque_error)
        selected["terminal_OH_torque_eV_rad"] = metrics(torque_error[local])
    run = {
        "seed": report["seed"], "selected_epoch": best["epoch"],
        "selected_train": compact(fit.evaluate(model, name, dataset, "train")),
        "validation": compact(best), "selected_test": selected,
        "last_validation": compact(history[-1]), "last_test": compact(report["last_test"]),
    }
    if directions is not None:
        run["terminal_OH_bins"] = torque_bins(reference, predicted, local)
        run["predicted_OH_rms_eV_rad"] = float(np.mean(predicted ** 2) ** .5)
        run["predicted_terminal_OH_rms_eV_rad"] = float(np.mean(predicted[local] ** 2) ** .5)
        # Partition the sum of squared force errors over all 1,000 test frames.
        squared = errors[1].double().numpy().reshape(len(ids), -1) ** 2
        run["force_squared_error_fraction"] = {
            key: float(squared[mask].sum() / squared.sum()) for key, mask in subsets.items()
        }
        if dataset.cutoff == 1.8 and name.startswith("e3"):
            run["float64_derivative"] = torsion_derivative(dataset, name, state, directions)
    if epochs > fit.EPOCHS:
        run["validation_windows"] = [
            {"start": i+1, "stop": i+len(part),
             "median_force_mae_eV_A": float(np.median([u["forces_eV_A"]["mae"] for u in part])),
             "minimum_joint_loss": min(u["loss"] for u in part)}
            for i in range(0, epochs, 50) if (part := history[i:i+50])]
    return report, run


def summarize(data, out, short=False, *, matched=False):
    result = {
        "dataset": "rMD17", "record": "https://figshare.com/articles/dataset/Revised_MD17_dataset_rMD17_/12672038/4",
        "dataset_paper": "https://doi.org/10.1088/2632-2153/abba6f",
        "mace_paper": "https://doi.org/10.52202/068431-0830",
        "reference": "PBE/def2-SVP energies and Cartesian forces",
        "file_sha256": {k: v[1] for k, v in fit.FILES.items()},
        "split": 1, "seeds": list(SEEDS), "device": "CPU",
        "objective": ("Sum of mean squared errors for scaled total energy and Cartesian force. "
                      "The training force RMS sets the force scale and its product with 1 Å sets the energy scale."),
        "selection": "Minimum validation objective over all epochs",
        "errors": "Total energy per conformation and force per Cartesian component",
        "dispersion": "Sample standard deviation across initializations and minibatch orders",
        "torque": "OH rotation about the C-to-O axis, H displaced and the other atoms fixed",
        "terminal_OH": ("At 1.80 Å the hydroxyl H bonds only to O, which bonds only to H and C. "
                        "The two carbon atoms share an edge."),
        "terminal_OH_bins": (
            "Test structures in the terminal OH subset sorted by reference torque after "
            "selection and divided into ten nearly equal groups. Each point uses the mean "
            "reference and mean prediction of the same structures."
        ),
        "molecules": {},
    }
    molecules = ("ethanol",) if short else MOLECULES
    for mol in molecules:
        dataset = fit.Frames(data, mol, cutoff=1.8 if short else fit.CUTOFF)
        stats, directions, zero_torque = geometry(data, dataset)
        details = {"geometry": stats, "training_mean_energy_eV": dataset.mean,
                   "training_force_rms_eV_A": dataset.scale, "fits": {}}
        for name in (("e3_3", "mace2") if matched else MODELS):
            runs = []
            for seed in SEEDS:
                tag = f"{mol}_{name}_{seed}"
                report, record = replay(out, tag, dataset, directions, 600 if matched else fit.EPOCHS)
                runs.append(record)
                print(tag, record["selected_epoch"], record["selected_test"], flush=True)
            summary = aggregate(runs, "selected_test")
            if directions is not None:
                for key, count in [("OH", len(dataset.ids["test"])),
                                   ("terminal_OH", stats["terminal_OH_subset"])]:
                    label = f"{key}_torque_eV_rad"
                    summary[label].update({
                        "count": count, "reference_rms": zero_torque[label]["rmse"],
                        "predicted_rms": dispersion([x[f"predicted_{key}_rms_eV_rad"] for x in runs]),
                    })
            details["fits"][name] = {
                "architecture": report["architecture"], "parameters": report["parameters"],
                "selected_test": summary,
                **{part: aggregate(runs, part) for part in ("selected_train", "validation", "last_test")},
                "runs": runs,
            }
            if "terminal_OH_bins" in runs[0]:
                bins = []
                for seed_bin in zip(*(r["terminal_OH_bins"] for r in runs), strict=True):
                    if len({(r["count"], r["reference_eV_rad"]) for r in seed_bin}) != 1:
                        raise ValueError("Inconsistent reference grouping across seeds")
                    bins.append({
                        "count": seed_bin[0]["count"],
                        "reference_eV_rad": seed_bin[0]["reference_eV_rad"],
                        "prediction_eV_rad": dispersion([r["prediction_eV_rad"] for r in seed_bin]),
                    })
                details["fits"][name]["terminal_OH_bins"] = bins
            if "force_squared_error_fraction" in runs[0]:
                details["fits"][name]["force_squared_error_fraction"] = {
                    key: dispersion([r["force_squared_error_fraction"][key] for r in runs])
                    for key in runs[0]["force_squared_error_fraction"]
                }
            if "float64_derivative" in runs[0]:
                checks = [r["float64_derivative"] for r in runs]
                details["fits"][name]["float64_derivative"] = {
                    "count": checks[0]["count"], "angular_step_rad": checks[0]["angular_step_rad"],
                    "predicted_rms_eV_rad": dispersion([r["predicted_rms_eV_rad"] for r in checks]),
                    "max_abs_fd_error_eV_rad": max(r["max_abs_fd_error_eV_rad"] for r in checks),
                }
        details["training_mean_energy_zero_forces"] = compact(report["constant_test"])
        if zero_torque is not None:
            details["training_mean_energy_zero_forces"].update(zero_torque)
        result["molecules"][mol] = details
    for key in ("sizes", "training", "dtype", "channels", "cutoff_A", "bessel_functions",
                "unit_eV_per_kcal_mol", "numpy", "torch"):
        result[key] = report[key]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--short", type=Path, help="Directory for the 1.80 Å depth ablation")
    parser.add_argument("--matched", action="store_true", help="Score the 600-epoch, rank-two MACE comparison")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if args.matched:
        if args.short is not None:
            parser.error("The matched comparison uses the 5 Å graph")
        torch.set_num_threads(1)
    summary = summarize(args.data, args.out, matched=args.matched)
    if args.short is not None:
        summary["short_cutoff"] = summarize(args.data, args.short, short=True)
    (args.out / "rmd17.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
