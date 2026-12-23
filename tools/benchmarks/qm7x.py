"""Train molecular electric responses on the molecular partitions of Neo Tiny or Standard."""

import argparse
import copy
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
from urllib.request import urlopen

import h5py
import numpy as np
import torch

ARCHIVE = "neo_tiny_l1_l2_l3.h5"
REVISION = "d1390bb8f484a4d1dee6ff1d6a762813c1e8548d"
URL = f"https://huggingface.co/datasets/FonaTech/E3-miu-GNN/resolve/{REVISION}/canonical/{ARCHIVE}"
DIGEST = "5d3668abb3ce44780447e34d3d802b703c3d724b3f5e09272d05c5034a6ef7ec"
TIERS = {
    "tiny": (ARCHIVE, DIGEST),
    "standard": ("neo_mixed_l1_l2_l3.h5", "8770ee2c21d36fb6f6d6ab6406b855d266c02c0d198073055ec45146ff9f9ae9"),
}


def archive_url(tier):
    return URL.rsplit("/", 1)[0] + "/" + TIERS[tier][0]


TARGETS = ("charges", "dipole", "polarizability")
DIAGNOSTICS = ("qeq_stability_shift", "deq_stability_shift", "qeq_residual", "deq_residual")
CUTOFF = 5.
CHANNELS = 32
RADIAL = 8
DEPTH = 2
BATCH_SIZE = 16
EPOCHS = 180
LR = 0.003
MIN_LR = 0.00003
SEEDS = (7, 17, 27)
MODELS = ("e3", "mace")


@dataclass
class Sample:
    row: int
    group: str
    sample: str
    z: np.ndarray
    xyz: np.ndarray
    q: np.ndarray
    mu: np.ndarray
    alpha: np.ndarray


def archive(directory, download, tier="tiny"):
    filename, digest = TIERS[tier]
    url = archive_url(tier)
    path = directory / filename
    if not path.exists() and download:
        directory.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=600) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes from {url}")
        with path.open("xb") as stream:
            stream.write(blob)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def read_data(path, tier="tiny"):
    data = {"train": [], "val": [], "test": []}
    groups = {}
    samples = set()
    with h5py.File(path, "r") as f:
        units = json.loads(f.attrs["units_json"])
        if [units[k] for k in TARGETS] != ["e", "e*angstrom", "angstrom^3"]:
            raise ValueError("Unexpected QM7-X units")
        m, x, y = f["metadata"], f["structures"], f["labels"]
        ptr = x["atom_ptr"][:]
        ids = np.flatnonzero(m["source"].asstr()[:] == "QM7-X")
        for key in (*TARGETS, "field", "total_charge"):
            if not f["masks"][key][ids].all():
                raise ValueError(f"Missing {key} labels")
        if x["pbc"][ids].any() or y["field"][ids].any() or y["total_charge"][ids].any():
            raise ValueError("Expected neutral, isolated molecules at zero field")
        for i in ids:
            split = m["split"].asstr()[i]
            group, sample = m["group_id"].asstr()[i], m["sample_id"].asstr()[i]
            if groups.setdefault(group, split) != split or sample in samples:
                raise ValueError("Group leakage or repeated sample")
            samples.add(sample)
            atoms = slice(*ptr[i:i + 2])
            data[split].append(Sample(
                int(i), group, sample, x["atomic_numbers"][atoms].astype(int),
                x["positions"][atoms].astype(float), y["charges"][atoms].astype(float).reshape(-1),
                y["dipole"][i].astype(float), y["polarizability"][i].astype(float),
            ))
    counts = [(len(s), len({r.group for r in s})) for s in data.values()]
    expected = {"tiny": [(246, 145), (24, 15), (32, 17)], "standard": [(3320, 166), (320, 16), (420, 21)]}
    if counts != expected[tier]:
        raise ValueError("Unexpected QM7-X partition")
    return data


def targets(rows):
    return (torch.from_numpy(np.concatenate([r.q for r in rows])),
            torch.from_numpy(np.stack([r.mu for r in rows])),
            torch.from_numpy(np.stack([r.alpha for r in rows])))


def design(rows, elements):
    """Columns represent one charge and one isotropic response per element."""
    charge, dipole, counts = [], [], []
    for r in rows:
        onehot = (r.z[:, None] == np.asarray(elements)[None, :]).astype(float)
        if not np.all(onehot.sum(axis=1) == 1):
            raise ValueError("Element absent from the training structures")
        neutral = onehot - onehot.mean(axis=0)
        charge.append(neutral)
        dipole.append(r.xyz.T @ neutral)
        counts.append(onehot.sum(axis=0))
    return np.concatenate(charge), np.concatenate(dipole), np.stack(counts)


def fit_controls(rows):
    elements = np.unique(np.concatenate([r.z for r in rows])).tolist()
    cq, cm, ca = design(rows, elements)
    q, mu, alpha = [t.numpy() for t in targets(rows)]
    # Charge and dipole share one elemental coefficient vector. Least squares
    # gives both targets equal weight after normalization by their own RMS.
    x = np.vstack((cq / np.linalg.norm(q), cm / np.linalg.norm(mu)))
    y = np.concatenate((q / np.linalg.norm(q), mu.reshape(-1) / np.linalg.norm(mu)))
    theta = np.linalg.lstsq(x, y, rcond=1e-10)[0]
    iso = np.trace(alpha, axis1=1, axis2=2) / 3
    coeff = np.linalg.lstsq(ca, iso, rcond=1e-10)[0]
    residual = alpha - (ca @ coeff)[:, None, None] * np.eye(3)
    scales = [float(np.mean(t * t) ** .5) for t in (q, mu, residual)]
    return {"elements": elements, "charge": theta.tolist(), "alpha": coeff.tolist(),
            "scales": scales}


def elemental(rows, controls):
    cq, cm, ca = design(rows, controls["elements"])
    q = cq @ controls["charge"]
    mu = (cm @ controls["charge"]).reshape(-1, 3)
    alpha = (ca @ controls["alpha"])[:, None, None] * np.eye(3)
    return tuple(torch.from_numpy(t) for t in (q, mu, alpha))


def graphs(kernel, data, elements):
    result = {}
    z_table = kernel.AtomicNumberTable(elements)
    for rows in data.values():
        for r in rows:
            config = kernel.Configuration(
                atomic_numbers=r.z, positions=r.xyz, cell=np.eye(3) * 100., pbc=(False,) * 3,
                properties={"total_charge": 0., "field": np.zeros(3)}, property_weights={},
            )
            distances = np.linalg.norm(r.xyz[:, None] - r.xyz[None, :], axis=-1)
            edges = np.vstack(np.where((distances > 0.) & (distances < CUTOFF)))
            shifts = np.zeros((edges.shape[1], 3))
            result[r.row] = kernel.AtomicData.from_config(
                config, z_table=z_table, cutoff=CUTOFF, topology=(edges, shifts))
    return result


def build(kernel, name, elements, mean_neighbors):
    if name == "e3":
        cfg = kernel.ModelConfig(
            num_channels=CHANNELS, num_interactions=DEPTH, num_radial_basis=RADIAL, r_max=CUTOFF,
            rbf_type="bessel", dtype="float64", e3mu_use_parity=True, e3mu_use_l3=False,
            enable_qeq=True, enable_deq=True, enable_film=True, coupling_iterations=2,
            qeq_hardness_min=0.25, qeq_molecular_hardness_min=0., deq_permanent_interactions=True,
            enable_pme=False, enable_d4=False, enable_spin=False, film_zero_field=True,
            field_scale=1., polarizability_unit="angstrom3", response_phantom_gradient=False,
        )
        model = kernel.MixedGranularityE3GNN(
            z_table=kernel.AtomicNumberTable(elements), cfg=cfg, atomic_energies_1d=np.zeros(len(elements)))
        model.set_active_sockets(["pes_core", "electrostatics_qeq"])
        return model, {
            "class": type(model).__name__, "active_sockets": sorted(model.active_sockets),
            "qeq": True, "deq": True, "film_iterations": cfg.coupling_iterations,
            "film_zero_field": cfg.film_zero_field, "qeq_smearing": cfg.qeq_smearing,
            "hardness_min_eV": cfg.qeq_hardness_min,
            "molecular_hardness_setting_eV": cfg.qeq_molecular_hardness_min,
            "deq_permanent_interactions": cfg.deq_permanent_interactions,
            "stability_floor_eV": cfg.qeq_stability_floor,
        }

    from mace import modules
    from mace.modules.models import AtomicDielectricMACE
    from e3nn import o3
    hidden = " + ".join(f"{CHANNELS}x{ir}" for ir in ("0e", "1o", "2e"))
    readout = "16x0e + 16x1o + 16x2e"
    model = AtomicDielectricMACE(
        r_max=CUTOFF, num_bessel=RADIAL, num_polynomial_cutoff=5, max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
        num_interactions=DEPTH, num_elements=len(elements), hidden_irreps=o3.Irreps(hidden),
        MLP_irreps=o3.Irreps(readout), atomic_energies=None, atomic_numbers=elements,
        avg_num_neighbors=mean_neighbors, correlation=3, gate=torch.nn.functional.silu,
        radial_MLP=[64, 64, 64], radial_type="bessel", use_polarizability=True,
    )
    return model, {
        "class": type(model).__name__, "hidden": hidden, "readout": readout,
        "correlation": 3, "max_ell": 2, "radial_MLP": [64, 64, 64],
        "average_neighbors": mean_neighbors, "mace_torch": importlib.metadata.version("mace-torch"),
        "e3nn": importlib.metadata.version("e3nn"),
    }


def predict(kernel, model, name, rows, inputs, elements, training=False):
    batch = kernel._TGBatch.from_data_list([inputs[r.row] for r in rows])
    if name == "e3":
        result = model(
            batch, training=training, compute_forces=False, compute_stress=False,
            compute_bec=False, compute_piezoelectric=False, compute_effective_field=False,
            compute_dipole=True, compute_polarizability=True, use_response_terms=True,
        )
    else:
        features = torch.nn.functional.one_hot(batch.atom_types, num_classes=len(elements)).double()
        result = model(dict(positions=batch.positions, node_attrs=features, batch=batch.batch,
                            edge_index=batch.edge_index, shifts=batch.shifts, ptr=batch.ptr,
                            total_charge=batch.total_charge.reshape(-1)), training=training)
    output = result["charges"].reshape(-1), result["dipole"], result["polarizability"]
    return output, {k: result[k].detach() for k in DIAGNOSTICS if k in result}


def objective(predictions, ref, scales):
    if any(p.shape != t.shape for p, t in zip(predictions, ref)):
        raise ValueError("Unexpected response shape")
    return sum(((p - t) / s).square().mean() for p, t, s in zip(predictions, ref, scales))


def error(value):
    return {"count": value.numel(), "mae": float(value.abs().mean()),
            "rmse": float(value.square().mean().sqrt())}


def scores(rows, predictions, scales, diagnostics=None):
    ref = targets(rows)
    score = float(objective(predictions, ref, scales))
    if not np.isfinite(score):
        raise FloatingPointError("Nonfinite loss")
    dq, dmu, dalpha = (p - t for p, t in zip(predictions, ref))
    diso = dalpha.diagonal(dim1=1, dim2=2).mean(dim=1)
    daniso = dalpha - torch.eye(3) * diso[:, None, None]
    q = predictions[0].split([len(r.z) for r in rows])
    result = {
        "loss": score, "charge_e": error(dq), "dipole_eA": error(dmu),
        "alpha_A3": error(dalpha), "isotropic_A3": error(diso), "traceless_A3": error(daniso),
        "max_net_charge_e": max(abs(float(v.sum())) for v in q),
    }
    for k, v in (diagnostics or {}).items():
        result[k] = {"mean_abs": float(v.abs().mean()), "max_abs": float(v.abs().max()),
                     "nonzero": int(torch.count_nonzero(v))}
    return result


def evaluate(kernel, model, name, rows, inputs, controls):
    model.eval()
    parts, residuals = [], {}
    for start in range(0, len(rows), BATCH_SIZE):
        pred, diag = predict(kernel, model, name, rows[start:start + BATCH_SIZE], inputs,
                             controls["elements"])
        parts.append(tuple(t.detach() for t in pred))
        for k, v in diag.items():
            residuals.setdefault(k, []).append(v.reshape(-1))
    full = tuple(torch.cat(items) for items in zip(*parts))
    return scores(rows, full, controls["scales"], {k: torch.cat(v) for k, v in residuals.items()})


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit(kernel, data, inputs, controls, name, seed, out, epochs=EPOCHS, *, tier="tiny"):
    tag = f"qm7x_{name}_{seed}"
    out.mkdir(exist_ok=True, parents=True)
    if (out / f"{tag}.json").exists():
        raise FileExistsError(f"Use a fresh output directory for {tag}")
    order = np.random.default_rng(seed)
    train = data["train"]
    neighbors = sum(inputs[r.row].edge_index.shape[1] for r in train) / sum(len(r.z) for r in train)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model, architecture = build(kernel, name, controls["elements"], neighbors)
    print(tag, architecture, flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, amsgrad=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=MIN_LR)
    history = []
    best = None
    if epochs < 1:
        raise ValueError('At least one training epoch is required')
    for epoch in range(1, epochs + 1):
        model.train()
        ids = order.permutation(len(train))
        for start in range(0, len(train), BATCH_SIZE):
            rows = [train[i] for i in ids[start:start + BATCH_SIZE]]
            optimizer.zero_grad(set_to_none=True)
            pred, _ = predict(kernel, model, name, rows, inputs, controls["elements"], True)
            loss = objective(pred, targets(rows), controls["scales"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
        val = evaluate(kernel, model, name, data["val"], inputs, controls)
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **val}
        if best is None or val["loss"] < best["loss"]:
            selected = copy.deepcopy(model.state_dict())
            best = record
        history.append(record)
        print(tag, epoch, f"val {val['loss']:.6g}", "best", best["epoch"],
              *(f"{v} {val[v]['mae']:.5g}" for v in ("charge_e", "dipole_eA", "alpha_A3")),
              flush=True)
        schedule.step()

    test = data["test"]
    torch.save(model.state_dict(), out / f"{tag}_last.pt")
    torch.save(selected, out / f"{tag}_best.pt")
    final = evaluate(kernel, model, name, test, inputs, controls)
    model.load_state_dict(selected)
    chosen = evaluate(kernel, model, name, test, inputs, controls)
    zero = tuple(torch.zeros_like(t) for t in targets(test))
    counts = {k: {"samples": len(v), "groups": len({r.group for r in v}),
                  "atoms": sum(len(r.z) for r in v)} for k, v in data.items()}
    metadata = {
        "dataset": f"QM7-X in Neo {tier.title()}", "source": archive_url(tier), "file_sha256": TIERS[tier][1], "sizes": counts,
        "model": name, "architecture": architecture, "seed": seed, "controls": controls,
        "parameters_in_optimizer_state": sum(p.numel() for p in optimizer.state),
        "cutoff_A": CUTOFF, "channels": CHANNELS, "depth": DEPTH, "bessel_functions": RADIAL,
        "training": {
            "optimizer": "Adam AMSGrad", "schedule": "cosine by epoch", "initial_lr": LR,
            "minimum_lr": MIN_LR, "clip_norm": 10., "batch_size": BATCH_SIZE, "epochs": epochs,
            "threads": torch.get_num_threads(),
        },
        "dtype": "float64", "numpy": np.__version__, "torch": str(torch.__version__),
        "h5py": h5py.__version__, "kernel_sha256": hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
        "selected_validation": best, "last_validation": history[-1],
        "selected_test": chosen, "last_test": final,
        "zero_test": scores(test, zero, controls["scales"]),
        "elemental_test": scores(test, elemental(test, controls), controls["scales"]),
    }
    write(out / f"{tag}_history.json", history)
    write(out / f"{tag}_indices.json", {k: [r.row for r in v] for k, v in data.items()})
    write(out / f"{tag}.json", metadata)
    print(tag, chosen, flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tier", choices=TIERS, default="tiny")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import E3_miu_GNN as engine

    dataset = read_data(archive(args.data, args.download, args.tier), args.tier)
    baseline = fit_controls(dataset["train"])
    batches = graphs(engine, dataset, baseline["elements"])
    for seed_value in args.seeds:
        for model_name in args.models:
            fit(engine, dataset, batches, baseline, model_name, seed_value, args.out, tier=args.tier)
