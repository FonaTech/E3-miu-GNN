"""Learn Born tensors of crystals with and without reference-site charge motion.

    python tools/benchmarks/born.py neo_tiny_l1_l2_l3.h5 --out build/born
    python tools/benchmarks/born.py neo_tiny_l1_l2_l3.h5 --out build/born --rescore

The 112 JARVIS-DFT structures keep their original archive split. The only
fit targets are the nine Cartesian Born charge components for each atom.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import E3_miu_GNN as k

SOURCE = "JARVIS-DFT-DFPT-v2025.09"
MODES = ("local", "site")
SEEDS = (7, 17, 27)
EPOCHS, BATCH, RATE, FLOOR, INTERVAL = 120, 8, .003, 1.e-5, 5
CONFIG = dict(r_max=4., num_channels=16, num_interactions=2, num_radial_basis=8,
              rbf_type="bessel", optics_poles=4, field_scale=1., dtype="float64")
# A fixed element basis keeps the feature map independent of split membership.
ELEMENTS = list(range(1, 93))
TABLE = k.AtomicNumberTable(ELEMENTS)
SPLITS = ("train", "val", "test")


def read(path):
    with h5py.File(path) as f:
        indices = np.flatnonzero(f["metadata/source"].asstr()[:] == SOURCE)
        names = f["metadata/sample_id"].asstr()[:][indices]
        groups = f["metadata/group_id"].asstr()[:][indices]
        split = f["metadata/split"].asstr()[:][indices]
        if (len(set(groups)) != len(indices) or not f["masks/bec"][:][indices].all()
                or not f["structures/pbc"][:][indices].all()
                or np.any(f["labels/field"][:][indices]) or np.any(f["labels/total_charge"][:][indices])):
            raise ValueError("Expected unique neutral crystals with zero field and complete tensors")
    rows = k.load_hdf5_configurations(str(path), selected_indices=indices)
    ids = {s: np.flatnonzero(split == s) for s in SPLITS}
    if [len(idx) for idx in ids.values()] != [92, 6, 14] or len(rows) != len(names):
        raise ValueError("Expected the 112 JARVIS crystals from Neo Tiny")
    for row, name in zip(rows, names):
        if row.properties["sample_id"] != name:
            raise RuntimeError("Structure order changed on import")
    return rows, ids, names


def graph(row, mode):
    props = dict(field=np.zeros(3), total_charge=0.)
    if mode == "site":
        # The origins stay fixed when the positions are differentiated.
        props["polarization_origins"] = np.linalg.solve(row.cell.T, row.positions.T).T
    inp = replace(row, properties=props, property_weights={})
    return k.AtomicData.from_config(inp, z_table=TABLE, cutoff=CONFIG["r_max"])


def isotropic(t):
    return np.trace(t, axis1=1, axis2=2)/3.


def element_fit(rows, y, ids):
    design = []
    for row in rows:
        x = np.eye(len(ELEMENTS))[np.asarray(row.atomic_numbers)-1]
        design.append(x - x.mean(0))
    train = ids["train"]
    coef, _, rank, _ = np.linalg.lstsq(
        np.vstack([design[i] for i in train]),
        isotropic(np.vstack([y[i] for i in train])), rcond=None)
    return [(x @ coef)[:, None, None]*np.eye(3) for x in design], int(rank)


def summary(errors):
    mean = isotropic(errors)
    deviator = errors-mean[:, None, None]*np.eye(3)
    return dict(mae=float(np.mean(np.abs(errors))), rmse=float(np.sqrt(np.mean(errors**2))),
                trace_over_3_mae=float(np.mean(np.abs(mean))),
                traceless_mae=float(np.mean(np.abs(deviator))),
                traceless_rmse=float(np.sqrt(np.mean(deviator**2))))


def evaluate(pred, target, ids, rows, known):
    def metrics(i):
        x = [pred[j] for j in i]
        y = [target[j] for j in i]
        delta = np.vstack(x)-np.vstack(y)
        out = summary(delta)
        out["cell_mae"] = float(np.mean([np.abs(a-b).mean() for a, b in zip(x, y)]))
        out["max_charge_sum"] = float(max(np.abs(a.sum(0)).max() for a in x))
        out["reference_max_charge_sum"] = float(max(np.abs(a.sum(0)).max() for a in y))
        return out
    report = {name: metrics(i) for name, i in ids.items()}
    for label, present in [("test_seen", True), ("test_novel", False)]:
        subset = [j for j in ids["test"] if set(rows[j].atomic_numbers).issubset(known) == present]
        if subset:
            report[label] = dict(count=len(subset), atoms=sum(len(pred[j]) for j in subset), **metrics(subset))
    return report


def new_model(seed):
    torch.manual_seed(seed)
    model = k.MixedGranularityE3GNN(z_table=TABLE, atomic_energies_1d=[0.]*len(ELEMENTS),
                                    cfg=k.ModelConfig(**CONFIG))
    model.set_active_sockets(["pes_core", "static_em"])
    return model


def forward(model, graphs, indices, train=False, field=None):
    b = k._TGBatch.from_data_list([graphs[j] for j in indices])
    if field is not None:
        b.field[:] = torch.as_tensor(field).reshape(1, 3)
    model.train(train)
    out = model(b, training=train, compute_dipole=True, compute_polarizability=False,
                compute_bec=field is None, compute_forces=field is not None,
                compute_stress=False, use_response_terms=True)
    return out["bec" if field is None else "forces"]


def predict(model, graphs, indices):
    values = []
    for start in range(0, len(indices), BATCH):
        idx = indices[start:start+BATCH]
        t = forward(model, graphs, idx).detach().numpy()
        values.extend(np.split(t, np.cumsum([graphs[j].num_nodes for j in idx[:-1]])))
    return values


def check(model, graphs, ids, pred, step=1.e-4):
    worst = 0.
    for start in range(0, len(ids), BATCH):
        idx = ids[start:start+BATCH]
        values = np.vstack([pred[j] for j in idx])
        for i, delta in enumerate(step*np.eye(3)):
            slope = (forward(model, graphs, idx, field=delta) -
                     forward(model, graphs, idx, field=-delta)).detach().numpy()/(2.*step)
            worst = max(worst, float(np.max(np.abs(values[:, i]-slope))))
    if not (worst < 2.e-8):
        raise ValueError(f"Force derivative disagrees with the Born tensor by {worst} e")
    return worst


def fit(model, graphs, ids, y, seed):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=RATE)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=FLOOR)
    best, best_state, history = float("inf"), None, []
    train, val = ids["train"], ids["val"]
    actual = np.vstack([y[i] for i in val])
    for epoch in range(1, EPOCHS+1):
        order = rng.permutation(train)
        for start in range(0, len(order), BATCH):
            idx = order[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            pred = forward(model, graphs, idx, True)
            ref = torch.from_numpy(np.vstack([y[i] for i in idx]))
            loss = k._born_tensor_loss(pred, ref, torch.ones(len(pred)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        anneal.step()
        if epoch % INTERVAL == 0:
            score = float(np.mean(np.abs(np.vstack(predict(model, graphs, val))-actual)))
            print(seed, "epoch", epoch, "validation", score, flush=True)
            history.append(dict(epoch=epoch, validation_mae=score))
            if score < best:
                best = score
                best_epoch = epoch
                best_state = {key: item.detach().clone() for key, item in model.state_dict().items()}
    model.load_state_dict(best_state)
    return dict(epoch=best_epoch, history=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("build/born"))
    p.add_argument("--rescore", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows, ids, names = read(args.archive)
    y = [np.asarray(x.properties["bec"], dtype=float) for x in rows]
    known = set(np.concatenate([rows[j].atomic_numbers for j in ids["train"]]))
    def metrics(pred):
        return evaluate(pred, y, ids, rows, known)
    constant, rank = element_fit(rows, y, ids)
    manifest = {name: dict(samples=names[i].tolist(), atoms=sum(len(y[j]) for j in i),
                           unseen_elements=sorted(map(int, set(np.concatenate(
                               [rows[j].atomic_numbers for j in i]))-known)))
                for name, i in ids.items()}
    results = dict(source=SOURCE, sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                   units="e", splits=manifest, element_rank=rank, element=metrics(constant),
                   zero=metrics([np.zeros_like(a) for a in y]), torch=torch.__version__, config=CONFIG,
                   protocol=dict(epochs=EPOCHS, batch=BATCH, learning_rate=RATE, final_rate=FLOOR,
                                 validation_every=INTERVAL, seeds=SEEDS, field_step=1.e-4), fits={})
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        graphs = [graph(x, mode) for x in rows]
        records = []
        for seed in SEEDS:
            path = args.out / f"{mode}-{seed}.pt"
            if args.rescore:
                items = torch.load(path, map_location="cpu", weights_only=True)
                record = items["extra"]["fit"]
                model = k.DualLayerFieldModel.load(str(path))
            else:
                if path.exists():
                    raise FileExistsError(f"Use --rescore or a new output directory for {path}")
                model = new_model(seed)
                record = fit(model, graphs, ids, y, seed)
                model.save(str(path), extra=dict(fit=record, training_mode="joint", seed=seed,
                                                 observable="bec", reference=mode))
            pred = predict(model, graphs, np.arange(len(rows)))
            fd = check(model, graphs, ids["test"], pred)
            records.append(dict(**record, seed=seed, max_force_derivative_error=fd, scores=metrics(pred)))
            print(mode, seed, "test", records[-1]["scores"]["test"], flush=True)
        stats = {}
        for subset in records[0]["scores"]:
            stats[subset] = {}
            for key in records[0]["scores"][subset]:
                values = [record["scores"][subset][key] for record in records]
                stats[subset][key] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
        results["fits"][mode] = dict(runs=records, stats=stats)
    with (args.out / "born.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
