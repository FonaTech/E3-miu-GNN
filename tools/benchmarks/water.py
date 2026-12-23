"""Fit fixed-ion dipole increments in periodic Neo Tiny water.

Ang Gao and Richard C. Remsing supplied the finite-field calculations under
CC BY 4.0 (https://zenodo.org/records/5521328). The fit uses matched pairs
in the Neo Tiny archive and the split assigned to each geometry there.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import ase
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/assets/scripts")]

import E3_miu_GNN as kernel
import measure_water_response as pairs


SEEDS = (7, 17, 27, 37)
EPOCHS, BATCH, RATE, MIN_RATE = 48, 10, 0.003, 0.00001
CONFIG = dict(num_channels=8, num_radial_basis=4, num_interactions=2,
              r_max=3.0, optics_poles=4, dtype="float64")
SPLITS = ("train", "val", "test")
CONTACT = 1.5
CONVERSION = kernel.ALPHA_VOLUME_TO_EV_PER_FIELD2


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Water:
    sample: np.ndarray
    group: np.ndarray
    split: np.ndarray
    cell: np.ndarray
    z: np.ndarray
    xyz: np.ndarray
    field: np.ndarray
    delta: np.ndarray
    translations: np.ndarray
    reduced: np.ndarray

    def rows(self, name):
        return np.flatnonzero(self.split == name)


def load_archive(path):
    cell, m0, m1, field = pairs.read_pairs(path)
    with h5py.File(path, "r") as h:
        meta, st = h["metadata"], h["structures"]
        group = meta["group_id"].asstr()[:]
        source = meta["source"].asstr()[:]
        rows = np.flatnonzero((source == pairs.APPLIED) &
                              np.isin(group, group[source == pairs.ZERO]))
        rows = rows[np.argsort(group[rows], kind="stable")]
        sample = meta["sample_id"].asstr()[:][rows]
        split = meta["split"].asstr()[:][rows]
        if len(np.unique(group[rows])) != len(rows) or set(split) != set(SPLITS):
            raise ValueError("Expected one field pair per geometry and three partitions")
        np.testing.assert_array_equal(cell, st["cell"][:][rows])
        np.testing.assert_array_equal(m1, h["labels/dipole"][:][rows])
        np.testing.assert_array_equal(field, h["labels/field"][:][rows, 2])
        ptr = st["atom_ptr"][:]
        if not np.all(ptr[rows + 1] - ptr[rows] == 192):
            raise ValueError("Each periodic cell should have 192 atoms")
        indices = ptr[rows, None] + np.arange(192)
        xyz = st["positions"][:][indices].astype(np.float64)
        z = st["atomic_numbers"][:][indices].astype(int)
        if not (np.all((z == 1).sum(1) == 128) and np.all((z == 8).sum(1) == 64)
                and h["masks/total_charge"][:][rows].all()
                and np.all(h["labels/total_charge"][:][rows] == 0)):
            raise ValueError("Each neutral cell must contain 128 H and 64 O")
    if not np.isfinite(xyz).all() or np.linalg.det(cell).min() <= 0:
        raise ValueError("Invalid water cell")
    fingerprints = {hashlib.sha256(s.tobytes() + x.tobytes() + c.tobytes()).digest()
                    for s, x, c in zip(z, xyz, cell, strict=True)}
    if len(fingerprints) != len(rows):
        raise ValueError("Repeated geometry across field pairs")

    inv = np.linalg.inv(cell)
    u0 = pairs.principal(np.einsum("bi,bij->bj", m0, inv))
    u1 = pairs.principal(np.einsum("bi,bij->bj", m1, inv))
    raw = u1 - u0
    reduced = pairs.principal(raw)
    delta = np.einsum("bi,bij->bj", reduced, cell)
    # Recompute after changing the representative of one endpoint in each cell.
    other = m1 - m0 + np.array([2., -1., 3.]) @ cell
    check = np.linalg.solve(cell.transpose(0, 2, 1), other[..., None])[..., 0]
    np.testing.assert_allclose(pairs.principal(check), reduced, atol=1e-13, rtol=0)
    return Water(sample, group[rows], split, cell, z, xyz, field, delta,
                 np.floor(raw + 0.5).astype(int), reduced)


def bond_design(z, xyz, cell):
    """Return the z columns of I, sum(w I) and sum(w [u u^T - I/3])."""
    # Every contact has all three reduced components below 1/2 in magnitude.
    if np.linalg.svd(cell, compute_uv=False).min() <= 2 * CONTACT:
        raise ValueError("The contact radius requires a larger periodic cell")
    dr = xyz[z == 1][:, None, :] - xyz[z == 8][None, :, :]
    dr = pairs.principal(dr @ np.linalg.inv(cell)) @ cell
    r = np.linalg.norm(dr, axis=-1)
    keep = r < CONTACT
    u = dr[keep] / r[keep, None]
    w = (1 - (r[keep] / CONTACT)**2)**3
    axis = np.array([0., 0., 1.])
    tensor = (w[:, None] * (u * u[:, 2:3] - axis / 3)).sum(axis=0)
    return np.stack([axis, w.sum() * axis, tensor], axis=-1)


def least_squares(x, y, delta=None):
    """Linear secant fit with one weight per geometry for vector Huber loss."""
    weights = np.ones(len(y))
    for _ in range(500):
        root = np.sqrt(weights)
        features = (x * root[:, None, None]).reshape(-1, x.shape[-1])
        labels = (y * root[:, None]).ravel()
        coef, _, rank, _ = np.linalg.lstsq(features, labels, rcond=None)
        if rank != x.shape[-1]:
            raise ValueError("Rank-deficient training design")
        if delta is None:
            return coef
        residual = np.linalg.norm(x @ coef - y, axis=1)
        updated = delta / np.maximum(residual, delta)
        if np.max(np.abs(updated - weights)) <= 1e-11:
            return coef
        weights = updated
    raise RuntimeError("Huber control did not converge")


def make_graphs(data, table):
    result = []
    for z, xyz, cell in zip(data.z, data.xyz, data.cell, strict=True):
        cfg = kernel.Configuration(atomic_numbers=z, positions=xyz, cell=cell,
                                   pbc=(True,) * 3, property_weights={},
                                   properties={"total_charge": 0., "field": np.zeros(3)})
        result.append(kernel.AtomicData.from_config(cfg, z_table=table, cutoff=CONFIG["r_max"]))
    return result


def batches(graphs, rows):
    for first in range(0, len(rows), BATCH):
        take = rows[first:first + BATCH]
        yield kernel._TGBatch.from_data_list([graphs[i] for i in take]), take


def static_tensor(model, batch):
    state = model.ground.core.forward_state(batch, model.edge_readout)
    return model.optical.static_alpha(state)


@torch.no_grad()
def predict(model, graphs, rows, check=False):
    model.eval()
    values = []
    for batch, _ in batches(graphs, rows):
        alpha = static_tensor(model, batch)
        if check:
            full = model(batch, training=False, compute_forces=False, compute_dipole=False,
                         compute_polarizability=False, compute_bec=False, compute_stress=False)
            torch.testing.assert_close(alpha, full["alpha_static"], rtol=1e-12, atol=1e-12)
        values.append(CONVERSION * alpha[:, :, 2].numpy())
    return np.concatenate(values)


def fit(seed, table, graphs, train, val, secants, val_fields, val_targets, delta):
    """Fit secants and select on the mean norm of validation dipole errors."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = kernel.MixedGranularityE3GNN(
        z_table=table, atomic_energies_1d=np.zeros(2),
        cfg=kernel.ModelConfig(**CONFIG)).double().cpu()
    model.set_active_sockets(("pes_core", "static_em"))
    opt = torch.optim.Adam(model.parameters(), lr=RATE)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_RATE)
    train_graphs = [graphs[i] for i in train]
    targets = torch.from_numpy(secants)
    history = []
    best, best_state = np.inf, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.
        for batch, local in batches(train_graphs, rng.permutation(len(train))):
            opt.zero_grad(set_to_none=True)
            estimated = CONVERSION * static_tensor(model, batch)[:, :, 2]
            residual = torch.linalg.vector_norm(estimated - targets[local], dim=1)
            loss = torch.nn.functional.huber_loss(residual, torch.zeros_like(residual), delta=delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            train_loss += loss.item() * len(local)
        decay.step()
        predicted = val_fields[:, None] * predict(model, graphs, val)
        score = float(np.linalg.norm(predicted - val_targets, axis=1).mean())
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation error")
        history.append([train_loss / len(train), score])
        if score < best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    restored = val_fields[:, None] * predict(model, graphs, val, check=True)
    np.testing.assert_allclose(np.linalg.norm(restored - val_targets, axis=1).mean(), best,
                               rtol=1e-12, atol=1e-12)
    record = dict(seed=seed, selected_epoch=int(np.argmin(np.array(history)[:, 1])) + 1,
                  validation_mean_norm=best, history=history)
    return model, record


def errors(reference, predicted):
    d = predicted - reference
    norm = np.linalg.norm(d, axis=1)
    return dict(mean_norm=float(norm.mean()), median_norm=float(np.median(norm)),
                rms_norm=float(np.sqrt(np.mean(norm**2))), component_mae=float(np.abs(d).mean()),
                axial_mae=float(np.abs(d[:, 2]).mean()),
                transverse_mean_norm=float(np.linalg.norm(d[:, :2], axis=1).mean()))


def restore(folder, record, table, graphs, data, val):
    """Recreate the selected model and check it against the validation pairs."""
    seed = record["seed"]
    state = torch.load(folder / f"water-static-{seed}.pt", map_location="cpu", weights_only=True)
    history = np.asarray(record["history"], dtype=float)
    if history.shape != (EPOCHS, 2) or not np.isfinite(history).all():
        raise ValueError(f"Invalid validation history for seed {seed}")
    epoch = int(history[:, 1].argmin()) + 1
    if (state["seed"] != seed or state["config"] != CONFIG or
            state["active_sockets"] != ("pes_core", "static_em") or
            state["epoch"] != epoch or record["selected_epoch"] != epoch):
        raise ValueError(f"Inconsistent checkpoint or validation selection for seed {seed}")
    model = kernel.MixedGranularityE3GNN(
        z_table=table, atomic_energies_1d=np.zeros(2),
        cfg=kernel.ModelConfig(**CONFIG)).double().cpu()
    model.set_active_sockets(state["active_sockets"])
    model.load_state_dict(state["state_dict"])
    prediction = data.field[val, None] * predict(model, graphs, val, check=True)
    score = np.linalg.norm(prediction - data.delta[val], axis=1).mean()
    np.testing.assert_allclose([record["validation_mean_norm"], history[epoch - 1, 1]],
                               score, rtol=1.e-10, atol=1.e-12)
    return model, record


def branch_statistics(data, train, test, design, y, center, predicted, delta):
    """Diagnose endpoint ambiguity and leverage without modifying any label."""
    import itertools
    lattice = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))
    # Every omitted image has a reduced coordinate of magnitude >= 1.5.
    # A singular-value bound certifies the two shortest images even for a skew cell.
    candidates = data.delta[:, None] + np.einsum("ni,gij->gnj", lattice, data.cell)
    lengths = np.linalg.norm(candidates, axis=-1)
    second = np.partition(lengths, 1, axis=1)[:, 1]
    if np.any(second >= 1.5*np.linalg.svd(data.cell, compute_uv=False)[:, -1]):
        raise ValueError("The cell requires a wider translation search")
    if np.any(lattice[lengths.argmin(1)]):
        raise ValueError("The principal branch is not the nearest endpoint for this archive")
    deviations = np.linalg.norm(y-center, axis=1)
    order = np.argsort(-deviations, kind="stable")
    best = []
    for j in order[:5]:
        i = train[j]
        alternatives = data.delta[i] + lattice @ data.cell[i]
        distances = np.linalg.norm(alternatives, axis=1)
        first, second = distances.argsort()[:2]
        assert not lattice[first].any()
        best.append(dict(sample=data.sample[i], group=data.group[i], field=float(data.field[i]),
                         reduced=data.reduced[i].tolist(), endpoint_wrap=data.translations[i].tolist(),
                         delta=data.delta[i].tolist(), cell_A=data.cell[i].tolist(),
                         nearest_eA=float(distances[first]), next_eA=float(distances[second]),
                         next_translation=lattice[second].tolist(),
                         center_weight=float(min(1., delta/deviations[j]))))
    leverage = {}
    for k in (0, 1, 3, 5):
        indices = order[k:]
        designs = design[train[indices]]
        control = {}
        for method, width in (("ols", None), ("huber", delta)):
            coeff = least_squares(designs, y[indices], width)
            control[method] = errors(data.delta[test], data.field[test, None]*(design[test] @ coeff))
        leverage[str(k)] = control
    shares = {}
    for name, pred in predicted.items():
        squares = ((data.delta[train]-pred[train])**2).sum(1)
        shares[name] = {str(k): float(squares[order[:k]].sum()/squares.sum()) for k in (1, 3, 5)}
    return dict(train_rank_by="Distance of secant from training median axial response",
                nearest_images=best, squared_error_fraction=shares, bond_omission_test=leverage,
                min_margin_to_half=float(.5-np.abs(data.reduced[train]).max()))


def evaluate(path, save_states=None, rescore=None):
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    data = load_archive(path)
    train, val, test = (data.rows(name) for name in SPLITS)
    y = data.delta[train] / data.field[train, None]
    center = np.array([0., 0., np.median(y[:, 2])])
    delta = float(np.median(np.linalg.norm(y - center, axis=1)))
    if delta <= 0:
        raise ValueError("Training secants require nonzero dispersion")
    design = np.stack([bond_design(*args) for args in
                       zip(data.z, data.xyz, data.cell, strict=True)])
    controls = {}
    for name, width in (("isotropic", 1), ("bond", 3)):
        for objective, radius in (("ols", None), ("huber", delta)):
            controls[name + "_" + objective] = least_squares(design[train, :, :width], y, radius)

    table = kernel.AtomicNumberTable([1, 8])
    graphs = make_graphs(data, table)
    runs = []
    if rescore:
        log, folder = rescore
        prior = json.loads(log.read_text(encoding="utf-8"))
        if (prior["data_sha256"] != sha256(path) or prior["config"] != CONFIG or
                [item["seed"] for item in prior["fits"]] != list(SEEDS)):
            raise ValueError("The water record does not match the data, model or seeds")
    for index, seed in enumerate(SEEDS):
        if rescore:
            model, record = restore(folder, prior["fits"][index], table, graphs, data, val)
        else:
            model, record = fit(seed, table, graphs, train, val, y,
                                data.field[val], data.delta[val], delta)
        runs.append((model, record))
        if save_states:
            save_states.mkdir(exist_ok=True, parents=True)
            torch.save(dict(config=CONFIG, seed=seed, epoch=record["selected_epoch"],
                            state_dict=model.state_dict(), active_sockets=("pes_core", "static_em")),
                       save_states / f"water-static-{seed}.pt")
        print(f"seed {seed}   epoch {record['selected_epoch']}   "
              f"validation {record['validation_mean_norm']:.8f} e Å", flush=True)

    # All four checkpoints are fixed before any model is scored on the test cells.
    predicted = {key: data.field[:, None] * (design[:, :, :len(v)] @ v)
                 for key, v in controls.items()}
    for model, record in runs:
        key = "static_em_" + str(record["seed"])
        predicted[key] = data.field[:, None] * predict(model, graphs, np.arange(len(data.field)), check=True)

    splits = {}
    for name in SPLITS:
        indices = data.rows(name)
        view = dict(groups=len(indices), fields={})
        view["group_sha256"] = hashlib.sha256(
            "\n".join(data.group[indices]).encode()).hexdigest()
        for field in (None, *pairs.FIELDS):
            use = indices if field is None else indices[np.isclose(data.field[indices], field)]
            metrics = {key: errors(data.delta[use], values[use]) for key, values in predicted.items()}
            for stat, fn in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1))):
                metrics["static_em_" + stat] = {
                    k: float(fn([metrics[f"static_em_{s}"][k] for s in SEEDS]))
                    for k in metrics["static_em_" + str(SEEDS[0])]}
            for key, fn in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1))):
                metrics["common_seeds_" + key] = {
                    k: float(fn([metrics[f"static_em_{s}"][k] for s in (7, 17, 27)]))
                    for k in metrics["static_em_7"]}
            view["fields"][str(field) if field else "pooled"] = dict(
                groups=len(use), principal_axial_wraps=int(np.count_nonzero(data.translations[use, 2])),
                max_abs_reduced_step=float(np.abs(data.reduced[use]).max()), errors=metrics)
        splits[name] = view
    return dict(
        source="Ang Gao and Richard C. Remsing, SCFNN, CC BY 4.0, https://zenodo.org/records/5521328",
        collection="Neo Tiny, https://huggingface.co/datasets/FonaTech/E3-miu-GNN",
        data_sha256=sha256(path), script_sha256=sha256(__file__), pairing_sha256=sha256(pairs.__file__),
        software=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                      numpy=np.__version__, ase=ase.__version__, h5py=h5py.__version__),
        units=dict(field="V/Å", increment="e Å", errors="e Å", secant="e Å²/V"),
        target="Principal reduced endpoint difference, remapped to Cartesian coordinates",
        input="Cell, species and positions at zero field, followed by multiplication by field",
        map="Static polarizability volume times conversion and axial field",
        conversion=CONVERSION, config=CONFIG, seeds=SEEDS, threads=2, device="cpu",
        optimization=dict(epochs=EPOCHS, batch=BATCH, optimizer="Adam", rate=RATE,
                          cosine_min_rate=MIN_RATE, gradient_norm_limit=1.,
                          loss="Huber on Euclidean secant residuals", delta=delta,
                          training_median_axial_secant=float(center[2]),
                          selection="Earliest minimum mean validation increment error norm",
                          history_columns=["online_training_mean_huber", "validation_mean_norm"]),
        controls=dict(contact_radius_A=CONTACT, basis=["I", "sum(w I)", "sum(w [u u^T - I/3])"],
                      coefficients={k: v.tolist() for k, v in controls.items()}),
        branch_diagnostics=branch_statistics(data, train, test, design, y, center, predicted, delta),
        fits=[record for _, record in runs], splits=splits,
        test_predictions=[dict(sample=data.sample[i], group=data.group[i], field=float(data.field[i]),
                               reference=data.delta[i].tolist(),
                               predictions={k: a[i].tolist() for k, a in predicted.items()})
                          for i in test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="neo_tiny_l1_l2_l3.h5")
    parser.add_argument("--out", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--save-states", type=Path, help="Directory for the selected states")
    choice.add_argument("--rescore", type=Path, nargs=2, metavar=("REPORT", "STATES"),
                        help="Recompute all predictions from the original report and selected states")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    if args.rescore and args.out.resolve() == args.rescore[0].resolve():
        parser.error("Choose a separate output for the recomputed water report")
    result = evaluate(args.archive, args.save_states, args.rescore)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
