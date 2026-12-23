"""Force and spin-torque prediction on five public blocks of noncollinear NiO.

python tools/benchmarks/nio.py --download --data data/nio --out results/nio
python tools/benchmarks/nio.py --data data/nio --out results/nio --rescore

The source coordinates describe 32 ions plus 16 markers of spin direction.
The last 16 labels in force.raw are magnetic forces per Bohr magneton.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import torch
from ase.neighborlist import primitive_neighbor_list

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import E3_miu_GNN as kernel
from Datasets_Preparation import rebuild_deepspin_hdf5

SOURCE = "yangtengleo/DeepSPIN"
REV = "526ade353906f21cf4d8cb32db3d53ce83e1ed53"
CHECKSUMS = {
    "box.raw": "e507e7253a8e14622afcdbd9f6c1293e3bf5a04fb40ab519ea84a9c17fa8ad56",
    "coord.raw": "32230767942975d6dad5d0a8d37e8d16ba037f5e6eb1dba73cb4cf644e826511",
    "energy.raw": "e414032a1728d1622124da8f8089114c8a502d7b72f45d3255cf2fea79867f5c",
    "force.raw": "b8da34e5308890715dff5e4e8c2bae9a99a42869b64cf18d9923f56441ff358d",
    "type.raw": "99390d3c1b3b059ff4dca674b48c43cb5885654f7838154600690a53ab909220",
}
TRAIN, VALID, TEST = np.arange(60), np.arange(60, 80), np.arange(80, 100)
SPECIES = kernel.AtomicNumberTable([8, 28])
KEYS = ("energy_eV_per_cell", "force_eV_per_A", "torque_eV_per_rad")
CUTOFF, WIDTH, RADIAL = 5.6, 16, 12
LR, BATCH, EPOCHS = 0.004, 6, 180


def dataset(folder, output, download):
    folder.mkdir(exist_ok=True, parents=True)
    tree = None
    for name, checksum in CHECKSUMS.items():
        path = folder / name
        if not path.exists() and download:
            api = f"https://api.github.com/repos/{SOURCE}/git"
            if tree is None:
                with urlopen(f"{api}/trees/{REV}?recursive=1", timeout=60) as stream:
                    tree = {v["path"]: v["sha"] for v in json.load(stream)["tree"]}
            blob = tree["example/NiO/raw/" + name]
            with urlopen(f"{api}/blobs/{blob}", timeout=60) as stream:
                raw = base64.b64decode(json.load(stream)["content"])
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f"Unexpected contents for {name}")
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Check {path} against {REV}")
    path = output / "nio.h5"
    rebuild_deepspin_hdf5(str(folder), str(path), overwrite=True)
    rows = list(kernel.iter_hdf5_configurations(path))
    if len(rows) != 100 or len({row.positions.tobytes() for row in rows}) != 100:
        raise ValueError("Expected five distinct blocks of 20 snapshots")
    records = [row.properties for row in rows]
    profiles = []
    for ions in rows:
        u, v, length = primitive_neighbor_list("ijd", ions.pbc, ions.cell, ions.positions, CUTOFF)
        # The pair type and distance multisets are invariant to relabeling and rotation.
        profiles.append(tuple(np.sort(np.round(length[u//16 + v//16 == k], 6)).tobytes()
                              for k in range(3)))
    if len(set(profiles)) != len(profiles):
        raise ValueError("A pair-distance fingerprint occurs in multiple snapshots")
    s = np.asarray([p["spins"][:16] for p in records])
    h = np.asarray([p["effective_field"][:16] for p in records])
    np.testing.assert_allclose(h, 1.2737 * np.loadtxt(folder / "force.raw").reshape(100, 48, 3)[:, 32:])
    ref = np.column_stack(([p["energy"] for p in records],
                           np.asarray([p["forces"] for p in records]).reshape(100, -1),
                           np.cross(s, h).reshape(100, -1)))
    return rows, torch.from_numpy(ref)


def scales(reference):
    y = reference[TRAIN]
    return torch.stack([y[:, 0].std(correction=0), y[:, 1:97].square().mean().sqrt(),
                        y[:, 97:].square().mean().sqrt()])


def errors(delta):
    parts = (delta[:, :1], delta[:, 1:97], delta[:, 97:])
    return {key: {"mae": float(x.abs().mean()), "rmse": float(x.square().mean().sqrt())}
            for key, x in zip(KEYS, parts)}


def loss(delta, units, centered=False):
    e = delta[:, 0]
    if centered:
        e = e - e.mean()
    return ((e / units[0]).square().mean() +
            (delta[:, 1:97] / units[1]).square().mean() +
            (delta[:, 97:] / units[2]).square().mean())


def model(seed, coupled=False):
    torch.manual_seed(seed)
    cfg = kernel.ModelConfig(r_max=CUTOFF, spin_cutoff=CUTOFF, num_channels=WIDTH,
                             num_interactions=2, num_radial_basis=RADIAL,
                             rbf_type="bessel", dtype="float64", enable_spin=True,
                             enable_qeq=coupled, enable_pme=coupled, enable_film=coupled)
    return kernel.MixedGranularityE3GNN(z_table=SPECIES, atomic_energies_1d=[0., 0.], cfg=cfg)


def graphs(rows):
    return [kernel.AtomicData.from_config(x, z_table=SPECIES, cutoff=CUTOFF) for x in rows]


def evaluate(net, entries, ids, spin, training=False, *, record=None):
    net.train(training)
    results = []
    for offset in range(0, len(ids), BATCH):
        block = ids[offset:offset+BATCH]
        g = kernel._TGBatch.from_data_list([entries[i] for i in block])
        out = net(g, training=training, use_response_terms=spin, compute_forces=True,
                  compute_dipole=False, compute_polarizability=False, compute_effective_field=spin)
        if record is not None:
            for key in ("energy_qeq", "energy_pme", "energy_spin", "qeq_stability_shift", "charges"):
                record.setdefault(key, []).append(out[key].detach().reshape(len(block), -1))
        s = g.spins.reshape(-1, 32, 3)[:, :16]
        tau = torch.cross(s, out["effective_field"].reshape(-1, 32, 3)[:, :16], dim=2) if spin else torch.zeros_like(s)
        result = torch.cat([z.reshape(len(block), -1) for z in (out["energy"], out["forces"], tau)], dim=1)
        results.append(result if training else result.detach())
    return torch.cat(results)



def pair_basis(frame):
    """Energy, force and torque columns for a harmonic solid with isotropic exchange."""
    i, j, d, dr = primitive_neighbor_list("ijdD", frame.pbc, frame.cell, frame.positions, CUTOFF)
    e = np.zeros(25)
    forces = np.zeros((32, 3, len(e)))
    torque = np.zeros((16, 3, len(e)))
    e[0] = 1.
    # Nine shells through 5.6 Å. Nominal rocksalt bond lengths label
    # shells across all snapshots. Their exact origin drops out of the fit.
    shell = np.rint((d/2.09)**2).astype(int)
    direction = dr / d[:, None]
    s = frame.properties["spins"]
    col = 1
    for species, indices in ((0, (2, 4, 6)), (1, (1, 3, 5)), (2, (2, 4, 6))):
        for index in indices:
            keep = (i // 16 + j // 16 == species) & (shell == index)
            a, b = i[keep], j[keep]
            delta = d[keep] - 2.09 * np.sqrt(index)
            unit = direction[keep]
            if not len(a):
                raise ValueError("Empty neighbor shell")
            for w, slope in ((delta, np.ones_like(delta)), (.5*delta**2, delta)):
                e[col] = .5*w.sum()
                np.add.at(forces[:, :, col], a, unit*slope[:, None])
                col += 1
            if species == 0:
                dots = (s[a] * s[b]).sum(axis=1)
                cross = np.cross(s[a], s[b])
                for w, slope in ((np.ones_like(delta), np.zeros_like(delta)), (delta, np.ones_like(delta))):
                    e[col] = -.5 * w @ dots
                    np.add.at(forces[:, :, col], a, -unit*(dots*slope)[:, None])
                    np.add.at(torque[:, :, col], a, cross*w[:, None])
                    col += 1
    assert col == len(e)
    return np.vstack([e, forces.reshape(96, -1), torque.reshape(48, -1)])


def site_errors(delta):
    """Force errors refer to the independent Cartesian components of each species."""
    return {element: float(delta[:, section].abs().mean()) for element, section in
            (("Ni", slice(1, 49)), ("O", slice(49, 97)))}


def verify_shell_derivatives(frame, step=1.e-5):
    """Differentiate all 25 basis functions on one held-out cell along fixed projections."""
    a = np.arange(96).reshape(32, 3)
    shift = np.cos(a + .7)
    shift /= np.linalg.norm(shift)
    axes = np.sin(a[:16] + .5)
    axes /= np.linalg.norm(axes, axis=1)[:, None]

    def displace(h):
        return pair_basis(replace(frame, positions=frame.positions+h*shift))[0]

    def rotate(h):
        s = frame.properties["spins"].copy()
        cross = np.cross(axes, s[:16])
        s[:16] += np.sin(h)*cross + (1.-np.cos(h))*np.cross(axes, cross)
        return pair_basis(replace(frame, properties=dict(frame.properties, spins=s)))[0]

    base = pair_basis(frame)
    errors = {}
    for fn, gradient, name in (
        (displace, shift.ravel() @ base[1:97], "force"),
        (rotate, axes.ravel() @ base[97:], "torque"),
    ):
        numerical = (fn(-step)-fn(step))/(2*step)
        np.testing.assert_allclose(gradient, numerical, rtol=1.e-7, atol=2.e-8)
        errors[name] = float(np.max(np.abs(gradient-numerical)))
    return {"index": int(TEST[0]), "step": step, "max_column_error_native_units": errors}


def reference_models(rows, y):
    design = np.stack([pair_basis(row) for row in rows])
    weights = 1./np.repeat(scales(y).numpy()*np.sqrt([1., 96., 48.]), [1, 96, 48])
    x = (design[TRAIN]*weights[None, :, None]).reshape(-1, design.shape[2])
    rhs = (y[TRAIN].numpy()*weights).ravel()
    coefficients, _, rank, _ = np.linalg.lstsq(x, rhs, rcond=1.e-10)
    delta = torch.from_numpy(design @ coefficients) - y
    control = torch.zeros_like(y)
    control[:, 0] = y[TRAIN, 0].mean()
    return {"constant": errors((control-y)[TEST]),
            "shell": {"rank": int(rank), "test": errors(delta[TEST]),
                      "species_force_mae_eV_per_A": site_errors(delta[TEST]),
                      "derivative_check": verify_shell_derivatives(rows[TEST[0]])}}


def coupling_diagnostics(net, items, prediction, record):
    """Probe the selected fit at fixed parameters, with no new offset or selection."""
    data = {k: torch.cat(v) for k, v in record.items()}
    charge = data["charges"]
    controls = {}
    layers = net.ground.core.film_layers
    saved = [layer.weight.detach().clone() for layer in layers]
    if not saved or any(w.shape[1] != 4 for w in saved):
        raise RuntimeError("Expected electric and magnetic FiLM input pairs")
    try:
        for label, columns in (("electric", slice(0, 2)), ("spin", slice(2, 4))):
            with torch.no_grad():
                for layer, w in zip(layers, saved):
                    layer.weight.copy_(w)
                    layer.weight[:, columns].zero_()
            shifted = evaluate(net, items, TEST, True)
            controls[label] = errors(shifted - prediction)
    finally:
        with torch.no_grad():
            for layer, w in zip(layers, saved):
                layer.weight.copy_(w)
    return dict(rms_site_charge_e=charge.square().mean().sqrt().item(),
                max_abs_net_charge_e=charge.sum(1).abs().max().item(),
                maximum_shift_eV_per_e2=data["qeq_stability_shift"].max().item(),
                spin_energy_sd_eV=data["energy_spin"].std(correction=0).item(),
                charge_energy_sd_eV=(data["energy_qeq"]+data["energy_pme"]).std(correction=0).item(),
                change_on_zeroing_film_columns=controls)


def fit(path, seed, spin, items, y, rescore, *, coupled=False):
    net = model(seed, coupled)
    label = "coupled" if coupled else ("spin" if spin else "geometry")
    target = path/f"{label}-{seed}.pt"
    scales_train = scales(y)
    if not rescore:
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.default_rng(seed)
        best = float("inf")
        for epoch in range(1, EPOCHS+1):
            order = rng.permutation(TRAIN)
            for start in range(0, len(order), BATCH):
                ids = order[start:start+BATCH]
                opt.zero_grad(set_to_none=True)
                delta = evaluate(net, items, ids, spin, True) - y[ids]
                objective = loss(delta, scales_train, centered=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            schedule.step()
            if epoch % 5:
                continue
            # Every validation score uses an offset learned on the training set.
            gauge = float((y[TRAIN, 0]-evaluate(net, items, TRAIN, spin)[:, 0]).mean())
            delta = evaluate(net, items, VALID, spin) - y[VALID]
            delta[:, 0] += gauge
            score = float(loss(delta, scales_train))
            print(f"{label} {seed} {epoch:3d} {score:.8f}", flush=True)
            if score < best:
                best = score
                torch.save(dict(epoch=epoch, state=net.state_dict(), offset=gauge, score=score), target)
    result = torch.load(target, weights_only=True, map_location="cpu")
    net.load_state_dict(result.pop("state"), strict=True)
    for tag, subset in (("train", TRAIN), ("validation", VALID), ("test", TEST)):
        record = {} if coupled and tag == "test" else None
        prediction = evaluate(net, items, subset, spin, record=record)
        if record is not None:
            result["coupling"] = coupling_diagnostics(net, items, prediction, record)
        residual = prediction - y[subset]
        residual[:, 0] += result["offset"]
        result[tag] = errors(residual)
        if tag == "test":
            result["species_force_mae_eV_per_A"] = site_errors(residual)
        if tag == "validation":
            np.testing.assert_allclose(loss(residual, scales_train).item(), result["score"], rtol=1.e-7)
    return dict(model=label, seed=seed, **result)


def statistics(runs):
    result = {}
    for model_name in sorted({row["model"] for row in runs}):
        sample = [row["test"] for row in runs if row["model"] == model_name]
        result[model_name] = {}
        for key in KEYS:
            result[model_name][key] = {}
            for statistic in ("mae", "rmse"):
                x = np.array([v[key][statistic] for v in sample])
                result[model_name][key][statistic] = {"mean": float(x.mean()),
                    "sd": float(x.std(ddof=1)) if len(x)>1 else None}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coupled", action="store_true", help="Fit the joint periodic charge, spin and FiLM model")
    p.add_argument("--download", action="store_true")
    p.add_argument("--data", type=Path, default=Path("data/nio"))
    p.add_argument("--out", type=Path, default=Path("results/nio"))
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    args = p.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    rows, ref = dataset(args.data, args.out, args.download)
    items = graphs(rows)
    record = dict(source=f"https://github.com/{SOURCE}/tree/{REV}/example/NiO",
                  sha256=CHECKSUMS, split={"train": TRAIN.tolist(), "validation": VALID.tolist(),
                                           "test": TEST.tolist()},
                  torch=str(torch.__version__), numpy=np.__version__, threads=args.threads,
                  training_scales=dict(zip(KEYS, scales(ref).tolist())),
                  model=dict(cutoff_A=CUTOFF, channels=WIDTH, bessel=RADIAL, interactions=2,
                             learning_rate=LR, batch=BATCH, epochs=EPOCHS, dtype="float64"),
                  controls=reference_models(rows, ref))
    runs = [fit(args.out, seed, spin, items, ref, args.rescore, coupled=args.coupled)
            for seed in args.seeds for spin in ((True,) if args.coupled else (True, False))]
    if args.coupled:
        record["model"].update(enable_film=True, enable_qeq=True, enable_pme=True, enable_spin=True,
                               qeq_gaussian_pme=True, parameters=sum(p.numel() for p in model(7, True).parameters()))
    record.update(runs=runs, test=statistics(runs))
    (args.out/("nio-coupled.json" if args.coupled else "nio.json")).write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
