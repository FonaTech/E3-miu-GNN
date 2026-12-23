"""Conservative forces on the first published rMD17 partition, fitted from scratch."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch


FILES = {
    "index_train_01.csv": (62265793, "67f2c51e7c00bbc1f9fc5ba90863e5d526e6bca0d885bb68f9a1df4a5b7825cb"),
    "index_test_01.csv": (62265781, "65bfd73039f32a73586b84d799b96cea4fb4809a642611a7e8e8d94b9a5982f8"),
    "rmd17_ethanol.npz": (62265733, "0824d78c687b8ede25f7162c54c5c6434cfe37f9f859ee8f223c60379d7d5cf9"),
    "rmd17_malonaldehyde.npz": (62265736, "bf4b564f88015603bfbc4c21dc56f6ae28b33ac5b2a05f91cc90102a397034fe"),
}
EV_PER_KCAL_MOL = 4184 / (6.02214076e23 * 1.602176634e-19)
PARTITION_SEED = 1729
CUTOFF = 5.0
WIDTH = 32
RADIAL_BASIS = 8
BATCH_SIZE = 16
LR = 0.003
MIN_LR = 0.00003
EPOCHS = 180


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(directory, name, download):
    path = directory / name
    file_id, digest = FILES[name]
    if not path.is_file() and download:
        directory.mkdir(exist_ok=True, parents=True)
        with urlopen(f"https://ndownloader.figshare.com/files/{file_id}", timeout=180) as fp:
            blob = fp.read()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes from Figshare for {name}")
        with path.open("xb") as stream:
            stream.write(blob)
    if sha256(path) != digest:
        raise ValueError(f"Unexpected checksum for {name}")
    return path


def read_split(directory, download=False):
    train = inputs(directory, "index_train_01.csv", download)
    test = inputs(directory, "index_test_01.csv", download)
    pool = np.random.default_rng(PARTITION_SEED).permutation(np.loadtxt(train, dtype=np.int64))
    held = np.loadtxt(test, dtype=np.int64)
    rows = np.concatenate([pool, held])
    if pool.shape != (1000,) or held.shape != (1000,) or len(np.unique(rows)) != len(rows):
        raise ValueError("Split 01 must contain distinct training and test indices")
    return {"train": pool[:950], "val": pool[950:], "test": held}


class Frames:
    """The split preserves conformation indices in the published .npz archive."""

    def __init__(self, directory, molecule, download=False, cutoff=CUTOFF):
        self.cutoff = float(cutoff)
        self.ids = read_split(directory, download)
        self.name = f"rmd17_{molecule}.npz"
        data_file = inputs(directory, self.name, download)
        with np.load(data_file, allow_pickle=False) as arrays:
            numbers = arrays["nuclear_charges"]
            x = arrays["coords"]
            energy = arrays["energies"].astype(np.float64) * EV_PER_KCAL_MOL
            forces = arrays["forces"].astype(np.float64) * EV_PER_KCAL_MOL
            original = arrays["old_indices"]
        all_ids = np.concatenate(list(self.ids.values()))
        if (all_ids.min() < 0 or all_ids.max() >= len(x)
                or len(np.unique(original[all_ids])) != len(all_ids)):
            raise ValueError("The partition contains invalid or repeated trajectory frames")
        train = self.ids["train"]
        self.mean = float(energy[train].mean())
        self.scale = float(np.sqrt(np.square(forces[train]).mean()))
        self.x = torch.tensor(x, dtype=torch.float32)
        self.e = torch.tensor((energy - self.mean) / self.scale, dtype=torch.float32)
        self.f = torch.tensor(forces / self.scale, dtype=torch.float32)
        self.n = len(numbers)
        elements, types = np.unique(numbers, return_inverse=True)
        self.elements = elements.tolist()
        self.types = torch.tensor(types.reshape(-1), dtype=torch.long)
        self.one_hot = torch.nn.functional.one_hot(self.types).float()
        self.z = torch.tensor(numbers, dtype=torch.long)
        self.edges = torch.nonzero(~torch.eye(self.n, dtype=torch.bool)).T.contiguous()
        d = torch.linalg.vector_norm(
            self.x[train][:, self.edges[0]] - self.x[train][:, self.edges[1]], dim=-1
        )
        self.neighbors = float((d < self.cutoff).sum()) / (len(train) * self.n)

    def batch(self, idx):
        b = len(idx)
        n = self.n
        x = self.x[idx].reshape(-1, 3)
        edges = (self.edges[:, None, :] + n * torch.arange(b)[None, :, None]).reshape(2, -1)
        keep = torch.linalg.vector_norm(x[edges[0]] - x[edges[1]], dim=-1) < self.cutoff
        edges = edges[:, keep].contiguous()
        # Both directions are included for every bond, with no periodic images.
        graph = dict(
            positions=x, edge_index=edges, atom_types=self.types.repeat(b),
            atomic_numbers=self.z.repeat(b), node_attrs=self.one_hot.repeat(b, 1),
            shifts=x.new_zeros(edges.shape[1], 3), cell=torch.eye(3).repeat(b, 1, 1) * 100.,
            pbc=torch.zeros((b, 3), dtype=torch.bool), batch=torch.arange(b).repeat_interleave(n),
            ptr=torch.arange(b + 1) * n,
        )
        return graph, self.e[idx], self.f[idx].reshape(-1, 3)


def build(name, dataset, *, width=WIDTH):
    elements = dataset.elements
    offsets = np.zeros(len(elements))
    if name.startswith("e3"):
        import E3_miu_GNN as e3
        depth = int(name[-1])
        cfg = e3.ModelConfig(
            num_channels=width, num_radial_basis=RADIAL_BASIS, r_max=dataset.cutoff,
            num_interactions=depth, rbf_type="bessel", e3mu_use_parity=True,
            e3mu_use_l3=False, enable_continuous_chem=False, enable_film=False,
        )
        model = e3.UniversalL1Potential(e3.AtomicNumberTable(elements), cfg, offsets)
        return model, {"implementation": "UniversalL1Potential", "depth": depth,
                       "core": type(model.core).__name__, "cutoff_c2": cfg.cutoff_c2}
    from mace import modules
    from e3nn import o3
    hidden = f"{width}x0e + {width}x1o"
    if name == "mace2":
        hidden += f" + {width}x2e"
    settings = dict(
        r_max=dataset.cutoff, num_bessel=RADIAL_BASIS, num_polynomial_cutoff=5, max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
        num_interactions=2, num_elements=len(elements), hidden_irreps=o3.Irreps(hidden),
        MLP_irreps=o3.Irreps("16x0e"), atomic_energies=offsets, atomic_numbers=elements,
        avg_num_neighbors=dataset.neighbors, correlation=3, gate=torch.nn.functional.silu,
        radial_MLP=[64, 64, 64], radial_type="bessel",
    )
    return modules.MACE(**settings), {
        "implementation": "mace.modules.MACE", "depth": 2, "hidden": hidden, "max_ell": 2,
        "correlation": 3, "radial_mlp": [64, 64, 64], "average_neighbors": dataset.neighbors,
        "mace_torch": importlib.metadata.version("mace-torch"),
        "e3nn": importlib.metadata.version("e3nn"),
    }


def predict(model, name, batch, training):
    if name in ("mace", "mace2"):
        pred = model(batch, training=training, compute_force=True)
    else:
        pred = model(SimpleNamespace(**batch), forces=True, create_graph=training)
    return pred["energy"], pred["forces"]


def differences(model, name, dataset, ids, training):
    batch, e, f = dataset.batch(ids)
    energy, forces = predict(model, name, batch, training)
    return energy.reshape_as(e) - e, forces.reshape_as(f) - f


def objective(de, df):
    return de.square().mean() + df.square().mean()


def metrics(de, df, scale):
    result = {"loss": float(objective(de.double(), df.double()))}
    if not np.isfinite(result["loss"]):
        raise FloatingPointError("Nonfinite loss")
    for name, error in [("energy_eV", de), ("forces_eV_A", df)]:
        value = error.double() * scale
        result[name] = {
            "count": value.numel(), "mae": float(value.abs().mean()),
            "rmse": float(value.square().mean().sqrt()),
        }
    return result


def evaluate(model, name, dataset, part):
    model.eval()
    ids = dataset.ids[part]
    de, df = [], []
    for start in range(0, len(ids), BATCH_SIZE):
        a, b = differences(model, name, dataset, ids[start:start + BATCH_SIZE], False)
        de.append(a.detach())
        df.append(b.detach())
    return metrics(torch.cat(de), torch.cat(df), dataset.scale)


def fit(dataset, molecule, model_name, seed, out, epochs=EPOCHS):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    order = np.random.default_rng(seed)
    model, architecture = build(model_name, dataset)
    tag = f"{molecule}_{model_name}_{seed}"
    out.mkdir(exist_ok=True, parents=True)
    if (out / f"{tag}.json").exists():
        raise FileExistsError(f"Use another results directory for {tag}")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=MIN_LR)
    history = []
    best = None
    print(tag, sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    if epochs < 1:
        raise ValueError('At least one training epoch is required')
    for epoch in range(1, epochs + 1):
        ids = order.permutation(dataset.ids["train"])
        model.train()
        for start in range(0, len(ids), BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            de, df = differences(model, model_name, dataset, ids[start:start + BATCH_SIZE], True)
            loss = objective(de, df)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
        val = evaluate(model, model_name, dataset, "val")
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **val}
        history.append(record)
        if best is None or val["loss"] < best["loss"]:
            best = record
            selected = copy.deepcopy(model.state_dict())
        print(tag, epoch, f"val E {val['energy_eV']['mae']:.7g} F {val['forces_eV_A']['mae']:.7g}",
              f"best {best['epoch']}", flush=True)
        scheduler.step()
    torch.save(model.state_dict(), out / f"{tag}_last.pt")
    torch.save(selected, out / f"{tag}_best.pt")
    final = evaluate(model, model_name, dataset, "test")
    model.load_state_dict(selected)
    chosen = evaluate(model, model_name, dataset, "test")
    control = metrics(dataset.e[dataset.ids["test"]], dataset.f[dataset.ids["test"]], dataset.scale)
    report = {
        "molecule": molecule, "model": model_name, "seed": seed,
        "file_sha256": FILES[dataset.name][1], "mean_energy_eV": dataset.mean,
        "force_rms_eV_A": dataset.scale, "unit_eV_per_kcal_mol": EV_PER_KCAL_MOL,
        "cutoff_A": dataset.cutoff, "channels": WIDTH, "bessel_functions": RADIAL_BASIS,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "architecture": architecture, "training": {
            "epochs": epochs, "optimizer": "Adam AMSGrad", "schedule": "cosine by epoch",
            "initial_lr": LR, "minimum_lr": MIN_LR, "clip_norm": 10., "batch_size": BATCH_SIZE,
            "split_seed": PARTITION_SEED, "split": 1, "threads": torch.get_num_threads(),
        },
        "sizes": {k: len(v) for k, v in dataset.ids.items()},
        "numpy": np.__version__, "torch": str(torch.__version__), "dtype": "float32",
        "selected_validation": best, "last_validation": history[-1],
        "selected_test": chosen, "last_test": final, "constant_test": control,
    }
    if model_name.startswith("e3"):
        report["kernel_sha256"] = sha256(sys.modules["E3_miu_GNN"].__file__)
    for kind, payload in [("_history", history), ("_indices", {k: v.tolist() for k, v in dataset.ids.items()}),
                          ("", report)]:
        (out / f"{tag}{kind}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("test", tag, chosen, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cutoff", type=float, choices=[CUTOFF, 1.8], default=CUTOFF)
    parser.add_argument("--models", nargs="+", choices=["e3_2", "e3_3", "mace", "mace2"],
                        default=["e3_2", "e3_3", "mace"])
    parser.add_argument("--molecules", nargs="+", choices=["ethanol", "malonaldehyde"],
                        default=["ethanol", "malonaldehyde"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    for seed in args.seeds:
        for molecule in args.molecules:
            frames = Frames(args.data, molecule, args.download, args.cutoff)
            for name in args.models:
                fit(frames, molecule, name, seed, args.out, epochs=args.epochs)


if __name__ == "__main__":
    main()
