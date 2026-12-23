"""Evaluate the two distributed potentials on identical Neo Tiny validation cells."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import ase
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from e3mu import E3MUCalculator, inspect_checkpoint

SOURCES = ("MPtrj-static-recovered", "MPtrj-v2022.9-magnetic")


def sha256(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def errors(rows):
    energy = np.array([e for e, _ in rows])
    force = np.concatenate([f for _, f in rows], axis=0)

    def reduce(z):
        return dict(mae=float(np.abs(z).mean()), rmse=float(np.mean(z*z)**.5),
                    bias=float(z.mean()), p95_abs=float(np.quantile(abs(z), .95)))
    return dict(cells=len(rows), atoms=len(force), force_components=force.size,
                energy_eV_per_atom=reduce(energy), force_eV_per_A=reduce(force))


def shell_crossing(calc):
    """Monitor the fourth shell of fcc Cu across the model cutoff."""
    rc = calc.model.cfg.r_max
    samples = []
    for offset in (-.001, .001, -.0001, .0001):
        length = rc / np.sqrt(2.) + offset
        atoms = bulk("Cu", "fcc", a=length, cubic=True)
        atoms.calc = calc
        neighbors = np.bincount(neighbor_list("i", atoms, rc))
        samples.append(dict(a_A=length, degree=int(neighbors[0]),
                            energy_eV_per_atom=atoms.get_potential_energy()/len(atoms)))
    return samples


def evaluate(archive):
    torch.set_num_threads(1)
    report = dict(data_sha256=sha256(archive), split="val", torch=str(torch.__version__),
                  threads=torch.get_num_threads(),
                  ase=ase.__version__, numpy=np.__version__, models={})
    with h5py.File(archive, "r") as h:
        group = h["metadata/group_id"].asstr()[:]
        source = h["metadata/source"].asstr()[:]
        split = h["metadata/split"].asstr()[:]
        labels = h["labels"]
        atoms = h["structures"]
        ptr = atoms["atom_ptr"][:]
        ids = np.where(np.isin(source, SOURCES) & (split == "val"))[0]
        if len(ids) == 0 or set(group[ids]) & set(group[split == "train"]):
            raise ValueError("Expected a group-separated MPtrj validation set")
        for key in ("energy", "forces"):
            if not h["masks/"+key][:][ids].all():
                raise ValueError(f"Unobserved {key} in evaluation rows")
        files = sorted((ROOT/"models").glob("base model *.pt"))
        if len(files) != 2:
            raise ValueError("Expected two public base checkpoints in models/")
        supported = [set(torch.load(p, map_location="cpu", weights_only=True)["z_table_zs"]) for p in files]
        common = set.intersection(*supported)
        z = atoms["atomic_numbers"][:]
        selected = [i for i in ids if set(z[ptr[i]:ptr[i+1]]) <= common]
        report.update(available=len(ids), supported=len(selected), groups=len(set(group[selected])),
                      index_sha256=hashlib.sha256(np.asarray(selected, dtype="<i8").tobytes()).hexdigest())
        for file in files:
            calc = E3MUCalculator(file, device="cpu", log=lambda _: None)
            if calc.model_mode != "ground_only":
                raise RuntimeError("The base checkpoint requires a ground-state calculation")
            by_source = {key: [] for key in SOURCES}
            high_force = []
            total_square = 0.0
            for i in selected:
                s = slice(ptr[i], ptr[i+1])
                cell = Atoms(numbers=z[s], positions=atoms["positions"][s],
                             cell=atoms["cell"][i], pbc=atoms["pbc"][i])
                cell.calc = calc
                reference = labels["forces"][s]
                f = cell.get_forces() - reference
                square = float(np.sum(f * f))
                total_square += square
                peak = float(np.max(np.abs(reference)))
                if peak > 10.0:
                    high_force.append(dict(sample=h["metadata/sample_id"].asstr()[i],
                                           max_abs_reference_eV_per_A=peak,
                                           residual_sq_eV2_per_A2=square))
                e = cell.get_potential_energy() - float(np.asarray(labels["energy"][i]).item())
                by_source[source[i]].append((e / len(cell), f))
            info = inspect_checkpoint(file)
            contract = info["model"]
            report["models"][file.name] = dict(
                parameters=contract["parameter_count"], elements=contract["chemical_symbols"],
                physics_revision=calc.model.cfg.physics_revision,
                shell_crossing=shell_crossing(calc),
                training_metadata=info["training_metadata"],
                sha256=sha256(file), mode=calc.model_mode, dtype=str(calc.dtype),
                high_force_cells=dict(
                    threshold_eV_per_A=10.0, cells=high_force,
                    total_residual_sq_eV2_per_A2=total_square,
                    fraction_of_squared_error=(
                        sum(r["residual_sq_eV2_per_A2"] for r in high_force) / total_square
                        if total_square > 0.0 else None)),
                pooled=errors(sum(by_source.values(), [])),
                by_source={key: errors(rows) for key, rows in by_source.items()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="neo_tiny_l1_l2_l3.h5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
