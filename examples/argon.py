"""Generate a tetrahedral argon dataset and run a reproducible force fit.

    python examples/argon.py
    python examples/argon.py --fit --controls --response

The second command also creates the paired format/schedule controls and the
masked response example. All output goes under the requested run directory.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Datasets_Preparation import extxyz_to_hdf5, iter_hdf5_configurations, write_hdf5_dataset

COMMON = "--device cpu --cpu-threads 1 --batch-size 4 --seed 7 --ema-decay 0.9 --interactions 2 --no-sevennet --no-epoch-plots"
RADIAL = "--channels 16 --radial-basis 12 --rbf-type bessel --lr-scheduler cosine"
FORCES = "--w-energy 1 --w-forces 100 --force-loss mse"
ELECTRIC = "--enable-qeq --w-charges 1 --w-dipole 1 --validation-task-scope supervised --no-epoch-artifacts"


def write_clusters(path):
    rng = np.random.default_rng(7)
    sites = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]) * 2.7
    rows = []
    for i in range(12):
        atoms = Atoms("Ar4", positions=sites + rng.normal(0, 0.09, sites.shape))
        atoms.info["group_id"] = f"cluster-{i}"
        atoms.info["split"] = "train" if i < 8 else "val" if i < 10 else "test"
        atoms.calc = LennardJones(epsilon=0.01, sigma=3.4, rc=5.0)
        atoms.get_potential_energy()
        atoms.get_forces()
        rows.append(atoms)
    write(path, rows)


def response_labels(source, path):
    rows = list(iter_hdf5_configurations(str(source)))
    for i, row in enumerate(rows):
        x = row.positions - row.positions.mean(axis=0)
        radius = np.linalg.norm(x, axis=1)
        charge = 0.10 * (radius - radius.mean())
        row.properties.update(charges=charge, method_id="LJ+synthetic-charge")
        row.property_weights["charges"] = 1.
        if i % 2 == 0:
            row.properties["dipole"] = charge @ x
            row.property_weights["dipole"] = 1.
    write_hdf5_dataset(rows, str(path), metadata={"dataset": "Ar4 with masked dipoles"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path("build/cluster-example"))
    p.add_argument("--fit", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--response", action="store_true")
    opt = p.parse_args()
    root = opt.run_dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    xyz, archive = root/"clusters.extxyz", root/"argon.h5"
    if not xyz.exists():
        write_clusters(xyz)
    frames = read(xyz, index=":")
    if len(frames) != 12 or [a.info["split"] for a in frames] != ["train"]*8+["val"]*2+["test"]*2:
        raise ValueError("Use a separate run directory for this example")
    if not archive.exists():
        extxyz_to_hdf5(str(xyz), str(archive))
    env = dict(os.environ, E3MU_GRAPH_CACHE_DIR=str(root / "graphs"))

    def command(*args):
        subprocess.run([sys.executable, ROOT / "E3_miu_GNN.py", *args], cwd=root, env=env, check=True)

    def train(mode, path, out, flags, base=None):
        out.parent.mkdir(exist_ok=True, parents=True)
        if out.exists():
            raise FileExistsError(f"Use a new --run-dir to keep {out}")
        command("train", "--mode", mode, "--dataset", path, "--out-ckpt", out, *COMMON.split(),
                *flags.split(), *(["--base-ckpt", base] if base else []))

    def test(mode, path, model, output):
        command("evaluate", model, path, "--mode", mode, "--split", "test",
                "--cpu-threads", "1", "--device", "cpu", "--output", output)

    if opt.fit:
        train("base", xyz, root/"model.pt", f"{RADIAL} {FORCES} --epochs 180 --lr 0.004")
        test("base", xyz, root/"model.pt", root/"test.json")
        test("base", archive, root/"model.pt", root/"h5test.json")
    if opt.controls:
        for schedule in ("flat", "warmup-cosine"):
            for kind, input_path in (("xyz", xyz), ("h5", archive)):
                name = f"{kind}-{schedule}"
                flags = f"--channels 8 --radial-basis 4 --lr-scheduler {schedule} --lr 0.001 --epochs 50"
                train("base", input_path, root/name/"model.pt", flags)
        test("base", xyz, root/"xyz-flat/model.pt", root/"control-test.json")
    if opt.response:
        data = root/"response.h5"
        if not data.exists():
            response_labels(archive, data)
        train("response", data, root/"response.pt",
              f"{RADIAL} {ELECTRIC} --epochs 120 --lr 0.003 --w-energy 0 --w-forces 0", root/"model.pt")
        test("response", data, root/"response.pt", root/"response-test.json")
        train("joint", data, root/"joint.pt",
              f"{RADIAL} {ELECTRIC} {FORCES} --epochs 60 --lr 0.0002", root/"response.pt")
        test("joint", data, root/"joint.pt", root/"joint-test.json")


if __name__ == "__main__":
    main()
