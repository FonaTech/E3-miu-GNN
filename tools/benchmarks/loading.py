"""Compare three ways to prepare and batch one canonical HDF5 archive.

    python tools/benchmarks/loading.py neo_tiny_l1_l2_l3.h5 --out build/loading.json

Every row uses a fresh Python process. The benchmark times data access and
graph collation, with no model, optimizer, shuffling, or background workers.
The digest of each graph stream checks the ordering of sites, edges and images.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODES = ("resident", "build", "reuse")


def rss_high_water_mib():
    # ru_maxrss uses bytes on macOS and KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def worker(args):
    import h5py
    import numpy as np
    import torch
    import E3_miu_GNN as kernel

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    gc.collect()
    base = rss_high_water_mib()
    t0 = time.perf_counter()
    plan = kernel.prepare_hdf5_stream_plan(str(args.archive), val_fraction=.1, seed=7)
    table = kernel.AtomicNumberTable(plan.elements)
    indices = np.sort(np.concatenate([plan.train_indices, plan.val_indices]))
    cache = None
    if args.mode == "resident":
        configs = kernel.load_hdf5_configurations(plan.path, selected_indices=indices)
        dataset = [kernel.AtomicData.from_config(item, z_table=table, cutoff=args.cutoff)
                   for item in configs]
    else:
        existing = list(args.cache.resolve().glob("*.h5"))
        if bool(existing) != (args.mode == "reuse"):
            raise RuntimeError("Cache state does not match the requested pass")
        before = {p: p.stat().st_mtime_ns for p in existing}
        cache = Path(kernel.build_hdf5_topology_cache(
            plan, cutoff=args.cutoff, cache_directory=str(args.cache),
            log=lambda msg: print(msg, file=sys.stderr)))
        if args.mode == "reuse" and before.get(cache) != cache.stat().st_mtime_ns:
            raise RuntimeError("The topology was rebuilt in the reuse pass")
        dataset = kernel.HDF5AtomicDataDataset(
            plan, indices, z_table=table, cutoff=args.cutoff, topology_cache=str(cache))
    batches = torch.utils.data.DataLoader(dataset, batch_size=args.batch,
                                          collate_fn=kernel._collate_training_payload)
    t1 = time.perf_counter()
    counts = {"structures": 0, "atoms": 0, "edges": 0, "batches": 0}
    digest = hashlib.sha256()
    hash_time = 0.
    for batch, bad in batches:
        if bad or batch is None:
            raise ValueError(f"Invalid graphs in batch {counts['batches']}")
        counts["structures"] += batch.num_graphs
        counts["atoms"] += batch.positions.shape[0]
        counts["edges"] += batch.edge_index.shape[1]
        counts["batches"] += 1
        tick = time.perf_counter()
        for t in (batch.ptr, batch.atomic_numbers, batch.positions, batch.edge_index, batch.shifts):
            a = t.detach().contiguous().numpy()
            digest.update(a + 0 if a.dtype.kind == "f" else a)
        hash_time += time.perf_counter() - tick
    elapsed = time.perf_counter() - t1
    peak = rss_high_water_mib()
    if counts["structures"] != len(indices):
        raise ValueError("Missing structures in the observed stream")
    summary = dict(**counts, train=len(plan.train_indices), validation=len(plan.val_indices),
                   sha256=digest.hexdigest())
    result = dict(mode=args.mode, stream=summary, prepare_s=t1-t0, batch_s=elapsed-hash_time,
                  hash_s=hash_time, start_peak_mib=base, peak_mib=peak, increase_mib=peak-base,
                  pytorch=torch.__version__, h5py=h5py.__version__, numpy=np.__version__)
    if cache is not None:
        result["cache_bytes"] = cache.stat().st_size
        with h5py.File(cache) as f:
            result["columns"] = {
                name: dict(shape=list(ds.shape), dtype=ds.dtype.str, payload_bytes=int(ds.id.get_storage_size()))
                for name, ds in f.items() if isinstance(ds, h5py.Dataset)}
        dataset.close()
    print(json.dumps(result))


def run(args):
    rows = []
    threads = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"), "1")
    with args.archive.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    for repeat in range(args.repeats):
        with tempfile.TemporaryDirectory(prefix="e3mu-loader-") as directory:
            for mode in (MODES if repeat % 2 == 0 else ("build", "reuse", "resident")):
                cmd = [sys.executable, str(Path(__file__).resolve()), str(args.archive),
                       "--mode", mode, "--cache", directory, "--batch", str(args.batch),
                       "--cutoff", str(args.cutoff)]
                raw = subprocess.check_output(cmd, text=True, env={**os.environ, **threads})
                row = json.loads(raw.strip().splitlines()[-1])
                if rows and row["stream"] != rows[0]["stream"]:
                    raise ValueError(f"Graph stream differs in {mode} pass {repeat+1}")
                rows.append(dict(trial=repeat+1, **row))
                print(mode, row["stream"]["edges"], row["prepare_s"], row["batch_s"], row["peak_mib"])
    fields = ("prepare_s", "batch_s", "peak_mib", "increase_mib")
    median = {m: {k: statistics.median(r[k] for r in rows if r["mode"] == m)
                  for k in fields} for m in MODES}
    payload = dict(archive_sha256=h.hexdigest(), python=platform.python_version(),
                   architecture=platform.machine(), os=platform.system(), release=platform.release(),
                   cutoff_angstrom=args.cutoff, batch_size=args.batch, threads=1,
                   median=median, trials=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("build/loading.json"))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cutoff", type=float, default=5.)
    p.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    p.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.repeats < 1 or a.batch < 1 or not (a.cutoff > 0):
        p.error("Repeat count, batch size and cutoff must be positive")
    if a.mode:
        worker(a)
    elif a.out.resolve() == a.archive.resolve():
        p.error("Input and output paths must differ")
    else:
        run(a)
