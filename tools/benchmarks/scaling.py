"""Synchronous force evaluation and training steps on finite NiO clusters.

Each combination runs in a new process with a prepared graph. An Adam step
at zero learning rate includes the optimizer cost while holding the potential
fixed across repeats. A force objective requires a second derivative.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

os.environ["MLX_ENABLE_TF32"] = "0"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SHAPES = {32: (4, 4, 2), 128: (4, 4, 8), 512: (8, 8, 8), 1024: (8, 8, 16)}


def example(n, k, *, dispersion=False):
    import numpy as np
    import torch
    torch.manual_seed(41)
    torch.set_default_dtype(torch.float32)
    grid = np.stack(np.indices(SHAPES[n]), axis=-1).reshape(n, 3)
    magnetic = (grid.sum(axis=1) % 2 == 0)
    phi = 0.5 * grid[:, 1] + 0.37 * grid[:, 2]
    spins = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(n))) * magnetic[:, None]
    rng = np.random.default_rng(41)
    positions = grid*2.2 + rng.normal(scale=.025, size=(n, 3))
    positions -= positions.mean(axis=0)
    cfg = k.ModelConfig(num_channels=16, num_interactions=2, r_max=4., num_radial_basis=8,
                        dtype="float32", enable_qeq=True, enable_deq=True, enable_d4=dispersion,
                        enable_spin=True, enable_dmi=True, enable_film=True, spin_cutoff=4.)
    data = k.Configuration(atomic_numbers=np.where(magnetic, 28, 8), positions=positions,
                           properties={"spins": spins, "total_charge": 0., "field": np.zeros(3)},
                           property_weights={"spins": 1.}, pbc=(False,)*3, cell=np.eye(3)*80.)
    table = k.AtomicNumberTable([8, 28])
    graph = k.AtomicData.from_config(data, z_table=table, cutoff=cfg.r_max)
    net = k.MixedGranularityE3GNN(z_table=table, atomic_energies_1d=[0., 0.], cfg=cfg)
    # Initial readout weights for the spin terms are zero. Use a common,
    # finite exchange and DMI projection for the derivative workloads.
    with torch.no_grad():
        spin = net.spin_layer
        spin.j_head[-1].weight.normal_(0., .01)
        spin.di_gate[-1].weight.normal_(0., .01)
        spin.bond_dmi.normal_(0., .01)
    return k._TGBatch.from_data_list([graph]), net


def worker(opt):
    import numpy as np
    import torch
    import E3_miu_GNN as kernel

    torch.set_num_threads(opt.threads)
    backend, n, task, stage = opt.worker
    n = int(n)
    device = "cpu" if backend == "mlx" else backend
    engine = "mlx" if backend == "mlx" else "torch"
    training = task == "train"
    coupled = stage != "ground"
    if backend == "mlx":
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("The MLX workload requires Metal")
        mx.set_default_device(mx.gpu)
        sync = mx.synchronize
    elif device == "mps":
        sync = torch.mps.synchronize
    elif device == "cuda":
        sync = torch.cuda.synchronize
    else:
        def sync():
            return None
    batch, net = example(n, kernel, dispersion=stage == "dispersion")
    if stage == "mace":
        from types import SimpleNamespace
        import rmd17
        # Share the coordinates, directed edges, radial basis size and cutoff.
        # Prepare both graphs before timing. Training includes the Adam update.
        elements = [8, 28]
        graph = dict(positions=batch.positions, edge_index=batch.edge_index,
                     shifts=batch.shifts, cell=batch.cell.reshape(3, 3), batch=batch.batch,
                     ptr=batch.ptr, node_attrs=torch.stack(
                         [batch.atomic_numbers.reshape(-1) == z for z in elements], dim=1).float())
        geometry = SimpleNamespace(elements=elements, cutoff=4., neighbors=batch.edge_index.shape[1]/n)
        torch.manual_seed(41)
        net, architecture = rmd17.build("mace2", geometry, width=16)
    batch = batch.to(device)
    net.float().to(device).train(training)
    if training:
        optimizer = torch.optim.Adam(net.parameters(), lr=0., foreach=False)

    def step():
        if training:
            optimizer.zero_grad(set_to_none=True)
        if stage == "mace":
            y = net(graph, training=training, compute_force=True)
        else:
            y = net(batch, training=training, compute_forces=True, use_response_terms=coupled,
                    compute_dipole=False, compute_polarizability=False, compute_effective_field=False)
        if training:
            value = y["energy"].sum()/n + .1*y["forces"].square().mean()
            value.backward()
            optimizer.step()
        return y

    arrays = {}
    driver = []
    with kernel.compute_engine_scope(engine):
        for i in range(opt.warmup):
            out = step()
            sync()
            if i == 0:
                for key in ("energy", "forces", "charges", "qeq_stability_shift", "deq_stability_shift"):
                    if key in out:
                        arrays[key] = out[key].detach().cpu().numpy().copy()
                if training:
                    parts = [(p.grad.detach() if p.grad is not None else torch.zeros_like(p))
                             .cpu().numpy().reshape(-1) for p in net.parameters()]
                    arrays["grad"] = np.concatenate(parts)
                if not all(np.isfinite(u).all() for u in arrays.values()):
                    raise FloatingPointError("Nonfinite output or gradient")
            del out
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if backend == "mlx":
            mx.reset_peak_memory()
        times = []
        for _ in range(opt.repeats):
            sync()
            begin = time.perf_counter_ns()
            out = step()
            sync()
            times.append((time.perf_counter_ns() - begin) / 1.e6)
            del out
            if device == "mps":
                driver.append(torch.mps.driver_allocated_memory()/2**20)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = dict(backend=backend, atoms=n, task=task, stage=stage, steps_ms=times,
               median_ms=float(np.median(times)), atoms_per_second=float(1000*n/np.median(times)),
               directed_edges=int(batch.edge_index.shape[1]),
               peak_rss_MiB=rss/(2**20 if sys.platform=="darwin" else 1024),
               norm={key:float(np.linalg.norm(value.astype(float))) for key,value in arrays.items()})
    if backend == "mlx":
        info = kernel.mlx_engine_of(net)
        stats = info.stats
        if (stats["forward_calls"] < len(times) or
                training and stats["backward_calls"] < len(times)):
            raise RuntimeError("MLX bridge call count mismatch")
        row.update(mlx_peak_MiB=mx.get_peak_memory()/2**20,
                   device_name=mx.device_info()["device_name"], mlx_version=mx.__version__,
                   forward_calls=stats["forward_calls"], backward_calls=stats["backward_calls"])
    if device == "mps":
        row["mps_driver_sample_MiB"] = max(driver)
    if device == "cuda":
        row.update(cuda_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                   device_name=torch.cuda.get_device_name())
    if stage == "mace":
        row.update(architecture=architecture, channels=16,
                   parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    row.update(python=platform.python_version(), torch=str(torch.__version__), os=platform.platform())
    stem = opt.out / "-".join(opt.worker)
    np.savez(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(row, indent=2, allow_nan=False)+"\n")
    print(*opt.worker, f'{row["median_ms"]:.3f} ms   {row["atoms_per_second"]:.1f} atoms/s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    p.add_argument("--backends", nargs="+", default=["cpu", "mps", "mlx"],
                   choices=["cpu", "mps", "mlx", "cuda"])
    p.add_argument("--sizes", type=int, nargs="+", default=list(SHAPES), choices=SHAPES)
    p.add_argument("--tasks", nargs="+", default=["forces", "train"], choices=["forces", "train"])
    p.add_argument("--stages", nargs="+", default=["ground", "coupled"], choices=["ground", "coupled", "dispersion", "mace"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--out", type=Path, default=Path("results/scaling"))
    opt = p.parse_args()
    if min(opt.warmup, opt.repeats, opt.threads) < 1:
        p.error("Warmup, timing and thread counts must be positive.")
    if ("dispersion" in opt.stages and max(opt.sizes) > 128):
        print("Molecular D4 forms cubic arrays. Check available memory before large runs.", file=sys.stderr)
    opt.out.mkdir(exist_ok=True, parents=True)
    if "mace" in opt.stages and "cpu" not in opt.backends:
        p.error("The MACE comparison requires the CPU backend.")
    if opt.worker:
        if opt.worker[-1] == "mace" and opt.worker[0] != "cpu":
            p.error("The MACE timing reference runs on CPU.")
        return worker(opt)
    import numpy as np

    rows = []
    for size in opt.sizes:
        for stage in opt.stages:
            for task in opt.tasks:
                for backend in opt.backends:
                    if stage == "mace" and backend != "cpu":
                        continue
                    request = [backend, str(size), task, stage]
                    subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                    "--worker", *request, "--threads", str(opt.threads),
                                    "--warmup", str(opt.warmup), "--repeats", str(opt.repeats),
                                    "--out", str(opt.out)], check=True)
                    file = opt.out / ("-".join(request)+".json")
                    rows.append(json.loads(file.read_text()))
    if "cpu" in opt.backends:
        for row in rows:
            if row["backend"] == "cpu":
                continue
            suffix = f'-{row["atoms"]}-{row["task"]}-{row["stage"]}.npz'
            with np.load(opt.out/("cpu"+suffix)) as base, np.load(opt.out/(row["backend"]+suffix)) as current:
                comparisons = {}
                for name in base.files:
                    ref = base[name].astype(float)
                    diff = current[name]-ref
                    norm = np.linalg.norm(ref)
                    comparisons[name] = dict(max_abs=float(np.max(np.abs(diff))),
                                             relative_l2=float(np.linalg.norm(diff)/norm) if norm else None)
                row["difference_vs_cpu"] = comparisons
    options = {"threads": opt.threads, "warmup": opt.warmup, "repeats": opt.repeats}
    (opt.out/"scaling.json").write_text(json.dumps(dict(**options, rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
