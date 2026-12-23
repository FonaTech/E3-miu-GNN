#!/usr/bin/env python3
"""Count directly supervised structures by source and physical module in the July 2026 Neo tables.

Run with --fetch to cache the public aggregate tables. Pass --tiny FILE to
check the counts against the local HDF5 masks. No target values are read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq


REVISION = "d1390bb8f484a4d1dee6ff1d6a762813c1e8548d"
BASE = f"https://huggingface.co/datasets/FonaTech/E3-miu-GNN/resolve/{REVISION}"
REPORTS = {
    "tiny": "tiny_stress_build",
    "small": "small_stress_build",
    "standard": "mixed_stress_build",
    "se": "se_stress_validation",
    "large": "large_stress_build",
    "plus": "plus_stress_validation",
    "max": "max_stress_validation",
}
TABLES = (
    "viewer/tier_summary.parquet", "viewer/label_coverage.parquet",
    "viewer/source_coverage.parquet", "RELEASE_MANIFEST.json",
    "provenance/source_registry.json", "reports/neo_max_build.json",
    "reports/neo_tier_stress_hierarchy_audit.json",
    *(f"reports/neo_{name}.json" for name in REPORTS.values()),
)
# Neo archive keys with direct targets in the socket registry.
# An empty tuple denotes a module with no direct target in the published inventory.
SOCKETS = {
    "pes_core": ("energy", "forces", "stress"),
    "electrostatics_qeq": ("charges", "atomic_dipoles", "dipole", "bec", "piezoelectric"),
    "d4_dispersion": ("c6",),
    "spin_hamiltonian": ("magnetic_moments", "effective_field", "J_effective",
                         "Di_effective", "DMI_effective", "magnetoelastic_stress"),
    "elastic_mechanics": (),
    "static_em": ("polarizability", "atomic_polarizability"),
    "linear_optics_rpa": (),
    "exciton_bse": (),
    "nonlinear_shg": (),
    "band_hamiltonian": (),
    "epc_socket": (),
}
JARVIS = "JARVIS-DFT-DFPT-v2025.09"
MOLECULAR = ("QM7-X", "DES15K", "TorsionNet500", "SPICE_dipeptides")
WATER = ("SCFNN/zero-field", "SCFNN/finite-field")
RESTRICTED = {"BEC/H2O", "BEC/MAPbI3", "BEC/dimer"}


def require(test, name):
    if not test:
        raise ValueError(f"Inconsistent Neo metadata for {name}")


def load(cache, fetch):
    files, digests = {}, {}
    for key in TABLES:
        path = cache / key
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(f"Missing {path}. Run with --fetch to cache the metadata.")
            with urlopen(f"{BASE}/{key}", timeout=45) as reply:
                raw = reply.read(1_000_001)
            require(len(raw) <= 1_000_000, key)
            parsed = pq.read_table if key.endswith(".parquet") else None
            if parsed:
                import pyarrow as pa
                parsed(pa.BufferReader(raw))
            else:
                json.loads(raw)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw)
        digests[key] = sha256(path.read_bytes()).hexdigest()
        files[key] = (pq.read_table(path).to_pylist() if key.endswith(".parquet")
                      else json.loads(path.read_text(encoding="utf-8")))
    return files, digests


def coverage(files):
    registry = files["provenance/source_registry.json"]["sources"]
    held = {s for row in registry if row["license"] == "unconfirmed" for s in row["neo_source_ids"]}
    ledger = {s for row in registry for s in row["neo_source_ids"]}
    manifest = files["RELEASE_MANIFEST.json"]
    require(held == RESTRICTED == {r["source_id"] for r in manifest["rights_issues"]},
            "source classification")
    partitions = {r["name"]: r for r in manifest["tiers"]}
    hierarchy = files["reports/neo_tier_stress_hierarchy_audit.json"]
    require(hierarchy["all_nested"] and hierarchy["all_sample_ids_unique"], "nested tiers")
    summary = {r["tier"]: r for r in files["viewer/tier_summary.parquet"]}
    require(set(summary) == set(REPORTS), "tier list")
    output = {}
    for tier, name in REPORTS.items():
        row = summary[tier]
        report = files[f"reports/neo_{name}.json"]
        stats = report.get("summary", report.get("validation", report))
        n = row["structures"]
        require(stats["sha256"] == row["sha256"], tier)
        require(n == stats["structures"] == sum(stats["splits"].values()), tier)
        require(row["atoms"] == stats["atoms"] and len(stats["elements"]) == row["element_count"], tier)
        if tier in partitions:
            require(all(partitions[tier][k] == stats[k] for k in ("groups", "structures", "splits")), tier)
        labels = {}
        sources = {}
        for filename, category, key, target in (
            ("label_coverage", "label", "structures_with_label", labels),
            ("source_coverage", "source", "structures", sources),
        ):
            for r in files[f"viewer/{filename}.parquet"]:
                if r["tier"] == tier:
                    require(r["hdf5_sha256"] == row["sha256"] and r[category] not in target, tier)
                    target[r[category]] = r[key]
        require(sources == stats["sources"] and sum(sources.values()) == n, tier)
        require(set(sources) <= ledger, tier)
        require(labels == stats.get("labels", stats.get("label_counts")), tier)
        require(len(labels) == 31 and all(0 <= z <= n for z in labels.values()), tier)

        # The preparation reports assign disjoint sources to each response family.
        # Intersections in one family count once in the union for that module.
        foundation = sum(count for src, count in sources.items() if src.startswith("OMat24/"))
        restricted = sum(sources[s] for s in held)
        crystal = sources[JARVIS]
        base = foundation + sum(v for s, v in sources.items() if s.startswith("MPtrj-"))
        molecules = sum(sources[s] for s in MOLECULAR)
        water = sum(sources[s] for s in WATER)
        nio = sources["DeepSPIN-NiO"]
        qm = sources["QM7-X"]
        require(foundation == row["omat24_structures"] == n - row["response_structures"], tier)
        require(labels["energy"] == labels["forces"] == base, tier)
        require(labels["stress"] == base + crystal, tier)
        require(labels["piezoelectric"] == crystal == row["stress_bec_piezoelectric"], tier)
        require(labels["bec"] == crystal + restricted, tier)
        require(labels["charges"] == labels["atomic_dipoles"] == molecules, tier)
        require(labels["dipole"] == molecules + water, tier)
        require(labels["field"] == labels["total_charge"] == labels["dipole"] + labels["bec"], tier)
        require(labels["polarizability"] == labels["atomic_polarizability"] == labels["c6"] == qm, tier)
        require(labels["spins"] == labels["magnetic_moments"] == row["stress_spins"] + nio, tier)
        require(labels["effective_field"] == nio, tier)
        require(labels["magnetoelastic_stress"] == row["paired_magnetoelastic"] == 0, tier)
        require(labels["energy_dispersion"] == labels["forces_dispersion"] == 0, tier)
        require(labels["J_effective"] == labels["Di_effective"] == labels["DMI_effective"] == 0, tier)
        if tier in ("standard", "large"):
            retained = Counter()
            for group in report["sources"]:
                retained.update(group["label_counts"])
                if group["name"].startswith("L2-BEC-local"):
                    require(group["label_counts"] == dict.fromkeys(("field", "total_charge", "bec"),
                                                                  restricted), tier)
            require(retained == Counter(labels), tier)
        if foundation:
            parent = output[row["response_tier"]]
            for key in labels:
                delta = foundation if key in ("energy", "forces", "stress") else 0
                require(labels[key] == parent["labels"][key] + delta, (tier, key))

        public = {
            "pes_core": base + crystal,
            "electrostatics_qeq": molecules + water + crystal,
            "d4_dispersion": qm,
            "spin_hamiltonian": row["stress_spins"] + nio,
            "static_em": qm,
        }
        counts = {key: {"public_source": public.get(key, 0),
                        "restricted_source": restricted if key == "electrostatics_qeq" else 0}
                  for key in SOCKETS}
        output[tier] = {
            "structures": n, "atoms": row["atoms"], "summary_bytes": row["bytes"],
            "splits": stats["splits"], "groups": stats.get("groups"),
            "elements": len(stats["elements"]), "periodic": stats["periodic_structures"],
            "response_tier": row["response_tier"], "response_structures": row["response_structures"],
            "foundation_structures": foundation, "sources": sources, "labels": labels,
            "restricted_structures": restricted, "public_source_structures": n - restricted,
            "public_bec": crystal, "restricted_bec": restricted,
            "stress_bec_piezoelectric": crystal, "stress_spins": row["stress_spins"],
            "socket_unions": counts,
        }
    return output


def check_tiny(path, expected):
    """Check unions, overlapping labels and group membership without reading labels/."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        source, group, split = (f["metadata/" + name].asstr()[:]
                                for name in ("source", "group_id", "split"))
        m = {k: d[:].astype(bool).reshape(-1) for k, d in f["masks"].items()}
        require(int(f["structures/atom_ptr"][-1]) == expected["atoms"], "Tiny atoms")
        require(int(f["structures/pbc"][:].any(axis=1).sum()) == expected["periodic"], "Tiny cells")
    n = expected["structures"]
    require(len(source) == n and all(len(v) == n for v in m.values()), "Tiny row count")
    require(dict(Counter(source)) == expected["sources"], "Tiny sources")
    require(dict(Counter(split)) == expected["splits"], "Tiny splits")
    require(len(set(group)) == len(set(zip(group, split))) == expected["groups"], "Tiny groups")
    require({k: int(v.sum()) for k, v in m.items()} == expected["labels"], "Tiny masks")
    restricted = np.isin(source, sorted(RESTRICTED))
    for k in m:
        require(int(m[k][restricted].sum()) ==
                (expected["restricted_bec"] if k in ("field", "total_charge", "bec") else 0), k)
    require(np.array_equal(m["bec"] & ~restricted, source == JARVIS), "Tiny public Born labels")
    require(int((m["stress"] & m["bec"] & m["piezoelectric"]).sum()) ==
            expected["stress_bec_piezoelectric"], "Tiny joint electromechanical labels")
    require(int((m["stress"] & m["spins"]).sum()) == expected["stress_spins"], "Tiny stress and spin")
    for key, names in SOCKETS.items():
        active = np.zeros(n, dtype=bool)
        for name in names:
            active |= m[name]
        masks = {"public_source": ~restricted, "restricted_source": restricted}
        require({k: int((v & active).sum()) for k, v in masks.items()} == expected["socket_unions"][key], key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/neo-metadata"))
    parser.add_argument("--fetch", action="store_true", help="Download missing public metadata tables")
    parser.add_argument("--tiny", type=Path, help="Also check a local copy of the Tiny archive")
    parser.add_argument("--output", type=Path, default=Path("build/neo-coverage.json"))
    args = parser.parse_args()
    files, digests = load(args.cache, args.fetch)
    tiers = coverage(files)
    if args.tiny:
        check_tiny(args.tiny, tiers["tiny"])
    foundation = files["reports/neo_max_build.json"]
    data = {
        "dataset": "FonaTech/E3-miu-GNN", "revision": REVISION,
        "metadata_sha256": digests,
        "unit": "Structures with at least one direct target per module, counted once per module.",
        "scope": "Published label inventory. Different modules can share structures.",
        "socket_labels": SOCKETS, "restricted_sources": sorted(RESTRICTED),
        "foundation_shards": foundation["source_files"],
        "duplicate_configurations_removed": foundation["duplicate_configuration_ids_skipped"],
        "tiers": tiers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("Tier           Structures       Public Born   Restricted Born")
    for name, row in tiers.items():
        print(f"{name:12} {row['structures']:12,} {row['public_bec']:17,} {row['restricted_bec']:17,}")


if __name__ == "__main__":
    main()
