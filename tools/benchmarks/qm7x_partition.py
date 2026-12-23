"""Molecular identities, internuclear distances and shared connectivity in the QM7-X split."""

from collections import Counter
from itertools import combinations, combinations_with_replacement
import re

from ase.data import covalent_radii
import networkx as nx
import numpy as np


def identity(row):
    match = re.fullmatch(r"QM7-X:(\d+):Geom-m(\d+)-i(\d+)-c(\d+)-(opt|d\d+)", row.sample)
    if not match or match[1] != match[2] or row.group != f"QM7-X:{match[2]}":
        raise ValueError(f"Inconsistent QM7-X identifier {row.sample}")
    return tuple(map(int, match.group(2, 3, 4))), match[5] == "opt"


def distances(row):
    """Sort unordered distances separately for each pair of chemical elements."""
    z = row.z
    d = np.linalg.norm(row.xyz[:, None] - row.xyz[None, :], axis=-1)
    a, b = np.triu_indices(len(z), k=1)
    order = np.lexsort((d[a, b], np.maximum(z[a], z[b]), np.minimum(z[a], z[b])))
    return d, d[a[order], b[order]]


def connectivity(row, d, factor):
    """Compare the heavy skeleton and the same graph with explicit hydrogen attachments."""
    heavy = np.flatnonzero(row.z != 1)
    radii = covalent_radii[row.z[heavy]]
    limits = factor * (radii[:, None] + radii[None, :])
    edges = (d[np.ix_(heavy, heavy)] < limits) & ~np.eye(len(heavy), dtype=bool)
    skeleton = nx.from_numpy_array(edges)
    nx.set_node_attributes(skeleton, dict(enumerate(row.z[heavy].tolist())), "z")
    full = skeleton.copy()
    for h in np.flatnonzero(row.z == 1):
        nearest = int(np.argmin(d[h, heavy]))
        node = len(full)
        full.add_node(node, z=1)
        full.add_edge(node, nearest)
    return skeleton, full


def overlap(pairs, rows, parents, graphs):
    match = nx.algorithms.isomorphism.categorical_node_match("z", -1)
    # Cache exact labeled adjacency, not a geometric or hashed approximation.
    # Distinct orderings still receive the full element-preserving VF2 test.
    labels = {}
    def label(g):
        key = (tuple(g.nodes[i]["z"] for i in range(len(g))), tuple(sorted(g.edges())))
        return labels.setdefault(key, len(labels))
    keys = [tuple(map(label, graphs_i)) for graphs_i in graphs]
    same = {}
    counts = [Counter(), Counter()]
    for i, j in pairs:
        if parents[i][0] == parents[j][0]:
            continue
        for level, c in enumerate(counts):
            x, y = keys[i][level], keys[j][level]
            if x != y:
                key = min(x, y), max(x, y)
                if key not in same:
                    same[key] = nx.is_isomorphic(graphs[i][level], graphs[j][level], node_match=match)
                if not same[key]:
                    break
            c[f"{rows[i].group} / {rows[j].group}"] += 1
    return {
        key: {"conformation_pairs": sum(c.values()), "group_pairs": len(c),
              "counts_per_group_pair": dict(sorted(c.items()))}
        for key, c in zip(("heavy_atoms", "including_hydrogen"), counts)
    }


def audit(data):
    """Measure repetition within and across partitions without using response labels."""
    rows = [r for part in data.values() for r in part]
    split = [key for key, part in data.items() for _ in part]
    parents, opt = zip(*(identity(r) for r in rows))
    formulas = [tuple(sorted(r.z)) for r in rows]
    geometries = [distances(r) for r in rows]
    buckets = {key: [] for key in combinations_with_replacement(data, 2)}
    by_formula = {}
    for i, formula in enumerate(formulas):
        by_formula.setdefault(formula, []).append(i)
    for members in by_formula.values():
        for i, j in combinations(members, 2):
            buckets[split[i], split[j]].append((i, j))

    output = {
        "identity": "Molecule m, stereoisomer i and conformer c in the source geometry IDs.",
        "distance": (
            "Each pair has the same elemental composition. The maximum difference between "
            "element-wise sorted distance lists bounds the largest pair-distance error from "
            "below for every permutation of like atoms."
        ),
        "connectivity": (
            "Graphs are compared up to element-preserving isomorphism between distinct m IDs. "
            "A heavy-atom edge joins atoms closer than the stated factor times their summed "
            "ASE covalent radii. Each hydrogen attaches to the nearest heavy atom."
        ),
        "structures": len(rows), "optimization_geometries": sum(opt),
        "displaced_geometries": len(rows) - sum(opt),
        "unique_sample_ids": len({r.sample for r in rows}),
        "molecule_ids": len({m for m, _, _ in parents}), "equilibrium_parents": len(set(parents)),
        "molecular_formulas": len(set(formulas)), "partitions": {},
        "same_formula_pairs": {},
    }
    for key, entries in data.items():
        ids = [i for i, p in enumerate(split) if p == key]
        output["partitions"][key] = {
            "count": len(entries), "optimized": sum(opt[i] for i in ids),
            "molecule_ids": len({parents[i][0] for i in ids}),
            "equilibrium_parents": len({parents[i] for i in ids}),
        }
    for (a, b), pairs in buckets.items():
        lower = [float(np.max(np.abs(geometries[i][1] - geometries[j][1]))) for i, j in pairs]
        output["same_formula_pairs"][f"{a}-{b}"] = {
            "count": len(pairs),
            "same_molecule_id": sum(parents[i][0] == parents[j][0] for i, j in pairs),
            "same_equilibrium_parent": sum(parents[i] == parents[j] for i, j in pairs),
            "identical_distance_lists": lower.count(0.),
            "minimum_distance_bound_A": min(lower) if lower else None,
            "connectivity_by_radius_factor": {},
        }
    for factor in (1.15, 1.20, 1.25, 1.30):
        graphs = [connectivity(r, d, factor) for r, (d, _) in zip(rows, geometries)]
        for (a, b), pairs in buckets.items():
            record = output["same_formula_pairs"][f"{a}-{b}"]
            record["connectivity_by_radius_factor"][f"{factor:.2f}"] = overlap(
                pairs, rows, parents, graphs)
    return output
