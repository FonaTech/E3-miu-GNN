

def fit_atomic_energies_from_composite_plan(
    plan: CompositeStreamPlan,
    zs: Sequence[int],
    *,
    max_samples: int = 1_000_000,
) -> np.ndarray:
    """Fit stable element references from a deterministic bounded composite sample."""
    z_to_col = {int(value): index for index, value in enumerate(zs)}
    normal = np.zeros((len(zs), len(zs)), dtype=np.float64)
    rhs = np.zeros((len(zs),), dtype=np.float64)
    with h5py.File(plan.path, "r") as handle:
        reference = handle["atomic_reference"]
        source_elements = np.asarray(reference["elements"][:], dtype=np.int16)
        source_normal = np.asarray(reference["normal_matrix"][:], dtype=np.float64)
        source_rhs = np.asarray(reference["rhs"][:], dtype=np.float64)
    for source_row, atomic_number in enumerate(source_elements):
        target_row = z_to_col.get(int(atomic_number))
        if target_row is None:
            continue
        rhs[target_row] = source_rhs[source_row]
        for source_column, other_number in enumerate(source_elements):
            target_column = z_to_col.get(int(other_number))
            if target_column is not None:
                normal[target_row, target_column] = source_normal[
                    source_row, source_column
                ]
    ridge = 1e-8 * max(1.0, float(np.trace(normal)) / max(1, len(zs)))
    try:
        return np.linalg.solve(normal + ridge * np.eye(len(zs)), rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(normal + ridge * np.eye(len(zs)), rhs, rcond=None)[0]


class _ThreadPrefetchLoader:
    """Overlap bounded CPU/HDF5 batch assembly with accelerator execution."""

    def __init__(self, loader: DataLoader, depth: int = 2) -> None:
        self.loader = loader
        self.depth = max(1, int(depth))

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)

    def __iter__(self) -> Iterable[Any]:
        output: queue.Queue = queue.Queue(maxsize=self.depth)
        stopped = threading.Event()
        sentinel = object()

        def offer(value: Any) -> bool:
            while not stopped.is_set():
                try:
                    output.put(value, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            try:
                for value in self.loader:
                    if not offer(("value", value)):
                        return
            except BaseException as exc:
                offer(("error", exc))
            finally:
                offer(("end", sentinel))

        worker = threading.Thread(
            target=produce,
            name="e3mu-hdf5-prefetch",
            daemon=True,
        )
        worker.start()
        try:
            while True:
                kind, value = output.get()
                if kind == "end":
                    break
                if kind == "error":
                    raise value
                yield value
        finally:
            stopped.set()
            worker.join(timeout=2.0)


def _validate_configuration(cfg: Configuration, *, context: str) -> None:
    atomic_numbers = np.asarray(cfg.atomic_numbers, dtype=int).reshape(-1)
    positions = np.asarray(cfg.positions, dtype=float)
    if atomic_numbers.size == 0 or np.any(atomic_numbers <= 0):
        raise ValueError(f"{context}: invalid atomic numbers")
    if positions.shape != (len(atomic_numbers), 3) or not np.isfinite(positions).all():
        raise ValueError(f"{context}: positions must be finite with shape (N, 3)")
    cell = np.asarray(cfg.cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError(f"{context}: cell must be finite with shape (3, 3)")
    pbc = tuple(bool(value) for value in cfg.pbc)
    fully_periodic = all(pbc)
    volume = abs(float(np.linalg.det(cell)))
    if "polarization_origins" in cfg.properties:
        _validate_polarization_origins(cfg.properties["polarization_origins"], len(atomic_numbers), pbc)
    for name, value in cfg.properties.items():
        if (
            name not in HDF5_STRUCTURE_LABELS
            and name not in HDF5_ATOM_LABELS
            and name not in HDF5_WAVEFUNCTION_LABELS
        ):
            continue
        array = np.asarray(value, dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"{context}: label {name!r} contains non-finite values")
        if name in HDF5_WAVEFUNCTION_LABELS:
            if array.ndim != 2 or array.shape[0] != array.shape[1] or not array.size:
                raise ValueError(
                    f"{context}: label {name!r} must be a non-empty square matrix"
                )
            expected = array.shape
        else:
            expected = (
                HDF5_STRUCTURE_LABELS[name]
                if name in HDF5_STRUCTURE_LABELS
                else (len(atomic_numbers),) + HDF5_ATOM_LABELS[name]
            )
        if array.shape != expected:
            raise ValueError(
                f"{context}: label {name!r} has shape {array.shape}, expected {expected}"
            )
    active = {
        name
        for name in cfg.properties
        if (
            name in HDF5_STRUCTURE_LABELS
            or name in HDF5_ATOM_LABELS
            or name in HDF5_WAVEFUNCTION_LABELS
        )
        if float(cfg.property_weights.get(name, 1.0)) > 0.0
    }
    strain_response = active & {"stress", "piezoelectric", "magnetoelastic_stress"}
    if strain_response and (not fully_periodic or not math.isfinite(volume) or volume <= 1e-10):
        raise ValueError(
            f"{context}: {sorted(strain_response)} require a fully periodic, "
            "non-singular 3D cell"
        )
    periodic_count = sum(pbc)
    for name, dimension in (("stress_sheet", 2), ("stress_wire", 1),
                            ("stiffness_sheet", 2), ("binding_energy_areal", 2)):
        if name in active and periodic_count != dimension:
            raise ValueError(
                f"{context}: {name!r} requires exactly {dimension} periodic "
                f"axis/axes, got pbc={pbc}"
            )
    for name in ("stress", "stress_sheet", "stress_wire", "magnetoelastic_stress", "strain",
                 "ionic_polarizability_reduced", "relaxed_polarizability_reduced",
                 "stiffness_sheet"):
        if name not in active:
            continue
        tensor = np.asarray(cfg.properties[name], dtype=float).reshape(3, 3)
        if not np.allclose(tensor, tensor.T, rtol=0.0, atol=1e-10):
            raise ValueError(f"{context}: label {name!r} must be symmetric")
    if "piezoelectric" in active:
        tensor = np.asarray(cfg.properties["piezoelectric"], dtype=float).reshape(3, 3, 3)
        if not np.allclose(tensor, tensor.transpose(0, 2, 1), rtol=0.0, atol=1e-10):
            raise ValueError(
                f"{context}: piezoelectric strain axes must be symmetric"
            )
    if "magnetoelastic_stress" in active:
        required = {"spins", "reference_spins"}
        missing = sorted(required - active)
        if missing:
            raise ValueError(
                f"{context}: magnetoelastic_stress requires active {missing} labels"
            )
    active_wavefunction = active & set(HDF5_WAVEFUNCTION_LABELS)
    if active_wavefunction:
        missing = sorted(set(HDF5_WAVEFUNCTION_LABELS) - active_wavefunction)
        if missing:
            raise ValueError(
                f"{context}: WALoss supervision requires active {missing} labels"
            )
        hamiltonian = np.asarray(
            cfg.properties["orbital_hamiltonian"], dtype=float
        )
        eigenvectors = np.asarray(
            cfg.properties["orbital_eigenvectors"], dtype=float
        )
        _validate_reference_eigensystem_numpy(
            hamiltonian,
            eigenvectors,
            context=context,
        )


OMAT24_PARQUET_COLUMNS: Tuple[str, ...] = (
    "configuration_id",
    "configuration_hash",
    "structure_hash",
    "names",
    "method",
    "software",
    "energy",
    "atomic_forces",
    "cauchy_stress",
    "cauchy_stress_volume_normalized",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc",
)


def _omat24_material_id(row: Dict[str, Any]) -> str:
    names = row.get("names") or []
    name = str(names[0]) if names else ""
    match = re.search(r"OMat24__(agm[0-9]+)_", name)
    return match.group(1) if match else str(row.get("configuration_id", "unknown"))


def _omat24_corpus_name_from_path(path: str) -> str:
    """Recover the stable OMat24 corpus name from a declared shard path."""
    source = Path(str(path))
    return source.parent.parent.name or source.parent.name or source.stem or "unknown"


def _omat24_configuration_from_row(
    row: Dict[str, Any], *, corpus_name: str
) -> Configuration:
    """Decode one ColabFit OMat24 row without changing numerical values."""
    numbers = np.asarray(row["atomic_numbers"], dtype=np.int16).reshape(-1)
    positions = np.asarray(row["positions"], dtype=np.float64).reshape(-1, 3)
    forces = np.asarray(row["atomic_forces"], dtype=np.float64).reshape(-1, 3)
    if len(numbers) == 0 or positions.shape != (len(numbers), 3):
        raise ValueError("OMat24 row has inconsistent atoms/positions")
    if forces.shape != positions.shape:
        raise ValueError("OMat24 row has inconsistent positions/forces")
    configuration_id = str(row["configuration_id"])
    material_id = _omat24_material_id(row)
    source = f"OMat24/{corpus_name}"
    group_id = f"OMat24:{material_id}"
    props: Dict[str, Any] = {
        "energy": float(row["energy"]),
        "forces": forces,
        "source": source,
        "method_id": f"OMat24:{row.get('method') or 'PBE+U'}",
        "system_id": material_id,
        "group_id": group_id,
        "split": stable_split(group_id),
        "sample_id": f"OMat24:{configuration_id}",
        "parent_id": material_id,
        "domain": "periodic",
        "energy_reference": "OMat24:VASP-PBE+U:absolute",
        "provenance_id": (
            f"ColabFit:{corpus_name}:{configuration_id}:"
            f"{row.get('configuration_hash') or row.get('structure_hash') or 'unknown'}"
        ),
        "dataset_role": "l1-foundation",
        "curriculum_role": "base+joint",
        "response_family_id": group_id,
        "perturbation_id": configuration_id,
        "stress_method_id": f"OMat24:{row.get('method') or 'PBE+U'}",
        "stress_convention": (
            "tensile-positive-cauchy:eV/angstrom^3;"
            "source=OMat24-ColabFit-cauchy_stress"
        ),
    }
    weights: Dict[str, float] = {"energy": 1.0, "forces": 1.0}
    if row.get("cauchy_stress") is not None:
        stress = np.asarray(row["cauchy_stress"], dtype=np.float64).reshape(3, 3)
        props["stress"] = 0.5 * (stress + stress.T)
        props["stress_volume_normalized"] = float(
            bool(row.get("cauchy_stress_volume_normalized"))
        )
        weights.update({"stress": 1.0, "stress_volume_normalized": 1.0})
    cfg = Configuration(
        atomic_numbers=numbers,
        positions=positions,
        properties=props,
        property_weights=weights,
        cell=np.asarray(row["cell"], dtype=np.float64).reshape(3, 3),
        pbc=tuple(bool(value) for value in row["pbc"]),
        head=str(props["method_id"]),
    )
    _validate_configuration(cfg, context=f"OMat24/{configuration_id}")
    return cfg


def _large_curriculum_role(
    label_masks: Dict[str, np.ndarray], index: int
) -> Tuple[str, str]:
    response_labels = {
        "field", "dipole", "polarizability", "charges", "atomic_dipoles",
        "atomic_polarizability", "c6", "bec", "spins", "magnetic_moments",
        "effective_field", "J_effective", "Di", "Di_effective", "DMI_effective",
        "band_gap", "static_polarizability_reduced", "ionic_polarizability_reduced",
        "relaxed_polarizability_reduced", "exciton_binding", "ipa_spectrum","rpa_spectrum", "bse_spectrum", "shg_spectrum",
    }
    active_response = any(
        bool(mask[int(index)])
        for name, mask in label_masks.items()
        if name in response_labels
    )
    active_local = any(
        bool(label_masks[name][int(index)])
        for name in ("energy", "forces")
        if name in label_masks
    )
    if active_response:
        return "l1-l2-l3-response", "response+joint"
    if active_local:
        return "l1-non-equilibrium", "joint"
    return "auxiliary", "joint"


def _resolve_composite_source(composite: Path, raw_value: str) -> Path:
    value = Path(str(raw_value)).expanduser()
    return value.resolve() if value.is_absolute() else (composite.parent / value).resolve()


def inspect_composite_dataset(
    path: str, *, verify_sources: bool = False
) -> Dict[str, Any]:
    """Inspect Plus/Max selectors and strictly validate the embedded Large payload."""
    composite = Path(path).expanduser().resolve()
    with h5py.File(composite, "r") as handle:
        if str(handle.attrs.get("schema_version", "")) != COMPOSITE_HDF5_SCHEMA_VERSION:
            raise ValueError("Not an E3MU composite HDF5 dataset")
        omat = handle["sources/omat24"]
        omat_embedded = bool(omat.attrs.get("embedded", False))
        omat_storage = str(omat.attrs.get("storage", ""))
        omat_packed = omat_storage == OMAT24_PACKED_SCHEMA_VERSION
        omat_materialized = bool(omat.attrs.get("materialized", False)) or (
            omat_storage in {
                OMAT24_MATERIALIZED_SCHEMA_VERSION, OMAT24_PACKED_SCHEMA_VERSION
            }
        )
        omat_root = _resolve_composite_source(
            composite, str(omat.attrs.get("root", "."))
        )
        file_paths = [str(value) for value in omat["file_paths"].asstr()[:]]
        file_hashes = [str(value) for value in omat["file_sha256"].asstr()[:]]
        missing: List[str] = []
        mismatched: List[str] = []
        embedded_errors: List[str] = []
        wavefunction_dim = 0
        selection = handle["selection"]
        selection_lengths = {
            name: int(selection[name].shape[0])
            for name in ("source_order", "row_index", "split_code", "atom_count")
            if name in selection
        }
        if "source_row_index" in selection:
            selection_lengths["source_row_index"] = int(
                selection["source_row_index"].shape[0]
            )
        required_lengths = {
            name: selection_lengths[name]
            for name in ("source_order", "row_index", "split_code", "atom_count")
            if name in selection_lengths
        }
        if len(required_lengths) != 4:
            embedded_errors.append("one or more OMat24 selector arrays are missing")
        elif len(set(selection_lengths.values())) != 1:
            embedded_errors.append(
                "OMat24 selector lengths disagree: "
                + json.dumps(selection_lengths, sort_keys=True)
            )
        source_counts = np.zeros((len(file_paths),), dtype=np.int64)
        selector_count = int(selection_lengths.get("source_order", 0))
        selector_chunk = 4_000_000
        if not embedded_errors and selector_count:
            for start in range(0, selector_count, selector_chunk):
                orders = np.asarray(
                    selection["source_order"][start:start + selector_chunk],
                    dtype=np.int64,
                )
                if np.any(orders < 0) or np.any(orders >= len(file_paths)):
                    embedded_errors.append(
                        "one or more selector source_order values exceed the "
                        f"{len(file_paths)} declared OMat24 shards"
                    )
                    break
                source_counts += np.bincount(orders, minlength=len(file_paths))
        if omat_embedded and omat_packed:
            packed = omat.get("packed")
            if packed is None:
                embedded_errors.append("packed OMat24 payload is missing")
            else:
                packed_structures = max(0, int(packed["atom_ptr"].shape[0]) - 1)
                if packed_structures != selector_count:
                    embedded_errors.append(
                        "packed OMat24 structure count does not match selectors"
                    )
                required = {
                    "atomic_numbers", "positions", "forces", "cell", "pbc",
                    "energy", "stress", "stress_volume_normalized",
                    "configuration_id", "material_id", "source_row_index",
                }
                absent = sorted(required - set(packed))
                if absent:
                    embedded_errors.append(
                        "packed OMat24 fields are missing: " + ", ".join(absent)
                    )
                elif selector_count and int(packed["atom_ptr"][-1]) != int(
                    np.sum(selection["atom_count"][:], dtype=np.int64)
                ):
                    embedded_errors.append("packed OMat24 atom count is inconsistent")
        elif omat_embedded:
            payload = omat.get("embedded_parquet")
            if payload is None or "shard_names" not in payload or "shards" not in payload:
                embedded_errors.append("embedded OMat24 shard payload is missing")
            else:
                shard_names = [str(value) for value in payload["shard_names"].asstr()[:]]
                if len(shard_names) != len(file_paths):
                    embedded_errors.append(
                        "embedded OMat24 shard count does not match file_paths"
                    )
                elif any(name not in payload["shards"] for name in shard_names):
                    embedded_errors.append("one or more embedded OMat24 shards are missing")
                expected_hashes = file_hashes
                if omat_materialized:
                    if "materialized_rows" not in payload:
                        embedded_errors.append(
                            "materialized OMat24 payload is missing materialized_rows"
                        )
                    elif "materialized_sha256" not in payload:
                        embedded_errors.append(
                            "materialized OMat24 payload is missing materialized_sha256"
                        )
                    else:
                        materialized_rows = np.asarray(
                            payload["materialized_rows"][:], dtype=np.int64
                        )
                        expected_hashes = [
                            str(value)
                            for value in payload["materialized_sha256"].asstr()[:]
                        ]
                        if materialized_rows.shape != source_counts.shape:
                            embedded_errors.append(
                                "materialized row-count array does not match source shards"
                            )
                        elif not np.array_equal(materialized_rows, source_counts):
                            embedded_errors.append(
                                "materialized row counts do not match selector counts"
                            )
                        elif selector_count:
                            for start in range(0, selector_count, selector_chunk):
                                orders = np.asarray(
                                    selection["source_order"][
                                        start:start + selector_chunk
                                    ],
                                    dtype=np.int64,
                                )
                                rows = np.asarray(
                                    selection["row_index"][
                                        start:start + selector_chunk
                                    ],
                                    dtype=np.int64,
                                )
                                if np.any(rows < 0) or np.any(
                                    rows >= materialized_rows[orders]
                                ):
                                    embedded_errors.append(
                                        "materialized selector row_index exceeds its shard"
                                    )
                                    break
                if verify_sources and not embedded_errors:
                    for name, expected in zip(shard_names, expected_hashes):
                        dataset = payload["shards"][name]
                        digest = hashlib.sha256()
                        for start in range(0, int(dataset.shape[0]), 8 * 1024 * 1024):
                            digest.update(
                                np.asarray(
                                    dataset[start:start + 8 * 1024 * 1024],
                                    dtype=np.uint8,
                                ).tobytes()
                            )
                        if digest.hexdigest() != expected:
                            mismatched.append(f"embedded://{name}")
        elif verify_sources:
            for relative, expected in zip(file_paths, file_hashes):
                source = omat_root / relative
                if not source.is_file():
                    missing.append(str(source))
                elif sha256_file(str(source)) != expected:
                    mismatched.append(str(source))
        large_group = handle["sources/neo_large"]
        large_embedded = bool(large_group.attrs.get("embedded", False))
        if large_embedded:
            absent = [
                name for name in HDF5_CANONICAL_ROOT_GROUPS if name not in handle
            ]
            if absent:
                embedded_errors.append(
                    "missing embedded groups: " + ", ".join(absent)
                )
            else:
                try:
                    _hdf5_structure_index(handle)
                    _hdf5_optical_grids(handle)
                    wavefunction_dim = _wavefunction_dimension_from_hdf5_labels(handle["labels"])
                except ValueError as error:
                    embedded_errors.append(str(error))
                atom_ptr = handle["structures/atom_ptr"]
                embedded_structures = max(0, int(atom_ptr.shape[0]) - 1)
                embedded_atoms = int(atom_ptr[-1]) if atom_ptr.shape[0] else 0
                declared_structures = int(large_group.attrs["structures"])
                declared_atoms = int(large_group.attrs["atoms"])
                if embedded_structures != declared_structures:
                    embedded_errors.append(
                        f"embedded structures={embedded_structures}, "
                        f"declared={declared_structures}"
                    )
                if embedded_atoms != declared_atoms:
                    embedded_errors.append(
                        f"embedded atoms={embedded_atoms}, declared={declared_atoms}"
                    )
                for name, dataset in handle["metadata"].items():
                    if not isinstance(dataset, h5py.Dataset) or not dataset.ndim:
                        continue
                    if int(dataset.shape[0]) != declared_structures:
                        embedded_errors.append(
                            f"metadata/{name} length={dataset.shape[0]}"
                        )
                for name, dataset in handle["masks"].items():
                    if not isinstance(dataset, h5py.Dataset) or not dataset.ndim:
                        continue
                    if int(dataset.shape[0]) != declared_structures:
                        embedded_errors.append(
                            f"masks/{name} length={dataset.shape[0]}"
                        )
                for name, dataset in handle["labels"].items():
                    if not isinstance(dataset, h5py.Dataset) or not dataset.ndim:
                        continue
                    expected = (
                        declared_atoms if name in HDF5_ATOM_LABELS
                        else declared_structures
                    )
                    if int(dataset.shape[0]) != expected:
                        embedded_errors.append(
                            f"labels/{name} length={dataset.shape[0]}, expected={expected}"
                        )
        else:
            raw_path = str(large_group.attrs.get("path", ""))
            large = _resolve_composite_source(composite, raw_path)
            if large.is_file():
                with h5py.File(large, "r") as large_handle:
                    if "labels" in large_handle:
                        wavefunction_dim = _wavefunction_dimension_from_hdf5_labels(
                            large_handle["labels"]
                        )
            if verify_sources:
                if not large.is_file():
                    missing.append(str(large))
                elif sha256_file(str(large)) != str(
                    large_group.attrs.get("sha256", "")
                ):
                    mismatched.append(str(large))
        metadata = json.loads(str(handle.attrs.get("metadata_json", "{}")))
        split_names = np.asarray(["train", "val", "test"], dtype=object)
        codes = np.asarray(handle["selection/split_code"][:], dtype=np.uint8)
        split_counts = np.bincount(codes, minlength=3)
        splits = {
            str(split_names[index]): int(count)
            for index, count in enumerate(split_counts)
            if int(count) > 0
        }
        large_info = dict(metadata.get("neo_large", {}))
        for name, count in dict(large_info.get("splits", {})).items():
            splits[str(name)] = splits.get(str(name), 0) + int(count)
        labels = {"energy": int(handle.attrs["omat24_structures"]),
                  "forces": int(handle.attrs["omat24_structures"]),
                  "stress": int(handle.attrs["omat24_structures"])}
        for name, count in dict(large_info.get("labels", {})).items():
            labels[str(name)] = labels.get(str(name), 0) + int(count)
        return {
            "ready": not missing and not mismatched and not embedded_errors,
            "valid": not missing and not mismatched and not embedded_errors,
            "path": str(composite),
            "kind": "Neo composite HDF5",
            "schema_version": COMPOSITE_HDF5_SCHEMA_VERSION,
            "tier": str(handle.attrs["tier"]),
            "structures": int(handle.attrs["structures"]),
            "atoms": int(handle.attrs.get("atoms", 0)),
            "elements": [int(value) for value in json.loads(
                str(handle.attrs.get("elements_json", "[]"))
            )],
            "omat24_structures": int(handle.attrs["omat24_structures"]),
            "large_structures": int(handle.attrs["large_structures"]),
            "periodic_structures": int(handle.attrs["omat24_structures"])
                + int(large_info.get("periodic_structures", 0)),
            "labels": labels,
            "wavefunction_dim": int(wavefunction_dim),
            "splits": dict(sorted(splits.items())),
            "sources": {
                **{f"OMat24/{item['name']}": int(item["selected_unique"])
                   for item in metadata.get("omat24", {}).get("corpora", [])},
                **{str(name): int(count)
                   for name, count in dict(large_info.get("sources", {})).items()},
            },
            "missing_sources": missing,
            "checksum_mismatches": mismatched,
            "embedded_large": large_embedded,
            "embedded_omat24": omat_embedded,
            "materialized_omat24": omat_materialized,
            "omat24_storage": omat_storage,
            "embedded_errors": embedded_errors,
            "source_files": len(file_paths),
            "sha256": sha256_file(str(composite)) if verify_sources else None,
        }
