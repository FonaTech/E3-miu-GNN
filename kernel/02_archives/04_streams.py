

@dataclass
class CompositeStreamPlan:
    """Bounded-memory index for an OMat24-Parquet + canonical-HDF5 corpus."""

    path: str
    omat_root: str
    source_files: Tuple[str, ...]
    source_orders: np.ndarray
    row_indices: np.ndarray
    split_codes: np.ndarray
    omat_atom_counts: np.ndarray
    large_plan: HDF5StreamPlan
    mode: str
    train_omat_indices: np.ndarray
    val_omat_indices: np.ndarray
    train_large_indices: np.ndarray
    val_large_indices: np.ndarray
    elements: Tuple[int, ...]
    label_counts: Dict[str, int]
    split_info: Dict[str, Any]
    omat_embedded: bool = False
    omat_materialized: bool = False
    omat_packed: bool = False
    embedded_shard_names: Tuple[str, ...] = ()


class _HDF5ByteStream(io.RawIOBase):
    """Seekable read-only file facade over one embedded HDF5 byte dataset."""

    def __init__(self, dataset: Any) -> None:
        super().__init__()
        self._dataset = dataset
        self._position = 0
        self._size = int(dataset.shape[0])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return int(self._position)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        value = int(offset)
        if whence == io.SEEK_CUR:
            value += self._position
        elif whence == io.SEEK_END:
            value += self._size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Unsupported seek mode: {whence}")
        self._position = max(0, min(self._size, value))
        return int(self._position)

    def read(self, size: int = -1) -> bytes:
        if size is None or int(size) < 0:
            count = self._size - self._position
        else:
            count = min(int(size), self._size - self._position)
        if count <= 0:
            return b""
        start = int(self._position)
        end = start + int(count)
        self._position = end
        return np.asarray(self._dataset[start:end], dtype=np.uint8).tobytes()

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _deterministic_subsample_indices(
    indices: np.ndarray, fraction: float, seed: int, namespace: str
) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if float(fraction) >= 1.0 or values.size <= 2:
        return values
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    target = max(2, int(round(values.size * float(fraction))))
    rng = np.random.default_rng(
        int(hashlib.sha256(f"{namespace}|{seed}".encode()).hexdigest()[:16], 16)
    )
    sampled = np.sort(rng.choice(values, size=target, replace=False))
    if values.size < np.iinfo(np.uint32).max:
        return sampled.astype(np.uint32, copy=False)
    return sampled.astype(np.int64, copy=False)


def _flatnonzero_uint32(mask: np.ndarray, *, chunk_size: int = 8_000_000) -> np.ndarray:
    """Return large selector indices without an intermediate int64 full index."""
    values = np.asarray(mask, dtype=np.bool_).reshape(-1)
    if values.size >= np.iinfo(np.uint32).max:
        raise ValueError("Composite selector exceeds uint32 index capacity")
    output = np.empty((int(np.count_nonzero(values)),), dtype=np.uint32)
    cursor = 0
    step = max(1, int(chunk_size))
    for start in range(0, int(values.size), step):
        local = np.flatnonzero(values[start:start + step]).astype(np.uint32)
        end = cursor + int(local.size)
        output[cursor:end] = local + np.uint32(start)
        cursor = end
    return output


def prepare_composite_stream_plan(
    path: str,
    *,
    mode: str,
    val_fraction: float,
    seed: int,
    sample_fraction: float = 1.0,
) -> CompositeStreamPlan:
    """Load Plus/Max selectors while numerical arrays remain disk-resident."""
    composite = Path(path).expanduser().resolve()
    with h5py.File(composite, "r") as handle:
        if str(handle.attrs.get("schema_version", "")) != COMPOSITE_HDF5_SCHEMA_VERSION:
            raise ValueError("Unsupported composite HDF5 schema")
        omat = handle["sources/omat24"]
        omat_embedded = bool(omat.attrs.get("embedded", False))
        omat_storage = str(omat.attrs.get("storage", ""))
        omat_packed = omat_storage == OMAT24_PACKED_SCHEMA_VERSION
        omat_materialized = bool(omat.attrs.get("materialized", False)) or (
            omat_storage in {
                OMAT24_MATERIALIZED_SCHEMA_VERSION, OMAT24_PACKED_SCHEMA_VERSION
            }
        )
        omat_root = (
            _resolve_composite_source(composite, str(omat.attrs.get("root", ".")))
            if not omat_embedded
            else composite.parent
        )
        relative_source_files = tuple(
            str(value) for value in omat["file_paths"].asstr()[:]
        )
        source_files = (
            relative_source_files
            if omat_embedded
            else tuple(str((omat_root / value).resolve()) for value in relative_source_files)
        )
        embedded_shard_names: Tuple[str, ...] = ()
        if omat_embedded and not omat_packed:
            payload = omat.get("embedded_parquet")
            if payload is None or "shard_names" not in payload:
                raise ValueError("Embedded OMat24 payload is missing shard_names")
            embedded_shard_names = tuple(
                str(value) for value in payload["shard_names"].asstr()[:]
            )
            if len(embedded_shard_names) != len(source_files):
                raise ValueError("Embedded OMat24 shard count does not match file_paths")
        source_orders = np.asarray(handle["selection/source_order"][:], dtype=np.uint16)
        row_indices = np.asarray(handle["selection/row_index"][:], dtype=np.uint32)
        split_codes = np.asarray(handle["selection/split_code"][:], dtype=np.uint8)
        omat_atom_counts = np.asarray(handle["selection/atom_count"][:], dtype=np.uint16)
        large_group = handle["sources/neo_large"]
        large_embedded = bool(large_group.attrs.get("embedded", False))
        large_path = (
            composite
            if large_embedded
            else _resolve_composite_source(composite, str(large_group.attrs["path"]))
        )
        metadata = json.loads(str(handle.attrs.get("metadata_json", "{}")))
    for source in (() if omat_embedded else source_files) + (str(large_path),):
        if not Path(source).is_file():
            raise FileNotFoundError(f"Composite source is unavailable: {source}")

    selected_mode = str(mode).strip().lower()
    if selected_mode not in {"base", "response", "joint"}:
        raise ValueError(f"Unsupported composite training mode: {mode!r}")
    omat_train = _flatnonzero_uint32(split_codes == 0)
    omat_val = _flatnonzero_uint32(split_codes == 1)
    if selected_mode == "response":
        omat_train = np.zeros((0,), dtype=np.int64)
        omat_val = np.zeros((0,), dtype=np.int64)
    elif float(sample_fraction) < 1.0:
        omat_train = _deterministic_subsample_indices(
            omat_train, sample_fraction, seed, f"{composite}:omat-train"
        )
        omat_val = _deterministic_subsample_indices(
            omat_val, sample_fraction, seed, f"{composite}:omat-val"
        )

    large_plan = prepare_hdf5_stream_plan(
        str(large_path), val_fraction=val_fraction, seed=seed,
        sample_fraction=1.0, sample_seed=seed,
    )
    large_masks = large_plan.label_masks
    large_roles = np.asarray(
        [
            _large_curriculum_role(large_masks, index)[1]
            for index in range(len(large_plan.group_ids))
        ],
        dtype=object,
    )
    large_train = np.asarray(
        [int(index) for index in large_plan.train_indices
         if _curriculum_role_matches(str(large_roles[int(index)]), selected_mode)],
        dtype=np.int64,
    )
    large_val = np.asarray(
        [int(index) for index in large_plan.val_indices
         if _curriculum_role_matches(str(large_roles[int(index)]), selected_mode)],
        dtype=np.int64,
    )
    if float(sample_fraction) < 1.0:
        large_train = _deterministic_subsample_indices(
            large_train, sample_fraction, seed, f"{composite}:large-train:{selected_mode}"
        )
        large_val = _deterministic_subsample_indices(
            large_val, sample_fraction, seed, f"{composite}:large-val:{selected_mode}"
        )
    if selected_mode == "response" and (large_train.size == 0 or large_val.size == 0):
        raise ValueError("Composite response role has no train/validation records")
    if selected_mode != "response" and (omat_train.size + large_train.size == 0):
        raise ValueError("Composite stage has no training records")

    elements = set(int(value) for value in large_plan.elements)
    elements.update(
        int(value) for value in metadata.get("omat24", {}).get("elements", [])
    )
    label_counts = dict(metadata.get("neo_large", {}).get("labels", {}))
    omat_selected = int(omat_train.size + omat_val.size)
    if selected_mode != "response":
        for name in ("energy", "forces", "stress"):
            label_counts[name] = int(label_counts.get(name, 0)) + omat_selected
    split_info = {
        "strategy": "composite_metadata_curriculum",
        "curriculum_mode": selected_mode,
        "train_structures": int(omat_train.size + large_train.size),
        "val_structures": int(omat_val.size + large_val.size),
        "train_omat24": int(omat_train.size),
        "val_omat24": int(omat_val.size),
        "train_large": int(large_train.size),
        "val_large": int(large_val.size),
        "test_structures_excluded": int(np.count_nonzero(split_codes == 2)),
        "group_overlap": [],
        "streaming": True,
    }
    return CompositeStreamPlan(
        path=str(composite), omat_root=str(omat_root), source_files=source_files,
        source_orders=source_orders, row_indices=row_indices, split_codes=split_codes,
        omat_atom_counts=omat_atom_counts,
        large_plan=large_plan, mode=selected_mode,
        train_omat_indices=omat_train, val_omat_indices=omat_val,
        train_large_indices=large_train, val_large_indices=large_val,
        elements=tuple(sorted(elements)), label_counts={str(k): int(v) for k, v in label_counts.items()},
        split_info=split_info,
        omat_embedded=omat_embedded,
        omat_materialized=omat_materialized,
        omat_packed=omat_packed,
        embedded_shard_names=embedded_shard_names,
    )


class _CompositeAtomCountView:
    """Expose selected atom counts without copying all OMat24 selectors."""

    def __init__(
        self,
        plan: CompositeStreamPlan,
        omat_indices: np.ndarray,
        large_indices: np.ndarray,
    ) -> None:
        self._omat_source = plan.omat_atom_counts
        self._omat_indices = omat_indices
        self._large_counts = (
            plan.large_plan.atom_ptr[large_indices + 1]
            - plan.large_plan.atom_ptr[large_indices]
        ).astype(np.int64, copy=False)
        self._omat_size = int(omat_indices.size)
        self.size = self._omat_size + int(large_indices.size)
        self.shape = (self.size,)
        self.dtype = np.dtype(np.int64)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            index = int(key)
            if index < 0:
                index += self.size
            if not 0 <= index < self.size:
                raise IndexError(index)
            if index < self._omat_size:
                return int(self._omat_source[int(self._omat_indices[index])])
            return int(self._large_counts[index - self._omat_size])
        if isinstance(key, slice):
            start, stop, step = key.indices(self.size)
            if step != 1:
                return self[np.arange(start, stop, step, dtype=np.int64)]
            parts: List[np.ndarray] = []
            omat_end = min(stop, self._omat_size)
            if start < omat_end:
                parts.append(
                    np.asarray(
                        self._omat_source[self._omat_indices[start:omat_end]],
                        dtype=np.int64,
                    )
                )
            large_start = max(start, self._omat_size)
            if large_start < stop:
                parts.append(
                    np.asarray(
                        self._large_counts[
                            large_start - self._omat_size:stop - self._omat_size
                        ],
                        dtype=np.int64,
                    )
                )
            if not parts:
                return np.empty((0,), dtype=np.int64)
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        indices = np.asarray(key, dtype=np.int64)
        flat = indices.reshape(-1).copy()
        flat[flat < 0] += self.size
        if np.any((flat < 0) | (flat >= self.size)):
            raise IndexError("Composite atom-count index is out of range")
        result = np.empty(flat.shape, dtype=np.int64)
        omat_mask = flat < self._omat_size
        if np.any(omat_mask):
            result[omat_mask] = self._omat_source[
                self._omat_indices[flat[omat_mask]]
            ]
        if np.any(~omat_mask):
            result[~omat_mask] = self._large_counts[
                flat[~omat_mask] - self._omat_size
            ]
        return result.reshape(indices.shape)

    def sum(
        self,
        axis: Optional[int] = None,
        dtype: Optional[np.dtype] = None,
        out: Any = None,
        keepdims: bool = False,
        initial: Any = None,
        where: Any = True,
    ) -> Any:
        if axis not in (None, 0, -1):
            raise ValueError("atom-count view is one-dimensional")
        if out is not None or where is not True:
            chunks = [
                self[start:start + 1_000_000]
                for start in range(0, self.size, 1_000_000)
            ]
            values = (
                np.concatenate(chunks)
                if chunks else np.empty((0,), dtype=np.int64)
            )
            return values.sum(
                axis=axis, dtype=dtype, out=out, keepdims=keepdims,
                initial=initial, where=where,
            )
        total = 0 if initial is None else initial
        for start in range(0, self.size, 1_000_000):
            total += np.sum(
                self[start:start + 1_000_000], dtype=dtype or np.int64
            )
        if keepdims:
            return np.asarray([total], dtype=dtype or np.int64)
        return total


class _CompositeRoleSequence:
    """Lazy curriculum labels retained for API compatibility."""

    def __init__(self, foundation_count: int, response_count: int) -> None:
        self.foundation_count = int(foundation_count)
        self.response_count = int(response_count)
        self.size = self.foundation_count + self.response_count
        self.shape = (self.size,)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            index = int(key)
            if index < 0:
                index += self.size
            if not 0 <= index < self.size:
                raise IndexError(index)
            return "foundation" if index < self.foundation_count else "response"
        if isinstance(key, slice):
            start, stop, step = key.indices(self.size)
            indices = np.arange(start, stop, step, dtype=np.int64)
        else:
            indices = np.asarray(key, dtype=np.int64)
            indices = np.where(indices < 0, indices + self.size, indices)
            if np.any((indices < 0) | (indices >= self.size)):
                raise IndexError("Composite curriculum-role index is out of range")
        values = np.full(np.asarray(indices).shape, "response", dtype=object)
        values[np.asarray(indices) < self.foundation_count] = "foundation"
        return values


class CompositeAtomicDataDataset(Dataset):
    """Random-access streamed graphs from OMat24 Parquet and Neo Large HDF5."""

    def __init__(
        self,
        plan: CompositeStreamPlan,
        omat_indices: Sequence[int],
        large_indices: Sequence[int],
        *,
        z_table: AtomicNumberTable,
        cutoff: float,
        topology_cache: Optional[str] = None,
        evaluate_observed: bool = False,
    ) -> None:
        self.plan = plan
        self.evaluate_observed = evaluate_observed
        self.omat_indices = np.asarray(omat_indices, dtype=np.uint32)
        self.large_indices = np.asarray(large_indices, dtype=np.int64)
        self.z_table = z_table
        self.cutoff = float(cutoff)
        self._parquet_handles: Dict[int, Any] = {}
        self._embedded_streams: Dict[int, _HDF5ByteStream] = {}
        self._parquet_streams: Dict[int, Dict[str, Any]] = {}
        self._large_handle = None
        self._handle_pid: Optional[int] = None
        self.topology_cache = str(topology_cache or "")
        self._topology_view: Optional[_TopologyCacheView] = None
        self.curriculum_roles = _CompositeRoleSequence(
            int(self.omat_indices.size), int(self.large_indices.size)
        )
        self.atom_counts = _CompositeAtomCountView(
            plan, self.omat_indices, self.large_indices
        )
        self._global_ids = _CompositeGlobalIdSequence(
            self.omat_indices,
            self.large_indices,
            large_offset=int(plan.source_orders.size),
        )
        self.edge_counts = None
        if self.topology_cache:
            self.attach_topology_cache(self.topology_cache)

    def __len__(self) -> int:
        return int(self.omat_indices.size + self.large_indices.size)

    def _ensure_handles(self) -> None:
        pid = os.getpid()
        if self._handle_pid == pid and self._large_handle is not None:
            return
        self._close_source_handles()
        self._large_handle = h5py.File(self.plan.large_plan.path, "r")
        if self.topology_cache and self._topology_view is None:
            self.attach_topology_cache(self.topology_cache)
        self._handle_pid = pid

    def attach_topology_cache(self, path: str) -> None:
        """Attach a cache whose global id space covers this dataset exactly."""
        requested_path = str(path or "")
        if (
            self._topology_view is not None
            and requested_path
            and self.topology_cache == requested_path
        ):
            return
        if self._topology_view is not None:
            self._topology_view.close()
        self.topology_cache = requested_path
        self._topology_view = (
            _TopologyCacheView(self.topology_cache, self._global_ids)
            if self.topology_cache else None
        )
        self.edge_counts = (
            self._topology_view.edge_counts
            if self._topology_view is not None else None
        )

    def _parquet_file(self, source_order: int) -> Any:
        handle = self._parquet_handles.get(int(source_order))
        if handle is None:
            source_index = int(source_order)
            if self.plan.omat_embedded:
                if self._large_handle is None:
                    raise RuntimeError("Embedded OMat24 handle is not open")
                payload = self._large_handle["sources/omat24/embedded_parquet"]
                shard_name = self.plan.embedded_shard_names[source_index]
                stream = _HDF5ByteStream(payload["shards"][shard_name])
                self._embedded_streams[source_index] = stream
                handle = _pyarrow_parquet.ParquetFile(stream)
            else:
                handle = _pyarrow_parquet.ParquetFile(
                    self.plan.source_files[source_index]
                )
            self._parquet_handles[int(source_order)] = handle
        return handle

    def _parquet_row(self, source_order: int, row_index: int) -> Dict[str, Any]:
        source = int(source_order)
        target = int(row_index)
        if self.plan.omat_materialized:
            state = self._parquet_streams.get(source)
            if state is None or (
                state.get("access_mode") == "stream"
                and target < int(state.get("batch_start", 0))
            ):
                parquet = self._parquet_file(source)
                counts = np.asarray(
                    [
                        parquet.metadata.row_group(index).num_rows
                        for index in range(parquet.metadata.num_row_groups)
                    ],
                    dtype=np.int64,
                )
                if counts.size and int(np.max(counts)) <= 16_384:
                    state = {
                        "access_mode": "row_group",
                        "row_group_offsets": np.concatenate((
                            np.zeros((1,), dtype=np.int64),
                            np.cumsum(counts, dtype=np.int64),
                        )),
                        "row_group": -1,
                        "table": None,
                    }
                else:
                    # Identity shards retain their exact source bytes and may
                    # contain one very large row group. Stream small batches in
                    # selector order instead of materializing that group in RAM.
                    state = {
                        "access_mode": "stream",
                        "iterator": parquet.iter_batches(
                            batch_size=2048,
                            columns=list(OMAT24_PARQUET_COLUMNS),
                        ),
                        "next_start": 0,
                        "batch_start": 0,
                        "batch": None,
                    }
                self._parquet_streams[source] = state
            if state["access_mode"] == "row_group":
                offsets = state["row_group_offsets"]
                if target < 0 or target >= int(offsets[-1]):
                    raise IndexError(
                        f"Parquet row {target} is outside materialized shard {source}"
                    )
                row_group = int(np.searchsorted(offsets, target, side="right") - 1)
                if int(state["row_group"]) != row_group:
                    state["table"] = self._parquet_file(source).read_row_group(
                        row_group, columns=list(OMAT24_PARQUET_COLUMNS)
                    )
                    state["row_group"] = row_group
                local = target - int(offsets[row_group])
                return state["table"].slice(local, 1).to_pylist()[0]

            while True:
                batch = state.get("batch")
                start = int(state["batch_start"])
                if batch is not None and start <= target < start + len(batch):
                    return batch.slice(target - start, 1).to_pylist()[0]
                try:
                    batch = next(state["iterator"])
                except StopIteration as exc:
                    raise IndexError(
                        f"Parquet row {target} is outside materialized shard {source}"
                    ) from exc
                state["batch_start"] = int(state["next_start"])
                state["next_start"] = int(state["next_start"]) + len(batch)
                state["batch"] = batch

        state = self._parquet_streams.get(source)
        if state is None or target < int(state.get("batch_start", 0)):
            state = {
                "iterator": self._parquet_file(source).iter_batches(
                    batch_size=2048, columns=list(OMAT24_PARQUET_COLUMNS)
                ),
                "next_start": 0,
                "batch_start": 0,
                "batch": None,
            }
            self._parquet_streams[source] = state
        while True:
            batch = state.get("batch")
            start = int(state["batch_start"])
            if batch is not None and start <= target < start + len(batch):
                return batch.slice(target - start, 1).to_pylist()[0]
            try:
                batch = next(state["iterator"])
            except StopIteration as exc:
                raise IndexError(
                    f"Parquet row {target} is outside source shard {source}"
                ) from exc
            state["batch_start"] = int(state["next_start"])
            state["next_start"] = int(state["next_start"]) + len(batch)
            state["batch"] = batch

    def _configuration_at(self, position: int) -> Configuration:
        if position < self.omat_indices.size:
            selector = int(self.omat_indices[position])
            if self.plan.omat_packed:
                packed = self._large_handle["sources/omat24/packed"]
                start = int(packed["atom_ptr"][selector])
                end = int(packed["atom_ptr"][selector + 1])
                material_id = str(packed["material_id"].asstr()[selector])
                configuration_id = str(
                    packed["configuration_id"].asstr()[selector]
                )
                source_order = int(self.plan.source_orders[selector])
                source_row = int(packed["source_row_index"][selector])
                corpus_name = _omat24_corpus_name_from_path(
                    self.plan.source_files[source_order]
                )
                raw_method = str(self._large_handle["sources/omat24"].attrs.get(
                    "method_id", "PBE+U"
                ))
                if raw_method.startswith("OMat24/"):
                    raw_method = raw_method.split("/", 1)[1]
                method_id = f"OMat24:{raw_method}"
                props: Dict[str, Any] = {
                    "energy": float(packed["energy"][selector]),
                    "forces": np.asarray(packed["forces"][start:end], dtype=np.float64),
                    "stress": np.asarray(packed["stress"][selector], dtype=np.float64),
                    "stress_volume_normalized": float(
                        packed["stress_volume_normalized"][selector]
                    ),
                    "method_id": method_id,
                    "source": f"OMat24/{corpus_name}",
                    "group_id": f"OMat24:{material_id}",
                    "system_id": material_id,
                    "sample_id": f"OMat24:{configuration_id}",
                    "parent_id": material_id,
                    "domain": "periodic",
                    "provenance_id": (
                        f"ColabFit:{corpus_name}:{configuration_id}:"
                        f"packed:{source_order}:{source_row}"
                    ),
                    "energy_reference": "OMat24:VASP-PBE+U:absolute",
                    "dataset_role": "l1-foundation",
                    "curriculum_role": "base+joint",
                }
                return Configuration(
                    atomic_numbers=np.asarray(
                        packed["atomic_numbers"][start:end], dtype=int
                    ),
                    positions=np.asarray(packed["positions"][start:end], dtype=np.float64),
                    properties=props,
                    property_weights={
                        "energy": 1.0, "forces": 1.0, "stress": 1.0,
                        "stress_volume_normalized": 1.0,
                    },
                    cell=np.asarray(packed["cell"][selector], dtype=np.float64),
                    pbc=tuple(bool(value) for value in packed["pbc"][selector]),
                    head=method_id,
                )
            source_order = int(self.plan.source_orders[selector])
            row_index = int(self.plan.row_indices[selector])
            row = self._parquet_row(source_order, row_index)
            corpus_name = _omat24_corpus_name_from_path(
                self.plan.source_files[source_order]
            )
            return _omat24_configuration_from_row(row, corpus_name=corpus_name)
        index = int(self.large_indices[position - self.omat_indices.size])
        cfg = _read_hdf5_configuration_at(
            self._large_handle, self.plan.large_plan, index, include_labels=True
        )
        role, curriculum = _large_curriculum_role(
            self.plan.large_plan.label_masks, index
        )
        cfg.properties["dataset_role"] = role
        cfg.properties["curriculum_role"] = curriculum
        if not self.evaluate_observed and self.plan.mode in {"response", "joint"} and "energy" in cfg.properties:
            cfg.property_weights["energy"] = 0.0
        return cfg

    def _packed_configurations_at(
        self, selectors: Sequence[int]
    ) -> Dict[int, Configuration]:
        """Read packed OMat24 rows in contiguous atom spans.

        Packed arrays are already in selector order.  Grouping adjacent atom
        pointers into one HDF5 slice avoids one HDF5 read per field per row and
        never constructs Arrow/Python row objects.
        """
        if not self.plan.omat_packed:
            return {}
        packed = self._large_handle["sources/omat24/packed"]
        values = np.asarray(selectors, dtype=np.int64).reshape(-1)
        if values.size == 0:
            return {}
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        if np.any(sorted_values < 0) or np.any(
            sorted_values >= int(packed["atom_ptr"].shape[0]) - 1
        ):
            raise IndexError("Packed OMat24 selector is outside atom_ptr")
        starts = np.asarray(packed["atom_ptr"][sorted_values.tolist()], dtype=np.int64)
        ends = np.asarray(
            packed["atom_ptr"][(sorted_values + 1).tolist()], dtype=np.int64
        )
        numbers_by_selector: Dict[int, np.ndarray] = {}
        positions_by_selector: Dict[int, np.ndarray] = {}
        forces_by_selector: Dict[int, np.ndarray] = {}
        cursor = 0
        while cursor < values.size:
            run_end = cursor + 1
            while run_end < values.size and starts[run_end] == ends[run_end - 1]:
                run_end += 1
            atom_start = int(starts[cursor])
            atom_end = int(ends[run_end - 1])
            numbers = np.asarray(
                packed["atomic_numbers"][atom_start:atom_end], dtype=int
            )
            positions = np.asarray(
                packed["positions"][atom_start:atom_end], dtype=np.float64
            )
            forces = np.asarray(
                packed["forces"][atom_start:atom_end], dtype=np.float64
            )
            local = 0
            for offset in range(cursor, run_end):
                count = int(ends[offset] - starts[offset])
                selector = int(sorted_values[offset])
                right = local + count
                numbers_by_selector[selector] = numbers[local:right]
                positions_by_selector[selector] = positions[local:right]
                forces_by_selector[selector] = forces[local:right]
                local = right
            cursor = run_end
        energies = np.asarray(packed["energy"][sorted_values.tolist()], dtype=np.float64)
        cells = np.asarray(packed["cell"][sorted_values.tolist()], dtype=np.float64)
        pbc_values = np.asarray(packed["pbc"][sorted_values.tolist()], dtype=np.bool_)
        stresses = np.asarray(packed["stress"][sorted_values.tolist()], dtype=np.float64)
        normalized = np.asarray(
            packed["stress_volume_normalized"][sorted_values.tolist()], dtype=np.bool_
        )
        configuration_ids = [
            str(value)
            for value in packed["configuration_id"].asstr()[sorted_values.tolist()]
        ]
        material_ids = [
            str(value)
            for value in packed["material_id"].asstr()[sorted_values.tolist()]
        ]
        raw_method = str(self._large_handle["sources/omat24"].attrs.get(
            "method_id", "PBE+U"
        ))
        if raw_method.startswith("OMat24/"):
            raw_method = raw_method.split("/", 1)[1]
        method_id = f"OMat24:{raw_method}"
        output: Dict[int, Configuration] = {}
        for offset, selector in enumerate(sorted_values):
            key = int(selector)
            source_order = int(self.plan.source_orders[key])
            corpus_name = _omat24_corpus_name_from_path(
                self.plan.source_files[source_order]
            )
            material_id = material_ids[offset]
            props: Dict[str, Any] = {
                "energy": float(energies[offset]),
                "forces": forces_by_selector[key],
                "stress": stresses[offset],
                "stress_volume_normalized": float(normalized[offset]),
                "method_id": method_id,
                "source": f"OMat24/{corpus_name}",
                "group_id": f"OMat24:{material_id}",
                "system_id": material_id,
                "sample_id": f"OMat24:{configuration_ids[offset]}",
                "parent_id": material_id,
                "domain": "periodic",
                "provenance_id": (
                    f"ColabFit:{corpus_name}"
                    f":{configuration_ids[offset]}:packed:"
                    f"{source_order}:"
                    f"{int(packed['source_row_index'][key])}"
                ),
                "energy_reference": "OMat24:VASP-PBE+U:absolute",
                "dataset_role": "l1-foundation",
                "curriculum_role": "base+joint",
            }
            output[key] = Configuration(
                atomic_numbers=numbers_by_selector[key],
                positions=positions_by_selector[key],
                properties=props,
                property_weights={
                    "energy": 1.0, "forces": 1.0, "stress": 1.0,
                    "stress_volume_normalized": 1.0,
                },
                cell=cells[offset],
                pbc=tuple(bool(value) for value in pbc_values[offset]),
                head=method_id,
            )
        return output

    def __getitem__(self, item: int) -> AtomicData:
        self._ensure_handles()
        position = int(item)
        topology = (
            self._topology_view.topology(position)
            if self._topology_view is not None else None
        )
        return _apply_vacuum_policy(self, [AtomicData.from_config(
            self._configuration_at(position),
            z_table=self.z_table,
            cutoff=self.cutoff,
            topology=topology,
        )])[0]

    def __getitems__(self, items: Sequence[int]) -> List[AtomicData]:
        self._ensure_handles()
        positions = [int(item) for item in items]
        packed_positions = [
            position for position in positions if position < self.omat_indices.size
        ]
        packed_configs = self._packed_configurations_at([
            int(self.omat_indices[position]) for position in packed_positions
        ])
        topologies = (
            self._topology_view.topologies(positions)
            if self._topology_view is not None
            else [None] * len(positions)
        )
        output: List[AtomicData] = []
        for position, topology in zip(positions, topologies):
            if position < self.omat_indices.size and self.plan.omat_packed:
                cfg = packed_configs[int(self.omat_indices[position])]
            else:
                cfg = self._configuration_at(position)
            output.append(AtomicData.from_config(
                cfg, z_table=self.z_table, cutoff=self.cutoff, topology=topology
            ))
        return _apply_vacuum_policy(self, output)

    def _close_source_handles(self) -> None:
        large_handle = getattr(self, "_large_handle", None)
        if large_handle is not None:
            try:
                large_handle.close()
            except Exception:
                pass
        if hasattr(self, "_large_handle"):
            self._large_handle = None
        getattr(self, "_parquet_handles", {}).clear()
        getattr(self, "_embedded_streams", {}).clear()
        getattr(self, "_parquet_streams", {}).clear()
        self._handle_pid = None

    def close(self) -> None:
        self._close_source_handles()
        topology_view = getattr(self, "_topology_view", None)
        if topology_view is not None:
            topology_view.close()
            self._topology_view = None
        self.edge_counts = None

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_parquet_handles"] = {}
        state["_embedded_streams"] = {}
        state["_parquet_streams"] = {}
        state["_large_handle"] = None
        state["_topology_view"] = None
        state["edge_counts"] = None
        state["_handle_pid"] = None
        return state

    def __del__(self) -> None:
        self.close()
