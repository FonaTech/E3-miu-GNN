

def _default_topology_cache_directory() -> Path:
    configured = os.environ.get("E3MU_GRAPH_CACHE_DIR", "").strip()
    return (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".cache" / "e3mu" / "graph_topology"
    )


def build_hdf5_topology_cache(
    plan: HDF5StreamPlan,
    *,
    cutoff: float,
    cache_directory: str = "",
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """Build or reuse an exact disk topology cache with bounded working memory."""
    spec, selected = _topology_cache_spec(plan, cutoff)
    cache_root = (
        Path(cache_directory).expanduser()
        if str(cache_directory).strip()
        else _default_topology_cache_directory()
    ).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        json.dumps(spec, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    cache_path = cache_root / f"{Path(plan.path).stem}.{key}.h5"
    spec_json = json.dumps(spec, sort_keys=True)

    def valid_cache(candidate: Path) -> bool:
        try:
            with h5py.File(candidate, "r") as handle:
                return bool(
                    str(handle.attrs.get("spec_json", "")) == spec_json
                    and str(handle.attrs.get("storage_layout", ""))
                    == "contiguous-mmap-v1"
                    and int(handle["global_indices"].shape[0]) == int(selected.size)
                    and int(handle["edge_ptr"].shape[0]) == int(selected.size) + 1
                    and int(handle["edge_ptr"][-1]) == int(handle["edge_index"].shape[0])
                    and str(handle.attrs.get("shift_storage", ""))
                    == "per-structure-bitwise-dictionary-v1"
                    and "shift_nonzero_local_indices" in handle
                    and "shift_codes" in handle
                    and "shift_unique_values" in handle
                    and int(handle["shift_nonzero_local_indices"].shape[0])
                    == int(handle["shift_codes"].shape[0])
                    and "shift_ptr" in handle
                    and int(handle["shift_ptr"].shape[0]) == int(selected.size) + 1
                    and int(handle["shift_ptr"][-1])
                    == int(handle["shift_nonzero_local_indices"].shape[0])
                    and "shift_value_ptr" in handle
                    and int(handle["shift_value_ptr"].shape[0])
                    == int(selected.size) + 1
                    and int(handle["shift_value_ptr"][-1])
                    == int(handle["shift_unique_values"].shape[0])
                    and int(handle.attrs.get("max_edges_per_structure", -1)) >= 0
                    and int(handle.attrs.get("max_unique_shifts_per_structure", -1)) >= 0
                    and (
                        int(handle["edge_index"].shape[0]) == 0
                        or handle["edge_index"].chunks is None
                    )
                    and (
                        int(handle["shift_nonzero_local_indices"].shape[0]) == 0
                        or (
                            handle["shift_nonzero_local_indices"].chunks is None
                            and handle["shift_codes"].chunks is None
                        )
                    )
                    and (
                        int(handle["shift_unique_values"].shape[0]) == 0
                        or handle["shift_unique_values"].chunks is None
                    )
                )
        except Exception:
            return False

    if cache_path.exists() and valid_cache(cache_path):
        size_mib = cache_path.stat().st_size / (1024.0 * 1024.0)
        log(
            f"[{_now()}] Reusing disk topology cache: {cache_path} "
            f"({size_mib:.1f} MiB)."
        )
        return str(cache_path)
    if cache_path.exists():
        cache_path.unlink()

    temporary = cache_path.with_name(
        f"{cache_path.name}.building-{os.getpid()}"
    )
    optimized = cache_path.with_name(
        f"{cache_path.name}.contiguous-{os.getpid()}"
    )
    temporary.unlink(missing_ok=True)
    optimized.unlink(missing_ok=True)
    total = int(selected.size)
    log(
        f"[{_now()}] Building streamed topology cache for {total} structures "
        f"(cutoff={float(cutoff):g}) ..."
    )
    if progress is not None:
        progress(
            {
                "type": "prep",
                "task": "Build disk topology cache",
                "overall_frac": 0.05,
                "current": 0,
                "total": total,
                "stage": "neighbor_list",
            }
        )
    started = time.perf_counter()
    try:
        with h5py.File(plan.path, "r") as source, h5py.File(temporary, "w") as output:
            output.attrs["spec_json"] = spec_json
            output.attrs["created_at"] = _now()
            output.create_dataset("global_indices", data=selected, compression="gzip")
            edge_ptr = np.zeros((total + 1,), dtype=np.int64)
            atom_counts = np.empty((total,), dtype=np.int32)
            edge_counts = np.empty((total,), dtype=np.int64)
            shift_nonzero_counts = np.empty((total,), dtype=np.int64)
            shift_unique_counts = np.empty((total,), dtype=np.int64)
            edge_dataset = output.create_dataset(
                "edge_index",
                shape=(0, 2),
                maxshape=(None, 2),
                dtype=np.int32,
                chunks=(65536, 2),
                compression="lzf",
                shuffle=True,
            )
            shift_index_dataset = output.create_dataset(
                "shift_nonzero_local_indices",
                shape=(0,),
                maxshape=(None,),
                dtype=np.uint64,
                chunks=(65536,),
                compression="lzf",
                shuffle=True,
            )
            shift_code_dataset = output.create_dataset(
                "shift_codes",
                shape=(0,),
                maxshape=(None,),
                dtype=np.uint64,
                chunks=(65536,),
                compression="lzf",
                shuffle=True,
            )
            shift_value_dataset = output.create_dataset(
                "shift_unique_values",
                shape=(0, 3),
                maxshape=(None, 3),
                dtype=np.float64,
                chunks=(65536, 3),
                compression="lzf",
                shuffle=True,
            )
            edge_buffer: List[np.ndarray] = []
            shift_index_buffer: List[np.ndarray] = []
            shift_code_buffer: List[np.ndarray] = []
            shift_value_buffer: List[np.ndarray] = []
            buffered_edges = 0
            written_edges = 0
            written_nonzero_shifts = 0
            written_unique_shifts = 0

            def flush() -> None:
                nonlocal buffered_edges, written_edges
                nonlocal written_nonzero_shifts, written_unique_shifts
                if buffered_edges <= 0:
                    return
                edges = np.concatenate(edge_buffer, axis=0)
                new_end = written_edges + int(edges.shape[0])
                edge_dataset.resize((new_end, 2))
                edge_dataset[written_edges:new_end] = edges
                if shift_index_buffer:
                    local_indices = np.concatenate(shift_index_buffer)
                    codes = np.concatenate(shift_code_buffer)
                    new_shift_end = written_nonzero_shifts + int(local_indices.size)
                    shift_index_dataset.resize((new_shift_end,))
                    shift_code_dataset.resize((new_shift_end,))
                    shift_index_dataset[written_nonzero_shifts:new_shift_end] = local_indices
                    shift_code_dataset[written_nonzero_shifts:new_shift_end] = codes
                    written_nonzero_shifts = new_shift_end
                if shift_value_buffer:
                    unique_values = np.concatenate(shift_value_buffer, axis=0)
                    new_value_end = written_unique_shifts + int(unique_values.shape[0])
                    shift_value_dataset.resize((new_value_end, 3))
                    shift_value_dataset[written_unique_shifts:new_value_end] = unique_values
                    written_unique_shifts = new_value_end
                written_edges = new_end
                edge_buffer.clear()
                shift_index_buffer.clear()
                shift_code_buffer.clear()
                shift_value_buffer.clear()
                buffered_edges = 0

            emit_every = max(1, min(100, total // 20 or 1))
            for row, raw_index in enumerate(selected):
                if stop_flag is not None and stop_flag():
                    return None
                cfg = _read_hdf5_configuration_at(
                    source, plan, int(raw_index), include_labels=False
                )
                edge_index, shifts = _configuration_neighbor_topology(
                    cfg, cutoff=float(cutoff)
                )
                count = int(edge_index.shape[1])
                atom_counts[row] = int(len(cfg.atomic_numbers))
                edge_counts[row] = count
                local_indices, shift_codes, unique_shifts = (
                    _encode_bitwise_shift_dictionary(shifts)
                )
                shift_nonzero_counts[row] = int(local_indices.size)
                shift_unique_counts[row] = int(unique_shifts.shape[0])
                edge_ptr[row + 1] = edge_ptr[row] + count
                if count:
                    edge_buffer.append(
                        np.asarray(edge_index.T, dtype=np.int32)
                    )
                    if local_indices.size:
                        shift_index_buffer.append(local_indices)
                        shift_code_buffer.append(shift_codes)
                        shift_value_buffer.append(unique_shifts)
                    buffered_edges += count
                if buffered_edges >= 250000:
                    flush()
                current = row + 1
                if progress is not None and (
                    current == total or current % emit_every == 0
                ):
                    progress(
                        {
                            "type": "prep",
                            "task": "Build disk topology cache",
                            "overall_frac": 0.05
                            + 0.15 * current / max(1, total),
                            "current": current,
                            "total": total,
                            "stage": "neighbor_list",
                        }
                    )
            flush()
            output.create_dataset("edge_ptr", data=edge_ptr, compression="gzip")
            output.create_dataset("atom_counts", data=atom_counts, compression="gzip")
            output.create_dataset("edge_counts", data=edge_counts, compression="gzip")
            shift_ptr = np.zeros((total + 1,), dtype=np.int64)
            np.cumsum(shift_nonzero_counts, out=shift_ptr[1:])
            if int(shift_ptr[-1]) != int(written_nonzero_shifts):
                raise RuntimeError("Sparse shift pointer construction is inconsistent")
            output.create_dataset("shift_ptr", data=shift_ptr, compression="gzip")
            shift_value_ptr = np.zeros((total + 1,), dtype=np.int64)
            np.cumsum(shift_unique_counts, out=shift_value_ptr[1:])
            if int(shift_value_ptr[-1]) != int(written_unique_shifts):
                raise RuntimeError("Shift dictionary pointer construction is inconsistent")
            output.create_dataset(
                "shift_value_ptr", data=shift_value_ptr, compression="gzip"
            )
        if stop_flag is not None and stop_flag():
            return None
        if progress is not None:
            progress(
                {
                    "type": "prep",
                    "task": "Finalize read-optimized topology cache",
                    "overall_frac": 0.20,
                    "current": 0,
                    "total": 1,
                    "stage": "cache_finalize",
                }
            )
        # Resizable HDF5 datasets must be chunked. Rewrite them once into
        # contiguous arrays so training can memory-map exact topology bytes
        # without repeated HDF5 chunk decompression or per-epoch cache writes.
        with h5py.File(temporary, "r") as source, h5py.File(
            optimized, "w", libver="latest"
        ) as output:
            for name, value in source.attrs.items():
                output.attrs[name] = value
            output.attrs["storage_layout"] = "contiguous-mmap-v1"
            output.attrs["shift_storage"] = "per-structure-bitwise-dictionary-v1"
            for name in (
                "global_indices",
                "edge_ptr",
                "atom_counts",
                "edge_counts",
                "shift_ptr",
                "shift_value_ptr",
            ):
                output.create_dataset(name, data=source[name][:])
            copy_edges = 1_000_000
            max_atoms = int(np.max(source["atom_counts"][:], initial=0))
            compact_edge_dtype = _compact_unsigned_dtype_for_upper_bound(max_atoms)
            output.attrs["edge_index_storage_dtype"] = compact_edge_dtype.name
            input_edges = source["edge_index"]
            output_edges = output.create_dataset(
                "edge_index", shape=input_edges.shape, dtype=compact_edge_dtype
            )
            for start in range(0, int(input_edges.shape[0]), copy_edges):
                end = min(int(input_edges.shape[0]), start + copy_edges)
                output_edges[start:end] = input_edges[start:end]
            edge_counts = source["edge_counts"][:]
            max_edges = int(np.max(edge_counts, initial=0))
            output.attrs["max_edges_per_structure"] = max_edges
            compact_index_dtype = _compact_unsigned_dtype_for_upper_bound(max_edges)
            output.attrs["shift_index_storage_dtype"] = compact_index_dtype.name
            input_indices = source["shift_nonzero_local_indices"]
            output_indices = output.create_dataset(
                "shift_nonzero_local_indices",
                shape=input_indices.shape,
                dtype=compact_index_dtype,
            )
            for start in range(0, int(input_indices.shape[0]), copy_edges):
                end = min(int(input_indices.shape[0]), start + copy_edges)
                output_indices[start:end] = input_indices[start:end]
            shift_value_ptr = source["shift_value_ptr"][:]
            max_unique_shifts = int(
                np.max(np.diff(shift_value_ptr), initial=0)
            )
            output.attrs["max_unique_shifts_per_structure"] = max_unique_shifts
            compact_code_dtype = _compact_unsigned_dtype_for_upper_bound(
                max_unique_shifts
            )
            output.attrs["shift_code_storage_dtype"] = compact_code_dtype.name
            input_codes = source["shift_codes"]
            output_codes = output.create_dataset(
                "shift_codes", shape=input_codes.shape, dtype=compact_code_dtype
            )
            for start in range(0, int(input_codes.shape[0]), copy_edges):
                end = min(int(input_codes.shape[0]), start + copy_edges)
                output_codes[start:end] = input_codes[start:end]
            input_shift_values = source["shift_unique_values"]
            output_shift_values = output.create_dataset(
                "shift_unique_values",
                shape=input_shift_values.shape,
                dtype=input_shift_values.dtype,
            )
            for start in range(0, int(input_shift_values.shape[0]), copy_edges):
                end = min(int(input_shift_values.shape[0]), start + copy_edges)
                output_shift_values[start:end] = input_shift_values[start:end]
        optimized.replace(cache_path)
        if progress is not None:
            progress(
                {
                    "type": "prep",
                    "task": "Finalize read-optimized topology cache",
                    "overall_frac": 0.20,
                    "current": 1,
                    "total": 1,
                    "stage": "done",
                }
            )
    finally:
        if temporary.exists():
            temporary.unlink()
        if optimized.exists():
            optimized.unlink()
    size_mib = cache_path.stat().st_size / (1024.0 * 1024.0)
    log(
        f"[{_now()}] Built disk topology cache in "
        f"{time.perf_counter() - started:.2f} s: {cache_path} ({size_mib:.1f} MiB)."
    )
    return str(cache_path)


class _CompositeGlobalIdSequence:
    """Expose composite cache ids without allocating one int64 array per split."""

    def __init__(
        self,
        omat_indices: Sequence[int],
        large_indices: Sequence[int],
        *,
        large_offset: int,
    ) -> None:
        self.omat_indices = np.asarray(omat_indices)
        self.large_indices = np.asarray(large_indices)
        self.large_offset = int(large_offset)
        self.size = int(self.omat_indices.size + self.large_indices.size)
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
            if index < self.omat_indices.size:
                return int(self.omat_indices[index])
            return self.large_offset + int(
                self.large_indices[index - self.omat_indices.size]
            )
        if isinstance(key, slice):
            start, stop, step = key.indices(self.size)
            if step != 1:
                return self[np.arange(start, stop, step, dtype=np.int64)]
            omat_end = min(stop, int(self.omat_indices.size))
            parts: List[np.ndarray] = []
            if start < omat_end:
                parts.append(
                    np.asarray(self.omat_indices[start:omat_end], dtype=np.int64)
                )
            large_start = max(start, int(self.omat_indices.size))
            if large_start < stop:
                local_start = large_start - int(self.omat_indices.size)
                local_stop = stop - int(self.omat_indices.size)
                parts.append(
                    np.asarray(
                        self.large_indices[local_start:local_stop], dtype=np.int64
                    )
                    + self.large_offset
                )
            if not parts:
                return np.empty((0,), dtype=np.int64)
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        indices = np.asarray(key, dtype=np.int64)
        flat = indices.reshape(-1).copy()
        flat[flat < 0] += self.size
        if np.any((flat < 0) | (flat >= self.size)):
            raise IndexError("Composite cache id index is out of range")
        result = np.empty(flat.shape, dtype=np.int64)
        omat_mask = flat < self.omat_indices.size
        if np.any(omat_mask):
            result[omat_mask] = self.omat_indices[flat[omat_mask]]
        if np.any(~omat_mask):
            result[~omat_mask] = (
                self.large_indices[flat[~omat_mask] - self.omat_indices.size]
                + self.large_offset
            )
        return result.reshape(indices.shape)


class _TopologyCacheRowMapping:
    """Map dataset positions to cache rows only for the requested batch."""

    _BLOCK_SIZE = 4096
    _MAX_CACHED_BLOCKS = 64

    def __init__(self, global_ids: np.ndarray, selected_ids: Sequence[int]) -> None:
        self.global_ids = global_ids
        self.selected_ids = selected_ids
        self.size = int(len(selected_ids))
        self.shape = (self.size,)
        self.dtype = _compact_unsigned_dtype_for_upper_bound(
            max(0, int(global_ids.size) - 1)
        )
        self._blocks: collections.OrderedDict[int, np.ndarray] = (
            collections.OrderedDict()
        )
        self._full_rows: Optional[np.ndarray] = None
        self.cache_hits = 0
        self.cache_misses = 0
        if self.size:
            # Boundary checks catch a wrong cache immediately. Full coverage is
            # checked chunk-by-chunk when rows are actually consumed.
            self._validate_position(0)
            self._validate_position(self.size - 1)

    def __len__(self) -> int:
        return self.size

    def _validate_position(self, position: int) -> None:
        requested = int(self.selected_ids[int(position)])
        row = int(np.searchsorted(self.global_ids, requested))
        if row >= int(self.global_ids.size) or int(self.global_ids[row]) != requested:
            raise ValueError("Topology cache does not cover dataset indices")

    def _resolve_block(self, block_index: int) -> np.ndarray:
        key = int(block_index)
        cached = self._blocks.pop(key, None)
        if cached is not None:
            self._blocks[key] = cached
            self.cache_hits += 1
            return cached
        start = key * self._BLOCK_SIZE
        end = min(self.size, start + self._BLOCK_SIZE)
        requested = self.selected_ids[start:end]
        values = np.asarray(requested, dtype=np.int64)
        rows = np.searchsorted(self.global_ids, values)
        rows_array = np.asarray(rows, dtype=np.int64)
        in_range = rows_array < int(self.global_ids.size)
        safe_rows = np.minimum(rows_array, max(0, int(self.global_ids.size) - 1))
        covered = in_range & (np.asarray(self.global_ids[safe_rows]) == values)
        if not bool(np.all(covered)):
            raise ValueError("Topology cache does not cover dataset indices")
        resolved = rows_array.astype(self.dtype, copy=False)
        self._blocks[key] = resolved
        self.cache_misses += 1
        total_blocks = int(math.ceil(self.size / self._BLOCK_SIZE))
        if (
            total_blocks <= self._MAX_CACHED_BLOCKS
            and len(self._blocks) == total_blocks
        ):
            self._full_rows = np.concatenate([
                self._blocks[index] for index in range(total_blocks)
            ])
            self._blocks.clear()
            return self._full_rows[start:end]
        while len(self._blocks) > self._MAX_CACHED_BLOCKS:
            self._blocks.popitem(last=False)
        return resolved

    def __getitem__(self, key: Any) -> Any:
        if self._full_rows is not None:
            value = self._full_rows[key]
            return int(value) if np.isscalar(value) else value
        scalar = isinstance(key, (int, np.integer))
        if scalar:
            positions = np.asarray([int(key)], dtype=np.int64)
        elif isinstance(key, slice):
            start, stop, step = key.indices(self.size)
            positions = np.arange(start, stop, step, dtype=np.int64)
        else:
            positions = np.asarray(key, dtype=np.int64)
        shape = positions.shape
        flat = positions.reshape(-1).copy()
        flat[flat < 0] += self.size
        if np.any((flat < 0) | (flat >= self.size)):
            raise IndexError("Topology cache row index is out of range")
        output = np.empty(flat.shape, dtype=self.dtype)
        if flat.size:
            block_indices = flat // self._BLOCK_SIZE
            for block_index in np.unique(block_indices):
                selected = block_indices == block_index
                block = self._resolve_block(int(block_index))
                output[selected] = block[
                    flat[selected] - int(block_index) * self._BLOCK_SIZE
                ]
        if scalar:
            return int(output[0])
        return output.reshape(shape)


class _TopologyEdgeCountView:
    """Array-like edge counts backed by cache rows and a contiguous memmap."""

    def __init__(self, owner: "_TopologyCacheView") -> None:
        self.owner = owner
        self.size = int(len(owner.cache_rows))
        self.shape = (self.size,)
        self.dtype = np.dtype(np.int64)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: Any) -> Any:
        rows = self.owner._resolved_cache_rows(key)
        values = self.owner._indexed("edge_counts", rows)
        if np.isscalar(values):
            return int(values)
        return np.asarray(values, dtype=np.int64)

    def __iter__(self) -> Iterable[int]:
        chunk_size = 65536
        for start in range(0, self.size, chunk_size):
            for value in np.asarray(self[start:start + chunk_size]).reshape(-1):
                yield int(value)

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
            raise ValueError("edge-count view is one-dimensional")
        if out is not None or where is not True:
            materialized = np.asarray(list(self), dtype=dtype or np.int64)
            return materialized.sum(
                axis=axis, dtype=dtype, out=out, keepdims=keepdims,
                initial=initial, where=where,
            )
        total = 0 if initial is None else initial
        chunk_size = 1_000_000
        for start in range(0, self.size, chunk_size):
            total += np.sum(
                self[start:start + chunk_size], dtype=dtype or np.int64
            )
        if keepdims:
            return np.asarray([total], dtype=dtype or np.int64)
        return total


class _TopologyCacheView:
    """Read an exact topology cache for an arbitrary dataset index space.

    Canonical and composite datasets use the same on-disk cache schema.  The
    cache stores global ids, so a Composite dataset can combine OMat24 selector
    ids and Neo Large ids without making the cache depend on a transient batch
    ordering.
    """

    _SMALL_METADATA_PROMOTION_BYTES = 32 * 1024 * 1024

    def __init__(self, path: str, selected_ids: Sequence[int]) -> None:
        self.path = str(path)
        self.cache_rows: Any
        self._row_mapping: _TopologyCacheRowMapping
        self.edge_ptr: Any = None
        self.shift_ptr: Any = None
        self.shift_value_ptr: Any = None
        self.edge_counts: _TopologyEdgeCountView
        self._arrays: Dict[str, Any] = {}
        self._hdf5_names: set[str] = set()
        self._mmap_specs: Dict[str, Tuple[int, np.dtype, Tuple[int, ...]]] = {}
        self._mmap_arrays: Dict[str, np.memmap] = {}
        self._global_index_mmap: Optional[np.memmap] = None
        self._handle: Any = None
        self._metadata_promoted = False
        with h5py.File(self.path, "r") as cache:
            global_dataset = cache["global_indices"]
            global_offset = global_dataset.id.get_offset()
            if global_dataset.chunks is None and global_offset is not None:
                global_ids = np.memmap(
                    self.path,
                    mode="r",
                    offset=int(global_offset),
                    dtype=np.dtype(global_dataset.dtype),
                    shape=tuple(int(value) for value in global_dataset.shape),
                    order="C",
                )
                self._global_index_mmap = global_ids
            else:
                global_ids = np.asarray(global_dataset[:], dtype=np.int64)
            self._row_mapping = _TopologyCacheRowMapping(global_ids, selected_ids)
            self.cache_rows = self._row_mapping
            required = {
                "edge_ptr", "edge_counts", "edge_index", "shift_ptr",
                "shift_value_ptr",
            }
            missing = sorted(required - set(cache))
            if missing:
                raise ValueError(
                    "Topology cache is missing required fields: " + ", ".join(missing)
                )
            for name in ("edge_ptr", "shift_ptr", "shift_value_ptr", "edge_counts"):
                self._register_dataset(cache, name)
            for name in (
                "edge_index", "shifts", "shift_nonzero_local_indices",
                "shift_codes", "shift_unique_values", "shift_nonzero_indices",
                "shift_nonzero_values",
            ):
                if name in cache:
                    self._register_dataset(cache, name)
            if "shifts" not in cache and not {
                "shift_nonzero_local_indices", "shift_codes", "shift_unique_values"
            }.issubset(cache.keys()) and not {
                "shift_nonzero_indices", "shift_nonzero_values"
            }.issubset(cache.keys()):
                raise ValueError("Topology cache has no supported shift representation")
        self.edge_counts = _TopologyEdgeCountView(self)

    def _register_dataset(self, handle: Any, name: str) -> None:
        dataset = handle[name]
        offset = dataset.id.get_offset()
        if dataset.chunks is None and offset is not None:
            self._mmap_specs[name] = (
                int(offset),
                np.dtype(dataset.dtype),
                tuple(int(value) for value in dataset.shape),
            )
        else:
            # Chunked legacy caches stay HDF5-backed and are sliced on demand.
            self._hdf5_names.add(str(name))

    def _ensure(self) -> None:
        if self._mmap_arrays or self._handle is not None:
            return
        if self._hdf5_names:
            self._handle = h5py.File(self.path, "r")
        for name, (offset, dtype, shape) in self._mmap_specs.items():
            self._mmap_arrays[name] = np.memmap(
                self.path, mode="r", offset=offset, dtype=dtype,
                shape=shape, order="C"
            )
        if not self._metadata_promoted:
            metadata_names = (
                "edge_ptr", "shift_ptr", "shift_value_ptr", "edge_counts"
            )
            metadata_bytes = sum(
                int(self._mmap_arrays[name].nbytes)
                for name in metadata_names
                if name in self._mmap_arrays
            )
            if metadata_bytes <= self._SMALL_METADATA_PROMOTION_BYTES:
                for name in metadata_names:
                    mapped = self._mmap_arrays.pop(name, None)
                    if mapped is None:
                        continue
                    self._arrays[name] = np.asarray(mapped).copy()
                    mmap = getattr(mapped, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
            self._metadata_promoted = True

    def _value(self, name: str, index: int) -> Any:
        array = self._mmap_arrays.get(name, self._arrays.get(name))
        if array is not None:
            return array[int(index)]
        return self._handle[name][int(index)]

    def _slice(self, name: str, start: int, end: int) -> np.ndarray:
        array = self._mmap_arrays.get(name, self._arrays.get(name))
        if array is not None:
            return np.asarray(array[int(start):int(end)])
        return np.asarray(self._handle[name][int(start):int(end)])

    def _indexed(self, name: str, rows: Any) -> Any:
        self._ensure()
        array = self._mmap_arrays.get(name, self._arrays.get(name))
        if np.isscalar(rows):
            if array is not None:
                return array[int(rows)]
            return self._handle[name][int(rows)]
        indices = np.asarray(rows, dtype=np.int64)
        if array is not None:
            return np.asarray(array[indices])
        flat = indices.reshape(-1)
        unique, inverse = np.unique(flat, return_inverse=True)
        values = np.asarray(self._handle[name][unique.tolist()])
        return values[inverse].reshape(indices.shape + values.shape[1:])

    def _has_dataset(self, name: str) -> bool:
        return bool(
            name in self._mmap_specs
            or name in self._mmap_arrays
            or name in self._arrays
            or name in self._hdf5_names
        )

    def _resolved_cache_rows(self, key: Any) -> Any:
        """Bypass the lazy wrapper once a small selection is fully resolved."""
        rows_source = self.cache_rows
        rows = rows_source[key]
        if (
            isinstance(rows_source, _TopologyCacheRowMapping)
            and rows_source._full_rows is not None
        ):
            self.cache_rows = rows_source._full_rows
        return rows

    def topology(self, item: int) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure()
        row = int(self._resolved_cache_rows(int(item)))
        return self._topology_from_row(row)

    def topologies(
        self, items: Sequence[int]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Resolve one batch of dataset positions with a single vector lookup."""
        self._ensure()
        rows = np.asarray(
            self._resolved_cache_rows(np.asarray(items, dtype=np.int64)),
            dtype=np.int64,
        )
        return [self._topology_from_row(int(row)) for row in rows]

    def _topology_from_row(self, row: int) -> Tuple[np.ndarray, np.ndarray]:
        start = int(self._value("edge_ptr", row))
        end = int(self._value("edge_ptr", row + 1))
        edges = self._slice("edge_index", start, end).astype(np.int64, copy=False).T
        if self._has_dataset("shifts"):
            shifts = self._slice("shifts", start, end).astype(np.float64, copy=False)
            return edges, shifts
        left = int(self._value("shift_ptr", row))
        right = int(self._value("shift_ptr", row + 1))
        if self._has_dataset("shift_nonzero_local_indices"):
            value_left = int(self._value("shift_value_ptr", row))
            value_right = int(self._value("shift_value_ptr", row + 1))
            local = self._slice(
                "shift_nonzero_local_indices", left, right
            ).astype(np.int64, copy=False)
            codes = self._slice("shift_codes", left, right).astype(np.int64, copy=False)
            values = self._slice(
                "shift_unique_values", value_left, value_right
            ).astype(np.float64, copy=False)
            shifts = np.zeros((end - start, 3), dtype=np.float64)
            if local.size:
                shifts[local] = values[codes]
            return edges, shifts
        # Legacy sparse representation stores absolute edge indices.
        local = self._slice("shift_nonzero_indices", left, right).astype(
            np.int64, copy=False
        ) - start
        values = self._slice("shift_nonzero_values", left, right).astype(
            np.float64, copy=False
        )
        shifts = np.zeros((end - start, 3), dtype=np.float64)
        if local.size:
            shifts[local] = values
        return edges, shifts

    def close(self) -> None:
        for array in self._mmap_arrays.values():
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                try:
                    mmap.close()
                except Exception:
                    pass
        self._mmap_arrays.clear()
        if self._global_index_mmap is not None:
            mmap = getattr(self._global_index_mmap, "_mmap", None)
            if mmap is not None:
                try:
                    mmap.close()
                except Exception:
                    pass
            self._global_index_mmap = None
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _composite_global_ids(
    plan: "CompositeStreamPlan",
    omat_indices: Sequence[int],
    large_indices: Sequence[int],
) -> np.ndarray:
    """Map OMat24 and Large selectors into one stable cache id space."""
    omat = np.unique(np.asarray(omat_indices, dtype=np.int64))
    large = np.unique(np.asarray(large_indices, dtype=np.int64))
    offset = int(plan.source_orders.size)
    values = np.concatenate((omat, offset + large))
    return np.unique(values.astype(np.int64, copy=False))


def _topology_cache_valid(
    path: Path, *, spec_json: str, selected: np.ndarray
) -> bool:
    try:
        with h5py.File(path, "r") as handle:
            if str(handle.attrs.get("spec_json", "")) != spec_json:
                return False
            if int(handle.attrs.get("selected_count", -1)) != int(selected.size):
                return False
            if str(handle.attrs.get("selected_sha256", "")) != hashlib.sha256(
                selected.tobytes()
            ).hexdigest():
                return False
            if "global_indices" not in handle or int(
                handle["global_indices"].shape[0]
            ) != int(selected.size):
                return False
            for name in (
                "edge_ptr", "edge_counts", "edge_index", "shift_ptr",
                "shift_value_ptr",
            ):
                if name not in handle:
                    return False
            if int(handle["edge_ptr"].shape[0]) != int(selected.size) + 1:
                return False
            if int(handle["edge_ptr"][-1]) != int(handle["edge_index"].shape[0]):
                return False
            if int(handle["shift_ptr"].shape[0]) != int(selected.size) + 1:
                return False
            if int(handle["shift_value_ptr"].shape[0]) != int(selected.size) + 1:
                return False
            modern = {
                "shift_nonzero_local_indices", "shift_codes", "shift_unique_values"
            }.issubset(handle.keys())
            legacy = {"shift_nonzero_indices", "shift_nonzero_values"}.issubset(
                handle.keys()
            )
            return "shifts" in handle or modern or legacy
    except Exception:
        return False


def _build_topology_cache_from_getter(
    *,
    cache_path: Path,
    spec: Dict[str, Any],
    selected: np.ndarray,
    config_getter: Callable[[int], Configuration],
    log: Callable[[str], None],
    progress: Optional[Callable[[Dict[str, Any]], None]],
    stop_flag: Optional[Callable[[], bool]],
) -> Optional[str]:
    """Build the shared exact topology format from a bounded config getter."""
    spec_json = json.dumps(spec, sort_keys=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and _topology_cache_valid(
        cache_path, spec_json=spec_json, selected=selected
    ):
        log(f"[{_now()}] Reusing disk topology cache: {cache_path}")
        return str(cache_path)
    if cache_path.exists():
        cache_path.unlink()
    temporary = cache_path.with_name(f"{cache_path.name}.building-{os.getpid()}")
    optimized = cache_path.with_name(f"{cache_path.name}.contiguous-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    optimized.unlink(missing_ok=True)
    total = int(selected.size)
    log(
        f"[{_now()}] Building streamed topology cache for {total} structures "
        f"(cutoff={float(spec['cutoff']):g}) ..."
    )
    started = time.perf_counter()
    try:
        with h5py.File(temporary, "w") as output:
            output.attrs["spec_json"] = spec_json
            output.attrs["selected_count"] = int(total)
            output.attrs["selected_sha256"] = hashlib.sha256(
                selected.tobytes()
            ).hexdigest()
            output.attrs["created_at"] = _now()
            output.create_dataset("global_indices", data=selected, compression="gzip")
            edge_ptr = np.zeros((total + 1,), dtype=np.int64)
            atom_counts = np.empty((total,), dtype=np.int32)
            edge_counts = np.empty((total,), dtype=np.int64)
            shift_nonzero_counts = np.empty((total,), dtype=np.int64)
            shift_unique_counts = np.empty((total,), dtype=np.int64)
            edge_dataset = output.create_dataset(
                "edge_index", shape=(0, 2), maxshape=(None, 2), dtype=np.int32,
                chunks=(65536, 2), compression="lzf", shuffle=True,
            )
            shift_index_dataset = output.create_dataset(
                "shift_nonzero_local_indices", shape=(0,), maxshape=(None,),
                dtype=np.uint64, chunks=(65536,), compression="lzf", shuffle=True,
            )
            shift_code_dataset = output.create_dataset(
                "shift_codes", shape=(0,), maxshape=(None,), dtype=np.uint64,
                chunks=(65536,), compression="lzf", shuffle=True,
            )
            shift_value_dataset = output.create_dataset(
                "shift_unique_values", shape=(0, 3), maxshape=(None, 3),
                dtype=np.float64, chunks=(65536, 3), compression="lzf", shuffle=True,
            )
            edge_buffer: List[np.ndarray] = []
            index_buffer: List[np.ndarray] = []
            code_buffer: List[np.ndarray] = []
            value_buffer: List[np.ndarray] = []
            buffered_edges = written_edges = 0
            written_indices = written_values = 0

            def flush() -> None:
                nonlocal buffered_edges, written_edges, written_indices, written_values
                if buffered_edges <= 0:
                    return
                edges = np.concatenate(edge_buffer, axis=0)
                new_end = written_edges + int(edges.shape[0])
                edge_dataset.resize((new_end, 2))
                edge_dataset[written_edges:new_end] = edges
                if index_buffer:
                    local = np.concatenate(index_buffer)
                    codes = np.concatenate(code_buffer)
                    new_shift_end = written_indices + int(local.size)
                    shift_index_dataset.resize((new_shift_end,))
                    shift_code_dataset.resize((new_shift_end,))
                    shift_index_dataset[written_indices:new_shift_end] = local
                    shift_code_dataset[written_indices:new_shift_end] = codes
                    written_indices = new_shift_end
                if value_buffer:
                    values = np.concatenate(value_buffer, axis=0)
                    new_value_end = written_values + int(values.shape[0])
                    shift_value_dataset.resize((new_value_end, 3))
                    shift_value_dataset[written_values:new_value_end] = values
                    written_values = new_value_end
                written_edges = new_end
                buffered_edges = 0
                edge_buffer.clear(); index_buffer.clear(); code_buffer.clear(); value_buffer.clear()

            emit_every = max(1, min(100, total // 20 or 1))
            for row, raw_id in enumerate(selected):
                if stop_flag is not None and stop_flag():
                    return None
                cfg = config_getter(int(raw_id))
                edge_index, shifts = _configuration_neighbor_topology(
                    cfg, cutoff=float(spec["cutoff"])
                )
                count = int(edge_index.shape[1])
                atom_counts[row] = int(len(cfg.atomic_numbers))
                edge_counts[row] = count
                local, codes, values = _encode_bitwise_shift_dictionary(shifts)
                shift_nonzero_counts[row] = int(local.size)
                shift_unique_counts[row] = int(values.shape[0])
                edge_ptr[row + 1] = edge_ptr[row] + count
                if count:
                    edge_buffer.append(np.asarray(edge_index.T, dtype=np.int32))
                    if local.size:
                        index_buffer.append(local); code_buffer.append(codes); value_buffer.append(values)
                    buffered_edges += count
                if buffered_edges >= 250000:
                    flush()
                if progress is not None and (row + 1 == total or (row + 1) % emit_every == 0):
                    progress({
                        "type": "prep", "task": "Build disk topology cache",
                        "overall_frac": 0.05 + 0.15 * (row + 1) / max(1, total),
                        "current": row + 1, "total": total, "stage": "neighbor_list",
                    })
            flush()
            output.create_dataset("edge_ptr", data=edge_ptr, compression="gzip")
            output.create_dataset("atom_counts", data=atom_counts, compression="gzip")
            output.create_dataset("edge_counts", data=edge_counts, compression="gzip")
            shift_ptr = np.zeros((total + 1,), dtype=np.int64)
            np.cumsum(shift_nonzero_counts, out=shift_ptr[1:])
            if int(shift_ptr[-1]) != int(written_indices):
                raise RuntimeError("Topology shift pointer construction is inconsistent")
            output.create_dataset("shift_ptr", data=shift_ptr, compression="gzip")
            value_ptr = np.zeros((total + 1,), dtype=np.int64)
            np.cumsum(shift_unique_counts, out=value_ptr[1:])
            if int(value_ptr[-1]) != int(written_values):
                raise RuntimeError("Topology shift dictionary pointer is inconsistent")
            output.create_dataset("shift_value_ptr", data=value_ptr, compression="gzip")

        # Rewrite variable-length datasets as contiguous arrays for mmap-backed
        # training reads.  The numerical values are copied without conversion.
        with h5py.File(temporary, "r") as source, h5py.File(optimized, "w", libver="latest") as output:
            for name, value in source.attrs.items():
                output.attrs[name] = value
            output.attrs["storage_layout"] = "contiguous-mmap-v1"
            output.attrs["shift_storage"] = "per-structure-bitwise-dictionary-v1"
            for name in ("global_indices", "edge_ptr", "atom_counts", "edge_counts", "shift_ptr", "shift_value_ptr"):
                output.create_dataset(name, data=source[name][:])
            max_atoms = int(np.max(source["atom_counts"][:], initial=0))
            edge_dtype = _compact_unsigned_dtype_for_upper_bound(max_atoms)
            output.attrs["edge_index_storage_dtype"] = edge_dtype.name
            source_edges = source["edge_index"]
            target_edges = output.create_dataset("edge_index", shape=source_edges.shape, dtype=edge_dtype)
            for start in range(0, int(source_edges.shape[0]), 1_000_000):
                end = min(int(source_edges.shape[0]), start + 1_000_000)
                target_edges[start:end] = source_edges[start:end]
            source_counts = source["edge_counts"][:]
            max_edges = int(np.max(source_counts, initial=0))
            index_dtype = _compact_unsigned_dtype_for_upper_bound(max_edges)
            output.attrs["shift_index_storage_dtype"] = index_dtype.name
            source_indices = source["shift_nonzero_local_indices"]
            target_indices = output.create_dataset("shift_nonzero_local_indices", shape=source_indices.shape, dtype=index_dtype)
            for start in range(0, int(source_indices.shape[0]), 1_000_000):
                end = min(int(source_indices.shape[0]), start + 1_000_000)
                target_indices[start:end] = source_indices[start:end]
            value_ptr = source["shift_value_ptr"][:]
            max_values = int(np.max(np.diff(value_ptr), initial=0))
            code_dtype = _compact_unsigned_dtype_for_upper_bound(max_values)
            output.attrs["shift_code_storage_dtype"] = code_dtype.name
            source_codes = source["shift_codes"]
            target_codes = output.create_dataset("shift_codes", shape=source_codes.shape, dtype=code_dtype)
            for start in range(0, int(source_codes.shape[0]), 1_000_000):
                end = min(int(source_codes.shape[0]), start + 1_000_000)
                target_codes[start:end] = source_codes[start:end]
            source_values = source["shift_unique_values"]
            target_values = output.create_dataset("shift_unique_values", shape=source_values.shape, dtype=source_values.dtype)
            for start in range(0, int(source_values.shape[0]), 1_000_000):
                end = min(int(source_values.shape[0]), start + 1_000_000)
                target_values[start:end] = source_values[start:end]
        optimized.replace(cache_path)
    finally:
        temporary.unlink(missing_ok=True)
        optimized.unlink(missing_ok=True)
    size_mib = cache_path.stat().st_size / (1024.0 * 1024.0)
    log(f"[{_now()}] Built disk topology cache in {time.perf_counter() - started:.2f} s: {cache_path} ({size_mib:.1f} MiB).")
    return str(cache_path)
