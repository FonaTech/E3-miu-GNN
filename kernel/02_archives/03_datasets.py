

def build_composite_topology_cache(
    plan: "CompositeStreamPlan",
    omat_indices: Sequence[int],
    large_indices: Sequence[int],
    *,
    z_table: AtomicNumberTable,
    cutoff: float,
    cache_directory: str = "",
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """Build one exact cache covering the selected Composite train/val ids."""
    selected = _composite_global_ids(plan, omat_indices, large_indices)
    source = Path(plan.path).resolve()
    identity = _source_identity(source)
    backend = (
        "mace-periodic" if HAS_MACE_NEIGHBORHOOD else "ase-periodic"
    ) + "+exact-nonperiodic-v2"
    spec = {
        "version": HDF5_TOPOLOGY_CACHE_VERSION,
        "kind": "composite",
        "source": str(source),
        "source_size": int(identity[2]),
        "source_mtime_ns": int(identity[3]),
        "source_identity": list(identity),
        "selected_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        "selected_count": int(selected.size),
        "omat_count": int(plan.source_orders.size),
        "cutoff": format(float(cutoff), ".17g"),
        "backend": backend,
    }
    cache_root = (
        Path(graph_cache_dir).expanduser()
        if (graph_cache_dir := str(cache_directory).strip())
        else _default_topology_cache_directory()
    ).resolve()
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    cache_path = cache_root / f"{source.stem}.composite.{key}.h5"
    union_omat = np.unique(np.asarray(omat_indices, dtype=np.int64))
    union_large = np.unique(np.asarray(large_indices, dtype=np.int64))
    reader = CompositeAtomicDataDataset(
        plan, union_omat, union_large, z_table=z_table, cutoff=float(cutoff)
    )
    omat_count = int(plan.source_orders.size)
    omat_size = int(union_omat.size)

    def getter(global_id: int) -> Configuration:
        value = int(global_id)
        if value < omat_count:
            local = int(np.searchsorted(union_omat, value))
        else:
            local = omat_size + int(np.searchsorted(union_large, value - omat_count))
        return reader._configuration_at(local)

    try:
        reader._ensure_handles()
        return _build_topology_cache_from_getter(
            cache_path=cache_path, spec=spec, selected=selected,
            config_getter=getter, log=log, progress=progress, stop_flag=stop_flag,
        )
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# Zero-vacuum 2D sheets
#
# A sheet with pbc.sum() == 2 whose non-periodic lattice row is zero has
# det(cell) = 0. Minimum-image QEq and the 1D wire Ewald never read that
# volume, but 3D Ewald and the EW3DC slab correction divide by it. The opt-in
# padding below replaces only that row, during data preprocessing, with
#     n = (a1 x a2) / |a1 x a2| * (slab normal span + padding),
# where a1, a2 are the periodic rows in cyclic order, so det(cell) > 0 and
# the new row is exactly orthogonal to the periodic plane. Neighbor shifts are
# Cartesian and carry no non-periodic component, so topology is unchanged.
# ---------------------------------------------------------------------------
ZERO_VACUUM_DET_TOL = 1e-10
ZERO_VACUUM_PAD_LABEL = "Auto-pad 2D sheets with perpendicular vacuum"
ZERO_VACUUM_PME_NOTICE = (
    "Detected {count} zero-vacuum 2D structures. Ewald summation with EW3DC requires a cell with nonzero volume. "
    f"Ewald is off by default. Select '{ZERO_VACUUM_PAD_LABEL}' before enabling Ewald."
)
ZERO_VACUUM_PME_BLOCK = (
    "Detected {count} zero-vacuum 2D structures with enable_pme=True and auto_pad_2d_vacuum=False. "
    f"Ewald summation with EW3DC requires a cell with nonzero volume. Select '{ZERO_VACUUM_PAD_LABEL}' or disable Ewald."
)


def _zero_vacuum_sheet_mask(cells: Any, pbc: Any) -> np.ndarray:
    """Rows with exactly two periodic directions and |det(cell)| <= 1e-10."""
    pbc = np.asarray(pbc, dtype=bool).reshape(-1, 3)
    cells = np.asarray(cells, dtype=float).reshape(-1, 3, 3)
    if not len(pbc):
        return np.zeros((0,), dtype=bool)
    determinant = np.abs(np.linalg.det(cells))
    return (pbc.sum(axis=1) == 2) & (determinant <= ZERO_VACUUM_DET_TOL)


def _is_zero_vacuum_sheet(cell: Any, pbc: Any) -> bool:
    if cell is None or pbc is None:
        return False
    return bool(_zero_vacuum_sheet_mask(cell, pbc)[0])


def _padded_sheet_cell(cell: Any, pbc: Any, positions: Any, padding: float) -> np.ndarray:
    """Return a copy of ``cell`` whose non-periodic row is the padded normal."""
    cell = np.asarray(cell, dtype=float).reshape(3, 3).copy()
    free = int(np.flatnonzero(~np.asarray(pbc, dtype=bool).reshape(3))[0])
    # Cyclic order keeps the padded cell right-handed: det = |a1 x a2| L > 0.
    a1, a2 = cell[(free + 1) % 3], cell[(free + 2) % 3]
    area = np.cross(a1, a2)
    normal = area / max(float(np.linalg.norm(area)), 1e-300)
    heights = np.asarray(positions, dtype=float).reshape(-1, 3) @ normal
    span = float(np.ptp(heights)) if heights.size else 0.0
    cell[free] = normal * (span + float(padding))
    return cell


def _pad_zero_vacuum_graph(graph: Any, padding: float, *, copy_graph: bool) -> Tuple[Any, bool]:
    cell = graph.cell
    pbc = graph.pbc.reshape(-1)[:3].detach().cpu().numpy().astype(bool)
    cell_np = cell.detach().cpu().numpy().reshape(3, 3)
    if not _is_zero_vacuum_sheet(cell_np, pbc):
        return graph, False
    padded = _padded_sheet_cell(cell_np, pbc, graph.positions.detach().cpu().numpy(), padding)
    if copy_graph:
        graph = copy.copy(graph)
    graph.cell = torch.as_tensor(padded, dtype=cell.dtype, device=cell.device).reshape(cell.shape)
    return graph, True


def _apply_vacuum_policy(dataset: Any, graphs: List[Any]) -> List[Any]:
    """Pad zero-vacuum sheets, or reject them when Ewald runs without padding."""
    padding = getattr(dataset, "vacuum_padding", None)
    if padding is not None:
        return [_pad_zero_vacuum_graph(graph, float(padding), copy_graph=False)[0]
                for graph in graphs]
    if getattr(dataset, "zero_vacuum_guard", False):
        count = sum(
            _is_zero_vacuum_sheet(graph.cell.detach().cpu().numpy(),
                                  graph.pbc.reshape(-1)[:3].detach().cpu().numpy())
            for graph in graphs)
        if count:
            raise ValueError(ZERO_VACUUM_PME_BLOCK.format(count=count))
    return graphs


def _pad_zero_vacuum_graph_list(graphs: Sequence[Any], padding: float) -> List[Any]:
    """Pad shallow copies, leaving cached graph tuples untouched."""
    return [_pad_zero_vacuum_graph(graph, float(padding), copy_graph=True)[0]
            for graph in graphs]


def _count_zero_vacuum_sheets_hdf5(path: str, indices: Optional[Sequence[int]] = None) -> int:
    """Count zero-vacuum sheets by reading only structures/pbc and cell."""
    with h5py.File(path, "r") as handle:
        if "structures/pbc" not in handle or "structures/cell" not in handle:
            return 0
        pbc_data, cell_data = handle["structures/pbc"], handle["structures/cell"]
        total = int(pbc_data.shape[0])
        selected = None
        if indices is not None:
            selected = np.zeros(total, dtype=bool)
            selected[np.asarray(indices, dtype=np.int64)] = True
        count = 0
        for start in range(0, total, 262144):
            stop = min(total, start + 262144)
            mask = _zero_vacuum_sheet_mask(cell_data[start:stop], pbc_data[start:stop])
            if selected is not None:
                mask &= selected[start:stop]
            count += int(np.count_nonzero(mask))
    return count


def _zero_vacuum_preflight(cfg: Any, log: Callable[[str], None], *,
                           stream_plan: Any = None,
                           configs: Optional[Sequence[Any]] = None) -> Optional[float]:
    """Validate the Ewald/vacuum policy and return the padding thickness or None.

    Without ``auto_pad_2d_vacuum`` a zero-vacuum sheet together with
    ``enable_pme`` stops the run here, before any model or graph exists. With
    it, the padded count and thickness are written to the training log.
    """
    pad = bool(getattr(cfg, "auto_pad_2d_vacuum", False))
    thickness = float(getattr(cfg, "vacuum_padding_angstrom", 20.0))
    if pad and not (math.isfinite(thickness) and thickness > 0.0):
        raise ValueError("vacuum_padding_angstrom must be a positive finite length in Angstrom")
    count: Optional[int] = None
    if stream_plan is not None:
        count = _count_zero_vacuum_sheets_hdf5(stream_plan.path, stream_plan.selected_indices)
    elif configs is not None:
        count = sum(1 for item in configs
                    if _is_zero_vacuum_sheet(getattr(item, "cell", None), getattr(item, "pbc", None)))
    pme = bool(getattr(getattr(cfg, "model", None), "enable_pme", False))
    if count:
        if pad:
            log(f"[{_now()}] Zero-vacuum 2D padding (auto_pad_2d_vacuum=True): {count} sheet(s) "
                "with pbc.sum()==2 and |det(cell)|<=1e-10 receive an orthogonal non-periodic "
                f"row of length slab_normal_span + {thickness:g} A. Finite-vacuum sheets and "
                "0D/1D/3D cells are unchanged.")
        elif pme:
            raise ValueError(ZERO_VACUUM_PME_BLOCK.format(count=count))
    elif pad:
        if count is None:
            log(f"[{_now()}] Zero-vacuum 2D padding (auto_pad_2d_vacuum=True, "
                f"{thickness:g} A) is applied per batch; the composite index has no cell table.")
        else:
            log(f"[{_now()}] auto_pad_2d_vacuum=True, but the selected rows contain no "
                "zero-vacuum sheet; no cell is changed.")
    return thickness if pad else None


class HDF5AtomicDataDataset(Dataset):
    """Map-style graph dataset whose structures and topology remain on disk."""

    def __init__(
        self,
        plan: HDF5StreamPlan,
        indices: Sequence[int],
        *,
        z_table: AtomicNumberTable,
        cutoff: float,
        topology_cache: Optional[str],
    ) -> None:
        self.plan = plan
        self.indices = np.asarray(indices, dtype=np.int64)
        self.z_table = z_table
        self.cutoff = float(cutoff)
        self.topology_cache = str(topology_cache or "")
        self._source_handle = None
        self._topology_handle = None
        self._edge_memmap: Optional[np.memmap] = None
        self._shift_memmap: Optional[np.memmap] = None
        self._shift_index_memmap: Optional[np.memmap] = None
        self._shift_code_memmap: Optional[np.memmap] = None
        self._shift_value_memmap: Optional[np.memmap] = None
        self._topology_mmap_specs: Optional[Dict[str, Tuple[int, np.dtype, Tuple[int, ...]]]] = None
        self._topology_view: Optional[_TopologyCacheView] = None
        self._handle_pid: Optional[int] = None
        self.cache_rows: Any = None
        self.edge_ptr: Any = None
        self.shift_ptr: Any = None
        self.shift_value_ptr: Any = None
        self.edge_counts: Any = None
        self.atom_counts = (
            plan.atom_ptr[self.indices + 1] - plan.atom_ptr[self.indices]
        ).astype(np.int64, copy=False)
        if self.topology_cache:
            self._attach_topology_view()

    def __len__(self) -> int:
        return int(self.indices.size)

    def _attach_topology_view(self) -> None:
        if not self.topology_cache:
            return
        self._topology_view = _TopologyCacheView(
            self.topology_cache, self.indices
        )
        self.cache_rows = self._topology_view.cache_rows
        self.edge_counts = self._topology_view.edge_counts
        self._topology_mmap_specs = dict(self._topology_view._mmap_specs)

    def _sync_topology_compatibility_attributes(self) -> None:
        view = self._topology_view
        if view is None:
            return
        self._topology_handle = view._handle
        self._edge_memmap = view._mmap_arrays.get("edge_index")
        self._shift_memmap = view._mmap_arrays.get("shifts")
        self._shift_index_memmap = view._mmap_arrays.get(
            "shift_nonzero_local_indices",
            view._mmap_arrays.get("shift_nonzero_indices"),
        )
        self._shift_code_memmap = view._mmap_arrays.get("shift_codes")
        self._shift_value_memmap = view._mmap_arrays.get(
            "shift_unique_values",
            view._mmap_arrays.get("shift_nonzero_values"),
        )

    def _ensure_handles(self) -> None:
        pid = os.getpid()
        if self._handle_pid == pid and self._source_handle is not None:
            return
        if self._source_handle is not None:
            try:
                self._source_handle.close()
            except Exception:
                pass
        self._source_handle = h5py.File(self.plan.path, "r")
        # HDF5's decompressed chunk cache belongs to the open *dataset*,
        # not its group. Retain at most three pairs, never decoded graphs,
        # label views or tensors. Workers reopen their own read-only handles.
        self._spectra={}
        for channel in self.plan.optical_grids:
            name=channel+"_spectrum"
            self._spectra[name]=(self._source_handle["labels/"+name],self._source_handle["masks/"+name])
        if self.topology_cache and self._topology_view is None:
            self._attach_topology_view()
        if self._topology_view is not None:
            # Tests and older integrations can force the HDF5 fallback by
            # clearing this compatibility attribute before the first read.
            if self._topology_mmap_specs is None:
                self._topology_view._hdf5_names.update(
                    self._topology_view._mmap_specs
                )
                self._topology_view._mmap_specs.clear()
            self._topology_view._ensure()
            self._sync_topology_compatibility_attributes()
        self._handle_pid = pid

    def __getitem__(self, item: int) -> AtomicData:
        return self.__getitems__([int(item)])[0]

    def __getitems__(self, items: Sequence[int]) -> List[AtomicData]:
        self._ensure_handles()
        positions = [int(item) for item in items]
        configurations = _read_hdf5_configurations_at(
            self._source_handle,
            self.plan,
            [int(self.indices[position]) for position in positions],
            include_labels=True,spectra=self._spectra,
        )
        topologies = (
            self._topology_view.topologies(positions)
            if self._topology_view is not None
            else [None] * len(positions)
        )
        self._sync_topology_compatibility_attributes()
        return _apply_vacuum_policy(self, [
            AtomicData.from_config(
                configuration,
                z_table=self.z_table,
                cutoff=self.cutoff,
                topology=topology,
            )
            for configuration, topology in zip(configurations, topologies)
        ])

    def close(self) -> None:
        self._spectra=None
        source_handle = getattr(self, "_source_handle", None)
        if source_handle is not None:
            try:
                source_handle.close()
            except Exception:
                pass
        self._source_handle = None
        topology_view = getattr(self, "_topology_view", None)
        if topology_view is not None:
            topology_view.close()
        self._topology_view = None
        self._topology_handle = None
        for name in (
            "_edge_memmap",
            "_shift_memmap",
            "_shift_index_memmap",
            "_shift_code_memmap",
            "_shift_value_memmap",
        ):
            setattr(self, name, None)
        self.cache_rows = None
        self.edge_counts = None
        self._handle_pid = None

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_source_handle"] = state["_spectra"] = None
        state["_topology_handle"] = None
        state["_topology_view"] = None
        state["_edge_memmap"] = None
        state["_shift_memmap"] = None
        state["_shift_index_memmap"] = None
        state["_shift_code_memmap"] = None
        state["_shift_value_memmap"] = None
        state["cache_rows"] = None
        state["edge_counts"] = None
        state["_handle_pid"] = None
        return state

    def __del__(self) -> None:
        self.close()
