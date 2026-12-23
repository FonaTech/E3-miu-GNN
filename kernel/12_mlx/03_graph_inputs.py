

@dataclass
class _MLXGraphInputs:
    dtype: Any
    n_atoms: int
    n_edges: int
    n_graphs: int
    pos: mx.array
    shifts: mx.array
    src: mx.array
    dst: mx.array
    edge_seg: _MLXSegments
    graph_seg: _MLXSegments
    batch: mx.array
    edge_graph: mx.array
    atom_types: Optional[mx.array]
    node_attrs: Optional[mx.array]
    atomic_numbers: Optional[mx.array]
    cells: mx.array
    pbc: mx.array
    volumes: mx.array
    eligible: mx.array
    field: mx.array
    total_charge: mx.array
    spins: Optional[mx.array]
    reference_spins: Optional[mx.array]
    any_pbc: bool
    graph_any_pbc: np.ndarray
    graph_all_pbc: np.ndarray
    pbc_np: np.ndarray
    cells_np: np.ndarray
    counts_np: np.ndarray
    batch_np: np.ndarray
    edge_perm: Optional[np.ndarray]
    src_np: np.ndarray
    dst_np: np.ndarray
    atomic_numbers_np: Optional[np.ndarray]
    gpbc: Optional[mx.array] = None   # (B,) bool: graph has a periodic axis
    bse_native_axis: Optional[mx.array] = None
    shg_observation: Optional[np.ndarray] = None
    linear_observation: Optional[np.ndarray] = None
    bse_observation: Optional[np.ndarray] = None
    bse_frames: Optional[tuple] = None
    elastic_probe: bool = False
    sheet_area: Optional[mx.array] = None
    sheet_eligible: Optional[mx.array] = None
    wire_length: Optional[mx.array] = None
    wire_eligible: Optional[mx.array] = None
    strain_projector: Optional[mx.array] = None
    film_condition: Optional[mx.array] = None
    film_activity: Optional[mx.array] = None
    spin_candidates: Optional[Tuple[mx.array, mx.array, mx.array, mx.array, np.ndarray]] = None
    dense: Optional[_MLXDenseLayout] = None
    # Integer minimum-image shifts taken with the Torch reference arithmetic
    # (round has zero gradient, so they are exact constants for all orders).
    pair_image: Optional[mx.array] = None     # (B, nmax, nmax, 3)
    center_image: Optional[mx.array] = None   # (N, 3)
    extras: Dict[str, Any] = field(default_factory=dict)


def _mlx_build_inputs(
    batch: Any,
    *,
    backend: Any,
    dtype,
    field_scale: float,
    need_dense: bool,
    need_spin_pairs: bool,
    torch_dtype: Any = None,
) -> _MLXGraphInputs:
    """Translate the frontend batch.  ``backend`` is the module that defines the
    Torch model, so physical inputs come from the same helpers."""
    np_dtype = np.float64 if dtype == mx.float64 else np.float32
    positions_t = batch.positions
    pos_np = _mlx_numpy_of(positions_t).astype(np.float64)
    n_atoms = int(pos_np.shape[0])
    edge_index = _mlx_numpy_of(batch.edge_index).astype(np.int64)
    src_np = edge_index[0]
    dst_np = edge_index[1]
    n_edges = int(src_np.shape[0])
    shifts_t = getattr(batch, "shifts", None)
    shifts_np = np.zeros((n_edges, 3), dtype=np.float64) if shifts_t is None else _mlx_numpy_of(shifts_t).astype(np.float64)
    if n_edges and (src_np.min() < 0 or dst_np.min() < 0 or src_np.max() >= n_atoms or dst_np.max() >= n_atoms):
        raise IndexError("edge_index refers to atoms outside the batch")
    edge_perm = None
    if n_edges > 1 and np.any(np.diff(src_np) < 0):
        edge_perm = np.argsort(src_np, kind="stable")
        src_np = src_np[edge_perm]
        dst_np = dst_np[edge_perm]
        shifts_np = shifts_np[edge_perm]

    if hasattr(batch, "ptr") and getattr(batch, "ptr") is not None:
        n_graphs = int(_mlx_numpy_of(batch.ptr).shape[0] - 1)
    else:
        n_graphs = int(getattr(batch, "num_graphs", 1))
    batch_vec = getattr(batch, "batch", None)
    batch_np = np.zeros((n_atoms,), dtype=np.int64) if batch_vec is None else _mlx_numpy_of(batch_vec).astype(np.int64)
    if n_atoms and np.any(np.diff(batch_np) < 0):
        raise ValueError("The MLX engine expects atoms grouped by graph (PyG batch order)")
    counts_np = np.bincount(batch_np, minlength=n_graphs).astype(np.int64) if n_atoms else np.zeros((n_graphs,), np.int64)

    cells_t = backend._reshape_batched_cell(batch.cell, n_graphs)
    cells_np = _mlx_numpy_of(cells_t).astype(np.float64)
    pbc_value = getattr(batch, "pbc", None)
    if pbc_value is None:
        pbc_np = np.zeros((n_graphs, 3), dtype=bool)
    else:
        pbc_np = _mlx_numpy_of(pbc_value).astype(bool).reshape(-1, 3)
        if pbc_np.shape[0] == 1 and n_graphs > 1:
            pbc_np = np.repeat(pbc_np, n_graphs, axis=0)

    # volumes / eligibility follow _prepare_differentiable_geometry in the
    # working dtype (Torch computes det in the model dtype).
    tdt = torch_dtype if torch_dtype is not None else (torch.float64 if np_dtype == np.float64 else torch.float32)
    cells_work = torch.as_tensor(cells_np, dtype=tdt)
    volumes_t = torch.abs(torch.linalg.det(cells_work))
    eligible_t = torch.all(torch.as_tensor(pbc_np), dim=1) & torch.isfinite(volumes_t) & (volumes_t > 1e-10)
    declared = getattr(batch, "stress_eligible", None)
    if declared is not None:
        declared_mask = torch.as_tensor(_mlx_numpy_of(declared), dtype=torch.bool).reshape(-1)
        if declared_mask.numel() == 1 and n_graphs > 1:
            declared_mask = declared_mask.expand(n_graphs)
        if declared_mask.numel() != n_graphs:
            raise ValueError("stress_eligible must contain one value per graph")
        eligible_t = eligible_t & declared_mask
    volumes_np = volumes_t.numpy().astype(np.float64)
    eligible_np = eligible_t.numpy().astype(np.float64)

    # Dimension-aware strain frames. The projector is a constant of the
    # reference cell; the strain derivative then acts only along the axes
    # that carry periodic boundary conditions.
    pbc_t = torch.as_tensor(pbc_np, dtype=torch.bool)
    sheet_area_t, sheet_normal_t, sheet_eligible_t = backend._l1_sheet_geometry(cells_work, pbc_t)
    wire_length_t, wire_axis_t, wire_eligible_t = backend._l1_wire_geometry(cells_work, pbc_t)
    eye_t = torch.eye(3, dtype=tdt)
    plane_t = eye_t - sheet_normal_t[:, :, None] * sheet_normal_t[:, None, :]
    wire_parallel_t = wire_axis_t[:, :, None] * wire_axis_t[:, None, :]
    projector_t = (plane_t * sheet_eligible_t[:, None, None]
                   + wire_parallel_t * wire_eligible_t[:, None, None]
                   + eye_t * eligible_t[:, None, None])
    sheet_area_np = sheet_area_t.numpy().astype(np.float64)
    sheet_eligible_np = sheet_eligible_t.numpy().astype(np.float64)
    wire_length_np = wire_length_t.numpy().astype(np.float64)
    wire_eligible_np = wire_eligible_t.numpy().astype(np.float64)
    projector_np = projector_t.numpy().astype(np.float64)

    field_t = backend._batch_field(batch, n_graphs)
    field_np = _mlx_numpy_of(field_t).astype(np.float64).reshape(n_graphs, 3)
    field_np = (torch.as_tensor(field_np, dtype=tdt) * float(field_scale)).numpy().astype(np.float64)
    total_charge_np = _mlx_numpy_of(backend._batch_total_charge(batch, n_graphs, tdt)).astype(np.float64).reshape(n_graphs)

    atom_types = getattr(batch, "atom_types", None)
    atom_types_np = None if atom_types is None else _mlx_numpy_of(atom_types).astype(np.int64).reshape(-1)
    node_attrs = getattr(batch, "node_attrs", None)
    node_attrs_np = None if node_attrs is None or atom_types_np is not None else _mlx_numpy_of(node_attrs).astype(np.float64)
    atomic_numbers_np = None
    for name in ("atomic_numbers", "z"):
        value = getattr(batch, name, None)
        if value is not None:
            atomic_numbers_np = _mlx_numpy_of(value).astype(np.int64).reshape(-1)
            break

    spins_value = getattr(batch, "spins", None)
    spins_np = None if spins_value is None else _mlx_numpy_of(spins_value).astype(np.float64).reshape(n_atoms, 3)
    ref_value = getattr(batch, "reference_spins", None)
    ref_np = None if ref_value is None else _mlx_numpy_of(ref_value).astype(np.float64).reshape(n_atoms, 3)

    graph_any_pbc = np.any(pbc_np, axis=1)
    inputs = _MLXGraphInputs(
        gpbc=mx.array(graph_any_pbc.astype(bool)),
        elastic_probe=bool(getattr(batch, "_elastic_probe", False)),
        shg_observation=_shg_retarded_width(batch),
        linear_observation=_linear_retarded_width(batch),
        bse_observation=_bse_observation_width(batch), bse_frames=_bse_frames(batch),
        bse_native_axis=mx.array(_mlx_numpy_of(batch.bse_native_axis).astype(bool).reshape(-1))
                        if getattr(batch, "bse_native_axis", None) is not None else None,
        dtype=dtype,
        n_atoms=n_atoms,
        n_edges=n_edges,
        n_graphs=n_graphs,
        pos=_mlx_array_from_numpy(pos_np.astype(np_dtype), dtype),
        shifts=_mlx_array_from_numpy(shifts_np.astype(np_dtype), dtype),
        src=mx.array(src_np.astype(np.int32), dtype=mx.int32),
        dst=mx.array(dst_np.astype(np.int32), dtype=mx.int32),
        edge_seg=_mlx_segments(src_np, n_atoms, dtype),
        graph_seg=_mlx_segments(batch_np, n_graphs, dtype),
        batch=mx.array(batch_np.astype(np.int32), dtype=mx.int32),
        edge_graph=mx.array(batch_np[src_np].astype(np.int32) if n_edges else np.zeros((0,), np.int32), dtype=mx.int32),
        atom_types=None if atom_types_np is None else mx.array(atom_types_np.astype(np.int32), dtype=mx.int32),
        node_attrs=None if node_attrs_np is None else _mlx_array_from_numpy(node_attrs_np.astype(np_dtype), dtype),
        atomic_numbers=None if atomic_numbers_np is None else mx.array(atomic_numbers_np.astype(np.int32), dtype=mx.int32),
        cells=_mlx_array_from_numpy(cells_np.astype(np_dtype), dtype),
        pbc=_mlx_array_from_numpy(pbc_np.astype(np_dtype), dtype),
        volumes=_mlx_array_from_numpy(volumes_np.astype(np_dtype), dtype),
        eligible=_mlx_array_from_numpy(eligible_np.astype(np_dtype), dtype),
        sheet_area=_mlx_array_from_numpy(sheet_area_np.astype(np_dtype), dtype),
        sheet_eligible=_mlx_array_from_numpy(sheet_eligible_np.astype(np_dtype), dtype),
        wire_length=_mlx_array_from_numpy(wire_length_np.astype(np_dtype), dtype),
        wire_eligible=_mlx_array_from_numpy(wire_eligible_np.astype(np_dtype), dtype),
        strain_projector=_mlx_array_from_numpy(projector_np.astype(np_dtype), dtype),
        field=_mlx_array_from_numpy(field_np.astype(np_dtype), dtype),
        total_charge=_mlx_array_from_numpy(total_charge_np.astype(np_dtype), dtype),
        spins=None if spins_np is None else _mlx_array_from_numpy(spins_np.astype(np_dtype), dtype),
        reference_spins=None if ref_np is None else _mlx_array_from_numpy(ref_np.astype(np_dtype), dtype),
        any_pbc=bool(np.any(pbc_np)),
        graph_any_pbc=graph_any_pbc,
        graph_all_pbc=np.all(pbc_np, axis=1),
        pbc_np=pbc_np,
        cells_np=cells_np,
        counts_np=counts_np,
        batch_np=batch_np,
        edge_perm=edge_perm,
        src_np=src_np,
        dst_np=dst_np,
        atomic_numbers_np=atomic_numbers_np,
    )

    if atom_types_np is not None and _mlx_uses_kernel(inputs.pos):
        inputs.extras["species_owner"]=atom_types_np
    if n_edges and _mlx_uses_kernel(inputs.pos):
        for name, ids, count in (("src", src_np, n_atoms), ("dst", dst_np, n_atoms),
                                 ("batch", batch_np, n_graphs), ("edge_graph", batch_np[src_np], n_graphs)):
            inputs.extras["read_"+name] = _mlx_ordered_take(getattr(inputs, name), ids, count)

    film_condition = getattr(batch, "film_condition", None)
    if film_condition is not None:
        inputs.film_condition = _mlx_array_from_numpy(_mlx_numpy_of(film_condition).astype(np_dtype).reshape(n_atoms, 4), dtype)
    film_activity = getattr(batch, "film_activity", None)
    if film_activity is not None:
        inputs.film_activity = _mlx_array_from_numpy(_mlx_numpy_of(film_activity).astype(np_dtype).reshape(n_atoms, 1), dtype)

    if need_spin_pairs:
        raise ValueError("spin pairs need the model spin cutoff; call build_spin_candidates")
    if need_dense:
        inputs.dense = _mlx_build_dense_layout(counts_np, graph_any_pbc, dtype, "float64" if np_dtype == np.float64 else "float32")
    if inputs.any_pbc:
        centers = _mlx_torch_center_images(backend, pos_np, batch_np, cells_np, pbc_np, n_graphs, tdt)
        inputs.center_image = _mlx_array_from_numpy(centers.astype(np_dtype), dtype)
        if need_dense:
            pairs = _mlx_torch_pair_images(pos_np, counts_np, cells_np, pbc_np, inputs.dense.nmax, tdt)
            inputs.pair_image = _mlx_array_from_numpy(pairs.astype(np_dtype), dtype)
    return inputs


def _mlx_build_spin_candidates(batch: Any, X: _MLXGraphInputs, cutoff: float) -> None:
    """Select spin pairs once per geometry. The device evaluates their envelope."""
    with torch.no_grad():
        edge_index = batch.edge_index.detach().cpu()
        src_all, dst_all = edge_index[0], edge_index[1]
        positions = batch.positions.detach().cpu()
        shifts = getattr(batch, "shifts", None)
        if shifts is None:
            shifts = torch.zeros((src_all.numel(), 3), dtype=positions.dtype)
        else:
            shifts = shifts.detach().cpu()
        edge_vec = positions[dst_all] + shifts - positions[src_all]
        edge_r = torch.linalg.norm(edge_vec, dim=-1)
        mask = (_spin_bond_representatives(src_all, dst_all, shifts) & (edge_r <= cutoff)).numpy()
    if X.edge_perm is not None:
        mask = mask[X.edge_perm]
    cand = np.nonzero(mask)[0]
    X.spin_candidates = (
        mx.array(cand.astype(np.int32), dtype=mx.int32),
        mx.array(X.src_np[cand].astype(np.int32), dtype=mx.int32),
        mx.array(X.dst_np[cand].astype(np.int32), dtype=mx.int32),
        mx.array(X.batch_np[X.src_np[cand]].astype(np.int32) if cand.size else np.zeros((0,), np.int32), dtype=mx.int32),
        cand,
    )


def _mlx_attach_pair_images(X: _MLXGraphInputs, torch_dtype: Any = None) -> None:
    """Attach Torch-exact pair image shifts once the dense layout exists."""
    if not X.any_pbc or X.dense is None:
        return
    np_dtype = np.float64 if X.dtype == mx.float64 else np.float32
    tdt = torch_dtype if torch_dtype is not None else (torch.float64 if np_dtype == np.float64 else torch.float32)
    pos_np = np.array(X.pos).astype(np.float64)
    pairs = _mlx_torch_pair_images(pos_np, X.counts_np, X.cells_np, X.pbc_np, X.dense.nmax, tdt)
    X.pair_image = _mlx_array_from_numpy(pairs.astype(np_dtype), X.dtype)


def _mlx_torch_center_images(backend, pos_np, batch_np, cells_np, pbc_np, n_graphs, tdt) -> np.ndarray:
    """round(frac) of minimal_image_relative_positions, in Torch arithmetic."""
    positions = torch.as_tensor(pos_np, dtype=tdt)
    batch = torch.as_tensor(batch_np, dtype=torch.long)
    center = backend.scatter_mean(positions, batch, dim_size=n_graphs)
    rel = positions - center[batch]
    pbc_b = torch.as_tensor(pbc_np, dtype=torch.bool)
    cells = torch.as_tensor(cells_np, dtype=tdt)
    cells = cells + torch.as_tensor(_orthogonal_cell_fill(cells_np, pbc_np), dtype=tdt)
    safe = torch.where(pbc_b.any(dim=1)[:, None, None], cells, torch.eye(3, dtype=tdt).expand_as(cells))
    inv_cell = torch.linalg.inv(safe)
    frac = torch.einsum("ni,nij->nj", rel, inv_cell[batch])
    return (torch.round(frac) * pbc_b[batch].to(tdt)).numpy().astype(np.float64)


def _mlx_torch_pair_images(pos_np, counts_np, cells_np, pbc_np, nmax, tdt, *, anchor_only=False) -> np.ndarray:
    """round(frac) of _minimum_image_pair_matrix per graph, in Torch arithmetic."""
    out = np.zeros((int(counts_np.shape[0]), nmax, 1 if anchor_only else nmax, 3), dtype=np.float64)
    start = 0
    for g, count in enumerate(counts_np.tolist()):
        count = int(count)
        if count and bool(np.any(pbc_np[g])):
            pos = torch.as_tensor(pos_np[start:start + count], dtype=tdt)
            if anchor_only:
                out[g, :count, 0] = _charge_branch_images(pos, torch.as_tensor(cells_np[g], dtype=tdt),
                                                         torch.as_tensor(pbc_np[g])).numpy()
                start += count
                continue
            cell = _complete_nonperiodic_cell(
                torch.as_tensor(cells_np[g], dtype=tdt), torch.as_tensor(pbc_np[g]))
            dr = pos[:, None, :] - pos[None, :, :]
            frac = torch.einsum("ijc,cd->ijd", dr, torch.linalg.inv(cell))
            periodic = torch.as_tensor(pbc_np[g], dtype=tdt).view(1, 1, 3)
            out[g, :count, :count] = (torch.round(frac) * periodic).numpy()
        start += count
    return out


_MLX_HELMERT_CACHE: Dict[Tuple[int, str], np.ndarray] = {}


def _mlx_build_dense_layout(counts: np.ndarray, graph_any_pbc: np.ndarray, dtype, dtype_name: str) -> _MLXDenseLayout:
    n_graphs = int(counts.shape[0])
    n_atoms = int(counts.sum())
    nmax = max(2, int(counts.max()) if n_graphs else 2)
    starts = np.zeros((n_graphs,), dtype=np.int64)
    if n_graphs > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    local = np.arange(nmax)[None, :]
    valid = local < counts[:, None]
    index = np.where(valid, starts[:, None] + local, n_atoms).astype(np.int32)
    flat = np.zeros((n_atoms,), dtype=np.int32)
    for g in range(n_graphs):
        c = int(counts[g])
        flat[starts[g]:starts[g] + c] = g * nmax + np.arange(c)
    helmert = np.zeros((n_graphs, nmax, nmax - 1), dtype=np.float64)
    reduced_mask = np.zeros((n_graphs, nmax - 1), dtype=np.float64)
    for g in range(n_graphs):
        c = int(counts[g])
        key = (c, dtype_name)
        basis = _MLX_HELMERT_CACHE.get(key)
        if basis is None:
            basis = _mlx_torch_helmert(c, dtype_name)
            _MLX_HELMERT_CACHE[key] = basis
        if c > 1:
            helmert[g, :c, :c - 1] = basis
            reduced_mask[g, :c - 1] = 1.0
    pair = valid[:, :, None] & valid[:, None, :] & (~np.eye(nmax, dtype=bool))[None]
    np_dtype = np.float64 if dtype == mx.float64 else np.float32
    eps = float(np.finfo(np_dtype).eps)
    floor = np.full(len(counts), 5.e-2, dtype=np.float64)
    return _MLXDenseLayout(
        nmax=nmax,
        index=mx.array(index, dtype=mx.int32),
        mask=mx.array(valid.astype(np_dtype), dtype=dtype),
        flat=mx.array(flat, dtype=mx.int32),
        counts=counts.copy(),
        counts_mx=mx.array(counts.astype(np_dtype), dtype=dtype),
        helmert=mx.array(helmert.astype(np_dtype), dtype=dtype),
        reduced_mask=mx.array(reduced_mask.astype(np_dtype), dtype=dtype),
        pair_mask=mx.array(pair.astype(np_dtype), dtype=dtype),
        graph_any_pbc=graph_any_pbc.copy(),
        pol_floor=mx.array(floor.astype(np_dtype), dtype=dtype),
    )


def _mlx_to_dense(values: mx.array, layout: _MLXDenseLayout, fill: float = 0.0) -> mx.array:
    pad_shape = (1,) + tuple(values.shape[1:])
    padded = mx.concatenate([values, mx.full(pad_shape, fill, dtype=values.dtype)], axis=0)
    return mx.take(padded, layout.index.reshape(-1), axis=0).reshape(
        (int(layout.index.shape[0]), layout.nmax) + tuple(values.shape[1:])
    )


def _mlx_from_dense(values: mx.array, layout: _MLXDenseLayout) -> mx.array:
    flat = values.reshape((-1,) + tuple(values.shape[2:]))
    return mx.take(flat, layout.flat, axis=0)


# --------------------------------------------------------------------------
# MLX engine: the E3-miu-GNN model family in MLX.
#
# MLX mirror of the E3-miu-GNN Torch model family.
#
# Every function here ports one Torch module or method line by line.
# Parameters and buffers are read by their Torch
# ``state_dict``/``named_buffers`` names from a flat dict ``P``, so
# checkpoints map one to one and values (including non-persistent buffers
# such as ``st_basis``) are bit-identical to the Torch module the frontend
# loaded.
#
# Batched per-graph solvers (QEq, polarization) use a padded dense layout;
# padded rows are parked on a large diagonal so they never mix with real
# atoms, which reproduces the per-graph Torch loops exactly while running as
# one batch.
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# MLX engine: nn.
# --------------------------------------------------------------------------
def _mlx_linear(P: Dict[str, mx.array], name: str, x: mx.array) -> mx.array:
    weight = P[name + ".weight"]
    bias = P.get(name + ".bias")
    if bias is None:
        return x @ weight.T
    if x.ndim == 2:
        return mx.addmm(bias, x, weight.T)
    return x @ weight.T + bias


def _mlx_mlp(P, name: str, x: mx.array) -> mx.array:
    """Sequential(Linear, SiLU, Linear) as used by every head in the model."""
    return _mlx_linear(P, name + ".2", _mlx_silu(_mlx_linear(P, name + ".0", x)))


def _mlx_layer_norm(P, name: str, x: mx.array, eps: float = 1e-5) -> mx.array:
    return _mlx_fast_layer_norm(x, P[name + ".weight"], P[name + ".bias"], eps)


def _mlx_channel_linear(P, name: str, v: mx.array) -> mx.array:
    """Linear over the channel axis of (N, H, 3): Torch's permute-linear-permute."""
    return P[name + ".weight"] @ v


# --------------------------------------------------------------------------
# MLX engine: structure.
# --------------------------------------------------------------------------
@dataclass
class _MLXCoreSpec:
    prefix: str
    o3: bool
    use_l3: bool
    num_layers: int
    hidden: int
    r_max: float
    rbf_kind: str  # gaussian | trainable | bessel
    enable_film: bool
    element_encoder: Optional[Dict[str, Any]] = None
    n_chunks: int = 10
    smooth_neighbors: bool = False
    cutoff_c2: bool = False


@dataclass
class _MLXModelSpec:
    mixed: bool
    hidden: int
    ground: _MLXCoreSpec
    response: _MLXCoreSpec
    has_wavefunction: bool
    waloss_dim: int
    alpha_factor: float
    field_scale: float
    qeq_hardness_min: float
    enable_film: bool
    enable_qeq: bool
    enable_pme: bool
    enable_deq: bool
    enable_d4: bool
    enable_spin: bool
    enable_dmi: bool
    coupling_iterations: int
    coupling_tol: float
    response_phantom_active: bool = False
    film_zero_field: bool = False
    qeq: Optional[Dict[str, float]] = None
    deq: Optional[Dict[str, float]] = None
    spin: Optional[Dict[str, float]] = None
    d4_functional: str = "pbe"
    ground_inversion_average: bool = False
    periodic_charge_displacement: bool = True
    periodic_charge_flow: bool = False
    metric_sigma: Optional[float] = None
    elastic_active: bool = False
    binding_active: bool = False
    # Base mode with a positive w_stiffness_sheet or w_binding_energy_areal:
    # the L1-only path also returns the sheet stiffness and bilayer binding
    # heads, so no Torch ground_auxiliary pass is needed.
    ground_auxiliary: bool = False
    optics_poles: int = 16
    optics_enable_drude: bool = True
    shg_normalize_multipoles: bool = False
    linear_normalize_multipoles: bool = False
    optical_sum_budget: bool = False
    learn_ipa_response: bool = False
    shg_energy_reference: str = "ipa"
    static_em_closure_mode: str = "legacy"
    ionic_closure: str = "legacy"
    ionic_soft_thz2: float = 1.e-3
    socket_plan: Optional[_SocketPlan] = None
    optics_q0: float = 6.0
    optics_bse_q0: float = 9.0
    optics_shg_q0: float = 7.5
    optics_gamma_floor: float = 0.08
    pes_moment_cutoff: float = 0.
    optics_gap_floor: float = 1e-3
    gap_temperature: float = 1.0
    gap_threshold: float = 0.5
    carrier_threshold: float = 0.5
    split_gap_axis: bool = False
    permuted_shg: bool = False
    linear_work: bool = False
    ionic_internal: bool = False
    standalone_static_em: bool = False
    optical_sockets: Tuple[str, ...] = ()
    band_active: bool = False
    epc_active: bool = False
    orbital_shells: Tuple[int, ...] = ()
    band_cutoff: float = 7.5
    band_soc: bool = False
    band_orthogonal: bool = False
    band_k_path: Optional[int] = None
    ipa_mode: str = "off"
    optical_band_inline: bool = False
    optical_k_grid: int = 6
    optical_band_window_ev: float = 8.
    optical_eta_ipa_ev: float = .08
    optical_local_dipoles: bool = False
    optical_frozen_frame: bool = False
    optical_local_fields: bool = False
    optical_microscopic_fields: bool = False
    optical_shg_quadrature: str = "auto"
    optical_mixing_rule: str = "additive"
    optical_pole_model: str = "continuum"
    optical_population: str = "auto"
    optical_field_model: str = "legacy"
    optical_mesh_policy: str = "fixed"
    optical_axis_policy: str = "prior"
    optical_pair_model: str = "none"
    optical_pair_span_ev: float = .1


def _mlx_core_spec(core: Any, prefix: str) -> _MLXCoreSpec:
    name = type(core).__name__
    o3 = name.endswith("O3") or hasattr(core, "use_l3")
    use_l3 = bool(getattr(core, "use_l3", False))
    rbf_name = type(core.rbf).__name__
    rbf_kind = {"GaussianRBF": "gaussian", "TrainableGaussianRBF": "trainable", "BesselRBF": "bessel"}.get(rbf_name)
    if rbf_kind is None:
        raise NotImplementedError(f"MLX engine does not support radial basis {rbf_name}")
    encoder = getattr(core, "element_encoder", None)
    encoder_spec = None
    if encoder is not None:
        encoder_spec = dict(
            max_z=int(encoder.max_z), aug_prob=float(encoder.aug_prob),
            aug_noise_std=float(encoder.aug_noise_std), aug_mix_max=float(encoder.aug_mix_max),
        )
    return _MLXCoreSpec(
        prefix=prefix,
        o3=bool(o3),
        use_l3=use_l3,
        num_layers=len(core.layers),
        hidden=int(core.hidden),
        r_max=float(core.r_max),
        rbf_kind=rbf_kind,
        enable_film=bool(getattr(core, "enable_film", False)) and len(getattr(core, "film_layers", [])) > 0,
        element_encoder=encoder_spec,
        n_chunks=(18 if use_l3 else 12) if o3 else 10,
        smooth_neighbors=bool(getattr(core, "smooth_neighbors", False)),
        cutoff_c2=isinstance(core.cutoff, PolynomialCutoff),
    )


def _live_band_geometry(model):
    """Match the actual socket, including a basis/metric changed after construction."""
    modules = getattr(model, "socket_modules", {})
    if "band_hamiltonian" in modules:
        head = modules["band_hamiltonian"]
        return tuple(head.shells), head.radius, head.soc, head.orthogonal, head.k_path
    cfg = getattr(model, "cfg", None)
    return (_orbital_shells(getattr(cfg, "orbital_basis_spec", None) or getattr(cfg, "orbital_basis", None)),
            _band_cutoff(getattr(cfg, "band_cutoff", None)), bool(getattr(cfg, "enable_soc", False)),
            bool(getattr(cfg, "orthogonal_wannier", False)), getattr(cfg, "k_path", None))


def _uses_linear_work(model):
    sockets = getattr(model, "socket_modules", {})
    return "epc_socket" in sockets and bool(getattr(sockets["epc_socket"], "_linear_work", False))


def _mlx_spec_from_torch(model: Any) -> _MLXModelSpec:
    cfg = model.cfg
    shells, radius, soc, orthogonal, k_path = _live_band_geometry(model)
    mixed = type(model).__name__ == "MixedGranularityE3GNN" or hasattr(model, "spin_layer")
    unit = str(getattr(cfg, "polarizability_unit", "angstrom3")).lower()
    # Honour the Torch lazy routing: an inactive socket contributes no graph
    # on either backend. Models without a socket selection keep the config.
    selected = getattr(model, "active_sockets", None)
    has_selection = selected is not None
    active = set(selected or ())
    spin_active = ("spin_hamiltonian" in active) if has_selection else bool(cfg.enable_spin)
    dispersion_active = ("d4_dispersion" in active) if has_selection else bool(cfg.enable_d4)
    domain_active = ("electrostatics_qeq" in active) if has_selection else True
    optical = getattr(model, "optical", None)
    bank = getattr(optical, "bank", None)
    q0 = float(getattr(bank, "q0", 6.))
    spec = _MLXModelSpec(
        socket_plan=model.sockets.plan() if mixed else None,
        mixed=bool(mixed),
        hidden=int(cfg.num_channels),
        ground=_mlx_core_spec(model.ground.core, "ground.core"),
        response=_mlx_core_spec(model.ground.core, "ground.core"),
        has_wavefunction=getattr(model, "wavefunction_head", None) is not None,
        waloss_dim=int(getattr(cfg, "waloss_dim", 0) or 0),
        alpha_factor=ALPHA_VOLUME_TO_EV_PER_FIELD2 if unit == "angstrom3" else 1.0,
        field_scale=float(cfg.field_scale),
        qeq_hardness_min=float(getattr(cfg, "qeq_hardness_min", 0.25)),
        enable_film=bool(getattr(cfg, "enable_film", False)),
        enable_qeq=bool(getattr(cfg, "enable_qeq", False) and domain_active),
        enable_pme=bool(getattr(cfg, "enable_pme", False) and domain_active),
        enable_deq=bool(getattr(cfg, "enable_deq", False)),
        enable_d4=bool(getattr(cfg, "enable_d4", False) and dispersion_active),
        enable_spin=bool(getattr(cfg, "enable_spin", False) and spin_active),
        enable_dmi=bool(getattr(cfg, "enable_dmi", False) and spin_active),
        coupling_iterations=int(getattr(cfg, "coupling_iterations", 2)),
        coupling_tol=float(getattr(cfg, "coupling_tol", 1e-5)),
        response_phantom_active=bool(getattr(model, "_response_phantom_active", False)),
        film_zero_field=bool(cfg.film_zero_field),
        d4_functional=str(getattr(cfg, "d4_functional", "pbe")),
        ground_inversion_average=False,
        periodic_charge_displacement=bool(cfg.periodic_charge_displacement),
        periodic_charge_flow=bool(cfg.periodic_charge_flow),
        metric_sigma=float(cfg.qeq_smearing) if cfg.physics_revision >= 3 else None,
        elastic_active=bool("elastic_mechanics" in getattr(model, "active_sockets", ())),
        binding_active=bool(getattr(model, "binding_head", None) is not None
                            and "pes_core" in getattr(model, "active_sockets", ())),
        ground_auxiliary=bool(getattr(model, "_ground_auxiliary_heads", False)),
        band_active="band_hamiltonian" in active, epc_active="epc_socket" in active,
        orbital_shells=shells, pes_moment_cutoff=float(getattr(model.ground, "moment_cutoff", 0.)),
        band_cutoff=radius, band_soc=soc, band_orthogonal=orthogonal, band_k_path=k_path,
        standalone_static_em=optical is None and "static_em" in getattr(model, "active_sockets", ()),
        optical_sockets=tuple(sorted(
            set(getattr(model, "active_sockets", ()))
            & {"static_em", "linear_optics_rpa", "exciton_bse", "nonlinear_shg"})) if optical is not None else (),
        optics_poles=int(getattr(optical, "count", 16)),
        ipa_mode=_ipa_status(model), optical_k_grid=int(getattr(cfg, "optical_k_grid", 6)),
        optical_band_window_ev=float(getattr(cfg, "optical_band_window_ev", 8.)),
        optical_eta_ipa_ev=float(getattr(cfg, "optical_eta_ipa_ev", .08)),
        optical_local_dipoles=bool(getattr(cfg, "optical_local_dipoles", False)),
        optical_frozen_frame=bool(getattr(cfg, "optical_frozen_frame", False)),
        optical_local_fields=bool(getattr(cfg, "optical_local_fields", False)),
        optical_microscopic_fields=bool(getattr(cfg, "optical_microscopic_fields", False)),
        optical_shg_quadrature=_ipa_shg_rule(cfg),
        optical_mixing_rule=_ipa_mixing_rule(cfg),
        optical_pole_model=str(getattr(cfg,"optical_pole_model","continuum")),
        optical_population=str(getattr(cfg,"optical_population","auto")),
        optical_band_inline=bool(getattr(cfg,"optical_band_inline",False)),
        optical_field_model=str(getattr(cfg, "optical_field_model", "legacy")),
        optical_mesh_policy=str(getattr(cfg, "optical_mesh_policy", "fixed")),
        optical_axis_policy=str(getattr(cfg, "optical_axis_policy", "prior")),
        optical_pair_model=str(getattr(cfg, "optical_pair_model", "none")),
        optical_pair_span_ev=float(getattr(cfg, "optical_pair_span_ev", .1)),
        optics_enable_drude=bool(getattr(optical, "enable_drude", True)),
        learn_ipa_response=getattr(optical, "ipa_reaction", None) is not None,
        linear_normalize_multipoles=bool(getattr(getattr(optical,"rank2",None),"normalize_multipoles",False)),
        optical_sum_budget=bool(getattr(optical,"optical_sum_budget",False)),
        shg_normalize_multipoles=bool(getattr(getattr(optical,"rank3",None),"normalize_multipoles",False)),
        shg_energy_reference=getattr(optical, "shg_energy_reference", "ipa"),
        ionic_closure=cfg.ionic_closure, ionic_soft_thz2=cfg.ionic_soft_thz2,
        static_em_closure_mode=cfg.static_em_closure_mode,
        optics_q0=q0,
        optics_bse_q0=float(getattr(getattr(optical, "bse_bank", None), "q0", 1.5 * q0)),
        optics_shg_q0=float(getattr(getattr(optical, "shg_bank", None), "q0", 1.25 * q0)),
        optics_gamma_floor=float(getattr(bank, "gamma_floor", .08)),
        gap_temperature=float(getattr(getattr(getattr(model, "optical", None), "prior", None), "temperature", 1.0)),
        gap_threshold=float(getattr(getattr(getattr(model, "optical", None), "prior", None), "threshold", 0.5)),
        carrier_threshold=float(getattr(getattr(getattr(model, "optical", None), "prior", None), "carrier_threshold", .5)),
        split_gap_axis=bool(getattr(getattr(getattr(model, "optical", None), "prior", None), "split_axis", False)),
        permuted_shg=bool(getattr(optical, "permuted_shg", False)),
        linear_work=_uses_linear_work(model),
        ionic_internal=bool(getattr(getattr(optical, "ionic", None), "project_internal", False)),
        optics_gap_floor=float(getattr(getattr(getattr(model, "optical", None), "prior", None),
                                      "floor", 1e-3)),
    )
    if mixed and getattr(model, "qeq", None) is not None:
        q = model.qeq
        spec.qeq = dict(
            open_green=bool(getattr(q,"open_green",False)),
            smearing=float(q.smearing), use_pme=bool(q.use_pme), gaussian_pme=bool(q.gaussian_pme),
            gaussian_molecular=q.gaussian_molecular, molecular_hardness_boost=q.molecular_hardness_boost,
            pme_smearing=float(q.pme_smearing),
            pme_lr_wavelength=float(q.pme_lr_wavelength), stability_floor=float(q.stability_floor),
            ew3dc=bool(getattr(q, "ew3dc", False)),
        )
    if mixed and getattr(model, "polarization_solver", None) is not None:
        d = model.polarization_solver
        spec.deq = dict(damping=float(d.damping), alpha_max=float(d.alpha_max), smearing=float(d.smearing),
                        open_green=bool(getattr(d,"open_green",False)),
                        full_tensor=bool(getattr(d, "full_tensor", False)),
                        permanent_interactions=bool(getattr(d, "permanent_interactions", False)),
                        field_factor=float(getattr(d, "field_factor", ALPHA_VOLUME_TO_EV_PER_FIELD2)))
    if mixed and getattr(model, "spin_layer", None) is not None:
        s = model.spin_layer
        spec.spin = dict(hidden=int(s.hidden), spin_cutoff=float(s.spin_cutoff), enable_dmi=bool(s.enable_dmi),
                         smooth_pairs=bool(getattr(s, "smooth_pairs", False)),
                         exchange_odd=bool(getattr(s, "exchange_odd", False)),
                         cutoff_c2=isinstance(s.cutoff, PolynomialCutoff))
    return spec
