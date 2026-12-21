

def _batch_num_graphs(batch: Any) -> int:
    if hasattr(batch, "ptr"):
        return int(batch.ptr.numel() - 1)
    return int(getattr(batch, "num_graphs", 1))


def _batch_field(batch: Any, num_graphs: int) -> torch.Tensor:
    pos = batch.positions
    field_value = getattr(batch, "field", None)
    if field_value is None:
        return torch.zeros((num_graphs, 3), dtype=pos.dtype, device=pos.device)
    out = torch.as_tensor(field_value, dtype=pos.dtype, device=pos.device)
    if out.numel() == 3:
        return out.reshape(1, 3).expand(num_graphs, 3)
    if out.numel() == 3 * num_graphs:
        return out.reshape(num_graphs, 3)
    raise ValueError(f"field cannot be reshaped to ({num_graphs}, 3): {tuple(out.shape)}")


def _batch_total_charge(batch: Any, num_graphs: int, dtype: torch.dtype) -> torch.Tensor:
    value = getattr(batch, "total_charge", None)
    if value is None:
        return torch.zeros((num_graphs,), dtype=dtype, device=batch.positions.device)
    out = torch.as_tensor(value, dtype=dtype, device=batch.positions.device).reshape(-1)
    if out.numel() == 1:
        return out.expand(num_graphs)
    if out.numel() != num_graphs:
        raise ValueError(f"total_charge has {out.numel()} values for {num_graphs} graphs")
    return out


def _batch_atomic_numbers(batch: Any, type_zs: torch.Tensor) -> torch.Tensor:
    for name in ("atomic_numbers", "z"):
        value = getattr(batch, name, None)
        if value is not None:
            return torch.as_tensor(value, device=batch.positions.device, dtype=torch.long).reshape(-1)
    atom_types = batch.atom_types.reshape(-1).to(device=batch.positions.device, dtype=torch.long)
    return type_zs.to(batch.positions.device)[atom_types]


def _orthogonal_cell_fill(cells: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Unit rows that complete zero non-periodic lattice vectors to a full basis.

    ASE/extXYZ commonly store a sheet or wire with ``[0, 0, 0]`` vacuum rows
    (for example ``pbc=[F, F, T]`` with ``a1 = a2 = 0``), which makes the
    3x3 cell singular. A minimum-image shift only needs fractional
    coordinates along periodic axes. Each zero row with ``pbc`` False is
    replaced by a unit vector orthogonal to all other rows (Gram-Schmidt over
    the Cartesian axes), so the dual vectors of the periodic rows, and hence
    the periodic fractional coordinates, are exactly those of the
    pseudo-inverse, while the matrix becomes invertible. The return value is
    the additive fill (zero on every other row and on 3D or 0D cells).
    """
    cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3, 3)
    pbc = np.asarray(pbc, dtype=bool).reshape(-1, 3)
    if pbc.shape[0] == 1 and cells.shape[0] > 1:
        pbc = np.broadcast_to(pbc, (cells.shape[0], 3))
    fill = np.zeros_like(cells)
    norms = np.linalg.norm(cells, axis=-1)
    missing = (~pbc) & (norms < 1e-8) & pbc.any(axis=-1, keepdims=True)
    def orthogonal_part(vector, basis):
        residual = np.array(vector, dtype=np.float64)
        for unit in basis:
            residual = residual - np.dot(residual, unit) * unit
        return residual

    for graph in np.flatnonzero(missing.any(axis=-1)):
        # Orthonormalize the kept rows first: lattice rows are generally
        # oblique, and projecting onto them one at a time would not remove
        # the in-plane component.
        basis = []
        for row in range(3):
            if missing[graph, row]:
                continue
            residual = orthogonal_part(cells[graph, row], basis)
            length = np.linalg.norm(residual)
            if length > 1e-12 * max(norms[graph, row], 1.0):
                basis.append(residual / length)
        for row in np.flatnonzero(missing[graph]):
            best = max((orthogonal_part(candidate, basis) for candidate in np.eye(3)),
                       key=np.linalg.norm)
            best = best / np.linalg.norm(best)
            fill[graph, row] = best
            basis.append(best)
    return fill


def _complete_nonperiodic_cell(cell: torch.Tensor, pbc: torch.Tensor) -> torch.Tensor:
    """Torch cell with zero non-periodic rows completed for inversion."""
    fill = _orthogonal_cell_fill(cell.detach().cpu().double().numpy(),
                                 pbc.detach().cpu().numpy())
    if not fill.any():
        return cell
    return cell + torch.as_tensor(fill, dtype=cell.dtype, device=cell.device).reshape(cell.shape)


def _image_partition(v, present, width2, xp):
    """C² partition of nearby periodic images, including multiply tied faces.

    A competitor j can only suppress i when it is closer. A closest
    image always has weight one before normalization. Any image farther
    than width2 above the minimum in squared distance has weight and
    first two derivatives zero, and cannot affect the remaining weights.
    No derivative of a shortest-image index is required.
    """
    sq = xp.sum(v*v, axis=-1)
    weights = present
    for j in range(v.shape[-2]):
        excess = (sq-sq[..., j:j+1])/width2
        x = xp.clip(excess, 0., 1.)*present[..., j:j+1]
        weights = weights*((1.-x)**3*(1.+3.*x+6.*x*x))
    return weights/xp.sum(weights, axis=-1)[..., None]


def _metric_image_plan(positions, cell, pbc, sigma):
    """Integer geometry only. Work in the periodic subspace, never the vacuum."""
    xyz = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    axes = np.array(pbc, dtype=bool).reshape(3)
    lattice = np.ascontiguousarray(np.asarray(cell, dtype=float).reshape(3, 3)[axes])
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0.:
        raise ValueError("A positive charge smearing in angstrom is required for periodic images")
    # Cache only small, immutable CPU plans. No live tensors or AD tapes.
    build = _metric_image_bytes if len(xyz) <= 24 else _metric_image_bytes.__wrapped__
    return build(xyz.tobytes(), lattice.tobytes(), tuple(axes.tolist()), sigma)


@functools.lru_cache(maxsize=512)
def _metric_image_bytes(sites, periodic_rows, flags, sigma):
    """Complete closest-vector search, with a certified finite candidate box.

    Write an image vector as perpendicular residual + f B, G = B B^T.
    Comparing to its neighbours f +/- e_i gives
    |(f G)_i| <= (G_ii + width²)/2 for every relevant image. Thus
    |f| <= (diag(G) + width²) |G^{-1}| / 2 componentwise, even for an
    oblique cell. Integer basis reduction affects cost only.
    """
    pos = np.frombuffer(sites, dtype=float).reshape(-1, 3)
    b = np.frombuffer(periodic_rows, dtype=float).reshape(-1, 3)
    axes = np.asarray(flags, dtype=bool)
    n, d = len(pos), len(b)
    # The squared distance scale for two equal Gaussian clouds.
    width2 = 4.*sigma*sigma
    if not d or n < 2:
        return np.zeros((n, n, 1, 3)), np.ones((n, n, 1)), width2
    mat = np.eye(3, dtype=np.int64)[axes]
    gram = b@b.T
    if d > 1:
        # For a reduced or rectangular lattice no external reduction is needed.
        diag = np.diag(gram)
        if np.any(np.abs(gram-np.diag(diag)) > .501*np.minimum.outer(diag, diag)):
            from ase.geometry import minkowski_reduce
            work = np.eye(3)
            work[:d] = b
            if d == 2:
                work[2] = np.cross(b[0], b[1])
            _, op = minkowski_reduce(work, pbc=np.arange(3) < d)
            rot = np.asarray(op[:d, :d], dtype=np.int64)
            mat, b = rot@mat, rot@b
            gram = b@b.T
    inv = np.linalg.inv(gram)
    limit = .5*(np.diag(gram)+width2)@np.abs(inv)
    span = np.floor(.5+limit+1.e-10).astype(int)
    i, j = np.triu_indices(n, 1)
    dr = pos[i]-pos[j]
    center = np.rint(dr@(b.T@inv))
    y = dr-center@b
    # Work with differences of squared lengths. Large perpendicular
    # coordinates therefore cannot obscure a tie in the periodic plane.
    table = np.asarray(list(itertools.product(*(range(-s, s+1) for s in span))), float)
    t = table@b
    cost = np.sum(t*t, axis=1)
    size = max(1, (1 << 18)//len(t))
    candidates, width = [], 1
    for start in range(0, len(i), size):
        part = y[start:start+size]
        diff = cost-2.*(part@t.T)
        active = diff <= diff.min(-1, keepdims=True)+width2*(1.+1.e-6)
        row, col = np.nonzero(active)
        counts = active.sum(-1)
        lane = np.arange(len(row))-np.repeat(counts.cumsum()-counts, counts)
        width = max(width, int(counts.max()))
        candidates.append((start+row, lane, col))
    # Both orientations share the same lanes, with exactly opposite shifts.
    image = np.zeros((n, n, width, 3))
    present = np.zeros((n, n, width))
    np.fill_diagonal(present[..., 0], 1.)
    for row, lane, col in candidates:
        offsets = (center[row]+table[col])@mat
        u, v = i[row], j[row]
        image[u,v,lane], image[v,u,lane] = offsets, -offsets
        present[u,v,lane] = present[v,u,lane] = 1.
    return image, present, width2


def _charge_flow_frames(pos, cells, axes, counts, sigma):
    """Frozen local gauges for the charge Jacobian, common to Torch and MLX.

    These are displacements, never distances for a scalar kernel. At an
    inversion centre the mean of a pair of opposite images vanishes, even
    though each Coulomb interaction is at a finite separation.
    """
    start = 0
    frames = []
    for cell, pbc, count in zip(cells, axes, counts):
        p = np.asarray(pos[start:start+count], dtype=float)
        start += count
        if not np.any(pbc):
            frames.append(np.zeros((count, count, 3)))
            continue
        offsets, present, width2 = _metric_image_plan(p, cell, pbc, sigma)
        dr = p[:, None, None]-p[None, :, None]-offsets@cell
        if dr.shape[-2] == 1:
            frames.append(-dr[..., 0, :])
        else:
            weight = _image_partition(dr, present, width2, np)
            frames.append(-np.sum(weight[..., None]*dr, axis=-2))
    return frames


def _metric_pair_moments(delta, cell, images, present, width2, xp, *, tensor):
    """First and second moments of one periodic pair, with live strain AD.

    Interpolate the *squared lengths* separately from the displacements.
    At a half translation the field cancels, but the scalar interaction
    and even dipole tensor must survive. No inverse norm of a mean vector.
    """
    shifts = images.reshape(*cell.shape[:-2], -1, 3)@cell
    vectors = delta[..., None, :]-shifts.reshape(images.shape)
    if images.shape[-2] == 1:
        dr = vectors[..., 0, :]
        return dr, _bsum(dr*dr, -1, xp), None
    weights = _image_partition(vectors, present, width2, xp)
    first = _bsum(vectors*weights[..., None], -2, xp)
    square = _bsum(_bsum(vectors*vectors, -1, xp)*weights, -1, xp)
    dyad = None
    if tensor:
        # Normalize each dyad before computing the mean. A tie need
        # not have a unique direction, even in a centrosymmetric cell.
        unit = vectors/xp.sqrt(xp.clip(_bsum(vectors*vectors, -1, xp), 1.e-12, None))[..., None]
        dyad = _bsum(unit[..., :, None]*unit[..., None, :]*weights[..., None, None], -3, xp)
    return first, square, dyad


def _torch_pair_moments(pos, cell, pbc, sigma, *, tensor=False):
    if sigma is None or not bool(pbc.any().detach().cpu()):
        dr = _minimum_image_pair_matrix(pos, cell, pbc)
        return dr, torch.sum(dr*dr, dim=-1), None
    off, present, width2 = _metric_image_plan(_mlx_numpy_of(pos), _mlx_numpy_of(cell),
                                               _mlx_numpy_of(pbc), sigma)
    return _metric_pair_moments(pos[:, None]-pos[None], cell, pos.new_tensor(off),
                                pos.new_tensor(present), width2, torch, tensor=tensor)


def _charge_branch_images(pos, cell, pbc):
    """Legacy polarization branch relative to atom zero. No pair-distance smoothing."""
    basis = _complete_nonperiodic_cell(cell, pbc)
    fraction = (pos - pos[:1]) @ torch.linalg.inv(basis)
    return torch.round(fraction) * pbc.to(dtype=pos.dtype)


def _charge_displacements(pos, cell, image):
    return pos - pos[..., :1, :] - image @ cell


def _minimum_image_pair_matrix(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
) -> torch.Tensor:
    """Return r_i-r_j with a differentiable minimum-image convention."""
    dr = positions[:, None, :] - positions[None, :, :]
    if bool(torch.any(pbc).detach().cpu()):
        # Zero vacuum rows are completed so the inverse exists; the periodic
        # fractions and the reconstructed vectors are unchanged.
        cell = _complete_nonperiodic_cell(cell, pbc)
        inv = torch.linalg.inv(cell)
        frac = torch.einsum("ijc,cd->ijd", dr, inv)
        periodic = pbc.to(dtype=positions.dtype).view(1, 1, 3)
        frac = frac - torch.round(frac) * periodic
        dr = torch.einsum("ijc,cd->ijd", frac, cell)
    return dr


def _batch_cell_pbc(batch: Any, num_graphs: int) -> Tuple[torch.Tensor, torch.Tensor]:
    cells = _reshape_batched_cell(batch.cell, num_graphs)
    pbc_value = getattr(batch, "pbc", None)
    if pbc_value is None:
        pbc = torch.zeros((num_graphs, 3), dtype=torch.bool, device=batch.positions.device)
    else:
        pbc = torch.as_tensor(pbc_value, dtype=torch.bool, device=batch.positions.device).reshape(-1, 3)
        if pbc.shape[0] == 1 and num_graphs > 1:
            pbc = pbc.expand(num_graphs, 3)
    return cells, pbc


def _graph_cell_pbc(batch: Any, graph_index: int, num_graphs: int) -> Tuple[torch.Tensor, torch.Tensor]:
    cells, pbc = _batch_cell_pbc(batch,num_graphs)
    return cells[graph_index], pbc[graph_index]


@dataclass
class _DifferentiableGeometryState:
    batch: Any
    base_positions: torch.Tensor
    original_cell: torch.Tensor
    original_shifts: Optional[torch.Tensor]
    strain: Optional[torch.Tensor]
    volumes: torch.Tensor
    stress_eligible: torch.Tensor
    sheet_area: Optional[torch.Tensor]
    sheet_eligible: Optional[torch.Tensor]
    wire_length: Optional[torch.Tensor]
    wire_eligible: Optional[torch.Tensor]

    def restore(self, batch: Any) -> None:
        batch.positions = self.base_positions
        batch.cell = self.original_cell
        if self.original_shifts is not None:
            batch.shifts = self.original_shifts


def _prepare_differentiable_geometry(
    batch: Any,
    *,
    compute_forces: bool,
    compute_bec: bool,
    compute_stress: bool,
    compute_piezoelectric: bool = False,
    compute_stress_components: bool = False,
    include_sheet: bool = False,
    detach_positions: bool = False,
) -> _DifferentiableGeometryState:
    """Attach an infinitesimal homogeneous strain to one batched geometry."""
    working_batch = copy.copy(batch)
    base_positions = batch.positions
    if (compute_forces or compute_bec) and not base_positions.requires_grad:
        if detach_positions:
            base_positions = base_positions.detach()
        base_positions.requires_grad_(True)
    working_batch.positions = base_positions
    graph_count = _batch_num_graphs(batch)
    original_cell = batch.cell
    cells = _reshape_batched_cell(original_cell, graph_count).to(
        device=base_positions.device, dtype=base_positions.dtype
    )
    pbc_value = getattr(batch, "pbc", None)
    if pbc_value is None:
        pbc = torch.zeros(
            (graph_count, 3), dtype=torch.bool, device=base_positions.device
        )
    else:
        pbc = torch.as_tensor(
            pbc_value, dtype=torch.bool, device=base_positions.device
        ).reshape(-1, 3)
        if pbc.shape[0] == 1 and graph_count > 1:
            pbc = pbc.expand(graph_count, 3)
    volumes = torch.abs(torch.linalg.det(cells))
    eligible = torch.all(pbc, dim=1) & torch.isfinite(volumes) & (volumes > 1e-10)
    declared = getattr(batch, "stress_eligible", None)
    if declared is not None:
        declared_mask = torch.as_tensor(
            declared, dtype=torch.bool, device=base_positions.device
        ).reshape(-1)
        if declared_mask.numel() == 1 and graph_count > 1:
            declared_mask = declared_mask.expand(graph_count)
        if declared_mask.numel() != graph_count:
            raise ValueError(
                "stress_eligible must contain one value per graph"
            )
        eligible &= declared_mask

    sheet_area = sheet_eligible = projector = None
    wire_length = wire_eligible = None
    if include_sheet or compute_stress or compute_piezoelectric or compute_stress_components:
        sheet_area, normal, sheet_eligible = _l1_sheet_geometry(cells, pbc)
        wire_length, wire_axis, wire_eligible = _l1_wire_geometry(cells, pbc)
        eye = torch.eye(3, dtype=base_positions.dtype, device=base_positions.device)
        plane = eye - normal[:, :, None] * normal[:, None, :]
        wire_parallel = wire_axis[:, :, None] * wire_axis[:, None, :]
        # One strain projector covers every dimension: isotropic in 3D,
        # in-plane for a sheet, axial for a wire, and zero for a molecule.
        projector = (plane * sheet_eligible[:, None, None]
                     + wire_parallel * wire_eligible[:, None, None]
                     + eye * eligible[:, None, None])
    original_shifts = getattr(batch, "shifts", None)
    strain: Optional[torch.Tensor] = None
    if compute_stress or compute_piezoelectric or compute_stress_components:
        strain = torch.zeros(
            (graph_count, 3, 3),
            dtype=base_positions.dtype,
            device=base_positions.device,
            requires_grad=True,
        )
        symmetric_strain = 0.5 * (strain + strain.transpose(-1, -2))
        identity = torch.eye(
            3, dtype=base_positions.dtype, device=base_positions.device
        ).expand(graph_count, 3, 3)
        active_strain = (symmetric_strain * eligible[:, None, None] if projector is None
                         else projector @ symmetric_strain @ projector)
        change = (identity + active_strain).transpose(-1, -2)
        working_batch.positions = torch.bmm(base_positions[:, None], change[batch.batch]).squeeze(1)
        strained_cells = cells @ change
        working_batch.cell = strained_cells.reshape_as(original_cell) if include_sheet else strained_cells
        if original_shifts is not None:
            edge_graph = batch.batch[batch.edge_index[0]]
            working_batch.shifts = torch.bmm(original_shifts[:, None], change[edge_graph]).squeeze(1)
    return _DifferentiableGeometryState(
        batch=working_batch,
        base_positions=base_positions,
        original_cell=original_cell,
        original_shifts=original_shifts,
        strain=strain,
        volumes=volumes,
        stress_eligible=eligible,
        sheet_area=sheet_area,
        sheet_eligible=sheet_eligible,
        wire_length=wire_length,
        wire_eligible=wire_eligible,
    )


def _l1_sheet_geometry(cells, pbc):
    first = torch.where(pbc[:, :1], cells[:, 0], cells[:, 1])
    second = torch.where((pbc[:, 0] & pbc[:, 1])[:, None], cells[:, 1], cells[:, 2])
    area_vector = torch.linalg.cross(first, second, dim=-1)
    area = torch.linalg.vector_norm(area_vector, dim=-1)
    normal = area_vector / area.clamp_min(1e-12)[:, None]
    eligible = (pbc.sum(dim=1) == 2) & torch.isfinite(area) & (area > 1e-12)
    return area, normal, eligible


def _l1_sheet_frame(cells, pbc):
    cells = cells.reshape(-1, 3, 3)
    pbc = pbc.reshape(-1, 3)
    first = torch.where(pbc[:, :1], cells[:, 0], cells[:, 1])
    _, normal, _ = _l1_sheet_geometry(cells, pbc)
    u = torch.nn.functional.normalize(first, dim=-1)
    v = torch.linalg.cross(normal, u, dim=-1)
    return torch.stack((u, v, normal), dim=-1)


def _l1_wire_geometry(cells, pbc):
    """Periodic length and unit axis of a one-dimensional wire cell."""
    cells = cells.reshape(-1, 3, 3)
    pbc = pbc.reshape(-1, 3)
    mask = pbc.to(cells.dtype)
    vector = (cells * mask[:, :, None]).sum(dim=1)
    length = _torch_bond_norm(vector)
    eligible = (
        (pbc.sum(dim=1) == 1)
        & torch.isfinite(length)
        & (length > 1e-8)
    )
    axis = vector / length.clamp_min(1e-12)[:, None]
    return length, axis, eligible


def _l1_wire_stress(gradient, length, eligible, array):
    """Axial stress (eV/Angstrom) of a 1D periodic cell."""
    stress = gradient / array.clip(length, 1e-12, None)[:, None, None]
    stress = .5 * (stress + array.swapaxes(stress, -1, -2))
    return stress * eligible[:, None, None]


def _l1_periodic_geometry(batch):
    cells = batch.cell.reshape(-1, 3, 3)
    pbc = batch.pbc.reshape(-1, 3)
    area, normals, sheet = _l1_sheet_geometry(cells, pbc)
    return cells, area, normals, sheet, pbc.all(dim=-1)


def _l1_volume_stress(gradient, volumes, eligible, array):
    stress = gradient / array.clip(volumes, 1e-10, None)[:, None, None]
    stress = .5 * (stress + array.swapaxes(stress, -1, -2))
    return stress * eligible[:, None, None]


def _l1_sheet_stress(gradient, area, eligible, array):
    stress = _L1_EV_PER_ANGSTROM2_TO_N_PER_M * gradient / array.clip(area, 1e-12, None)[:, None, None]
    stress = .5 * (stress + array.swapaxes(stress, -1, -2))
    return stress * eligible[:, None, None]


def _l1_energy_gradients(energy, inputs, *, create_graph, retain_graph=None):
    """Differentiate the scalar PES while keeping isolated structures valid."""
    if energy.requires_grad:
        gradients = torch.autograd.grad(energy.sum(), inputs, create_graph=create_graph,
                                        retain_graph=retain_graph, allow_unused=True)
    else:
        gradients = (None,) * len(inputs)
    return tuple(torch.zeros_like(x) if grad is None else grad for x, grad in zip(inputs, gradients))


def _stress_from_energy_component(
    energy: torch.Tensor,
    state: _DifferentiableGeometryState,
    *,
    training: bool,
    retain_graph: bool = True,
) -> torch.Tensor:
    """Return the conservative stress contribution of one scalar energy term."""
    graph_count = int(state.volumes.numel())
    if state.strain is None or not energy.requires_grad:
        return torch.zeros(
            (graph_count, 3, 3),
            dtype=state.base_positions.dtype,
            device=state.base_positions.device,
        )
    gradient, = _l1_energy_gradients(energy, (state.strain,), create_graph=bool(training),
                                     retain_graph=bool(retain_graph or training))
    return _l1_volume_stress(gradient, state.volumes, state.stress_eligible, torch)


def _charge_tangents_torch(q, batch, geometry, frames, *, born, piezo, training):
    """Block-diagonal charge Jacobian contractions without one backward per cell.

    Differentiate each scalar charge once, sharing seeds between independent
    graphs. Contract all three frozen Cartesian local frames after the VJP,
    including sites in other tiles of the same graph.
    """
    n, ng = q.numel(), len(frames)
    atoms = batch.batch
    pbc = batch.pbc.reshape(ng, 3).any(-1)
    neutral = (q-scatter_mean(q, atoms, dim_size=ng)[atoms])*pbc[atoms]
    effective, moment = None, None
    if born:
        effective = neutral[:, None, None]*torch.eye(3, dtype=q.dtype, device=q.device)
        counts = np.array([len(x) for x in frames])
        active = _mlx_numpy_of(pbc).astype(bool)
        top = int(np.max(counts[active], initial=0))
        if q.requires_grad and top > 1:
            slots = np.arange(n)-np.repeat(counts.cumsum()-counts, counts)
            tile = min(_MLX_CHARGE_BEC_BLOCK, top)
            flow = torch.zeros_like(effective)
            for start in range(0, top, tile):
                end = min(start+tile, top)
                seeds = (slots[None] == np.arange(start, end)[:, None])
                grad = torch.autograd.grad(q, geometry.base_positions,
                    q.new_tensor(seeds), is_grads_batched=True,
                    create_graph=training, retain_graph=True, allow_unused=True)[0]
                if grad is None:
                    break
                # Z[i,a,b] = q[i] delta[a,b] + sum_j F[i,j,a] dq[j]/dR[i,b].
                # A Cartesian field VJP for every (i,a) repeats a scalar
                # derivative three times. No N x N Jacobian need be retained.
                coeff = np.zeros((n, 3, end-start))
                first = 0
                for frame in frames:
                    size = len(frame)
                    if start < size:
                        coeff[first:first+size, :, :min(size,end)-start] = frame[:, start:end].swapaxes(1, 2)
                    first += size
                flow = flow + torch.bmm(q.new_tensor(coeff), grad.transpose(0, 1))
            effective = effective + flow-scatter_mean(flow, atoms, dim_size=ng)[atoms]
    if piezo:
        ref = q.new_tensor(np.concatenate([v.mean(0) for v in frames]))
        strain = geometry.strain
        sym = .5*(strain+strain.transpose(-1, -2))
        affine = torch.bmm(ref[:, None, :], sym[atoms])[:, 0]
        moment = scatter_sum(neutral[:, None]*(ref+affine), atoms, dim_size=ng)
    return effective, moment


def _periodic_charge_flow_torch(charges, batch, geometry, *, born, piezo, training, metric_sigma=None):
    """Local MIC charge-flow tangents, with the total-charge mode projected out."""
    n_graphs = _batch_num_graphs(batch)
    born_rows, piezo_rows = [], []
    if metric_sigma is not None:
        frames = _charge_flow_frames(
            _mlx_numpy_of(batch.positions), _mlx_numpy_of(batch.cell).reshape(-1, 3, 3),
            _mlx_numpy_of(batch.pbc).reshape(-1, 3), np.diff(_mlx_numpy_of(batch.ptr)), metric_sigma)
        return _charge_tangents_torch(charges, batch, geometry, frames, born=born, piezo=piezo, training=training)
    for graph in range(n_graphs):
        mask = batch.batch == graph
        q = charges[mask]
        cell, pbc = _graph_cell_pbc(batch, graph, n_graphs)
        periodic = bool(pbc.any().detach().cpu())
        if not periodic:
            if born:
                born_rows.append(charges.new_zeros(len(q), 3, 3))
            if piezo:
                piezo_rows.append(charges.new_zeros(3))
            continue
        position = batch.positions[mask]
        local = -_minimum_image_pair_matrix(position.detach(), cell.detach(), pbc)
        q0 = q - q.mean()
        if born:
            contribution = []
            for axis in range(3):
                weights = local[..., axis]
                if q.requires_grad:
                    vjp = torch.autograd.grad(q, geometry.base_positions, weights, is_grads_batched=True,
                                              create_graph=training, retain_graph=True, allow_unused=True)[0]
                else:
                    vjp = None
                if vjp is None:
                    contribution.append(torch.zeros_like(position))
                else:
                    index = torch.arange(len(q), device=position.device)
                    contribution.append(vjp[:, mask][index, index])
            eye = torch.eye(3, dtype=q.dtype, device=q.device)
            flow = torch.stack(contribution, dim=1)
            flow = flow - flow.mean(dim=0, keepdim=True)
            born_rows.append(flow + q0[:, None, None] * eye)
        if piezo:
            # Average local gauges for a permutation-invariant strain tangent.
            reference = local.mean(dim=0)
            strain = geometry.strain[graph]
            affine = reference @ (0.5 * (strain + strain.T))
            piezo_rows.append(((q0[:, None] * (reference + affine)).sum(dim=0)))
    return (torch.cat(born_rows) if born else None,
            torch.stack(piezo_rows) if piezo else None)


def _piezoelectric_from_dipole(
    dipole: torch.Tensor,
    state: _DifferentiableGeometryState,
    *,
    training: bool,
) -> torch.Tensor:
    """Derive VASP-compatible clamped-ion electromechanical response.

    The result has axes ``[graph, polarization_i, strain_j, strain_k]`` and is
    reported in C/m^2. VASP's ``PIEZOELECTRIC TENSOR for field`` is the mixed
    electric-enthalpy derivative ``(1 / V0) d(mu_i) / d(strain_jk)``. This is
    the energy-conjugate (often called improper) clamped-ion tensor, not a
    finite-strain derivative that additionally differentiates ``1 / V``.
    """
    graph_count = int(state.volumes.numel())
    zero = torch.zeros(
        (graph_count, 3, 3, 3),
        dtype=state.base_positions.dtype,
        device=state.base_positions.device,
    )
    if state.strain is None or not dipole.requires_grad:
        return zero
    rows: List[torch.Tensor] = []
    for component in range(3):
        gradient = torch.autograd.grad(
            dipole[:, component].sum(),
            state.strain,
            create_graph=bool(training),
            retain_graph=True,
            allow_unused=True,
        )[0]
        rows.append(
            gradient
            if gradient is not None
            else torch.zeros_like(state.strain)
        )
    tensor = torch.stack(rows, dim=1)
    tensor = 0.5 * (tensor + tensor.transpose(-1, -2))
    tensor = tensor / state.volumes.clamp(min=1e-10).view(-1, 1, 1, 1)
    tensor = tensor * float(E_PER_ANGSTROM2_TO_C_PER_M2)
    return tensor * state.stress_eligible.to(tensor.dtype).view(-1, 1, 1, 1)


def _conservative_geometry_derivatives(
    energy: torch.Tensor,
    state: _DifferentiableGeometryState,
    *,
    training: bool,
    compute_forces: bool,
    compute_stress: bool,
    retain_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate one scalar Hamiltonian into force and dimension-aware stress.

    The 3D Cauchy stress divides by the cell volume, the sheet stress by the
    in-plane area, and the wire stress by the periodic length. Each tensor is
    masked to the graphs of its own dimension, so a mixed batch keeps three
    separate, zero-padded outputs.
    """
    inputs: List[torch.Tensor] = []
    if compute_forces:
        inputs.append(state.base_positions)
    if compute_stress:
        if state.strain is None:
            raise RuntimeError("Stress was requested without a strain variable")
        inputs.append(state.strain)
    gradients = ()
    if inputs:
        gradients = _l1_energy_gradients(energy, inputs, create_graph=bool(training),
                                         retain_graph=bool(retain_graph or training))
    cursor = 0
    if compute_forces:
        position_gradient = gradients[cursor]
        cursor += 1
        forces = -position_gradient
    else:
        forces = torch.zeros_like(state.base_positions)
    graph_count = int(state.volumes.numel())
    if compute_stress:
        gradient = gradients[cursor]
        stress = _l1_volume_stress(gradient, state.volumes, state.stress_eligible, torch)
        zero = torch.zeros_like(stress)
        stress_sheet = (
            _l1_sheet_stress(gradient, state.sheet_area, state.sheet_eligible, torch)
            if state.sheet_area is not None else zero
        )
        stress_wire = (
            _l1_wire_stress(gradient, state.wire_length, state.wire_eligible, torch)
            if state.wire_length is not None else zero
        )
    else:
        stress = torch.zeros(
            (graph_count, 3, 3),
            dtype=state.base_positions.dtype,
            device=state.base_positions.device,
        )
        stress_sheet = stress_wire = torch.zeros_like(stress)
    return forces, stress, stress_sheet, stress_wire
