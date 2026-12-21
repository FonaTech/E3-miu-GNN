

# --------------------------------------------------------------------------
# MLX engine: QEq / PME.
# --------------------------------------------------------------------------
def _mlx_metric_images(X, pos, sigma, *, full_slabs=False):
    """Pack the integer plan once, outside MLX tangents and the FiLM loop."""
    n = X.dense.nmax
    cells, flags = X.cells_np, X.pbc_np
    if full_slabs:
        flags = flags | _mlx_sheet_geometry(X)[2][:, None]
    plans, first = [], 0
    for count, lattice, axes in zip(X.counts_np, cells, flags):
        plans.append(_metric_image_plan(pos[first:first+count], lattice, axes, sigma))
        first += count
    width = max(row[0].shape[-2] for row in plans)
    off = np.zeros((len(plans), n, n, width, 3))
    present = np.zeros(off.shape[:-1])
    present[..., 0] = 1.  # padding must have a finite denominator
    for g, (v, bits, _) in enumerate(plans):
        size, _, nw = bits.shape
        off[g, :size, :size, :nw] = v
        present[g, :size, :size, :nw] = bits
    return mx.array(off, dtype=X.dtype), mx.array(present, dtype=X.dtype), plans[0][2]


def _mlx_pair_moments(ctx, pos, cells, *, tensor=False):
    X = ctx.X
    key = "metric_polarization" if tensor else "metric_coulomb"
    plan = X.extras.get(key)
    if plan is None:
        dr = _mlx_dense_pair_vectors(ctx, pos, cells)
        return dr, mx.sum(dr*dr, axis=-1), None
    return _metric_pair_moments(pos[:, :, None]-pos[:, None], cells, *plan, mx, tensor=tensor)


def _mlx_dense_pair_vectors(ctx: _MLXCtx, pos_d: mx.array, cells: mx.array) -> mx.array:
    X = ctx.X
    dr = pos_d[:, :, None, :] - pos_d[:, None, :, :]
    if not X.any_pbc:
        return dr
    if X.pair_image is not None:
        return dr - mx.einsum("bijd,bde->bije", X.pair_image, cells)
    eye = mx.eye(3, dtype=ctx.dtype)
    any_pbc = X.gpbc
    safe = mx.where(any_pbc[:, None, None], cells + _mlx_cell_fill(ctx), eye[None])
    inv = mx.stop_gradient(_mlx_inv3(safe))
    frac = mx.einsum("bijc,bcd->bijd", dr, inv)
    shift = mx.stop_gradient(mx.round(frac) * X.pbc[:, None, None, :])
    return dr - mx.einsum("bijd,bde->bije", shift, cells)


def _mlx_ewald_tables(ctx: _MLXCtx, lr_wavelength: float):
    """Host k-grid metadata matching torchpme.EwaldCalculator for each graph."""
    key = "ewald:%r" % float(lr_wavelength)
    cached = ctx.X.extras.get(key)
    if cached is not None:
        return cached
    X = ctx.X
    tdt = torch.float64 if ctx.dtype == mx.float64 else torch.float32
    k_cutoff = 2 * torch.pi / float(lr_wavelength)
    per_graph = []
    for g in range(X.n_graphs):
        if not X.graph_any_pbc[g]:
            per_graph.append(None)
            continue
        cell = torch.as_tensor(X.cells_np[g], dtype=tdt)
        basis_norms = torch.linalg.norm(cell, dim=1)
        # A zero vacuum row would give fftfreq(0); keep at least the k = 0 mode.
        ns = torch.ceil(k_cutoff * basis_norms / 2 / torch.pi).long().clamp_min(1)
        fx = torch.fft.fftfreq(int(ns[0]), dtype=tdt)
        fy = torch.fft.fftfreq(int(ns[1]), dtype=tdt)
        fz = torch.fft.fftfreq(int(ns[2]), dtype=tdt)
        gx, gy, gz = torch.meshgrid(fx, fy, fz, indexing="ij")
        per_graph.append((ns.to(tdt).numpy(), gx.reshape(-1).numpy(), gy.reshape(-1).numpy(), gz.reshape(-1).numpy()))
    kmax = max([1] + [len(item[1]) for item in per_graph if item is not None])
    np_dtype = np.float64 if ctx.dtype == mx.float64 else np.float32
    ns_all = np.ones((X.n_graphs, 3), dtype=np_dtype)
    f_all = np.zeros((3, X.n_graphs, kmax), dtype=np_dtype)
    for g, item in enumerate(per_graph):
        if item is None:
            continue
        ns_all[g] = item[0]
        for axis in range(3):
            f_all[axis, g, : len(item[axis + 1])] = item[axis + 1]
    periodic_count = X.pbc_np.sum(axis=1)
    slab_axis = np.zeros((X.n_graphs,), dtype=np.int32)
    for g in range(X.n_graphs):
        if periodic_count[g] == 2:
            slab_axis[g] = int(np.argmax((~X.pbc_np[g]).astype(np.int64)))
    tables = dict(
        ns=mx.array(ns_all, dtype=ctx.dtype),
        fx=mx.array(f_all[0], dtype=ctx.dtype),
        fy=mx.array(f_all[1], dtype=ctx.dtype),
        fz=mx.array(f_all[2], dtype=ctx.dtype),
        is_2d=mx.array(periodic_count == 2),
        slab_axis=mx.array(slab_axis, dtype=mx.int32),
        any_2d=bool(np.any(periodic_count == 2)),
    )
    X.extras[key] = tables
    return tables


def _mlx_ewald_kernel(ctx: _MLXCtx, pos_d, cells, dr, mask, pair_mask, smearing: float,
                      lr_wavelength: float, slab_correction: bool = True, pair_square=None) -> mx.array:
    """Unit-charge response matrix of torchpme.EwaldCalculator(CoulombPotential)."""
    X = ctx.X
    dtype = ctx.dtype
    prefactor = COULOMB_EV_ANGSTROM
    sigma = float(smearing)
    eye3 = mx.eye(3, dtype=dtype)
    any_pbc = X.gpbc
    safe_cells = mx.where(any_pbc[:, None, None], cells, eye3[None])
    n = int(pos_d.shape[1])
    # real space, half neighbor list i < j with distances clamped at 1e-10
    upper = mx.array(np.triu(np.ones((n, n), dtype=bool), k=1))
    listed = mx.logical_and(upper[None], pair_mask > 0)
    # Only listed (i < j, real) pairs enter the norm, as in torchpme's half list;
    # the dummy value 1 keeps sqrt differentiable on the diagonal and padding.
    radius2 = mx.sum(dr * dr, axis=-1) if pair_square is None else pair_square
    r2_listed = mx.where(listed, radius2, mx.ones_like(pair_mask))
    dist = _mlx_clamp(mx.sqrt(r2_listed), lo=1e-10)
    bare = prefactor * (1.0 / _mlx_clamp(dist, lo=1e-15)) - prefactor * (
        _mlx_erf(dist / sigma / 2.0 ** 0.5) / _mlx_clamp(dist, lo=1e-12)
    )
    half = mx.where(listed, bare, mx.zeros_like(bare))
    rspace = 0.5 * (half + mx.swapaxes(half, 1, 2))
    # reciprocal space
    tables = _mlx_ewald_tables(ctx, lr_wavelength)
    reciprocal = 2 * math.pi * mx.swapaxes(_mlx_inv3(safe_cells), 1, 2)
    ns = tables["ns"]
    bx = reciprocal[:, 0, :] * ns[:, 0:1]
    by = reciprocal[:, 1, :] * ns[:, 1:2]
    bz = reciprocal[:, 2, :] * ns[:, 2:3]
    kvec = (
        tables["fx"][..., None] * bx[:, None, :]
        + tables["fy"][..., None] * by[:, None, :]
        + tables["fz"][..., None] * bz[:, None, :]
    )
    k_sq = mx.sum(kvec * kvec, axis=-1)
    zero_k = k_sq == 0
    masked = mx.where(zero_k, mx.ones_like(k_sq), k_sq)
    green = prefactor * mx.where(zero_k, mx.zeros_like(k_sq), 4 * math.pi * _mlx_exp(-0.5 * sigma ** 2 * masked) / masked)
    trig = kvec @ mx.swapaxes(pos_d, 1, 2)
    cos_t = _mlx_cos(trig)
    sin_t = _mlx_sin(trig)
    energy = mx.swapaxes(cos_t, 1, 2) @ (green[..., None] * cos_t) + mx.swapaxes(sin_t, 1, 2) @ (green[..., None] * sin_t)
    volume = mx.abs(_mlx_det3(safe_cells))
    energy = energy / volume[:, None, None]
    self_term = prefactor * (2 / math.pi) ** 0.5 / sigma
    energy = energy - self_term * mx.eye(n, dtype=dtype)[None]
    background = prefactor * math.pi * sigma ** 2
    energy = energy - (2 * background * (1.0 / volume))[:, None, None]
    if tables["any_2d"] and slab_correction:
        axis = tables["slab_axis"]
        onehot = (mx.arange(3)[None, :] == axis[:, None]).astype(dtype)
        z = mx.sum(pos_d * onehot[:, None, :], axis=-1)
        basis_len = mx.sum(mx.sqrt(mx.sum(safe_cells * safe_cells, axis=-1)) * onehot, axis=-1)
        slab = (4.0 * math.pi / volume)[:, None, None] * (
            z[:, :, None] * z[:, None, :]
            - 0.5 * (z[:, None, :] ** 2 + z[:, :, None] ** 2)
            - (basis_len ** 2 / 12.0)[:, None, None]
        )
        energy = energy + prefactor * mx.where(tables["is_2d"][:, None, None], slab, mx.zeros_like(slab))
    energy = energy / 2
    both = mask[:, :, None] * mask[:, None, :]
    kernel = (rspace + energy) * both
    return 0.5 * (kernel + mx.swapaxes(kernel, 1, 2))


def _mlx_qeq_gaussian_widths(ctx):
    X = ctx.X
    widths = X.extras.get("gaussian_qeq_widths")
    if widths is None:
        values = (np.full(X.n_atoms, .8) if X.atomic_numbers_np is None
                  else _gaussian_qeq_widths(X.atomic_numbers_np))
        widths = _mlx_to_dense(mx.array(values, dtype=ctx.dtype), X.dense, fill=.8)
        X.extras["gaussian_qeq_widths"] = widths
    return widths


def _mlx_sheet_geometry(X) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-graph normal, box volume, and sheet flag for a 2D periodic cell."""
    count = len(X.cells_np)
    normals = np.zeros((count, 3), dtype=np.float64)
    volumes = np.zeros((count,), dtype=np.float64)
    flags = np.zeros((count,), dtype=bool)
    for index in range(count):
        lengths = np.linalg.norm(X.cells_np[index], axis=-1)
        active = X.pbc_np[index] & (lengths > 1e-8)
        if int(active.sum()) != 2:
            continue
        rows = X.cells_np[index][active]
        cross = np.cross(rows[0], rows[1])
        area = float(np.linalg.norm(cross))
        if area < 1e-10:
            continue
        normal = cross / area
        vacuum = np.flatnonzero(~active)
        height = abs(float(X.cells_np[index][vacuum[0]] @ normal)) if len(vacuum) else 0.0
        volume = area * height
        if volume < 1e-10:
            continue
        normals[index] = normal
        volumes[index] = volume
        flags[index] = True
    return normals, volumes, flags


def _mlx_gaussian_qeq_kernel(ctx, positions, cells, mask,
                             active_flags: Optional[np.ndarray] = None):
    X, dtype = ctx.X, ctx.dtype
    key = "gaussian_qeq_modes_3d" if active_flags is not None else "gaussian_qeq_modes"
    periodic_flags = (X.graph_all_pbc if active_flags is None
                      else np.asarray(active_flags, dtype=bool))
    # A degenerate cell has no reciprocal lattice. Forcing the 3D branch on it
    # would divide by det = 0 inside the inverse and poison the VJP through
    # mx.where even though the forward value is masked away.
    periodic_flags = periodic_flags & (np.abs(np.linalg.det(X.cells_np)) > 1e-10)
    table = X.extras.get(key)
    if table is None:
        modes = [_gaussian_qeq_modes(cell) if periodic else np.zeros((0, 3), dtype=int)
                 for cell, periodic in zip(X.cells_np, periodic_flags)]
        padded = np.zeros((len(modes), max([1, *(len(row) for row in modes)]), 3), dtype=np.int32)
        for index, row in enumerate(modes):
            padded[index, :len(row)] = row
        table = (mx.array(padded, dtype=dtype), _mlx_qeq_gaussian_widths(ctx))
        X.extras[key] = table
    modes, widths = table
    periodic = mx.array(periodic_flags)
    safe_cells = mx.where(periodic[:, None, None], cells, mx.eye(3, dtype=dtype)[None])
    reciprocal = (2. * math.pi) * mx.swapaxes(_mlx_inv3(safe_cells), -1, -2)
    return _gaussian_qeq_gram(mx, positions, modes @ reciprocal, widths, mx.abs(_mlx_det3(safe_cells)), mask=mask)


def _mlx_ew3dc_rank1(ctx: _MLXCtx, pos_d, cells, mask) -> mx.array:
    """(4 pi k_e / V) z z^T with z measured from the graph centroid.

    The unit normal and the cell volume are computed from the differentiable
    ``cells`` array rather than the static host geometry, so the MLX stress
    (dE/dstrain) of a 2D slab matches the Torch rank-one correction.
    """
    X, dtype = ctx.X, ctx.dtype
    count = X.n_graphs
    corrections = []
    zero = mx.zeros((X.dense.nmax, X.dense.nmax), dtype=dtype)
    for index in range(count):
        rows_np = X.cells_np[index]
        lengths_np = np.linalg.norm(rows_np, axis=-1)
        active = X.pbc_np[index] & (lengths_np > 1e-8)
        selected = np.flatnonzero(active)
        vacuum = np.flatnonzero(~active)
        if selected.size != 2 or vacuum.size == 0:
            corrections.append(zero)
            continue
        cross_np = np.cross(rows_np[selected[0]], rows_np[selected[1]])
        area_np = float(np.linalg.norm(cross_np))
        if area_np < 1e-10:
            corrections.append(zero)
            continue
        normal_np = cross_np / area_np
        if abs(float(rows_np[vacuum[0]] @ normal_np)) < 1e-10:
            corrections.append(zero)
            continue
        cell = cells[index]
        first, second = cell[int(selected[0])], cell[int(selected[1])]
        cross = _mlx_xcross(first[None], second[None])[0]
        area = mx.sqrt(mx.sum(cross * cross))
        normal = cross / area
        height = mx.abs(mx.sum(cell[int(vacuum[0])] * normal))
        volume = area * height
        weight = mask[index]
        center = mx.sum(pos_d[index] * weight[:, None], axis=0) / mx.maximum(mx.sum(weight), 1.0)
        z = (pos_d[index] - center) @ normal
        entry = (4.0 * math.pi * COULOMB_EV_ANGSTROM / volume) * z[:, None] * z[None, :]
        corrections.append(entry * weight[:, None] * weight[None, :])
    return mx.stack(corrections)


def _mlx_wire_ewald_kernel(ctx: _MLXCtx, pos_d, cells, mask) -> mx.array:
    """Exact 1D periodic Ewald kernel on the dense MLX layout."""
    X, dtype = ctx.X, ctx.dtype
    n = int(pos_d.shape[1])
    zero = mx.zeros((n, n), dtype=dtype)
    widths = _mlx_qeq_gaussian_widths(ctx) if ctx.spec.qeq["gaussian_pme"] else None
    results = []
    for index in range(X.n_graphs):
        rows = X.cells_np[index]
        lengths = np.linalg.norm(rows, axis=-1)
        active = X.pbc_np[index] & (lengths > 1e-8)
        if int(active.sum()) != 1:
            results.append(zero)
            continue
        row_index = int(np.flatnonzero(active)[0])
        length_host = float(lengths[row_index])
        lattice = cells[index, row_index]
        length = mx.sqrt(mx.sum(lattice * lattice))
        results.append(_wire_ewald(pos_d[index], lattice, length, length_host,
                                   None if widths is None else widths[index], mx, mask=mask[index]))
    return mx.stack(results)


def _mlx_qeq_forward(ctx: _MLXCtx, chi, hardness, pos, cells, field_g, total_charge):
    X = ctx.X
    cfg = ctx.spec.qeq
    L = X.dense
    dtype = ctx.dtype
    n = L.nmax
    mask = L.mask
    pair_mask = L.pair_mask
    chi_d = _mlx_to_dense(chi, L)
    hard_d = _mlx_to_dense(hardness, L)
    molecular = ~X.graph_any_pbc if cfg["gaussian_molecular"] else np.zeros_like(X.graph_any_pbc)
    periodic = X.graph_all_pbc if cfg["use_pme"] and cfg["gaussian_pme"] else np.zeros_like(molecular)
    green = cfg.get("open_green",False) and X.any_pbc
    if green:
        periodic = X.graph_any_pbc
    gaussian = molecular | periodic
    if bool(molecular.any()):
        hard_d = hard_d + mx.array(molecular)[:, None] * cfg["molecular_hardness_boost"] * mask
    if ctx.qeq_geometry is None:
        # FiLM updates charge and hardness at fixed geometry. Keep the same
        # differentiable kernel within this call, including strain and forces.
        pos_d = _mlx_to_dense(pos, L)
        if green and bool(periodic.all()):
            dr,kernel = None,None
        else:
            dr, r2, _ = _mlx_pair_moments(ctx, pos_d, cells)
            sigma = float(cfg["smearing"])
            direct_mask = (mask[:, :, None]*mask[:, None, :]
                           if ctx.spec.metric_sigma is not None else pair_mask)
            kernel = (COULOMB_EV_ANGSTROM / mx.sqrt(r2 + sigma * sigma)) * direct_mask
            if bool(molecular.any()):
                isolated = _gaussian_qeq_molecular(mx, _mlx_erf, r2, _mlx_qeq_gaussian_widths(ctx))
                isolated = isolated * (mask[:, :, None] * mask[:, None, :])
                kernel = mx.where(mx.array(molecular)[:, None, None], isolated, kernel)
        wire_flags = np.array([
            int(np.sum(X.pbc_np[i]
                       & (np.linalg.norm(X.cells_np[i], axis=-1) > 1e-8))) == 1
            for i in range(X.n_graphs)
        ], dtype=bool) if cfg["use_pme"] else np.zeros((X.n_graphs,), dtype=bool)
        if green:
            kernel, = _mlx_open_green(ctx,pos_d,cells,legacy=(kernel,))
        elif cfg["use_pme"] and X.any_pbc:
            slab_correction = True
            ew3dc_sheets = np.zeros((X.n_graphs,), dtype=bool)
            if bool(cfg.get("ew3dc", False)):
                _normals, _volumes, sheet_flags = _mlx_sheet_geometry(X)
                slab_correction = not bool(sheet_flags.any())
                ew3dc_sheets = np.asarray(sheet_flags, dtype=bool)
            # EW3DC sheets get their own base kernel below, so a 3D Ewald
            # pass here would be overwritten; leave them out of it.
            non_wire = X.graph_any_pbc & ~periodic & ~wire_flags & ~ew3dc_sheets
            if bool(np.any(non_wire)):
                pme = _mlx_ewald_kernel(ctx, pos_d, cells, dr, mask, pair_mask,
                                        cfg["pme_smearing"], cfg["pme_lr_wavelength"],
                                        slab_correction=slab_correction, pair_square=r2)
                kernel = mx.where(mx.array(non_wire)[:, None, None], pme, kernel)
            if bool(periodic.any()):
                pme = _mlx_gaussian_qeq_kernel(ctx, pos_d, cells, mask)
                kernel = mx.where(mx.array(periodic)[:, None, None], pme, kernel)
        if not green and bool(cfg.get("ew3dc", False)) and bool(cfg["use_pme"]):
            normals, volumes, sheet_flags = _mlx_sheet_geometry(X)
            if bool(sheet_flags.any()):
                base = (_mlx_gaussian_qeq_kernel(ctx, pos_d, cells, mask,
                                                 active_flags=sheet_flags)
                        if cfg["gaussian_pme"]
                        else _mlx_ewald_kernel(ctx, pos_d, cells, dr, mask, pair_mask,
                                               cfg["pme_smearing"], cfg["pme_lr_wavelength"],
                                               slab_correction=False, pair_square=r2))
                kernel = mx.where(mx.array(sheet_flags)[:, None, None], base, kernel)
                kernel = kernel + _mlx_ew3dc_rank1(ctx, pos_d, cells, mask)
        if not green and bool(wire_flags.any()):
            # A single periodic axis uses the exact 1D Ewald sum; the
            # transverse cell is a vacuum, not a periodic box. This replaces
            # any 3D branch for those graphs, which are skipped above.
            wire = _mlx_wire_ewald_kernel(ctx, pos_d, cells, mask)
            kernel = mx.where(mx.array(wire_flags)[:, None, None], wire, kernel)
        center = mx.sum(pos_d * mask[..., None], axis=1) / mx.maximum(L.counts_mx, 1.0)[:, None]
        rel = pos_d - center[:, None, :]
        if X.any_pbc:
            # A polarization branch uses integer images. Interactions use moments.
            rel_pbc = mx.zeros_like(rel)
            if ctx.spec.periodic_charge_displacement:
                images = X.extras.get("anchor_image")
                if images is None:
                    images = X.pair_image[:,:,0]
                rel_pbc = _charge_displacements(pos_d,cells,images)
            rel = mx.where(X.gpbc[:, None, None], rel_pbc, rel)
        ctx.qeq_geometry = (pos_d, rel, kernel)
    pos_d, rel, kernel = ctx.qeq_geometry
    counts = L.counts_mx
    phi_ext = -mx.sum(rel * field_g[:, None, :], axis=-1) * mask
    eye_n = mx.eye(n, dtype=dtype)
    basis = L.helmert
    basis_t = mx.swapaxes(basis, 1, 2)
    red_mask = L.reduced_mask
    pad_diag = mx.eye(n - 1, dtype=dtype)[None] * (1.0 - red_mask)[:, :, None]
    floor = float(cfg["stability_floor"])

    base = kernel + eye_n[None] * hard_d[:, None, :]
    projected = basis_t @ base @ basis
    projected = 0.5 * (projected + mx.swapaxes(projected, 1, 2))
    if bool(gaussian.any()):
        minimum = mx.min(mx.where(mask > 0, hard_d, mx.full(hard_d.shape, float("inf"), dtype=dtype)), axis=1)
        bound = mx.maximum(floor - minimum, 0.) * (counts > 1)
        if bool(gaussian.all()):
            shift = bound
        else:
            shift = mx.where(mx.array(gaussian), bound, _smooth_stability_shift(projected, red_mask, floor, mx))
    else:
        shift = _smooth_stability_shift(projected, red_mask, floor, mx)
    eff_h = (hard_d + shift[:, None]) * mask
    hessian = kernel + eye_n[None] * eff_h[:, None, :]
    linear_term = (chi_d + phi_ext) * mask
    q_ref = (total_charge / mx.maximum(counts, 1.0))[:, None] * mask
    reduced = basis_t @ hessian @ basis
    reduced = 0.5 * (reduced + mx.swapaxes(reduced, 1, 2))
    jitter = max(1e-10, 10.0 * float(np.finfo(np.float64 if dtype == mx.float64 else np.float32).eps))
    reduced = reduced + jitter * mx.eye(n - 1, dtype=dtype)[None] * red_mask[:, :, None]
    park_r = mx.stop_gradient(_mlx_gershgorin_upper(reduced)) + 1.0
    reduced = reduced + park_r[:, None, None] * pad_diag
    hq_ref = mx.squeeze(hessian @ q_ref[..., None], -1)
    rhs = -mx.squeeze(basis_t @ (hq_ref + linear_term)[..., None], -1)
    y = _mlx_spd_solve(reduced, rhs)
    # One residual-correction pass removes most of the FP32 factorisation
    # error and brings the charge vector onto the Torch solve's branch.
    residual_rhs = rhs - mx.squeeze(reduced @ y[..., None], -1)
    y = y + _mlx_spd_solve(reduced, residual_rhs)
    q_d = q_ref + mx.squeeze(basis @ y[..., None], -1)
    hq = mx.squeeze(hessian @ q_d[..., None], -1)
    grad_term = (hq + linear_term) * mask
    lagrange = -mx.sum(grad_term, axis=1) / mx.maximum(counts, 1.0)
    potential_d = mx.squeeze(kernel @ q_d[..., None], -1)
    e_local = mx.sum((chi_d * q_d + 0.5 * eff_h * q_d * q_d + phi_ext * q_d) * mask, axis=1)
    e_coulomb = 0.5 * mx.sum(q_d * potential_d, axis=1)
    stationarity = mx.abs(hq + linear_term + lagrange[:, None]) * mask
    charge_error = mx.abs(mx.sum(q_d * mask, axis=1) - total_charge)
    residual = mx.maximum(mx.max(stationarity, axis=1), charge_error)
    return dict(
        charges=_mlx_from_dense(q_d, L),
        potential=_mlx_from_dense(potential_d, L),
        energy_local=e_local,
        energy_coulomb=e_coulomb,
        residual=residual,
        stability_shift=shift,
    )


# --------------------------------------------------------------------------
# MLX engine: polarization.
# --------------------------------------------------------------------------
def _mlx_polarization_forward(ctx: _MLXCtx, atomic_alpha, charges, permanent_dipoles, pos, cells, field_g):
    X = ctx.X
    cfg = ctx.spec.deq
    L = X.dense
    dtype = ctx.dtype
    n = L.nmax
    mask = L.mask
    pair_mask = L.pair_mask
    k = COULOMB_EV_ANGSTROM
    alpha_max = float(cfg["alpha_max"])
    if cfg["full_tensor"]:
        atom_factor, alpha_volume = _scp_atomic_factor(atomic_alpha, alpha_max, cfg["field_factor"], mx)
    else:
        alpha_volume = mx.mean(mx.diagonal(atomic_alpha, axis1=-2, axis2=-1), axis=-1)
        alpha = _mlx_clamp(alpha_volume * ALPHA_VOLUME_TO_EV_PER_FIELD2, 1e-8, alpha_max * ALPHA_VOLUME_TO_EV_PER_FIELD2)
        atom_factor = mx.sqrt(alpha)[:, None, None] * mx.eye(3, dtype=dtype)
    av_d = _mlx_to_dense(_mlx_clamp(alpha_volume, 1e-8, alpha_max), L, fill=1.0)
    factor = _mlx_to_dense(atom_factor, L, fill=0.)
    q_d = _mlx_to_dense(charges, L)
    p0_d = _mlx_to_dense(permanent_dipoles, L)
    pos_d = _mlx_to_dense(pos, L)
    green = cfg.get("open_green",False) and X.any_pbc
    charge_field,tensor = None,None
    if not green or not bool(X.graph_any_pbc.all()):
        dr, r2, dyad = _mlx_pair_moments(ctx, pos_d, cells, tensor=True)
        r2c = _mlx_clamp(r2, lo=1e-12)
        r = mx.sqrt(r2c)
        raw_inv_r3 = mx.power(r2c, -1.5) * pair_mask
        pair_scale = mx.power(_mlx_clamp(av_d[:, :, None] * av_d[:, None, :], lo=1e-16), 1.0 / 6.0)
        if dyad is None:
            rhat = dr/_mlx_clamp(r,lo=1.e-12)[...,None]
            dyad = rhat[...,:,None]*rhat[...,None,:]
        charge_inv_r3,tensor = _thole_response(r,raw_inv_r3,pair_scale,cfg["damping"],dyad,pair_mask,mx)
        charge_field = k * mx.sum(q_d[:, None, :, None] * dr * charge_inv_r3[..., None], axis=2)
    if green:
        charge_field,tensor = _mlx_open_green(ctx,pos_d,cells,factor=factor,charges=q_d,legacy=(charge_field,tensor))
    permanent_field = mx.einsum("bijxy,bjy->bix", tensor, p0_d)
    driving = field_g[:, None, :] + charge_field + permanent_field
    scaled = mx.einsum("niac,nijab,njbd->nijcd", factor, tensor, factor)
    size = 3 * n
    matrix = mx.transpose(scaled, (0, 1, 3, 2, 4)).reshape(-1, size, size)
    eye_m = mx.eye(size, dtype=dtype)
    hessian = eye_m[None] - 0.5 * (matrix + mx.swapaxes(matrix, 1, 2))
    mask3 = mx.repeat(mask, 3, axis=1)
    pad_diag = eye_m[None] * (1.0 - mask3)[:, :, None]
    floor = L.pol_floor
    real_hessian = hessian - pad_diag
    park = mx.stop_gradient(_mlx_gershgorin_upper(real_hessian)) + mx.abs(floor) + 1.0
    parked = real_hessian + park[:, None, None] * pad_diag
    if green and bool(X.graph_any_pbc.all()):
        shift = mx.zeros((X.n_graphs,),dtype=dtype)
    else:
        shift = _smooth_stability_shift(real_hessian, mask3, floor, mx)
        if green:
            shift = mx.where(mx.array(X.graph_any_pbc),mx.zeros_like(shift),shift)
    stable = parked + shift[:, None, None] * eye_m[None]
    rhs = mx.einsum("niac,nia->nic", factor, driving).reshape(-1, size)
    x = _mlx_spd_solve(stable, rhs)
    p_d = mx.einsum("niac,nic->nia", factor, x.reshape(-1, n, 3))
    hx = mx.squeeze(stable @ x[..., None], -1)
    residual = mx.max(mx.abs(hx - rhs), axis=1)
    energy = 0.5 * mx.sum(x * hx, axis=1) - mx.sum(x * rhs, axis=1)
    return dict(
        induced_dipoles=_mlx_from_dense(p_d, L),
        energy=energy,
        residual=residual,
        iterations=mx.ones((X.n_graphs,), dtype=dtype),
        stability_shift=shift,
    )


# --------------------------------------------------------------------------
# MLX engine: spin.
# --------------------------------------------------------------------------
def _mlx_edge_readout(ctx: _MLXCtx, geo: _MLXGeometry, features: Dict[str, mx.array],
                      rbf: mx.array, cutoff: mx.array, return_parity: bool = False):
    """MLX mirror of ``EquivariantEdgeReadout.forward``.

    The bond scalar is the shared-backbone ``edge_s`` used by the spin socket;
    the returned vector channel is only needed for its norm, which is
    ``cat(edge_s, ||edge_v||, core_rbf)`` in the Torch pair scalar.
    """
    P, X = ctx.P, ctx.X
    s, v = features["s"], features["v"]
    s_src, s_dst = _mlx_owned_take(X, s, "src"), _mlx_owned_take(X, s, "dst")
    difference = (mx.sqrt(mx.square(s_src - s_dst) + _SPIN_SITE_SMOOTHING ** 2)
                  - _SPIN_SITE_SMOOTHING)
    pair = mx.concatenate([s_src + s_dst, difference, rbf], axis=-1)
    h = _mlx_mlp(P, "edge_readout.scalar", pair) * cutoff[:, None]
    gates = _mlx_mlp(P, "edge_readout.gates", rbf) * cutoff[:, None]
    g_s, g_v, _g_a, _g_t = mx.split(gates, 4, axis=-1)
    edge_s = h * (1.0 + 0.25 * mx.tanh(g_s))
    gain_v = 0.25 * mx.tanh(g_v)
    v_src, v_dst = _mlx_owned_take(X, v, "src"), _mlx_owned_take(X, v, "dst")
    edge_v = gain_v[..., None] * (v_dst - v_src) + h[..., None] * geo.readout_axis()[:, None, :]
    if not return_parity:
        return edge_s, edge_v
    a = features.get("a")
    if a is None:
        a = mx.zeros_like(v)
    t = features["t2"]
    a_src, a_dst = _mlx_owned_take(X, a, "src"), _mlx_owned_take(X, a, "dst")
    t_src, t_dst = _mlx_owned_take(X, t, "src"), _mlx_owned_take(X, t, "dst")
    edge_a = (.25 * mx.tanh(_g_a))[..., None] * (a_dst - a_src)
    edge_t2 = (.25 * mx.tanh(_g_t))[..., None] * (t_dst - t_src) + h[..., None] * geo.uu[:, None, :]
    out = dict(edge_s=edge_s, edge_v=edge_v, edge_a=edge_a, edge_t2=edge_t2)
    if "edge_readout.anti_ctx.0.weight" in P:
        anti = (_mlx_mlp(P, "edge_readout.anti_ctx", pair) * cutoff[:, None]
                * _mlx_linear(P, "edge_readout.anti_proj", s_dst - s_src))
        onsite = getattr(X, "is_onsite_edge", None)
        if onsite is None:
            onsite = (X.src == X.dst) & mx.all(geo.shifts == 0, axis=1)
        sg = .25 * mx.tanh(_mlx_mlp(P, "edge_readout.sym_gates", rbf) * cutoff[:, None])
        sv, sa, st, s3, d3 = mx.split(sg, 5, axis=-1)
        out.update(edge_s_anti=mx.where(onsite[:, None], mx.zeros_like(anti), anti),
                   edge_v_sym=sv[..., None] * (v_src + v_dst),
                   edge_a_sym=sa[..., None] * (a_src + a_dst),
                   edge_t2_sym=st[..., None] * (t_src + t_dst))
        if features.get("t3") is not None:
            l, r = mx.take(features["t3"], X.src, axis=0), mx.take(features["t3"], X.dst, axis=0)
            out.update(edge_t3=s3[..., None] * (l + r), edge_t3_anti=d3[..., None] * (r - l))
    return out


def _mlx_band_graph(ctx, pos, cells, features, topology, radius):
    """Only indices are shared with Torch. All geometric derivatives are native."""
    src, dst, owner, offsets, reverse, onsite = topology
    local = replace(ctx, X=SimpleNamespace(src=src, dst=dst, is_onsite_edge=onsite))
    shifts = mx.einsum("ei,eij->ej", offsets.astype(ctx.dtype), mx.take(cells, owner, axis=0))
    geo = _mlx_make_geometry(local, pos, cells, shifts, orbital=True)
    spec = ctx.spec.ground
    rbf = _mlx_radial_basis(ctx.P, spec.prefix + ".rbf", spec.rbf_kind if spec.o3 else "gaussian",
                            geo.r * (spec.r_max / radius), spec.r_max)
    cutoff = _hopping_envelope(mx.clip(geo.r / radius, 0., 1.))
    out = _mlx_edge_readout(local, geo, features, rbf, cutoff, return_parity=True)
    return dict(out, edge_index=mx.stack([src, dst]), edge_cell_offsets=offsets, edge_rev_index=reverse,
                edge_shifts=shifts, is_onsite_edge=onsite, edge_vec=geo.edge_vec, edge_r=geo.r,
                edge_rbf=rbf, cutoff=cutoff)


def _mlx_edge_indices(index, node_batch, offsets, reverse, onsite):
    return tuple(_mlx_to_mx(x, mx.int32 if x.dtype != torch.bool else mx.bool_)
                 for x in (index[0], index[1], node_batch[index[0]], offsets, reverse, onsite))


def _mlx_spin_forward(ctx: _MLXCtx, geo: _MLXGeometry, comps: Dict[str, mx.array], spins: mx.array,
                      features: Optional[Dict[str, mx.array]] = None):
    P, X = ctx.P, ctx.X
    cfg = ctx.spec.spin
    H = int(cfg["hidden"])
    s = comps["scalar_features"]
    v = comps["polar_features"]
    a = comps["axial_features"]
    t = comps["tensor_features"]
    di_w = _mlx_mlp(P, "spin_layer.di_gate", s)
    di_l2 = mx.sum(di_w[..., None] * t, axis=1)
    basis = P.get("spin_layer.st_basis", ctx.st_basis)
    di = (di_l2 @ basis.reshape(5, 9)).reshape(-1, 3, 3)
    di,moments = _spin_site(di,_mlx_mlp(P,"spin_layer.moment_head",s)[:,0],spins,mx)
    atom_energy = mx.sum(spins * mx.squeeze(di @ spins[..., None], -1), axis=-1)
    energy = X.graph_seg.sum(atom_energy)
    cand, c_src, c_dst, c_graph, cand_np = X.spin_candidates
    result = dict(Di=di, magnetic_moments=moments)
    if cand_np.size == 0:
        result.update(energy=energy, pair_valid=None, Jij=None, DMIij=None)
        return result
    edge_r = mx.take(geo.r, cand, axis=0)
    # Candidates are pre-filtered on the host with the Torch cutoff test.
    valid = mx.ones(edge_r.shape, dtype=ctx.dtype)
    r = _mlx_clamp(edge_r, lo=1e-10)
    # The pair scalar is the shared-backbone bond representation, exactly as
    # MixedGranularityE3GNN._spin_pair_scalar: cat(edge_s, ||edge_v||, core_rbf).
    if features is None:
        features = _mlx_run_core(ctx, ctx.spec.ground, geo)
    ground_spec = ctx.spec.ground
    core_cutoff = _mlx_core_cutoff(geo, ground_spec)
    edge_s_all, edge_v_all, core_rbf = _mlx_ground_bonds(ctx,geo,features,core_cutoff)
    edge_s = mx.take(edge_s_all, cand, axis=0)
    edge_norm = _spin_edge_norm(mx.take(edge_v_all, cand, axis=0), mx)
    pair_scalar = mx.concatenate([edge_s, edge_norm, mx.take(core_rbf, cand, axis=0)], axis=-1)
    jij = _mlx_mlp(P, "spin_layer.j_head", pair_scalar)[:, 0]
    gate = _mlx_mlp(P, "spin_layer.dmi_gate", pair_scalar)
    v_src, v_dst = mx.take(v, c_src, axis=0), mx.take(v, c_dst, axis=0)
    a_src, a_dst = mx.take(a, c_src, axis=0), mx.take(a, c_dst, axis=0)
    p_a = _mlx_channel_linear(P, "spin_layer.polar_a", v_src)
    p_b = _mlx_channel_linear(P, "spin_layer.polar_b", v_dst)
    pair_cross = _mlx_xcross(p_a, p_b)
    if cfg["exchange_odd"]:
        reverse = _mlx_xcross(_mlx_channel_linear(P, "spin_layer.polar_a", v_dst),
                              _mlx_channel_linear(P, "spin_layer.polar_b", v_src))
    else:
        reverse = None
    envelope = None
    if cfg["smooth_pairs"]:
        x = mx.minimum(r / float(cfg["spin_cutoff"]), 1.0)
        envelope = (_c2_cutoff_unit(x) if cfg["cutoff_c2"]
                    else mx.where(x < 1.0, mx.square(_mlx_cos(.5 * math.pi * x)), 0.))
    pair_energy,jij,dmi = _spin_exchange(jij,gate,pair_cross,reverse,a_src,a_dst,
        mx.take(spins,c_src,axis=0),mx.take(spins,c_dst,axis=0),H,cfg["enable_dmi"],envelope,mx)
    pair_energy = pair_energy*valid
    pair_sum = mx.zeros((X.n_graphs,), dtype=ctx.dtype).at[c_graph].add(pair_energy)
    result.update(energy=pair_sum + energy, pair_valid=valid, Jij=jij, DMIij=dmi, pair_graph=c_graph)
    return result


def _mlx_spin_condition(ctx: _MLXCtx, geo: _MLXGeometry, spins: mx.array) -> mx.array:
    X = ctx.X
    pair_dot = mx.sum(mx.take(spins, X.src, axis=0) * mx.take(spins, X.dst, axis=0), axis=-1)
    if not ctx.spec.ground.smooth_neighbors:
        return X.edge_seg.mean(pair_dot[:, None])[:, 0]
    cutoff = _mlx_core_cutoff(geo, ctx.spec.ground)
    mass = X.edge_seg.sum(cutoff)
    return X.edge_seg.sum(pair_dot * cutoff) / mx.sqrt(1. + mx.square(mass))


# --------------------------------------------------------------------------
# MLX engine: dual-layer forward.
# --------------------------------------------------------------------------
def _mlx_deform(ctx: _MLXCtx, pos0: mx.array, strain: Optional[mx.array], *, projector=None):
    X = ctx.X
    if strain is None:
        return pos0, X.cells, X.shifts
    symmetric = 0.5 * (strain + mx.swapaxes(strain, -1, -2))
    eye3 = mx.eye(3, dtype=ctx.dtype)
    if projector is None:
        projector = X.strain_projector
    active_strain = (symmetric * X.eligible[:, None, None] if projector is None
                     else projector @ symmetric @ projector)
    deformation = eye3[None] + active_strain
    atom_def = _mlx_owned_take(X, deformation, "batch")
    pos = mx.einsum("ni,nji->nj", pos0, atom_def)
    cells = X.cells @ mx.swapaxes(deformation, -1, -2)
    edge_def = _mlx_owned_take(X, deformation, "edge_graph")
    shifts = mx.einsum("ei,eji->ej", X.shifts, edge_def)
    return pos, cells, shifts


def _mlx_dual_layer_terms(ctx: _MLXCtx, pos0, strain, use_response_terms: bool):
    X, spec = ctx.X, ctx.spec
    pos, cells, shifts = _mlx_deform(ctx, pos0, strain)
    geo = _mlx_make_geometry(ctx, pos, cells, shifts)
    film_c, film_a = X.film_condition, X.film_activity
    features = _mlx_run_core(ctx, spec.ground, geo, film_c, film_a)
    e_pes, _ = _mlx_ground_forward(ctx, geo, film_c, film_a, features=features)
    B, N = X.n_graphs, X.n_atoms
    dtype = ctx.dtype
    out = dict(energy_short=e_pes)
    if use_response_terms:
        comps = _mlx_response_components(ctx, geo, film_c, film_a, features=features)
        if spec.has_wavefunction:
            out["orbital_hamiltonian"] = _mlx_wavefunction_forward(ctx, comps["scalar_features"])
        q = comps["raw_charges"]
        counts = X.graph_seg.count.astype(dtype)
        q_sum = X.graph_seg.sum(q)
        q = q - mx.take((q_sum - X.total_charge) / mx.maximum(counts, 1.0), X.batch, axis=0)
        mu_atomic = X.graph_seg.sum(comps["atomic_dipoles"])
        center = X.graph_seg.mean(pos)
        rel = _mlx_minimal_image_rel(ctx, pos, cells, center)
        mu_charge = X.graph_seg.sum(rel * q[:, None])
        if not spec.periodic_charge_displacement:
            mu_charge = mu_charge * (~X.gpbc)[:, None]
        mu_permanent = mu_atomic + mu_charge
        alpha = comps["polarizability"]
        af = spec.alpha_factor
        mu_induced = af * mx.einsum("bij,bj->bi", alpha, X.field)
        mu = spec.field_scale * (mu_permanent + mu_induced)
        e_resp = -mx.sum(mu_permanent * X.field, axis=-1)
        e_resp = e_resp - 0.5 * af * mx.einsum("bi,bij,bj->b", X.field, alpha, X.field)
        out.update(
            dipole=mu, polarizability=spec.field_scale ** 2 * alpha, charges=q,
            atomic_dipoles=comps["atomic_dipoles"], atomic_polarizability=comps["atomic_polarizability"],
        )
    else:
        e_resp = mx.zeros_like(e_pes)
        out.update(
            dipole=mx.zeros((B, 3), dtype=dtype), polarizability=mx.zeros((B, 3, 3), dtype=dtype),
            charges=mx.zeros((N,), dtype=dtype), atomic_dipoles=mx.zeros((N, 3), dtype=dtype),
            atomic_polarizability=mx.zeros((N, 3, 3), dtype=dtype),
        )
    out["energy_response"] = e_resp
    out["energy"] = e_pes + e_resp
    out["_stress_l2_energy"] = e_resp
    if spec.mixed and (spec.ground_auxiliary or X.elastic_probe) and not use_response_terms:
        out.update(_mlx_ground_auxiliary_heads(ctx, geo, features, cells))
    return out


def _mlx_binding(ctx, features, cells, geo):
    if not ctx.spec.binding_active:
        return mx.zeros((ctx.X.n_graphs,), dtype=ctx.dtype)
    total = ctx.X.graph_seg.sum(_mlx_mlp(ctx.P, "binding_head.mlp", features["s"])[:, 0])
    _, _, _, measure, dims = _mlx_periodic_geometry(ctx, cells, geo)
    return _sheet_binding_density(total, measure, mx.array(dims==2,dtype=ctx.dtype), mx)


def _mlx_ground_auxiliary_heads(ctx: _MLXCtx, geo: _MLXGeometry,
                                features: Dict[str, mx.array], cells) -> Dict[str, mx.array]:
    """MLX mirror of ``MixedGranularityE3GNN.ground_auxiliary``.

    The Base path reuses the features of its own backbone pass, so the sheet
    stiffness and the bilayer binding join the same MLX ``value_and_grad``
    graph as the L1 energy. An inactive socket returns zeros, as in Torch.
    """
    X, spec, dtype = ctx.X, ctx.spec, ctx.dtype
    B = X.n_graphs
    if spec.elastic_active:
        elastic = _mlx_elastic_forward(ctx, geo, features, cells)
        stiffness = elastic["stiffness_sheet"]
        tensor = elastic["elastic_tensor"]
    else:
        stiffness = mx.zeros((B, 3, 3), dtype=dtype)
        tensor = mx.zeros((B, 3, 3, 3, 3), dtype=dtype)
    binding = _mlx_binding(ctx, features, cells, geo)
    return {"stiffness_sheet": stiffness, "binding_energy_areal": binding, "elastic_tensor": tensor}


# --------------------------------------------------------------------------
# MLX engine: mixed-granularity path.
# --------------------------------------------------------------------------
@dataclass
class _MLXMixedFlags:
    use_response_terms: bool
    use_domain: bool
    use_polarization: bool
    use_dispersion: bool
    use_spin: bool
    phantom_feedback: bool = False


def _mlx_periodic_geometry(ctx: _MLXCtx, cells, geo=None):
    """A single differentiable frame per geometry, scoped to this forward tape."""
    if geo is not None and cells is geo.cells and geo.lattice is not None:
        return geo.lattice
    X = ctx.X
    active = X.pbc_np & (np.linalg.norm(X.cells_np,axis=-1) > 1.e-8)
    frame = (*_lattice_frames(cells,active.tolist(),mx), active.sum(-1))
    if geo is not None and cells is geo.cells:
        geo.lattice = frame
    return frame


def _mlx_harmonic_l4(u):
    return _traceless_fourth(u,mx)
