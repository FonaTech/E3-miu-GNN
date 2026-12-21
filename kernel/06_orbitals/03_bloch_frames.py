

@dataclass(frozen=True)
class _OrbitalSupport:
    """Physical orbital subspace in a rectangular real-space block layout.

    Keep entire (radial copy, l) shells, including both spins when present.
    The isometry P is k- and position-independent. Its principal restriction
    commutes with conjugation, real-space reversal, rotation and d/dk.
    Padding is storage only. Never fill unused orbitals with zero energies.
    """
    active: np.ndarray     # atoms x padded local spin-orbitals
    ids: np.ndarray        # indices in atom-major canonical order
    atoms: np.ndarray      # orbital owner for populations and local fields
    spinor: bool

    @classmethod
    def shells(cls, flags, n, shells, soc):
        if flags is None:
            return None
        mask = np.asarray(_mlx_numpy_of(flags) if torch.is_tensor(flags) else flags)
        if (mask.shape!=(n,len(shells)) or mask.dtype.kind not in "biuf"
                or not np.logical_or(mask==0,mask==1).all() or not mask.any(axis=1).all()):
            raise ValueError("active_shells must select at least one whole canonical shell per atom")
        if mask.all():
            return None
        mult = (2*np.asarray(shells,dtype=int)+1)*(2 if soc else 1)
        active = np.repeat(mask.astype(bool),mult,axis=1)
        ids = np.flatnonzero(active)
        return cls(active,ids,ids//active.shape[1],bool(soc))

    def indices(self, d, *, spatial=False):
        if self.active.size==d:
            return self.ids
        if spatial and self.spinor and self.active.size==2*d:
            return self.ids[::2]//2
        raise ValueError("Incompatible spin-orbital width in the compact band frame")

    def project(self,a,xp,*,spatial=False):
        """P^dagger A P. Handles batches of paired-real square matrices."""
        if a is None:
            return None
        if a.shape[-1]!=2 or a.shape[-2]!=a.shape[-3]:
            raise ValueError("Expected square orbital matrices with a real/imaginary pair")
        keep = _bindex(self.indices(a.shape[-2],spatial=spatial),a,xp)
        if xp is torch:
            return a.index_select(-3,keep).index_select(-2,keep)
        return mx.take(mx.take(a,keep,axis=-3),keep,axis=-2)

    def lift(self,c,xp):
        """Expand a compact spinor in the common site layout without ghost states."""
        ids = _bindex(self.ids,c,xp)
        return xp.swapaxes(_bscatter(xp.swapaxes(c,0,-3),ids,self.active.size,xp),0,-3)

    def site_sum(self,w,xp):
        # (k,active[,band]) -> (k,site[,band]), exactly one owner per orbital.
        return xp.swapaxes(_bscatter(xp.swapaxes(w,0,1),_bindex(self.atoms,w,xp),len(self.active),xp),0,1)

    def valid_blocks(self,pairs):
        src,dst = np.divmod(pairs,len(self.active))
        return self.active[src,:,None] & self.active[dst,None,:]


def _orbital_record(record,group,row):
    """Resolve explicit canonical shell support after the source-gauge conversion."""
    inp = record.inputs
    if "active_shells" not in inp:
        return
    if "orbital_basis" not in inp or "enable_soc" not in inp:
        raise ValueError("active_shells requires explicit orbital_basis and enable_soc")
    lo,hi = map(int,group.file["structures/atom_ptr"][row:row+2])
    space = _OrbitalSupport.shells(inp["active_shells"],hi-lo,_orbital_shells(inp["orbital_basis"]),inp["enable_soc"])
    if space is None:
        return
    if int(inp.get("n_occupied",0))>=len(space.ids):
        raise ValueError("n_occupied must leave an empty state inside active_shells")
    for name in ("hamiltonian_realspace_ev","overlap_realspace"):
        if name not in record.targets:
            continue
        y,bits = record.targets[name]
        ij = record.block_index.get(name)
        if ij is None:
            if hi-lo>1:
                raise ValueError("Partial orbital blocks need explicit block_index")
            ij = np.zeros((len(y),2),int)
        ab = np.asarray(ij)[:,:2]
        if (ab.shape!=(len(y),2) or not np.isfinite(ab).all() or np.any(ab!=ab.round())
                or np.any(ab<0) or np.any(ab>=hi-lo)):
            raise ValueError("Invalid site in orbital support map")
        ab = ab.astype(int)
        keep = space.valid_blocks(ab[:,0]*(hi-lo)+ab[:,1])[...,None]
        if y.shape[:-1]!=keep.shape[:-1] or np.any(bits & ~keep):
            raise ValueError(f"Observed {name} outside active_shells. Mask padded orbital blocks.")
    if "eigenvectors" in inp:
        c = np.asarray(inp["eigenvectors"])
        if c.shape[1]==space.active.size:
            if np.max(abs(c[:,~space.active.reshape(-1)]))>1.e-10:
                raise ValueError("Eigenvector has weight in padded shells")
            inp["eigenvectors"] = c[:,space.ids]
        elif c.shape[1]!=len(space.ids):
            raise ValueError("Eigenvectors are incompatible with active_shells")


def _band_support(row):
    return getattr(row,"orbitals",None)


def _physical_bands(row,padded):
    space = _band_support(row)
    return padded if space is None else len(space.ids)


def _physical_bloch(a,row,xp):
    space = _band_support(row)
    return a if space is None else space.project(a,xp,spatial=True)


@dataclass(frozen=True)
class _BandRow:
    nodes: slice
    edges: np.ndarray
    pairs: np.ndarray
    source: np.ndarray
    offset: np.ndarray
    k: np.ndarray
    occupied: int
    solve: bool = True
    orthogonal: Optional[bool] = None
    snapshot: Optional[dict] = None
    real_hopping: bool = False
    overlap_seed_size: Optional[int] = None
    spin_scalar_metric: bool = False
    teacher_only: bool = False
    population_weights: Optional[np.ndarray] = None
    population_softness: float = 0.
    orbitals: Optional[_OrbitalSupport] = None


def _band_block_index(plan, device):
    # Map the packed onsite-then-hopping representation back to (i,j,R).
    count = plan[-1].nodes.stop
    rows = np.zeros((count + sum(len(r.edges) for r in plan), 5), dtype=np.int64)
    rows[:count, :2] = np.arange(count)[:, None]
    for r in plan:
        n = r.nodes.stop - r.nodes.start
        rows[count+r.edges, 0] = r.source + r.nodes.start
        rows[count+r.edges, 1] = r.pairs[n:]%n + r.nodes.start
        rows[count+r.edges, 2:] = r.offset[n:]
    return torch.as_tensor(rows, device=device, dtype=torch.long)


def _default_band_path(axes, count):
    """Gamma to half the first active reciprocal vector, unless supplied."""
    count = _quantum_model_options({"k_path": count}).get("k_path", 1)
    points = np.zeros((count if np.any(axes) else 1, 3))
    if len(points) > 1:
        points[:, np.flatnonzero(axes)[0]] = np.linspace(0., .5, len(points))
    return points


def _default_phonon_grid(axes, count):
    count = _quantum_model_options({"q_grid": count}).get("q_grid", 1)
    return np.array(list(itertools.product(*(np.fft.fftfreq(count) if p else [0.] for p in axes))))


def _band_population_measure(batch, inputs, i, size):
    """Quadrature for the optical teacher only. Extrema are unweighted.

    Repeating k points according to integer multiplicity and passing the
    multiplicities must produce the same orbital population. During TRAIN,
    deterministic edge anchors represent one k each, not one random stratum.
    """
    w = inputs.get("_k_inclusion_weight")
    if w is None:
        w = _epc_arrays(batch, "k_weights", i, 1)
        if w is None:
            return None
        mask = getattr(batch, "k_points_mask", None)
        if mask is not None and getattr(batch, "k_points", None) is not None:
            mask = torch.as_tensor(mask[i]).cpu().bool().numpy().reshape(-1)
            if w.shape == mask.shape:
                w = w[mask]
    measure = _mesh_weights(w, size, "k_weights")
    if np.all(measure == measure[0]):
        return None
    return measure


def _band_plan(batch, index, offsets, shells, soc, k_path=None, *, orthogonal=None):
    """Graph-local k in fractional reciprocal coordinates. Occupation is an
    explicit count of occupied eigenvectors, including spin when requested."""
    ptr = batch.ptr.detach().cpu().tolist()
    src, dst = index.detach().cpu().numpy()
    translations = offsets.detach().cpu().numpy()
    occ = getattr(batch, "n_occupied", None)
    points = getattr(batch, "k_points", None)
    records = _quantum_records(batch)
    pbc = batch.pbc.reshape(-1, 3).detach().cpu().numpy().astype(bool)
    if occ is not None:
        occ = torch.as_tensor(occ).reshape(-1).tolist()
    rows = []
    only_modes = (bool(records) and getattr(batch, "_quantum_label_filter", False)
                  and _band_supervision_only(batch)
                  and _epc_requested_outputs(batch) == ("phonon_freq_mev",))
    for i, (first, last) in enumerate(zip(ptr, ptr[1:])):
        size = last-first
        inputs = records[i].inputs if records is not None else {}
        if points is None and "k_points" in inputs:
            k = np.asarray(inputs["k_points"], dtype=float).reshape(-1, 3)
        elif points is None:
            k = _default_band_path(pbc[i], k_path)
        else:
            per_row = isinstance(points, (list, tuple)) or points.ndim == 3
            row = points[i] if per_row else points
            k = torch.as_tensor(row).detach().cpu().double().numpy().reshape(-1, 3)
            mask = getattr(batch, "k_points_mask", None)
            if mask is not None:
                k = k[torch.as_tensor(mask[i]).cpu().bool().numpy().reshape(-1)]
        if not len(k) or not np.isfinite(k).all() or np.any(np.abs(k[:, ~pbc[i]]) > 1.e-8):
            raise ValueError("Invalid k points or a nonperiodic k component")
        occupied = occ[i] if occ is not None else inputs.get("n_occupied", 0)
        count = _band_occupation_count(occupied)
        bands = size * sum(2*l+1 for l in shells) * (2 if soc else 1)
        flags = getattr(batch,"active_shells",None)
        per_row = getattr(batch,"_band_shells",None)
        layout = per_row[i] if per_row is not None else (
            flags[first:last] if flags is not None else inputs.get("active_shells"))
        orbitals = _OrbitalSupport.shells(layout,size,shells,soc)
        if orbitals is not None:
            bands = len(orbitals.ids)
        if ("orbital_basis" in inputs and inputs["orbital_basis"] != _orbital_name(shells)) or (
                "enable_soc" in inputs and inputs["enable_soc"] != soc):
            raise ValueError(f"Electronic frame at graph {i} does not match orbital_basis or enable_soc")
        for key in ("band_indices", "epc_initial_bands", "epc_final_bands", "scattering_bands"):
            if key in inputs:
                _quantum_axis_indices(inputs[key], bands, key)
        if not 0 <= count < bands:
            raise ValueError("n_occupied must leave at least one unoccupied band")
        e = np.flatnonzero((src >= first) & (src < last))
        s = src[e]-first
        pairs = np.r_[np.arange(size)*(size+1), s*size+dst[e]-first]
        solve = not getattr(batch, "_quantum_label_filter", False) or bool(records and records[i].targets)
        snap = getattr(batch, "_band_snapshot", None)
        # Folded force constants do not depend on an electronic eigenframe.
        # With occupied states retain the full detached optical teacher,
        # including its Mulliken weights. Without them _band_project is zero.
        teacher_only = only_modes and set(records[i].targets) == {"phonon_freq_mev"}
        if teacher_only and not count:
            solve = False
        rows.append(_BandRow(slice(first, last), e, pairs, s, np.vstack([np.zeros((size, 3)), translations[e]]),
                             k, count, solve and snap is None, orthogonal, snap, real_hopping=not soc,
                             overlap_seed_size=_band_metric_seed_size(shells)*(2 if soc else 1),
                             spin_scalar_metric=bool(soc), teacher_only=teacher_only, orbitals=orbitals,
                             population_weights=_band_population_measure(batch, inputs, i, len(k)) if count else None))
        if snap is not None:
            snap["row"] = replace(rows[-1], snapshot=None, solve=True)
    if rows and snap is not None and snap.get("capture_layout"):
        snap["rows"] = tuple(replace(r, snapshot=None) for r in rows)
    return rows


def _band_phase(points, offsets, like, xp):
    angle = _barray(2.*math.pi*np.asarray(points), like, xp) @ _barray(offsets, like, xp).T
    if xp is torch:
        return torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
    return mx.stack((_mlx_cos(angle), _mlx_sin(angle)), axis=-1)


def _bloch_image_layout(pair, offsets, tile):
    """Integer gather and mask for all k on the same translation list."""
    ne = len(pair)
    order = np.argsort(pair, kind="stable")
    pairs, first, counts = np.unique(pair[order], return_index=True, return_counts=True)
    width = int(counts.max())
    if width < 3 or len(pairs)*width > 3*ne:
        return None
    if width < 128:
        tile = 0
    if tile:
        # Accumulate outer shells before local ones to avoid losing
        # long-range hoppings in the rounding error of a large onsite.
        order = np.lexsort((-np.sum(offsets*offsets, axis=1), pair))
        width = ((width+tile-1)//tile)*tile
    col = np.arange(width)[None]
    present = col < counts[:, None]
    return pairs, order[np.where(present, first[:, None]+col, 0)], present, tile


@functools.lru_cache(maxsize=12)
def _bloch_image_cache(pairs, offsets, tile):
    return _bloch_image_layout(np.frombuffer(pairs, np.int64),
                               np.frombuffer(offsets, np.int64).reshape(-1, 3), tile)


def _bloch_blocks(blocks, row, points, xp, *, phase=None):
    """Fourier sum over images grouped by orbital pair.

    Fold the real/imaginary axes into two small GEMMs. Materializing every
    k × image × orbital pair is avoidable, especially for a long hopping
    radius. Fall back to a segment reduction on very sparse motifs.
    """
    n, d = row.nodes.stop-row.nodes.start, blocks.shape[1]
    if phase is None:
        phase = _band_phase(points, row.offset, blocks, xp)
    nk, ne = phase.shape[0], len(row.pairs)
    if ne > 2*n and (nk > 1 or ne >= 128):
        tile = 64 if (ne >= 128 and
                      (blocks.dtype == torch.float32 if xp is torch else blocks.dtype == mx.float32)
                      and ne*nk*d*d <= (1 << 25)) else 0
        if ne <= 16384:
            layout = _bloch_image_cache(np.asarray(row.pairs, np.int64).tobytes(),
                                        np.asarray(row.offset, np.int64).tobytes() if tile else b"", tile)
        else:
            layout = _bloch_image_layout(row.pairs, row.offset, tile)
        if layout is not None:
            pairs, index, present, tile = layout
            p, width = index.shape
            gather = _bindex(index, blocks, xp)
            # (P, 2K, L) @ (P, L, 2d²), L = image multiplicity.
            weight = xp.swapaxes(phase, 0, 1).reshape(ne, 2*nk)
            weight = (weight.index_select(0, gather.flatten()).view(p, width, 2*nk)
                      if xp is torch else weight[gather])
            value = blocks.reshape(ne, 2*d*d)[gather] * _barray(present, blocks, xp)[:, :, None]
            if tile and (xp is not torch or blocks.device.type != "cpu"):
                # On accelerators cap long fp32 dot products at 64 terms.
                # The CPU BLAS path already benefits from the shell ordering.
                left = weight.reshape(p, width//tile, tile, 2*nk)
                right = value.reshape(p, width//tile, tile, 2*d*d)
                product = _bsum(_bt(left, xp) @ right, 1, xp)
            else:
                product = _bt(weight, xp) @ value
            m = product.reshape(p, nk, 2, d, d, 2)
            dense = _bstack((m[:, :, 0, :, :, 0]-m[:, :, 1, :, :, 1],
                             m[:, :, 1, :, :, 0]+m[:, :, 0, :, :, 1]), -1, xp)
            if p != n*n:
                dense = _bscatter(dense, _bindex(pairs, blocks, xp), n*n, xp)
            dense = dense.reshape(n, n, nk, d, d, 2)
            axes = (2, 0, 3, 1, 4, 5)
            ordered = dense.permute(*axes) if xp is torch else mx.transpose(dense, axes)
            return _physical_bloch(ordered.reshape(nk, n*d, n*d, 2),row,xp)
    terms = _bmul(blocks[None], phase[:, :, None, None], xp)
    flat = _bscatter(xp.swapaxes(terms, 0, 1), _bindex(row.pairs, blocks, xp), n*n, xp)
    flat = flat.reshape(n, n, nk, d, d, 2)
    axes = (2, 0, 3, 1, 4, 5)
    arranged = flat.permute(*axes) if xp is torch else mx.transpose(flat, axes)
    return _physical_bloch(arranged.reshape(nk, n*d, n*d, 2),row,xp)


def _band_overlap_scale(hops, row, xp, *, jvp=False):
    """Block Gershgorin bound, including periodic self-images.

    Each block's Frobenius norm bounds its spectral norm. Thus bounding
    their row sums by 0.85 is sufficient in *any* orbital dimension.
    Retain the extra sqrt(d) safety factor of the initial basis without
    changing existing metric blocks when adding decoupled radial shells.
    """
    n = row.nodes.stop - row.nodes.start
    if not len(row.edges):
        return _barray(1., hops, xp)
    d = getattr(row, "overlap_seed_size", None) or hops.shape[1]
    space = _band_support(row)
    if space is not None:
        hops = hops*_barray(space.valid_blocks(row.pairs[n:]),hops,xp)[...,None]
    bound = xp.sqrt(d*_bsum(hops*hops, (1, 2, 3), xp) + 1.e-30)
    if jvp and xp is not torch:
        order = np.argsort(row.source, kind="stable")
        totals = _MLXForwardSegments(row.source[order], n).sum(bound[_bindex(order, hops, xp)])
    elif xp is not torch and _mlx_uses_kernel(hops):
        order, parts = _mlx_owned_rows(row.source, n, hops.dtype)
        totals = parts.sum(bound if order is None else bound[order])
    else:
        totals = _bscatter(bound, _bindex(row.source, hops, xp), n, xp)
    largest = _bmax(totals, 0, xp)
    return .85 / xp.maximum(largest+1.e-12, _barray(.85, hops, xp))


def _band_frame_group(vectors, xp):
    """Resolve one set of adjacent doubled-real columns in parallel across k."""
    n, d = vectors.shape[-2]//2, vectors.shape[-1]//2
    if d == 2:
        # Four real columns span two complex lines. Once x is chosen,
        # at least one of columns 2 and 3 has |<Jx,y>| <= 1/sqrt(2).
        x = vectors[..., 0]
        jx = _bcat((-x[..., n:], x[..., :n]), -1, xp)
        a, b = vectors[..., 2], vectors[..., 3]
        s, t = _bsum(jx*a, -1, xp), _bsum(jx*b, -1, xp)
        pick = xp.abs(s) < xp.abs(t)
        y = xp.where(pick[..., None], a, b)-jx*xp.where(pick, s, t)[..., None]
        return _bstack((x, y/xp.sqrt(_bsum(y*y, -1, xp))[..., None]), -1, xp)
    # For higher multiplets two successive columns can both lie in the
    # span already chosen. Project the entire growing prefix in that group.
    columns = []
    for j in range(d):
        prefix = vectors[..., :2*(j+1)]
        norms = _bsum(prefix*prefix, -2, xp)
        pick = norms.argmax(-1) if xp is torch else mx.argmax(norms, axis=-1)
        indices = _bindex(np.arange(norms.shape[-1]), norms, xp)
        u = _bsum(prefix*(indices == pick[..., None])[..., None, :], -1, xp)
        u = u/xp.sqrt(_bsum(u*u, -1, xp)[..., None]+1.e-30)
        ju = _bcat((-u[..., n:], u[..., :n]), -1, xp)
        columns.append(u)
        frame = _bstack((u, ju), -1, xp)
        vectors = vectors - frame @ (_bt(frame, xp) @ vectors)
    return _bstack(columns, -1, xp)


def _band_frame(values, vectors, xp):
    """Recover complex states without sweeping the entire basis per band.

    Realification introduces two equivalent columns per state. Across
    isolated levels their J overlaps vanish analytically. Group nearby
    levels conservatively for numerical orthogonalization only. The
    spectral values and the degeneracy rule for the VJP are unchanged.
    """
    e = .5*(values[..., ::2]+values[..., 1::2])
    n = e.shape[-1]
    if n == 1:
        return e, vectors[..., :1]
    v = vectors.reshape(-1, 2*n, 2*n)
    # One CPU scheduling decision for the whole eigensolver tile. Only
    # eigenvalues leave the array runtime. All frame arithmetic is native.
    levels = _mlx_numpy_of(e).reshape(-1, n)
    eps = np.finfo(levels.dtype).eps
    gap = 8.*math.sqrt(eps)*np.max(np.abs(levels), axis=-1, keepdims=True)
    cuts = np.ones_like(levels, dtype=bool)
    cuts[:, 1:] = np.abs(np.diff(levels, axis=-1)) > gap
    start = np.flatnonzero(cuts)
    widths = np.diff(np.append(start, levels.size))
    if np.all(levels == levels[:, :1]):
        # A constant multiple of the identity has no preferred gauge.
        shape = (*vectors.shape[:-2], 2*n, n)
        return e, xp.broadcast_to(_barray(np.eye(2*n, n), vectors, xp), shape)
    if len(start) == levels.size:
        u = v[..., ::2]
    elif np.all(widths == widths[0]):
        width = int(widths[0])
        groups = xp.swapaxes(v.reshape(len(v), 2*n, -1, 2*width), 1, 2)
        cols = _band_frame_group(groups, xp)
        u = xp.swapaxes(cols, 1, 2).reshape(len(v), 2*n, n)
    else:
        lines = _bt(v, xp).reshape(-1, 2*n)
        out = lines[::2].clone() if xp is torch else lines[::2]
        for width in np.unique(widths[widths > 1]).tolist():
            bases = start[widths == width]
            ids = _bindex(2*bases[:, None]+np.arange(2*width), v, xp)
            cols = _band_frame_group(_bt(lines[ids], xp), xp)
            idx = _bindex((bases[:, None]+np.arange(width)).reshape(-1), v, xp)
            out[idx] = _bt(cols, xp).reshape(-1, 2*n)
        u = _bt(out.reshape(-1, n, 2*n), xp)
    # One symmetric polar correction removes roundoff mixing across
    # disjoint groups, including the real part after a J projection.
    ju = _bcat((-u[:, n:], u[:, :n]), -2, xp)
    frame = _bcat((u, ju), -1, xp)
    u = 1.5*u - .5*(frame@(_bt(frame, xp)@u))
    return e, u.reshape(*vectors.shape[:-1], n)


def _band_multiplet_cotangent(e, de, xp):
    gap = e[..., None, :]-e[..., :, None]
    # Accumulated roundoff in a large double-precision factorization
    # can exceed a fixed number of ulps. FP32 storage already dominates
    # that error. Connect adjacent, unresolved levels transitively so
    # every member gets the same trace even for a split higher multiplet.
    double = e.dtype == xp.float64
    eps = np.finfo(np.float64 if double else np.float32).eps
    ulps = max(8., 4.*math.sqrt(e.shape[-1])) if double else 8.
    floor = float(ulps*eps)*(1.+_bmax(xp.abs(e), -1, xp))[..., None]
    if e.shape[-1] > 1:
        cut = xp.abs(e[..., 1:]-e[..., :-1]) > floor
        clusters = (cut.cumsum(-1, dtype=torch.int32) if xp is torch else
                    mx.cumsum(cut.astype(mx.int32), axis=-1))
        clusters = _bcat((xp.zeros_like(clusters[..., :1]), clusters), -1, xp)
        gap = xp.where(clusters[..., :, None] == clusters[..., None, :], xp.zeros_like(gap), gap)
    # A repeated eigenvalue has no distinguished state within its eigenspace.
    # Average scalar cotangents in that space before rotating back, otherwise
    # an arbitrary choice of LAPACK basis changes the parameter gradient.
    same = xp.where(gap == 0., xp.ones_like(gap), xp.zeros_like(gap))
    de = _bsum(same*de[..., None, :], -1, xp)/_bsum(same, -1, xp)
    return gap, de


def _band_spectral_adjoint(e, c, de, identity, xp):
    """Hellmann-Feynman VJP for band energies and gaps alone.

    The two weighted density matrices are C diag(de) C† and
    -C diag(e de) C†. Use only the n complex columns of the frame,
    without a resolvent, a vector cotangent or a 2n x 2n basis rotation.
    """
    _, de = _band_multiplet_cotangent(e, de, xp)
    frame = _bcat((c[..., 0], c[..., 1]), -2, xp)
    n = c.shape[-2]
    def density(w):
        a = (frame*w[..., None, :])@_bt(frame, xp)
        re = a[..., :n, :n]+a[..., n:, n:]
        im = a[..., n:, :n]-a[..., :n, n:]
        return .5*_bstack((re+_bt(re, xp), im-_bt(im, xp)), -1, xp)
    return density(de), None if identity else density(-e*de)


def _band_eigh_adjoint(e, c, de, dc, xp):
    """Horizontal derivative of H C = S C E in the complex orbital basis.

    Write dC=C K, A=C^H dH C, B=C^H dS C. The anti-Hermitian
    rotation is R_ij (A_ij - (e_i+e_j) B_ij/2), R=gap/(gap^2+eta^2).
    Keeping K+K^H=-B even at exact degeneracy is essential. Simply
    damping every dS term also damps the normalization derivative.
    """
    eta = 1.e-8 if e.dtype == xp.float64 else 1.e-5
    gap, de = _band_multiplet_cotangent(e, de, xp)
    inverse = gap/(gap*gap+eta**2)
    center = .5*(e[..., None, :]+e[..., :, None])
    frame = _bblock(c, xp)
    local = _bcomplex(_bt(frame, xp)@_bblock(dc, xp), xp)
    adjoint = _bdagger(local, xp)
    diag = _bpair(_barray(np.eye(e.shape[-1]), e, xp)*de[..., None, :], xp)
    dh = diag + .5*inverse[..., None]*(local-adjoint)
    ds = -center[..., None]*dh-.25*(local+adjoint)
    def rotate(v):
        g = _bcomplex(frame @ _bblock(v, xp) @ _bt(frame, xp), xp)
        return .5*(g+_bdagger(g, xp))
    return rotate(dh), rotate(ds)


def _retry_band_eigh(a):
    """Retry a failed divide-and-conquer solve without perturbing the Hamiltonian.

    Some LAPACK builds reject one triangle of an otherwise well-conditioned
    complex matrix. Never split a multiplet with diagonal jitter, silently
    drop its k point or accept eigenvectors that fail the eigen-equation.
    Only the exceptional path synchronizes the device for the residual test.
    """
    if not bool(torch.isfinite(a).all()):
        raise FloatingPointError("Non-finite matrix in the Hermitian band solver")
    n = a.shape[-1]
    tol = 64.*max(n, 1)*torch.finfo(a.real.dtype).eps
    def trusted(e, c):
        scale = a.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1.)
        unit = torch.eye(n, device=c.device, dtype=c.dtype)
        error = (a @ c - c*e.unsqueeze(-2)).abs()/scale
        return bool((error.amax() <= tol) & ((c.mH @ c-unit).abs().amax() <= tol))
    try:
        e, c = torch.linalg.eigh(a, UPLO="U")
        if trusted(e, c):
            return e, c
    except torch.linalg.LinAlgError:
        pass
    # The custom horizontal VJP below differentiates the eigenproblem, not
    # the LAPACK iterations. A QR recovery therefore has exactly the same VJP.
    try:
        from scipy.linalg import eigh
    except ImportError:
        eigh = None
    cpu = a.detach().cpu().numpy()
    if eigh is None:
        e, c = np.linalg.eigh(cpu)
    else:
        pairs = [eigh(b, driver="ev", check_finite=False) for b in cpu.reshape(-1, n, n)]
        e = np.stack([p[0] for p in pairs]).reshape(cpu.shape[:-1])
        c = np.stack([p[1] for p in pairs]).reshape(cpu.shape)
    e = torch.as_tensor(e, device=a.device, dtype=a.real.dtype)
    c = torch.as_tensor(c, device=a.device, dtype=a.dtype)
    if not trusted(e, c):
        raise FloatingPointError("Failed eigenpair residual or orthogonality check in band solver")
    return e, c


def _spatial_metric(s, row):
    # S is a spin scalar by construction, for both nonmagnetic and
    # exchange-split Hamiltonians. Use both spin lanes in the pullback.
    if s is not None and getattr(row, "spin_scalar_metric", False):
        return .5*(s[..., ::2, ::2, :]+s[..., 1::2, 1::2, :])
    return s


def _public_metric(h, s, xp):
    """Only external consumers of S(k) need explicit spin rows."""
    if s is None or s.shape[-2] == h.shape[-2]:
        return s
    eye = _barray(np.eye(2), s, xp)
    return (s[..., :, None, :, None, :]*eye[:, None, :, None]).reshape(h.shape)


def _metric_left(left, x):
    """Apply an orbital metric without expanding its spin identity factor."""
    if left.shape[-1] == x.shape[-2]:
        return left @ x
    if 2*left.shape[-1] != x.shape[-2]:
        raise ValueError("Invalid orbital/spin metric size")
    return (left @ x.reshape(*x.shape[:-2], left.shape[-1], 2*x.shape[-1])).reshape(x.shape)


def _spin_metric_bar(bar):
    # Adjoint of S_orb -> S_orb (x) I_spin. Both traces are required,
    # including for magnetic states without Kramers degeneracy.
    with MLXEngine._Scope(mx.cpu) if not torch.is_tensor(bar) and bar.dtype == mx.float64 else nullcontext():
        return bar[..., ::2, ::2, :]+bar[..., 1::2, 1::2, :]


def _band_reduced_torch(h, s):
    # CPU and MPS share this small Hermitian solver. Retain guard
    # digits in the factorization, but keep the training dtype for its VJP.
    def complex_matrix(x):
        y = x.double() if x.device.type == "cpu" and x.dtype == torch.float32 else x
        return torch.complex(y[..., 0], y[..., 1])
    reduced = complex_matrix(h)
    inv = None
    if s is not None:
        sc = complex_matrix(s)
        root = torch.linalg.cholesky(.5*(sc + sc.mH))
        inv = torch.linalg.solve_triangular(root, torch.eye(root.shape[-1], dtype=root.dtype,
                                                            device=root.device), upper=False)
        if inv.shape[-1] == reduced.shape[-1]:
            reduced = inv @ reduced @ inv.mH
        else:
            reduced = _metric_left(inv, _metric_left(inv, reduced).mH).mH
    reduced = .5*(reduced+reduced.mH)
    return reduced, inv
