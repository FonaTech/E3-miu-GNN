

def _epc_image_fold(short, row, q, displacement, gain, ids, block, wave, xp):
    """Sum translations, angular channels and stretch with a real GEMM.

    A spinless orbital derivative is real before the two independent Bloch
    sums. Apply both phases to the small response coefficients. The large
    [image,k,mode,orbital,orbital,2] product never has to be materialized.
    """
    n = len(row.masses)
    edges, m, paths = gain.shape[:3]
    nk, d = len(row.band.k), block.shape[2]
    ix, present = row.image_layout
    image = _bindex(ix, block, xp)
    mask = _barray(present, block, xp)
    h = block[..., 0]
    stretch = "_epc_stretch" in short
    if stretch:
        ds, _, _ = _epc_strain_wave(short, row, q, displacement, slice(n, None), xp)
        val = short["_epc_stretch"][ids]
        h = _bcat((h, val[:, :1]), 1, xp)
        ds_all = _bcat((xp.zeros_like(gain[:n, :, 0]), ds), 0, xp)
        gain = _bcat((gain, ds_all[:, :, None]), 2, xp)
        paths += 1
    terms = gain[:, None] if wave is None else _bmul(gain[:, None], wave[:, :, None, None], xp)
    terms = terms[image]*mask[:, :, None, None, None, None]
    axes = (0, 2, 3, 5, 1, 4)
    coef = terms.permute(*axes) if xp is torch else mx.transpose(terms, axes)
    length = ix.shape[1]*paths
    active = coef.reshape(n*n, nk*m*2, length) @ h[image].reshape(n*n, length, d*d)
    flat = active.reshape(n*n, nk, m, 2, d, d)
    if stretch:
        # The crystal field of i varies with all bonds i->j. Its
        # electronic offset is zero regardless of the displaced image.
        # The padded image layout groups each row by its source atom.
        # Contract directly into (N, M, 2, d, d), without the E x M x d²
        # outer product or a scatter of cancelling contributions.
        on = val[:, 1][image].reshape(n, -1, d*d)
        coeff = ds_all[image]*mask[:, :, None, None]
        local = (xp.swapaxes(coeff.reshape(n, -1, m*2), 1, 2) @ on).reshape(n, m, 2, d, d)
        diag = _bindex(np.arange(n)*(n+1), block, xp)
        if xp is torch:
            flat = flat.index_add(0, diag, local[:, None].expand(-1, nk, -1, -1, -1, -1))
        else:
            flat = flat.at[diag].add(xp.broadcast_to(local[:, None], (n, nk, m, 2, d, d)))
    flat = flat.reshape(n, n, nk, m, 2, d, d)
    axes = (2, 3, 0, 5, 1, 6, 4)
    flat = flat.permute(*axes) if xp is torch else mx.transpose(flat, axes)
    return flat.reshape(nk, m, n*d, n*d, 2)


def _epc_fold(short, start, row, q, displacement, xp):
    """Factor the double Bloch sum without a [triplets, orbital^2, 3] tape.

    Phase and accumulate the polar derivative at fixed electronic edge and
    primitive ion. Contract every displacement before expanding orbital blocks.
    The two momentum phases remain independent, including for self images.
    """
    triplets = row.triples
    field = short["_epc_field"][start:start+len(triplets)]
    band = row.band
    n, modes, edges, nk = len(row.masses), displacement.shape[0], len(row.records), len(band.k)
    ids = _bindex(row.records, field, xp)
    paths = field.shape[1]
    projection = None
    if edges*n <= max(4*len(triplets), 16384):
        owner = triplets[:, 0]*n+triplets[:, 1]
        phase = _band_phase(q[None], triplets[:, 2:], field, xp)[0]
        msg = field[..., None]*phase[:, None, None, :]
        if xp is not torch and _mlx_uses_kernel(msg):
            polar = _mlx_segments(owner, edges*n, field.dtype).sum(msg)
        else:
            polar = _bscatter(msg, _bindex(owner, field, xp), edges*n, xp)
        polar = xp.swapaxes(polar.reshape(edges, n, paths, 3, 2), 1, 2).reshape(edges, paths, 3*n, 2)
        projection = _epc_mm(polar, xp.swapaxes(displacement.reshape(modes, 3*n, 2), 0, 1), xp)
    gamma = nk == 1 and not np.any(band.k)
    wave = None if gamma else xp.swapaxes(_band_phase(band.k, band.offset, field, xp), 0, 1)
    pair = _bindex(band.pairs, field, xp)
    d = short["_epc_hop_h"].shape[2]
    # Bound scratch space independently of the number of phonon branches.
    width = max(1, (1 << 19)//(edges*nk*d*d))
    pieces = [[], []]
    images = getattr(row, "image_layout", None) is not None
    fixed_metric = bool(band.orthogonal or images)
    blocks = [short[key][ids] for key in _EPC_FACTORS[:1 if fixed_metric else 2]]
    for j in range(0, modes, width):
        gain = (_epc_triplet_projection(field, row, q, displacement[j:j+width], xp)
                if projection is None else xp.swapaxes(projection[:, :, j:j+width], 1, 2))
        m = gain.shape[1]
        if images:
            pieces[0].append(_epc_image_fold(short, row, q, displacement[j:j+width], gain, ids, blocks[0], wave, xp))
            continue
        for parts, block in zip(pieces, blocks):
            if paths == 1:
                response = _bmul(block[:, :1], gain[:, :, 0, None, None], xp)
            else:
                response = _epc_mm(gain, block.reshape(edges, paths, d*d, 2), xp).reshape(edges, m, d, d, 2)
            if parts is pieces[0] and edges > n and "_epc_stretch" in short:
                response = response+_epc_strain_fold(short, row, q, displacement[j:j+width], xp)
            terms = response[:, None] if gamma else _bmul(response[:, None], wave[:, :, None, None, None], xp)
            flat = _bscatter(terms, pair, n*n, xp).reshape(n, n, nk, m, d, d, 2)
            axes = (2, 3, 0, 4, 1, 5, 6)
            arranged = flat.permute(*axes) if xp is torch else mx.transpose(flat, axes)
            parts.append(arranged.reshape(nk, m, n*d, n*d, 2))
    if fixed_metric:
        h = _bcat(pieces[0], 1, xp) if len(pieces[0]) > 1 else pieces[0][0]
        return h, xp.zeros_like(h)
    return tuple(_bcat(parts, 1, xp) if len(parts) > 1 else parts[0] for parts in pieces)


def _epc_arrays(batch, name, graph, expected_ndim):
    """Allow a common mesh, a batched mesh or a list of ragged per-graph records."""
    data = getattr(batch, "epc_inputs", None)
    records = _quantum_records(batch)
    if data is not None:
        v = data[graph].get(name)
    elif records is not None and name in records[graph].inputs:
        v = records[graph].inputs[name]
    else:
        v = getattr(batch, name, None)
        if v is not None and (isinstance(v, (list, tuple)) or getattr(v, "ndim", 0) > expected_ndim):
            v = v[graph]
    if v is None:
        return None
    result = _mlx_numpy_of(v)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite {name} in electron-phonon inputs")
    return result


def _dynamical_ranges(engine, *, forward_only=False):
    # A fixed block bounds the live higher-order graph independent of N.
    # The molecular D4 custom VJP is single-direction only.
    n = 3*engine.n if engine.probes is None else len(engine.probes)
    # For a small folded cone amortize the energy graph over the whole
    # Cartesian cell. Keep the six-column memory bound on extended graphs.
    small = 3*engine.n <= 12 and engine.g.edge_index.shape[1] <= 256
    block = 1 if engine.molecular_d4 else (n if small else 6)
    if forward_only and engine.local.phonon_group is not None:
        # Amortize the reverse sweep on small cells. Count the *lifted*
        # edges and representation width, not just the primitive atom count.
        places = max(len(engine.zero), engine.g.edge_index.shape[1])
        work = places*engine.model.cfg.num_channels*max(1, len(engine.model.ground.core.layers))
        ceiling = 12 if engine.xp is torch else 48
        block = min(n, max(block, min(ceiling, (1 << 19)//max(1, work))))
    for start in range(0, n, block):
        yield start, min(start+block, n)


def _harmonic_hvp(engine, q, real, imag, create_graph=False):
    """One real batched HVP gives both quadratures, including complex modes."""
    xp, u = engine.xp, engine.zero
    transfer = _harmonic_transfer(engine.local.harmonic_R, q, u, xp)
    part = -.5*real
    if imag is None:
        seed = _bcat((real, part, part), 1, xp)
    else:
        sine = (math.sqrt(3.)*.5)*imag
        seed = _bcat((real, part-sine, part+sine), 1, xp)
    def energy(x):
        return engine._read(x, energy=True, transfer=transfer, q=q)
    if xp is torch:
        grad, = torch.autograd.grad(energy(u), u, create_graph=True)
        y, = torch.autograd.grad(grad, u, seed, is_grads_batched=True, create_graph=create_graph)
    else:
        grad = mx.grad(energy)
        y = _mlx_curvature_map(lambda w: mx.vjp(grad, [u], [w])[1][0])(seed)
    n = engine.n
    a, b, c = y[:, :n], y[:, n:2*n], y[:, 2*n:]
    return _bstack((((a-b)+(a-c))/3., (c-b)/math.sqrt(3.)), -1, xp)


def _central_pes_gradient(engine):
    u = engine.zero
    grad, = torch.autograd.grad(engine._read(u, energy=True), u, create_graph=True)
    return grad[:engine.n]


def _phonon_cell_columns(engine, q, masses, start, stop, *, create_graph=False, gradient=None, retain=False):
    """All q at once from a block of central force derivatives.

    Y[i,R,j] = H[0,i;R,j]. A column at q is the conjugate transpose of
    the corresponding row, hence the negative sign of the sine below.
    Mass factors act on both primitive indices. No image-image Hessian,
    dense supercell Fourier matrix or k-dependent tape is ever formed.
    """
    xp, u, n = engine.xp, engine.zero, engine.n
    width = stop-start
    inv = np.repeat(1./np.sqrt(masses), 3)
    directions = np.zeros((width, 3*n))
    directions[np.arange(width), np.arange(start, stop)] = inv[start:stop]
    seed = _barray(directions.reshape(width, n, 3), u, xp)
    if xp is torch:
        if gradient is None:
            gradient = _central_pes_gradient(engine)
        y, = torch.autograd.grad(gradient, u, seed, is_grads_batched=True, create_graph=create_graph,
                                  retain_graph=retain or create_graph)
    else:
        diff = mx.grad(lambda x: engine._read(x, energy=True))
        def central(x):
            return diff(x)[:n]
        y = _mlx_curvature_map(lambda w: mx.vjp(central, [u], [w])[1][0])(seed)
    return _fold_phonon_columns(y, engine.local.phonon_group, q, inv, xp)


def _fold_phonon_columns(y, group, q, inv, xp):
    width, n = y.shape[0], len(inv)//3
    reps, _, mod, _ = group
    # Integer phases at TRIM are exactly real. q is a fixed external grid.
    turns = np.rint(np.asarray(q)*mod).astype(np.int64) @ reps.T % mod
    angle = (2.*math.pi/mod)*turns
    phase = np.stack((np.cos(angle), np.where((2*turns)%mod == 0, 0., -np.sin(angle))), 1)
    rows = xp.swapaxes(y.reshape(width, len(reps), 3*n), 0, 1)
    z = _barray(phase.reshape(-1, len(reps)), y, xp) @ rows.reshape(len(reps), -1)
    return xp.swapaxes(z.reshape(len(q), 2, width, 3*n)*_barray(inv, y, xp), 1, 3)


def _dynamical_columns(engine, q, masses, start, stop, *, create_graph=False, vectors=None):
    """Stream a block of B(q)^* H B(q) using the same cached K-hop crystal."""
    xp, u, n = engine.xp, engine.zero, engine.n
    if engine.local.phonon_group is not None:
        if vectors is not None or engine.probes is not None or np.ndim(q) != 2:
            raise ValueError("A translation quotient expects a complete mesh of force columns")
        return _phonon_cell_columns(engine, q, masses, start, stop, create_graph=create_graph)
    if vectors is None and engine.probes is not None:
        vectors = engine.probes[start:stop]
    if engine.molecular_d4:
        if vectors is None:
            mode = np.zeros((n, 3))
            mode.flat[start] = 1.
        else:
            if stop-start != 1:
                raise ValueError("Molecular D4 supports one Hessian direction at a time")
            mode = np.asarray(vectors).reshape(n, 3)
        return engine.dynamical_matvec(q, mode, masses, create_graph=create_graph).reshape(3*n, 1, 2)
    root = _barray(np.sqrt(masses), u, xp)
    if vectors is None:
        basis = np.zeros((stop-start, 3*n))
        basis[np.arange(stop-start), np.arange(start, stop)] = 1.
    else:
        basis = np.asarray(vectors)
        if basis.shape != (stop-start, 3*n):
            raise ValueError("Invalid displacement block shape")
    v = _barray(np.ascontiguousarray(basis.real.reshape(-1, n, 3)), u, xp)/root[None, :, None]
    if engine.local.harmonic_R is not None:
        im = None
        if np.iscomplexobj(basis) and np.any(basis.imag):
            im = _barray(np.ascontiguousarray(basis.imag.reshape(-1, n, 3)), u, xp)/root[None, :, None]
        c = _harmonic_hvp(engine, q, v, im, create_graph)/root[None, :, None, None]
        return xp.swapaxes(c.reshape(stop-start, 3*n, 2), 0, 1)
    phase = _band_phase(np.asarray(q).reshape(1, 3), engine.offset, u, xp)[0]
    # sin(2 pi q.R)=0 at every time reversal invariant momentum.
    real = np.max(np.abs(2*q-np.rint(2*q))) < 1.e-14
    t = v[:, engine.prim]
    seed = t*phase[None, :, 0, None]
    if np.iscomplexobj(basis) and np.any(basis.imag):
        imag = _barray(np.ascontiguousarray(basis.imag.reshape(-1, n, 3)), u, xp)/root[None, :, None]
        imaginary = imag[:, engine.prim]
        seed = _bcat((seed-imaginary*phase[None, :, 1, None],
                      t*phase[None, :, 1, None]+imaginary*phase[None, :, 0, None]), 0, xp)
        real = False
    elif not real:
        seed = _bcat((seed, t*phase[None, :, 1, None]), 0, xp)
    if xp is torch:
        grad, = torch.autograd.grad(engine._read(u, energy=True), u, create_graph=True)
        y, = torch.autograd.grad(grad, u, seed, is_grads_batched=True, create_graph=create_graph)
    else:
        grad = mx.grad(lambda x: engine._read(x, energy=True))
        y = _mlx_curvature_map(lambda w: mx.vjp(grad, [u], [w])[1][0])(seed)
    y = xp.swapaxes(y, 0, 1)
    if real:
        folded = _bpair(y*phase[:, None, 0, None], xp)
    else:
        adjoint = _bstack((phase[:, 0], -phase[:, 1]), -1, xp)
        folded = _bmul(adjoint[:, None, None], _bstack((y[:, :stop-start], y[:, stop-start:]), -1, xp), xp)
    col = _bscatter(folded, engine.prim, n, xp)/root[:, None, None, None]
    return xp.swapaxes(col, 1, 2).reshape(3*n, stop-start, 2)


@_exact_precision_scope
@torch.enable_grad()
def _epc_dynamical_matrix(engine, q, masses):
    """Only full phonon spectra require O(N^2) output. Release each AD graph."""
    engine._check_q(q)
    cols = []
    # Reuse just the first derivative tape. Each batched HVP is released
    # immediately. Training recomputes blocks for its mixed derivative.
    central = (_central_pes_gradient(engine) if engine.xp is torch and
               engine.local.phonon_group is not None else None)
    for start, end in _dynamical_ranges(engine, forward_only=True):
        if central is not None:
            col = _phonon_cell_columns(engine, q, masses, start, end, gradient=central, retain=end < 3*engine.n)
        else:
            col = _dynamical_columns(engine, np.asarray(q), masses, start, end)
        if engine.xp is not torch:
            mx.eval(col)
        cols.append(col)
    matrix = _bcat(cols, -2, engine.xp)
    return matrix if engine.probes is not None else .5*(matrix+_bdagger(matrix, engine.xp))


def _phonon_jet_tile(engine, q, *, adjoint=False):
    """Return a q tile width for the exact site pullback or zero to stream HVPs.

    The fast path needs the complete Cartesian Hessian. A projected probe,
    molecular D4, or a cell too large for the local work arrays keeps its
    usual matrix-free solver. No atom, bond, polarization or q is dropped.
    """
    core, n = engine.model.ground.core, engine.n
    if (
        not isinstance(core, FastEquivariantCoreO3)
        or not len(core.layers)
        or engine.molecular_d4
        or engine.probes is not None
        or not isinstance(core.cutoff, PolynomialCutoff)
        or not len(q)
    ):
        return 0
    edges = len(engine.local.graph.center_edge_R_e)
    if not edges or (n == 1 and not engine.pbc.any()):
        return 0
    h, d = core.hidden, 19 if core.use_l3 else 12
    moment = 0 if engine.moment_primitive is None else len(engine.moment_primitive[1])
    # Dense Γ for very small graphs is faster directly on the energy tape.
    work = max(h * edges, moment * 9 * _MOMENT_RADIAL // d)
    if n * len(q) * work < 1200 and engine.local.harmonic_R is None:
        return 0
    # Live edge derivatives, node tangents and Fourier transfer. Complex
    # perturbations occupy two real lanes. The transfer also tiles channels.
    lanes = 1 if np.all(2.0 * q == np.rint(2.0 * q)) else 2
    edge_budget = edges * h * d * len(core.layers) + moment * 9 * _MOMENT_RADIAL
    if edge_budget > (1 << 22) or n * n * max(edges, moment) > (1 << 22):
        return 0
    tile = (1 << 20) // (lanes * n * n * max(h * d, 9 * _MOMENT_RADIAL if moment else 1))
    if adjoint:
        # The backward pass also retains the site tangents of every layer
        # within one q tile. Recompute across tiles. When even one q would
        # exceed the budget, stream independent columns of the original HVP.
        per_q = lanes * n * n * (h * d * len(core.layers) + (9 * _MOMENT_RADIAL if moment else 0))
        tile = min(tile, max(0, (1 << 21) - edge_budget) // per_q)
    return min(len(q), tile, (1 << 22) // max(1, lanes * n * n * max(edges, moment)))


def _phonon_zeros(shape, like, xp):
    return like.new_zeros(shape) if xp is torch else mx.zeros(shape, dtype=like.dtype)


def _phonon_permute(x, xp, *axes):
    return x.permute(*axes) if xp is torch else mx.transpose(x, axes=axes)


class _PhononBlochPullback:
    """Mass-normalized bond incidence and the corresponding Bloch adjoints.

    For the orientation i <- j(R), L_e = exp(i q R) δ_j / √m_j - δ_i / √m_i.
    The edge energy curvature uses L† H L. Differentiating a neighbor
    feature also contributes a *conjugate* phase to the mixed curvature.
    The two endpoint terms cancel exactly for Γ translations, including
    self-images. No rounded wave vector or finite difference enters here.
    """

    def __init__(self, a, b, offsets, q, masses, like, xp, *, transfer=True, record=False):
        self.record = record
        n = len(masses)
        turns = q @ offsets.T
        trim = 2.0 * turns == np.rint(2.0 * turns)
        angle = 2.0 * np.pi * turns
        phase = np.cos(angle)
        self.real = bool(trim.all())
        if not self.real:
            phase = phase + 1j * np.where(trim, 0.0, np.sin(angle))
        ends = np.eye(n)
        loc = ends / np.sqrt(masses)[:, None]
        L = (phase[:, :, None] * loc[b] - loc[a]).transpose(0, 2, 1)

        def pack(t):
            x = t.reshape(-1, len(a))
            return _barray(x if self.real else np.concatenate((x.real, x.imag)), like, xp)

        self.incoming = pack(ends[a].T[None, :, None, :] * L[:, None, :, :])
        self.hessian = pack(L.conj()[:, :, None, :] * L[:, None, :, :])
        if transfer:
            self.mixed = pack(ends[b].T[None, :, None, :] * phase.conj()[:, None, None, :] * L[:, None, :, :])
            self.hopping = pack((ends[a].T[:, None, :] * ends[b].T[None, :, :])[None] * phase[:, None, None, :])
        self.size, self.n, self.xp = len(q), n, xp
        self.lanes = len(q) if self.real else 2 * len(q)

    def multiply(self, a, b, conjugate=False):
        if self.real:
            return a @ b
        q = self.size
        x, y = a[:q], a[q:]
        u, v = b[:q], b[q:]
        if conjugate:
            y = -y
        return _bcat((x @ u - y @ v, x @ v + y @ u), 0, self.xp)

    def dagger(self, a):
        b = _bt(a, self.xp)
        return b if self.real else _bcat((b[: self.size], -b[self.size :]), 0, self.xp)

    def columns(self, v, basis):
        # (3, E, features) -> (lanes, N, features, 3N)
        lanes, n, c = self.lanes, self.n, v.shape[2]
        x = basis @ _phonon_permute(v, self.xp, 1, 2, 0).reshape(v.shape[1], -1)
        return _phonon_permute(x.reshape(lanes, n, n, c, 3), self.xp, 0, 1, 3, 2, 4).reshape(lanes, n, c, 3 * n)

    def bonds(self, hess):
        lanes, n = self.lanes, self.n
        y = self.hessian @ _phonon_permute(hess, self.xp, 1, 0, 2).reshape(-1, 9)
        return _phonon_permute(y.reshape(lanes, n, n, 3, 3), self.xp, 0, 1, 3, 2, 4).reshape(lanes, 3 * n, 3 * n)

    def site(self, fun, z, weight, tangent):
        # One differentiated pullback gives both J dz and H(weight.F) dz.
        lanes, n, xp = self.lanes, self.n, self.xp
        direction = _phonon_permute(tangent, xp, 0, 3, 1, 2).reshape(lanes * 3 * n, n, -1)
        hv, jv = _phonon_local_jet(fun, [z], weight, direction, xp, self.record)
        block = self.multiply(hv.reshape(lanes, 3 * n, -1), tangent.reshape(lanes, -1, 3 * n), True)
        return block, _phonon_permute(jv.reshape(lanes, 3 * n, n, -1), xp, 0, 2, 3, 1)

    def auxiliary(self, x, src, edge, site, w):
        z = _bscatter(edge(x), src, self.n, self.xp)
        (bar,) = _phonon_pull(site, [z], w, self.xp, self.record)
        he, ge = _phonon_local_jet(edge, [x], bar[src], _phonon_bond_seeds(x, self.xp), self.xp, self.record)
        block, dy = self.site(site, z, w, self.columns(ge, self.incoming))
        return self.bonds(he) + block, dy

    def finish(self, dyn):
        total = 0.5 * (dyn + self.dagger(dyn))
        return _bstack(
            [total[: self.size], self.xp.zeros_like(total) if self.real else total[self.size :]], -1, self.xp
        )


def _phonon_bond_seeds(x, xp):
    return _barray(np.broadcast_to(np.eye(3)[:, None, :], (3, len(x), 3)).copy(), x, xp)


def _phonon_variable(value, record):
    # Differentiate a local partial at an independent input slot. The view
    # still carries both the primal and the adjoint dependence on the PES
    # weights when replaying that local map for the parameter gradient.
    return (value.view_as(value) if record else value.detach()).requires_grad_(True)


def _phonon_pull(fun, args, w, xp, record):
    if xp is torch:
        with torch.enable_grad():
            x = [_phonon_variable(a, record) for a in args]
            return torch.autograd.grad(fun(*x), x, w, create_graph=record)
    return mx.vjp(fun, args, [w])[1]


def _phonon_local_jet(fun, args, w, seeds, xp, record):
    """Partial derivatives at a single site or bond, batched over all sites.

    The first argument is the variable being probed. Differentiation
    with respect to the cotangent itself returns the forward tangent.
    Only the short replay inside a parameter VJP retains this local graph.
    The forward and the frozen response path never retain a weight tape.
    """
    if xp is torch:
        with torch.enable_grad():
            x = [_phonon_variable(a, record) for a in args]
            w = _phonon_variable(w, record)
            g = torch.autograd.grad(fun(*x), x[0], w, create_graph=True)[0]

        def columns(v):
            return torch.autograd.grad(g, x + [w], v, is_grads_batched=True, retain_graph=True, create_graph=record)
    else:

        def pull(*primals):
            return mx.vjp(fun, list(primals[:-1]), [primals[-1]])[1][0]

        columns = _mlx_curvature_map(lambda v: tuple(mx.vjp(pull, args + [w], [v])[1]))
    tile = max(3, (1 << 19) // (seeds.shape[1] * seeds.shape[2]))
    if len(seeds) <= tile:
        return columns(seeds)
    parts = []
    for j in range(0, len(seeds), tile):
        cols = columns(seeds[j : j + tile])
        if xp is not torch and not record:
            mx.eval(*cols)
        parts.append(cols)
    return tuple(_bcat(rows, 0, xp) for rows in zip(*parts))


def _phonon_irreps(z, l3):
    widths = (1, 3, 3, 5, 7) if l3 else (1, 3, 3, 5)
    if torch.is_tensor(z):
        parts = torch.split(z, widths, -1)
    else:
        parts = mx.split(z, [1, 4, 7, 12] if l3 else [1, 4, 7], axis=-1)
    return (parts[0][..., 0], *parts[1:4], parts[4] if l3 else z[:, :, :7] * 0.0)


def _phonon_film(e, k, nodes, condition):
    # Apply to the site *before* the next message, including the embedding.
    xp = e.xp
    core = e.model.ground.core
    if xp is torch:
        values = core.film_layers[k](condition)
        activity = getattr(e.g, "film_activity", None)
        if activity is not None:
            values = values * activity[: e.n].reshape(-1, 1)
        g, b, t = torch.chunk(values, 3, -1)
        b = _smooth_scalar_bound(b, max_abs=5.0)
    else:
        name = e.ctx.spec.ground.prefix + f".film_layers.{k}"
        values = _mlx_linear(e.ctx.P, name, condition)
        if e.ctx.X.film_activity is not None:
            values = values * e.ctx.X.film_activity[: e.n]
        g, b, t = mx.split(values, 3, axis=-1)
        b = _mlx_smooth_scalar_bound(b, max_abs=5.0)
    s = nodes[0] * (1.0 + 0.25 * xp.tanh(g)) + b
    gate = (1.0 + 0.25 * xp.tanh(t))[..., None]
    return (s, *(v * gate for v in nodes[1 : 5 if core.use_l3 else 4]))


def _phonon_pack(nodes, condition, l3, xp):
    y = _bcat((nodes[0][:, :, None], *nodes[1 : 5 if l3 else 4]), -1, xp).reshape(len(nodes[0]), -1)
    return y if condition is None else _bcat((y, condition), 1, xp)


def _phonon_site(e, k, z):
    core, xp = e.model.ground.core, e.xp
    h, n = core.hidden, e.n
    d = 19 if core.use_l3 else 12
    if k == len(core.layers):
        if xp is torch:
            return e.model.ground.energy_head(z)[:, :1]
        return _mlx_mlp(e.ctx.P, "ground.energy_head", z)[:, :1]
    layer = core.layers[k]
    last = k + 1 == len(core.layers)
    width = h if last else h * d
    film = e.spin and core.enable_film
    if xp is torch:
        st, ag, mass = torch.split(z, [h * d + 4 * film, width, 1], -1)
    else:
        st, ag, mass = mx.split(z, [h * d + 4 * film, z.shape[-1] - 1], axis=-1)
    if layer.smooth_neighbors:
        denom = xp.sqrt(1.0 + mass * mass)
    else:
        denom = mass.clamp_min(1.0) if xp is torch else mx.maximum(mass, 1.0)
    nodes = _phonon_irreps(st[:, : h * d].reshape(n, h, d) if film else st.reshape(n, h, d), core.use_l3)
    if last:
        # Only the scalar gate can reach the energy. Its input still
        # includes every local tensor norm, with its full second derivative.
        scal = nodes[0]
        update = _bcat([scal, ag / denom] + [xp.sum(a * a, -1) for a in nodes[1 : 5 if core.use_l3 else 4]], 1, xp)
        if xp is torch:
            return layer.norm(scal + layer.update(update)[:, :h])
        pref = e.ctx.spec.ground.prefix + f".layers.{k}"
        return _mlx_layer_norm(e.ctx.P, pref + ".norm", scal + _mlx_mlp(e.ctx.P, pref + ".update", update)[:, :h])
    pair = nodes + _phonon_irreps((ag / denom).reshape(n, h, d), core.use_l3)
    if xp is torch:
        values = layer.update_sites(*pair)
    else:
        values = _mlx_o3_update_sites(e.ctx.P, e.ctx.spec.ground.prefix + f".layers.{k}", core.use_l3, *pair)
    condition = st[:, h * d :] if film else None
    if film:
        values = _phonon_film(e, k + 1, values, condition)
    return _phonon_pack(values, condition, core.use_l3, xp)


def _phonon_message(e, k, x, neighbours=None):
    """Factor the parity-aware filter into the same 12 or 18 channelwise maps.

    All radial and angular operations act on the three bond coordinates.
    For fixed coordinates the map on the neighbor irreps is exactly linear.
    The empty-neighbor call returns its coefficients for the Bloch tangent.
    """
    xp, core = e.xp, e.model.ground.core
    layer = core.layers[k]
    l3, h = core.use_l3, core.hidden
    d = 19 if l3 else 12
    ne = len(x)
    if xp is torch:
        r = _torch_bond_norm(x).clamp_min(1.0e-12)
        c = core.cutoff(r)
        w = layer.filter(core.rbf(r))
        basis, b3 = layer.st_basis, layer.st3_basis
    else:
        spec = e.ctx.spec.ground
        r = mx.sqrt(_mlx_clamp(mx.sum(x * x, axis=-1), lo=1.e-24))
        c = _c2_cutoff_unit(mx.clip(r / spec.r_max, 0.0, 1.0))
        rbf = _mlx_radial_basis(e.ctx.P, spec.prefix + ".rbf", spec.rbf_kind, r, spec.r_max)
        w = _mlx_mlp(e.ctx.P, spec.prefix + f".layers.{k}.filter", rbf)
        basis, b3 = e.ctx.st_basis, e.ctx.st3_basis
    last = k + 1 == len(core.layers)
    filt = w * c[:, None]
    w = torch.chunk(filt, 18 if l3 else 12, dim=1) if xp is torch else mx.split(filt, 18 if l3 else 12, axis=1)
    u = _bond_axis(x,r+1.e-12,xp)
    bu = (u @ _bt(basis.reshape(15, 3), xp)).reshape(-1, 5, 3)
    uu = bu @ u[:, :, None]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    zz = xp.zeros_like(ux)
    cross = _bstack([zz, uz, -uy, -uz, zz, ux, uy, -ux, zz], -1, xp).reshape(ne, 3, 3)
    ops = [(0, 0, None), (0, 1, u[:, None, :]), (0, 3, _bt(uu, xp))]
    if l3:
        b3u = (u @ _bt(b3.reshape(63, 3), xp)).reshape(ne, 21, 3)
        b3uu = (b3u @ u[:, :, None]).reshape(ne, 7, 3)
        uuu = b3uu @ u[:, :, None]
        cmk = b3u.reshape(ne, 7, 9) @ _bt(basis.reshape(5, 9), xp)
        ops.append((0, 4, _bt(uuu, xp)))
    ops.extend(((1, 1, None), (1, 0, u[:, :, None]), (1, 3, _bt(bu, xp)), (1, 2, cross)))
    if l3:
        ops.append((1, 4, _bt(b3uu, xp)))
    ops.extend(((2, 2, None), (2, 1, cross), (3, 3, None), (3, 0, uu), (3, 1, bu)))
    if l3:
        ops.extend(((3, 4, _bt(cmk, xp)), (4, 4, None), (4, 0, uuu), (4, 3, cmk)))
    widths = (1, 3, 3, 5, 7) if l3 else (1, 3, 3, 5)
    widths_out = widths[:1] if last else widths
    if neighbours is None:
        return w, ops, widths, widths_out
    y = neighbours.reshape(ne, h, d)
    src = _phonon_irreps(y, l3)
    src = (src[0][:, :, None],) + src[1:]
    out = [None] * len(widths_out)
    for m, (a, b, t) in enumerate(ops):
        if last and a:
            break
        if k == 0 and b:
            continue
        part = src[b] if t is None else (src[b] @ _bt(t, xp))
        term = w[m][..., None] * part
        out[a] = term if out[a] is None else out[a] + term
    if not k and not last:
        out[2] = xp.zeros_like(out[1])
    cnt = c if layer.smooth_neighbors else xp.ones_like(c)
    return _bcat((_bcat(out, -1, xp).reshape(ne, -1), cnt[:, None]), 1, xp)


def _phonon_transfer(bloch, coeff, tangent):
    """Propagate δy through Σ_R exp(iqR) A_e without replicating the edge tape."""
    weights, ops, widths, outputs = coeff
    n, lanes, xp = bloch.n, bloch.lanes, bloch.xp
    edges, h = weights[0].shape
    d, od = sum(widths), sum(outputs)
    block = max(1, (1 << 22) // (max(edges, lanes * n * n) * d * od))
    y = _phonon_permute(tangent.reshape(lanes, n, h, d, 3 * n), xp, 0, 2, 1, 3, 4).reshape(lanes, h, n * d, 3 * n)
    result = []
    for start in range(0, h, block):
        step = min(block, h - start)
        region = slice(start, start + step)
        angular = {}
        for w, (a, b, t) in zip(weights, ops):
            if a >= len(outputs):
                break
            if t is None:
                t = _barray(np.eye(widths[a]), w, xp)[None]
            angular[a, b] = w[:, region, None, None] * t[:, None]
        rows = []
        for a, r in enumerate(outputs):
            parts = [
                angular[a, b] if (a, b) in angular else _phonon_zeros((edges, step, r, c), y, xp)
                for b, c in enumerate(widths)
            ]
            rows.append(_bcat(parts, 3, xp))
        linear = _bcat(rows, 2, xp).reshape(edges, -1)
        transfer = (bloch.hopping @ linear).reshape(lanes, n, n, step, od, d)
        matrix = _phonon_permute(transfer, xp, 0, 3, 1, 4, 2, 5).reshape(lanes, step, n * od, n * d)
        result.append(bloch.multiply(matrix, y[:, region]))
        if step < h and xp is not torch and not bloch.record:
            mx.eval(result[-1])
        del angular, parts, rows, linear, transfer, matrix
    response = result[0] if len(result) == 1 else _bcat(result, 1, xp)
    return _phonon_permute(response.reshape(lanes, h, n, od, 3 * n), xp, 0, 2, 1, 3, 4).reshape(
        lanes, n, h * od, 3 * n
    )
