

def _phonon_embedding(e):
    core, g, n = e.model.ground.core, e.g, e.n
    if e.xp is not torch:
        return _mlx_core_embedding(e.ctx, e.ctx.spec.ground)[:n]
    if core.element_encoder is not None:
        z = getattr(g, "atomic_numbers", None)
        if z is None:
            z = getattr(g, "z", None)
        if z is None:
            types = getattr(g, "atom_types", None)
            types = types if types is not None else torch.argmax(g.node_attrs, dim=-1)
            z = core.type_zs[types.reshape(-1).long().clamp(0, core.type_zs.numel() - 1)]
        return core.element_encoder(z[:n].reshape(-1).long())
    if getattr(g, "atom_types", None) is not None:
        return core.embed.weight.T[g.atom_types[:n].reshape(-1).long()]
    return core.embed(g.node_attrs[:n].to(e.base))


def _phonon_spin_maps(e, embedding, i, j):
    """Initial site conditioning. Its cutoff-weighted spin correlation varies with positions."""
    core, xp = e.model.ground.core, e.xp
    spins = e.g.spins[: e.n] if xp is torch else e.ctx.X.spins[: e.n]
    pair = xp.sum(spins[i] * spins[j], -1)
    bound = _smooth_scalar_bound if xp is torch else _mlx_smooth_scalar_bound
    norm = bound(xp.sum(spins * spins, -1), max_abs=4.0)
    zero = xp.zeros_like(norm)
    nodes = _phonon_irreps(embedding, core.use_l3)

    def edge(x):
        if core.smooth_neighbors:
            if xp is torch:
                c = core.cutoff(_torch_bond_norm(x))
            else:
                r = mx.sqrt(_mlx_clamp(mx.sum(x * x, axis=-1), lo=1.e-24))
                c = _c2_cutoff_unit(mx.clip(r / core.r_max, 0.0, 1.0))
        else:
            c = xp.ones_like(pair)
        return _bstack((pair * c, c), 1, xp)

    def site(agg):
        c = agg[:, 1]
        if core.smooth_neighbors:
            c = xp.sqrt(1.0 + c * c)
        else:
            c = c.clamp_min(1.0) if xp is torch else mx.maximum(c, 1.0)
        dot = bound(agg[:, 0] / c, max_abs=4.0)
        condition = _bstack((zero, zero, norm, dot), -1, xp)
        return _phonon_pack(_phonon_film(e, 0, nodes, condition), condition, core.use_l3, xp)

    return edge, site


def _phonon_moment_pullback(e, q, masses, record):
    """The optional wider moment shell has its own bonds and Bloch phases."""
    xp, ground, n = e.xp, e.model.ground, e.n
    index, offset = e.moment_primitive
    a, b = index.detach().cpu().numpy()
    lattice = offset.detach().cpu().numpy()
    pos = e.g.positions.detach()[:n]
    vec = pos[index[1]] - pos[index[0]] + offset.to(pos) @ e.g.cell.reshape(3, 3)
    x = vec if xp is torch else _barray(vec.cpu().numpy(), e.base, xp)
    src = _bindex(a, x, xp)
    species = e.g.atom_types[:n].reshape(-1)
    if xp is torch:
        coeff = ground.moment_coefficients[species.long()]
        edge_fn, site_fn = _moment_edge_torch, _moment_invariants_torch
    else:
        coeff = e.ctx.P["ground.moment_coefficients"][_bindex(species.cpu().numpy(), x, xp)]
        edge_fn, site_fn = _moment_edge_mlx, _moment_invariants_mlx

    def edge(x):
        return edge_fn(x, ground.moment_cutoff).reshape(len(a), -1)

    def site(z):
        return xp.sum(site_fn(z.reshape(n, _MOMENT_RADIAL, 9)) * coeff, 1)[:, None]

    bloch = _PhononBlochPullback(a, b, lattice, q, masses, x, xp, transfer=False, record=record)
    return bloch.auxiliary(x, src, edge, site, xp.ones_like(coeff[:, :1]))[0]


def _phonon_primitive_tape(e, *, record=False):
    """Forward features and zero-momentum energy cotangents, once for all q."""
    core, n, xp, graph = e.model.ground.core, e.n, e.xp, e.local.graph
    h, d, nl = core.hidden, 19 if core.use_l3 else 12, len(core.layers)
    film = core.enable_film and e.spin
    width = h * d + 4 * film
    edges = e.g.edge_index[:, graph.center_edge_mask]
    offsets = graph.center_edge_R_e.detach().cpu().numpy()
    a, b = graph.node_prim_idx[edges].detach().cpu().numpy()
    i, j = _bindex(a, e.base, xp), _bindex(b, e.base, xp)
    pos = e.g.positions.detach()
    vec = pos[edges[1]] + e.g.shifts[graph.center_edge_mask] - pos[edges[0]]
    x = vec if xp is torch else _barray(vec.cpu().numpy(), e.base, xp)
    emb = _phonon_embedding(e)
    embedding = _bcat((emb[:, :, None], _phonon_zeros((n, h, d - 1), emb, xp)), -1, xp)
    spin = None
    if film:
        spin = _phonon_spin_maps(e, embedding, i, j)
        y = spin[1](_bscatter(spin[0](x), i, n, xp))
    else:
        y = embedding.reshape(n, h * d)
    states = []
    for k in range(nl):
        neighbor = y[j, : h * d]
        ag = _bscatter(_phonon_message(e, k, x, neighbor), i, n, xp)
        z = _bcat([y, ag], 1, xp)
        y = _phonon_site(e, k, z)
        states.append((neighbor, z))
    states.append((None, y))
    w = xp.ones_like(y[:, :1])
    layers = []
    for k in range(nl, -1, -1):
        neighbor, z = states[k]
        (bar,) = _phonon_pull(functools.partial(_phonon_site, e, k), [z], w, xp, record)
        alpha = None if k == nl else bar[i, width:]
        layers.append((z, w, neighbor, alpha))
        w = bar[:, :width]
        # At layer zero the chemical embedding is constant, but the
        # spin-conditioned scalar already varies with bond length.
        if k < nl and (k or film and core.smooth_neighbors):
            (inc,) = _phonon_pull(functools.partial(_phonon_message, e, k, x), [neighbor], alpha, xp, record)
            if film:
                inc = _bcat((inc, xp.zeros_like(inc[:, :4])), 1, xp)
            w = w + _bscatter(inc, j, n, xp)
    if xp is not torch and not record:
        mx.async_eval(w, *(v for layer in layers for v in layer if v is not None))
    return (a, b, offsets), x, i, spin, w, layers[::-1]


def _phonon_primitive_tile(e, q, masses, tape, shared, *, record=False):
    """Accumulate the second variation of every nested energy map once.

    For y'=F(y,Σ_e m_e) with m_e=A_e(r_e)y_j, each site's contribution is
    dz† Hess(λ · F) dz. Each bond adds L† Hess_r(α · m) L plus the mixed
    derivative with δy_j and its adjoint. Its pure y_j curvature vanishes.
    Only the site tangents carry the 3N displacement index. The local
    Cartesian derivatives of *all* bonds need just three seeds.
    """
    geometry, x, src, spin, w0, layers = tape
    xp, n, core = e.xp, e.n, e.model.ground.core
    hd = core.hidden * (19 if core.use_l3 else 12)
    bloch = _PhononBlochPullback(*geometry, q, masses, x, xp, record=record)
    count = bloch.lanes
    if spin is not None and core.smooth_neighbors:
        dyn, dy = bloch.auxiliary(x, src, *spin, w0)
    else:
        dyn = _phonon_zeros((count, 3 * n, 3 * n), x, xp)
        dy = _phonon_zeros((count, n, hd + 4 * (spin is not None), 3 * n), x, xp)
    if e.moment_primitive is not None:
        dyn = dyn + _phonon_moment_pullback(e, q, masses, record)
    seeds = _phonon_bond_seeds(x, xp)
    for k, (z, w, neighbor, alpha) in enumerate(layers):
        if neighbor is None:
            dz = dy
        else:
            if shared is not None and k in shared:
                he, ke, ge, coeff = shared[k]
            else:
                he, ke, ge = _phonon_local_jet(
                    functools.partial(_phonon_message, e, k), [x, neighbor], alpha, seeds, xp, record
                )
                coeff = _phonon_message(e, k, x) if k or spin is not None and core.smooth_neighbors else None
                if shared is not None:
                    shared[k] = he, ke, ge, coeff
            dyn = dyn + bloch.bonds(he)
            db = bloch.columns(ge, bloch.incoming)
            if coeff is not None:
                tangent = dy[:, :, :hd, :]
                left = _bt(tangent.reshape(count, n * hd, 3 * n), xp)
                right = bloch.columns(ke, bloch.mixed).reshape(count, n * hd, 3 * n)
                mixed = bloch.multiply(left, right, True)
                dyn = dyn + mixed + bloch.dagger(mixed)
                change = _phonon_transfer(bloch, coeff, tangent)
                db = db + _bcat((change, xp.zeros_like(db[:, :, -1:, :])), 2, xp)
                del left, right, mixed, change, tangent
            dz = _bcat((dy, db), 2, xp)
            del db, he, ke, ge, coeff
        block, dy = bloch.site(functools.partial(_phonon_site, e, k), z, w, dz)
        dyn = dyn + block
        del dz
        if xp is not torch and not record:
            # Queue useful FP64 work while the host builds the next layer.
            # The q tile is still fenced before its work arrays are released.
            mx.async_eval(dyn, dy)
    return bloch.finish(dyn)


@_exact_precision_scope
@torch.no_grad()
def _phonon_primitive_mesh(engine, q, masses, tile):
    engine._check_q(q)
    tape = _phonon_primitive_tape(engine)
    shared = {} if tile < len(q) else None
    chunks = []
    for start in range(0, len(q), tile):
        block = _phonon_primitive_tile(engine, q[start : start + tile], masses, tape, shared)
        if engine.xp is not torch:
            mx.eval(block)
        chunks.append(block)
    return chunks[0] if len(chunks) == 1 else _bcat(chunks, 0, engine.xp)


def _mlx_track_leaf(x, index, touched):
    """Record graph reachability at VJP construction, without reading the device.

    mx.grad fills unused slots with zeros. An unused weight must instead
    reach AdamW as None. In particular a minibatch missing a property must
    not decay that head or spend its momentum. A connected, numerically
    zero cotangent remains a real gradient. Each trace owns its own set.
    """
    @mx.custom_function
    def identity(value):
        return value

    @identity.vjp
    def reach(primals, bar, result):
        touched.add(index)
        return bar

    return identity(x)


def _mlx_optional_grad(fn, values):
    touched = set()
    def tracked(leaves):
        return fn([_mlx_track_leaf(x, i, touched) for i, x in enumerate(leaves)])
    values_out = mx.grad(tracked)(values)
    return [g if i in touched else None for i, g in enumerate(values_out)]


def _mlx_sum_partials(total, partial):
    if total is None:
        return partial
    if len(total) != len(partial):
        raise RuntimeError("Inconsistent MLX parameter sets across adjoint jobs")
    return [b if a is None else a if b is None else a+b for a, b in zip(total, partial)]


def _phonon_primitive_adjoint(engine, points, masses, cotangent, params, tile, names=None):
    """Exact mixed PES derivative. A single Bloch pullback serves all modes of a tile.

    Keep neither the 3N independent derivative graphs nor a full q mesh
    across optimizer steps. Rebuild site and bond derivatives from the
    current weights, including the variation of their energy adjoints.
    """
    engine._check_q(points)
    bars = cotangent.reshape(len(points), 3 * engine.n, 3 * engine.n, 2)
    total = [None] * len(params)
    for start in range(0, len(points), tile):
        qs, bar = points[start : start + tile], bars[start : start + tile]

        def objective(work):
            tape = _phonon_primitive_tape(work, record=True)
            blocks = _phonon_primitive_tile(work, qs, masses, tape, None, record=True)
            return work.xp.sum(blocks * bar)

        if engine.xp is torch:
            energy = objective(engine)
            if not energy.requires_grad:
                continue
            partial = torch.autograd.grad(energy, params, allow_unused=True)
            del energy
        else:
            def replay(values):
                work = copy.copy(engine)
                work.ctx = replace(engine.ctx, P={**engine.ctx.P, **dict(zip(names, values))})
                return objective(work)
            partial = _mlx_optional_grad(replay, params)
        for j, p in enumerate(partial):
            if p is not None:
                total[j] = p if total[j] is None else total[j] + p
        if engine.xp is not torch:
            mx.eval([x for x in total if x is not None])
    return total


def _phonon_parameters(engine):
    # D4 depends on the QEq charges as well as the coordinates.
    for key, value in engine.model.named_parameters():
        if value.requires_grad and (key.startswith("ground.") or
                                    (engine.molecular_d4 and key.startswith("response."))):
            yield key, value


class _PhononMatrixAdjoint(torch.autograd.Function):
    """Checkpoint the mixed Hessian adjoint, never the whole 3N-column tape."""
    @staticmethod
    def forward(ctx, engine, q, masses, *weights):
        ctx.saved_engine, ctx.point, ctx.masses = engine, q, masses
        ctx.save_for_backward(*weights)
        points = np.asarray(q, dtype=np.float64).reshape(-1, 3)
        tile = _phonon_jet_tile(engine, points)
        if tile:
            matrix = _phonon_primitive_mesh(engine, points, masses, tile)
            if np.ndim(q) == 1:
                if engine.xp is torch:
                    return matrix[0]
                with MLXEngine._Scope(mx.cpu):
                    return torch.from_numpy(np.array(matrix[0], copy=True))
        else:
            matrix = _epc_dynamical_matrix(engine, q, masses)
        if engine.xp is not torch:
            with MLXEngine._Scope(mx.cpu):
                return torch.from_numpy(np.array(matrix, copy=True))
        return matrix

    @staticmethod
    @torch.enable_grad()
    def backward(ctx, cotangent):
        weights = ctx.saved_tensors
        engine = ctx.saved_engine
        if engine.xp is not torch:
            # Base-only probes do not have an EPC tape. Use the same native
            # adjoint as the coupled MLX phonon/electronic calculation.
            with MLXEngine._Scope(mx.cpu):
                names = [k for k, _ in _phonon_parameters(engine)]
                grad = _mlx_phonon_adjoint(engine, ctx.point, ctx.masses,
                                           _mlx_to_mx(cotangent.contiguous(), mx.float64), names)
                return (None, None, None, *(torch.from_numpy(np.array(grad[k], copy=True)).to(w)
                                            if k in grad else None for k, w in zip(names, weights)))
        points = np.asarray(ctx.point, dtype=np.float64).reshape(-1, 3)
        tile = _phonon_jet_tile(engine, points, adjoint=True)
        if tile:
            total = _phonon_primitive_adjoint(engine, points, ctx.masses, cotangent, weights, tile)
            return None, None, None, *total
        total = [None]*len(weights)
        grad = cotangent if engine.probes is not None else .5*(cotangent+_bdagger(cotangent, torch))
        for start, end in _dynamical_ranges(ctx.saved_engine):
            col = _dynamical_columns(ctx.saved_engine, ctx.point, ctx.masses, start, end, create_graph=True)
            if col.requires_grad:
                partial = torch.autograd.grad(col, weights, grad[..., start:end, :], allow_unused=True)
                for j, p in enumerate(partial):
                    if p is not None:
                        total[j] = p if total[j] is None else total[j]+p
        return None, None, None, *total


@_exact_precision_scope
def _mlx_phonon_adjoint(engine, q, masses, cotangent, trainable):
    """Native third mixed derivative with FP64 block summation."""
    names = [k for k, _ in _phonon_parameters(engine) if k in trainable and k in engine.ctx.P]
    if not names:
        return {}
    grad = cotangent if engine.probes is not None else .5*(cotangent+_bdagger(cotangent, mx))
    values = [engine.ctx.P[k] for k in names]
    points = np.asarray(q, dtype=np.float64).reshape(-1, 3)
    tile = _phonon_jet_tile(engine, points, adjoint=True)
    if tile:
        total = _phonon_primitive_adjoint(engine, points, masses, cotangent, values, tile, names)
        return {k: v for k, v in zip(names, total) if v is not None}
    total = None
    for start, end in _dynamical_ranges(engine):
        def objective(params):
            work = copy.copy(engine)
            work.ctx = replace(engine.ctx, P={**engine.ctx.P, **dict(zip(names, params))})
            col = _dynamical_columns(work, q, masses, start, end)
            return mx.sum(col*grad[..., start:end, :])
        partial = _mlx_optional_grad(objective, values)
        total = _mlx_sum_partials(total, partial)
        mx.eval([x for x in total if x is not None])
    return {k: v for k, v in zip(names, total) if v is not None}


def _mesh_weights(value, count, name):
    if value is None:
        return None
    w = np.asarray(value, dtype=np.float64)
    if w.shape != (count,) or not np.isfinite(w).all() or np.any(w < 0.) or not 0. < w.sum() < math.inf:
        raise ValueError(f"{name} requires one finite nonnegative weight per point and a positive sum")
    return w/w.sum()


def _phonon_site_masses(model, batch, g, nodes, host=None):
    n = nodes.stop-nodes.start
    # Match the DFPT mass convention in D(q) and in the zero-point
    # amplitude. An element's average mass can differ from the isotope.
    local_mass = _epc_arrays(batch, "masses_amu", g, 1)
    mass = getattr(batch, "masses", None)
    if local_mass is not None:
        masses = np.asarray(local_mass, np.float64).reshape(-1)
    elif host is not None and "site_masses" in host:
        masses = host["site_masses"][nodes]
    elif mass is None:
        try:
            from ase.data import atomic_masses
        except ImportError as exc:
            raise ValueError("Provide masses in amu or install ASE for the isotope table") from exc
        z = _batch_atomic_numbers(batch, torch.as_tensor(model.z_table_zs, device=batch.positions.device))
        if host is not None:
            host["site_masses"] = atomic_masses[_mlx_numpy_of(z)]
            masses = host["site_masses"][nodes]
        else:
            masses = atomic_masses[_mlx_numpy_of(z[nodes])]
    else:
        all_mass = _mlx_numpy_of(mass).reshape(-1)
        if host is not None:
            host["site_masses"] = all_mass
        masses = all_mass[nodes]
    if len(masses) != n or np.any(masses <= 0.) or not np.isfinite(masses).all():
        raise ValueError("One finite positive atomic mass in amu is required per site")
    return np.asarray(masses, dtype=np.float64)


def _epc_metric_tensor(value):
    """Cartesian exponent A of exp(-Q.T A Q), in angstrom squared."""
    a = np.asarray(value, float)
    if a.shape != (3, 3) or not np.isfinite(a).all() or not np.allclose(a, a.T, rtol=1.e-8, atol=1.e-10):
        raise ValueError("epc_range_tensor must be finite symmetric 3x3 in angstrom^2")
    return .5*(a+a.T)


def _epc_range_parameters(cell, axes, ewald, metric):
    # Bound an anisotropic ellipsoid by a sphere in the actual periodic
    # subspace. A vacuum direction must have no effect on the range.
    if metric is not None:
        metric = _epc_metric_tensor(metric)
        if np.any(axes):
            frame = np.linalg.qr(cell[axes].T)[0]
            lower = np.linalg.eigvalsh(frame.T@metric@frame)[0]
            if lower <= 0.:
                raise ValueError("epc_range_tensor must be positive in every periodic direction")
            ewald = .25/lower
    return ewald, metric


def _require_dynamical_range(batch, graph, cfg, reference):
    """Match the split of the Hessian target to the actual long-range operator.

    The scalar ewald in configuration is only the fallback. A per-material
    tensor can override it. The reciprocal sphere alone does not identify
    an anisotropic screening kernel.
    """
    scalar = float(getattr(cfg, "epc_ewald", None) or .12)
    if not math.isfinite(scalar) or scalar <= 0.:
        raise ValueError("epc_ewald must be finite and positive")
    metric = _epc_arrays(batch, "epc_range_tensor", graph, 2)
    if metric is None and np.ndim(reference) == 0 and abs(reference-scalar) <= 1.e-8:
        return
    axes = batch.pbc.reshape(-1, 3)[graph].detach().cpu().numpy().astype(bool)
    if not axes.any():
        return
    cell = batch.cell.reshape(-1, 3, 3)[graph].detach().cpu().double().numpy()
    frame = np.linalg.qr(cell[axes].T)[0]
    def restricted(a):
        tensor = (.25/float(a))*np.eye(3) if np.ndim(a) == 0 else _epc_metric_tensor(a)
        return frame.T@tensor@frame
    observed = restricted(reference)
    active = restricted(scalar if metric is None else metric)
    if (np.linalg.eigvalsh(observed)[0] <= 0. or np.linalg.eigvalsh(active)[0] <= 0. or
            not np.allclose(observed, active, rtol=1.e-7, atol=1.e-9)):
        raise ValueError("Inconsistent epc_ewald or epc_range_tensor between model and short-range phonon reference")


# Frozen-PES memoization lives outside the module tree. A model copy, a
# checkpoint or an MLX precision view must not inherit a derivative tape.
_FROZEN_PHONON_CACHE = weakref.WeakKeyDictionary()
_FROZEN_PHONON_LOCK = threading.RLock()


def _phonon_cache_limit(value=None):
    if value is None:
        return _PHONON_CACHE_MIB
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) != int(value) or int(value) < 0:
        raise ValueError("phonon_cache_mib must be a nonnegative integer (0 disables reuse)")
    return int(value)


def _clear_phonon_cache(model):
    with _FROZEN_PHONON_LOCK:
        _FROZEN_PHONON_CACHE.pop(model, None)


def _phonon_cache_stats(model):
    with _FROZEN_PHONON_LOCK:
        cache = _FROZEN_PHONON_CACHE.get(model)
        return {} if cache is None else dict(entries=len(cache.data), bytes=cache.size+cache.gram_bytes,
                                              response_bytes=cache.gram_bytes, hits=cache.hits,
                                              misses=cache.misses, evicted=cache.evicted, limit=cache.limit)


class _FrozenDynamicalCache:
    """Bounded CPU LRU of short-range FP64 D(q), prior to adding polar fields.

    No labels, Born charges, dielectric tensors, frequencies or eigenvectors
    enter these entries. The latter four must be differentiated anew at every
    response step. Only immutable, evaluation-mode PES snapshots are eligible.
    """
    def __init__(self, signature, limit):
        self.signature, self.limit = signature, limit
        self.data = collections.OrderedDict()
        self.size = self.hits = self.misses = self.evicted = 0
        self.grams, self.gram_bytes = collections.OrderedDict(), 0

    def gram_for(self, key, stencil, point):
        with _FROZEN_PHONON_LOCK:
            value = self.grams.get(key)
            if value is not None:
                self.grams.move_to_end(key)
                return value
        value = stencil.gram(point)
        with _FROZEN_PHONON_LOCK:
            # Spend only spare memory. Never evict a costly PES Hessian for
            # a cheap geometric map. Neither response weights nor labels
            # enter the key or value.
            if key not in self.grams and self.size+value.nbytes+512 <= self.limit:
                self.grams[key] = value
                self.gram_bytes += value.nbytes+512
                self._trim_grams()
        return value

    def _trim_grams(self):
        while self.grams and self.size+self.gram_bytes > self.limit:
            self.gram_bytes -= self.grams.popitem(last=False)[1].nbytes+512

    @classmethod
    def for_batch(cls, model, backend):
        limit = _phonon_cache_limit(getattr(model, "phonon_cache_mib", None)) << 20
        ground = model.ground
        if not limit or any(m.training for m in ground.modules()) or any(p.requires_grad for p in ground.parameters()):
            _clear_phonon_cache(model)
            return None
        # Include storage identity as well as mutation counters. A dtype
        # round-trip or load_state_dict(assign=True) can reuse an address.
        tokens = []
        for name, p in itertools.chain(ground.named_parameters(), ground.named_buffers()):
            if torch.is_inference(p):
                return None  # no mutation counter
            tokens.append((name, p._version, p.data_ptr(), p.dtype, p.device, p.shape, p.stride(),
                           weakref.ref(p.untyped_storage())))
        core = ground.core
        signature = (backend, limit, id(core), id(ground.energy_head), core.r_max, ground.moment_cutoff,
                     getattr(core, "smooth_neighbors", False), repr(model.cfg),
                     model.spin_layer is not None and "spin_hamiltonian" in model.active_sockets, tokens)
        with _FROZEN_PHONON_LOCK:
            cache = _FROZEN_PHONON_CACHE.get(model)
            if cache is None or cache.signature != signature:
                cache = _FROZEN_PHONON_CACHE[model] = cls(signature, limit)
            return cache

    @staticmethod
    def geometry_keys(batch, plan):
        # Hash the unpadded local inputs directly. Re-collating every
        # spectrum, field and energy label just for a cache hit is costly
        # and can make response throughput depend on the label layout.
        # Transfer each tensor at most once per batch, never per graph.
        graphs = len(plan)
        node_count = len(batch.positions)
        edges = batch.edge_index.detach().cpu().numpy()
        boundaries = np.array([r.nodes.stop for r in plan], dtype=np.int64)
        owner = np.searchsorted(boundaries, edges[0], side="right")
        if len(edges[0]) and (owner.max() >= graphs or not np.array_equal(
                owner, np.searchsorted(boundaries, edges[1], side="right"))):
            raise ValueError("PES edge outside the graph in the phonon batch")
        ordered = np.all(owner[:-1] <= owner[1:])
        limits = np.searchsorted(owner, np.arange(graphs+1)) if ordered else None
        arrays = {}
        for name in ("positions", "cell", "pbc", "shifts", "unit_shifts", "atom_types", "atomic_numbers",
                     "z", "node_attrs", "spins", "reference_spins", "film_activity"):
            value = getattr(batch, name, None)
            if torch.is_tensor(value):
                arrays[name] = value.detach().contiguous().cpu().numpy()
        keys = []
        for g, row in enumerate(plan):
            def feed(name, a):
                h.update(repr((name, a.dtype.str, a.shape)).encode())
                h.update(np.ascontiguousarray(a))
            h = hashlib.blake2b(digest_size=32)
            ix = slice(limits[g], limits[g+1]) if ordered else np.flatnonzero(owner == g)
            feed("edge_index", edges[:, ix]-row.nodes.start)
            for name, data in arrays.items():
                if name in ("cell", "pbc"):
                    data = data.reshape(graphs, -1)[g]
                elif name in ("shifts", "unit_shifts"):
                    data = data[ix]
                elif data.ndim and len(data) == node_count:
                    data = data[row.nodes]
                elif data.ndim and len(data) == graphs:
                    data = data[g:g+1]
                feed(name, data)
            keys.append(h.digest())
        return keys

    def lookup(self, ident, q, backend):
        keys = [(ident, point.tobytes()) for point in np.asarray(q, dtype=np.float64)]
        values, missing = [], []
        with _FROZEN_PHONON_LOCK:
            for j, key in enumerate(keys):
                value = self.data.get(key)
                values.append(value)
                if value is not None:
                    self.data.move_to_end(key)
                    self.hits += 1
                else:
                    missing.append(j)
                    self.misses += 1
        if backend == "mlx":
            with MLXEngine._Scope(mx.cpu):
                values = [mx.array(a, dtype=mx.float64) if a is not None else None for a in values]
        else:
            values = [torch.from_numpy(a) if a is not None else None for a in values]
        return keys, values, missing

    def insert(self, key, matrix, backend):
        # Copy only the value, never a view of a full mesh or its autograd history.
        if math.prod(matrix.shape)*8+512 > self.limit:
            return
        with MLXEngine._Scope(mx.cpu) if backend == "mlx" else torch.no_grad():
            value = np.array(_mlx_numpy_of(matrix), order="C", copy=True)
        if value.dtype != np.float64 or not np.isfinite(value).all():
            return
        with _FROZEN_PHONON_LOCK:
            if key in self.data:
                return
            self.data[key] = value
            self.size += value.nbytes+512  # allow for Python/LRU bookkeeping
            self._trim_grams()
            while self.size > self.limit:
                self.size -= self.data.popitem(last=False)[1].nbytes+512
                self.evicted += 1


def _short_phonon_engine(model, single, q, backend, precision_cache):
    # One Gamma or zone-boundary point also admits exact folding. For a
    # small, single-block cell without moments the ordinary TRIM path is
    # already cheap. Molecular D4 needs the evolving charge response.
    molecular = not bool(single.pbc.any())
    d4 = (molecular and len(single.positions) > 1 and model.d4 is not None
          and "d4_dispersion" in model.active_sockets)
    fold = not d4 and (len(q) > 1 or len(single.positions) > 4 or model.ground.moment_cutoff)
    group = (_phonon_translation_group(q, single.edge_index.shape[1], model.cfg.num_channels) if fold else None)
    return ExactADSupercellEngine(model, single, engine=backend, _precision_cache=precision_cache,
                                  _energy_only=True, _phonon_points=q, _phonon_group=group)


def _disjoint_force_graph(engines, ptr, backend):
    """Disjoint union of already lifted PES graphs, with no cross-cell bonds."""
    probe = copy.copy(engines[0])
    graphs = [t.g for t in engines]
    device = graphs[0].positions.device
    names = ("positions", "cell", "pbc", "shifts", "atom_types", "atomic_numbers", "z",
             "node_attrs", "spins", "reference_spins", "film_activity")
    inputs = {k: torch.cat([getattr(g, k).detach() for g in graphs])
              for k in names if all(torch.is_tensor(getattr(g, k, None)) for g in graphs)}
    indices = torch.cat([g.edge_index+int(p) for p, g in zip(ptr, graphs)], dim=1)
    groups = np.repeat(np.arange(len(graphs)), np.diff(ptr))
    probe.g = g = SimpleNamespace(**inputs, edge_index=indices, ptr=torch.as_tensor(ptr, device=device),
                                 batch=torch.as_tensor(groups, device=device), num_nodes=int(ptr[-1]),
                                 num_graphs=len(graphs), _curvature_probe=True)
    xp = probe.xp
    if xp is torch:
        probe.base = g.positions
        probe.zero = torch.zeros_like(g.positions, requires_grad=True)
    else:
        x = _mlx_build_inputs(g, backend=backend, dtype=mx.float64, field_scale=1., need_dense=False,
                              need_spin_pairs=False, torch_dtype=torch.float64)
        x.edge_seg = _MLXForwardSegments(x.src_np, x.n_atoms)
        probe.ctx = replace(probe.ctx, X=x)
        probe.zero, probe.base = mx.zeros_like(x.pos), x.pos
    # The moment graph can have its own radius and degree. Preserve the
    # translation of each physical edge even when its endpoints coincide.
    terms = [(i, t.moment) for i, t in enumerate(engines) if t.moment is not None]
    if terms:
        shift = _bcat([m[1] for i, m in terms for _ in engines[i].local.phonon_group[0]], 0, xp)
        ends = [_bcat([m[k]+int(ptr[i]) for i, m in terms], 0, xp) for k in (2, 3)]
        species = _bindex(_mlx_numpy_of(g.atom_types).reshape(-1), probe.zero, xp)
        probe.moment = (None, shift, *ends, species)
    return probe


@torch.enable_grad()
def _disjoint_frozen_hessians(engines, points, masses, backend):
    """Recover all independent Hessian blocks using the same 3N seeds.

    Each direction acts on one central coordinate per graph. Disconnected
    local energy graphs have zero off-block Hessians, so each output row
    belongs to exactly one input. The Fourier and mass maps remain local.
    """
    if not engines or any(t.local.phonon_group is None or t.molecular_d4 or not t.force_rows
                          or t.n != engines[0].n for t in engines):
        raise ValueError("Disjoint force blocks require equally sized independent translation quotients")
    ptr = np.r_[0, np.cumsum([len(t.zero) for t in engines])]
    probe = _disjoint_force_graph(engines, ptr, backend)
    xp, u = probe.xp, probe.zero
    width = 3*probe.n
    primitive = np.concatenate([i+np.arange(t.n) for i, t in zip(ptr, engines)])
    center = _bindex(primitive, u, xp)
    inv = [np.repeat(1./np.sqrt(a), 3) for a in masses]
    directions = np.concatenate([np.diag(v) for v in inv], axis=1)
    seed = _barray(directions.reshape(width, -1, 3), u, xp)
    if xp is torch:
        grad, = torch.autograd.grad(probe._read(u, energy=True), u, create_graph=True)
        y, = torch.autograd.grad(grad[center], u, seed, is_grads_batched=True)
    else:
        diff = mx.grad(lambda x: probe._read(x, energy=True))
        def central(x):
            return diff(x)[center]
        y = _mlx_curvature_map(lambda w: mx.vjp(central, [u], [w])[1][0])(seed)
    out = []
    for i, (t, q, v) in enumerate(zip(engines, points, inv)):
        block = y[:len(v), int(ptr[i]):int(ptr[i+1])]
        m = _fold_phonon_columns(block, t.local.phonon_group, q, v, xp)
        out.append(.5*(m+_bdagger(m, xp)))
    if xp is not torch:
        mx.eval(out)
    return out


def _fill_frozen_meshes(model, batch, plan, pending, backend, precision_cache):
    """Batch only cheap misses. Bound the lifted graph times the displacement width."""
    cache = precision_cache["short"]
    jobs = []
    cpu_jobs = []
    cpu_cost = 0
    cpu_lanes = min(4, torch.get_num_threads()) if backend == "torch" else 1
    def store(job, mesh):
        _, _, row, keys, missing = job
        for j, matrix in zip(missing, mesh):
            cache.insert(keys[j], matrix, backend)
            row.dynamical[j] = matrix
    def flush_cpu():
        if not cpu_jobs:
            return
        # Only frozen, read-only graphs share this worker team. Model views,
        # topology and the LRU belong to the caller. Work may finish out of
        # order but all entries are committed in their original order.
        def solve(job):
            e, points, r, _, _ = job
            return _phonon_primitive_mesh(e, points, r.masses, _phonon_jet_tile(e, points))
        matrices = _cpu_map_ordered(solve, cpu_jobs, cpu_lanes)
        for job, matrix in zip(cpu_jobs, matrices):
            store(job, matrix.unbind(0))
        cpu_jobs.clear()

    def finish():
        if not jobs:
            return
        if len(jobs) == 1:
            engine, q, row, _, _ = jobs[0]
            mesh, _ = _short_dynamical_mesh(model, None, q, row.masses, backend, False, precision_cache, engine)
            store(jobs[0], mesh)
        else:
            api = precision_cache["mlx_phonon_bundle"][0].backend if backend == "mlx" else None
            with MLXEngine._Scope(mx.cpu) if backend == "mlx" else nullcontext():
                meshes = _disjoint_frozen_hessians([j[0] for j in jobs], [j[1] for j in jobs],
                                                    [j[2].masses for j in jobs], api)
                for job, matrix in zip(jobs, meshes):
                    store(job, [matrix[j] for j in range(len(job[1]))])
        jobs.clear()
    used = 0
    # Equal primitive sizes avoid padding the largest Hessian into every
    # small graph. The work bound includes the lifted moment edge list.
    for g, row, keys, missing in sorted(pending, key=lambda item: len(item[1].masses)):
        q = row.q[missing]
        single = batch if len(plan) == 1 else _TGBatch.from_data_list([batch.get_example(g)])
        t = _short_phonon_engine(model, single, q, backend, precision_cache)
        edges = max(t.g.edge_index.shape[1], len(t.zero))
        extra = 0 if t.moment is None else t.moment[2].shape[0]*_MOMENT_RADIAL*9
        cost = 3*t.n*(edges*model.cfg.num_channels*max(1, len(model.ground.core.layers))+extra)
        tile = _phonon_jet_tile(t, q)
        if cpu_lanes > 1 and tile and t.zero.device.type == "cpu":
            finish()
            core = model.ground.core
            width = model.cfg.num_channels * (19 if core.use_l3 else 12)
            live = (width * (len(t.local.graph.center_edge_R_e) * len(core.layers) + 2 * tile * t.n**2)
                    + extra)
            if cpu_jobs and (cpu_cost + live > (1 << 22) or len(cpu_jobs) >= cpu_lanes):
                flush_cpu()
            cpu_cost = live + (cpu_cost if cpu_jobs else 0)
            cpu_jobs.append((t, q, row, keys, missing))
            continue
        flush_cpu()
        fuse = (t.local.phonon_group is not None and not t.molecular_d4 and not tile and
                3*t.n <= (12 if backend == "torch" else 48) and cost <= (1 << 19))
        if jobs and (not fuse or t.n != jobs[0][0].n or t.spin != jobs[0][0].spin or
                     used+cost > (1 << 19) or len(jobs) >= 12):
            finish()
        used = used + cost if jobs else cost
        jobs.append((t, q, row, keys, missing))
        if not fuse:
            finish()
    finish()
    flush_cpu()


def _short_dynamical_mesh(model, single, q, masses, backend, training, precision_cache, engine=None):
    if engine is None:
        engine = _short_phonon_engine(model, single, q, backend, precision_cache)
    params = [p for _, p in _phonon_parameters(engine)] if training else []
    use_adjoint = params and backend == "torch"
    tile = _phonon_jet_tile(engine, q)
    if engine.local.phonon_group is not None or (tile and (not use_adjoint or
                                                          _phonon_jet_tile(engine, q, adjoint=True))):
        if use_adjoint:
            mesh = _PhononMatrixAdjoint.apply(engine, q, masses, *params)
        elif tile:
            mesh = _phonon_primitive_mesh(engine, q, masses, tile)
        else:
            mesh = _epc_dynamical_matrix(engine, q, masses)
        with MLXEngine._Scope(mx.cpu) if backend == "mlx" else nullcontext():
            return [mesh[j] for j in range(len(q))], engine if params and not use_adjoint else None
    if params and backend == "torch":
        return [_PhononMatrixAdjoint.apply(engine, point, masses, *params) for point in q], None
    return [_epc_dynamical_matrix(engine, point, masses) for point in q], engine if params else None
