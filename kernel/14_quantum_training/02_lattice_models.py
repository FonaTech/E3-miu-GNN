

@torch.no_grad()
def _quantum_first_trial(model, records, cfg, pending, *, batch=None, band_trial=None):
    """One bounded optimizer trial for a spectrally flat, unsupervised origin.

    At H=0 the invariant derivative of a *splitting* is identically zero.
    Likewise |g|^2 has zero derivative at g=0 in a nonpolar material. Use
    the first labelled optimizer step to pick a one-sided search direction
    in reduced matrix-element space. No change on construction, evaluation,
    hot load, masked rows, frozen heads or continuation with learned weights.
    """
    moved = []
    for key, targets, weight in (
            ("band_hamiltonian", ("band_gap_ev", "band_direct_gap_ev", "band_eigenvalues_ev"), "w_band_hamiltonian"),
            ("epc_socket", ("epc_g_mev", "electron_linewidth_mev"), "w_epc")):
        if key not in pending or not _quantum_weight(cfg, weight):
            continue
        if not any(label in r.targets and np.any(np.where(r.targets[label][1], r.targets[label][0], 0.))
                   for r in records for label in targets):
            continue
        head = model.socket_modules[key]
        pending.discard(key)
        if not head.onsite.requires_grad or any(torch.count_nonzero(p) for name, p in head.named_parameters()
                                                if name not in ("internal_stiffness", "shell_stiffness")):
            continue
        if key == "band_hamiltonian" and any(
                "hamiltonian_realspace_ev" in r.targets or "eigenvectors" in r.inputs for r in records):
            continue  # signed reference blocks already supply a direction
        lr = cfg.lr_response if cfg.mode == "joint" and cfg.lr_response is not None else cfg.lr
        scale = min(float(lr), 1.e-3)
        rng = torch.Generator(device="cpu").manual_seed(int(cfg.seed)+(1 if key == "epc_socket" else 0))
        for p in (head.onsite, head.hopping):
            # Only H, never the overlap metric. The direction is a scalar
            # for each CG path and cannot pick a spatial orientation.
            if p.requires_grad:
                p[0].copy_(torch.empty(p[0].shape, dtype=torch.float64, device="cpu").uniform_(
                    -scale, scale, generator=rng))
        if key == "band_hamiltonian":
            if band_trial is None:
                _band_bond_trial(head, records, batch, getattr(cfg,"band_prior_template",None))
            else:
                _apply_band_training_trial(head, band_trial, getattr(cfg,"band_prior_template",None))
        else:
            _epc_stretch_trial(head, model.socket_modules["band_hamiltonian"])
            if (head.soc or head.shells != (0,)) and head.bond_turn.requires_grad:
                head.bond_turn.fill_(1.)
        # copy_ advances the version on every changed tensor. sync_weights
        # uploads exactly those entries before the next native MLX pass.
        moved.append(key)
    return tuple(moved)


def _epc_schedule(cfg, labels):
    """Band-only startup is only possible with independent band observations."""
    def setting(key):
        value = getattr(cfg, key, None)
        if value is None:
            return _EPC_SCHEDULE[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) != int(value) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        return int(value)
    warm, count, interval = (setting(k) for k in _EPC_SCHEDULE)
    if (not _quantum_weight(cfg, "w_band_hamiltonian") or
            set(labels).isdisjoint(("band_eigenvalues_ev", "band_gap_ev", "band_direct_gap_ev",
                                    "hamiltonian_realspace_ev"))):
        warm = 0
    return min(max(0, int(cfg.epochs)-1), warm), count, interval


def _band_training_view(batch, count, seed, epoch, step):
    """Draw k points for pointwise band labels only.

    End points and observed edge extrema are deterministic strata. Inverse
    inclusion weights prevent their over-representation in the dispersion
    and absolute-energy terms. Temperatures, integrated linewidths, EPC
    and explicit wavefunction targets always see their declared mesh.
    """
    records = _quantum_records(batch)
    if not count or not records or getattr(batch, "k_points", None) is not None:
        return batch
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) % 2**32, int(epoch), int(step), 65537]))
    output = []
    for graph, record in enumerate(records):
        inputs = record.inputs
        observed = record.targets.get("band_eigenvalues_ev")
        points = inputs.get("k_points")
        if (points is not None and len(points) > count
                and set(record.targets) == {"phonon_freq_mev"}
                and int(inputs.get("n_occupied", 0)) > 0 and record.phase_target is None
                and not any(name in inputs for name in ("eigenvectors", "k_weights", "_k_inclusion_weight"))
                and getattr(batch, "k_weights", None) is None):
            # No k-resolved observable. Only a detached population and an
            # upper bound on the gap feed the optical prior. Honor the same
            # explicit optimizer budget here. Random-shift quadrature gives
            # every position inclusion count/K, regardless of path order.
            # Do not change the draws used for any supervised band record.
            shift = np.random.default_rng(np.random.SeedSequence(
                [int(seed) % 2**32, int(epoch), int(step), 65539, graph])).random()
            ids = np.floor((np.arange(count)+shift)*(len(points)/count)).astype(np.int64)
            inp = dict(inputs, k_points=points[ids],
                       _k_inclusion_weight=np.full(count, len(points)/count))
            output.append(replace(record, inputs=inp))
            continue
        if (observed is None or points is None or len(points) <= count or "eigenvectors" in inputs
                or "k_weights" in inputs or "electron_linewidth_mev" in record.targets or "epc_g_mev" in record.targets):
            output.append(record)
            continue
        ref, valid = observed
        if not valid.all() or ref.shape[0] != len(points):
            # Keep rare or partially masked components exactly as supplied.
            output.append(record)
            continue
        occ = int(inputs.get("n_occupied", 0))
        columns = inputs.get("band_indices", np.arange(ref.shape[-1]))
        lo = np.flatnonzero(columns == occ-1)
        hi = np.flatnonzero(columns == occ)
        anchor = {0, len(points)-1}
        if len(lo) and len(hi):
            val, cond = ref[:, lo[0]], ref[:, hi[0]]
            anchor.update((int(val.argmax()), int(cond.argmin()), int((cond-val).argmin())))
        elif "band_gap_ev" in record.targets or "band_direct_gap_ev" in record.targets:
            output.append(record)
            continue
        if count <= len(anchor):
            output.append(record)
            continue
        fixed = np.zeros(len(points), bool)
        fixed[list(anchor)] = True
        take = count-len(anchor)
        sample = rng.choice(np.flatnonzero(~fixed), take, replace=False)
        ids = np.sort(np.r_[list(anchor), sample])
        w = np.where(fixed[ids], 1., (len(points)-len(anchor))/take)
        inp = dict(inputs, k_points=points[ids], _k_inclusion_weight=w,
                   _k_pair_sample=(points, ids, fixed))
        density = _band_resolvent_measure(ref, valid, inputs)
        if density is not None:
            # Horvitz-Thompson weights. Renormalizing a subsample here
            # biases the loss toward the k points kept with probability 1.
            inp["_k_resolvent"] = density[ids]*w[:, None]
        target = dict(record.targets, band_eigenvalues_ev=(ref[ids], valid[ids]))
        output.append(replace(record, inputs=inp, targets=target))
    if all(x is y for x, y in zip(output, records)):
        return batch
    result = copy.copy(batch)
    result.quantum_record = output
    return result


def _dynamical_objective(mat, reference, q, masses, probes=None, *, increment=None, diagnostics=None):
    """Compare short-range work operators at one q in the same frequency units as the spectrum.

    K is mass weighted in meV². An RMS quadrature error of one frequency
    unit s is resolved against the fixed reference scale sqrt(rms(K*)+s²).
    Thus the operator defect has a finite slope even at a free mode, is
    sensitive to eigenvectors and retains the sign of instabilities. Use
    a robust Frobenius penalty instead of matching sorted spectra twice.
    A random column sketch is unbiased for the squared Frobenius norm
    before the robust transform. The normalizer never uses random probes.
    """
    n = 3*len(masses)
    unit = (1000.*_PHONON_EV)**2
    scale = VALIDATION_MAE_SCALES["phonon_freq_mev"]
    strength = float(np.vdot(reference, reference))
    error_unit2 = scale**2*(unit*math.sqrt(strength/n)+scale**2)
    norm2 = max(strength, n*(.001/_PHONON_EV)**4)
    count = 1 if probes is None else len(probes)
    obs = (reference if probes is None else np.einsum("ijc,rj->irc", reference, probes, optimize=True))
    difference = mat - _barray(obs, mat, torch)

    def work(delta):
        square = delta.square().sum()/count
        ratio = (unit**2/(n*error_unit2))*square
        # Twice pseudo-Huber, evaluated without subtracting nearly equal numbers.
        return 2.*ratio/(torch.sqrt(1.+ratio)+1.), (square.detach()/norm2).sqrt()

    raw, relative = work(difference)
    if increment is None:
        return raw, relative
    # The measured short operator supervises both the PES derivative
    # and the tangent used to diagonalize modes. Preserve its one budget,
    # even at cold start. Never add the long-range polar field here.
    dressed, measured = work(difference + increment)
    if diagnostics is not None:
        diagnostics.append(measured)
    return .5*(raw+dressed), relative


def _attach_internal_work(result, rows):
    if "phonon_internal_work" in result:
        # The force/stress tape can use a deformed copy of the batch. Bind
        # each immutable reference to its actual forward, not to a caller's
        # mutable batch or a subsequent step. No network features in frames.
        result["_dynamical_work_frames"] = {r.graph: r.internal_strain for r in rows
                                             if r.observe_work and r.internal_strain is not None}


def _internal_work_columns(stencil, coefficients, q, probes):
    """Evaluate the same harmonic increment on an independent DFPT draw.

    A sampled g or frequency tile need not contain this reciprocal point.
    Only the reference geometry is shared. In particular do not index a
    tile-local cache or materialize a dense matrix on a sketch call.
    """
    point = np.asarray(q, dtype=np.float64).reshape(1, 3)
    if probes is not None:
        columns = _bpair(_barray(probes.T.copy(), coefficients, torch), torch)
        return stencil.action(point, coefficients, columns[None], torch)[0]
    if stencil.maps is not None and point[0].tobytes() not in stencil.maps:
        stencil = replace(stencil, maps=None)
    return stencil.matrix(point, coefficients, torch)[0]


def _moment_edge_jet(vectors, radius, xp):
    """Exact first and second coordinate derivatives of the native edge map.

    Edges are independent until accumulation at each centre. Three Cartesian
    seeds therefore suffice for all edges at once. Only the small linear fit
    uses the resulting host arrays, never a parameter-gradient tape.
    """
    basis = torch.eye(3, dtype=torch.float64).numpy()
    if xp is torch:
        vec = torch.as_tensor(vectors, dtype=torch.float64)
        seeds = [torch.as_tensor(t).expand_as(vec) for t in basis]
        def f(x):
            return _moment_edge_torch(x, radius)
        def diff(g, x, s):
            return torch.func.jvp(g, (x,), (s,))[1]
    else:
        vec = mx.array(vectors, mx.float64)
        seeds = [mx.broadcast_to(mx.array(t, mx.float64), vec.shape) for t in basis]
        def f(x):
            return _moment_edge_mlx(x, radius)
        def diff(g, x, s):
            return mx.jvp(g, [x], [s])[1][0]
    first = [_mlx_numpy_of(diff(f, vec, s)) for s in seeds]
    mixed = {}
    for i, si in enumerate(seeds):
        for j in range(i+1):
            y = diff(lambda x: diff(f, x, si), vec, seeds[j])
            mixed[i, j] = mixed[j, i] = _mlx_numpy_of(y)
    second = np.stack([np.stack([mixed[i, j] for j in range(3)], -1) for i in range(3)], -2)
    return _mlx_numpy_of(f(vec)), np.stack(first, -1), second


def _moment_force_blocks(batch, model, xp, workspace):
    """Bond Hessian of the local moment polynomial, folded to image pairs."""
    ground = model.ground
    k = _MOMENT_RADIAL
    index, shifts = _moment_topology(batch, ground.moment_cutoff, ground.core.r_max)
    src, dst = _mlx_numpy_of(index)
    off = _mlx_numpy_of(shifts)
    z = _mlx_numpy_of(batch.atom_types).reshape(-1)
    if not len(src):
        return
    largest = np.bincount(src).max()
    if (largest+1)**2*512+len(src)*k*9*20*8 > workspace:
        raise MemoryError("Real-space moment curvature exceeds the workspace. Use the harmonic HVP path.")
    pos = _mlx_numpy_of(batch.positions)
    vectors = pos[dst]-pos[src]+off@_mlx_numpy_of(batch.cell).reshape(3,3)
    phi, jac, hess = _moment_edge_jet(vectors, ground.moment_cutoff, xp)
    params = _mlx_numpy_of(ground.moment_coefficients)
    left, right = np.triu_indices(k)
    scale = .1*np.where(left == right, 1., math.sqrt(2.))
    for i in np.unique(src):
        ids = np.flatnonzero(src == i)
        n = len(ids)
        c = params[z[i]]
        # dE/dM and d²E/dM² in the packed (l=0,1,2) Frobenius convention.
        M = phi[ids].sum(0)
        bar = np.zeros_like(M)
        bar[:, 0] = .5*c[:k]
        hh = np.zeros((3*n, 3*n))
        values = c[k:].reshape(3, -1)*scale
        for v, sl in zip(values, (slice(0,1), slice(1,4), slice(4,9))):
            w = np.zeros((k,k))
            w[left,right] = v
            w = w+w.T
            bar[:, sl] += w@M[:, sl]
            j = jac[ids, :, sl].transpose(0,3,1,2).reshape(3*n, k, -1)
            hh += (w@j).reshape(3*n, -1)@j.reshape(3*n,-1).T
        # Each relative vector depends on the displacements at both ends.
        a = np.empty((n+1,n+1,3,3))
        a[1:,1:] = hh.reshape(n,3,n,3).transpose(0,2,1,3)
        idx = np.arange(1,n+1)
        a[idx,idx] += np.einsum("ekcab,kc->eab", hess[ids], bar)
        a[0,1:] = -a[1:,1:].sum(axis=0)
        a[1:,0] = -a[1:,1:].sum(axis=1)
        a[0,0] = -a[1:,0].sum(axis=0)
        site = np.r_[i, dst[ids]]
        image = np.vstack((np.zeros((1,3),np.int64),off[ids]))
        yield (image[None]-image[:,None]).reshape(-1,3), np.repeat(site,n+1), np.tile(site,n+1), a.reshape(-1,3,3)


def _collect_ifc(engine, batch, workspace):
    xp = engine.xp
    u = engine.zero
    n = engine.n
    prim = _mlx_numpy_of(engine.prim).astype(np.int64)
    off = np.asarray(engine.offset,np.int64)
    G = len(prim)
    if 8*n*G*9 > workspace:
        raise MemoryError("Force block budget exceeded")
    if xp is torch:
        grad = torch.autograd.grad(engine._read(u, energy=True),u,create_graph=True)[0][:n]
    else:
        fn = mx.grad(lambda x:engine._read(x, energy=True))
        def central(x):
            return fn(x)[:n]
    hessian = np.empty((3*n,G,3))
    chunk = 1 if engine.molecular_d4 else min(3*n,3)
    for k0 in range(0,3*n,chunk):
        stop = min(k0+chunk,3*n)
        v = np.zeros((stop-k0,3*n))
        v[:,k0:stop] = np.eye(stop-k0)
        arg = _barray(v.reshape(stop-k0,n,3),u,xp)
        if xp is torch:
            hv = (torch.autograd.grad(grad,u,arg[0],retain_graph=stop<3*n)[0][None] if chunk==1
                  else torch.autograd.grad(grad,u,arg,is_grads_batched=True,retain_graph=stop<3*n)[0])
        else:
            def one(direction):
                return mx.vjp(central, [u],[direction])[1][0]
            hv = one(arg[0])[None] if chunk == 1 else _mlx_curvature_map(one)(arg)
        hessian[k0:stop] = _mlx_numpy_of(hv)
    yield (np.tile(off,(n,1)),np.repeat(np.arange(n),G),np.tile(prim,n),
           hessian.reshape(n,3,G,3).transpose(0,2,1,3).reshape(-1,3,3))
    if engine.model.ground.moment_cutoff and not engine.molecular_d4:
        yield from _moment_force_blocks(batch,engine.model,xp,workspace)


@dataclass(frozen=True)
class HarmonicForceConstants:
    """Frozen real-space derivative d²E/dR(0)dR(T), before mass normalization.

    Blocks [T,3N,3N] are in eV/Å², offsets are integer lattice translations.
    The analytical polar term is separate. Rebuild after updating geometry
    or weights. Use partial_modes instead for a few modes of a large cell.
    """
    offsets: np.ndarray
    blocks: np.ndarray
    periodic: np.ndarray
    engine: str
    device: Any

    def iter_dynamical(self, points, masses, *, chunk_size=64):
        """Yield short-range D(q) [tile,3N,3N,2] in eV/(amu Å²), in input order."""
        q = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(q).all() or np.any(np.abs(q[:, ~self.periodic]) > 1.e-12):
            raise ValueError("Use finite fractional wave vectors in the periodic subspace")
        if int(chunk_size) != chunk_size or chunk_size < 1:
            raise ValueError("Expected a positive q tile size")
        d = self.blocks.shape[1]
        mass = np.asarray(masses, dtype=float).reshape(-1)
        if mass.shape != (d//3,) or not (mass > 0.).all() or not np.isfinite(mass).all():
            raise ValueError("Provide a positive finite mass in amu per site")
        iq = len(self.offsets)//2
        xp = torch if self.engine == "torch" else mx
        def scope():
            return MLXEngine._Scope(mx.cpu) if xp is not torch else torch.no_grad()
        with scope():
            like = (torch.empty((), dtype=torch.float64, device=self.device) if xp is torch
                    else mx.array(0., dtype=mx.float64))
            inv = np.repeat(mass**-.5, 3)
            coeff = self.blocks[iq:]*inv[None, :, None]*inv[None, None, :]
            dc = coeff[0]+(coeff[1:]+coeff[1:].transpose(0, 2, 1)).sum(0)
            dc = _barray(dc.reshape(1, d*d), like, xp)
            if iq:
                even = _barray((coeff[1:]+coeff[1:].transpose(0,2,1)).reshape(iq,-1), like, xp)
                odd = _barray((coeff[1:]-coeff[1:].transpose(0,2,1)).reshape(iq,-1), like, xp)
                offsets = self.offsets[iq+1:].copy()
                del coeff
        for first in range(0, len(q), int(chunk_size)):
            slab = q[first:first+int(chunk_size)]
            with scope():
                if iq:
                    # cos(t)-1 = -2 sin²(t/2) keeps long-wave curvature
                    # when the unshifted term almost cancels the row sum.
                    phases = _band_phase(.5*(slab-np.rint(slab)), offsets, like, xp)
                    cosine, sine = phases[..., 0], phases[..., 1]
                    re = dc-2.*(sine*sine)@even
                    im = 2.*(sine*cosine)@odd
                else:
                    re = xp.broadcast_to(dc, (len(slab), d*d))
                    im = xp.zeros_like(re)
                value = _bstack((re, im), -1, xp).reshape(len(slab), d, d, 2)
                if xp is not torch:
                    mx.eval(value)
            yield value

    def dynamical_matrix(self, q, masses):
        """One fractional wave vector. No gradient graph or q-mesh cache."""
        with MLXEngine._Scope(mx.cpu) if self.engine == 'mlx' else torch.no_grad():
            return next(self.iter_dynamical(np.asarray(q).reshape(1,3), masses))[0]


def generate_force_constants(model, batch, *, engine=None, workspace_mib=256):
    """Extract the image-resolved short-range IFCs of one frozen crystal.

    Compute only the 3N central rows, including all site energies in their
    causal neighbourhood. The explicit lattice blocks amortize the backward
    pass over many q points. The workspace limit is for the extra arrays,
    not the AD runtime's allocator. No changes to the live model or batch.
    """
    if model.training or len(batch.ptr) != 2:
        raise ValueError("Use one configuration and an evaluation-mode model")
    if not math.isfinite(workspace_mib) or workspace_mib <= 0.:
        raise ValueError("Invalid force-constant workspace")
    workspace = int(workspace_mib*2**20)
    backend = engine or compute_engine()
    if backend not in ("torch", "mlx") or (backend == "mlx" and not _mlx_is_available()):
        raise ValueError("Choose an available backend")
    n = len(batch.positions)
    if not n or 8*9*n*n*6 > workspace:
        raise MemoryError("Explicit force constant blocks exceed workspace. Use partial_modes.")
    with compute_engine_scope(backend), (MLXEngine._Scope(mx.cpu) if backend == "mlx" else nullcontext()), torch.enable_grad():
        view = ExactADSupercellEngine(model, batch, engine=backend, _energy_only=True, _force_rows=True,
                                       _row_workspace=workspace)
        x = batch.clone().cpu().detach().apply(
            lambda t: t.double() if torch.is_tensor(t) and t.is_floating_point() else t)
        data = {}
        for trans, i, j, h in _collect_ifc(view, x, workspace):
            # Exact integer packing. Never round displacements in Cartesian space.
            span = np.ptp(trans, axis=0)+1
            if math.prod(map(int, span)) > np.iinfo(np.int64).max:
                raise ValueError("Cell offset range too large for IFC indexing")
            codes = np.ravel_multi_index((trans-trans.min(0)).T, span)
            _, index, ids = np.unique(codes, return_index=True, return_inverse=True)
            nd = len(index)
            if (nd+len(data))*(3*n)**2*8*6 > workspace:
                raise MemoryError("Real-space force blocks exceed workspace. Use the harmonic HVP path.")
            # One pass per component avoids an ordered O(pairs) scalar scatter.
            local = np.empty((nd*n*n, 9))
            dest = (ids.ravel()*n+i)*n+j
            value = h.reshape(-1, 9)
            for a in range(9):
                local[:, a] = np.bincount(dest, value[:, a], minlength=len(local))
            v = local.reshape(nd,n,n,3,3).transpose(0,1,3,2,4).reshape(nd,3*n,3*n)
            for tag, block in zip(map(tuple, trans[index]), v):
                if tag in data:
                    data[tag] += block
                else:
                    data[tag] = block.copy()
        offsets = np.asarray(sorted(data), dtype=np.int64)
        blocks = np.stack([data[tuple(t)] for t in offsets])
        if not np.array_equal(offsets, -offsets[::-1]):
            raise ValueError("The unfolding lost a reverse image")
        reverse = blocks[::-1].transpose(0,2,1)
        symmetry = np.max(abs(blocks-reverse))
        acoustic = np.max(abs(blocks.sum(0).reshape(3*n,n,3).sum(1)))
        scale = max(float(np.max(abs(blocks))), 1.)
        if not (max(symmetry, acoustic) < 1.e-8*scale and np.isfinite(blocks).all()):
            raise FloatingPointError(f"IFC reciprocity {symmetry:g} or acoustic residual {acoustic:g} outside precision")
        blocks = .5*(blocks+reverse)
        flags = view.pbc.copy()
        for a in (offsets, blocks, flags):
            a.setflags(write=False)
        return HarmonicForceConstants(offsets, blocks, flags, backend, view.zero.device if backend == "torch" else None)
