

def _orbital_couplings(shells):
    """Keys for complete reduced blocks in the same order as _orbital_cg."""
    groups = {}
    for i, a in enumerate(shells):
        for j, b in enumerate(shells):
            for l in range(abs(a-b), a+b+1):
                key = (l, (a+b-l) % 2)
                groups.setdefault(key, []).append((*key, i, j))
    return tuple(itertools.chain.from_iterable(groups.values()))


@torch.no_grad()
def expand_band_basis(model, orbital_basis, *, upper_ev, mixing=0.):
    """Return a new model with additional radial shells on each site.

    Supply the auxiliary energy in the SAME origin as the Hamiltonian,
    above the window of interest. With mixing=0 the original H and S
    subblocks are preserved. Extra orbitals still add eigenvalues: check
    the occupied count and the projected window before using the model.
    A small nonzero mixing can seed subsequent *training* on eigenvalues,
    whose first-order derivative at a decoupled empty shell vanishes.

    Never reinterpret signed orbital targets, Wannier centres, permutations
    or DFPT reference frames as a larger basis. Transform those explicitly.
    Do not reuse an optimizer or an inference snapshot after expansion.
    """
    old = model.socket_modules["band_hamiltonian"]
    src, dst = old.shells, _orbital_shells(orbital_basis)
    count = len(src)
    if len(dst) <= count or dst[:count] != src or any(l not in src for l in dst[count:]):
        raise ValueError("Expansion requires the old ordered shells followed by additional radial copies")
    if not math.isfinite(upper_ev) or not math.isfinite(mixing) or not 0. <= mixing <= 1.:
        raise ValueError("Specify a finite upper energy and 0 <= mixing <= 1")
    if not old.orthogonal and (_band_metric_seed_size(src) != _band_metric_seed_size(dst) or mixing):
        raise ValueError("For a nonorthogonal metric, start with spds* and append unmixed p* or d*")
    net = copy.deepcopy(model)
    cfg = net.cfg
    cfg.orbital_basis = _orbital_name(dst)
    if cfg.orbital_basis_spec is not None:
        cfg.orbital_basis_spec = cfg.orbital_basis
    h = int(cfg.num_channels)
    sockets = net.socket_modules
    source, target = _orbital_couplings(src), _orbital_couplings(dst)
    def match(keep):
        keys = [k for k in target if keep(k)]
        return [keys.index(k) for k in source if keep(k)]
    all_blocks = match(lambda t: True)
    radial = match(lambda t: not t[1])
    high = match(lambda t: not t[1] and t[0] >= 3)
    def frame(sh):
        # Final entry is the common velocity, not an angular generator.
        return [(i,j) for i,a in enumerate(sh) for j,b in enumerate(sh) if b == a+1]+[None]
    connections = [frame(dst).index(pair) for pair in frame(src)]
    for key in ("band_hamiltonian", "epc_socket"):
        if key not in sockets:
            continue
        previous = sockets[key]
        if previous.shells != src:
            raise ValueError("Band and electron-phonon bases must be identical before expansion")
        new = (BandHamiltonianSocket(h, cfg, net.ground.core, net.edge_readout)
               if key == "band_hamiltonian" else ElectronPhononSocket(h, cfg))
        new.to(previous.onsite).train(previous.training)
        params = dict(previous.named_parameters())
        for k, v in new.named_parameters():
            value = params[k]
            v.requires_grad_(value.requires_grad)
            if k in ("onsite", "hopping"):
                v[:, all_blocks] = value
            elif k in ("shell_energy", "soc_shell", "species_energy", "environment_shift", "spin_orbit_shell"):
                v[..., :count] = value
                if k == "shell_energy":
                    v[count:] = upper_ev
            elif k in ("radial", "bond_shell"):
                v[:, radial] = value
            elif k == "crystal_field":
                v[:, high] = value
            elif k == "site_triangle":
                v[all_blocks] = value
            elif k == "multicentre":
                _expand_environment(src,dst,value,v)
            elif k == "radial_chem":
                rows = new.radial.shape[0]
                v.view(h, rows, -1)[:, :, radial] = value.view(h, rows, -1)
            elif k == "bond_response":
                # Two independent polar response channels per radial grid.
                v.view(v.shape[0], 2, -1)[:, :, radial] = value.view(v.shape[0], 2, -1)
            elif k == "bond_contrast":
                rows = new.bond_response.shape[0]
                v.view(h, rows, 2, -1)[:, :, :, radial] = value.view(h, rows, 2, -1)
            elif k == "translation":
                scales = len(_EPC_FRAME_RADII)
                v.view(h+1, scales, -1)[:, :, connections] = value.view(h+1, scales, -1)
            else:
                v.copy_(value)
        if key == "band_hamiltonian" and mixing:
            # Couple complete rotational multiplets using their parent
            # radial functions. No axis, material, or periodicity is selected.
            reduced = [t for t in source if not t[1]]
            x = torch.linspace(0., 1., new.radial.shape[0], device=new.radial.device, dtype=new.radial.dtype)
            envelope = torch.exp(-.5*((x-.32)/.07)**2)
            for col, (l, odd, i, j) in enumerate(t for t in target if not t[1]):
                added = int(i >= count)+int(j >= count)
                if added:
                    row = tuple(v if v < count else src.index(dst[v]) for v in (i,j))
                    new.radial[:, col] = (mixing**added)*envelope*previous.radial[:, reduced.index((l, odd, *row))]
        sockets[key] = new
    # Preserve frozen buffers and trainable dipole parameters separately.
    if getattr(net,"optical",None) is not None:
        opt = net.optical
        x = opt.ipa_local
        width = len(_ipa_radial_pairs(dst))
        if width>len(x):
            v = x.new_zeros((width,x.shape[1]))
            v[:len(x)] = x
            opt.ipa_local = (torch.nn.Parameter(v,requires_grad=x.requires_grad)
                             if isinstance(x,torch.nn.Parameter) else v)
    net.sockets = SocketRegistry(sockets[k] if k in ("band_hamiltonian","epc_socket")
                                 else net.sockets.get(k) for k in net.sockets.ids())
    return net


def _band_affine_coordinates(assemble, trial, active, xp, *, workspace, directions=232):
    """Exact reduced coordinates of a *fixed* orthogonal Hamiltonian.

    Many radial and environment coefficients act identically on one
    structure. Compute the row space of the observed Hermitian map A by
    batched adjoints. Never build A, never differentiate the factorization.
    Check its range with independent probes before trusting a reduced solve.
    A deficient sketch or insufficient workspace selects ordinary refinement.
    """
    names = tuple(active)
    native = {k:(v.detach() if xp is torch else _mlx_to_mx(v.detach())) for k, v in trial.items()}
    # A single structure normally probes only a few rows of the
    # periodic table. Include exactly those rows in the VJP and SVD.
    # Inactive elements are copied verbatim on lifting a fitted point.
    elements = getattr(assemble, "site_rows", None)
    keys = set()
    if elements is not None:
        keys = set(native).intersection(("species_energy", "spin_orbit_shell", *_BAND_LOCAL_FIELDS))
        indices = _bindex(elements, native["onsite"], xp)
        for key in keys:
            native[key] = native[key][indices]
    sizes = [int(math.prod(native[k].shape)) for k in names]
    initial = _bcat([native[k].reshape(-1) for k in names], 0, xp)
    base = assemble(native)
    nk, n, _, _ = base.shape
    packed = nk*n*(n+1)
    rows = min(directions, packed, sum(sizes), workspace//(8*(4*packed+5*sum(sizes))))
    if rows < min(16, packed, sum(sizes)):
        return None
    # The Frobenius isometry only stores the upper triangle. Multiplying
    # off-diagonals by sqrt(2) preserves both the norm and the adjoint.
    i, j = np.triu_indices(n)
    upper = _bindex(i*n+j, base, xp)
    expand = np.empty((n, n), np.int32)
    expand[i, j] = expand[j, i] = np.arange(len(i))
    idx = _bindex(expand.reshape(-1), base, xp)
    weights = np.where(i == j, 1., math.sqrt(2.))
    pack = _barray(weights[None, :, None], base, xp)
    inverse = np.ones((n, n, 2))/weights[expand, None]
    inverse[j[i != j], i[i != j], 1] *= -1.
    inverse = _barray(inverse, base, xp)
    cuts = np.cumsum(sizes)[:-1].tolist()

    def flat(w):
        groups = w.split(sizes) if xp is torch else mx.split(w, cuts)
        p = dict(native)
        p.update({k:y.reshape(native[k].shape) for k,y in zip(names, groups)})
        y = (assemble(p)-base).reshape(nk, n*n, 2)
        return (y[:, upper]*pack).reshape(-1)

    def expand_h(delta):
        return base+delta.reshape(nk, -1, 2)[:, idx].reshape(nk, n, n, 2)*inverse

    rng = np.random.default_rng(9833)
    if xp is torch:
        _, pullback = torch.func.vjp(flat, initial)
        def adjoint(x):
            return pullback(x)[0]
        mapped = torch.vmap
    else:
        def adjoint(x):
            return mx.vjp(flat, [initial], [x])[1][0]
        mapped = mx.vmap

    def evaluate(fn, count, width, samples=None):
        op = mapped(fn)
        result = np.empty((count, width))
        for start in range(0, count, 8):
            block = result[start:start+8]
            arg = (rng.standard_normal((len(block), packed)) if samples is None
                   else samples[start:start+8])
            block[:] = _mlx_numpy_of(op(_barray(arg, base, xp)))
        return result

    # Directly orthogonalize the sketch. Forming B B^T first loses
    # information in the weak directions of low-symmetry cells.
    b = evaluate(adjoint, rows, sum(sizes))
    _, sv, v = np.linalg.svd(b, full_matrices=False)
    del b
    rank = int(np.count_nonzero(sv > max(1.e-13, 1.e-12*sv[0])))
    if not rank or (rank == rows and rows < min(sum(sizes), packed)):
        return None
    v = v[:rank]
    w0 = _mlx_numpy_of(initial)
    z = evaluate(flat, rank, packed, v+w0)
    # The small Gram matrix recovers singular values of A (not those
    # of the random sketch). Use the nonsquared factorization when a
    # weak direction would otherwise be lost to roundoff.
    eig, q = np.linalg.eigh(z@z.T)
    if eig[0] > eig[-1]*1.e-8:
        sigma = np.sqrt(eig)
        right = q.T@v
        left = (q.T@z)/sigma[:, None]
    else:
        u, sv, vec = np.linalg.svd(z, full_matrices=False)
        good = sv > max(1.e-13, 1.e-12*sv[0])
        if not good.any():
            return None
        sigma, right, left = sv[good][::-1], u[:, good].T[::-1]@v, vec[good][::-1]
    del z
    probe = rng.standard_normal((2, len(w0)))
    exact = evaluate(flat, len(probe), packed, probe+w0)
    err = float(np.linalg.norm(exact-((probe@right.T)*sigma)@left)/max(1.e-15, np.linalg.norm(exact)))
    if not err <= 1.e-10:
        return None
    basis = _barray(np.ascontiguousarray(left), base, xp)

    def lift(c):
        w = w0+(c/sigma)@right
        fitted = {}
        for k, raw in zip(names, np.split(w, cuts)):
            data = torch.as_tensor(raw, dtype=trial[k].dtype, device=trial[k].device).reshape(native[k].shape)
            if k in keys:
                fitted[k] = trial[k].detach().clone()
                fitted[k][elements] = data
            else:
                fitted[k] = data
        return fitted
    def coordinates(step):
        return sigma*(right@np.concatenate([_mlx_numpy_of(step[k][elements] if k in keys else step[k]).ravel()
                                           for k in names]))
    def render(c):
        return expand_h(c@basis)

    def projector_system(k, delta):
        # Only materialize the fitted k block, not a second global Jacobian.
        rhs = np.stack((delta.real, delta.imag), -1)[i, j]*weights[:, None]
        return _mlx_numpy_of(basis.reshape(len(sigma), nk, -1)[:, k]), rhs.ravel()

    render.projector_system = projector_system
    return sigma, render, lift, err, nk, coordinates


def _fit_band_coordinates(chart, objective, like, xp, steps, history_size):
    """Whiten identifiable directions without changing any unseen coefficient."""
    sigma, render, lift, projection, nk, _ = chart
    x = torch.zeros(len(sigma), dtype=like.dtype, device=like.device, requires_grad=True)
    native = x if xp is torch else _mlx_to_mx(x.detach())
    inv = _barray(1./sigma, native, xp)
    # First stabilize weak singular directions, then relax the ridge. All
    # acceptance decisions below use only observations on the training grid.
    first = min(steps, max(1, round(steps*.6)))
    start = np.zeros(len(sigma))
    evaluations, initial, best, selected = 0, None, math.inf, start.copy()
    for length, exponent, penalty in ((first, .25, 5.e-5), (steps-first, .10, 5.e-6)):
        if not length:
            continue
        scale = (sigma/np.median(sigma))**exponent*math.sqrt(nk)
        sc = _barray(scale, native, xp)
        with torch.no_grad():
            x.copy_(torch.as_tensor(start/scale, device=x.device, dtype=x.dtype))
        opt = torch.optim.LBFGS([x], lr=.91, max_iter=10, max_eval=15, history_size=int(history_size),
                                tolerance_grad=1.e-10, tolerance_change=1.e-12, line_search_fn="strong_wolfe")

        def value(y):
            c = y*sc
            return objective(render(c))+penalty*xp.sum((c*inv)**2)
        vg = mx.value_and_grad(value) if xp is not torch else None
        local_best = math.inf

        def closure():
            nonlocal evaluations, initial, best, selected, local_best, start
            opt.zero_grad(set_to_none=True)
            if vg is None:
                loss = value(x)
                loss.backward()
            else:
                v, grad = vg(_mlx_to_mx(x.detach()))
                mx.eval(v, grad)
                loss = _mlx_to_torch(v, x.dtype, x.device)
                x.grad = _mlx_to_torch(grad, x.dtype, x.device)
            score = float(loss.detach())
            if not math.isfinite(score) or x.grad is None or not torch.isfinite(x.grad).all():
                raise FloatingPointError("Nonfinite reduced band fit. Original parameters retained.")
            evaluations += 1
            if initial is None:
                initial = score
            c = _mlx_numpy_of(x)*scale
            raw = score-penalty*np.sum((c/sigma)**2)
            if score < local_best:
                local_best, start = score, c.copy()
            if raw < best:
                best, selected = raw, c.copy()
            return loss
        for step in range(0, length, 10):
            count = evaluations
            opt.param_groups[0]["max_iter"] = min(10, length-step)
            opt.step(closure)
            if evaluations <= count+1:
                break
    return lift(selected), dict(before=initial, after=float(best), evaluations=evaluations,
                                identifiable_rank=len(sigma), map_relative_error=projection,
                                singular_range=(float(sigma.min()), float(sigma.max())))


def _band_multiplet_proposals(energy, reference, mask, columns, count):
    """Propose projector displacements when measured splittings straddle an exact cluster.

    A sorted differentiable spectrum cannot cross some symmetry-protected
    orderings under infinitesimal updates. Look at at most four adjacent
    multiplets. Move each *entire* predicted subspace by a scalar. Never
    relabel measurements, infer a split across a mask hole, or pick a
    representative vector of a degenerate band.
    """
    candidates = []
    n = energy.shape[-1]
    columns = np.arange(n) if columns is None else np.asarray(columns, dtype=np.int64)
    for k, e in enumerate(energy):
        y = np.full(n, np.nan)
        y[columns[mask[k]]] = reference[k][mask[k]]
        if np.isfinite(y).sum() < 2:
            continue
        last = np.flatnonzero(np.isfinite(y))[-1]
        cut = np.r_[0, np.flatnonzero(np.diff(e) > 1.e-5)+1, n]
        for i, lo in enumerate(cut[:-2]):
            if lo > last:
                break
            for j in range(i+1, min(i+4, len(cut)-1)):
                hi = cut[j+1]
                obs = y[lo:min(hi, last+1)]
                if not np.isfinite(obs).all() or hi-lo == j-i+1:
                    continue
                order = tuple(range(i, j+1))

                def cost(sequence):
                    shift = np.zeros(hi-lo)
                    variance, p = 0., 0
                    for a in sequence:
                        dim = cut[a+1]-cut[a]
                        labels = obs[p:p+dim]
                        level = e[cut[a]:cut[a+1]].mean()
                        if len(labels):
                            target = labels.mean()
                            variance += float(np.sum((labels-target)**2))
                        else:
                            # A cluster displaced above a truncated spectrum
                            # must clear its highest observed level.
                            target = max(level, obs[-1]+.13)
                        shift[cut[a]-lo:cut[a+1]-lo] = target-level
                        p += dim
                    return variance, shift

                variance = cost(order)[0]
                if variance < 1.e-4:
                    continue
                for seq in dict.fromkeys(((j,)+order[:-1], order[1:]+(i,))):
                    new, change = cost(seq)
                    if variance-new <= 1.e-5 or np.max(np.abs(change)) > 6.:
                        continue
                    candidates.append(((variance-new)/(.5+np.linalg.norm(change)), k, lo, hi, change))
    chosen = []
    for _, k, lo, hi, shift in sorted(candidates, key=lambda item:-item[0]):
        change = np.zeros(n)
        change[lo:hi] = shift
        if any(np.linalg.norm(change-v) < .6*np.linalg.norm(change) for _,v in chosen):
            continue
        chosen.append((k, change))
        if len(chosen) == count:
            break
    return chosen


def _band_multiplet_restarts(chart, spectral, like, xp, initial, state, result, record,
                             count, steps, history_size):
    """Map whole-projector corrections back to the realizable orbital chart.

    This is an optional discrete search between continuous solver runs.
    Candidate choice and acceptance see only this structure's training k
    points. Numerical work inside each solve still uses the native kernel.
    """
    sigma, render, lift, err, nk, coordinates = chart
    center = coordinates({k:v-initial[k].detach() for k,v in state.items()})
    h = render(_barray(center, like if xp is torch else _mlx_to_mx(like.detach()), xp))
    # Small, non-differentiable control problem in matched FP64 on both engines.
    raw = _mlx_numpy_of(h)
    matrix = raw[..., 0]+1j*raw[..., 1]
    y, mask = record.targets["band_eigenvalues_ev"]
    proposals = _band_multiplet_proposals(np.linalg.eigvalsh(matrix), y, mask,
                                          record.inputs.get("band_indices"), count)
    attempts, accepted = [], None
    for k, move in proposals:
        u = np.linalg.eigh(matrix[k])[1]
        delta = (u*move[None,:])@u.conj().T
        a, target = render.projector_system(k, delta)
        x = np.linalg.solve(a@a.T+.01*np.eye(len(a)), a@target)
        ratio = float((x@a)@target / (target@target))
        if not math.isfinite(ratio) or ratio <= 1.e-8:
            continue
        x *= 1.16/max(.25, ratio)
        if np.linalg.norm(x) > 80.:
            continue
        offset = center+x
        bias = _barray(offset, h, xp)
        shifted = (sigma, lambda c:render(bias+c), lambda c:lift(offset+c), err, nk, coordinates)
        candidate, meta = _fit_band_coordinates(shifted, spectral, like, xp, steps, history_size)
        result["evaluations"] += meta["evaluations"]
        attempts.append(dict(k_index=int(k), projection_fraction=ratio, after=meta["after"]))
        if meta["after"] < result["after"]:
            state, result["after"], accepted = candidate, meta["after"], len(attempts)-1
    result.update(multiplet_attempts=attempts, multiplet_accepted=accepted)
    return state, result


def refine_band_readout(model, batch, *, steps=100, history_size=60, engine=None,
                        precondition=None, workspace_mib=384, multiplet_restarts=0):
    """Optional single-structure, full-k L-BFGS fit after a band warm-up.

    Use an eval-mode model and one *training* structure. Only the eigenvalue
    and gap observations are fitted. No changes are made to other sockets,
    the feature extractor, stored checkpoints or the caller's optimizer.
    Use before creating the next optimizer. Recreate any inference snapshots
    after a successful update. Memory includes the full measured eigensystems.
    With a double orthogonal readout and at least 200 steps, measure its
    identifiable directions first. A larger-than-budget design, an incomplete
    span, S != I or a lower precision takes the ordinary L-BFGS path. Set
    precondition=False to explicitly reproduce that baseline. Optional
    multiplet_restarts explores missed level crossings after the continuous
    fit. Each proposed ordering uses up to 'steps' extra iterations and is
    accepted only if the original training objective improves. Requires the
    FP64 orthogonal reduced solver.
    """
    backend = engine or compute_engine()
    if backend not in ("torch", "mlx") or (backend == "mlx" and not _mlx_is_available()):
        raise ValueError("Select an available Torch or MLX engine for band refinement")
    if model.training or len(batch.ptr) != 2 or "band_hamiltonian" not in model.active_sockets:
        raise ValueError("Band refinement requires model.eval(), one structure and an active band_hamiltonian")
    for value in (steps, history_size):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("steps and history_size must be positive integers")
    records = _quantum_records(batch)
    if not records or len(records) != 1 or "band_eigenvalues_ev" not in records[0].targets:
        raise ValueError("Provide an observed spectrum for the single training structure")
    record = records[0]
    y, mask = record.targets["band_eigenvalues_ev"]
    if not mask.any() or not np.isfinite(y[mask]).all() or "_k_inclusion_weight" in record.inputs:
        raise ValueError("Use a finite measured training path before stochastic k subsampling")
    if "eigenvectors" in record.inputs or set(record.targets).intersection({"hamiltonian_realspace_ev", "overlap_realspace"}):
        raise ValueError("Signed orbital and wavefunction targets require the full training objective")
    head = model.socket_modules["band_hamiltonian"]
    # Optimize disposable tensors only. A failed line search, exception or
    # nonfinite adjoint must never install a partial set of orbital weights.
    trial = {k:p.detach().clone().requires_grad_(p.requires_grad) for k,p in head.named_parameters()}
    active = {k:p for k,p in trial.items() if p.requires_grad}
    if not active or not any(p.detach().count_nonzero() for p in trial.values()):
        raise ValueError("Warm up the band readout and enable its parameters before refinement")
    dtype, device = head.onsite.dtype, head.onsite.device
    double = dtype == torch.float64
    scope = (nullcontext() if backend == "torch" else
             MLXEngine._Scope(MLXEngine.device_for(mx.float64 if double else mx.float32)))
    if not math.isfinite(workspace_mib) or workspace_mib <= 0.:
        raise ValueError("workspace_mib must be finite and positive")
    if (isinstance(multiplet_restarts, bool) or
            not isinstance(multiplet_restarts, (int, np.integer)) or multiplet_restarts < 0):
        raise ValueError("multiplet_restarts must be a nonnegative integer")
    if precondition is None:
        precondition = steps >= 200 or multiplet_restarts > 0
    if precondition and double and head.orthogonal and device.type == "cpu":
        xp = torch if backend == "torch" else mx
        with scope, torch.enable_grad():
            assemble, spectral = _fixed_band_objective(model, batch, backend, linear_map=True)
            # Each extra complete radial multiplet adds couplings to
            # every existing shell. Scale the sketch with the orbital
            # block area. The actual row count is still workspace-bounded.
            orbitals = sum(2*l+1 for l in head.shells)
            directions = max(232 if len(head.shells) <= 4 else 384, 2*orbitals**2)
            chart = _band_affine_coordinates(assemble, trial, active, xp,
                                              workspace=int(workspace_mib*2**20), directions=directions)
            if chart is not None:
                state, result = _fit_band_coordinates(chart, spectral, head.onsite, xp, steps, history_size)
                if multiplet_restarts:
                    state, result = _band_multiplet_restarts(
                        chart, spectral, head.onsite, xp, active, state, result, record,
                        multiplet_restarts, steps, history_size)
                # Recompute with actual orbital weights. A temporary change
                # of coordinates must not replace the physical readout.
                prospective = {k:state.get(k, p).detach() for k,p in trial.items()}
                if xp is not torch:
                    prospective = {k:_mlx_to_mx(v) for k,v in prospective.items()}
                check = float(spectral(assemble(prospective)).item())
                if not math.isclose(check, result["after"], abs_tol=1.e-8, rel_tol=1.e-8):
                    raise FloatingPointError("The fitted orbital readout failed reconstruction. Weights unchanged.")
                moved = check < result["before"]
                if moved:
                    with torch.no_grad():
                        for name, p in head.named_parameters():
                            if name in state:
                                p.copy_(state[name])
                audit = _BandPathAudit()
                audit.observe(records)
                result.update(after=min(check, result["before"]), updated=moved, band_path=audit.report())
                return result
        del chart, assemble, spectral
        scope = nullcontext() if backend == "torch" else MLXEngine._Scope(mx.cpu)
    if multiplet_restarts:
        raise ValueError("Multiplet restarts require an orthogonal FP64 readout on CPU and a full-rank "
                         "chart within workspace_mib. Increase the workspace or disable restarts.")
    opt = torch.optim.LBFGS(list(active.values()), lr=.95, max_iter=10, max_eval=14, history_size=int(history_size),
                            tolerance_grad=1.e-9 if double else 1.e-6,
                            tolerance_change=1.e-12 if double else 1.e-7, line_search_fn="strong_wolfe")
    best, state, history = math.inf, {}, []
    with scope, torch.enable_grad():
        objective = _fixed_band_objective(model, batch, backend)
        native = mx.value_and_grad(objective) if backend == "mlx" else None

        def closure():
            nonlocal best, state
            opt.zero_grad(set_to_none=True)
            if native is None:
                loss = objective(trial)
                loss.backward()
            else:
                value, deriv = native({k:_mlx_to_mx(v) for k,v in trial.items()})
                mx.eval(value, deriv)
                for k, v in active.items():
                    v.grad = _mlx_to_torch(deriv[k], dtype, device)
                loss = _mlx_to_torch(value, dtype, device)
            score = float(loss.detach())
            grad = [p.grad.reshape(-1) for p in active.values() if p.grad is not None]
            if not math.isfinite(score) or not grad or not torch.isfinite(torch.cat(grad)).all():
                raise FloatingPointError("Nonfinite or disconnected band refinement. Original parameters retained.")
            if score < best:
                best = score
                state = {k:v.detach().clone() for k,v in active.items()}
            history.append(score)
            return loss

        for i in range(0, steps, 10):
            last = len(history)
            opt.param_groups[0]["max_iter"] = min(steps-i, 10)
            opt.step(closure)
            if len(history) <= last+1:
                break
    if best < history[0]:
        with torch.no_grad():
            for name, param in head.named_parameters():
                if name in state:
                    param.copy_(state[name])
    audit = _BandPathAudit()
    audit.observe(records)
    return dict(before=history[0], after=best, evaluations=len(history), updated=best < history[0],
                band_path=audit.report())


def _band_dispersion_term(pred, ref, mask, scale, *, inclusion=None):
    """Shift-invariant dispersion in the observed part of each band.

    Subtract only a k-independent bias within a band. Keep the absolute
    spectral objective alongside this term. No differences across path
    discontinuities or divisions by the distance to a repeated k point.
    """
    if inclusion is not None:
        # The k sampler only thins fully observed spectra.
        delta = (pred-ref)/scale
        centered = delta - (inclusion[:, None]*delta).sum(0, keepdim=True)
        return (inclusion[:, None]*_huber_elements(centered, 1., torch)).sum(0).mean()
    return _band_centered_term(torch.where(mask, pred-ref, 0.)/scale, mask, torch)


def _epc_reference_groups(pred, ref, mask, inputs, *, report=None):
    """Compare traces of the *same* reference multiplets, in squared eV.

    Row ids within each axis are arbitrary, not global quantum numbers.
    Averaging amplitudes (or only the DFPT side) would depend on the gauge
    when a predicted degeneracy is weakly split. Incomplete traces have
    no invariant meaning and are rejected before they affect the loss.
    """
    for key, dims in (("epc_initial_groups", (0, 3)), ("epc_final_groups", (0, 1, 2)),
                      ("epc_mode_groups", (1, 4))):
        if key not in inputs:
            continue
        ids = np.asarray(inputs[key])
        if ids.shape != tuple(pred.shape[i] for i in dims):
            raise ValueError(f"{key} does not cover the selected k/q/band/mode frame")
        _, group = np.unique(np.column_stack((np.arange(ids.size)//ids.shape[-1], ids.ravel())),
                             axis=0, return_inverse=True)
        group = group.reshape(-1)
        size = np.bincount(group)
        if len(size) == len(group):
            continue
        rest = tuple(i for i in range(pred.ndim) if i not in dims)
        order = dims+rest
        inv = tuple(np.argsort(order).tolist())
        idx = torch.as_tensor(group, device=pred.device, dtype=torch.long)
        shape = tuple(pred.shape[i] for i in order)
        counts = pred.new_tensor(size)[:, None]
        def reduce(x):
            a = x.permute(order).reshape(len(group), -1)
            v = a.new_zeros(len(size), a.shape[-1]).index_add_(0, idx, a)/counts
            return v[idx].reshape(shape).permute(inv)
        if not torch.equal(reduce(mask.to(pred)), mask):
            raise ValueError(f"{key} crosses an incomplete DFPT multiplet")
        pred, ref = reduce(pred), reduce(ref)
        if report is not None:
            report = reduce(report)
    return (pred, ref, report) if report is not None else (pred, ref)


def _epc_force_pair(record, out, g, pred, ref, mask, short_vertex=None):
    """Return a training intensity, target and unmodified observation in eV².

    D is the electronic perturbation in a mass-weighted normal coordinate.
    With E=hbar omega>0, |g|²=|D|² _PHONON_EV²/(2E). For comparable
    absolute errors in curvature lambda=E² the relative precision of 1/E
    scales as lambda². The weighted least-squares estimate of the length
    squared therefore uses (Ep³+Er³)/(Ep⁴+Er⁴). It has a finite tangent
    through zero curvature and uses only Er when Ep is unstable. There
    is no physical zero-point population of an imaginary mode.

    Er is available exclusively inside the paired loss. Public |g|,
    linewidth, phase and selection metrics always use model frequencies.
    """
    fit = pred
    if ("phonon_freq_mev" in record.targets and "phonon_modes" not in record.inputs and
            (short_vertex is not None or "epc_vertex_sq" in out)):
        energy, observed = record.targets["phonon_freq_mev"]
        if energy.shape != (pred.shape[1], pred.shape[-1]):
            raise ValueError("EPC derivatives and frequencies must use identical mode slots")
        good = observed & (energy > 0.)
        if np.any(good):
            vertex = (short_vertex if short_vertex is not None else
                      out["epc_vertex_sq"][g][tuple(slice(z) for z in pred.shape)])
            if vertex.shape != pred.shape:
                raise ValueError("Incomplete measured electronic window in the force vertex")
            actual = out["phonon_freq_mev"][g, :pred.shape[1], :pred.shape[-1]].clamp_min(0.)
            used = _barray(np.where(good, energy, 1.), pred, torch)
            # Normalize in meV before taking powers. The ratio is
            # homogeneous, so this common numerical scale cancels exactly.
            mag = torch.maximum(actual, used).detach()
            x, y = actual/mag, used/mag
            zpf = (.5e3*_PHONON_EV**2/mag)*(x**3+y**3)/(x**4+y**4)
            resolved = vertex*zpf[None, :, None, None, :]
            if np.all(good):
                fit = resolved
            else:
                paired = torch.as_tensor(good, device=pred.device)[None, :, None, None, :]
                fit = torch.where(paired, resolved, pred)
    parts = _epc_reference_groups(fit, ref, mask, record.inputs, report=None if fit is pred else pred.detach())
    return (*parts, parts[0].detach()) if len(parts) == 2 else parts

def _epc_amplitude_pair(signal, reference):
    """Stabilise the square-root adjoint at a predicted selection-rule zero.

    Intensities are in eV^2. Add 1% of the *observed* intensity to
    both sides, rescale and compensate the slope in the residual. The
    minimum and the local amplitude curvature at positive reference are
    unchanged. Zero labels retain full sensitivity down to the numerical
    floor. No broadening enters the reported |g|, phase or scattering.
    """
    share = .01
    gain = 1.+share
    amp = ((signal+share*reference)/gain+1.e-18).sqrt()
    obs = (reference+1.e-18).sqrt()
    return amp, obs, gain


@functools.lru_cache(maxsize=512)
def _geometric_q_actions(lattice, periodic, positions, species, tol=1.e-5, *, matrices=False):
    """Fractional point actions of the decorated lattice. Verify against the full grid before fitting.

    Complete nonperiodic axes orthogonally with enough room for the
    centered motif. Test every candidate on the original sites without
    allowing a wrap through vacuum. No magnetic symmetry or time reversal
    is presumed. Absence of an optional symmetry analysis is not evidence
    for an independent direction.
    """
    try:
        import spglib
    except ImportError:
        return None
    from scipy.spatial import cKDTree
    p = np.asarray(periodic, bool)
    xyz = np.frombuffer(positions, np.float64).reshape(-1, 3)
    z = np.frombuffer(species, np.int64)
    cell = np.frombuffer(lattice, np.float64).reshape(3, 3).copy()
    if not p.any() or not len(z) or len(z) != len(xyz):
        return None
    xyz = xyz-xyz.mean(0)
    if not p.all():
        _, singular, basis = np.linalg.svd(cell[p], full_matrices=True)
        if singular[-1] <= tol:
            return None
        space = basis[p.sum():]
        cell[~p] = space * (2.*np.ptp(xyz@space.T, axis=0).max()+10.)
    if abs(np.linalg.det(cell)) <= tol**3:
        return None
    frac = xyz@np.linalg.inv(cell)
    ops = spglib.get_symmetry((cell, frac, z), symprec=tol)
    if not ops:
        return None

    def periodic_box(x):
        y = x.copy()
        y[:, p] %= 1.
        y[:, ~p] += .5
        return np.minimum(y, np.nextafter(1., 0.))
    tree = cKDTree(periodic_box(frac), boxsize=1.)
    valid, actions = set(), []
    for r, t in zip(ops["rotations"], ops["translations"]):
        if r[~p][:, p].any() or r[p][:, ~p].any():
            continue
        op = tuple(np.rint(np.linalg.inv(r)[p][:, p]).astype(int).ravel())
        if not matrices and op in valid:
            continue
        moved = frac@r.T+t
        moved[:, ~p] -= (moved-frac).mean(0)[~p]
        # Verify bijection, species and Cartesian residual. Periodic
        # copies are interchangeable only along periodic generators.
        _, ix = tree.query(periodic_box(moved))
        if len(np.unique(ix)) != len(z) or not np.array_equal(z, z[ix]):
            continue
        delta = moved-frac[ix]
        delta[:, p] -= np.rint(delta[:, p])
        if np.linalg.norm(delta@cell, axis=1).max() <= tol:
            valid.add(op)
            if matrices:
                R = cell.T@r@np.linalg.inv(cell.T)
                if not np.allclose(R.T@R,np.eye(3),atol=5.e-11,rtol=0.):
                    return None
                shift = np.rint(moved-frac[ix]).astype(np.int64)
                actions.append((r,R,ix,shift))
        elif matrices:
            return None
    if matrices:
        return tuple(actions) if actions else None
    return tuple(sorted(valid)) if valid else None


def _geometric_q_orbits(q, cell, axes, positions, species, *, tolerance=None):
    """Orbit labels for a supplied non-Gamma mesh, independent of its ordering."""
    from scipy.spatial import cKDTree
    flags = np.asarray(axes, bool)
    d = int(flags.sum())
    actions = _geometric_q_actions(np.asarray(cell, np.float64).tobytes(), tuple(flags),
                                   np.asarray(positions, np.float64).tobytes(),
                                   np.asarray(species, np.int64).tobytes(),
                                   tol=1.e-5 if tolerance is None else tolerance)
    if actions is None:
        return None
    points = np.asarray(q)[:, flags]
    def wrap(x):
        return np.minimum(x % 1., np.nextafter(1., 0.))
    tree = cKDTree(wrap(points), boxsize=1.)
    label = np.full(len(points), len(points))
    for op in actions:
        moved = points @ np.asarray(op).reshape(d, d)
        dist, other = tree.query(wrap(moved), p=np.inf)
        hit = dist < (1.e-8 if tolerance is None else tolerance)
        # The full point group was enumerated. Use the smallest image
        # actually present, including repeated mesh points.
        label[hit] = np.minimum(label[hit], other[hit])
    if (label == len(points)).any():
        return None
    return np.unique(label, return_inverse=True)[1].reshape(-1)


@torch.no_grad()
def _phonon_star_diagnostics(stats, batch, cfg, g, pred, ref, observed, host):
    q, cell, axes = _phonon_grid_rows(batch, g, cfg, len(pred), host)
    support = np.all(observed, axis=1) & (np.max(np.abs(q-np.rint(q)), axis=1) > 1.e-8)
    if not axes.any() or not support.any():
        return
    if "star_inputs" not in host:
        positions = getattr(batch, "positions", None)
        kind = next((getattr(batch, key) for key in ("atomic_numbers", "z", "atom_types")
                     if getattr(batch, key, None) is not None), None)
        host["star_inputs"] = None if kind is None or positions is None else (
            _mlx_numpy_of(positions), _mlx_numpy_of(kind).reshape(-1))
    labels = None
    if host["star_inputs"] is not None:
        nodes = slice(host["ptr"][g], host["ptr"][g+1])
        positions, kind = host["star_inputs"]
        labels = _geometric_q_orbits(q[support], cell, axes, positions[nodes], kind[nodes])
    def log(name, value):
        stats.setdefault("phonon_"+name, []).append(value)
    log("star_coverage", pred.new_tensor(float(labels is not None)))
    if labels is None:
        return
    size = int(np.max(labels))+1
    log("non_gamma_stars", pred.new_tensor(float(size)))
    log("multiple_stars", pred.new_tensor(float(size > 1)))
    if len(labels) < 2:
        return
    ix = torch.as_tensor(labels, device=pred.device, dtype=torch.long)
    mask = torch.as_tensor(support, device=pred.device)
    def average(x):
        return scatter_mean(x[mask], ix, dim_size=size)
    truth, estimate = average(ref), average(pred)
    if len(labels) > size:
        spread = (ref[mask]-truth[ix]).square().mean().sqrt()
        log("intra_star_rms", spread)
    if size > 1:
        # Equal weight per geometric star. Compare sorted spectra,
        # without identifying eigenvectors or inferring mode continuity.
        y = truth-truth.mean(0)
        delta = estimate-estimate.mean(0)-y
        log("inter_star_rms", delta.square().mean().sqrt())
        log("ref_inter_star_rms", y.square().mean().sqrt())


@torch.no_grad()
def _dispersion_diagnostics(stats, kind, prediction, target, observed, mask):
    """Only within-column variations matter. A flat response scores zero.

    Agreement = 1 - MSE / E[MSE after a random within-column permutation].
    It is bounded by +/-1 and retains the sign of the cross-power. Report
    both widths too: copying a scaled target is not perfect agreement.
    """
    if prediction.shape[0] < 2 or not (observed.sum(0) > 1).any():
        return
    ref, estimate, weight = _dispersion_profiles(target, prediction, mask, torch)
    error = estimate-ref
    a, b, d = ((weight*x.square()).sum() for x in (estimate, ref, error))
    unit = "ev" if kind == "band" else "mev"
    ref_abs, mae = (weight*ref.abs()).sum(), (weight*error.abs()).sum()
    stats.setdefault(f"{kind}_flat_reference_mae_{unit}", []).append(ref_abs)
    stats.setdefault(f"{kind}_dispersion_mae_{unit}", []).append(mae)
    total = a+b
    # A constant pair has zero power, so there is no evidence of tracking.
    positive = total > torch.finfo(total.dtype).tiny
    agreement = (total-d)/torch.where(positive, total, torch.ones_like(total))
    stats.setdefault(kind+"_dispersion_pred_rms", []).append(a.sqrt())
    stats.setdefault(kind+"_dispersion_ref_rms", []).append(b.sqrt())
    stats.setdefault(kind+"_dispersion_agreement", []).append(torch.where(positive, agreement, 0.))
    # A perfectly flat reference has no direction and no improvable
    # centered error. Exclude it from these two denominators.
    if bool(b > torch.finfo(b.dtype).tiny):
        size = a.sqrt()*b.sqrt()
        cosine = .5*(total-d)/torch.where(size > 0., size, torch.ones_like(size))
        stats.setdefault(kind+"_dispersion_cosine", []).append(
            torch.where(size > 0., cosine.clamp(-1., 1.), 0.))
        stats.setdefault(kind+"_dispersion_beats_flat", []).append((d < b).to(b.dtype))
        stats.setdefault(kind+"_dispersion_beats_flat_mae", []).append((mae < ref_abs).to(b.dtype))


@torch.no_grad()
def _band_shape_diagnostics(stats, prediction, target, observed, mask, inputs, *, values=None):
    """Separate an energy-origin error from splitting and k dispersion.

    Match the raw per-cell MAE measure. No fit, gauge correction or
    validation vote is applied to the supervised spectrum. A column with
    only one measured k point carries no information about dispersion.
    """
    delta = (prediction-target).masked_fill(~mask, 0.)
    counts = mask.sum(0).to(delta.dtype)
    shift = delta.sum()/counts.sum().clamp_min(1.)
    stats.setdefault("band_offset_ev", []).append(shift.abs())
    stats.setdefault("band_shape_mae_ev", []).append((delta-shift)[mask].abs().mean())
    if (observed.sum(0) > 1).any():
        _dispersion_diagnostics(stats, "band", prediction, target, observed, mask)
    # Signed overlap survives clipping of the reported gap to zero.
    # Missing extrema would bias this diagnostic, even with a single hole.
    occ = int(inputs.get("n_occupied", 0))
    if occ:
        ids = np.asarray(inputs.get("band_indices", np.arange(prediction.shape[1])))
        v, c = np.flatnonzero(ids == occ-1), np.flatnonzero(ids == occ)
        if len(v) == len(c) == 1 and observed[:, [v[0], c[0]]].all():
            def signed(x):
                return x[:, int(c[0])].amin()-x[:, int(v[0])].amax()
            stats.setdefault("band_signed_path_mae_ev", []).append((signed(prediction)-signed(target)).abs())
    mu = inputs.get("fermi_ev")
    if mu is not None:
        raw = _mlx_numpy_of(target) if values is None else values
        close = observed & (np.abs(raw-float(mu)) <= 2.)
        if np.any(close):
            hits = torch.as_tensor(close, device=target.device)
            stats.setdefault("band_fermi_mae_ev", []).append(delta[hits].abs().mean())


def _quantum_loss(out, batch, cfg, *, training=False, model=None):
    """One structure, one vote per observed observable, including ragged grids.

    The same scalar objective drives Torch and the MLX autograd bridge. Never
    regress individual eigenvectors. Optional reference vectors define a
    coherent subspace loss in addition to spectral supervision.
    """
    records = _quantum_records(batch)
    if not records or cfg.mode == "base" or "eigenvalues_k" not in out:
        return None, {}
    scales = VALIDATION_MAE_SCALES
    mapping = dict(band_eigenvalues_ev="eigenvalues_k", band_gap_ev="band_gap_ev",
                   band_direct_gap_ev="band_direct_gap_ev", hamiltonian_realspace_ev="H_realspace",
                   overlap_realspace="S_realspace", epc_g_mev="g_mnnu_sq",
                   phonon_freq_mev="phonon_freq_mev", electron_linewidth_mev="electron_linewidth")
    terms, stats, host = {}, {}, {}
    # An independent select for every row scatters into the full padded
    # grid in each backward. Unbind once, keeping ragged masks per record.
    pieces = {key: out[key].unbind(0) for key in mapping.values()
              if key in out and key not in ("H_realspace", "S_realspace") and torch.is_tensor(out[key])}
    weight = {name: _quantum_weight(cfg, name) for name in ("w_band_hamiltonian", "w_epc", "w_epc_gamma")}
    for g, record in enumerate(records):
        if not record.targets:
            continue
        inputs = record.inputs
        n = int(batch.ptr[g+1]-batch.ptr[g])
        bands = n*out["H_realspace"].shape[1]
        if "active_shells" in inputs:
            active = _OrbitalSupport.shells(inputs["active_shells"],n,_orbital_shells(inputs["orbital_basis"]),inputs["enable_soc"])
            if active is not None:
                bands = len(active.ids)
        for name, (value, bits) in record.targets.items():
            if not np.any(bits):
                continue
            key = mapping[name]
            if key not in out:  # explicit deselection of the EPC socket
                continue
            epc = name in _EPC_TARGETS.values()
            w = weight["w_epc" if epc else "w_band_hamiltonian"]
            if key in ("H_realspace", "S_realspace"):
                pred = out[key][_quantum_block_rows(out, batch, g, record, name)]
                if pred.shape != value.shape:
                    raise ValueError(f"{key} needs matching orbital blocks and a block_index for sparse labels")
            else:
                pred = pieces[key][g] if key in pieces else out[key][g]
                if key in ("band_gap_ev", "band_direct_gap_ev") and not bool(out["band_teacher_mask"][g]):
                    raise ValueError("A band-gap label requires n_occupied or unambiguous occupied eigenvalues")
                nk = len(inputs["k_points"]) if "k_points" in inputs else (
                    int(getattr(cfg.model, "k_path", None) or 1) if batch.pbc.reshape(-1, 3)[g].any() else 1)
                nq = len(inputs["q_points"]) if "q_points" in inputs else int(getattr(cfg.model, "q_grid", None) or 1)**int(batch.pbc.reshape(-1, 3)[g].sum())
                modes = inputs["phonon_modes"].shape[1] if "phonon_modes" in inputs else 3*n
                nb = len(inputs["band_indices"]) if "band_indices" in inputs else bands
                ni = len(inputs["epc_initial_bands"]) if "epc_initial_bands" in inputs else bands
                nf = len(inputs["epc_final_bands"]) if "epc_final_bands" in inputs else bands
                pred = _quantum_select_columns(key, pred, inputs)
                width_shape = (nk, ni)
                if key == "electron_linewidth":
                    if "temperature_grid_k" in inputs:
                        width_shape = (nk, len(inputs["temperature_grid_k"]), ni)
                    elif pred.ndim == 3:
                        pred = pred[:, 0]  # scalar T in a mixed batch
                expected = {"eigenvalues_k": (nk, nb), "g_mnnu_sq": (nk, nq, nf, ni, modes),
                            "electron_linewidth": width_shape, "phonon_freq_mev": (nq, modes)}.get(key, ())
                if value.shape != expected or len(expected) != pred.ndim or any(
                        size > dim for size, dim in zip(expected, pred.shape)):
                    raise ValueError(f"{name} row {g} expected {expected}, got {value.shape}, output {tuple(pred.shape)}")
                pred = pred[tuple(slice(size) for size in value.shape)]
                short_vertex = None
                if key == "g_mnnu_sq" and record.epc_range == "short":
                    # A dipole-subtracted vertex is not evidence for Z*=0.
                    # Keep the predicted total and its interference for linewidths.
                    omega = out["phonon_freq_mev"][g, :nq, :modes]/1000.
                    pos = omega > 0.
                    zpf2 = torch.where(pos, .5*_PHONON_EV**2/torch.where(pos, omega, torch.ones_like(omega)),
                                       torch.zeros_like(omega))
                    short = out["deformation_potential"][g, :nk, :nq, :bands, :bands, :modes]
                    short_vertex = _quantum_select_columns(key, short, inputs).square()
                    pred = short_vertex*zpf2[None, :, None, None, :]
            ref = torch.as_tensor(value, dtype=pred.dtype, device=pred.device)
            mask = torch.as_tensor(bits, dtype=torch.bool, device=pred.device)
            if name != "epc_g_mev":
                diff = (pred-ref)[mask]
            if name == "epc_g_mev":
                pred, ref, measured = _epc_force_pair(record, out, g, pred, ref, mask, short_vertex)
                diff = 1000.*(measured[mask].clamp_min(0.).sqrt()-ref[mask].sqrt())
                amp, obs_amp, gain = _epc_amplitude_pair(pred[mask], ref[mask])
                residual = gain*(torch.asinh(amp*(1000./scales[name])) -
                                 torch.asinh(obs_amp*(1000./scales[name])))
            elif name == "phonon_freq_mev":
                residual, ref = _phonon_frequency_term(out, batch, cfg, model, g, pred, ref, mask, bits,
                                                       scales[name], stats, host)
                if not training:
                    _dispersion_diagnostics(stats, "phonon", pred, ref, bits, mask)
                    _phonon_star_diagnostics(stats, batch, cfg, g, pred, ref, bits, host)
                diff = (pred-ref)[mask]
            elif name == "band_gap_ev":
                # A physically reported metallic gap is zero, but training a
                # positive gap on overlapping bands must still push CBM up
                # and VBM down. A genuine metal is not forced to open a gap.
                signed = out["cbm_ev"][g]-out["vbm_ev"][g]
                residual = (torch.where(ref > 0., signed, pred)-ref)[mask]/scales[name]
            elif name == "electron_linewidth_mev":
                residual = torch.asinh(pred[mask]/scales[name])-torch.asinh(ref[mask]/scales[name])
            else:
                residual = diff/scales[name]
            stats.setdefault(name, []).append(diff.detach().abs().mean())
            if name == "band_eigenvalues_ev":
                stats.setdefault("band_rms_ev", []).append(diff.detach().square().mean().sqrt())
                if not training:
                    _band_shape_diagnostics(stats, pred, ref, bits, mask, inputs, values=value)
            if name == "epc_g_mev" and record.phase_target is not None:
                purity, active = record.phase_target
                if np.any(active):
                    if "epc_purity" not in out:
                        raise ValueError("Complex EPC supervision requires coherent vertex contractions")
                    coh = out["epc_purity"][g, :nk, :nq]
                    keep = torch.as_tensor(active, device=coh.device)
                    delta = coh[keep]-torch.as_tensor(purity, device=coh.device, dtype=coh.dtype)[keep]
                    stats.setdefault("epc_purity_mae", []).append(delta.detach().abs().mean())
                    if w > 0.:
                        if record.force_purity is not None and "epc_force_purity" in out:
                            force_obs = _barray(record.force_purity, coh, torch)[keep]
                            force_diff = out["epc_force_purity"][g, :nk, :nq][keep]-force_obs
                            delta = torch.where(force_obs.sum(-1, keepdim=True) > 0., force_diff, delta)
                        terms.setdefault("epc_purity", []).append(w*torch.nn.functional.smooth_l1_loss(
                            delta, torch.zeros_like(delta), beta=.1))
            if w > 0.:
                if name == "band_eigenvalues_ev":
                    inclusion = inputs.get("_k_inclusion_weight")
                    if inclusion is not None:
                        weights = torch.as_tensor(inclusion, dtype=pred.dtype, device=pred.device)
                        inclusion = weights/weights.sum()
                    delta = torch.where(mask, pred-ref, 0.)/scales[name]
                    term = _band_spectral_distance(delta, mask, torch, inclusion=inclusion)
                    term = term + _frontier_shape(delta, mask, inputs, torch, inclusion=inclusion)
                    density = _band_resolvent_measure(value, bits, inputs)
                    if density is not None:
                        term = term + _band_resolvent_term(delta, _barray(density, pred, torch), torch)
                    term = term + .5*_band_dispersion_term(pred, ref, mask, scales[name], inclusion=inclusion)
                    term = term + _band_dispersion_alignment(pred, ref, mask, scales[name], torch, inclusion=inclusion)
                    if inclusion is None or "_k_pair_sample" in inputs:
                        plan = _band_change_plan(inputs.get("k_points"), bits, batch.cell.reshape(-1,3,3)[g],
                                                 batch.pbc.reshape(-1,3)[g], pred, torch,
                                                 sample=inputs.get("_k_pair_sample"))
                        if plan is not None:
                            term = term + _band_change_term(delta, plan, torch)
                    mu = _band_fermi_reference(record)
                    if mu is not None:
                        term = term + _band_fermi_penalty(out["vbm_ev"][g], out["cbm_ev"][g],
                                                         mu, scales[name], torch)
                elif name == "phonon_freq_mev" and not residual.numel():
                    # A one-site Gamma-only observation has no internal mode.
                    continue
                else:
                    term = torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), beta=1.)
                if name in ("band_gap_ev", "band_direct_gap_ev") and "band_eigenvalues_ev" in record.targets:
                    # Edge losses are sparse extrema of the very same
                    # spectrum. Allocate a joint edge budget proportional to
                    # 1/sqrt(observed bands), preserving fine gap resolution.
                    observed = record.targets["band_eigenvalues_ev"][1]
                    balance = _band_edge_balance(observed)
                    term = balance*torch.nn.functional.smooth_l1_loss(
                        residual, torch.zeros_like(residual), beta=.5)
                if name == "epc_g_mev":
                    # Give strong modes a linear tail as well as log resolution
                    # for weak modes. The normalization uses observations only.
                    scale = ref[mask].mean().sqrt().clamp_min(scales[name]*1e-3)
                    linear = torch.nn.functional.smooth_l1_loss(gain*amp/scale, gain*obs_amp/scale, beta=.15)
                    term = .5*(term+linear)
                terms.setdefault(name, []).append(w*term)
            if w > 0. and key == "eigenvalues_k" and "eigenvectors" in inputs:
                vectors = torch.as_tensor(inputs["eigenvectors"], dtype=pred.dtype, device=pred.device)
                if vectors.shape != (nk, bands, nb, 2):
                    raise ValueError("Eigenvectors must be [K, orbitals, bands, 2] in column convention")
                blocks = []
                for k in range(nk):
                    valid = mask[k]
                    if bool(valid.any()):
                        blocks.append(block_wavefunction_alignment_loss(
                            out["H_k"][g, k, :bands, :bands], out["S_k"][g, k, :bands, :bands],
                            vectors[k, :, valid, :], ref[k, valid], fermi=inputs.get("fermi_ev"))/valid.sum())
                if blocks:
                    terms.setdefault("band_gwa", []).append(w*torch.stack(blocks).mean())
        if training and record.epc and "epc_gamma_loss" in out and weight["w_epc"]*weight["w_epc_gamma"] > 0.:
            terms.setdefault("epc_gamma", []).append(weight["w_epc"]*weight["w_epc_gamma"]*out["epc_gamma_loss"][g])
    totals = [torch.stack(items).mean() for items in terms.values()]
    values = _host_reductions([torch.stack(items).sum() for items in stats.values()]+totals)
    metrics = {name: (value, len(stats[name])) for name, value in zip(stats, values)}
    for name, value in zip(terms, values[len(stats):]):
        metrics["objective_"+name] = (value*len(terms[name]), len(terms[name]))
    return (sum(totals) if totals else None), metrics
