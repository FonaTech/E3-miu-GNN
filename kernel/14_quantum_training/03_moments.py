

def _moment_response_design(batch, model, points, masses, xp, *, workspace):
    """Affine map from the present species' coefficients to D(q), E, F, dE/dε.

    Use the primitive-cell phase convention of ExactADSupercellEngine.
    Internal-coordinate and cell derivatives act on both endpoints of a
    bond, including a neighbour in a different image of the centre.
    """
    radius = model.ground.moment_cutoff
    types, species = np.unique(_mlx_numpy_of(batch.atom_types).reshape(-1), return_inverse=True)
    species = species.reshape(-1)
    n, d, p = len(species), 3*len(species), len(types)*_MOMENT_COUNT
    # Bound the additional dense normal equations and design workspace.
    # Larger problems use the streaming matrix-free training path.
    need = 8*(6*len(points)*d*d*p+8*p*p+12*d*d*_MOMENT_COUNT)
    if need > workspace:
        raise MemoryError("Dense curvature polish exceeds workspace. Use w_dynamical_matrix with HVP probes.")
    geom = PeriodicGeometry.from_batch(batch)
    idx, offsets = _moment_topology(batch, radius, model.ground.core.r_max)
    src, dst = _mlx_numpy_of(idx)
    offsets = _mlx_numpy_of(offsets)
    positions = _mlx_numpy_of(batch.positions)
    vec = positions[dst]-positions[src]+offsets@_mlx_numpy_of(batch.cell).reshape(3, 3)
    project = _mlx_numpy_of(geom.parallel)[0]
    phi, jac, hess = _moment_edge_jet(vec, radius, xp)
    tri = np.triu_indices(_MOMENT_RADIAL)
    weight = .1*np.where(tri[0] == tri[1], 1., math.sqrt(2.))
    blocks = (slice(0, 1), slice(1, 4), slice(4, 9))
    def pack(x):
        return weight*x[..., tri[0], tri[1]]
    design = np.zeros((len(points), d, d, p), dtype=np.complex128)
    energy = np.zeros((len(types), p))
    force = np.zeros((n, 3, p))
    strain = np.zeros((3, 3, p))
    for i, kind in enumerate(species):
        ids = np.flatnonzero(src == i)
        if not len(ids):
            continue
        span = slice(kind*_MOMENT_COUNT, (kind+1)*_MOMENT_COUNT)
        base = phi[ids].sum(0)
        def linear(z):
            parts = [.5*z[..., 0]]
            for a in blocks:
                part = z[..., a]@base[:, a].T
                parts.append(pack(part+part.swapaxes(-2, -1)))
            return np.concatenate(parts, -1)
        energy[kind, span] += np.concatenate([.5*base[:, 0]]+
            [pack(base[:, a]@base[:, a].T) for a in blocks])
        grad = linear(jac[ids].transpose(0, 3, 1, 2))
        force[i, :, span] += grad.sum(0)
        np.add.at(force[:, :, span], dst[ids], -grad)
        strain[:, :, span] += np.einsum("ea,ebp->abp", vec[ids], grad)
        diagonal = linear(hess[ids].transpose(0, 3, 4, 1, 2)).reshape(len(ids), -1)
        # The direct second derivative and the outer product of two first
        # derivatives both contribute. Omitting the latter breaks the
        # acoustic slopes even when the pair-force fit is excellent.
        for iq, point in enumerate(points):
            incidence = np.zeros((len(ids), n), dtype=np.complex128)
            incidence[:, i] = -1.
            incidence[np.arange(len(ids)), dst[ids]] += np.exp(2j*math.pi*(offsets[ids]@point))
            incidence /= np.sqrt(masses)[None, :]
            sums = incidence.T@jac[ids].reshape(len(ids), -1)
            j = sums.reshape(n, _MOMENT_RADIAL, 9, 3).transpose(0, 3, 1, 2).reshape(d, _MOMENT_RADIAL, 9)
            coeff = incidence[:, :, None].conj()*incidence[:, None, :]
            diag = (coeff.reshape(len(ids), -1).T@diagonal).reshape(n, n, 3, 3, -1)
            value = diag.transpose(0, 2, 1, 3, 4).reshape(d, d, -1)
            for il, a in enumerate(blocks):
                x = np.einsum("rnc,smc->rsnm", j[..., a].conj(), j[..., a], optimize=True)
                start = _MOMENT_RADIAL+il*len(weight)
                value[..., start:start+len(weight)] += pack(x+x.swapaxes(-2, -1))
            design[iq, :, :, span] += value
    strain = np.einsum("ij,jkp,kl->ilp", project, .5*(strain+strain.swapaxes(0, 1)), project)
    return types, np.stack((design.real, design.imag), axis=-2), energy, force, strain


def _moment_constrained_update(design, residual, constraints, rhs, ridge):
    """Rank-revealing elimination of the acoustic/stationarity constraints.

    Translation, torque, vacuum directions and point symmetries can all
    produce redundant rows. Discard null vectors, never a finite target.
    """
    u, s, vh = np.linalg.svd(constraints, full_matrices=constraints.shape[0] < constraints.shape[1])
    rank = int(np.count_nonzero(s > max(1.e-12*s[0], 1.e-13)))
    part = vh[:rank].T@((u[:, :rank].T@rhs)/s[:rank])
    null = vh[rank:].T
    if np.max(np.abs(constraints@part-rhs)) > 1.e-9*max(1., np.max(abs(rhs))):
        raise ValueError("The site symmetry or moment span is incompatible with the requested strain work")
    a = design.reshape(-1, design.shape[-1])
    t = a@null
    target = residual.reshape(-1)-a@part
    if t.shape[1]:
        # Solve the smaller system. Positive ridge bounds coefficients in
        # directions poorly sampled by the measured q grid.
        dual = t.shape[0] < t.shape[1]
        gram = t@t.T if dual else t.T@t
        damping = ridge**2*len(design)
        gram.flat[::len(gram)+1] += damping
        # Evaluate the normal residual through the original design. Do not
        # let formation of A^T A amplify rounding in weak force directions.
        try:
            def solve(b):
                y = np.linalg.solve(gram, b if dual else t.T@b)
                return t.T@y if dual else y
            fit = solve(target)
            normal = t.T@(target-t@fit)-damping*fit
            if dual:
                fit += (normal-solve(t@normal))/damping
            else:
                fit += np.linalg.solve(gram, normal)
            if not np.isfinite(fit).all() or np.linalg.norm(fit)*math.sqrt(damping) > np.linalg.norm(target):
                raise np.linalg.LinAlgError("Unresolved regularization")
        except np.linalg.LinAlgError:
            left, sv, right = np.linalg.svd(t, full_matrices=False)
            fit = right.T@((sv/(sv**2+damping))*(left.T@target))
        part += null@fit
    return part, rank


def _moment_observables(net, graph, points, masses, backend):
    state = net(graph, compute_forces=True, compute_stress=True,
                compute_stress_components=True, use_response_terms=False)
    geom = PeriodicGeometry.from_batch(graph)
    rank = int(geom.dimension.item())
    work = np.zeros((3, 3))
    if rank:
        key = ("", "stress_wire", "stress_sheet", "stress")[rank]
        sig = _mlx_numpy_of(state[key])[0]
        if rank == 2:
            sig = sig/_L1_EV_PER_ANGSTROM2_TO_N_PER_M
        p = _mlx_numpy_of(geom.parallel)[0]
        work = p@sig@p*float(geom.measure().item())
    tape = ExactADSupercellEngine(net, graph, engine=backend, _energy_only=True, _phonon_points=points)
    dyn = np.stack([_mlx_numpy_of(_epc_dynamical_matrix(tape, q, masses)) for q in points])
    return dyn, float(state["energy"].detach().item()), _mlx_numpy_of(state["forces"]), work


def _moment_acoustic_metric(design, residual, graph, points, masses, q0):
    """Condition the small real linear system identically for both AD backends.

    In a cell-periodic gauge a smooth physical displacement has site phase
    exp(+i q.r_i). In mass coordinates its translation projector is P=TT*,
    T_i=sqrt(m_i/M) exp(+i q.r_i) I_3. The acoustic-acoustic and mixed
    short-range blocks scale as q² and q in an unloaded bulk crystal.
    Apply W X W with W=I+(s-1)P to both sides of the regression, never
    to the predicted dynamical matrix. This is a bounded weight, not an
    assumed dispersion law for a low-dimensional flexural mode.
    """
    if not math.isfinite(q0) or q0 < 0.:
        raise ValueError("acoustic_q0 must be nonnegative in inverse angstrom")
    axes = _mlx_numpy_of(graph.pbc).reshape(3).astype(bool)
    if q0 == 0. or not axes.any():
        return design, residual
    cell = _mlx_numpy_of(graph.cell).reshape(3, 3)
    pos = _mlx_numpy_of(graph.positions)
    # Inside this inscribed sphere every active fractional component
    # lies strictly within (-1/2,1/2), including for skew primitive cells.
    q0 = min(q0, math.pi/np.linalg.norm(cell[axes], axis=1).max())
    waves = (points-np.rint(points)) @ _epc_reciprocal(cell, axes)
    norms = np.linalg.norm(waves, axis=1)
    selected = np.flatnonzero((norms > 1.e-12) & (norms < q0))
    if not len(selected):
        return design, residual
    mass = np.asarray(masses, dtype=float).reshape(-1)
    if mass.shape != (len(pos),) or not np.isfinite(mass).all() or not (mass>0.).all():
        raise ValueError("Acoustic weights require a positive finite mass for every site")
    weight = np.sqrt(mass/mass.sum())
    n = len(mass)
    coefficients, values = design.copy(), residual.copy()
    for i in selected:
        phase = weight*np.exp(1j*(pos@waves[i]))
        # Bound amplification of absolute Fourier and label roundoff.
        gain = min(50., q0/norms[i])-1.
        def condition(a):
            for lo in range(0, a.shape[-1], 32):
                sub = a[..., lo:lo+32]
                x = (sub[..., 0, :]+1j*sub[..., 1, :]).reshape(n,3,n,3,-1)
                left = np.einsum("i,iajbp->ajbp", phase.conj(), x)
                x += (gain*phase)[:, None, None, None, None]*left
                right = np.einsum("iajbp,j->iabp", x, phase)
                x += (gain*phase.conj())[None, None, :, None, None]*right[:, :, None]
                z = x.reshape(3*n, 3*n, -1)
                sub[..., 0, :], sub[..., 1, :] = z.real, z.imag
        condition(coefficients[i])
        condition(values[i, ..., None])
    return coefficients, values


def refine_dynamical_readout(model, batch, *, ridge=.0008, stress_free=False,
                              engine=None, workspace_mib=256, acoustic_q0=None):
    """Optional constrained short-range Hessian fit at ONE training geometry.

    Uses measured mass-normalized D(q) in eV/(amu Å²), never frequency
    labels alone. Set acoustic_q0 (Å⁻¹) only when small nonzero q points
    are resolved well enough to constrain the acoustic slopes. None or zero
    retains the original Frobenius fit. Default constraints preserve each
    species' total energy, all ionic forces
    and, by default, the projected strain work. Pass stress_free=True only
    for an independently established unloaded reference cell. The fit cannot
    certify other phases, finite displacements or unsampled phonon modes.
    Run after warm-up and before constructing the next optimizer. No other
    coefficients are changed. The ordinary matrix-free loss has no such
    dense-workspace requirement and applies to multi-structure training.
    """
    backend = engine or compute_engine()
    if backend not in ("torch", "mlx") or (backend == "mlx" and not _mlx_is_available()):
        raise ValueError("Choose Torch or an available native MLX backend")
    if not all(math.isfinite(t) and t > 0. for t in (ridge, workspace_mib)):
        raise ValueError("Expected positive finite ridge and workspace_mib")
    if not isinstance(stress_free, (bool, np.bool_)):
        raise ValueError("stress_free must be an explicit boolean")
    q0 = float(acoustic_q0) if acoustic_q0 is not None else 0.
    if not math.isfinite(q0) or q0 < 0.:
        raise ValueError("acoustic_q0 must be nonnegative in inverse angstrom")
    _require_curvature_cutoff(model.cfg, "Dynamical readout refinement")
    param = getattr(model.ground, "moment_coefficients", None)
    if param is None or not param.requires_grad or model.training or len(batch.ptr) != 2:
        raise ValueError("Use model.eval(), an unfrozen pes_moment_cutoff readout and one training crystal")
    records = _quantum_records(batch)
    if not records or len(records) != 1 or records[0].dynamical_target is None:
        raise ValueError("No observed short-range dynamical matrices")
    label, mask, reference = records[0].dynamical_target
    _require_dynamical_range(batch, 0, model.cfg, reference)
    ids = np.flatnonzero(mask)
    values = np.asarray(label)[ids]
    points = np.asarray(records[0].inputs["q_points"], dtype=float)[ids]
    n = int(batch.ptr[-1])
    if not len(ids) or values.shape != (len(ids), 3*n, 3*n, 2) or not np.isfinite(values).all():
        raise ValueError("No compatible finite D(q) observations")
    masses = _phonon_site_masses(model, batch, 0, slice(0, n))
    if stress_free:
        for name in ("stress", "stress_wire", "stress_sheet"):
            weight = getattr(batch, name+"_weight", None)
            if weight is not None and (weight > 0).any() and _mlx_numpy_of(getattr(batch, name)).any():
                raise ValueError("stress_free cannot override measured stress")
    # A failed solve, mismatched Fourier convention, or poor fit must leave
    # all live parameters and the optimizer untouched.
    graph = batch.clone().detach().cpu().apply(
        lambda x: x.double() if torch.is_tensor(x) and x.is_floating_point() else x)
    net = copy.deepcopy(model).cpu().double()
    net.cfg.dtype = "float64"
    xp = torch if backend == "torch" else mx
    scope = nullcontext() if xp is torch else MLXEngine._Scope(mx.cpu)
    with compute_engine_scope(backend), scope, torch.enable_grad():
        types, design, energy, force, strain = _moment_response_design(
            graph, net, points, masses, xp, workspace=int(workspace_mib*2**20))
        init, e0, f0, w0 = _moment_observables(net, graph, points, masses, backend)
        p = design.shape[-1]
        c = np.vstack((energy, force.reshape(-1, p), strain.reshape(-1, p)))
        rhs = np.zeros(len(c))
        if stress_free:
            rhs[-9:] = -w0.ravel()
        weighted, residual = _moment_acoustic_metric(design, values-init, graph, points, masses, q0)
        update, rank = _moment_constrained_update(weighted, residual, c, rhs, ridge)
        del weighted, residual
        old = net.ground.moment_coefficients.detach().clone()
        new = old.clone()
        new[types] += torch.as_tensor(update.reshape(len(types), -1))
        # Include the actual deployment dtype in the prospective update.
        new = new.to(dtype=param.dtype).double()
        with torch.no_grad():
            net.ground.moment_coefficients.copy_(new)
        fitted, e1, f1, w1 = _moment_observables(net, graph, points, masses, backend)
        expected = design@_mlx_numpy_of((new-old)[types]).reshape(-1)
        delta = float(np.max(abs(fitted-init-expected)))
        stationarity = max(float(abs(e1-e0)), float(abs(f1-f0).max()),
                           float(abs(w1-(0. if stress_free else w0)).max()))
        tol = 1.e-9 if param.dtype == torch.float64 else 1.e-5
        if not (delta <= 1.e-9 and stationarity <= tol and np.isfinite(fitted).all()):
            raise FloatingPointError(f"Rejected Hessian update: D error {delta:g}, constraint residual {stationarity:g}")
    before = float(np.linalg.norm(init-values))
    after = float(np.linalg.norm(fitted-values))
    if after < before:
        with torch.no_grad():
            param.copy_(new.to(param))
    return dict(before=before, after=min(after, before), updated=after < before, q_points=len(ids),
                constraint_rank=rank, constraint_error=stationarity, matrix_error=delta,
                stress_free=bool(stress_free), update_norm=float(np.linalg.norm(update)))


def _phonon_grid_rows(batch, g, cfg, count, host):
    """Resolve the exact (possibly thinned) reciprocal grid used by the forward."""
    if "lattice" not in host:
        size = _batch_num_graphs(batch)
        raw_cell, raw_pbc = getattr(batch, "cell", None), getattr(batch, "pbc", None)
        axes = np.zeros((size, 3), bool) if raw_pbc is None else _mlx_numpy_of(raw_pbc).reshape(-1, 3).astype(bool)
        if raw_cell is None and axes.any():
            raise ValueError("A periodic phonon reference requires a cell")
        cells = (np.zeros((size, 3, 3)) if raw_cell is None else
                 _mlx_numpy_of(raw_cell).reshape(-1, 3, 3).astype(float))
        host["lattice"] = (cells, axes & (np.linalg.norm(cells, axis=-1) > 1.e-8))
    cells, periodic = host["lattice"]
    q = _epc_arrays(batch, "q_points", g, 2)
    if q is None:
        q = _default_phonon_grid(periodic[g], getattr(cfg.model, "q_grid", None))
    if q.shape != (count, 3) or np.any(np.abs(q[:, ~periodic[g]]) > 1.e-8):
        raise ValueError("Phonon targets need the corresponding periodic q mesh")
    return np.asarray(q, float), cells[g], periodic[g]


def _phonon_reference_charge(batch, g, nodes, host):
    """A measured full tensor can bound a loss, but never conditions a prediction."""
    direct = _epc_arrays(batch, "epc_born_input", g, 3)
    if direct is not None:
        if direct.shape != (nodes.stop-nodes.start, 3, 3):
            raise ValueError("One 3x3 Born tensor per atom is required")
        return direct
    if "charges" not in host:
        bec = getattr(batch, "bec", None)
        if bec is None or getattr(batch, "bec_weight", None) is None:
            host["charges"] = None
        else:
            w = _expanded_property_weight(batch, "bec", bec, atomwise=True)
            valid = (_mlx_numpy_of(w).reshape(len(bec), -1) > 0.).all(axis=1)
            host["charges"] = (_mlx_numpy_of(bec).reshape(-1, 3, 3), valid)
    labels = host["charges"]
    if labels is None or not labels[1][nodes].all():
        return None
    a = labels[0][nodes]
    if not np.isfinite(a).all():
        raise ValueError("Non-finite active Born tensors in phonon trace supervision")
    return a


def _phonon_reference_screening(batch, g, rank, host):
    """Loss-only information about the electronic susceptibility, never a model input.

    In bulk the vacuum identity is already in epsilon_inf. For lower ranks
    the reduced polarizability is the increment itself. A partial tensor
    cannot be completed by assigning zeros to unobserved off-diagonal entries.
    """
    key = "static_polarizability_reduced"
    if key not in host:
        value = getattr(batch, key, None)
        if value is None:
            host[key] = None
        else:
            a = _mlx_numpy_of(value).reshape(-1, 3, 3).astype(float, copy=False)
            raw = getattr(batch, key+"_mask", None)
            bits = np.isfinite(a)
            if raw is not None:
                valid = _mlx_numpy_of(raw)
                if valid.size == len(a):
                    valid = valid.reshape(-1, 1, 1)
                elif valid.size == a.size:
                    valid = valid.reshape(a.shape)
                valid = np.broadcast_to(valid, a.shape)
                bits &= np.isfinite(valid) & (valid > 0.)
            host[key] = a, bits
    if host[key] is None:
        return None
    a, bits = host[key]
    if not bits[g].diagonal().all():
        return None
    chi = a[g] - (np.eye(3) if rank == 3 else 0.)
    if np.any(chi.diagonal() < 0.):
        return None
    if bits[g].all():
        chi = .5*(chi+chi.T)
        if np.linalg.eigvalsh(chi)[0] >= 0.:
            return chi
    return chi.diagonal()


def _polar_screening_floor(waves, susceptibility):
    """Lower bound for Q.T chi Q over PSD completions of measured data."""
    if susceptibility.ndim == 2:
        return np.maximum(0., np.sum((waves@susceptibility)*waves, axis=1))
    # chi is a Gram matrix. Reverse triangle inequality for the three
    # vectors Q_i b_i, where |b_i|^2=chi_ii. Sharp for diagonal-only data.
    lengths = np.abs(waves)*np.sqrt(susceptibility)
    return np.maximum(0., 2.*lengths.max(1)-lengths.sum(1))**2


@torch.no_grad()
def _phonon_polar_ceiling(row, xyz, born, waves, gamma, *, susceptibility=None, operators=None, offsets=None):
    """Upper mean eigenvalue shift in meV² for a passive dielectric.

    D_L = A† diag(v) A, with A the charge sources divided by sqrt(mass).
    The fixed negative sheet contribution belongs to the reference origin
    of the interval. Only the longitudinal operator has the positive
    ordering between zero and the bare kernel. Retain
    every reciprocal image, the real cell phases, and quadrupole interference.
    The default contracts the trace in O(N G) storage. Only a small
    exact PES probe requests the upper operator itself.
    """
    if not row.dimension or not len(waves):
        if offsets is not None:
            offsets.append((0., None))
        if operators is not None:
            width = 3*len(row.masses)
            operators.append(torch.zeros(width, width, 2, dtype=torch.float64))
        return 0.
    if born is None:
        if offsets is not None:
            offsets.append((None, None))
        if operators is not None:
            operators.append(None)
        return math.inf
    z = _epc_neutral_born(torch.as_tensor(born, dtype=torch.float64), torch)
    bare = torch.eye(3, dtype=z.dtype) if row.dimension == 3 else torch.zeros((3, 3), dtype=z.dtype)
    if row.screening is not None:
        # Respect an explicitly prescribed metric, even if epsilon < I.
        bare = torch.as_tensor(row.screening, dtype=z.dtype)
    fields = _epc_polar_fields(waves, torch.as_tensor(xyz, dtype=z.dtype), z, bare, z.new_zeros(()),
                               row, torch, gamma=gamma, carriers=0.)
    _, source, v = fields
    inv = torch.as_tensor(1./np.repeat(row.masses, 3), dtype=z.dtype)
    count = len(waves)
    if offsets is not None:
        if len(v) == count:
            offsets.append((0., None))
        else:
            offset = torch.dot(v[count:], source[count:].square().sum(-1) @ inv)
            odd = (_epc_nonanalytic((None, source[count:], v[count:]), row.masses, torch)
                   if operators is not None else None)
            offsets.append((float(offset)*((1000.*_PHONON_EV)**2/len(inv)), odd))
    source, v = source[:count], v[:count]
    if susceptibility is not None and row.screening is None:
        # v_scr/v_bare = 1/(1 + v_Coulomb * Q.T chi Q). Use the same
        # reciprocal images and units as the electrostatic kernel.
        k = np.linalg.norm(waves, axis=1)
        safe = np.where(k > 0., k, 1.)
        kernel = (1./(safe*safe) if row.dimension == 3 else
                  2.*math.pi/safe if row.dimension == 2 else 2.*_epc_k0(safe*row.radius))
        attenuation = 1. + kernel*_polar_screening_floor(waves, susceptibility)
        v = v/torch.as_tensor(attenuation, dtype=v.dtype)
    if operators is not None:
        operators.append(_epc_nonanalytic((None, source, v), row.masses, torch))
    trace = torch.dot(v, source.square().sum(-1) @ inv)
    return float(trace)*((1000.*_PHONON_EV)**2/len(inv))


_PHONON_BOUND_CACHE = threading.local()


def _phonon_bound_keys(points, *constants):
    """Content keys for the reference only. No learned quantity or target spectrum is cached."""
    identity = hashlib.blake2b(digest_size=20, person=b"phonon-bound-v1")
    for a in constants:
        if a is None:
            identity.update(b"-")
            continue
        data = np.ascontiguousarray(a, dtype=np.float64)
        identity.update(np.asarray([data.ndim, *data.shape], dtype=np.int64))
        identity.update(data)
    prefix = identity.digest()
    return [prefix+np.ascontiguousarray(q, dtype=np.float64).tobytes() for q in points]


def _phonon_source_rank(n, d, count, quadrupole=False, carriers=1, gamma=False):
    """Upper rank of the long-range Gram operator, including microscopic G.

    At one atom the dipole rows are in the image of the d-dimensional
    reciprocal subspace under Z*. A common right translation projection
    cannot increase rank. In the window, at most one additional row
    per carrier receives a different projection. For a single carrier,
    charge neutrality removes this exception for dipoles.
    """
    k = d + (d*(d+1)//2 if quadrupole else 0)
    return min(3*n, count, n*k+(carriers if quadrupole or carriers > 1 or gamma else 0)) if d else 0


def _phonon_trace_ceilings(model, batch, cfg, g, nodes, q, cell, axes, host, *,
                             masses=None, operators=None, source_ranks=None, offsets=None):
    """Only supervision reads BEC labels. Absent Z* means an open upper bound."""
    rank = int(axes.sum())
    dim = nodes.stop-nodes.start
    if source_ranks is not None:
        source_ranks.extend([0]*len(q))
    quad = _epc_arrays(batch, "dynamical_quadrupole", g, 4)
    if not rank or (dim == 1 and quad is None):
        if offsets is not None:
            offsets.extend([(0., None)]*len(q))
        if operators is not None:
            operators.extend([torch.zeros(3*dim, 3*dim, 2, dtype=torch.float64)]*len(q))
        return np.zeros(len(q))
    if quad is not None:
        quad = _validate_epc_quadrupole(quad, dim)
    z = _phonon_reference_charge(batch, g, nodes, host)
    if z is not None and masses is None:
        if model is None and getattr(batch, "masses", None) is None and _epc_arrays(batch, "masses_amu", g, 1) is None:
            # A standalone loss call can lack the element table. Never
            # invent masses from the order of the one-hot atom types.
            if any(getattr(batch, k, None) is not None for k in ("atomic_numbers", "z")):
                model = SimpleNamespace(z_table_zs=())
            else:
                z = None
        if z is not None:
            masses = _phonon_site_masses(model, batch, g, nodes, host)
    if z is not None and "xyz" not in host:
        host["xyz"] = _mlx_numpy_of(batch.positions).astype(float, copy=False)
    ewald = float(getattr(cfg.model, "epc_ewald", None) or .12)
    metric = _epc_arrays(batch, "epc_range_tensor", g, 2)
    ewald, metric = _epc_range_parameters(cell, axes, ewald, metric)
    radius = float(getattr(cfg.model, "epc_wire_radius", None) or 1.)
    screen = _epc_arrays(batch, "epc_screening_input", g, 2)
    xyz = host["xyz"][nodes] if z is not None else None
    chi = None if screen is not None or z is None else _phonon_reference_screening(batch, g, rank, host)
    normal = _epc_sheet_axis(cell, axes, cfg.model)
    keys = _phonon_bound_keys(q, cell, axes, xyz, masses, z, quad, ewald, metric, radius, screen, chi, normal)
    # Cache only hashes and scalar bounds. Never hold graphs, charge arrays,
    # reference eigenvalues or any optimizer state across minibatches.
    memo = getattr(_PHONON_BOUND_CACHE, "values", None)
    if memo is None:
        _PHONON_BOUND_CACHE.values = memo = collections.OrderedDict()
    row, result = None, []
    for j, (key, point) in enumerate(zip(keys, q)):
        if key not in memo or operators is not None or source_ranks is not None or offsets is not None:
            if row is None:
                grid = _epc_wave_grid(cell, axes, ewald)
                measure = float(np.prod(np.linalg.svd(cell[axes], compute_uv=False)))
                row = SimpleNamespace(dimension=rank, masses=masses, measure=measure, radius=radius,
                    ewald=ewald, range_tensor=metric, quadrupole=quad, metal_gate=False,
                    asr_radius=grid[-1], screening=screen, sheet_normal=normal)
            waves = _epc_waves(cell, axes, point, ewald, grid=grid)
            if source_ranks is not None:
                carriers = int(np.count_nonzero(np.linalg.norm(waves, axis=1) < grid[-1]))
                source_ranks[j] = _phonon_source_rank(dim, rank, len(waves), quad is not None, carriers,
                                                       gamma=bool(np.all(point == np.rint(point))))
            bound = _phonon_polar_ceiling(row, xyz, z, waves, bool(np.all(point == np.rint(point))),
                                           susceptibility=chi, operators=operators, offsets=offsets)
            if math.isnan(bound) or bound < 0. or (z is not None and not math.isfinite(bound)):
                raise ValueError("Invalid long-range phonon trace bound")
            if len(memo) >= 8192 and key not in memo:
                memo.popitem(last=False)
            memo[key] = bound
        else:
            memo.move_to_end(key)
        result.append(memo[key])
    return np.asarray(result)


def _phonon_trace_defect(short_mean, ref, ceiling):
    """Signed lower bound on the RMS frequency mismatch, in meV.

    At the observed Z*, mean(w |w|) must lie in [s, s+u]. Projection
    onto that interval leaves a signed defect d. For RMS error e,
    |d| <= e (2 rms(w_ref) + e), also for imaginary modes. Rationalize
    the positive root and keep a finite tangent at an all-zero spectrum.
    """
    target = (ref*ref.abs()).mean(-1)
    delta = short_mean-target
    d = torch.relu(delta)-torch.relu(-delta-ceiling)
    power = ref.square().mean(-1)
    # A 1e-3 meV resolution only weakens the bound at a zero spectrum.
    return d/((power+d.abs()+1.e-6).sqrt()+(power+1.e-6).sqrt())


def _phonon_moment_floor(short_mean, short_spread, ref, ceiling):
    """Lower bound on the attainable RMS error of a signed frequency list.

    If the polar Gram operator B is PSD, t=tr(B)/n is in [0, ceiling]
    and ||B-tI||_F/sqrt(n) <= sqrt(n-1)*t. Project the required changes
    of mean and spread onto this truncated cone. By the reverse triangle
    inequality the resulting distance r cannot exceed the RMS eigenvalue
    mismatch. For signed square roots, r <= 2 max|w_ref| e + sqrt(n) e²,
    where e is the RMS frequency error. This detects compensating positive
    and negative curvature errors even with the correct trace.
    """
    n = ref.shape[-1]
    measured = ref*ref.abs()
    mu = measured.mean(-1)
    dm = mu-short_mean
    ds = ((measured-mu[:, None]).square().mean(-1).sqrt()-short_spread).abs()
    c = math.sqrt(n-1.)
    t = torch.where(ds <= c*dm, dm, (dm+c*ds)/n)
    t = torch.minimum(torch.relu(t), ceiling)
    sq = (dm-t).square()+torch.relu(ds-c*t).square()
    r = torch.where(sq > 0., torch.sqrt(torch.where(sq > 0., sq, 1.)), 0.)
    max2 = measured.abs().amax(-1)+1.e-6
    return r/((max2+math.sqrt(n)*r).sqrt()+max2.sqrt())


def _phonon_internal_order(values):
    # Translation zeros are fixed modes, not the three lowest eigenvalues.
    idx = values.detach().abs().topk(3, dim=-1, largest=False).indices
    order = torch.arange(values.shape[-1], device=values.device).expand_as(values)
    return order.scatter(1, idx, idx+values.shape[-1]).argsort(-1)


def _phonon_soft_frequency(x, scale):
    """Odd map from signed squared energies, with finite slope 1/scale at zero."""
    return x/torch.sqrt(torch.sqrt(x.square()+scale**4))


def _phonon_envelope_loss(short, points, masses, ref, bounds, scale, *, source_ranks=None, floors=None):
    """Constrain each ordered mode, without assuming a polar mode assignment.

    For fixed observed charge sources and passive screening, 0 <= B <= U
    in Loewner order, including the co-moving and acoustic projectors.
    The i-th eigenvalue of D+B must lie between those of D and D+U.
    Missing charges leave the amplitude open, but a rank-r perturbation
    still satisfies λ_i(D+B) <= λ_{i+r}(D). Targets never enter the PES.
    """
    width = short.shape[-2]
    finite = [i for i, op in enumerate(bounds) if op is not None]
    ids = _bindex(finite, short, torch)
    if finite:
        upper = torch.stack([bounds[i] for i in finite]).to(short)
        blocks = torch.cat((short, short[ids]+upper))
        q = np.concatenate((points, points[finite]))
    else:
        blocks, q = short, points
    blocks = _phonon_project_asr(blocks, q, masses, torch)
    eig = _band_eigh(blocks, None, torch)[0]*(1000.*_PHONON_EV)**2
    ref = ref.sort(dim=-1).values
    target = ref*ref.abs()
    valid = torch.ones_like(target, dtype=torch.bool)
    gamma = np.max(np.abs(points-np.rint(points)), axis=-1) < 1.e-14
    if np.any(gamma):
        internal = _bindex(gamma, short, torch).bool() & ((ref.abs() <= 1.e-3).sum(-1) >= 3)
        which = torch.cat((internal, internal[ids])) if finite else internal
        eig = torch.where(which[:, None], eig.gather(1, _phonon_internal_order(eig)), eig)
        target = torch.where(internal[:, None], target.gather(1, _phonon_internal_order(target)), target)
        valid = ~internal[:, None] | (torch.arange(width, device=ref.device) < width-3)
    obs = _phonon_soft_frequency(target, scale)
    lower = eig[:len(points)]
    upper = torch.full_like(lower, torch.inf)
    if finite:
        upper = upper.index_copy(0, ids, eig[len(points):])
    if source_ranks is not None:
        # Work in the already aligned internal subspace including at
        # Gamma. No scattering model or identification of LO modes needed.
        j = torch.arange(width, device=ref.device) + _bindex(source_ranks, short, torch)[:, None]
        keep = j < valid.sum(-1, keepdim=True)
        upper = torch.where(keep, torch.minimum(upper, lower.gather(1, j.clamp_max(width-1))), upper)
    # Distinguish the exact, unsmoothed physical lower bound for model
    # selection from the differentiable training surrogate at zero.
    outside = torch.maximum(torch.minimum(target, upper), lower)
    if floors is not None:
        with torch.no_grad():
            def signed(x):
                return x.sign()*x.abs().sqrt()
            delta = torch.where(valid, signed(outside)-signed(target), 0.)
            floors.append(delta.square().mean(-1).sqrt())
    residual = _phonon_soft_frequency(outside, scale)-obs
    loss = _huber_elements(residual/scale, 1., torch)
    return torch.where(valid, loss, 0.).sum(-1)/valid.sum(-1).clamp_min(1)


def _phonon_spectral_residual(eigenvalues, ref, mask, q, complete, scale, *, uncertainty=None, stats=None):
    """Pair signed internal modes. Acoustic translations have no fit parameter.

    Use a smooth odd function of the dynamical eigenvalue, with a finite
    derivative through zero. Neither a negative target nor an unstable
    prediction is projected onto the cone of stable force constants.
    """
    lam, target = eigenvalues, ref*ref.abs()
    valid = mask
    if lam.shape[-1] >= 3:
        # Only a full Gamma reference with three resolved ASR zeros
        # identifies the translational sector. Partial labels keep their slots.
        gamma = (np.max(np.abs(q-np.rint(q)), axis=-1) < 1.e-14) & complete
        if gamma.any():
            rows = torch.as_tensor(gamma, dtype=torch.bool, device=lam.device)
            rows = rows & (torch.sum(ref.abs() <= 1.e-3, dim=-1) >= 3)
            def internal(values):
                return torch.where(rows[:, None], values.gather(1, _phonon_internal_order(values)), values)
            lam, target = internal(lam), internal(target)
            valid = mask & (~rows[:, None] | (torch.arange(lam.shape[-1], device=lam.device) < lam.shape[-1]-3))
    if stats is not None and valid.numel():
        with torch.no_grad():
            # Values here are signed meV². The 1 meV diagnostic has the
            # same threshold after squaring. Count only aligned modes.
            wrong = ((lam > 1.) & (target < -1.)) | ((lam < -1.) & (target > 1.))
            stats.setdefault("phonon_sign_mismatch", []).append(
                (wrong & valid).sum().to(ref.dtype)/valid.sum().clamp_min(1))
            missing = (lam.abs() <= 1.) & (target.abs() > 1.)
            stats.setdefault("phonon_unresolved", []).append(
                (missing & valid).sum().to(ref.dtype)/valid.sum().clamp_min(1))
    delta = _phonon_soft_frequency(lam, scale)-_phonon_soft_frequency(target, scale)
    if uncertainty is not None:
        # Profile out a common short-range model discrepancy at each q.
        # For the complete internal spectrum with mean square error m
        # and trace-limited variance s², min_a [a² m/s²+(1-a)²]/2
        # = m/(2(s²+m)). The envelope derivative keeps the sign of every
        # mode and tends to the usual quadratic response at small errors.
        # The returned group residual is <=1, so the caller's SmoothL1
        # computes this expression exactly. Repeat by observed multiplicity.
        count = valid.sum(-1).clamp_min(1)
        mse = torch.where(valid, delta, 0.).square().sum(-1)/count
        noise = scale**2+uncertainty.square()
        ratio = mse/(mse+noise)
        group = torch.where(mse > 0., torch.sqrt(torch.where(mse > 0., ratio, 1.)), 0.)
        full = torch.as_tensor(complete, dtype=torch.bool, device=lam.device)
        if stats is not None:
            precision = (scale**2/(noise+mse))[full & valid.any(-1)]
            if precision.numel():
                stats.setdefault("phonon_response_precision", []).append(precision.detach().mean())
        return torch.where(full[:, None], group[:, None], delta/scale)[valid]
    return delta[valid]/scale


def _phonon_frequency_term(out, batch, cfg, model, g, pred, ref, mask, bits, scale, stats, host):
    """Spectral objective with an explicit uncertainty floor for a frozen PES."""
    if "ptr" not in host:
        host["ptr"] = batch.ptr.detach().cpu().tolist()
    nodes = slice(host["ptr"][g], host["ptr"][g+1])
    nq, width = pred.shape
    q, cell, axes = _phonon_grid_rows(batch, g, cfg, nq, host)
    full = np.all(bits, axis=-1) & (width == 3*(nodes.stop-nodes.start))
    ref = torch.where(mask, ref, torch.zeros_like(ref))
    # With no supplied eigenvectors or branch IDs, two fully observed
    # spectra are unordered multisets. Partial masks retain their slots.
    rows = torch.as_tensor(full, dtype=torch.bool, device=ref.device)
    ref = torch.where(rows[:, None], torch.sort(ref, dim=-1).values, ref)
    lam = out.get("phonon_eigenvalues_mev2")
    lam = lam[g, :nq, :width] if lam is not None else pred*pred.abs()
    uncertainty = None
    if full.any() and "phonon_short_mean_mev2" in out:
        short = out["phonon_short_mean_mev2"][g, :nq]
        offsets = [] if _epc_sheet_axis(cell, axes, cfg.model) is not None else None
        ceiling = _phonon_trace_ceilings(model, batch, cfg, g, nodes, q[full], cell, axes, host,
                                         offsets=offsets)
        if offsets and any(x is None for x, _ in offsets):
            # Without a reference charge the negative sheet offset is
            # unknown. Fit the measured spectrum with its original weights.
            return _phonon_spectral_residual(lam, ref, mask, q, full, scale, stats=stats), ref
        limit = _barray(ceiling, pred, torch)
        base = short[rows]
        spread = out.get("phonon_short_spread_mev2")
        if offsets and any(x != 0. for x, _ in offsets):
            base = base + _barray([x for x, _ in offsets], base, torch)
            spread = None
        defect = _phonon_trace_defect(base, ref[rows], limit)
        stats.setdefault("phonon_trace_floor_mev", []).append(defect.detach().abs().mean())
        if spread is not None:
            moment = _phonon_moment_floor(short[rows], spread[g, :nq][rows], ref[rows], limit)
            defect = torch.maximum(defect.abs(), moment)
            stats.setdefault("phonon_moment_floor_mev", []).append(defect.detach().mean())
        if "fixed_short" not in host:
            ground = getattr(model, "ground", None)
            host["fixed_short"] = (cfg.mode == "response" if ground is None else
                                   not any(p.requires_grad for p in ground.parameters()))
        epc_head = getattr(model, "socket_modules", {})
        free = ("epc_socket" in epc_head and not getattr(batch, "phonon_pes_only", False)
                and getattr(epc_head["epc_socket"], "internal_stiffness", None) is not None
                and epc_head["epc_socket"].internal_stiffness.requires_grad)
        if axes.any() and host["fixed_short"] and not free:
            # Also covers the frozen warmup in Joint. Molecules have no
            # polar operator and may have a live D4 charge derivative.
            uncertainty = torch.zeros_like(short).masked_scatter(rows, defect.detach())
    residual = _phonon_spectral_residual(lam, ref, mask, q, full, scale, uncertainty=uncertainty, stats=stats)
    return residual, ref


@dataclass(frozen=True)
class _TraceColumns:
    """Lazy columns of the acoustic projector, or the identity away from Gamma."""
    first: int
    count: int
    width: int
    translations: Optional[np.ndarray]

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        ids = self.first+np.arange(self.count)[key]
        block = np.zeros((len(ids), self.width))
        block[np.arange(len(ids)), ids] = 1.
        if self.translations is not None:
            block -= self.translations[ids]@self.translations.T
        return block


def _pes_trace_mean(engine, q, masses, params, block_size=0, *, moments=False):
    """Exact trace, including in bounded-memory mode. No stochastic hinge bias."""
    width = 3*len(masses)
    # Keep the existing fast small-cell site adjoint. For an extended
    # cell only the diagonal of each column tile survives to the next one.
    if (not block_size and width*width <= (1 << 17)) or block_size >= width:
        mat = _PhononMatrixAdjoint.apply(engine, q, masses, *params)
        return (_phonon_short_moments(mat, q, masses, torch) if moments
                else _phonon_short_mean(mat, q, masses, torch))
    block = int(block_size or 48)
    trans = _mass_translations(masses) if np.max(np.abs(q-np.rint(q))) < 1.e-14 else None
    mean, scatter = 0., 0.
    for first in range(0, width, block):
        count = min(block, width-first)
        work = copy.copy(engine)
        work.probes = _TraceColumns(first, count, width, trans)
        def evaluate(*weights, probe=work, start=first, size=count):
            columns = _PhononMatrixAdjoint.apply(probe, q, masses, *weights)
            if not moments:
                return columns[start:start+size, :, 0].diagonal().mean(), 0.
            # Right-projected columns D P[:, start:stop]. Project the other
            # leg before accumulating both the trace and the centered norm.
            if trans is not None:
                t = torch.as_tensor(trans, dtype=columns.dtype, device=columns.device)
                flat = columns.reshape(width, -1)
                columns = (flat-t@(t.T@flat)).reshape_as(columns)
            real = columns[..., 0]
            diag = real[start:start+size].diagonal()
            avg = diag[0]+(diag-diag[0]).mean()
            centered = real.diagonal_scatter(diag-avg, offset=-start)
            return avg, centered.square().sum()+columns[..., 1].square().sum()
        if params and moments:
            # Do not save a complete 3N by 3N array via the square VJP.
            from torch.utils.checkpoint import checkpoint
            a, b = checkpoint(evaluate, *params, use_reentrant=False, preserve_rng_state=False)
        else:
            a, b = evaluate(*params)
        # Parallel variance merge. Partial column means are scalar, so
        # even the backward pass needs no saved dense 3N by 3N matrix.
        delta = a-mean
        if moments:
            scatter = scatter+b+delta.square()*(first*count/(first+count))
        mean = mean+delta*(count/(first+count))
    mean = mean*(1000.*_PHONON_EV)**2
    return (mean, _phonon_spread_from_scatter(scatter, width, torch)) if moments else mean


def _phonon_envelope_budget(records, block):
    """Bound optional Joint padding across ragged atom and q dimensions.

    The signed frequency tape always provides compact moments. Copy the
    short operators only when their padded batch also fits the q-tile
    workspace. A separately supervised operator remains mandatory.
    """
    if block or not records:
        return False
    width, nq = 0, 1
    for record in records:
        mesh = record.inputs.get("q_points")
        if mesh is not None:
            nq = max(nq, len(mesh))
        obs = record.targets.get("phonon_freq_mev")
        if obs is not None:
            count, n = obs[0].shape
            nq = max(nq, count)
            if _phonon_dense_probe(n, count, 0):
                width = max(width, n)
    return width > 0 and len(records)*nq*width*width <= (1 << 19)


def _phonon_dense_probe(width, count, block):
    # Small-cell spectral envelope. A column-streaming budget retains
    # both exact moments instead, without holding a dense matrix.
    return (not block or block >= width) and count*width*width <= (1 << 17)


def _phonon_trace_training_term(model, batch, cfg, out, *, training=False, epoch=0, step=0):
    """Constrain the PES with complete total spectra, without inferring eigenvectors.

    A full frequency list bounds every ordered mode. Use both trace
    moments in bounded memory, adding the ordered inequalities where a
    dense operator is available. No assumed zero polar term in a crystal.
    """
    weight = float(getattr(cfg, "w_phonon_trace", 0.))
    if weight <= 0. or cfg.mode not in ("base", "joint"):
        return None, {}
    records = _quantum_records(batch) or ()
    if not records:
        return None, {}
    ptr = batch.ptr.detach().cpu().tolist()
    source = getattr(batch, "_trace_records", None) if training else None
    choices = []
    for i, record in enumerate(source or records):
        obs = record.targets.get("phonon_freq_mev")
        if obs is None:
            continue
        values, bits = obs
        if values.ndim != 2 or values.shape[1] != 3*(ptr[i+1]-ptr[i]):
            raise ValueError("Phonon trace supervision requires 3N signed mode slots")
        complete = np.all(bits, axis=-1)
        if record.dynamical_target is not None and cfg.w_dynamical_matrix > 0.:
            # A measured short operator already identifies this subproblem.
            # Do not buy another PES adjoint for the same observation.
            complete &= ~np.asarray(record.dynamical_target[1], bool)
        slots = np.flatnonzero(complete)
        if len(slots):
            choices.append((i, slots, values))
    if not choices:
        return None, {}
    _require_curvature_cutoff(model.cfg, "PES phonon trace supervision")
    rng = np.random.default_rng([int(cfg.seed) % 2**32, int(epoch), int(step), 392])
    if training:
        size = math.ceil(cfg.dynamical_sample_fraction*len(choices))
        choices = [choices[i] for i in rng.choice(len(choices), size, replace=False)]
    host, cache, losses, floors, bounds = {}, {}, [], [], []
    scale = VALIDATION_MAE_SCALES["phonon_freq_mev"]
    for i, slots, values in choices:
        if training:
            slots = np.asarray([rng.choice(slots)])
        nodes = slice(ptr[i], ptr[i+1])
        qs, cell, axes = _phonon_grid_rows(batch, i, cfg, len(values), host)
        masses = _phonon_site_masses(model, batch, i, nodes, host)
        points = qs[slots]
        reuse = "phonon_short_mean_mev2" in out and source is None
        width = 3*len(masses)
        dense = _phonon_dense_probe(width, len(points), cfg.dynamical_probes) and (
            not reuse or ("phonon_dynamical_short" in out and getattr(batch, "_pes_envelope", False)
                          and _phonon_dense_probe(width, len(values), 0)))
        operators = [] if dense else None
        ranks = [] if dense else None
        offsets = [] if _epc_sheet_axis(cell, axes, cfg.model) is not None else None
        ceiling = _phonon_trace_ceilings(model, batch, cfg, i, nodes, points, cell, axes, host,
                                         masses=masses, operators=operators, source_ranks=ranks, offsets=offsets)
        if offsets and any(x is None for x, _ in offsets):
            continue
        if reuse:
            # Joint has already paid for these HVPs, including their adjoint.
            short = out["phonon_short_mean_mev2"][i]
            indices = _bindex(slots, short, torch)
            short = short[indices]
            spread = out.get("phonon_short_spread_mev2")
            if spread is not None:
                spread = spread[i][indices]
            if dense:
                mat = out["phonon_dynamical_short"][i, indices, :width, :width]
        else:
            single = batch if len(records) == 1 else _TGBatch.from_data_list([batch.get_example(i)])
            engine = ExactADSupercellEngine(model, single, _precision_cache=cache,
                                             _energy_only=True, _phonon_points=points)
            params = [p for _, p in _phonon_parameters(engine)] if training else []
            if dense:
                mat = torch.stack([_PhononMatrixAdjoint.apply(engine, q, masses, *params) for q in points])
                short, spread = _phonon_short_moments(mat, points, masses, torch)
            else:
                moments = [_pes_trace_mean(engine, q, masses, params, cfg.dynamical_probes, moments=True)
                           for q in points]
                short, spread = (torch.stack(parts) for parts in zip(*moments))
        if offsets and any(x != 0. for x, _ in offsets):
            if dense:
                correction = torch.stack([torch.zeros_like(mat[0]) if m is None else m.to(mat)
                                          for _, m in offsets])
                mat = mat + correction
                short, spread = _phonon_short_moments(mat, points, masses, torch)
            else:
                short = short + _barray([x for x, _ in offsets], short, torch)
                spread = None
        ref, limit = _barray(values[slots], short, torch), _barray(ceiling, short, torch)
        err = _phonon_trace_defect(short, ref, limit)
        loss = _huber_elements(err/scale, 1., torch)
        if spread is not None:
            moment = _phonon_moment_floor(short, spread, ref, limit)
            physical = torch.maximum(moment, err.abs()).detach()
            loss = .5*(loss+_huber_elements(moment/scale, 1., torch))
        if dense:
            spectral = []
            envelope = _phonon_envelope_loss(mat, points, masses, ref, operators, scale,
                                               source_ranks=ranks, floors=spectral)
            loss = .5*(loss+envelope)
            if spread is not None:
                physical = torch.maximum(physical, spectral[0])
        if spread is not None:
            bounds.append(physical.mean().to(batch.positions))
        losses.append(loss.mean().to(batch.positions))
        floors.append(err.detach().abs().mean().to(batch.positions))
    if not losses:
        return None, {}
    terms = weight*torch.stack(losses)
    stats = {"pes_trace_floor_mev": (float(torch.stack(floors).sum()), len(floors)),
             "objective_phonon_trace": (float(terms.detach().sum()), len(terms))}
    if bounds:
        stats["pes_spectral_floor_mev"] = (float(torch.stack(bounds).sum()), len(bounds))
    return terms.mean(), stats
