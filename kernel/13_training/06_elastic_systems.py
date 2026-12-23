

def _elastic_cg(action, rhs, *, max_iter, rtol, witness=None, rotation=None):
    """Projected CG on Cartesian internal modes. Only O(N) Krylov storage.

    action applies the force-constant matrix by directional differentiation.
    Recheck the true residual, since finite-difference products are only
    approximately linear. A failed solve never produces a clamped target.
    """
    if max_iter < 1 or int(max_iter) != max_iter or not 0. < rtol < 1.:
        raise ValueError("Invalid elastic CG iteration budget or tolerance")
    def project(v):
        return _elastic_project(v, rotation)
    b = project(rhs.detach().cpu().double().reshape(-1))
    if not torch.isfinite(b).all():
        raise FloatingPointError("Nonfinite elastic right hand side")
    x = torch.zeros_like(b)
    scale = float(b.norm())
    if scale == 0.:
        return x, "converged", 0, 0.
    r, p = b, b
    rr = r @ r
    high = 0.
    for k in range(1, int(max_iter) + 1):
        ap = project(action(p).detach())
        if not torch.isfinite(ap).all():
            raise FloatingPointError("Nonfinite elastic Hessian-vector product")
        pap = p @ ap
        rayleigh = float(pap / (p @ p))
        high = max(high, rayleigh)
        if not math.isfinite(rayleigh) or rayleigh <= max(1.e-6, 1.e-5 * high):
            if witness is not None and math.isfinite(rayleigh):
                witness.append((p/p.norm()).detach())
            return None, "unstable_or_soft", k, float(r.norm()) / scale
        alpha = rr / pap
        x = project(x + alpha * p)
        r = project(r - alpha * ap)
        if float(r.norm()) <= rtol * scale or k == max_iter:
            r = b - project(action(x).detach())
            relative = float(r.norm()) / scale
            if not math.isfinite(relative):
                raise FloatingPointError("Nonfinite elastic CG residual")
            if relative <= rtol:
                return x, "converged", k, relative
            # Restart from the recomputed residual if the recurrence drifted.
            rr, p = r @ r, r
            continue
        updated = r @ r
        p = project(r + (updated / rr) * p)
        rr = updated
    if witness is not None and x.norm() > 0:
        witness.append((x/x.norm()).detach())
    return None, "cg_unconverged", int(max_iter), relative


def _elastic_force_tangent(forces, transforms, h):
    """Material force -dE/dq for reference displacements r=F(R+q)."""
    plus, minus = forces.reshape(2, -1, 3)
    fp, fm = (torch.from_numpy(t) for t in transforms)
    return _elastic_project(((plus @ fp - minus @ fm) / (2.*h)).reshape(-1))


def _elastic_hvp_points(pos, v, h):
    # Limit the largest Cartesian displacement independently of the cell
    # size. A unit global step alone loses precision for extended modes.
    dv = v.detach().numpy().reshape(pos.shape)
    size = float(np.linalg.norm(dv, axis=1).max())
    if size == 0.:
        return None
    step = h / size
    return pos + step * dv, pos - step * dv, step


def _elastic_relaxed_hvp(evaluate, stress_values, pos, cell, periodic, mandel, coeff, transforms,
                         strained_forces, h, measure, cfg, stats, *, witness=None):
    """Return the relaxed tangent increment and an implicit adjoint closure.

    For the sampled strain D solve H u = b = -Lambda D. Only the final
    displacement pair needs a parameter graph. The adjoint accounts for
    du = H^-1 (db - dH u), including derivatives of the force constants.
    """
    rotation = _wire_rotation(pos, periodic)
    b = _elastic_project(_elastic_force_tangent(strained_forces, transforms, h), rotation)

    def matvec(v):
        points = _elastic_hvp_points(pos, v, h)
        if points is None:
            return torch.zeros_like(v)
        plus, minus, dh = points
        result = evaluate([(plus, cell), (minus, cell)], forces=True, track=False)
        forces = result["forces"].detach().cpu().double()
        fp, fm = forces.reshape(2, -1)
        return (fm - fp) / (2.*dh)

    def solve(rhs, phase):
        x, status, iters, residual = _elastic_cg(
            matvec, rhs, max_iter=cfg.elastic_cg_max_iter, rtol=cfg.elastic_cg_rtol, witness=witness, rotation=rotation)
        stats["cg_" + phase + "_iterations"] = iters
        stats["cg_" + phase + "_residual"] = residual
        return x, status

    u, status = solve(b, "forward")
    if u is None:
        return None, None, status
    stable, stats["cg_probe_iterations"] = _elastic_stability_probe(
        matvec, pos, periodic, cfg.elastic_cg_max_iter, witness=witness)
    if not stable:
        return None, None, "unstable_or_soft"
    points = _elastic_hvp_points(pos, u, h)
    if points is None:
        increment, hu = mandel.new_zeros(len(mandel)), torch.zeros_like(b)
    else:
        plus, minus, dh = points
        moved = evaluate([(plus, cell), (minus, cell)], forces=True, stress=True)
        fp, fm = moved["forces"].cpu().double().reshape(2, -1)
        hu = _elastic_project((fm - fp) / (2.*dh), rotation)
        sp, sm = stress_values(moved)
        increment = torch.einsum("aij,ij->a", mandel, (sp - sm) / (2.*dh))

    def adjoint(g):
        # g is d(loss)/d(C:D). Maxwell reciprocity gives Lambda g from
        # a single additional strain pair, independent of the Mandel rank.
        size = float(g.norm())
        if not size:
            return b.new_zeros(()), "converged"
        if len(mandel) == 1:
            # Only one strain mode. The adjoint has the same RHS up to scale.
            factor = -float(g[0]) * float(coeff[0]) / measure
            y = u * factor
            rhs = b.detach() * factor
            residual_norm = float((rhs - hu.detach() * factor).norm()) / max(float(rhs.norm()), 1.e-30)
            stats["cg_adjoint_iterations"] = 0
            stats["cg_adjoint_residual"] = residual_norm
            if not math.isfinite(residual_norm) or residual_norm > cfg.elastic_cg_rtol:
                return None, "cg_unconverged"
        else:
            direction = torch.einsum("a,aij->ij", g / size, mandel).numpy()
            matrices = [_green_deformation(direction, sign*h) for sign in (1, -1)]
            pair = evaluate([(pos @ F.T, cell @ F.T) for F in matrices], forces=True, track=False)
            force = pair["forces"].detach().cpu().double()
            rhs = -_elastic_force_tangent(force, matrices, h) * (size / measure)
            y, reason = solve(rhs, "adjoint")
            if y is None:
                return None, reason
        # Zero value, exact implicit VJP in the harmonic limit. Do not
        # backpropagate through a truncated CG recurrence.
        residual = b - hu
        return y @ (residual - residual.detach()), "converged"

    return increment, adjoint, status


def _elastic_precision_view(model, graph, cache=None):
    """Differentiate small force differences before rounding to the training dtype.

    Keep a single isolated double view for this sampled batch. The memo maps
    tied parameters to differentiable casts, not cloned leaf Parameters. This
    also isolates MLX's weight cache from the ordinary FP32 training graph.
    """
    if graph.positions.dtype == torch.float64 and next(model.parameters()).dtype == torch.float64:
        return model, graph
    probe = None if cache is None else cache.get("double")
    if probe is None:
        device = next(model.parameters()).device
        # Metal lacks double precision. MLX dispatches FP64 to its CPU stream.
        if device.type == "mps" or compute_engine() == "mlx":
            device = torch.device("cpu")
        memo = {}
        for t in itertools.chain(model.parameters(), model.buffers()):
            cast = t.to(device=device)
            memo[id(t)] = cast.double() if cast.is_floating_point() else cast
        probe = copy.deepcopy(model, memo)
        _refresh_harmonic_bases(probe)
        probe.cfg.dtype = "float64"
        if cache is not None:
            cache["double"] = probe
    return probe, graph.apply(lambda v: v.double() if torch.is_tensor(v) and v.is_floating_point() else v)


def _elastic_probe_step(step, rtol):
    # Central differences have an O(h^2) bias. In high-accuracy solves it
    # can dominate the Krylov residual. Keep the ordinary training step,
    # reserving a truncation budget of 1e-3 of the tight solver tolerance.
    if rtol <= 1.e-4:
        return min(step, max(1.e-5, math.sqrt(1.e-3*rtol)))
    return step


def _elastic_tangent_units(cfg, dimension, measure, n_atoms, size):
    """Convert a random unit Mandel tangent to the RMS work-error scale.

    For isotropic D in R^m, E ||A D||²/m = ||A||_F²/m². Use the same
    units and task weight for the constitutive equation as for observations.
    On unlabelled axes the natural unit is one eV per atom per strain².
    Both normalizations are invariant to replication of the unit cell.
    """
    scale = measure / n_atoms
    observation = float(cfg.w_stiffness_sheet)
    if observation <= 0.:
        return scale, 1.
    if dimension == 2:
        scale = _L1_EV_PER_ANGSTROM2_TO_N_PER_M / _SUPPLEMENT_TARGETS["stiffness_sheet"].scale
    return scale / math.sqrt(size), observation


def _elastic_internal_minima(values, pos, cell, periodic, transforms, initial_forces, h, cfg, stats, *, witness=None):
    """Locate nearby minima at fixed lattices and keep their projected Hessian solves.

    The validation Schur complement and both perturbed training cells must
    follow the same branch, trust region and stability requirements.
    """
    count = len(transforms)
    n = len(pos)
    radius = float(cfg.elastic_relax_radius)
    dense = n <= cfg.elastic_relax_max_atoms
    step = min(1.e-4, h*.2)
    points = [(pos@F.T, cell@F.T) for F in transforms]
    origins = [p.copy() for p, _ in points]
    free = initial_forces.detach().cpu().double().reshape(count, n, 3).clone()
    if not bool(torch.isfinite(free).all()):
        raise FloatingPointError("Nonfinite affinely strained forces")
    force_tol = min(1.e-7, h*1.e-5)
    def solver(j):
        xyz, lattice = points[j]
        axes = periodic @ transforms[j].T
        def keep(v):
            if witness is not None:
                inv = torch.from_numpy(np.linalg.inv(transforms[j]))
                witness.append((v.reshape(-1, 3)@inv.T).reshape(-1).detach())
        broken = [] if witness is not None else None
        if dense:
            U = torch.from_numpy(_internal_displacements(n, xyz, axes))
            samples = [(xyz+sign*step*v.reshape(xyz.shape), lattice)
                       for v in U.numpy().T for sign in (1, -1)]
            forces = torch.cat([values(samples[a:a+8]) for a in range(0, len(samples), 8)])
            f = forces.reshape(-1, 2, pos.size)
            K = ((f[:, 1]-f[:, 0])@U)/(2.*step)
            K = .5*(K+K.T)
            w = torch.linalg.eigvalsh(K)
            if w[0] <= max(1.e-6, 1.e-5*float(w[-1])):
                if witness is not None:
                    keep(U@torch.linalg.eigh(K)[1][:, 0])
                return None
            return lambda v: U@torch.linalg.solve(K, U.T@v)
        def action(v):
            uv = _elastic_hvp_points(xyz, v, step)
            if uv is None:
                return torch.zeros_like(v)
            a, b, dx = uv
            fp, fm = values([(a, lattice), (b, lattice)])
            return ((fm-fp)/(2.*dx)).ravel()
        if float(free[j].norm(dim=1).max()) <= force_tol:
            ok, _ = _elastic_stability_probe(action, xyz, periodic@transforms[j].T, cfg.elastic_cg_max_iter, witness=broken)
            if not ok:
                if broken:
                    keep(broken[-1])
                return None
        def solve(v):
            y, _, steps, residual = _elastic_cg(action, v, max_iter=cfg.elastic_cg_max_iter, rtol=cfg.elastic_cg_rtol, witness=broken,
                                                rotation=_wire_rotation(xyz, axes))
            if y is None and broken:
                keep(broken[-1])
            stats["recenter_cg_iterations"] = stats.get("recenter_cg_iterations", 0)+steps
            stats["recenter_cg_residual"] = max(stats.get("recenter_cg_residual", 0.), residual)
            return y
        return solve

    solves = [None] * count
    # Reuse the local Hessian while the force norm contracts. The
    # stability test and adjoint always use a fresh Hessian at convergence.
    cached = [None] * count
    previous = [math.inf] * count
    for it in range(10):
        move = []
        for j in range(count):
            if solves[j] is not None:
                continue
            error = float(free[j].norm(dim=1).max())
            reuse = dense and len(periodic) != 1 and cached[j] is not None and force_tol < error < .4*previous[j] and it % 4
            solve = cached[j] if reuse else solver(j)
            cached[j], previous[j] = solve, error
            if solve is None:
                return None, None, "recenter_unstable"
            if error <= force_tol:
                solves[j] = solve
                continue
            dx = solve(free[j].reshape(-1))
            if dx is None:
                return None, None, "recenter_cg_unconverged"
            xyz, lattice = points[j]
            x = xyz + dx.numpy().reshape(xyz.shape)
            # The bound is on total nonaffine motion, not the last step.
            if np.linalg.norm(x-origins[j], axis=1).max() > radius:
                return None, None, "recenter_trust_radius"
            points[j] = (x, lattice)
            move.append(j)
        if not move:
            break
        free[move] = values([points[j] for j in move])
    else:
        return None, None, "recenter_unconverged"
    stats["recenter_steps"] = it
    stats["recenter_shift"] = max(float(np.linalg.norm(x-y, axis=1).max())
                                    for (x, _), y in zip(points, origins))
    stats["recenter_force"] = float(free.norm(dim=-1).max())
    return points, solves, "converged"


def _elastic_stationary_tangent(evaluate, stress_values, pos, cell, periodic, mandel, transforms,
                                 strained_forces, h, measure, cfg, stats, *, witness=None):
    """Relax both displaced cells and differentiate their material stresses.

    At a stationary point x, the internal Hessian K gives dx/dtheta =
    K^+ d(force)/dtheta. For a stress cotangent G the adjoint RHS is a
    mixed derivative, obtained by Maxwell reciprocity from two force
    evaluations. Thus neither the Newton history nor a 3N by 3N derivative
    tensor enters the tape. The zero-step limit is the Schur complement.
    """
    n = len(pos)
    radius = float(cfg.elastic_relax_radius)
    def values(group):
        out = evaluate(group, forces=True, track=False)
        f = out["forces"].detach().cpu().double().reshape(len(group), n, 3)
        if not bool(torch.isfinite(f).all()):
            raise FloatingPointError("Nonfinite internal relaxation forces")
        return f

    points, solves, status = _elastic_internal_minima(
        values, pos, cell, periodic, transforms, strained_forces, h, cfg, stats, witness=witness)
    if points is None:
        return None, None, status
    # Require continuation in the same nearby minimum. A switch between
    # distinct basins gives a secant diverging as the strain step vanishes.
    delta = [x @ np.linalg.inv(F.T) for (x, _), F in zip(points, transforms)]
    if np.linalg.norm(delta[0]-delta[1], axis=1).max() > 2.*math.sqrt(h)*radius:
        return None, None, "recenter_branch"
    out = evaluate(points, stress=True, forces=True)
    forces = out["forces"].cpu().double().reshape(2, -1)
    tractions = []
    for F, stress in zip(transforms, stress_values(out)):
        inv = torch.from_numpy(np.linalg.inv(F))
        pulled = float(np.linalg.det(F)) * inv @ stress @ inv.T
        tractions.append(torch.einsum("aij,ij->a", mandel, pulled))
    tangent = (tractions[0]-tractions[1])/(2.*h)

    def adjoint(g):
        scale = float(g.norm())
        if not scale:
            return g.new_zeros(()), "converged"
        G = torch.einsum("a,aij->ij", g / scale, mandel).numpy()
        # Differencing two adjoint terms of order 1/h amplifies second
        # order truncation and roundoff. A batched four-point stencil
        # allows a larger displacement without changing the strain step.
        probe = .0005
        pairs, changes = [], []
        for F, (x, lattice) in zip(transforms, points):
            inv = np.linalg.inv(F)
            # dH = F^T d(epsilon_spatial) F, including noncoaxial shear.
            shear = inv.T @ G @ inv
            inc = [np.eye(3)+sign*probe*shear for sign in (1., -1., 2., -2.)]
            changes.append(inc)
            pairs.extend((x@T.T, lattice@T.T) for T in inc)
        probes = values(pairs)
        extra = g.new_zeros(())
        for j, sign in enumerate((1., -1.)):
            fine = _elastic_force_tangent(probes[4*j:4*j+2], changes[j][:2], probe)
            coarse = _elastic_force_tangent(probes[4*j+2:4*j+4], changes[j][2:], 2.*probe)
            rhs = (4.*fine-coarse)/3.
            y = solves[j](rhs*(-sign*scale/(2.*h*measure)))
            if y is None:
                return None, "unconverged"
            extra = extra+y@(forces[j]-forces[j].detach())
        return extra, "converged"

    return tangent, adjoint, "converged"


def _elastic_principal_direction(tensor, random):
    """Unit weak-strain probe, without choosing an axis inside a multiplet."""
    a = np.asarray(tensor, np.float64)
    d = np.asarray(random, np.float64)
    w, v = np.linalg.eigh(.5*(a+a.T))
    # Preserve the entire degenerate subspace, including at the origin.
    sub = v[:, w-w[0] <= 1.e-7*max(1., float(np.max(abs(w))))]
    y = sub @ (sub.T @ d)
    return y/np.linalg.norm(y) if np.linalg.norm(y) > 1.e-12 else d/np.linalg.norm(d)


def _elastic_variational_work(clamped, reference, mixed, internal, measure, atoms):
    """Return the lowest excess work density over strain and recoil.

    At a fixed-lattice internal minimum, E(D,u) - E_rel(D) >= 0 for
    every u. After removing translations the corresponding bordered
    matrix has blocks M(C_fix-C_rel), Lambda D and K. This condition
    makes no positivity assumption on C_rel itself. Restricting u to
    even one direction gives a necessary inequality. A nonnegative
    Ritz value alone never proves mechanical stability.

    One unit of the internal coordinate means 1 Å RMS per atom. This
    makes the two coordinates commensurate and the spectrum independent
    of replication, with the same units as the given stiffness density.
    """
    top = clamped-reference
    if internal is None:
        return top
    x = mixed.reshape(-1)*math.sqrt(atoms)/measure
    h = .5*(internal+internal.T)*(atoms/measure)
    a = torch.cat((torch.cat((top.reshape(1), x))[None],
                   torch.cat((x[:, None], h), dim=1)), dim=0)
    if not torch.isfinite(a.detach()).all():
        raise FloatingPointError("Nonfinite coupled strain-displacement response")
    # The eigenprojector is a subgradient. Differentiating eigenvectors
    # or a regularized inverse would be incorrect at a soft mode.
    with torch.no_grad():
        values, vectors = torch.linalg.eigh(a)
        active = values-values[0] <= 64.*torch.finfo(a.dtype).eps*values.abs().max().clamp_min(1.)
        frame = vectors[:, active]
        projector = (frame @ frame.T)/frame.shape[1]
    return (projector*a).sum()


def _elastic_gamma_evidence(graph):
    """A measured signed Gamma instability vetoes a fixed-cell minimum.

    A short-range matrix alone is inconclusive if a long-range field
    has been subtracted. Never use a structure-level stability flag.
    """
    records = _quantum_records(graph)
    if not records or len(records) != 1:
        return None
    r = records[0]
    obs = r.targets.get("phonon_freq_mev")
    q = r.inputs.get("q_points")
    if obs is None or q is None:
        return None
    zero = np.all(np.abs(np.asarray(q)-np.rint(q)) <= 1.e-10, axis=-1)
    values, observed = obs
    valid = zero[:, None] & np.asarray(observed, bool) & (np.asarray(values) < -1.e-3)
    if not valid.any():
        return None
    slot, mode = np.unravel_index(np.argmin(np.where(valid, values, np.inf)), valid.shape)
    return r, slot, mode, -(values[slot, mode]*.001/_PHONON_EV)**2


def _elastic_signed_work(evidence, masses, action, probe, *, steps):
    """Treat an observed imaginary Gamma mode as a signed PES constraint.

    If D_short is provided, match its action. Otherwise D_total = D_short
    + D_polar with D_polar PSD implies v* D_short v <= omega² < 0 in the
    measured polarization. Without polarization only the lowest eigenvalue
    satisfies this bound. A Ritz estimate in the latter case is approximate.
    No positive cone projection is applied to the model or to the reference.
    """
    record, j, mode, bound = evidence
    masses = np.asarray(masses, dtype=np.float64)
    inv_root = torch.from_numpy(1./np.repeat(np.sqrt(masses), 3))
    trans = torch.from_numpy(_mass_translations(masses))
    def project(x):
        return x-trans@(trans.T@x)
    def dynamic(v, track):
        return project(action(v*inv_root, track)*inv_root)
    ref = record.dynamical_target
    operator = None
    if ref is not None and ref[1][j]:
        # A real Cartesian perturbation at Gamma has a real Hessian.
        matrix = ref[0][j]
        if np.max(abs(matrix[..., 1])) > 2.e-6*max(1.e-12, float(np.max(abs(matrix)))):
            raise ValueError("Gamma force constants must be real in the displacement basis")
        operator = torch.as_tensor(np.ascontiguousarray(matrix[..., 0]), dtype=inv_root.dtype)
    vectors = record.inputs.get("phonon_modes")
    if vectors is not None:
        u = np.asarray(vectors)[j, mode]
        if np.iscomplexobj(u):
            u = np.stack((u.real, u.imag), axis=-1)
        u = project(torch.as_tensor(u.reshape(len(inv_root), -1), dtype=inv_root.dtype))
        if float(u.norm()) <= 1.e-6:
            raise ValueError("Imaginary rigid translation is incompatible with the acoustic sum rule")
        frame = u/u.norm()
    else:
        # Matrix-free lowest Ritz direction. Choose the frame off tape.
        # The final signed force action retains its parameter gradient.
        vectors, images = [], []
        r = project(torch.as_tensor(probe, dtype=inv_root.dtype).reshape(-1))
        for _ in range(min(int(steps), len(inv_root)-3)):
            if r.norm() <= 1.e-12:
                break
            v = r/r.norm()
            y = project(operator@v) if operator is not None else dynamic(v, False).detach()
            vectors.append(v)
            images.append(y)
            p = torch.stack(vectors, 1)
            r = y-p@(p.T@y)
            r = r-p@(p.T@r)
        if not vectors:
            raise ValueError("No internal Gamma displacement directions")
        a = p.T@torch.stack(images, 1)
        frame = p@torch.linalg.eigh(.5*(a+a.T))[1][:, :1]
    acted = torch.stack([dynamic(v, True) for v in frame.T], dim=1)
    rms2 = (inv_root[:, None]*frame).square().sum()/len(masses)
    if operator is not None:
        return torch.linalg.vector_norm(acted-project(operator@frame))/rms2
    return ((frame*acted).sum()-float(bound)).relu()/rms2


def _stiffness_label_is_stable(target: torch.Tensor, observed: torch.Tensor) -> bool:
    """Verify an observed 2D Mandel stiffness matrix is physically stable (PSD & symmetric)."""
    if not bool(observed.any()):
        return False
    t = target.detach().cpu().double().reshape(3, 3)
    obs = observed.detach().to(device="cpu").bool().reshape(3, 3)
    if not bool(torch.isfinite(t[obs]).all()):
        return False
    if bool(obs.all()):
        sym = 0.5 * (t + t.T)
        scale = max(float(torch.linalg.norm(sym)), 1.0)
        if float(torch.linalg.norm(t - t.T)) > 0.25 * scale:
            return False
        min_eig = float(torch.linalg.eigvalsh(sym).min())
        return min_eig >= -1e-3 * scale
    rows = obs.all(dim=1)
    if not bool(rows.any()):
        return False
    scale = max(float(t[rows].abs().max()), 1.0)
    for idx in range(3):
        if bool(rows[idx]) and float(t[idx, idx]) < -1e-3 * scale:
            return False
    return True


def _elastic_directional_loss(model, graph, cfg, rng, *, stats=None, probe_cache=None):
    """Compare C:D against a central difference of the material stress.

    Strain and topology are constants. All model observables, including the
    internal force constants, stay on the autograd/MLX VJP graph. Only the
    small contractions and linear solve use the same host FP64 path for both.
    """
    device, dtype = graph.positions.device, graph.positions.dtype
    g = graph.clone().detach().cpu()
    pos = g.positions.double().numpy()
    cell = g.cell.reshape(3, 3).double().numpy()
    periodic = cell[g.pbc.reshape(3).numpy().astype(bool)]
    d, n = len(periodic), len(pos)
    h = float(cfg.elastic_strain_step)
    ion = _elastic_ion_convention(cfg, g) if d else "internal"
    anchor, task_weight = 0., 1.
    if d and np.linalg.matrix_rank(periodic) != d:
        return None, "singular_periodic_cell"
    if ion == "relaxed":
        h = _elastic_probe_step(h, cfg.elastic_cg_rtol)
    if g.positions.dtype != torch.float64:
        model, g = _elastic_precision_view(model, g, probe_cache)
        device = next(model.parameters()).device
    check_center = not bool((g.forces_weight > 0).all()) or ion == "relaxed"
    stats = {} if stats is None else stats
    adjoint = None
    internal_neighbors = _elastic_neighbor_cache(g, pos, cell, model.cfg.r_max, h)

    recenter = d and n > 1 and ion == "relaxed" and cfg.elastic_relax_radius > 0.
    skins = {}

    def evaluate(points, *, stress=False, forces=False, head=False, track=True):
        group = []
        for xyz, lattice in points:
            neighbors = None
            if lattice is cell and not head and d:
                neighbors = internal_neighbors(xyz)
            elif recenter and not head:
                key = lattice.tobytes()
                if key not in skins:
                    skins[key] = _elastic_neighbor_cache(g, xyz, lattice, model.cfg.r_max, cfg.elastic_relax_radius+2.*h)
                neighbors = skins[key](xyz)
            group.append(_strain_sample(g, xyz, lattice, model.cfg.r_max, neighbors=neighbors))
        probes = _TGBatch.from_data_list(group).to(device)
        probes._elastic_probe = head
        probes._curvature_probe = True
        return model(probes, training=track, compute_forces=forces, compute_stress=stress,
                     retain_graph=track, use_response_terms=_workflow_uses_response_terms(cfg),
                     compute_dipole=False, compute_polarizability=False, compute_effective_field=False)

    def host(tensor):
        return tensor.cpu().double()

    soft_observed = _elastic_gamma_evidence(g) if not d or ion == "relaxed" else None
    if soft_observed is not None and n > 1:
        # A real fixed-cell saddle has no relaxed-minimum tangent.
        # Constrain its force derivatives in the *observed* direction.
        ref = soft_observed[0].dynamical_target
        if ref is not None and ref[1][soft_observed[1]]:
            _require_dynamical_range(g, 0, model.cfg, ref[2])
        masses = _phonon_site_masses(model, g, 0, slice(0, n))
        def action(v, track):
            points = _elastic_hvp_points(pos, v, h)
            if points is None:
                return torch.zeros_like(v)
            plus, minus, step = points
            moved = evaluate([(plus, cell), (minus, cell)], forces=True, track=track)
            fp, fm = host(moved["forces"]).reshape(2, -1)
            return _elastic_project((fm-fp)/(2.*step))
        signed = _elastic_signed_work(soft_observed, masses, action,
                                        _elastic_frame_seed(pos, periodic),
                                        steps=cfg.elastic_cg_max_iter)
        scale, weight = 1./n, 1.
        if d:
            volume = float(np.sqrt(np.linalg.det(periodic@periodic.T)))
            scale, weight = _elastic_tangent_units(cfg, d, volume, n, d*(d+1)//2)
            scale /= volume
        loss = torch.nn.functional.smooth_l1_loss(signed*scale, torch.zeros_like(signed))
        return (weight*loss).to(graph.positions), "signed_internal_mode"

    if not d:
        # No macroscopic elastic constant for a molecule. Compare the energy
        # curvature and negative force slope along an internal vibration (Å).
        if n < 2:
            return None, "no_internal_mode"
        centered = pos - pos.mean(0)
        rigid = np.stack([v.ravel() for axis in np.eye(3)
                          for v in (np.broadcast_to(axis, pos.shape), np.cross(axis, centered))], axis=1)
        u = rng.normal(size=pos.size)
        u -= rigid @ np.linalg.lstsq(rigid, u, rcond=1.e-10)[0]
        if np.linalg.norm(u) < 1.e-10:
            return None, "no_internal_mode"
        u = (u / np.linalg.norm(u)).reshape(pos.shape)
        h = max(h, .025 if dtype == torch.float32 else .002)
        out = evaluate([(pos + sign*h*u, cell) for sign in (0, 1, -1)], forces=True)
        e0, ep, em = host(out["energy"]).reshape(3)
        f0, fp, fm = host(out["forces"]).reshape(3, n, 3)
        if check_center and float(f0.detach().norm(dim=1).max()) > _FORCE_QUIET_EV_A:
            return None, "off_equilibrium"
        gap = ((ep - e0) + (em - e0)) / h**2 + ((fp - fm) * torch.from_numpy(u)).sum() / (2.*h)
        # Central differences of a large atomic reference can be below
        # representable precision. Never train on that rounding residual.
        precision = torch.finfo(dtype).eps * (ep.abs() + em.abs() + 2.*e0.abs()).detach() / h**2
        gap = (gap.abs() - precision).relu()
    else:
        # Isotropic sample on the sphere in the symmetric periodic subspace.
        basis = np.stack(_periodic_mandel_basis(periodic))
        coeff = rng.normal(size=len(basis))
        coeff /= np.linalg.norm(coeff)
        # Never lose full angular coverage. Reserve half the probes with
        # complete work labels for the measured weakest strain subspace.
        observed = getattr(g, "stiffness_sheet_mask", None)
        if (d == 2 and cfg.w_stiffness_sheet > 0. and observed is not None and
                bool(observed.all()) and rng.random() < .5):
            ref = g.stiffness_sheet.reshape(len(basis), len(basis)).cpu().double().numpy()
            coeff = _elastic_principal_direction(ref, coeff)
            stats["principal_direction"] = 1.
        direction = np.einsum("a,aij->ij", coeff, basis)
        measure = float(np.sqrt(np.linalg.det(periodic @ periodic.T)))
        transforms = [_green_deformation(direction, sign*h) for sign in (1, -1)]
        out = evaluate([(pos, cell)] + [(pos @ F.T, cell @ F.T) for F in transforms],
                       stress=True, forces=check_center, head=True)
        mandel = torch.from_numpy(basis)
        D = torch.from_numpy(direction)
        head = torch.einsum("aij,ijkl,kl->a", mandel, host(out["elastic_tensor"][0]), D)

        def stress_values(result):
            sigma = host(result[("", "stress_wire", "stress_sheet", "stress")[d]])
            return sigma / _L1_EV_PER_ANGSTROM2_TO_N_PER_M if d == 2 else sigma

        traction = []
        for F, stress in zip(transforms, stress_values(out)[1:]):
            inv = torch.from_numpy(np.linalg.inv(F))
            material = float(np.linalg.det(F)) * inv @ stress @ inv.T
            traction.append(torch.einsum("aij,ij->a", mandel, material))
        curvature = (traction[0] - traction[1]) / (2.*h)
        clamped = curvature

        witness = []
        full = None
        u = torch.from_numpy(coeff)

        def relaxation_bound(reason):
            # The clamped inequality alone ignores negative internal curvature.
            # Test the coupled quadratic form in the available internal space.
            # It is necessary at an internal minimum even for negative elastic
            # work. A model that is not at equilibrium can learn this condition
            # at the *reference* geometry without using a fictitious inverse.
            if ion != "relaxed":
                return None, reason
            observed = getattr(g, "stiffness_sheet_mask", None)
            measured = (d == 2 and cfg.w_stiffness_sheet > 0. and
                        observed is not None and bool(observed.all()))
            if measured and not _stiffness_label_is_stable(host(g.stiffness_sheet), observed):
                measured = False
                stats["unstable_stiffness_label_skipped"] = 1.
            quiet = bool((g.forces_weight > 0).all()) and float(
                g.forces.norm(dim=-1).max()) <= _FORCE_QUIET_EV_A
            if not (measured or quiet):
                return None, reason
            scale, weight = _elastic_tangent_units(cfg, d, measure, n, len(basis))
            k = coupling = None
            if full is not None:
                k, coupling = full
                stats["variational_dimension"] = float(len(k))
            elif n > 1:
                # Replay only the offending Krylov direction with gradients.
                # For an off-equilibrium start the measured strain-force
                # response gives a one-dimensional Rayleigh-Ritz subspace.
                b = _elastic_force_tangent(host(out["forces"])[n:], transforms, h)
                trial = _elastic_project(witness[-1] if witness else b.detach(), _wire_rotation(pos, periodic))
                norm = float(trial.norm())
                if norm > 1.e-12:
                    v = trial/norm
                    plus, minus, step = _elastic_hvp_points(pos, v, h)
                    moved = evaluate([(plus, cell), (minus, cell)], forces=True)
                    fp, fm = host(moved["forces"]).reshape(2, -1)
                    k = ((fm-fp) @ v/(2.*step)).reshape(1, 1)
                    coupling = -(v @ b).reshape(1)
                    stats["variational_dimension"] = 1.
            def penalty(response):
                work = _elastic_variational_work(clamped @ u, response @ u, coupling, k, measure, n)
                violation = (-work*scale).relu()
                return torch.nn.functional.smooth_l1_loss(violation, torch.zeros_like(violation))
            bound = penalty(head)
            if measured:
                truth = host(g.stiffness_sheet).reshape(len(u), len(u)) @ u
                bound = bound + penalty(truth / _L1_EV_PER_ANGSTROM2_TO_N_PER_M)
            stats["bound_" + reason] = 1.
            if not bool(bound.detach() > 0.):
                return None, "bound_satisfied"
            return (weight * bound).to(graph.positions), "relaxation_bound"

        if check_center:
            f0 = host(out["forces"]).reshape(3, n, 3)[0]
            if not torch.isfinite(f0).all():
                raise FloatingPointError("Nonfinite equilibrium forces in elastic consistency")
            if float(f0.detach().norm(dim=1).max()) > _FORCE_QUIET_EV_A and not recenter:
                return relaxation_bound("off_equilibrium")
        if recenter:
            candidate, adjoint, reason = _elastic_stationary_tangent(
                evaluate, stress_values, pos, cell, periodic, mandel, transforms,
                host(out["forces"])[n:], h, measure, cfg, stats, witness=witness)
            if candidate is None:
                return relaxation_bound(reason)
            curvature = candidate
        elif ion == "relaxed" and n > cfg.elastic_relax_max_atoms:
            inc, adjoint, reason = _elastic_relaxed_hvp(
                evaluate, stress_values, pos, cell, periodic, mandel, coeff, transforms, host(out["forces"])[n:],
                h, measure, cfg, stats, witness=witness)
            if inc is None:
                return relaxation_bound(reason)
            curvature = curvature + inc
        elif ion == "relaxed" and n > 1:
            # Maxwell reciprocity gives all strain columns of Lambda from
            # the stresses on the SAME displacement probes used for K.
            # No additional strain directions or third-order AD needed.
            modes = _internal_displacements(n, pos, periodic)
            U = torch.from_numpy(modes)
            points = [(pos + sign*h*v.reshape(pos.shape), cell)
                      for v in modes.T for sign in (1, -1)]
            blocks, couplings = [], []
            for i in range(0, len(points), 8):
                moved = evaluate(points[i:i+8], forces=True, stress=True)
                force = host(moved["forces"]).reshape(-1, 2, pos.size)
                stress = stress_values(moved).reshape(-1, 2, 3, 3)
                blocks.append(((force[:, 1] - force[:, 0]) @ U) / (2.*h))
                ds = (stress[:, 0] - stress[:, 1]) / (2.*h)
                couplings.append(measure * torch.einsum("aij,kij->ka", mandel, ds))
            k, mixed = torch.cat(blocks).T, torch.cat(couplings)
            correction = _elastic_schur(k, mixed)
            if correction is None:
                full = k, mixed @ u
                return relaxation_bound("unstable_or_soft")
            curvature = curvature - (correction @ torch.from_numpy(coeff)) / measure
        # A dimensionless consistency weight is a fraction of the measured
        # response objective. It must not turn into an absolute regularizer
        # several orders larger than that objective on a sparse probe step.
        scale, task_weight = _elastic_tangent_units(cfg, d, measure, n, len(basis))
        gap = (head - curvature) * scale
        # When a measured stiffness is available, anchor the PES directly
        # as well. Only complete observed rows determine a random tangent.
        # The existing sheet label is stored in N/m in the directed Mandel frame.
        if d == 2 and cfg.w_stiffness_sheet > 0. and getattr(g, "stiffness_sheet_mask", None) is not None:
            target = host(g.stiffness_sheet).reshape(3, 3)
            observed = g.stiffness_sheet_mask.bool().reshape(3, 3) & torch.isfinite(target)
            rows = observed.all(dim=1)
            if rows.any():
                if not _stiffness_label_is_stable(target, observed):
                    stats["unstable_stiffness_label_skipped"] = 1.
                else:
                    truth = target[rows] @ torch.from_numpy(coeff)
                    error = curvature[rows] * _L1_EV_PER_ANGSTROM2_TO_N_PER_M - truth
                    size = torch.linalg.vector_norm(error) / (
                        math.sqrt(error.numel()) * _SUPPLEMENT_TARGETS["stiffness_sheet"].scale)
                    # The measured tangent and the direct constitutive
                    # objective share the same outlier influence function.
                    anchor = _optical_sample_cap(
                        torch.nn.functional.smooth_l1_loss(size, torch.zeros_like(size)),
                        cfg.optical_sample_loss_cap, torch)
    # Radial Huber on the full Mandel vector. A componentwise Huber would
    # change the penalty on rotating the periodic coordinate frame.
    norm = torch.linalg.vector_norm(gap.reshape(-1))
    loss = torch.nn.functional.smooth_l1_loss(norm, torch.zeros_like(norm), beta=1.)
    loss = task_weight * (loss + anchor)
    if adjoint is not None and curvature.requires_grad:
        tangent_grad, = torch.autograd.grad(loss, curvature, retain_graph=True)
        extra, reason = adjoint(tangent_grad.detach())
        if extra is None:
            return relaxation_bound("adjoint_" + reason)
        loss = loss + extra
    return loss.to(dtype=dtype).to(device=graph.positions.device), ion


def _elastic_sample_indices(eligible, relaxed, fraction, rng):
    """Balance ion conventions inside one budget, without atom-count thinning."""
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        return candidates
    slots = max(1, int(round(len(candidates) * fraction)))
    fixed, internal = candidates[~relaxed[candidates]], candidates[relaxed[candidates]]
    if not len(fixed) or not len(internal):
        return rng.choice(candidates, size=slots, replace=False)
    # A single slot has equal chances for either stratum. Return unused
    # capacity to the other stratum, even when the configured fraction is 1.
    take = min(len(internal), max(slots - len(fixed), (slots + int(rng.integers(2))) // 2))
    return np.concatenate((rng.choice(internal, size=take, replace=False),
                           rng.choice(fixed, size=slots-take, replace=False)))
