

# Inference windows use the same hopping readout and phonon derivative
# as the full, differentiable training path. No new model parameters.
_WINDOW_INPUTS = ("H_realspace", "S_realspace", "bec", "static_polarizability_reduced", "zero_gap_prob",
                  *_EPC_FACTORS)


def _window_population(h, s, row, xp):
    """Two bounded k passes only if learned optical attention needs a band teacher."""
    n, d = row.nodes.stop-row.nodes.start, h.shape[1]
    width = min(row.snapshot["k_chunk"], max(1, 524288//(n*d)**2))
    def blocks():
        for i in range(0, len(row.k), width):
            points = row.k[i:i+width]
            metric = None if row.orthogonal else _bloch_blocks(s, row, points, xp)
            e, c = _band_eigh(_bloch_blocks(h, row, points, xp), metric, xp)
            yield e, c, metric
    v, b = [], []
    for e, _, _ in blocks():
        v.append(_bmax(e[:, row.occupied-1], 0, xp))
        b.append(_bmin(e[:, row.occupied], 0, xp))
        if xp is not torch:
            mx.eval(v[-1], b[-1])
    vbm, cbm = _bmax(_bstack(v, 0, xp), 0, xp), _bmin(_bstack(b, 0, xp), 0, xp)
    w = _barray(np.zeros(n), h, xp)
    start = 0
    for e, c, metric in blocks():
        w = w+_band_population_block(e, c, metric, row, vbm, cbm, xp, start=start)
        start += len(e)
        if xp is not torch:
            mx.eval(w)
    w = xp.maximum(w, xp.zeros_like(w))
    norm = _bsum(w, 0, xp)
    return xp.where(norm > 1.e-12, w/(norm+1.e-30), xp.ones_like(w)/n)


def _window_array(z, like, xp):
    z = np.asarray(z)
    return _barray(np.stack((z.real, z.imag), -1), like, xp)


def _window_metric_ritz(a, b):
    """Hermitian Rayleigh-Ritz in a small nonorthogonal trial space."""
    l = np.linalg.cholesky(.5*(b+b.conj().T))
    op = np.linalg.solve(l, .5*(a+a.conj().T))
    op = np.linalg.solve(l, op.conj().T)
    e, u = np.linalg.eigh(.5*(op+op.conj().T))
    return e, np.linalg.solve(l.conj().T, u)


class _SparseBlochPencil:
    """Image-exact block sparse H(k), S(k), with native Torch / MLX actions.

    Complex host vectors are the Rayleigh-Ritz work space, never an N by N
    orbital matrix. A sparse LU preconditioner is optional for hard interior
    spectra. The matrix-free branch only applies H, S and CG solves with S.
    """
    def __init__(self, h, s, row, point, xp):
        self.xp, self.n, self.d = xp, row.nodes.stop-row.nodes.start, h.shape[1]
        self.support = _band_support(row)
        self.size = _physical_bands(row,self.n*self.d)
        self.indices = None if self.support is None else _bindex(self.support.ids,h,xp)
        pairs, ids = np.unique(row.pairs, return_inverse=True)
        self.src, self.dst = np.divmod(pairs, self.n)
        self.i, self.j = _bindex(self.src, h, xp), _bindex(self.dst, h, xp)
        phase = _band_phase(np.asarray(point)[None], row.offset, h, xp)[0]
        ix = _bindex(ids.reshape(-1), h, xp)
        def fold(block):
            z = _bscatter(_bmul(block, phase[:, None, None], xp), ix, len(pairs), xp)
            if xp is not torch:
                mx.eval(z)
            return z
        self.h = fold(h)
        self.s = None if row.orthogonal else fold(s)
        self.eps = np.finfo(np.float64 if h.dtype == xp.float64 else np.float32).eps

    def _apply(self, mat, x):
        if mat is None:
            return x
        if self.support is not None:
            x = self.support.lift(x,self.xp)
        v = x.reshape(self.n, self.d, -1, 2)[self.j]
        out = _bscatter(_epc_mm(mat, v, self.xp), self.i, self.n, self.xp)
        y = out.reshape(self.n*self.d,-1,2)
        return y if self.indices is None else y[self.indices]

    def action(self, mat, x):
        if mat is None:
            return x
        return _complex_numpy(self._apply(mat, _window_array(x, mat, self.xp))).astype(np.complex128, copy=False)

    def solve_metric(self, rhs):
        if self.s is None:
            return rhs
        # 0.15 I <= S <= 6.85 I. Independent CG step sizes per RHS.
        xp = self.xp
        r = _window_array(rhs, self.s, xp)
        p, x = r, xp.zeros_like(r)
        norm = _bsum(r*r, (0, 2), xp)
        threshold = norm*(max(5.e-14, 8.*self.eps)**2)
        for j in range(128):
            y = self._apply(self.s, p)
            active = norm > threshold
            den = _bsum(y*p, (0, 2), xp)
            alpha = xp.where(active, norm/xp.where(active, den, xp.ones_like(den)), xp.zeros_like(den))
            x = x + p*alpha[None, :, None]
            r = r - y*alpha[None, :, None]
            new = _bsum(r*r, (0, 2), xp)
            beta = new/xp.where(active, norm, xp.ones_like(norm))
            p, norm = r+p*beta[None, :, None], new
            if j % 8 == 7:
                if xp is not torch:
                    mx.eval(x, norm, r, p)
                if not np.any(_mlx_numpy_of(norm > threshold)):
                    return _complex_numpy(x).astype(np.complex128, copy=False)
        raise RuntimeError("Sparse overlap CG did not converge")

    def preconditioner(self, shift):
        from scipy.sparse import bsr_matrix, eye
        from scipy.sparse.linalg import splu
        indptr = np.r_[0, np.cumsum(np.bincount(self.src, minlength=self.n))]
        def csc(a):
            if a is None:
                return eye(self.size, format="csc", dtype=np.complex128)
            matrix = bsr_matrix((_complex_numpy(a).astype(np.complex128), self.dst, indptr),
                                 shape=(self.n*self.d,)*2).tocsc()
            if self.support is not None:
                ids = self.support.ids
                matrix = matrix[:,ids][ids,:].tocsc()
            return matrix
        h, s = csc(self.h), csc(self.s)
        # A target can coincide with an eigenvalue. Change only the
        # preconditioner, always checking the residual in the original H,S.
        for delta in (1.e-7, -1.e-6, 1.e-5):
            try:
                return splu(h-(shift+delta)*s).solve, shift+delta
            except RuntimeError:
                continue
        raise RuntimeError("Singular spectral preconditioner")

    def local_inverse(self, shift):
        """Positive block-Jacobi preconditioner for the folded residual only.

        Memory is linear in the number of local domains. Damping is a
        numerical choice for the *preconditioner*, never a change to H or S.
        """
        length = max(1, 128//self.d)
        blocks = []
        h = _complex_numpy(self.h)
        s = _complex_numpy(self.s) if self.s is not None else None
        for start in range(0, self.n, length):
            end = min(self.n, start+length)
            lo, hi = np.searchsorted(self.src, [start, end])
            take = (self.dst[lo:hi] >= start) & (self.dst[lo:hi] < end)
            ids = np.flatnonzero(take)+lo
            n = end-start
            def local(a):
                if a is None:
                    return np.eye(n*self.d)
                x = np.zeros((n,n,self.d,self.d), dtype=np.complex128)
                x[self.src[ids]-start, self.dst[ids]-start] = a[ids]
                return x.transpose(0,2,1,3).reshape(n*self.d, n*self.d)
            lh,ls = local(h),local(s)
            lo,hi = start*self.d,end*self.d
            if self.support is not None:
                use = np.flatnonzero(self.support.active[start:end])
                sub = np.ix_(use,use)
                lh,ls = lh[sub],ls[sub]
                lo,hi = np.searchsorted(self.support.ids,(lo,hi))
            levels,vectors = _window_metric_ritz(lh,ls)
            weight = 1./((levels-shift)**2+1.e-6)
            blocks.append(((vectors*weight)@vectors.conj().T,slice(lo,hi)))
        def apply(x):
            return np.vstack([block@x[rows] for block, rows in blocks])
        return apply

    def solve(self, window, max_states, *, rtol, max_steps, solver, seed):
        low, high = window
        shift = .5*(low+high)
        n = self.size
        # Random blocks capture multiplicities which a single-vector
        # Lanczos sequence cannot recover in an exactly degenerate space.
        width = min(n, max(6, max_states+max(4, max_states//2)))
        rng = np.random.default_rng(seed)
        q = rng.normal(size=(n, width))+1j*rng.normal(size=(n, width))
        if solver == "sparse":
            precondition, pole = self.preconditioner(shift)
        else:
            precondition = pole = None
        # Orthogonal Krylov basis. In matrix-free mode, targeting the
        # interior requires (H-mu S) S^-1 (H-mu S), never (H-mu I)^2.
        limit = min(n, max(9*width, 72))
        correction = self.local_inverse(shift) if precondition is None and n > limit else None
        history = None
        for step in range(1, max_steps+1):
            q = np.linalg.qr(q, mode="reduced")[0]
            hq, sq = self.action(self.h, q), self.action(self.s, q)
            if precondition is not None:
                new = precondition(sq)
                theta, rot = _window_metric_ritz(sq.conj().T@new, q.conj().T@sq)
                dist = np.abs(theta)
                order = np.argsort(-dist)
                trial = q@rot[:, order]
                # Estimate distance of the next omitted state in energy
                # units. A converged guard outside both edges is required.
                distance = 1./np.maximum(dist[order], 1.e-300)-abs(pole-shift)
                pool = (trial, hq@rot[:, order], sq@rot[:, order])
            else:
                a = hq-shift*sq
                z = self.solve_metric(a)
                fq = self.action(self.h, z)-shift*self.action(self.s, z)
                q, hq, sq, fq = (q, hq, sq, fq) if history is None else tuple(
                    np.column_stack((old, v)) for old,v in zip(history, (q, hq, sq, fq)))
                theta, rot = _window_metric_ritz(q.conj().T@fq, q.conj().T@sq)
                distance = np.sqrt(np.maximum(theta, 0.))
                pool = (q@rot, hq@rot, sq@rot)
                new = (fq@rot-(pool[2]*theta))[:, :width]
            radius = .5*(high-low)
            guard = int(np.sum(distance <= radius))+1
            # The nearest pair can be equidistant from the chosen shift.
            # Rediagonalize H on the entire converged folded multiplet.
            take = min(len(distance), max(guard+1, max_states+2))
            if take < len(distance):
                take = int(np.searchsorted(distance, distance[take-1]+1.e-8, side="right"))
            v, hv, sv = (a[:, :take] for a in pool)
            e, u = _window_metric_ritz(v.conj().T@hv, v.conj().T@sv)
            vectors = v@u
            residual = np.linalg.norm(hv@u-(sv@u)*e, axis=0)
            scale = np.maximum(1., np.linalg.norm(hv@u, axis=0)+np.abs(e)*np.linalg.norm(sv@u, axis=0))
            distance_h = np.abs(e-shift)
            inside = (e >= low) & (e <= high)
            near = np.argsort(distance_h)[:min(len(e), int(inside.sum())+1)]
            if (guard <= len(distance) or len(distance) == n) and np.all(residual[near] <= rtol*scale[near]):
                if int(inside.sum()) > max_states:
                    raise ValueError("More states in the requested energy window than max_states")
                # Check the actual generalized equation once more after
                # applying the subspace transformation in model precision.
                x = vectors[:, inside]
                if x.shape[1]:
                    error = self.action(self.h,x)-self.action(self.s,x)*e[inside]
                    check = np.linalg.norm(error, axis=0)
                    if np.any(check > rtol*scale[inside]):
                        raise RuntimeError("Band residual exceeds tolerance in model precision")
                else:
                    check = residual[inside]
                return e[inside], x, check, step
            if precondition is None:
                if q.shape[1] == n:
                    break
                if q.shape[1]+width > limit and limit < n:
                    # Restart in an orthonormal Euclidean frame. Transform
                    # all cached images consistently with the new basis.
                    v, tri = np.linalg.qr(pool[0][:, :width], mode="reduced")
                    t = np.linalg.inv(tri)
                    history = (v, pool[1][:, :width]@t, pool[2][:, :width]@t, fq@rot[:, :width]@t)
                else:
                    history = q, hq, sq, fq
                base = history[0]
                if correction is not None:
                    new = correction(new)
                for _ in range(2):
                    new -= base@(base.conj().T@new)
                # Deflated residuals can vanish on invariant subspaces.
                u, values, _ = np.linalg.svd(new, full_matrices=False)
                rank = min(n-base.shape[1], int(np.sum(values > 1.e-14)))
                if not rank:
                    raise RuntimeError("Increase max_states to enclose the complete spectral window")
                new = u[:, :rank]
            q = new
        raise RuntimeError("Targeted band solver did not converge with an exterior guard state")


# SI conversion of eV, reduced Planck constant in eV s. The energy
# derivative in the transport integrals is always with respect to eV.
_ELECTRON_CHARGE_C = 1.602176634e-19
_HBAR_EV_S = 6.62607015e-34/(2.*math.pi*_ELECTRON_CHARGE_C)


def _transport_mesh(points, pbc, weights, label, explicit):
    """Require a full quadrature, never infer a volume element from a band path."""
    points = np.asarray(points, dtype=np.float64)[:, pbc]
    if not points.shape[1] or not np.all(np.isfinite(points)):
        raise ValueError("DC transport requires a finite periodic Brillouin-zone grid")
    # Periodic representatives only, no double weight at the zone boundary.
    coords = (points+.5) % 1.-.5
    keys = np.rint(coords*1.e7).astype(np.int64) % 10000000
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError(f"Duplicate reciprocal images in {label} quadrature")
    fitted = _mesh_weights(weights, len(points), label)
    if explicit:
        if fitted is None:
            raise ValueError(f"Explicit full-zone integration requires {label}")
        active = coords[fitted > 0.]
        if np.linalg.matrix_rank(active[1:]-active[:1], tol=1.e-7) < coords.shape[1]:
            raise ValueError(f"{label} do not span the periodic subspace")
        return fitted
    size = 1
    for axis in keys.T:
        values = np.unique(axis)
        size *= len(values)
        if len(values) < 2 or np.max(abs(np.diff(np.r_[values, values[:1]+10000000])
                                          -10000000./len(values))) > 2.:
            raise ValueError(f"Require a uniform full-zone mesh for {label}, not a high-symmetry path")
    if size != len(keys) or (fitted is not None and not np.allclose(fitted*len(keys), 1., atol=1.e-7)):
        raise ValueError(f"Nonuniform {label} require explicit full-zone quadrature")
    return np.full(len(keys), 1./len(keys))


def _fermi_pair(x):
    # Retain the minority carrier and the derivative even when f rounds to 1.
    z = np.exp(-abs(x))
    small = z/(1.+z)
    large = 1./(1.+z)
    return np.where(x >= 0., small, large), np.where(x >= 0., large, small)


def _fermi_fixed_count(energies, weights, filling, kt):
    """Chemical potential for states per spin block. Energies sorted at each k.

    For integer filling balance electrons and holes using a common scale.
    Summing the occupations of the filled bands would round to an integer
    long before the two minority populations balance in a wide-gap crystal.
    """
    if (not math.isfinite(kt) or kt <= 0. or not 0. < filling < energies.shape[1]
            or not np.isfinite(energies).all()):
        raise ValueError("Require finite bands, positive kBT and a representable partial filling")
    m = int(round(filling))
    val, cond = energies[:, :m], energies[:, m:]
    low = float(energies.min())-100.*kt
    high = float(energies.max())+100.*kt
    empty = float(cond.min()) if cond.size else math.inf
    full = float(val.max()) if val.size else -math.inf
    for _ in range(72):
        mu = .5*(low+high)
        # Scale away common thermal activation even for kBT << E_gap.
        lift = max(0., min(mu-full, empty-mu)) if m == filling else 0.
        def carriers(offset):
            mag = np.exp((lift-np.maximum(offset, 0.))/kt)
            return (mag/(1.+np.exp(-np.abs(offset)/kt))).sum(axis=1)
        imbalance = float(weights @ (carriers(cond-mu)-carriers(mu-val))) + (m-filling)
        if imbalance == 0. or mu in (low, high):
            break
        if imbalance < 0.:
            low = mu
        else:
            high = mu
    fraction, holes = _fermi_pair((energies-mu)/kt)
    occupied = float(weights @ fraction.sum(axis=1))
    dos = float(weights @ (fraction*holes).sum(axis=1))/kt
    if abs(occupied-filling) > 1.e-9*max(1., filling):
        raise RuntimeError("Chemical potential not resolved at this temperature and energy precision")
    return mu, occupied, dos


def _transport_statistics(energies, weights, density_factor, temperatures, mu, density, carrier):
    """Fermi level in eV or inverse problem at fixed electron/hole concentration."""
    if (mu is None) == (density is None):
        raise ValueError("Specify either fermi_ev or carrier_density_cm, not both")
    def occupation(chemical):
        x = (energies[None]-chemical[:, None, None])/(_KB_EV_K*temperatures[:, None, None])
        f, h = _fermi_pair(x)
        rho = density_factor*np.einsum("k,tkb->t", weights, h if carrier == "holes" else f)
        return f, h, rho
    if mu is None:
        density = np.broadcast_to(np.asarray(density, dtype=float), temperatures.shape)
        if carrier == "all" or not np.all((density > 0.) & (density < density_factor*energies.shape[1])):
            raise ValueError("Fixed density needs a proper electron or hole window with sufficient states")
        span = 120.*_KB_EV_K*temperatures
        lo, hi = np.min(energies)-span, np.max(energies)+span
        for _ in range(80):
            mid = .5*(lo+hi)
            rho = occupation(mid)[2]
            up = rho > density if carrier == "holes" else rho < density
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        mu = .5*(lo+hi)
    else:
        mu = np.broadcast_to(np.asarray(mu, dtype=float), temperatures.shape)
        if not np.isfinite(mu).all():
            raise ValueError("Non-finite Fermi energy")
    f, h, number = occupation(mu)
    if density is not None and np.any(abs(number/density-1.) > 1.e-8):
        raise RuntimeError("The density inversion did not converge")
    return mu, f*h/(_KB_EV_K*temperatures[:, None, None]), number


def _transport_star_group(axes, rotations):
    """Cartesian action on periodic currents. Use only crystal symmetries
    preserved by the actual Hamiltonian, magnetic state and scattering rates.
    Equivalent operations on the periodic subspace are counted once.
    """
    x = np.asarray(rotations, dtype=np.float64)
    if (x.ndim != 3 or x.shape[1:] != (3, 3) or not len(x) or not np.isfinite(x).all()
            or not np.allclose(x @ x.transpose(0, 2, 1), np.eye(3), atol=2.e-7, rtol=0.)):
        raise ValueError("star_rotations require finite orthogonal Cartesian 3x3 matrices")
    axes = np.asarray(axes, float)
    rotated = axes @ x.transpose(0, 2, 1)
    action = np.rint(rotated @ np.linalg.pinv(axes)).astype(np.int64)
    if (not np.allclose(action @ axes, rotated, rtol=0., atol=3.e-7*np.linalg.norm(axes))
            or np.any(np.abs(np.rint(np.linalg.det(action))) != 1)):
        raise ValueError("A star rotation does not preserve the periodic lattice")
    unique, idx = np.unique(action, axis=0, return_index=True)
    # Check closure in the lattice basis, including inversion of every
    # element. A list of coset representatives for just one k is insufficient.
    keys = {tuple(u.ravel()) for u in unique}
    if any(tuple((v @ w).ravel()) not in keys for v in unique for w in unique):
        raise ValueError("star_rotations must supply the closed point group")
    basis = np.linalg.qr(axes.T, mode="reduced")[0]
    return basis.T @ x[idx].transpose(0, 2, 1) @ basis


def _transport_multiplets(energies):
    """Average unresolved energies in linear space, without forming pair lists."""
    e = np.asarray(energies, dtype=float).copy()
    if e.shape[1] < 2:
        return e, {}
    sep = np.diff(e, axis=1) >= 1.e-4
    groups = {}
    for i in np.flatnonzero(~sep.all(axis=1)):
        starts = np.flatnonzero(np.r_[True, sep[i], True])
        groups[i] = np.diff(starts)
        e[i] = _average_band_groups(e[i], groups[i])
    return e, groups


def _transport_factors(velocities, dyads, groups, basis):
    v = velocities.reshape(-1, 3)
    if not groups:
        return v@basis, slice(None)
    multiplicity = np.ones(velocities.shape[:2], dtype=np.int64)
    for i, g in groups.items():
        multiplicity[i] = np.repeat(g, g)
    multiplicity = multiplicity.ravel()
    factors, idx = v, np.arange(len(v))
    if np.any(multiplicity > 1):
        # The centroid of a crossing is not its current variance.
        # Each repeated state's dyad is a trace over its whole subspace.
        deg = np.flatnonzero(multiplicity > 1)
        vals, vec = np.linalg.eigh(dyads.reshape(-1, 3, 3)[deg])
        roots = np.sqrt(np.maximum(vals, 0.))[:, :, None]*vec.transpose(0, 2, 1)
        ids = np.flatnonzero(multiplicity == 1)
        factors = np.vstack((v[ids], roots.reshape(-1, 3)))
        idx = np.r_[ids, np.repeat(deg, 3)]
    return factors@basis, idx


def _transport_integrate(tiles, cell_axes, temperatures, mu, star_rotations):
    """Streaming QR of charge and heat currents, with exact star reduction.

    The triangular factors preserve the voltage least-squares problem and
    its residual norm. This avoids squaring the condition number and losing
    low-temperature heat flux to cancellation in L2 - L1 L0^+ L1.
    """
    basis = np.linalg.qr(cell_axes.T, mode="reduced")[0]
    d = basis.shape[1]
    star = None if star_rotations is None else _transport_star_group(cell_axes, star_rotations)
    packed = [np.empty((0, 2*d)) for _ in temperatures]
    for energies, velocities, dyads, groups, measure in tiles:
        factors, idx = _transport_factors(velocities, dyads, groups, basis)
        levels = energies.reshape(-1)[idx, None]
        for j, (beta, fermi) in enumerate(zip(measure, mu)):
            a = factors*np.sqrt(beta.reshape(-1)[idx, None])
            b = a*(levels-fermi)
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise FloatingPointError("Nonfinite transport integral")
            matrix = np.vstack((packed[j], np.column_stack((a, b))))
            packed[j] = np.linalg.qr(matrix, mode="r")
    results = []
    for t, r in zip(temperatures, packed):
        a, b = r[:, :d], r[:, d:]
        if not np.any(a):
            raise ValueError("No current-carrying states in the integration window")
        if star is not None and len(star) > 1:
            # A star multiplicity scales density but cannot rotate v v^T.
            a = (a @ star).reshape(-1, d)/math.sqrt(len(star))
            b = (b @ star).reshape(-1, d)/math.sqrt(len(star))
        voltage = np.linalg.lstsq(a, b, rcond=1.e-12)[0]
        heat = b-a@voltage
        results.append((_ELECTRON_CHARGE_C*basis@(a.T@a)@basis.T, -basis@voltage@basis.T/t,
                        _ELECTRON_CHARGE_C/t*basis@(heat.T@heat)@basis.T))
    return tuple(map(np.stack, zip(*results)))


def _multiplet_pairs(levels):
    """Contiguous groups in energy order, packed without an all-band square."""
    boundaries = np.r_[True, np.diff(levels) >= 1.e-4, True]
    starts = np.flatnonzero(boundaries)
    lengths = np.diff(starts)
    repeats = np.repeat(lengths, lengths)
    rows = np.repeat(np.arange(len(levels)), repeats)
    ids = np.cumsum(repeats)-repeats
    cols = np.repeat(np.repeat(starts[:-1], lengths), repeats) + np.arange(len(rows))-ids[rows]
    return rows, cols, lengths


def _average_band_groups(a, lengths):
    if len(lengths) == a.shape[0]:
        return a
    ix = np.cumsum(lengths)-lengths
    means = np.add.reduceat(a, ix, axis=0)/lengths.reshape((-1,)+(1,)*(a.ndim-1))
    return np.repeat(means, lengths, 0)


def _complete_band_interval(e, lo, hi, max_states):
    keep = (e >= lo) & (e <= hi)
    if int(keep.sum()) > max_states:
        raise ValueError("More states in the requested energy window than max_states")
    if np.any((np.diff(e) < 1.e-4) & (keep[:-1] != keep[1:])):
        raise ValueError("Energy window splits a degenerate electronic multiplet")
    return keep


def _epc_window_fields(win, points):
    """Batch independent Ewald stencils without coupling their acoustic gauges.

    Missing reciprocal images use a zero vector with identically zero
    Coulomb weight. All Cartesian evaluations share the scalar forward.
    The co-moving projection must use the nearest image of *each* q.
    """
    row, xp = win.epc, win.xp
    if not row.dimension or row.short_only:
        return None, None
    translations, reciprocal, limit2, _ = win.grid
    q = points-np.rint(points)
    waves = translations[None]+(q @ reciprocal)[:, None]
    r2 = np.sum(waves*waves, -1)
    multiple = row.asr_radius and np.any((r2 < row.asr_radius**2).sum(-1) > 1)
    if row.sheet_normal is not None or multiple:
        # Multiple carriers require a per-point Gram matrix.
        # The two mirror channels use different test functions and the
        # same unit carrier for the translation projection. Pack after
        # projecting to retain that distinction at each reciprocal origin.
        blocks = [win._fields(point, split_vertex=True) for point in points]
        template = next((v[0] for v in blocks if v[0] is not None), None)
        if template is None:
            return None, None
        capacity = max((v[0][0].shape[0] if v[0] is not None else 0) for v in blocks)

        def pack(items, index):
            ref = template[index]
            size = 0 if items is None else items[index].shape[0]
            if size == capacity:
                return items[index]
            pad = _barray(np.zeros((capacity-size, *ref.shape[1:])), ref, xp)
            return pad if not size else _bcat((items[index], pad), 0, xp)

        return tuple(tuple(_bstack([pack(v[a], j) for v in blocks], 0, xp)
                           for j in range(3)) for a in (0, 1))
    keep = (r2 > 0.) & (r2 < limit2)
    counts = keep.sum(-1)
    width = int(counts.max())
    if not width:
        return None, None
    nq, n = len(points), len(row.masses)
    packed = np.zeros((nq, width, 3))
    packed[np.arange(width)[None] < counts[:, None]] = waves[keep]
    raw = replace(row, asr_radius=None, phase_origin=None)
    phase, charge, potential = _epc_polar_fields(packed.reshape(-1, 3), win.positions, win.born, win.alpha,
                                                win.metal, raw, xp, q_tf=win.q_tf)
    phase = phase.reshape(nq, width, n, 2)
    source = charge.reshape(nq, width, n, 3, 2)
    potential = potential.reshape(nq, width)
    gamma = np.all(q == 0., axis=1)
    moving = source
    if row.asr_radius and width > 1:
        norms = np.linalg.norm(packed, axis=-1)
        norms[norms == 0.] = np.inf
        nearest = np.argmin(norms, axis=1)
        ratio = np.minimum(norms[np.arange(nq), nearest]/row.asr_radius, 1.)
        carrier = phase[_bindex(np.arange(nq), phase, xp), _bindex(nearest, phase, xp)][:, None, :, None, :]
        dual = carrier*_barray(np.array([1., -1.]), carrier, xp)
        common = _bsum(_bmul(source, carrier, xp), 2, xp)[:, :, None]/n
        weights = _c2_cutoff_unit(ratio)[:, None]*(np.arange(width)[None] != nearest[:, None])
        moving = source-_barray(weights, source, xp)[:, :, None, None, None]*_bmul(common, dual, xp)
    if row.asr_radius and gamma.any():
        zero = source-_bsum(source, 2, xp)[:, :, None]/n
        mask = _bindex(gamma, phase, xp)[:, None, None, None, None] > 0
        moving = xp.where(mask, zero, moving)
    fields = phase, moving.reshape(nq, width, 3*n, 2), potential
    if row.phase_origin is None:
        return fields, fields
    site = row.phase_origin
    common = xp.broadcast_to(phase[:, :, site:site+1], phase.shape)
    return fields, (common, fields[1], potential)


def _epc_window_frames(win, first, points, matrices, mode_indices):
    """Read precomputed modes or diagonalize a bounded IFC tile once."""
    xp, epc = win.xp, win.epc
    dyn_fields, packed = _epc_window_fields(win, points)
    if matrices is not None:
        freq, modes = _epc_diagonalize_modes(epc, matrices, points, dyn_fields, win.h, xp)
        if xp is not torch:
            mx.eval(freq, modes)
        freq, modes = _mlx_numpy_of(freq), _mlx_numpy_of(modes)
    else:
        freq = epc.frequencies[first:first+len(points)]
        modes = epc.modes[first:first+len(points)]
    n = freq.shape[1]
    ids = np.arange(n) if mode_indices is None else _quantum_axis_indices(mode_indices, n, "mode_indices")
    if len(ids) < n:
        dense = np.zeros(n, bool)
        dense[ids] = True
        if np.any((np.diff(freq, axis=1) < 1.e-7) & (dense[1:] != dense[:-1])):
            raise ValueError("Mode selection splits a degenerate multiplet")
    frames = [(None if packed is None else tuple(x[i] for x in packed), freq[i], modes[i], ids)
              for i in range(len(points))]
    return frames, packed


def _epc_window_output(k, points, start, first, incoming, outgoing, frames, projected, xp, *,
                       amplitudes, response_frame, reduce):
    """Reduce complete multiplets and transfer one q tile, retaining the public order."""
    e, c = incoming
    f, d = outgoing
    nq, nk, ni, nf = len(points), len(k), e.shape[-1], f.shape[-1]
    short, total = projected
    freq = np.stack([w[ids] for _, w, _, ids in frames])
    nm = freq.shape[1]
    omega = _barray(freq, e, xp)
    zpf2 = _epc_zero_point(omega, xp)
    val = _bsum(total*total, -1, xp)
    mixed = (_epc_averager(f, xp).reshape(nq, nk, 1, nf, nf) @ val @ _epc_averager(e, xp)[:, None])
    measured = xp.swapaxes(mixed.reshape(nq, nk, nm, nf*ni), -1, -2)
    modes = _epc_averager(omega, xp, 1.e-7)
    intensity = (measured @ _bt(modes, xp)[:, None])*zpf2[:, None, None]
    # Keep the mode axis last in every representation.
    if reduce is not None:
        left = xp.broadcast_to(e, (nq, nk, ni)).reshape(nq*nk, ni)
        w = xp.broadcast_to(omega[:, None], (nq, nk, nm)).reshape(nq*nk, nm)
        widths = reduce(left, f, w, intensity.reshape(nq*nk, nf, ni, nm), xp)
        values = widths.reshape(-1, nq, nk, ni)
    else:
        if xp is not torch:
            mx.eval(intensity, e, f)
        values = _mlx_numpy_of(intensity).reshape(nq, nk, nf, ni, nm)
        left = _mlx_numpy_of(e)
        right = _mlx_numpy_of(f).reshape(nq, nk, nf)
        if amplitudes:
            zpf = xp.sqrt(zpf2)
            def amplitudes_of(a):
                raw = a*zpf[:, None, :, None, None, None]
                return _complex_numpy(raw).transpose(0, 1, 3, 4, 2)
            all_g, sr_g = amplitudes_of(total), amplitudes_of(short)
    if response_frame:
        u = _complex_numpy(c)
        v = _complex_numpy(d).reshape(nq, nk, d.shape[1], nf)
    output = []
    for i, (_, _, vectors, ids) in enumerate(frames):
        row = dict(k_start=start, q_index=first+i, phonon_freq_mev=1000.*freq[i])
        if reduce is not None:
            row["reduced"] = values[:, i].copy()
        else:
            row.update(k_points=k.copy(), q_point=points[i].copy(), mode_indices=ids.copy(),
                       incoming_ev=left.copy(), outgoing_ev=right[i].copy(), g_mnnu_sq=values[i].copy())
            if amplitudes:
                row.update(g_mnnu_ev=all_g[i].copy(), g_short_mnnu_ev=sr_g[i].copy())
        if response_frame:
            row["_response_frame"] = (u.copy(), v[i].copy(), vectors[ids])
        output.append(row)
    return output
