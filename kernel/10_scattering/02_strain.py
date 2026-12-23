

def _epc_fixed_metric_projection(vertex, c, d, xp):
    return _epc_mm(_epc_mm(_bdagger(d, xp)[:, None], vertex, xp), c[:, None], xp)


def _epc_fixed_metric_adjoint(c, d, a, weights, phase_bar, xp):
    """Adjoint on two complete unitary frames, S=I and dS=0.

    A band-independent intensity weight has zero derivative under
    rotations of that frame. Cancel it before taking a small-gap adjoint.
    Coherent phase observables share the projection and its pullback.
    """
    w = 2.*weights[..., None]
    bar = w*a+phase_bar
    left = (w-_epc_rotation_offset(w, 2, xp))*a+phase_bar
    right = (w-_epc_rotation_offset(w, 3, xp))*a+phase_bar
    da = _epc_mm(_epc_mm(d[:, None], bar, xp), _bdagger(c, xp)[:, None], xp)
    def tangent(x):
        # K = C^H dC is skew-Hermitian in a fixed orthonormal basis.
        # Project mode by mode, before large, cancelling Hermitian parts
        # reach either the phonon reduction or the small-gap resolvent.
        # Do not turn a one-sided derivative into a nonzero masked column.
        # Removing the Hermitian part on a symmetric support preserves the
        # differential and exactly zero columns survive the frame rotation.
        live = (x[..., 0] != 0.) | (x[..., 1] != 0.)
        both = live & xp.swapaxes(live, -1, -2)
        return _bsum(xp.where(both[..., None], .5*(x-_bdagger(x, xp)), x), 1, xp)
    gc = tangent(_epc_mm(_bdagger(a, xp), right, xp))
    gd = tangent(_epc_mm(a, _bdagger(left, xp), xp))
    return da, _epc_mm(c, gc, xp), _epc_mm(d, gd, xp)


class _EPCFixedMetric(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vertex, c, d):
        a = _epc_fixed_metric_projection(vertex, c, d, torch)
        ctx.save_for_backward(c, d, a)
        return (a*a).sum(-1), a

    @staticmethod
    def backward(ctx, weights, phase_bar):
        return _epc_fixed_metric_adjoint(*ctx.saved_tensors, weights, phase_bar, torch)


class _EPCIntensity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, u, e, c, f, d, si, so):
        m, w = _epc_amplitudes(v, u, e, c, f, d, torch)
        ctx.save_for_backward(e, c, f, d, si, so, m, w)
        return (m*m).sum(-1)

    @staticmethod
    def backward(ctx, cotangent):
        return _epc_intensity_adjoint(*ctx.saved_tensors, cotangent, torch)


def _epc_band_intensity(vertex, overlap, incoming, outgoing, frequencies, xp, *,
                        metric=None, orthogonal=False, coherent=False, connection=None):
    """Mode, final and initial degeneracies are all averaged at the intensity level."""
    e, c = incoming
    f, d = outgoing
    amplitude = None
    if orthogonal:
        projection = _EPCFixedMetric.apply if xp is torch else _mlx_epc_fixed_metric
        sq, amplitude = projection(vertex, c, d)
    elif metric is None or connection is not None:
        amplitude, _ = _epc_amplitudes(vertex, overlap, e, c, f, d, xp)
        sq = _bsum(amplitude*amplitude, -1, xp)
    elif xp is torch:
        sq = _EPCIntensity.apply(vertex, overlap, e, c, f, d, *metric)
    else:
        sq = _mlx_epc_intensity(vertex, overlap, e, c, f, d, *metric)[0]
    if connection is not None:
        # A coherent correction is added to the amplitude, never to |g|².
        amplitude = amplitude+connection
        sq = _bsum(amplitude*amplitude, -1, xp)
    sq = _epc_averager(f, xp)[:, None] @ sq @ _epc_averager(e, xp)[:, None]
    groups = _epc_averager(frequencies, xp, 1.e-7)
    subscripts = "uv,kvij->kiju" if frequencies.ndim == 1 else "kuv,kvij->kiju"
    intensity = xp.einsum(subscripts, groups, sq)
    return (intensity, amplitude) if coherent else intensity


_KB_EV_K = 8.617333262145179e-5


def _epc_scattering(incoming, outgoing, omega, g2, mu, xp, *, kbt=300.*_KB_EV_K, sigma=.025,
                    k_weights=None, linewidth_only=False, cutoff_ev=0., scattering_bands=None):
    """Positive half-width |Im Sigma| [K,N] or [K,T,N] in eV.

    Bose and Pauli factors are separable. A multi-temperature integral
    evaluates the two energy deltas once, without a [T,K,M,N,V] tensor.
    Final states in a scattering sum are independent of the plotted g window.
    """
    exp = torch.exp if xp is torch else _mlx_exp
    def gaussian(x):
        return exp(-.5*(x/sigma)**2)/(math.sqrt(2.*math.pi)*sigma)
    multi = np.ndim(kbt) != 0
    if not (math.isfinite(sigma) and sigma > 0. and math.isfinite(cutoff_ev) and cutoff_ev >= 0.):
        raise ValueError("Require positive Gaussian width and nonnegative phonon cutoff in eV")
    if scattering_bands is not None:
        idx = _bindex(scattering_bands, incoming, xp)
        outgoing, g2 = outgoing[:, idx], g2[:, idx]
    # Independent q samples may be flattened together with the initial
    # k axis for a quadrature. In this case the mode index alone is not
    # a common spectral bin for alpha²F.
    separate = omega.ndim == 2
    if separate and (not linewidth_only or omega.shape != (incoming.shape[0], g2.shape[-1])):
        raise ValueError("A (point,mode) grid is supported only for matching pointwise linewidths")
    positive = omega > cutoff_ev
    w = xp.where(positive, omega, xp.ones_like(omega))
    if multi:
        temperatures = np.asarray(kbt, dtype=float)
        if (temperatures.ndim != 1 or not temperatures.size or
                not np.isfinite(temperatures).all() or np.min(temperatures) < 0.):
            raise ValueError("Scattering requires a nonempty grid of nonnegative kBT")
        t = _barray(temperatures, incoming, xp)
        if isinstance(mu, (np.ndarray, list, tuple)):
            aligned = np.broadcast_to(np.asarray(mu, float), temperatures.shape).copy()
            if not np.isfinite(aligned).all():
                raise ValueError("Chemical potentials must be finite in eV")
            mu = _barray(aligned, incoming, xp)
        t = xp.where(t > 0., t, xp.ones_like(t))
        gap = outgoing[..., None]-mu
        x, y = gap/t, w[..., None]/t
    else:
        if not (math.isfinite(kbt) and kbt >= 0.):
            raise ValueError("Scattering requires nonnegative kBT")
        gap = outgoing-mu
        x, y = gap/(kbt or 1.), w/(kbt or 1.)
    # Compute electrons and holes separately. Subtracting f from one
    # destroys exponentially small but measurable low-temperature rates.
    pos = x >= 0.
    a = exp(xp.where(pos, -x, x))
    fermi = xp.where(pos, a, xp.ones_like(a))/(1.+a)
    holes = xp.where(pos, xp.ones_like(a), a)/(1.+a)
    bose = .5*exp(-y)*(1.+1./xp.tanh(.5*y))
    if (multi and np.min(temperatures) == 0.) or (not multi and not kbt):
        f0 = .5*(1.-xp.sign(gap))
        if multi:
            zero = _barray(temperatures, incoming, xp) == 0.
            fermi = xp.where(zero, f0, fermi)
            holes = xp.where(zero, 1.-f0, holes)
            bose = xp.where(zero, xp.zeros_like(bose), bose)
        else:
            fermi, holes, bose = f0, 1.-f0, xp.zeros_like(bose)
    delta = incoming[:, None, :, None]-outgoing[:, :, None, None]
    if separate:
        positive, w = positive[:, None, None, :], w[:, None, None, :]
        if not multi:
            bose = bose[:, None, None, :]
    weight = xp.where(positive, g2, xp.zeros_like(g2))
    if multi:
        emit, absorb = weight*gaussian(delta-w), weight*gaussian(delta+w)
        linewidth = math.pi*(xp.swapaxes(_bsum(emit+absorb, 1, xp) @ bose, 1, 2)
                             + xp.swapaxes(holes, 1, 2) @ _bsum(emit, 3, xp)
                             + xp.swapaxes(fermi, 1, 2) @ _bsum(absorb, 3, xp))
    else:
        scale = ((bose+holes[..., None, None])*gaussian(delta-w)
                 + (bose+fermi[..., None, None])*gaussian(delta+w))
        linewidth = math.pi*_bsum(weight*scale, (1, 3), xp)
    if linewidth_only:
        return linewidth
    if multi:
        dos = gaussian(incoming[..., None]-mu)
        if k_weights is not None:
            dos = dos*_barray(k_weights, g2, xp)[:, None, None]
        shell = gaussian(gap)[:, :, None, :]*dos[:, None, :, :]
        strength = (xp.swapaxes(shell.reshape(-1, len(temperatures)), 0, 1)
                    @ weight.reshape(-1, w.shape[0])) / (_bsum(dos, (0, 1), xp)[:, None]+1.e-20)
    else:
        dos = gaussian(incoming-mu)
        if k_weights is not None:
            dos = dos*_barray(k_weights, g2, xp)[:, None]
        shell = gaussian(gap)[:, :, None]*dos[:, None, :]
        strength = _bsum(weight*shell[..., None], (0, 1, 2), xp) / (_bsum(dos, (0, 1), xp)+1.e-20)
    return linewidth, strength, 2.*_bsum(strength/w, -1, xp)


@dataclass
class _EPCRow:
    band: _BandRow
    records: np.ndarray
    triples: np.ndarray
    partner: np.ndarray
    bond: np.ndarray
    counts: np.ndarray
    q: np.ndarray
    waves: list
    dimension: int
    measure: float
    masses: np.ndarray
    radius: float
    ewald: float
    metal_gate: bool
    frequencies: Optional[np.ndarray] = None
    modes: Optional[np.ndarray] = None
    dynamical: Optional[list] = None
    phonon_engine: Any = None
    exact: Any = None
    fermi: Optional[float] = None
    probe: Optional[np.ndarray] = None
    graph: Optional[int] = None
    asr_radius: Optional[float] = None
    compact: Optional[bool] = None
    rotation: Optional[np.ndarray] = None
    quadrupole: Optional[np.ndarray] = None
    q_tf: Optional[float] = None
    temperature_k: Optional[float] = None
    broadening_ev: Optional[float] = None
    k_weights: Optional[np.ndarray] = None
    q_weights: Optional[np.ndarray] = None
    sheet_normal: Optional[np.ndarray] = None
    born_input: Optional[np.ndarray] = None
    field_scale: float = 1.
    short_only: bool = False
    screening: Optional[np.ndarray] = None
    metal: Optional[float] = None
    requested: Optional[Tuple[str, ...]] = None
    phase_window: Optional[tuple] = None
    return_short_dynamical: bool = False
    total_dynamical: Any = None
    temperature_grid_k: Optional[np.ndarray] = None
    chemical_potentials_ev: Optional[np.ndarray] = None
    scattering_bands: Optional[np.ndarray] = None
    phfreq_cutoff_mev: float = 0.
    range_tensor: Optional[np.ndarray] = None
    phase_origin: Optional[int] = None
    # Preserve both when replacing a row for snapshots and AD dynamical matrices.
    translation_basis: Optional[np.ndarray] = None
    image_layout: Optional[tuple] = None
    carrier_threshold: Optional[float] = None
    dn_dmu: Optional[float] = None
    frequency_target: bool = False
    vertex_window: Optional[tuple] = None
    force_coherence: bool = False
    internal_strain: Any = None
    observe_work: bool = False


@dataclass(frozen=True)
class _InternalStrain:
    """Clamped reference geometry for the response to an independent displacement.

    For each site minimize sum w |v_t - theta x r|² over the common
    infinitesimal rotation, with v = u_j(R)-u_i and v_t transverse to r.
    This is a projection of the deformation, not a positivity constraint
    on the Hessian. Signed stretch, bend, radial contrasts and three
    collective site coefficients all give zero work for rigid motion.
    """
    source: np.ndarray
    target: np.ndarray
    image: np.ndarray
    unit: np.ndarray
    root: np.ndarray
    rotation: np.ndarray
    inverse_mass: np.ndarray
    shell: np.ndarray
    radius: float
    # Immutable geometry only. Optional compact maps are not weights.
    maps: Optional[dict] = None

    def gram(self, point):
        """Seven upper triangles per site, in the coefficient order of action().

        For a small repeated geometry factor B†P K P B once. This is a
        change of contraction order, not a cached response or an inferred
        force field. A real boundary phase needs only one quadrature.
        """
        src, dst = self.source, self.target
        n = len(self.inverse_mass)
        w = 3*n
        d = np.eye(w).reshape(n, 3, w)*self.inverse_mass[:, None, None]
        angle = self.image @ point
        phase = (1.-2.*(np.rint(2.*angle) % 2.) if np.array_equal(2.*point, np.rint(2.*point))
                 else np.exp(2j*math.pi*angle))
        c = self.root[:, None, None]
        b = c*(phase[:, None, None]*d[dst]-d[src])
        def sum_site(x):
            s = np.zeros((n, *x.shape[1:]), x.dtype)
            np.add.at(s, src, x)
            return s
        r = self.rotation
        u = b - r @ sum_site(r.transpose(0,2,1) @ b)[src]
        normal = self.unit[:, None, :] @ b
        tangential = u - self.unit[:, :, None]*normal
        def square(x):
            return x.conj().transpose(0,2,1) @ x
        # Never keep an [edge,3N,3N] array in a backpropagation tape.
        def pair(x):
            y = square(x)
            return sum_site(y), sum_site(y*self.shell[:, None, None])
        axial, slope = pair(normal)
        bend, tilt = pair(tangential)
        average = sum_site(c*u)
        moment = sum_site((self.root[:, None]*self.unit)[:, :, None, None]*u[:, None])
        trace = moment.trace(axis1=1, axis2=2)[:, None]
        dev = .5*(moment+moment.swapaxes(1,2))-np.eye(3)[None, :, :, None]*trace[:, None]/3.
        t = np.stack((axial, bend, slope, tilt, square(trace), square(dev.reshape(n, 9, w)),
                      square(average)), axis=1)
        i, j = np.triu_indices(w)
        y = t.reshape(n*7, w, w)[:, i, j]
        return np.ascontiguousarray(np.stack((y.real, y.imag), -1) if np.iscomplexobj(y)
                                    else y[:, :, None])

    def cached(self, q, cache, key):
        """Bound the additional workspace. Fall back to native column tiles."""
        n = len(self.inverse_mass)
        d = 3*n
        full_cost = 8*7*n*d*(d+1)
        if (full_cost > min(cache.limit//32, 1 << 18) or len(q)*full_cost > 1 << 22 or
                len(self.source)*d*d > 1 << 18):
            return self
        # The response topology can extend beyond the ground graph.
        hash_ = hashlib.blake2b(key, digest_size=32)
        for x in (self.source, self.target, self.image, self.root, self.shell):
            hash_.update(np.ascontiguousarray(x))
        seed = hash_.digest()
        maps = {}
        for point in np.asarray(q, dtype=np.float64):
            tag = point.tobytes()
            maps[tag] = cache.gram_for(seed+tag, self, point)
        return replace(self, maps=maps)

    def contract(self, q, coefficients, xp):
        arrays = [self.maps[x.tobytes()] for x in np.asarray(q, dtype=np.float64)]
        d = 3*len(self.inverse_mass)
        real = all(t.shape[2] == 1 for t in arrays)
        if not real:
            arrays = [t if t.shape[2] == 2 else np.pad(t, ((0,0),(0,0),(0,1))) for t in arrays]
        entries = np.stack(arrays, 1)
        width = len(q)
        m = _barray(entries.reshape(entries.shape[0], -1), coefficients, xp)
        packed = (coefficients.reshape(1, -1) @ m).reshape(width, -1, 1 if real else 2)
        i, j = np.triu_indices(d)
        lookup = np.empty((d, d), np.int32)
        lookup[i, j] = lookup[j, i] = np.arange(len(i))
        matrix = packed[:, _bindex(lookup, coefficients, xp)]
        if real:
            return _bpair(matrix[..., 0], xp)
        return _bstack((matrix[..., 0], matrix[..., 1]*_barray(
            np.sign(np.subtract.outer(np.arange(d), np.arange(d)).T), coefficients, xp)), -1, xp)

    @classmethod
    def at(cls, row, positions, cell, radius, masses):
        n = len(masses)
        src, dst = np.divmod(row.pairs[n:], n)
        shift = row.offset[n:]
        d = positions[dst]+shift@cell-positions[src]
        r2 = np.einsum("ei,ei->e", d, d)
        keep = ((src != dst) | np.any(shift != 0, axis=1)) & (r2 < radius**2)
        if not keep.any():
            return None
        if np.any(r2[keep] <= 1.e-24):
            raise ValueError("Coincident sites in a short-range displacement stencil")
        src, dst, d, r2 = src[keep], dst[keep], d[keep], r2[keep]
        unit = d/np.sqrt(r2)[:, None]
        # Compact inverse-fourth-power shell metric. One unit in the
        # denominator lets the last neighbour leave continuously.
        ratio = ((radius*radius-r2)/(r2+.529177210903**2))
        w = ratio**2*(1.-r2/radius**2)
        w /= 1.+np.bincount(src, weights=w, minlength=n)[src]
        root = np.sqrt(w)
        # Q_e maps a local orthonormal rotation coordinate to weighted
        # relative displacement. QQ^T is independent of axes in a
        # degenerate inertia tensor. A chain has only two rotations.
        link = np.cross(np.eye(3)[None], d[:, None, :]).swapaxes(1, 2)*root[:, None, None]
        gram = np.zeros((n, 3, 3))
        np.add.at(gram, src, link.swapaxes(1, 2)@link)
        values, frame = np.linalg.eigh(gram)
        resolved = values > (128.*np.finfo(float).eps)*values[:, -1:]
        inverse = resolved/np.sqrt(np.where(resolved, values, 1.))
        rot = link@(frame*inverse[:, None])[src]
        x = r2/(radius*radius)
        mean = np.bincount(src, weights=w*x, minlength=n)/(1.e-5+np.bincount(src, weights=w, minlength=n))
        return cls(src, dst, shift[keep], unit, root, rot, 1./np.sqrt(masses), 4.*(x-mean[src]), radius)

    def action(self, q, coefficients, u, xp):
        """Apply the mass-weighted Hessian to [q, 3*n, columns, Re/Im].

        Reference coordinates and image offsets are held fixed. Use the
        actual displacement phase, and its conjugate on the return leg.
        Neither projected tensors per atom nor pair-of-bond lists are needed.
        """
        n, k = len(self.inverse_mass), u.shape[2]
        src, dst = (_bindex(a, u, xp) for a in (self.source, self.target))
        inv = _barray(self.inverse_mass, u, xp)[None, :, None, None, None]
        axis = _barray(self.unit, u, xp)[:, :, None]
        c = _barray(self.root, u, xp)[:, None, None]
        rot = _barray(self.rotation, u, xp)
        angle = 2.*math.pi*(np.asarray(q)@self.image.T)
        phase = _barray(np.stack((np.cos(angle), np.sin(angle)), -1), u, xp)[:, :, None, None]
        x = u.reshape(len(q), n, 3, k, 2)*inv
        v = _optical_multiply(x[:, dst], phase, xp)-x[:, src]
        # One weighted orthogonal projection per centre, including all
        # lattice images of its own atom.
        v = xp.swapaxes(v, 0, 1).reshape(len(src), len(q), 3, 2*k)
        v = xp.swapaxes(v, 1, 2).reshape(len(src), 3, -1)*c
        t = axis*(_bt(axis, xp)@v)
        a = _bscatter(_bt(rot, xp)@v, src, n, xp)
        bend = v-t-rot@a[src]
        p = coefficients[src]
        # L = ||P v||², P = I - R R^T, is the work with a common
        # rigid rotation removed. Nonuniform radial factors and coherent
        # site contractions do not commute with P: project on both legs.
        # The same real contraction acts on both Bloch quadratures.
        tangent = t + bend
        slope = _barray(self.shell, u, xp)[:, None, None]
        stretch = p[:, 0, None, None]+p[:, 2, None, None]*slope
        shear = p[:, 1, None, None]+p[:, 3, None, None]*slope
        work = stretch*t+shear*bend
        # First two moments of the displacement at the central site.
        # V = sum sqrt(w) v, M = sum sqrt(w) n (x) v. The Hessian
        # contains the three Gram operators for V, tr M and dev sym M.
        motion = c*tangent
        strain = axis[:, :, None]*motion[:, None]
        pack = _bcat((motion, strain.reshape(len(src), 9, -1)), 1, xp)
        local = _bscatter(pack, src, n, xp)
        M = local[:, 3:].reshape(n, 3, 3, -1)
        trace = M[:, 0, 0]+M[:, 1, 1]+M[:, 2, 2]
        bulk = _barray(np.eye(3), u, xp)[None, :, :, None]*trace[:, None, None]
        dev = .5*(M+xp.swapaxes(M, 1, 2))-bulk/3.
        stress = (coefficients[:, 4, None, None, None]*bulk
                  + coefficients[:, 5, None, None, None]*dev)
        avg = coefficients[:, 6, None, None]*local[:, :3]
        work = work + c*(avg[src] + _bsum(axis[:, :, None]*stress[src], 1, xp))
        back = _bscatter(_bt(rot, xp)@work, src, n, xp)
        force = c*(work-rot@back[src])
        force = xp.swapaxes(force.reshape(len(src), 3, len(q), k, 2), 1, 2)
        recoil = _optical_multiply(force, xp.swapaxes(phase, 0, 1)*_barray([1., -1.], u, xp), xp)
        y = _bscatter(recoil, dst, n, xp)-_bscatter(force, src, n, xp)
        return (xp.swapaxes(y, 0, 1)*inv).reshape(u.shape)

    def matrix(self, q, coefficients, xp):
        """The same operator for direct diagonalization, with bounded workspace."""
        n = 3*len(self.inverse_mass)
        if self.maps is not None:
            return self.contract(q, coefficients, xp)
        step = max(1, (1 << 18)//(len(q)*max(len(self.source), n)))
        blocks = []
        for lo in range(0, n, step):
            size = min(n-lo, step)
            eye = np.zeros((n, size))
            eye[lo:lo+size] = np.eye(size)
            vectors = _bpair(_barray(eye, coefficients, xp), xp)
            columns = xp.broadcast_to(vectors[None], (len(q), n, size, 2))
            blocks.append(self.action(q, coefficients, columns, xp))
        out = blocks[0] if len(blocks) == 1 else _bcat(blocks, 2, xp)
        return .5*(out+_bdagger(out, xp))


def _work_dilation(t, xp):
    """exp(asinh(t)), with no exponential, log or subtractive cancellation."""
    length = xp.sqrt(1.+t*t)
    # Both branches are eagerly evaluated. Avoid dividing by zero in the
    # unselected branch for large positive t. The derivative at 0 is 1.
    return xp.where(t < 0., 1./(length-xp.where(t < 0., t, 0.)), length+t)


def _internal_stiffness(parameters, s, xp, *, local=None, shell=None, factor=None, linear_work=False):
    """Curvature in eV/Å², conditioned on *length* and chemical contrast.

    Use one Hartree per squared Bohr for optimizer coordinates. A local
    inverse-square length changes the numerical unit, not a stability
    sign. Mass is absent here: it enters only through the kinetic metric.
    """
    def unit(x):
        return x/xp.sqrt(x.shape[1]+_bsum(x*x, -1, xp))[:, None]
    value = unit(s) @ parameters[1:]
    if linear_work:
        value = parameters[:1] + value
    if local is not None and shell is not None:
        value = value + unit(local) @ shell
    if not linear_work:
        # A central bond has one axial and two transverse displacements,
        # even for a wire. The SO(3) scalar trace measures the local change
        # of work in eV for a displacement of one Bohr. A positive, reciprocal
        # dilation transports the shared response through this local metric.
        # The remaining coordinates stay signed, including the trace itself.
        # 1/4 (local contrast) and 1/2 (collective work) condition the fit.
        # No eigenvalue of a reference or a predicted Hessian is rectified.
        t = (value[:, :1]+2.*value[:, 1:2])*(27.211386245988/3.)
        value = parameters[:1]*_work_dilation(t, xp) + .25*value
        value = _bcat((value[:, :2], .5*value[:, 2:]), 1, xp)
    if factor is not None:
        value = value*factor[:, None]
    return (27.211386245988/.529177210903**2)*value


def _epc_site_stiffness(parameters, nodes, edges, radius, xp, *, linear_work=False):
    """Site work per shell. Use the displacement stencil's own radius.

    All seven covariant quadratics use the same energy/length² scale.
    Its reference length is the diameter of a 2-Bohr region. The
    softened inverse length has no divergence at short distance. The
    same cubic switch and central weight as in the stencil remove the
    last neighbour without a discontinuity. No padding lengths enter.
    """
    s, z = nodes["s"], nodes.get("site_z")
    src, dst = edges["edge_index"][0], edges["edge_index"][1]
    r = edges["edge_r"]
    r = r.to(s) if xp is torch else r.astype(s.dtype)
    x = xp.clip(r/radius, 0., 1.)
    cut = _hopping_envelope(x)
    central = edges.get("is_onsite_edge")
    if central is not None:
        cut = xp.where(central, 0., cut)
    a = .529177210903
    inv = 1./(r*r+a*a)
    y = 1.-x*x
    w = y*y*y*(radius**4)*(inv*inv)
    if central is not None:
        w = xp.where(central, 0., w)
    moments = _bstack((w, w*inv), 1, xp)
    stats = []
    def reduce(values):
        block = _bcat((values, moments), 1, xp)
        if "band_shell_reduce" in nodes:
            order, segment = nodes["band_shell_reduce"]
            summed = segment.sum(block if order is None else block[order])
        else:
            summed = _bscatter(block, src, s.shape[0], xp)
        stats.append(summed[:, -2:])
        return summed[:, :-2]
    local = None if z is None else _shell_environment(s, z, r, cut, src, dst, reduce, xp)
    t = stats[0] if stats else _bscatter(moments, src, s.shape[0], xp)
    factor = (4.*a)**2*t[:, 1]/(t[:, 0]+1.e-5*(1.+t[:, 0]))
    return _internal_stiffness(parameters["internal_stiffness"], s, xp, local=local,
                               shell=parameters.get("shell_stiffness"), factor=factor, linear_work=linear_work)


def _harmonic_increment(row, q, stiffness, xp):
    if stiffness is None or row.internal_strain is None or row.modes is not None:
        return None
    return row.internal_strain.matrix(q, stiffness[row.band.nodes], xp)


def _epc_requested_outputs(batch):
    """Restrict internal optimizers to measured quantities. The public forward stays complete."""
    if not getattr(batch, "_epc_label_outputs", False):
        return None
    records = _quantum_records(batch)
    if not records:
        return None
    keys = {"phonon_freq_mev"}
    for r in records:
        if "epc_g_mev" in r.targets:
            keys.add("g_mnnu_sq")
            if r.epc_range == "short":
                keys.add("deformation_potential")
        if "electron_linewidth_mev" in r.targets:
            keys.add("electron_linewidth")
    return tuple(sorted(keys))


def _epc_triples(row, reverse, num_nodes):
    """Sparse incidences (electron block, displaced atom, R_p) in the cell gauge.

    Include environments of both endpoints. Under bond reversal R_p changes
    to R_p-R_e. A self-image is consequently different from an onsite term.
    """
    n = row.nodes.stop-row.nodes.start
    pairs = np.asarray(row.pairs, dtype=np.int64)
    offsets = np.asarray(row.offset, dtype=np.int64)
    inverse = {int(e): i+n for i, e in enumerate(row.edges)}
    partner = np.r_[np.arange(n), np.asarray([inverse[int(reverse[e])] for e in row.edges], dtype=int)]
    records = np.r_[np.arange(row.nodes.start, row.nodes.stop), num_nodes+row.edges]
    count = np.bincount(pairs//n, minlength=n)
    # Repeated q batches share topology but not gradients, positions or
    # electronic wavefunctions. Cache only exact integer incidences. Bound
    # the working set by the sum of squared coordination numbers, not N.
    if int(count @ count) <= 32768:
        layout = _epc_incidence_cache(n, pairs.tobytes(), offsets.tobytes(), partner.astype(np.int64, copy=False).tobytes())
    else:
        layout = _epc_incidence_layout(n, pairs, offsets, partner)
    return (records, *layout)


@functools.lru_cache(maxsize=6)
def _epc_incidence_cache(n, pairs, offsets, partner):
    return _epc_incidence_layout(n, np.frombuffer(pairs, dtype=np.int64),
                                 np.frombuffer(offsets, dtype=np.int64).reshape(-1, 3),
                                 np.frombuffer(partner, dtype=np.int64))
