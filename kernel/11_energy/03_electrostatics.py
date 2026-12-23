

_STABILITY_CAPACITY = 1 << 24


def _stability_loading(gap, valid, xp):
    """A compact C3 majorant of max(gap, 0) with an exact inactive region."""
    width = 1.e-3
    t = xp.clip(0.5 * (gap / width + 1.), 0., 1.)
    # Multiplication keeps the third derivative defined at t = 0 on Metal.
    t2 = t * t
    ramp = width * t2 * t2 * (5. + t * (2. * t - 6.))
    return xp.where(valid, xp.where(gap >= width, gap, ramp), xp.zeros_like(gap))


def _gaussian_stability_shift(hardness, active, floor, xp):
    """Smooth chemical hardness bound on the fixed-charge tangent space.

    Gaussian Coulomb forms are positive there, including a rank-one slab
    correction or a constant reference for the wire or sheet zero mode.
    A normalized log sum gives the same lower bound on repeated cells.
    """
    if hardness.shape[-1] > _STABILITY_CAPACITY:
        raise ValueError("Dense stability analysis exceeded its spectral capacity")
    if hardness.shape[-1] == 0:
        return hardness.sum(-1)
    ops = _ArrayOps(xp, hardness)
    mask = active > 0.
    count = ops.sum(mask * xp.ones_like(hardness), -1)
    safe = xp.where(mask, hardness, float("inf"))
    minimum = torch.amin(safe, dim=-1) if xp is torch else mx.min(safe, axis=-1)
    # The shift of origin cancels analytically. Avoid derivatives of tied minima.
    origin = ops.stop(xp.where(count > 0, minimum, xp.zeros_like(minimum)))
    tau = 1.e-5
    weights = ops.exp((origin[..., None] - safe) / tau)
    moment = ops.sum(weights, -1) * float(_STABILITY_CAPACITY) / ops.floor(count, 1.)
    lower = origin - tau * xp.log(ops.floor(moment, 1.))
    return _stability_loading(floor - lower, count > 1, xp)


def _smooth_stability_shift(matrix, active, floor, xp):
    """Return a smooth scalar loading of the active symmetric matrix.

    For d active coordinates and p a power of two, the normalized trace
    (D tr(X^p)/d)^(1/p) bounds the spectral radius for d <= D. Both its
    value and all derivatives along identical copies are independent of
    replication. D = 2^24 is a fixed capacity, over a petabyte of FP32
    storage for one dense square matrix. Padded rows contribute no modes.

    A centered radius R bounds |lambda - m|. For S >= R the largest
    eigenvalue of I - (A - m I)/S selects the lower edge. A compact C3 ramp leaves
    well-conditioned matrices exactly unchanged. Differentiating the
    loading when it is active keeps forces consistent with the energy.
    """
    capacity = _STABILITY_CAPACITY
    size = matrix.shape[-1]
    if size > capacity:
        raise ValueError("Dense stability analysis exceeded its spectral capacity")
    if size == 0:
        return matrix.sum((-1, -2))
    if xp is torch:
        diagonal = lambda a: torch.diagonal(a, dim1=-2, dim2=-1)
        stop = torch.Tensor.detach
        eye = torch.eye(size, device=matrix.device, dtype=matrix.dtype)
        mask = active.to(dtype=matrix.dtype)
    else:
        diagonal = lambda a: mx.diagonal(a, axis1=-2, axis2=-1)
        stop = mx.stop_gradient
        eye = mx.eye(size, dtype=matrix.dtype)
        mask = active.astype(matrix.dtype)
    count = mask.sum(-1)
    valid = count > 0
    d = xp.where(valid, count, xp.ones_like(count))
    projector = eye * mask[..., :, None]
    mean = (diagonal(matrix) * mask).sum(-1) / d
    centered = matrix * mask[..., None, :] * mask[..., :, None] - mean[..., None, None] * projector

    def bound(squared, levels):
        # Every normalization is undone by a square root. Detaching only
        # these cancelling scales avoids differentiating a max at a tie.
        scale_list = []
        for _ in range(1, levels):
            scale = stop(diagonal(squared).sum(-1) / d)
            scale = xp.where(valid, scale, xp.ones_like(scale))
            scale_list.append(scale)
            normed = squared / scale[..., None, None]
            squared = normed @ normed
        trace = diagonal(squared).sum(-1) / d
        value = xp.sqrt(float(capacity) * xp.where(valid, trace, xp.ones_like(trace)))
        for scale in reversed(scale_list):
            value = xp.sqrt(value * scale)
        return value

    # The small positive diagonal makes the first radius differentiable
    # at an isotropic matrix. It cancels in the exact lower-edge formula.
    radius = bound(centered @ centered + 1.e-8 * projector, 4)
    # A large positive Coulomb mode can coexist with an ordinary lower
    # edge. Raise the moment order while keeping a finite smoothing scale
    # at degeneracy. Carry only X - I to avoid subtracting two large roots.
    levels = 24
    tau = 1.e-8 + 2.e-3 * xp.abs(floor * xp.ones_like(radius))
    scale = radius + float(1 << levels) * tau
    residual = -centered / scale[..., None, None]
    increments = []
    for step in range(levels):
        square = residual @ residual + 2. * residual
        increment = diagonal(square).sum(-1) / d
        increments.append(increment)
        if step + 1 < levels:
            residual = (square - increment[..., None, None] * projector) / (1. + increment)[..., None, None]
    # sqrt(1+x) - 1 = x / (sqrt(1+x) + 1) preserves a small correction.
    delta = float(capacity - 1)
    for increment in reversed(increments):
        product = delta + increment * (1. + delta)
        delta = product / (xp.sqrt(1. + product) + 1.)
    lower = mean - scale * delta
    gap = floor - lower
    return _stability_loading(gap, valid, xp)


# Fourier weight of a normalized spherical Gaussian with standard deviation s
# is exp(-s²k²/2). Products give the periodic Coulomb Gram matrix, including
# the finite charge self term. Dropping k=0 fixes the neutralizing-background
# convention. Store only one of each ±k pair and give it twice the weight.
_GAUSSIAN_QEQ_MIN_WIDTH = .60
_GAUSSIAN_QEQ_K_MAX = 6.5  # inverse Angstrom

_WIRE_EWALD_QUADRATURE = 40
_WIRE_EWALD_GAMMA = 0.5772156649015329
_GAUSSIAN_QEQ_MAX_WIDTH = 1.2


@functools.lru_cache(maxsize=16)
def _wire_rule(order):
    t, w = np.polynomial.legendre.leggauss(order)
    return np.stack((.5*(1.+t), w/(1.+t)))  # nodes, weights / nodes


def _wire_ewald(pos, lattice, length, reference_length, widths, xp, *, alpha_override=None, mask=None):
    """Wire Green function with the same transverse zero as the open integral.

    Split erf(beta*r)/r at alpha. The axial zero mode subtracts a fixed
    transverse reference exp(-a_ref*k²), with a_ref = 1 Å². In the
    real-space heat integral its upper limit is 1/(2 sqrt(a_ref)).
    The residual constant cancels the split dependence for charged cells.
    """
    op = _ArrayOps(xp, pos)
    root_pi = math.sqrt(math.pi)
    alpha = root_pi/reference_length if alpha_override is None else float(alpha_override)
    if not math.isfinite(alpha) or alpha <= 0.:
        raise ValueError("1D Ewald splitting parameter must be finite and positive")
    # Center the image sum on each pair, including arbitrary unwrapped positions.
    # The period derivative of the integer shift must remain on the strain tape.
    axis = lattice/length
    dr = pos[:,None,:] - pos[None,:,:]
    images = op.stop(xp.round(op.sum(dr*axis,-1)/length))
    dr = dr - images[...,None]*lattice
    z = op.sum(dr*axis,-1)
    rho2 = op.sum((dr-z[...,None]*axis)**2,-1)
    # 2 integral from 1/(2 sqrt(a_ref)) to alpha of dt/t.
    zero_reference = 2. * math.log(2. * alpha)
    scale = alpha*reference_length
    decay = scale if widths is None else min(scale, reference_length/(2.*_GAUSSIAN_QEQ_MAX_WIDTH))
    count = max(1, math.ceil(6.8/decay-.5))
    steps = op.arange(-count,count+1)
    modes = op.arange(1,max(1,math.ceil(2.2*scale))+1)
    order = _WIRE_EWALD_QUADRATURE * max(1, math.ceil(scale/root_pi-1.e-12))
    u, weight = op.const(_wire_rule(order))
    wave = (2.*math.pi)*modes/length
    radial = op.exp(-(wave*wave)[None,:]/(4.*alpha*alpha*u[:,None]))*weight[:,None]
    n = len(pos)
    eye = op.eye(n)
    pieces = []
    # Bound live quadrature and real-image blocks independently of atom count.
    block = max(1, (1<<21)//(n*max(order,2*count+1)))
    for i in range(0, n, block):
        sl = slice(i,i+block)
        r2 = rho2[sl,...,None] + (z[sl,...,None]+steps*length)**2
        self0 = (eye[sl,...,None]>0) & (steps==0)
        valid = None if mask is None else mask[sl,None]*mask[None,:]
        guard = self0 if valid is None else self0 | (valid[...,None]<=0)
        if widths is None:
            r = xp.sqrt(xp.where(guard,xp.ones_like(r2),op.floor(r2,1.e-24)))
            terms = xp.where(self0, xp.zeros_like(r), op.erfc(alpha*r)/r)
            real = op.sum(terms,-1) - (2.*alpha/root_pi)*eye[sl]
        else:
            beta = 1./xp.sqrt(2.*(widths[sl,None]**2+widths[None,:]**2))
            b = beta[...,None]
            # Analytic coalescence limit with finite derivatives at coincident sites.
            near = (r2*(alpha*alpha+b*b) < 1.e-6) | guard
            r = xp.sqrt(xp.where(near,xp.ones_like(r2),r2))
            t = xp.where(near,r2,xp.zeros_like(r2))
            series = (2./root_pi)*((b-alpha)-t*((b**3-alpha**3)/3.-t*(b**5-alpha**5)/10.))
            real = op.sum(xp.where(near,series,(op.erfc(alpha*r)-op.erfc(b*r))/r),-1)

        # The reciprocal integrand separates in rho and k. One batched product
        # replaces the per-node exponential loop and avoids an N*N*order*modes tape.
        x = (alpha*alpha)*rho2[sl]
        em1 = xp.expm1(-x[...,None]*u)
        integral = (1.+em1) @ radial
        ein = xp.where(x <= 34., -op.sum(em1*weight,-1),
                       _WIRE_EWALD_GAMMA + xp.log(op.floor(x,1.)))
        value = real + (2.*op.sum(integral*op.cos(z[sl,...,None]*wave),-1)-ein+zero_reference)/length
        pieces.append(value if valid is None else value*valid)
    return COULOMB_EV_ANGSTROM * op.sym(pieces[0] if len(pieces)==1 else op.concat(pieces))


def _gaussian_qeq_widths(atomic_numbers):
    from ase.data import covalent_radii
    return np.clip(covalent_radii[np.asarray(atomic_numbers, dtype=int)], _GAUSSIAN_QEQ_MIN_WIDTH, _GAUSSIAN_QEQ_MAX_WIDTH)


def _gaussian_qeq_modes(cell, limit=_GAUSSIAN_QEQ_K_MAX):
    lattice = np.asarray(cell, dtype=np.float64)
    # A 0D graph inside a mixed batch has a zero cell. Its reciprocal table is
    # never selected (the sheet mask is false), but it must still be buildable.
    if abs(float(np.linalg.det(lattice))) < 1e-10:
        lattice = np.eye(3)
    bounds = np.ceil(np.linalg.norm(lattice, axis=1) * limit / (2. * np.pi)).astype(int)
    modes = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in bounds), indexing="ij"), axis=-1).reshape(-1, 3)
    half = ((modes[:, 0] > 0) | ((modes[:, 0] == 0) & (modes[:, 1] > 0))
            | ((modes[:, :2] == 0).all(axis=1) & (modes[:, 2] > 0)))
    modes = modes[half]
    reciprocal = (2. * np.pi) * np.linalg.inv(lattice).T
    return modes[np.linalg.norm(modes @ reciprocal, axis=-1) <= limit]


def _point_ewald_plan(positions, cell, sigma, wavelength):
    """Integer images and one member of each reciprocal pair, before AD."""
    from ase.neighborlist import primitive_neighbor_list

    if not all(math.isfinite(x) and x > 0 for x in (sigma, wavelength)):
        raise ValueError("Ewald width and reciprocal wavelength must be finite and positive")
    lattice = np.asarray(cell, dtype=np.float64)
    if abs(np.linalg.det(lattice)) < 1.e-10:
        raise ValueError("Point Ewald summation requires a nonsingular cell")
    coordinates = np.asarray(positions, dtype=np.float64)
    # Both directed partners are present, including i == j for nonzero
    # translations. A primitive cell can have several images of one pair.
    i, j, shifts = primitive_neighbor_list(
        "ijS", np.ones(3, dtype=bool), lattice, coordinates, 9. * sigma, self_interaction=False)
    if len(i):
        distances = np.linalg.norm(coordinates[j] - coordinates[i] + shifts @ lattice, axis=1)
        if np.any(distances <= 1.e-10):
            raise ValueError("Coincident point charges in the periodic cell")
    limit = max(9. / sigma, 2. * math.pi / wavelength)
    return i, j, shifts, _gaussian_qeq_modes(lattice, limit)


def _point_ewald_matrix(positions, cell, sigma, plan, xp):
    """Full Coulomb Hessian K for U = q^T K q / 2 with a uniform background."""
    n = positions.shape[0]
    dtype = positions.dtype
    i, j, offsets, modes = plan
    if xp is torch:
        options = {"device": positions.device, "dtype": dtype}
        index = lambda ids: torch.as_tensor(ids, device=positions.device, dtype=torch.long)
        array = lambda values: torch.as_tensor(values, **options)
        erfc, exp, cos, sin = torch.erfc, torch.exp, torch.cos, torch.sin
        det = torch.linalg.det
    else:
        options = {"dtype": dtype}
        index = lambda ids: mx.array(ids, dtype=mx.int32)
        array = lambda values: mx.array(values, dtype=dtype)
        erfc = lambda x: 1. - _mlx_erf(x)
        exp, cos, sin, det = _mlx_exp, _mlx_cos, _mlx_sin, _mlx_det3

    real = xp.zeros((n * n,), **options)
    if len(i):
        delta = positions[index(j)] - positions[index(i)] + array(offsets) @ cell
        radius = xp.sqrt((delta * delta).sum(-1))
        values = erfc(radius / (math.sqrt(2.) * sigma)) / radius
        ij = index(i * n + j)
        real = (real.index_add(0, ij, values) if xp is torch else real.at[ij].add(values))
    inverse = _inv3_xp(cell, xp)
    volume = xp.abs(det(cell))
    kernel = real.reshape((n, n))
    # Keep reciprocal intermediates bounded for large cells. Both members
    # of a +/- k pair contribute the same cosine of the phase difference.
    block = max(1, 2097152 // max(n, 1))
    for start in range(0, len(modes), block):
        k = array(modes[start:start + block]) @ ((2. * math.pi) * xp.swapaxes(inverse, -1, -2))
        k2 = xp.sum(k * k, axis=-1)
        amplitude = (8. * math.pi / volume) * exp(-.5 * sigma * sigma * k2) / k2
        phase = positions @ xp.swapaxes(k, -1, -2)
        for terms in (cos(phase), sin(phase)):
            kernel = kernel + (terms * amplitude) @ xp.swapaxes(terms, -1, -2)
    self_energy = (math.sqrt(2. / math.pi) / sigma) * xp.eye(n, **options)
    background = (2. * math.pi * sigma ** 2) / volume
    kernel = COULOMB_EV_ANGSTROM * (kernel - self_energy - background)
    return .5 * (kernel + xp.swapaxes(kernel, -1, -2))


def _gaussian_qeq_gram(xp, positions, reciprocal_vectors, widths, volumes, *, mask=None):
    # Native MLX float64 exp/cos/sin run near float32 accuracy; route the MLX
    # path through the exact float64 helpers (_mlx_exp, _mlx_cos, _mlx_sin).
    if xp is mx:
        exp, cos, sin = _mlx_exp, _mlx_cos, _mlx_sin
    else:
        exp, cos, sin = xp.exp, xp.cos, xp.sin
    k2 = (reciprocal_vectors * reciprocal_vectors).sum(-1)
    nonzero = k2 > 0.
    safe_k2 = xp.where(nonzero, k2, xp.ones_like(k2))
    weight = xp.sqrt(8. * math.pi * COULOMB_EV_ANGSTROM / (volumes[..., None] * safe_k2)) * nonzero
    damping = exp(-.5 * k2[..., :, None] * widths[..., None, :] ** 2)
    phase = reciprocal_vectors @ xp.swapaxes(positions, -1, -2)
    # Taper the already exponentially small reciprocal tail. This makes
    # insertion/removal of a reciprocal mode smooth under cell deformation.
    edge = xp.clip((k2 - 6.0 ** 2) / (_GAUSSIAN_QEQ_K_MAX ** 2 - 6.0 ** 2), 0., 1.)
    window = (1. - edge) ** 3 * (1. + 3. * edge + 6. * edge * edge)
    amplitude = (weight * window)[..., None] * damping
    if mask is not None:
        amplitude = amplitude * mask[..., None, :]
    real, imag = amplitude * cos(phase), amplitude * sin(phase)
    return xp.swapaxes(real, -1, -2) @ real + xp.swapaxes(imag, -1, -2) @ imag


def _gaussian_qeq_molecular(array, erf, squared_distance, widths):
    """Coulomb matrix of normalized Gaussian charge densities in open space."""
    sigma2 = widths[..., :, None] ** 2 + widths[..., None, :] ** 2
    x2 = squared_distance / (2. * sigma2)
    # Evaluate the removable singularity with its Taylor limit, including the
    # diagonal self interaction. The inactive branch never divides by zero.
    small = x2 < 1e-4
    x = array.sqrt(array.where(small, 1e-4, x2))
    ratio = array.where(small, 1. - x2 / 3. + x2 * x2 / 10.,
                        (math.sqrt(math.pi) / 2.) * erf(x) / x)
    return (COULOMB_EV_ANGSTROM * math.sqrt(2. / math.pi)) * ratio / array.sqrt(sigma2)


def _open_green_enabled(cfg):
    mode = getattr(cfg, "periodic_response", "legacy")
    return (mode=="gaussian_open" or mode=="auto" and (
        cfg.static_em_closure_mode!="legacy" or cfg.ionic_closure!="legacy"
        or cfg.elastic_eval_mode=="exact_hessian" or cfg.phonon_eval_mode=="coupled_exact"))


def _mixed_reciprocal_plan(lattice, pbc):
    """Integer half grid. The nonperiodic rows, including vacuum padding, never enter."""
    active = tuple(map(int,np.flatnonzero(pbc)))
    rows = np.asarray(lattice,np.float64)[list(active)]
    if not active or np.linalg.matrix_rank(rows,tol=1.e-10)!=len(active):
        raise ValueError("Gaussian electrostatics requires independent periodic lattice vectors")
    dual = (2.*np.pi)*np.linalg.solve(rows@rows.T,rows)
    limit = _GAUSSIAN_QEQ_K_MAX
    bounds = np.ceil(np.linalg.norm(rows,axis=1)*limit/(2.*np.pi)).astype(int)
    modes = np.stack(np.meshgrid(*(np.arange(-n,n+1) for n in bounds),indexing="ij"),-1).reshape(-1,len(active))
    first = (modes!=0).argmax(axis=1)
    modes = modes[modes[np.arange(len(first)),first]>0]
    modes = modes[np.linalg.norm(modes@dual,axis=1) <= limit]
    return active,modes


def _open_reciprocal_frame(cell,axes,ops):
    """Differentiable dual frame and d-dimensional measure, including shear."""
    rows = [cell[i] for i in axes]
    a = rows[0]
    dot = lambda x,y:ops.sum(x*y,-1)
    cross = torch.linalg.cross if ops.torch else _mlx_xcross
    if len(axes)==1:
        a2 = dot(a,a)
        return a[None,:]/a2,ops.xp.sqrt(a2),ops.eye(3)-a[None,:]*a[:,None]/a2
    b = rows[1]
    normal = cross(a,b)
    if len(axes)==2:
        area2 = dot(normal,normal)
        frame = ops.stack([cross(b,normal),cross(normal,a)])/area2
        return frame,ops.xp.sqrt(area2),normal[:,None]*normal[None,:]/area2
    c = rows[2]
    volume = dot(normal,c)
    return ops.stack([cross(b,c),cross(c,a),normal])/volume,ops.xp.abs(volume),None


# Open directions are Fourier integrated analytically after introducing a
# Laplace parameter. The remaining scalar quadrature factorizes across atom
# pairs and lattice modes. No (pairs x wavevectors x nodes) intermediate.
_open_gl_nodes, _open_gl_weights = np.polynomial.legendre.leggauss(64)
_open_gl_u = .5*(_open_gl_nodes+1.)
_open_gl_w = .5*_open_gl_weights


def _open_transverse(a,r2,g2,h,ops,*,dipoles=False,charge=False):
    """I_m of exp(-a k²)/k² with m transverse derivative pairs.

    In 1D/2D subtract the same G=0, a_ref=1 Å², rho=0 constant from
    each potential. It cancels on the fixed-charge neutral subspace.
    Only the constant in the scalar kernel is removed, never its field.
    """
    xp = ops.xp
    u,w = ops.const(_open_gl_u),ops.const(_open_gl_w)
    v = 1.-u
    s = v*v
    d = a*s+u*u
    f = .5*s/d
    z = -.5*r2*f
    radial = ops.exp(z)
    coeff = 2.*u*w*(v if h==2 else 1.) / ((4.*math.pi)**(.5*h))
    denom = d if h==2 else xp.sqrt(d)
    I = coeff*radial/(denom*s)
    # Evaluate exp(-aG²) outside the quadrature. Last column G=0
    # is finite for m>0; use a compensated difference for m=0.
    decay = ops.exp(-a*g2)
    q = ops.exp(-((u/v)**2)[:,None]*g2[None,:])
    result = decay*(I@q)
    if charge:
        d0 = s+u*u
        difference = ((1.-a)/(d*d0) if h==2 else
                      (1.-a)/(denom*xp.sqrt(d0)*(denom+xp.sqrt(d0))))
        # Stable (exp(z)-1)/s including the coincident-particle limit.
        delta = xp.where(xp.abs(z)<1.e-3,(-.25*r2/d)*(1.+z*(.5+z*(1./6.+z*(1./24.+z/120.)))),
                         (radial-1.)/s)
        zero = ops.sum(coeff*(difference+delta/denom),-1)
        return ops.concat((result[:,:-1],zero[:,None]),1)
    first = decay*((I*f)@q)
    if dipoles:
        return result,first,decay*((I*f*f)@q)
    return result,first


def _gaussian_open_green(xp,pos,cell,plan,widths,*,factor=None,charges=None):
    """Coulomb kernel or the induced-dipole driving field and Hessian.

    Same Gaussian densities in every charge/field contraction. Retain
    all self images, subtract only the isolated dipole self energy. In
    units of the polarizability factor F, its Hessian has norm <= 0.8.
    The remaining Fourier Gram term is PSD, so the scaled response
    solve has a size-independent eigenvalue floor 0.2.
    """
    ops = _ArrayOps(xp,pos)
    axes,modes = plan
    dual,M,perp = _open_reciprocal_frame(cell,axes,ops)
    h,n = 3-len(axes),int(pos.shape[0])
    k = ops.const(modes)@((2.*math.pi)*dual)
    if h:
        k = ops.concat((k,ops.const(np.zeros((1,3)))),0)
    elif not len(modes):
        # Nonempty reciprocal storage for accelerators. Zero weight below.
        k = ops.const(np.zeros((1,3)))
    k2 = ops.sum(k*k,-1)
    x = ops.clip((k2-36.)/(_GAUSSIAN_QEQ_K_MAX**2-36.),0.,1.)
    win = (1.-x)**3*(1.+x*(3.+6.*x))
    norm = 4.*math.pi*COULOMB_EV_ANGSTROM/M
    weight = norm*win*win*xp.where(k2>0.,ops.const(2.),ops.const(1. if h else 0.))
    sin,cos = (torch.sin,torch.cos) if ops.torch else (_mlx_sin,_mlx_cos)
    if factor is not None:
        alpha = factor@ops.T(factor)
        amplitude = xp.sqrt(ops.sum(ops.sum(alpha*alpha,-1),-1)+1.e-22)
        self0 = COULOMB_EV_ANGSTROM/(6.*math.sqrt(math.pi))
        cube = .60**3+(self0/.8)*amplitude
        # Newton step also restores full precision on FP64 MLX.
        sigma = cube**(1./3.)
        sigma = (2.*sigma+cube/(sigma*sigma))/3.
        self_term = ((self0/cube)[:,None]*ops.eye(n))[:,:,None,None]*ops.eye(3)
    if not h:
        # 3D: factorized Gram contractions. Working storage O(NG+N²).
        phase = pos@ops.T(k)
        c,s = cos(phase),sin(phase)
        amp = ops.exp(-.5*(widths*widths)[:,None]*k2)
        c0,s0 = c*amp,s*amp
        w = weight/ops.floor(k2,1.e-28)
        if factor is None:
            return ops.sym((c0*w)@ops.T(c0)+(s0*w)@ops.T(s0))
        amp = ops.exp(-.5*(sigma*sigma)[:,None]*k2)
        shape = (3*n,-1)
        cp = ((c*amp)[:,None,:]*ops.T(k)).reshape(shape)
        sp = ((s*amp)[:,None,:]*ops.T(k)).reshape(shape)
        drive = sp@(w*(ops.T(c0)@charges))-cp@(w*(ops.T(s0)@charges))
        mat = (cp*w)@ops.T(cp)+(sp*w)@ops.T(sp)
        return drive.reshape(n,3),self_term-xp.swapaxes(mat.reshape(n,3,n,3),1,2)
    diff = (pos[:,None,:]-pos[None,:,:]).reshape(-1,3)
    p = diff@ops.T(k)
    rho = diff@perp
    r2 = ops.sum(rho*rho,-1)[:,None]
    variance = lambda a,b:(.5*((a*a)[:,None]+(b*b)[None,:])).reshape(-1,1)
    wc = weight*cos(p)
    if factor is None:
        A = _open_transverse(variance(widths,widths),r2,k2,h,ops,charge=True)
        return ops.sym(ops.sum(A*wc,1).reshape(n,n))
    ws = weight*sin(p)
    A,B = _open_transverse(variance(sigma,widths),r2,k2,h,ops)
    field = (A*ws)@k + ops.sum(B*wc,1)[:,None]*rho
    A,B,C = _open_transverse(variance(sigma,sigma),r2,k2,h,ops,dipoles=True)
    kr = (ws*B)@k
    kk = (wc*A)@(k[:,None,:]*k[:,:,None]).reshape(-1,9)
    T = (kr[:,:,None]*rho[:,None,:]+rho[:,:,None]*kr[:,None,:]
         + ops.sum(wc*C,1)[:,None,None]*(rho[:,:,None]*rho[:,None,:])
         - kk.reshape(-1,3,3) - ops.sum(wc*B,1)[:,None,None]*perp)
    return ops.sum(field.reshape(n,n,3)*charges[None,:,None],1), T.reshape(n,n,3,3)+self_term


def _torch_open_green(pos,cell,pbc,numbers,**kwargs):
    plan = _mixed_reciprocal_plan(_mlx_numpy_of(cell),_mlx_numpy_of(pbc))
    widths = (np.full(len(pos),.8) if numbers is None else _gaussian_qeq_widths(_mlx_numpy_of(numbers)))
    return _gaussian_open_green(torch,pos,cell,plan,pos.new_tensor(widths),**kwargs)


def _mlx_open_green(ctx,pos,cells,*,factor=None,charges=None,legacy=None):
    X = ctx.X
    widths = _mlx_qeq_gaussian_widths(ctx)
    result = []
    for g,(count,plan) in enumerate(zip(X.counts_np,X.extras["open_lattice"])):
        if plan is None:
            result.append(tuple(t[g] for t in legacy))
            continue
        n = int(count)
        kwargs = {} if factor is None else dict(factor=factor[g,:n],charges=charges[g,:n])
        tensors = _gaussian_open_green(mx,pos[g,:n],cells[g],plan,widths[g,:n],**kwargs)
        pad = int(X.dense.nmax)-n
        if factor is None:
            result.append((mx.pad(tensors,((0,pad),(0,pad))) if pad else tensors,))
        else:
            a,b = tensors
            result.append((mx.pad(a,((0,pad),(0,0))),mx.pad(b,((0,pad),(0,pad),(0,0),(0,0))))
                          if pad else (a,b))
    return tuple(mx.stack(ts) for ts in zip(*result))


def _ew3dc_surface(z, height, volume, widths=None):
    """Matrix for 2π k_e [M² − Q Σ q_i z_i² − Q² H²/12] / V."""
    dz = z[:, None] - z[None, :]
    separation2 = dz * dz
    # A spherical Gaussian contributes its axial variance to the second
    # moment of the charge distribution. The correction vanishes for Q = 0.
    if widths is not None:
        variance = widths * widths
        separation2 = separation2 + (variance[:, None] + variance[None, :])
    return -(2.0 * math.pi * COULOMB_EV_ANGSTROM / volume) * (separation2 + height * height / 6.0)


class DifferentiableQEq(torch.nn.Module):
    """Charge equilibration with an exact graph-wise charge constraint."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.smearing = float(cfg.qeq_smearing)
        self.metric_sigma = self.smearing if cfg.physics_revision >= 3 else None
        self.open_green = _open_green_enabled(cfg)
        self.use_pme = bool(cfg.enable_pme)
        self.pme_smearing = float(cfg.qeq_pme_smearing)
        self.gaussian_pme = bool(cfg.qeq_gaussian_pme)
        self.gaussian_molecular = bool(cfg.qeq_gaussian_molecular)
        self.molecular_hardness_boost = max(0., float(cfg.qeq_molecular_hardness_min) - float(cfg.qeq_hardness_min))
        if not math.isfinite(cfg.qeq_molecular_hardness_min) or cfg.qeq_molecular_hardness_min < 0.:
            raise ValueError("Molecular QEq hardness must be finite and nonnegative.")
        self.pme_lr_wavelength = float(cfg.qeq_pme_lr_wavelength)
        self.stability_floor = float(cfg.qeq_stability_floor)
        self.periodic_charge_displacement = bool(cfg.periodic_charge_displacement)
        self.ew3dc = bool(getattr(cfg, "qeq_ew3dc", True))

    @staticmethod
    def _neutral_helmert_basis(
        n: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return an analytic orthonormal basis for vectors whose sum is zero."""
        if int(n) <= 1:
            return torch.zeros((int(n), 0), dtype=dtype, device=device)
        columns = torch.arange(1, int(n), dtype=dtype, device=device)
        rows = torch.arange(int(n), dtype=dtype, device=device).unsqueeze(1)
        before = (rows < columns).to(dtype)
        pivot = (rows == columns).to(dtype)
        raw = before - pivot * columns.unsqueeze(0)
        norm = torch.sqrt(columns * (columns + 1.0))
        return raw / norm.unsqueeze(0)

    def _kernel(self, pos: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, atomic_numbers=None) -> torch.Tensor:
        if getattr(self,"open_green",False) and bool(pbc.any().detach().cpu()):
            return _torch_open_green(pos,cell,pbc,atomic_numbers)
        if getattr(self, "use_pme", False):
            lengths = torch.linalg.norm(cell, dim=-1)
            active = pbc.to(torch.bool) & (lengths > 1e-8)
            if bool((pbc.to(torch.bool) & ~active).any().detach().cpu()):
                raise ValueError("Each periodic Ewald axis requires a nonzero lattice vector")
            if int(active.sum().detach().cpu()) == 1:
                return self._wire_ewald_kernel(pos, cell, active, atomic_numbers)
            if int(active.sum().detach().cpu()) == 2:
                if abs(float(torch.linalg.det(cell).detach().cpu())) < 1.e-10:
                    raise ValueError("A vacuum-padded Ewald slab requires a cell with nonzero volume")
                base = self._base_kernel(pos, cell, torch.ones_like(pbc), atomic_numbers)
                correction = self._ew3dc_rank1(pos, cell, pbc, atomic_numbers)
                return base if correction is None else base + correction
        return self._base_kernel(pos, cell, pbc, atomic_numbers)

    def _wire_ewald_kernel(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor,
        active: torch.Tensor,
        atomic_numbers=None,
        *,
        alpha_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Exact 1D periodic Ewald kernel for a single periodic axis.

        The kernel is split into a real-space image sum, the n >= 1
        reciprocal modes, and the neutral n = 0 Ein term. It never references
        a transverse vacuum box, so it is invariant under any lateral cell
        enlargement and under a rigid rotation. All quantities stay in the
        autograd graph of ``pos`` and ``cell``.
        """
        row_index = int(torch.nonzero(active, as_tuple=False)[0].detach().cpu())
        lattice = cell[row_index]
        length = torch.linalg.vector_norm(lattice).clamp_min(1e-10)
        widths = None
        if self.gaussian_pme:
            widths = (pos.new_full((len(pos),), .8) if atomic_numbers is None else
                      pos.new_tensor(_gaussian_qeq_widths(atomic_numbers.detach().cpu().numpy())))
        return _wire_ewald(pos, lattice, length, float(length.detach().cpu()), widths, torch,
                           alpha_override=alpha_override)

    def _ew3dc_rank1(self, pos: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, atomic_numbers=None) -> Optional[torch.Tensor]:
        """Slab surface and compensating background, Ballenegger et al., Eq. (29).

        The restriction to neutral variations is the Yeh–Berkowitz rank-one
        form. Pair differences make the force on an uncharged site vanish.
        """
        if not getattr(self, "ew3dc", True):
            return None
        if not getattr(self, "use_pme", False):
            # EW3DC is defined on top of a reciprocal-space G(3) kernel. With a
            # minimum-image direct kernel the rank-one term would double count
            # the slab and inject a vacuum-height dependence.
            return None
        lengths = torch.linalg.norm(cell, dim=-1)
        active = pbc.to(torch.bool) & (lengths > 1e-8)
        if int(active.sum()) != 2:
            return None
        rows = cell[active]
        cross = torch.linalg.cross(rows[0], rows[1])
        area = torch.linalg.norm(cross)
        if float(area.detach().cpu()) < 1e-10:
            return None
        normal = cross / area
        vacuum_rows = cell[~active]
        height = torch.abs(torch.sum(vacuum_rows[0] * normal)) if vacuum_rows.numel() else area.new_zeros(())
        volume = area * height
        if float(volume.detach().cpu()) < 1e-10:
            return None
        widths = None
        if self.gaussian_pme:
            widths = (pos.new_full((len(pos),), .8) if atomic_numbers is None else
                      pos.new_tensor(_gaussian_qeq_widths(atomic_numbers.detach().cpu().numpy())))
        return _ew3dc_surface(pos @ normal, height, volume, widths)

    def _base_kernel(self, pos: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor, atomic_numbers=None) -> torch.Tensor:
        molecular = self.gaussian_molecular and not bool(pbc.any().detach().cpu())
        periodic_gaussian = self.use_pme and self.gaussian_pme and bool(pbc.all().detach().cpu())
        if molecular or periodic_gaussian:
            widths = (pos.new_full((len(pos),), .8) if atomic_numbers is None else
                      pos.new_tensor(_gaussian_qeq_widths(atomic_numbers.detach().cpu().numpy())))
        if molecular:
            vectors = pos[:, None] - pos[None, :]
            return _gaussian_qeq_molecular(torch, torch.erf, (vectors * vectors).sum(-1), widths)
        if periodic_gaussian:
            modes = torch.as_tensor(_gaussian_qeq_modes(cell.detach().cpu().double().numpy()), device=pos.device, dtype=pos.dtype)
            reciprocal = (2. * math.pi) * torch.linalg.inv(cell).T
            return _gaussian_qeq_gram(torch, pos, modes @ reciprocal, widths, torch.linalg.det(cell).abs())
        if self.use_pme and bool(pbc.all().detach().cpu()):
            plan = _point_ewald_plan(pos.detach().cpu().numpy(), cell.detach().cpu().numpy(),
                                      self.pme_smearing, self.pme_lr_wavelength)
            return _point_ewald_matrix(pos, cell, self.pme_smearing, plan, torch)
        _, r2, _ = _torch_pair_moments(pos, cell, pbc, self.metric_sigma)
        direct = COULOMB_EV_ANGSTROM / torch.sqrt(r2 + self.smearing * self.smearing)
        if self.metric_sigma is None:
            direct = direct - torch.diag_embed(torch.diagonal(direct))
        return direct

    def forward(
        self,
        *,
        chi: torch.Tensor,
        hardness: torch.Tensor,
        batch: Any,
        total_charge: torch.Tensor,
        field: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        num_graphs = _batch_num_graphs(batch)
        rel_all = _electric_charge_coordinates(batch, num_graphs, self.periodic_charge_displacement, qeq=True)
        q_out = torch.zeros_like(chi)
        potential_out = torch.zeros_like(chi)
        e_local: List[torch.Tensor] = []
        e_coulomb: List[torch.Tensor] = []
        residuals: List[torch.Tensor] = []
        stability_shifts: List[torch.Tensor] = []
        for graph_index in range(num_graphs):
            mask = batch.batch == graph_index
            pos = batch.positions[mask]
            chi_g = chi[mask]
            hard_g = hardness[mask]
            cell, pbc = _graph_cell_pbc(batch, graph_index, num_graphs)
            numbers = getattr(batch, "atomic_numbers", None)
            numbers = numbers.reshape(-1)[mask] if numbers is not None else None
            kernel = self._kernel(pos, cell, pbc, numbers)
            periodic = bool(pbc.any().detach().cpu())
            molecular_gaussian = self.gaussian_molecular and not periodic
            if molecular_gaussian:
                hard_g = hard_g + self.molecular_hardness_boost
            rel = rel_all[mask]
            phi_ext = -torch.sum(rel * field[graph_index].view(1, 3), dim=-1)
            n = int(pos.shape[0])
            if n > 1:
                neutral_basis = self._neutral_helmert_basis(
                    n, dtype=pos.dtype, device=pos.device
                )
                if molecular_gaussian or (periodic and (self.open_green or (self.use_pme and self.gaussian_pme))):
                    stability_shift = _gaussian_stability_shift(
                        hard_g, torch.ones_like(hard_g), self.stability_floor, torch
                    )
                else:
                    base_hessian = kernel + torch.diag(hard_g)
                    projected = neutral_basis.transpose(0, 1) @ base_hessian @ neutral_basis
                    projected = 0.5 * (projected + projected.transpose(-2, -1))
                    stability_shift = _smooth_stability_shift(
                        projected, torch.ones_like(torch.diagonal(projected)), self.stability_floor, torch
                    )
            else:
                stability_shift = torch.zeros((), dtype=pos.dtype, device=pos.device)
            effective_hardness = hard_g + stability_shift
            hessian = kernel + torch.diag(effective_hardness)
            linear_term = chi_g + phi_ext
            graph_charge = total_charge[graph_index]
            if n == 1:
                q_g = graph_charge.view(1)
                lagrange = -(hessian @ q_g + linear_term)[0]
            else:
                # Eliminate the exact charge constraint analytically.  The
                # resulting neutral-space Hessian is SPD after the stability
                # shift, avoiding the indefinite KKT/LU backward path that is
                # unreliable for larger systems on Apple MPS.
                ones = torch.ones(n, dtype=pos.dtype, device=pos.device)
                q_reference = (graph_charge / float(n)) * ones
                reduced_hessian = (
                    neutral_basis.transpose(0, 1) @ hessian @ neutral_basis
                )
                reduced_hessian = 0.5 * (
                    reduced_hessian + reduced_hessian.transpose(0, 1)
                )
                reduced_rhs = -neutral_basis.transpose(0, 1) @ (
                    hessian @ q_reference + linear_term
                )
                jitter_value = max(1e-10, 10.0 * torch.finfo(pos.dtype).eps)
                reduced_hessian = reduced_hessian + jitter_value * torch.eye(
                    n - 1, dtype=pos.dtype, device=pos.device
                )
                cholesky = torch.linalg.cholesky(reduced_hessian)
                intermediate = torch.linalg.solve_triangular(
                    cholesky, reduced_rhs.unsqueeze(-1), upper=False
                )
                neutral_coordinates = torch.linalg.solve_triangular(
                    cholesky.transpose(0, 1), intermediate, upper=True
                ).squeeze(-1)
                q_g = q_reference + neutral_basis @ neutral_coordinates
                lagrange = -torch.mean(hessian @ q_g + linear_term)
            potential = kernel @ q_g
            q_out[mask] = q_g
            potential_out[mask] = potential
            e_local.append(
                torch.sum(chi_g * q_g + 0.5 * effective_hardness * q_g * q_g + phi_ext * q_g)
            )
            e_coulomb.append(0.5 * torch.dot(q_g, potential))
            stationarity = hessian @ q_g + linear_term + lagrange
            charge_error = torch.abs(torch.sum(q_g) - total_charge[graph_index])
            residuals.append(torch.maximum(torch.max(torch.abs(stationarity)), charge_error))
            stability_shifts.append(stability_shift)
        return {
            "charges": q_out,
            "potential": potential_out,
            "energy_local": torch.stack(e_local),
            "energy_coulomb": torch.stack(e_coulomb),
            "residual": torch.stack(residuals),
            "stability_shift": torch.stack(stability_shifts),
        }


def _scp_atomic_factor(atomic_alpha, alpha_max, field_factor, array):
    """Regularize full atomic tensors and return L with alpha_field = L L^T.

    Thole damping still uses a scalar effective volume per atom. The response
    equation, induced moments and variational energy all use the full tensor.
    """
    transposed = array.swapaxes(atomic_alpha, -1, -2)
    matrix = .5 * (atomic_alpha + transposed) * (field_factor / ALPHA_VOLUME_TO_EV_PER_FIELD2)
    unit = torch.eye(3, device=matrix.device, dtype=matrix.dtype) if array is torch else mx.eye(3, dtype=matrix.dtype)
    active = array.ones_like(matrix[..., 0])
    shift = _smooth_stability_shift(matrix, active, 1e-5, array)
    matrix = matrix + shift[..., None, None] * unit
    norm = array.sqrt(array.sum(matrix * matrix, axis=(-2, -1)))
    matrix = matrix * array.clip(alpha_max / array.clip(norm, 1e-8, None), 0., 1.)[..., None, None]
    volume = (matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2]) / 3.
    energy = matrix * ALPHA_VOLUME_TO_EV_PER_FIELD2
    # The three-dimensional factorization uses identical primitive operations on
    # Torch and MLX, including where twice-differentiated forces need its VJP.
    l00 = array.sqrt(array.clip(energy[..., 0, 0], 1e-12, None))
    l10, l20 = energy[..., 1, 0] / l00, energy[..., 2, 0] / l00
    l11 = array.sqrt(array.clip(energy[..., 1, 1] - l10 ** 2, 1e-12, None))
    l21 = (energy[..., 2, 1] - l10 * l20) / l11
    l22 = array.sqrt(array.clip(energy[..., 2, 2] - l20 ** 2 - l21 ** 2, 1e-12, None))
    zero = array.zeros_like(l00)
    return array.stack((array.stack((l00, zero, zero), axis=-1),
                        array.stack((l10, l11, zero), axis=-1),
                        array.stack((l20, l21, l22), axis=-1)), axis=-2), volume
