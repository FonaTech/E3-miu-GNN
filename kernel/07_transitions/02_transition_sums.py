

def _ipa_as_residues(t, r, y, v, eta, xp, *, stream=False, ward=False, keep_odd=False, paired=False):
    """Frequency-independent residues. Split the Liouvillian into common
    holes and common electrons. Only one shared band index is tiled at a
    time. Hermiticity supplies the other two frequency signs, also for SOC.
    """
    nk, nc, nv = t.shape
    # T=0 is possible only in a blocked transition (r=0).
    if paired and keep_odd:
        raise ValueError("An unpaired TR-odd response requires both complex components")
    ti = 1./xp.where(t > 0., t, xp.ones_like(t))
    if ward:
        # Add the periodic total derivative (i/2) D_b <r_i|f(L)|r_j>
        # where f(x)=(a B_x(a)+b B_x(b))/((a-b)x). This changes the
        # finite torus rule, not its continuum limit. It eliminates the
        # *same* photon derivatives but not a true two-colour resonance.
        mixed = _bmul(_ipa_conj(r, xp)[:, :, None, None], y[:, None], xp)
        mixed = _ipa_permute(mixed, (0,4,5,1,2,3,6),xp).reshape(-1,3,3,3,2)
        two = mixed*ti.reshape(-1,1,1,1,1)
        b0 = _ipa_conj(xp.swapaxes(two,1,3),xp)
        one = .5*xp.swapaxes(b0,1,2)-b0
        if keep_odd:
            # A time-reversed pair conjugates the vertex, never the pole.
            # Retain the TR-odd part of the original product rule exactly
            # for magnetic states, where the branches need not be paired.
            old = .5*(two+b0)
            older = .5*xp.swapaxes(old,1,2)-old
            two = _bstack((two[...,0],old[...,1]),-1,xp)
            one = _bstack((one[...,0],older[...,1]),-1,xp)
    else:
        a0 = _ipa_as_mixed(r,y,xp)*ti.reshape(-1,1,1,1,1)
        one, two = .5*xp.swapaxes(a0, 1, 2)-a0, a0
    norder = 5 if t.dtype == xp.float64 else 4

    def contributions(reverse):
        # Reverse exchanges the roles of shared holes and shared electrons.
        u = xp.swapaxes(t, 1, 2) if reverse else t
        dip = _ipa_permute(r, (0, 3, 2, 1, 4) if reverse else (0, 2, 3, 1, 4), xp)
        vel = v[:, :, nv:, nv:] if reverse else -xp.swapaxes(v[:, :, :nv, :nv], 2, 3)
        _, common, n = u.shape
        # Memory is dominated by products of two Cartesian vertices,
        # not the frequency grid. Keep at most a few thousand triples.
        budget = 19200 if stream else 48000
        block = max(1, min(max(1, common-1), budget//max(1, nk*n*n)))
        chunks = []
        for lo in range(0, common, block):
            p, d = u[:, lo:lo+block], dip[:, lo:lo+block]
            x, yy = p[:, :, :, None], p[:, :, None, :]
            xi = 1./xp.where(x > 0., x, xp.ones_like(x))
            yi = 1./xp.where(yy > 0., yy, xp.ones_like(yy))
            def weights(a, b):
                return _ipa_resolvent_weights(x, yy, a, b, eta, xp)
            # The expensive matrix element V(t,u) d(u) is shared by all
            # three time orderings and by all orders of the Hermite limit.
            # Contract the real weights as one GEMM, leaving only t. The
            # right pole is minus the conjugate with outer axes exchanged.
            # K = [(a/T+b/U) B_t(a)B_u(b) - b/T B_t(b)B_u(b)
            #      - a/U B_t(a)B_u(a)] / (a-b).
            if ward:
                # Subtract f[x,y] from K. The remaining numerator is
                # (a/x+b/y) B_x(a) B_y(b) + (a B_x(a)+b B_y(b))/(xy),
                # all divided by a-b. No intramultiplet denominator.
                moment = (xi*yi)[None]
                def plus(u):
                    return _bcat((u[:1]+moment,u[1:]),0,xp)
                w0 = -.5*plus((xi-yi)*weights(1.,-1.))
                w1 = plus((2.*yi+xi)*weights(1.,2.))
                w2 = plus((2.*xi+yi)*weights(2.,1.))
                if keep_odd:
                    g11,g22 = weights(1.,1.), weights(2.,2.)
                    # Four extra moments of the same electron/hole tile,
                    # without repeating any of its mixed resolvents.
                    w = _bcat((w0,w1,w2,-xi*g11,plus(yi*g11),plus(2.*yi*g22),-2.*xi*g22),0,xp)
                else:
                    w = _bcat((w0,w1,w2),0,xp)
            else:
                g11, g22 = weights(1., 1.), weights(2., 2.)
                w0 = .5*(yi*g11+(yi-xi)*weights(1., -1.))
                w1 = (2.*yi+xi)*weights(1., 2.)-yi*g11
                w2 = (2.*xi+yi)*weights(2., 1.)-2.*yi*g22
                w = _bcat((-xi*g11, w0, w1, w2, -2.*xi*g22), 0, xp)
            w = _ipa_permute(w, (1, 2, 3, 0, 4), xp)
            vel_pairs = _ipa_permute(vel, (0, 2, 3, 1, 4), xp)
            vd = _bmul(vel_pairs[:, None, :, :, :, None], d[:, :, None, :, None], xp)
            z = (w @ vd.reshape(*p.shape, n, 18)).reshape(*p.shape, w.shape[-2], 3, 3, 2)
            z = _ipa_permute(z, (3, 0, 1, 2, 4, 5, 6), xp)
            # Construct the time orderings in blocks so there is no
            # three-band tensor of Cartesian triples.
            def left(i):
                part = z[i*norder:(i+1)*norder]
                if paired:
                    # TR conjugates the residue, never the retarded pole.
                    # Re[-i conj(d) Z] survives. Do not construct a second
                    # 27-component tensor which cancels in each reciprocal pair.
                    a = d[None,:,:,:,:,None,None]
                    b = part[:,:,:,:,None]
                    return .5*(a[...,0]*b[...,1]-a[...,1]*b[...,0])[...,None]
                return -.5*_ipa_i(_bmul(_ipa_conj(d, xp)[None, :, :, :, :, None, None],
                                         part[:, :, :, :, None], xp), xp)
            def right(i):
                other = xp.swapaxes(left(i), 4, 6)
                return -other if paired else -_ipa_conj(other,xp)
            if ward:
                q2, q1, q0 = left(2), right(1), right(0)
                if keep_odd:
                    restore_one = left(3)[...,1]-right(4)[...,1]
                    restore_two = right(6)[...,1]-left(5)[...,1]
                    q0 = _bstack((q0[...,0],q0[...,1]-.5*restore_one),-1,xp)
                    q1 = _bstack((q1[...,0],q1[...,1]+restore_one),-1,xp)
                    q2 = _bstack((q2[...,0],q2[...,1]+restore_two),-1,xp)
            else:
                shared = left(0)
                q2 = left(3)+right(4)
                q1 = shared+right(2)
                q0 = -.5*shared+right(1)
            chunks.append(_bstack((q1+xp.swapaxes(q0, 4, 5), q2), 0, xp))
            if stream and xp is not torch:
                mx.eval(chunks[-1])
        result = chunks[0] if len(chunks) == 1 else _bcat(chunks, 3, xp)
        if reverse:
            result = xp.swapaxes(result, 3, 4)
        return result.reshape(2, norder, -1, 3, 3, 3, 1 if paired else 2)
    poles = contributions(True)+contributions(False)
    if paired:
        one,two = one[..., :1],two[..., :1]
    first = poles[:, 0]+_bstack((one, two), 0, xp)
    poles = _bcat((first[:, None], poles[:, 1:]), 1, xp)
    return .5*(poles+xp.swapaxes(poles, 4, 5))


def _ipa_ward_defect(centers, signed, xp, *, audit=None):
    """Non-symmetric part of the *lossless* dc coefficient on a finite mesh.

    signed[j,t] is the real coefficient of the retarded pair of order j+1.
    Evaluate the inverse moments analytically, never at a sampled frequency.
    """
    inv = 1./centers
    w = 2.*inv
    dc = w @ signed[0]
    for p in range(1,len(signed)):
        w = w*inv
        dc = dc+w @ signed[p]
    if dc.shape[0]==18:
        dc = dc.reshape(3,6)[:,_bindex(_IPA_EXPAND,centers,xp)]
    dc = dc.reshape(3,3,3)
    if audit is not None:audit["unconstrained_dc"]=dc.detach().numpy()
    return dc-(dc+xp.swapaxes(dc,0,1)+xp.swapaxes(dc,0,2))/3.


def _ipa_ward_pair(t, strength, xp):
    """Restore static permutation symmetry without a new pole or a constant.

    Minimize sum_t ||d_t||^2 / p_t, p_t = tr(d d*)/T, given sum_t d_t=D.
    Thus d_t = D p_t / sum(p). A dark transition gets exactly zero.
    On each physical pair choose residues with unit dc and zero 1/z^2
    coefficient. They are unique: -T/6 at T, +T/3 at T/2, i.e.
    T^4 / ((T^2-z^2)(T^2-4z^2)). This corrects only the mixed permutation
    sector. It leaves the fully symmetric spectrum unchanged at every z.
    """
    return _bcat((-strength/6.,strength/3.),0,xp), xp.sum(strength/t)


def _ipa_ward_normalize(mass, xp):
    return xp.where(mass>0.,mass,xp.ones_like(mass))


def _ipa_ward_archive(t, linear, coef, *, audit=None):
    """Project after accumulating the full torus. Never project individual k tiles."""
    energy = torch.from_numpy(t)
    trace = torch.from_numpy(linear[:,0]+linear[:,3]+linear[:,5])
    w, mass = _ipa_ward_pair(energy,trace,torch)
    nodes = torch.cat((energy,.5*energy))
    # Only the six independent incident polarizations exist on disk.
    defect = _ipa_ward_defect(nodes,torch.from_numpy(coef),torch,audit=audit)
    d = defect.reshape(3,9)[:,_IPA_DYADS].reshape(1,18)/_ipa_ward_normalize(mass,torch)
    # coef is a private, freshly assembled frame. Bound transient storage.
    c = torch.from_numpy(coef[0])
    for k in range(0,len(nodes),65536):
        c[k:k+65536].sub_(w[k:k+65536,None]*d)


def _ipa_ward_tile(t, r, y, velocity, grid, eta, xp, reciprocal, frozen, window):
    """Return additive terms. A single global constraint spans all k chunks."""
    # A closed gap can be masked on device without a host synchronization.
    # Both vertices already vanish in that case.
    t = xp.where(t>0.,t,xp.ones_like(t))
    poles = _ipa_as_residues(t,r,y,velocity,eta,xp,stream=frozen is not None,ward=True,
                             keep_odd=not reciprocal,paired=reciprocal)
    c = xp.swapaxes(poles,0,1).reshape(poles.shape[1],-1,27,poles.shape[-1])
    x = t.reshape(-1)
    centers = _bcat((x,.5*x),0,xp)
    strength = _bsum(_bsum(r*r,-1,xp),1,xp).reshape(-1)
    scalar, mass = _ipa_ward_pair(x,strength,xp)
    defect = _ipa_ward_defect(centers,c[...,0],xp)
    # Charge the scalar moment to a single extra column of the existing
    # Cauchy transform. The same adjoint handles eta and a live scissor.
    col = scalar[:,None] if reciprocal else _bpair(scalar,xp)
    extra = _bcat((col[None,:,None,:],xp.zeros_like(c[1:,:,:1])),0,xp)
    packet = _bcat((c,extra),2,xp)
    z = _ipa_integral(centers,packet,grid,eta,xp,frozen=frozen,window=window)
    return z[:,:27].reshape(len(grid),3,3,3,-1),z[:,27],defect,mass


def _ipa_ward_sum(value, reference, defect, mass, xp):
    scale = reference/_ipa_ward_normalize(mass,xp)
    return value-scale[:,None,None,None,:]*defect[None,:,:,:,None]


def _ipa_shg_rule(cfg):
    rule = getattr(cfg,"optical_shg_quadrature","auto")
    if rule not in ("auto","product","ward"):
        raise ValueError("Use auto, product or ward for SHG quadrature")
    return rule


def _ipa_cauchy_tile(x, coef, w, eta, xp, *, bar=None, slopes=False):
    """Conjugate-frequency pairs, summed *before* summing over transitions.
    Gradients are real cotangents of the stored (Re,Im) components. For
    reciprocal tensors the term odd in the complex oscillator vanishes.
    """
    paired = coef.shape[-1] < 3
    real = coef.shape[-1] == 1
    minus = x[None, :]-w[:, None]
    den = 1./(minus*minus+eta*eta)
    u, v = minus*den, eta*den
    a, b = u, v
    if paired:
        plus = x[None, :]+w[:, None]
        d2 = 1./(plus*plus+eta*eta)
        y, z = plus*d2, -eta*d2
        c, d = y, z
    else:
        c = d = y = z = 0.
    if bar is not None:
        gr, gi = bar[..., 0], bar[..., 1]
        ctr = []
    def add(q, f):
        return f if q is None else q+f
    re = im = dx = dw = de = None
    dxr = dxi = der = dei = None
    for j in range(coef.shape[0]):
        p = coef[j, ..., 0]
        ar = a+c
        # Positive spectral weight and exactly real DC, even at small w.
        ai = ((4.*eta*w[:, None])*x[None, :]*den*d2 if paired and j == 0 else b+d)
        if not real:
            t = coef[j, ..., 1]
            br, bi = d-b, a-c
        if bar is None:
            re, im = add(re, ar @ p), add(im, ai @ p)
            if not real:
                re, im = re+br @ t, im+bi @ t
        else:
            g = ar.T @ gr+ai.T @ gi
            if real:
                ctr.append(g[..., None])
            else:
                grads = (g, br.T @ gr+bi.T @ gi)
                if not paired:
                    grads += (xp.zeros_like(g),)
                ctr.append(_bstack(grads, -1, xp))
        if bar is None and not slopes and j+1 == coef.shape[0]:
            break
        a, b = a*u-b*v, a*v+b*u
        if paired:
            c, d = c*y-d*z, c*z+d*y
        if bar is None and not slopes:
            continue
        # d_x g^j = -j g^(j+1), d_z g_+^j = j g_+^(j+1),
        # d_z g_-^j = -j g_-^(j+1). Width is Im(z), not a constant
        # lifetime in the doubled denominator of SHG.
        f = float(j+1)
        if slopes:
            dxr, dxi = add(dxr, -f*((a+c) @ p)), add(dxi, -f*((b+d) @ p))
            der, dei = add(der, -f*((b-d) @ p)), add(dei, f*((a-c) @ p))
            if not real:
                dxr, dxi = dxr+f*((b-d) @ t), dxi-f*((a-c) @ t)
                der, dei = der-f*((a+c) @ t), dei-f*((b+d) @ t)
        else:
            rp, ip = gr @ p.T, gi @ p.T
            nx = (a+c)*rp+(b+d)*ip
            nw = (a-c)*rp+(b-d)*ip
            ne = (a-c)*ip-(b-d)*rp
            if not real:
                rt, it = gr @ t.T, gi @ t.T
                nx = nx+(d-b)*rt+(a-c)*it
                nw = nw+(a+c)*it-(b+d)*rt
                ne = ne-(a+c)*rt-(b+d)*it
            dx = add(dx, -f*_bsum(nx, 0, xp))
            dw = add(dw, f*_bsum(nw, 1, xp))
            de = add(de, f*xp.sum(ne))
    if bar is not None:
        return dx, _bstack(ctr, 0, xp), dw, de
    if slopes:
        return _bstack((re, im, dxr, dxi, der, dei), -1, xp)
    return _bstack((re, im), -1, xp)


def _ipa_cauchy(x, coef, w, eta, xp, *, bar=None, slopes=False, eager=False):
    """Bound scratch independently of the number of frequencies or k points."""
    cells = (1 << 15) if x.dtype == xp.float64 else (1 << 16)
    width = max(1, min(512, cells//max(1, x.shape[0])))
    parts, accum = [], None
    for j in range(0, len(w), width):
        sl = slice(j, j+width)
        out = _ipa_cauchy_tile(x, coef, w[sl], eta, xp, bar=None if bar is None else bar[sl], slopes=slopes)
        if bar is None:
            parts.append(out)
        else:
            dx, dc, dw, de = out
            group = (dx, dc, de)
            accum = group if accum is None else tuple(a+b for a, b in zip(accum, group))
            parts.append(dw)
        if xp is not torch and eager and len(w) > width:
            # Release each tile on the host stream before the next one.
            mx.eval(parts[-1], *(accum or ()))
    y = parts[0] if len(parts) == 1 else _bcat(parts, 0, xp)
    return y if bar is None else (accum[0], accum[1], y, accum[2].reshape(eta.shape))


class _IPACauchy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coef, w, eta):
        ctx.save_for_backward(x, coef, w, eta)
        return _ipa_cauchy(x, coef, w, eta, torch)

    @staticmethod
    def backward(ctx, bar):
        return _ipa_cauchy(*ctx.saved_tensors, torch, bar=bar)


def _ipa_poles(x, coef, grid, eta, xp, *, positive=False, frozen=None):
    """Evaluate causal partners with one shared, streaming quadrature.
    Positive-only BSE is the spectrometer convention, never the static kernel.
    """
    eta = eta if hasattr(eta, "shape") else _barray(eta, x, xp)
    if positive:
        # Third column distinguishes a single retarded pole from a
        # causal pair. Preserve imaginary cross-polarized elements.
        blank = xp.zeros_like(coef[..., :1])
        coef = _bcat((coef, blank) if coef.shape[-1] == 2 else (coef, blank, blank), -1, xp)
    if frozen is not None:
        return _ipa_cauchy(x, coef, grid, eta, xp, slopes=frozen, eager=True)
    if xp is torch:
        return _IPACauchy.apply(x, coef, grid, eta)
    return _mlx_ipa_cauchy(x, coef, grid, eta)


def _ipa_mask_ids(active, xp):
    # Host-side real-precision solvers can compact the support exactly.
    # Index lists do not carry derivatives. All physical tensors stay native.
    if xp is torch:
        return torch.nonzero(active, as_tuple=True)[0]
    return mx.array(np.flatnonzero(np.asarray(mx.stop_gradient(active))), dtype=mx.int32)


@functools.lru_cache(maxsize=32)
def _ipa_far_grid(grid_bytes, count):
    """Lobatto evaluation of distant resolvents on the *requested* real
    interval. Endpoints include DC exactly. The original causal poles are
    all retained. No model parameters and no approximate remote oscillator.
    """
    grid = np.frombuffer(grid_bytes, np.float64)
    span = float(np.max(np.abs(grid)))
    nodes = .5*span*(1.-np.cos(np.arange(count)*math.pi/(count-1)))
    weights = (-1.)**np.arange(count)
    weights[0] *= .5
    weights[-1] *= .5
    d = grid[:, None]-nodes[None]
    hit = np.abs(d) <= 4.*np.finfo(float).eps*span
    transform = weights[None]/np.where(hit, 1., d)
    transform = np.where(np.any(hit, axis=1, keepdims=True), hit, transform)
    return nodes, transform/np.sum(transform, axis=1, keepdims=True)


def _ipa_quadrature_split(x, w, window, xp):
    """Integrate near resonances explicitly, include the entire far tail.

    For a remote pole both singularities are at least W/4 beyond the
    interval [0,W]. The nearest singularity in rescaled coordinates is
    outside the Bernstein ellipse of radius 2.5. Using 64 nodes also
    resolves the derivatives of the confluent poles. A cold cutoff of
    the matrix elements in this window would spoil DC and sum rules.
    """
    if window is None or len(w) < 160 or x.shape[0] < 128 or x.dtype != xp.float64:
        return None
    if xp is torch and (w.requires_grad or w.device.type != "cpu"):
        return None
    def view(a):
        return a.detach().numpy() if xp is torch else np.asarray(mx.stop_gradient(a))
    energies = view(w)
    if energies.min() < 0. or energies.max() <= 0.:
        return None
    limit = max(float(window), float(energies.max())+2., 1.25*float(energies.max()))
    near = view(x) <= limit
    if np.count_nonzero(~near) < max(96, x.shape[0]//5):
        return None
    nodes, matrix = _ipa_far_grid(energies.tobytes(), 64)
    return (_bindex(np.flatnonzero(near), x, xp), _bindex(np.flatnonzero(~near), x, xp),
            _barray(nodes, x, xp), _barray(matrix, x, xp))


def _ipa_integral(x, coef, grid, eta, xp, *, positive=False, frozen=None, window=None):
    def kernel(a, c, w):
        return _ipa_poles(a, c, w, eta, xp, positive=positive, frozen=frozen)
    split = _ipa_quadrature_split(x, grid, window, xp)
    if split is None:
        return kernel(x, coef, grid)
    near, far, nodes, mat = split
    tail = kernel(x[far], coef[:, far], nodes)
    y = (mat @ tail.reshape(len(nodes), -1)).reshape(len(grid), *tail.shape[1:])
    return y+kernel(x[near], coef[:, near], grid) if len(near) else y


def _ipa_projected_as(t, coef, grid, eta, xp, reciprocal, frozen, window):
    centers = _bcat((t.reshape(-1), .5*t.reshape(-1)), 0, xp)
    coef = xp.swapaxes(coef, 0, 1).reshape(coef.shape[1], -1, 27, coef.shape[-1])
    if reciprocal:
        coef = coef[..., :1]
    # Shared virtual states have already contributed to all residues.
    # Use T/2 as the actual location of a doubled-frequency resonance.
    values = _ipa_integral(centers, coef, grid, eta, xp, frozen=frozen, window=window)
    return values.reshape(len(grid), 3, 3, 3, -1)


_IPA_C2 = -.01*4.*math.pi*COULOMB_EV_ANGSTROM
_IPA_DEG_EV = 1.e-4


@functools.lru_cache(maxsize=96)
def _ipa_quadrature(pbc, divisions):
    """Equal-weight Monkhorst-Pack grid in the periodic subspace only."""
    line = (np.arange(divisions, dtype=np.float64)-.5*(divisions-1))/divisions
    axes = [line if flag else np.zeros(1) for flag in pbc]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _ipa_mesh(pbc, divisions, seed=None, samples=24):
    k = _ipa_quadrature(tuple(map(bool, pbc)), int(divisions))
    if seed is not None and len(k) > samples:
        # Sample points uniformly, then add their partners. Gamma has the
        # same expected weight as every other point on an odd grid.
        rng = np.random.default_rng(int(seed))
        ids = rng.choice(len(k), samples//2, replace=False)
        return np.stack((k[ids], -k[ids]), axis=1).reshape(-1, 3)
    return k


@functools.lru_cache(maxsize=32)
def _ipa_edge_probes(periodic, reciprocal):
    """Unweighted probes on the order-two and order-three reciprocal subgroups.

    The complete subgroups are closed under a primitive-cell basis change.
    An even shifted MP grid omits Gamma and every half reciprocal vector.
    """
    samples = set()
    for period in (2, 3):
        axes = [range(period) if flag else (0,) for flag in periodic]
        for item in itertools.product(*axes):
            other = tuple((-x) % period for x in item)
            if reciprocal and item > other:
                continue
            samples.add(tuple((x if 2*x <= period else x-period)/period for x in item))
    return np.array(sorted(samples), dtype=np.float64)


def _mlx_ipa_adjoint_buffers(parts):
    """Bound the lifetime of a *completed* first-order training VJP.

    During a nested vjp, eval() leaves dependencies on its tracing tape
    even after the arrays have been computed. On the torch/MLX training
    bridge only the summed gradients return to the optimizer. Give that
    small sum fresh storage on unified memory, with the exact same dtype.
    Do not use this at a primal, a velocity, or a Hamiltonian interface.
    """
    mx.eval(parts)
    return tuple(mx.array(memoryview(p),dtype=p.dtype)for p in parts)


def _mlx_ipa_tile_sum(read,tiles,args,params,collect,bank):
    """VJP of an additive susceptibility measure with a global Fermi energy.

    Freeze no physical tangent: the occupation scan, shifts, vertices,
    linewidth and grids all remain inputs. A cotangent of the sum is
    broadcast unchanged to every panel. The Ward quotient and any
    macroscopic feedback are applied only after the full reduction.
    """
    grids=params[-1]
    values=(*args,*params[:-1],*grids.values())
    nargs=len(args)
    names=tuple(grids)
    bridge=bank is not None
    ids=[i for i,x in enumerate(values) if isinstance(x,mx.array)]
    constants=[None if isinstance(x,mx.array) else x for x in values]
    def combine(panels,xs,*,active):
        inputs=constants.copy()
        for i,v in zip(ids,xs):inputs[i]=v
        src=inputs[:nargs]
        more=inputs[nargs:]
        pack=(*more[:len(params)-1],dict(zip(names,more[len(params)-1:])))
        state={}
        def add(name,value):
            state[name]=state[name]+value if name in state else value
        for j,tile in enumerate(panels):
            collect(tile,read(tile,src,active),pack,add)
            if not active and j%4==3:mx.eval(state)
        return state
    record=bank.get("sum")if bank is not None else None
    kept=[values[i]for i in ids]
    if record is None:
        record=combine(tiles,tuple(map(mx.stop_gradient,kept)),active=False)
        mx.eval(record)
    keys=tuple(record)
    @mx.custom_function
    def partial(*xs):
        return tuple(record[k]for k in keys)
    @partial.vjp
    def pull(primals,cotangents,outputs):
        # Resolve one velocity panel at a time. Each includes frequency
        # tiles and the real/imaginary multiplet polarizations.
        with MLXEngine._Scope(mx.cpu) if primals[0].dtype==mx.float64 else nullcontext():
            total=None
            for tile in tiles:
                def one(*xs):
                    local=combine((tile,),xs,active=True)
                    return tuple(local[k]for k in keys)
                parts=mx.vjp(one,list(primals),list(cotangents))[1]
                total=parts if total is None else tuple(a+b for a,b in zip(total,parts))
                if bridge:
                    total=_mlx_ipa_adjoint_buffers(total)
                else:
                    mx.eval(total)
            return tuple(total)
    return dict(zip(keys,partial(*kept)))


def _ipa_stream_pullback(row,grid,panel,inputs,de,xp,*,bridge=False):
    """Pull a scalar level observable back to the real-space H and S.

    Only the eigenvalues survive the occupation scan. Recompute a trace
    density for each active k, including the -E dS contribution. Trace
    averaging in an exact multiplet is independent of the real or complex
    frame produced by the factorization. The Fourier VJP uses the original
    orbital projection and sums every lattice image with its own phase.
    """
    total=tuple(xp.zeros_like(z) for z in inputs)
    if xp is torch:
        # Do not materialize the whole eigenvalue cotangent on a host.
        active=torch.nonzero(torch.any(de!=0,dim=1),as_tuple=True)[0].cpu().numpy()
    else:
        active=np.flatnonzero(_mlx_numpy_of(mx.stop_gradient(mx.any(de!=0,axis=1))))
    # For an insulating edge only a few rows have nonzero weight.
    # Never threshold the thermal tail of a metal.
    for a in range(0,len(active),panel):
        ids=active[a:a+panel]
        points=grid[ids]
        def values(*blocks):
            h=_bloch_blocks(blocks[0],row,points,xp)
            s=None if len(blocks)==1 else _bloch_blocks(blocks[1],row,points,xp)
            if xp is torch:
                return _band_eigh(h,s,torch)[0]
            return (_mlx_orthogonal_trace(h) if s is None else _mlx_band_trace(h,s))[0]
        w=de[_bindex(ids,de,xp)]
        if xp is torch:
            with torch.enable_grad():
                xs=tuple(z.detach().requires_grad_(True)for z in inputs)
                grad=torch.autograd.grad(values(*xs),xs,w)
        else:
            grad=mx.vjp(values,list(inputs),[w])[1]
        total=tuple(u+v for u,v in zip(total,grad))
        if bridge:
            total=_mlx_ipa_adjoint_buffers(total)
        elif xp is not torch:
            mx.eval(total)
    return total


class _OpticalScanLevels(torch.autograd.Function):
    @staticmethod
    def forward(ctx,scan,row,points,panel,*inputs):
        ctx.save_for_backward(*inputs)
        ctx.plan=(row,points,panel)
        return scan(*inputs)

    @staticmethod
    def backward(ctx,de):
        return (None,None,None,None,*_ipa_stream_pullback(*ctx.plan,ctx.saved_tensors,de,torch))


def _ipa_stream_levels(h,s,row,points,parts,xp,feedback,*,bridge=False,reference=None):
    """Bounded occupation pass. An eigenvalue-only inference kernel has no MLX VJP."""
    inputs=(h,) if s is None else (h,s)
    def scan(*blocks):
        pieces=[]
        for a,b in parts:
            k=points[a:b]
            hk=_bloch_blocks(blocks[0],row,k,xp)
            sk=None if len(blocks)==1 else _bloch_blocks(blocks[1],row,k,xp)
            pieces.append(_band_values(hk,sk,xp))
        return _bcat(pieces,0,xp)
    if not feedback:
        return scan(*inputs)
    panel=max(b-a for a,b in parts)
    if xp is torch:
        return _OpticalScanLevels.apply(scan,row,points,panel,*inputs)
    @mx.custom_function
    def evaluate(*blocks):
        return scan(*blocks) if reference is None else reference
    @evaluate.vjp
    def pull(primals,cotangents,outputs):
        xs=(primals,) if isinstance(primals,mx.array) else primals
        with MLXEngine._Scope(mx.cpu) if xs[0].dtype==mx.float64 else nullcontext():
            return _ipa_stream_pullback(row,points,panel,xs,_mlx_first(cotangents),mx,bridge=bridge)
    return evaluate(*inputs)


def _ipa_extrema(e, occ, xp):
    v, c = e[:, occ-1], e[:, occ]
    return xp.max(v), xp.min(c), xp.min(c-v)


def _ipa_union(left, right, xp):
    if right is None:
        return left
    v, c, d = right
    v, c, d = xp.maximum(left[0], v), xp.minimum(left[1], c), xp.minimum(left[2], d)
    # A path may have rounded (c-v) to FP32 before the FP64 integration.
    # Reconcile one subtraction in the working precision. A larger ordering
    # conflict remains visible to the occupation and archive checks.
    g = c-v
    rounding = (2.**-23)*(xp.abs(c)+xp.abs(v)+xp.abs(d))
    d = xp.where((d < g) & (g-d <= rounding), g, d)
    return v, c, d


def _ipa_edge_witness(h, s, row, pbc, reciprocal, xp, extra=None):
    if not any(pbc):
        return None
    stop = torch.detach if xp is torch else mx.stop_gradient
    points = _ipa_edge_probes(tuple(map(bool, pbc)), bool(reciprocal))
    # Do not retain a second eigensystem or propagate a derivative through
    # an occupied/empty decision. No probe has statistical weight in KG.
    n = h.shape[1]*(row.nodes.stop-row.nodes.start)
    chunk = max(1, (8 << 20)//(n*n*64))
    result = None if extra is None else tuple(stop(a) for a in extra)
    for i in range(0, len(points), chunk):
        subset = points[i:i+chunk]
        a = _bloch_blocks(stop(h), row, subset, xp)
        b = None if s is None else _bloch_blocks(stop(s), row, subset, xp)
        edges = _ipa_extrema(_band_values(a, b, xp), row.occupied, xp)
        result = _ipa_union(edges, result, xp)
    return result


_IPA_KBT_EV = .02
_IPA_MIN_DF = 1.e-6


def _ipa_edge_guard(energy_at, occ, pbc, points, mesh, levels, edge_witness, xp, *, evidence=None, track=None):
    """A second, detached search only for unresolved Fermi edges.

    An edge witness is a variational observation, never a conductivity
    weight. A positive gap on sampled points is an upper bound. Refine
    whenever midgap thermal occupations can exceed the same active-pair
    threshold used by KG. Probes cannot make a sampled metal insulating.
    A path may veto an insulating branch if it proves an actual crossing.
    No positive path gap is used for optical attention or for quadrature.
    """
    if not any(pbc) or points is None:
        return edge_witness
    stop = torch.detach if xp is torch else mx.stop_gradient
    spans = _ipa_union(_ipa_extrema(stop(levels),occ,xp),edge_witness,xp)
    gap = spans[1]-spans[0]
    limit = 2.*_IPA_KBT_EV*math.log(1./_IPA_MIN_DF-1.)
    if bool(((gap>_IPA_DEG_EV)&(gap<limit)).item()):
        # Only transfer two real band columns for this discrete choice.
        # Spectral matrix elements and their AD graph never leave the backend.
        def host(x):
            return _mlx_numpy_of(stop(x[:,occ-1:occ+1]))
        def sample(at):
            return host(energy_at(at))
        axis = np.asarray(pbc,bool)
        dim = int(axis.sum())
        increments = np.asarray([v for v in itertools.product((-1,0,1),repeat=dim) if any(v)],float)@np.eye(3)[axis]
        k = np.asarray(points,float)
        e = host(levels)
        if e.shape != (len(k),2):
            raise ValueError("Edge search needs one spectral frame per k point")
        # The extrema may lie at sharp avoided crossings. A quadratic fit
        # can overshoot or miss a crossing. Evaluate the actual Hamiltonian.
        divisor = max(2,int(mesh))
        def best():
            return np.array([e[:,0].argmax(),e[:,1].argmin(),(e[:,1]-e[:,0]).argmin()])
        witnesses = _ipa_edge_probes(tuple(axis),False)
        k = np.concatenate((k,witnesses))
        e = np.concatenate((e,sample(witnesses)))
        for j in range(12):
            idx = best()
            if e[idx[1],1]-e[idx[0],0] <= _IPA_DEG_EV:
                break
            selected = k[np.unique(idx)]
            # Uniform refinement of a periodic stencil. Wrap into the
            # fractional torus before the phases to limit argument error.
            q = selected[:,None]+increments[None]*(.5/(divisor*2**j))
            q = np.unique(((q.reshape(-1,3)+.5)%1.-.5).round(14),axis=0)
            e = np.concatenate((e,sample(q)))
            k = np.concatenate((k,q))
        i,j,l = best()
        if track is not None:
            track.append(k[l])
            track.append(-k[l])
        result = _barray(np.array([e[i,0],e[j,1],e[l,1]-e[l,0]]),levels,xp)
        edge_witness = _ipa_union(tuple(result[x] for x in range(3)),edge_witness,xp)
        spans = _ipa_union(spans,edge_witness,xp)
    if evidence is not None:
        probe = _ipa_union(spans,tuple(stop(x) for x in evidence),xp)
        veto = ((spans[1]-spans[0]>_IPA_DEG_EV)&(probe[1]-probe[0]<=_IPA_DEG_EV))
        edge_witness = tuple(xp.where(veto,check,prior) for check,prior in zip(probe,edge_witness or spans))
    return edge_witness


def _ipa_hopping_guard(h,s,row,pbc,points,mesh,levels,witness,xp,evidence=None,*,track=None):
    """Budget each refinement independently of the number of empty bands."""
    stop = torch.detach if xp is torch else mx.stop_gradient
    n = h.shape[1]*(row.nodes.stop-row.nodes.start)
    chunk = max(1,min((8 << 20)//(n*n*64),(8 << 20)//(len(row.pairs)*h.shape[1]**2*16)))
    def energy(q):
        out = []
        for i in range(0,len(q),chunk):
            at = q[i:i+chunk]
            a = _bloch_blocks(stop(h),row,at,xp)
            b = None if s is None else _bloch_blocks(stop(s),row,at,xp)
            out.append(_band_values(a,b,xp))
        return _bcat(out,0,xp)
    return _ipa_edge_guard(energy,row.occupied,pbc,points,mesh,levels,witness,xp,evidence=evidence,track=track)


def _ipa_chemical_potential(e, occupied, xp, kbt=_IPA_KBT_EV, *, multiplicity=None):
    """Neutral Fermi energy on a mesh (not a path). Energies and kBT in eV.

    Split the complete level sequence by integrated T=0 electron count.
    This is also a valid numerical reference for an indirect overlap. Cancel
    filled shells analytically, then divide *both* carrier populations by
    exp((V-C)/(2kBT)). No subtraction of two rounded occupations close to 1.
    Static star multiplicities do not receive derivatives.
    """
    if (e.ndim != 2 or not e.shape[0] or not 0 < occupied < e.shape[1]
            or int(occupied)!=occupied or not math.isfinite(kbt) or kbt <= 0.):
        raise ValueError("Thermal neutrality needs an optical mesh, occupied and empty bands and kBT > 0")
    occupied = int(occupied)
    cut = occupied*e.shape[0]
    stop, exp = (torch.detach, torch.exp) if xp is torch else (mx.stop_gradient, _mlx_exp)
    x = e.reshape(-1)
    order = xp.argsort(stop(x))
    t = stop(x)[order]
    if multiplicity is None:
        left, right, n = t[:cut], t[cut:], len(t)
        v, c = left[-1], right[0]
        wv = wc = 1.
    else:
        # A Fermi surface can cut through a star. Split its multiplicity
        # rather than repeating a large matrix of eigenvalues.
        w = _barray(multiplicity, e, xp)
        if w.shape != (e.shape[0],):
            raise ValueError("Provide one positive integer per reciprocal star")
        w = stop(w)
        weights = w[order//e.shape[1]]
        after = xp.cumsum(weights, 0) if xp is torch else mx.cumsum(weights)
        rem = occupied*xp.sum(w)-after
        z = xp.zeros_like(rem)
        wv = xp.minimum(weights,xp.maximum(z,rem+weights))
        wc = weights-wv
        v = xp.max(xp.where(wv>0.,t,t[0]))
        c = xp.min(xp.where(wc>0.,t,t[-1]))
        # Invalid sides have zero mass. Bound their exponent before exp.
        left, right, n = xp.minimum(t,v), xp.maximum(t,c), after[-1]
    a, b = exp((left-v)/kbt), exp((c-right)/kbt)
    g = exp((v-c)*(.5/kbt))
    va, cb, ga, gb = wv*a, wc*b, g*a, g*b
    # At u=log(2*n) the bottom conduction state alone exceeds all holes.
    # Bisect in u=(mu-midgap)/kBT. A final Newton polish is quadratically
    # convergent since |F''| <= F' for the scaled Fermi sum.
    # For the supported integer star counts the initial log radius is
    # at most log(2**54) in double and log(2**25) in single precision.
    # |F''| <= F' bounds the next error by exp(dx)-1-dx. Four Newton
    # updates from dx <= .147 or .542 reach the storage precision.
    hi = (math.log(2*n)+g*0.) if multiplicity is None else xp.log(2.*n)
    lo = -hi
    for _ in range(8 if e.dtype == xp.float64 else 5):
        mid = .5*(lo+hi)
        q = exp(mid)
        more = xp.sum(cb/(gb+1./q)) > xp.sum(va/(ga+q))
        lo, hi = xp.where(more,lo,mid), xp.where(more,mid,hi)
    u = .5*(lo+hi)
    for it in range(5):
        q = exp(u)
        xv, xc = 1./(ga+q), 1./(gb+1./q)
        h, f = va*xv, cb*xc
        hv, fc = q*h*xv, f*xc/q
        d = xp.sum(hv)+xp.sum(fc)
        if it < 4:
            u = u+(xp.sum(h)-xp.sum(f))/d
    slope = _bcat((hv,fc),0,xp) if multiplicity is None else hv+fc
    tangent = xp.sum(slope*(x-stop(x))[order])/d
    return .5*(c+v)+kbt*u+tangent


def _ipa_metal(e, vel, mu, occ, opened, xp, kbt=_IPA_KBT_EV, *, multiplicity=None):
    """Thermal linear response. Trace the entire degenerate velocity block
    for the Drude weight, independent of the basis chosen at a crossing.
    """
    sigmoid = torch.sigmoid if xp is torch else _mlx_sigmoid
    f = sigmoid((mu-e)/kbt)
    ii, jj = np.triu_indices(e.shape[-1], 1)
    i, j = _bindex(ii, e, xp), _bindex(jj, e, xp)
    t = e[:, j]-e[:, i]
    step = _barray(((ii < occ) & (jj >= occ)).astype(float), e, xp)
    df = xp.where(opened, step[None], f[:, i]-f[:, j])
    use = (t > _IPA_DEG_EV) & (df > _IPA_MIN_DF)
    inv = xp.where(use, 1./xp.where(use, t, xp.ones_like(t)), xp.zeros_like(t))
    r = -_ipa_i(vel[:, :, j, i], xp)*inv[:, None, :, None]
    fprime = f*(1.-f)/kbt
    close = xp.abs(e[:, :, None]-e[:, None, :]) <= _IPA_DEG_EV
    weight = .5*(fprime[:, :, None]+fprime[:, None, :])
    weight = xp.where(close & (~opened), weight, xp.zeros_like(weight))
    if multiplicity is not None:
        weight = weight*multiplicity[:,None,None]
    x = xp.swapaxes(vel, 0, 1).reshape(3, -1)
    y = xp.swapaxes(vel*weight[:, None, :, :, None], 0, 1).reshape(3, -1)
    plasma = x @ y.T
    return t[:, :, None], r[:, :, :, None], df, .5*(plasma+plasma.T)


def _ipa_dipole_jet(h, s, dipoles, xp, *, feedback=False):
    """Exact 0D position-operator frame, including intra-atomic transitions.

    Use AO integrals <mu|r_a|nu> in angstrom (not charge times position).
    For nonorthogonal AOs a change of origin adds a multiple of S.
    """
    e,c,rotations=_ipa_pencil_frames(h[None],None if s is None else s[None],xp,
                                     feedback and _ipa_feedback_active(h,s,xp,None))
    base=_ipa_position_frame(e,c,dipoles,xp)
    if rotations is None:return base
    def planes():
        for ids,values,vectors in rotations():
            yield ids,_ipa_position_frame(values,vectors,_ArrayOps(xp,h).stop(dipoles),xp)
    return (*base,planes)


def _ipa_position_frame(e,c,dipoles,xp):
    x = _ipa_mm(_bdagger(c, xp)[:, None], _ipa_mm(dipoles[None], c[:, None], xp), xp)
    v = _ipa_i(x, xp)*(e[:, None, :, None, None]-e[:, None, None, :, None])
    # i [V_a, X_b]. No assumption that the projected coordinates commute.
    product = _ipa_mm(v[:, None], x[:, :, None], xp)
    return e, v, _ipa_i(product-_bdagger(product, xp), xp)


def _ipa_kg_stream(t, r, omega, eta, xp, *, shift=0., weights=None, resonant_only=False, reciprocal=False, frozen=None, window=None):
    d = _ipa_permute(r, (0, 2, 3, 1, 4), xp).reshape(-1, 3, 2)
    strength = _bmul(_ipa_conj(d[:, :, None], xp), d[:, None, :], xp).reshape(-1, 9, 2)
    central = (t+shift).reshape(-1)
    if weights is not None:
        active = _ipa_mask_ids((weights.reshape(-1) > _IPA_MIN_DF) & (t.reshape(-1) > _IPA_DEG_EV), xp)
        if not len(active):
            return _barray(np.zeros((len(omega), 3, 3, 6 if frozen else 2)), t, xp)
        strength = strength[active]*weights.reshape(-1)[active, None, None]
        central = central[active]
    if reciprocal:
        strength = strength[..., :1]
    return _ipa_integral(central, strength[None], omega, eta, xp, positive=resonant_only,
                         frozen=frozen, window=window).reshape(len(omega), 3, 3, -1)


def _ipa_as_stream(t, r, y, v, grid, eta, xp, reciprocal=False, frozen=None, window=None):
    # Direct contraction is cheap and well conditioned on short grids.
    size = math.prod(t.shape)
    cap = 300000 if t.dtype == xp.float64 else 600000
    if not frozen and ((len(grid)<=7 and len(grid)*size<cap//36) or (isinstance(eta,(int,float)) and eta==0.)):
        return _ipa_as_direct(t, r, y, v, grid, eta, xp, reciprocal=reciprocal)
    poles = _ipa_as_residues(t, r, y, v, eta, xp, stream=frozen is not None, paired=reciprocal)
    return _ipa_projected_as(t, poles, grid, eta, xp, reciprocal, frozen, window)


def _ipa_fixed_tile(x, c, grid, eta, xp, positive, lifetime, scissor):
    """Cauchy transforms of constant real residues and the two live tangents.

    For z=w+i eta, the paired pole is 2x U with U=1/(x*x-z*z).
    Its square-pole partner is (2x U)^2 - 2U. Avoid subtracting strong
    opposite tails. No derivative w.r.t. a frozen set of millions of vertices
    has to be stored, contracted or transferred.
    """
    w = grid[:, None]
    minus = x-w
    coeff = c[0]
    if positive:
        den = 1./(minus*minus+eta*eta)
        a, b = minus*den, eta*den
    else:
        num = minus*(x+w)+eta*eta
        im = w*(2.*eta)
        inv = 1./(num*num+im*im)
        r, i = num*inv, im*inv
        a, b = (2.*x)*r, (2.*x)*i
    ar, ai = a@coeff, b@coeff
    if scissor or lifetime or len(c)>1:
        if positive:
            p, q = a*a-b*b, (2.*b)*a
            dr, di = -q, p
        else:
            if scissor or len(c)>1:
                p, q = a*a-b*b-2.*r, (2.*b)*a-2.*i
            if lifetime:
                # M = 2 i z U. d_eta F1 = M F1, d_eta F2 = 2M(F2+U).
                u, v = -2.*(w*i+eta*r), 2.*(w*r-eta*i)
                dr, di = a*u-b*v, a*v+b*u
        if len(c)>1:
            ar, ai = ar+p@c[1], ai+q@c[1]
    result = [ar, ai]
    if scissor:
        result.extend((-p@coeff, -q@coeff))
    if lifetime:
        er, ei = dr@coeff, di@coeff
        if len(c)>1:
            t, h = p+r, q+i
            er, ei = er+2.*((t*u-h*v)@c[1]), ei+2.*((t*v+h*u)@c[1])
        result.extend((er, ei))
    return _bstack(result, -1, xp)


def _ipa_fixed_grid(x, c, grid, eta, xp, window, *, positive=False, lifetime=False, scissor=False):
    def calc(a, b, g):
        span = max(1, min(len(g), (1 << 16)//len(a)))
        result = []
        for start in range(0, len(g), span):
            y = _ipa_fixed_tile(a, b, g[start:start+span], eta, xp, positive, lifetime, scissor)
            if xp is not torch and span < len(g):
                mx.eval(y)
            result.append(y)
        return result[0] if len(result)==1 else _bcat(result,0,xp)
    split = _ipa_quadrature_split(x, grid, window, xp)
    if split is None:
        return calc(x,c,grid)
    near, far, nodes, mat = split
    t = calc(x[far], c[:,far], nodes)
    y = (mat@t.reshape(len(nodes),-1)).reshape(len(grid),*t.shape[1:])
    return y+calc(x[near], c[:,near], grid) if len(near) else y


def _ipa_fixed_integral(x, coeff, grid, eta, xp, window, *, shift=None, positive=False, adjoint=True, stretch=None):
    """Differentiate the archive response exactly in eta and scissor.

    Keep the general VJP when a user differentiates the photon coordinates.
    Only genuinely nonzero third to fifth order confluent residues use
    the general recurrence. No magnitude-based threshold or top-k truncation.
    """
    if stretch is not None:
        # Cauchy-Riemann: d_w F = -i d_eta F. Reuse the existing exact
        # complex lifetime derivative, including all confluent terms.
        photons=grid
        rho=1.+stretch
        eta=eta*rho
        live=(not adjoint or (xp is torch and grid.requires_grad))
        grid=grid*(rho if live else (rho.detach() if xp is torch else mx.stop_gradient(rho)))
    if xp is torch and grid.requires_grad:
        c = _barray(coeff[...,None], grid, xp)
        return _ipa_integral(x if shift is None else x+shift, c, grid, eta, xp,
                             positive=positive, window=window)
    stop = torch.detach if xp is torch else mx.stop_gradient
    lifetime = bool(adjoint and hasattr(eta, "shape") and
                    (xp is not torch or (torch.is_grad_enabled() and eta.requires_grad)))
    scissor = bool(adjoint and shift is not None and
                   (xp is not torch or (torch.is_grad_enabled() and shift.requires_grad)))
    width = stop(eta) if lifetime else eta
    location = x if shift is None else x+(stop(shift) if scissor else shift)
    c = _barray(coeff[:2], grid, xp)
    value = _ipa_fixed_grid(location, c, grid, width, xp, window, positive=positive,
                            lifetime=lifetime, scissor=scissor)
    if len(coeff)>2:
        ids = np.flatnonzero(np.any(coeff[2:] != 0., axis=(0,2)))
        if len(ids):
            sparse = np.zeros((len(coeff), len(ids), coeff.shape[-1], 1), dtype=coeff.dtype)
            sparse[2:, ..., 0] = coeff[2:,ids]
            tail = _ipa_integral(location[_bindex(ids, grid, xp)], _barray(sparse, grid, xp), grid,
                                 width, xp, frozen=lifetime, window=window)
            value = value+(_bcat((tail[..., :2], tail[..., 4:]), -1, xp) if lifetime else tail)
    y = value[..., :2]
    if scissor:
        y = y+(shift-stop(shift))*value[..., 2:4]
    if lifetime:
        y = y+(eta-stop(eta))*value[..., -2:]
        if stretch is not None:
            d=_bstack((value[..., -1],-value[..., -2]),-1,xp)
            y=y+(stretch-stop(stretch))*(photons[:,None,None]*d)
    return y


_IPA_DYADS = (0, 1, 2, 4, 5, 8)
_IPA_EXPAND = (0, 1, 2, 1, 3, 4, 2, 4, 5)


def _field_subspace(poles, rhs, edge, order):
    """Preserve low collective modes and integrate out only higher modes.

    Symmetric congruence keeps the frequencies real and all linear weights
    nonnegative. The high space contains the drive itself (the oscillator
    sum) and the static response.
    Instead of an inverse Taylor expansion about zero, interpolate at
    real shifts below the first omitted squared energy S. The conformal
    coordinate u=(sqrt(S)-sqrt(S-z))/(sqrt(S)+sqrt(S-z)) resolves the
    cut at z=S. Endpoint Lobatto nodes include the exact static inverse.
    Only the subspace depends on these shifts. The final retarded curve
    has no sampled amplitudes or fitted linewidths.
    """
    if not 0.<edge<float("inf"):
        raise ValueError("The response interval must be finite and positive")
    low = poles <= edge*edge
    if not np.any(low) and not np.any(rhs):
        low[0] = True
    if np.all(low) or order is None:
        return poles, None
    a = poles[~low]
    y = rhs[~low]
    rows = [y]
    S = a.min()
    u = .5-.5*np.cos(np.linspace(0.,np.pi,order-1))
    u *= (edge/(np.sqrt(S)+np.sqrt(S-edge*edge)))**2
    strength = np.linalg.norm(y)
    if strength:
        # Form S-z without subtracting neighboring large energies. One
        # shared block normalization preserves the Cartesian metric.
        for r in u:
            b = y/((a-S)[:,None]+S*((1.-r)/(1.+r))**2)
            rows.append(b*(strength/np.linalg.norm(b)))
    left, singular, _ = np.linalg.svd(np.concatenate(rows, axis=1), full_matrices=False)
    q = left[:, singular > singular[0]*1.e-12]
    projected = q.T@(a[:, None]*q)
    high, transform = np.linalg.eigh(.5*(projected+projected.T))
    return np.r_[poles[low], high], (low, q@transform)


def _field_project(operator, modes, occ, *, odd_modes=None):
    """Project intra-manifold matrix elements without a four-band expansion.

    Modes have shape (occupied * virtual, modes) in the real eigenframe.
    A common origin shift cancels between the two diagonal blocks.
    """
    n = modes.shape[1]
    z = modes.reshape(occ, -1, n).transpose(2, 0, 1)
    odd = odd_modes is not None
    right = odd_modes.reshape(occ, -1, n).transpose(2, 0, 1) if odd else z
    occ_block, empty = operator[:, :occ, :occ], operator[:, occ:, occ:]
    a, b = empty.reshape(len(operator), -1), occ_block.reshape(len(operator), -1)
    out = np.empty((len(operator), n, n))
    # Bound pair-contraction scratch independently of the number of modes.
    tile = max(1, (4 << 20)//(8*n*(a.shape[1]+b.shape[1])))
    for i in range(0, n, tile):
        y = z[i:i+tile]
        t = len(y)*n
        u = np.einsum("pvc,qvd->pqcd", y, right, optimize=True).reshape(t, -1)
        v = np.einsum("pvc,qwc->pqvw", y, right, optimize=True).reshape(t, -1)
        # The occupied block acts on the hole as -O_occ^T. For a real
        # antisymmetric induced operator the two blocks have the same sign.
        product = a@u.T+b@v.T if odd else a@u.T-b@v.T
        out[:, i:i+tile] = product.reshape(len(operator), len(y), n)
    return out if odd else .5*(out+out.swapaxes(1,2))


def _field_residues(poles, f, A, B, eta, *, cubic=None):
    """TR collective modes in squared eV. Return packed complex-conjugate pole pairs."""
    n=len(poles)
    j,k=np.triu_indices(3)
    u=np.sqrt(poles)
    w=np.r_[u,.5*u]
    t=w*w
    R=np.zeros((5,2*n,18))
    def put(ids,values,d=1):
        np.add.at(R[d-1],ids,values)
    def collapse(idx,coeff):
        if len(idx)==0:return
        m=idx.shape[1]
        if m==1:
            put(idx[:,0],coeff)
            return
        a,b=idx[:,0],idx[:,-1]
        diff=t[b]-t[a]
        far=diff>.001*eta*w[a]
        if np.any(far):
            C=coeff[far]/diff[far,None]
            collapse(idx[far,:-1],C)
            collapse(idx[far,1:],-C)
        if np.all(far):return
        # Hermite limit of the resolvent product. Expanding in squared energy
        # avoids 1/0 at double poles and at exact 2:1 resonances.
        pts=idx[~far];C=coeff[~far]
        centre=pts[:,m//2]
        put(centre,C,m)
        dx=t[centre,None]-t[pts]
        D=dx.sum(1)
        put(centre,D[:,None]*C,m+1)
        put(centre,(.5*(D**2+(dx*dx).sum(1)))[:,None]*C,m+2)
        if m==2:put(centre,D[:,None]**3*C,5)
    def add(indices,c0,c2):
        # s G_a(s) = a G_a(s) - 1. Remove numerators before partial fractions.
        points=np.stack([q.reshape(-1) for q in indices],axis=1)
        ii=np.arange(len(points))[:,None]
        points=points[ii,np.argsort(t[points],axis=1)]
        c0,c2=c0.reshape(-1,18),c2.reshape(-1,18)
        collapse(points,c0+t[points[:,:1]]*c2)
        collapse(points[:,1:],-c2)
    # J[r,p,q] is symmetric in p,q. Symmetrize the incident field indices.
    # First contract separated poles in the two incident legs; the diagonal
    # and nearly coincident pairs remain joint until the confluent limit.
    delta=poles[None,:]-poles[:,None]
    keep=np.abs(delta)<=(2*eta)*(u[:,None]+u[None,:])
    hilbert=np.divide(1.,delta,where=~keep,out=np.zeros_like(delta))
    p,q=np.indices((n,n))
    def terms(U,d):
        x=U[:3].transpose(1,2,0)
        J=U[3:]
        y=-d*(J.transpose(1,2,0)+J.transpose(1,0,2))-(1. if d==1 else -1.)*J
        if cubic is not None and d==1:
            # D^(1)=-2 w M (Omega^2-z^2)^-1 f. The additional term is
            # (1/2) E^(3)[D^(1)(2z),D^(1)(z),D^(1)(z)]. Factor out
            # the common w outside this function and the 1/4 in F below.
            y=y+cubic
        # Insert f in the middle leg after contracting the induced potential.
        K=d*x+(y*hilbert[None])@f
        bare=x[:,:,:,None]*(f[:,None,None,j]*f[None,:,None,k])*(1. if d==1 else -1.)
        mixed=.25*f[:,None,:,None]*(K[:,:,None,j]*f[None,:,None,k]+K[:,:,None,k]*f[None,:,None,j])
        return bare,mixed,y
    a,c,e=terms(A,1.)
    b,d,g=terms(B,2.)
    add((p,q),a,b)
    add((p+n,q),c,d)
    x,y=np.nonzero(keep)
    for l in range(0,len(x),max(1,4096//n)):
        sl=slice(l,l+max(1,4096//n))
        q,r=x[sl],y[sl]
        F=.25*f[:,None,:,None]*(f[q][:,j]*f[r][:,k])[None,:,None]
        add(np.broadcast_arrays(np.arange(n)[:,None]+n,q[None],r[None]),
            e[:,q,r,None,None]*F,g[:,q,r,None,None]*F)
    # (u^2-z^2)^-j -> sum_l c_jl [(u-z)^-l + (u+z)^-l].
    values=np.zeros_like(R)
    for h in range(1,len(R)+1):
        for k1 in range(1,h+1):
            values[k1-1]+=math.comb(2*h-k1-1,h-1)*R[h-1]/((2*w[:,None])**(2*h-k1))
    while len(values)>1 and not np.any(values[-1]):values=values[:-1]
    return u,(f[:,j]*f[:,k])/u[:,None],values


def _passive_residues(linear, label):
    """A strong mode must never set the passivity tolerance of its neighbors."""
    for start in range(0,len(linear),8192):
        block = linear[start:start+8192]
        scale = np.maximum(1.,np.max(np.abs(block),axis=1))
        matrices = block[:,_IPA_EXPAND].reshape(-1,3,3)
        bad = np.linalg.eigvalsh(matrices)[:,0] < -1.e-11 * scale
        if bad.any():
            raise ValueError(f"{label} at transition {start+int(np.argmax(bad))}")


def _hash_optical_arrays(digest, arrays):
    """Preserve each schema's original field order and exact little-endian encoding."""
    for x in arrays:
        if x is not None:
            digest.update(str(x.shape).encode())
            digest.update(np.ascontiguousarray(x,dtype="<f8"))


def _optical_offset(ds, path, stat, shape):
    """Only contiguous, unfiltered data in this exact local HDF5 can be mapped."""
    pos = ds.id.get_offset()
    if (ds.shape == shape and ds.size and ds.dtype == np.dtype("<f8")
            and not ds.is_virtual and not ds.external and ds.chunks is None
            and os.path.abspath(ds.file.filename) == path and isinstance(pos,int)
            and 0 <= pos <= stat[2] - ds.nbytes):
        return pos
    return None
