

# Local orbitals use the Condon-Shortley real convention. Complex arrays in
# the shared kernels have a final (real, imaginary) axis, as in optical spectra.
# Stars denote independent radial copies, never an extra magnetic
# component or a change of the angular / spin convention.
_ORBITAL_CHOICES = ("s", "p", "d", "sp", "sd", "pd", "spd", "sps*", "spds*",
                    "spds*p*", "spds*d*", "spds*p*d*",
                    "spds*p*s**", "spds*p*s**p**", "spds*p*s**p**s***",
                    "spds*p*d*s**", "spds*p*d*s**p**", "spds*p*d*s**p**d**",
                    "spds*p*d*s**p**d**s***")


def _orbital_name(shells):
    return "".join("spd"[l]+("*"*shells[:i].count(l)) for i,l in enumerate(shells))


def _orbital_shells(spec):
    name = str(spec or "spd").lower().replace(",", "").replace(" ", "")
    if name in ("sps", "spds"):
        name += "*"
    if name not in _ORBITAL_CHOICES:
        raise ValueError("Unknown orbital basis. Supported shell orders: "+", ".join(_ORBITAL_CHOICES))
    return tuple("spd".index(c) for c in name if c != "*")


@functools.lru_cache(maxsize=1)
def _orbital_harmonics():
    x, y, z = np.eye(3)
    def pair(a, b):
        return (np.outer(a, b) + np.outer(b, a)) / math.sqrt(2.)
    d = np.stack([pair(x, y), pair(y, z), (3.*np.outer(z, z)-np.eye(3))/math.sqrt(6.),
                  pair(x, z), (np.outer(x, x)-np.outer(y, y))/math.sqrt(2.)])
    bases = [np.ones((1,)), np.stack([y, z, x]), d]
    # Higher L is internal. Any orthonormal basis for the STF subspace
    # gives the identical physical block when both factors use that basis.
    for rank in (3, 4):
        samples = []
        for powers in itertools.combinations_with_replacement(range(3), rank):
            t = np.zeros((3,)*rank)
            for index in set(itertools.permutations(powers)):
                t[index] = 1.
            samples.append(t / np.linalg.norm(t))
        sym = np.stack(samples)
        traces = np.trace(sym, axis1=1, axis2=2).reshape(len(sym), -1)
        u, _, _ = np.linalg.svd(traces, full_matrices=True)
        bases.append((u[:, -(2*rank+1):].T @ sym.reshape(len(sym), -1)).reshape((-1,)+(3,)*rank))
    return tuple(bases)


@functools.lru_cache(maxsize=8)
def _orbital_cg(shells):
    """Real Clebsch-Gordan intertwiners by delta and epsilon contractions.

    A contraction removes two indices. One epsilon takes care of unnatural
    parity (1e, 2o, 3e). The triangle rule then spans every block exactly once.
    """
    bases = _orbital_harmonics()
    eps = np.cross(np.eye(3)[:, None], np.eye(3)[None])
    n = sum(2*l+1 for l in shells)
    blocks, start = [], 0
    angular = np.zeros((3, n, n))
    for l in shells:
        blocks.append(slice(start, start+2*l+1))
        start += 2*l+1
        if l:
            t = bases[l].reshape(2*l+1, 3, -1)
            angular[:, blocks[-1], blocks[-1]] = l*np.einsum("aic,mij,bjc->mab", t, eps, t)
    sectors = {}
    for (ia, a), (ib, b) in itertools.product(enumerate(shells), repeat=2):
        for l in range(abs(a-b), a+b+1):
            odd = (a+b-l) % 2
            shared = (a+b-l)//2
            common = "uv"[:shared]
            left, right = "ab"[:a-shared-odd], "cd"[:b-shared-odd]
            if odd:
                eq = f"i{common}{left}x,j{common}{right}y,k{left}{right}z,xyz->kij"
                cg = np.einsum(eq, bases[a], bases[b], bases[l], eps)
            else:
                eq = f"i{common}{left},j{common}{right},k{left}{right}->kij"
                cg = np.einsum(eq, bases[a], bases[b], bases[l])
            cg /= np.linalg.norm(cg[0])
            embedded = np.zeros((2*l+1, n, n))
            embedded[:, blocks[ia], blocks[ib]] = cg
            sectors.setdefault((l, odd), []).append(embedded)
    transforms = np.concatenate([np.concatenate(v, axis=0) for v in sectors.values()]).reshape(n*n, n*n)
    if not np.allclose(transforms @ transforms.T, np.eye(n*n), atol=1.e-12):
        raise ArithmeticError("Nonorthogonal real Clebsch-Gordan table")
    return tuple((l, odd, len(v)) for (l, odd), v in sectors.items()), transforms, angular


class _ArrayOps:
    """Small tensor algebra used by response kernels. Never converts a live tape to NumPy."""
    __slots__ = ("xp", "torch", "like")

    def __init__(self, xp, like):
        self.xp, self.like, self.torch = xp, like, xp is torch

    def const(self, x):
        return _barray(x, self.like, self.xp)

    def index(self, x):
        return _bindex(x, self.like, self.xp)

    def exp(self, x):
        return torch.exp(x) if self.torch else _mlx_exp(x)

    def erf(self, x):
        return torch.erf(x) if self.torch else _mlx_erf(x)

    def erfc(self, x):
        return torch.erfc(x) if self.torch else 1.-_mlx_erf(x)

    def cos(self, x):
        return torch.cos(x) if self.torch else _mlx_cos(x)

    def arange(self, start, end):
        if self.torch:
            return torch.arange(start, end, device=self.like.device, dtype=self.like.dtype)
        return mx.arange(start, end, dtype=self.like.dtype)

    def stop(self, x):
        return x.detach() if self.torch else mx.stop_gradient(x)

    def sum(self, x, axis):
        return _bsum(x, axis, self.xp)

    def clip(self, x, low, high):
        return x.clamp(low, high) if self.torch else mx.clip(x, low, high)

    def floor(self, x, low):
        return x.clamp_min(low) if self.torch else mx.maximum(x, low)

    def T(self, x):
        return _bt(x, self.xp)

    def sym(self, x):
        return .5 * (x + self.T(x))

    def stack(self, values, axis=0):
        return _bstack(values, axis, self.xp)

    def concat(self, values, axis=0):
        return _bcat(values, axis, self.xp)

    def scatter(self, x, ids, size):
        return _bscatter(x, ids, size, self.xp)

    def eye(self, n):
        if self.torch:
            return torch.eye(n, device=self.like.device, dtype=self.like.dtype)
        return mx.eye(n, dtype=self.like.dtype)

    def cross3(self, x, y):
        return torch.linalg.cross(x, y) if self.torch else _mlx_xcross(x,y)

    def norm3(self, x):
        if self.torch:
            return torch.linalg.vector_norm(x,dim=-1).clamp_min(1.e-8)
        return mx.sqrt(mx.maximum(mx.sum(x*x,axis=-1), 1.e-16))

    def dot3(self, x, y):
        if self.torch:
            u, v, w = (x*y).unbind(-1)
            return u + v + w
        return mx.sum(x*y, axis=-1)

    def det3(self, x):
        if self.torch:
            return self.dot3(x[...,0,:], self.cross3(x[...,1,:],x[...,2,:]))
        return _mlx_det3(x)


def _inv3_xp(m, xp):
    """Inverse of (..., 3, 3) matrices via the adjugate (differentiable)."""
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    rows = [
        xp.stack([e * i - f * h, c * h - b * i, b * f - c * e], axis=-1),
        xp.stack([f * g - d * i, a * i - c * g, c * d - a * f], axis=-1),
        xp.stack([d * h - e * g, b * g - a * h, a * e - b * d], axis=-1),
    ]
    adj = xp.stack(rows, axis=-2)
    return adj / _mlx_det3(m)[..., None, None]


_FIELD_CLOSURE_OUTPUTS = ("alpha_static", "static_polarizability_reduced",
                          "relaxed_polarizability_reduced", "rpa_interband_spectrum", "rpa_spectrum",
                          "linear_observable_dc","rpa_observable_spectrum","rpa_interband_observable_spectrum")


def _static_transition_map(source, target, ops):
    """Covariant DC transport with no eigenframe or eigenvalue differences.

    With Y = T S T^t, update T <- 2 A (A+Y+eI)^(-1) T. In each generalized
    eigendirection y/a -> 4(y/a)/(1+y/a)^2. In particular Y' <= A even
    at deficient rank (expand the square with I-2A(A+Y+eI)^(-1)). The
    leftover oscillator strength is handled causally in _close_static.
    """
    eye, xp = ops.eye(3), ops.xp
    tr = lambda m: ops.sum(m*eye,(-1,-2))[:,None,None]
    ta, ts = ops.floor(tr(target),1.e-12), ops.floor(tr(source),1.e-12)
    A = target/ta
    S = source/ts
    T = eye
    for j in range(4):
        Y = S if not j else ops.sym(T@S@ops.T(T))
        M = A + Y + 1.e-6*eye
        inverse = _inv3_xp(M, xp)
        T = 2.*(A@inverse)@T
    return T * xp.sqrt(ta/ts)


def _check_closure_slack(slack):
    """Check the three principal oscillator sums outside the differentiable trace."""
    if slack is None:
        return
    tol = 128. * torch.finfo(slack.dtype).eps
    data = slack.detach().cpu().double()
    if not bool(torch.isfinite(data).all()):
        raise ValueError("Nonfinite oscillator moment after static closure")
    lo = torch.linalg.eigvalsh(data)[..., 0]
    if bool((lo < -tol).any()):
        index = int(torch.argmin(lo))
        raise ValueError(f"Static closure exceeds the oscillator budget on graph {index} "
                         f"(normalized excess {float(-lo[index]):.6g}). "
                         "Use compatible field curvature and optical pole strengths.")


def _close_static(out, field_alpha, alpha_factor, field_scale, measure, dim, grid, xp, delta=None, *, linear_eta=None):
    """Close the *bound-electron* DC limit after all optical branches are assembled.

    Field derivatives are taken in the user field coordinate. Convert to A^3
    first. The free-carrier susceptibility is singular at DC, hence only the
    interband part is constrained. The vacuum contribution is counted once.
    """
    a = _ArrayOps(xp, field_alpha)
    old = out["alpha_static"]
    A = a.sym(field_alpha) * ((alpha_factor / ALPHA_VOLUME_TO_EV_PER_FIELD2) / field_scale**2)
    eye = a.eye(3)
    tr = lambda m: m[...,0,0]+m[...,1,1]+m[...,2,2]
    if delta is not None:
        # A bounded congruence admits either sign of the first-order update
        # without allowing a negative spectral residue.
        M = eye + .5*xp.tanh(delta)*(old-A)/a.floor(tr(A+old)[:,None,None],1.e-12)
        A = a.sym(M@A@a.T(M))
    vacuum = (dim == 3)[:,None,None] * eye
    weight = xp.where(dim == 3, a.const(4.*math.pi), a.const(1.)) / measure
    answer = dict(out)
    answer["alpha_static"] = A
    reduced = vacuum + A*weight[:,None,None]
    answer["static_polarizability_reduced"] = reduced
    answer["relaxed_polarizability_reduced"] = reduced + out["ionic_polarizability_reduced"]
    live=grid is not None and "rpa_interband_spectrum" in out and out["rpa_interband_spectrum"].shape[1]
    observed="linear_observable_dc" in out
    capacity = answer.pop("_closure_capacity", None)
    if not live and not observed and capacity is None:
        return answer
    T = _static_transition_map(old,A,a)
    # Use the same frequency-independent congruence at real and complex
    # frequencies. Supply missing rank from a passive trace profile.
    residual = a.sym(A - T@old@a.T(T))
    edge = out["optical_prior_egap"]
    one = xp.ones_like(edge)[:,None]
    denom = tr(old)
    if capacity is not None:
        # The same map acts on the coefficient of -1/z² as on the
        # interband susceptibility. The free carriers bypass the map.
        inter = answer.pop("_closure_interband")
        carrier = answer.pop("_closure_carrier")
        center = (edge+1.)[:,None]
        coefficient = _interband_coefficients(center,.2*one,one,edge,out["optical_prior_metal"],xp)[-1]
        average = xp.where(denom>1.e-12, tr(inter)/a.floor(denom,1.e-12),
                           (coefficient * center * center)[:,0])
        moment = a.sym(T@inter@a.T(T)) + residual*average[:,None,None] + carrier
        slack = (capacity[:,None,None]*eye - moment)/a.floor(capacity,1.)[:,None,None]
        if xp is torch:
            _check_closure_slack(slack)
        else:
            answer["_closure_slack"] = mx.stop_gradient(slack)
    if not live and not observed:
        return answer
    K = T[:,None]
    def transport(inter,axis,width):
        shapes = _causal_interband_kernel((edge+1.)[:,None],.2*one,one,axis,
                                          edge,out["optical_prior_metal"],xp,sensor=width)
        pieces=[]
        for component in (0,1):
            background = vacuum[:,None] if component==0 else 0.
            curve = inter[...,component]-background
            trace_response = tr(curve)/a.floor(denom[:,None],1.e-12)
            profile = xp.where(denom[:,None]>1.e-12, trace_response, shapes[component][...,0]*weight[:,None])
            pieces.append(background + a.sym(K@curve@a.T(K)) + residual[:,None]*profile[...,None,None])
        return a.stack(pieces,-1)
    if live:
        inter=out["rpa_interband_spectrum"]
        closed=transport(inter,grid,None)
        answer["rpa_interband_spectrum"]=closed
        answer["rpa_spectrum"]=closed+(out["rpa_spectrum"]-inter)
    if observed:
        if linear_eta is None:
            raise ValueError("Missing linear observation width for the field closure")
        eta=_barray(linear_eta,edge,xp)
        sensor=xp.where(eta>0.,eta,.01)
        x=out["linear_observable_dc"]
        dc=transport(a.stack((x,xp.zeros_like(x)),-1)[:,None],xp.zeros_like(edge[:1]),sensor)
        answer["linear_observable_dc"]=xp.where((eta>0.)[:,None,None],dc[:,0,...,0],reduced)
        if live and "rpa_interband_observable_spectrum" in out:
            view=out["rpa_interband_observable_spectrum"]
            pick=(eta>0.)[:,None,None,None,None]
            y=transport(view,grid,sensor)
            answer["rpa_interband_observable_spectrum"]=xp.where(pick,y,closed)
            answer["rpa_observable_spectrum"]=xp.where(pick,y+(out["rpa_observable_spectrum"]-view),answer["rpa_spectrum"])
    return answer


def _barray(x, like, xp):
    if xp is torch and isinstance(x,np.ndarray) and not x.flags.writeable:
        x=x.copy()
    return torch.as_tensor(x, dtype=like.dtype, device=like.device) if xp is torch else mx.array(x, dtype=like.dtype)


def _bindex(index, like, xp):
    if xp is torch:
        return torch.as_tensor(index, dtype=torch.long, device=like.device)
    return mx.array(index, dtype=mx.int32)


def _bsum(x, axis, xp):
    return x.sum(dim=axis) if xp is torch else mx.sum(x, axis=axis)


def _bcat(values, axis, xp):
    return torch.cat(values, dim=axis) if xp is torch else mx.concatenate(values, axis=axis)


def _bstack(values, axis, xp):
    return torch.stack(values, dim=axis) if xp is torch else mx.stack(values, axis=axis)


def _bt(x, xp):
    return x.transpose(-1, -2) if xp is torch else mx.swapaxes(x, -1, -2)


def _bmax(x, axis, xp):
    return x.amax(dim=axis) if xp is torch else mx.max(x, axis=axis)


def _bmin(x, axis, xp):
    return x.amin(dim=axis) if xp is torch else mx.min(x, axis=axis)


def _bscatter(x, ids, size, xp):
    shape = (size,) + tuple(x.shape[1:])
    if xp is torch:
        return x.new_zeros(shape).index_add(0, ids, x)
    return mx.zeros(shape, dtype=x.dtype).at[ids].add(x)


def _bpair(x, xp):
    return _bstack((x, xp.zeros_like(x)), -1, xp)


def _bblock(x, xp):
    r, i = x[..., 0], x[..., 1]
    return _bcat((_bcat((r, -i), -1, xp), _bcat((i, r), -1, xp)), -2, xp)


def _bcomplex(x, xp):
    n, m = x.shape[-2]//2, x.shape[-1]//2
    return _bstack((x[..., :n, :m], x[..., n:, :m]), -1, xp)


def _bdagger(x, xp):
    return _bstack((_bt(x[..., 0], xp), -_bt(x[..., 1], xp)), -1, xp)


def _bmul(a, b, xp):
    return _bstack((a[..., 0]*b[..., 0]-a[..., 1]*b[..., 1],
                    a[..., 0]*b[..., 1]+a[..., 1]*b[..., 0]), -1, xp)


def _orbital_blocks(features, weights, shells, basis, basis3, xp, edge):
    """Contract hidden channels before generating high-rank bond harmonics.

    The common direction is shared by all channels of one edge. Exploiting
    this factorization avoids an (edges, hidden, 81) scratch tensor.
    """
    sectors, table, angular = _orbital_cg(shells)
    if edge:
        s = features["edge_s"] + features["edge_s_anti"]
        v = features["edge_v"] + features["edge_v_sym"]
        a = features["edge_a"] + features["edge_a_sym"]
        t2 = features["edge_t2"] + features["edge_t2_sym"]
        t3 = features.get("edge_t3")
        if t3 is not None:
            t3 = t3 + features["edge_t3_anti"]
        direction = _bond_axis(features["edge_vec"],features["edge_r"],xp)[:, None, None]
    else:
        s, v, a, t2, t3 = (features.get(key) for key in ("s", "v", "a", "t2", "t3"))
        if a is None:
            a = xp.zeros_like(v)
        direction = v
    count = s.shape[0]
    # Offline signed calibration can request the uncontracted irrep
    # channels. Normal inference always contracts the hidden axis first.
    probe = weights is None
    streams = 1 if probe else weights.shape[0]
    output, start = [], 0
    for l, odd, copies in sectors:
        w = None if probe else weights[:, start:start+copies]
        def mix(x):
            if probe:
                return x[:, None]
            return xp.einsum("pch,nhv->npcv", w, x)
        def outer(x):
            return (x[..., :, None]*direction[..., None, :]).reshape(*x.shape[:-1], 3*x.shape[-1])
        def source(x):
            return mix(x) if edge else x
        if l == 0:
            mixed = mix(s[..., None])
        elif l == 1:
            mixed = mix(a if odd else v)
        elif l == 2 and not odd:
            mixed = mix(t2) @ basis.reshape(5, 9)
        else:
            if odd:
                value = outer(source(a))
                if l == 3:
                    value = outer(value)
            elif l == 3:
                value = outer(source(t2) @ basis.reshape(5, 9)) + outer(outer(source(v)))
                if t3 is not None and basis3 is not None:
                    value = value + source(t3) @ basis3.reshape(7, 27)
            else:
                value = outer(outer(outer(source(v))))
            mixed = value if edge else mix(value)
        harmonics = _barray(_orbital_harmonics()[l].reshape(2*l+1, 3**l), s if probe else weights, xp)
        if probe:
            output.append(xp.swapaxes((mixed @ harmonics.T)[:,0],1,2))
            continue
        output.append((mixed @ harmonics.T).reshape(count, streams, copies*(2*l+1)))
        start += copies
    if probe:
        return output
    n = angular.shape[1]
    matrices = (_bcat(output, -1, xp) @ _barray(table, weights, xp)).reshape(count, streams, n, n)
    return matrices[:, 0], (matrices[:, 1] if streams > 1 else xp.zeros_like(matrices[:, 0]))


def _spinor_expand(scalar, soc, exchange, xp):
    """Interleaved spin blocks of H I + (M + i A)·sigma, or S I.

    Each Pauli column has just one nonzero entry. Avoid four dense
    contractions and their tapes, especially on the hopping graph. The
    metric and zero-field branches have no magnetic intermediates.
    """
    n, size, dim = scalar.shape
    if soc is None and exchange is None:
        eye = _barray(np.stack((np.eye(2), np.zeros((2, 2))), -1), scalar, xp)
        return (scalar[:, :, None, :, None, None]*eye[:, None]).reshape(n, 2*size, 2*dim, 2)
    def axes(x):
        return x.unbind(1) if xp is torch else (x[:, 0], x[:, 1], x[:, 2])
    ax, ay, az = axes(soc)
    if exchange is None:
        entries = (scalar, az, ay, ax, -ay, ax, scalar, -az)
    else:
        mx0, my, mz = axes(exchange)
        entries = (scalar+mz, az, mx0+ay, ax-my, mx0-ay, ax+my, scalar-mz, -az)
    blocks = _bstack(entries, -1, xp).reshape(n, size, dim, 2, 2, 2)
    return xp.swapaxes(blocks, 2, 3).reshape(n, 2*size, 2*dim, 2)
