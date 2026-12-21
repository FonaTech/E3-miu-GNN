

def _mlx_curvature_map(fn):
    """Map force or current derivatives over a common, fixed topology.

    MLX traces through the body of a custom Metal kernel before invoking
    its vmap hook. Use the native ragged reduction for this transform only.
    This switch is local to the tracing thread, including nested transforms.
    """
    mapped = mx.vmap(fn)

    def apply(*args):
        previous = getattr(_MLX_MAPPED_DERIVATIVE, "active", False)
        _MLX_MAPPED_DERIVATIVE.active = True
        try:
            return mapped(*args)
        finally:
            _MLX_MAPPED_DERIVATIVE.active = previous
    return apply


class _MLXSegments:
    """CSR description of a sorted ownership map (edges->nodes, atoms->graphs)."""

    __slots__ = ("ptr", "owner", "count", "n", "ids", "mapped", "gather")

    def __init__(self, ptr: mx.array, owner: mx.array, count: mx.array, n: int, ids=None):
        self.ptr = ptr   # (n + 1,) int32
        self.owner = owner      # (m,) int32, non-decreasing
        self.count = count      # (n,) float, clamped to >= 1 (Torch scatter_mean rule)
        self.n = int(n)
        self.ids, self.mapped, self.gather = ids, None, False

    def sum(self, values: mx.array) -> mx.array:
        """scatter_sum(values, owner, dim_size=n) along axis 0."""
        tail = tuple(values.shape[1:])
        if int(values.shape[0]) == 0:
            return mx.zeros((self.n,) + tail, dtype=values.dtype)
        if self.ids is not None and getattr(_MLX_MAPPED_DERIVATIVE, "active", False):
            if self.mapped is None:
                self.mapped = _MLXForwardSegments(self.ids, self.n)
            return self.mapped.sum(values)
        if _mlx_uses_kernel(values):
            width = 1
            for size in tail:
                width *= int(size)
            out = _mlx_csr_segment_sum(values.reshape(int(values.shape[0]), width), self.ptr, self.owner)
            return out.reshape((self.n,) + tail)
        return mx.zeros((self.n,) + tail, dtype=values.dtype).at[self.owner].add(values)

    def mean(self, values: mx.array) -> mx.array:
        """scatter_mean with Torch's count.clamp(min=1) division."""
        total = self.sum(values)
        count = self.count.astype(values.dtype)
        return total / count.reshape((-1,) + (1,) * (values.ndim - 1))

    def expand(self, values: mx.array) -> mx.array:
        """Broadcast per-segment values back to the owners (values[owner])."""
        if self.ids is not None and values.dtype == mx.float32 and _mlx_uses_kernel(values):
            if self.gather is False:
                self.gather = _mlx_ordered_take(self.owner, self.ids, self.n)
            if self.gather is not None:
                return self.gather(values)
        return mx.take(values, self.owner, axis=0)


class _MLXForwardSegments:
    """A linear reduction with native JVP on MLX versions lacking scatter JVP.

    Bucket by powers of two. There are fewer than 2E gathered rows and no
    subtraction of large prefix sums across unrelated atoms.
    """
    def __init__(self, owner, n):
        counts = np.bincount(owner, minlength=n)
        starts = np.cumsum(counts)-counts
        width = np.ceil(np.log2(np.maximum(counts, 1))).astype(int)
        self.groups, rows = [], []
        for k in np.unique(width):
            indices = np.flatnonzero(width == k)
            rows.append(indices)
            col = np.arange(1 << k)
            ids = np.where(col < counts[indices, None], starts[indices, None]+col, len(owner))
            self.groups.append(mx.array(ids, dtype=mx.int32))
        self.order = mx.array(np.argsort(np.concatenate(rows)), dtype=mx.int32)
        self.counts = mx.array(np.maximum(counts, 1), dtype=mx.int32)

    def sum(self, values):
        pad = mx.zeros((1,)+tuple(values.shape[1:]), dtype=values.dtype)
        padded = mx.concatenate((values, pad), axis=0)
        totals = [mx.sum(mx.take(padded, rows, axis=0), axis=1) for rows in self.groups]
        return mx.take(mx.concatenate(totals, axis=0), self.order, axis=0)

    def mean(self, values):
        return self.sum(values) / self.counts.astype(values.dtype).reshape((-1,)+(1,)*(values.ndim-1))


def _mlx_ordered_take(index, host_ids, n):
    """Gather with a collision-free, differentiable transpose on Metal.

    Only the reverse reads the ragged gather table. Its padding is
    bounded by the number of edges plus one entry per empty site. A
    native take + sum also vectorizes over the Born/virial cotangents,
    unlike a raw Metal custom kernel inside vmap.
    """
    owner = np.asarray(host_ids, dtype=np.int32)
    counts = np.bincount(owner, minlength=n)
    width = int(counts.max(initial=0))
    if width <= 1:
        return None
    order = np.argsort(owner, kind="stable") if np.any(owner[:-1] > owner[1:]) else np.arange(len(owner))
    if n*width <= 2*len(owner)+n:
        table = np.full((n, width), len(owner), dtype=np.int32)
        starts = np.cumsum(counts)-counts
        table[owner[order], np.arange(len(owner))-starts[owner[order]]] = order
        rows = mx.array(table, dtype=mx.int32)
        def reduce(g):
            pad = mx.zeros((1,)+tuple(g.shape[1:]), dtype=g.dtype)
            return mx.sum(mx.take(mx.concatenate((g, pad), axis=0), rows, axis=0), axis=1)
    else:
        segments = _MLXForwardSegments(owner[order], n)
        perm = mx.array(order, dtype=mx.int32)
        def reduce(g):
            return segments.sum(mx.take(g, perm, axis=0))

    @mx.custom_function
    def gather(x):
        return mx.take(x, index, axis=0)

    @gather.vjp
    def pullback(primals, cotangent, output):
        if cotangent.dtype == mx.float64:
            with mx.stream(mx.cpu):
                return (reduce(cotangent),)
        return (reduce(cotangent),)

    @gather.jvp
    def pushforward(primals, tangents):
        return mx.take(_mlx_first(tangents), index, axis=0)
    return gather


def _mlx_owned_take(X, x, field):
    op = getattr(X, "extras", {}).get("read_"+field)
    # A Metal call can contain a high-precision host island for the
    # Gamma JVP. Native FP64 take already retains its CPU stream.
    return op(x) if op is not None and x.dtype == mx.float32 else mx.take(x, getattr(X, field), axis=0)


def _mlx_kernel_self_check() -> Optional[str]:
    """Verify the Metal kernel against scatter-add once at engine start."""
    if _mlx_segment_kernel() is None:
        return None
    try:
        rng = np.random.default_rng(0)
        owner_np = np.sort(rng.integers(0, 37, 401)).astype(np.int32)
        ptr_np = np.searchsorted(owner_np, np.arange(38)).astype(np.int32)
        values = mx.array(rng.normal(size=(401, 5, 3)).astype(np.float32))
        seg = _MLXSegments(mx.array(ptr_np), mx.array(owner_np), mx.ones((37,)), 37)
        with mx.stream(mx.gpu):
            fast = seg.sum(values)
            ref = mx.zeros((37, 5, 3)).at[mx.array(owner_np)].add(values)
            err = float(mx.max(mx.abs(fast - ref)).item())
        if not err < 1e-4:
            raise RuntimeError(f"segment-sum kernel mismatch {err:.3e}")
    except Exception as exc:
        global _MLX_KERNEL_DISABLED
        _MLX_KERNEL_DISABLED = True
        return f"Metal segment kernel disabled: {exc}"
    return None


# --------------------------------------------------------------------------
# MLX engine: elementwise math with Torch-matching gradients.
#
# Elementwise math with Torch-matching gradients and exact float64 variants.
#
# MLX's float64 exp/sin/cos/sigmoid run at roughly float32 accuracy
# (measured 3e-7..4e-5 relative error on MLX 0.32). The float64 path used by
# validation therefore routes through identities whose primitives are exact
# in float64 (power, tanh, tan, log1p). Float32/16 paths use the native fast
# kernels.
#
# Torch's clamp passes gradient 1 at the clamp boundary while ``mx.clip``
# and ``mx.maximum`` pass 0, so clamp/relu here reproduce the Torch rule
# exactly.
# --------------------------------------------------------------------------

def _mlx_is_f64(x: mx.array) -> bool:
    return x.dtype == mx.float64


def _mlx_first(primals):
    return primals[0] if isinstance(primals, (tuple, list)) else primals


@_mlx_custom_function
def _mlx_exp64(x):
    # Keep full-precision values on the CPU stream. The generic power
    # derivative with a variable exponent loses a cotangent factor under
    # nested VJPs. exp is its own derivative, so reuse the primal output.
    return mx.power(mx.array(math.e, dtype=x.dtype), mx.stop_gradient(x, stream=mx.cpu), stream=mx.cpu)


@_mlx_exp64.jvp
def _mlx_exp64_jvp(primals, tangents):
    return mx.multiply(_mlx_exp64(_mlx_first(primals)), _mlx_first(tangents), stream=mx.cpu)


@_mlx_exp64.vjp
def _mlx_exp64_vjp(primals, cotangent, output):
    # A Metal VJP may revisit an FP64 subgraph after the forward CPU scope exits.
    return (mx.multiply(cotangent, output, stream=mx.cpu),)


def _mlx_exp(x: mx.array) -> mx.array:
    return _mlx_exp64(x) if _mlx_is_f64(x) else mx.exp(x)


def _mlx_sigmoid(x: mx.array) -> mx.array:
    if _mlx_is_f64(x):
        return 0.5 * (1.0 + mx.tanh(0.5 * x))
    return mx.sigmoid(x)


def _mlx_silu(x: mx.array) -> mx.array:
    if _mlx_is_f64(x):
        return x * (0.5 * (1.0 + mx.tanh(0.5 * x)))
    return x * mx.sigmoid(x)


def _mlx_tanh(x: mx.array) -> mx.array:
    return mx.tanh(x)


def _mlx_softplus(x: mx.array) -> mx.array:
    """torch.nn.functional.softplus with beta=1, threshold=20."""
    return mx.where(x > 20.0, x, mx.log1p(_mlx_exp(mx.minimum(x, 20.0))))


def _mlx_tan_half(a: mx.array) -> mx.array:
    k = mx.stop_gradient(mx.round(a / (2.0 * math.pi)))
    return mx.tan(0.5 * (a - k * (2.0 * math.pi)))


@_mlx_custom_function
def _mlx_cos64(a):
    t = _mlx_tan_half(mx.stop_gradient(a))
    return (1.0 - t * t) / (1.0 + t * t)


@_mlx_custom_function
def _mlx_sin64(a):
    t = _mlx_tan_half(mx.stop_gradient(a))
    return 2.0 * t / (1.0 + t * t)


@_mlx_cos64.jvp
def _mlx_cos64_jvp(primals, tangents):
    return -_mlx_sin64(_mlx_first(primals))*_mlx_first(tangents)


@_mlx_sin64.jvp
def _mlx_sin64_jvp(primals, tangents):
    return _mlx_cos64(_mlx_first(primals))*_mlx_first(tangents)


@_mlx_cos64.vjp
def _mlx_cos64_vjp(primals, cotangent, output):
    return (-_mlx_sin64(_mlx_first(primals)) * cotangent,)


@_mlx_sin64.vjp
def _mlx_sin64_vjp(primals, cotangent, output):
    return (_mlx_cos64(_mlx_first(primals)) * cotangent,)


def _mlx_cos(x: mx.array) -> mx.array:
    return _mlx_cos64(x) if _mlx_is_f64(x) else mx.cos(x)


def _mlx_sin(x: mx.array) -> mx.array:
    return _mlx_sin64(x) if _mlx_is_f64(x) else mx.sin(x)


def _mlx_clamp(x: mx.array, lo: Optional[float] = None, hi: Optional[float] = None) -> mx.array:
    """torch.clamp: value clip(x, lo, hi); gradient 1 where lo <= x <= hi."""
    y = x
    if lo is not None:
        y = mx.where(x >= lo, y, mx.array(lo, dtype=x.dtype))
    if hi is not None:
        y = mx.where(x <= hi, y, mx.array(hi, dtype=x.dtype))
    return y


def _mlx_fast_layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    if _mlx_is_f64(x) or not hasattr(mx, "fast"):
        mean = mx.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        var = mx.mean(centered * centered, axis=-1, keepdims=True)
        return centered * mx.rsqrt(var + eps) * weight + bias
    return mx.fast.layer_norm(x, weight, bias, eps)


def _mlx_smooth_scalar_bound(value: mx.array, max_abs: float = 32.0) -> mx.array:
    cap = float(max_abs)
    return value * mx.rsqrt(1.0 + mx.square(value / cap))


def _mlx_smooth_equivariant_bound(value: mx.array, max_norm: float = 100.0) -> mx.array:
    cap = float(max_norm)
    norm_squared = mx.sum(value * value, axis=-1, keepdims=True)
    return value * mx.rsqrt(1.0 + norm_squared / (cap * cap))


def _mlx_xcross(a: mx.array, b: mx.array) -> mx.array:
    """Cross product over the last axis.

    ``mx.linalg.cross`` breaks ``mx.compile`` when two layers reuse one
    broadcast operand (IndexError: unordered_map::at), so the engine always
    uses this explicit form.
    """
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return mx.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


# W. J. Cody's rational Chebyshev approximations (CALERF), accurate to about
# 1e-16 in float64; MLX's native float64 erf is only float32-accurate.
_MLX_ERF_A = (3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
                        3.20937758913846947e03, 1.85777706184603153e-1)
_MLX_ERF_B = (2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
                        2.84423683343917062e03)
_MLX_ERF_C = (5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
                        2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
                        2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8)
_MLX_ERF_D = (1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
                        1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
                        3.43936767414372164e03, 1.23033935480374942e03)
_MLX_ERF_P = (3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
                        1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2)
_MLX_ERF_Q = (2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1,
                        6.05183413124413191e-2, 2.33520497626869185e-3)
_MLX_INV_SQRT_PI = 5.6418958354775628695e-1


def _mlx_erfc_tail_scale(y: mx.array) -> mx.array:
    ysq = mx.floor(y * 16.0) / 16.0
    delta = (y - ysq) * (y + ysq)
    return _mlx_exp(-ysq * ysq) * _mlx_exp(-delta)


def _mlx_erf64_value(x: mx.array) -> mx.array:
    y = mx.abs(x)
    # |x| <= 0.46875
    ysq = y * y
    num = _MLX_ERF_A[4] * ysq
    den = ysq
    for i in range(3):
        num = (num + _MLX_ERF_A[i]) * ysq
        den = (den + _MLX_ERF_B[i]) * ysq
    small = x * (num + _MLX_ERF_A[3]) / (den + _MLX_ERF_B[3])
    # 0.46875 < |x| <= 4 (erfc)
    ym = mx.minimum(y, 4.0)
    num = _MLX_ERF_C[8] * ym
    den = ym
    for i in range(7):
        num = (num + _MLX_ERF_C[i]) * ym
        den = (den + _MLX_ERF_D[i]) * ym
    mid = (num + _MLX_ERF_C[7]) / (den + _MLX_ERF_D[7]) * _mlx_erfc_tail_scale(ym)
    # |x| > 4 (erfc)
    yl = mx.maximum(y, 4.0)
    inv = 1.0 / (yl * yl)
    num = _MLX_ERF_P[5] * inv
    den = inv
    for i in range(4):
        num = (num + _MLX_ERF_P[i]) * inv
        den = (den + _MLX_ERF_Q[i]) * inv
    tail = inv * (num + _MLX_ERF_P[4]) / (den + _MLX_ERF_Q[4])
    large = (_MLX_INV_SQRT_PI - tail) / yl * _mlx_erfc_tail_scale(mx.minimum(yl, 27.0))
    large = mx.where(yl >= 27.0, mx.zeros_like(large), large)
    erfc_abs = mx.where(y <= 4.0, mid, large)
    signed = mx.where(x < 0, erfc_abs - 1.0, 1.0 - erfc_abs)
    return mx.where(y <= 0.46875, small, signed)


@_mlx_custom_function
def _mlx_erf64(x):
    return _mlx_erf64_value(mx.stop_gradient(x))


@_mlx_erf64.vjp
def _mlx_erf64_vjp(primals, cotangent, output):
    x = _mlx_first(primals)
    return (cotangent * (2.0 * _MLX_INV_SQRT_PI) * _mlx_exp(-x * x),)


@_mlx_erf64.jvp
def _mlx_erf64_jvp(primals,tangents):
    x=_mlx_first(primals)
    return _mlx_first(tangents)*(2.*_MLX_INV_SQRT_PI)*_mlx_exp(-x*x)


def _mlx_elementwise_map(fn):
    """Preserve the custom differential when vmap precedes JVP or VJP.

    The numerical primals stop their internal approximation. Tracing
    through that approximation after batching would give a zero derivative.
    These scalar operations commute with every permutation of batch axes.
    """
    @fn.vmap
    def mapped(primals,axes):
        return fn(_mlx_first(primals)),_mlx_first(axes)


for _scalar_fn in (_mlx_exp64,_mlx_sin64,_mlx_cos64,_mlx_erf64):
    _mlx_elementwise_map(_scalar_fn)
del _scalar_fn


def _mlx_erf(x: mx.array) -> mx.array:
    return _mlx_erf64(x) if _mlx_is_f64(x) else mx.erf(x)


def _mlx_det3(m: mx.array) -> mx.array:
    """Determinant of (..., 3, 3) matrices by cofactor expansion (differentiable)."""
    return (
        m[..., 0, 0] * (m[..., 1, 1] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 1])
        - m[..., 0, 1] * (m[..., 1, 0] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 0])
        + m[..., 0, 2] * (m[..., 1, 0] * m[..., 2, 1] - m[..., 1, 1] * m[..., 2, 0])
    )


def _mlx_inv3(m: mx.array) -> mx.array:
    return _inv3_xp(m, mx)


# --------------------------------------------------------------------------
# MLX engine: differentiable dense linear algebra for QEq and polarization.
#
# Differentiable dense linear algebra for the QEq and polarization solvers.
#
# MLX factorizations run on the CPU stream and carry no VJP, so the SPD
# solve is a custom function whose VJP is again an SPD solve (implicit
# differentiation). That keeps first, second and third derivatives exact,
# needed by force, stress and response training. The stability bound is shared
# with Torch and remains differentiable through changes of the active spectrum.
# --------------------------------------------------------------------------


def _mlx_cholesky_solve(matrix: mx.array, rhs: mx.array) -> mx.array:
    lower = mx.linalg.cholesky(matrix, upper=False, stream=mx.cpu)
    column = mx.expand_dims(rhs, -1)
    middle = mx.linalg.solve_triangular(lower, column, upper=False, stream=mx.cpu)
    upper = mx.swapaxes(lower, -1, -2)
    return mx.squeeze(mx.linalg.solve_triangular(upper, middle, upper=True, stream=mx.cpu), -1)


@_mlx_custom_function
def _mlx_ionic_quadratic(x,b,eta):
    return _ionic_quadratic(x,b,eta,_ArrayOps(mx,x))


@_mlx_ionic_quadratic.vjp
def _mlx_ionic_quadratic_vjp(primals,cotangents,outputs):
    with MLXEngine._Scope(mx.cpu):
        x,b,eta = primals
        _,e,u = outputs
        ops = _ArrayOps(mx,x)
        q = ops.sym(cotangents[0])
        t = ops.T(u)@b
        weight = _ionic_inverse_weights(e,eta,ops)
        kernel = _ionic_inverse_weights(e,eta,ops,divided=True)
        dx = u@(kernel*((t@q)@ops.T(t)))@ops.T(u)
        db = 2.*(u@(weight[:,None]*t))@q
        return ops.sym(dx),db,mx.zeros_like(eta)


@_mlx_ionic_quadratic.jvp
def _mlx_ionic_quadratic_jvp(primals,tangents):
    with MLXEngine._Scope(mx.cpu):
        x,b,eta = primals
        dx,db,_ = tangents
        ops = _ArrayOps(mx,x)
        _,e,u = _ionic_quadratic(x,b,eta,ops)
        weight = _ionic_inverse_weights(e,eta,ops)
        kernel = _ionic_inverse_weights(e,eta,ops,divided=True)
        d = _ionic_tangent(dx,u,b,kernel,ops)
        d += 2.*ops.sym(ops.T(db)@u@(weight[:,None]*(ops.T(u)@b)))
        return d,mx.zeros_like(e),mx.zeros_like(u)

@_mlx_custom_function
def _mlx_spd_solve(matrix: mx.array, rhs: mx.array) -> mx.array:
    """Solve matrix @ x = rhs for symmetric positive-definite (batched) matrices."""
    return _mlx_cholesky_solve(mx.stop_gradient(matrix), mx.stop_gradient(rhs))


@_mlx_spd_solve.vjp
def _mlx_spd_solve_vjp(primals, cotangent, output):
    matrix, rhs = primals
    solution = _mlx_spd_solve(matrix, rhs)
    grad_rhs = _mlx_spd_solve(matrix, cotangent)
    grad_matrix = -mx.expand_dims(grad_rhs, -1) * mx.expand_dims(solution, -2)
    return grad_matrix, grad_rhs


@_mlx_spd_solve.jvp
def _mlx_spd_solve_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    rhs = db if db is not None else mx.zeros_like(b)
    if da is not None:
        rhs = rhs - mx.squeeze(da@_mlx_spd_solve(a, b)[..., None], -1)
    return _mlx_spd_solve(a, rhs)


@_mlx_custom_function
def _mlx_spd_columns(a, b):
    """One Cholesky factor for multiple response cotangents of the same cell."""
    lower = mx.linalg.cholesky(mx.stop_gradient(a), upper=False, stream=mx.cpu)
    mid = mx.linalg.solve_triangular(lower, mx.stop_gradient(b), upper=False, stream=mx.cpu)
    return mx.linalg.solve_triangular(mx.swapaxes(lower, -1, -2), mid, upper=True, stream=mx.cpu)


@_mlx_spd_columns.vjp
def _mlx_spd_columns_vjp(primals, cotangent, output):
    a, b = primals
    y = _mlx_spd_columns(a, b)
    z = _mlx_spd_columns(a, cotangent)
    return -(z@mx.swapaxes(y, -1, -2)), z


@_mlx_spd_solve.vmap
def _mlx_spd_solve_map(primals, axes):
    """Do not vectorize through the stop-gradient factorization.

    The BEC Jacobian has an outer weight VJP. Dispatch back to a live
    implicit solve after mapping, so d(A^-1) = -A^-1 (dA) A^-1 survives.
    """
    a, b = primals
    i, j = axes
    if i is None:
        if j is None:
            return _mlx_spd_solve(a, b), None
        return _mlx_spd_columns(a, mx.moveaxis(b, j, -1)), b.ndim-1
    a = mx.moveaxis(a, i, 0)
    b = mx.moveaxis(b, j, 0) if j is not None else mx.broadcast_to(b, (len(a),)+b.shape)
    return _mlx_spd_solve(a, b), 0


def _mlx_gershgorin_upper(symmetric: mx.array) -> mx.array:
    """Upper bound of the spectrum, used to park padded diagonal entries."""
    absolute = mx.abs(symmetric)
    diagonal = mx.diagonal(symmetric, axis1=-2, axis2=-1)
    radius = mx.sum(absolute, axis=-1) - mx.abs(diagonal)
    return mx.max(diagonal + radius, axis=-1)


# --------------------------------------------------------------------------
# MLX engine: batch conversion and graph inputs.
#
# Host-side conversion of a PyG/AtomicData batch into MLX engine inputs.
#
# The data pipeline is shared with the Torch engine: the engine consumes the
# exact batch object the frontends already build. Index bookkeeping (edge
# sorting, CSR pointers, dense per-graph layouts, label activities) is done
# once on the host in numpy, so the device graph contains only arithmetic.
# --------------------------------------------------------------------------

_MLX_LABEL_GROUPS = ("electric", "polarization", "dispersion", "spin")


def _mlx_numpy_of(value: Any) -> np.ndarray:
    if value is None:
        return None
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        return value.numpy()
    return np.asarray(value)


def _mlx_array_from_numpy(values: np.ndarray, dtype) -> mx.array:
    return mx.array(np.ascontiguousarray(values), dtype=dtype)


def _mlx_owned_rows(owner, n, dtype):
    """One stable CSR from existing host topology. No readback of Metal indices."""
    owner = np.asarray(owner, dtype=np.int32)
    if not np.all(owner[:-1] <= owner[1:]):
        order = np.argsort(owner, kind="stable")
        return mx.array(order, dtype=mx.int32), _mlx_segments(owner[order], n, dtype)
    return None, _mlx_segments(owner, n, dtype)


def _mlx_segments(owner: np.ndarray, n: int, dtype) -> _MLXSegments:
    owner = owner.astype(np.int64, copy=False)
    counts = np.bincount(owner, minlength=n).astype(np.int64) if owner.size else np.zeros((n,), np.int64)
    ptr = np.zeros((n + 1,), dtype=np.int32)
    np.cumsum(counts, out=ptr[1:])
    return _MLXSegments(
        mx.array(ptr, dtype=mx.int32),
        mx.array(owner.astype(np.int32), dtype=mx.int32),
        mx.array(np.maximum(counts, 1).astype(np.float64), dtype=dtype),
        n, owner,
    )


@dataclass
class _MLXDenseLayout:
    """Padded per-graph layout for the QEq and polarization solvers."""

    nmax: int
    index: mx.array   # (B, nmax) int32 into an (N + 1)-row padded atom array
    mask: mx.array    # (B, nmax) float
    flat: mx.array      # (N,) int32 position of each atom inside (B * nmax)
    counts: np.ndarray  # (B,) host atom counts
    counts_mx: mx.array      # (B,) float
    helmert: mx.array   # (B, nmax, nmax - 1)
    reduced_mask: mx.array   # (B, nmax - 1) float
    pair_mask: mx.array      # (B, nmax, nmax) float, real off-diagonal pairs
    graph_any_pbc: np.ndarray
    pol_floor: mx.array      # (B,) polarization floor max(5e-2, 32 * 3n * eps)


def _mlx_helmert(n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float64)
    columns = np.arange(1, n, dtype=np.float64)
    rows = np.arange(n, dtype=np.float64)[:, None]
    raw = (rows < columns).astype(np.float64) - (rows == columns).astype(np.float64) * columns[None, :]
    return raw / np.sqrt(columns * (columns + 1.0))[None, :]


def _mlx_torch_helmert(n: int, dtype_name: str) -> np.ndarray:
    """Helmert basis computed with Torch arithmetic in the working dtype."""
    try:
        tdtype = torch.float64 if dtype_name == "float64" else torch.float32
        if n <= 1:
            return np.zeros((n, 0), dtype=np.float64)
        columns = torch.arange(1, n, dtype=tdtype)
        rows = torch.arange(n, dtype=tdtype).unsqueeze(1)
        raw = (rows < columns).to(tdtype) - (rows == columns).to(tdtype) * columns.unsqueeze(0)
        norm = torch.sqrt(columns * (columns + 1.0))
        return (raw / norm.unsqueeze(0)).numpy().astype(np.float64)
    except Exception:
        return _mlx_helmert(n)
