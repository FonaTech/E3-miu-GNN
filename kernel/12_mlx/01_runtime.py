
# ══════════════════════════════════════════════════════════════════════════
# SECTION: Apple-MLX Engine
# Native Apple-MLX execution of the models above.  ``resolve_device('mlx')``
# selects it; configs, checkpoints, batches, losses, optimizers and output
# dicts stay the Torch ones.  Every name here carries an MLX/mlx prefix.
# ══════════════════════════════════════════════════════════════════════════

# --------------------------------------------------------------------------
# MLX engine: runtime, device capabilities, and process policy.
# ``mlx.core`` is imported on first use, so this module still imports on
# machines without MLX.  Features are detected instead of being inferred from
# version numbers alone: an older MLX wheel on an M1 degrades to portable code
# paths, while an M5 uses the custom Metal kernels and larger memory budgets.
# --------------------------------------------------------------------------

mx: Any = None  # ``mlx.core`` once _mlx_import() has run
MIN_MLX_VERSION: Tuple[int, int, int] = (0, 22, 0)
HAS_MLX = importlib.util.find_spec("mlx") is not None
_MLX_STATE: Dict[str, Any] = {"caps": None, "import_error": None, "matmul_error": None}


def _mlx_import() -> Any:
    """Import ``mlx.core`` once and return it (``None`` without MLX).

    M5-class (NAX) GPUs run float32 matmuls as TF32 by default (~1e-3
    relative error), which breaks the QEq/DEQ solves and float32 parity with
    Torch.  Full float32 is pinned before the import unless E3MU_MLX_TF32=1
    opts into the faster path; MLX latches the setting at the first GPU matmul
    of the process.
    """
    global mx
    if mx is not None or _MLX_STATE["import_error"] is not None:
        return mx
    request = os.environ.get("E3MU_MLX_TF32")
    if request is not None:
        enabled = request.strip().lower() in ("1", "true", "yes", "on")
        os.environ["MLX_ENABLE_TF32"] = "1" if enabled else "0"
    else:
        os.environ.setdefault("MLX_ENABLE_TF32", "0")
    try:
        import mlx.core as mlx_core
    except Exception as exc:  # pragma: no cover - machines without MLX
        _MLX_STATE["import_error"] = exc
        # Prevent a later raw `import mlx.core` from re-running nanobind module
        # initialization on a half-loaded native extension (which can SIGABRT).
        if not isinstance(sys.modules.get("mlx.core"), type(sys)):
            sys.modules["mlx.core"] = None
        return None
    mx = mlx_core
    return mx


class _MLXCustomFunction:
    """``mx.custom_function`` built on first call, so definitions need no MLX."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn
        self._vmap_rule: Optional[Callable[..., Any]] = None
        self._jvp_rule: Optional[Callable[..., Any]] = None
        self._vjp_rule: Optional[Callable[..., Any]] = None
        self._built: Any = None
        self.__name__ = getattr(fn, "__name__", "custom_function")
        self.__doc__ = getattr(fn, "__doc__", None)

    def vmap(self, rule: Callable[..., Any]) -> Callable[..., Any]:
        self._vmap_rule = rule
        self._built = None
        return rule

    def jvp(self, rule: Callable[..., Any]) -> Callable[..., Any]:
        self._jvp_rule = rule
        self._built = None
        return rule

    def vjp(self, rule: Callable[..., Any]) -> Callable[..., Any]:
        self._vjp_rule = rule
        self._built = None
        return rule

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._built is None:
            built = mx.custom_function(self._fn)
            if self._vmap_rule is not None:
                built.vmap(self._vmap_rule)
            if self._vjp_rule is not None:
                built.vjp(self._vjp_rule)
            if self._jvp_rule is not None:
                built.jvp(self._jvp_rule)
            self._built = built
        return self._built(*args, **kwargs)


def _mlx_custom_function(fn: Callable[..., Any]) -> _MLXCustomFunction:
    return _MLXCustomFunction(fn)


@_mlx_custom_function
def _mlx_reaction_inverse(a):
    return _ipa_complex_inverse3(a,mx)


@_mlx_reaction_inverse.vjp
def _mlx_reaction_inverse_vjp(primals,cotangents,outputs):
    with MLXEngine._Scope(mx.cpu) if primals[0].dtype==mx.float64 else nullcontext():
        return (_ipa_inverse_pullback(_mlx_first(outputs),_mlx_first(cotangents),mx),)


@_mlx_custom_function
def _mlx_ipa_cauchy(x, coef, w, eta):
    return _ipa_cauchy(x, coef, w, eta, mx)


@_mlx_ipa_cauchy.vjp
def _mlx_ipa_cauchy_vjp(primals, cotangents, outputs):
    with MLXEngine._Scope(mx.cpu) if primals[0].dtype == mx.float64 else nullcontext():
        return _ipa_cauchy(*primals, mx, bar=cotangents)


@_mlx_custom_function
def _mlx_guarded_epc_frame(h, s):
    e, c = _mlx_band_eigh_forward(h, None if s.shape[0] == 0 else s)
    return e.astype(mx.float32), c.astype(mx.float32)


@_mlx_guarded_epc_frame.vjp
def _mlx_guarded_epc_frame_vjp(primals, cotangents, outputs):
    with MLXEngine._Scope(mx.cpu):
        s = primals[1]
        dh, ds = _band_eigh_adjoint(*outputs, *cotangents, mx)
        if s.shape[0] and s.shape[-2] != dh.shape[-2]:
            ds = _spin_metric_bar(ds)
        return dh.astype(mx.float64), mx.zeros_like(s) if s.shape[0] == 0 else ds.astype(mx.float64)


@_mlx_custom_function
def _mlx_real_epc_frame(h, s):
    a = h[..., 0]
    e, c = mx.linalg.eigh(.5*(a+_bt(a, mx)), stream=mx.cpu)
    return e.astype(mx.float32), _bpair(c.astype(mx.float32), mx)


_mlx_real_epc_frame.vjp(_mlx_guarded_epc_frame_vjp)


@_mlx_custom_function
def _mlx_band_eigh(h, s):
    return _mlx_band_eigh_forward(h, s)


@_mlx_band_eigh.vjp
def _mlx_band_eigh_vjp(primals, cotangents, outputs):
    h, s = primals
    with MLXEngine._Scope(mx.cpu) if h.dtype == mx.float64 else nullcontext():
        dh, ds = _band_eigh_adjoint(*outputs, *cotangents, mx)
        return dh, _spin_metric_bar(ds) if s.shape[-2] != h.shape[-2] else ds


@_mlx_custom_function
def _mlx_orthogonal_eigh(h):
    return _mlx_band_eigh_forward(h, None)


@_mlx_orthogonal_eigh.vjp
def _mlx_orthogonal_eigh_vjp(primals, cotangents, outputs):
    # A single positional primal is an array in MLX. Indexing it to
    # read the dtype dispatches a slice on the *caller* (possibly Metal)
    # before the FP64 factorization's native stream has been restored.
    first = primals if isinstance(primals, mx.array) else primals[0]
    with MLXEngine._Scope(mx.cpu) if first.dtype == mx.float64 else nullcontext():
        dh, _ = _band_eigh_adjoint(*outputs, *cotangents, mx)
        return (dh,)


def _mlx_band_trace_frame(h, s):
    """Use the complete real density for spectral supervision without complex frames."""
    with MLXEngine._Scope(mx.cpu):
        parts = _mlx_band_parts(h)
        if len(parts) == 1:
            return _mlx_trace_factor(h, s)
        output = []
        for lane, part in parts:
            with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
                output.append(_mlx_trace_factor(h[part], _band_metric_slice(s, part)))
        return tuple(mx.concatenate(list(slab), axis=0) for slab in zip(*output))


def _mlx_trace_factor(h, s):
    if s is not None and hasattr(mx.linalg, "solve_triangular") and hasattr(mx.linalg, "cholesky"):
        # Paired traces are invariant under the choice of real
        # whitening factor. Undo it before forming densities. Complex
        # frame extraction still uses the J-commuting normal form.
        metric = _bblock(s.astype(mx.float64), mx)
        l = mx.linalg.cholesky(.5*(metric+_bt(metric, mx)), stream=mx.cpu)
        unit = mx.broadcast_to(mx.eye(l.shape[-1], dtype=mx.float64), l.shape)
        inv = mx.linalg.solve_triangular(l, unit, upper=False, stream=mx.cpu)
        large = _bblock(h.astype(mx.float64), mx)
        if s.shape[-2] == h.shape[-2]:
            normal = inv @ large @ _bt(inv, mx)
        else:
            normal = _bt(_metric_left(inv, _bt(_metric_left(inv, large), mx)), mx)
        normal = .5*(normal+_bt(normal, mx))
    else:
        normal, inv = _band_reduced_mlx(h, s)
    values, frame = mx.linalg.eigh(normal, stream=mx.cpu)
    e = .5*(values[..., ::2]+values[..., 1::2])
    if inv is not None:
        frame = _metric_left(_bt(inv, mx), frame)
    return e.astype(h.dtype), frame.astype(h.dtype)


def _mlx_band_trace_adjoint(e, frame, de, identity):
    """Use the same bounded CPU stream pool in the density pullback."""
    count = e.shape[0] if e.ndim == 2 else 1
    lanes = _cpu_matrix_lanes(count, e.shape[-1], _mlx_cpu_lanes())
    if lanes == 1:
        return _mlx_trace_density(e, frame, de, identity)
    with MLXEngine._Scope(mx.cpu):
        parts = []
        for i in range(lanes):
            sl = slice(count*i//lanes, count*(i+1)//lanes)
            with mx.stream(_mlx_linalg_lane(i)):
                parts.append(_mlx_trace_density(e[sl], frame[sl], de[sl], identity))
        return tuple(mx.concatenate(list(values)) for values in zip(*parts))


def _mlx_trace_density(e, frame, de, identity):
    # Within each true degeneracy average the scalar cotangents first.
    # U diag(repeat(de, 2)) U^T is the *realification* of C diag(de) C†.
    # There is no choice of complex column inside a Kramers pair, and no
    # differentiated eigengap or assumption about the LAPACK pair order.
    with MLXEngine._Scope(mx.cpu):
        _, de = _band_multiplet_cotangent(e, de, mx)
        n = e.shape[-1]
        def density(weights):
            w = mx.stack((weights, weights), axis=-1).reshape(*e.shape[:-1], 2*n)
            # Project both halves onto the complex-linear subspace.
            # Keeping only the first half is biased when LAPACK rotates
            # near-degenerate columns of the doubled real problem.
            x = (frame*w[..., None, :]) @ _bt(frame, mx)
            re = .5*(x[..., :n, :n]+x[..., n:, n:])
            im = .5*(x[..., n:, :n]-x[..., :n, n:])
            return .5*mx.stack((re+_bt(re, mx), im-_bt(im, mx)), axis=-1)
        return (density(de),) if identity else (density(de), density(-e*de))


@_mlx_custom_function
def _mlx_band_trace(h, s):
    return _mlx_band_trace_frame(h, s)


@_mlx_band_trace.vjp
def _mlx_band_trace_vjp(primals, cotangents, outputs):
    h, s = primals
    dh, ds = _mlx_band_trace_adjoint(*outputs, cotangents[0], False)
    return dh, _spin_metric_bar(ds) if s.shape[-2] != h.shape[-2] else ds


@_mlx_custom_function
def _mlx_orthogonal_trace(h):
    return _mlx_band_trace_frame(h, None)


@_mlx_orthogonal_trace.vjp
def _mlx_orthogonal_trace_vjp(primals, cotangents, outputs):
    return _mlx_band_trace_adjoint(*outputs, cotangents[0], True)


@_mlx_custom_function
def _mlx_replay_trace(h, s, e, frame):
    return e


@_mlx_replay_trace.vjp
def _mlx_replay_trace_vjp(primals, cotangents, outputs):
    _, s, e, frame = primals
    bars = _mlx_band_trace_adjoint(e, frame, _mlx_first(cotangents), not s.shape[0])
    with MLXEngine._Scope(mx.cpu) if e.dtype == mx.float64 else nullcontext():
        ds = bars[1] if s.shape[0] else mx.zeros_like(s)
        if s.shape[0] and s.shape[-2] != e.shape[-1]:
            ds = _spin_metric_bar(ds)
        return bars[0], ds, mx.zeros_like(e), mx.zeros_like(frame)


@_mlx_custom_function
def _mlx_replay_values(h, s, e, c):
    return e


@_mlx_replay_values.vjp
def _mlx_replay_values_vjp(primals, cotangents, outputs):
    _, _, e, c = primals
    dh, ds = _band_spectral_adjoint(e, c, _mlx_first(cotangents), False, mx)
    return dh, ds, mx.zeros_like(e), mx.zeros_like(c)


@_mlx_custom_function
def _mlx_replay_eigh(h, s, e, c):
    """Use the frame retained by the Torch/MLX training bridge."""
    return e, c


@_mlx_replay_eigh.vjp
def _mlx_replay_eigh_vjp(primals, cotangents, outputs):
    dh, ds = _band_eigh_adjoint(*outputs, *cotangents, mx)
    return dh, ds, mx.zeros_like(outputs[0]), mx.zeros_like(outputs[1])


@_mlx_custom_function
def _mlx_epc_replay(h, s, e, c):
    return e, c


@_mlx_epc_replay.vjp
def _mlx_epc_replay_vjp(primals, cotangents, outputs):
    with MLXEngine._Scope(mx.cpu):
        _, s, e, c = primals
        dh, ds = _band_eigh_adjoint(*outputs, *cotangents, mx)
        return dh, (mx.zeros_like(s) if s.shape[0] == 0 else ds), mx.zeros_like(e), mx.zeros_like(c)


@_mlx_custom_function
def _mlx_epc_fixed_metric(vertex, c, d):
    a = _epc_fixed_metric_projection(vertex, c, d, mx)
    return mx.sum(a*a, axis=-1), a


@_mlx_epc_fixed_metric.vjp
def _mlx_epc_fixed_metric_vjp(primals, cotangents, outputs):
    with MLXEngine._Scope(mx.cpu) if primals[0].dtype == mx.float64 else nullcontext():
        return _epc_fixed_metric_adjoint(*primals[1:], outputs[1], *cotangents, mx)


@_mlx_custom_function
def _mlx_epc_intensity(v, u, e, c, f, d, si, so):
    # The two saved intermediates are private to the VJP.
    m, w = _epc_amplitudes(v, u, e, c, f, d, mx)
    return mx.sum(m*m, axis=-1), m, w


@_mlx_epc_intensity.vjp
def _mlx_epc_intensity_vjp(primals, cotangents, outputs):
    return _epc_intensity_adjoint(*primals[2:], *outputs[1:], cotangents[0], mx)


def _mlx_parse_version(text: str) -> Tuple[int, int, int]:
    numbers = [int(value) for value in re.findall(r"\d+", str(text))[:3]]
    while len(numbers) < 3:
        numbers.append(0)
    return int(numbers[0]), int(numbers[1]), int(numbers[2])


def _mlx_quiet_call(getter: Any, default: Any) -> Any:
    """Call an MLX query whose deprecated alias may warn; ``default`` on failure."""
    if not callable(getter):
        return default
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return getter()
    except Exception:
        return default


def _mlx_device_info() -> Dict[str, Any]:
    if mx is None:
        return {}
    for getter in (
        getattr(mx, "device_info", None),
        getattr(getattr(mx, "metal", None), "device_info", None),
    ):
        info = _mlx_quiet_call(getter, None)
        if info is not None:
            return dict(info)
    return {}


def _mlx_gpu_generation(architecture: str) -> int:
    """Return the Apple GPU family number (13=M1, 14=M2, 15=M3, 16=M4, 17=M5)."""
    match = re.search(r"g(\d+)", str(architecture))
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class MLXCapabilities:
    """What the installed MLX build and the Apple GPU of this machine support."""

    available: bool
    version: Tuple[int, int, int]
    version_text: str
    device_name: str
    architecture: str
    gpu_generation: int
    memory_bytes: int
    recommended_working_set: int
    gpu_available: bool
    has_custom_function: bool
    has_metal_kernel: bool
    has_compile: bool
    has_checkpoint: bool
    native_bfloat16: bool
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return bool(self.available and self.version >= MIN_MLX_VERSION and self.has_custom_function)

    @property
    def is_latest_generation(self) -> bool:
        return self.gpu_generation >= 17

    def describe(self) -> str:
        return (
            f"MLX {self.version_text} on {self.device_name or 'unknown device'} "
            f"({self.architecture or 'unknown arch'}, gen {self.gpu_generation}); "
            f"metal_kernel={self.has_metal_kernel}, compile={self.has_compile}"
        )


def _mlx_detect() -> MLXCapabilities:
    if _mlx_import() is None:
        return MLXCapabilities(
            available=False, version=(0, 0, 0), version_text="unavailable",
            device_name="", architecture="", gpu_generation=0, memory_bytes=0,
            recommended_working_set=0, gpu_available=False,
            has_custom_function=False, has_metal_kernel=False, has_compile=False,
            has_checkpoint=False, native_bfloat16=False,
            extras={"import_error": repr(_MLX_STATE["import_error"])},
        )
    version_text = str(getattr(mx, "__version__", "0.0.0"))
    info = _mlx_device_info()
    architecture = str(info.get("architecture", ""))
    generation = _mlx_gpu_generation(architecture)
    try:
        gpu_available = bool(mx.metal.is_available())
    except Exception:
        gpu_available = False
    fast = getattr(mx, "fast", None)
    return MLXCapabilities(
        available=True,
        version=_mlx_parse_version(version_text),
        version_text=version_text,
        device_name=str(info.get("device_name", platform.machine())),
        architecture=architecture,
        gpu_generation=generation,
        memory_bytes=int(info.get("memory_size", 0) or 0),
        recommended_working_set=int(info.get("max_recommended_working_set_size", 0) or 0),
        gpu_available=gpu_available,
        has_custom_function=hasattr(mx, "custom_function"),
        has_metal_kernel=bool(fast is not None and hasattr(fast, "metal_kernel") and gpu_available),
        has_compile=hasattr(mx, "compile"),
        has_checkpoint=hasattr(mx, "checkpoint"),
        # M1 (g13) lacks native bfloat16 arithmetic; MLX emulates it slowly.
        native_bfloat16=bool(generation >= 14),
        extras={"device_info": info},
    )


def _mlx_caps() -> MLXCapabilities:
    """Capabilities of this process, detected once."""
    if _MLX_STATE["caps"] is None:
        _MLX_STATE["caps"] = _mlx_detect()
    return _MLX_STATE["caps"]


def _mlx_require() -> MLXCapabilities:
    caps = _mlx_caps()
    if not caps.available:
        raise RuntimeError(
            "The MLX engine requires the 'mlx' package on Apple silicon "
            f"(import failed: {caps.extras.get('import_error')})"
        )
    if caps.version < MIN_MLX_VERSION:
        raise RuntimeError(
            f"MLX >= {'.'.join(map(str, MIN_MLX_VERSION))} is required; found {caps.version_text}"
        )
    if not caps.has_custom_function:
        raise RuntimeError("This MLX build lacks mx.custom_function, which the engine requires")
    return caps


def _mlx_env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


def _mlx_configure_memory(limit_fraction: float = 0.125, cap_bytes: int = 2 << 30) -> Dict[str, int]:
    """Bound the MLX buffer cache: min(RAM/8, 2 GiB), or E3MU_MLX_CACHE_LIMIT_MB.

    Graph batches change shape every step, so cached buffers are rarely reused;
    on the 604-structure test split a 2 GiB cap ran 2% slower than 16 GiB with
    a 6.7 GB instead of 21.7 GB peak footprint (M5 Max, float32).
    """
    caps = _mlx_caps()
    if not caps.available:
        return dict()
    total = int(caps.memory_bytes or 0)
    limit = int(min(cap_bytes, max(1 << 30, int(total * float(limit_fraction))))) if total else int(cap_bytes)
    override = os.environ.get("E3MU_MLX_CACHE_LIMIT_MB")
    if override not in (None, ""):
        limit = max(0, int(float(override) * (1 << 20)))
    setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if callable(setter) and _mlx_quiet_call(lambda: setter(limit) or True, False):
        return {"cache_limit": limit}
    return dict()


def _mlx_clear_cache() -> None:
    if _mlx_caps().available:
        clearer = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        _mlx_quiet_call(clearer, None)


def _mlx_matmul_precision() -> float:
    """Relative error of a float32 GPU matmul (about 1e-7 in full FP32, 1e-3 in TF32)."""
    if _MLX_STATE["matmul_error"] is not None:
        return float(_MLX_STATE["matmul_error"])
    error = 0.0
    caps = _mlx_caps()
    if caps.available and caps.gpu_available:
        rng = np.random.default_rng(0)
        a = rng.normal(size=(64, 64))
        b = rng.normal(size=(64, 8))
        with mx.stream(mx.gpu):
            out = mx.array(a.astype(np.float32)) @ mx.array(b.astype(np.float32))
            mx.eval(out)
        exact = a @ b
        error = float(np.abs(np.array(out) - exact).max() / np.abs(exact).max())
    _MLX_STATE["matmul_error"] = error
    return error


# --------------------------------------------------------------------------
# MLX engine: deterministic segment reductions (CSR Metal kernel).
#
# Deterministic segment reductions and gathers for graph message passing.
#
# Edges are sorted by their receiving node on the host, so every node owns a
# contiguous edge range described by a CSR pointer. On the GPU a custom
# Metal kernel sums each range in a fixed order, which is deterministic and
# avoids atomics. The kernel's VJP is a gather, so higher-order derivatives
# (force training) stay exact. Float64 runs on the CPU stream, where MLX's
# scatter-add is sequential and therefore also deterministic.
# --------------------------------------------------------------------------

_MLX_SEGMENT_SUM_SOURCE = r"""
    uint col = thread_position_in_grid.x;
    uint seg = thread_position_in_grid.y;
    uint width = msg_shape[1];
    uint n_seg = ptr_shape[0] - 1;
    if (col >= width || seg >= n_seg) {
        return;
    }
    int start = ptr[seg];
    int stop = ptr[seg + 1];
    float acc = 0.0f;
    for (int e = start; e < stop; ++e) {
        acc += static_cast<float>(msg[(size_t)e * width + col]);
    }
    out[(size_t)seg * width + col] = static_cast<T>(acc);
"""

_MLX_KERNEL = None
_MLX_KERNEL_DISABLED = not _mlx_env_flag("E3MU_MLX_METAL_KERNELS", True)


def _mlx_segment_kernel():
    global _MLX_KERNEL, _MLX_KERNEL_DISABLED
    if _MLX_KERNEL_DISABLED or not _mlx_caps().has_metal_kernel:
        return None
    if _MLX_KERNEL is None:
        try:
            _MLX_KERNEL = mx.fast.metal_kernel(
                name="e3mu_csr_segment_sum",
                input_names=["msg", "ptr"],
                output_names=["out"],
                source=_MLX_SEGMENT_SUM_SOURCE,
            )
        except Exception:
            _MLX_KERNEL_DISABLED = True
            return None
    return _MLX_KERNEL


def _mlx_launch_segment_sum(msg2d: mx.array, ptr: mx.array, n_seg: int) -> mx.array:
    kernel = _mlx_segment_kernel()
    width = int(msg2d.shape[1])
    tx = 1
    while tx < width and tx < 64:
        tx *= 2
    ty = max(1, 256 // tx)
    return kernel(
        inputs=[msg2d, ptr],
        template=[("T", msg2d.dtype)],
        grid=(width, n_seg, 1),
        threadgroup=(tx, ty, 1),
        output_shapes=[(n_seg, width)],
        output_dtypes=[msg2d.dtype],
    )[0]


@_mlx_custom_function
def _mlx_csr_segment_sum(msg2d: mx.array, ptr: mx.array, owner: mx.array) -> mx.array:
    return _mlx_launch_segment_sum(mx.stop_gradient(msg2d), ptr, int(ptr.shape[0]) - 1)


@_mlx_csr_segment_sum.vjp
def _mlx_csr_segment_sum_vjp(primals, cotangent, output):
    _msg, ptr, owner = primals
    return _mlx_csr_expand(cotangent,ptr,owner),mx.zeros_like(ptr),mx.zeros_like(owner)


@_mlx_custom_function
def _mlx_csr_expand(values,ptr,owner):
    return mx.take(values,owner,axis=0)


@_mlx_csr_expand.vjp
def _mlx_csr_expand_vjp(primals,cotangent,output):
    # The force loss differentiates the transpose of the edge reduction.
    # Its transpose is the same ordered CSR reduction, including empty rows.
    _,ptr,owner=primals
    return _mlx_csr_segment_sum(cotangent,ptr,owner),mx.zeros_like(ptr),mx.zeros_like(owner)


@_mlx_csr_expand.jvp
def _mlx_csr_expand_jvp(primals,tangents):
    return _mlx_csr_expand(_mlx_first(tangents),primals[1],primals[2])


@_mlx_csr_segment_sum.jvp
def _mlx_csr_segment_jvp(primals,tangents):
    return _mlx_csr_segment_sum(_mlx_first(tangents),primals[1],primals[2])


def _mlx_uses_kernel(x: mx.array) -> bool:
    if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        return False
    if _mlx_segment_kernel() is None:
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


_MLX_MAPPED_DERIVATIVE = threading.local()
