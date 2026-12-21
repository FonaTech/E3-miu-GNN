

# ══════════════════════════════════════════════════════════════════════════
# SECTION: Low-Level Utility Functions
# Time formatting, dtype control, and input-parsing helpers used throughout
# the data loading and configuration pipeline.
# ══════════════════════════════════════════════════════════════════════════

def _now() -> str:
    """Return current local time as a formatted string for log prefixes."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def set_default_dtype(dtype: str) -> None:
    """Set PyTorch's global default floating-point dtype.

    Args:
        dtype: Either 'float32' or 'float64'.  Any other value raises ValueError.
    """
    d = str(dtype or "float32").strip().lower()
    if d not in ("float32", "float64"):
        raise ValueError("dtype must be 'float32' or 'float64'")
    torch.set_default_dtype(torch.float32 if d == "float32" else torch.float64)


def _mps_is_available() -> bool:
    try:
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def _default_device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if _mps_is_available():
        return "mps"
    return "cpu"


# Compute engine.  ``resolve_device`` is the one place a frontend chooses the
# engine: ``device='mlx'`` keeps every Torch interface (configs, checkpoints,
# batches, losses, optimizers, outputs) and runs the model math in the native
# Apple-MLX engine (SECTION: Apple-MLX Engine); any other device runs Torch.
_COMPUTE_ENGINE: Dict[str, str] = {"name": "torch"}


def _mlx_is_available() -> bool:
    return bool(HAS_MLX and _mlx_caps().supported)


def set_compute_engine(name: str) -> str:
    """Select ``"torch"`` or ``"mlx"`` for every later model forward."""
    engine = str(name or "torch").strip().lower()
    if engine not in ("torch", "mlx"):
        raise ValueError("compute engine must be 'torch' or 'mlx'")
    if engine == "mlx" and not _mlx_is_available():
        raise ValueError("MLX was requested but is not available (needs Apple silicon and mlx>=0.22)")
    _COMPUTE_ENGINE["name"] = engine
    return engine


def compute_engine() -> str:
    """Return the active execution backend name (``"torch"`` or ``"mlx"``)."""
    return _COMPUTE_ENGINE["name"]


@contextmanager
def compute_engine_scope(name: str):
    """Run the enclosed model calls on engine ``name``, then restore the previous one.

    Lets objects that chose their device at construction (e.g. the ASE
    calculator) keep it when another object later calls ``resolve_device``.
    """
    previous = _COMPUTE_ENGINE["name"]
    set_compute_engine(name)
    try:
        yield
    finally:
        _COMPUTE_ENGINE["name"] = previous


def _engine_note() -> str:
    if _COMPUTE_ENGINE["name"] != "mlx":
        return ""
    return f", engine=MLX [{_mlx_caps().describe()}]"


def _mlx_forward(model: torch.nn.Module, batch: Any, options: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
    """Run ``model.forward`` on the MLX engine when it is the selected engine."""
    if _COMPUTE_ENGINE["name"] != "mlx":
        return None
    engine = mlx_engine_of(model)
    if engine is None or engine.fingerprint != mlx_model_fingerprint(model):
        engine = mlx_bind_engine(model)
    return engine.forward(model, batch, **options)


try:  # the MLX call is opaque to TorchDynamo (torch.compile graph-breaks around it)
    _mlx_forward = torch._dynamo.disable(_mlx_forward)
except Exception:  # pragma: no cover - old Torch without dynamo
    pass


def _process_rss_bytes() -> int:
    """Return resident memory without requiring psutil at runtime."""
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux reports KiB. This is a peak fallback only.
        return value if sys.platform == "darwin" else value * 1024
    except Exception:
        return 0


def _process_footprint_bytes() -> Optional[int]:
    """Darwin's physical charge to this process, distinct from RSS.

    Resident pages may include reusable allocator blocks and shared code.
    This optional counter is telemetry only. Never subtract it from RSS
    or use its absence as evidence that a device allocator is healthy.
    """
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        # sys/resource.h, RUSAGE_INFO_V0. Use the versioned public ABI,
        # only for our own PID; no process enumeration or shell subprocess.
        class Usage(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8*16)] + [
                (name, ctypes.c_uint64) for name in
                ("user", "system", "package_wakeups", "interrupt_wakeups", "pageins",
                 "wired", "resident", "phys_footprint", "start", "exit")
            ]
        value = Usage()
        query = ctypes.CDLL(None).proc_pid_rusage
        query.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        query.restype = ctypes.c_int
        if query(os.getpid(), 0, ctypes.byref(value)) == 0 and value.phys_footprint:
            return int(value.phys_footprint)
    except (AttributeError, ImportError, OSError, ValueError):
        pass
    return None


def _memory_summary(memory, device):
    details = []
    if "physical_footprint_mib" in memory:
        details.append(f"footprint={memory['physical_footprint_mib']:.1f} MiB")
    if "mlx_active_mib" in memory:
        details.append(f"MLX active={memory['mlx_active_mib']:.1f} MiB cache={memory['mlx_cache_mib']:.1f} MiB")
    elif device.type == "cuda":
        details.append(f"CUDA active={memory['cuda_active_mib']:.1f} MiB reserved={memory['cuda_reserved_mib']:.1f} MiB")
    elif device.type == "mps":
        details.append(f"MPS active={memory['mps_active_mib']:.1f} MiB driver={memory['mps_driver_mib']:.1f} MiB "
                       f"cache={memory['mps_cache_mib']:.1f} MiB")
    return "".join(", "+s for s in details)


def _memory_snapshot(device: torch.device) -> Dict[str, float]:
    rss = 0
    system_total = 0
    system_available = 0
    try:
        import psutil  # type: ignore[import-not-found]

        rss = int(psutil.Process().memory_info().rss)
        virtual = psutil.virtual_memory()
        system_total = int(virtual.total)
        system_available = int(virtual.available)
    except Exception:
        rss = _process_rss_bytes()
    snapshot = {
        "rss_mib": float(rss) / float(1 << 20),
        "system_total_mib": float(system_total) / float(1 << 20),
        "system_available_mib": float(system_available) / float(1 << 20),
        "system_available_fraction": (
            float(system_available) / float(system_total) if system_total > 0 else 0.0
        ),
        "process_rss_fraction": (
            float(rss) / float(system_total) if system_total > 0 else 0.0
        ),
        "mps_active_mib": 0.0,
        "mps_driver_mib": 0.0,
        "mps_cache_mib": 0.0,
        "mps_recommended_mib": 0.0,
        "mps_active_fraction": 0.0,
        "mps_driver_fraction": 0.0,
        "cuda_active_mib": 0.0,
        "cuda_reserved_mib": 0.0,
        "cuda_total_mib": 0.0,
        "cuda_reserved_fraction": 0.0,
    }
    footprint = _process_footprint_bytes()
    if footprint is not None:
        snapshot["physical_footprint_mib"] = footprint / float(1 << 20)
    if device.type == "mps":
        active = int(torch.mps.current_allocated_memory())
        driver = int(torch.mps.driver_allocated_memory())
        recommended_fn = getattr(torch.mps, "recommended_max_memory", None)
        try:
            recommended = int(recommended_fn()) if callable(recommended_fn) else 0
        except Exception:
            recommended = 0
        snapshot["mps_active_mib"] = active / float(1 << 20)
        snapshot["mps_driver_mib"] = driver / float(1 << 20)
        snapshot["mps_cache_mib"] = max(0, driver - active) / float(1 << 20)
        snapshot["mps_recommended_mib"] = recommended / float(1 << 20)
        if recommended > 0:
            snapshot["mps_active_fraction"] = float(active) / float(recommended)
            snapshot["mps_driver_fraction"] = float(driver) / float(recommended)
    elif device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        active = int(torch.cuda.memory_allocated(index))
        reserved = int(torch.cuda.memory_reserved(index))
        try:
            _free, total = torch.cuda.mem_get_info(index)
            total = int(total)
        except Exception:
            total = 0
        snapshot["cuda_active_mib"] = active / float(1 << 20)
        snapshot["cuda_reserved_mib"] = reserved / float(1 << 20)
        snapshot["cuda_total_mib"] = total / float(1 << 20)
        if total > 0:
            snapshot["cuda_reserved_fraction"] = float(reserved) / float(total)
    if compute_engine() == "mlx" and mx is not None and _mlx_caps().gpu_available:
        metal = getattr(mx, "metal", None)
        active = _mlx_quiet_call(getattr(mx, "get_active_memory", None)
                                 or getattr(metal, "get_active_memory", None), 0)
        cache = _mlx_quiet_call(getattr(mx, "get_cache_memory", None)
                                or getattr(metal, "get_cache_memory", None), 0)
        recommended = _mlx_caps().recommended_working_set
        snapshot.update(mlx_active_mib=float(active) / (1 << 20),
                        mlx_cache_mib=float(cache) / (1 << 20),
                        mlx_recommended_mib=float(recommended) / (1 << 20),
                        mlx_memory_fraction=(active + cache) / recommended if recommended else 0.)
    return snapshot


def _memory_pressure_reason(
    snapshot: Dict[str, Any],
    *,
    min_system_available_fraction: float = 0.08,
    max_process_rss_fraction: float = 0.80,
    max_accelerator_fraction: float = 0.90,
) -> Optional[str]:
    """Return a hard-pressure reason; RSS growth alone is never sufficient."""
    def finite_number(value: Any, default: float = 0.0) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return float(default)
        return numeric if math.isfinite(numeric) else float(default)

    available_fraction = finite_number(
        snapshot.get("system_available_fraction", 0.0)
    )
    available_mib = finite_number(snapshot.get("system_available_mib", 0.0))
    total_mib = finite_number(snapshot.get("system_total_mib", 0.0))
    process_fraction = finite_number(snapshot.get("process_rss_fraction", 0.0))
    minimum_available = min(
        1.0, max(0.0, finite_number(min_system_available_fraction, 0.08))
    )
    maximum_process = min(
        1.0, max(0.0, finite_number(max_process_rss_fraction, 0.80))
    )
    if total_mib > 0.0 and available_fraction < max(
        0.0, minimum_available
    ):
        return (
            f"system available memory is {available_fraction:.1%} "
            f"({available_mib:.0f} MiB)"
        )
    if total_mib > 0.0 and process_fraction > maximum_process:
        return f"process RSS reached {process_fraction:.1%} of physical memory"
    accelerator_limit = min(
        1.0, max(0.0, finite_number(max_accelerator_fraction, 0.90))
    )
    mps_fraction = max(
        finite_number(snapshot.get("mps_active_fraction", 0.0)),
        finite_number(snapshot.get("mps_driver_fraction", 0.0)),
    )
    if finite_number(snapshot.get("mps_recommended_mib", 0.0)) > 0.0 and (
        mps_fraction > accelerator_limit
    ):
        return f"MPS memory reached {mps_fraction:.1%} of its recommended maximum"
    mlx_fraction = finite_number(snapshot.get("mlx_memory_fraction", 0.0))
    if finite_number(snapshot.get("mlx_recommended_mib", 0.0)) > 0.0 and mlx_fraction > accelerator_limit:
        return f"MLX memory reached {mlx_fraction:.1%} of its recommended maximum"
    cuda_fraction = finite_number(snapshot.get("cuda_reserved_fraction", 0.0))
    if finite_number(snapshot.get("cuda_total_mib", 0.0)) > 0.0 and (
        cuda_fraction > accelerator_limit
    ):
        return f"CUDA reserved memory reached {cuda_fraction:.1%} of device capacity"
    return None


def resolve_device(name: Optional[str], *, dtype: str = "float32") -> Tuple[torch.device, str]:
    """Resolve a requested device string into ``(torch.device, runtime_dtype)``.

    Accepts ``"auto"``, ``"cpu"``, ``"mps"``, ``"cuda"``, or ``"mlx"``. Selecting
    ``"mlx"`` activates the native Apple Silicon MLX backend (FP32 on Metal GPU,
    FP64 on MLX CPU) while keeping PyTorch host tensors on unified CPU memory.
    """
    requested = str(name or "auto").strip().lower()
    if requested == "auto":
        requested = _default_device_name()
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if requested == "mps" and not _mps_is_available():
        raise ValueError("MPS was requested but is not available")
    if requested == "mlx":
        # Native Apple-MLX engine.  Torch tensors stay on the CPU (unified
        # memory); float32 runs on the Apple GPU, float64 on the MLX CPU stream.
        set_compute_engine("mlx")
        return torch.device("cpu"), str(dtype).lower()
    if requested not in ("cpu", "mps", "cuda"):
        raise ValueError("device must be one of: auto, cpu, mps, cuda, mlx")
    runtime_dtype = str(dtype).lower()
    if requested == "mps" and runtime_dtype == "float64":
        runtime_dtype = "float32"
    set_compute_engine("torch")
    return torch.device(requested), runtime_dtype


def _available_cpu_threads() -> int:
    """Return the CPU concurrency available to this process."""
    try:
        affinity = getattr(os, "sched_getaffinity", None)
        if callable(affinity):
            allowed = len(affinity(0))
            if allowed > 0:
                return int(allowed)
    except (OSError, TypeError, ValueError):
        pass
    return max(1, int(os.cpu_count() or 1))


def _parse_cpu_threads(value: Any) -> Any:
    """Normalize a CPU-thread request to ``"auto"`` or a positive integer."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        text = value.strip().lower()
        if not text or text == "auto":
            return "auto"
        try:
            value = int(text)
        except ValueError as exc:
            raise ValueError(
                f"cpu_threads must be 'auto' or a positive integer, got {value!r}"
            ) from exc
    if isinstance(value, bool):
        raise ValueError("cpu_threads must be 'auto' or a positive integer")
    try:
        threads = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cpu_threads must be 'auto' or a positive integer, got {value!r}"
        ) from exc
    if threads < 1:
        raise ValueError(f"cpu_threads must be at least 1, got {threads}")
    return threads


def _resolve_cpu_thread_policy(requested: Any, device: torch.device) -> Dict[str, Any]:
    """Resolve CPU threading without mutating the process-wide PyTorch runtime."""
    normalized = _parse_cpu_threads(requested)
    available = _available_cpu_threads()
    source = "user"
    if normalized == "auto":
        environment_override = os.environ.get("E3MU_NUM_THREADS", "").strip()
        if environment_override:
            effective = int(_parse_cpu_threads(environment_override))
            source = "E3MU_NUM_THREADS"
        elif device.type == "cpu":
            effective = available
            source = "auto-cpu-all"
        else:
            # Accelerator execution needs only a bounded CPU helper pool. Four
            # threads overlap small fallbacks and preparation without competing
            # heavily with MPS/CUDA driver work.
            effective = min(4, available)
            source = f"auto-{device.type}-helper"
    else:
        effective = min(int(normalized), available)
        if int(normalized) > available:
            source = "user-clamped-to-available"
    return {
        "requested": normalized,
        "effective": max(1, int(effective)),
        "available": int(available),
        "source": source,
        "inherited_omp": os.environ.get("OMP_NUM_THREADS"),
    }


def _configure_torch_cpu_threads(requested: Any, device: torch.device) -> Dict[str, Any]:
    """Apply the process-wide PyTorch intra-op thread policy.

    PyTorch reads ``OMP_NUM_THREADS`` during import. Some macOS/Conda launch
    environments set it to one, so relying on the inherited value can silently
    serialize CPU training. An explicit ``torch.set_num_threads`` call remains
    effective after import and behaves consistently on macOS, Linux, and Windows.
    """
    policy = _resolve_cpu_thread_policy(requested, device)
    torch.set_num_threads(int(policy["effective"]))
    return {
        **policy,
        "effective": int(torch.get_num_threads()),
        "interop": int(torch.get_num_interop_threads()),
    }


def parse_vector3(v: Any, *, name: str = "vector") -> np.ndarray:
    """Parse a 3-vector from a variety of Python/string representations.

    Handles list/tuple/ndarray of length 3, or a string that can be a
    Python literal (e.g. "[1, 2, 3]") or whitespace/comma-separated floats.

    Args:
        v:    Input to parse — list, tuple, ndarray, or str.
        name: Descriptive name used in error messages.

    Returns:
        float64 ndarray of shape (3,).

    Raises:
        ValueError: If the input cannot be interpreted as a 3-vector.
    """
    if v is None:
        raise ValueError(f"{name} is None")
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3:
        return np.asarray(v, dtype=float)
    if isinstance(v, str):
        s = v.strip()
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)) and len(obj) == 3:
                return np.asarray(obj, dtype=float)
        except Exception:
            pass
        parts = s.replace(",", " ").split()
        if len(parts) == 3:
            return np.asarray([float(x) for x in parts], dtype=float)
    raise ValueError(f"Could not parse {name} as 3-vector from: {v!r}")


def parse_matrix3x3(v: Any, *, name: str = "matrix") -> np.ndarray:
    """Parse a 3x3 matrix from array, nested list, flat list, or string.

    Accepts:
        - ndarray of shape (3, 3) or size 9.
        - List/tuple of 3 rows (each length 3) or flat length-9 sequence.
        - String containing a Python literal or 9 whitespace/comma-separated floats.

    Args:
        v:    Input to parse.
        name: Descriptive name for error messages.

    Returns:
        float64 ndarray of shape (3, 3).

    Raises:
        ValueError: If the input cannot be reshaped to (3, 3).
    """
    if v is None:
        raise ValueError(f"{name} is None")
    if isinstance(v, np.ndarray):
        arr = np.asarray(v, dtype=float)
        if arr.shape == (3, 3):
            return arr
        if arr.size == 9:
            return arr.reshape(3, 3)
    if isinstance(v, (list, tuple)):
        if len(v) == 3 and all(isinstance(r, (list, tuple, np.ndarray)) and len(r) == 3 for r in v):
            return np.asarray(v, dtype=float)
        if len(v) == 9:
            return np.asarray(v, dtype=float).reshape(3, 3)
    if isinstance(v, str):
        s = v.strip()
        try:
            obj = ast.literal_eval(s)
            return parse_matrix3x3(obj, name=name)
        except Exception:
            pass
        parts = s.replace(",", " ").split()
        if len(parts) == 9:
            return np.asarray([float(x) for x in parts], dtype=float).reshape(3, 3)
    raise ValueError(f"Could not parse {name} as 3x3 from: {v!r}")


def parse_square_matrix(v: Any, *, name: str = "matrix") -> np.ndarray:
    """Parse a finite real square matrix with dimension inferred from the value."""
    if v is None:
        raise ValueError(f"{name} is None")
    value = v
    if isinstance(value, str):
        text = value.strip()
        try:
            value = ast.literal_eval(text)
        except Exception:
            value = [float(item) for item in text.replace(",", " ").split()]
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse {name} as a numerical matrix") from exc
    if array.ndim == 1:
        dimension = int(round(math.sqrt(int(array.size))))
        if dimension <= 0 or dimension * dimension != int(array.size):
            raise ValueError(
                f"{name} has {array.size} values, which is not a square matrix"
            )
        array = array.reshape(dimension, dimension)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] <= 0:
        raise ValueError(f"{name} must be a non-empty square matrix, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.asarray(array, dtype=np.float64)


def _parse_pbc(v: Any) -> Tuple[bool, bool, bool]:
    """Parse periodic boundary condition flags into a 3-bool tuple.

    Accepts string triplets (e.g. "T F T"), bool/int lists, or numpy arrays.
    Returns (False, False, False) for any unrecognised input.

    Args:
        v: Representation of PBC flags.

    Returns:
        Tuple of three booleans (pbc_x, pbc_y, pbc_z).
    """
    if v is None:
        return (False, False, False)
    if isinstance(v, str):
        parts = v.strip().replace(",", " ").split()
        if len(parts) == 3:
            out = []
            for p in parts:
                p = p.strip()
                if p in ("1", "True", "true", "T", "t", "Y", "y", "yes", "on"):
                    out.append(True)
                else:
                    out.append(False)
            return (bool(out[0]), bool(out[1]), bool(out[2]))
        return (False, False, False)
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3:
        return (bool(v[0]), bool(v[1]), bool(v[2]))
    return (False, False, False)


def _open_text(path: str):
    """Open a plain-text or gzip-compressed text file for reading.

    Args:
        path: Filesystem path.  Files ending in '.gz' are decompressed on the fly.

    Returns:
        A text-mode file object.
    """
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _parse_properties_spec(spec: str) -> List[Tuple[str, str, int]]:
    """Parse an extXYZ ``Properties`` header string into (name, type, count) triples.

    The extXYZ format encodes per-atom column layout as colon-separated triples, e.g.:
        "species:S:1:pos:R:3:forces:R:3"

    Args:
        spec: Raw Properties string from the comment line of an extXYZ frame.

    Returns:
        List of (column_name, dtype_char, width) triples.

    Raises:
        ValueError: If the spec cannot be split into complete triples.
    """
    parts = str(spec or "").strip().split(":")
    if not parts or len(parts) % 3 != 0:
        raise ValueError(f"Invalid Properties spec (expected triples): {spec!r}")
    out: List[Tuple[str, str, int]] = []
    for i in range(0, len(parts), 3):
        name = parts[i]
        typ = parts[i + 1]
        out.append((name, typ, int(parts[i + 2])))
    return out
