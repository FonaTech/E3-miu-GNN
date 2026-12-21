

@dataclass
class AutoSearchConfig:
    """Configuration for sensitivity-aware automatic hyperparameter research.

    ``n_trials`` is deliberately the budget for the *grouped refinement* phase.
    Auto Research always precedes it with deterministic one-factor experiments
    for every active parameter and, when a candidate improves the baseline,
    with a paired independent confirmation.  This keeps a high-dimensional
    mixed-physics search from treating a sparse Gaussian-process fit as evidence
    for the effect of any individual setting.
    """
    level: int = 0          # 0=off; 1=loss weights; 2=all HP; 3=HP+JFT; 4=HP+JFT+Arch
    n_trials: int = 20      # grouped local-refinement trials (excluding baseline/screening)
    trial_epochs: int = 10  # short epoch budget per trial
    seed: int = 42
    subset_fraction: float = 0.01  # fraction of each dataset used per trial (default 1%)
    excluded_params: Tuple[str, ...] = ()  # data-incompatible GUI dimensions
    # The GUI treats Architecture Switches as a deliberate model choice. Search
    # tunes only parameters that remain meaningful inside that fixed topology.
    lock_selected_architecture: bool = True
    search_space_overrides: Dict[str, tuple] = field(default_factory=dict)
    # ``None`` selects the dimensions implied by ``level``. A tuple is an exact,
    # user-editable selection and may add or remove any compatible dimension.
    search_params: Optional[Tuple[str, ...]] = None
    # Two anchors are sufficient to estimate a directional one-factor effect for
    # continuous variables while keeping the automatic screen practical. Choice,
    # boolean, and integer domains remain exhaustively screened when small.
    sensitivity_points: int = 2
    budget_screening: bool = True
    # Limit the dimensionality passed to the local surrogate within one physical
    # group. It is a guard against returning to the original all-parameter BO.
    max_group_dimensions: int = 4
    # Require a useful average gain and a positive direction in both comparisons.
    min_relative_effect: float = 0.0005
    # Confirmation uses a second deterministic subset/initialization and a
    # modestly longer short-run budget. Both baseline and candidate are rerun.
    confirmation_epoch_multiplier: float = 1.5
    confirmation_seed_offset: int = 104_729
    # Energy and forces that are already active in the baseline are protected
    # by default. Explicit ``required_targets`` may extend or replace that set.
    protect_active_core_targets: bool = True
    required_targets: Tuple[str, ...] = ()
    # A candidate is invalid when any required target regresses beyond this
    # fraction at its selected epoch. This prevents an optional response metric
    # from purchasing a materially worse interatomic potential.
    max_required_target_regression: float = 0.10
    # Auto Research calibrates each target against the baseline history and
    # freezes those scales for every candidate. Coverage guards prevent a trial
    # from winning by dropping difficult validation labels.
    calibrate_validation_scales: bool = True
    min_validation_observations: int = 2
    min_validation_coverage_fraction: float = 0.95
    # Compare a fixed final epoch window for all models in a paired experiment.
    score_smoothing_window: int = 3
    # Legacy fields remain loadable so older configuration files do not break.
    # They no longer reject a trial: epoch-to-epoch RSS growth is diagnostic
    # only because allocator warm-up, HDF5 metadata, and graph caches can remain
    # resident without indicating a leak.
    reject_memory_leaking_trials: bool = False
    max_trial_memory_growth_mib: float = 1024.0
    # Hard stops are based on actual system/accelerator pressure, never on an
    # RSS delta. Epoch checks must remain pressured for consecutive observations
    # to reject a trial; a pressured post-cleanup boundary is already considered
    # reliable because GC and the accelerator cache have just been released.
    hard_stop_on_memory_pressure: bool = True
    memory_min_available_fraction: float = 0.08
    memory_max_process_fraction: float = 0.80
    memory_max_accelerator_fraction: float = 0.90
    memory_pressure_consecutive_checks: int = 2
    # Cleaned trial boundaries are assessed separately. Three consecutive
    # retained increases produce a report warning only; they never stop search.
    cross_trial_leak_window: int = 3
    cross_trial_rss_growth_mib: float = 256.0
    cross_trial_accelerator_growth_mib: float = 64.0
    # Optional GUI-provided metadata used only for a transparent search-subset
    # confidence preflight.
    dataset_capability: Dict[str, Any] = field(default_factory=dict)
    # Auto Research is a model-selection workflow, not a smoke test. When GUI
    # metadata shows that the requested fraction cannot cover the chemistry and
    # required labels, raise it transparently before any baseline training.
    auto_raise_low_confidence_subset: bool = True


_AUTOSEARCH_SAMPLERS = {
    "uniform", "log_uniform", "zero_log_uniform", "randint", "choice", "bool"
}


def normalize_search_space_spec(name: str, spec: Sequence[Any]) -> tuple:
    """Validate and canonicalize one editable Auto Research sampler."""
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Sequence) or not spec:
        raise ValueError(f"Search space for {name!r} must be a non-empty sequence")
    kind = str(spec[0]).strip().lower()
    if kind not in _AUTOSEARCH_SAMPLERS:
        raise ValueError(
            f"Unsupported sampler {kind!r} for {name!r}; expected one of "
            f"{sorted(_AUTOSEARCH_SAMPLERS)}"
        )
    if kind == "bool":
        if len(spec) != 1:
            raise ValueError(f"Boolean search space for {name!r} takes no domain")
        return (kind,)
    if kind == "choice":
        if len(spec) != 2 or isinstance(spec[1], (str, bytes)):
            raise ValueError(f"Choice search space for {name!r} requires a value list")
        values = list(spec[1])
        if not values:
            raise ValueError(f"Choice search space for {name!r} cannot be empty")
        if len({json.dumps(value, sort_keys=True) for value in values}) != len(values):
            raise ValueError(f"Choice search space for {name!r} contains duplicates")
        return (kind, values)
    if len(spec) < 3:
        raise ValueError(f"Sampler {kind!r} for {name!r} requires lower and upper bounds")
    if kind == "randint":
        lower, upper = int(spec[1]), int(spec[2])
        if lower > upper:
            raise ValueError(f"Integer search bounds for {name!r} must satisfy lower <= upper")
        return (kind, lower, upper)
    lower, upper = float(spec[1]), float(spec[2])
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError(f"Search bounds for {name!r} must be finite with lower < upper")
    if kind in {"log_uniform", "zero_log_uniform"} and lower <= 0.0:
        raise ValueError(f"Log search lower bound for {name!r} must be greater than zero")
    if kind == "zero_log_uniform":
        probability = float(spec[3]) if len(spec) > 3 else 0.2
        if not math.isfinite(probability) or not 0.0 < probability < 1.0:
            raise ValueError(
                f"Zero probability for {name!r} must be strictly between zero and one"
            )
        return (kind, lower, upper, probability)
    return (kind, lower, upper)


def search_space_spec_to_editor(spec: Sequence[Any]) -> Tuple[str, str]:
    """Return sampler name and JSON domain for the Qt range editor."""
    normalized = normalize_search_space_spec("parameter", spec)
    kind = str(normalized[0])
    if kind == "bool":
        domain: Any = []
    elif kind == "choice":
        domain = list(normalized[1])
    else:
        domain = list(normalized[1:])
    return kind, json.dumps(domain, ensure_ascii=True)


def search_space_spec_from_editor(name: str, kind: str, domain_text: str) -> tuple:
    """Parse the JSON domain entered in the Qt Auto Research editor."""
    sampler = str(kind).strip().lower()
    try:
        domain = json.loads(str(domain_text).strip() or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Search domain for {name!r} must be valid JSON: {exc.msg}") from exc
    if not isinstance(domain, list):
        raise ValueError(f"Search domain for {name!r} must be a JSON list")
    if sampler == "choice":
        raw: tuple = (sampler, domain)
    else:
        raw = (sampler, *domain)
    return normalize_search_space_spec(name, raw)


def _auto_emit(pq: Callable, trial: int, n_trials: int,
               best_loss: float, trial_loss: float,
               best_params: Dict[str, Any], trial_params: Dict[str, Any],
               improved: bool, *, phase: str = "refinement",
               source: str = "", changed_params: Sequence[str] = (),
               group: str = "", sensitivity: Optional[Dict[str, Any]] = None,
               confirmation: Optional[Dict[str, Any]] = None) -> None:
    """Push an auto_search progress event to the GUI queue."""
    try:
        pq({
            "type": "auto_search",
            "trial": trial,
            "n_trials": n_trials,
            "best_loss": best_loss,
            "trial_loss": trial_loss,
            "params": dict(best_params),
            "trial_params": dict(trial_params),
            "improved": improved,
            "phase": str(phase),
            "source": str(source),
            "changed_params": tuple(str(name) for name in changed_params),
            "group": str(group),
        })
        if sensitivity is not None:
            pq({
                "type": "auto_search_sensitivity",
                "trial": trial,
                "n_trials": n_trials,
                "phase": str(phase),
                "sensitivity": dict(sensitivity),
            })
        if confirmation is not None:
            pq({
                "type": "auto_search_confirmation",
                "trial": trial,
                "n_trials": n_trials,
                "confirmation": dict(confirmation),
            })
    except Exception:
        pass


class _TinyTorchGP:
    """Small pure-PyTorch Gaussian-process regressor.

    Keeping the whole implementation inside PyTorch avoids external BLAS /
    OpenMP interactions that can occasionally deadlock on macOS.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float64)
        self.y_mu = float(np.mean(y))
        self.y_std = float(np.std(y)) + 1e-6
        self.y = torch.tensor((y - self.y_mu) / self.y_std, dtype=self.X.dtype)
        self.log_ls = torch.nn.Parameter(torch.zeros(self.X.shape[1], dtype=self.X.dtype))
        self.log_noise = torch.nn.Parameter(torch.tensor(-4.0, dtype=self.X.dtype))
        opt = torch.optim.Adam([self.log_ls, self.log_noise], lr=0.1)
        eye = torch.eye(self.X.shape[0], dtype=self.X.dtype)
        for _ in range(60):
            opt.zero_grad()
            L, _ = self._factor(eye)
            alpha = torch.cholesky_solve(self.y[:, None], L)[:, 0]
            loss = .5 * torch.dot(self.y, alpha) + torch.log(torch.diag(L)).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.L, self.X_scaled = self._factor(eye)
            self.alpha = torch.cholesky_solve(self.y[:, None], self.L)
            self.lengthscale = self.log_ls.clamp(-7, 5).exp() + 1e-3

    def _factor(self, eye):
        scaled = self.X / (self.log_ls.clamp(-7, 5).exp() + 1e-3)
        dist2 = (scaled[:, None, :] - scaled[None, :, :]).square().sum(dim=-1)
        L = torch.linalg.cholesky((-0.5 * dist2).exp() + (self.log_noise.clamp(-12, 3).exp() + 1e-8) * eye)
        return L, scaled

    def predict(self, points: torch.Tensor):
        scaled = points / self.lengthscale
        dist2 = (scaled[:, None, :] - self.X_scaled[None, :, :]).square().sum(dim=-1)
        cross = (-.5 * dist2).exp()
        mean = (cross @ self.alpha)[:, 0] * self.y_std + self.y_mu
        projected = torch.linalg.solve_triangular(self.L, cross.T, upper=False)
        spread = (1. - projected.square().sum(dim=0)).clamp_min(1e-10).sqrt() * self.y_std
        return mean, spread


class _BayesianCore:
    """Bayesian helper used to guide later AutoSearch trials."""
    def __init__(self, param_names: List[str], search_space: Dict[str, tuple]) -> None:
        self._names = param_names
        self._space = search_space
        self._X: List[np.ndarray] = []
        self._y: List[float]      = []
        self._gp = None
        self.last_lbfgsb_attempts = 0

    def _encode(self, params: Dict[str, Any]) -> np.ndarray:
        vec = np.empty(len(self._names), dtype=np.float64)
        for i, name in enumerate(self._names):
            v, spec = params[name], self._space[name]
            kind = spec[0]
            if kind == "zero_log_uniform":
                lo, hi, zero_probability = spec[1], spec[2], spec[3]
                if float(v) == 0.0:
                    vec[i] = 0.0
                else:
                    v_clamped = float(np.clip(float(v), lo, hi))
                    log_position = (
                        (np.log(v_clamped) - np.log(lo))
                        / (np.log(hi) - np.log(lo))
                    )
                    # Reserve a continuous prefix for the zero atom so the GP
                    # can distinguish disabling a target from a small weight.
                    vec[i] = float(zero_probability) + (
                        1.0 - float(zero_probability)
                    ) * log_position
            elif kind == "log_uniform":
                lo, hi = spec[1], spec[2]
                v_clamped = float(np.clip(float(v), lo, hi))
                vec[i] = (np.log(v_clamped) - np.log(lo)) / (np.log(hi) - np.log(lo))
            elif kind == "uniform":
                lo, hi = spec[1], spec[2]
                vec[i] = (float(v) - lo) / (hi - lo)
            elif kind == "choice":
                opts = spec[1]
                idx  = opts.index(v) if v in opts else 0
                vec[i] = idx / max(1, len(opts) - 1)
            elif kind == "randint":
                lo, hi = int(spec[1]), int(spec[2])
                vec[i] = (int(v) - lo) / max(1, hi - lo)
            elif kind == "bool":
                vec[i] = 1.0 if v else 0.0
            else:
                vec[i] = 0.5
        return np.clip(vec, 0.0, 1.0)

    def _decode(self, vec: np.ndarray) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for i, name in enumerate(self._names):
            x    = float(np.clip(vec[i], 0.0, 1.0))
            spec = self._space[name]
            kind = spec[0]
            if kind == "zero_log_uniform":
                lo, hi, zero_probability = spec[1], spec[2], spec[3]
                if x < float(zero_probability):
                    params[name] = 0.0
                else:
                    scaled = (x - float(zero_probability)) / (
                        1.0 - float(zero_probability)
                    )
                    params[name] = float(
                        np.exp(
                            scaled * (np.log(hi) - np.log(lo)) + np.log(lo)
                        )
                    )
            elif kind == "log_uniform":
                lo, hi = spec[1], spec[2]
                params[name] = float(np.exp(x * (np.log(hi) - np.log(lo)) + np.log(lo)))
            elif kind == "uniform":
                lo, hi = spec[1], spec[2]
                params[name] = float(x * (hi - lo) + lo)
            elif kind == "choice":
                opts = spec[1]
                idx  = max(0, min(len(opts) - 1, int(round(x * (len(opts) - 1)))))
                params[name] = opts[idx]
            elif kind == "randint":
                lo, hi = int(spec[1]), int(spec[2])
                params[name] = max(lo, min(hi, int(round(x * (hi - lo) + lo))))
            elif kind == "bool":
                params[name] = bool(round(x))
        return params

    def add_observation(self, params: Dict[str, Any], fmae: float) -> None:
        encoded = self._encode(params)
        if math.isfinite(fmae) and not any(np.allclose(encoded, prior, rtol=1e-10, atol=1e-12) for prior in self._X):
            self._X.append(encoded)
            self._y.append(float(fmae))
            self._gp = None

    @property
    def ready(self) -> bool:
        return len(self._y) >= 3

    def design(self, rng, n_candidates):
        """Sample normalized space without scoring impossible categories."""
        discrete = []
        for name in self._names:
            spec = self._space[name]
            kind = spec[0]
            if kind == "choice":
                discrete.append(tuple(spec[1]))
            elif kind == "bool":
                discrete.append((False, True))
            elif kind == "randint" and spec[2] - spec[1] < n_candidates:
                discrete.append(tuple(range(spec[1], spec[2] + 1)))
            else:
                break
        if len(discrete) == len(self._names) and math.prod(map(len, discrete)) <= n_candidates:
            return [dict(zip(self._names, values)) for values in itertools.product(*discrete)]
        sequence = torch.quasirandom.SobolEngine(
            len(self._names), scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
        return [self._decode(row) for row in sequence.draw(n_candidates, dtype=torch.float64).numpy()]

    def suggest(self, rng, n_candidates=96, *, accepts=None, explore=False, min_score_span=0.):
        """Cover unexplored coordinates before polishing a supported acquisition."""
        self.last_lbfgsb_attempts = 0
        accepts = accepts or (lambda _params: True)
        candidates = [params for params in self.design(rng, n_candidates) if accepts(params)]
        if not candidates:
            return None, "space-filling"
        encoded = np.asarray([self._encode(params) for params in candidates])
        if explore or not self.ready or np.ptp(self._y) <= min_score_span:
            if self._X:
                delta = encoded[:, None] - np.asarray(self._X)[None]
                novelty = np.square(delta).sum(axis=2).min(axis=1)
                return candidates[int(novelty.argmax())], "space-filling"
            return candidates[0], "space-filling"
        try:
            if self._gp is None:
                with torch.enable_grad():
                    self._gp = _TinyTorchGP(np.asarray(self._X), np.asarray(self._y))

            def acquisition(points):
                mean, std = self._gp.predict(points)
                improvement = min(self._y) - mean - .002 * self._gp.y_std
                z = improvement / std
                return (improvement * torch.special.ndtr(z)
                        + std * (-.5 * z.square()).exp() / math.sqrt(2. * math.pi))

            with torch.no_grad():
                scores = acquisition(torch.as_tensor(encoded)).numpy()
            order = np.argsort(-scores, kind="stable")
            best = candidates[int(order[0])]
            value = float(scores[order[0]])
            source = "local-BO"
            continuous = np.asarray([i for i, name in enumerate(self._names)
                                     if self._space[name][0] in {"uniform", "log_uniform", "zero_log_uniform"}])
            if not len(continuous):
                return best, source
            try:
                from scipy.optimize import minimize
            except ImportError:
                return best, source
            starts = set()
            for location in order:
                x0 = encoded[int(location)].copy()
                # A zero atom is a discrete decision. Keep that decision and
                # every categorical/integer coordinate fixed during L-BFGS-B.
                axes = [int(i) for i in continuous if self._space[self._names[i]][0] != "zero_log_uniform"
                        or x0[i] > 0.]
                key = tuple(np.round(x0, 6))
                if not axes or key in starts:
                    continue
                starts.add(key)
                tensor = torch.as_tensor(x0)
                selector = torch.as_tensor(axes)
                bounds = [(float(self._space[self._names[i]][3]), 1.)
                          if self._space[self._names[i]][0] == "zero_log_uniform" else (0., 1.) for i in axes]

                def objective(raw):
                    with torch.enable_grad():
                        active = torch.tensor(raw, dtype=tensor.dtype, requires_grad=True)
                        point = tensor.scatter(0, selector, active)
                        loss = -acquisition(point[None])[0]
                        gradient, = torch.autograd.grad(loss, active)
                    return float(loss.detach()), gradient.detach().numpy()

                self.last_lbfgsb_attempts += 1
                try:
                    result = minimize(objective, x0[axes], method="L-BFGS-B", jac=True,
                                      bounds=bounds, options={"maxiter": 20})
                except (RuntimeError, ArithmeticError, ValueError):
                    continue
                if np.isfinite(result.fun) and -float(result.fun) > value:
                    x0[axes] = result.x
                    refined = self._decode(x0)
                    if accepts(refined):
                        best, value, source = refined, -float(result.fun), "local-BO+L-BFGS-B"
                if len(starts) == 3:
                    break
            return best, source
        except (RuntimeError, ArithmeticError, ValueError):
            self._gp = None
            return candidates[0], "space-filling"
