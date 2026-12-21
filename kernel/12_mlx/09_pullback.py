

# --------------------------------------------------------------------------
# MLX engine: training bridge.
# --------------------------------------------------------------------------
class _MLXBridgeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, call, *params):
        ctx.set_materialize_grads(False)
        ctx.call = call
        outputs = call.forward_tensors()
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        if ctx.call is None:
            raise RuntimeError("MLX tape released. Set retain_graph=True on the earlier backward call.")
        grads = ctx.call.backward_tensors(grad_outputs)
        # Keep a retained tape valid for multiple observable VJPs. The
        # optional PyTorch query only enables eager release. Older engines
        # collect the call with its autograd node.
        keep = getattr(getattr(torch._C, "_autograd", None), "_get_current_graph_task_keep_graph", None)
        if keep is not None and not keep():
            ctx.call = None
        return (None,) + tuple(grads)


class _MLXTrainingCall:
    def __init__(self, engine: "MLXEngine", evaluation: _MLXEvaluation, names: List[str], params: List[torch.Tensor],
                        const: Dict[str, mx.array], torch_dtype, device):
        self.engine = engine
        self.evaluation = evaluation
        self.param_names = names
        self.params = params
        # Immutable MLX array references, no buffer copies. A second forward
        # may synchronize a different set of weights before this adjoint.
        self.trainable = [engine.weights[name] for name in names]
        self.const = const
        self.torch_dtype = torch_dtype
        self.device = device
        self.output_names: List[str] = []
        self.forward_values: Dict[str, mx.array] = dict()
        self.frozen: Dict[str, Dict[str, Any]] = dict()

    def _P(self, values: Sequence[mx.array]) -> Dict[str, mx.array]:
        P = dict(self.const)
        P.update(zip(self.param_names, values))
        return P

    def _trainable_values(self) -> List[mx.array]:
        return self.trainable

    def forward_tensors(self) -> List[torch.Tensor]:
        values = self._trainable_values()
        ipa_job = self.evaluation.X.extras.get("ipa_job")
        if ipa_job is not None:
            ipa_job["tape"] = {}
        if self.evaluation.X.extras.get("band_spectral", False):
            self.evaluation.X.extras["band_trace_tape"] = {}
        self.epc_tape = _EPCShiftTape() if "epc_layout" in self.evaluation.X.extras else None
        # A single base job needs no intermediate host barrier before
        # contracting the EPC observables. Keep eager release for all
        # nested/independent jobs and graphs with a large output tape.
        rows = self.evaluation.X.extras.get("epc_layout")
        stream = (rows and len(rows) == 1 and rows[0].compact and len(rows[0].q) <= 8
                  and len(rows[0].triples) < 65536 and self.evaluation.jobs() == ["base"])
        if self.epc_tape is not None:
            self.epc_tape.pipeline = bool(stream and hasattr(mx, "async_eval") and mx.default_device() == mx.gpu)
        result = self.evaluation.compute(self._P(values), eager=not stream, epc_tape=self.epc_tape)
        flat = self.engine._flatten(self.evaluation, result)
        names = [name for name, value in flat.items() if name not in _MLX_CONSTANT_OUTPUTS
                 and name not in _EPC_FACTORS and value is not None]
        arrays = [flat[name] for name in names]
        mx.eval(arrays)
        self.output_names = names
        self.forward_values = dict(flat)
        self.frozen = self.evaluation.last_raw
        return [_mlx_to_torch(a, self.torch_dtype, self.device) for a in arrays]

    def backward_tensors(self, grad_outputs) -> List[Optional[torch.Tensor]]:
        selected = [i for i, g in enumerate(grad_outputs) if g is not None]
        if not selected:
            return [None] * len(self.params)
        evaluation = self.evaluation
        X = evaluation.X
        dtype = X.dtype
        with self.engine._device_scope(dtype):
            cotangent = {self.output_names[i]: _mlx_to_mx(grad_outputs[i], dtype) for i in selected}
        frozen = self.frozen
        keys = [key for key in (*_EPC_OUTPUTS, *_EPC_AUX) if key in cotangent]
        total: Optional[List[mx.array]] = None
        if keys:
            # Pull back all EPC outputs ONCE. In particular three independent
            # Born-charge rows must not trigger three new k+q eigensolves.
            rows = X.extras["epc_layout"]
            names = list(_EPC_FACTORS)
            if not all(name.startswith("socket_modules.epc_socket.") for name in self.param_names):
                # Externally supplied DFPT tensors are constants. Do not
                # replay an optical head or a Born Jacobian for its zero
                # cotangent. Any separate supervised cotangents survive.
                polar = [r for r in rows if not r.short_only]
                if any(r.born_input is None for r in polar) or "born_neutral" in keys:
                    names.append("bec")
                if any(r.screening is None for r in polar):
                    names.append("static_polarizability_reduced")
                if any(r.metal is None for r in polar):
                    names.append("zero_gap_prob")
                if rows[0].requested != ("phonon_freq_mev",):
                    names.extend(("H_realspace", "eigenvalues_k", "eigenvectors_k"))
                    if any(not r.band.orthogonal for r in rows):
                        names.extend(("S_realspace", "S_k"))
                    if any(k in keys for k in ("electron_linewidth", "eliashberg_lambda", "eliashberg_weights")):
                        names.extend(("vbm_ev", "cbm_ev"))
            names = [k for k in names if k in self.forward_values]
            dynamic = [(r, i) for r in rows if r.phonon_engine is not None for i in range(len(r.q))]
            reached = set()
            def coupling(*inputs):
                inputs = [_mlx_track_leaf(x, i, reached) for i, x in enumerate(inputs)]
                x = dict(self.forward_values)
                x.update(zip(names, inputs))
                matrices = iter(inputs[len(names):])
                layout = [replace(r, dynamical=[next(matrices) for _ in r.q])
                          if r.phonon_engine is not None else r for r in rows]
                out = _epc_observables(x, x["bec"], X.pos, layout, mx,
                                       target=frozen["base"].get("~epc_target"), tape=self.epc_tape, replay=True)
                return [out[k] for k in keys]
            with self.engine._device_scope(dtype):
                primals = [self.forward_values[k] for k in names]
                primals.extend(_mlx_from_double(r.dynamical[i], dtype) for r, i in dynamic)
                _, derivatives = mx.vjp(coupling, primals, [cotangent.pop(k) for k in keys])
                if not dynamic and self.epc_tape is not None and self.epc_tape.pipeline:
                    mx.async_eval(derivatives)
                else:
                    mx.eval(derivatives)
                for i, (name, adjoint) in enumerate(zip(names, derivatives)):
                    if i in reached:
                        cotangent[name] = cotangent.get(name, 0.) + adjoint
            active_rows = {id(r) for j, (r, i) in enumerate(dynamic, len(names)) if j in reached}
            if active_rows:
                partial = {}
                with MLXEngine._Scope(mx.cpu):
                    bars = {(id(r), i): b for (r, i), b in zip(dynamic, derivatives[len(names):])}
                    for (r, i), bar in zip(dynamic, derivatives[len(names):]):
                        if id(r) not in active_rows:
                            continue
                        points = r.q[i]
                        if (r.phonon_engine.local.phonon_group is not None or
                                _phonon_jet_tile(r.phonon_engine, r.q, adjoint=True)):
                            if i:
                                continue
                            points = r.q
                            bar = mx.stack([bars[id(r), j] for j in range(len(r.q))])
                        vjp = _mlx_phonon_adjoint(r.phonon_engine, points, r.masses,
                                                   bar.astype(mx.float64), self.param_names)
                        for key, value in vjp.items():
                            partial[key] = partial.get(key, 0.)+value
                        mx.eval(list(partial.values()))
                    partial = {key: value.astype(dtype) for key, value in partial.items()}
                with self.engine._device_scope(dtype):
                    total = [partial.get(name) for name in self.param_names]
        if "band_trace_tape" in X.extras:
            X = replace(X, extras={**X.extras, "band_trace_replay": True})
        if "band_route" in X.extras or "ipa_job" in X.extras:
            X=replace(X,extras={**X.extras,"optical_vjp":True})
        if "eigenvectors_k" in self.forward_values:
            values_only = "eigenvectors_k" not in cotangent and "band_edge_projection" not in cotangent
            frame = self.forward_values["eigenvalues_k"], self.forward_values["eigenvectors_k"], values_only
            X = replace(X, extras={**X.extras, "band_replay": frame})
        subset = None
        # One outer grad per job: d/dθ F(raw_1(θ), ..., raw_k(θ)) is the sum of
        # the per-job partials with every other job frozen at its forward value.
        for job, raw_job in frozen.items():
            names = [n for n in _MLXEvaluation.job_outputs(raw_job) if n in cotangent]
            if (evaluation.spec.ionic_closure=="exact_delta" and "ionic_layout" in X.extras
                    and any(k.startswith(("~ionic_", "~bec", "~local_charge_bec_")) or k=="_out" for k in raw_job)):
                names.extend(k for k in ("ionic_physical_reduced","ionic_polarizability_reduced",
                                       "relaxed_polarizability_reduced") if k in cotangent and k not in names)
            if (evaluation.spec.static_em_closure_mode != "legacy" and evaluation.spec.optical_sockets
                    and any(k.startswith("~alpha") for k in raw_job)):
                names.extend(k for k in _FIELD_CLOSURE_OUTPUTS if k in cotangent and k not in names)
            if not names:
                continue

            partial_eval = evaluation
            if (job == "base" and evaluation.spec.optical_sockets
                    and set(names).issubset(_BAND_OUTPUTS+_EPC_FACTORS)):
                # The projection is only a teacher for optics. There is
                # no reverse dependency of H or dH on an optical readout.
                partial_eval = copy.copy(evaluation)
                partial_eval.spec = replace(evaluation.spec, optical_sockets=())

            # For an exclusively electronic cotangent, exclude unreachable
            # heads from the VJP. Returning None rather than dense zeros also
            # keeps AdamW from decaying unsupervised optical or elastic heads.
            values = self._trainable_values()
            if (len(frozen) == 1 and total is None and job == "base"
                    and not (evaluation.spec.enable_film and evaluation.spec.coupling_iterations > 1)
                    and set(names).issubset(_BAND_OUTPUTS+_EPC_FACTORS)):
                prefixes = (evaluation.spec.ground.prefix+".", "edge_readout.",
                            "socket_modules.band_hamiltonian.", "socket_modules.epc_socket.", "spin_layer.")
                subset = [i for i, name in enumerate(self.param_names) if name.startswith(prefixes)]
                if not subset:
                    return [None]*len(self.params)
                values = [values[i] for i in subset]

            def objective(leaves, job=job, names=names):
                raw = dict(frozen)
                if subset is None:
                    params = self._P(leaves)
                else:
                    params = self._P(self.trainable)
                    params.update((self.param_names[i], v) for i, v in zip(subset, leaves))
                raw[job] = partial_eval.run_job(job, params, X)
                flat = self.engine._flatten(evaluation, evaluation.finalize(raw, X, epc=False))
                acc = None
                for name in names:
                    term = mx.sum(flat[name] * cotangent[name])
                    acc = term if acc is None else acc + term
                return acc

            with self.engine._device_scope(dtype):
                grads = _mlx_optional_grad(objective, values)
                total = _mlx_sum_partials(total, grads)
                mx.eval([x for x in total if x is not None])
            self.engine.stats["backward_jobs"] = self.engine.stats.get("backward_jobs", 0) + 1
        if total is None:
            return [None] * len(self.params)
        out: List[Optional[torch.Tensor]] = [None]*len(self.params)
        for i, grad in zip(range(len(self.params)) if subset is None else subset, total):
            if grad is None:
                continue
            tensor = self.params[i]
            out[i] = _mlx_to_torch(grad, tensor.dtype, tensor.device)
        self.engine.stats["backward_calls"] += 1
        return out


# --------------------------------------------------------------------------
# MLX engine: engine.
# --------------------------------------------------------------------------
def _mlx_unbound_engine() -> None:
    return None


class _MLXFrontend:
    """Attribute view of this file's globals: the Torch helpers the engine reuses.

    ``sys.modules[type(model).__module__]`` is not this file when it runs under
    a launcher such as cProfile or runpy (``__main__`` is the launcher there),
    whereas ``globals()`` always is.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(name) from None
