

class MLXEngine:
    """Native MLX execution of a bound Torch E3-miu-GNN model."""

    def __init__(self, model: torch.nn.Module):
        _mlx_require()
        self.backend = _MLXFrontend()
        self.spec = _mlx_spec_from_torch(model)
        self.model_class = type(model).__name__
        self.reference_energy_delta = weakref.WeakMethod(model.ground.reference_energy_delta)
        self._bound_model = weakref.ref(model)
        self._weight_keys: Dict[str, Tuple[Any, ...]] = dict()
        self.weights: Dict[str, mx.array] = dict()
        self._lock = threading.RLock()
        self.stats: Dict[str, Any] = dict(forward_calls=0, backward_calls=0, weight_uploads=0)
        names = [name for name, _ in model.named_buffers()]
        ground = self.spec.ground.prefix
        self.st_basis_name = next(
            (n for n in names if n.startswith(ground + ".layers.") and n.endswith(".st_basis")),
            "response.st_basis",
        )
        self.st3_basis_name = next(
            (n for n in names if n.startswith(ground + ".layers.") and n.endswith(".st3_basis")),
            None,
        )
        if not (self.spec.ground.use_l3 or self.spec.response.use_l3):
            self.st3_basis_name = None
        self.encoder_specs: Dict[str, Dict[str, Any]] = dict()
        self.encoder_training: Dict[str, bool] = dict()
        for core_name in ("ground.core",):
            encoder = model.get_submodule(core_name).element_encoder if hasattr(model.get_submodule(core_name), "element_encoder") else None
            if encoder is not None:
                self.encoder_specs[core_name + ".element_encoder"] = dict(
                    aug_prob=float(encoder.aug_prob), aug_noise_std=float(encoder.aug_noise_std),
                    aug_mix_max=float(encoder.aug_mix_max), n_feat=int(encoder.prop_matrix.shape[1]),
                )
        self.d4 = _MLXD4Bridge(model.d4, self.backend) if getattr(model, "d4", None) is not None else None
        self.fingerprint = mlx_model_fingerprint(model)
        _mlx_configure_memory()
        self.kernel_message = _mlx_kernel_self_check()
        self.matmul_error = _mlx_matmul_precision()
        if self.matmul_error > 1e-5 and os.environ.get("E3MU_MLX_TF32") is None:
            import warnings

            warnings.warn(
                "MLX float32 GPU matmuls run as TF32 in this process (relative error %.1e): another "
                "library used the GPU before the MLX engine was first loaded. Float32 results will not "
                "match Torch; export MLX_ENABLE_TF32=0 before starting Python." % self.matmul_error,
                RuntimeWarning,
            )

    # ----------------------------------------------------------------------
    # Copies: a copied or pickled model starts unbound and rebinds lazily.
    # ----------------------------------------------------------------------
    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_mlx_unbound_engine, ())

    # ----------------------------------------------------------------------
    # Weights.
    # ----------------------------------------------------------------------
    def sync_weights(self, model: torch.nn.Module, *, parameters=None) -> Dict[str, mx.array]:
        seen = set()
        if parameters is None:
            parameters = model.named_parameters()
        for name, tensor in itertools.chain(parameters, model.named_buffers()):
            seen.add(name)
            # Module._apply can swap .data while the Parameter keeps its
            # version. After double -> float -> double the allocator may
            # even return the previous address. A weak storage identity
            # detects that reuse without retaining an obsolete checkpoint.
            key = (tensor._version, tensor.data_ptr(), tensor.dtype, tuple(tensor.shape),
                   tensor.device, tensor.stride(), weakref.ref(tensor.untyped_storage()))
            if self._weight_keys.get(name) != key:
                self.weights[name] = _mlx_to_mx(tensor)
                self._weight_keys[name] = key
                self.stats["weight_uploads"] += 1
        for name in list(self.weights):
            if name not in seen:
                self.weights.pop(name, None)
                self._weight_keys.pop(name, None)
        for prefix in self.encoder_specs:
            self.encoder_training[prefix] = bool(model.get_submodule(prefix).training)
        return self.weights

    # ----------------------------------------------------------------------
    # Device policy.
    # ----------------------------------------------------------------------
    @staticmethod
    def device_for(dtype) -> Any:
        forced = str(os.environ.get("E3MU_MLX_DEVICE", "")).strip().lower()
        if dtype == mx.float64 or forced == "cpu" or not _mlx_caps().gpu_available:
            return mx.cpu
        return mx.gpu

    class _Scope:
        def __init__(self, device):
            self.device = device
            self.previous = None

        def __enter__(self):
            self.previous = mx.default_device()
            mx.set_default_device(self.device)
            return self

        def __exit__(self, *exc):
            mx.set_default_device(self.previous)
            return False

    def _device_scope(self, dtype):
        return MLXEngine._Scope(self.device_for(dtype))

    def fusion_enabled(self, dtype) -> int:
        """Minimum fused rows for shared-forward inference, 0 = off (E3MU_MLX_FUSED=auto|1|0).

        The vmapped VJP holds every row's backward at once.  Measured on an M5 Max
        (float32 GPU, 16 structures): 2 rows ran 44% slower, 5 and 8 rows 13% and
        18% faster, at 3-4x the peak memory.  ``auto`` therefore fuses >= 4 rows
        of float32 GPU work on machines with >= 64 GB; float64 (MLX CPU stream)
        and smaller machines keep the leaner job loop."""
        mode = str(os.environ.get("E3MU_MLX_FUSED", "auto")).strip().lower()
        if mode in ("0", "off", "false", "no"):
            return 0
        if mode in ("1", "on", "true", "yes"):
            return 2
        if dtype == mx.float32 and self.device_for(dtype) == mx.gpu and int(_mlx_caps().memory_bytes or 0) >= (64 << 30):
            return 4
        return 0

    # ----------------------------------------------------------------------
    # Options.
    # ----------------------------------------------------------------------
    def _options(self, model, kwargs: Dict[str, Any]):
        allowed = _MLX_MIXED_OPTIONS if self.spec.mixed else _MLX_DUAL_OPTIONS
        unknown = set(kwargs) - allowed
        if unknown:
            raise TypeError(f"forward() got an unexpected keyword argument {sorted(unknown)[0]!r}")
        opts = dict(
            training=None, compute_forces=True, compute_stress=False, compute_bec=False,
            compute_piezoelectric=False, compute_stress_components=False,
            compute_magnetoelastic=False, use_response_terms=True, retain_graph=False,
            use_response=None, use_domain_terms=None, use_polarization_terms=None,
            use_dispersion_terms=None, use_spin_terms=None, label_aware_coupling=False,
            compute_dipole=True, compute_polarizability=True, compute_effective_field=True,
        )
        opts.update(kwargs)
        if opts["training"] is None:
            opts["training"] = bool(model.training)
        if opts["use_response"] is not None:
            opts["use_response_terms"] = bool(opts["use_response"])
        return opts

    def _plan(self, opts: Dict[str, Any], X: _MLXGraphInputs):
        spec = self.spec
        response = bool(opts["use_response_terms"])
        training = bool(opts["training"])
        if not spec.mixed:
            req = _MLXRequest(training, bool(opts["compute_forces"]), bool(opts["compute_stress"]),
            bool(opts["compute_bec"]), bool(opts["compute_piezoelectric"]),
            bool(opts["compute_stress_components"]), False,
            bool(opts["compute_stress"] or opts["compute_piezoelectric"] or opts["compute_stress_components"]))
            flags = _MLXMixedFlags(response, False, False, False, False)
            return "dual", flags, req
        if not response:
            req = _MLXRequest(training, bool(opts["compute_forces"]), bool(opts["compute_stress"]), False, False,
            bool(opts["compute_stress_components"]), False,
            bool(opts["compute_stress"] or opts["compute_stress_components"]))
            flags = _MLXMixedFlags(False, False, False, False, False)
            return "mixed_base", flags, req
        use_domain = bool(spec.enable_qeq or spec.enable_pme)
        use_pol = bool(spec.enable_deq)
        use_disp = bool(spec.enable_d4)
        use_spin = bool(spec.enable_spin)
        if opts["use_domain_terms"] is not None:
            use_domain = use_domain and bool(opts["use_domain_terms"])
        if opts["use_polarization_terms"] is not None:
            use_pol = use_pol and bool(opts["use_polarization_terms"])
        if opts["use_dispersion_terms"] is not None:
            use_disp = use_disp and bool(opts["use_dispersion_terms"])
        if opts["use_spin_terms"] is not None:
            use_spin = use_spin and bool(opts["use_spin_terms"])
        req = _MLXRequest(
            training, bool(opts["compute_forces"]), bool(opts["compute_stress"]),
            bool(opts["compute_bec"]), bool(opts["compute_piezoelectric"]),
            bool(opts["compute_stress_components"]), bool(opts["compute_magnetoelastic"]),
            bool(opts["compute_stress"] or opts["compute_piezoelectric"]
                 or opts["compute_stress_components"] or opts["compute_magnetoelastic"]),
            dipole=bool(opts["compute_dipole"]),
            polarizability=bool(opts["compute_polarizability"]),
            effective_field=bool(opts["compute_effective_field"] and use_spin),
        )
        flags = _MLXMixedFlags(True, use_domain, use_pol, use_disp, use_spin, training and spec.response_phantom_active)
        return "mixed", flags, req

    def _prepare_inputs(self, batch, opts, dtype, torch_dtype, model=None) -> Tuple[_MLXGraphInputs, str, _MLXMixedFlags, _MLXRequest]:
        if model is None:
            # Legacy callers supply only the batch. Topology, IPA and EPC
            # need the same bound model without extending its lifetime.
            model = self._bound_model()
            if model is None:
                raise RuntimeError("The bound model was released. Supply the model when preparing MLX inputs.")
        spec = self.spec
        X = _mlx_build_inputs(
            batch, backend=self.backend, dtype=dtype, field_scale=1.0 if spec.mixed else spec.field_scale,
            need_dense=False, need_spin_pairs=False, torch_dtype=torch_dtype,
        )
        if spec.pes_moment_cutoff:
            X.extras["moment_layout"] = _moment_layout(
                batch, spec.pes_moment_cutoff, spec.ground.r_max, mx, X.pos, graph=X)
        ipa = _ipa_band_needed(spec.ipa_mode, batch) and bool(spec.optical_sockets)
        if ipa and spec.optical_frozen_frame and opts["use_response_terms"]:
            X.extras["ipa_job"] = _ipa_cached_job(batch, spec.ipa_mode, opts["training"], model.cfg)
            ipa = False
        source=_live_population_source(model,batch,spec,spec.ipa_mode)
        X.extras["population_source"]=source
        mesh = (source=="mesh" and bool(spec.optical_sockets)
                and _ipa_band_needed("residual",batch))
        X.extras["population_mesh"] = mesh
        inline=(spec.optical_band_inline and bool(spec.optical_sockets) and _ipa_band_needed("residual",batch))
        if inline:X.extras["inline_tape"]={}
        if (ipa or inline) and opts["training"] and getattr(batch,"_inline_route",None) is not None:
            X.extras["band_route"]=batch._inline_route
            if inline and batch._inline_route.active:
                X.extras["inline_tape"]["basis_budget"]=6<<20
        if spec.band_active and opts["use_response_terms"] and (ipa or mesh or inline or _quantum_requested(batch, "band_hamiltonian")):
            geometry = PeriodicGeometry.from_batch(batch)
            if spec.band_cutoff <= spec.ground.r_max:
                index, shifts = batch.edge_index, batch.shifts
            else:
                index, shifts = _band_edge_indices(batch, geometry, spec.band_cutoff)
            offsets, onsite, rev = _resolve_edge_topology(index, shifts, geometry, batch.batch)
            topology = _mlx_edge_indices(index, batch.batch, offsets, rev, onsite)
            plan = _band_plan(batch, index, offsets, spec.orbital_shells, spec.band_soc, spec.band_k_path,
                              orthogonal=spec.band_orthogonal)
            X.extras["band_layout"] = topology, plan
            if ipa or inline:
                X.extras["electric_layout"]=_position_layout(model,batch,plan)
            if ipa:
                X.extras["ipa_job"] = _ipa_job(batch, spec.ipa_mode, opts["training"], spec.shg_energy_reference, len(plan))
                if "band_route" in X.extras:
                    X.extras["ipa_job"]["route"]=X.extras["band_route"]
            X.extras["band_spectral"] = _band_supervision_only(batch)
            # Only the reduced, value-only scoring contract. A training tape,
            # a coherent EPC vertex and a public full-frame query never opt in.
            if X.extras["band_spectral"] and not opts["training"] and getattr(batch, "_quantum_label_filter", False):
                X.extras["band_validation_spectrum"] = getattr(batch, "_validation_band_stats", {})
                X.extras["band_score_only"] = _score_band_levels(batch, source, spec.optical_sockets)
            if spec.epc_active and _quantum_requested(batch, "epc_socket"):
                X.extras["epc_layout"] = _epc_plan(model, batch, geometry, plan, rev, opts["training"], "mlx")
        projection = _band_edge_projection(batch, batch.positions)
        if projection is not None and spec.optical_population!="none":
            X.extras["band_edge_projection"] = _mlx_to_mx(projection, dtype=dtype)
        omit = getattr(batch, "_omit_elemental_offsets", False)
        X.extras["omit_elemental_offsets"] = omit
        reference_energy_delta = None if omit else self.reference_energy_delta()
        delta = reference_energy_delta(batch) if reference_energy_delta else None
        if delta is not None:
            X.extras["energy_reference_delta"] = _mlx_to_mx(delta, dtype=dtype)
        grids = opts.get("optics_grids")
        if grids:
            if "shg" in grids and "nonlinear_shg" in spec.optical_sockets and opts["use_response_terms"]:
                project=_equilibrium_shg_space(batch)
                if project is not None:X.extras["shg_projector"]=project
            if "shg" in grids and getattr(batch, "shg_energy_reference", None) is not None:
                X.extras["shg_bse_axis"] = mx.array(_shg_axis_flags(
                    batch.shg_energy_reference, spec.shg_energy_reference, X.n_graphs), dtype=mx.bool_)
            # Grids are constants: upload once per call and precompute the
            # minimum spacing used by the Nyquist damping floor.
            constants = {name: torch.as_tensor(value).detach().reshape(-1)
                         for name, value in grids.items() if value is not None}
            if "ipa" in constants and "linear_optics_rpa" in spec.optical_sockets:
                if not spec.learn_ipa_response:
                    raise ValueError("Bare IPA spectra require a model trained with w_ipa > 0")
                X.extras["paired_linear_grid"] = _matching_linear_grids(constants)
            if spec.optical_microscopic_fields and "ipa_job" in X.extras:
                # Physical energy limits come from the untraced grid. Do not
                # synchronize the device once per frozen structure.
                active={k:v for k,v in constants.items() if _SPECTRUM_SOCKETS.get(k) in spec.optical_sockets}
                X.extras["ipa_job"]["driven_ev"]=CollectiveOpticalResidues.required_edge(active,torch)
            if spec.optical_frozen_frame and dtype==mx.float32 and "ipa_job" in X.extras:
                # These coordinates go straight to the CPU resolvent, once
                # per call. Keep the Metal sampling and damping in FP32.
                with self._Scope(mx.cpu):
                    X.extras["ipa_job"]["photon_axes"]={k:_mlx_to_mx(v,dtype=mx.float64)
                                                        for k,v in constants.items()}
                if all(len(v) for v in constants.values()):
                    X.extras["ipa_job"]["photon_bounds"]={k:(float(v.min()),float(v.max())) for k,v in constants.items()}
                constants={k:v.float() for k,v in constants.items()}
            X.extras["optics_grids"] = {name: _mlx_to_mx(value, dtype=dtype)
                                        for name, value in constants.items()}
            X.extras["optics_df"] = {
                name: (max(float(np.min(np.diff(value.cpu().numpy()))), 1e-4)
                       if value.numel() > 1 else 0.01)
                for name, value in constants.items()}
        kind, flags, req = self._plan(opts, X)
        # The stress difference differentiates both spin states. A gradient
        # of that difference also differentiates the early feedback states.
        if flags.phantom_feedback and (
            req.forces or req.strain or req.bec or req.dipole or req.polarizability
            or req.effective_field or getattr(batch, "_curvature_probe", False)
            or getattr(batch, "epc_anchor", False)
            or any(getattr(getattr(batch, name, None), "requires_grad", False)
                   for name in ("positions", "cell", "field"))
        ):
            flags = replace(flags, phantom_feedback=False)
        # Only physical periodic graphs carry a branch. The short-range
        # unfolded Jacobian graph replicates sites without a field energy.
        if X.any_pbc and flags.use_response_terms:
            branch = _polarization_inputs(batch, X.n_graphs)
            if branch is not None:
                X.extras["polarization_branch"] = (
                    _mlx_to_mx(branch[0], dtype=dtype),
                    mx.array(_mlx_numpy_of(branch[1]).astype(bool)),
                )
        if X.any_pbc and any(opt and opt.get("open_green") for opt in (spec.qeq,spec.deq)):
            X.extras["open_lattice"] = tuple(_mixed_reciprocal_plan(c,p) if flag else None
                                             for c,p,flag in zip(X.cells_np,X.pbc_np,X.graph_any_pbc))
        if getattr(batch,"_ionic_layout",None) and flags.use_response_terms:
            X.extras["ionic_layout"] = batch._ionic_layout
        if flags.use_dispersion and X.any_pbc and self.d4 is not None and self.d4.module.periodic:
            X.extras["periodic_d4"] = _d4_periodic_layout(batch, self.d4._numbers(X), mx, X.pos)
        if kind == "mixed":
            if (flags.use_domain and spec.qeq is not None) or (flags.use_polarization and spec.deq is not None):
                X.dense = _mlx_build_dense_layout(X.counts_np, X.graph_any_pbc, dtype,
                    "float64" if dtype == mx.float64 else "float32")
                if X.any_pbc and spec.metric_sigma is not None:
                    pos = _mlx_numpy_of(batch.positions)
                    slab = (flags.use_domain and spec.qeq is not None and spec.qeq["use_pme"]
                            and not spec.qeq["gaussian_pme"] and spec.qeq.get("ew3dc", False)
                            and _mlx_sheet_geometry(X)[2].any())
                    if flags.use_polarization or not slab:
                        X.extras["metric_polarization"] = _mlx_metric_images(X, pos, spec.metric_sigma)
                    if flags.use_domain:
                        X.extras["metric_coulomb"] = (_mlx_metric_images(X, pos, spec.metric_sigma, full_slabs=True)
                                                       if slab else X.extras["metric_polarization"])
                        if spec.periodic_charge_displacement:
                            images = _mlx_torch_pair_images(pos, X.counts_np, X.cells_np, X.pbc_np,
                                X.dense.nmax, torch_dtype, anchor_only=True)
                            X.extras["anchor_image"] = mx.array(images[:,:,0], dtype=dtype)
                else:
                    _mlx_attach_pair_images(X, torch_dtype)
                if flags.use_domain and spec.qeq is not None and spec.qeq["use_pme"] and X.any_pbc:
                    qeq = spec.qeq
                    if not qeq["gaussian_pme"] and not qeq.get("open_green", False):
                        _mlx_ewald_plans(X, _mlx_numpy_of(batch.positions), qeq)
            if flags.use_spin and spec.spin is not None:
                _mlx_build_spin_candidates(batch, X, float(spec.spin["spin_cutoff"]))
            if X.spins is None:
                X.spins = mx.zeros((X.n_atoms, 3), dtype=dtype)
        return X, kind, flags, req

    # ----------------------------------------------------------------------
    # Flattening of computed values into the frontend schema (MLX side).
    # ----------------------------------------------------------------------
    def _flatten(self, evaluation: _MLXEvaluation, results: Dict[str, mx.array]) -> Dict[str, Optional[mx.array]]:
        out = results["_out"]
        flat: Dict[str, Optional[mx.array]] = dict()
        for key, value in out.items():
            if isinstance(value, mx.array):
                flat[key] = value
        for key, value in results.items():
            if key != "_out" and isinstance(value, mx.array):
                flat[key] = value
        return flat

    # ----------------------------------------------------------------------
    # Main entry.
    # ----------------------------------------------------------------------
    def _eval_grad_keys(self, kind: str, flags: "_MLXMixedFlags") -> Tuple[str, ...]:
        """Public keys Torch returns as graph-attached in eval mode for this plan.

        Matches the branches in ``DualLayerFieldModel.forward`` and
        ``MixedGranularityE3GNN.forward``: unused physics terms are returned as
        fresh ``torch.zeros(...)`` (leaves), and only computed observables carry
        ``requires_grad``.
        """
        base = (
            "energy", "energy_short", "energy_response",
            "charges", "dipole", "polarizability",
            "atomic_dipoles", "induced_dipoles", "atomic_polarizability",
        )
        if kind in ("dual", "mixed_base"):
            return base
        extra = []
        if flags.use_domain:
            extra += ["energy_qeq", "energy_pme", "qeq_residual", "qeq_stability_shift",
                "coupling_residual", "coupling_residual_electric"]
        if flags.use_polarization:
            extra += ["deq_residual", "deq_stability_shift"]
        if flags.use_spin:
            extra += ["energy_spin", "Jij", "Di", "J_effective", "Di_effective",
                "magnetic_moments", "coupling_residual_spin"]
            if self.spec.enable_dmi:
                extra += ["DMIij", "DMI_effective"]
        if flags.use_domain or flags.use_spin:
            extra += ["coupling_residual"]
        if self.spec.band_active:
            extra.extend(_BAND_OUTPUTS)
            extra.extend(("epc_g_realspace", "epc_g_bloch", "epc_g_mnnu_sq"))
            if self.spec.epc_active:
                extra.extend((*_EPC_SHORT, *_EPC_OUTPUTS, *_EPC_AUX))
        if self.spec.elastic_active:
            extra += ["elastic_tensor", "elastic_voigt", "stiffness_sheet"]
        if self.spec.binding_active:
            extra += ["binding_energy_areal"]
        if self.spec.standalone_static_em:
            extra.append("alpha_static")
        if self.spec.optical_sockets:
            if self.spec.ipa_mode != "off":
                extra.extend(_IPA_OUTPUTS)
            extra += ["alpha_static", "static_polarizability_reduced",
                      "ionic_polarizability_reduced", "relaxed_polarizability_reduced",
                      *_GAP_OUTPUT_FIELDS, "optical_prior_egap", "optical_prior_metal",
                      "optical_prior_exciton", "optical_binding"]
            extra.extend(_LINEAR_VIEWS)
            if "linear_optics_rpa" in self.spec.optical_sockets:
                extra += ["rpa_spectrum", "rpa_interband_spectrum"]
                if self.spec.learn_ipa_response:
                    extra.append("ipa_spectrum")
            if "exciton_bse" in self.spec.optical_sockets:
                extra += ["bse_spectrum", "bse_observable_spectrum"]
            if "nonlinear_shg" in self.spec.optical_sockets:
                extra += ["shg_spectrum", "shg_observable_spectrum"]
        return base + tuple(extra)

    def forward(self, model: torch.nn.Module, batch: Any, **kwargs) -> Dict[str, torch.Tensor]:
        with self._lock:
            return self._forward(model, batch, kwargs)

    def _forward(self, model, batch, kwargs):
        opts = self._options(model, kwargs)
        parameter = next(model.parameters())
        torch_dtype = parameter.dtype
        dtype = mx.float64 if torch_dtype == torch.float64 else mx.float32
        positions = batch.positions
        if (opts["compute_forces"] or (opts["compute_bec"] and (self.spec.mixed is False or opts["use_response_terms"]))) \
                and isinstance(positions, torch.Tensor) and not positions.requires_grad and positions.is_leaf:
            try:
                positions.requires_grad_(True)
            except RuntimeError:
                pass
        out_device = positions.device if isinstance(positions, torch.Tensor) else torch.device("cpu")
        self.stats["forward_calls"] += 1
        with self._device_scope(dtype):
            parameters = list(model.named_parameters())
            weights = self.sync_weights(model, parameters=parameters)
            X, kind, flags, req = self._prepare_inputs(batch, opts, dtype, torch_dtype, model)
            aug = None
            if any(self.encoder_training.get(k, False) and v["aug_prob"] > 0.0 for k, v in self.encoder_specs.items()):
                aug = _MLXAugmentationTape(dtype, torch_dtype)
            d4 = self.d4 if (kind == "mixed" and flags.use_dispersion) else None
            evaluation = _MLXEvaluation(self, X, kind, flags, req, aug, d4, allow_host_sync=True)
            differentiable = bool(req.training and torch.is_grad_enabled())
            trainable = [(name, p) for name, p in parameters if p.requires_grad] if differentiable else []
            if trainable:
                names = [name for name, _ in trainable]
                params = [p for _, p in trainable]
                trainable_names = set(names)
                const = {k: v for k, v in weights.items() if k not in trainable_names}
                call = _MLXTrainingCall(self, evaluation, names, params, const, torch_dtype, out_device)
                tensors = _MLXBridgeFunction.apply(call, *params)
                values = dict(zip(call.output_names, tensors))
                host = call.forward_values
            else:
                # Only direct, non-differentiated electronic queries may
                # use a Metal frame. A VJP, including one for positions
                # during validation, always keeps the native FP64 route.
                if ("band_layout" in X.extras and dtype == mx.float64 and not req.training
                        and "epc_layout" not in X.extras and getattr(batch, "_band_snapshot", None) is None
                        and not (req.forces or req.stress or req.dipole or req.effective_field)):
                    X.extras["band_frame_inference"] = True
                flat = self._flatten(evaluation, evaluation.compute(weights, eager=True, fused=self.fusion_enabled(dtype)))
                if getattr(batch, "_band_snapshot", None) is not None:
                    # Keep inference factors on the selected MLX stream.
                    arrays = {k: flat[k] for k in _WINDOW_INPUTS if k in flat and flat[k] is not None}
                    mx.eval(list(arrays.values()))
                    return arrays
                arrays = {k: v for k, v in flat.items() if v is not None and k not in _EPC_FACTORS}
                mx.eval(list(arrays.values()))
                values = {k: _mlx_to_torch(v, torch_dtype, out_device) for k, v in arrays.items()}
                host = arrays
        _check_closure_slack(values.pop("_closure_slack", None))
        result = self._assemble(kind, flags, req, X, values, host, torch_dtype, out_device)
        # Mirror Torch's eval-path grad flag.  Torch keeps every observable it
        # actually derives from ``positions`` attached to the live energy graph;
        # the keys Torch returns as fresh ``torch.zeros(...)`` stubs (unused
        # physics terms) stay leaves.  _MLXEngine._eval_grad_keys chooses which
        # names to tether for this ``kind`` and ``flags``.
        if torch.is_grad_enabled() and isinstance(positions, torch.Tensor) and positions.requires_grad:
            tether = positions.sum() * 0
            for key in self._eval_grad_keys(kind, flags):
                v = result.get(key)
                if torch.is_tensor(v) and v.is_floating_point() and not v.requires_grad:
                    result[key] = v + tether.to(v.dtype)
        return result

    # ----------------------------------------------------------------------
    # Frontend schema (Torch side).
    # ----------------------------------------------------------------------
    def _assemble(self, kind, flags, req, X: _MLXGraphInputs, values: Dict[str, torch.Tensor],
                                host: Dict[str, mx.array], torch_dtype, device) -> Dict[str, torch.Tensor]:
        B, N = X.n_graphs, X.n_atoms
        spec = self.spec

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch_dtype, device=device)

        def get(name, *shape):
            value = values.get(name)
            return value if value is not None else zeros(*shape)

        zero_stress = zeros(B, 3, 3)
        k = spec.waloss_dim
        if kind in ("dual", "mixed_base"):
            result = dict(
                energy=values["energy"],
                forces=get("forces", N, 3),
                stress=get("stress", B, 3, 3),
                stress_sheet=get("stress_sheet", B, 3, 3),
                stress_wire=get("stress_wire", B, 3, 3),
                stress_l1=get("stress_l1", B, 3, 3),
                stress_l2=get("stress_l2", B, 3, 3),
                stress_l3=zero_stress,
                stress_dispersion=zero_stress,
                magnetoelastic_stress=zero_stress,
                dipole=get("dipole", B, 3),
                polarizability=get("polarizability", B, 3, 3),
                charges=values["charges"],
                atomic_dipoles=values["atomic_dipoles"],
                atomic_polarizability=values["atomic_polarizability"],
                bec=get("bec", N, 3, 3),
                piezoelectric=get("piezoelectric", B, 3, 3, 3),
                orbital_hamiltonian=get("orbital_hamiltonian", B, k, k),
            )
            if kind == "dual":
                return result
            zero_graph = zeros(B)
            zero_atom_vector = zeros(N, 3)
            zero_atom_tensor = zeros(N, 3, 3)
            result.update({
                "energy_short": result["energy"],
                "energy_qeq": zero_graph, "energy_pme": zero_graph, "energy_d4": zero_graph,
                "energy_spin": zero_graph, "energy_response": zero_graph,
                "induced_dipoles": zero_atom_vector, "atomic_polarizability": zero_atom_tensor,
                "c6": zeros(N), "Jij": zeros(0), "Di": zero_atom_tensor, "DMIij": zeros(0, 3),
                "spin_pair_index": torch.zeros((2, 0), dtype=torch.long, device=device),
                "J_effective": zero_graph, "Di_effective": zeros(B, 3, 3), "DMI_effective": zeros(B, 3),
                "magnetic_moments": zero_atom_vector, "effective_field": zero_atom_vector,
                "qeq_residual": zero_graph, "qeq_stability_shift": zero_graph,
                "deq_residual": zero_graph, "deq_iterations": zero_graph, "deq_stability_shift": zero_graph,
                "coupling_residual": zero_graph, "coupling_residual_electric": zero_graph,
                "coupling_residual_spin": zero_graph, "domain_activity": zero_graph,
                "polarization_activity": zero_graph, "dispersion_activity": zero_graph,
                "spin_activity": zero_graph,
                "elastic_tensor": zeros(B, 3, 3, 3, 3),
                "elastic_voigt": zeros(B, 6, 6),
                "stiffness_sheet": zeros(B, 3, 3),
                "binding_energy_areal": zero_graph,
                "alpha_static": zeros(B, 3, 3),
                "static_polarizability_reduced": zeros(B, 3, 3),
                "ionic_polarizability_reduced": zeros(B, 3, 3),
                "relaxed_polarizability_reduced": zeros(B, 3, 3),
                **{key: zero_graph for key in _GAP_OUTPUT_FIELDS},
                "optical_prior_egap": zero_graph,
                "optical_prior_metal": zero_graph,
                "optical_prior_exciton": zero_graph,
                "optical_binding": zero_graph,
                "rpa_spectrum": zeros(B, 0, 3, 3, 2),
                "rpa_interband_spectrum": zeros(B, 0, 3, 3, 2),
                "bse_spectrum": zeros(B, 0, 3, 3, 2),
                "shg_spectrum": zeros(B, 0, 3, 3, 3, 2),
            })
            if spec.ground_auxiliary or X.elastic_probe:
                # Native MLX ground heads (see _mlx_ground_auxiliary_heads);
                # the marker tells _supplement_target_loss to skip the Torch
                # ground_auxiliary pass.
                result["stiffness_sheet"] = get("stiffness_sheet", B, 3, 3)
                result["binding_energy_areal"] = get("binding_energy_areal", B)
                result["elastic_tensor"] = get("elastic_tensor", B, 3, 3, 3, 3)
                result["_ground_auxiliary_native"] = torch.tensor(True, device=device)
            return result

        # Spin pairs: keep the valid candidates in original edge order.
        if "_Jij" in host and X.spin_candidates is not None:
            valid = np.array(host["_pair_valid"]) > 0.5
            cand = X.spin_candidates[4]
            original = cand if X.edge_perm is None else X.edge_perm[cand]
            chosen = np.nonzero(valid)[0]
            order = chosen[np.argsort(original[chosen], kind="stable")]
            index = torch.as_tensor(order, dtype=torch.long, device=device)
            jij = values["_Jij"].index_select(0, index)
            dmi = values["_DMIij"].index_select(0, index)
            src = X.src_np[cand[order]]
            dst = X.dst_np[cand[order]]
            pair_index = torch.as_tensor(np.stack([src, dst], axis=0).astype(np.int64), device=device)
        else:
            jij = zeros(0)
            dmi = zeros(0, 3)
            pair_index = torch.zeros((2, 0), dtype=torch.long, device=device)

        def const(name):
            return _mlx_to_torch(host[name], torch_dtype, device)

        result = {
            "energy": values["energy"],
            "forces": get("forces", N, 3),
            "stress": get("stress", B, 3, 3),
            "stress_sheet": get("stress_sheet", B, 3, 3),
            "stress_wire": get("stress_wire", B, 3, 3),
            "stress_l1": get("stress_l1", B, 3, 3),
            "stress_l2": get("stress_l2", B, 3, 3),
            "stress_l3": get("stress_l3", B, 3, 3),
            "stress_dispersion": get("stress_dispersion", B, 3, 3),
            "magnetoelastic_stress": get("magnetoelastic_stress", B, 3, 3),
            "energy_short": values["energy_short"],
            "energy_qeq": values["energy_qeq"],
            "energy_pme": values["energy_pme"],
            "energy_d4": values["energy_d4"],
            "energy_spin": values["energy_spin"],
            "energy_response": values["energy_response"],
            "charges": values["charges"],
            "dipole": get("dipole", B, 3),
            "polarizability": get("polarizability", B, 3, 3),
            "atomic_dipoles": values["atomic_dipoles"],
            "induced_dipoles": values["induced_dipoles"],
            "atomic_polarizability": values["atomic_polarizability"],
            "c6": values["c6"],
            "bec": get("bec", N, 3, 3),
            "piezoelectric": get("piezoelectric", B, 3, 3, 3),
            "orbital_hamiltonian": get("orbital_hamiltonian", B, k, k),
            "Jij": jij,
            "Di": values["Di"],
            "DMIij": dmi,
            "spin_pair_index": pair_index,
            "J_effective": values["J_effective"],
            "Di_effective": values["Di_effective"],
            "DMI_effective": values["DMI_effective"],
            "magnetic_moments": values["magnetic_moments"],
            "effective_field": get("effective_field", N, 3),
            "qeq_residual": values["qeq_residual"],
            "qeq_stability_shift": values["qeq_stability_shift"],
            "deq_residual": values["deq_residual"],
            "deq_iterations": const("deq_iterations"),
            "deq_stability_shift": values["deq_stability_shift"],
            "coupling_residual": values["coupling_residual"],
            "coupling_residual_electric": values["coupling_residual_electric"],
            "coupling_residual_spin": values["coupling_residual_spin"],
            "domain_activity": const("domain_activity"),
            "polarization_activity": const("polarization_activity"),
            "dispersion_activity": const("dispersion_activity"),
            "spin_activity": const("spin_activity"),
            "elastic_tensor": get("elastic_tensor", B, 3, 3, 3, 3),
            "elastic_voigt": get("elastic_voigt", B, 6, 6),
            "stiffness_sheet": get("stiffness_sheet", B, 3, 3),
            "binding_energy_areal": get("binding_energy_areal", B),
            "alpha_static": get("alpha_static", B, 3, 3),
            "static_polarizability_reduced": get("static_polarizability_reduced", B, 3, 3),
            "ionic_polarizability_reduced": get("ionic_polarizability_reduced", B, 3, 3),
            "relaxed_polarizability_reduced": get("relaxed_polarizability_reduced", B, 3, 3),
            **{key: get(key, B) for key in _GAP_OUTPUT_FIELDS},
            "optical_prior_egap": get("optical_prior_egap", B),
            "optical_prior_metal": get("optical_prior_metal", B),
            "optical_prior_exciton": get("optical_prior_exciton", B),
            "optical_binding": get("optical_binding", B),
            "rpa_interband_spectrum": get("rpa_interband_spectrum", B,
                                          int(values["rpa_spectrum"].shape[1]) if "rpa_spectrum" in values else 0, 3, 3, 2),
            "rpa_spectrum": get("rpa_spectrum", B,
                                int(values["rpa_spectrum"].shape[1]) if "rpa_spectrum" in values else 0,
                                3, 3, 2),
            "bse_spectrum": get("bse_spectrum", B,
                                int(values["bse_spectrum"].shape[1]) if "bse_spectrum" in values else 0,
                                3, 3, 2),
            "shg_spectrum": get("shg_spectrum", B,
                                int(values["shg_spectrum"].shape[1]) if "shg_spectrum" in values else 0,
                                3, 3, 3, 2),
        }
        result.update({k: values[k].detach() for k in _IPA_OUTPUTS if k in values})
        result.update({k:values[k] for k in _IONIC_AUDIT_KEYS if k in values})
        if "ipa_spectrum" in values:
            result["ipa_spectrum"] = values["ipa_spectrum"]
        result.update({k:values[k] for k in _LINEAR_VIEWS if k in values})
        if "shg_observable_spectrum" in values:
            result["shg_observable_spectrum"] = values["shg_observable_spectrum"]
        if "bse_observable_spectrum" in values:
            result["bse_observable_spectrum"] = values["bse_observable_spectrum"]
        if spec.band_active and "eigenvalues_k" in values:
            result.update({k: values[k] for k in _BAND_OUTPUTS if k in values})
            result["band_block_index"] = _band_block_index(X.extras["band_layout"][1], device)
            if "epc_layout" in X.extras:
                result.update({k: values[k] for k in (*_EPC_OUTPUTS, *_EPC_AUX) if k in values})
                _attach_internal_work(result, X.extras["epc_layout"])
                if _EPC_SHORT[0] in values:
                    result.update({k: values[k] for k in _EPC_SHORT})
                    result["epc_triplet_index"] = _epc_triplet_index(X.extras["epc_layout"], device)
            result["band_teacher"] = _band_teacher(result)
        return result


# --------------------------------------------------------------------------
# MLX engine: binding.
# --------------------------------------------------------------------------
def mlx_model_fingerprint(model: torch.nn.Module) -> Tuple[Any, ...]:
    """Structure an engine was built for; a change asks the frontend to rebind."""
    parts: List[Any] = [type(model).__name__, repr(getattr(model, "cfg", None))]
    for core_name in ("ground.core",):
        try:
            encoder = getattr(model.get_submodule(core_name), "element_encoder", None)
        except AttributeError:
            encoder = None
        if encoder is not None:
            parts.append((float(encoder.aug_prob), float(encoder.aug_noise_std), float(encoder.aug_mix_max)))
    parts.append(getattr(model, "d4", None) is not None)
    parts.append(tuple(bool(getattr(getattr(model,name,None),"open_green",False))
                       for name in ("qeq","polarization_solver")))
    parts.append(bool(getattr(getattr(model, "d4", None), "periodic", False)))
    parts.append(bool(getattr(getattr(model, "optical", None), "permuted_shg", False)))
    parts.append(_uses_linear_work(model))
    parts.append(bool(getattr(getattr(getattr(model, "optical", None), "prior", None), "split_axis", False)))
    parts.append(bool(getattr(getattr(getattr(model, "optical", None), "ionic", None), "project_internal", False)))
    # set_active_sockets() changes which physics branches exist on the next
    # forward; a bound engine must rebind when the selection changes.
    parts.append(tuple(sorted(getattr(model, "active_sockets", ()) or ())))
    parts.append(bool(getattr(model, "_ground_auxiliary_heads", False)))
    cfg = getattr(model, "cfg", None)
    parts.append(tuple(getattr(cfg, name, None) for name in
                       ("enable_parity_split", "band_cutoff", "orbital_basis_spec", "orbital_basis",
                        *_IPA_MODEL_FIELDS, *_CLOSURE_MODEL_FIELDS,
                        "enable_soc", "orthogonal_wannier", "k_path", "q_grid", "epc_ad_mode",
                        "frohlich_metal_gate", "epc_ewald", "epc_wire_radius", "epc_lab_frame", "epc_sheet_dipoles", "deq_permanent_interactions", "pes_moment_cutoff", "independent_ipa", "condition_charge", "learn_ipa_response")))
    parts.append(_ipa_status(model))
    parts.append(tuple(key in getattr(model, "active_sockets", ()) for key in ("band_hamiltonian", "epc_socket")))
    if "band_hamiltonian" in getattr(model, "socket_modules", {}):
        parts.append(_live_band_geometry(model))
    parts.append(getattr(getattr(model, "optical", None), "shg_energy_reference", "ipa"))
    parts.append(bool(getattr(getattr(model, "optical", None), "enable_drude", True)))
    return tuple(parts)


def mlx_bind_engine(model: torch.nn.Module) -> MLXEngine:
    """Attach an MLX engine to ``model``; its forward then runs on MLX."""
    engine = MLXEngine(model)
    object.__setattr__(model, "_e3mu_engine", engine)
    return engine


def mlx_unbind_engine(model: torch.nn.Module) -> None:
    """Detach any cached ``MLXEngine`` instance bound to ``model``."""
    if "_e3mu_engine" in model.__dict__:
        object.__delattr__(model, "_e3mu_engine")


def mlx_engine_of(model: Any) -> Optional[MLXEngine]:
    """Return the bound ``MLXEngine`` attached to ``model``, or ``None`` if unbound."""
    return getattr(model, "__dict__", dict()).get("_e3mu_engine")
