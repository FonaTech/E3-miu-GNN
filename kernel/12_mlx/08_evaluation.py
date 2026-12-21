

class _MLXEvaluation:
    """All MLX work for one frontend call, independent of the Torch model."""

    def __init__(self, engine: "MLXEngine", X: _MLXGraphInputs, kind: str, flags: _MLXMixedFlags, req: _MLXRequest,
                        aug: Optional[_MLXAugmentationTape], d4: Optional[_MLXD4Bridge], allow_host_sync: bool):
        self.engine = engine
        self.spec = engine.spec
        self.X = X
        self.kind = kind
        self.flags = flags
        self.req = req
        self.aug = aug
        self.d4 = d4
        self.allow_host_sync = allow_host_sync
        self.last_raw: Optional[Dict[str, Dict[str, Any]]] = None

    # One logical Torch forward (stream "main" or the magnetoelastic "ref").
    def _terms(self, P, X, stream: str, pos0, strain, spins, external_field=None, *, observables=True, deferred=None):
        spec = self.spec
        # Field/charge/stress jobs differentiate energy only. Avoid solving
        # the entire electronic spectrum once for every Cartesian component.
        if (spec.band_active or spec.optical_sockets) and (not observables or stream == "ref"):
            spec = replace(spec, band_active=False, epc_active=False, optical_sockets=())
        if self.aug is not None:
            self.aug.begin(stream)
        ctx = _MLXCtx(
            P=P, X=X, spec=spec, dtype=X.dtype,
            st_basis=P[self.engine.st_basis_name],
            st3_basis=P.get(self.engine.st3_basis_name) if self.engine.st3_basis_name else None,
            aug_provider=self._aug_hook if self.aug is not None else None,
            d4_bridge=self.d4,
            allow_host_sync=self.allow_host_sync,
        )
        if self.kind == "mixed":
            field = X.field if external_field is None else external_field
            return _mlx_mixed_terms(ctx, pos0, strain, spins, field, self.flags, deferred=deferred)
        return _mlx_dual_layer_terms(ctx, pos0, strain, self.flags.use_response_terms)

    def _aug_hook(self, prefix: str, n: int, max_z: int):
        spec = self.engine.encoder_specs.get(prefix)
        if spec is None or not self.engine.encoder_training.get(prefix, False):
            return None
        return self.aug(prefix, n, max_z, spec)

    # Observable jobs.  Each job is one logical Torch autograd pass (energy,
    # one dipole row, one stress component, ...).  Jobs never share a nested
    # transform: under an outer parameter grad, MLX drops outer-tracer graphs
    # that are host-evaluated after an earlier nested grad has finished, so the
    # training backward differentiates one job at a time (see _MLXTrainingCall).
    def jobs(self) -> List[str]:
        req, flags = self.req, self.flags
        mixed_full = self.kind == "mixed"
        names = ["base"]
        if "ionic_layout" in self.X.extras:
            names.append("ionic_hessian")
        if (req.bec or req.piezo or req.polarizability) and flags.use_response_terms:
            # Bound the vectorised pullback's live activations. Use independent
            # rows for host bridges, extra responses, and large/special graphs.
            if (mixed_full and req.bec and not req.piezo and not req.polarizability and
                    self.aug is None and self.d4 is None and
                    not self.spec.enable_pme and not self.spec.enable_film and
                    (self.X.n_edges+self.X.n_atoms)*self.spec.hidden <= (1 << 20)):
                names.append("born_frame")
            else:
                names += ["dipole0", "dipole1", "dipole2"]
        if self.spec.periodic_charge_flow and self.X.any_pbc and flags.use_response_terms:
            if req.bec:
                largest = int(np.max(self.X.counts_np[self.X.graph_any_pbc]))
                names += [f"charge_bec_{start}" for start in range(0, largest, _MLX_CHARGE_BEC_BLOCK)]
            if req.piezo:
                names.append("charge_piezo")
        if req.components:
            names += ["stress_l1", "stress_l2"]
            if mixed_full:
                names += ["stress_l3", "stress_dispersion"]
        if self._magneto_active():
            names.append("magneto_ref")
            if not req.stress:
                names.append("magneto_main")
        return names

    def _magneto_active(self) -> bool:
        return (self.kind == "mixed" and self.req.magneto and self.flags.use_spin
            and self.spec.spin is not None)

    def _magneto_activity(self, X: _MLXGraphInputs) -> mx.array:
        return mx.ones((X.n_graphs,), dtype=X.dtype)

    def run_job(self, job: str, P: Dict[str, mx.array], X: _MLXGraphInputs) -> Dict[str, Any]:
        req, flags = self.req, self.flags
        dtype = X.dtype
        B, N = X.n_graphs, X.n_atoms
        pos0 = X.pos
        strain0 = mx.zeros((B, 3, 3), dtype=dtype)
        spins0 = X.spins if X.spins is not None else mx.zeros((N, 3), dtype=dtype)
        use_strain = req.strain

        deferred = None
        def main(p, s, sp, field):
            return self._terms(P, X, "main", p, s if use_strain else None, sp, field,
                               observables=job=="base", deferred=deferred)

        primals = (pos0, strain0, spins0, X.field)

        def energy(p, s, sp, field):
            return mx.sum(main(p, s, sp, field)["energy"])

        def ref(p, s):
            return self._terms(P, X, "ref", p, s if use_strain else None, X.reference_spins)

        raw: Dict[str, Any] = dict()
        if job == "ionic_hessian":
            blocks = _gamma_blocks_mlx(lambda x: energy(x,*primals[1:]),pos0,X.extras["ionic_layout"],
                                        req.training and self.spec.ionic_closure=="exact_delta",
                                        vectorize=self.d4 is None or bool(X.graph_any_pbc.all()))
            return {f"~ionic_{g}":m for g,m in blocks.items()}
        if job == "base":
            wrt = ([0] if req.forces else []) + ([1] if req.stress else [])
            if req.effective_field:
                wrt.append(2)
            if req.dipole:
                wrt.append(3)
            layout = X.extras.get("epc_layout", ())
            anchor = any(r.probe is not None for r in layout)
            if wrt or anchor:
                # The output dict is captured through a side channel: MLX detaches
                # value_and_grad auxiliaries, but training needs them differentiable.
                captured: Dict[str, Any] = dict()

                def energy_fn(p, s, sp, field):
                    out_ = main(p, s, sp, field)
                    captured["out"] = out_
                    return mx.sum(out_["energy"])

                if anchor:
                    # A two-row VJP shares the primal core. The first row
                    # differentiates energy, the second the Gamma projection.
                    def outputs(p, s, sp, field):
                        energy = energy_fn(p, s, sp, field)
                        o = captured["out"]
                        return mx.stack((energy, _epc_gamma_probe(o["H_realspace"], o["S_realspace"], layout, mx)))
                    def pullback(cot):
                        return mx.vjp(outputs, list(primals), [cot])[1]
                    packed = mx.vmap(pullback)(mx.eye(2, dtype=dtype))
                    raw["~epc_target"] = mx.stop_gradient(packed[0][1])
                    grads = {j: packed[j][0] for j in wrt}
                else:
                    # H(k) and the optical response contribute no potential energy.
                    # A factorization may submit work or inspect a residual, neither
                    # of which is legal inside a position/strain derivative. Reuse
                    # this very primal after the inner transform. The outer parameter
                    # VJP still sees the backbone and uses the original spectral tape.
                    if X.extras.get("band_spectral"):
                        deferred = {}
                    _, values = mx.value_and_grad(energy_fn, argnums=wrt)(*primals)
                    grads = dict(zip(wrt, values if isinstance(values, (list, tuple)) else (values,)))
                    if deferred:
                        _mlx_spectral_readouts(captured["out"], *deferred.pop("spectral"))
                raw["_out"] = captured["out"]
                if req.forces:
                    raw["forces"] = -grads[0]
                if req.dipole:
                    raw["dipole"] = -grads[3]
                if req.effective_field:
                    raw["effective_field"] = -grads[2]
                if req.stress:
                    raw["stress"] = _mlx_stress_from_gradient(grads[1], X)
                    raw["stress_sheet"] = _mlx_sheet_stress_from_gradient(grads[1], X)
                    raw["stress_wire"] = _mlx_wire_stress_from_gradient(grads[1], X)
                    if self._magneto_active():
                        raw["~me_main"] = raw["stress"] * self._magneto_activity(X)[:, None, None]
            else:
                raw["_out"] = main(*primals)
            return raw
        if job.startswith("charge_bec_") or job == "charge_piezo":
            counts = np.r_[0, np.cumsum(X.counts_np, dtype=int)].tolist()
            local = X.extras.get("charge_flow_frames")
            if local is None:
                local = []
                for graph, (start, end) in enumerate(zip(counts[:-1], counts[1:])):
                    if not X.graph_any_pbc[graph]:
                        local.append(mx.zeros((end - start, end - start, 3), dtype=dtype))
                        continue
                    positions = pos0[start:end]
                    cell = X.cells[graph]
                    delta = positions[None, :, :] - positions[:, None, :]
                    fill = mx.array(_orthogonal_cell_fill(X.cells_np[graph], X.pbc_np[graph])[0],
                                    dtype=dtype)
                    frac = delta @ _mlx_inv3((cell + fill)[None])[0]
                    image = mx.round(frac) * X.pbc[graph]
                    local.append(mx.stop_gradient(delta - image @ cell))

            def charges_at(p, strain):
                return main(p, strain, spins0, X.field)["charges"]

            if job.startswith("charge_bec_"):
                begin = int(job.rsplit("_", 1)[-1])
                largest = int(np.max(X.counts_np[X.graph_any_pbc]))
                block = min(_MLX_CHARGE_BEC_BLOCK, largest-begin)
                indices = mx.arange(begin, begin+block)
                slots = mx.array(np.arange(N)-np.repeat(counts[:-1], X.counts_np))
                active = indices[:, None] == slots[None, :]
                cotangents = active.astype(dtype)
                # Columns of the local displacement frame contract scalar
                # charge cotangents. Zero padding handles unequal graph sizes.
                columns = []
                for vectors in local:
                    size = int(vectors.shape[0])
                    piece = vectors[:, mx.minimum(indices, size-1), :]
                    columns.append(piece*(indices < size)[None, :, None])

                def q_at_positions(p):
                    return charges_at(p, strain0)

                def response(cotangent):
                    (charge,), (derivative,) = mx.vjp(q_at_positions, [pos0], [cotangent])
                    return charge, derivative

                # The advective and charge-transfer terms share a primal.
                # Keep it on the same outer tape for mixed derivatives.
                try:
                    primal, jacobian = mx.vmap(response)(cotangents)
                    charge = primal[0]
                except (ValueError, RuntimeError):
                    rows = [response(cotangent) for cotangent in cotangents]
                    charge = rows[0][0]
                    jacobian = mx.stack([pair[1] for pair in rows])
                coeff = mx.concatenate(columns, axis=0)
                flow = mx.swapaxes(coeff, 1, 2) @ mx.swapaxes(jacobian, 0, 1)
                flow = flow - X.graph_seg.expand(X.graph_seg.mean(flow))
                neutral = charge - X.graph_seg.expand(X.graph_seg.mean(charge))
                atom_mask = mx.any(active, axis=0) & X.graph_seg.expand(X.gpbc)
                advective = (neutral * atom_mask)[:, None, None] * mx.eye(3, dtype=dtype)
                raw[f"~local_charge_bec_{begin}"] = self.spec.field_scale * (flow + advective)
            else:
                references = [mx.mean(x, axis=0) for x in local]

                def charge_dipole(strain):
                    q = charges_at(pos0, strain)
                    symmetry = .5 * (strain + mx.swapaxes(strain, -1, -2))
                    values = []
                    for graph, (start, end) in enumerate(zip(counts[:-1], counts[1:])):
                        weights = q[start:end] - mx.mean(q[start:end])
                        ref = references[graph]
                        values.append(mx.sum(weights[:, None] * (ref + ref @ symmetry[graph]), axis=0))
                    return mx.sum(mx.stack(values), axis=0)

                rows = [mx.grad(lambda strain, axis=axis: charge_dipole(strain)[axis])(strain0)
                        for axis in range(3)]
                raw["~local_charge_piezo"] = self.spec.field_scale * mx.stack(rows, axis=1)
            return raw
        if job == "born_frame":
            # Differentiate in the three Cartesian field directions together.
            # Only one primal graph and one outer parameter VJP are needed.
            def dipole(p):
                return -mx.sum(mx.grad(energy, argnums=3)(p, *primals[1:]), axis=0)
            def row(seed):
                return mx.vjp(dipole, [pos0], [seed])[1][0]
            m = mx.vmap(row)(mx.eye(3, dtype=dtype))
            return {f"~bec_row{i}":m[i] for i in range(3)}
        if job.startswith("dipole"):
            component = int(job[-1])
            want_bec, want_piezo = req.bec, req.piezo
            argnums = ([0] if want_bec else []) + ([1] if want_piezo else [])
            if req.polarizability:
                argnums.append(3)

            def dipole_fn(p, s, sp, field):
                if self.kind == "mixed":
                    dipole = -mx.grad(energy, argnums=3)(p, s, sp, field)
                else:
                    dipole = main(p, s, sp, field)["dipole"]
                return mx.sum(dipole[:, component])

            values = mx.grad(dipole_fn, argnums=argnums)(*primals)
            grads = dict(zip(argnums, values if isinstance(values, (list, tuple)) else (values,)))
            if want_bec:
                raw[f"~bec_row{component}"] = grads[0]
            if want_piezo:
                raw[f"~piezo_row{component}"] = grads[1]
            if req.polarizability:
                raw[f"~alpha_row{component}"] = grads[3]
            return raw
        if job.startswith("stress_"):
            key = dict(stress_l1="energy_short", stress_l2="_stress_l2_energy", stress_l3="energy_spin",
                stress_dispersion="energy_d4")[job]
            def part_fn(p, s, sp, field):
                return mx.sum(main(p, s, sp, field)[key])

            raw[job] = _mlx_stress_from_gradient(mx.grad(part_fn, argnums=1)(*primals), X)
            return raw
        if job in ("magneto_ref", "magneto_main"):
            if X.reference_spins is None:
                raise ValueError("Magnetoelastic response requires same-geometry reference_spins")
            activity = self._magneto_activity(X)
            if job == "magneto_ref":
                def ref_fn(p, s):
                    return mx.sum(ref(p, s)["energy"] * activity)

                raw["~me_ref"] = _mlx_stress_from_gradient(mx.grad(ref_fn, argnums=1)(pos0, strain0), X)
                return raw

            def act_fn(p, s, sp):
                return mx.sum(main(p, s, sp, X.field)["energy"] * activity)

            raw["~me_main"] = _mlx_stress_from_gradient(mx.grad(act_fn, argnums=1)(pos0, strain0, spins0), X)
            return raw
        raise KeyError(job)

    def finalize(self, raw: Dict[str, Dict[str, Any]], X: _MLXGraphInputs, *, epc=True, epc_tape=None) -> Dict[str, mx.array]:
        """Combine job outputs; every combination is a plain function of them."""
        results: Dict[str, Any] = dict()
        combined: Dict[str, mx.array] = dict()
        for values in raw.values():
            for key, value in values.items():
                if key.startswith("~"):
                    combined[key] = value
                else:
                    results[key] = value
        route=X.extras.get("band_route")
        protected=mx.stop_gradient if route is not None and route.isolate else lambda x:x
        if "~alpha_row0" in combined:
            tensor = mx.stack([combined[f"~alpha_row{c}"] for c in range(3)], axis=1)
            results["polarizability"] = (tensor + mx.swapaxes(tensor, -1, -2)) * (.5 / self.spec.alpha_factor)
            out = results.get("_out", {})
            if self.spec.static_em_closure_mode!="legacy" and "_closure_measure" in out:
                dim = mx.array(np.sum(X.pbc_np & (np.linalg.norm(X.cells_np, axis=-1) > 1.e-8),axis=-1),dtype=mx.int32)
                grid = X.extras.get("optics_grids", {}).get("rpa") if "linear_optics_rpa" in self.spec.optical_sockets else None
                results["_out"] = _close_static(out,protected(results["polarizability"]),self.spec.alpha_factor,
                    self.spec.field_scale,out["_closure_measure"],dim,grid,mx,out.get("_closure_gate"),
                    linear_eta=X.linear_observation)
        if "~bec_row0" in combined:
            results["bec"] = mx.stack([combined["~bec_row%d" % c] for c in range(3)], axis=1)
        for name, value in combined.items():
            if name.startswith("~local_charge_bec_"):
                results["bec"] = results["bec"] + value
        if "ionic_layout" in X.extras:
            out = results["_out"]
            blocks = {g:protected(combined[f"~ionic_{g}"]) for g in X.extras["ionic_layout"]}
            dims = mx.array(np.sum(X.pbc_np & (np.linalg.norm(X.cells_np,axis=-1)>1.e-8),axis=-1),dtype=mx.int32)
            results["_out"] = _ionic_close(out,protected(results["bec"]),X.extras["ionic_layout"],blocks,
                self.spec.ionic_soft_thz2,self.spec.field_scale,out["_closure_measure"],dims,mx,out.get("_ionic_gate"),
                distill=self.spec.ionic_closure=="distill")
        if "~piezo_row0" in combined:
            tensor = mx.stack([combined["~piezo_row%d" % c] for c in range(3)], axis=1)
            if "~local_charge_piezo" in combined:
                tensor = tensor + combined["~local_charge_piezo"]
            tensor = 0.5 * (tensor + mx.swapaxes(tensor, -1, -2))
            tensor = tensor / _mlx_clamp(X.volumes, lo=1e-10)[:, None, None, None]
            tensor = tensor * E_PER_ANGSTROM2_TO_C_PER_M2
            results["piezoelectric"] = tensor * X.eligible[:, None, None, None]
        if "~me_ref" in combined:
            results["magnetoelastic_stress"] = combined["~me_main"] - combined["~me_ref"]
        if epc and "epc_layout" in X.extras and X.extras["epc_layout"][0].band.snapshot is None:
            if "bec" not in results:
                # Short-range and externally conditioned training rows
                # intentionally did not request a dipole-position Jacobian.
                results["bec"] = mx.zeros((X.n_atoms, 3, 3), dtype=X.dtype)
            results.update(self.spec.socket_plan.run(3,{"epc_socket":lambda:
                _epc_observables(results["_out"],results["bec"],X.pos,X.extras["epc_layout"],
                                 mx,target=combined.get("~epc_target"),tape=epc_tape)},
                ("band_hamiltonian","static_em"))["epc_socket"])
        return results

    @staticmethod
    def job_outputs(raw_job: Dict[str, Any]) -> List[str]:
        """Flat output names that depend on one job's raw values."""
        names: List[str] = []
        for key, value in raw_job.items():
            if key == "_out":
                names += [k for k, v in value.items() if isinstance(v, mx.array)]
            elif key.startswith("~alpha"):
                names.append("polarizability")
            elif key.startswith(("~bec", "~local_charge_bec_")):
                names.append("bec")
            elif key.startswith("~piezo") or key == "~local_charge_piezo":
                names.append("piezoelectric")
            elif key.startswith("~me"):
                names.append("magnetoelastic_stress")
            else:
                names.append(key)
        # Three rows in one job contribute to a single BEC cotangent.
        return list(dict.fromkeys(names))

    def compute(self, P: Dict[str, mx.array], X: Optional[_MLXGraphInputs] = None, eager: bool = False,
            fused: int = 0, epc_tape=None) -> Dict[str, mx.array]:
        """All jobs.  ``eager`` evaluates job by job, which frees each job's
        graph before the next one is built (lower peak memory).  ``fused`` shares
        one forward between the main-stream jobs (inference only, see below)."""
        X = self.X if X is None else X
        raw: Dict[str, Dict[str, Any]] = dict()
        rows = self.fused_rows(int(fused)) if fused else None
        if rows is not None:
            raw.update(self._run_fused(rows, P, X))
        for job in self.jobs():
            if job in raw:
                continue
            raw[job] = self.run_job(job, P, X)
            if eager:
                mx.eval(_mlx_tree_arrays(raw[job]))
            elif epc_tape is not None and getattr(epc_tape, "pipeline", False):
                # This is outside all nested transforms. Queue the base
                # readout while building the independent q contraction.
                mx.async_eval(_mlx_tree_arrays(raw[job]))
        self.last_raw = raw
        return self.finalize(raw, X, epc_tape=epc_tape)

    # Fused inference.  Torch runs one forward and one autograd pass per
    # observable; the job loop above re-runs the forward for every job.  Here the
    # main-stream jobs share one forward: each job is a row of cotangents and one
    # vmapped VJP returns every row of the uncoupled checkpoint path.
    _FUSABLE = ("base", "dipole0", "dipole1", "dipole2", "stress_l1", "stress_l2")
    _ENERGY_KEYS = dict(stress_l1="energy_short", stress_l2="_stress_l2_energy")

    def fused_rows(self, min_rows: int = 2) -> Optional[List[Tuple[str, str, int]]]:
        """(job, output key, dipole component or -1) rows, or None if not fusable."""
        if self.kind == "mixed" or self.aug is not None or self.d4 is not None:
            return None
        rows: List[Tuple[str, str, int]] = []
        for job in self.jobs():
            if job not in self._FUSABLE:
                continue
            if job == "base":
                if self.req.forces or self.req.stress:
                    rows.append((job, "energy", -1))
            elif job.startswith("dipole"):
                rows.append((job, "dipole", int(job[-1])))
            else:
                rows.append((job, self._ENERGY_KEYS[job], -1))
        return rows if len(rows) >= max(2, int(min_rows)) else None

    def _run_fused(self, rows: List[Tuple[str, str, int]], P: Dict[str, mx.array], X: _MLXGraphInputs
        ) -> Dict[str, Dict[str, Any]]:
        req = self.req
        dtype = X.dtype
        B, N = X.n_graphs, X.n_atoms
        use_strain = req.strain
        keys = list(dict.fromkeys(key for _job, key, _c in rows))
        activity = self._magneto_activity(X)
        cotangents = []
        for key in keys:
            width = (B, 3) if key == "dipole" else (B,)
            stack = []
            for job, row_key, component in rows:
                if row_key != key:
                    stack.append(mx.zeros(width, dtype=dtype))
                elif key == "dipole":
                    stack.append(mx.zeros(width, dtype=dtype) + (mx.arange(3) == component).astype(dtype)[None])
                elif job == "magneto_main":
                    stack.append(activity.astype(dtype))
                else:
                    stack.append(mx.ones(width, dtype=dtype))
            cotangents.append(mx.stack(stack))
        primals = [X.pos, mx.zeros((B, 3, 3), dtype=dtype),
            X.spins if X.spins is not None else mx.zeros((N, 3), dtype=dtype)]
        names: List[str] = []
        statics: Dict[str, Any] = dict()

        def row(*cts):
            captured: Dict[str, Any] = dict()

            def main(p, s, sp):
                out = self._terms(P, X, "main", p, s if use_strain else None, sp)
                captured["out"] = out
                return [out[key] for key in keys]

            _, grads = mx.vjp(main, primals, list(cts))
            out = captured["out"]
            if not names:
                names.extend(k for k, v in out.items() if isinstance(v, mx.array))
                statics.update({k: v for k, v in out.items() if not isinstance(v, mx.array)})
            return list(grads) + [out[k] for k in names]

        previous = self.allow_host_sync
        self.allow_host_sync = False
        try:
            results = mx.vmap(row)(*cotangents)
        finally:
            self.allow_host_sync = previous
        mx.eval(results)
        g_pos, g_strain, _ = results[:3]
        out = dict(statics)
        out.update({name: value[0] for name, value in zip(names, results[3:])})
        raw: Dict[str, Dict[str, Any]] = dict()
        for r, (job, key, component) in enumerate(rows):
            if job == "base":
                item: Dict[str, Any] = dict(_out=out)
                if req.forces:
                    item["forces"] = -g_pos[r]
                if req.stress:
                    item["stress"] = _mlx_stress_from_gradient(g_strain[r], X)
                    item["stress_sheet"] = _mlx_sheet_stress_from_gradient(g_strain[r], X)
                    item["stress_wire"] = _mlx_wire_stress_from_gradient(g_strain[r], X)
                    if self._magneto_active():
                        item["~me_main"] = item["stress"] * activity[:, None, None]
                raw[job] = item
            elif job.startswith("dipole"):
                item = dict()
                if req.bec:
                    item["~bec_row%d" % component] = g_pos[r]
                if req.piezo:
                    item["~piezo_row%d" % component] = g_strain[r]
                raw[job] = item
            else:
                item = {job: _mlx_stress_from_gradient(g_strain[r], X)}
                raw[job] = item
        if "base" not in raw:
            raw["base"] = dict(_out=out)
        return raw
