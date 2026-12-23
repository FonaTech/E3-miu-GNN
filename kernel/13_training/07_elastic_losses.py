

def _elastic_training_term(model, batch, cfg, epoch, step, *, predicted_forces=None, accepted=None):
    if cfg.mode in ("base", "joint") and cfg.w_elastic_consistency > 0.:
        _require_curvature_cutoff(model.cfg)
    weight = _elastic_training_weight(cfg, epoch, step)
    if not weight:
        return None, {}
    rng = np.random.default_rng([int(cfg.seed) % 2**32, int(epoch), int(step)])
    count = _batch_num_graphs(batch)
    observed = _expanded_property_weight(batch, "forces", batch.forces, atomwise=True) > 0
    valid = scatter_sum(observed.long(), batch.batch, dim_size=count)
    maxima = batch.positions.new_zeros(count)
    maxima.scatter_reduce_(0, batch.batch, torch.where(observed, batch.forces.norm(dim=-1), 0.),
                           reduce="amax", include_self=True)
    known = (valid == batch.ptr.diff()) & (maxima <= _FORCE_QUIET_EV_A)
    periodic = batch.pbc.reshape(count, 3).any(1)
    mask = getattr(batch, "stiffness_sheet_mask", None)
    labelled = torch.zeros_like(periodic) if mask is None else mask.reshape(count, -1).any(1)
    if cfg.elastic_ion_mode == "auto":
        modes = getattr(batch, "elastic_ion_mode", None) or ["auto"] * count
        if isinstance(modes, str):
            modes = [modes] * count
        if any(x not in ("auto", "", "clamped", "relaxed") for x in modes):
            raise ValueError("Unknown graph elastic_ion_mode")
        explicit = torch.tensor([{"clamped": -1, "relaxed": 1}.get(x, 0) for x in modes],
                                device=periodic.device)
        default_relaxed = labelled | (cfg.w_stiffness_sheet > 0.)
        relaxed = periodic & ((explicit > 0) | ((explicit == 0) & default_relaxed))
    else:
        relaxed = periodic & (cfg.elastic_ion_mode == "relaxed")
    # Missing force labels may accompany genuine relaxed stiffness. Always
    # require a central model force check, never interpret missing as zero.
    eligible = known | ((valid == 0) & (labelled | relaxed))
    if not bool(eligible.any()):
        eligible = valid == 0
    eligible &= periodic | (batch.ptr.diff() > 1)
    metrics = {}
    def tally(key, n):
        if n:
            metrics["elastic_" + key] = (float(n), int(n))
    tally("screened", count)
    tally("eligible", int(eligible.sum()))
    # Reuse the training forward to avoid costly solves on unrelaxed
    # predictions. The chosen candidate is checked again without augmentation.
    if predicted_forces is not None:
        predicted_max = torch.zeros_like(maxima)
        predicted_max.scatter_reduce_(0, batch.batch, predicted_forces.detach().norm(dim=-1),
                                      reduce="amax", include_self=True)
        rejected = eligible & (relaxed | (valid == 0)) & (predicted_max > _FORCE_QUIET_EV_A)
        # A known relaxed equilibrium still constrains the *clamped*
        # curvature from below while the model forces are settling.
        if cfg.w_stiffness_sheet > 0. or cfg.elastic_relax_radius > 0.:
            rejected &= ~(relaxed & (labelled | known))
        tally("skip_off_equilibrium", int(rejected.sum()))
        eligible &= ~rejected
    # Prefer measured curvatures within the same probe budget. A quiet
    # force label alone cannot determine a nonzero elastic modulus.
    if cfg.w_stiffness_sheet > 0. and bool((eligible & labelled).any()):
        eligible &= labelled
    selected = _elastic_sample_indices(eligible.cpu().numpy(), relaxed.cpu().numpy(),
                                       cfg.elastic_sample_fraction, rng)
    if not len(selected):
        tally("skip_no_equilibrium", 1)
        return None, metrics
    tally("sampled", len(selected))
    tally("sampled_labelled", int(labelled.cpu().numpy()[selected].sum()))
    tally("sampled_relaxed", int(relaxed.cpu().numpy()[selected].sum()))
    # Local stream for reproducible retries. Do not differentiate two
    # independently augmented chemical compositions.
    encoders = [m for m in model.modules() if isinstance(m, PeriodicTableEmbedder)
                and m.training and m.aug_prob > 0.]
    losses, probe_cache = [], {}
    try:
        for encoder in encoders:
            encoder.eval()
        for i in selected:
            graph = batch.get_example(int(i))
            info = {}
            loss, status = _elastic_directional_loss(model, graph, cfg, rng, stats=info, probe_cache=probe_cache)
            for field, value in info.items():
                key = "elastic_" + field
                total, n = metrics.get(key, (0., 0))
                metrics[key] = (total + value, n + 1)
            key = ("elastic_skip_" if loss is None else "elastic_") + status
            total, n = metrics.get(key, (0., 0))
            metrics[key] = (total + (1. if loss is None else float(loss.detach())), n + 1)
            if loss is not None:
                if status == "relaxed" and "cg_forward_iterations" in info:
                    total, n = metrics.get("elastic_cg_accepted", (0., 0))
                    metrics["elastic_cg_accepted"] = (total + 1., n + 1)
                losses.append(loss)
                if accepted is not None:
                    accepted.append((int(i), status))
    finally:
        for encoder in encoders:
            encoder.train()
    if not losses:
        return None, metrics
    tally("accepted", len(losses))
    weighted = weight * torch.stack(losses).mean()
    metrics.update(elastic_weight=(weight, 1), elastic_objective=(float(weighted.detach()), 1))
    return weighted, metrics


class _StrainTopologyCache:
    """Per-run CPU graph cache for repeated validation probes.

    A deformed point gets its own key. Cache *only* immutable edge arrays
    produced with exactly those Cartesian sites, axes and lattice, in the
    original summation order. No stresses, tensors, responses or solver
    state are reused across updates. Internal line searches keep their
    existing local Verlet lists.
    """
    def __init__(self,max_bytes=12 << 20):
        self.items = collections.OrderedDict()
        self.max_bytes = int(max_bytes)
        self.used = 0

    def lookup(self,g,xyz,lattice,cutoff):
        cell = np.ascontiguousarray(lattice,dtype=np.float64).reshape(3,3)
        numbers = np.asarray(g.atomic_numbers.numpy(),dtype=np.int64).reshape(-1)
        points = np.ascontiguousarray(xyz,dtype=np.float64).reshape(-1,3)
        periodic = tuple(map(bool,g.pbc.reshape(3)))
        key = (float(cutoff),periodic,cell.tobytes(),numbers.tobytes(),points.tobytes())
        item = self.items.get(key)
        if item is not None:
            self.items.move_to_end(key)
            # The caller converts to torch with as_tensor. Give it its own storage.
            return tuple(q.copy() for q in item[1])
        config = SimpleNamespace(positions=points,atomic_numbers=numbers,pbc=periodic,cell=cell.copy())
        data = _configuration_neighbor_topology(config,cutoff=cutoff)
        size = 1024+sum(len(b) for b in key[2:])+sum(a.nbytes for a in data)
        if size<=self.max_bytes:
            while self.used+size>self.max_bytes:
                self.used -= self.items.popitem(last=False)[1][0]
            self.items[key] = (size,tuple(q.copy() for q in data))
            self.used += size
        return data

def _strain_probe(model, graph, *, use_response_terms, step=None, solver_cfg=None, topology=None):
    """Local finite differences on a detached copy. Never change a model parameter.

    In the periodic subspace use Green strain H and F=sqrt(I+2H). Pull
    Cauchy stress back to dE/dH per *reference* measure. This includes the
    prestress correction and avoids engineering-shear factors. For a finite
    cluster test a translation-free internal mode instead of a box strain.
    """
    device, dtype = graph.positions.device, graph.positions.dtype
    g = graph.clone().detach().cpu()
    pos = g.positions.double().numpy()
    cell = g.cell.reshape(3, 3).double().numpy()
    pbc = g.pbc.view(3).numpy().astype(bool)
    periodic = cell[pbc]
    d = len(periodic)
    limits = solver_cfg or TrainConfig(mode="base")
    if d and "elastic_mechanics" in getattr(model, "active_sockets", ()):
        model, g = _elastic_precision_view(model, g)
        device, dtype = next(model.parameters()).device, g.positions.dtype
    h = float(step or (.0005 if dtype == torch.float64 else .01))
    if d and dtype == torch.float64:
        h = _elastic_probe_step(h, limits.elastic_cg_rtol)
    if d == 0:
        direction = pos - pos.mean(0)
        if np.linalg.norm(direction) < 1.e-10:
            return {"status": "no_internal_mode", "dimension": 0}
        direction /= np.linalg.norm(direction)
        modes, measure = [direction], 1.
    else:
        if np.linalg.matrix_rank(periodic) < d:
            return {"status": "singular_periodic_cell", "dimension": d}
        measure = float(np.sqrt(np.linalg.det(periodic @ periodic.T)))
        modes = _periodic_mandel_basis(periodic)
    m = len(modes)
    basis = np.stack(modes)
    eye = np.eye(3)
    def deform(mode, scale):
        if not d:
            return eye, pos + scale * mode
        F = _green_deformation(mode, scale)
        return F, pos @ F.T

    internal_neighbors = _elastic_neighbor_cache(g, pos, cell, model.cfg.r_max, h)

    def evaluate(points, *, stress):
        outputs = []
        # Distinct deformations need distinct topologies. Internal displacements can share a local skin.
        chunk = max(1, min(8, 4096 // max(1, g.edge_index.shape[1]), 512 // max(1, len(pos))))
        for start in range(0, len(points), chunk):
            group = []
            for F, xyz in points[start:start+chunk]:
                lattice = cell@F.T
                neighbors = internal_neighbors(xyz) if F is eye and not stress else None
                if topology is not None and stress and not recenter:
                    neighbors = topology.lookup(g,xyz,lattice,model.cfg.r_max)
                group.append(_strain_sample(g,xyz,lattice,model.cfg.r_max,neighbors=neighbors))
            probes = _TGBatch.from_data_list(group).to(device)
            probes._elastic_probe = start == 0 and stress
            probes._curvature_probe = True
            options = dict(training=False, compute_forces=True, compute_stress=stress,
                           retain_graph=False, use_response_terms=use_response_terms)
            if isinstance(model, MixedGranularityE3GNN):
                options.update(compute_dipole=False, compute_polarizability=False, compute_effective_field=False)
            with torch.enable_grad():
                result = model(probes, **options)
            def values(key):
                a = result[key].detach().cpu().double().numpy()
                if not np.isfinite(a).all():
                    raise FloatingPointError(f"Nonfinite strain probe {key}")
                return a
            energies = values("energy").reshape(-1)
            forces = values("forces").reshape(len(group), -1, 3)
            stresses = values(("", "stress_wire", "stress_sheet", "stress")[d]) if stress else [None]*len(group)
            if stress and d == 2:
                stresses = stresses / _L1_EV_PER_ANGSTROM2_TO_N_PER_M
            head = None
            if start == 0 and stress and "elastic_mechanics" in getattr(model, "active_sockets", ()):
                if use_response_terms or result.get("_ground_auxiliary_native", False):
                    head = values("elastic_tensor")[0]
            for j, (energy, force, sigma) in enumerate(zip(energies, forces, stresses)):
                if stress:
                    F = points[start+j][0]
                    inverse = np.linalg.inv(F)
                    material = np.linalg.det(F) * inverse @ sigma @ inverse.T
                    tangent = np.einsum("aij,ij->a", basis, material)
                else:
                    tangent = np.array([-np.sum(force * direction)]) if not d else None
                outputs.append((energy, force, tangent, head if j == 0 else None))
        return outputs

    # Evaluate the head once on the labelled reference. Compare with the
    # energy minimized over internal coordinates at the *same lattice*.
    # Keep the force and shift on record, including failed continuations.
    recenter = (d and len(pos) > 1 and limits.elastic_relax_radius > 0.
                and _elastic_ion_convention(limits, g) == "relaxed"
                and "elastic_mechanics" in getattr(model, "active_sockets", ()))
    reference, solve, status, stats = None, None, None, {}
    if recenter:
        reference = evaluate([(eye, pos)], stress=True)[0]
        stats["reference_max_force"] = float(np.linalg.norm(reference[1], axis=1).max())
        internal_neighbors = _elastic_neighbor_cache(g, pos, cell, model.cfg.r_max,
                                                       limits.elastic_relax_radius + 2.*h)
        def force_values(group):
            items = evaluate([(eye, x) for x, _ in group], stress=False)
            return torch.from_numpy(np.stack([item[1] for item in items]))
        minima, solves, status = _elastic_internal_minima(
            force_values, pos, cell, periodic, [eye], torch.from_numpy(reference[1]), h, limits, stats)
        if minima is not None:
            pos, solve = minima[0][0], solves[0]
            stats["stationary_mandel"] = True
        else:
            stats["stationary_mandel"] = False

    pairs = list(itertools.combinations(range(m), 2))
    tests = modes + [modes[i] + modes[j] for i, j in pairs]
    points = [(eye, pos)] + [deform(mode, sign*h) for mode in tests for sign in (1, -1)]
    base, *strained = evaluate(points, stress=bool(d))
    plus, minus = strained[::2], strained[1::2]
    second = [(a[0] - 2.*base[0] + b[0]) / (h*h*measure) for a, b in zip(plus, minus)]
    curvature = np.diag(second[:m])
    for (i, j), combined in zip(pairs, second[m:]):
        curvature[i, j] = curvature[j, i] = .5 * (combined - second[i] - second[j])
    jac = np.stack([(a[2]-b[2]) / (2.*h) for a, b in zip(plus[:m], minus[:m])], axis=1)
    clamped = .5 * (jac + jac.T)
    def error(a, b):
        return float(np.max(np.abs(a-b)))
    report = dict(status="measured", dimension=d, modes=m, step=h,
                  unit=("eV/angstrom^2", "eV/angstrom", "eV/angstrom^2", "eV/angstrom^3")[d],
                  energy_curvature_max_abs_error=error(curvature, clamped),
                  stress_reciprocity_max_abs_error=error(jac, jac.T),
                  energy_roundoff_scale=float(np.finfo(pos.dtype if dtype == torch.float64 else np.float32).eps
                                              * max(abs(x[0]) for x in [base, *strained]) / (h*h*measure)))
    if not d:
        report["internal_curvature"] = float(clamped[0, 0])
        return report
    report["clamped_mandel"] = clamped.tolist()
    if base[3] is None:
        report["head_status"] = "inactive"
        return report
    report.update(stats)
    head_tensor = base[3] if reference is None else reference[3]
    head = np.einsum("aij,ijkl,bkl->ab", basis, head_tensor, basis)
    report["head_mandel"] = head.tolist()
    report.update(head_vs_clamped_max_abs=error(head, clamped),
                  head_vs_energy_max_abs=error(head, curvature))
    if recenter and solve is None:
        report["relaxation"] = status
    elif np.linalg.norm(base[1], axis=1).max() > _FORCE_QUIET_EV_A:
        report["relaxation"] = "off_equilibrium"
    else:
        coupling = np.stack([((a[1] @ points[1+2*i][0] - b[1] @ points[2+2*i][0]) / (2.*h)).ravel()
                             for i, (a, b) in enumerate(zip(plus[:m], minus[:m]))], axis=1)
        if solve is not None:
            report["internal_solver"] = ("projected_cg" if len(pos) > limits.elastic_relax_max_atoms else "dense")
            columns = [solve(v) for v in torch.from_numpy(coupling).T]
            report.update(stats)
            if any(column is None for column in columns):
                report["relaxation"] = "recenter_cg_unconverged"
                return report
            softening = coupling.T @ torch.stack(columns, dim=1).numpy() / measure
            relaxed = clamped - .5 * (softening + softening.T)
        elif len(pos) > limits.elastic_relax_max_atoms:
            def action(v):
                points_uv = _elastic_hvp_points(pos, v, h)
                if points_uv is None:
                    return torch.zeros_like(v)
                positive, negative, step_q = points_uv
                a, b = evaluate([(eye, positive), (eye, negative)], stress=False)
                return torch.from_numpy(((b[1]-a[1]) / (2.*step_q)).ravel())
            rhs = torch.from_numpy(coupling)
            solutions = []
            report["internal_solver"] = "projected_cg"
            report["cg_iterations"], report["cg_residual"] = [], []
            for column in rhs.T:
                solution, status, iters, residual = _elastic_cg(
                    action, column, max_iter=limits.elastic_cg_max_iter, rtol=limits.elastic_cg_rtol,
                    rotation=_wire_rotation(pos, periodic))
                report["cg_iterations"].append(iters)
                report["cg_residual"].append(residual)
                if solution is None:
                    report["relaxation"] = status
                    return report
                solutions.append(solution)
            stable, report["cg_probe_iterations"] = _elastic_stability_probe(
                action, pos, periodic, limits.elastic_cg_max_iter)
            if not stable:
                report["relaxation"] = "unstable_or_soft"
                return report
            softening = (rhs.T @ torch.stack(solutions, dim=1)).numpy() / measure
            relaxed = clamped - .5 * (softening + softening.T)
        else:
            report["internal_solver"] = "dense"
            hessian = np.zeros((pos.size, pos.size))
            if len(pos) > 1:
                displacements = [(eye, pos + sign*h*v.reshape(pos.shape))
                                 for v in np.eye(pos.size) for sign in (1, -1)]
                moved = evaluate(displacements, stress=False)
                hessian = np.stack([((b[1]-a[1]) / (2.*h)).ravel()
                                    for a, b in zip(moved[::2], moved[1::2])], axis=1)
            relaxed = _relaxed_stiffness(clamped, hessian, coupling, measure, pos, periodic)
        report["relaxation"] = "unstable_or_soft" if relaxed is None else "harmonic"
        if relaxed is not None:
            report["head_vs_relaxed_max_abs"] = error(head, relaxed)
            report["relaxed_mandel"] = relaxed.tolist()
    return report


class _MechanicalValidation:
    """Unweighted physical errors on observed components, grouped by provenance and periodic rank."""

    def __init__(self, *, report_nonfinite=False, solver_cfg=None, topology=None):
        self.topology = topology
        self.solver_cfg = solver_cfg
        self.rows = {}
        self.strain_checks = {}
        self.curvature_checks = {}
        self.force_ranges = {}
        self.report_nonfinite = report_nonfinite

    def curvature_metrics(self):
        scores, raw = [], []
        for rank in self.curvature_checks.values():
            for record in rank:
                scores.append(record["discrepancy"])
                if "sheet_mae" in record:
                    raw.append(record["sheet_mae"])
        metrics = {}
        if scores:
            metrics["elastic_pes_discrepancy"] = [sum(scores), len(scores)]
        if raw:
            metrics["pes_stiffness_sheet_mae"] = [sum(raw), len(raw)]
        return metrics

    def _score_curvature(self, graph, entry):
        """Symmetric, bounded constitutive errors in a common Mandel frame.

        A failed solve must not remove a difficult case from the denominator.
        Only a successful stationary calculation supplies a physical MAE.
        """
        mode = _elastic_ion_convention(self.solver_cfg, graph)
        report = dict(sample_id=entry["sample_id"], ion_mode=mode, discrepancy=1.,
                      status=entry.get("relaxation", entry["status"]) if mode == "relaxed" else entry["status"])
        name = mode + "_mandel"
        if name not in entry or "head_mandel" not in entry:
            return report
        pes, head = np.asarray(entry[name]), np.asarray(entry["head_mandel"])
        def relative(x, y):
            return float(np.linalg.norm(x-y)/max(1.e-15, np.linalg.norm(x)+np.linalg.norm(y)))
        report["head_vs_pes"] = report["discrepancy"] = relative(pes, head)
        mask = getattr(graph, "stiffness_sheet_mask", None)
        if entry["dimension"] == 2 and mask is not None and bool(mask.any()):
            obs = mask.detach().cpu().numpy().astype(bool).reshape(pes.shape)
            ref = graph.stiffness_sheet.detach().cpu().numpy().reshape(pes.shape)[obs]
            y = pes[obs]*_L1_EV_PER_ANGSTROM2_TO_N_PER_M
            report["sheet_mae"] = float(np.mean(abs(y-ref)))
            report["pes_vs_target"] = relative(y, ref)
            report["discrepancy"] = .5*(report["head_vs_pes"]+report["pes_vs_target"])
        for key in ("reference_max_force", "recenter_shift", "recenter_force"):
            if key in entry:
                report[key] = entry[key]
        return report

    def probe(self, model, batch, *, use_response_terms):
        # Keep the legacy sentinel per rank. An optional fixed validation
        # subset also tests a specified constitutive law at its own minimum.
        limit = int(getattr(self.solver_cfg, "elastic_validation_samples", 0))
        if "elastic_mechanics" not in getattr(model, "active_sockets", ()):
            limit = 0
        if (not isinstance(model, DualLayerFieldModel) or model.training
                or (not limit and len(self.strain_checks) == 4) or not hasattr(batch, "get_example")):
            return
        ranks = batch.pbc.reshape(-1, 3).sum(1).tolist()
        sizes = batch.ptr.diff().tolist()
        for i, (rank, size) in enumerate(zip(ranks, sizes)):
            key = f"{int(rank)}D"
            sentinel = key not in self.strain_checks and (rank or size >= 2)
            score = rank and len(self.curvature_checks.get(key, ())) < limit
            if not (sentinel or score):
                continue
            graph = batch.get_example(i)
            if score:
                mask = getattr(graph, "stiffness_sheet_mask", None)
                labelled = int(rank) == 2 and mask is not None and bool(mask.any())
                score = labelled or getattr(graph, "elastic_ion_mode", None) in ("relaxed", "clamped")
            if not (sentinel or score):
                continue
            try:
                entry = _strain_probe(model, graph, use_response_terms=use_response_terms,
                                      solver_cfg=self.solver_cfg, topology=self.topology)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                entry = {"status": "invalid_probe", "reason": str(exc)}
            entry.update(sample_id=str(getattr(graph, "sample_id", i)))
            if sentinel:
                self.strain_checks[key] = entry
            if score:
                self.curvature_checks.setdefault(key, []).append(self._score_curvature(graph, entry))

    @torch.no_grad()
    def observe(self, batch, out, *, forces, stress):
        names = [name for name in _STRESS_BALANCE_LABELS if (forces if name == "forces" else stress)
                 and out.get(name) is not None and _batch_has_label(batch, name)]
        if not names:
            return
        def array(value):
            return value.detach().cpu().numpy()
        ptr = array(batch.ptr)
        pbc = array(batch.pbc.reshape(-1, 3))
        cell = array(batch.cell.reshape(-1, 3, 3))
        pos, numbers = array(batch.positions), array(batch.atomic_numbers)
        ids = _batch_structure_ids(batch)
        parents = getattr(batch, "parent_id", None) or ids
        kinds = getattr(batch, "configuration_type", None) or ["unknown"] * len(ids)
        references = getattr(batch, "energy_reference", None) or [""] * len(ids)
        conditions = [array(v).reshape(len(ids), -1) for name in ("field", "total_charge")
                      if (v := getattr(batch, name, None)) is not None]
        spins = getattr(batch, "spins", None)
        spins = array(spins) if spins is not None else None
        signatures = []
        for i, uid in enumerate(ids):
            nodes = slice(ptr[i], ptr[i + 1])
            digest = hashlib.sha256(json.dumps([parents[i], uid, references[i]]).encode())
            # Compare common FP32 input precision across backends; accumulate errors in FP64.
            for values in (numbers[nodes], pos[nodes], cell[i], pbc[i], *(v[i] for v in conditions)):
                digest.update(np.asarray(values, dtype="<f4").tobytes())
            if spins is not None:
                digest.update(np.asarray(spins[nodes], dtype="<f4").tobytes())
            signatures.append(digest)
        for name in names:
            pred = out[name].detach()
            target = getattr(batch, name).reshape_as(pred).to(pred)
            atomic = name == "forces"
            weights = _expanded_property_weight(batch, name, pred, atomwise=atomic)
            if name in _DIMENSIONAL_STRESS_TARGETS:
                pred, eligible = _dimensional_stress_components(name, pred, batch)
                target, _ = _dimensional_stress_components(name, target, batch)
                weights = weights * eligible
            elif name == "stress":
                weights = weights * _volume_stress_mask(batch, pred)
                pred, target = map(_symmetric_tensor_components, (pred, target))
            ref, est, valid = array(target), array(pred), array(weights) > 0
            for i, parent in enumerate(parents):
                sl = slice(ptr[i], ptr[i+1]) if atomic else slice(i, i+1)
                mask = valid[sl]
                if not mask.any():
                    continue
                x, y = ref[sl][mask], est[sl][mask]
                key = (str(parent), int(pbc[i].sum()), _configuration_kind(kinds[i]))
                signature = signatures[i].copy()
                signature.update(mask.tobytes())
                self._add((*key, name), x, y, signature)
                if atomic:
                    norms = np.linalg.norm(x, axis=-1)
                    band = ("quiet" if norms.max() <= _FORCE_QUIET_EV_A else
                            "large" if norms.max() >= _FORCE_LARGE_EV_A else "intermediate")
                    self._add((key[1], band, name), x, y, signature, rows=self.force_ranges)
                    high = norms >= _FORCE_LARGE_EV_A
                    if high.any():
                        signature.update(high.tobytes())
                        self._add((*key, "forces_ge_0.5"), x[high], y[high], signature)

    def _add(self, key, x, y, signature, *, rows=None):
        if rows is None:
            rows = self.rows
        x, y = np.asarray(x, dtype="<f8").ravel(), np.asarray(y, dtype="<f8").ravel()
        measured = np.isfinite(x)
        if self.report_nonfinite:
            measured &= np.isfinite(y)
        if not measured.any():
            return
        digest = signature.copy()
        digest.update(measured.tobytes())
        x, y = x[measured], y[measured]
        if not np.isfinite(y).all():
            raise FloatingPointError(f"Non-finite mechanical prediction for {key}")
        err = y - x
        # Additive, multiplicity-sensitive digest makes coverage independent of batching/order.
        digest.update(np.asarray(x, dtype="<f4").tobytes())
        increment = int.from_bytes(digest.digest(), "big")
        sums, fingerprint = rows.get(key, (np.zeros(9), 0))
        sums += (1, x.size, np.abs(err).sum(), x.sum(), y.sum(), x @ x, x @ y, err @ err, np.abs(x).sum())
        rows[key] = sums, (fingerprint + increment) % (1 << 256)

    @staticmethod
    def _record(rank, kind, name, sums, fingerprint):
        samples, count, absolute, sx, sy, sxx, sxy, squared, baseline = sums
        variance = sxx - sx * sx / count
        measurable = variance > np.finfo(float).eps * max(sxx, 1e-300) * 8.
        return dict(dimension=rank, configuration_type=kind, observable=name,
                    unit=VALIDATION_METRIC_UNITS["forces" if name.startswith("forces") else name],
                    structures=int(samples), components=int(count), mae=float(absolute / count),
                    zero_baseline_mae=float(baseline / count),
                    mae_over_zero_baseline=float(absolute / baseline) if baseline > 0 else None,
                    slope=float((sxy - sx * sy / count) / variance) if measurable else None,
                    r2=float(1. - squared / variance) if measurable else None,
                    coverage_digest=f"{fingerprint:064x}")

    def report(self):
        totals = {name: {} for name in ("by_group", "by_dimension", "non_equilibrium")}
        parents = []
        for (parent, rank, kind, name), (sums, fingerprint) in sorted(self.rows.items()):
            parents.append(dict(parent_id=parent, **self._record(rank, kind, name, sums, fingerprint)))
            groups = [("by_group", kind), ("by_dimension", "all")]
            if kind in ("non_equilibrium", "displacement", "strain", "thermal"):
                groups.append(("non_equilibrium", "non_equilibrium"))
            for level, label in groups:
                key = rank, label, name
                v, h = totals[level].get(key, (np.zeros(9), 0))
                totals[level][key] = v + sums, (h + fingerprint) % (1 << 256)
        return {"by_parent": parents, "strain_consistency": self.strain_checks,
                "curvature_validation": self.curvature_checks,
                "force_range_thresholds_ev_per_angstrom": [_FORCE_QUIET_EV_A, _FORCE_LARGE_EV_A],
                "by_force_range": [self._record(*k, *v) for k, v in sorted(self.force_ranges.items())],
                **{level: [self._record(*k, *v) for k, v in sorted(rows.items())]
                                         for level, rows in totals.items()}}


def _compare_base_mechanics(current, baseline):
    """Compare MAEs only for the same physical labels, structures and units."""
    if not baseline:
        return {"status": "base_reference_unavailable"}
    result = {}
    matched = 0
    available = 0
    for level in ("by_dimension", "non_equilibrium", "by_group", "by_parent"):
        def key(row):
            return (row.get("parent_id"), row["dimension"], row["configuration_type"], row["observable"])
        previous = {key(row): row for row in baseline.get(level, [])}
        comparisons = []
        available += len(previous.keys() | {key(row) for row in current[level]})
        for row in current[level]:
            base = previous.get(key(row))
            if not base or any(row[k] != base[k] for k in ("coverage_digest", "components", "structures", "unit")):
                continue
            delta = row["mae"] - base["mae"]
            comparisons.append({**row, "base_mae": base["mae"], "delta_mae": delta,
                                "base_slope": base["slope"], "base_r2": base["r2"],
                                "change_percent": 100. * delta / base["mae"] if base["mae"] > 0. else None})
        matched += len(comparisons)
        result[level] = comparisons
    status = "no_matching_coverage" if not matched else "matched" if matched == available else "partial_coverage"
    return dict(status=status, matched_groups=matched, unmatched_groups=available - matched, **result)


def _collect_gap_validation(records, out, batch, model, by_method=None):
    if "linear_optics_rpa" not in getattr(model, "active_sockets", ()):
        return
    fundamental = out.get("fundamental_gap_pos_ev")
    if fundamental is None:
        return
    target, mask = _gap_ground_truth(batch, fundamental)
    if target is None:
        return
    zero, positive = _gap_classes_tensor(target, mask)
    valid = zero | positive
    values = torch.stack((target, fundamental.reshape(-1), out["zero_gap_prob"].reshape(-1))).detach()
    if valid.any():
        records.append(values[:, valid].cpu().numpy())
    if by_method is not None:
        observed = valid
        methods = getattr(batch, "gap_method", None) or ["unknown"] * len(target)
        labels = np.asarray([str(method).strip() or "unknown" for method in methods])[observed.cpu().numpy()]
        data = values[:, observed].cpu().numpy()
        for method in np.unique(labels):
            by_method.setdefault(str(method), []).append(data[:, labels == method])


def _gap_validation_report(records, threshold=0.5, *, calibrate=False):
    if not records:
        return {}
    target, fundamental, probability = np.concatenate(records, axis=1)
    zero = target == 0.
    positive = ~zero
    near_zero = positive & (target < 0.25)
    both_classes = zero.any() and positive.any()
    if calibrate and both_classes:
        # Compare integer numerators of balanced accuracy and the near-gap
        # false-positive rate. Exact ties prefer the grid point nearest .50,
        # then the higher threshold, independently of floating-point roundoff.
        nz, np_ = int(zero.sum()), int(positive.sum())
        def rank(index):
            predicted = probability >= index / 100.
            tp = int(np.count_nonzero(predicted & zero))
            tn = int(np.count_nonzero(~predicted & positive))
            fp_near = int(np.count_nonzero(predicted & near_zero))
            return tp * np_ + tn * nz, -fp_near, -abs(index - 50), index
        threshold = max(range(15, 86), key=rank) / 100.
    predicted_zero = probability >= threshold
    point = np.where(predicted_zero, 0., fundamental)
    result = {"gap_threshold": threshold, "gap_brier": float(np.mean((probability - zero) ** 2))}
    if zero.any():
        result["zero_gap_recall"] = float(predicted_zero[zero].mean())
        result["zero_gap_fnr"] = 1. - result["zero_gap_recall"]
    if positive.any():
        result["gap_pos_mae"] = float(np.abs(fundamental[positive] - target[positive]).mean())
        result["pos_gap_fpr"] = float(predicted_zero[positive].mean())
        result["pos_gap_specificity"] = 1. - result["pos_gap_fpr"]
    if both_classes:
        negative_scores = np.sort(probability[positive])
        lower = np.searchsorted(negative_scores, probability[zero], side="left")
        upper = np.searchsorted(negative_scores, probability[zero], side="right")
        result["gap_roc_auc"] = float(np.mean((lower + upper) / (2 * len(negative_scores))))
    for name, selected in (("zero", zero), ("near_zero", near_zero), ("wide", target >= 0.25)):
        if selected.any():
            result[f"gap_{name}_mae"] = float(np.abs(point[selected] - target[selected]).mean())
    return result


def _gap_bin_report(by_method, threshold):
    def summarize(chunks):
        target, positive, probability = np.concatenate(chunks, axis=1) if chunks else np.empty((3, 0))
        error = np.abs(np.where(probability >= threshold, 0., positive) - target)
        wide = error[(target >= 3.) & (target <= 8.)]
        return {name: {"mae": float(values.mean()) if values.size else None, "count": values.size, "unit": "eV"}
                for name, values in (("all", error), ("3_to_8_ev", wide))}
    report = summarize([chunk for chunks in by_method.values() for chunk in chunks])
    report["by_method"] = {name: summarize(chunks) for name, chunks in sorted(by_method.items())}
    return report


def _model_gap_calibration(model):
    prior = getattr(getattr(model, "optical", None), "prior", None)
    if prior is None:
        return {}
    return {"threshold": prior.threshold, "temperature": prior.temperature,
            "carrier_threshold": prior.carrier_threshold}


def _set_model_gap_calibration(model, calibration):
    prior = getattr(getattr(model, "optical", None), "prior", None)
    if prior is not None:
        prior.set_calibration(calibration)
        engine = mlx_engine_of(model)
        if engine is not None:
            engine.spec.gap_threshold = prior.threshold
            engine.spec.gap_temperature = prior.temperature
            engine.spec.carrier_threshold = prior.carrier_threshold


class _MLXOpticalObjective(torch.autograd.Function):
    """Native scalar objective with cotangents returned to the training bridge."""

    @staticmethod
    def forward(ctx, objective, *inputs):
        dtype, device = inputs[0].dtype, inputs[0].device
        native_dtype = mx.float64 if dtype == torch.float64 else mx.float32
        with MLXEngine._Scope(MLXEngine.device_for(native_dtype)):
            arrays = [_mlx_to_mx(value) for value in inputs]
            if any(ctx.needs_input_grad[1:]):
                # A scalar has a single pullback direction. Reuse the
                # primal reductions and release the tape before the next
                # spectrum. The outer cotangent is applied exactly once.
                (value,), gradients = mx.vjp(lambda *xs: [objective(*xs)], arrays,
                                             [mx.array(1., dtype=native_dtype)])
                needed = ctx.needs_input_grad[1:]
                mx.eval(value, *(g for g, flag in zip(gradients, needed) if flag))
                ctx.save_for_backward(*(_mlx_to_torch(g, dtype, device).reshape(x.shape) if flag else None
                                        for g, x, flag in zip(gradients, arrays, needed)))
            else:
                value = objective(*arrays)
            return _mlx_to_torch(value, dtype, device).reshape(())

    @staticmethod
    def backward(ctx, grad_output):
        return (None, *(g * grad_output if g is not None else None for g in ctx.saved_tensors))
