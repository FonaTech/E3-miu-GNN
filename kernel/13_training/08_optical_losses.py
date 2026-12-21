

def _huber_elements(residual, beta, xp):
    magnitude = xp.abs(residual)
    return xp.where(magnitude < beta, .5 * xp.clip(residual, -beta, beta) ** 2 / beta,
                    magnitude - .5 * beta)


def _optical_sample_cap(loss, cap, xp):
    return cap * xp.tanh(loss / cap) if cap > 0 else loss


def _optical_smooth_l1(prediction, target, beta=1., *, log_gap=False, mix_log_beta=None, cap=0.):
    def objective(value, reference, xp):
        if log_gap:
            value, reference = xp.log1p(value), xp.log1p(reference)
        loss = _huber_elements(value - reference, beta, xp)
        if mix_log_beta is not None:
            residual = xp.log1p(value) - xp.log1p(reference)
            loss = .5 * (loss + _huber_elements(residual, mix_log_beta, xp))
        return xp.mean(_optical_sample_cap(loss, cap, xp))

    if compute_engine() == "mlx":
        return _MLXOpticalObjective.apply(lambda value: objective(value, _mlx_to_mx(target), mx), prediction)
    return objective(prediction, target, torch)


def _carrier_log_score(error_logit, cap, xp):
    """Capped binary log score with the same population minimum as BCE.

    For a signed error logit x, r=sigmoid(x) is the predicted probability
    of the wrong class. Pass BOTH Bernoulli laws through the same binary
    symmetric channel d=sigmoid(-cap). The loss is
    KL(d || d+(1-2d)r)/(1-2d). It ranges from zero to cap. Applying tanh
    to BCE alone instead moves the optimum of an imbalanced population.
    """
    def softplus(x):
        if xp is torch:
            return torch.logaddexp(x, torch.zeros_like(x))
        if not _mlx_is_f64(x):
            return mx.logaddexp(x, 0.)
        return mx.where(x > 0., x, 0.) + mx.log1p(_mlx_exp(mx.where(x > 0., -x, x)))
    if cap <= 0.:
        return softplus(error_logit)
    if cap < 2.:
        # In the low-cap limit the two softplus differences nearly
        # cancel. Use the same KL in symmetric coordinates instead.
        u = xp.tanh(.5*error_logit)
        if cap < 1.e-7:
            return .25*cap*(1.+u)**2
        a = math.tanh(.5*cap)
        correction = xp.log1p((a*a/(1.-a*a))*(1.-u*u))/a
        value = .5*(cap+xp.log1p(a*u)-xp.log1p(-a*u)-correction)
        return xp.maximum(value, xp.zeros_like(value))
    def bounded(x):
        # softplus(x)-softplus(x-cap), stable even for x >> cap.
        high = x > .5*cap
        t = xp.where(high, cap-x, x)
        left = softplus(t)-softplus(t-cap)
        return xp.where(high, cap-left, left)
    tail = math.exp(-cap)
    value = (bounded(error_logit)-tail*bounded(error_logit+cap))/(-math.expm1(-cap))
    return xp.maximum(value, xp.zeros_like(value))


def _gap_supervision(fundamental, logit, onset, target, mask, *, zero_probability=None, cap=0.):
    fundamental = fundamental.reshape(-1)
    target = target.to(fundamental).reshape_as(fundamental)
    zero, positive = _gap_classes_tensor(target, mask)
    valid = zero | positive
    terms = {}
    if positive.any():
        pos = _optical_smooth_l1(fundamental[positive], target[positive], beta=.25,
                                 mix_log_beta=.15, cap=cap)
        terms["w_gap_pos"] = (pos, int(positive.sum()))
    if logit is not None and valid.any():
        logit = logit.reshape_as(fundamental)
        # p_metal also controls screening. Equal weights per class
        # make an uninformative head learn p=1/2 at any prevalence and
        # change its gradient when the same observations are regrouped.
        # Preserve per-class diagnostics and balanced decision calibration.
        class_terms, n = [], 0
        for label, selected in (("metal", zero), ("insulator", positive)):
            count = int(selected.sum())
            if count:
                x = logit[selected]
                if label == "metal":
                    x = -x
                if compute_engine() == "mlx":
                    bce = _MLXOpticalObjective.apply(lambda y: mx.mean(_carrier_log_score(y, cap, mx)), x)
                else:
                    bce = _carrier_log_score(x, cap, torch).mean()
                class_terms.append(count*bce)
                n += count
                terms["optical_prior_" + label + "_bce"] = (bce, count)
        terms["w_zero_gap"] = (torch.stack(class_terms).sum()/n, n)
        if onset is not None:
            edge = onset.reshape_as(fundamental)[valid]
            probability = (logit.detach().sigmoid() if zero_probability is None
                           else zero_probability.detach().reshape_as(logit))[valid]
            if compute_engine() == "mlx":
                def onset_objective(gap, edge):
                    return mx.mean(_optical_sample_cap((1. - _mlx_to_mx(probability)) * mx.maximum(gap - edge, 0.), cap, mx))

                hinge = _MLXOpticalObjective.apply(onset_objective, fundamental[valid], edge)
            else:
                hinge = _optical_sample_cap((1. - probability) * (fundamental[valid] - edge).relu(), cap, torch).mean()
            terms["w_optical_onset_consistency"] = (hinge, int(valid.sum()))
    return terms


def _subgap_interband_absorption_loss(rpa_interband, energy_grid, onset_gap, zero_prob=None,
                                      valid_mask=None, *, cap=0., margin_ev=0.25, width_ev=0.05,
                                      reference=None, observed=None, static=None, dimension=None):
    """Excess interband absorption over the observed finite-linewidth tail.

    Use a detached vertical threshold (or a conservative fundamental bound).
    Closing the predicted gap or becoming metallic cannot lower the loss by
    moving its integration window in the backward pass. Never clip the
    retarded response itself. For complete data the trace is invariant under orthogonal transformations.
    """
    if rpa_interband is None or energy_grid is None or onset_gap is None:
        return None, 0
    x = rpa_interband
    if x.ndim != 5 or x.shape[1] < 2:
        return None, 0
    b, n = x.shape[:2]
    if width_ev <= 0. or margin_ev < 0.:
        raise ValueError("Subgap width must be positive and its margin nonnegative")
    def field(v):
        return torch.as_tensor(v, device=x.device, dtype=x.dtype).detach().reshape(-1).expand(b)
    with torch.no_grad():
        w = torch.as_tensor(energy_grid, device=x.device, dtype=x.dtype).reshape(-1, n).expand(b, n)
        gap = field(onset_gap)
        ins = (1. - field(0. if zero_prob is None else zero_prob)).clamp(0., 1.)
        rows = torch.isfinite(gap) & (gap > 0.) & (ins > 0.)
        if valid_mask is not None:
            rows &= field(valid_mask) > 0.
        # Trapezoids exist only on intervals actually covered by each
        # diagonal. Do not interpolate a missing bin or count a dc-only row.
        target = x.new_zeros((b, n, 3)) if reference is None else torch.as_tensor(
            reference, device=x.device, dtype=x.dtype).reshape_as(x)[..., 1].diagonal(dim1=-2, dim2=-1)
        seen = torch.isfinite(target)
        if observed is not None:
            seen &= torch.as_tensor(observed, device=x.device, dtype=torch.bool).reshape_as(x)[..., 1].diagonal(dim1=-2, dim2=-1)
        dw = (w[:, 1:]-w[:, :-1]).abs()
        common = seen[:, :-1] & seen[:, 1:]
        area = .5 * dw[..., None] * common
        gate = torch.sigmoid((gap[:, None] - margin_ev - w) / width_ev)
        # Im(alpha) vanishes at omega=0. Keep its quadrature weight so
        # refining the grid converges to the same physical integral.
        gate = torch.where(w >= 0., gate, 0.)
        coeff = torch.nn.functional.pad(area, (0, 0, 1, 0)) + torch.nn.functional.pad(area, (0, 0, 0, 1))
        coeff = coeff * gate[..., None]
        mass = coeff.sum((1, 2))
        eligible = (seen & (coeff > 0.) & (w[..., None] > 0.) &
                    (w[..., None] < gap[:, None, None])).any(dim=(1,2))
        rows &= eligible & (mass > 0.)
        if not bool(rows.any()):
            return None, 0
        if static is not None:
            dc = torch.as_tensor(static, device=x.device, dtype=x.dtype).reshape(b, 3, 3)
        else:
            index = w.abs().argmin(1)
            dc = x[torch.arange(b, device=x.device), index, :, :, 0]
            dc = torch.where((w.abs().amin(1) <= 1.e-8)[:, None, None], dc, 0.)
        trace = dc.diagonal(dim1=-2, dim2=-1).mean(-1)
        if dimension is not None:
            trace = trace - (field(dimension) == 3).to(trace)
        scale = trace.abs().clamp_min(1.)
        # A minimum *energy*, not a fictitious extra grid point. It
        # attenuates windows that are narrower than the soft edge itself.
        axes = (coeff.sum(1) > 0.).sum(1)
        denom = torch.maximum(mass, axes.to(mass) * width_ev) * scale
        coeff = coeff[rows] * (ins[rows]/denom[rows])[:, None, None]
        baseline = torch.where(seen[rows], target[rows], 0.)
        baseline = torch.where((coeff*baseline).sum(-1, keepdim=True) > 0., baseline, 0.)
    values = x[..., 1].diagonal(dim1=-2, dim2=-1)[rows]
    def objective(y, c, base, xp):
        excess = xp.sum(xp.where(c > 0., y - base, 0.) * c, axis=-1)
        # Match the zero subgradient of ReLU at exact agreement.
        term = xp.sum(xp.where(excess > 0., excess, 0.), axis=1)
        return xp.mean(_optical_sample_cap(term, cap, xp))
    if compute_engine() == "mlx":
        result = _MLXOpticalObjective.apply(
            lambda y: objective(y, _mlx_to_mx(coeff), _mlx_to_mx(baseline), mx), values)
    else:
        result = objective(values, coeff, baseline, torch)
    return result, len(values)


def _interband_onset_term(out, batch, cfg, shared_axis, grid, target, observed, dimensions):
    """Choose the RPA reference without borrowing a spinor gap for scalar IPA."""
    spec = out.get("rpa_interband_observable_spectrum",out.get("rpa_interband_spectrum"))
    if spec is None:
        return None, 0
    anchors = _spectral_anchors(batch, out, cfg, "rpa", dimensions, teacher=True,
                                shared_axis=shared_axis)
    return _subgap_interband_absorption_loss(
        spec, grid, anchors["direct_gap"], anchors["p_metal"], cap=cfg.optical_sample_loss_cap,
        reference=target, observed=observed, static=out.get("linear_observable_dc",out.get("static_polarizability_reduced")),
        dimension=dimensions)


VALIDATION_METRIC_UNITS.update({
    f"{name}_mae": VALIDATION_METRIC_UNITS[name] for name in _SUPPLEMENT_TARGETS
})
VALIDATION_METRIC_UNITS.update({
    "gap_3_8_ev_mae": "eV", "band_gap_mae": "eV", "gap_pos_mae": "eV", "zero_gap_fnr": "fraction",
    "pos_gap_fpr": "fraction", "gap_brier": "dimensionless",
})


def _masked_optical_huber(prediction, target, mask, label, huber_scale, batch, cfg, *, dimensions=None):
    """Reduce within each structure before capping. Preserve observed-component weights."""
    scale = None
    if label in POLARIZABILITY_ASINH_SCALES:
        defaults = POLARIZABILITY_ASINH_SCALES[label]
        configured = getattr(cfg, "polarizability_asinh_scales", None) or {}
        overrides = {int(d): float(v) for d, v in configured.get(label, {}).items()}
        scales = prediction.new_tensor([overrides.get(d, defaults[d]) for d in range(4)])
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError(f"{label} asinh scales must be finite and positive")
        if dimensions is None:
            dimensions = _optical_loss_dimensions(batch, prediction)
        scale = scales[dimensions.long()].reshape(-1, 1)
    cap = float(cfg.optical_sample_loss_cap)

    def objective(value, ref, observed, compression, xp):
        value = xp.where(observed, value, 0.)
        ref = xp.where(observed, ref, 0.)
        difference = value - ref
        if compression is not None:
            difference = compression * (xp.arcsinh(value / compression) - xp.arcsinh(ref / compression))
        residual = difference / huber_scale
        if label == "binding_energy_areal":
            # Smooth global asinh compression removes the |ref| = _M2D_BINDING_TAIL
            # jump while keeping near-linear sensitivity for small binding energies
            # (<< 50 meV/A^2) and smooth logarithmic damping in the large-energy tail.
            b_scale = 50.0
            difference = b_scale * (xp.arcsinh(value / b_scale) - xp.arcsinh(ref / b_scale))
            residual = difference / huber_scale
        counts = xp.sum(observed, axis=1)
        if label == "stiffness_sheet":
            # Mandel coordinates are orthonormal. Huber on the Frobenius
            # RMS is invariant under a change of in-plane axes, whereas
            # nine separately clipped components have a preferred frame.
            mean_sq = xp.sum(residual * residual, axis=1) / xp.where(counts > 0, counts, 1)
            rms = xp.sqrt(xp.where(mean_sq > 1., mean_sq, 1.))
            per_sample = xp.where(mean_sq > 1., rms - .5, .5 * mean_sq)
            return xp.sum(_optical_sample_cap(per_sample, cap, xp) * counts) / xp.sum(counts)
        element = _huber_elements(residual, 1., xp)
        per_sample = xp.sum(element, axis=1) / xp.where(counts > 0, counts, 1)
        return xp.sum(_optical_sample_cap(per_sample, cap, xp) * counts) / xp.sum(counts)

    shape = (prediction.shape[0], -1)
    prediction, target, mask = (t.reshape(shape) for t in (prediction, target, mask))
    if compute_engine() == "mlx":
        def native(value):
            return objective(value, _mlx_to_mx(target), _mlx_to_mx(mask),
                             None if scale is None else _mlx_to_mx(scale), mx)
        return _MLXOpticalObjective.apply(native, prediction)
    return objective(prediction, target, mask, scale, torch)


def _supplement_target_loss(out: Dict[str, torch.Tensor], batch: Any,
                            cfg: "TrainConfig", model: Any, diagnostics=None,
                            ) -> "Tuple[List[torch.Tensor], Dict[str, Tuple[float, int]]]":
    """Masked Huber objectives of the five supplement heads.

    Ionic and relaxed polarizability first use rank-specific asinh compression.
    Each residual is divided by its label scale and passed to a unit Huber,
    so ``scale`` is the crossover between quadratic and linear. The bilayer
    binding uses smooth global ``50 * asinh(x / 50)`` compression (meV/A^2).
    ``optical_<label>`` reports the objective and ``<label>_mae`` the raw
    MAE in label units, as (sum, count) pairs.
    """
    terms: List[torch.Tensor] = []
    metrics: Dict[str, Tuple[float, int]] = {}
    base_mode = str(getattr(cfg, "mode", "joint")).strip().lower() == "base"
    # A base-mode batch feeds both ground heads from one auxiliary pass.
    auxiliary: Optional[Dict[str, torch.Tensor]] = None
    auxiliary_batch: Optional[int] = None
    for label, spec in _SUPPLEMENT_TARGETS.items():
        weight = float(getattr(cfg, spec.weight, 0.0))
        target = getattr(batch, label, None)
        mask = getattr(batch, label + "_mask", None)
        if weight <= 0.0 or target is None or mask is None:
            continue
        prediction = out.get(spec.output)
        native = bool(out.get("_ground_auxiliary_native", False))
        if (base_mode and spec.ground and not native and model is not None
                and hasattr(model, "ground_auxiliary")):
            # Compatibility with Base callers that did not request ground heads in forward.
            if auxiliary is None or auxiliary_batch != id(batch):
                auxiliary = model.ground_auxiliary(batch)
                auxiliary_batch = id(batch)
            prediction = auxiliary[spec.output]
        if prediction is None:
            continue
        target = torch.as_tensor(target, dtype=prediction.dtype,
                                 device=prediction.device).reshape_as(prediction)
        mask = torch.as_tensor(mask, dtype=torch.bool,
                               device=prediction.device).reshape_as(prediction)
        mask = (diagnostics.observed_components(label, mask, prediction, target) if diagnostics is not None
                else mask & torch.isfinite(target))
        count = int(mask.sum())
        if count == 0:
            continue
        term = _masked_optical_huber(prediction, target, mask, label, spec.scale, batch, cfg)
        terms.append(weight * term)
        # count is the number of valid components; batches is added by the caller.
        metrics[f"optical_{label}"] = (float(term.detach()) * count, count)
        absolute = (prediction.detach()[mask] - target[mask]).abs().sum()
        metrics[f"{label}_mae"] = (float(absolute), count)
        if label in ("ionic_polarizability_reduced", "relaxed_polarizability_reduced"):
            rank_keys = _IONIC_REDUCED_MAE_KEYS if label == "ionic_polarizability_reduced" else _RELAXED_REDUCED_MAE_KEYS
            with torch.no_grad():
                dims = _optical_loss_dimensions(batch, prediction).long()
                bins = (dims[:, None] == torch.arange(4, device=prediction.device)).to(prediction.dtype)
                err = torch.where(mask, (prediction.detach() - target).abs(), 0.).flatten(1).sum(1)
                nobs = mask.flatten(1).sum(1)
                table = torch.stack(((bins * err[:, None]).sum(0), (bins * nobs[:, None]).sum(0)))
                for rkey, (total, size) in zip(rank_keys, table.T.cpu().tolist()):
                    if size:
                        metrics[rkey] = (float(total), int(size))
    return terms, metrics


def _combine_gap_bce_statistics(metrics):
    classes = [metrics[name] for name in ("optical_prior_metal_bce", "optical_prior_insulator_bce")
               if name in metrics and metrics[name][1] > 0]
    if classes:
        count = sum(count for _, count in classes)
        total = sum(part for part, _ in classes)
        metrics["optical_prior_balanced_bce"] = (sum(part/n for part, n in classes), len(classes))
        metrics["optical_zero_gap"] = (total, count)
        metrics["optical_prior"] = (total, count)


def _weighted_optical_terms(metrics, cfg):
    reduced = getattr(cfg, "w_static_polarizability_reduced", None)
    weights = {
        "ipa_rpa": getattr(cfg, "w_optical_ipa_pretrain", 0.),
        "ipa_shg": getattr(cfg, "w_optical_ipa_pretrain", 0.),
        **{channel: getattr(cfg, f"w_{channel}") for channel in _SUPERVISED_SPECTRA},
        "alpha_static_extensive": cfg.w_alpha_static,
        "transition_anchor": _gap_loss_weights(cfg)[0] or cfg.w_exciton_binding,
        "subgap_excess": _gap_loss_weights(cfg)[2],
        "static_polarizability_reduced": cfg.w_alpha_static if reduced is None else reduced,
        **{name: getattr(cfg, spec.weight) for name, spec in _SUPPLEMENT_TARGETS.items()},
        **{key.removeprefix("w_").removeprefix("optical_"): weight
           for key, weight in zip(_GAP_LOSS_FIELDS, _gap_loss_weights(cfg))},
    }
    return {key: weights[key[8:]] * value / count for key, (value, count) in metrics.items()
            if key.startswith("optical_") and weights.get(key[8:], 0.) > 0. and count > 0}


def _epoch_optical_objective(metrics, cfg):
    _combine_gap_bce_statistics(metrics)
    return sum(_weighted_optical_terms(metrics, cfg).values())


class _BandPathAudit:
    """Pair repeated fractional k points without assuming any point group or T.

    Each observed energy column must be single-valued at k modulo G.
    The minimum possible L1 error of identical inputs is their deviation
    about a median. This diagnostic never changes the raw paths or masks.
    """

    def __init__(self):
        self.records = self.energies = self.points = self.repeats = self.inconsistent = 0
        self.peak = self.lower = 0.

    def observe(self, records):
        for record in records or ():
            if record is None:
                continue
            measured = record.targets.get("band_eigenvalues_ev")
            grid = record.inputs.get("k_points")
            if measured is None or grid is None:
                continue
            values, mask = measured
            values = np.asarray(values)
            valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
            seen = valid.any(axis=-1)
            if not seen.any():
                continue
            points = np.asarray(grid, dtype=np.float64)[seen]
            # Reduce before quantization. e.g. (1.1 % 1) and .1 differ by one ulp.
            keys = np.rint(np.remainder(points, 1.)*1.e12).astype(np.int64) % 10**12
            _, inv, counts = np.unique(keys, axis=0, return_counts=True, return_inverse=True)
            self.records += 1
            self.energies += int(valid.sum())
            self.points += len(points)
            self.repeats += len(points)-len(counts)
            # Use the actual reported band identities (columns) within
            # each record. Different spin or structural records never mix.
            if len(points) == len(counts):
                continue
            order = np.argsort(inv.reshape(-1), kind="stable")
            ids = np.flatnonzero(seen)[order]
            stop = counts.cumsum()
            for j in np.flatnonzero(counts > 1):
                ix = ids[stop[j]-counts[j]:stop[j]]
                for column in np.flatnonzero(valid[ix].sum(axis=0) > 1):
                    y = values[ix, column][valid[ix, column]].astype(np.float64)
                    spread = float(np.ptp(y))
                    self.peak = max(self.peak, spread)
                    self.inconsistent += int(spread > 1.e-3)
                    self.lower += float(np.abs(y-np.median(y)).sum())

    def report(self):
        return dict(records=self.records, observed_k=self.points, repeated_k=self.repeats,
                    observed_energies=self.energies, conflicts_over_1mev=self.inconsistent,
                    max_repeat_spread_ev=self.peak, pooled_mae_floor_ev=self.lower/max(1, self.energies))


class _OpticalValidation:
    """Physical diagnostics independent of loss coefficients, with one entry per measured spectrum."""

    def __init__(self, nonfinite=None):
        self.nonfinite = nonfinite
        self.peaks = {}
        self.polarizations = {}
        self.static = {}
        self.rpa_dc = {}
        self.shg_dc = {}

    @torch.no_grad()
    def observe_shg_dc(self, r, m, grid, ranks):
        """Irreducible discrepancy between observed static permutation partners."""
        measured = m[..., 0] & _resolved_optical_dc(grid, torch)[None, :, None]
        counts = measured.sum(1)
        values = torch.where(measured, r[..., 0], 0.)
        estimate = _shg_observed_symmetric(values.sum(1), counts, torch)
        error = torch.where(measured, values-estimate[:, None], 0.)
        summary = torch.stack((ranks.to(values), counts.sum(-1).to(values),
                               error.square().sum((1, 2)), values.square().sum((1, 2))), -1)
        for rank, n, residual, power in summary.cpu().tolist():
            if n:
                key = f"{int(rank)}D"
                row = self.shg_dc.setdefault(key, {"structures": 0, "observations": 0,
                                                    "residual_squared": 0., "signal_squared": 0.})
                row["structures"] += 1
                row["observations"] += int(n)
                row["residual_squared"] += residual
                row["signal_squared"] += power

    def observed_components(self, name, mask, prediction, reference):
        if self.nonfinite is None:
            return mask & torch.isfinite(reference)
        finite = torch.isfinite(prediction - reference)
        count = int((mask & ~finite).sum())
        if count and name not in _SUPPLEMENT_TARGETS:  # Supplement counts come from the general MAE accumulator.
            self.nonfinite[name] = self.nonfinite.get(name, 0) + count
        return mask & finite

    @torch.no_grad()
    def observe_rpa_dc(self, prediction, static, mask, grid, ranks, interband_only):
        if static is None:
            return
        dc = _resolved_optical_dc(grid, torch)
        if not dc.any():
            return
        error = (prediction[:, dc, ..., 0] - static[:, None]).abs()
        # Archives may deliberately exclude the DC label when training the shared static head.
        # The model identity still applies to each component measured anywhere on that spectrum.
        measured = mask.any(dim=1).any(dim=-1)
        observed = measured[:, None].expand_as(error) & interband_only.reshape(-1, 1, 1, 1)
        for rank in ranks.unique().tolist():
            selected = observed & (ranks == rank).reshape(-1, 1, 1, 1)
            if selected.any():
                row = self.rpa_dc.setdefault(f"{rank}D", {"max_abs_error": 0., "components": 0,
                                                        "unit": _SPECTRUM_RANK_UNITS["rpa"][rank]})
                row["max_abs_error"] = max(float(error[selected].max()), row["max_abs_error"])
                row["components"] += int(selected.sum())

    @torch.no_grad()
    def observe_static(self, batch, out):
        name = "static_polarizability_reduced"
        pred, ref = out.get(name), getattr(batch, name, None)
        if pred is None or ref is None:
            return
        ref = ref.to(pred).reshape_as(pred)
        mask = torch.isfinite(ref)
        raw = getattr(batch, name + "_mask", None)
        if raw is not None:
            mask &= raw.to(device=pred.device, dtype=torch.bool).reshape_as(pred)
        if self.nonfinite is not None:
            mask &= torch.isfinite(pred)
        if not bool(mask.any()):
            return
        ranks = _optical_loss_dimensions(batch, pred)
        for rank in ranks.unique().tolist():
            selected = mask & (ranks == rank).reshape(-1, 1, 1)
            n = int(selected.sum())
            if n:
                row = self.static.setdefault(int(rank), [0., 0, 0])
                row[0] += float((pred[selected] - ref[selected]).abs().sum())
                row[1] += n
                row[2] += int(selected.flatten(1).any(1).sum())

    @torch.no_grad()
    def observe_spectrum(self, channel, pred, ref, mask, grid, ranks, frequency_weights, counts, valid, maes):
        # Keep the historical joint envelope and report every observed
        # Cartesian polarization separately, in the supplied lab frame.
        if pred.ndim >= 3 and pred.shape[-1] == 2:
            b, f = pred.shape[:2]
            p, r, m = (v.reshape(b, f, -1, 2) for v in (pred, ref, mask))
            if channel == "shg" and r.shape[-2] == 27:
                self.observe_shg_dc(r, m, grid, ranks)
            coverage = m.sum(-1)
            seen = coverage > 0
            w = seen * _frequency_weights(grid).reshape(1, -1, 1)
            w = torch.where(w.sum(1, keepdim=True) > 0., w, seen.to(grid))
            normalizer = w.sum(1)
            keep = normalizer > 0
            w = w / torch.where(keep, normalizer, 1.)[:, None, :]
            def integral(value):
                return (w * torch.where(m, value.abs(), 0.).sum(-1) / coverage.clamp_min(1)).sum(1)
            def component_peak(value):
                mag = torch.linalg.vector_norm(torch.where(m, value, 0.), dim=-1)
                peak, index = mag.masked_fill(~seen, -torch.inf).max(1)
                unique = ((mag == peak[:, None]) & seen).sum(1) == 1
                return peak, grid[index], unique & (seen.sum(1) >= 2) & (peak > 0.)
            rp, re, r_ok = component_peak(r)
            pp, pe, p_ok = component_peak(p)
            delta = (pe - re).masked_fill(~(r_ok & p_ok), torch.nan)
            positive = (rp > 0.) & (pp > 0.)
            log_ratio = (pp.log10() - rp.log10()).abs().masked_fill(~positive, torch.nan)
            # Report an absolute amplitude error even for a missing predicted
            # peak. A flat curve has no defensible peak location.
            rows = torch.stack((rp, delta.abs(), log_ratio, integral(p-r), integral(r),
                                delta, (pp-rp).abs(), r_ok.to(grid), (r_ok & ~p_ok).to(grid)), -1)
            labels = ["".join(name) for name in itertools.product("xyz", repeat=pred.ndim-3)]
            ids = torch.nonzero(keep)
            rank_ids = ranks.detach().cpu().tolist()
            for (i, j), row in zip(ids.cpu().tolist(), rows[keep].cpu().tolist()):
                name = labels[j] if len(labels) == p.shape[2] and labels[j] else str(j)
                self.polarizations.setdefault((channel, int(rank_ids[i]), name), []).append(row)
        # Use the same observed components for both envelopes. Flat or zero spectra have no unique peak.
        def peaks(value):
            envelope = torch.linalg.vector_norm(torch.where(mask, value, 0.).flatten(2), dim=-1)
            peak, indices = envelope.masked_fill(counts == 0, -torch.inf).max(dim=1)
            unique = ((envelope == peak[:, None]) & (counts > 0)).sum(1) == 1
            has_peak = ((counts > 0).sum(1) >= 2) & unique
            return peak, grid[indices], has_peak
        rp, re, r_ok = peaks(ref)
        pp, pe, p_ok = peaks(pred)
        location = (pe - re).abs().masked_fill(~(r_ok & p_ok), torch.nan)
        positive = (rp > 0.) & (pp > 0.)
        log_ratio = (pp.log10() - rp.log10()).abs().masked_fill(~positive, torch.nan)
        zero_error = torch.where(mask, ref.abs(), 0.).flatten(2).sum(-1) / counts.clamp_min(1)
        zero_mae = (zero_error * frequency_weights).sum(1)[valid] / frequency_weights.sum(1)[valid]
        rows = torch.stack((ranks[valid].to(maes), rp[valid], location[valid], log_ratio[valid], maes, zero_mae), 1)
        for rank, *row in rows.detach().cpu().tolist():
            self.peaks.setdefault((channel, int(rank)), []).append(row)

    def report(self):
        def summarize(rows):
            shift = rows[:, 1][np.isfinite(rows[:, 1])]
            height = rows[:, 2][np.isfinite(rows[:, 2])]
            baseline = float(rows[:, 4].sum())
            extra = {}
            if rows.shape[1] > 5:
                signed = rows[:, 5][np.isfinite(rows[:, 5])]
                extra = {"peak_energy_bias_ev": float(signed.mean()) if len(signed) else None,
                         "peak_amplitude_mae": float(rows[:, 6].mean()) if len(rows) else None,
                         "unique_reference_peaks": int(rows[:, 7].sum()), "missing_prediction_peaks": int(rows[:, 8].sum())}
            return {**extra, "structures": len(rows), "spectrum_mae": float(rows[:, 3].mean()) if len(rows) else None,
                    "zero_baseline_mae": float(rows[:, 4].mean()) if len(rows) else None,
                    "mae_over_zero_baseline": float(rows[:, 3].sum()) / baseline if baseline > 0. else None,
                    "peak_energy_mae_ev": float(shift.mean()) if len(shift) else None, "peak_energy_count": len(shift),
                    "peak_log10_amplitude_mae": float(height.mean()) if len(height) else None,
                    "peak_amplitude_count": len(height)}
        spectra = {}
        def groups(channel, rank, data):
            rows = np.asarray(data, dtype=float)
            intensity = rows[:, 0]
            lo, hi = np.quantile(intensity, (1./3., 2./3.))
            return {
                "unit": _SPECTRUM_RANK_UNITS[channel][rank], "reference_peak_terciles": [float(lo), float(hi)],
                "all": summarize(rows), "low": summarize(rows[intensity <= lo]),
                "mid": summarize(rows[(intensity > lo) & (intensity <= hi)]), "high": summarize(rows[intensity > hi])}
        for (channel, rank), data in sorted(self.peaks.items()):
            spectra.setdefault(channel, {})[f"{rank}D"] = groups(channel, rank, data)
        for (channel, rank, name), data in sorted(self.polarizations.items()):
            entry = spectra[channel][f"{rank}D"]
            entry.setdefault("by_polarization", {})[name] = groups(channel, rank, data)
        for rank, row in self.shg_dc.items():
            # This floor applies only to the observed real DC tensor. The
            # spectrum MAE still includes every unmodified observation.
            residual, power = row["residual_squared"], row["signal_squared"]
            spectra.setdefault("shg", {}).setdefault(rank, {})["static_permutation"] = {
                "structures": row["structures"], "observations": row["observations"],
                "rms_floor": math.sqrt(residual/row["observations"]),
                "relative_frobenius_floor": math.sqrt(residual/power) if power > 0. else None,
            }
        return {"spectra": spectra, "rpa_interband_dc": self.rpa_dc, "static_polarizability_reduced": {
            f"{rank}D": {"mae": total / count, "components": count, "structures": structures,
                         "unit": _SPECTRUM_RANK_UNITS["rpa"][rank]}
            for rank, (total, count, structures) in sorted(self.static.items())}}
