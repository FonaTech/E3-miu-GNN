

def _transition_observation(batch, out, label, value, ref, observed, *, supervise_gap):
    """Give each labelled transition a single budget, independent of gauge.

    A zero in a metallic gap field is a class event, not a measurement
    that a *conditional positive* transition should vanish. When the
    positive fundamental is also observed on this SAME single-particle
    axis, constrain both the absolute transition and its indirect offset.
    Do not propagate a GW correction, another method's gap, or a bound
    inferred from an incomplete band path into the offset.
    """
    independent = label in ("direct_gap", "ipa_direct_gap")
    valid = observed & (ref > 0.) if independent else observed
    predicted, measured = value, ref
    if independent and supervise_gap:
        name = "ipa_" if label == "ipa_direct_gap" else ""
        positive = out.get(name+"fundamental_gap_pos_ev")
        base = getattr(batch, name+"band_gap", None)
        if positive is not None and base is not None:
            base = base.to(value).reshape_as(value)
            bits = getattr(batch, name+"band_gap_mask", None)
            paired = valid & torch.isfinite(base) & (base > 0.) & (ref >= base)
            if bits is None:
                bits = getattr(batch, name+"band_gap_weight", None)
            if bits is not None:
                paired &= bits.to(device=value.device).reshape_as(value) > 0.
            predicted = torch.where(paired, value-positive.reshape_as(value), value)
            measured = torch.where(paired, ref-base, ref)
    return (torch.stack((value, predicted), -1)[valid], torch.stack((ref, measured), -1)[valid])


@torch.no_grad()
def _optical_signal_diagnostics(channel, pred, target, observed, dimensions, weights, counts, mae, valid):
    """Cellwise comparisons with the zero *material* response, on the same mask as MAE.

    The vacuum in 3D is the identity for the linear dielectric tensor.
    Classify a weak signal by its observed reference and the fixed
    dimension-specific resolution, never by the predicted response.
    """
    if (channel != "shg" and pred.ndim == 5 and pred.shape[2:] == (3, 3, 2)):
        unit = pred.new_zeros((1, 1, 3, 3, 2))
        unit[0, 0, :, :, 0] = torch.eye(3, dtype=pred.dtype, device=pred.device)
        baseline = unit*(dimensions == 3)[:, None, None, None, None]
        pred, target = pred-baseline, target-baseline
    p, r = (torch.where(observed, x, 0.).flatten(2) for x in (pred, target))
    w = weights/counts.clamp_min(1)
    def integral(value):
        return (w*value.sum(-1)).sum(1)[valid]
    zero = integral(r.abs())/weights.sum(1)[valid]
    active = zero > 0.
    energy = integral(r*r)
    norm = energy.sqrt()*integral(p*p).sqrt()
    cosine = integral(p*r)/torch.where(norm > 0., norm, 1.)
    bound = torch.as_tensor([SPECTRAL_S0_FLOORS[channel, d] for d in range(4)],
                            dtype=p.dtype, device=p.device)[dimensions[valid]]
    weak = active & (zero < bound)
    # Sum/denominator pairs aggregate exactly across split and ragged batches.
    # An identically zero target remains in physical MAE, with no direction.
    ratio = (zero-mae)/torch.where(active, zero+mae, 1.)
    values = {"signal_cosine": (cosine, active), "beats_null": ((mae < zero).to(p.dtype), active),
              "signal_skill": (ratio, active), "weak_signal_skill": (ratio, weak),
              "weak_signal_cosine": (cosine, weak)}
    rows = torch.stack([torch.stack((torch.where(mask, x, 0.).sum(), mask.sum().to(x.dtype)))
                        for x, mask in values.values()]).tolist()
    return {f"optical_{channel}_{key}": (s, int(n)) for key, (s, n) in zip(values, rows) if n}


def _ipa_training_mode(cfg):
    mode = getattr(cfg, "optical_delta_mode", "residual")
    if mode not in _IPA_MODES:
        raise ValueError(f"optical_delta_mode must be one of {_IPA_MODES}")
    if getattr(cfg, "validation_task_scope", "observed") not in ("observed", "supervised"):
        raise ValueError("validation_task_scope must be observed or supervised")
    for key in ("ipa_pretrain_rpa_ev","ipa_pretrain_shg_ev"):
        stop = float(getattr(cfg,key,1.))
        if not (math.isfinite(stop) and stop>=.01):
            raise ValueError(f"{key} requires a finite upper photon energy of at least 0.01 eV")
    if cfg.mode == "base":
        return "off"
    if getattr(cfg.model,"optical_band_inline",False) and cfg.model.optical_frozen_frame:
        raise ValueError("Live optical features need H and S and cannot be inferred from frozen transitions")
    weight = float(getattr(cfg, "w_optical_ipa_pretrain", 0.))
    if weight > 0. and mode != "pretrain":
        raise ValueError("IPA pseudo-labels require optical_delta_mode=pretrain")
    if mode == "pretrain" and not weight > 0.:
        raise ValueError("IPA pretraining needs a positive w_optical_ipa_pretrain")
    if mode in ("joint_diff", "pretrain") and not cfg.model.enable_band_optical_baseline:
        raise ValueError(f"Enable the band optical baseline before using {mode}")
    if mode!="off":
        _ipa_field_model(cfg.model)
    if cfg.model.optical_microscopic_fields and mode != "off":
        if not cfg.model.optical_frozen_frame or cfg.model.optical_local_fields:
            raise ValueError("Microscopic fields require frozen transitions, without dipole screening")
    if getattr(cfg.model,"optical_pole_model","continuum")!="continuum" and mode!="off" and not cfg.model.optical_frozen_frame:
        raise ValueError("Conditioned optical students need a frozen electronic teacher")
    if cfg.model.optical_frozen_frame and mode != "off":
        if cfg.model.optical_population == "mesh":
            raise ValueError("Mesh populations require live Hamiltonian blocks, not a frozen frame")
        if not cfg.model.enable_band_optical_baseline:
            raise ValueError("Frozen transitions require enable_band_optical_baseline")
        if mode == "joint_diff" or cfg.model.optical_local_dipoles or cfg.model.optical_ipa_grad:
            raise ValueError("A frozen transition archive cannot feed back into the electronic frame")
    scheduled=bool(getattr(cfg,"enable_band_optical_grad",False))
    if scheduled:
        live=cfg.model.enable_band_optical_baseline and mode!="off"
        if (cfg.model.optical_frozen_frame or (live and mode!="joint_diff") or
                (not live and not cfg.model.optical_band_inline) or _quantum_weight(cfg,"w_band_hamiltonian")<=0.):
            raise ValueError("Optical feedback needs live inline features or a joint_diff solver and supervised bands")
    if mode=="joint_diff" and (not (cfg.model.optical_ipa_grad or scheduled) or _quantum_weight(cfg,"w_band_hamiltonian")<=0.):
        raise ValueError("joint_diff requires optical_ipa_grad or scheduled feedback and positive band supervision")
    return mode if cfg.model.enable_band_optical_baseline else "off"


def _ipa_prepare_grids(grids, batch, cfg, *, seed=None, epoch=None):
    if getattr(cfg,"enable_band_optical_grad",False) or getattr(batch,"_inline_route",None) is not None:
        batch._inline_route=_inline_route(batch,cfg,epoch)
    if not getattr(cfg.model, "enable_band_optical_baseline", False) or cfg.mode == "base":
        return
    batch._ipa_mesh_seed = seed
    if cfg.optical_delta_mode == "pretrain":
        # These are photon frequencies, not a band path. Never require a
        # fake optical observation to activate an electronic-only row.
        for name,spacing in (("rpa",20.),("shg",40.)):
            if name not in grids:
                raw = getattr(batch, name+"_energy", None)
                stop = float(getattr(cfg,"ipa_pretrain_"+name+"_ev",200./spacing))
                if not (math.isfinite(stop) and stop>=.01):
                    raise ValueError("Pretraining photon grid limits must be finite and at least 0.01 eV")
                # Two-photon resonances use half the incident energy interval.
                points = 1+max(200,math.ceil(stop*spacing))
                grids[name] = (torch.linspace(0., stop, points, device=batch.positions.device,
                                              dtype=batch.positions.dtype)
                               if raw is None else _observed_photon_grid(batch,name,raw.reshape(_batch_num_graphs(batch),-1)))
        batch._ipa_grids = dict(grids)


def _ipa_pretrain(out, batch, cfg, objective, terms, metrics):
    weight = float(getattr(cfg, "w_optical_ipa_pretrain", 0.))
    if weight <= 0. or cfg.mode == "base":
        return
    if getattr(cfg, "optical_delta_mode", None) != "pretrain":
        raise ValueError("Refusing to use the IPA contribution as its own training target")
    for channel, key, flag in (("rpa", "rpa_interband_spectrum", "ipa_active"),
                               ("shg", "shg_spectrum", "ipa_shg_active")):
        pred, ref = out.get(key), out.get("target_"+channel+"_ipa")
        if ref is None or pred is None or flag not in out:
            raise ValueError("IPA pretraining needs the band socket and RPA and SHG photon grids")
        grid = getattr(batch, "_ipa_grids", {}).get(channel)
        if grid is None:
            grid = getattr(batch, channel+"_energy", None)
        if grid is None:
            raise ValueError(f"Missing {channel} IPA grid")
        grid = grid.to(pred).reshape(-1, pred.shape[1])[0]
        observed = out[flag].detach() > 0.
        dim = _optical_loss_dimensions(batch, pred).long()
        ranks = dim[observed].unique().tolist()
        count = int(observed.sum().item())
        if not count:
            continue
        sample = []
        anchor=(_spectral_anchors(batch,out,cfg,channel,dim,teacher=True)
                if getattr(objective.optical_config,"enable_optical_phys_window",False) else None)
        for rank in ranks:
            rows = observed & (dim == rank)
            sample.append(rows.sum()*objective(pred[rows], ref.detach()[rows], grid,
                                                physical_anchors=None if anchor is None else {k:x[rows] for k,x in anchor.items()},
                                                channel=channel, dimension=rank))
        total = torch.stack(sample).sum()
        terms.append(weight*total/count)
        metrics["optical_ipa_"+channel] = (float(total.detach()), count)


def _ipa_require_teacher(model, report=None):
    """A frozen IPA teacher must have retained its *complete* Hilbert space.
    Regular transfers (including old checkpoints) still support partial
    initialization. They must learn a Hamiltonian before generating labels.
    """
    if report is not None:
        source = report["source_architecture"]
        target = report["target_architecture"]
        check = {"orbital_basis": _orbital_shells, "band_cutoff": _band_cutoff,
                 "enable_soc": bool, "orthogonal_wannier": bool,
                 "num_interactions": int, "num_channels": int, "r_max": float}
        bad = [key for key, coerce in check.items() if
               coerce(source.get(key)) != coerce(target.get(key))]
        bad += [key for key in report.get("skipped", {}) if key.startswith(
            ("socket_modules.band_hamiltonian.", "edge_readout.", "ground.core."))]
        if bad:
            raise ValueError("Incompatible frozen IPA teacher: "+", ".join(bad[:8])+
                             ". Restore the trained electronic frame or train Band with optical_delta_mode=off.")
    head = model.socket_modules["band_hamiltonian"]
    with torch.no_grad():
        tensors = [p.detach() for p in head.parameters() if p.numel()]
        if not tensors or not bool(torch.stack([torch.isfinite(p).all() for p in tensors]).all()):
            raise ValueError("IPA requires finite trained Hamiltonian weights")
        if not bool(torch.stack([torch.any(p != 0.) for p in tensors]).any()):
            raise ValueError("Zero Hamiltonian cannot serve as an IPA teacher. Train Band first with optical_delta_mode=off.")


def _ipa_freeze_teacher(model, mode):
    """Called after unfreezing and before AdamW enumerates its groups."""
    optical = getattr(model, "optical", None)
    if optical is None:
        return
    for name in _IPA_PARAMETERS:
        active = (mode in ("joint_diff", "residual") and
                  (name != "ipa_local" or model.cfg.optical_local_dipoles))
        getattr(optical, name).requires_grad_(active)
    if mode in ("pretrain", "residual"):
        head = model.socket_modules["band_hamiltonian"]
        head.requires_grad_(False).eval()
        model.edge_readout.requires_grad_(False).eval()
        if mode == "pretrain":
            model.freeze_ground()
            for name, param in model.named_parameters():
                if not name.startswith("optical."):
                    param.requires_grad_(False)


def _stage_b_optical_loss(out: Dict[str, torch.Tensor], batch: Any,
                          cfg: "TrainConfig", model: Any, *, diagnostics=None) -> "Tuple[torch.Tensor, Dict[str, Tuple[float, int]]]":
    """Optical objectives combined with the conservative loss.

    Each term is added only when its weight is positive and the batch carries
    the matching target and photon grid. The zero fallback is tied to the
    energy graph so a backward call is always valid, and a run with all five
    weights at zero is unchanged.
    """
    if diagnostics is not None and cfg.mode != "base" and "static_em" in getattr(model, "active_sockets", {"static_em"}):
        diagnostics.observe_static(batch, out)
    objective = UniversalSpectralObjective(spectral_peak_loss_weight=cfg.spectral_peak_loss_weight,
                                          optical_config=cfg if diagnostics is None else None,
                                          shg_resolution=getattr(cfg,"shg_resolution",0.),
                                          optical_sample_loss_cap=cfg.optical_sample_loss_cap)
    terms: List[torch.Tensor] = []
    metrics: Dict[str, Tuple[float, int]] = {}
    gap_weights = dict(zip(_GAP_LOSS_FIELDS, _gap_loss_weights(cfg)))
    fundamental = out.get("fundamental_gap_pos_ev")
    active_sockets = getattr(model, "active_sockets", None)
    shared_axis = _shared_gap_axis(model, cfg)
    _ionic_anchor_loss(out,cfg,terms,metrics)
    _ipa_pretrain(out, batch, cfg, objective, terms, metrics)
    for channel, weight_name, target_name in (
        ("ipa", "w_ipa", "ipa_spectrum"),
        ("rpa", "w_rpa", "rpa_spectrum"),
        ("bse", "w_bse", "bse_spectrum"),
        ("shg", "w_shg", "shg_spectrum"),
    ):
        weight = float(getattr(cfg, weight_name, 0.0))
        prediction = out.get(f"{channel}_spectrum")
        width = None
        if channel == "bse" and "bse_observable_spectrum" in out:
            prediction = out["bse_observable_spectrum"]
            eta = _bse_observation_width(batch)
            if eta is not None:
                width = prediction.new_tensor(eta).expand(prediction.shape[0])
        target = getattr(batch, target_name, None)
        grid = getattr(batch, f"{channel}_energy", None)
        if target is None or grid is None:
            continue
        spectrum_mask = getattr(batch, f"{channel}_spectrum_mask", None)
        if spectrum_mask is not None and not bool(torch.as_tensor(spectrum_mask).any()):
            # Keep the metrics key for consumers while excluding unlabeled
            # batches from the supervised objective and its reported mean.
            metrics[f"optical_{channel}"] = (0.0, 0)
            continue
        if prediction is None or prediction.numel() == 0:
            continue
        target = torch.as_tensor(target, dtype=prediction.dtype,
                                 device=prediction.device).reshape_as(prediction)
        grid = torch.as_tensor(grid, dtype=prediction.dtype, device=prediction.device)
        grid = grid.reshape(-1) if grid.ndim <= 1 else grid[0].reshape(-1)
        if grid.numel() != int(prediction.shape[1]) and grid.numel() % int(prediction.shape[1]) == 0:
            grid = grid.reshape(-1, int(prediction.shape[1]))[0]
        if channel in ("ipa","rpa"):
            observable=channel+"_observable_spectrum"
            if observable not in out and _linear_retarded_width(batch) is not None:
                raise ValueError("Missing broadened linear response for a declared observation width")
            prediction=out.get(observable,prediction)
        if channel=="shg":
            if "shg_observable_spectrum" not in out and _shg_retarded_width(batch) is not None:
                raise ValueError("Missing retarded SHG readout for a positive pump width")
            prediction=shg_observation(out.get("shg_observable_spectrum",prediction),batch,grid=grid)
        if spectrum_mask is not None:
            spectrum_mask = torch.as_tensor(
                spectrum_mask, dtype=torch.bool, device=prediction.device
            ).reshape_as(prediction)
        if spectrum_mask is None:
            spectrum_mask = torch.ones_like(target, dtype=torch.bool)
        if channel == "rpa":
            # torch.where always connects both adjoints. An all-interband
            # minibatch must not spend AdamW momentum on a previously fitted
            # Drude head, including when the other rows have no RPA data.
            flag = torch.as_tensor(getattr(batch, "rpa_interband_only", False),
                                   device=prediction.device).bool().reshape(-1).expand(prediction.shape[0])
            seen = spectrum_mask.flatten(1).any(dim=1)
            inter, total = torch.stack(((flag & seen).any(), (~flag & seen).any())).tolist()
            if inter:
                if "rpa_interband_spectrum" not in out:
                    raise ValueError("Interband RPA labels require rpa_interband_spectrum")
                if "rpa_observable_spectrum" in out and "rpa_interband_observable_spectrum" not in out:
                    raise ValueError("Missing broadened interband response")
                band = out.get("rpa_interband_observable_spectrum",out["rpa_interband_spectrum"])
                if total:
                    select = flag.reshape((-1,) + (1,) * (prediction.ndim-1))
                    prediction = torch.where(select, band, prediction)
                else:
                    prediction = band
        spectrum_mask = (diagnostics.observed_components(target_name, spectrum_mask, prediction, target)
                         if diagnostics is not None else spectrum_mask & torch.isfinite(target))
        dimensions = _optical_loss_dimensions(batch, prediction).long()
        if (channel == "rpa" and cfg.mode != "base" and gap_weights["w_optical_onset_consistency"] > 0.
                and (active_sockets is None or "linear_optics_rpa" in active_sockets)):
            excess, measured = _interband_onset_term(out, batch, cfg, shared_axis,
                                                      grid, target, spectrum_mask, dimensions)
            if measured:
                terms.append(gap_weights["w_optical_onset_consistency"] * excess)
                metrics["optical_subgap_excess"] = (float(excess.detach()) * measured, measured)
        # Selection follows observed labels on active sockets, independently of training weights.
        with torch.no_grad():
            error = torch.where(spectrum_mask, (prediction - target).abs(), 0.).flatten(2)
            counts = spectrum_mask.flatten(2).sum(-1)
            frequency_weights = _frequency_weights(grid) * (counts > 0)
            frequency_weights = torch.where(frequency_weights.sum(1, keepdim=True) > 0., frequency_weights, (counts > 0).to(grid))
            mass = frequency_weights.sum(1)
            valid = mass > 0
            if valid.any():
                integral = (frequency_weights * error.sum(-1) / counts.clamp_min(1)).sum(1)
                sample_mae = integral[valid] / mass[valid]
                if diagnostics is not None:
                    metrics.update(_optical_signal_diagnostics(
                        channel, prediction, target, spectrum_mask, dimensions, frequency_weights,
                        counts, sample_mae, valid))
                    if channel == "rpa":
                        diagnostics.observe_rpa_dc(prediction, out.get("linear_observable_dc",out.get("static_polarizability_reduced")),
                                                   spectrum_mask, grid, dimensions, flag)
                    diagnostics.observe_spectrum(channel, prediction, target, spectrum_mask, grid, dimensions,
                                                 frequency_weights, counts, valid, sample_mae)
                metric = f"{channel}_spectrum_mae"
                metrics[metric] = (float(sample_mae.sum()), int(valid.sum()))
                observed_ranks = dimensions[valid]
                for rank in observed_ranks.unique().tolist():
                    rows = observed_ranks == rank
                    metrics[_SPECTRUM_RANK_KEYS[metric][rank]] = (float(sample_mae[rows].sum()), int(rows.sum()))
        if weight <= 0. and diagnostics is None:
            continue
        sample_terms = []
        count = 0
        anchor=(_spectral_anchors(batch,out,cfg,"rpa" if channel=="ipa" else channel,dimensions,
                                  teacher=channel=="ipa", shared_axis=shared_axis)
                if getattr(objective.optical_config,"enable_optical_phys_window",False) else None)
        for rank in dimensions[valid].unique().tolist():
            rows = valid & (dimensions == rank)
            n = int(rows.sum())
            values = prediction[rows] if weight > 0. else prediction.detach()[rows]
            sample_terms.append(n * objective(values, target[rows], grid, mask=spectrum_mask[rows],
                                              physical_anchors=None if anchor is None else {k:x[rows] for k,x in anchor.items()},
                                              channel=channel, dimension=rank,
                                              bse_resonant_eta_ev=None if width is None else width[rows]))
            count += n
        if count:
            term = torch.stack(sample_terms).sum() / count
            if weight > 0.:
                terms.append(weight * term)
            metric = f"optical_{channel}" if weight > 0. else f"optical_selection_{channel}"
            metrics[metric] = (float(term.detach()) * count, count)
    reduced_weight = getattr(cfg, "w_static_polarizability_reduced", None)
    alpha_weight = float(getattr(cfg, "w_alpha_static", 0.0) or 0.0)
    legacy_static = []
    for key, weight in (("static_polarizability_reduced", alpha_weight if reduced_weight is None else reduced_weight),
                        ("alpha_static", alpha_weight)):
        prediction = _static_label_response(out,batch) if key=="static_polarizability_reduced" else out.get(key)
        target = getattr(batch, key, None)
        if weight <= 0.0 or prediction is None or target is None:
            continue
        target = torch.as_tensor(target, dtype=prediction.dtype, device=prediction.device).reshape_as(prediction)
        mask = torch.ones_like(target, dtype=torch.bool)
        raw_mask = getattr(batch, key + "_mask", None)
        if raw_mask is not None:
            mask = mask & torch.as_tensor(raw_mask, dtype=torch.bool, device=target.device).reshape_as(target)
        mask = (diagnostics.observed_components(key, mask, prediction, target) if diagnostics is not None
                else mask & torch.isfinite(target))
        count = int(mask.sum())
        value_sum = 0.
        if count:
            rank = _optical_loss_dimensions(batch, prediction) if key == "static_polarizability_reduced" else None
            term = _masked_optical_huber(prediction, target, mask, key, 1., batch, cfg, dimensions=rank)
            terms.append(weight * term)
            value_sum = float(term.detach()) * count
            if key == "static_polarizability_reduced":
                # Retain the compressed objective above. Components of
                # different periodic rank have different physical units.
                with torch.no_grad():
                    bins = rank.reshape(-1, 1) == torch.arange(4, device=rank.device)[None]
                    error = torch.where(mask, (prediction-target).abs(), 0.).flatten(1).sum(1)
                    nobs = mask.flatten(1).sum(1)
                    table = torch.stack(((bins*error[:, None]).sum(0), (bins*nobs[:, None]).sum(0)))
                    for name, (total, size) in zip(_STATIC_REDUCED_MAE_KEYS, table.T.cpu().tolist()):
                        if size:
                            metrics[name] = (float(total), int(size))
        metric = "optical_alpha_static_extensive" if key == "alpha_static" else "optical_" + key
        metrics[metric] = (value_sum, count)
        if key == "alpha_static" or reduced_weight is None:
            legacy_static.append((value_sum, count))
    if legacy_static:
        metrics["optical_alpha_static"] = (sum(item[0] for item in legacy_static),
                                          sum(item[1] for item in legacy_static))
    if (fundamental is not None and str(getattr(cfg, "mode", "joint")).lower() != "base"
            and any(gap_weights.values())
            and (active_sockets is None or "linear_optics_rpa" in active_sockets)):
        target, mask = _gap_ground_truth(batch, fundamental)
        # Concatenate the active reference axes once so each observed gap
        # contributes once, independent of minibatch class composition.
        refs, principal = [], None
        for prefix, y, bits in (("", target, mask),
                                ("ipa_", getattr(batch, "ipa_band_gap", None), getattr(batch, "ipa_band_gap_mask", None))):
            if y is None:
                continue
            y = y.to(fundamental).reshape(-1)
            metal, positive = _gap_classes_tensor(y, bits)
            observed = metal | positive
            if not prefix:
                principal = observed
            elif shared_axis and principal is not None:
                metrics["optical_shared_gap_overlap"] = (float((observed & principal).sum()), int(observed.sum()))
                observed = observed & ~principal
            if prefix and not bool(observed.any()):
                continue
            if prefix and out.get(prefix+"fundamental_gap_pos_ev") is None:
                raise ValueError("An observed IPA gap requires an electronic reference")
            refs.append((out[prefix+"fundamental_gap_pos_ev"], out.get(prefix+"zero_gap_logit"),
                         out.get(prefix+"direct_gap_ev", out.get("optical_onset_ev")),
                         out.get(prefix+"zero_gap_prob"), y, observed))
        if refs:
            def combine(col):
                return None if any(x is None for x in col) else torch.cat([x.reshape(-1) for x in col])
            f, z, edge, p, target, mask = map(combine, zip(*refs))
            gap_terms = _gap_supervision(f, z, edge, target, mask,
                                         zero_probability=p, cap=cfg.optical_sample_loss_cap)
            for key, (term, count) in gap_terms.items():
                if key in gap_weights:
                    terms.append(gap_weights[key] * term)
                    metric = "optical_" + key.removeprefix("w_").removeprefix("optical_")
                else:
                    metric = key
                metrics[metric] = (float(term.detach()) * count, count)
            if "w_zero_gap" in gap_terms:
                term, count = gap_terms["w_zero_gap"]
                metrics["optical_prior"] = (float(term.detach()) * count, count)
    if (str(cfg.mode).lower() != "base" and
            (active_sockets is None or "linear_optics_rpa" in active_sockets)):
        # Distinguish positive vertical transitions and the many-body
        # reference used to define an exciton binding energy.
        anchors = []
        pos_weight = gap_weights["w_gap_pos"]
        binding_weight = float(getattr(cfg, "w_exciton_binding", 0.))
        principal_direct = None
        for label, output in _TRANSITION_LABELS.items():
            if label == "ipa_band_gap":  # conditional positive gap and metal class above
                continue
            value, ref = out.get(output), getattr(batch, label, None)
            if value is None or ref is None:
                continue
            ref = ref.to(value).reshape_as(value)
            mask = getattr(batch, label + "_mask", None)
            observed = torch.isfinite(ref) & (ref >= 0.)
            if mask is not None:
                observed &= torch.as_tensor(mask, device=value.device).bool().reshape_as(value)
            if diagnostics is not None:
                observed = diagnostics.observed_components(label, observed, value, ref)
            if observed.any():
                metrics["optical_" + label + "_mae_ev"] = (
                    float((value.detach()[observed] - ref[observed]).abs().sum()), int(observed.sum()))
            if label in ("direct_gap", "ipa_direct_gap"):
                # Without a declared second Hamiltonian a negative indirect
                # splitting is inconsistent. Keep the raw diagnostic, report
                # the conflict and never fit an impossible positive branch.
                base_name = label.replace("direct_gap", "band_gap")
                base = getattr(batch, base_name, None)
                if base is not None:
                    base = base.to(value).reshape_as(value)
                    bits = getattr(batch, base_name+"_mask", None)
                    if bits is None:
                        bits = getattr(batch, base_name+"_weight", None)
                    both = observed & torch.isfinite(base) & (base >= 0.)
                    if bits is not None:
                        both &= bits.to(value.device).reshape_as(value) > 0.
                    conflict = both & (ref+_FUNDAMENTAL_GAP_FLOOR < base)
                    n_pair, n_bad = torch.stack((both.sum(), conflict.sum())).tolist()
                    if n_pair:
                        metrics["optical_"+label+"_order_conflict"] = (float(n_bad), n_pair)
                    if n_bad:
                        warnings.warn(f"{label} below {base_name} on the same declared energy axis. "
                                      "Excluded conflicting transitions from regression. Check spin references "
                                      "and supply ipa_direct_gap for scalar transitions with spinor bands.",
                                      RuntimeWarning, stacklevel=2)
                    observed = observed & ~conflict
                # Count only usable primary observations. A masked or
                # inconsistent primary label must not erase an IPA-only row.
                if label == "direct_gap":
                    principal_direct = observed
                elif shared_axis and principal_direct is not None:
                    overlap = observed & principal_direct.reshape_as(observed)
                    metrics["optical_shared_direct_overlap"] = (float(overlap.sum()), int(observed.sum()))
                    observed = observed & ~overlap
            if not pos_weight:
                # A binding measurement determines the QP-to-exciton
                # difference. It cannot turn on DFT-gap supervision.
                binding_mask = getattr(batch, "exciton_binding_mask", None)
                if binding_weight <= 0. or binding_mask is None or label != "qp_direct_gap":
                    continue
                observed &= binding_mask.to(value.device).bool().reshape_as(value)
            pair = _transition_observation(batch, out, label, value, ref, observed, supervise_gap=bool(pos_weight))
            if len(pair[0]):
                anchors.append(pair)
        if anchors:
            values, refs = (torch.cat(parts) for parts in zip(*anchors))
            anchor = _optical_smooth_l1(values, refs, beta=.25, mix_log_beta=.15, cap=cfg.optical_sample_loss_cap)
            terms.append((pos_weight or binding_weight) * anchor)
            metrics["optical_transition_anchor"] = (float(anchor.detach()) * len(refs), len(refs))
    supplement_terms, supplement_metrics = _supplement_target_loss(out, batch, cfg, model, diagnostics)
    terms.extend(supplement_terms)
    metrics.update(supplement_metrics)
    if not terms:
        return out["energy"].sum() * 0.0, metrics
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total, metrics
