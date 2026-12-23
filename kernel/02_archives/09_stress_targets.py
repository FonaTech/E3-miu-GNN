

def _dimensional_stress_components(
    name: str, tensor: torch.Tensor, batch: Any
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the strain-determined components of a reduced stress and its mask."""
    cells = torch.as_tensor(batch.cell, dtype=tensor.dtype,
                            device=tensor.device).reshape(-1, 3, 3)
    pbc = torch.as_tensor(batch.pbc, device=tensor.device).reshape(-1, 3).bool()
    symmetric = 0.5 * (tensor + tensor.transpose(-1, -2))
    if name == "stress_sheet":
        _, _, eligible = _l1_sheet_geometry(cells, pbc)
        frame = _l1_sheet_frame(cells, pbc)
        u, v = frame[..., 0], frame[..., 1]
        uu = torch.einsum("bi,bij,bj->b", u, symmetric, u)
        vv = torch.einsum("bi,bij,bj->b", v, symmetric, v)
        uv = torch.einsum("bi,bij,bj->b", u, symmetric, v)
        components = torch.stack((uu, vv, uv), dim=-1)
    elif name == "stress_wire":
        _, axis, eligible = _l1_wire_geometry(cells, pbc)
        components = torch.einsum("bi,bij,bj->b", axis, symmetric, axis)[:, None]
    else:
        raise ValueError(f"Unknown reduced-dimension stress {name!r}")
    return components, eligible.to(tensor.dtype)


def _dimensional_stress_loss(
    out: Dict[str, torch.Tensor], batch: Any, cfg: "TrainConfig", *,
    metric_targets: Iterable[str] = (),
    record_objectives: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Tuple[float, int]]]:
    """Masked loss and MAE for ``stress_sheet`` and ``stress_wire`` labels."""
    total = torch.zeros((), dtype=batch.positions.dtype, device=batch.positions.device)
    metrics: Dict[str, Tuple[float, int]] = {}
    requested = {str(value) for value in metric_targets}
    loss_name = str(getattr(cfg, "stress_loss", _train_config_default("stress_loss"))).strip().lower()
    for name, weight_name, delta_name in (
        ("stress_sheet", "w_stress_sheet", "sheet_stress_huber_delta"),
        ("stress_wire", "w_stress_wire", "wire_stress_huber_delta"),
    ):
        coefficient = float(getattr(cfg, weight_name, 0.0))
        if (coefficient <= 0.0 and name not in requested) or not _batch_has_label(batch, name):
            continue
        prediction = out.get(name)
        if prediction is None:
            raise ValueError(f"Model does not provide required output {name!r}")
        target = torch.as_tensor(getattr(batch, name), dtype=prediction.dtype,
                                 device=prediction.device).reshape_as(prediction)
        weight = _expanded_property_weight(batch, name, prediction, atomwise=False)
        predicted, eligible = _dimensional_stress_components(name, prediction, batch)
        reference, _ = _dimensional_stress_components(name, target, batch)
        weight = weight * eligible
        if float(weight.sum().detach().cpu()) <= 0.0:
            continue
        if coefficient > 0.0:
            if loss_name in ("mse", "huber"):
                delta = (float(getattr(cfg, delta_name, _train_config_default(delta_name)))
                         if loss_name == "huber" else None)
                term = _mechanical_norm_loss(predicted, reference, weight,
                                             shear=int(name == "stress_sheet"), delta=delta)
            else:
                raise ValueError(
                    f"Unsupported stress_loss={loss_name!r}; expected 'mse' or 'huber'"
                )
            total = total + coefficient * term
            if record_objectives:
                metrics[f"objective_{name}"] = (float(term.detach()), 1)
        metrics[name] = _masked_mae_statistics(predicted, reference, weight)
    return total, metrics


def _needs_dimensional_stress(batch: Any, cfg: "TrainConfig",
                              metric_targets: Iterable[str] = ()) -> bool:
    """Whether a reduced-dimension stress label needs the strain derivative."""
    if str(getattr(cfg, "mode", "joint")) == "response":
        return False
    requested = {str(value) for value in metric_targets}
    return any(
        (float(getattr(cfg, "w_" + name, 0.0)) > 0.0 or name in requested)
        and _batch_has_label(batch, name)
        for name in _DIMENSIONAL_STRESS_TARGETS
    )


_IPA_MODEL_FIELDS = ("enable_band_optical_baseline", "optical_band_inline", "shg_virtual_moments", "ipa_modal_screening", "shg_normalize_multipoles", "shg_bond_response",
                     "linear_normalize_multipoles", "optical_sum_budget", "optical_k_grid", "optical_band_window_ev",
                     "optical_eta_ipa_ev", "optical_ipa_grad", "optical_local_dipoles", "optical_frozen_frame", "optical_local_fields", "optical_microscopic_fields")
_CLOSURE_CHOICES = {
    "band_environment": ("legacy","multipole","coupled"),
    "optical_pair_model": ("none","independent","ladder","variational","projected","orbital"),
    "optical_axis_policy": ("prior","electronic","calibrate"),
    "optical_mesh_policy": ("fixed","archive","adaptive","cubature","rigid_stars"),
    "optical_shg_quadrature": ("auto","product","ward"),
    "optical_mixing_rule": ("additive","vertex","anchored","conserving"),
    "optical_pole_model": ("continuum","stieltjes","multiplet","resolvent"),
    "optical_population": ("auto","mesh","external","none"),
    "optical_field_model": ("legacy","gaussian_rpa","gaussian_all","site_rpa","site_all","transition"),
    "static_em_closure_mode":("legacy","coupled_exact","coupled_delta"),
    "ionic_closure":("legacy","distill","exact_delta"),
    "periodic_response":("auto","legacy","gaussian_open"),
    "elastic_eval_mode":("head","exact_hessian"),
    "elastic_eval_ions":("clamped","relaxed"),
    "phonon_eval_mode":("short_polar","coupled_exact"),
    "d4_periodic_mode":("auto","bj2","legacy"),
}
_CLOSURE_MODEL_FIELDS = (*_CLOSURE_CHOICES,"ionic_soft_thz2","optical_pair_span_ev")
# These are training controls. A spectral emphasis is never a change
# of photon grid, output amplitude, lifetime, or validation metric.
_OPTICAL_TUNING = {
    "enable_optical_phys_window":(False,None,"Energy windows","Emphasize interband edges in the training integral only."),
    "shg_irrep_loss":(False,None,"SHG tensor sectors","Use rotationally invariant signed errors for full SHG tensors. Partial data retain their component masks."),
    "optical_peak_quadrature":(False,None,"Interval peak integration","Integrate scales, coherent power and peak moments over observed complex intervals. Retain measured peak heights."),
    "w_win_rpa_edge":(2.2,4.,"Interband edge","Weight the vertical absorption onset and its high-energy shoulder."),
    "w_win_rpa_sub":(.65,1.5,"Subgap response","Use the observed subgap residual, including the reference linewidth."),
    "w_win_bse_exc":(2.6,4.,"Exciton edge","Weight exciton structure on the recorded photon axis."),
    "w_win_bse_qp":(1.4,4.,"Continuum edge","Weight the electron-hole continuum on the same photon axis."),
    "w_win_bse_band":(.9,2.,"Bound-state interval","Weight resolved binding intervals between the two edges."),
    "w_win_shg_2p":(2.8,5.,"Two-photon edge","Weight input energies near half the reference transition."),
    "w_win_shg_1p":(2.,3.,"One-photon edge","Weight input energies near the reference transition."),
    "w_win_shg_dc":(1.2,3.,"Low-frequency SHG","Resolve the observed low-frequency nonlinear response."),
    "w_win_metal_drude":(1.,4.,"Intraband response","For total RPA with free carriers, emphasize the low-frequency region."),
    "optical_log_mix":(0.,1.,"Complex log fraction","Blend phase-preserving radial asinh with the signed residual."),
    "enable_band_optical_grad":(False,None,"Optical feedback schedule","Route optical gradients to live, supervised Hamiltonians."),
    "band_optical_grad_scale":(.25,1.,"Feedback gain","Target optical gradient multiplier after the cosine ramp."),
    "band_optical_warmup_epochs":(2,1000000,"Band warm-up epochs","Hold electronic gradients from optics at zero."),
    "band_optical_ramp_epochs":(5,1000000,"Feedback ramp epochs","Increase optical feedback over these epochs."),
    "band_optical_grad_clip":(5.,1.e12,"Optical adjoint limit","Soft limit per structure in the centred orbital frame. Zero disables clipping."),
    "detach_l1_from_band_optics":(True,None,"Isolate energy backbone","Keep optical feedback off the conservative energy backbone."),
}
_OPTICAL_TUNING_FLAGS = tuple(k for k,v in _OPTICAL_TUNING.items() if type(v[0]) is bool)


def _check_optical_tuning(cfg):
    for name,(default,limit,_,_) in _OPTICAL_TUNING.items():
        value=getattr(cfg,name,default)
        if isinstance(default,bool):
            if not isinstance(value,(bool,np.bool_)):
                raise ValueError(f"{name} requires a boolean")
        elif not 0.<=float(value)<=limit:
            raise ValueError(f"{name} must lie in [0, {limit}]")
        elif isinstance(default,int) and (isinstance(value,bool) or not float(value).is_integer()):
            raise ValueError(f"{name} must be an integer")


_CLOSURE_TRAIN_FIELDS = ("w_ionic_anchor","ionic_anchor_interval","ipa_pretrain_rpa_ev","ipa_pretrain_shg_ev",*_OPTICAL_TUNING)
_CLOSURE_DETAILS = {
    **{key:(data[2],data[3]) for key,data in _OPTICAL_TUNING.items()},
    "band_environment": ("Bond environment", "Multipole resolves transverse bond fields. Coupled also includes the on-site field from neighbour pairs."),
    "optical_pair_model": ("Electron-hole model", "Use an independent transition space for BSE. Orbital requires a verified screened operator from a complete uniform k mesh. Pair models require frozen electronic gap references."),
    "optical_pair_span_ev": ("Pair energy support (eV)", "Half weight of the separable form factor, measured above the direct gap in eV. Independent of the linewidth."),
    "optical_axis_policy": ("Optical gap reference", "Use the learned prior, frozen electronic edges, or train energy corrections around the electronic edges. Frozen edges require a verified transition archive."),
    "optical_mesh_policy": ("Optical sampling mesh", "Fixed uses the selected k grid. Archive accepts each frozen mesh. Adaptive refines crossings. Cubature uses positive weights with live reciprocal bands. Rigid stars further reduces verified point orbits for a fixed structure. Use cubature for geometry derivatives."),
    "optical_shg_quadrature": ("SHG quadrature", "Auto reads the electronic archive convention, or uses the original product on live bands. Ward removes equal-frequency derivative poles on periodic meshes and enforces the lossless permutation sum. Isolated systems keep the direct dipole response."),
    "optical_mixing_rule": ("Oscillator mixing", "Additive keeps an independent correction. Vertex transfers 1% initially. Anchored starts at the calibrated physical response, with positive linear transfer and signed nonlinear interference. Conserving moves all microscopic excitations together at fixed resolution, preserving the linear oscillator sum. Supply a frozen electronic frame with microscopic fields and extra bandwidth for the shifted poles."),
    "optical_pole_model": ("Optical pole basis", "Continuum keeps the learned banks. Stieltjes uses positive quadrature. Multiplet keeps signed loop moments with a learned dipole scale. Resolvent refines its linear response with static and oscillator sum constraints. All electronic bases require frozen frames and IPA SHG axes."),
    "optical_population": ("Band edge populations", "Auto uses reciprocal probes for live electronic optics. Pure pole training and frozen frames use external site weights when supplied. Mesh uses trained bands independently of the plot path. External skips the path. None disables the original population weights."),
    "optical_field_model": ("Optical field", "Gaussian uses a single polarization envelope. Site keeps the open coordinates of each atom. RPA leaves SHG bare. All screens both. Transition requires live inline bands. Choose only one field model."),
    "static_em_closure_mode":("Static optical limit","Constrain the RPA interband limit to the energy curvature in an electric field."),
    "ionic_closure":("Ionic susceptibility","Select the pole head, sparse force-constant supervision or a screened stationary-point response."),
    "periodic_response":("Periodic Coulomb kernel","Use Gaussian charges and dipoles with open transverse boundaries for one or two periodic axes."),
    "elastic_eval_mode":("Stiffness evaluation","Choose the trained head or the Green-strain Hessian of the active energy."),
    "elastic_eval_ions":("Internal relaxation","Relax ions only at a stationary structure with a stable internal Hessian."),
    "phonon_eval_mode":("Phonon evaluation","Use total curvature on commensurate points without adding a second long-range term."),
    "d4_periodic_mode":("Periodic D4","Use charge-dependent two-body D4(BJ). Legacy checkpoints preserve their molecular mode."),
    "ionic_soft_thz2":("Ionic low-frequency window (THz²)","Set the regularization window near rigid or soft modes."),
    "w_ionic_anchor":("Ionic curvature weight","Supervise the ionic head on sampled stable structures."),
    "ipa_pretrain_rpa_ev":("RPA pretraining grid end (eV)","Maximum photon energy if the electronic archive does not supply a linear-response grid."),
    "ipa_pretrain_shg_ev":("SHG pretraining grid end (eV)","Maximum incident photon energy if the archive does not supply a second-harmonic grid."),
    "ionic_anchor_interval":("Ionic sampling interval","Use one eligible structure every specified number of training steps."),
}


def _closure_control(name):
    title,help_text = _CLOSURE_DETAILS[name]
    if name in _OPTICAL_TUNING:
        value,limit,*_=_OPTICAL_TUNING[name]
        if isinstance(value,bool):return ControlSpec(name,title,"bool",value,help=help_text)
        return ControlSpec(name,title,"int" if isinstance(value,int) else "float",value,minimum=0,
                           maximum=limit,help=help_text)
    default = (ModelConfig.__dataclass_fields__[name].default if name in _CLOSURE_MODEL_FIELDS
               else _train_config_default(name))
    if name in _CLOSURE_CHOICES:
        return ControlSpec(name,title,"choice",default,choices=_CLOSURE_CHOICES[name],help=help_text)
    lower = {"optical_pair_span_ev":1.e-6,"ionic_soft_thz2":1.e-12,"ionic_anchor_interval":1,
             "ipa_pretrain_rpa_ev":.01,"ipa_pretrain_shg_ev":.01}.get(name,0.)
    return ControlSpec(name,title,"int" if isinstance(default,int) else "float",default,minimum=lower,help=help_text)


_QUANTUM_MODEL_FIELDS = (*_CLOSURE_MODEL_FIELDS, "independent_ipa", "condition_charge", "orbital_basis", "band_cutoff", "enable_soc", "orthogonal_wannier", "k_path",
                         "q_grid", "epc_ad_mode", "frohlich_metal_gate", "epc_ewald", "epc_wire_radius", "epc_lab_frame",
                         "epc_sheet_dipoles", "pes_moment_cutoff", *_IPA_MODEL_FIELDS)
_PHONON_CACHE_MIB = 256
_EPC_SCHEDULE = dict(epc_warmup_epochs=1, epc_q_samples=4, epc_anchor_interval=16)
_QUANTUM_TRAIN_FIELDS = (*_CLOSURE_TRAIN_FIELDS, "w_band_hamiltonian", "w_epc", "w_epc_gamma", "w_band_distillation", "band_k_samples",
                         "phonon_force_penalty", "phonon_virial_penalty", "phonon_cache_mib", *_EPC_SCHEDULE)
_QUANTUM_INTEGER_FIELDS = ("ionic_anchor_interval", "band_k_samples", "phonon_cache_mib", *_EPC_SCHEDULE,
                           "band_optical_warmup_epochs","band_optical_ramp_epochs")


def _ipa_reference_value(value):
    if value is None or str(value).strip().lower() in ("auto", ""):
        return None
    if isinstance(value, str) and value.lower() in ("separate","shared"):
        return value.lower() == "separate"
    return _coerce_config_bool(value)


def _ipa_reference_choice(value):
    selected = _ipa_reference_value(value)
    return "auto" if selected is None else "separate" if selected else "shared"


def _quantum_model_options(values):
    result = {}
    for name in (*_QUANTUM_MODEL_FIELDS, "orbital_basis_spec", "enable_parity_split"):
        value = values.get(name)
        if value is None:
            continue
        if name in ("independent_ipa", "condition_charge"):
            value = _ipa_reference_value(value)
        elif name in ("orbital_basis_spec", "orbital_basis"):
            value = _orbital_name(_orbital_shells(value))
        elif name in ("q_grid", "k_path", "optical_k_grid"):
            limit = 4096 if name == "k_path" else 64
            if not float(value).is_integer() or not 1 <= float(value) <= limit:
                raise ValueError(f"{name} must be an integer from 1 to {limit}")
            value = int(float(value))
        elif name == "pes_moment_cutoff":
            value = float(value)
            if not math.isfinite(value) or value < 0.:
                raise ValueError("pes_moment_cutoff must be finite and nonnegative")
        elif name in ("band_cutoff", "epc_ewald", "epc_wire_radius", "optical_band_window_ev", "optical_eta_ipa_ev","optical_pair_span_ev"):
            value = float(value)
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f"{name} must be finite and positive")
            if name == "optical_eta_ipa_ev" and value < 1.e-5:
                raise ValueError("IPA broadening must be at least 1e-5 eV")
        elif name in _CLOSURE_CHOICES:
            value = str(value).strip().lower()
            if value not in _CLOSURE_CHOICES[name]:
                raise ValueError(f"Unknown {name} {value}")
        elif name=="ionic_soft_thz2":
            value = float(value)
            if not math.isfinite(value) or value<=0.:
                raise ValueError("ionic_soft_thz2 must be finite and positive")
        elif name == "epc_ad_mode":
            value = _epc_mode(value)
        else:
            value = _coerce_config_bool(value)
        result[name] = value
    return result


def _shg_reference(value):
    key = str(value).strip().lower()
    key = {"direct": "ipa", "pbe": "ipa", "rpa": "ipa", "exciton": "bse", "gw-bse": "bse"}.get(key, key)
    if key not in ("ipa", "bse"):
        raise ValueError("shg_energy_reference must be ipa or bse")
    return key


def _shg_axis_flags(references, default, count):
    if references is None or isinstance(references, str):
        references = [references] * count
    if len(references) != count:
        raise ValueError("SHG energy reference must specify one convention per structure")
    return [(_shg_reference(value) if value not in (None, "", "auto") else default) == "bse"
            for value in references]


def _compatible_spin_cutoff(r_max: Any, spin_cutoff: Any) -> float:
    """Return a finite positive spin cutoff bounded by the local graph cutoff."""
    local_cutoff = float(r_max)
    magnetic_cutoff = float(spin_cutoff)
    if not math.isfinite(local_cutoff) or local_cutoff <= 0.0:
        raise ValueError("r_max must be finite and greater than zero")
    if not math.isfinite(magnetic_cutoff) or magnetic_cutoff <= 0.0:
        raise ValueError("spin_cutoff must be finite and greater than zero")
    return min(magnetic_cutoff, local_cutoff)
