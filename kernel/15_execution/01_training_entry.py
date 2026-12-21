

class _ParameterEMA:
    """Average successfully updated parameter tensors without changing training weights."""

    def __init__(self, decay):
        self.decay = float(decay)
        if not math.isfinite(self.decay) or not 0. <= self.decay < 1.:
            raise ValueError("EMA decay must be in [0, 1).")
        self.shadow = {}

    @torch.no_grad()
    def update(self, model):
        if self.decay == 0.:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            if name in self.shadow:
                self.shadow[name].lerp_(param.detach(), 1. - self.decay)
            else:
                self.shadow[name] = param.detach().clone()

    @contextmanager
    def apply(self, model):
        if not self.shadow:
            yield
            return
        parameters = dict(model.named_parameters())
        saved = {}
        try:
            with torch.no_grad():
                for name, averaged in self.shadow.items():
                    param = parameters[name]
                    saved[name] = param.detach().clone()
                    param.copy_(averaged)
            yield
        finally:
            with torch.no_grad():
                for name, value in saved.items():
                    parameters[name].copy_(value)


def train_dual_layer(cfg: TrainConfig, log: Callable, progress: Optional[Callable] = None, stop_flag: Optional[Callable] = None, _cache: Optional[Dict] = None) -> "Tuple[str, float]":
    """Train the mixed-granularity model and return ``(checkpoint_path, val_metric)``.

    The run sets torch's default dtype to the model dtype. The caller's
    default dtype is restored when training returns or raises, so a float64
    run never leaks its dtype into the calling process.
    """
    with _temporary_default_dtype(torch.get_default_dtype()):
        return _train_dual_layer_impl(cfg, log, progress, stop_flag, _cache)


@torch.no_grad()
def _pristine_transition_start(model, cfg):
    """A legacy Base may have no trained electronic readouts at all."""
    opt = getattr(model, "optical", None)
    if not isinstance(opt, UniversalOpticalKernel) or not _workflow_uses_response_terms(cfg):
        return False
    prior = opt.prior
    if (prior.split_axis or not prior.direct_gap.weight.requires_grad or
            "linear_optics_rpa" not in getattr(model, "active_sockets", ())):
        return False
    names = ("fundamental_gap_pos", "direct_gap", "qp_correction", "native_offset", "ipa_contrast")
    heads = [getattr(prior, name, None) for name in names]
    if any(torch.count_nonzero(p) for h in heads if h is not None for p in h.parameters()):
        return False
    prior.gap_axis_increment.fill_(True)
    prior.split_axis = True
    engine = mlx_engine_of(model)
    if engine is not None:
        engine.spec.split_gap_axis = True
    return True


@torch.no_grad()
def _oscillator_training_start(model, cfg, labels):
    """Set the *unit* of a pristine linear-response head on entering training.

    -lim_{w->infty} w² alpha(w) = sum_p R_p numerator_p Omega_p².
    In angstrom³ and eV a single electron contributes a0³ Eh². Use
    that unit for the isotropic seed of ONE atom at zero latent vector.
    No electron count is inferred from a finite window. The optimizer
    remains free to represent any strength and any anisotropy.
    """
    optical = getattr(model, "optical", None)
    if not isinstance(optical, UniversalOpticalKernel) or not _workflow_uses_response_terms(cfg):
        return None
    active = getattr(model, "active_sockets", ())
    if not any(label in labels and socket in active and float(getattr(cfg, weight, 0.) or 0.) > 0.
               for label, socket, weight in (
                   ("static_polarizability_reduced", "static_em", "w_static_polarizability_reduced"),
                   ("ipa_spectrum", "linear_optics_rpa", "w_ipa"),
                   ("rpa_spectrum", "linear_optics_rpa", "w_rpa"),
                   ("bse_spectrum", "exciton_bse", "w_bse"))):
        return None
    head = optical.rank2
    amp = head.amplitude[-1]
    if not amp.bias.requires_grad or not head.node[-1].bias.requires_grad:
        return None
    # A hot start, a frozen head and a checkpoint with custom residues
    # must keep their own amplitude. Compare the pristine ramp also after
    # FP32 <-> FP64 conversion. All other coordinates must be exactly zero.
    bias = head.node[-1].bias.view(head.count, -1)
    ramp = torch.linspace(.03, .12, head.count, dtype=bias.dtype, device=bias.device)
    if (not torch.allclose(bias[:, 0], ramp, rtol=2.e-7, atol=0.) or
            any(torch.count_nonzero(v) for v in (bias[:, 1:], amp.weight, amp.bias,
                                                 optical.bank.head[-1].weight, optical.bank.head[-1].bias))):
        return None
    s = bias.new_zeros(1, head.hidden)
    prior = optical.prior(s, None)
    edge = prior["egap"]
    metal = prior.get("ipa_zero_gap_prob", prior["p_metal"])
    centers, widths, dc = optical.bank.geometry_and_dc(s, edge)
    numerator = _interband_coefficients(centers, widths, dc, edge, metal, torch)[-1]
    # The first affine layer has a bias. Even at s=0 the final
    # isotropic coefficient is not generally its output bias alone.
    isotropic = head.node(s).reshape(head.count, -1)[:, 0]
    initial = float((centers.square()*numerator*isotropic.square()).sum())
    if not (math.isfinite(initial) and initial > 0.):
        raise ValueError("Cannot initialize a linear optical head with invalid oscillator strength")
    unit = .529177210903**3 * 27.211386245988**2
    # Leave headroom for the learned log-amplitude even for a one-pole basis.
    target = min(6., max(-6., math.log(unit/initial)))
    amp.bias.fill_(7.*math.atanh(target/7.))
    return math.exp(target)


def _elastic_scalar_axes(model):
    """Adam coordinates for the two rotational scalars of elastic work.

    In the ambient orthonormal Mandel space, the hydrostatic eigenvalue is
    u=3*lambda+2*mu, the five deviatoric ones are v/sqrt(5)=2*mu. Thus
    ||lambda I⊗I + 2 mu I_sym||_F² = u²+v². Change coordinates before
    projection to the periodic subspace. Only measured combinations give
    a gradient in the physical contraction. The readout is still in eV.
    """
    sockets = getattr(model, "socket_modules", {})
    if "elastic_mechanics" not in sockets:
        return ()
    layer = sockets["elastic_mechanics"].kernel.scalar[-1]
    return tuple(layer.parameters())


@torch.no_grad()
def _elastic_scalar_pullback_(axes):
    for p in axes:
        if p.grad is None:
            continue
        u, v = p.grad.unbind(0)
        u.div_(3.)
        v.mul_(.5).sub_(u).div_(math.sqrt(5.))


@torch.no_grad()
def _elastic_scalar_step(opt, axes, optical):
    selected = {id(p) for p in axes if p.grad is not None}
    anchors = []
    if selected:
        for group in opt.param_groups:
            ps = [p for p in group["params"] if id(p) in selected]
            if not ps:
                continue
            decay = 1.-float(group.get("weight_decay", 0.))*float(group["lr"])
            anchors.extend((p, p*decay) for p in ps)
    _optical_axis_step(opt, optical)
    # Store the two orthonormal increments in atomic energy units. Keep
    # AdamW's isotropic decay in the original coordinates exactly once.
    for p, old in anchors:
        u, v = ((p-old)*27.211386245988).unbind(0)
        mu = v/(2.*math.sqrt(5.))
        p.copy_(old+torch.stack(((u-2.*mu)/3., mu)))


def _optical_axis_parameters(model, optimizer):
    """Locate scalar Gram coefficients once. Both engines use this AdamW step."""
    head = getattr(getattr(model, "optical", None), "rank2", None)
    if not isinstance(head, UniversalRank2Residue):
        return ()
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    layers = [(head.node[-1], head.count)]
    ionic = getattr(model.optical, "ionic", None)
    if getattr(ionic, "project_internal", False):
        layers.append((ionic.scalar[-1], 1))
    pairs = [(p, count, groups[id(p)]) for layer, count in layers for p in layer.parameters()
             if id(p) in groups and p.requires_grad]
    # Individually orthogonal readouts are still coupled by elementwise
    # preconditioning in the sum / difference basis. Keep the moments in
    # the two *physical* axes. This is the only optimizer in both engines.
    prior = getattr(model.optical, "prior", None)
    branch = getattr(prior, "ipa_contrast", None)
    if branch is not None:
        for name in ("weight", "bias"):
            contrast = getattr(branch, name)
            heads = tuple(getattr(getattr(prior, k), name)
                          for k in ("fundamental_gap_pos", "direct_gap", "metal"))
            group = groups.get(id(contrast))
            if group is not None and all(groups.get(id(t)) is group and t.requires_grad
                                         for t in (contrast, *heads)):
                pairs.append((contrast, heads, group))
    return tuple(pairs)


@torch.no_grad()
def _optical_axis_gradients_(pairs):
    # F = a I + b P_perp + T = u P_parallel + v P_perp + T.
    # u = a, v = a+b. Adam moments should describe independent
    # projector amplitudes, including when just one subspace exists.
    for parameter, poles, _ in pairs:
        if parameter.grad is not None:
            if isinstance(poles, tuple):
                # u=(common+contrast)/2 and v=(common-contrast)/2.
                # Preserve the old single-axis step and store the two
                # preconditioners separately. Do not densify missing grads.
                for i, common in enumerate(poles):
                    if common.grad is not None:
                        diff = parameter.grad[i:i+1]
                        ipa = common.grad - diff
                        common.grad.add_(diff)
                        diff.copy_(ipa)
                continue
            grad = parameter.grad.view(poles, -1, *parameter.shape[1:])
            grad[:, 0].sub_(grad[:, 1])


@torch.no_grad()
def _optical_axis_step(optimizer, pairs):
    """Update in (u,v) but retain (a,b) in every forward and checkpoint."""
    undo, axes = [], []
    for parameter, poles, group in pairs:
        if parameter.grad is not None:
            decay = 1.-float(group["lr"])*float(group["weight_decay"])
            if isinstance(poles, tuple):
                for i, common in enumerate(poles):
                    if common.grad is not None:
                        delta = parameter[i:i+1]
                        axes.append((common, delta, common*decay, delta*decay))
                continue
            rows = parameter.view(poles, -1, *parameter.shape[1:])
            undo.append((rows, rows[:, 0]*decay))
    optimizer.step()
    for common, delta, old_common, old_delta in axes:
        step_v = delta - old_delta
        delta.copy_(old_delta + (common - old_common) - step_v)
        common.add_(step_v)
    # Decoupled AdamW decay commutes with the linear change of variables.
    # Only the preconditioned increment in u is subtracted from the v step.
    for rows, old in undo:
        rows[:, 1].add_(old.sub_(rows[:, 0]))


def _band_adam_groups(model, parameters, lr, log=None):
    """Measure Adam steps of *raw* equivariant coefficients in energy units.

    For a unit-variance hidden feature the squared Frobenius norm in an
    orthonormal CG basis grows as hidden width times the number of reduced
    elements. A site is used once per Bloch row (normalize per orbital).
    Hopping blocks are summed with unit-modulus phases (normalize per bond).
    This is a diagonal change of optimizer coordinates, not a rescaling of
    H or S. Radial/chemical inputs already use normalized features. Both
    backends update the same parameters, including on warmup transitions.
    """
    params = list(parameters)
    rate = float(lr)
    if "band_hamiltonian" not in getattr(model, "active_sockets", ()):
        return [{"params": params, "lr": rate}]
    head = model.socket_modules["band_hamiltonian"]
    n = sum(2*l+1 for l in head.shells)
    scales = {id(head.onsite): ("site", min(1., math.sqrt(n/head.onsite[0].numel()))),
              id(head.hopping): ("bond", 1./math.sqrt(head.hopping[0].numel()))}
    # The two diagonal coordinates are in eV, unlike a normalized CG
    # coefficient. Use a Hartree as the atomic energy unit. A local
    # one-orbital shift has RMS 1/sqrt(n) in a site's orbital trace.
    # Spin duplicates the same shift, so it does not enter the metric.
    atomic_unit = 27.211386245988
    # A universal shell coefficient displaces the same orbital on every
    # chemical site. Its norm in the element table is sqrt(Z) times the
    # norm of a local shift. Index zero is padding, never a species.
    site_unit = atomic_unit*math.sqrt(n)
    scales[id(head.shell_energy)] = ("shell", site_unit/math.sqrt(head.species_energy.shape[0]-1))
    scales[id(head.species_energy)] = ("chemical", site_unit)
    if hasattr(head, "bond_shell"):
        scales[id(head.bond_shell)] = ("transfer", 4.)
    if hasattr(head, "spin_orbit_shell"):
        scales[id(head.spin_orbit_shell)] = ("site-SOC", 4.)
    primary = [p for p in params if id(p) not in scales]
    groups = [{"params": primary, "lr": rate}] if primary or not params else []
    detail = []
    for p in params:
        if id(p) in scales:
            name, factor = scales[id(p)]
            groups.append({"params": [p], "lr": rate*factor})
            detail.append(f"{name}={rate*factor:.5g}")
    if detail and log is not None:
        log(f"[{_now()}] Band AdamW initial rates " + " ".join(detail) + f" radial={rate:.5g}")
    return groups


def _joint_ground_lr(cfg):
    return float(cfg.lr_ground) if cfg.lr_ground is not None else float(cfg.joint_lr_ground_scale) * float(cfg.lr)


_JOINT_PES_WEIGHTS = ("w_energy", "w_forces", "w_stress", "w_stress_sheet", "w_stress_wire")
_CHECKPOINT_LOSS_WEIGHTS = _JOINT_PES_WEIGHTS + (
    "w_piezoelectric", "w_magnetoelastic", "w_dipole", "w_polarizability", "w_charges",
    "w_atomic_dipoles", "w_atomic_polarizability", "w_c6", "w_bec", "w_magnetic_moments",
    "w_effective_field", "w_j", "w_di", "w_dmi", "w_waloss", "waloss_diagonal_weight",
    "waloss_off_diagonal_weight", "w_bec_sum_rule", "w_coupling_consistency",
    "w_elastic_consistency", "w_dynamical_matrix", "w_phonon_trace",
)


def _migrate_checkpoint_loss_weights(metadata):
    """Expose reusable weights from legacy training bundles when their anchor is known."""
    weights = metadata.get("loss_weights")
    if not isinstance(weights, dict) or "loss_weights_basis" in metadata:
        return
    mode = metadata.get("training_mode")
    multiplier = metadata.get("joint_pes_anchor_multiplier") if mode == "joint" else 1.
    anchored = {name: weights[name] for name in _JOINT_PES_WEIGHTS if name in weights}
    if (mode not in ("base", "response", "joint") or not isinstance(multiplier, (float, int))
            or not math.isfinite(multiplier) or multiplier <= 0.
            or any(not isinstance(v, (float, int)) for v in anchored.values())):
        metadata["loss_weights_basis"] = "legacy_unspecified"
        return
    configured = dict(weights)
    configured.update({name: value / multiplier for name, value in anchored.items()})
    metadata.update(loss_weights=configured, effective_loss_weights=dict(weights), loss_weights_basis="configured")
