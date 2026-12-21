

# --------------------------------------------------------------------------
# SECTION: Unified optical response.
#
# ``static_em``, ``linear_optics_rpa``, ``exciton_bse`` and ``nonlinear_shg``
# share equivariant residues and dimension-aware projections. Poles use the
# coordinates u = omega / omega_p and eta = gamma / omega_p, so a narrow
# infra-red pole and a deep-UV pole keep the same floating-point conditioning.
# The static electronic polarizability is read from the same rank-two Gram
# residues that build the interband Re alpha_RPA(0).
# --------------------------------------------------------------------------

_OPTICAL_GAP_FLOOR = 1e-3
_FUNDAMENTAL_GAP_FLOOR = 1e-4
_GAP_OUTPUT_FIELDS = (
    "fundamental_gap_pos_ev", "zero_gap_logit", "zero_gap_prob",
    "fundamental_gap_ev", "band_gap", "fundamental_gap_expected_ev", "optical_onset_ev",
    "direct_gap_ev", "qp_correction_ev", "qp_direct_gap_ev", "bse_native_edge_ev",
    "exciton_edge_ev", "drude_weight", "gap_threshold_used",
    "ipa_fundamental_gap_pos_ev", "ipa_direct_gap_ev", "ipa_band_gap_ev",
    "ipa_zero_gap_logit", "ipa_zero_gap_prob",
)
_GAP_LOSS_FIELDS = ("w_gap_pos", "w_zero_gap", "w_optical_onset_consistency")
_OPTICAL_TRAIN_FIELDS = ("spectral_peak_loss_weight", "optical_sample_loss_cap", "bse_resonant_eta_ev",
                         "w_optical_ipa_pretrain", "shg_resolution",
                         "joint_lr_ground_scale", "joint_pes_anchor_multiplier")
_GAP_THRESHOLD_MODES = ("calibrated", "fixed")


def _gap_threshold_mode(value):
    mode = str(value).strip().lower()
    if mode == "auto_calibrated":
        mode = "calibrated"
    if mode not in _GAP_THRESHOLD_MODES:
        raise ValueError("gap_threshold_mode must be calibrated or fixed")
    return mode


def _gap_threshold(value):
    threshold = float(value)
    if not 0. <= threshold <= 1.:
        raise ValueError("gap_fixed_threshold must be between 0 and 1")
    return threshold


class _OpticalMLP(torch.nn.Sequential):
    """Invariant-feature readout with migration from a single affine map."""

    def migrate_linear(self, state, prefix):
        weight, bias = prefix + "weight", prefix + "bias"
        if weight not in state or bias not in state or any(prefix + k in state for k in self.state_dict()):
            return
        # SiLU(2x) has unit derivative at zero. Keep the old affine value and
        # Jacobian there while allowing the new hidden projection to train.
        state[prefix + "0.weight"] = 2 * torch.eye(self[0].out_features, self[0].in_features,
                                                   dtype=state[weight].dtype, device=state[weight].device)
        state[prefix + "0.bias"] = state[weight].new_zeros(self[0].out_features)
        state[prefix + "2.weight"] = state.pop(weight)
        state[prefix + "2.bias"] = state.pop(bias)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.migrate_linear(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)


def _optical_mlp(in_dim, out_dim, hidden_dim=None, *, last_std=None):
    width = in_dim if hidden_dim is None else hidden_dim
    head = _OpticalMLP(torch.nn.Linear(in_dim, width), torch.nn.SiLU(), torch.nn.Linear(width, out_dim))
    if last_std is None:
        torch.nn.init.zeros_(head[-1].weight)
    else:
        torch.nn.init.normal_(head[-1].weight, std=last_std)
    torch.nn.init.zeros_(head[-1].bias)
    return head


def _vertical_parameter(f_raw, d_raw, xp):
    """Positive indirect splitting in the unconstrained gap coordinate.

    Solve t(t-d)=a^2 for t>0, then map f and f+t through the same
    softplus. Rationalize the negative branch. At f=d=0 the excess
    energy is 0.02 log(2) eV as before. For fixed d, raising the
    fundamental gap cannot switch off the direct readout derivative.
    """
    a = math.log1p(2.*math.expm1(.02*math.log(2.)))
    root = xp.sqrt(d_raw*d_raw + 4.*a*a)
    step = xp.where(d_raw >= 0., .5*(root+d_raw),
                    2.*a*a/(root-xp.where(d_raw < 0., d_raw, 0.)))
    return f_raw + step


def _ordered_vertical(fundamental, raw, xp):
    softplus = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    candidate = softplus(raw) + _FUNDAMENTAL_GAP_FLOOR
    return fundamental + .02 * softplus((candidate - fundamental) / .02), candidate


def _ordered_transition_axis(fundamental, raw, correction, offset, fraction, floor, xp):
    """Preserve v3 absolute transition logits, imposing a smooth DFT lower bound.

    The softplus excess is in eV. Far above the fundamental gap the old
    vertical energy and both signed many-body shifts are unchanged. Apply
    the same ordering correction to all three axes, then subtract ONE Eb.
    """
    softplus = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    direct, candidate = _ordered_vertical(fundamental, raw, xp)
    alignment = direct - candidate
    qp_raw = raw + correction
    qp = softplus(qp_raw) + _FUNDAMENTAL_GAP_FLOOR + alignment
    native = softplus(qp_raw + offset) + _FUNDAMENTAL_GAP_FLOOR + alignment
    binding = qp * (1. - fraction)
    def edge(value):
        return xp.where(value < floor, floor, value)
    return direct, qp, binding, edge(qp - binding), edge(native - binding)


def _ipa_energy_axes(frames, companion=None):
    """Reference logits from *electronic* spectra only. No photon or label input.

    The indirect separation is signed for an overlap. The vertical reference
    must be nonnegative even in a semimetal. The occupation threshold is on
    the band teacher's eV scale, independent of any fitted reporting rule.
    """
    def encode(row):
        if getattr(row,"edges",None) is None:
            raise ValueError("Electronic energy anchors require certified mesh extrema")
        signed, vertical = float(row.gap), float(row.edges[2])
        if not (math.isfinite(signed) and math.isfinite(vertical)
                and vertical+1.e-10 >= max(0.,signed)):
            raise ValueError("Inconsistent vertical and fundamental electronic gaps")
        floor = _FUNDAMENTAL_GAP_FLOOR
        def inv(t):
            a = max(1.e-12,t-floor)
            return a+math.log(-math.expm1(-a))
        lo,hi = inv(signed),inv(vertical)
        return (lo,max(0.,hi-lo),2.*math.asinh((.01-signed)/.010),vertical)
    return np.array([(encode(f if g is None else g),encode(f)) for f,g in
                     zip(frames,companion if companion is not None else [None]*len(frames))])


def _referenced_energies(f, d, z, contrast, correction, fraction, floor,
                         temperature, threshold, xp, anchors, return_shifts, exciton_logit=None):
    """Energy residuals around two separately sampled independent spectra.

    A common shift is first applied to the occupied/empty separation.
    Preserve the nonnegative indirect increment in softplus coordinates,
    including exact equality for a direct reference. The two virtual
    manifolds need not even have the same basis, Hamiltonian or filling.
    The native exciton series is on the uncorrected spin-resolved axis.
    Only the *quasiparticle* series receives the additional scissor.
    """
    axes, refine = anchors[:2]
    if not refine:
        # The two electronic frames already certify vertical energies in eV.
        # Decode each immutable reference only once, before converting to
        # working precision. A float32 softplus(inv(E)) round trip on both
        # frames otherwise creates a fictitious optical scissors shift.
        # Keep the inverse coordinate for the trainable QP correction.
        raw = np.asarray(axes, dtype=np.float64)
        fundamental = np.logaddexp(raw[..., 0], 0.) + _FUNDAMENTAL_GAP_FLOOR
        vertical = np.maximum(fundamental, raw[..., 3])
        ef = _barray(np.stack((fundamental, raw[..., 0]+raw[..., 1], raw[..., 2],
                              vertical, raw[..., 3]), axis=2), f, xp)
    else:
        ef = _barray(axes, f, xp)
    sp = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    sg = torch.sigmoid if xp is torch else _mlx_sigmoid
    exp = torch.exp if xp is torch else _mlx_exp
    def base(k, sign):
        r, v, u = ef[:,k,0], ef[:,k,1], ef[:,k,2]
        if not refine:
            return r, ef[:, k, 3], u, sg(u/temperature), v
        a,b,c = (f,d,z) if contrast is None else (
            f+sign*contrast[:,0], d+sign*contrast[:,1], z+sign*contrast[:,2])
        r, v, u = r+a, v*exp(2.*xp.tanh(.5*b)), u+c
        return (sp(r)+_FUNDAMENTAL_GAP_FLOOR, sp(r+v)+_FUNDAMENTAL_GAP_FLOOR,
                u, sg(u/temperature), r+v)
    fund, direct, logit, prob, ordered = base(0, 1.)
    ig, iv, iz, ip, _ = base(1, -1.)
    if len(anchors)>2:
        qp,binding=_eh_conditioned_energies(ordered,correction,fraction,anchors[2],xp,exciton_logit=exciton_logit)
    else:
        qp = sp(ordered+correction)+_FUNDAMENTAL_GAP_FLOOR
        binding = qp*(1.-fraction)
    def onset(a):
        return xp.where(a<floor,floor,a)
    ipa = dict(ipa_fundamental_gap_pos_ev=ig, ipa_direct_gap_ev=iv,
               ipa_band_gap_ev=xp.where(ip>=threshold,0.,ig),
               ipa_zero_gap_logit=iz, ipa_zero_gap_prob=ip)
    if return_shifts:
        # The baseline scalar poles are relative to the scalar vertical
        # energy. A separate spinor pair frame uses its own origin instead.
        # Original vertical energy, even below the positive solver floor.
        origin = ef[:, 1, -1]
        ipa["_optical_shifts"] = (qp-origin,direct-origin)
    return fund,direct,logit,prob,qp,binding,onset(qp-binding),onset(direct-binding),ipa

def _electronic_references(f_raw, d_raw, z_raw, contrast, correction, offset, fraction,
                           floor, temperature, threshold, xp, *, split_axis=False, return_shifts=False, anchors=None,
                           exciton_logit=None):
    """Common and difference coordinates on the two single-particle Hamiltonians.

    Equal-size opposite increments make the two readout Jacobians orthogonal
    at the common reference. A spin-orbit change can close or reopen a gap.
    No sign or ordering assumption connects *different* Hamiltonians.
    """
    if anchors is not None:
        return _referenced_energies(f_raw, d_raw, z_raw, contrast, correction, fraction,
                                    floor, temperature, threshold, xp, anchors, return_shifts, exciton_logit)
    softplus = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    sigmoid = torch.sigmoid if xp is torch else _mlx_sigmoid
    f, d, z = f_raw, d_raw, z_raw
    if contrast is not None:
        f, d, z = f + contrast[:, 0], d + contrast[:, 1], z + contrast[:, 2]
    fundamental = softplus(f) + _FUNDAMENTAL_GAP_FLOOR
    probability = sigmoid(z / temperature)
    if split_axis:
        ordered = _vertical_parameter(f, d, xp)
        direct = softplus(ordered) + _FUNDAMENTAL_GAP_FLOOR
        qp = softplus(ordered + correction) + _FUNDAMENTAL_GAP_FLOOR
        native_qp = softplus(ordered + correction + offset) + _FUNDAMENTAL_GAP_FLOOR
        binding = qp*(1.-fraction)
        def edge(value):
            return xp.where(value < floor, floor, value)
        exciton, native = edge(qp-binding), edge(native_qp-binding)
    else:
        direct, qp, binding, exciton, native = _ordered_transition_axis(
            fundamental, d, correction, offset, fraction, floor, xp)
    if contrast is None:
        ig, iv, iz, ip = fundamental, direct, z, probability
    else:
        ig = softplus(f_raw - contrast[:, 0]) + _FUNDAMENTAL_GAP_FLOOR
        if split_axis:
            ipa = _vertical_parameter(f_raw-contrast[:, 0], d_raw-contrast[:, 1], xp)
            iv = softplus(ipa) + _FUNDAMENTAL_GAP_FLOOR
        else:
            iv, _ = _ordered_vertical(ig, d_raw - contrast[:, 1], xp)
        iz = z_raw - contrast[:, 2]
        ip = sigmoid(iz / temperature)
    ipa = {"ipa_fundamental_gap_pos_ev": ig, "ipa_direct_gap_ev": iv,
           "ipa_band_gap_ev": xp.where(ip >= threshold, 0., ig),
           "ipa_zero_gap_logit": iz, "ipa_zero_gap_prob": ip}
    if return_shifts:
        a = ordered if split_axis else d
        # alignment and the soft gap floor cancel in this difference.
        base = softplus(a)
        ipa["_optical_shifts"] = (softplus(a+correction)-base, softplus(a+correction+offset)-base)
    return fundamental, direct, z, probability, qp, binding, exciton, native, ipa


class UnifiedElectronicPrior(torch.nn.Module):
    """Ordered DFT energies with separate QP, exciton and archive references."""
    _version = 6
    _transition_heads = ("direct_gap", "qp_correction", "native_offset")

    def __init__(self, hidden: int, floor: float = _OPTICAL_GAP_FLOOR, *, independent_ipa=False):
        super().__init__()
        self.floor = max(float(floor), _OPTICAL_GAP_FLOOR)
        # A serialized convention bit keeps bare state_dict, warm-start and
        # whole-module loads equivalent. Mirror it in Python only at load
        # time to avoid a scalar device synchronization on every forward.
        self.register_buffer("gap_axis_increment", torch.tensor(True))
        self.split_axis = True
        # Preserve the names of the released electronic readouts for checkpoint transfer.
        self.gap = torch.nn.Linear(hidden, 1)
        self.metal = torch.nn.Linear(hidden, 1)
        self.exciton = torch.nn.Linear(hidden, 1)
        with torch.random.fork_rng(devices=[]):
            self.fundamental_gap_pos = torch.nn.Linear(hidden, 1)
            self.drude = torch.nn.Linear(hidden, 1)
            self.trunk = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.SiLU())
            for name in self._transition_heads:
                setattr(self, name, torch.nn.Linear(hidden, 1))
            self.ipa_contrast = torch.nn.Linear(hidden, 3) if independent_ipa else None
            if independent_ipa:
                torch.nn.init.zeros_(self.ipa_contrast.weight)
                torch.nn.init.zeros_(self.ipa_contrast.bias)
        for head in (self.gap, self.metal, self.exciton, self.fundamental_gap_pos, self.drude,
                     *(getattr(self, name) for name in self._transition_heads)):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        torch.nn.init.constant_(self.exciton.bias, 1.5)
        self.temperature = 1.0
        self.threshold = 0.5
        # Reporting thresholds may be fitted on validation. Carrier physics must
        # depend only on the material, model parameters and external inputs.
        self.carrier_threshold = 0.5

    def set_calibration(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        values = metadata or {}
        temperature = float(values.get("temperature", 1.0))
        threshold = float(values.get("threshold", 0.5))
        carrier = float(values.get("carrier_threshold", getattr(self, "carrier_threshold", .5)))
        if not (math.isfinite(temperature) and temperature > 0 and 0 <= threshold <= 1 and 0 <= carrier <= 1):
            raise ValueError("Invalid gap-calibration temperature or threshold")
        self.temperature, self.threshold, self.carrier_threshold = temperature, threshold, carrier

    def migrate_legacy(self, state, prefix):
        if prefix + "gap.weight" not in state or any(k.startswith(prefix + "trunk.") for k in state):
            return
        for name, value in self.trunk.state_dict().items():
            state[prefix + "trunk." + name] = torch.zeros_like(value)
        for key in ("fundamental_gap_pos", "drude"):
            if not any(k.startswith(prefix + key + ".") for k in state):
                for part in ("weight", "bias"):
                    source = state.get(prefix + "gap." + part)
                    if source is not None:
                        state[prefix + key + "." + part] = (source.clone() if key == "fundamental_gap_pos"
                                                              else torch.zeros_like(source))

    def _migrate_transitions(self, state, prefix):
        # Copy the learned positive gap once. It is an absolute energy
        # coordinate. A pre-transition checkpoint cannot encode an increment.
        stems = tuple(prefix + n + "." for n in self._transition_heads)
        if any(k.startswith(stems) for k in state):
            return
        if prefix+"fundamental_gap_pos.weight" in state:
            state[prefix+"gap_axis_increment"] = torch.tensor(False)
        for part in ("weight", "bias"):
            old = state.get(prefix + "fundamental_gap_pos." + part)
            if old is not None:
                for name in self._transition_heads:
                    state[prefix + name + "." + part] = old.clone() if name == "direct_gap" else torch.zeros_like(old)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # The kernel migrates unversioned *nested* dictionaries as one schema.
        # Standalone priors may also arrive without PyTorch metadata.
        version = local_metadata.get("version")
        if (version is None or version < 6) and prefix+"gap.weight" in state_dict:
            state_dict.setdefault(prefix+"gap_axis_increment", torch.tensor(False))
        if version == 1 or (version is None and not prefix):
            self.migrate_legacy(state_dict, prefix)
        if version is None or version < 3:
            self._migrate_transitions(state_dict, prefix)
        if (self.ipa_contrast is not None and prefix+"gap.weight" in state_dict
                and not any(k.startswith(prefix+"ipa_contrast.") for k in state_dict)):
            for name, value in self.ipa_contrast.state_dict().items():
                state_dict[prefix+"ipa_contrast."+name] = torch.zeros_like(value)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self.split_axis = bool(self.gap_axis_increment.item())

    def forward(self, pooled: torch.Tensor, dimension: Optional[torch.Tensor] = None,
                *, return_shifts=False, anchors=None) -> Dict[str, torch.Tensor]:
        softplus = torch.nn.functional.softplus
        pooled = pooled + self.trunk(pooled)
        exciton_logit = self.exciton(pooled).squeeze(-1)
        fraction = torch.sigmoid(exciton_logit).clamp_min(torch.finfo(pooled.dtype).eps)
        contrast = getattr(self, "ipa_contrast", None)
        fundamental, direct, logit, probability, qp, binding, exciton, native_edge, ipa = _electronic_references(
            self.fundamental_gap_pos(pooled)[:, 0], self.direct_gap(pooled)[:, 0], self.metal(pooled)[:, 0],
            None if contrast is None else contrast(pooled), self.qp_correction(pooled)[:, 0],
            self.native_offset(pooled)[:, 0], fraction, self.floor, self.temperature, self.threshold, torch,
            split_axis=self.split_axis, return_shifts=return_shifts, anchors=anchors, exciton_logit=exciton_logit)
        onset, ipa_metal = ipa["ipa_direct_gap_ev"], ipa["ipa_zero_gap_prob"]
        metal_gate = ipa_metal * torch.sigmoid(12. * (ipa_metal - self.carrier_threshold))
        drude = metal_gate * softplus(self.drude(pooled).squeeze(-1) - 8.)
        drude = torch.zeros_like(drude) if dimension is None else torch.where(dimension > 0, drude, 0.)
        band_gap = torch.where(probability >= self.threshold, 0., fundamental)
        return {
            "fundamental_gap_pos_ev": fundamental, "zero_gap_logit": logit,
            "zero_gap_prob": probability, "fundamental_gap_ev": band_gap, "band_gap": band_gap,
            "fundamental_gap_expected_ev": (1. - probability) * fundamental,
            "direct_gap_ev": direct, "qp_direct_gap_ev": qp, "qp_correction_ev": qp - direct,
            "bse_native_edge_ev": native_edge,
            "optical_onset_ev": onset, "exciton_edge_ev": exciton, "drude_weight": drude,
            "gap_threshold_used": torch.full_like(fundamental, self.threshold), **ipa,
            "egap": onset, "p_metal": probability, "e_exciton": exciton, "e_binding": binding,
        }

    def anchor_loss(self, prior, target_gap, weight=1.0, mask=None):
        """Compatibility anchor that treats finite zero gaps as observed by default."""
        prediction = prior.get("fundamental_gap_pos_ev", prior.get("egap"))
        onset = prior.get("optical_onset_ev", prior.get("egap"))
        logit = prior.get("zero_gap_logit")
        if logit is None and "p_metal" in prior:
            # Older callers supplied probabilities, sometimes already rounded
            # to 0 or 1. Mask before logit to avoid 0/0 in its backward pass.
            p = prior["p_metal"]
            zero, pos = _gap_classes_tensor(target_gap.to(p).reshape(-1), mask)
            p = torch.where((zero | pos).reshape_as(p), p, .5)
            if not bool((torch.isfinite(p) & (p >= 0.) & (p <= 1.)).all()):
                raise ValueError("Observed p_metal must be a finite probability")
            logit = torch.logit(p, eps=.5*torch.finfo(p.dtype).eps)
        if logit is None:
            logit = torch.zeros_like(prediction)
        terms = _gap_supervision(prediction, logit, onset, target_gap, mask)
        return float(weight) * sum(
            (term for name, (term, _count) in terms.items() if name in ("w_gap_pos", "w_zero_gap")),
            prediction.reshape(-1)[:0].sum() + logit.reshape(-1)[:0].sum())


class ScaleInvariantPoleBank(torch.nn.Module):
    """Log-progressive pole ladder with a dimensionless causal kernel.

    The ladder starts at the supplied threshold and advances by positive
    log-spaced increments whose initial values cover 0.10-1.60 eV per step,
    reaching the deep-UV tail beyond 5 eV within a 16-pole bank. The damping
    is ``gamma_min + omega_p * softplus(xi) / Q0`` with
    ``gamma_min = max(1.5 * df, floor)``, so a coarse grid cannot alias a
    pole below the Nyquist width. The kernel itself is evaluated at
    ``u = omega / omega_p`` and ``eta = gamma / omega_p``; numerator and
    denominator stay O(1), which removes the 1/gamma^2 backward blow-up of
    the dimensional form.
    """

    def __init__(self, hidden: int, count: int, q0: float = 6.0,
                 gamma_floor: float = 0.08):
        super().__init__()
        self.count = int(count)
        self.q0 = float(q0)
        self.gamma_floor = float(gamma_floor)
        self.head = _optical_mlp(hidden, 2 * self.count)
        steps = torch.exp(torch.linspace(math.log(0.10), math.log(1.60), self.count))
        self.register_buffer("log_steps", torch.log(torch.expm1(steps)),
                             persistent=False)

    def geometry(self, pooled: torch.Tensor, threshold: torch.Tensor,
                 grid: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.geometry_and_dc(pooled, threshold, grid)[:2]

    def geometry_and_dc(self, pooled, threshold, grid=None, *, offset=None):
        packed = self.head(pooled).reshape(-1, 2, self.count)
        packed = _inline_ladder(packed,offset,torch)
        if grid is not None and grid.numel()>1:
            spacing = torch.diff(grid.reshape(-1).to(packed)).min().clamp_min(1.e-4)
        else:
            spacing = packed.new_tensor(.01)
        return _pole_parameters(packed,threshold,self.log_steps.to(packed),spacing,
                                self.q0,self.gamma_floor,torch)

    @staticmethod
    def kernel(centers: torch.Tensor, widths: torch.Tensor,
               grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(real, imaginary)`` of L_p at every grid point."""
        frequency = grid.reshape(-1).to(centers)
        u = frequency[None, :, None] / centers[:, None, :]
        eta = widths[:, None, :] / centers[:, None, :]
        real_part = 1.0 - u * u + eta * eta
        imaginary_part = 2.0 * u * eta
        denominator = real_part * real_part + imaginary_part * imaginary_part
        return real_part / denominator, imaginary_part / denominator

    @staticmethod
    def dc_weight(widths: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """``L_p(0) = 1 / (1 + eta_p^2)``, the exact static kernel limit."""
        eta = widths / centers
        return 1.0 / (1.0 + eta * eta)


class UniversalRank2Residue(torch.nn.Module):
    """Positive rank-two Gram residues shared by every linear spectrum.

    ``F_ip = a_ip I + b_ip P_perp + (1/4) sum_hk w_iph t2_ihk B_k`` and
    ``R_p = A_global sum_i F_ip F_ip^T``. Every factor transforms as
    ``R F R^T``; the Gram product is therefore positive semidefinite and
    rotation-covariant, including tilted sheets where ``P_perp`` is not
    axis aligned. The same residues give the static bridge
    ``alpha_elec(0) = sum_p R_p / (1 + eta_p^2)``.
    """

    def __init__(self, hidden: int, count: int, *, normalize_multipoles=False):
        super().__init__()
        self.count = int(count)
        self.normalize_multipoles = bool(normalize_multipoles)
        self.hidden = int(hidden)
        self.node = _optical_mlp(hidden, self.count * (self.hidden + 2), last_std=1e-2)
        self.amplitude = _optical_mlp(hidden, 1)
        # A zero Gram factor is a stationary point of every linear-spectrum
        # objective: alpha = sum_p F_p F_p^T has zero value and zero gradient
        # with respect to F at F = 0, so static_em, RPA and BSE would never
        # leave their random initialization. The small isotropic pole bias
        # keeps the factor nonzero from the first step; the traceless tensor
        # and in-plane terms still start at zero, and every factor keeps the
        # R F R^T covariance. The amplitude stays at exp(0) = 1.
        with torch.no_grad():
            bias = self.node[-1].bias.view(self.count, self.hidden + 2)
            bias[:, 0].copy_(torch.linspace(.03, .12, self.count, dtype=bias.dtype, device=bias.device))
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()),
                             persistent=False)

    def forward(self, state: BackboneState, pooled=None) -> torch.Tensor:
        num_graphs = state.num_graphs
        params = self.node(state.s).reshape(-1, self.count, self.hidden + 2)
        if pooled is None:
            pooled = scatter_mean(state.s, state.node_batch, dim_size=num_graphs)
        amplitude = torch.exp(7.0 * torch.tanh(self.amplitude(pooled).squeeze(-1) / 7.0))
        eye = _pg_eye(state.s.dtype, state.s.device)
        perpendicular = state.geometry.perpendicular[state.node_batch]
        local_t2 = torch.einsum("nhk,kij->nhij", state.t2, self.st_basis.to(state.t2))
        if getattr(self,"normalize_multipoles",False):
            _,local_t2 = _optical_local_frame(state.v, state.t2, local_t2, torch)
        gram = _optical_gram(params,local_t2,eye,perpendicular,torch)
        gram = scatter_sum(gram.flatten(1), state.node_batch, dim_size=num_graphs)
        gram = gram.reshape(num_graphs, self.count, 3, 3)
        return gram * amplitude[:, None, None, None]


def _symmetrize_rank3(tensor: torch.Tensor) -> torch.Tensor:
    """Average over the six index permutations of a trailing (3, 3, 3)."""
    leading = tensor.ndim - 3
    total = tensor
    for order in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        total = total + tensor.permute(
            *range(leading), *(leading + index for index in order))
    return total / 6.0


def _shg_polar_traces(centered, vector, cubic, matrix, reduce, graphs, xp):
    """Lift two independent polar vectors into a jk-symmetric rank-three tensor.

    Sym^3(V) = l=3 + l=1. The complementary jk-symmetric sector has l=2
    and another l=1. Normalize each lift so contraction on jk returns
    exactly the supplied vector. Aggregate first to avoid atom x pole
    x tensor intermediates. A constant gate on paired bonds cancels.
    """
    h, count = vector.shape[1], matrix.shape[0]//2
    first = cubic[..., 0, 0]+cubic[..., 1, 1]+cubic[..., 2, 2]
    density = centered[..., None]*first[:, None]
    features = _bcat((density, vector), 1, xp).reshape(len(vector), -1)
    pooled = reduce(features).reshape(graphs, 2*h, 3)
    moment = (matrix @ pooled).reshape(graphs, count, 2, 3)/math.sqrt(h)
    eye = _barray(np.eye(3), vector, xp)
    along = moment[..., :, None, None]*eye
    other = moment[..., None, :, None]*eye[:, None, :]+moment[..., None, None, :]*eye[:, :, None]
    return xp.stack(((along[:, :, 0]+other[:, :, 0])*.2,
                     (2.*along[:, :, 1]-other[:, :, 1])*.25), axis=2)


def _shg_radial_multiplets(hidden, u, cutoff, basis3, matrix, edge_sum, xp, *, site=None, mixed=None):
    """Shell-resolved odd moments of the symmetric and mixed SHG residues.

    The constant radial mode is already in the original head. T_1...T_K
    of the invariant compact cutoff separate shells without introducing a
    second atom graph or a discontinuous neighbour sort. Contract the ten
    irreducible components at the sites, never an edge x pole x 27 array.
    The centred gates remove the null mode of reciprocal directed bonds.
    """
    n, (sectors, poles, radial, width) = hidden.shape[0], matrix.shape
    if not u.shape[0]:
        zero = xp.zeros_like(hidden[:, :1, None, None, None])+matrix.sum()*0.
        empty = xp.broadcast_to(zero, (n, poles, 3, 3, 3))
        return empty if mixed is None else (empty, empty+mixed.sum()*0.)
    x = 2.*cutoff-1.
    t0, t1 = xp.ones_like(x), x
    weights = []
    for _ in range(radial):
        weights.append(cutoff*t1)
        t0, t1 = t1, 2.*x*t1-t0
    # sym^3(u) decomposes into its traceless (7) and polar (3) parts.
    cube = (u[:, :, None, None]*u[:, None, :, None]*u[:, None, None, :]).reshape(-1, 27)
    frame = basis3.reshape(7, 27)
    features = _bcat((cube@frame.T, u), 1, xp)
    packed = _bstack(weights, 1, xp)[:, :, None]*features[:, None]
    per_edge = packed.reshape(len(u), radial*10)
    if site is not None:
        pair = (cutoff[:, None, None]*u[:, :, None]*u[:, None]).reshape(len(u), 9)
        per_edge = _bcat((per_edge, pair), 1, xp)
    moments = edge_sum(per_edge)
    local = moments[:, :radial*10].reshape(n, radial, 10)
    gates = (hidden@matrix.reshape(sectors*poles*radial, width).T).reshape(n, sectors, poles, radial)
    cubic = ((gates[:, 0]@local[:, :, :7])@frame).reshape(n, poles, 3, 3, 3)
    vector = gates[:, 1]@local[:, :, 7:]
    eye = _barray(np.eye(3), hidden, xp)
    trace = (vector[..., :, None, None]*eye + vector[..., None, :, None]*eye[:, None, :]
             + vector[..., None, None, :]*eye[:, :, None])*.2
    result = (cubic+trace)/math.sqrt(radial)
    if site is not None:
        # A point group can allow SHG even if all sites are equivalent.
        # Every bond-odd scalar-gated sum then cancels. The on-site products
        # 1o x 2e and (1o)^3 survive, e.g. on an equilateral triangle. Form
        # them *before* summing sites. The outer symmetrizer enforces
        # Kleinman symmetry. Dividing by 1+coordination retains one power
        # of the density at large coordination and is smooth at isolation.
        state, local3, coeff = site
        second = moments[:, radial*10:].reshape(n, 3, 3)
        degree = second[:, 0, 0]+second[:, 1, 1]+second[:, 2, 2]
        first = local3[..., 0, 0]+local3[..., 1, 1]+local3[..., 2, 2]
        direction = first/(1.+degree[:, None])
        pair = second-degree[:, None, None]*eye/3.
        raw = state@coeff[:, :, :-1].reshape(2*poles, width).T
        gain = raw.reshape(n, 2, poles)+coeff[:, :, -1]
        u1, v1 = direction[..., :, None, None], direction[:, None, :, None]*direction[:, None, None, :]
        field = _bstack((u1*pair[:, None], first[:, :, None, None]*v1), 1, xp).reshape(n, 2, 27)
        result = result+(xp.swapaxes(gain, 1, 2)@field).reshape(n, poles, 3, 3, 3)
        if mixed is not None:
            # A frozen PES can have arbitrarily small v and t2. Supply
            # independent 1o x 2e directions from the SAME bond reduction.
            # The trace-free mixed sector (2o) is invisible to a vector
            # times delta_jk alone. Remove Sym^3 only after adding the
            # learned v x t2 path. K2-K1 removes this sector at DC.
            radial_v = _bcat((first[:, None], local[:, :, 7:]), 1, xp)
            weights = (state@mixed[:, :, :-1].reshape(poles*(radial+1), width).T
                       ).reshape(n, poles, radial+1)+mixed[:, :, -1]
            dipole = (weights@radial_v)/(math.sqrt(radial+1)*(1.+degree[:, None, None]))
            return result, dipole[..., :, None, None]*pair[:, None, None]
    return result
