

# quantile, minimum fraction of the channel peak, dynamic weight, peak weight, dynamic cap
_SPECTRAL_CHANNEL_SETTINGS = {
    "rpa": (.75, .10, 1., .15, 3.),
    "bse": (.90, .15, 2., .50, 4.),
    "shg": (.95, .20, 2., .60, 4.),
}


def _frequency_weights(grid):
    weights = torch.gradient(grid)[0].abs() if grid.numel() > 1 else torch.ones_like(grid)
    return weights / weights.mean().clamp_min(torch.finfo(grid.dtype).tiny)


def _resolved_optical_dc(grid, xp):
    # Energies are in eV. Some exporters replace zero by a tiny positive
    # endpoint to avoid division by zero. Only accept the endpoint when
    # the displacement is also negligible compared with its own bin.
    dc = grid == 0.
    if grid.shape[0] > 1:
        near = xp.abs(grid) <= 1.e-8
        left = (grid == grid[0]) & (xp.abs(grid[0]) <= 1.e-5*xp.abs(grid[1]-grid[0]))
        right = (grid == grid[-1]) & (xp.abs(grid[-1]) <= 1.e-5*xp.abs(grid[-1]-grid[-2]))
        dc = dc | (near & (left | right))
    return dc


def _shg_observed_symmetric(dc, counts, xp):
    """Least-squares projection on the observed static permutation orbits."""
    sym = _symmetrize_rank3 if xp is torch else _mlx_symmetrize_rank3
    shape = (dc.shape[0], 3, 3, 3)
    numerator = sym(dc.reshape(shape)).reshape(dc.shape)
    weights = counts.to(dc.dtype) if xp is torch else counts.astype(dc.dtype)
    denom = sym(weights.reshape(shape)).reshape(dc.shape)
    return numerator/xp.where(denom > 0., denom, 1.)


def _observed_dc_shg(pred, ref, mask, grid, floor, xp):
    # A static, dispersionless tensor can only respond in Sym^3(V).
    # Fit the attainable part once in a Frobenius metric. Orthogonal
    # disagreement stays visible in physical MAE and the data audit.
    seen = mask[..., 0] & _resolved_optical_dc(grid, xp)[None, :, None]
    count = xp.sum(seen, axis=1)
    def projection(values):
        total = xp.sum(xp.where(seen, values[..., 0], 0.), axis=1)
        return _shg_observed_symmetric(total, count, xp)
    target = projection(ref)
    error = projection(pred)-target
    mass = xp.sum(count*target*target, axis=-1)
    norm = xp.sum(count, axis=-1)
    noise = _coherent_resolution(mass/xp.where(norm > 0, norm, 1), floor, xp)
    strength = mass+noise*noise
    mismatch = xp.sum(count*error*error, axis=-1)
    return xp.log1p(.5*mismatch/xp.where(strength > 0., strength, 1.))


def _finite_window_kk(pred, ref, grid, mask, scale, floor, xp, *, eta=None):
    """Compare matched, signed dispersion moments on observed intervals.

    A full, real retarded response admits the static measure dω/ω.
    An observation of the resonant part alone at ω+iη need not have
    Im K+(iη)=0. Its positive half-line is not a static KK integral.
    Compare the absorptive Cauchy moment at the observation resolution
    instead, ω dω/(ω²+η²) = d log |ω+iη|. This includes the observed
    first interval and is finite as the first positive point approaches
    zero. No assumed negative-frequency completion or missing UV mass.
    """
    dc = _resolved_optical_dc(grid, xp)
    positive = ((grid > 0.) & ~dc)[None, :]
    if eta is None:
        log_grid = xp.log(xp.where(positive, grid[None, :], 1.))
    else:
        width = eta.reshape(-1, 1)
        positive = positive | ((width > 0.) & dc[None, :])
        axis = xp.where(dc, 0., grid)
        radius2 = axis[None, :]*axis[None, :] + width*width
        log_grid = .5*xp.log(xp.where(positive, radius2, 1.))
    step = xp.abs(log_grid[:, 1:]-log_grid[:, :-1])/math.pi
    active = mask[..., 1] & positive[..., None]
    weights = (active[:, 1:] & active[:, :-1])*step[..., None]
    def moment(v):
        return xp.sum(weights*(v[:, 1:]+v[:, :-1]), axis=1)
    mass = moment(xp.abs(ref[..., 1]))
    # Retain the sign of measured off-diagonal entries, even when their
    # signed integral vanishes. The scale uses total variation instead.
    strength = xp.maximum(mass, scale[:, 0])
    delta = moment(pred[..., 1]-ref[..., 1])/strength
    return _huber_elements(xp.arcsinh(delta), .5, xp), mass > floor


def _complex_tensor_direction(pred, ref, frequency_weights, grid, floor, xp):
    """Half the squared chord between normalized, signed complex spectra.

    For a complete tensor the real part of the Hermitian Frobenius
    product is invariant under a shared orthogonal transformation. Real and
    imaginary parts share one norm. Invisible components carry no mass.
    Append a common noise coordinate in the native unit of the channel.
    This fixes the zero-vector ambiguity without an arbitrary phase, and
    the minimum and derivative at equality are exactly zero. DC has its
    own permutation-symmetric objective.
    """
    w = frequency_weights*(~_resolved_optical_dc(grid, xp))[None, :, None]
    peak = torch.amax if xp is torch else xp.max
    mass = xp.sum(peak(w, axis=-1), axis=1)
    w = (w / xp.where(mass > 0., mass, 1.)[:, None, None])[..., None]

    def unit(a):
        inverse = 1./xp.sqrt(xp.sum(w*a*a, axis=(1, 2, 3)) + floor**2)
        return a*inverse[:, None, None, None], floor*inverse

    p, dp = unit(pred)
    y, dy = unit(ref)
    return .5*(xp.sum(w*(p-y)**2, axis=(1, 2, 3)) + (dp-dy)**2)


def _absorption_shape(pred, ref, mask, grid, floor, xp):
    """Squared cumulative distance of two measured absorption distributions.

    Restrict every interval to quadratures present at BOTH ends. Include
    both the usual CDF and that of the first of sixteen draws from this
    distribution (a smooth early-weight statistic). Neither is equated to
    a fundamental gap. A dark transition contributes no evidence for a gap.
    Normalization includes a shared small mass at the high-energy boundary
    so a prediction near zero remains differentiable and finite.
    """
    measured = mask[..., 1]
    common = measured[:, 1:] & measured[:, :-1]
    size = xp.abs(grid[1:]-grid[:-1])[None, :]*xp.any(common, axis=-1)
    span = xp.sum(size, axis=1)
    # A zero reference still has the signed residual objective.
    def distribution(y):
        def norm(x):
            y = xp.where(common, x, 0.)
            power = xp.sum(y*y, axis=-1)
            return power/(xp.sqrt(power+1.e-12)+1.e-6)
        area = .5*size*(norm(y[:, :-1, :, 1])+norm(y[:, 1:, :, 1]))
        mass = xp.sum(area, axis=1)
        denominator = mass+(.001*floor)*span
        # Mid-interval CDF. Avoid assigning a one-bin onset to its left endpoint.
        partial = xp.cumsum(area, axis=1)-.5*area
        cdf = partial/xp.where(denominator > 0., denominator, 1.)[:, None]
        cdf = xp.clip(cdf, 0., 1.)
        survival = 1.-cdf
        for _ in range(4):
            survival = survival*survival
        return cdf, survival, mass
    a, low, _ = distribution(pred)
    b, target, mass = distribution(ref)
    distance = xp.sum(size*((a-b)**2 + (low-target)**2), axis=1)
    return xp.where(mass > 0., distance, 0.)


def _coherent_resolution(power, floor, xp):
    """Tensor norm for relative phase comparisons, in the reported unit.

    Retain the component floor in the pointwise objective. When a whole
    tensor is weak, an absolute floor per Cartesian entry would suppress
    its direction several times. Use one noise coordinate for the tensor,
    bounded away from zero even for a destructive interference node.
    """
    rms = xp.sqrt(power + (.01*floor)**2)
    return xp.where(power > 0., xp.clip(.5*rms, .01*floor, floor), floor)


def _coherent_tensor_error(pred, ref, frequency_weights, floor, xp):
    """Frequency integral of signed tensor error, relative to the observed norm.

    Taking the Frobenius norm *after* subtraction retains phase and sign
    and makes a broadband error visible even for a narrow high peak.
    """
    peak = torch.amax if xp is torch else mx.max
    w = peak(frequency_weights, axis=-1)
    regularizer = .1*floor
    def mass(x):
        value = xp.sum(x*x, axis=(2, 3))
        norm = value/(xp.sqrt(value+regularizer**2)+regularizer)
        return xp.sum(w*norm, axis=1)
    n = xp.sum(w, axis=1)
    power = xp.sum(w*xp.sum(ref*ref, axis=(2,3)), axis=1)/xp.where(n > 0., n, 1.)
    denominator = mass(ref)+_coherent_resolution(power, floor, xp)*n
    return xp.arcsinh(3.*mass(pred-ref)/xp.where(denominator > 0., denominator, 1.))


def _spectral_window_probes(pred, ref, mask, grid, floor, xp):
    """Compare both signed quadratures after the same finite-window broadening.

    A retarded pole unresolved at point frequency can still be localized
    by its response over a finite energy interval. Use the Poisson kernel
    on the recorded positive half-line only. This statistic needs no
    assumption about the missing tail, the negative-frequency partner or
    the number of electrons represented by the window. It also applies to
    a resonant-only observation. The predicted material is not broadened.
    """
    if grid.shape[0] < 2:
        return 0.
    hi = torch.amax if xp is torch else xp.max
    common = mask[:, 1:] & mask[:, :-1] & ((grid[1:] >= 0.) & (grid[:-1] >= 0.))[None, :, None, None]
    dx = .5*xp.abs(grid[1:]-grid[:-1])[None, :, None, None]*common
    zero = xp.zeros_like(dx[:, :1])
    weight = _bcat((zero, dx), 1, xp)+_bcat((dx, zero), 1, xp)
    visible = xp.any(xp.any(weight > 0., axis=-1), axis=-1)
    upper = hi(xp.where(visible, grid[None], 0.), axis=1)
    half_width = xp.where(upper > 0., upper, 1.)[:, None, None]/16.
    offset = grid[None, None, :]/half_width-_barray(np.arange(1., 16., 2.), grid, xp)[None, :, None]
    kernel = 1./(math.pi*half_width*(1.+offset*offset))
    def smear(x):
        return kernel @ (weight*x).reshape(x.shape[0], x.shape[1], -1)
    y = smear(ref)
    delta = smear(pred)-y
    power = xp.sum(y*y, axis=2)
    scale2 = power+_coherent_resolution(power, floor, xp)**2
    return xp.mean(xp.log1p(.5*xp.sum(delta*delta, axis=2)/scale2), axis=1)


def _observed_imaginary_axis(pred, ref, mask, grid, floor, xp):
    """Cauchy moments of a real retarded susceptibility at imaginary frequency.

    Compare identical finite intervals, never fill missing spectral weight.
    Positive and negative frequencies are conjugate in SHG, hence the
    integrand (xi Re + omega Im)/(pi (xi²+omega²)). The truncated
    integral is a signed statistic, not a reconstruction of the full DC.
    Five octaves probe both slow polarization and rapid sign reversals.
    """
    if grid.shape[0] < 2:
        return 0.
    maximum = torch.amax if xp is torch else mx.max
    observed = xp.any(xp.any(mask, axis=-1), axis=-1)
    upper = maximum(xp.where(observed, grid[None, :], 0.), axis=1)
    steps = _barray([.5, .25, .125, .0625, .03125], grid, xp)
    xi = xp.where(upper > 0., upper, 1.)[:, None, None]*steps[None, :, None]
    omega = grid[None, None, :]
    common = mask[:, 1:] & mask[:, :-1] & ((grid[1:] >= 0.) & (grid[:-1] >= 0.))[None, :, None, None]
    w = (.5/math.pi)*xp.abs(grid[1:]-grid[:-1])[None, :, None, None]*common
    zeros = xp.zeros_like(w[:, :1])
    coverage = _bcat((zeros, w), 1, xp)+_bcat((w, zeros), 1, xp)
    inv = 1./(xi*xi+omega*omega)
    kernel = _bstack((xi*inv, omega*inv), -1, xp).reshape(pred.shape[0], 5, -1)
    def integral(x):
        values = xp.swapaxes(coverage*x, 2, 3).reshape(x.shape[0], -1, x.shape[2])
        return kernel @ values
    target = integral(ref)
    delta = integral(pred)-target
    power = xp.sum(target*target, axis=-1)
    norm = power+_coherent_resolution(power, floor, xp)**2
    return xp.mean(xp.log1p(.5*xp.sum(delta*delta, axis=-1)/norm), axis=1)


def _spectral_anchors(batch,out,cfg,channel,dimension,*,teacher=False,shared_axis=None):
    """Training-only observations in the *recorded* transition convention.

    The scalar IPA and quasiparticle/spinor frames need not even have
    the same metallicity. A path extremum is at best an upper bound.
    Never use a signed archive binding label as an optical redshift.
    If no anchor exists leave the unweighted measurement intact.
    """
    n=dimension.numel()
    like=next(x for x in out.values() if torch.is_tensor(x) and x.is_floating_point())
    zero=like.new_zeros(n)
    absent=torch.full_like(zero,torch.nan)
    def vec(v):
        if v is None:return absent
        q=torch.as_tensor(v,device=zero.device,dtype=zero.dtype).detach().reshape(-1)
        if len(q) not in (1,n):raise ValueError("Expected one transition reference per structure")
        return q.expand(n)
    def seen(name):
        v=getattr(batch,name,None)
        if v is None:return absent
        w=vec(getattr(batch,name+"_mask",getattr(batch,name+"_weight",1.)))
        return torch.where(torch.isfinite(w)&(w>0.),vec(v),absent)
    def prior(name):
        return vec(out.get(name))
    def first(*sources):
        result=absent
        for x in reversed(sources):
            result=torch.where(torch.isfinite(x)&(x>=0.),x,result)
        return result
    model=getattr(cfg,"model",None)
    split=(bool(getattr(model,"independent_ipa",False)) or getattr(model,"optical_axis_policy","prior")!="prior"
           if shared_axis is None else not shared_axis)
    active=prior("ipa_active")>0.
    def computed(key):
        return torch.where(active,prior(key),absent)
    shared=first(seen("direct_gap"),seen("direct_gap_ev"))
    live=torch.where(prior("band_teacher_mask")>0.,prior("band_direct_gap_ev"),absent)
    # On a shared energy axis use the same priority as the regression
    # objective. A path-only direct gap is an upper bound on the true
    # onset and must never define a transparent interval.
    main_gap=first(seen("band_gap"),seen("fundamental_gap"))
    ipa_gap=seen("ipa_band_gap")
    ipa_direct=first(seen("ipa_direct_gap"),seen("ipa_direct_gap_ev"))
    fundamental=first(main_gap,ipa_gap) if not split else ipa_gap
    shared=torch.where(shared+_FUNDAMENTAL_GAP_FLOOR<main_gap,absent,shared)
    ipa_direct=torch.where(ipa_direct+_FUNDAMENTAL_GAP_FLOOR<fundamental,absent,ipa_direct)
    direct=first(absent if split else shared,ipa_direct,
                 torch.where(fundamental>_FUNDAMENTAL_GAP_FLOOR,fundamental,absent) if teacher and channel=="rpa" else absent,
                 computed("ipa_guarded_direct_ev"),prior("ipa_direct_gap_ev"),
                 prior("optical_onset_ev"),absent if split else prior("direct_gap_ev"),
                 absent if split or teacher else live)
    qp=first(seen("qp_direct_gap"),seen("qp_direct_gap_ev"),prior("qp_direct_gap_ev"))
    exc=first(seen("exciton_edge_ev"),prior("exciton_edge_ev"))
    def state(gap,prob):
        # Follow the same convention as the electronic classifier.
        return torch.where(gap==0.,1.,torch.where(gap>_FUNDAMENTAL_GAP_FLOOR,0.,prob))
    mesh_gap=computed("ipa_guarded_gap_ev")
    mesh_p=torch.where(torch.isfinite(mesh_gap),(mesh_gap<=_IPA_DEG_EV).to(zero),absent)
    pe=state(main_gap,prior("zero_gap_prob"))
    pi=state(fundamental,
             first(mesh_p,prior("ipa_zero_gap_prob"),absent if split else pe))
    p=pi
    if channel=="bse":
        native=vec(getattr(batch,"bse_native_axis",False))>0.
        # Rigid scissor: shift the continuum and its bound states by
        # the same amount. No imposed gap between degenerate edges.
        raw_exc=first(seen("bse_native_edge_ev"),prior("bse_native_edge_ev"))
        binding=first(prior("optical_binding"),prior("qp_direct_gap_ev")-prior("exciton_edge_ev"))
        raw_qp=first(seen("bse_native_direct_ev"),raw_exc+binding,shared)
        exc=torch.where(native,raw_exc,exc)
        qp=torch.where(native,raw_qp,qp)
        frames=_bse_frames(batch)
        if frames is not None and "bse_observable_spectrum" in out:
            frame=_bindex(frames,qp,torch)
            use=(frame>0)&(vec(_bse_observation_width(batch))>0.)
            origin=torch.where(frame==2, first(ipa_direct,prior("ipa_direct_gap_ev")),
                               first(shared,prior("direct_gap_ev")))
            bound=first(seen("exciton_binding"),binding)
            exc=torch.where(use,(origin-bound).clamp_min(0.),exc)
            qp=torch.where(use,origin,qp)
        p=pe
        if "ipa_pair_passive_edge_ev" in out and "ipa_pair_margin_ev" in out:
            # The cyclic dipole space may start *above* the lowest dark
            # excitation. Match the spectrum actually observed, row by row.
            # A signed TDA pole is not a tiny positive absorption onset.
            pair=prior("ipa_pair_active")>0.
            eta=_bse_observation_width(batch) if "bse_observable_spectrum" in out else None
            resonant=vec(eta)>0.
            signed=prior("ipa_pair_margin_ev")
            passive=prior("ipa_pair_passive_edge_ev")
            if not torch.isfinite(torch.where(pair,signed+passive,zero)).all():
                raise FloatingPointError("Nonfinite electron-hole window reference")
            # A passive extension across an unstable native margin uses
            # the QP axis. A positive-frequency TDA measurement stays on
            # the native axis even if its first pole lies outside the scan.
            use_native=native&(resonant|(signed>0.))
            measured=torch.where(use_native,seen("bse_native_edge_ev"),seen("exciton_edge_ev"))
            onset=torch.where(resonant,signed,passive)
            onset=torch.where(torch.isfinite(measured)&(measured>0.),measured,onset)
            # Keep the continuum independent. Adding binding to a clipped
            # or dark-space onset would move the vertical gap as well.
            continuum=torch.where(use_native,first(seen("bse_native_direct_ev"),prior("direct_gap_ev")),
                                    first(seen("qp_direct_gap"),seen("qp_direct_gap_ev"),prior("qp_direct_gap_ev")))
            exc=torch.where(pair,onset,exc)
            qp=torch.where(pair,continuum,qp)
    if channel=="shg":
        use=torch.as_tensor(_shg_axis_flags(getattr(batch,"shg_energy_reference",None),
                         getattr(model,"shg_energy_reference","ipa"),n),device=zero.device)
        direct=torch.where(use,exc,direct)
        p=torch.where(use,pe,pi)
    p=first(p,zero)
    total=(dimension.to(zero.device)>0)&~(vec(getattr(batch,"rpa_interband_only",False))>0.)
    if teacher or channel!="rpa":
        total=torch.zeros_like(total)
    return dict(direct_gap=direct,shg_ref=direct,e_exciton=exc,e_qp=qp,
                p_metal=p,total_rpa=total)


def _spectral_window_packet(anchors,channel,pred,cfg,dimension):
    """Detached compact inputs. Weights themselves are evaluated on the loss backend."""
    n=pred.shape[0]
    def field(key,default=float("nan")):
        y=anchors.get(key,default)
        x=torch.as_tensor(y,device=pred.device,dtype=pred.dtype).detach().reshape(-1)
        if len(x) not in (1,n):raise ValueError(f"Invalid optical anchor shape for {key}")
        return x.expand(n)
    def amount(key):
        name="w_win_"+key
        default,limit,*_=_OPTICAL_TUNING[name]
        value=float(getattr(cfg,name,default))
        if not 0.<=value<=limit:raise ValueError(f"Invalid spectral window strength for {name}")
        return pred.new_full((n,),value)
    metal=field("p_metal",0.)
    if not torch.isfinite(metal).all():
        raise FloatingPointError("Nonfinite carrier probability in spectral window")
    carrier=amount("metal_drude")*(field("total_rpa",1.)>0.) if dimension and channel=="rpa" else 0.*metal
    cut=field("direct_gap")
    if channel=="bse":
        cut=field("e_exciton")
        params=amount("bse_exc"),amount("bse_qp"),amount("bse_band")
        edge=field("e_qp")
    elif channel=="rpa":
        params=amount("rpa_edge"),amount("rpa_sub"),metal*0.
        edge=cut
    elif channel=="shg":
        if "shg_ref" in anchors:cut=field("shg_ref")
        params=amount("shg_2p"),amount("shg_1p"),amount("shg_dc")
        edge=cut
    else:
        raise ValueError("Unknown optical channel")
    ok=torch.isfinite(cut)&(cut>=0.)
    use=torch.isfinite(edge)&(edge>=cut)
    c=torch.where(ok,cut,0.)
    if channel=="bse":
        # A valid continuum needs no observable bound state. The plateau
        # requires both endpoints in order, never the absolute separation.
        bright=ok&(cut>0.)
        continuum=torch.isfinite(edge)&(edge>0.)
        return torch.stack((c,torch.where(continuum,edge,c),metal.clamp(0.,1.),carrier,
                            params[0]*bright,params[1]*continuum,params[2]*(bright&use)),1)
    return torch.stack((c,torch.where(ok&use,edge,c),metal.clamp(0.,1.),carrier,
                        params[0]*ok,params[1]*(ok&use),params[2]*(ok&use)),1)


def _physical_window_weights(grid, packet, channel, xp):
    """Bounded energy window. An actual free-carrier term only belongs to total RPA.

    The effective measure is normalized *after* intersection with each
    complex component's finite observations. Quadrature identities, peak
    centroids and physical MAE always keep their own original measures.
    """
    op=_ArrayOps(xp,grid)
    data=op.stop(packet)
    w=grid[None,:]
    e,c,p,d,a,b,h=(data[:,j:j+1] for j in range(7))
    def bell(x,sigma):
        t=op.clip(x/sigma,-40.,40.)
        return op.exp(-.5*t*t)
    if channel=="rpa":
        width=xp.where(w<e,op.floor(.10*e,.18),op.floor(.22*e,.40))
        sub=1./(1.+op.exp(op.clip((w-e+.15)/.12,-40.,40.)))
        signal=a*bell(w-e,width)+b*sub
    elif channel=="bse":
        t=op.clip((w-.5*(e+c))/op.floor(.5*(c-e),.25),-8.,8.)
        interval=c-e
        # A vanishing binding energy cannot have a finite plateau.
        flat=(interval*interval)/(interval*interval+.05**2)
        signal=a*bell(w-e,.24)+b*bell(w-c,.35)+h*flat*op.exp(-((t*t)**2))
    elif channel=="shg":
        signal=(a*bell(w-.5*e,op.floor(.11*e,.20))+b*bell(w-e,op.floor(.16*e,.30))
                +h*bell(w,.18))
    else:
        raise ValueError("Unsupported optical window channel")
    return 1.+(1.-p)*signal+p*d*bell(w,.35)


def _spectral_measure(weights,valid,xp,window=None):
    """Conserve one unit of mass on each observed component of nonzero support."""
    if window is not None:
        weights=weights*window[:,:,None]
    mass=xp.sum(weights,axis=1)
    return weights/xp.where(valid,mass,1.)[:,None,:]


def _complex_log_coordinates(z,xp):
    """Radial asinh in a complex plane. Smooth unit Jacobian at the origin."""
    radius2=xp.sum(z*z,axis=-1,keepdims=True)
    small=radius2<1.e-6
    r=xp.sqrt(xp.where(small,1.,radius2))
    z2=xp.where(small,radius2,0.)
    return z*xp.where(small,1.-z2/6.+3.*z2*z2/40.,xp.arcsinh(r)/r)


def _coherent_power(z,frequency_weights,mask,grid,weights,xp,interval_peak):
    """Squared complex norm on the measured frequency support."""
    # The trapezoid of |z|^2 exceeds the exact linear-segment
    # integral by delta_w |z1-z0|^2/6. Retain the noise and isolated
    # bins. Join only identical observed real/imaginary quadratures.
    ans=xp.sum(frequency_weights*xp.sum(z*z,axis=-1),axis=1)
    if interval_peak and grid.shape[0]>1:
        delta=xp.abs(grid[1:]-grid[:-1])
        span=(delta*(weights[0]/delta[0]/3.))[None,:,None]
        active=xp.all(mask[:,1:]==mask[:,:-1],axis=-1)
        ans=ans-xp.sum(span*active*xp.sum((z[:,1:]-z[:,:-1])**2,axis=-1),axis=1)
    return ans

def _interval_peak_center(values,amplitude,scale,peak,grid,mask,coverage,xp):
    """Soft peak moment of the *complex* piecewise linear interpolant.

    A pointwise eighth power can turn a lightly sampled resonance into
    an apparent isolated line. Integrate both moments on each measured
    segment. Never connect a real-only endpoint to an imaginary-only one.
    No frequency outside the scan, interpolation across a masked gap,
    resampling of a model output, or change to a measured peak height.
    """
    op=_ArrayOps(xp,values)
    # A single frequency is already resolved without a quadrature.
    if grid.shape[0]==1:
        return xp.zeros_like(peak)+grid[0]
    w=xp.abs(grid[1:]-grid[:-1])
    same=coverage[:,1:] & xp.all(mask[:,1:]==mask[:,:-1],axis=-1)
    dx=w[None,:,None]
    paired=dx*same
    spare=.5*dx*(~same)
    zero=xp.zeros_like(spare[:,:1])
    point=coverage*(op.concat((zero,spare),1)+op.concat((spare,zero),1))
    # Common preconditioner cancels from the ratio. No peak selection
    # derivative in this smooth term. The separate height term is live.
    upper=op.stop(scale+peak[:,None,:])
    def strength(r):
        v=(scale+r)/upper
        v=v*v
        v=v*v
        return v*v
    a=point*strength(amplitude)
    den=op.sum(a,1)
    num=op.sum(a*grid[None,:,None],1)
    left=values[:,:-1]
    dv=values[:,1:]-left
    # GL4 integrates degree 7 exactly, without a dense frequency stencil.
    for t,weight in _OPTICAL_PEAK_RULE:
        v=left+t*dv
        r=xp.sqrt(op.sum(v*v,-1)+1.e-12)
        p=weight*paired*strength(r)
        den=den+op.sum(p,1)
        num=num+op.sum(p*(grid[:-1]+t*(grid[1:]-grid[:-1]))[None,:,None],1)
    return num/xp.where(den>0.,den,1.)


_OPTICAL_PEAK_RULE=tuple((float((1.+x)*.5),float(w*.5)) for x,w in
                         zip(*np.polynomial.legendre.leggauss(4)))


@functools.lru_cache(maxsize=1)
def _shg_sector_basis():
    """An orthogonal change of basis for tensors with two equal input legs.

    Sym^3(V) = V + STF3, the remaining jk-symmetric part = V + L2.
    Keep a fifth block for the jk-odd residual of inconsistent measurements.
    Coordinates within any block are arbitrary; only inner products enter.
    """
    e = np.eye(27).reshape(27,3,3,3)
    pair = .5*(e+e.swapaxes(2,3))
    sym = (pair+pair.swapaxes(1,2)+pair.swapaxes(1,3))/3.
    mix = pair-sym
    def trace_part(x, c):
        t = np.trace(x,axis1=2,axis2=3)[:, :, None, None]*np.eye(3)
        return (t+c*(t.swapaxes(1,2)+t.swapaxes(1,3)))/(3.+2.*c)
    v,w = trace_part(sym,1.),trace_part(mix,-.5)
    table = np.zeros((27,5,9))
    for k,projector in enumerate((v,sym-v,w,mix-w,e-pair)):
        d,Q = np.linalg.eigh(projector.reshape(27,27))
        table[:,k,:int((d>.5).sum())] = Q[:,d>.5]
    return table.reshape(27,45)


def _shg_sector_view(x,xp):
    # Transform real and imaginary parts identically on the native device.
    y = xp.swapaxes(x,-2,-1) @ _barray(_shg_sector_basis(),x,xp)
    return xp.swapaxes(y,-2,-1).reshape(x.shape[0],x.shape[1],5,18)


def _spectral_terms(pred, ref, grid, mask, scale, weights, eta=None, packet=None, *, xp, floor, alpha_peak,
                    window_channel=None, log_mix=0.,
                    lam_env, lam_peak, dyn_cap, sample_cap, signed_peak=False,interval_peak=False,sectors=False):
    """Integrate each observed complex component, then average components within a structure."""
    if eta is not None and not eta.shape[0]:
        eta=None
    maximum = torch.amax if xp is torch else mx.max
    pred, ref = xp.where(mask, pred, 0.), xp.where(mask, ref, 0.)
    if sectors:
        # Every sampled frequency has all 54 observations. Projecting
        # an unmeasured component as zero would create spurious modes.
        cartesian = pred,ref,mask
        pred,ref = _shg_sector_view(pred,xp),_shg_sector_view(ref,xp)
        mask = xp.broadcast_to(mask[:,:,:1,:1],pred.shape)
    counts = xp.sum(mask, axis=-1)
    coverage = counts > 0
    frequency_weights = weights[None, :, None] * coverage
    # Do not promote bool * 1. to the process default dtype. The same
    # FP32 target must give one result even inside a double precision job.
    unit = coverage.to(weights.dtype) if xp is torch else coverage.astype(weights.dtype)
    frequency_weights = xp.where(xp.sum(frequency_weights, axis=1, keepdims=True) > 0.,
                                 frequency_weights, unit)
    norm = xp.sum(frequency_weights, axis=1)
    valid = norm > 0.
    scale = scale[:, None, :]

    def robust(x):
        return x * x / (1. + xp.abs(x))

    def component_mean(values, included):
        count = xp.sum(included, axis=1)
        return xp.sum(xp.where(included, values, 0.), axis=1) / xp.where(count > 0, count, 1)

    def magnitude(x):
        return xp.sqrt(xp.sum(x * x, axis=-1) + 1e-12)

    reference, prediction = magnitude(ref), magnitude(pred)
    dynamic = 1. + alpha_peak * xp.clip(xp.log1p(reference / scale), 0., dyn_cap)
    if sectors:
        r2 = xp.sum(((pred-ref)/scale[...,None])**2,axis=-1)
        # The Jacobian of asinh(r)/r is regular at the origin.
        r = xp.sqrt(r2+1.e-24)
        d = xp.arcsinh(r)
        residual = r2*(d/r)**2/(1.+d)
    else:
        residual = robust(xp.arcsinh((pred - ref) / scale[..., None]))
    if log_mix:
        dp=_complex_log_coordinates(pred/scale[...,None],xp)
        dt=_complex_log_coordinates(ref/scale[...,None],xp)
        v=dp-dt
        # A complex rotation acts orthogonally on Re and Im. Keep a
        # scalar robust penalty per plane rather than clipping axes.
        square=xp.sum(v*v,axis=-1,keepdims=True)
        if sectors:
            radial = square[...,0]
            residual=(1.-log_mix)*residual+log_mix*radial/(1.+xp.sqrt(radial+1.e-24))
        else:
            residual=(1.-log_mix)*residual+log_mix*(v*v)/(1.+xp.sqrt(square+1.e-24))
    main = dynamic*residual if sectors else dynamic*xp.sum(residual, axis=-1)/xp.where(coverage, counts, 1)
    envelope = robust(xp.log1p(prediction / scale) - xp.log1p(reference / scale))
    # Normalize the quadrature before reduction. Intermediate magnitudes
    # stay on the scale of the error even on a very dense frequency mesh.
    window=None if packet is None else _physical_window_weights(grid,packet,window_channel,xp)
    observed_weight=_spectral_measure(frequency_weights,valid,xp,window)
    integral = xp.sum(observed_weight*(main + lam_env*envelope), axis=1)
    total = component_mean(integral, valid)
    if not signed_peak and lam_env and grid.shape[0] > 1:
        moment, measured = _finite_window_kk(pred, ref, grid, mask, scale, floor, xp, eta=eta)
        total = total + lam_env*component_mean(moment, measured)
        # The Cramer integral is an energy, expressed in units of 1 eV.
        total = total + 2.*lam_env*_absorption_shape(pred, ref, mask, grid, floor, xp)
        total = total + 2.*lam_env*_spectral_window_probes(pred, ref, mask, grid, floor, xp)
    if lam_peak:
        def peak_and_center(amplitude,values):
            peak = maximum(xp.where(coverage, amplitude, 0.), axis=1)
            if interval_peak:
                return peak,_interval_peak_center(values,amplitude,scale,peak,grid,mask,coverage,xp)
            logits = xp.where(frequency_weights > 0., 8. * xp.log1p(amplitude / scale), -1e30)
            shifted = logits - maximum(logits, axis=1, keepdims=True)
            exp = torch.exp if xp is torch else _mlx_exp
            mass = frequency_weights * exp(shifted)
            center = xp.sum(mass * grid[None, :, None], axis=1) / xp.where(valid, xp.sum(mass, axis=1), 1.)
            return peak, center

        p_amp, p_center = peak_and_center(prediction,pred)
        r_amp, r_center = peak_and_center(reference,ref)
        height = robust(xp.arcsinh(p_amp / scale[:, 0]) - xp.arcsinh(r_amp / scale[:, 0]))
        location = _huber_elements(xp.abs(p_center - r_center), .25, xp)
        peak_penalty = height+location
        # A sign flip or a phase rotation reproduces both peak statistics.
        # Resolve it with the coherent error on the measured quadratures.
        errors = xp.clip((pred-ref)/scale[..., None], -1.e12, 1.e12)
        def energy(z):
            return _coherent_power(z,frequency_weights,mask,grid,weights,xp,interval_peak)
        power = energy(ref/scale[...,None]) if interval_peak else xp.sum(frequency_weights*(reference/scale)**2, axis=1)
        floor_power = norm*(floor/scale[:, 0])**2
        denominator = xp.where(power > floor_power, power, floor_power)
        discrepancy = energy(errors)
        discrepancy = discrepancy/xp.where(denominator > 0., denominator, 1.)
        # A Cauchy tail limits the leverage of a tiny component with
        # a large spurious peak without erasing its signed gradient.
        coherent = xp.log1p(.5*discrepancy)
        if not signed_peak:
            peak_penalty = peak_penalty + 2.*coherent
        else:
            # Enforce the sign in the Kleinman limit only at an observed
            # zero-frequency real datum. No extrapolation from finite w.
            peak_penalty = .1*peak_penalty+4.*coherent
            if sectors:
                pred,ref,mask = cartesian
                frequency_weights = xp.broadcast_to(frequency_weights[:,:,:1],pred.shape[:3])
            total = total + lam_peak*(_complex_tensor_direction(
                pred, ref, frequency_weights, grid, floor, xp)
                + 3.*_coherent_tensor_error(pred, ref, frequency_weights, floor, xp)
                + _observed_imaginary_axis(pred, ref, mask, grid, floor, xp))
            if pred.shape[2] == 27:
                total = total + lam_peak*_observed_dc_shg(pred, ref, mask, grid, floor, xp)
            else:
                dc_mask = mask[..., 0] & _resolved_optical_dc(grid, xp)[None, :, None]
                dc_count = xp.sum(dc_mask, axis=1)
                dc_error = xp.sum(xp.where(dc_mask, errors[..., 0], 0.), axis=1)
                dc_loss = _huber_elements(xp.arcsinh(dc_error/xp.where(dc_count > 0, dc_count, 1)), .4, xp)
                peak_penalty = peak_penalty+.6*dc_loss
        total = total + lam_peak * component_mean(peak_penalty, valid & (r_amp > floor))
    return xp.mean(_optical_sample_cap(total, sample_cap, xp))


def _spectral_mass_quantile(ordered, indices, present, measure, last, level):
    """Linear quantile in the physical frequency measure of one component.

    At ordered node i, exclude its own bin and count the fraction of
    remaining frequency mass to its left, p_i = L_i/(L_i+R_i). Consecutive
    p_i are monotone, with endpoints 0 and 1 and p_i = i/(n-1) on a regular
    mesh. Splitting a remote interval into more samples does not change a
    quantile bracket outside that interval. Coverage is imposed before the
    prefix sums. Neither peak weights nor learned anchors enter the scale.
    """
    mass=(measure[None,:,None]*present).gather(1,indices)
    # Accumulate independently at the two ends. Subtraction from a large
    # total would lose the first narrow bins in a highly resolved peak.
    pad=torch.zeros_like(mass[:,:1])
    left=torch.cat((pad,mass[:,:-1].cumsum(1)),1)
    right=torch.cat((mass[:,1:].flip(1).cumsum(1).flip(1),pad),1)
    total=left+right
    p=left/torch.where(total>0.,total,1.)
    high=torch.minimum((p<level).sum(1,keepdim=True),last)
    low=(high-1).clamp_min(0)
    base=p.gather(1,low)
    span=p.gather(1,high)-base
    fraction=((level-base)/torch.where(span>0.,span,1.)).clamp(0.,1.)
    return torch.lerp(ordered.gather(1,low),ordered.gather(1,high),fraction)


_SPECTRAL_SCALES = threading.local()


def _spectral_interval_scale(values, mask, grid, quantile, peak_ratio, floor):
    """Reuse only scalar scales of bitwise-identical, immutable observations.

    Host labels are shared by the CPU and MLX training paths. Record a
    content digest, never a view, storage address, graph or prediction.
    Device-resident targets stay on their device without a host read.
    """
    if (values.device.type!="cpu" or values.shape[2]>64 or grid.requires_grad or
            grid.numel()<8 or hasattr(torch,"_C") and
            getattr(torch._C,"_are_functorch_transforms_active",lambda: False)()):
        return _spectral_chord_quantile(values,mask,grid,quantile,peak_ratio,floor)
    cache=getattr(_SPECTRAL_SCALES,"items",None)
    if cache is None:
        _SPECTRAL_SCALES.items=cache=collections.OrderedDict()
    base=hashlib.sha256(grid.detach().contiguous().numpy())
    params=tuple(values.shape[1:]),values.dtype,quantile,peak_ratio,floor
    seen=mask.contiguous().numpy()
    labels=values.detach().contiguous().numpy()
    rows=[]
    result=[None]*len(values)
    for i,(a,b) in enumerate(zip(labels,seen)):
        key=base.copy()
        key.update(a)
        key.update(b)
        item=(params,key.digest())
        scale=cache.get(item)
        if scale is None:
            rows.append((i,item))
        else:
            cache.move_to_end(item)
            result[i]=scale
    if rows:
        if len(rows)<len(values):
            idx=[i for i,_ in rows]
            values=values[idx]
            mask=mask[idx]
        q=_spectral_chord_quantile(values,mask,grid,quantile,peak_ratio,floor)
        for (i,item),a in zip(rows,q.detach().numpy()):
            cache[item]=result[i]=a.copy()
        while len(cache)>8192:
            cache.popitem(last=False)
    return torch.from_numpy(np.stack(result))


def _spectral_chord_quantile(values, mask, grid, quantile, peak_ratio, floor):
    """Frequency quantile of the norm of the observed complex line segments.

    Intersect each complex chord with a disk of trial radius, and add
    its fraction of the interval length. The cumulative mass is monotone
    including constant segments. Missing neighbors leave point masses
    on their observed half bins. This scale depends only on fixed labels.
    """
    y=torch.where(mask,values,0.)
    maxima=y.abs().amax(dim=(1,3),keepdim=True).clamp_min(floor)
    z=y/maxima
    node=(z*z).sum(-1)
    peak=node.amax(1,keepdim=True)
    unit=maxima[...,0]
    if grid.numel()==1 or quantile==1.:
        return (unit*torch.sqrt(peak)).squeeze(1).clamp_min(floor)
    same=mask[:,1:].any(-1)&(mask[:,1:]==mask[:,:-1]).all(-1)
    dx=(grid[1:]-grid[:-1]).abs()[None,:,None]
    a=z[:,:-1]
    b=z[:,1:]-a
    q=(b*b).sum(-1)
    moving=same&(q>torch.finfo(q.dtype).eps**2)
    width=dx*moving
    # Use a determinant for the perpendicular distance to the line.
    # Subtracting two squared lengths loses accuracy near its origin.
    inv=torch.where(moving,q,1.).reciprocal()
    center=-(a*b).sum(-1)*inv
    d2=((a[...,0]*b[...,1]-a[...,1]*b[...,0])**2*inv if z.shape[-1]==2
        else ((a+center[...,None]*b)**2).sum(-1))
    h=.5*dx*(~moving)
    zero=torch.zeros_like(h[:,:1])
    point=mask.any(-1)*(torch.cat((zero,h),1)+torch.cat((h,zero),1))
    target=quantile*(width.sum(1,keepdim=True)+point.sum(1,keepdim=True))
    lo=torch.maximum((floor/unit)**2,peak*peak_ratio**2)
    if quantile==0.:
        at=center.clamp(0.,1.)
        u=((a+at[...,None]*b)**2).sum(-1)
        bound=torch.where(point>0.,node,torch.inf).amin(1,keepdim=True)
        interior=torch.where(moving,u,torch.inf).amin(1,keepdim=True)
        smallest=torch.minimum(torch.minimum(bound,interior),peak)
        return (unit*torch.sqrt(torch.maximum(lo,smallest))).squeeze(1)
    hi=torch.maximum(peak,lo)
    for _ in range(50 if y.dtype==torch.float64 else 23):
        radius2=.5*(lo+hi)
        half=torch.sqrt(((radius2-d2)*inv).clamp_min(0.))
        length=(center+half).clamp(0.,1.)-(center-half).clamp(0.,1.)
        mass=(width*length).sum(1,keepdim=True)+(point*(node<=radius2)).sum(1,keepdim=True)
        above=mass>=target
        lo,hi=torch.where(above,lo,radius2),torch.where(above,radius2,hi)
    return (unit*torch.sqrt(hi)).squeeze(1)


def _spectral_objective_inputs(pred, ref, grid, mask, s0, floor, quantile, peak_ratio, eta=None, packet=None, *, interval_peak=False, sectors=False):
    if pred.shape != ref.shape or ref.ndim < 2 or grid.numel() != ref.shape[1]:
        raise ValueError("Spectrum predictions and labels must share a shape and frequency grid")
    batch, frequencies = ref.shape[:2]
    if pred.dtype not in (torch.float32, torch.float64):
        pred = pred.float()
    ref = ref.detach().to(pred)
    if mask is None:
        mask=torch.isfinite(ref)
    else:
        observed=mask.to(ref.device).reshape_as(ref)
        mask=torch.isfinite(ref)&(observed if observed.dtype==torch.bool else observed>0.)
        if observed.is_floating_point():
            mask=mask&torch.isfinite(observed)
    # A grid imported from a lower precision source may be promoted when
    # the loss is in double precision. Preserve its resolution for this test.
    source_eps=torch.finfo(grid.dtype).eps if grid.dtype in (torch.float32,torch.float64) else 0.
    grid = grid.reshape(-1).to(pred)
    uniform,descending=True,False
    if frequencies>1:
        delta=grid[1:]-grid[:-1]
        step=(grid[-1]-grid[0])/(frequencies-1)
        # Resolve serialization noise on float32 linspaces without
        # hiding a genuinely adaptive mesh. One batch-level host read.
        tol=4.*max(source_eps,torch.finfo(grid.dtype).eps)*grid.abs().amax()
        any_label,monotone,uniform,descending=torch.stack((mask.any(),torch.isfinite(grid).all() &
            ((delta>0.).all() | (delta<0.).all()),((delta-step).abs()<=tol).all(),step<0.)).tolist()
    else:
        any_label,monotone=torch.stack((mask.any(),torch.isfinite(grid).all())).tolist()
    if not any_label:
        return None
    if not monotone:
        raise ValueError("An observed spectrum needs a finite, strictly monotone photon grid")
    if descending:
        # Absorption onset uses the cumulative mass from low to high.
        grid=grid.flip(0)
        pred,ref,mask=(x.flip(1) for x in (pred,ref,mask))
    measure=_frequency_weights(grid)
    if interval_peak and frequencies>1:
        # Only half a bin is observed at either scan limit.
        measure=torch.cat((.5*measure[:1],measure[1:-1],.5*measure[-1:]))
    if ref.ndim == 2 or ref.shape[-1] != 2:
        # Real-valued legacy labels have one observed quadrature per component.
        pred, ref = (torch.stack((x, torch.zeros_like(x)), dim=-1) for x in (pred, ref))
        mask = torch.stack((mask, torch.zeros_like(mask)), dim=-1)
    ref, pred, observed = (x.reshape(batch, frequencies, -1, 2) for x in (ref, pred, mask))
    valid = observed.flatten(1).any(dim=1)
    ref, pred, observed = ref[valid], pred[valid], observed[valid]
    # Linear spectra are often diagonal or axis-selective. Omit columns
    # absent from *every* row before sorting / transferring the targets.
    # Keep the Cartesian tensor intact for the rank-three DC projector.
    if ref.shape[2] == 9 and s0 is None and ref.device.type == "cpu":
        live = observed.any((0, 1, 3)).nonzero().reshape(-1)
        if len(live) < 9:
            ref, pred, observed = (x.index_select(2, live) for x in (ref, pred, observed))
    if sectors:
        original = ref,observed
        ref = _shg_sector_view(torch.where(observed,ref,0.),torch)
        observed = observed[:,:,:1,:1].expand_as(ref)
    if s0 is None and not 0.<=quantile<=1.:
        raise ValueError("The spectral scale quantile must be in [0, 1]")
    if s0 is None and interval_peak:
        scale=_spectral_interval_scale(ref,observed,grid,quantile,peak_ratio,floor)
    elif s0 is None:
        # Sort measured magnitudes along frequency only. Missing frequencies follow the last observation.
        present = observed.any(-1)
        mag = torch.sqrt(torch.where(observed, ref, 0.).square().sum(-1) + 1e-12)
        ordered,indices = mag.masked_fill(~present, torch.inf).sort(dim=1,stable=not uniform)
        last = (present.sum(1, keepdim=True) - 1).clamp_min(0)
        ordered = torch.where(present.any(1, keepdim=True), ordered, 0.)
        if uniform:
            index = last.to(mag) * quantile
            lower = index.long()
            quant = torch.lerp(ordered.gather(1, lower), ordered.gather(1, index.ceil().long()), index - lower)
        else:
            quant = _spectral_mass_quantile(ordered,indices,present,measure,last,quantile)
        scale = torch.maximum(quant, peak_ratio * ordered.gather(1, last)).squeeze(1)
    else:
        scale = torch.as_tensor(s0, device=ref.device, dtype=ref.dtype)
        # Preserve the historical per-structure convention when B == C.
        if scale.ndim<=1 and scale.numel() in (1,batch):
            scale=scale.reshape(-1,1)
        scale=torch.broadcast_to(scale,(batch,ref.shape[2]))[valid]
        live=observed.any((1,3))
        if not bool(((torch.isfinite(scale)&(scale>=0.))|~live).all()):
            raise ValueError("Nonfinite or negative scale for an observed optical component")
        scale=torch.where(live,scale,floor)
    if sectors:
        ref,observed = original
    inputs = pred, ref, grid, observed, scale.clamp_min(floor), measure
    if eta is None:
        return inputs if packet is None else (*inputs,pred.new_empty((0,)),packet[valid])
    width = torch.as_tensor(eta, dtype=pred.dtype, device=pred.device).detach().reshape(-1)
    if width.numel() not in (1, batch) or not bool(((width >= 0.) & torch.isfinite(width)).all()):
        raise ValueError("BSE observation widths must be finite, non-negative and scalar or per structure")
    result=(*inputs, width if width.numel() == 1 else width[valid])
    return result if packet is None else (*result,packet[valid])


@functools.lru_cache(maxsize=24)
def _mlx_spectral_program(floor, alpha_peak, lam_env, lam_peak, dyn_cap, sample_cap, signed_peak,
                          window_channel=None,log_mix=0.,interval_peak=False,*,sectors=False,pullback=True):
    """Cache the arithmetic, never a sample, label, cutoff, or gradient."""
    def loss(value, reference, grid, observed, scale, weights, *width):
        return _spectral_terms(value, reference, grid, observed, scale, weights, *width, xp=mx, floor=floor,
                               window_channel=window_channel,log_mix=log_mix,interval_peak=interval_peak,
                               alpha_peak=alpha_peak, lam_env=lam_env, lam_peak=lam_peak, dyn_cap=dyn_cap,
                               sample_cap=sample_cap, signed_peak=signed_peak,sectors=sectors)
    return mx.compile(mx.value_and_grad(loss, argnums=0) if pullback else loss)


class _MLXSpectralPullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, program, value, *args):
        with MLXEngine._Scope(mx.gpu):
            loss, grad = program(_mlx_to_mx(value), *(_mlx_to_mx(x) for x in args))
            mx.eval(loss, grad)
            ctx.save_for_backward(_mlx_to_torch(grad, value.dtype, value.device).reshape(value.shape))
            return _mlx_to_torch(loss, value.dtype, value.device).reshape(())

    @staticmethod
    def backward(ctx, weight):
        return (None, weight*ctx.saved_tensors[0]) + (None,)*(len(ctx.needs_input_grad)-2)


def _mlx_spectral_objective(pred, ref, grid, mask, *, floor, quantile, alpha_peak, lam_env,
                            peak_ratio=.10, lam_peak=.15, dyn_cap=3., s0=None, sample_cap=0., signed_peak=False, eta=None,
                            window_channel=None,packet=None,log_mix=0.,interval_peak=False,sectors=False):
    inputs = _spectral_objective_inputs(pred, ref, grid, mask, s0, floor, quantile, peak_ratio, eta, packet, interval_peak=interval_peak,sectors=sectors)
    if inputs is None:
        return pred.reshape(-1)[:0].sum()

    pullback=torch.is_grad_enabled() and inputs[0].requires_grad
    if (pred.dtype == torch.float32 and (pullback or interval_peak or window_channel or log_mix)
            and MLXEngine.device_for(mx.float32) == mx.gpu and hasattr(mx, "compile")):
        program = _mlx_spectral_program(floor,alpha_peak,lam_env,lam_peak,dyn_cap,sample_cap,signed_peak,
                                        window_channel,log_mix,interval_peak,sectors=sectors,pullback=pullback)
        if pullback:
            return _MLXSpectralPullback.apply(program, *inputs)
        with MLXEngine._Scope(mx.gpu):
            value=program(*(_mlx_to_mx(x) for x in inputs))
            return _mlx_to_torch(value,pred.dtype,pred.device).reshape(())

    def objective(value):
        return _spectral_terms(value, *(_mlx_to_mx(arg) for arg in inputs[1:]), xp=mx, floor=floor,
                               window_channel=window_channel,log_mix=log_mix,interval_peak=interval_peak,
                               alpha_peak=alpha_peak, lam_env=lam_env, lam_peak=lam_peak, dyn_cap=dyn_cap,
                               sample_cap=sample_cap, signed_peak=signed_peak,sectors=sectors)

    return _MLXOpticalObjective.apply(objective, inputs[0])


def _tensor_resolution(pred, ref, grid, mask, floor, strength):
    """One noise scale for an observed rank-three tensor, prior to the
    per-component scales. Preserve the original scale on exactly dark
    observations. No dependence on a prediction or a material class.
    """
    if pred.shape != ref.shape or pred.ndim < 2 or ref.shape[1] != grid.numel():
        raise ValueError("Invalid SHG grid or label shape")
    if pred.dtype not in (torch.float32,torch.float64):
        pred = pred.float()
    with torch.no_grad():
        y = ref.detach().to(device=pred.device,dtype=pred.dtype)
        seen = torch.isfinite(y)
        if mask is not None:
            obs=mask.to(y.device).reshape_as(seen)
            seen=seen & torch.isfinite(obs) & (obs>0)
        if y.ndim<3 or y.shape[-1]!=2:
            y = y[...,None]
            seen = seen[...,None]
        axes = (y.shape[0],y.shape[1],-1,y.shape[-1])
        w = _frequency_weights(grid.to(y).flatten())[None,:,None]
        values = torch.where(seen,y,0.).reshape(axes)
        cover = seen.reshape(axes).any(-1)
        # Frobenius norm per observed complex component, normalized by
        # frequency mass. Accumulate in relative units to avoid overflow.
        norm = values.abs().amax((1,2,3))
        unit = torch.where(norm>0.,norm,1.)
        power = (values/unit[:,None,None,None]).square().sum(-1)
        count = (w*cover).sum((1,2))
        rms = norm*torch.sqrt((w*power).sum((1,2))/torch.where(count>0.,count,1.))
        x = torch.clamp(rms/floor,max=1.)
        # Bound the conditioning of the reciprocal in the common FP32
        # training domain, also for FP64 regression and mixed batches.
        gain = 1.+(1.-x)*x/(x*x+torch.finfo(torch.float32).eps)
        if strength != 1.:
            gain = gain.pow(strength)
        g = gain.reshape(-1,*([1]*(ref.ndim-1)))
    return pred*g,ref.detach().to(g)*g


def universal_spectral_loss(pred: torch.Tensor, ref: torch.Tensor, grid_freq: torch.Tensor, *,
                            s0=None, alpha_peak=None, lam_env=.25, mask=None, channel="rpa",
                            dimension=0, spectral_peak_loss_weight=.25, quantile=None, optical_sample_loss_cap=0.,
                            bse_resonant_eta_ev=None, shg_resolution=0.,
                            physical_anchors=None, optical_config=None):
    """Compute frequency-integrated complex optical loss (IPA/RPA/BSE/SHG) with optional SO(3) 5-sector basis.

    Integrates observed complex components over ``grid_freq``, combining envelope,
    peak, optional physical-window weighting, and per-sample loss capping.
    """
    if channel=="ipa":
        channel="rpa"  # Same Rank-2 units and resolution; no free-carrier term.
    packet=None
    log_mix=float(getattr(optical_config,"optical_log_mix",0.))
    interval_peak=bool(getattr(optical_config,"optical_peak_quadrature",False))
    if not 0.<=log_mix<=1.:
        raise ValueError("optical_log_mix must lie in [0, 1]")
    if physical_anchors is not None and getattr(optical_config,"enable_optical_phys_window",True):
        like=pred if pred.dtype in (torch.float32,torch.float64) else pred.float()
        packet=_spectral_window_packet(physical_anchors,channel,like,optical_config,dimension)
    window_channel=channel if packet is not None else None
    eta = bse_resonant_eta_ev if channel == 'bse' else None
    q, peak_ratio, dynamic, peak, dyn_cap = _SPECTRAL_CHANNEL_SETTINGS[channel]
    alpha_peak = dynamic if alpha_peak is None else float(alpha_peak)
    quantile = q if quantile is None else float(quantile)
    floor = SPECTRAL_S0_FLOORS[(channel, dimension)]
    if channel == "shg" and s0 is None and shg_resolution:
        if not 0. <= float(shg_resolution) <= 1.:
            raise ValueError("shg_resolution must lie in [0, 1]")
        pred, ref = _tensor_resolution(pred, ref, grid_freq, mask, floor, float(shg_resolution))
    # A global weight of 0.25 selects the calibrated per-channel coefficients.
    lam_peak = peak * (float(spectral_peak_loss_weight) / .25)
    def evaluate(pred,ref,mask,packet,sectors):
        if compute_engine() == "mlx":
            return _mlx_spectral_objective(pred, ref, grid_freq, mask, s0=s0, floor=floor, eta=eta,
                                           window_channel=window_channel, packet=packet, log_mix=log_mix,interval_peak=interval_peak,
                                           quantile=quantile, peak_ratio=peak_ratio, alpha_peak=alpha_peak,
                                           lam_env=lam_env, lam_peak=lam_peak, dyn_cap=dyn_cap,
                                           sectors=sectors, signed_peak=(channel == "shg"), sample_cap=optical_sample_loss_cap)
        inputs = _spectral_objective_inputs(pred, ref, grid_freq, mask, s0, floor, quantile, peak_ratio, eta, packet, interval_peak=interval_peak,sectors=sectors)
        if inputs is None:
            return pred.reshape(-1)[:0].sum()
        return _spectral_terms(*inputs, xp=torch, floor=floor, alpha_peak=alpha_peak, lam_env=lam_env,
                               window_channel=window_channel,log_mix=log_mix,interval_peak=interval_peak,
                               lam_peak=lam_peak, dyn_cap=dyn_cap, sectors=sectors, signed_peak=(channel == "shg"),
                               sample_cap=optical_sample_loss_cap)
    if (channel!="shg" or s0 is not None or not getattr(optical_config,"shg_irrep_loss",False)
            or ref.ndim<4 or ref.shape[-1]!=2 or math.prod(ref.shape[2:-1])!=27):
        return evaluate(pred,ref,mask,packet,False)
    # Route per observation, independently of batch composition. Splitting
    # happens before MLX compilation; the differentiable projection stays
    # in the backend computation graph. Empty rows carry no sample mass.
    valid = torch.isfinite(ref)
    if mask is not None:
        m = mask.to(ref.device).reshape_as(ref)
        valid &= (m>0) & torch.isfinite(m)
    fields = valid.flatten(2)
    live = fields.any(2)
    full = (~live | fields.all(2)).all(1)
    rows = live.any(1)
    n,complete = torch.stack((rows.sum(),(rows&full).sum())).tolist()
    if not complete or complete==n:
        return evaluate(pred,ref,valid,packet,bool(complete))
    def part(take,flag):
        return evaluate(pred[take],ref[take],valid[take],None if packet is None else packet[take],flag)
    return (complete*part(rows&full,True)+(n-complete)*part(rows&~full,False))/n


class UniversalSpectralObjective(torch.nn.Module):
    """Channel-aware spectrum, envelope, peak amplitude and peak energy objective."""

    def __init__(self, alpha_peak=None, lam_env=.25, quantile=None, spectral_peak_loss_weight=.25,
                 optical_sample_loss_cap=0., shg_resolution=0., optical_config=None):
        super().__init__()
        self.alpha_peak = alpha_peak
        self.lam_env = lam_env
        self.quantile = quantile
        self.spectral_peak_loss_weight = spectral_peak_loss_weight
        self.shg_resolution = shg_resolution
        self.optical_config=optical_config
        self.optical_sample_loss_cap = optical_sample_loss_cap

    def forward(self, pred, ref, grid_freq, s0=None, mask=None, *, channel="rpa", dimension=0,
                bse_resonant_eta_ev=None,physical_anchors=None):
        return universal_spectral_loss(pred, ref, grid_freq, s0=s0, mask=mask, channel=channel,
                                       physical_anchors=physical_anchors,optical_config=self.optical_config,
                                       dimension=dimension, lam_env=self.lam_env, quantile=self.quantile,
                                       alpha_peak=self.alpha_peak, spectral_peak_loss_weight=self.spectral_peak_loss_weight,
                                       optical_sample_loss_cap=self.optical_sample_loss_cap,
                                       bse_resonant_eta_ev=bse_resonant_eta_ev, shg_resolution=self.shg_resolution)
