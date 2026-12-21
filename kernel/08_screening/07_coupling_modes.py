

_IPA_MODES = ("off", "pretrain", "residual", "joint_diff")
_IPA_OUTPUTS = ("ipa_pair_active","ipa_pair_margin_ev","ipa_pair_attraction",
                "ipa_pair_binding_ev","ipa_pair_passive_edge_ev","ipa_pair_qp_fallback",
                "ipa_active", "ipa_shg_active", "ipa_mesh_gap_ev", "ipa_mesh_direct_ev",
                "ipa_guarded_gap_ev", "ipa_guarded_direct_ev",
                "ipa_drude_tensor", "ipa_bse_scissor_ev", "ipa_shg_scissor_ev",
                "target_rpa_ipa", "target_shg_ipa", "target_bse_ipa", "target_bse_observed_ipa")
_IPA_PARAMETERS = ("ipa_rpa_gate", "ipa_bse_gate", "ipa_shg_gate", "ipa_eta_shift", "ipa_local", "ipa_mixer")


def _ipa_gate(raw, xp):
    return 1.+xp.tanh(.5*raw)


def _ipa_complex_inverse3(a, xp):
    """Inverse by scaled row cofactors. All three indices are Cartesian.

    A retarded linewidth and a stable restoring matrix keep the inverse
    nonsingular. Do not add an artificial real or imaginary field.
    """
    scale = xp.sqrt(_bsum(_bsum(_bsum(a*a, -1, xp), -1, xp), -1, xp))
    a = a/scale[..., None,None,None]
    j = _bindex((1,2,0), a, xp)
    k = _bindex((2,0,1), a, xp)
    r, s = a[...,j,:,:], a[...,k,:,:]
    co = _bmul(r[...,j,:],s[...,k,:],xp)-_bmul(r[...,k,:],s[...,j,:],xp)
    det = _bsum(_bmul(a[...,0,:,:], co[...,0,:,:],xp), -2,xp)
    inv = _ipa_conj(det,xp)/(_bsum(det*det,-1,xp)*scale)[...,None]
    return _bmul(xp.swapaxes(co,-3,-2), inv[...,None,None,:],xp)


def _ipa_depolarization(rows, size, raw, xp):
    """Ellipsoidal local-field model in the *extensive* dipole frame.

    P=A(E-DP), with P and bare A per cell. D has inverse cubic angstrom
    units. Its eigenvalues are nonnegative. Repeating the cell s times
    scales D by 1/s exactly. The singular carrier term stays separate.
    """
    if not any("lf_eligible" in row for row in rows):
        return None
    eye = _barray(np.eye(3), raw, xp)
    blank = xp.zeros_like(eye)
    a = _bstack([row.get("alpha", blank) for row in rows],0,xp)
    mask = _bstack([row.get("lf_eligible", blank[0,0]) for row in rows],0,xp)
    # Use the symmetric static part only, including in a magnetic field.
    a = .5*(a+xp.swapaxes(a,-1,-2))
    unit = ((a[:,0,0]+a[:,1,1]+a[:,2,2])/3.+.01*size)[:,None,None]
    strength = (torch.nn.functional.softplus if xp is torch else _mlx_softplus)(raw-1.5)
    return (mask[:,None,None]/unit)*(eye[None]*strength[:,0,None,None]+a/unit*strength[:,1,None,None])


_IPA_CLOUD_MODES = _CLOSURE_CHOICES["optical_field_model"]

def _transition_field(rows, size, raw, context, xp):
    """Separable, frequency-independent kernel on the bright dipole subspace.

    Let A(z)=B^T (T^2-z^2 I)^(-1) B for reciprocal interband oscillators.
    The update A(I+K A)^(-1) is equivalent to adding B K B^T to T^2.
    Only the attractive part of K needs a stability bound. Its least
    eigenvalue times tr A(0) is >= -3/4. The restoring matrix stays >= T^2/4
    as a quadratic form. For complex dipoles the same proof uses the
    real and imaginary oscillator quadratures and their positive energy.
    The high-frequency oscillator sum and the bare k space gauge survive.

    The bound uses the undamped interband trace in angstrom^3, not the
    on-grid response, a reference spectrum, or a volume padded by vacuum.
    A shifted SHG manifold has its own static sum. The two legs at omega
    and the one at 2 omega see that same K. No effect on BSE or carriers.
    """
    if context is None:
        raise ValueError("The transition field needs live electronic features")
    op=_ArrayOps(xp,raw)
    M=context.vel_moment
    if M.shape!=(len(rows),3,3):
        raise ValueError("Expected one optical velocity moment per structure")
    eye=op.eye(3)
    tr=op.sum(M*eye,(-2,-1))[:,None,None]
    # Convex interpolation of two inverse polarizabilities along the
    # dipole ellipsoid. P is PSD, P <= I and tr P = 1. The dark limit
    # is isotropic. The stabilizer has the same units as M (angstrom^2).
    P=(M+(.01/3.)*eye)/(tr+.01)
    # f(t) = exp(asinh(t))-1. f(0)=0, f'(0)=1, f(t)>-1, with no upper
    # saturation. Rationalize the negative branch to avoid cancellation.
    # A common infinitesimal shift of both channels is measured in units
    # of the inverse *mean* polarizability, hence 3/(3/4) = 4.
    t=4.*raw
    unit=xp.ones_like(t)
    scale_t=xp.maximum(unit,xp.abs(t))
    r=(t/scale_t)/(unit/scale_t+xp.sqrt((unit/scale_t)**2+(t/scale_t)**2))
    negative=xp.minimum(t,xp.zeros_like(t))*(1.-r)
    x=xp.where(t>=0.,t*(1.+r),negative/(1.-negative))
    direction=.75*(x[:,0,None,None]*(eye-P)+x[:,1,None,None]*P)
    zero=xp.zeros_like(raw[0,0])
    def collect(key):
        if any(row and key not in row for row in rows):
            raise ValueError("The transition field requires the undamped sum from the same electronic frame")
        return op.stack([row.get(key,zero) for row in rows])
    active=collect("lf_eligible")
    scale=.01*size
    def matrix(key):
        return direction*(active/(collect(key)+scale))[:,None,None]
    return matrix("lf_sum"),matrix("lf_sum_shg")


@functools.lru_cache(maxsize=4)
def _ipa_shape_rule(n=24):
    # t = s (u^-2 - 1) turns the infinite heat-kernel integral into an
    # integral on a compact interval with a regular endpoint for c >= 1.
    a, b = np.polynomial.legendre.leggauss(int(n))
    u = (1.+a)*.5
    weights = np.zeros((4, len(u)))
    for c in (1,2,3):
        weights[c] = 2.*math.pi/(4.*math.pi)**(.5*c)*b*u**(c-1)
    return u*u, weights


def _ipa_cloud_moment(positions, owner, size, parallel, xp):
    """Open-space covariance of the cell, insensitive to wrappers and padding."""
    op = _ArrayOps(xp,positions)
    count = len(size)
    P = op.sym(op.eye(3)-parallel)
    mean = op.scatter(positions,owner,count)/size[:,None]
    d = positions-mean[owner]
    v = (P[owner]@d[:,:,None])[:,:,0]
    return op.sym(op.scatter(v[:,:,None]*v[:,None,:],owner,count)/size[:,None,None])


def _ipa_cloud_field(moment, variance, pbc, parallel, measure, xp):
    """Coulomb energy of a polarization cloud, averaged along periodic axes.

    With c open axes and variance tensor V on the open subspace, this is
    (4 pi/M) integral d^c q/(2 pi)^c exp(-q V q) q q^T / |q|^2.
    This term vanishes for a bulk transverse macroscopic field. The inverse
    on the open space is embedded in 3D. The auxiliary identity on the
    periodic space has determinant one and is projected out of the answer.
    """
    op = _ArrayOps(xp,variance)
    c = 3-np.asarray(pbc,dtype=np.int64).sum(axis=-1)
    u2, weights = _ipa_shape_rule()
    eye = op.eye(3)
    P = op.sym(eye-parallel)
    # Choose the integration scale from the isotropic spread, before
    # including the distribution of centres. A zero-thickness cell has
    # a finite, differentiable polarizable radius.
    v = P@moment@P
    tr = v[:,0,0]+v[:,1,1]+v[:,2,2]
    s = variance + tr/op.const(np.maximum(c,1))
    anis = (v-P*(s-variance)[:,None,None])/s[:,None,None]
    M = eye + anis[:,None]*op.const(u2)[None,:,None,None]
    cross = torch.linalg.cross if xp is torch else _mlx_xcross
    i,j,k = M[:,:,0],M[:,:,1],M[:,:,2]
    ij = cross(i,j)
    adj = op.stack([cross(j,k),cross(k,i),ij],-1)
    det = op.sum(ij*k,-1)
    denom = det*xp.sqrt(det)
    integral = op.sum(adj*(op.const(weights[c])/denom)[:,:,None,None],1)
    r = xp.sqrt(s)
    # Integer powers in both engines, without exp/log round-off.
    scales = op.stack((xp.ones_like(s),r,s,s*r),0)
    vol = op.sum(scales*op.const(np.eye(4)[c].T),0)*measure
    return op.sym(P@integral@P)/vol[:,None,None]


def _ipa_site_pair_blocks(sizes, active, limit=16384):
    """Unordered distinct pairs of each open subspace. No cross-graph pairs.

    This plan uses only the graph sizes already known to the host.
    Triples (owner,i,j) are built one bounded slab at a time, including
    for a single large graph. Self terms are integrated separately.
    """
    start=0
    pending=[]
    used=0
    for k,(n,on) in enumerate(zip(sizes,active)):
        if n>1 and on:
            # Enumerate a triangular array by the inverse triangular map.
            m=n*(n-1)//2
            a=0
            while a<m:
                b=min(m,a+limit-used)
                t=np.arange(a,b,dtype=np.int64)
                j=np.floor(.5*(1.+np.sqrt(1.+8.*t))).astype(np.int64)
                i=t-j*(j-1)//2
                pending.append(np.stack((np.full_like(i,k),start+i,start+j),axis=0))
                used+=b-a
                a=b
                if used==limit:
                    yield np.concatenate(pending,axis=1)
                    pending=[]
                    used=0
        start+=n
    if used:
        yield np.concatenate(pending,axis=1)


@functools.lru_cache(maxsize=64)
def _ipa_small_site_pairs(sizes, active):
    return tuple(_ipa_site_pair_blocks(sizes,active))


def _site_dipole_coefficients(u,m,xp):
    """F_m(u)=int_0^1 m t^(m-1) exp(-u t^2)dt, and (exp(-u)-F_m)/u.

    At coincident sites use an entire power series. The second coefficient
    is proportional to F_(m+2); keeping it finite preserves coordinate
    derivatives even at coincident projections of distinct periodic sites.
    """
    op=_ArrayOps(xp,u)
    # Direct evaluation for u >= 1. The series of the smaller coefficient
    # is also sufficient for F_m via F_m = exp(-u) - u * g_m.
    h=op.floor(u,1.)
    z=-op.clip(u,0.,1.)
    a=op.exp(-u)
    if isinstance(m,int) and m==2:
        direct=(1.-a)/h
    else:
        s=xp.sqrt(h)
        t=(1.5/h)*(.5*math.sqrt(math.pi)*op.erf(s)/s-a)
        direct=t if isinstance(m,int) else xp.where(m==3,t,(1.-a)/h)
    degree=18 if u.dtype==xp.float64 else 10
    def coeff(j):
        return -2./(math.factorial(j)*(m+2*j+2.))
    poly=coeff(degree)
    for j in reversed(range(degree)):
        poly=coeff(j)+z*poly
    g=xp.where(u<1.,poly,(a-direct)/h)
    return xp.where(u<1.,a-u*poly,direct),g


def _ipa_site_field(xyz, sizes, variance, pbc, parallel, measure, xp):
    """Coulomb Gram of a normalized sum of identical local profiles.

    Keep the individual open coordinates of all sites instead of replacing
    the sum by a single ellipsoid. For m continuous Fourier directions the
    multiplier is |sum_i exp(i k.r_i)/N|^2 exp(-variance k^2). Thus D >= 0,
    including when an individual dipole pair tensor is indefinite. The
    isolated self field survives as identical fragments move far apart.
    This is one macroscopic polarization degree of freedom, not a complete
    inhomogeneous susceptibility. No vacuum length or fitted distance cutoff.
    """
    op=_ArrayOps(xp,xyz)
    m=3-np.asarray(pbc,dtype=np.int64).sum(-1)
    P=op.sym(op.eye(3)-parallel)
    if not m.any():
        return xp.zeros_like(P)
    sizes=tuple(int(n) for n in sizes)
    if len(sizes)!=len(m) or sum(sizes)!=len(xyz) or min(sizes)<1:
        raise ValueError("Site field expects one non-empty position block per structure")
    dims=tuple(int(a) for a in m)
    counts=op.const(sizes)
    norm=xp.sqrt(variance)
    # g0=(4pi)^(1-m/2)/(M m sigma^m) has units A^-3 for every d.
    coeff=op.const([(4.*np.pi)**(1.-a/2.)/a if a else 0. for a in dims])
    order=op.const(np.eye(4)[m])
    volume=op.sum(op.stack((xp.ones_like(norm),norm,variance,norm*variance),1)*order,1)*measure
    accum=P*counts[:,None,None]
    pairs=sum(n*(n-1)//2 for n,a in zip(sizes,dims) if a)
    if pairs:
        active=tuple(a!=0 for a in dims)
        fn=_ipa_small_site_pairs if pairs<=16384 else _ipa_site_pair_blocks
        for host in fn(sizes,active):
            owner,i,j=op.index(host)
            axes=P[owner]
            y=(axes@(xyz[i]-xyz[j])[...,None])[...,0]/(2.*norm[owner,None])
            u=op.sum(y*y,-1)
            group=m[host[0]]
            if np.all(group==1):
                z=op.exp(-u)[:,None,None]*axes
            else:
                rank=int(group[0]) if np.all(group==group[0]) else op.const(group)
                f,g=_site_dipole_coefficients(u,rank,xp)
                z=f[:,None,None]*axes+(rank*g)[:,None,None]*y[:,:,None]*y[:,None,:]
                if np.any(group==1):
                    z=xp.where(op.index(group)[:,None,None]==1,op.exp(-u)[:,None,None]*axes,z)
            accum=accum+2.*op.scatter(z,owner,len(sizes))
    return op.sym(accum)*(coeff/(counts*counts*volume))[:,None,None]


def _ipa_feedback(rows, size, raw, xp, *, cloud=None, split=False):
    if cloud is None:
        D = _ipa_depolarization(rows,size,raw,xp)
        return (D,D) if split else D
    op = _ArrayOps(xp,raw)
    moment, pbc, parallel, measure = cloud
    blank = xp.zeros_like(op.eye(3))
    alpha = op.stack([row.get("alpha",blank) for row in rows])
    active = op.stack([row.get("lf_eligible",row.get("shg_valid",blank[0,0])) for row in rows])
    # The polarizability volume of a conducting sphere is R^3. Its
    # one-axis second moment is R^2/5. Use this scale as a smooth prior
    # for a polarizable orbital, allowing the width to adapt per graph.
    trace = alpha[:,0,0]+alpha[:,1,1]+alpha[:,2,2]
    unit = op.floor(trace/(3.*size),0.)+.01
    r = unit**(1./3.)
    r = (2.*r+unit/(r*r))/3.
    variance = .2*r*r*op.exp(2.*xp.tanh(raw[:,0]))
    if isinstance(moment,tuple):
        D=_ipa_site_field(*moment,variance,pbc,parallel,measure,xp)
    else:
        D = _ipa_cloud_field(moment,variance,pbc,parallel,measure,xp)
    # Positive microscopic remainder accounts for G_parallel != 0.
    # It acts on the electronic polarization only, with units 1/angstrom^3.
    local = (torch.nn.functional.softplus if xp is torch else _mlx_softplus)(raw[:,1]-2.)
    full = (D+op.eye(3)*(local/(unit*size))[:,None,None])*active[:,None,None]
    # The auxiliary G != 0 density feedback is a direct-RPA closure.
    # Only the open-boundary depolarization is common to the projected
    # exciton, which has its own irreducible short-range kernel.
    return (full,D*active[:,None,None]) if split else full


def _ipa_pair_exchange(rows,frames,primary,macro,cloud,size,field,xp):
    """An intraband carrier in one Hamiltonian cannot veto exchange in another.

    Only for a gapped auxiliary manifold with no insulating primary:
    use the same static input as the corresponding direct interaction.
    Leave all scalar Drude, interband and SHG branches unchanged.
    """
    if macro is None or primary is None:
        return macro
    indices=[i for i,(f,q) in enumerate(zip(frames,primary))
             if f.gap>_IPA_DEG_EV and (q.gap<=_IPA_DEG_EV or getattr(q,"thermal",False)) and f.screened is not None
             and f.screened.exchange=="direct"]
    if not indices:
        return macro
    op=_ArrayOps(xp,field)
    edited=list(rows)
    for i in indices:
        on=xp.ones_like(size[i])
        edited[i]=dict(rows[i],alpha=op.const(frames[i].screened.susceptibility),
                       shg_valid=on,lf_eligible=on)
    return _ipa_feedback(edited,size,field,xp,cloud=cloud,split=True)[1]


def _ipa_cloud_context(mode, xyz, owner, size, pbc, parallel, measure, xp, *, sizes=None):
    if mode == "legacy":
        return None
    if mode in ("site_rpa","site_all"):
        if sizes is None:
            # Standalone public optical entry point. The model paths
            # below already carry host offsets and never read a live tape.
            if len(size)==1:
                sizes=(len(xyz),)
            elif xp is torch:
                labels=owner.detach().cpu().numpy()
                sizes=tuple(np.bincount(labels,minlength=len(size)))
                xyz=xyz[_bindex(np.argsort(labels,kind="stable"),xyz,xp)]
            else:
                raise ValueError("Supply host atom counts for batched site fields")
        return ((xyz,tuple(sizes)),pbc,parallel,measure)
    return (_ipa_cloud_moment(xyz,owner,size,parallel,xp),pbc,parallel,measure)


def _ipa_reciprocal_scale(rows, eta, driven, pooled, params, xp):
    """Learn a small change of the excitation scale, at fixed resolution.

    Omega_*^2 = tr(F)/tr(alpha(0)), F the first oscillator moment. Both
    tensors here are extensive, *before* any geometric projection or
    vacuum term. The scale is independent of cell repetitions, Cartesian
    axes, spectral labels and the requested photon grid. The trust interval
    moves the effective excitation by at most one experimental linewidth.
    """
    features = []
    for t in rows:
        q=t.collective
        if q is None:
            raise ValueError("Conserving optical mixing requires microscopic vertices")
        tr=q.linear[:,0]+q.linear[:,3]+q.linear[:,5]
        moment = tr@q.energy
        dc = tr@(1./q.energy)
        omega = math.sqrt(moment/dc) if dc>0. and moment>0. else 0.
        limit = eta/(eta+omega) if omega else 0.
        q.check_window(driven*(1.+limit))
        if eta*(1.-limit)<q.min_eta*(1.-1.e-7):
            raise ValueError("Insufficient linewidth support for the conserving response")
        # Ratio of inverse moments, anisotropy and shape of the spectrum.
        a=(1./q.energy)@q.linear
        w=(np.linalg.norm(a)**2+np.linalg.norm(a[[1,2,4]])**2)/(dc*dc) if dc>0. else 0.
        z=tr.sum()/math.sqrt(moment*dc) if omega else 0.
        features.append((1.,z,w,t.gap/math.hypot(t.gap,omega),limit))
    x=_barray(np.asarray(features),pooled,xp)
    unit=pooled/xp.sqrt(xp.mean(pooled*pooled,axis=1,keepdims=True)+1.e-6)
    v=_bcat((unit,x),1,xp)
    raw=(v@params["ipa_mixer"][:1].T)[:,0]/math.sqrt(v.shape[1])+params["ipa_rpa_gate"].reshape(())
    # Return rho-1, not rho. Preserve small optical shifts across FP32
    # feature extraction and higher precision retarded denominators.
    return x[:,4]*xp.tanh(raw)


def _ipa_mixing_rule(cfg):
    rule = getattr(cfg, "optical_mixing_rule", "additive")
    if rule not in _CLOSURE_CHOICES["optical_mixing_rule"]:
        raise ValueError("Select additive, vertex, anchored or conserving optical mixing")
    return rule


def _ipa_field_model(cfg):
    mode = str(getattr(cfg, "optical_field_model", "legacy"))
    if mode not in _IPA_CLOUD_MODES:
        raise ValueError("Invalid optical field model")
    if getattr(cfg,"optical_mixing_rule","additive")=="conserving" and not (
            getattr(cfg,"optical_microscopic_fields",False) and getattr(cfg,"optical_frozen_frame",False)):
        raise ValueError("Conserving mixing requires a frozen electronic frame and microscopic fields")
    if mode=="transition" and getattr(cfg,"optical_frozen_frame",False):
        raise ValueError("Transition fields need a live Hamiltonian")
    if mode!="legacy" and (getattr(cfg,"optical_local_fields",False)
                           or getattr(cfg,"optical_microscopic_fields",False)):
        raise ValueError("Choose one optical field treatment to avoid double screening")
    return mode


def _ipa_inverse_pullback(inv, bar, xp):
    """Implicit derivative of L U = I under the real Frobenius pairing.

    Factoring the inverse is a numerical choice. Differentiating its
    scale, cofactors and determinant separately adds large cancelling
    terms. Keep just the inverse and apply -U^H bar U^H in the reverse
    sweep. The order matters for a gyrotropic or anisotropic complex L.
    """
    h = _bdagger(inv,xp)
    return -_ipa_mm(h,_ipa_mm(bar,h,xp),xp)


class _IPAReactionInverse(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(a):
        return _ipa_complex_inverse3(a,torch)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(output)
        ctx.save_for_forward(output)

    @staticmethod
    def backward(ctx,bar):
        return _ipa_inverse_pullback(ctx.saved_tensors[0],bar,torch)

    @staticmethod
    def jvp(ctx,da):
        r = ctx.saved_tensors[0]
        return -_ipa_mm(r,_ipa_mm(da,r,torch),torch)


def _ipa_reaction(linear, D, xp, output=False):
    """L=(I+D A)^{-1} or the output leg (I+A D)^{-1} at a complex frequency."""
    eye = _bpair(_barray(np.eye(3),D,xp),xp)
    t = _bpair(D,xp)[:,None]
    term = _ipa_mm(linear, t, xp) if output else _ipa_mm(t, linear, xp)
    L = eye+term
    return _IPAReactionInverse.apply(L) if xp is torch else _mlx_reaction_inverse(L)


def _ipa_screen_alpha(a, D, xp):
    if D is None:
        return a
    x = _bpair(a,xp)[:,None]
    return _ipa_mm(x, _ipa_reaction(x, D, xp), xp)[:,0,...,0]


def _ipa_screen_shg(beta, a1, a2, D, xp):
    # Differentiate P=A(E-DP)+B(E-DP,E-DP) to second order. No complex
    # conjugation of the output vertex: its frequency is 2*(w+i eta).
    l = _ipa_reaction(a1,D,xp)
    r = _ipa_reaction(a2,D,xp,output=True)
    shape = beta.shape
    b = _ipa_mm(r, beta.reshape(*shape[:2],3,9,2), xp).reshape(shape)
    q = _ipa_mm(b, l[:,:,None],xp)
    return _ipa_mm(xp.swapaxes(l,-3,-2)[:,:,None],q,xp)


def _ipa_strength(params, pooled, size, electronic, gap, direct, xp, *, mixing_rule="additive"):
    """Positive weights on two causal families of oscillators, never per frequency.

    An intensive, invariant electronic environment may redistribute oscillator
    strength or reject an unreliable teacher. It must transform neither tensor
    axes nor the static limit. The additive rule starts at (1, 0.1).
    When both estimates represent the same transitions, vertex mixing
    starts at (0.99, 0.01). This preserves equal inputs. It does not
    assert completeness of a truncated oscillator sum.
    """
    tr = (electronic[:, 0, 0]+electronic[:, 1, 1]+electronic[:, 2, 2])
    isotropic = tr/(3.*size)
    shape = _bsum(_bsum(electronic**2, 2, xp), 1, xp)/(tr*tr+1.e-16*size**2)
    scalars = _bstack((xp.ones_like(tr), isotropic/xp.sqrt(1.+isotropic**2),
                       shape, gap/xp.sqrt(1.+gap**2), direct/xp.sqrt(1.+direct**2)), 1, xp)
    unit = pooled/xp.sqrt(xp.mean(pooled*pooled, axis=1, keepdims=True)+1.e-6)
    v = _bcat((unit, scalars), 1, xp)
    # The unit-RMS feature norm changes with hidden width. This normalization
    # keeps the per-step response similar across narrow and wide models.
    delta = (v@params["ipa_mixer"].T)*(12./math.sqrt(v.shape[1]))
    gates = _bstack([params["ipa_"+k+"_gate"].reshape(()) for k in ("rpa","bse","shg")],0,xp)
    if mixing_rule in ("vertex","anchored","conserving"):
        # A common positive dipole renormalization enters alpha twice
        # and beta three times. A separate gain on beta permits coherent
        # three-band interference. The paired response lives on its own
        # quasiparticle axis and retains an independent normalization.
        gain = _ipa_gate(gates[None] + delta[:, :3]/12., xp)
        common = gain[:, 0]
        total = _bstack((common, gain[:, 1], common*xp.sqrt(common+1.e-18)*gain[:, 2]), 1, xp)
        if mixing_rule in ("anchored","conserving"):
            # No mandatory pole background in a calibrated response. A
            # passive, smooth transfer starting at zero cannot have a linear
            # term. Rotate an amplitude rather than clipping a raw strength.
            # Its angle shares the first-order dipole update: a change of
            # gain seeds a trainable rotation even from the boundary.
            move=delta[:,3:6]/12.
            angle=move[:,:2]+(gain[:,:2]-1.)
            t=xp.tanh(angle)
            fraction=t*t
            # A third-order polar tensor is signed. The tangent is the
            # contrast between two causal estimates. Its independent sign
            # lets even a dark IPA component receive a first-step gradient.
            odd=xp.tanh(move[:,2:3])
            fraction=_bcat((fraction,odd),1,xp)
            if mixing_rule=="conserving":
                # RPA and SHG already share a single, sum-preserving change
                # of operators. BSE remains on its independent energy axis.
                one=xp.ones_like(common)
                total=_bstack((one,gain[:,1],one),1,xp)
                fraction=_bstack((one*0.,fraction[:,1],one*0.),1,xp)
        else:
            fraction = (torch.sigmoid if xp is torch else _mlx_sigmoid)(delta[:, 3:6]-math.log(99.))
        return total*(1.-fraction), total*fraction, delta[:, 6:]
    if mixing_rule != "additive":
        raise ValueError("Unknown optical mixing rule")
    teacher = _ipa_gate(gates[None]+delta[:, :3], xp)
    residual = (torch.sigmoid if xp is torch else _mlx_sigmoid)(delta[:, 3:6]-math.log(9.))
    return teacher, residual, delta[:, 6:]


def _ipa_amplitudes(rows, params, pooled, size, xp, *, mixing_rule="additive"):
    blank = _barray(np.zeros((3,3)), pooled, xp)
    electronic = _bstack([row.get("alpha", blank) for row in rows],0,xp)
    zero = blank[0,0]
    return _ipa_strength(params, pooled, size, electronic,
                         _bstack([row.get("gap_ev",zero) for row in rows],0,xp),
                         _bstack([row.get("direct_gap_ev",zero) for row in rows],0,xp),xp,
                         mixing_rule=mixing_rule)

def _ipa_status(model):
    cfg = getattr(model, "cfg", None)
    if getattr(cfg, "enable_band_optical_baseline", False):
        return getattr(getattr(model, "optical", None), "ipa_mode", "off")
    return "off"


def _population_training_view(cfg, mode):
    """Pin the policy in the checkpoint, before any label-dependent pruning.

    A path is a display choice, not a measure on reciprocal space. Older
    raw pole constructors and stored 'auto' bundles still reproduce their
    historical path attention. Training without a live electronic source
    consumes only independently supplied site weights (if present).
    """
    if (cfg.mode != "base" and mode == "off" and not cfg.model.optical_band_inline
            and cfg.model.optical_population == "auto"):
        return replace(cfg, model=replace(cfg.model, optical_population="external"))
    return cfg


def _requires_band_features(model_cfg):
    return model_cfg.optical_band_inline or model_cfg.optical_population == "mesh"


def _optical_population_source(cfg, mode):
    """Separate a user path from the BZ measure used by the optical head.

    A legacy pole checkpoint has no IPA teacher. Its path attention remains
    available so a strict reload is bitwise exact. A frozen frame can carry
    independent external populations and never borrows a path population.
    """
    selected = getattr(cfg,"optical_population","auto")
    if getattr(cfg,"optical_band_inline",False) and getattr(cfg,"optical_frozen_frame",False):
        raise ValueError("A frozen transition list does not define Lowdin populations or live velocities")
    if selected in ("external", "none"):
        return selected
    if mode != "off" and getattr(cfg, "optical_frozen_frame", False):
        if selected == "mesh":
            raise ValueError("Mesh populations require live Hamiltonian blocks")
        return "external"
    return "mesh" if selected=="mesh" or mode!="off" or getattr(cfg,"optical_band_inline",False) else "path"


def _live_population_source(model, batch, cfg, mode):
    """An inline upgrade must not silently change the existing attention.

    A warm start from a path-conditioned pole head retains its original
    population until mesh is explicitly selected. An implicit call to the
    band socket cannot replace an external (or absent) population.
    """
    if (mode=="off" and getattr(cfg,"optical_population","auto")=="auto"
            and getattr(getattr(model,"optical",None),"legacy_auto",False)):
        if getattr(model,"_implicit_inline_band",False) or not _quantum_requested(batch,"band_hamiltonian"):
            return "external"
        return "path"
    return _optical_population_source(cfg,mode)


def _optical_population_rule(pbc, reciprocal, *, counts=False):
    """Equal mixture of two complete reciprocal subgroups.

    Each rule separately integrates a constant. The origin belongs to
    both, and only an order-three nonzero point has a distinct -k mate.
    Both subgroups are closed under an integer change of primitive basis.
    These points guard the gap. They do not replace the conductivity mesh.
    """
    pbc = tuple(map(bool,pbc))
    k = _ipa_edge_probes(pbc,reciprocal)
    second = (2*k == np.rint(2*k)).all(axis=1)
    gamma = (k == 0.).all(axis=1)
    if counts:
        # Common denominator 2 * 6^d. Do not rescale weights by the
        # smallest star: cumulative roundoff can create a spurious
        # fraction of a state across an otherwise insulating gap.
        d=sum(pbc)
        n=second.astype(np.int64)*3**d+(gamma+(~second)*(2 if reciprocal else 1))*2**d
        return k,n//np.gcd.reduce(n)
    weights = .5*second/2**sum(pbc)+.5*(gamma+(~second)*(2 if reciprocal else 1))/3**sum(pbc)
    return k,weights


@dataclass(frozen=True)
class _BandOpticalRoute:
    gain: float
    clip: float
    isolate: bool
    supervised: Tuple[bool,...]

    @property
    def active(self):
        return self.gain>0. and any(self.supervised)


def _inline_schedule(cfg,epoch):
    """One-based training epoch. The warm-up includes every zero-gain step."""
    r=int(cfg.band_optical_ramp_epochs)
    elapsed=max(0,int(epoch)-int(cfg.band_optical_warmup_epochs))
    phase=0. if not elapsed else 1. if not r else min(1.,elapsed/r)
    return float(cfg.band_optical_grad_scale)*(.5-.5*math.cos(math.pi*phase))


def _inline_route(batch,cfg,epoch):
    if not getattr(cfg,"enable_band_optical_grad",False) or epoch is None or cfg.mode=="base":
        return None
    observed=[False]*_batch_num_graphs(batch)
    for i,record in enumerate(_quantum_records(batch) or ()):
        field=record.targets.get("band_eigenvalues_ev")
        if field is not None:
            values,mask=field[:2]
            observed[i]=bool(np.any(np.asarray(mask,bool)&np.isfinite(values)))
    return _BandOpticalRoute(_inline_schedule(cfg,epoch),float(cfg.band_optical_grad_clip),
                             bool(cfg.detach_l1_from_band_optics),tuple(observed))


def _inline_plain_blocks(blocks,plan,xp):
    """Apply the existing metric bound once, without any k-space solver."""
    h0,he,s0,se=blocks[:4]
    if any(not r.orthogonal for r in plan):
        rows,order=_band_partition(h0,he,s0,se,plan,xp)
        se=_bcat([x[1] for x in rows],0,xp)
        if order is not None:
            se=se[order]
    return _bcat((h0,he),0,xp),_bcat((s0,se),0,xp)


def _inline_cotangent(h,s,dh,ds,plan,route,xp):
    """One graph norm for the SUM of all optical cotangents at the pencil.

    H'=H+aS shifts the covector on S by -a dL/dH. Take the norm at the
    Frobenius centre <H,S>/<S,S>, with H measured in eV. The combination
    dL/dS+centre*dL/dH is independent of a. Neither the plotted path nor
    unrelated graphs can change this norm. The supervised band loss and
    the EPC graph do not pass through this operator.
    """
    op=_ArrayOps(xp,h)
    n=len(plan)
    if len(route.supervised)!=n:
        raise ValueError("Band and optical eligibility must have the same graph count")
    owner=np.empty(h.shape[0],np.int64)
    first=plan[-1].nodes.stop
    for i,r in enumerate(plan):
        owner[r.nodes]=i
        owner[first+r.edges]=i
    ids=op.index(owner)
    mask=op.const(route.supervised)
    axes=tuple(range(1,h.ndim))
    dot=lambda a,b:op.scatter(op.sum(a*b,axes),ids,n)
    shaped=lambda v:v[ids].reshape(-1,*([1]*len(axes)))
    valid=shaped(mask)>0
    dh=xp.where(valid,dh,xp.zeros_like(dh))
    ds=xp.where(valid,ds,xp.zeros_like(ds))
    # An orthogonal S is not a parameter. Suppress its dummy adjoint.
    if any(r.orthogonal for r in plan):
        free=op.const([not r.orthogonal for r in plan])
        ds=xp.where(shaped(free)>0,ds,xp.zeros_like(ds))
    gain=mask*route.gain
    if route.clip>0.:
        denom=dot(s,s)
        centre=dot(h,s)/xp.where(denom>0.,denom,xp.ones_like(denom))
        if any(r.orthogonal for r in plan):
            centre=centre*free
        # A rescaled sum of squares also bounds very large finite gradients.
        # Scale locally first, so a rejected graph never sets another norm.
        ds0=ds+shaped(centre)*dh
        size=xp.maximum(_bmax(xp.abs(dh),axes,xp),_bmax(xp.abs(ds0),axes,xp))
        if n==1:
            peak=xp.max(size).reshape(1)
        elif xp is torch:
            peak=h.new_zeros(n).scatter_reduce(0,ids,size,reduce="amax")
        else:
            peak=mx.zeros((n,),h.dtype).at[ids].maximum(size)
        scale=xp.maximum(peak,op.const(route.clip))
        u,v=dh/shaped(scale),ds0/shaped(scale)
        norm=xp.sqrt(dot(u,u)+dot(v,v))
        cap=route.clip/scale
        gain=gain*cap/(cap+norm)
    return dh*shaped(gain),ds*shaped(gain)
