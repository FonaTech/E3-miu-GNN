

@functools.lru_cache(maxsize=2048)
def _eh_read_variational(path,group,stat):
    if _ipa_index_file(path)!=stat:
        raise ValueError("Electronic source changed during screening")
    with h5py.File(path,"r") as h:
        g=h[group]
        w=2./g["energy"][:]
        return _eh_variational_scale(g["pose"][:],(w@g["linear"][:])[list(_IPA_EXPAND)].reshape(3,3))


def _eh_variational_reference(electrons,pairs,*,orbital=False):
    """Frozen-frame metadata. Independent of labels, scattering rate and photon grid."""
    scale=[]
    for q,p in zip(electrons,pairs):
        if p.gap<=_IPA_DEG_EV or (not orbital and (q.gap<=_IPA_DEG_EV or getattr(q,"thermal",False))):
            base,share=0.,0.
        elif orbital:
            # Effective onset of the projected measure. A dark state outside
            # its cyclic space cannot be recovered from optical transitions.
            base=max(0.,float(p.edges[2]-p.screened.energy[0])) if len(p.screened.energy) else 0.
            share=0.
        elif isinstance(q,_IndexedOpticalFrame):
            base,share=_eh_read_variational(q.filename,q.owner,q.stat)
        else:
            alpha=((2./q.energy)@q.linear)[list(_IPA_EXPAND)].reshape(3,3)
            base,share=_eh_variational_scale(q.pose,alpha)
        def inv(value):
            x=max(1.e-12,value-_FUNDAMENTAL_GAP_FLOOR)
            return x+math.log(-math.expm1(-x))
        # Translate the untrained neutral edge by one binding energy
        # in the quasiparticle coordinate only. The same learned binding
        # is subtracted in both the native and the corrected frames.
        direct=float(p.edges[2])
        entry=(base,inv(direct+base)-inv(direct),share)
        if orbital:
            # Optical absence and *known zero* binding are different.
            # Invert the order-eight soft bound at neutral odds so even a
            # tightly bound operator retains its actual eigenvalue.
            resolved=p.gap>_IPA_DEG_EV and len(p.screened.energy)>0
            gain=(-math.expm1(-8.*math.log1p(direct/base)))**(-.125) if base>0. else 0.
            entry+=(float(resolved),gain)
        scale.append(entry)
    return np.asarray(scale,dtype=np.float64)


def _eh_conditioned_energies(ordered,correction,fraction,reference,xp,*,exciton_logit=None):
    sp=torch.nn.functional.softplus if xp is torch else _mlx_softplus
    r=_barray(reference,ordered,xp)
    qp=sp(ordered+r[:,1]+correction)+_FUNDAMENTAL_GAP_FLOOR
    # Exciton odds at the neutral head bias are exp(-1.5). Only the
    # relative log odds modulate the electronic binding prior. Guarantee
    # Eb <= QP without clamping or dividing by a vanishing occupation.
    amplitude=r[:,0] if r.shape[1]==3 else r[:,0]*r[:,4]
    if exciton_logit is not None:
        # Eb = min(a,Q) / (1 + min(a/Q,Q/a)^8)^(1/8) for
        # a = amplitude * exp(1.5-z). Evaluate the small exponential
        # only. Avoid both 1-sigmoid(z) in the tail and the round trip
        # a/(a+Q) -> a/Q beside narrow broadened resonances.
        exp=torch.exp if xp is torch else _mlx_exp
        offset=exciton_logit-1.5
        weak=offset>=0.
        weight=exp(xp.where(weak,-offset,offset))
        one=xp.ones_like(qp)
        active=r[:,0]>0.
        a=xp.where(active,amplitude,one)
        low=xp.where(weak,a*weight,a)
        high=xp.where(weak,qp,qp*weight)
        capped=low>=high
        ratio=xp.where(capped,high,low)/xp.where(capped,low,high)
        norm=xp.sqrt(xp.sqrt(xp.sqrt(1.+ratio**8)))
        # On the low-logit side use the already bounded ratio.
        # Keep the VJP regular
        # even when exp underflows to zero.
        minimum=xp.where(capped,qp,xp.where(weak,low,qp*ratio))
        fallback=qp*(torch.sigmoid(-exciton_logit) if xp is torch else _mlx_sigmoid(-exciton_logit))
        if r.shape[1]>3:
            fallback=xp.where(r[:,3]>0.,xp.zeros_like(qp),fallback)
        return qp,xp.where(active,minimum/norm,fallback)
    low=amplitude*math.exp(1.5)*(1.-fraction)
    high=qp*fraction
    # When there is no positive binding reference the neutral prior below
    # is the *only* active branch. At a saturated exciton logit both odds
    # may vanish. Mask the divisor before evaluating the ratio so its VJP
    # cannot contaminate the active branch with 0/0. No physical epsilon.
    has_reference=r[:,0]>0.
    t=low/xp.where(has_reference,low+high,xp.ones_like(high))
    norm=xp.sqrt(xp.sqrt(xp.sqrt(t**8+(1.-t)**8)))
    fallback=qp*(1.-fraction)
    if r.shape[1]>3:
        fallback=xp.where(r[:,3]>0.,xp.zeros_like(qp),fallback)
    binding=xp.where(has_reference,qp*(t/norm),fallback)
    return qp,binding


def _eh_forward_scattering(energy,binding,share,xp):
    """Diagonal part of a static Tamm-Dancoff electron-hole kernel.

    Preserve a finite positive continuum and a remaining nonlocal
    attraction. Shifting both T and Eb by the same amount preserves
    the energy of the lower bound at T_direct - Eb. A true negative
    margin remains visible through ipa_pair_margin_ev.
    """
    t=binding/(energy+binding)
    norm=xp.sqrt(xp.sqrt(xp.sqrt(t**8+(1.-t)**8)))
    return share*energy*(t/norm)


def _eh_strength(C, binding, size, xp):
    """Positive bound in the exchange-screened bright space, in A^-3.

    C(s)=Y^T(T+X D X^T-s)^(-1)Y. If g ||C(s)||_2 <= 1, congruence
    implies H_pair >= s I. The Schatten-64 norm is a smooth upper bound
    on the spectral radius even for exactly degenerate bright states.
    Scale the regulator with cell multiplicity. At zero binding g=0.
    """
    op = _ArrayOps(xp,C)
    C = op.sym(C)
    scale = xp.sqrt(op.sum(op.sum(C*C,-1),-1)+(1.e-10*size)**2)
    u = C/scale[:,None,None]
    for _ in range(5):
        u = u@u
    tr = op.sum(op.sum(u*u,-1),-1)+1.e-32
    for _ in range(6):
        tr = xp.sqrt(tr)
    norm = scale*tr
    weight = binding/xp.sqrt(binding*binding+1.e-12)
    return weight/(norm+1.e-10*size)


def _eh_contract(moments, reference, exchange, binding, size, xp, *, metric=None):
    """Optical resolvent of H = T + X D X^T - g Y Y^T in the TDA.

    Two Schur complements replace a dense pair diagonalization. Both D
    and g are real, frequency independent, and intensive times 1/volume
    (or 1/cell multiplicity in a reduced basis). V^T is the transpose
    at the *same* complex z. A Hermitian transpose here violates causality.
    """
    A, B, C = (moments[:,:,i] for i in range(3))
    eye = _bpair(_barray(np.eye(3),binding,xp),xp)
    def mm(x,y):
        return _ipa_mm(x,y,xp)
    if exchange is not None:
        D = _bpair(exchange,xp)[:,None]
        R = _ipa_complex_inverse3(eye+mm(A,D), xp)
        V = mm(R,B)
        P = mm(R,A)
        C = C-mm(mm(B,D),V)
    else:
        P, V = A, B
    if metric is not None:
        # A dark exciton can set the binding energy without carrying a
        # dipole. Budget the norm of the attractive *operator* instead
        # of forcing a bright eigenvalue onto that unobserved state.
        # D >= 0 and ||g Y Y^T|| = g ||Y^T Y|| <= binding imply
        # H >= (min(T) - binding) I even for a rank-deficient vertex.
        g = binding*_eh_strength(metric,binding,size,xp)
    else:
        a, b, anchor = (reference[:,i] for i in range(3))
        if exchange is not None:
            L = _inv3_xp(eye[...,0]+a@exchange,xp)
            anchor = anchor-(b@exchange)@(L@b)
        g = _eh_strength(anchor,binding,size,xp)
    scale = g[:,None,None,None,None]
    resolvent = _ipa_complex_inverse3(eye-scale*C,xp)
    p = P+scale*mm(mm(V,resolvent),xp.swapaxes(V,-3,-2))
    return .5*(p+xp.swapaxes(p,-3,-2)), g


def _eh_spectra(value, n, obs, xp):
    full = value[:,:n]+_ipa_conj(value[:,n:2*n],xp)
    if not np.any(obs):
        return full,full
    view = value[:,2*n:]
    if not np.all(obs):
        valid = _barray(np.asarray(obs,dtype=bool),value,xp)
        view = xp.where(valid[:,None,None,None,None]>0.,view,full)
    return full,view


def _eh_override(rows, frames, grid, eta, optical, job, size, D, xp):
    """Replace only the BSE branch. Work in extensive units throughout."""
    if _epc_guard_digits(eta,xp):
        with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
            def wide(v):
                return v.double() if xp is torch else v.astype(mx.float64)
            args = {k:wide(optical[k]) for k in ("optical_binding","direct_gap_ev","qp_direct_gap_ev")}
            if job.get("observation_delta") is not None:
                job = dict(job, observation_delta=wide(job["observation_delta"]))
            result = _eh_override(rows,frames,wide(grid),wide(eta),args,job,wide(size),
                                  None if D is None else wide(D),xp)
            def narrow(v):
                return v.float() if xp is torch else v.astype(mx.float32)
            for row in rows:
                for k in ("bse","bse_observed","bse_shift_ev","pair_bse","pair_observed"):
                    if k in row:
                        row[k]=narrow(row[k])
            return {k:narrow(v) for k,v in result.items()}
    op = _ArrayOps(xp,grid)
    width = eta.reshape(())
    span = job["pair_span"]
    ladder = job["pair_model"] in ("ladder","variational","projected") and job["mode"]!="pretrain"
    orbital = job["pair_model"]=="orbital" and job["mode"]!="pretrain"
    projected = ladder and job["pair_model"]=="projected"
    variational = ladder and job["pair_model"] in ("variational","projected")
    active = [i for i,t in enumerate(frames) if t.gap>_IPA_DEG_EV]
    for i,t in enumerate(frames):
        if t.gap<=_IPA_DEG_EV:
            rows[i].setdefault("bse_observed",rows[i]["bse"])
    if not active:
        return {}
    idx = op.index(active)
    obs = job["eta"][active]
    origin = op.const([frames[i].edges[2] for i in active])
    native = op.const(job["native"][active])>0.
    vertical = xp.where(native,optical["direct_gap_ev"][idx],optical["qp_direct_gap_ev"][idx])
    shift = vertical-origin
    binding = optical["optical_binding"][idx]
    delta=xp.zeros_like(shift)
    if variational:
        share=op.const(job["energy_axes"][2][active,2])
        delta=_eh_forward_scattering(vertical,binding,share,xp)
        if projected:
            lower=xp.minimum(vertical*.5,op.const(1.e-3))
            delta=xp.minimum(delta,vertical-lower)
    readout = job.get("observation_delta")
    if readout is not None:
        readout = readout[idx]
    pair_edges=None
    if orbital:
        pair_edges=_orbital_edges(frames,active,vertical,optical["qp_direct_gap_ev"][idx],binding,op,xp)
        if readout is not None:
            pair_edges = pair_edges[0], pair_edges[1]-readout
    indexed=any(frames[i].index is not None or
                (orbital and hasattr(frames[i].screened,"_index")) for i in active)
    bounds=(_eh_batch_bounds(grid,width,shift,delta,xp,job.get("tape"),pair_edges=pair_edges,observation_delta=readout)
            if indexed else None)
    parts,anchors,undressed = [],[],[]
    # Observations at a different linewidth are a *second readout* of the
    # same retarded model. The interaction cannot depend on the readout.
    for j,i in enumerate(active):
        margin=float(obs[j]) or (float(obs.max()) if np.any(obs) else 0.)
        # A fully dressed orbital operator replaces the entire response.
        # Only its detached undressed teacher still uses this resolvent.
        diagnostic = orbital or job["mode"]=="pretrain"
        u = shift[j]-delta[j]
        obs_delta = None if readout is None else readout[j]
        constant = None if obs_delta is None else op.stop(obs_delta)
        moment,anchor = frames[i].moments(grid,op.stop(width) if diagnostic else width,
              op.stop(u) if diagnostic else u,binding[j]-delta[j],xp,
              observation_delta=constant if diagnostic else obs_delta,
              span=span,observation=margin,_bare=not ladder,
              adjoint=not diagnostic and (xp is torch or job.get("tape") is not None),
              anchor=ladder and not projected,_strip=_ipa_strip_state(job,("pair",i),xp),
              _bounds=bounds[j] if bounds is not None else None)
        if variational:
            # Keep the independent reference free of dressing, including
            # the diagonal part. This teacher is for diagnostics only.
            if xp is torch:
                with torch.no_grad():
                    y,_=frames[i].moments(grid,width,shift[j],binding[j],xp,span=span,
                                           observation_delta=constant,
                                           observation=margin,adjoint=False,anchor=False,_bare=True)
            else:
                y,_=frames[i].moments(grid,op.stop(width),op.stop(shift[j]),op.stop(binding[j]),xp,
                                      observation_delta=constant,
                                      span=span,observation=margin,adjoint=False,anchor=False,
                                      _strip=_ipa_strip_state(job,("undressed",i),xp),_bare=True,
                                      _bounds=bounds[len(active)+j] if bounds is not None else None)
            undressed.append(y[:,0])
        parts.append(moment)
        if ladder and not projected:
            anchors.append(anchor)
    moments = op.stack(parts)
    bare,view = _eh_spectra(op.stack(undressed) if variational else moments[:,:,0],len(grid),obs,xp)
    for j,i in enumerate(active):
        rows[i].update(bse=bare[j], bse_observed=view[j], bse_shift_ev=shift[j])
    g = xp.zeros_like(shift)
    if ladder or orbital:
        exchange=None if D is None else D[idx]
        if orbital:
            dressed=_orbital_dressed_response(frames,active,op,grid,width,vertical,
                    optical["qp_direct_gap_ev"][idx],binding,obs,exchange,xp,
                    xp is torch or job.get("tape") is not None,job=job,pair_edges=pair_edges,
                    bounds=None if bounds is None or pair_edges is None else bounds[2*len(active):])
            # The nonlocal Hamiltonian already contains W. No coefficient
            # of the separable Y Y^T kernel belongs to this readout.
        elif projected:
            weights=op.const(np.stack([frames[i].oscillator_metric(span) for i in active]))
            budget=xp.minimum(binding-delta,vertical-lower-delta)
            dressed,g=_eh_contract(moments,None,exchange,op.floor(budget,0.),size[idx],xp,metric=weights)
        else:
            dressed,g=_eh_contract(moments,op.stack(anchors),exchange,binding-delta,size[idx],xp)
        all_poles,observed = _eh_spectra(dressed,len(grid),obs,xp)
        for j,i in enumerate(active):
            rows[i].update(pair_bse=all_poles[j],pair_observed=observed[j])
    def pack(values):
        return op.stop(op.scatter(values[:,None],idx,len(rows))[:,0])
    # Never pack the electron-hole binding (eV) in the prefactor of
    # the separable interaction (inverse cubic angstroms). A signed margin
    # is evidence, even for a native spectrum with no passive ground state.
    result=dict(ipa_pair_active=pack(xp.ones_like(shift)),ipa_pair_attraction=pack(g),
                ipa_pair_margin_ev=pack(vertical-binding))
    if orbital:
        result.update(ipa_pair_binding_ev=pack(binding),ipa_pair_margin_ev=pack(pair_edges[1]),
                      ipa_pair_passive_edge_ev=pack(pair_edges[0]),
                      ipa_pair_qp_fallback=pack(xp.where(pair_edges[1]>0.,
                              xp.zeros_like(binding),xp.ones_like(binding))))
    return result


def _dyad_grid(eta,limit,spacing=.125):
    """Positive grid with a linewidth-resolved boundary and open tails.

    A transition t beyond the reporting window is still sampled through
    its Cauchy tail. Binning it between W and 1.12*W moves finite
    oscillator strength onto W even in the limit eta/W -> 0. Space the
    outer nodes geometrically in *distance from the window*, starting at
    the last interior step. Thus the cell size is at most step + .1*d
    at detuning d. The grid never depends on the requested photon list.
    """
    step=spacing*eta
    count=max(16,int(math.ceil(limit/step)))
    if count>8192:
        raise ValueError("Requested linewidth too small for compact multiplets")
    wing=step*np.expm1(math.log1p(.10)*np.arange(1,182))/.10
    return np.r_[step*.5**np.arange(24,0,-1),step*np.arange(1,count+1),step*count+wing]
def _dyad_deposit(g,t,mat):
    """Move dipoles by a positive two-point rule in squared transition energy.
    Both the static tensor sum M/T and the oscillator sum T M are conserved.
    """
    j=np.searchsorted(g,t).clip(1,len(g)-1)
    lo,hi=g[j-1],g[j]
    a=(t-lo)*(t+lo)/((hi-lo)*(hi+lo))
    if not np.all((0.<=a)&(a<=1.)):
        raise ValueError("Uncovered transition in the compact frame")
    def add(j,w):
        return np.stack([np.bincount(j,w*x,minlength=len(g)) for x in mat.T],axis=1)
    return add(j-1,(1.-a)*lo/t)+add(j,a*hi/t)


def _retarded_stencil(g,eta,order=10):
    """Rational interpolation in x=T^2, with a uniform passivity certificate.

    Let a=eta^2, X_j=g_j^2, Y=(w+i gamma)^2 and P(x)=product(x-X_j).
    Interpolate f=x/(x-Y) with weights L_j(x)(X_j+a)/(x+a) on a cell.
    For gamma>=eta, |Y-X_j|>=2 eta g_j. On the whole cell, q_j bounds
    |x-X_j|/|Y-X_j|. The *relative imaginary* interpolation error is

        |P(x) Im[Y(Y+a)(x-conj Y)/P(Y)]| / (Im Y x(x+a)).

    The telescoping product bound for Im(1/P) contributes sum(1/|Y-X_j|).
    Use distinct factors j,k to absorb |Y|/x, |Y+a|/(x+a) with B_j,A_k.
    The two remaining numerator terms cost A_k q_j and B_j C_k.
    The same bound at w=0 follows by continuity. No sign-indefinite
    bare measure is ever used as an undamped oscillator distribution.
    """
    left=order//2-1
    j=np.arange(1,len(g))[:,None]
    I=np.clip(j-order//2,0,len(g)-order)+np.arange(order)
    x=g*g
    p=x[I]
    lo,hi=x[:-1,None],x[1:,None]
    d=np.maximum(abs(lo-p),abs(hi-p))
    q=d/(2.*eta*g[I])
    a=eta*eta
    b=((d+p*q)/lo)[:,left]
    u=((d+(p+a)*q)/(lo+a))[:,left+1]
    c=(d*(1.+q)/(lo+a))[:,left+1]
    prod=q[:,:left].prod(1)*q[:,left+2:].prod(1)
    error=prod*(u*q[:,left]+b*(c+u*(order+q.sum(1))))
    # Supply a positivity margin for subsequent rounding. The original
    # positive rule is used at unresolved scales and far-wing cells.
    use=(error<.0625)&(I[:,left]==j[:,0]-1)
    return I,_lagrange_denominator(p),use,error


def _retarded_deposit(g,t,mat,eta):
    """Compress passive dyads without artificial linewidth on resolved cells.

    Preserve static M/T, the finite-linewidth DC term T M/(T^2+eta^2)
    on certified cells, and the first oscillator moment T M. This is a
    summation rule for the damped resolvent at gamma>=eta only.
    """
    from scipy.sparse import csr_matrix
    ids,den,use,_=_retarded_stencil(g,eta)
    order=ids.shape[1]
    out=np.zeros((len(g),mat.shape[-1]))
    a=eta*eta
    for first in range(0,len(t),16384):
        span=slice(first,first+16384)
        v=t[span]; k=np.searchsorted(g,v).clip(1,len(g)-1)-1
        active=use[k]
        if not np.all(active):
            out+=_dyad_deposit(g,v[~active],mat[span][~active])
        if not np.any(active):
            continue
        k=k[active]
        ix=ids[k]
        x=v[active,None]
        s=g[ix]
        dx=(x-s)*(x+s)
        w=_lagrange_numerator(dx,den[k])
        w*=s*(s*s+a)/(x*(x*x+a))
        block=csr_matrix((w.ravel(),ix.ravel(),np.arange(len(k)+1)*order),shape=(len(k),len(g)))
        out+=block.T@mat[span][active]
    return out

def _retarded_wing(t,dyads,eta,high,order=8):
    """Block Gaussian quadrature of a positive 3x3 measure outside the central interval.

    u=(e/T)^2, D=T M/(1+eta^2/T^2) at high energy. At small T use
    u=(T/e)^2, D=M/[T (T^2+eta^2)]. In both coordinates the zero-width
    static sum, damped static sum and oscillator sum are moments of
    degree at most two in u. Project multiplication by u on block
    Chebyshev polynomials. This requires no decompositions per transition.
    """
    if len(t)<=3*order:
        return np.column_stack((t,dyads))
    e=t.min() if high else t.max()
    u=(e/t if high else t/e)**2
    scale=t/(1.+(eta/t)**2) if high else 1./(t*(t*t+eta*eta))
    D=dyads*scale[:,None]
    v=2.*u-1.
    T0,T1=np.ones_like(v),v
    moments=np.empty((2*order,6))
    moments[0]=T0@D
    for i in range(1,2*order):
        moments[i]=T1@D
        T0,T1=T1,2.*v*T1-T0
    m=moments[:,_IPA_EXPAND].reshape(-1,3,3)
    index=np.arange(order)
    d=index[:,None]-index
    s=index[:,None]+index
    def at(i):
        return m[np.abs(i)]
    def pack(A):
        return A.transpose(0,2,1,3).reshape(3*order,-1)
    gram=pack(.5*(at(d)+at(s)))
    H=.5*gram+pack(.125*(at(d+1)+at(d-1)+at(s+1)+at(s-1)))
    b,V=np.linalg.eigh(gram)
    if b[-1]<=0.:
        if np.any(dyads):raise ValueError("Invalid oscillator metric")
        return np.empty((0,7))
    # Preserve null polarization directions and thin spectra. A numerical
    # rank decision is allowed only if the physical moments are recovered.
    keep=b>b[-1]*1.e-13
    X=V[:,keep]/np.sqrt(b[keep])
    z,Q=np.linalg.eigh(X.T@H@X)
    B=gram[:3]@X@Q
    poles=e/np.sqrt(z) if high and z.min()>0. else e*np.sqrt(np.maximum(z,0.))
    if z.min()>0. and z.max()<=1.+1.e-7:
        A=np.einsum("ik,jk->kij",B,B).reshape(-1,9)[:,_IPA_DYADS]
        weight=(1.+(eta/poles)**2)/poles if high else poles*(poles*poles+eta*eta)
        coeff=A*weight[:,None]
        def moment(x):
            return np.stack((1./x,x/(x*x+eta*eta),x))
        source=moment(t)@dyads
        dest=moment(poles)@coeff
        if np.all(np.linalg.norm(source-dest,axis=1)<=1.e-10*np.linalg.norm(source,axis=1)):
            return np.column_stack((poles,coeff))
    # A poorly resolved Gram nullspace cannot turn into a fictitious
    # oscillator. Preserve the original lines with tiled evaluation.
    return np.column_stack((t,dyads))


def _retarded_linear(g,t,dyads,eta,limit):
    if len(t)<=96:
        return np.zeros((len(g),6)),np.column_stack((t,dyads))
    low=t<.5*eta
    high=t>limit
    inner=~(low|high)
    c=_retarded_deposit(g,t[inner],dyads[inner],eta)
    side=np.concatenate((_retarded_wing(t[low],dyads[low],eta,False),
                         _retarded_wing(t[high],dyads[high],eta,True)))
    return c,side


def _retarded_extra(side,w,eta,xp):
    """Evaluate positive wing measures on the loss backend, in bounded tiles."""
    a=_ArrayOps(xp,w)
    data=a.const(side)
    block=max(1,(1<<18)//max(1,len(w)))
    v=w.new_zeros((len(w),6,2)) if xp is torch else xp.zeros((len(w),6,2),dtype=w.dtype)
    for j in range(0,len(side),block):
        part=data[j:j+block]
        t,M=part[:,0],part[:,1:]
        den=(t-w[:,None])*(t+w[:,None])+eta*eta
        scale=2.*t/(den*den+(2.*eta*w[:,None])**2)
        v=v+a.stack(((scale*den)@M,(2.*eta*w[:,None])*(scale@M)),axis=-1)
    return v


def _lagrange_denominator(points):
    den=np.ones_like(points)
    for r in range(points.shape[1]):
        diff=points-points[:,r,None]
        diff[:,r]=1.
        den*=diff
    return 1./den


def _lagrange_numerator(dx,den):
    left=np.cumprod(dx[:,:-1],axis=1)
    right=np.cumprod(dx[:,:0:-1],axis=1)[:,::-1]
    out=den.copy()
    out[:,1:]*=left
    out[:,:-1]*=right
    return out


def _odd_origin_stencil(g,order,degree):
    """Choose a stable neighboring chart per cell and confluent order.

    The first cells narrow geometrically to zero. Centering a wide
    interpolation rule by *index* would send almost cancelling large
    residues to the first few knots. Minimize the amplification of the
    signed static moments across the cell, independent of source data.
    All candidates interpolate the same knot values.
    """
    row=np.arange(1,min(len(g),24+order))[:,None]
    starts=(row-np.arange(1,order)).clip(0,len(g)-order)
    k=starts.reshape(-1,1)+np.arange(order)
    p=g[k]
    den=_lagrange_denominator(p)
    score=np.zeros(len(k))
    for alpha in (.25,.50,.75):
        x=g[row-1]+alpha*(g[row]-g[row-1])
        x=np.broadcast_to(x,starts.shape).reshape(-1,1)
        L=_lagrange_numerator(x-p,den)
        score=np.maximum(score,(np.abs(L)*(p/x)**degree).sum(1))
    return starts[np.arange(len(row)),np.argmin(score.reshape(starts.shape),1)]


def _retarded_odd(g,t,coeff,order=14):
    """Compress only simple one- and two-photon poles.

    Interpolating C_r/T^r preserves its static moment, not just |C_r|.
    A shared numerator and cached grid denominators also avoid one
    division per knot per transition. Preserve exact dark subspaces,
    never drop a small nonzero degenerate multiplet by amplitude.
    """
    from scipy.sparse import csr_matrix
    if len(coeff)!=1:
        raise ValueError("Use the complete loop chart for repeated poles")
    out=np.zeros((len(coeff),len(g),coeff.shape[2]))
    if not len(t):
        return out
    starts=np.arange(len(g)-order+1)
    keys=starts[:,None]+np.arange(order)
    den=_lagrange_denominator(g[keys])
    poles=np.searchsorted(g,t)
    if len(t) and (np.min(t)<g[0] or np.max(t)>g[-1]):
        raise ValueError("Signed transition outside the electronic basis")
    centered=(poles-order//2).clip(0,len(g)-order)
    for degree,c in enumerate(coeff,1):
        nz=np.flatnonzero(np.any(c!=0.,axis=1))
        if not len(nz):
            continue
        start=centered[nz]
        hit=poles[nz]
        small=hit<24+order
        if np.any(small):
            chart=_odd_origin_stencil(g,order,degree)
            start[small]=chart[np.maximum(hit[small]-1,0)]
        accum=out[degree-1]
        for i in range(0,len(nz),8192):
            sl=slice(i,i+8192)
            idx=nz[sl]
            x=t[idx,None]
            ids=keys[start[sl]]
            weights=_lagrange_numerator(x-g[ids],den[start[sl]])
            weights*=(g[ids]/x)**degree
            block=csr_matrix((weights.ravel(),ids.ravel(),np.arange(len(idx)+1)*order),shape=(len(idx),len(g)))
            accum+=block.T@c[idx]
    return out


def _odd_deposit(g,t,coeff,order=6):
    """Signed electronic moments only, before applying a photon field.
    Each confluent residue C_s contributes C_s/T^s to the static moment.
    Preserve the sum of these tensors and their local energy derivatives.
    No post-hoc symmetrization between distinct optical frequencies.
    """
    from scipy.sparse import csr_matrix
    out=np.zeros((len(coeff),len(g),coeff.shape[2]))
    for base in range(0,len(t),8192):
        sl=slice(base,base+8192)
        x=t[sl]
        j=(np.searchsorted(g,x)-order//2).clip(0,len(g)-order)
        k=j[:,None]+np.arange(order)
        points=g[k]
        l=np.ones_like(points)
        for r in range(order):
            diff=points-points[:,r,None]
            diff[:,r]=1.
            ratio=(x-points[:,r])[:,None]/diff
            ratio[:,r]=1.
            l*=ratio
        block=csr_matrix((l.ravel(),k.ravel(),np.arange(len(x)+1)*order),shape=(len(x),len(g))).T
        for r,c in enumerate(coeff):
            if not np.any(c[sl]):
                continue
            out[r]+=g[:,None]**(r+1)*(block@(c[sl]/x[:,None]**(r+1)))
    return out


def _retarded_loops(g,t,coeff):
    """Keep an entire confluent multiplet at its exact electronic energy.

    A repeated pole is a derivative of a simple pole. Interpolation
    accuracy for the latter does not bound the relative error in a
    fourth derivative near a resonance. Retain the lower orders at
    those energies too, including coincident one/two-photon poles.
    """
    special=np.any(coeff[1:]!=0.,axis=(0,2))
    if np.any(special):
        special|=np.isin(t,t[special])
    if len(t)<=96:
        special[:]=True
    jets=np.flatnonzero(special)
    simple=np.flatnonzero(~special)
    c=_retarded_odd(g,t[simple],coeff[:1,simple])
    return c,t[jets],coeff[:,jets]


def _retarded_confluent(t,coeff,w,eta,xp):
    """Exact Hermite poles. Stream even a dense set of degeneracies."""
    width=max(1,min(4096,(1<<18)//max(len(w),1)))
    value=None
    for start in range(0,len(t),width):
        sl=slice(start,start+width)
        term=_multiplet_raw(t[sl],coeff[:,sl],w,eta,xp)
        value=term if value is None else value+term
    return value


def _quantized_multiplet(energies, linear, nonlinear, eta, limit, electrons, resolved=False):
    """Normalized transitions on a shared positive real axis, before photons.

    Remove the oscillator normalization completely. A global rescaling of
    each dipole by c changes the even matrix elements by c^2 and the odd
    matrix elements by c^3. Neither is available to the student. Signs of
    electronic loops, including interference between one- and two-photon
    resonances, cannot be obtained from the eigenvalues or from |r|^2.
    """
    if not len(energies):
        return None
    tr=linear[:,0]+linear[:,3]+linear[:,5]
    factor=(2.*(energies@tr))/(3.*COULOMB_EV_ANGSTROM*_EPC_HBAR2_ME*electrons)
    if factor<=0.:
        return None
    grid=_dyad_grid(eta,limit)
    t=np.concatenate((energies,.5*energies))
    scale=factor*math.sqrt(factor)
    if resolved:
        l,wing=_retarded_linear(grid,energies,linear/factor,eta,limit)
        r,poles,C=_retarded_loops(grid,t,nonlinear)
        C/=scale
        item=(l,r,wing,poles,C)
    else:
        l=_dyad_deposit(grid,energies,linear/factor)
        r=_odd_deposit(grid,t,nonlinear)
        item=(l,r)
    r/=scale
    if not all(np.isfinite(a).all() for a in item):
        raise ValueError("Unresolved oscillator normalization")
    return item


_POLE_BASIS_SCHEMA="e3mu-electronic-moments-v1"


def _multiplet_limits(eta,window,resolved):
    eta=float(eta)
    window=float(window)
    if not 0.<eta<float("inf") or not 0.<window<float("inf"):
        raise ValueError("Finite positive linewidth and electronic window required")
    # Keep the high wing away from the design interval. The stored
    # operator does not depend on any measured photon grid or on labels.
    return eta,max(12.,window+2.)*(1.25 if resolved else 1.)


def _multiplet_signature(source,eta,limit,ne,resolved):
    rule="resolvent" if resolved else "multiplet"
    key=f"{_POLE_BASIS_SCHEMA}:{rule}:{eta.hex()}:{limit.hex()}:{int(ne)}"
    if resolved:
        key+=":lagrange-10-14:gram-8:exact-jets"
    digest=hashlib.sha256(key.encode())
    digest.update(np.ascontiguousarray(_dyad_grid(eta,limit),dtype="<f8"))
    tag=digest.hexdigest()
    root=source.parent if source.name.endswith("/collective") else source
    digest.update(str(root.attrs["sha256"]).encode())
    digest.update(str(root.attrs.get("shg_quadrature","product")).encode())
    digest.update(b"screened" if source.name.endswith("/collective") else b"bare")
    return tag,digest


def _multiplet_data_seal(digest,parts,order):
    digest.update(str(int(order)).encode())
    for name,data in parts.items():
        digest.update(f"{name}:{data.shape}:{data.dtype.str}".encode())
        if data.size:
            digest.update(np.ascontiguousarray(data))
    return digest.hexdigest()


def _index_multiplet(group,table,pole_model,eta_ev,band_window_ev):
    if pole_model not in ("multiplet","resolvent"):
        raise ValueError("Only frozen signed optical moments can be indexed here")
    resolved=pole_model=="resolvent"
    eta,limit=_multiplet_limits(eta_ev,band_window_ev,resolved)
    if table.gap<=_IPA_DEG_EV or getattr(table,"thermal",False):
        return 0
    ne=int(table.occupied)*(1 if table.spinor else 2)
    if eta<max(table.min_eta,getattr(table.collective,"min_eta",0.)):
        raise ValueError("Selected linewidth below the electronic resolution")
    prepared=[]
    for screened,q in enumerate((table,table.collective)):
        if q is None:
            continue
        f=group["collective"] if screened else group
        tag,digest=_multiplet_signature(f,eta,limit,ne,resolved)
        dest="optical_basis/"+tag
        if dest in f:
            raise ValueError("Frozen electronic basis already exists")
        item=_quantized_multiplet(q.energy,q.linear,q.nonlinear,eta,limit,ne,resolved)
        if item is None:
            continue
        L,C=item[:2]
        if resolved:
            parts=dict(linear=L,odd=C[0],side=item[2],poles=item[3],jets=item[4])
            order=len(item[4])
        else:
            rows=np.flatnonzero(np.any(C[1:]!=0.,axis=(0,2)))
            parts=dict(linear=L,odd=C[0],ids=rows.astype("<i4"),jets=C[1:,rows])
            order=len(C)
        parts={k:np.ascontiguousarray(a,dtype="<i4" if k=="ids" else "<f8") for k,a in parts.items()}
        prepared.append((f,dest,parts,order,_multiplet_data_seal(digest,parts,order)))
    count=0
    for f,dest,parts,order,seal in prepared:
        bank=f.create_group(dest)
        for key,data in parts.items():
            bank.create_dataset(key,data=data)
            count+=data.nbytes
        bank.attrs.update(schema=_POLE_BASIS_SCHEMA,order=order,rule=pole_model,eta_ev=eta,
                          limit_ev=limit,electrons=ne,sha256=seal)
    return count
