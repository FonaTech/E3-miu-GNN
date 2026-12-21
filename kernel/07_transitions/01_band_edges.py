

# ---------------------------------------------------------------------------
# Independent-particle optics in the electronic frame. Distances in angstrom,
# angular photon energies (including damping) in eV. Complex arrays are pairs.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BandInlineContext:
    """Optical descriptors of live H, S. Atom populations retain their trace.

    jdos_hist is a count of vertical transitions. bright_hist carries the
    oscillator weights and is the histogram used by the poles. In a folded
    cell a bare JDOS includes spurious cross-sector pairs of zero current.
    The velocity moment has units of angstrom^2 per site (hbar v in eV A).
    """
    edge_pop_v: Any
    edge_pop_c: Any
    jdos_hist: Any
    vel_moment: Any
    bright_hist: Any
    bright_energy_ev: Any

    def map(self, fn):
        return type(self)(*(fn(getattr(self, k)) for k in self.__dataclass_fields__))

    def detach(self):
        return self.map(lambda x: x.detach() if torch.is_tensor(x) else mx.stop_gradient(x))


def _inline_root(s, xp):
    """Positive Lowdin root. The orbital metric of the head is in [0.15,6.85].

    Coupled Newton-Schulz on S/4. For t in [.0375,1.7125] the error
    1-t(3-t)^2/4=(1-t)^2(4-t)/4 reaches roundoff in ten iterations.
    A polynomial uses no eigenframe of S and is regular at S=I.
    """
    a = _ArrayOps(xp,s)
    x = .25*_bblock(s,xp)
    eye = a.eye(x.shape[-1])
    z = eye
    for _ in range(10):
        t = 1.5*eye-.5*(z@x)
        x,z = x@t,t@z
    return _bcomplex(x+a.T(x),xp)


def _inline_chart(hj,sj,xp,adjoint,frame=None,*,clusters=None):
    """First variation of a Hermitian pencil in a horizontal frame.

    A=C* dH C - {E,C* dS C}/2. Diagonalize only the primal. Split the
    infinitesimal displacement between an anti-Hermitian rotation and
    a residual operator R using A = [K,E] + diag(de) + R. All three
    differentials vanish in value. The residual retains the full matrix
    variation *within* multiplets. Dropping it loses a traceless splitting
    even for smooth gauge invariant functions of H.

    This is a first-order optical readout, never an energy/force source.
    """
    a=_ArrayOps(xp,hj)
    h,s=hj[:,0],None if sj is None else sj[:,0]
    e,c=(_band_eigh(a.stop(h),None if s is None else a.stop(s),xp) if frame is None else frame)
    e,c=a.stop(e),a.stop(c)
    if not adjoint:
        return e,c,None
    cd=_bdagger(c,xp)
    def project(x):
        return _ipa_mm(cd,_ipa_mm(x-a.stop(x),c,xp),xp)
    A=project(h)
    b=None if s is None else project(s)
    if b is not None:
        A=A-.5*(e[:,:,None]+e[:,None,:])[...,None]*b
    A=.5*(A+_bdagger(A,xp))
    eye=a.eye(e.shape[-1])
    de=a.sum(A[...,0]*eye,-1)
    gap=e[:,None,:]-e[:,:,None]
    # Quartic partition avoids large rotations of solver-roundoff splits.
    # The residual is contracted with the confluent first divided difference
    # below, with a symmetric O(gap^2) remainder at the chart boundary.
    eps=2.e-8 if h.dtype==xp.float64 else 4.e-5
    g2=gap*gap
    denom=g2*g2+eps**4
    if clusters is None:
        K=A*((gap*g2)/denom)[...,None]
        R=A*((1.-eye)*(eps**4/denom))[...,None]
    else:
        cross=clusters[:,:,None]!=clusters[:,None,:]
        safe=xp.where(cross,gap,xp.ones_like(gap))
        K=xp.where(cross[...,None],A/safe[...,None],xp.zeros_like(A))
        R=xp.where(cross[...,None],xp.zeros_like(A),A)
    if b is not None:
        K=K-.5*b
    return e+de,c+_ipa_mm(c,K,xp),R


def _inline_velocity(hj,sj,e,c,R,site,xp):
    """Metric-covariant current including the derivative of the energy operator."""
    cd=_bdagger(c,xp)[:,None]
    def rotate(x):
        return _ipa_mm(cd,_ipa_mm(x,c[:,None],xp),xp)
    v=rotate(hj[:,1:4])
    if sj is not None:
        y=rotate(sj[:,1:4])
        v=v-.5*(e[:,:,None]+e[:,None,:])[:,None,:,:,None]*y
        if R is not None:
            m=_ipa_mm(R[:,None],y,xp)
            v=v-.5*(m+_bdagger(m,xp))
    if site is not None:
        b=rotate(site[None] if site.ndim==4 else site)
        v=v+_ipa_i(b,xp)*(e[:,:,None]-e[:,None,:])[:,None,:,:,None]
        if R is not None:
            m=_ipa_mm(R[:,None],b,xp)
            v=v+_ipa_i(m-_bdagger(m,xp),xp)
    return .5*(v+_bdagger(v,xp))


def _inline_distributions(e,occupied,w,xp):
    """Smooth occupied and empty sectors even through a Fermi multiplet.

    Neutrality fixes mu, including its implicit derivative. Both edges use
    the full mesh. A soft switch of occupations is narrower than the edge
    envelope, so a valence weight decays on BOTH sides of the edge. All
    pointwise derivatives below hold the invariant traces fixed.
    """
    a=_ArrayOps(xp,e)
    kbt,thermal,width=.035,.13,.15
    mu=_ipa_chemical_potential(e,occupied,xp,kbt,multiplicity=w if e.shape[0]>1 else None)
    x=e-mu
    sigmoid=torch.sigmoid if xp is torch else _mlx_sigmoid
    sp=torch.nn.functional.softplus if xp is torch else _mlx_softplus
    f,g=sigmoid(-x/kbt),sigmoid(x/kbt)
    df=-f*g/kbt
    def side(sign,n,dn):
        u=sign*x
        t=u/thermal-sp(u/kbt)
        p=w[:,None]*a.exp(t-a.stop(xp.max(t)))
        center=xp.sum(x*p)/xp.sum(p)
        v=(x-center)/width
        sech=4.*sigmoid(v)*sigmoid(-v)
        return n*sech,(dn-(n/width)*xp.tanh(.5*v))*sech
    return (f,g,df),side(1.,f,df),side(-1.,g,-df)


def _inline_populations(c,s,R,side,sites,support,w,xp):
    """Sum local traces, using f[x,x] = f'(x) in a degenerate subspace."""
    a=_ArrayOps(xp,c)
    u=c if s is None else _ipa_mm(_inline_root(s,xp),c,xp)
    def one(v,d):
        occupied=u*v[:,None,:,None]
        if R is not None:
            dd=.5*(d[:,None,:]+d[:,:,None])
            occupied=occupied+_ipa_mm(u,dd[...,None]*R,xp)
        diagonal=a.sum(u*occupied,(-1,-2))*w[:,None]
        if support is not None:
            return a.sum(support.site_sum(diagonal,xp),0)
        return a.sum(diagonal.reshape(len(u),sites,-1),(0,2))
    return tuple(one(*entry) for entry in side)


def _inline_absorption(e,v,R,occupation,w,xp):
    """Bright JDOS and positive dipole second moment in the same chart.

    n_i (1-n_j) counts directed vertical pairs. (n_i-n_j)^2 removes
    intra-multiplet currents, including diagonal Drude terms without a
    singular or basis-dependent i!=j test. For a bilinear Re tr(Va* F Vb)
    the first variation of F across equal energies contracts with R Vb
    and Vb R. This avoids both a rank-3 band table and any AD through
    phases. The same two products serve all sixteen energy bins.
    """
    a=_ArrayOps(xp,e)
    f,g,df=occupation
    delta=e[:,None,:]-e[:,:,None]
    c=f[:,:,None]-f[:,None,:]
    left,right=f[:,:,None],g[:,None,:]
    n=(w[:,None,None]*left*right)*(c*c)
    z=delta*delta+.15**2
    # Solve for the *dipole* before squaring. In the unresolved part of
    # the spectrum the horizontal length-gauge vertex is the minimizer
    # of |delta r - i V|^2 + eta^2 |r|^2. Squaring 1/sqrt(z) would
    # retain large derivatives of spurious splittings at the Fermi level.
    resolvent=delta/z
    amplitude=resolvent*resolvent
    W=n*amplitude
    V=v.reshape(len(v),3,-1)
    B=W[:,None,:,:,None]*v
    if R is not None:
        dc=w[:,None,None]*c
        slope=2.*n*resolvent*(1.-2.*delta*resolvent)/z
        Wi=amplitude*dc*right*(c+2.*left)*df[:,:,None]-slope
        Wj=-amplitude*dc*left*(c+2.*right)*df[:,None,:]+slope
        u=_ipa_mm(R[:,None],v,xp)
        t=_bdagger(u,xp)
        B=B+Wi[:,None,:,:,None]*u+Wj[:,None,:,:,None]*t
        tangent=W*a.sum(v*(t-u),(1,-1))
    strength=a.sum(v*B,(1,-1))
    moment=a.sym(a.sum(V@a.T(B.reshape(len(v),3,-1)),0))
    # Harmonic mean of resolved squared transition energies. A dark
    # lower eigenvalue or a folded transition cannot reset the optical
    # axis. The limiting resolution is 0.15 eV, not a training target.
    inverse=strength/z
    if R is not None:
        inverse=inverse-2.*delta*tangent/(z*z)
    ref=xp.sqrt((xp.sum(strength)+1.e-12*.15**2)/(xp.sum(inverse)+1.e-12))
    # Subtract a nearby exact binary multiple before the small remainder.
    # This preserves detuning close to a centre and the cancellations in
    # dJ / d(ref), without changing the bins or leaving FP32 on Metal.
    centers=np.linspace(.8,3.5,16)
    lead=np.exp2(np.rint(np.log2(centers)))
    grid=a.const(lead)
    tail=a.const(centers-lead)
    width2=.12**2+(.10*ref)**2
    # Bound temporary storage at large orbital counts. No detuning or
    # threshold depends on an experimental label or on a plotted path.
    hist,bright=[],[]
    step=max(1,min(16,(1<<21)//math.prod(delta.shape)))
    for first in range(0,16,step):
        x=(delta[...,None]-ref*grid[first:first+step])-ref*tail[first:first+step]
        G=a.exp((-.5/width2)*x*x)
        hist.append(a.sum(n[...,None]*G,(0,1,2)))
        mass=strength[...,None]
        if R is not None:
            mass=mass-x*(tangent/width2)[...,None]
        bright.append(a.sum(mass*G,(0,1,2)))
    return a.concat(hist),moment,a.concat(bright),ref


def _inline_edge_extrema(e,n,xp,*,direct=False):
    """Invariant subgradient of a tied extremum, including its full multiplet.

    Keep the historical endpoints exactly. At a nondifferentiable crossing
    use the barycentre of the active spectral projectors, never an arbitrary
    vector returned by an eigensolver.
    """
    a=_ArrayOps(xp,e)
    z=a.stop(e)
    eps=1.e-10 if e.dtype==xp.float64 else 1.e-5
    one=xp.ones_like(z)
    zero=xp.zeros_like(z)
    def edge(band):
        column=z[:,band]
        # Average in the local projector before averaging the active
        # momenta. A d-fold multiplet is not d independent k points.
        mask=xp.abs(z-column[:,None])<=eps
        count=a.sum(xp.where(mask,one,zero),1)
        return column,a.sum(xp.where(mask,e-z,zero),1)/count
    def endpoint(column,tangent,reduce):
        y=reduce(column)
        active=xp.abs(column-y)<=eps
        return y+xp.sum(xp.where(active,tangent,zero[:,0]))/xp.sum(xp.where(active,one[:,0],zero[:,0]))
    v,dv=edge(n-1)
    c,dc=edge(n)
    edges=endpoint(v,dv,xp.max),endpoint(c,dc,xp.min)
    if not direct:return edges
    # A vertical excitation is a difference at the SAME momentum.
    return (*edges,endpoint(c-v,dc-dv,xp.min))


def _inline_mulliken(e,c,R,s,occupied,w,sites,support,xp):
    """Differential of the original mesh attention, in the same spectral chart.

    The observable is Re diag(S C f(E) C*). In a tied band subspace,
    f'(E)R contributes even though the ordered eigenvalues have no unique
    derivative. The public path population is still detached.
    """
    a=_ArrayOps(xp,e)
    v,u=_inline_edge_extrema(e,occupied,xp)
    lo,hi=xp.minimum(v,u)-.5,xp.maximum(v,u)+.5
    left=.5*(1.+xp.tanh((e-lo)/.1))
    right=.5*(1.+xp.tanh((hi-e)/.1))
    f=left*right
    x=c*f[:,None,:,None]
    if R is not None:
        d=20.*f*(right-left)
        x=x+_ipa_mm(c,.5*(d[:,:,None]+d[:,None,:])[...,None]*R,xp)
    sc=c if s is None else _ipa_mm(s,c,xp)
    y=a.sum(sc*x,(-2,-1))*w[:,None]
    if support is None:
        t=a.sum(y.reshape(len(c),sites,-1),(0,2))
    else:
        t=a.sum(support.site_sum(y,xp),0)
    pos=xp.where(t>0.,t,xp.zeros_like(t))
    return (pos/(xp.sum(pos)+1.e-30))[:,None]


def _inline_population_tangent(pop,panels,xp):
    """Use the original guarded-precision values with their joint adjoint."""
    tangent=_bcat(panels,0,xp)
    return pop+(tangent-_ArrayOps(xp,tangent).stop(tangent))


def _inline_features(hj,sj,occupied,weights,sites,xp,*,spinor=False,support=None,site=None,
                     adjoint=True,frame=None,panels=None,trace_only=False):
    """One optical quadrature. The nonorthogonal jet contains H,S and d/dk."""
    a=_ArrayOps(xp,hj)
    e,c,R=_inline_chart(hj,sj,xp,adjoint,frame)
    w=a.const(weights)
    if panels is not None:
        panels.append(_inline_mulliken(e,c,R,None if sj is None else sj[:,0],occupied,w,sites,support,xp))
        if trace_only:return None
    occ,vb,cb=_inline_distributions(e,occupied,w,xp)
    mass=w*((1. if spinor else 2.)/xp.sum(w))
    pv,pc=_inline_populations(c,None if sj is None else sj[:,0],R,(vb,cb),sites,support,mass,xp)
    vel=_inline_velocity(hj,sj,e,c,R,site,xp)
    j,M,b,r=_inline_absorption(e,vel,R,occ,mass/float(sites),xp)
    return BandInlineContext(pv[:,None],pc[:,None],j[None],M[None],b[None],r.reshape(1))


def _ipa_permute(x, axes, xp):
    return x.permute(*axes) if xp is torch else mx.transpose(x, axes)


def _ipa_conj(x, xp):
    return _bstack((x[..., 0], -x[..., 1]), -1, xp)


def _ipa_i(x, xp):
    return _bstack((-x[..., 1], x[..., 0]), -1, xp)


def _ipa_mm(a, b, xp):
    # Pack the right side as a single column of blocks, including for MLX.
    c = _bblock(a, xp) @ _bcat((b[..., 0], b[..., 1]), -2, xp)
    n = c.shape[-2]//2
    return _bstack((c[..., :n, :], c[..., n:, :]), -1, xp)


def _ipa_sum_pairs(w, a, xp):
    """Complex (F,T) @ (T,...). Reduce k and transitions in the same GEMM."""
    return _ipa_mm(w, a.reshape(w.shape[1], -1, 2), xp).reshape(w.shape[0], *a.shape[1:-1], 2)


def _ipa_green(t, w, gamma, m, xp):
    """[T - m (omega + i eta)]^-1. Both harmonics have lower-half-plane poles."""
    re = t.reshape(1, -1)-m*w.reshape(-1, 1)
    im = m*gamma + xp.zeros_like(re)
    return _bstack((re, im), -1, xp)/(re*re+im*im)[..., None]


def _ipa_jet(h, s, row, points, pos, cell, xp, *, second=True, phase=None):
    """Lattice-gauge value and physical-gauge derivatives pulled back to it.

    All three arrays are conjugated by the SAME site phases, even when a
    site is translated across the cell boundary. The derivative of a bond
    depends on its full displacement. The orbital centres here approximate
    the position operator. Independent intra-atomic dipoles require data.
    """
    n, k = row.nodes.stop-row.nodes.start, len(points)
    delta = (_barray(row.offset, pos, xp) @ cell +
             pos[_bindex(row.pairs % n, pos, xp)]-pos[_bindex(row.pairs // n, pos, xp)])
    if phase is None:
        phase = _band_phase(points, row.offset, h, xp)
    terms = [phase[:, None], _ipa_i(phase, xp)[:, None]*delta.T[None, :, :, None]]
    if second:
        ij = np.triu_indices(3)
        prod = delta.T[_bindex(ij[0], pos, xp)]*delta.T[_bindex(ij[1], pos, xp)]
        terms.append(-phase[:, None]*prod[None, :, :, None])
    phi = _bcat(terms, 1, xp).reshape(-1, len(row.pairs), 2)
    def transform(x):
        value = _bloch_blocks(x, row, points, xp, phase=phi)
        jet = value.reshape(k, -1, *value.shape[1:])
        return .5*(jet+_bdagger(jet, xp))
    return transform(h), None if s is None else transform(s)


@functools.lru_cache(maxsize=32)
def _ipa_radial_pairs(shells):
    """One reduced dipole per adjacent angular momentum and radial pair.

    Preserve all eight historic slots. Append new slots in the order
    shells were added. Extending a basis thus leaves old vertices intact.
    """
    keys = [(l,a,b) for l in (0,1) for a in range(2) for b in range(2)]
    for end in range(len(shells)):
        for i,j in itertools.chain(((end,j) for j in range(end)),((i,end) for i in range(end))):
            if shells[j]!=shells[i]+1:
                continue
            key = (shells[i],shells[:i].count(shells[i]),shells[:j].count(shells[j]))
            if key not in keys:
                keys.append(key)
    return tuple(keys)


@functools.lru_cache(maxsize=16)
def _ipa_site_basis(shells, spinor):
    """Angular part of the electric dipole. Each radial pair has one
    independent reduced matrix element. Only |l-l'|=1 survives.
    """
    start = np.cumsum([0]+[2*l+1 for l in shells])
    d = int(start[-1])
    pairs = _ipa_radial_pairs(shells)
    basis = np.zeros((len(pairs), 3, d, d))
    harmonics = _orbital_harmonics()
    for i, l in enumerate(shells):
        for j, m in enumerate(shells):
            if m != l+1:
                continue
            pair = pairs.index((l,shells[:i].count(l),shells[:j].count(m)))
            low, high = slice(start[i], start[i+1]), slice(start[j], start[j+1])
            a = harmonics[l].reshape(2*l+1, -1)
            b = harmonics[m].reshape(2*m+1, 3, -1)
            block = np.einsum("iu,jau->aij", a, b)
            basis[pair, :, low, high] = block
            basis[pair, :, high, low] = block.swapaxes(-1, -2)
    if spinor:
        basis = np.kron(basis, np.eye(2))
    return basis


def _ipa_site_matrix(site, coeff, shells, spinor, xp):
    """Local Hermitian polar corrections in the real AO convention, in A."""
    table = _ipa_site_basis(tuple(shells), spinor)
    n, d = site.shape[0], table.shape[-1]
    elements = site @ coeff[:, :-1].T+coeff[:, -1]
    blocks = (elements @ _barray(table.reshape(len(table), -1), site, xp)).reshape(n, 3, d, d)
    matrix = blocks[:, None]*_barray(np.eye(n), site, xp)[:, :, None, None, None]
    return _bpair(_ipa_permute(matrix, (2, 0, 3, 1, 4), xp).reshape(3, n*d, n*d), xp)


def _ipa_position_jet(d, row, points, pos, cell, phase, second, xp):
    """D_ij(R)=<i0|r|jR>-(tau_i+tau_j+R) S_ij(R)/2, in angstrom.

    This residual is invariant to an origin shift. Its full first derivative
    is needed even for a molecule in the orbital-centre gauge.
    """
    n = row.nodes.stop-row.nodes.start
    if second:
        step = (_barray(row.offset, pos, xp) @ cell +
                pos[_bindex(row.pairs % n, pos, xp)]-pos[_bindex(row.pairs // n, pos, xp)])
        phi = _bcat((phase[:, None], _ipa_i(phase, xp)[:, None]*step.T[None, :, :, None]), 1, xp)
        phi = phi.reshape(-1, len(row.pairs), 2)
    else:
        phi = phase
    p = _bstack([_bloch_blocks(d[:, j], row, points, xp, phase=phi) for j in range(3)], 1, xp)
    p = .5*(p+_bdagger(p, xp))
    x = p.reshape(len(points), -1, *p.shape[1:])
    return x[:, 0], x[:, 1:] if second else None


def _ipa_connect(e, c, vel, w, metric, site, xp, *, curvature=False):
    """A local Berry connection changes both velocity and its derivative.
    D'_b V'_a = D_b V_a + i[V_b,A_a] + i[E,D_b A_a] + i[V'_a,A_b].
    Keeping the last three terms is essential even when A is k independent.
    """
    value, derivative = site if isinstance(site, tuple) else (site[None], None)
    cd = _bdagger(c, xp)
    a = _ipa_mm(cd[:, None], _ipa_mm(value, c[:, None], xp), xp)
    if curvature:a=.5*(a+_bdagger(a,xp))
    gap = e[:, None, :, None, None]-e[:, None, None, :, None]
    v = vel+_ipa_i(a, xp)*gap
    if w is not None:
        def bracket(u, z):
            half = _ipa_mm(u, z, xp)
            return _ipa_i(half-_bdagger(half, xp), xp)
        w = w+bracket(vel[:, :, None], a[:, None])+bracket(v[:, None], a[:, :, None])
        if derivative is not None:
            dx = _ipa_mm(cd[:, None, None], _ipa_mm(derivative, c[:, None, None], xp), xp)
            if curvature:dx=.5*(dx+_bdagger(dx,xp))
            w = w+_ipa_i(dx, xp)*gap[:, None]
        if metric is not None:
            prod = _ipa_mm(metric[:, :3, None], a[:, None], xp)
            w = w-.5*_ipa_i(prod+_bdagger(prod, xp), xp)*gap[:, None]
        if curvature:
            # Retain F within equal-energy blocks as well. W_ba-W_ab
            # determines i[E,F_ba] but cannot determine these blocks.
            if metric is not None:
                dx=dx-.5*(prod+_bdagger(prod,xp))
            comm=_ipa_mm(a[:,:,None],a[:,None],xp)
            f=dx-xp.swapaxes(dx,1,2)-_ipa_i(_ipa_connection_bracket(comm,xp),xp)
            if metric is not None:f=f+_ipa_metric_curvature(metric[:,:3],xp)
            return e,v,w,f
    return e, v, w


def _ipa_connection_bracket(z,xp):
    # Use the two Cartesian orders, including at exact band degeneracies.
    x=z-xp.swapaxes(z,1,2)
    return .5*(x-_bdagger(x,xp))


def _ipa_metric_curvature(y,xp):
    """Curvature of the metric-compatible connection, -i [Y_b,Y_a] / 4."""
    z=_ipa_mm(y[:,:,None],y[:,None],xp)
    return -.25*_ipa_i(_ipa_connection_bracket(z,xp),xp)


def _ipa_feedback_active(h,s,xp,requested):
    if requested is False:
        return False
    if xp is torch:
        return torch.is_grad_enabled() and (h.requires_grad or (s is not None and s.requires_grad))
    return True


@functools.lru_cache(maxsize=32)
def _ipa_orthogonal_matchings(n):
    """Edge-colour a complete graph, with a bye for odd multiplicities."""
    ids=list(range(n+n%2))
    half=len(ids)//2
    rounds=[]
    for _ in range(len(ids)-1):
        rounds.append(tuple((min(i,j),max(i,j)) for i,j in zip(ids[:half],reversed(ids[half:]))
                            if i<n and j<n))
        ids=[ids[0],ids[-1],*ids[1:-1]]
    return tuple(rounds)


def _ipa_spectral_planes(e,xp):
    """Group adjacent ties. No matrix element or orbital phase enters the decisions."""
    step=e[:,1:]-e[:,:-1]
    tol=2.e-8 if e.dtype==xp.float64 else 4.e-5
    tied=_mlx_numpy_of(_ArrayOps(xp,e).stop(xp.abs(step)<=tol))
    if not tied.any():return None
    clusters=np.cumsum(np.pad(~tied,((0,0),(1,0))),axis=1,dtype=np.int32)
    colours=[]
    for k in np.flatnonzero(tied.any(axis=1)):
        a,b=np.where(np.diff(np.r_[False,tied[k],False].astype(np.int8))!=0)[0].reshape(-1,2).T
        for first,last in zip(a,b):
            for order,items in enumerate(_ipa_orthogonal_matchings(int(last-first+1))):
                if len(colours)==order:colours.append({})
                colours[order].setdefault(int(k),[]).extend((int(first)+i,int(first)+j)for i,j in items)
    return clusters,colours


def _ipa_pencil_frames(h,s,xp,active):
    """Horizontal band frame plus a resolution of the intra-multiplet differential.

    For an invariant spectral functional F and a degenerate block E, use
       dF[R] = sum_l dF[U_l diag(d_l) U_l*].
    The right side needs only diagonal differentials in rotated frames.
    For every Hermitian off-diagonal a+ib, the (1,+/-1) and (1,-/+i)
    polarizations have diagonal variations (+a,-a) and (+b,-b).
    Disjoint pairs and distinct k points share one evaluation. Only tied
    k points participate. Neither the energy nor the physical linewidth is
    split. The zeroth-order path never contains the auxiliary evaluations.
    """
    base=_band_eigh(h,s,xp)
    if not active:return (*base,None)
    plan=_ipa_spectral_planes(base[0],xp)
    if plan is None:return (*base,None)
    clusters,colours=plan
    op=_ArrayOps(xp,h)
    original,columns=map(op.stop,base)
    tied=op.index(clusters)
    e,c,R=_inline_chart(h[:,None],None if s is None else s[:,None],xp,True,base,clusters=tied)
    def rotations():
        width=original.shape[1]
        # Two column gathers implement all simultaneous 2 x 2 rotations.
        for group in colours:
            keep=np.array(list(group),np.int32)
            identity=np.tile(np.arange(width,dtype=np.int32),(len(keep),1))
            left,right=identity.copy(),identity.copy()
            for b,k in enumerate(keep):
                for i,j in group[k]:
                    left[b,j],right[b,i]=i,j
            kk,ii,jj=map(op.index,(keep,left,right))
            cols=xp.swapaxes(columns,1,2)
            A=cols[kk[:,None],ii]
            B=cols[kk[:,None],jj]
            amp=R[kk[:,None],ii,jj]
            sign=op.const(np.where(left==right,0.,np.where(left==identity,1.,-1.)))
            first=A*op.const(np.where(left==right,1.,math.sqrt(.5)))[:,:,None,None]
            second=B*(math.sqrt(.5)*sign)[:,:,None,None]
            for i,x in enumerate((second,-_ipa_i(second,xp))):
                yield kk,original[kk]+sign*amp[...,i],xp.swapaxes(first+x,1,2)
    return e,c,rotations


def _ipa_jet_frames(hj,sj,xp,site,feedback):
    h,s=hj[:,0],None if sj is None else sj[:,0]
    e,c,rotations=_ipa_pencil_frames(h,s,xp,_ipa_feedback_active(h,s,xp,feedback))
    base=_ipa_in_frame(e,c,hj,sj,xp,site)
    if rotations is None:return base
    stop=_ArrayOps(xp,h).stop
    def planes():
        for ids,values,vectors in rotations():
            local=None
            if isinstance(site,tuple):
                local=tuple(None if z is None else stop(z)[ids]for z in site)
            elif site is not None:
                local=stop(site)
            yield ids,_ipa_in_frame(values,vectors,stop(hj)[ids],
                           None if sj is None else stop(sj)[ids],xp,local)
    return (*base,planes)


def _ipa_rotate_jet(hj, sj, xp, site=None):
    """hbar v, and its metric-compatible derivative in the moving AO basis.

    X_a=C†H_a C, Y_a=C†S_a C, V_a=X_a-{E,Y_a}/2. Parallel transport
    dC=-C Y_b/2 in the full bundle gives dX_a=X_ab-{Y_b,X_a}/2 and
    dE=V_b. The connection terms in W vanish for an orthonormal basis.
    No finite differences or derivatives of individual eigenvector phases.
    """
    e, c = _band_eigh(hj[:, 0], None if sj is None else sj[:, 0], xp)
    return _ipa_in_frame(e,c,hj,sj,xp,site)


def _ipa_in_frame(e,c,hj,sj,xp,site,*,curvature=False):
    cd = _bdagger(c, xp)[:, None]
    def rotate(jet):
        a=_ipa_mm(cd, _ipa_mm(jet[:, 1:], c[:, None], xp), xp)
        # C may be large for diffuse, nearly dependent orbitals. Respect
        # Hermiticity before forming the quadratic connection commutators.
        return .5*(a+_bdagger(a,xp)) if curvature else a
    x = rotate(hj)
    y = None if sj is None else rotate(sj)
    mean = .5*(e[:, None, :, None, None]+e[:, None, None, :, None])
    v = x if y is None else x-mean*y
    vel = v[:, :3]
    if v.shape[1] == 3:
        return (e, vel, None) if site is None else _ipa_connect(e, c, vel, None, y, site, xp)
    order = _bindex([0, 1, 2, 1, 3, 4, 2, 4, 5], e, xp)
    w = v[:, 3:][:, order].reshape(e.shape[0], 3, 3, *vel.shape[2:])
    if y is not None:
        # Result indexed [b,a] = D_b V_a. Do not symmetrize the metric
        # connection. In a nonorthogonal basis it can have curvature.
        ya, yb = y[:, None, :3], y[:, :3, None]
        def anti(u, z):
            p = _ipa_mm(u, z, xp)
            return p+_bdagger(p, xp)
        w = (w-.5*anti(yb, x[:, None, :3])-.5*anti(vel[:, :, None], ya)
             + .5*mean[:, None]*anti(yb, ya))
    if site is not None:return _ipa_connect(e,c,vel,w,y,site,xp,curvature=curvature)
    if curvature:return e,vel,w,xp.zeros_like(w) if y is None else _ipa_metric_curvature(y[:,:3],xp)
    return e,vel,w


def _ipa_liouville(v, x, xp):
    """L_b X_j = v_b,cc X_j - X_j v_b,vv in the occupied-empty bundle."""
    nv = x.shape[-2]
    left = _ipa_mm(v[:, :, None, nv:, nv:], x[:, None], xp)
    right = _ipa_mm(x[:, None], v[:, :, None, :nv, :nv], xp)
    return left-right


def _ipa_transitions(e, v, w, occupied, xp, eps=1.e-4):
    """Gapped length gauge. Intra-manifold rotations cancel analytically.

    r_cv=-i v_cv/T and Y_bj=i D_b r_j. Only direct occupied/empty gaps T
    are inverted, never a splitting within a valence or conduction multiplet.
    """
    nv = occupied
    t = e[:, nv:, None]-e[:, None, :nv]
    good = t > eps
    inv = xp.where(good, 1./xp.where(good, t, xp.ones_like(t)), xp.zeros_like(t))
    p = v[:, :, nv:, :nv]*inv[:, None, :, :, None]
    r = -_ipa_i(p, xp)
    y = None
    if w is not None:
        lp = _ipa_liouville(v, p, xp)
        y = (w[:, :, :, nv:, :nv]-lp-xp.swapaxes(lp, 1, 2))*inv[:, None, None, :, :, None]
    return t, r, y


def _ipa_as_mixed(r, y, xp):
    # A_ibj(t) = (r_i* Y_bj + Y_bi* r_j) / 2.
    a = _bmul(_ipa_conj(r, xp)[:, :, None, None], y[:, None], xp)
    a = _ipa_permute(a, (0, 4, 5, 1, 2, 3, 6), xp).reshape(-1, 3, 3, 3, 2)
    return .5*(a+_ipa_conj(xp.swapaxes(a, 1, 3), xp))


def _ipa_as_contract(s1, s2, s3, xp):
    # The three placements of the field derivative among (-2z,z,z).
    raw = s1+xp.swapaxes(s2, 1, 2)+_ipa_permute(s3, (0, 3, 1, 2, 4), xp)
    return .5*(raw+xp.swapaxes(raw, 2, 3))


_IPA_AS_ORDER = ((2., 1.), (-1., 1.), (-1., -2.))


def _ipa_as_direct(t, r, y, v, omega, eta, xp, reciprocal=False):
    """Length-gauge Aversa-Sipe sum, covariant occupied-projector form.

    Integrate the intraband derivative by parts on the BZ. For each ordered
    pair (a,b), put B_t(a)=1/(T_t-a z), G_t=B_t(a)B_t(b), z=omega+i eta.
    Contract A G plus (-i/2) r_i(t)* L_m(t,u) r_j(u) times
        B_t(a) B_u(b) [B_t(b)-B_u(a)].
    This divided difference includes modulation and all three-band terms.
    It stays finite for exactly equally spaced levels at finite damping.
    No inverse powers of the incident frequency appear.
    """
    a0 = _ipa_as_mixed(r, y, xp)
    if reciprocal:
        a0 = _bpair(a0[..., 0], xp)
    nk, nc, nv = t.shape
    def term(a, b):
        fa = _ipa_green(t, omega, eta, a, xp)
        fb = _ipa_green(t, omega, eta, b, xp)
        fg = _bmul(fa, fb, xp)
        mixed = _ipa_sum_pairs(fg, a0, xp)
        def left(f):
            return _bmul(_ipa_conj(r, xp)[None], f.reshape(-1, nk, 1, nc, nv, 2), xp)
        def right(f):
            x = _bmul(r[None], f.reshape(-1, nk, 1, nc, nv, 2), xp)
            # A frequency block is small. Fold F into the field index
            # so each velocity matrix is used once per tile.
            x = xp.swapaxes(x, 0, 1).reshape(nk, -1, nc, nv, 2)
            z = _ipa_liouville(v, x, xp).reshape(nk, 3, -1, 3, nc, nv, 2)
            return _ipa_permute(z, (2, 0, 1, 3, 4, 5, 6), xp)
        def trace(x, z):
            l = _ipa_permute(x, (0, 2, 1, 3, 4, 5), xp).reshape(len(omega), 3, -1, 2)
            q = _ipa_permute(z, (0, 1, 4, 5, 2, 3, 6), xp).reshape(len(omega), -1, 9, 2)
            return _ipa_mm(l, q, xp).reshape(-1, 3, 3, 3, 2)
        diff = -.5*_ipa_i(trace(left(fg), right(fb))-trace(left(fa), right(fg)), xp)
        if reciprocal:
            # The other half of a TR pair conjugates only the vertices.
            diff = .5*(diff+_ipa_conj(-.5*_ipa_i(
                trace(left(_ipa_conj(fg, xp)), right(_ipa_conj(fb, xp)))-
                trace(left(_ipa_conj(fa, xp)), right(_ipa_conj(fg, xp))), xp), xp))
        return mixed+diff
    return _ipa_as_contract(*(term(a, b) for a, b in _IPA_AS_ORDER), xp)


def _ipa_resolvent_weights(x, y, a, b, eta, xp):
    """Left residues for B_x(a) B_y(b). Right residues reverse x,a and y,b.

    Resolve into poles of x/a - z and y/b - z. Use the confluent Hermite
    formula when their spacing d is small. Its exact relative remainder is
    (-1)^h/binom(2h,h) [d²/((x/a-z)(y/b-z))]^h. This also covers a pair of
    identical poles, including double resonance at 2:1. No state is deleted.
    """
    d = y/b-x/a
    fp64 = x.dtype == xp.float64
    close = xp.abs(d) <= (.012 if fp64 else .05)*eta
    zero = xp.zeros_like(d)
    w = xp.where(close, zero, 1./xp.where(close, xp.ones_like(d), d))
    near = xp.where(close, .5*xp.ones_like(d), zero)
    u = xp.where(close, d, zero)
    weights = ((w, near, (-3./14.)*u, u*u/14., -u*u*u/70.) if fp64 else
               (w, near, -.2*u, .05*u*u))
    return _bstack(weights, 0, xp)/(a*b)
