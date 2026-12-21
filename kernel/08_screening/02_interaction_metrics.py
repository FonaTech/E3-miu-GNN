
@dataclass(frozen=True)
class _PairCellGalerkin:
    """One Hermitian ladder for coarse Coulomb transfers and fine optical cells.

    Fine pair indices store sqrt(w) times the excitation amplitude, with
    weights normalized separately on each parent. Restriction is projection
    into the *whole* retained parent bundle, including the v-v and c-c
    blocks. Its adjoint prolongs the potential. The Coulomb symbol is
    still averaged on the parent mesh. No pointwise division by the
    small gap substitutes for integrating a cell.
    """
    labels: np.ndarray
    original: int
    occupied: int
    bands: int
    patches: tuple
    energy: np.ndarray
    dipole: np.ndarray
    weights: np.ndarray
    gap: float
    direct: float

    @staticmethod
    def indicators(e,k,n,dipole,pose):
        periodic=pose[-3:,0].astype(bool)
        if not periodic.any():
            return np.zeros(len(e)),None
        shape=tuple(len(np.unique(np.rint((t-t[0])*1.e8)%1.e8)) for t in k[:,periodic].T)
        if math.prod(shape)!=len(e):
            raise ValueError("Subcell quadrature requires the full reciprocal mesh")
        faces=_orbital_cell_faces(pose[-3:,1:][periodic],shape)
        vertices=np.unique(faces.reshape(-1,3),axis=0)
        return _orbital_mixing(vertices,dipole),faces

    @classmethod
    def build(cls,e,k,n,dipole,pose,velocity,order,info):
        if (not isinstance(order,(tuple,list)) or len(order)!=2
                or any(not isinstance(x,(int,np.integer)) or x<2 for x in order)):
            raise ValueError("Expected radial and angular Gauss orders >= 2")
        score,faces=cls.indicators(e,k,n,dipole,pose)
        # The linearized change of the occupied projector has exceeded
        # the largest possible distance between two exact projectors.
        # Perturbative point sampling cannot be justified in these cells.
        hot=np.flatnonzero(score>=1.-1.e-10)
        if info is not None:
            info.update(cell_max_mixing=float(score.max()),cell_indices=hot.tolist(),
                        cell_order=list(map(int,order)),cell_nodes=len(e))
        if not len(hot):
            return None
        velocity=np.asarray(velocity,np.complex128)
        N,b=e.shape
        if velocity.shape!=(N,b,b,3):
            raise ValueError("Supply all Hermitian velocity blocks in eV A [k,band,band,3]")
        keep=np.flatnonzero(score<1.-1.e-10)
        eps=e[:,None,n:]-e[:,:n,None]
        vb,cb=e[:,n-1].max(),e[:,n].min()
        direct=eps.min()
        source=[dipole[keep]]
        lines=[eps[keep]]
        ws=[np.ones(len(keep))]
        patches=[]
        offset=len(keep)
        for i in hot:
            v=velocity[i]
            if not np.isfinite(v).all() or not np.allclose(v,v.conj().swapaxes(0,1),rtol=2.e-7,atol=2.e-7):
                raise ValueError("Non-Hermitian cell velocity")
            if not np.allclose(dipole[i]*(1.j*eps[i,:,:,None]),v[:n,n:].conj(),rtol=2.e-7,atol=2.e-7):
                raise ValueError("The optical source and velocity must share a Bloch gauge")
            v=.5*(v+v.conj().swapaxes(0,1))
            dq,w=_orbital_cell_quadrature(faces,float(score[i]),order)
            # H and dH/dk share this local Taylor chart. Parent orbitals
            # and W use the gauge at k_i, not an untranslated site phase
            # evaluated at a different k point.
            H=np.diag(e[i])+(dq@v.reshape(-1,3).T).reshape(-1,b,b)
            levels,U=np.linalg.eigh(H)
            t=levels[:,None,n:]-levels[:,:n,None]
            vb=max(vb,levels[:,n-1].max())
            cb=min(cb,levels[:,n].min())
            direct=min(direct,t.min())
            if cb-vb<=_IPA_DEG_EV:
                raise ValueError("Subcell band crossing. Supply a converged gapped spinor grid or a carrier model")
            V=v.transpose(2,0,1)
            u=U[:,:,:n].conj()
            c=U[:,:,n:]
            cv=((c.conj().transpose(0,2,1)[:,None]@V)@u.conj()[:,None]).transpose(0,3,2,1)
            lines.append(t)
            source.append(cv/(1.j*t[...,None]))
            ws.append(w)
            patches.append((i,slice(offset,offset+len(w)),u,c,np.sqrt(w)[:,None,None]))
            offset+=len(w)
        if info is not None:
            info['cell_nodes']=offset
        return cls(keep,N,n,b,tuple(patches),np.concatenate(lines),np.concatenate(source),
                   np.concatenate(ws),float(cb-vb),float(direct))

    def restrict(self,f):
        n,b=self.occupied,self.bands
        f=np.asarray(f).reshape(len(self.weights),n,b-n)
        y=np.zeros((self.original,b,b),np.complex128)
        y[self.labels,:n,n:]=f[:len(self.labels)]
        for i,s,u,c,r in self.patches:
            # One tall contraction. Never form an N_child x b^4 matrix.
            if n<=b-n:
                z=((r*f[s])@c.transpose(0,2,1)).reshape(-1,b)
                y[i]=u.transpose(0,2,1).reshape(-1,b).T@z
            else:
                z=(u@(r*f[s])).transpose(0,2,1).reshape(-1,b)
                y[i]=z.T@c.transpose(0,2,1).reshape(-1,b)
        return y

    def prolong(self,y):
        n,b=self.occupied,self.bands
        f=np.empty((len(self.weights),n,b-n),np.complex128)
        f[:len(self.labels)]=y[self.labels,:n,n:]
        for i,s,u,c,r in self.patches:
            left=u.conj().transpose(0,2,1)
            f[s]=r*((left@y[i])@c.conj() if n<=b-n else left@(y[i]@c.conj()))
        return f.reshape(-1)


def _orbital_direct(W, coefficients, sites, n, rtol=0., *, cells=None, addresses=None):
    """P^dag W P without an (n_k n_v n_c)^2 matrix. Rows of the orthonormal
    coefficients are ket components in a common atom-centred lattice basis.
    P acts on the excitation amplitude, with a hole on the left and an
    electron on the right. The complex conjugations are essential for SOC.
    """
    from scipy import fft
    C=np.asarray(coefficients,dtype=np.complex128)
    a=np.asarray(sites)
    if (C.ndim!=3 or C.shape[0]!=math.prod(W.shape[:-2]) or not np.isfinite(C).all()
            or not 0<n<C.shape[1] or a.shape!=(C.shape[2],) or a.dtype.kind not in "iu"
            or not np.array_equal(np.unique(a),np.arange(W.shape[-1])) or not 0.<=rtol<1.):
        raise ValueError("Invalid orbital assignment or occupancy")
    adj=lambda x: x.conj().swapaxes(-1,-2)
    if np.max(abs(C@adj(C)-np.eye(C.shape[1])))>2.e-6:
        raise ValueError("Orbital rows must be orthonormal. Apply the overlap metric first.")
    def compact(x):
        if not rtol:
            return x,a
        # One SVD per atom, over ALL k and ALL states in the manifold.
        # No k-dependent choice of local gauge. Restore the identity overlap.
        blocks=[]
        owner=[]
        for j in range(W.shape[-1]):
            f=x[...,a==j]
            u,s,_=np.linalg.svd(f.reshape(-1,f.shape[-1]),full_matrices=False)
            m=np.count_nonzero(s>rtol*s[0])
            if m:
                blocks.append((u[:,:m]*s[:m]).reshape(*x.shape[:2],m))
                owner.extend([j]*m)
        if not blocks:
            raise ValueError("Empty orbital subspace")
        y=np.concatenate(blocks,axis=-1)
        d,U=np.linalg.eigh(y@adj(y))
        if np.min(d)<.5:
            raise ValueError("Excessive discarded orbital weight. Reduce rtol.")
        return (U/np.sqrt(d)[:,None,:])@(adj(U)@y),np.asarray(owner)
    if cells is None:
        v,hole=compact(C[:,:n])
        c,electron=compact(C[:,n:])
    else:
        if addresses is None or not np.array_equal(np.sort(addresses),np.arange(len(C))):
            raise ValueError("Invalid parent order on FFT mesh")
        inverse=np.argsort(addresses)
        v,hole=compact(C)
        c,electron=v,hole
    G=W.swapaxes(-2,-1)[...,hole[:,None],electron[None,:]]
    T=np.complex128
    v,c=(np.ascontiguousarray(m,dtype=T) for m in (v,c))
    left,right=(np.ascontiguousarray(adj(m)) for m in (v,c))
    G=np.ascontiguousarray(G,dtype=v.real.dtype)
    axes=tuple(range(W.ndim-2))
    def direct(f):
        f=(np.asarray(f,dtype=T).reshape(len(v),v.shape[1],c.shape[1])
           if cells is None else cells.restrict(f)[addresses])
        y=(left@(f@c) if v.shape[-1]>c.shape[-1] else (left@f)@c).reshape(G.shape)
        if axes:
            y=fft.fftn(y,axes=axes,overwrite_x=True)
        y*=G
        if axes:
            y=fft.ifftn(y,axes=axes,overwrite_x=True)
        y=y.reshape(len(v),len(hole),len(electron))
        z=(v@y)@right if v.shape[1]<=c.shape[1] else v@(y@right)
        return z.reshape(-1) if cells is None else cells.prolong(z[inverse])
    return direct


def _open_multipole_metric(pose,sigma,*,local=False):
    """Coulomb metric of finite-width, neutral open-boundary transition charges.

    At G_parallel=0 integrate 4*pi exp(-sigma^2 q^2)/q^2 over the
    m=3-rank continuous directions with measure dq/(2*pi)^m/M.
    Site monopoles resolve thickness. The *remainder* of the exact
    dipole is uniform in the archived scalar-width model. Subtracting
    the constant monopole Green function before projection removes
    the unphysical divergent self offset for m<=2. No vacuum size.
    """
    from scipy import special
    r=pose[:-3,1:]
    n=len(r)
    B=pose[-3:,1:][pose[-3:,0].astype(bool)]
    m=3-len(B)
    if np.ndim(sigma):
        sigma=np.sqrt(.5*(sigma[:,None]**2+sigma[None,:]**2))
    if not m:
        return np.zeros((n+3,n+3))
    O=np.eye(3)-np.linalg.pinv(B)@B
    O=.5*(O+O.T)
    M=math.sqrt(np.linalg.det(B@B.T)) if m<3 else 1.
    r=(r-r.mean(0))@O
    x=r[:,None]-r[None,:]
    u=(x*x).sum(-1)/(4.*sigma**2)
    h=m*.5
    amp=(4.*np.pi)**(1.-h)*sigma**(2-m)/M
    if m==1:
        v=-2.*(np.expm1(-u)+np.sqrt(np.pi*u)*special.erf(np.sqrt(u)))
    elif m==2:
        # -Ein(u), continued through coincident sites and self terms.
        z=np.maximum(u,.05)
        v=np.where(u<.05,-u*(1.-u*(.25-u*(1./18-u*(1./96.-u*(1./600.-u*(1./4320.-u/35280.)))))),
                   -(np.euler_gamma+np.log(z)+special.exp1(z)))
    else:
        # erf(sqrt(u))/sqrt(u), with the self constant removed.
        v=np.where(u<1.e-4,-u*(2./3.-u*(.2-u*(1./21.-u/108.))),2.*(special.hyp1f1(.5,1.5,-u)-1.))
    if np.ndim(sigma):
        # A single subtraction is allowed in the neutral subspace.
        # Pair-dependent constants would instead alter the interaction.
        p=2-m
        ratio=sigma.max()/sigma
        v+=2.*(np.expm1(p*np.log(ratio))/p if p else np.log(ratio))
    def grad(j):
        c=h+j-1.
        return amp/(2.*sigma**2)**j*special.hyp1f1(c,c+1.,-u)/c
    g=grad(1)
    if local:
        return amp*v,g[...,None]*x,g[...,None,None]*O-grad(2)[...,None,None]*x[...,None]*x[...,None,:]
    C=np.mean(g[...,None]*x,axis=1)
    D=np.mean(g)*O-np.einsum("ij,ijk,ijl->kl",grad(2),x,x)/(n*n)
    a=np.block([[amp*v,C],[C.T,D]])
    U=np.block([[np.eye(n)-np.full((n,n),1./n),np.zeros((n,3))],[-r.T,O]])
    a=U.T@a@U
    return (a+a.T)/2


def _crystal_multipole_metric(pose, sigma, *, separation=None, localized=False):
    """Bare microscopic exchange of neutral Gaussian transition densities.

    Represent each on-site transition by a monopole. Carry the unresolved
    open-direction dipole on the same normalized clouds. Periodic positions
    enter through lattice phases. Optionally use supplied intra-atomic
    dipole matrix elements in all Cartesian directions.
    The G_parallel=0 volume head is excluded from transverse bulk optics.
    In a wire or sheet keep its finite open-direction field. This is a
    *projected* local-field kernel, not a reconstruction of unresolved
    intra-atomic charge form factors from optical matrix elements.

    The Ewald scale only partitions the heat-kernel integral. All axes use
    the measured periodic lattice, independently of vacuum or axis order.
    Compilation takes place once in the frozen electronic frame. Only the
    resulting Hermitian spectral measure is needed by the two AD backends.
    """
    from scipy import special
    x=pose[:-3,1:]
    n=len(x)
    axes=pose[-3:,1:][pose[-3:,0].astype(bool)]
    d=len(axes)
    if not np.isfinite(sigma).all() or np.any(np.asarray(sigma)<=0.):
        raise ValueError("Transition charges require a positive finite radius")
    if not d and not localized:
        return _open_multipole_metric(pose,sigma)
    gram=axes@axes.T
    M=math.sqrt(np.linalg.det(gram)) if d else 1.
    dual=np.linalg.solve(gram,axes) if d else axes
    perp=np.eye(3)-dual.T@axes if d<3 else np.zeros((3,3))
    perp=.5*(perp+perp.T)
    r=(x-x.mean(0))@perp
    rho=r[:,None]-r[None,:]
    frac=(x[:,None]-x[None,:])@dual.T
    frac-=np.rint(frac)
    # A smooth cloud of width L/(2 sqrt(pi)) balances direct and reciprocal
    # work. Retain the original width if it is already larger.
    smax=float(np.max(sigma))
    split=max(smax,M**(1./max(d,1))/math.sqrt(4.*math.pi)) if separation is None else separation
    if not d:split=smax
    if not np.isfinite(split) or split<smax:
        raise ValueError("The Ewald width cannot be smaller than the physical width")
    V=np.zeros((n,n))
    C=np.zeros((n,n,3))
    D=np.zeros((n,n,3,3))
    eye=np.eye(3)
    def add(t,x,o,*,harmonic=None):
        # L=(F,-grad F,-Hessian F) for a charge/dipole basis. Retain
        # both derivatives of the longitudinal phase for local moments.
        f,g,h=t
        nonlocal V,C,D
        V+=f
        C+=g[...,None]*x
        D+=g[...,None,None]*o-h[...,None,None]*x[...,None]*x[...,None,:]
        if harmonic is not None:
            k,s,a,b=harmonic
            C+=(a*s)[...,None]*k
            D+=f[...,None,None]*np.outer(k,k)
            mix=x[...,None]*k[None,None,None,:]
            D-=(b*s)[...,None,None]*(mix+mix.swapaxes(-2,-1))
    limit=46.
    if split>np.min(sigma):
        profile=np.sqrt(.5*(sigma[:,None]**2+sigma[None,:]**2)) if np.ndim(sigma) else None
        # Integral from sigma^2 to split^2 in direct space, including
        # self images. Its j-th radial derivative carries (2t)^(-j).
        radius=2.*split*math.sqrt(limit)
        extent=np.floor(radius*np.linalg.norm(dual,axis=1)+.5).astype(int)
        for shift in itertools.product(*(range(-k,k+1) for k in extent)):
            z=(frac+shift)@axes+rho
            r2=(z*z).sum(-1)
            inside=r2<=radius*radius
            if not np.any(inside):
                continue
            u=.25*r2[inside]
            radial=np.zeros((3,n,n))
            for j in range(3):
                c=.5+j
                def integral(a):
                    return special.hyp1f1(c,c+1.,-u/(a*a))/(math.sqrt(4.*math.pi)*2.**j*c*a**(1+2*j))
                physical=sigma if profile is None else profile[inside]
                radial[j,inside]=integral(physical)-integral(split)
            add(radial,z,eye)
    # Continuous momenta have already been integrated. For G != 0
    # the remaining potential is
    # 4pi/M int_split^2^infty exp(-G^2 t - rho^2/4t)/(4pi t)^(m/2) dt.
    radius=math.sqrt(limit)/split
    extent=np.floor(radius*np.linalg.norm(axes,axis=1)/(2.*np.pi)).astype(int)
    h=1.5-.5*d
    m2=(rho*rho).sum(-1).ravel()
    for mode in itertools.product(*(range(-k,k+1) for k in extent)):
        if next((k for k in mode if k),0)<=0:
            continue
        k=(2.*np.pi)*(np.asarray(mode)@dual)
        g2=k@k
        if g2>radius*radius:
            continue
        phase=2.*np.pi*(frac@mode)
        sn=(8.*np.pi/M)*np.sin(phase)
        cs=(8.*np.pi/M)*np.cos(phase)
        if d==3:
            z=math.exp(-g2*split**2)/g2
            V+=z*cs
            C+=(z*sn)[...,None]*k
            D+=(z*cs)[...,None,None]*np.outer(k,k)
            continue
        # Logarithmic panels protect the small longitudinal wavevector
        # limit of a long wire. Bound work space independently of n^2.
        right=math.log1p(limit/(g2*split**2))
        panels=max(1,math.ceil(right/2.))
        span=right/panels
        t=(split*split)*np.exp((np.arange(panels)[:,None]+_open_gl_u)*span)
        w=t*(_open_gl_w*span)*np.exp(-g2*t)/(4.*np.pi*t)**h
        f=.5/t.ravel()
        coeff=np.stack([w.ravel(),w.ravel()*f,w.ravel()*f*f])
        radial=np.zeros((3,n,n))
        for lo in range(0,len(m2),1024):
            sl=slice(lo,lo+1024)
            v=coeff@np.exp(-.5*f[:,None]*m2[None,sl])
            radial.reshape(3,-1)[:,sl]=v
        add(radial*cs,rho,perp,harmonic=(k,sn,radial[0],radial[1]))
    if d<3:
        a,b,c=_open_multipole_metric(pose,split,local=True)
        V+=a
        C+=b
        D+=c
    return _neutral_multipole_metric(V,C,D,r,perp,localized)


def _neutral_multipole_metric(V,C,D,r,perp,localized):
    n=len(r)
    # Neutral transition amplitudes and the exact open-space dipole
    # are constraints, not additional trial charges. P and L operate on
    # DIFFERENT spaces (site scalars and Cartesian vectors).
    P=np.eye(n)-np.full((n,n),1./n)
    L=np.tile(perp,(n,1))/n
    if not localized:
        # Only the uniform open-direction dipole remainder survives.
        C=C.mean(1)@perp
        D=perp@D.mean((0,1))@perp
        U=np.block([[P,np.zeros((n,3))],[-r.T,perp]])
    else:
        # rho_i(q) ~ Q_i - i q.p_i. Redistribute the deficit in the
        # OPEN dipole after resolving all supplied on-site moments.
        C=C.reshape(n,-1)
        D=D.transpose(0,2,1,3).reshape(3*n,3*n)
        U=np.block([[P,np.zeros((n,3*n+3))],
                    [-L@r.T,np.eye(3*n)-np.tile(L,(1,n)),L]])
    Z=np.block([[V,C],[C.T,D]])
    Z=U.T@Z@U
    return .5*(Z+Z.T)


def _transition_exchange(C,sites,n,dipoles,pose,widths,weight,cells,crystal,position):
    """Hermitian bare vertex with the same site radii as the screened kernel.

    Keep the resolved monopole and on-site dipole of each transition.
    Partition only the missing open-space dipole, using the anticommutator
    with the orthogonal site projector on the two band spaces. The sum
    equals the required dipole. A transition confined to one fragment
    cannot polarize a disconnected spectator through the partition.
    """
    count=len(pose)-3
    xyz=pose[:-3,1:]
    axes=pose[-3:,1:][pose[-3:,0].astype(bool)]
    O=np.eye(3)-np.linalg.pinv(axes)@axes if len(axes)<3 else np.zeros((3,3))
    O=.5*(O+O.T)
    r=(xyz-xyz.mean(0))@O
    if crystal:
        z=_crystal_multipole_metric(pose,widths,localized=True)
    else:
        V,G,H=_open_multipole_metric(pose,widths,local=True)
        z=_neutral_multipole_metric(V,G,H,r,O,True)
    w,u=np.linalg.eigh(z)
    if not np.isfinite(w).all() or w[0]<-3.e-11*max(w[-1],1.e-30):
        raise ArithmeticError("Indefinite Coulomb metric of orbital transition densities")
    keep=w>1.e-15*w[-1]
    Q=u[:,keep]*np.sqrt(w[keep]*weight)
    B=np.empty((dipoles[...,0].size,int(keep.sum())),complex)
    rc=Q[count:-3].reshape(count,3,-1)
    vsize=dipoles.shape[1]*dipoles.shape[2]
    owners=[np.flatnonzero(np.asarray(sites)==j) for j in range(count)]
    for sl,V,U in _orbital_rows(C,n,cells):
        q=dipoles[sl]
        M=q.reshape(-1,3)
        rest=M@O
        out=B[sl.start*vsize:sl.stop*vsize]
        out[:]=M@Q[-3:]
        weights=None if cells is None else np.sqrt(cells.weights[sl])[:,None,None]
        for i,j in enumerate(owners):
            left=V[...,j]
            right=U[...,j].conj().swapaxes(-1,-2)
            if weights is not None:
                left=weights*left
            charge=(left@right).reshape(-1,1)
            rest-=charge*r[i]
            out+=charge*Q[i]
            if position is not None:
                local=np.stack([((left@a.T)@right).reshape(-1) for a in position[i]],-1)
                rest-=local@O
                out+=local@rc[i]
        if len(axes)<3:
            pair=rest.reshape(q.shape).transpose(0,3,1,2)
            for i,j in enumerate(owners):
                v,c=V[...,j],U[...,j]
                h=v@v.conj().swapaxes(-1,-2)
                e=c@c.conj().swapaxes(-1,-2)
                local=h[:,None]@pair+pair@e[:,None]
                out+=.5*(local.transpose(0,2,3,1).reshape(-1,3)@rc[i])
    return B


def _open_exchange_action(direct,C,sites,n,dipoles,pose,susceptibility,weight,*,cells=None,
                          crystal=False,position=None,widths=None):
    """Return W - B B^dagger. T - W + B B^dagger is Hermitian.

    Inputs are orthonormal ket rows in the direct-kernel lattice gauge.
    The low-rank vertex has at most 4 N_site + 3 columns.
    """
    if not crystal and np.all(pose[-3:,0]):
        return direct   # no macroscopic longitudinal head in transverse bulk optics
    if widths is not None:
        B=_transition_exchange(C,sites,n,dipoles,pose,widths,weight,cells,crystal,position)
        BT=np.ascontiguousarray(B.conj().T)
        return lambda x: direct(x)-B@(BT@x)
    count=len(pose)-3
    sigma=(np.trace(susceptibility)/(3.*count))**(1./3.)/math.sqrt(5.)
    z=(_crystal_multipole_metric(pose,sigma,localized=position is not None)
       if crystal else _open_multipole_metric(pose,sigma))
    w,u=np.linalg.eigh(z)
    if not np.isfinite(w).all() or w[0]<-3.e-11*max(w[-1],1.e-30):
        raise ArithmeticError("Non-passive open-boundary Coulomb metric")
    keep=w>1.e-15*w[-1]
    if not keep.any():
        return direct
    Q=u[:,keep]*np.sqrt(w[keep]*weight)
    v=dipoles.reshape(-1,3)
    B=v@Q[-3:]
    def transition(a,b):
        ket=b.conj().transpose(0,2,1)
        if cells is None:
            return (a[:,:n]@ket[:,:,n:]).reshape(-1)
        return cells.prolong(a@ket)
    for i in range(count):
        r=C[...,np.asarray(sites)==i]
        B+=transition(r,r)[:,None]*Q[i]
        if position is not None:
            # Site kets are rows. <c|X|v> uses X^T, not X^dagger.
            for j,X in enumerate(position[i]):
                B+=transition(r@X.T,r)[:,None]*Q[count+3*i+j]
    B=np.ascontiguousarray(B)
    BT=np.ascontiguousarray(B.conj().T)
    return lambda x: direct(x)-B@(BT@x)


class _OpticalResolventMonitor:
    """Forward block elimination at complex photon energies.

    With T_m the real block Jacobi compression, F=(A-zI)^-1 and X=V1 R,
    J=B_m [ (T_m-zI)^-1 ]_(m,1) R is the coefficient of the residual.
    The T_m response has the error J^T V_(m+1)^T F V_(m+1) J in exact
    arithmetic. Norm <= ||J||_F^2 / Im z for a Hermitian source. A finite-precision
    estimate applies to the requested broadened response only.
    """
    def __init__(self,z,R):
        self.z=z
        R=R/np.max(np.abs(R))  # only an error ratio is reported
        self.J=np.broadcast_to(R[None],(len(self.z),*R.shape)).astype(complex)
        self.M=None
        self.response=np.zeros((len(self.z),R.shape[1],R.shape[1]),complex)
        self.errors=np.full(len(self.z),np.inf)
        self.relative=np.inf
    def advance(self,A,B):
        u=A[None]-self.z[:,None,None]*np.eye(len(A))
        if self.M is not None:u-=self.M
        v=np.broadcast_to(B.T,(len(u),*B.T.shape))
        Y=np.linalg.solve(u,np.concatenate([self.J,v],axis=-1))
        G=Y[:,:,:self.J.shape[2]]
        self.M=B@Y[:,:,self.J.shape[2]:]
        self.response+=self.J.transpose(0,2,1)@G
        self.J=-B@G
        self.errors=np.sum(abs(self.J)**2,axis=(1,2))/self.z.imag
        estimate=np.linalg.norm(self.errors)
        norm=np.linalg.norm(self.response)
        self.relative=estimate/(norm-estimate) if estimate<norm else np.inf


def _orbital_probes(probe,rtol):
    if probe is None:
        return None
    z=np.array(probe,dtype=np.complex128,copy=True).reshape(-1)
    if (not len(z) or np.any(z.imag<=0.) or not np.isfinite(z).all()
            or not 0.<rtol<1.):
        raise ValueError("Use photon energies + i linewidth in eV and a relative tolerance in (0, 1)")
    return z


def _real_dipole_dyad(x):
    """Re(x x*) as a symmetric Gram matrix, independent of buffer alignment.

    The native complex ufunc can round differently in a vectorized loop
    and its tail. Keep both real outer products in the same order for
    every component, including serialized electronic fingerprints.
    """
    r,i=x.real,x.imag
    return r[..., :,None]*r[...,None,:]+i[..., :,None]*i[...,None,:]


def _orbital_krylov(t,X,direct,nsteps,*,probe=None,probe_rtol=1.e-4,info=None,embedded=True):
    """Real block Gauss quadrature of the time-reversal even resolvent.

    H = T - P^dag W P. Realification takes the reciprocal tensor part
    without choosing phases for degenerate states. A block tridiagonal
    projection yields common real poles and positive dyads, even if the
    optical source has deficient rank. Storage is linear in the number
    of transitions, plus the small projected problem.
    """
    from scipy import linalg
    probe=_orbital_probes(probe,probe_rtol)
    if (not isinstance(nsteps,(int,np.integer)) or nsteps<1 or len(t)<1 or X.shape!=(len(t),3)
            or not np.isfinite(X).all() or not np.isfinite(t).all()):
        raise ValueError("Need a positive number of iterations and finite three-axis sources")
    def report(method,k,r):
        if info is not None:
            info.update(method=method,steps=k,probe_points=0 if probe is None else len(probe),
                        estimated_relative_error=r,finite_width_only=True)
    if not np.any(X):
        # The cyclic space is empty. Preserve exact zero intensity and do
        # not assign an artificial bright eigenvector or an excitonic shift.
        q=(np.empty(0),np.empty((0,3)))
        report("dark",0,0.)
        return q,q,0
    if len(t)<=96:
        # Resolve the null space exactly for small frames. Subspace
        # truncation would otherwise lose the first entirely dark state.
        h=np.diag(t)-np.column_stack([direct(y) for y in np.eye(len(t))])
        if not np.allclose(h,h.T.conj(),rtol=1.e-11,atol=1.e-11):
            raise ArithmeticError("Non-reciprocal direct interaction")
        e,u=np.linalg.eigh(.5*(h+h.conj().T))
        q=(e,u.conj().T@X)
        report("dense",1,0.)
        return q,q,1
    # Thin polar/SVD factorization in the real scalar product.
    def qr(x,initial=False):
        u,s,w=np.linalg.svd(np.vstack([x.real,x.imag]),full_matrices=False)
        r=np.count_nonzero(s>max(0. if initial else 1.e-14,s[0]*1.e-13))
        return u[:len(x),:r]+1.j*u[len(x):,:r],s[:r,None]*w[:r]
    # The initial QR is homogeneous in the source. An absolute breakdown
    # tolerance on the first block would silently discard weak transitions.
    v,R=qr(X,initial=True)
    if not len(R):raise ArithmeticError("Nonzero dipoles lost in the initial factorization")
    monitor=None if probe is None else _OpticalResolventMonitor(probe,R)
    estimate=None
    Q=[]
    lower=[]
    prev=None
    for _ in range(nsteps):
        z=t[:,None]*v
        for j in range(v.shape[1]):
            z[:,j]-=direct(v[:,j])
        if prev is not None:
            z-=prev@lower[-1].T
        B=(v.conj().T@z).real
        A=.5*(B+B.T)
        Q.append(A)
        z-=v@A
        if prev is not None:
            z-=prev@(prev.conj().T@z).real
        z-=v@(v.conj().T@z).real
        prev=v
        v,L=qr(z)
        if not len(L):
            estimate=0.
            break
        lower.append(L)
        if monitor is not None:
            monitor.advance(A,L)
            estimate=monitor.relative
            if estimate<=probe_rtol:
                break
    report("block_lanczos",len(Q),estimate)
    if monitor is not None and not estimate<=probe_rtol:
        raise ArithmeticError(f"Pair response unresolved after {len(Q)} steps "
                              f"(estimated relative error {estimate:.6g}, requested {probe_rtol:.6g})")
    def solve(size):
        m=sum(map(len,Q[:size]))
        x=np.zeros((min(6,m),m))
        offset=0
        for j,A in enumerate(Q[:size]):
            for col in range(len(A)):
                x[:len(A)-col,offset+col]=A[col:,col]
                if j+1<size:
                    x[len(A)-col:len(A)-col+len(lower[j]),offset+col]=lower[j][:,col]
            offset+=len(A)
        e,U=linalg.eig_banded(x,lower=True,overwrite_a_band=True)
        return e,U[:len(R)].T@R
    result=solve(len(Q))
    return result,solve(max(1,3*len(Q)//4)) if embedded else result,len(Q)
