

class _FermiMoments:
    """Reciprocal, finite-temperature length gauge. Offline k quadrature.

    Write R(z)=(z-ad_H)^(-1). Integrating the outer derivative of
    Tr V_i R(2z) D_a R(z) D_b f by parts puts D_a on R(-2z) V_i.
    Time reversal pairs the *vertices* only. With t=E_m-E_n, u=E_m-E_l,
    F(s)=1/(s²-z²), and brackets denoting divided differences, the two
    real terms per ordered tuple before spin, charge and unit conversion are
        + f[m,n] Im(V_b,mn W_ai,nm)           F[t/2,t]     /4
        - f[m,n] Im(V_b,mn V_a,nl V_i,lm)    F[t/2,t,u/2] /4.
    W_ai is D_a V_i. Keep the symmetrized input-field indices (a,b).
    No 1/z^3 term, eigenvector derivative or artificially split eigenspace.
    Local Taylor moments integrate clustered nodes with their confluent
    limits. They represent the retarded function, never a sampled spectrum.
    """


    def __init__(self,eta,*,dipole=False):
        self.dipole=dipole
        self.degree=26
        self.rad=eta*.20
        self.threshold=eta*.05
        # Allocate spectral bins on demand. The workspace depends on
        # sampled energies rather than the full vacuum-band energy span.
        self.pages={}
    @staticmethod
    def symm(x):
        y=x+x.swapaxes(-2,-1)
        return .5*y.reshape(-1,3,9)[:,:,_IPA_DYADS].reshape(-1,18)
    def fold(self,x):
        k=np.rint(x/(2*self.rad)).astype(np.int64)
        sense=np.where(k<0,-1.,1.)
        return abs(k),sense
    def put(self,k,mat,c):
        # mat shape (P, T), c shape (T, 18)
        if not len(k):return
        n=len(k);p=self.degree
        from scipy.sparse import csr_matrix
        idx,sel=np.unique(k,return_inverse=True);sel=sel.ravel()
        tab=(sel[:,None]*p+np.arange(p)[None,:]).astype(np.int32).ravel()
        gather=csr_matrix((mat.T.copy(order='C').ravel(),tab,np.arange(n+1,dtype=np.int32)*p),shape=(n,p*len(idx)))
        values=(gather.T@c).reshape(-1,p,18)
        pages,lo=np.unique(idx//512,return_index=True)
        for i,key in enumerate(pages):
            sl=slice(lo[i],lo[i+1] if i+1<len(lo) else None)
            if key not in self.pages:self.pages[key]=np.zeros((512,p,18))
            self.pages[key][idx[sl]%512]+=values[sl]
    def add(self,x,c):
        x=x.ravel()
        if not len(x):return
        c=c.reshape(len(x),-1)
        for j in range(0,len(x),16384):
            y=abs(x[j:j+16384])
            k=np.rint(y/(2*self.rad)).astype(np.int64)
            a=(y-(k*(2.*self.rad)))/self.rad
            mat=np.empty((self.degree,len(k)),float)
            mat[0]=1.
            np.multiply.accumulate(np.broadcast_to(a,(self.degree-1,len(y))),axis=0,out=mat[1:])
            self.put(k,mat,c[j:j+len(y)])
    def deriv(self,x,c):
        x=x.ravel()
        k,_=self.fold(x)
        s=np.where(x<0.,-1.,1.)
        a=(abs(x)-(k*(2.*self.rad)))/self.rad
        d=np.empty((self.degree,len(k)),float)
        d[0]=0.
        d[1]=s/self.rad
        np.multiply.accumulate(np.broadcast_to(a,d[2:].shape),axis=0,out=d[2:])
        d[2:]*=np.arange(2,self.degree)[:,None]*d[1]
        self.put(k,d,c)
    def near(self,x,y,c,z=None):
        # x,y determine the closest pair. Compute exact divided differences
        # of the local polynomial even at coincident nodes.
        if not len(x):return
        if len(x)>16000:
            for i in range(0,len(x),16000):
                part=slice(i,i+16000)
                self.near(x[part],y[part],c[part],None if z is None else z[part])
            return
        mid=.5*(x+y)
        k,s=self.fold(mid)
        inv=s/self.rad
        a=x*inv-(k*(2.*self.rad))/self.rad;b=y*inv-(k*(2.*self.rad))/self.rad
        basis=np.empty((self.degree,len(x)));d=np.empty_like(basis)
        basis[0]=1.
        np.multiply.accumulate(np.broadcast_to(a,basis[1:].shape),axis=0,out=basis[1:])
        d[0]=0.
        for j in range(1,len(d)):d[j]=d[j-1]*b+basis[j-1]
        if z is None:
            self.put(k,d*inv,c)
            return
        hit=abs(z-mid)<=self.threshold
        if hit.any():
            loc=z[hit]*inv[hit]-2.*k[hit]
            q=d[:,hit].copy()
            out=np.zeros_like(q)
            for j in range(2,len(d)):out[j]=out[j-1]*loc+q[j-1]
            self.put(k[hit],out/(self.rad**2),c[hit])
        far=~hit
        if far.any():
            cost=c[far]/((z[far]-x[far])*(z[far]-y[far]))[:,None]
            self.add(z[far],cost)
            self.put(k[far],-(basis[:,far]+d[:,far]*((z[far]-x[far])*inv[far])),cost)
    def collect(self,e,V,W,loewner,weights,curvature=None):
        h=loewner*weights[:,None,None]
        T=e[:,:,None]-e[:,None,:]
        v=np.ascontiguousarray(V.transpose(0,2,3,1),np.complex128)
        n=e.shape[1]
        # Bound the expensive Cartesian triple workspace, independently of the band count.
        step=max(1,940000//(len(e)*n*n))
        for start in range(0,n,step):
            sl=slice(start,start+step)
            self._pivot(v,W,sl,T[:,sl],h[:,sl],curvature)
    def _pivot(self,v,W,sl,T,h,curvature=None):
        x=.5*T;y=T
        vv=v[:,sl]
        cut=self.threshold*2.
        # Ordered triangle m -> n -> l -> m, with h=f[E_m,E_n].
        # For generic triples use the three barycentric coefficients in a
        # single matrix product. Fold l<->n in the third before contracting.
        n=T.shape[-1]
        A=T[:,:,:,None];B=T[:,:,None,:]
        d=A-B;p=A+d
        near=(np.abs(A)<=cut)|(np.abs(d)<=cut)|(np.abs(p)<=cut)
        inv=np.divide(h,T,out=np.zeros_like(T),where=abs(T)>cut)[...,None]
        a=np.divide(inv,d,out=np.zeros_like(d),where=~near)
        b=np.divide(-inv,p,out=np.zeros_like(d),where=~near)
        # Last coefficient is -(a+b); swapping n,l also conjugates the triangle.
        c=(a+b).swapaxes(2,3)
        z=np.stack([a,b,c],3)
        del a,b,c
        r=v[:,None,:,:,:,None]*vv.conj()[:,:,None,:,None,:]
        # k m n l (a i)
        res=(z@r.reshape(*r.shape[:4],9).view(np.float64)).view(np.complex128).reshape(*T.shape,3,3,3)
        # k m n j b a i
        del r,z
        item=(res[...,None,:,:]*vv[:,:,:,None,:,None,None]).imag
        ax=item[:,:,:,0].swapaxes(-1,-3)+item[:,:,:,2]
        by=item[:,:,:,1].swapaxes(-1,-3)
        S=self.symm
        if W is not None:
            # h/4 F[t/2,t] I(V_b,mn W_ai,nm)
            pair=(vv[:,:,:,None,None,:]*W[:,:,:,sl,:].conj().transpose(0,3,4,2,1)[...,None]).imag
            polar=(.5*inv)[...,None,None]*pair
            ax-=polar
            by=by+polar
            # Electric current contains the equal-time contact term in
            # every dimension. With [X_a,X_i]=i F_ai, add -Tr F_ai rho_b.
            # The full F includes the Fermi-surface block, invisible in
            # W_ai-W_ia = i [H,F_ai]. Do not divide through a multiplet.
            if curvature is not None:
                f=curvature[:,:,:,sl,:].conj().transpose(0,3,4,2,1)
                by-=(.5*h)[...,None,None,None]*(vv[:,:,:,None,None,:]*f[...,None]).real
            else:
                # Off-block information only. V vanishes within an
                # isolated molecular multiplet. A projected metal can
                # require the independent curvature to fix this block.
                ratio=np.divide(.5*h,T,out=np.zeros_like(h),where=abs(T)>64.*np.finfo(float).eps)
                by+=ratio[...,None,None,None]*(pair-pair.swapaxes(-3,-2))
            close=(abs(T)<=cut)&(h!=0.)&(T!=0.)
            self.near(x[close],y[close],S(pair[close]*h[close,None,None,None]*.25))
        # Repeated band indices have exact first-derivative forms.
        # l=m is odd under exchange of the two fields. For l=n and
        # m=n, transfer both triangles to the same (m,n) pole.
        diag=np.arange(n)
        ii=diag[sl]
        jj=diag[:len(ii)]
        clear=np.abs(T)>cut
        iv=np.divide(1.,T,out=np.zeros_like(T),where=clear)
        # Im(V_b,mn V_i,nm)
        im=(vv[...,None,:]*vv.conj()[...,None]).imag
        vd=v[:,diag,diag].real
        rep=im[...,None,:]*vd[:,None,:,None,:,None]
        m0=im[...,:,None]*vd[:,sl,None,None,None,:]
        ss=(h*iv*iv)[...,None,None,None]*rep
        f0=(h[:,jj,ii][:,:,None]*iv**2)[...,None,None,None]*m0
        ax+=ss-f0
        by-=ss
        if 0 not in self.pages:self.pages[0]=np.zeros((512,self.degree,18))
        self.pages[0][0,0]+=S(f0.sum((0,1,2)))[0]
        slope=rep*(h*iv*.5)[...,None,None,None]
        self.add(x,S(ax))
        self.deriv(x,S(slope))
        near[:,:,diag,diag]&=~clear
        near[:,jj,ii,:]&=~clear
        near[:,jj,:,ii]=False
        self.add(y,S(by))
        # Strict analytic continuation through one or more repeated arguments.
        g,i,j,l=np.nonzero(near&(h[...,None]!=0.))
        for lo in range(0,len(g),24000):
            o=slice(lo,lo+24000)
            K,M,N,L=(u[o]for u in (g,i,j,l))
            val=(vv[K,M,L,:,None,None].conj()*vv[K,M,N,None,:,None]*v[K,N,L,None,None,:]).imag
            amp=S(val)*(-.25*h[K,M,N,None])
            f=np.stack([x[K,M,N],y[K,M,N],x[K,M,L]])
            # Pick the closest pair. Handle triples only once.
            j0=np.argmin(abs(f-np.roll(f,1,axis=0)),axis=0);ix=np.arange(len(j0))
            self.near(f[j0,ix],f[j0-1,ix],amp,f[(j0+1)%3,ix])
    def export(self):
        bins=[];rows=[]
        for key in sorted(self.pages):
            tile=self.pages[key]
            use=np.flatnonzero(np.any(tile!=0.,axis=(1,2)))
            bins.append(512*key+use)
            rows.append(tile[use])
        centres=np.concatenate(bins)*(2.*self.rad)
        return centres,np.concatenate(rows)


@dataclass(frozen=True)
class _ThermalSHG:
    energy: np.ndarray
    moments: np.ndarray
    radius: float
    kbt: float
    mu: float
    local: bool

    def verify(self,floor):
        q,c=self.energy,self.moments
        if (q.ndim!=1 or not np.all(np.diff(q)>0.) or np.any(q<0.) or c.shape!=(len(q),26,18)
                or not np.isfinite(q).all() or not np.isfinite(c).all()
                or not 0.<self.radius<=.20*floor*(1.+1.e-12)
                or not 0.<self.kbt<float("inf") or not math.isfinite(self.mu)):
            raise ValueError("Invalid thermal SHG vertex, support, temperature or chemical potential")
        return self

    def digest(self):
        h=hashlib.sha256(b"e3mu-thermal-shg-v1")
        h.update(np.asarray([self.radius,self.kbt,self.mu,self.local],"<f8").tobytes())
        _hash_optical_arrays(h,(self.energy,self.moments))
        return h.hexdigest()

    def write(self,g):
        a=g.create_group("thermal_shg")
        a.attrs.update(schema="e3mu-thermal-shg-v1",radius=self.radius,kbt_ev=self.kbt,
                       mu_ev=self.mu,local=self.local,sha256=self.digest())
        a.create_dataset("centres",data=self.energy)
        a.create_dataset("moments",data=self.moments,compression="gzip",shuffle=True,compression_opts=2)

    @classmethod
    def read(cls,a,floor):
        x=a.attrs
        t=cls(a["centres"][:],a["moments"][:],float(x["radius"]),
              float(x["kbt_ev"]),float(x["mu_ev"]),bool(x["local"])).verify(floor)
        if x.get("schema")!="e3mu-thermal-shg-v1" or x.get("sha256")!=t.digest():
            raise ValueError("Corrupt or stale thermal optical moments")
        return t

    def response(self,w,eta,xp,*,tape=None):
        # The MLX training bridge replays a batch under first-order AD.
        # Store the value and analytic z derivative, never the pole graph.
        live=isinstance(tape,dict) and xp is not torch
        if live:
            if "cold" in tape:
                return _ipa_jet_pullback(tape["cold"],w,eta)
            x0,e0=w,eta
            w,eta=mx.stop_gradient(w),mx.stop_gradient(eta)
        # General native fallback for arbitrary photon coordinates. The
        # standard indexed path evaluates the same function and its VJP.
        if _ipa_ordinate(eta,xp)<self.radius*5.*(1.-1.e-7):
            raise ValueError("Rebuild thermal vertices for this narrower linewidth")
        out=xp.zeros((len(w),18,2),dtype=w.dtype) if xp is not torch else w.new_zeros((len(w),18,2))
        if live:out=mx.stack((out,out),axis=1)
        s=self.radius
        for i in range(0,len(self.energy),4096):
            t=_barray(self.energy[i:i+4096],w,xp)[None,:]
            m=_barray(self.moments[i:i+4096],w,xp)
            values=[]
            step=max(1,(1<<16)//t.shape[1])
            for j in range(0,len(w),step):
                u=w[j:j+step,None]
                x=(t-u)*(t+u)+eta*eta
                y=u*(2.*eta)
                d=1./(x*x+y*y)
                f=_bstack((x*d,y*d),-1,xp)
                fac=-s*f
                a,b=f,xp.zeros_like(f)
                if live:
                    # (t^2-z^2)c_n=-s(2t c_{n-1}+s c_{n-2}).
                    # Differentiate the denominator without dividing by z.
                    dz=_bmul(f,2.*mx.stack((u,mx.zeros_like(u)+eta),axis=-1),mx)
                    da,db=_bmul(dz,a,mx),b
                value=0.
                for n in range(m.shape[1]):
                    vec=mx.stack((a,da),axis=1) if live else a
                    value=value+xp.swapaxes(xp.swapaxes(vec,-2,-1)@m[:,n],-2,-1)
                    if n+1<m.shape[1]:
                        a,b=_bmul(fac,2.*t[...,None]*a+s*b,xp),a
                        if live:
                            da,db=_bmul(dz,a,mx)+_bmul(fac,2.*t[...,None]*da+s*db,mx),da
                            if n%8==7:mx.eval(value,a,b,da,db)
                if xp is not torch:mx.eval(value)
                values.append(value)
            if values:out=out+_bcat(values,0,xp)
        if live:
            mx.eval(out)
            tape["cold"]=out
            return _ipa_jet_pullback(out,x0,e0)
        return out


def _thermal_exterior(q,coeff,r,h,step,size):
    """Retain all high-energy virtual transitions without a dense vacuum grid.

    On every Taylor disk |z| <= B, sources in this tail obey q-r > 2B.
    Expand 1/((q+r*u)^2-z^2) in even powers of z/B, then contract the
    u-moments. At 48 terms the geometric tail of the kernel on |u|<=1
    is <= 4^-48 / (3 B^2). No division by z or subtraction of mirror
    poles. Translate the resulting polynomial to the same retarded disks.
    """
    J=_IPA_JET_SIZE
    R=1.5*h
    B=math.hypot(size*step,R)+R
    degree=coeff.shape[1]
    # Coefficient of u^j in (1+r*u/q)^(-2*m-2).
    c=np.asarray([[math.comb(2*m+j+1,j) for j in range(degree)] for m in range(J)],float)
    parity=np.arange(J)
    far=np.zeros((J,18),float)
    for start in range(0,len(q),512):
        k=slice(start,start+512)
        inv=1./q[k,None]
        shifted=c@(coeff[k]*((-r*inv)**np.arange(degree))[...,None])
        far+=np.einsum('lm,lma->ma',inv**2*((B*inv)**2)**parity,shifted)
    z=(step*np.arange(size+1)+1j*R)/B
    k=2*parity
    # binom(2*m,j) (R/B)^j (z_i/B)^(2*m-j), including j=0 and m=0.
    trans=np.array([[math.comb(t,j) for t in k] for j in parity],float)
    trans*=(R/B)**parity[:,None]
    powers=np.maximum(0,k[None,:]-parity[:,None])
    out=np.empty((len(z),J,18),np.complex128)
    for i in range(0,len(z),256):
        sl=slice(i,i+256)
        ps=np.empty((len(z[sl]),J*2),np.complex128)
        ps[:,0]=1.
        np.multiply.accumulate(np.broadcast_to(z[sl,None],ps[:,1:].shape),axis=1,out=ps[:,1:])
        out[sl]=(ps[:,powers]*trans)@far
    return out


def _thermal_m2l(q,coeff,r,h,limit):
    """Analytic continuation of real spectral moments to retarded Taylor strips.
    Mirror both pole signs before FFT. Divide the *series* of 2 z F by 2 z.
    No labelled frequency samples enter this operation.
    """
    from scipy.fft import fft, rfft, next_fast_len
    step=h*_IPA_JET_STEP
    size=int(math.ceil(limit/step))
    if not (0<h<float("inf") and 0<r<=.20*h*(1.+1.e-7) and 1<=size<=16384):
        raise ValueError("Choose a finite strip consistent with the thermal optical cache")
    R=1.5*h
    split=np.searchsorted(q,2.*(math.hypot(size*step,R)+R)+r,side="right")
    exterior=None
    if split<len(q):
        exterior=_thermal_exterior(q[split:],coeff[split:],r,h,step,size)
        q,coeff=q[:split],coeff[:split]
    if not len(q):
        if exterior is None:return np.zeros((size+1,_IPA_JET_SIZE,18,2))
        return np.stack((exterior.real,exterior.imag),axis=-1)
    J=_IPA_JET_SIZE
    # Bound source radius + bin displacement relative to the nearest
    # admissible target. Use the finer lattice only for the wider sources.
    safe=R-math.hypot(.5*h,.5*step)
    stride=1 if r+.5*step<=.40*safe else 2
    scale=step/stride
    cell=np.rint(q/scale).astype(np.int64)
    u=(cell*scale-q)/R
    last=cell[-1]
    count=next_fast_len(2*(int(last)+stride*size)+1)
    offsets=np.arange(count)
    factor=R/(-scale*np.where(offsets>count//2,offsets-count,offsets)-1j*R)
    out=np.empty((size+1,J,18),np.complex128)
    pmax=J
    indices=np.arange(J)[:,None]+np.arange(pmax)[None,:]
    mult=np.array([[math.comb(j+p,p) for p in range(pmax)]for j in range(J)],float)
    m=coeff.shape[1]
    shift=np.tril(np.array([[math.comb(p,j) if j<=p else 0 for j in range(m)]for p in range(pmax)],float))
    shift*=(-r/R)**np.arange(m)[None,:]
    rows=np.maximum(0,np.arange(pmax)[:,None]-np.arange(m)[None,:])
    def fold():
        # Accumulate at positive real centers. Under reflection the
        # j-th moment changes sign for odd j.
        folded=np.zeros((int(last)+1,pmax,18))
        for pos in range(0,len(q),512):
            sl=slice(pos,pos+512)
            powers=np.empty((len(u[sl]),pmax))
            powers[:,0]=1.
            np.multiply.accumulate(np.broadcast_to(u[sl,None],powers[:,1:].shape),axis=1,out=powers[:,1:])
            y=(powers[:,rows]*shift)@coeff[sl]
            # Sorted centers can share a bin.
            dest,first=np.unique(cell[sl],return_index=True)
            folded[dest]+=np.add.reduceat(y,first,axis=0)
        return folded
    mat=fold()
    # K_n(-d)=(-1)^n conj(K_n(d)). The unused Nyquist lag must
    # obey the same identity. With i^-n on K_n and i^p on source
    # moment p, both Fourier arrays and the contraction are real.
    # Undo the single remaining i^(j+1) after the inverse transform.
    if count%2==0:factor[count//2]=0.
    basis=np.cumprod(np.broadcast_to((-1.j*factor)[:,None],(count,J+pmax-1)),axis=1)/R
    packed=fft(basis,axis=0,overwrite_x=True).real.copy()
    del basis
    phase=np.array([1.,1.j,-1.,-1.j])[np.arange(max(J+1,pmax))%4]
    nc=min(18,max(1,2_000_000//count//pmax))
    for first in range(0,18,nc):
        sl=slice(first,first+nc);width=min(nc,18-first)
        source=np.zeros((count,pmax,width))
        source[:last+1]=mat[:,:,sl]
        if last:source[-last:]+=mat[:0:-1,:,sl]*((-1.)**np.arange(pmax))[None,:,None]
        source[0,::2]*=2.
        source[0,1::2]=0.
        spec=rfft(source,axis=0)
        del source
        amp=np.empty((count,pmax,width))
        amp[:len(spec)]=(phase[None,:pmax,None]*spec).real
        amp[len(spec):]=amp[(count-1)//2:0:-1]*((-1.)**np.arange(pmax))[None,:,None]
        del spec
        dst=np.empty((count,J,width))
        for j in range(0,count,128):
            a=slice(j,j+128)
            dst[a]=(packed[a][:,indices]*mult)@amp[a]
        del amp
        positive=rfft(dst,axis=0)[:stride*size+1:stride]
        out[:,:,sl]=positive.conj()*(phase[None,1:J+1,None]/count)
        del positive
        del dst
    center=step*np.arange(size+1)[:,None]+1j*R
    out[:,0]/=2.*center
    for j in range(1,J):out[:,j]=(.5*out[:,j]-R*out[:,j-1])/center
    if exterior is not None:out+=exterior
    if not np.isfinite(out).all():raise ArithmeticError("Nonfinite thermal optical expansion")
    return np.stack((out.real,out.imag),axis=-1)
