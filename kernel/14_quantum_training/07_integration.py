

@dataclass(frozen=True)
class OpticalMeshAudit:
    """Consecutive non-nested Monkhorst-Pack checks, with no label inputs.

    Check the full *complex tensor* at the requested broadening. The limits
    refer to incoming photons (eV). A result applies to that linewidth and
    window only. Repeat for narrower lines or a different Hamiltonian.
    This is a posteriori evidence, not an error bound on an unknown spectrum.
    The material, spatial dimension and sample index never set a tolerance.
    max_points counts full-zone k points per mesh before symmetry reduction.
    """
    linear_ev: float
    shg_ev: float
    rtol: float = .025
    max_points: int = 32768

    def __post_init__(self):
        if (not all(math.isfinite(x) and x>=0. for x in (self.linear_ev,self.shg_ev))
                or not 0. < self.rtol < 1. or isinstance(self.max_points,bool)
                or not isinstance(self.max_points,(int,np.integer)) or self.max_points<1):
            raise ValueError("Check the optical windows, relative tolerance and k-point budget")

    @staticmethod
    def _difference(a,b):
        # Compare both the integrated RMS and the largest pointwise change.
        # Frobenius contractions keep the decision independent of the axes.
        def norms(x):
            row = torch.linalg.vector_norm(x.flatten(1),dim=1)
            return torch.stack((row.norm()/math.sqrt(len(row)),row.max()))
        # Suppress numerical noise of an exactly dark tensor only. This is
        # an absolute roundoff budget in the native extensive units.
        return float((norms(a-b)/torch.maximum(norms(a),norms(b)).clamp_min(1.e-10)).max())

    def _run(self,build,dim,first,eta,index,history):
        def probe(limit):
            length = 1+math.ceil(2.*limit/eta)
            if length > 16385:
                raise ValueError("Choose a narrower probe range or split the resolution study")
            return torch.linspace(0.,limit,length,dtype=torch.float64)
        grids = {"rpa":probe(self.linear_ev),"shg":probe(self.shg_ev)}
        width = torch.tensor(eta,dtype=torch.float64)
        recent,steps = [],[]
        n = int(first) if dim else 1
        while n**dim <= self.max_points:
            table = build(n)
            q = table.response(grids,width,width*0.,_adjoint=False)
            opened = table.gap>_IPA_DEG_EV
            vals = {key:q[key] for key in ("rpa","shg")}
            vals.update(alpha=q["alpha"][None],plasma=q["plasma"][None])
            if not all(torch.isfinite(v).all() for v in vals.values()):
                raise FloatingPointError(f"Nonfinite optical mesh probe on graph {index}, mesh {n}")
            stable = all(was_open==opened for was_open,_ in recent)
            changes = {k:max(self._difference(v,w[k]) for _,w in recent)
                       for k,v in vals.items()} if recent else {}
            done = (dim==0 or (stable and len(recent)==2 and max(changes.values())<=self.rtol))
            steps.append(dict(mesh=n,points=n**dim,isolated=bool(opened),changes=changes))
            if done:
                if history is not None:
                    history.append(dict(index=index,eta_ev=float(eta),fingerprint=table.fingerprint,steps=steps))
                return table
            del table
            recent = recent[-1:]+[(opened,vals)]
            # Alternate half steps and Gamma, avoiding common divisors that
            # alias the same short periodic harmonics at successive orders.
            nxt = n+max(1,2*int(.15*n+.35)+1)
            while math.gcd(n,nxt)!=1:
                nxt += 2
            n = nxt
        raise RuntimeError(f"Optical quadrature unresolved for graph {index} at eta={eta:g} eV, "
                           f"rtol={self.rtol:g} with {self.max_points} points. "
                           f"Next mesh needs {n**dim} points. Last checks {steps[-2:]}")


@torch.no_grad()

def _ipa_star_panels(table,n,eta,linear_ev,shg_ev,budget):
    """Per-star complex amplitudes. Vertices already contain the star mass.

    Contract only after resolving all m=1,2 poles and their negative-frequency
    partners. For SHG the repeated poles must advance even if an intermediate
    order vanishes. The symmetric input pairs carry the Frobenius metric.
    """
    channels=[]
    for linear,limit in ((True,linear_ev),(False,shg_ev)):
        t=table.energy.reshape(n,-1)
        if linear:
            c=table.linear.reshape(1,n,-1,6)
        else:
            t=np.concatenate((t,t*.5),axis=1)
            d=table.nonlinear
            c=d.reshape(len(d),2,n,-1,18).transpose(0,2,1,3,4).reshape(len(d),n,-1,18)
        nf=1+math.ceil(2.*limit/eta)
        z=np.linspace(0.,limit,nf)[:,None]+1.j*eta
        a=np.empty((n,nf,c.shape[-1]),np.complex128)
        chunk=max(1,min(96,budget//(160*nf*t.shape[1])))
        for start in range(0,n,chunk):
            rows=slice(start,start+chunk)
            p=1./(t[rows,None]-z)
            v=1./(t[rows,None]+z)
            x,w=p,v
            y=(x+w)@c[0,rows]
            for s in c[1:]:
                x,w=x*p,w*v
                if np.any(s[rows]):
                    y+=(x+w)@s[rows]
            a[rows]=y
        # sqrt(2) on the two copies of each off-diagonal. Use an
        # orthonormal embedding without materialising the duplicate.
        a.reshape(n,nf,-1,6)[:,:,:,(1,2,4)]*=math.sqrt(2.)
        channels.append(a.view(np.float64).reshape(n,nf,-1))
    return channels


def _ipa_star_moments(pose,mesh,inverse,count,order):
    """Even lattice characters averaged over each verified reciprocal star.

    Optical values alone can agree with a dense mesh while d(chi)/dH is
    badly aliased. A hopping perturbation carries exp(2 pi i k.R); retain
    the low Fourier moments of the response as well as its integral. This
    is an approximation to integration, never a surrogate adjoint.
    """
    p=pose[-3:,0].astype(bool)
    lattice=pose[-3:,1:]
    pts=_ipa_quadrature(tuple(p),mesh)
    mass=count/len(pts)
    # Include both signs and complete equal-length shells. Distinct wave
    # vectors can represent the same character on the sampled torus.
    m=min(mesh,2*max(4,math.ceil((2*order)**(1/int(p.sum()))))+1)
    h=np.indices(tuple(np.where(p,m,1))).reshape(3,-1).T-p*(m//2)
    h=h[np.any(h,axis=1)]
    length=np.linalg.norm(h@lattice,axis=1)
    keep=[]
    end=None
    for i in np.argsort(length,kind="stable"):
        if end is not None and length[i]>end:break
        v=h[i]
        if v[np.flatnonzero(v)[0]]<0:continue
        w=np.bincount(inverse,np.cos((2.*math.pi)*(pts@v)),minlength=len(mass))/count
        a=float(np.linalg.norm(w*np.sqrt(mass)))
        if a<1.e-9:continue
        w/=a
        if keep and np.max(abs(np.asarray(keep)@(mass*w)))>1.-1.e-10:continue
        keep.append(w)
        if len(keep)>=order and end is None:
            end=length[i]*(1.+1.e-9)
    if keep:
        return np.column_stack((np.ones(len(mass)),np.stack(keep,1)/math.sqrt(len(keep))))
    return np.ones((len(mass),1))


def _ipa_positive_measure(panels,mass,waves,limit,tol):
    """Fully corrective minimum-norm simplex rule. Never form the N_k^2 kernel.

    Each point has a feature x_i (complex spectra) times w_i (characters).
    Dot products factor. Only a column per active vertex is needed. Include
    pure lattice moments to limit bias in smooth nonresonant contributions.
    Failure to meet either error check requests the uncompressed rule.
    """
    n=len(mass)
    groups=[]
    for panel in panels:
        target=panel.sum(0)
        groups.append(panel.reshape(n,-1)/max(float(np.linalg.norm(target)),1.e-10))
    x=np.concatenate(groups,axis=1)/mass[:,None]
    if not np.isfinite(x).all():raise FloatingPointError("Nonfinite optical cubature jet")
    x=x[:,np.any(x!=0.,axis=0)]
    x=np.column_stack((x,np.full(n,.5)))
    mean=x.T@(mass[:,None]*waves)
    bias=np.einsum("ij,ij->i",x@mean,waves)
    sq=float(np.sum(mean*mean))
    diag=np.maximum(0.,np.sum(x*x,1)*np.sum(waves*waves,1)-2.*bias+sq)
    cache={}
    def column(i):
        if i not in cache:
            cache[i]=(x@x[i])*(waves@waves[i])-bias-bias[i]+sq
        return cache[i]
    active=[int(np.argmin(diag))]
    z=np.ones(1)
    for _ in range(limit*3):
        ix=np.array(active)
        grad=sum(a*column(j)for j,a in zip(active,z))
        d=max(0.,float(z@grad[ix]))
        if d<=tol*tol or len(ix)==limit:
            # Recheck in the original complex function space. The Gram
            # residual loses digits near zero. Include each peak tensor.
            delta=x[ix].T@(z[:,None]*waves[ix])-mean
            score=float(np.linalg.norm(delta))
            bound=0.
            for panel in panels:
                ref=panel.sum(0)
                est=np.einsum("k,kfc->fc",z/mass[ix],panel[ix])
                for axis in (None,1):
                    def norm(t):
                        return float(np.max(np.linalg.norm(t,axis=axis)))
                    bound=max(bound,norm(ref-est)/max(norm(ref),1.e-10))
            if score<=tol and bound<=tol:return ix,z,score,bound
            if len(ix)==limit:return None
        gain=(d-grad)/np.sqrt(np.maximum(diag+d-2.*grad,1.e-30))
        gain[ix]=-np.inf
        j=int(np.argmax(gain))
        if gain[j]<=0.:return None
        active.append(j)
        z=np.r_[z,0.]
        while True:
            ix=np.array(active)
            G=np.array([column(j)[ix] for j in active])
            G+=np.diag(1.e-14*np.diag(G)+1.e-22)
            try:
                y=np.linalg.solve(G,np.ones(len(active)))
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(y).all() or y.sum()<=0.:return None
            y/=y.sum()
            if np.min(y)>0.:
                z=y
                break
            step=y-z
            neg=step<0.
            if not neg.any():return None
            z+=float(np.min(-z[neg]/step[neg]))*step
            live=z>1.e-13
            for j in ix[~live]:cache.pop(j,None)
            if not np.any(live):return None
            active=list(ix[live])
            z=z[live]/z[live].sum()
    return None


@functools.lru_cache(maxsize=64)
def _optical_star_geometry(pose,topology,shells,mesh):
    # Static integer indexing only. A cache never contains live parameters,
    # optical predictions or derivative tapes.
    x=np.frombuffer(pose,dtype="<f8").reshape(-1,4)
    keys=np.frombuffer(topology,dtype="<i8").reshape(-1,4)
    n=len(x)-3
    edges=np.column_stack((keys[n:,0]//n,keys[n:,0]%n,keys[n:,1:]))
    perm=[]
    stars=_PAOStars.resolve(x[:-3,0],x[:-3,1:],x[-3:,1:],x[-3:,0].astype(bool),
                            edges,None,shells,mesh,_rotations=perm)
    if not stars.rotations:return None
    R=np.asarray(stars.rotations)
    if (len(perm)!=len(R) or len(perm)*len(keys)>2**19 or
            len(keys)*len(R)*sum(2*l+1 for l in shells)**2>2**22):return None
    L=np.einsum("nia,njb->ijab",R,R).reshape(9,9)/len(R)
    T=np.einsum("nia,njb,nkc->ijkabc",R,R,R).reshape(27,27)/len(R)
    if max(np.max(abs(u@u-u))for u in (L,T))>1.e-10:return None
    U=_bond_orbital_rotation(torch.tensor(R,dtype=torch.float64),shells,torch).numpy()
    return stars,np.stack(perm),R,U,L,T


def _optical_star_plan(rule,row,shells):
    """Recover whole little-group orbits. Reject a partial or biased star."""
    edges=np.ascontiguousarray(np.column_stack((row.pairs,row.offset)),dtype="<i8")
    entry=_optical_star_geometry(rule.pose.astype("<f8",copy=False).tobytes(),edges.tobytes(),
                                 tuple(shells),int(rule.mesh))
    if entry is None:return None
    stars,inv,R,U,L,T=entry
    if len(stars.ids)!=rule.stars:return None
    n=len(stars.inverse)
    full=np.zeros(n)
    full[rule.ids]=rule.weight*.5
    full+=full[::-1].copy()
    mass=np.bincount(stars.inverse,weights=full,minlength=len(stars.ids))
    if not np.allclose(full,(mass/stars.count)[stars.inverse],atol=2.e-15,rtol=1.e-12):
        return None
    use=np.flatnonzero(mass)
    if len(use)>=len(rule.ids):return None
    return stars.ids[use],mass[use],inv,R,U,L,T


def _ipa_star_project(a,plan,xp,*,dipole=False):
    """Reynolds projection in the real orbital basis for a rigid crystal.

    Apply BEFORE forming a Bloch matrix. The full parameter VJP includes
    the projector on every real-space image, rather than assigning a
    representative's gradient to a single bond. Cartesian dipoles carry
    one more polar index. The spinless TR basis has real matrix elements.
    """
    _,_,inv,R,U,_,_=plan
    u=_barray(U,a,xp)[:,None]
    d=a.shape[-2]
    src=a[...,0][_bindex(inv,a,xp)]
    if dipole:
        u=u[:,:,None]
    y=u@src@xp.swapaxes(u,-1,-2)
    if dipole:
        rot=_barray(R,a,xp)[:,None]
        y=(rot@y.reshape(len(R),len(a),3,d*d)).reshape(len(R),len(a),3,d,d)
    return _bpair(xp.mean(y,axis=0),xp)


def _ipa_star_output(data,plan,xp):
    if plan is None:return data
    L,T=plan[-2:]
    for key,x in data.items():
        base=key.removesuffix("_eta").removesuffix("_shift").removesuffix("_sensor")
        if base in ("mesh_gap_ev","mesh_direct_ev","gap_ev","direct_gap_ev",
                    "shg_valid","bse_shift_ev","shg_shift_ev","lf_eligible"):continue
        q=T if base=="shg" else L
        if base in ("alpha","plasma"):
            data[key]=(_barray(q,x,xp)@x.reshape(-1,1)).reshape(x.shape)
        elif base in ("rpa","bse","bse_observed","shg","lf_in","lf_out"):
            data[key]=(_barray(q,x,xp)@x.reshape(-1,len(q),2)).reshape(x.shape)
    return data


def _ipa_k_layout(row,width):
    # Integer labels, not the neighbour-list enumeration, define an image.
    keys=np.column_stack((row.pairs,row.offset)).astype(np.int64)
    order=np.lexsort(keys.T[::-1])
    a=_band_support(row)
    digest=hashlib.sha256(keys[order].astype("<i8").tobytes())
    digest.update(np.array([width,row.occupied],dtype="<i8").tobytes())
    if a is not None:digest.update(np.asarray(a.ids,dtype="<i8").tobytes())
    return order,digest.hexdigest()


def _ipa_k_bound(a,pairs,n):
    """Supremum in k of the row-sum bound, including same-site images."""
    l=np.abs(a[...,0])+np.abs(a[...,1])
    b=np.zeros((n,l.shape[1]),float)
    np.add.at(b,pairs//n,l.sum(axis=-1))
    return float(b.max())


@dataclass(frozen=True)
class OpticalKRule:
    """A fixed positive reciprocal-space integration rule for a live H.

    Points are integer addresses on a previously resolved full mesh. All
    spatial stars are expanded in the live calculation, including their
    derivatives. Only reciprocal partners are contracted analytically.
    The optional detached reference pencil is a guard on occupations.
    It contributes no energies, residues, moments or optical labels.
    """
    pose: np.ndarray
    mesh: int
    occupied: int
    spinor: bool
    layout: str
    source: str
    ids: np.ndarray
    weight: np.ndarray
    probes: np.ndarray
    mu: float
    margin: float
    pencil: np.ndarray
    eta: float
    linear_ev: float
    shg_ev: float
    residual: float
    tensor_error: float
    stars: int
    selected: int
    status: str

    def verify(self):
        if (any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer))
                for v in (self.mesh,self.occupied,self.stars,self.selected))
                or not isinstance(self.spinor,(bool,np.bool_))
                or self.pose.ndim!=2 or self.pose.shape[1]!=4 or len(self.pose)<4
                or not np.isin(self.pose[-3:,0],(0.,1.)).all() or not np.isfinite(self.pose).all()
                or self.mesh<1 or self.occupied<1 or self.stars<1 or self.selected not in range(1,self.stars+1)
                or any(len(s)!=64 or any(c not in "0123456789abcdef" for c in s) for s in (self.layout,self.source))
                or self.status not in ("positive","uniform","resource","rank","occupation")
                or not np.isfinite([self.eta,self.linear_ev,self.shg_ev,self.mu,self.margin,self.residual,self.tensor_error]).all()
                or min(self.linear_ev,self.shg_ev,self.margin,self.residual,self.tensor_error)<0. or self.eta<=0.):
            raise ValueError("Invalid optical integration metadata")
        n=self.mesh**int(self.pose[-3:,0].sum())
        valid=self.status=="positive"
        if (self.stars>n or (len(self.ids)>0)!=valid or valid!=(self.margin>0.)
                or self.pencil.ndim!=4 or self.pencil.shape[-1]!=2 or self.pencil.shape[1]!=self.pencil.shape[2]
                or self.weight.dtype.kind!="f" or self.pencil.dtype.kind!="f" or self.pose.dtype.kind!="f"
                or bool(self.pencil.size)!=valid or not np.isfinite(self.pencil).all()
                or self.weight.shape!=self.ids.shape or not np.isfinite(self.weight).all()
                or np.any(self.weight<=0.) or (valid and abs(self.weight.sum()-1.)>1.e-12)
                or not valid and len(self.probes)):
            raise ValueError("Invalid positive mass or occupation certificate")
        for a in (self.ids,self.probes):
            if (a.ndim!=1 or a.dtype.kind not in "iu" or np.any(a<0) or np.any(a>=(n+1)//2)
                    or len(np.unique(a))!=len(a)):
                raise ValueError("Invalid reciprocal grid addresses")
        return self

    def digest(self):
        h=hashlib.sha256(b"e3mu-optical-integration-v1")
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray):
                a=np.ascontiguousarray(v,dtype="<i8" if k in ("ids","probes") else "<f8")
                h.update((k+str(a.shape)).encode());h.update(a)
            else:
                h.update((k+"="+str(v if isinstance(v,str) else float(v))).encode())
        return h.hexdigest()

    def write(self,handle,i):
        self.verify()
        node=handle.require_group("optical_cubature").create_group(str(int(i)))
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray):
                node.create_dataset(k,data=v,compression="gzip" if v.size>512 else None)
            else:node.attrs[k]=v
        node.attrs["sha256_v1"]=self.digest()

    @classmethod
    def read(cls,node):
        data={k:(node[k][:] if k in node else node.attrs[k]) for k in cls.__dataclass_fields__}
        for k in ("mesh","stars","selected","occupied"):
            if not isinstance(data[k],(int,np.integer)):raise ValueError("Noninteger mesh metadata")
            data[k]=int(data[k])
        result=cls(**data).verify()
        if result.digest()!=node.attrs["sha256_v1"]:raise ValueError("Corrupt optical integration record")
        return result

    def check(self,row,positions,cell,pbc,width,spinor):
        order,layout=_ipa_k_layout(row,width)
        x,c=map(_mlx_numpy_of,(positions,cell))
        z=self.pose[:-3,0]
        if (layout!=self.layout or self.occupied!=row.occupied or bool(spinor)!=self.spinor
                or len(x)!=len(z) or not np.allclose(self.pose,FrozenOpticalTransitions.geometry(z,x,c,pbc),
                                                      rtol=2.e-6,atol=2.e-6)):
            raise ValueError("Stale optical cubature. Recompile for this orbital frame, occupation and geometry.")
        return order

    def isolated(self,h,s,row,order):
        """Certify fixed inertia of H(k)-mu*S(k) on the source mesh.

        In an S-orthonormal eigenframe its smallest singular value is bounded
        below by gap/2 times min eig(S). A smaller perturbation in operator
        norm cannot change the number of occupied levels anywhere on that
        mesh. A rigid change of energy origin cancels in the comparison.
        """
        if self.status!="positive":return False
        if self.pencil.shape!=h.shape:raise ValueError("Stale optical pencil")
        n=len(self.pose)-3
        a=np.asarray(_mlx_numpy_of(h),float).copy()
        def shift(c):
            if s is None:
                j=np.arange(a.shape[1])
                a[:n,j,j,0]-=c
            else:
                a[:]-=c*metric
        if s is not None:metric=np.asarray(_mlx_numpy_of(s),float)
        shift(self.mu)
        a[order]-=self.pencil
        # Changing mu by a scalar preserves the inertia argument.
        tr=float(np.trace(a[:n,:,:,0],axis1=1,axis2=2).sum())
        den=n*a.shape[1] if s is None else float(np.trace(metric[:n,:,:,0],axis1=1,axis2=2).sum())
        if den>0.:shift(tr/den)
        return _ipa_k_bound(a,row.pairs,n)<self.margin


@dataclass(frozen=True)
class OpticalCubature:
    """Optional compression of a converged live optical mesh.

    Build once, from a trained Hamiltonian on the input geometry, before
    fine-tuning. No targets are accepted. Tolerances apply to this pencil
    and this linewidth only. Re-audit after moving the Hamiltonian, changing
    broadening, changing the photon window or applying a large scissor.
    """
    tolerance: float=3.e-5
    harmonics: int=32
    max_stars: int=512

    def __post_init__(self):
        if (not 0.<self.tolerance<1. or any(isinstance(n,bool) or not isinstance(n,(int,np.integer))
                or n<1 for n in (self.harmonics,self.max_stars))):
            raise ValueError("Positive tolerance, Fourier order and active set size required")

    def build(self,q,audit,eta,stars,levels,row,h,s,budget):
        p=q.pose[-3:,0].astype(bool)
        n=len(q.pose)-3
        mesh=int(q.mesh)
        total=mesh**int(p.sum())
        order,layout=_ipa_k_layout(row,h.shape[1])
        ns=len(levels)
        def uniform(reason):
            empty=np.empty(0,dtype=np.int64)
            return OpticalKRule(q.pose,mesh,q.occupied,q.spinor,layout,q.fingerprint,empty,np.empty(0),empty,
                                0.,0.,np.empty((0,0,0,2)),eta,audit.linear_ev,audit.shg_ev,0.,0.,ns,ns,reason).verify()
        if ns<3 or q.shg_quadrature!="product":return uniform("uniform")
        if q.gap<=_IPA_DEG_EV:return uniform("occupation")
        if stars is None:
            rev=np.arange(total)
            if ns!=total:
                rev=np.minimum(rev,rev[::-1])
            ids,inv,count=np.unique(rev,return_inverse=True,return_counts=True)
            inv=inv.reshape(-1)
        else:ids,inv,count=stars.ids,stars.inverse,stars.count
        if ns!=len(count) or len(q.energy)%ns:raise ValueError("Inconsistent optical star layout")
        # Charge occupations must stay insulated at *every* omitted point.
        # Use the actual occupied and first empty levels on this mesh.
        v,c=levels.T
        mid=.5*(float(v.max())+float(c.min()))
        lower=1.
        pencil=np.asarray(_mlx_numpy_of(h),float).copy()
        j=np.arange(pencil.shape[1])
        if s is None:
            pencil[:n,j,j,0]-=mid
        else:
            metric=np.asarray(_mlx_numpy_of(s),float).copy()
            pencil-=mid*metric
            metric[:n,j,j,0]-=1.
            lower-=_ipa_k_bound(metric,row.pairs,n)
        if lower<=0.:return uniform("occupation")
        margin=.5*lower*min(q.gap,float(c.min()-v.max()))
        # A later carrier crossing detected by path/edge probes still vetoes
        # this rule. Extremal addresses carry no oscillator mass of their own.
        ends=np.array([v.argmax(),c.argmin(),(c-v).argmin()])
        probes=np.unique(np.minimum(ids[ends],total-1-ids[ends]))
        cap=min(ns-1,int(self.max_stars))
        width=12*(1+math.ceil(2.*audit.linear_ev/eta))+36*(1+math.ceil(2.*audit.shg_ev/eta))
        # A single frequency panel at one k must fit as well as the
        # compact response jet. Never force an allocation based on N_k*N_b^2.
        one=320*(len(q.energy)//ns)*(1+math.ceil(2.*max(audit.linear_ev,audit.shg_ev)/eta))
        if 8*ns*(4*width+cap+2*self.harmonics)>budget or one>budget//3:return uniform("resource")
        panels=_ipa_star_panels(q,ns,eta,audit.linear_ev,audit.shg_ev,budget//3)
        waves=_ipa_star_moments(q.pose,mesh,inv,count,self.harmonics)
        rule=_ipa_positive_measure(panels,count/total,waves,cap,self.tolerance)
        if rule is None:return uniform("rank")
        use,coef,score,bound=rule
        star=np.zeros(ns)
        star[use]=coef/count[use]
        # Full group orbit, then a single partner reduction. An odd mesh
        # has one unpaired Gamma with exactly half the multiplicity.
        pair=star[inv[:(total+1)//2]]+star[inv[::-1][:(total+1)//2]]
        if total%2:pair[-1]*=.5
        keep=np.flatnonzero(pair)
        if len(keep)==len(pair) and np.allclose(pair,2./total,atol=1.e-15,rtol=0.):return uniform("uniform")
        return OpticalKRule(q.pose,mesh,q.occupied,q.spinor,layout,q.fingerprint,keep,pair[keep],probes,mid,
                            margin,pencil[order],eta,audit.linear_ev,audit.shg_ev,score,bound,ns,len(use),
                            "positive").verify()


def freeze_band_optics(model,batch,*,mesh=6,eta=.08,engine=None,position_operator=None,
                       symmetry=True,workspace_mib=64,shg_quadrature=None,convergence=None,history=None,
                       cubature=None,rules=None):
    """Offline IPA teacher from the *trained* network. One core evaluation.

    Supply an eval-mode, CPU FP64 model with just PES and band sockets, and
    integer occupations for each structure in the selected orbital frame.
    Geometry and filling are inputs. No reference spectrum, reference H,
    reference eigenvalue, or fitted width is consumed. The result for each
    row is a FrozenOpticalTransitions object suitable for .write(handle,i).

    An external electric-position operator requires a common real
    orthonormal orbital gauge (including radial copies and signs). This is
    appropriate after a signed 'blocks' fit in that same gauge. Eigenvalues
    alone cannot certify this identification. With unknown relative phases
    omit position_operator or explicitly supply joint operator supervision.

    Pass an OpticalMeshAudit to refine each graph from mesh until the last
    two alternate meshes agree with the finest. An optional history list
    receives per-graph convergence records. Fixed meshes remain the default.

    With convergence, cubature=OpticalCubature() and rules=[], also return
    positive integration rules via that list. Store rule.write(handle,i)
    with live input geometries, without any frozen spectra. The response
    and its derivatives will use newly evaluated H, S and electric vertices.
    """
    backend = engine or compute_engine()
    if backend not in ("torch","mlx") or (backend=="mlx" and not _mlx_is_available()):
        raise ValueError("Select an available Torch or MLX engine")
    if (model.training or "band_hamiltonian" not in model.active_sockets
            or set(model.active_sockets)-{"band_hamiltonian","pes_core"}):
        raise ValueError("Compile an eval-mode nonmagnetic band model without response sockets")
    if ((convergence is not None and not isinstance(convergence,OpticalMeshAudit))
            or (history is not None and (not isinstance(history,list) or convergence is None))):
        raise ValueError("Supply an OpticalMeshAudit and an optional history list")
    if ((cubature is not None or rules is not None) and
            (not isinstance(cubature,OpticalCubature) or convergence is None or not isinstance(rules,list))):
        raise ValueError("Positive cubature requires a mesh audit, OpticalCubature and an output list")
    compiled=[]
    head = model.socket_modules["band_hamiltonian"]
    if (any(v.device.type!="cpu" or v.dtype != torch.float64 for v in (head.onsite,batch.positions))
            or isinstance(mesh,bool) or not isinstance(mesh,(int,np.integer)) or mesh<1
            or not math.isfinite(eta) or eta<=0. or not math.isfinite(workspace_mib) or workspace_mib<=0.):
        raise ValueError("Use CPU FP64 with positive mesh, width and workspace")
    local = model.cfg.optical_local_dipoles
    bound=getattr(model,"_position_fit",None)
    if bound is not None:
        if position_operator is not None and (not isinstance(position_operator,(ProjectedBandOperator,MultipoleBandOperator))
                or position_operator.fingerprint()!=model.optical_position_sha256):
            raise ValueError("The requested position operator differs from the live Hamiltonian gauge")
        position_operator=bound
    if position_operator is not None:
        if (head.soc or not head.orthogonal or local
                or not isinstance(position_operator,(ProjectedBandOperator,MultipoleBandOperator))
                or tuple(head.shells)!=position_operator.shells
                or abs(head.radius-position_operator.radius)>1.e-10):
            raise ValueError("Incompatible dipole frame. Check basis, radius, metric, spin and on-site dipole settings.")
    # Remove the evaluation path and every supervision object *before*
    # the core pass. Only the occupied count belongs to this quadrature.
    count = len(batch.ptr)-1
    records = _quantum_records(batch)
    occ = getattr(batch,"n_occupied",None)
    if occ is None and records:
        occ = [r.inputs.get("n_occupied",0) for r in records]
        if any((r.inputs.get("orbital_basis",_orbital_name(head.shells))!=_orbital_name(head.shells)
                or r.inputs.get("enable_soc",head.soc)!=head.soc) for r in records):
            raise ValueError("The declared occupation does not use this basis and spin convention")
    width = sum(2*l+1 for l in head.shells)*(1+int(head.soc))
    if occ is None or int(torch.as_tensor(occ).numel())!=count:
        raise ValueError("One occupied subspace is required per graph")
    g = batch.clone()
    g.n_occupied = torch.as_tensor(occ).reshape(-1)
    g.k_points,g.k_points_mask,g.quantum_record = None,None,None
    g._quantum_label_filter = False
    g._band_spectral_labels = False
    pbc = _mlx_numpy_of(g.pbc).reshape(-1,3).astype(bool)
    z = _mlx_numpy_of(_batch_atomic_numbers(g,torch.as_tensor(model.z_table_zs))).reshape(-1)
    lattice = _mlx_numpy_of(g.cell).reshape(-1,3,3)
    pos = _mlx_numpy_of(g.positions)
    frames_by_graph = []
    raw_flags = getattr(batch,"active_shells",None)
    for i,(a,b) in enumerate(zip(batch.ptr[:-1].tolist(),batch.ptr[1:].tolist())):
        flags = (raw_flags[a:b] if raw_flags is not None else
                 records[i].inputs.get("active_shells") if records else None)
        if position_operator is not None:
            numbers = z[a:b]
            active = position_operator.masks[numbers]
            offsets = np.r_[0,np.cumsum(2*np.asarray(head.shells)+1)]
            full = active[:,offsets[:-1]]
            if (not np.all(full.any(axis=1)) or not np.array_equal(active,np.repeat(full,np.diff(offsets),axis=1))
                    or (flags is not None and not np.array_equal(full,_mlx_numpy_of(flags)))):
                raise ValueError("Position operator and Hamiltonian must share complete active multiplets")
            flags = full
        frames_by_graph.append(flags)
    g._band_shells = frames_by_graph
    jobs = []
    xp = torch if backend=="torch" else mx
    with compute_engine_scope(backend), (MLXEngine._Scope(mx.cpu) if xp is mx else nullcontext()):
        features,edges,F,G,spin,rows = _band_calibration_snapshot(model,g,backend)
        if spin is not None:
            raise ValueError("The compact reciprocal cache is only defined at time reversal")
        op = _ArrayOps(xp,features["s"])
        params = {k:v.detach() if xp is torch else _mlx_to_mx(v.detach()) for k,v in head.named_parameters()}
        blocks = _band_real_blocks(params,features,edges,F,G,head.shells,head.soc,head.orthogonal,None,
                                   xp,radius=head.radius)
        images,_ = _band_partition(*blocks,rows,xp)
        for i,(row,(he,se,h0,s0)) in enumerate(zip(rows,images)):
            inds,axes,nv = row.nodes,pbc[i],row.occupied
            numbers,x,c = z[inds],pos[inds],lattice[i]
            n = len(x)
            if not 0 < nv < _physical_bands(row,n*width):
                raise ValueError("Need empty and occupied levels to compile a transition frame")
            size = n*width
            sites = op.const(x)
            cell = op.const(c)
            h = op.concat([h0,he],0)
            s = None if head.orthogonal else op.concat([s0,se],0)
            site,position = None,None
            original = np.c_[row.source,row.pairs[n:]%n,row.offset[n:]].astype(np.int64)
            if position_operator is not None:
                canonical,rev = _paobonds(x,c,axes,head.radius)
                rows_by_key = {tuple(k):n+j for j,k in enumerate(canonical)}
                if (len(original)!=len(canonical) or set(map(tuple,original))!=rows_by_key.keys()):
                    raise ValueError("The full set of image bonds is required for the position vertex")
                take = op.index(np.r_[np.arange(n),[rows_by_key[tuple(k)] for k in original]].astype(int))
                D = position_operator.blocks(numbers,sites,cell,canonical,rev,xp)[take,1:]
                position = _bpair(D,xp)
            if local:
                onsite = model.optical.ipa_local
                site = _ipa_site_matrix(features["s"][inds],op.const(_mlx_numpy_of(onsite)),head.shells,head.soc,xp)
            digest = hashlib.sha256(b"e3mu-band-ipa-electronic-v1")
            if row.orbitals is not None:
                digest.update(row.orbitals.active.tobytes())
            for part in (nv,head.soc,head.shells,row.pairs,row.offset,h,s,site,position):
                if part is not None:
                    x0 = np.ascontiguousarray(_mlx_numpy_of(part),dtype="<f8")
                    digest.update(str(x0.shape).encode())
                    digest.update(x0)
            pose = FrozenOpticalTransitions.geometry(numbers,x,c,axes)
            witness = _ipa_edge_witness(h,s,row,axes,True,xp)
            last={}
            def integrate(mesh):
                pts = _ipa_quadrature(tuple(axes),int(mesh))
                mult,stars = None,None
                if symmetry and len(pts)>1:
                    if head.orthogonal and not head.soc and not local and row.orbitals is None:
                        d = xp.zeros_like(xp.broadcast_to(h[:,None,...,0],(len(h),3,width,width))) if position is None else position[...,0]
                        values = op.concat([h[:,None,...,0],d],1)
                        stars = _PAOStars.resolve(numbers,x,c,axes,original,values,head.shells,mesh)
                        pts,mult = pts[stars.ids],stars.count
                    else:
                        pair = np.arange(len(pts))
                        ids,mult = np.unique(np.minimum(pair,pair[::-1]),return_counts=True)
                        pts = pts[ids]
                # Budget temporary Bloch jets, independent of the number of k
                # points. The caller chooses the total retained archive size.
                budget = int(workspace_mib*2**20)
                matrix_bytes = 16*size*size*96
                chunk = min(48,max(1,budget//matrix_bytes))
                scratch = matrix_bytes+16*len(row.pairs)*24
                # Reserve the tile's working set, then retain complete tiles
                # on the host. Replay only overflow. Keep no MLX graph alive
                # after the first pass (the archive already uses FP64 CPU).
                capacity = max(0,budget-chunk*scratch)//(16*size*size*12+8*size)
                stored = {}
                preview = True
                def replay():
                    nonlocal preview
                    for first in range(0,len(pts),chunk):
                        if first in stored:
                            yield stored.pop(first)
                            continue
                        frame = None
                        if first+min(chunk,len(pts)-first)>capacity:
                            # The first pass decides the occupation. Outside
                            # the host cache, do not build any optical vertex
                            # until the chemical potential is known.
                            tile = pts[first:first+chunk]
                            phase = _band_phase(tile,row.offset,h,xp)
                            def value(block):
                                a = _bloch_blocks(block,row,tile,xp,phase=phase)
                                return .5*(a+_bdagger(a,xp))
                            # Keep the same Fourier reduction order in both
                            # passes, including for a solitary k point. A
                            # derivative jet would use a different BLAS shape.
                            frame = (phase,*_band_eigh(value(h),None if s is None else value(s),xp))
                            if preview:
                                yield (frame[1],)
                                continue
                        result = BandOpticalBaselineSolver.compute_velocities(
                            h,s,row,pts[first:first+chunk],sites,cell,xp,site=site,position_residual=position,_frame=frame)
                        if first+len(result[0])<=capacity:
                            if xp is not torch:
                                mx.eval(*result)
                            stored[first] = tuple(np.array(_mlx_numpy_of(x),copy=True,order="C") for x in result)
                        yield result
                    preview = False
                def refine(levels,witness):
                    if cubature is not None:
                        last.update(stars=stars,levels=levels[:,nv-1:nv+1].numpy().copy())
                    return _ipa_hopping_guard(h,s,row,axes,pts,mesh,op.const(levels.numpy()),witness,xp)
                quad = _ipa_shg_rule(model.cfg) if shg_quadrature is None else shg_quadrature
                table = FrozenOpticalTransitions.compile(replay,nv,pose,mesh=int(mesh),spinor=head.soc,
                    source="trained_band",fingerprint=digest.hexdigest(),eta=eta,edge_witness=witness,multiplicity=mult,
                    _refine=refine,shg_quadrature="product" if quad=="auto" else quad)
                return table if stars is None else stars.project(table)
            jobs.append(integrate(mesh) if convergence is None else
                        convergence._run(integrate,int(axes.sum()),mesh,eta,i,history))
            if cubature is not None:
                compiled.append(cubature.build(jobs[-1],convergence,eta,last["stars"],last["levels"],
                                               row,h,s,int(workspace_mib*2**20)))
    if rules is not None:rules.extend(compiled)
    return jobs
