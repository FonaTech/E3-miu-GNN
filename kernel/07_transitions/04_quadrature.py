

def _ipa_mesh_key(value):
    """Keep the scalar cache ABI. A tensor grid records counts in cell-row order."""
    raw = np.asarray(value)
    if raw.shape not in ((),(3,)) or raw.dtype.kind not in "iu" or np.any(raw<1):
        raise ValueError("An optical mesh needs a positive integer or three positive counts")
    return int(raw) if raw.ndim==0 else tuple(map(int,raw))


def _ipa_mesh_shape(value, periodic):
    key = _ipa_mesh_key(value)
    active = np.asarray(periodic,bool).reshape(3)
    if isinstance(key,int):
        return tuple(key if v else 1 for v in active)
    if any(n!=1 and not v for n,v in zip(key,active)):
        raise ValueError("Open axes must have exactly one reciprocal sample")
    return key


def _ipa_velocity_stars(pose, mesh, k_fractional, rotations, weights, *, tol=2.e-7):
    """Check the discrete Brillouin torus including time reversal and little groups.

    Count each distinct image once. Equal weights of reciprocal partners
    select the nonmagnetic susceptibility. Lattice translations and the
    origin phases of the space group cancel in the optical traces.
    """
    pose = np.asarray(pose,np.float64)
    geom = pose[-3:]
    pbc = geom[:,0]!=0.
    shape = np.asarray(_ipa_mesh_shape(mesh,pbc),np.int64)
    n = math.prod(map(int,shape))
    k = np.asarray(k_fractional,np.float64)
    ops = np.eye(3)[None] if rotations is None else np.asarray(rotations,np.float64)
    if (k.ndim!=2 or k.shape[1]!=3 or not 1<=len(k)<=n or not np.isfinite(k).all()
            or ops.ndim!=3 or ops.shape[1:]!=(3,3) or not 1<=len(ops)<=192
            or not np.isfinite(ops).all() or np.max(abs(ops@ops.transpose(0,2,1)-np.eye(3)))>tol):
        raise ValueError("Invalid irreducible k grid or nonorthogonal point group")
    if len(ops)>1:
        # A full group is needed for the projector, not a list of generators.
        from scipy.spatial import cKDTree
        x = ops.reshape(-1,9)
        tree = cKDTree(x)
        if tree.query_pairs(tol) or tree.query((ops[:,None]@ops).reshape(-1,9))[0].max()>tol:
            raise ValueError("Expected a complete point group without duplicates")
    elif np.max(abs(ops[0]-np.eye(3)))>tol:
        raise ValueError("The identity must be in the point group")
    a = geom[pbc,1:]
    if np.linalg.matrix_rank(a if len(a) else np.zeros((1,3)))!=len(a):
        raise ValueError("Dependent direct lattice vectors")
    dual = np.linalg.solve(a@a.T,a) if len(a) else a
    if len(ops)>1:
        # Check the decorated structure as well. A symmetry of a parent
        # lattice alone can erase a real polar or chiral response.
        z,x = pose[:-3,0],pose[:-3,1:]
        _,labels,counts = np.unique(z,return_inverse=True,return_counts=True)
        source = np.flatnonzero(labels.reshape(-1)==counts.argmin())
        residual = np.eye(3)-dual.T@a
        def chart(u):
            return np.column_stack((np.minimum((u@dual.T)%1.,np.nextafter(1.,0.)),
                                    u@residual,z))
        tree = cKDTree(chart(x),boxsize=[1.]*len(a)+[0.]*4)
        for Q in ops:
            moved = (x-x[source[0]])@Q.T
            for site in source:
                distances,order = tree.query(chart(moved+x[site]))
                if distances.max()<=tol and len(np.unique(order))==len(x):
                    break
            else:
                raise ValueError("An optical point operation does not preserve the atomic motif")
    frac = k[:,pbc]
    offset = np.rint(2.*k[0]*shape).astype(np.int64)%2
    def address(points):
        coords = points*shape[pbc]-.5*offset[pbc]
        ids = np.rint(coords)
        if coords.size and np.max(abs(coords-ids))>tol:
            raise ValueError("Reciprocal partners do not share the declared mesh and offset")
        if not len(a):
            return np.zeros(len(points),np.int64)
        return np.ravel_multi_index(tuple(ids.astype(np.int64).T),shape[pbc],mode="wrap")
    if np.any(np.abs(k[:,~pbc])>tol):
        raise ValueError("Reciprocal coordinate on an open axis")
    sources = address(frac)
    if len(np.unique(sources))!=len(k):
        raise ValueError("Duplicate optical k representatives")
    # On the full mesh every point has unit multiplicity. With a reduced
    # input use only the supplied symmetries and their antiunitary partners.
    full = len(k)==n
    ids = np.arange(len(k))
    multiplicity = np.ones(len(k),np.int64)
    owner = None if full else np.full(n,-1,np.int64)
    for Q in ops:
        transform = dual@Q.T@a.T
        if len(a) and (np.max(abs(dual@Q.T-transform@dual))>tol or
                       np.max(abs(transform-np.rint(transform)))>tol):
            raise ValueError("An optical symmetry does not preserve the periodic lattice")
        image = frac@np.rint(transform)
        for sign in (1,-1):
            target = address(sign*image)
            if full:
                continue
            previous = owner[target]
            if np.any((previous>=0)&(previous!=ids)):
                raise ValueError("Overlapping k stars")
            owner[target] = ids
    if not full:
        if np.any(owner<0):
            raise ValueError("Missing reciprocal stars")
        multiplicity = np.bincount(owner,minlength=len(k))
    if weights is not None:
        w = np.asarray(weights,np.float64)
        if (w.shape!=(len(k),) or not np.isfinite(w).all() or np.any(w<=0.) or
                np.max(abs(w/w.sum()*n-multiplicity))>tol):
            raise ValueError("Inconsistent reciprocal weights, point group or time-reversal convention")
    return multiplicity,tuple(ops) if len(ops)>1 else ()


@functools.lru_cache(maxsize=256)
def _electric_dipole_space(raw):
    """Reynolds projector on polar rank three, with Cartesian Frobenius metric."""
    r=np.frombuffer(raw,dtype="<f8").reshape(-1,3,3)
    p=np.einsum("mia,mjb,mkc->ijkabc",r,r,r,optimize=True).reshape(27,27)/len(r)
    if np.max(abs(p@p-p))+np.max(abs(p-p.T))>1.e-8:
        raise ValueError("Optical point operations do not define an orthogonal projector")
    values,U=np.linalg.eigh(.5*(p+p.T))
    live=U[:,values>.5]
    # The invariant subspace has dimension zero if the group has inversion.
    # Factorization removes roundoff in forbidden directions independently
    # of the measured or predicted amplitude. Do not threshold a spectrum.
    return live@live.T


@dataclass(frozen=True)
class _EquilibriumSHG:
    """Opt-in measurement in a specified nonmagnetic electric point group.

    The electronic calculation must possess this symmetry, not only the
    parent lattice. A displaced polar structure requires its own group.
    The certificate is independent of response labels and their masks.
    """
    pose: np.ndarray
    rotations: np.ndarray

    def digest(self):
        h=hashlib.sha256(b"e3mu-equilibrium-shg-v1")
        _hash_optical_arrays(h,(self.pose,self.rotations))
        return h.hexdigest()

    def verify(self):
        if (self.rotations.dtype.kind not in "iuf" or self.pose.dtype.kind not in "iuf"
                or self.pose.ndim!=2 or self.pose.shape[1]!=4 or len(self.pose)<4 or
                not np.isfinite(self.pose).all() or not np.isin(self.pose[-3:,0],[0.,1.]).all()):
            raise ValueError("Invalid equilibrium SHG geometry")
        _ipa_velocity_stars(self.pose,1,np.zeros((1,3)),self.rotations,None,tol=2.e-9)
        _electric_dipole_space(self.rotations.astype("<f8",copy=False).tobytes())
        return self

    def write(self,handle,i):
        self.verify()
        row=handle.require_group("optical_symmetry").create_group(str(i))
        row.attrs.update(schema="e3mu-equilibrium-shg-v1",sha256=self.digest())
        row["pose"]=self.pose
        row["rotations"]=self.rotations

    @classmethod
    def read(cls,h,i):
        name=f"optical_symmetry/{i}"
        if name not in h:return None
        row=h[name]
        x=cls(row["pose"][:],row["rotations"][:])
        if any(row[k].dtype.kind not in "iuf" for k in ("pose","rotations")):raise ValueError("Real point group required")
        if row.attrs.get("schema")!="e3mu-equilibrium-shg-v1" or x.digest()!=row.attrs.get("sha256"):
            raise ValueError("Invalid equilibrium SHG certificate")
        s=h["structures"]
        a,b=s["atom_ptr"][i:i+2]
        pose=FrozenOpticalTransitions.geometry(s["atomic_numbers"][a:b],s["positions"][a:b],s["cell"][i],s["pbc"][i])
        if not np.array_equal(x.pose,pose):raise ValueError("Rebuild the SHG certificate for the input structure")
        return x.verify()


def _fixed_optical_records(batch,field_name):
    records=_quantum_records(batch)
    if not records or not any(getattr(r,field_name,None) is not None for r in records):
        return None
    n=_batch_num_graphs(batch)
    if len(records)!=n:raise ValueError("Incomplete optical record batch")
    xyz=_mlx_numpy_of(batch.positions)
    numbers=_mlx_numpy_of(batch.atomic_numbers).reshape(-1)
    ptr=_mlx_numpy_of(batch.ptr).reshape(-1)
    cell=_mlx_numpy_of(batch.cell).reshape(n,3,3)
    pbc=_mlx_numpy_of(batch.pbc).reshape(n,3)
    field,spins=getattr(batch,"field",None),getattr(batch,"spins",None)
    field=_mlx_numpy_of(field).reshape(n,3) if field is not None else None
    spins=_mlx_numpy_of(spins) if spins is not None else None
    selected=[]
    for i,r in enumerate(records):
        q=getattr(r,field_name,None)
        if q is None:continue
        sites=slice(ptr[i],ptr[i+1])
        if ((field is not None and np.any(field[i])) or (spins is not None and np.any(spins[sites]))):
            raise ValueError("Fixed optical records require zero applied field and no ordered moments")
        geom=FrozenOpticalTransitions.geometry(numbers[sites],xyz[sites],cell[i],pbc[i])
        # File coordinates are checked before casting. Recheck at batch precision
        # to catch augmentations, displaced atoms, stale cells and permutations.
        tol=4.*np.finfo(xyz.dtype).eps*max(1.,np.amax(abs(xyz[sites])),np.amax(abs(geom[-3:,1:])))
        if geom.shape!=q.pose.shape or not np.allclose(geom,q.pose,rtol=0.,atol=tol):
            raise ValueError("The electronic response belongs to a different structure")
        selected.append((i,q))
    return selected


def _equilibrium_shg_space(batch):
    active=_fixed_optical_records(batch,"shg_symmetry")
    if not active:return None
    proj=np.broadcast_to(np.eye(27),(_batch_num_graphs(batch),27,27)).copy()
    for i,q in active:
        proj[i]=_electric_dipole_space(q.rotations.astype("<f8",copy=False).tobytes())
    return proj


def _equilibrium_shg(out,space,xp):
    """Same fixed linear observable and adjoint for every pole and frequency."""
    if space is None:return out
    for k in ("shg_spectrum","shg_observable_spectrum","target_shg_ipa"):
        x=out.get(k)
        if x is None or not x.shape[1]:continue
        a=xp.swapaxes(x.reshape(x.shape[0],x.shape[1],27,2),2,3)
        y=a.reshape(x.shape[0],-1,27)@_barray(space,x,xp)
        out[k]=xp.swapaxes(y.reshape(a.shape),2,3).reshape(x.shape)
    return out


@dataclass(frozen=True)
class _OpticalJetPlan:
    """A tessellation of a reciprocal torus, independent of the electronic data.

    Every target point receives the same total weight. Equidistant centres
    on a Voronoi face supply a mixture of optical *measures*, never a
    mixture of eigenvectors. Counts are exact integers with one common
    denominator, including on skew lattices and shifted sampling grids.
    """
    ids: np.ndarray
    source: np.ndarray
    displacement: np.ndarray
    rotation: np.ndarray
    antiunitary: np.ndarray
    counts: np.ndarray
    denominator: Optional[int]  # None for positive subcell masses
    mesh: tuple
    operations: tuple
    points: np.ndarray

    @classmethod
    def build(cls, pose, mesh, k, rotations=None, weights=None, *, target_mesh=None, path=None):
        if (target_mesh is None)==(path is None):
            raise ValueError("Supply either an optical mesh or a path of diagnostic points")
        from ase.geometry import minkowski_reduce
        pose=np.asarray(pose,np.float64)
        k=np.asarray(k,np.float64)
        if (pose.ndim!=2 or pose.shape[1]!=4 or len(pose)<4 or not np.isfinite(pose).all()
                or not np.isin(pose[-3:,0],(0.,1.)).all()):
            raise ValueError("Invalid geometry of the electronic frame")
        axes=pose[-3:,1:][pose[-3:,0].astype(bool)]
        if len(axes) and np.linalg.matrix_rank(axes)!=len(axes):
            raise ValueError("Linearly dependent periodic translations")
        _,group=_ipa_velocity_stars(pose,mesh,k,rotations,weights)
        R=np.asarray(group) if group else np.eye(3)[None]
        flags=pose[-3:,0].astype(bool)
        axes=np.where(flags[:,None],pose[-3:,1:],0.)
        b=_epc_reciprocal(axes,flags)
        shape=np.asarray(_ipa_mesh_shape(mesh,flags),np.int64)
        off=np.rint(2.*k[0]*shape)%2*.5
        n=math.prod(map(int,shape))
        # Canonical mapping of each full-mesh address to an input star.
        # A time reversed partner transforms a polar vector by -Q and
        # complex-conjugates its matrix elements in the transported gauge.
        actions=np.concatenate((R,-R))
        maps=np.rint((b@actions.transpose(0,2,1))@axes.T/(2.*np.pi))
        def address(x,step,shift):
            t=x*step-shift
            if np.max(np.abs(t-np.rint(t)))>2.e-7:
                raise ValueError("Incompatible reciprocal grid under the supplied symmetries")
            return np.ravel_multi_index(tuple(np.rint(t).astype(np.int64).T),step,mode="wrap")
        # The source grid can itself be complete. Use its own gauge at
        # every point if so. No star expansion tensor of size |G| Nk.
        if len(k)==n:
            identity=int(np.argmin(np.sum((R-np.eye(3))**2,axis=(1,2))))
            actions[[0,identity]]=actions[[identity,0]]
            maps[[0,identity]]=maps[[identity,0]]
        rep=np.full(n,-1,np.int64)
        action=np.empty(n,np.int64)
        for j,U in enumerate(maps):
            idx=address(k@U,shape,off)
            fresh=rep[idx]<0
            rep[idx[fresh]]=np.flatnonzero(fresh)
            action[idx[fresh]]=j
            if not np.any(rep<0):
                break
        if np.any(rep<0):
            raise ValueError("Incomplete source of optical velocity jets")
        if target_mesh is not None:
            target=_ipa_mesh_shape(target_mesh,flags)
            # Gamma-centred quadrature, independent of the path.
            grid=np.indices(target).reshape(3,-1).T/target
            initial=np.arange(len(grid))
            owner=initial.copy()
            for U in maps:
                owner=np.minimum(owner,address(grid@U,target,0.))
            points=grid[owner==initial]
            counts,_=_ipa_velocity_stars(pose,target,points,R,None)
        else:
            target=()
            points=np.asarray(path,np.float64)
            if (points.ndim!=2 or points.shape[1]!=3 or not len(points)
                    or not np.isfinite(points).all() or np.any(abs(points[:,~flags])>1.e-10)):
                raise ValueError("Invalid fractional reciprocal path")
            counts=np.ones(len(points),np.int64)
        if not flags.any():
            ix=np.arange(len(points))
            return cls(ix,ix*0,np.zeros((len(ix),3)),np.tile(np.eye(3),(len(ix),1,1)),
                       ix<0,counts,1,target,group,points)
        # A nearest image in a Minkowski reduced lattice belongs to
        # the neighbouring cells. Include all ties, even across a seam.
        basis,transform=minkowski_reduce(b/shape[:,None],pbc=flags)
        transform=np.asarray(transform,np.int64)
        shift=((points-np.rint(points))*shape-off)@np.linalg.inv(transform)
        centre=np.rint(shift).astype(np.int64)
        images=np.asarray(list(itertools.product((-1,0,1),repeat=int(flags.sum()))))@np.eye(3,dtype=np.int64)[flags]
        unit=np.max(np.sum(basis*basis,axis=1))
        records=[]
        for i in range(0,len(points),4096):
            sl=slice(i,i+4096)
            hop=centre[sl,None]+images
            distances=(shift[sl,None]-hop)@basis
            norm=np.sum(distances**2,axis=2)
            a,j=np.nonzero(norm<=norm.min(1,keepdims=True)+unit*128.*np.finfo(np.float64).eps)
            records.append((i+a,hop[a,j]@transform,distances[a,j]))
        ids,pts,dk=(np.concatenate(t) for t in zip(*records))
        index=np.ravel_multi_index(tuple(pts.T),shape,mode="wrap")
        operation=action[index]
        U=actions[operation]
        div=np.bincount(ids,minlength=len(points))
        denom=math.lcm(*map(int,np.unique(div)))
        order=np.argsort(rep[index],kind="stable")
        mult=counts[ids]*(denom//div[ids])
        if int(mult.sum())!=int(counts.sum())*denom:
            raise ArithmeticError("Optical quadrature lost reciprocal weight")
        return cls(ids[order],rep[index][order],((dk[:,None]@U)[:,0])[order],
                   U[order],operation[order]>=len(R),mult[order],denom,target,group,points)


def _kp_displace(e,vel,delta,xp,*,derivative=None,local_commutator=False,
                 levels_only=False,differentiable=True,connection_curvature=None):
    """k.p Taylor jet on a complete *retained* band bundle at fixed nuclei.

    delta is in Cartesian inverse angstrom, velocity means hbar v in eV A.
    derivative[:,b,a] = D_b(hbar v_a) in eV A^2. The local approximation
    uses hbar^2/m_e times I. Parallel transport retains the antisymmetric
    part in the velocity but only the symmetric part enters H. The model
    is local to a reciprocal neighbourhood, with no cross-k gauge fixing.
    """
    if (derivative is None)!=bool(local_commutator):
        raise ValueError("Supply the covariant derivative or declare a local continuum Hamiltonian")
    if e.ndim!=2 or not e.shape[0] or not e.shape[1] or e.dtype not in (xp.float32,xp.float64):
        raise ValueError("Expected a nonempty FP32 or FP64 batch of levels")
    n,d=e.shape
    if (tuple(vel.shape)!=(n,3,d,d,2) or tuple(delta.shape)!=(n,3) or vel.dtype!=e.dtype or delta.dtype!=e.dtype
            or derivative is not None and (tuple(derivative.shape)!=(n,3,3,d,d,2) or derivative.dtype!=e.dtype)):
        raise ValueError("Inconsistent k.p geometry or packed velocity jet")
    op=_ArrayOps(xp,e)
    shift=delta[:,:,None,None,None]
    eye=op.eye(d)
    if local_commutator:
        energies=e+(.5*_EPC_HBAR2_ME)*_bsum(delta*delta,1,xp)[:,None]
        step=_bsum(shift*vel,1,xp)
    else:
        energies=e
        dv=_bsum(shift[:,:,None]*derivative,1,xp)
        step=_bsum(shift*(vel+.5*dv),1,xp)
    H=_bpair(energies[:,:,None]*eye,xp)+.5*(step+_bdagger(step,xp))
    if connection_curvature is not None and (local_commutator or connection_curvature.shape!=derivative.shape
            or connection_curvature.dtype!=e.dtype):
        raise ValueError("Curvature requires the covariant velocity derivative on the same bundle")
    if levels_only and not differentiable:
        return _band_values(H,None,xp)
    E,C=_band_eigh(H,None,xp)
    if levels_only:
        return E
    def change(t):
        u=t.reshape(n,-1,d,d,2)
        y=_ipa_mm(_bdagger(C,xp)[:,None],_ipa_mm(u,C[:,None],xp),xp)
        return y.reshape(t.shape)
    if local_commutator:
        return E,change(vel)+_bpair((_EPC_HBAR2_ME*delta)[:,:,None,None]*eye,xp),None
    v,w=change(vel+dv),change(derivative)
    if connection_curvature is None:return E,v,w
    # Zeroth-order parallel transport of the projected curvature. The
    # antisymmetric derivative at the new centre follows [D_b,D_a]H.
    f=change(connection_curvature)
    de=E[:,None,None,:,None,None]-E[:,None,None,None,:,None]
    return E,v,.5*(w+xp.swapaxes(w,1,2)+_ipa_i(f,xp)*de),f


def _ipa_order_bound(levels,velocity,curvature,faces,n):
    """Sufficient separation certificate on a cell of the retained k.p jet.

    For barycentric coordinates b_i on each simplex, H=sum_ij b_i b_j H_ij
    with H_ij=H0+(V_i+V_j+W_ij)/2 (symmetric Hessian). The minimum
    eigenvalue of Q H Q minus the maximum of P H P is concave and
    bounds the ordered direct gap from below by the min-max principle.
    A nonpositive lower bound requests a probe. It does not close a gap.
    Scalar kinetic curvature drops out. Diagonal level crossings can be
    missed by a test based purely on occupied-projector mixing.
    """
    def matrix(a):
        x=np.asarray(a)
        return x[...,0]+1j*x[...,1]
    E=levels[...,None]*np.eye(levels.shape[-1])
    V=matrix(velocity)
    gap=levels[:,n]-levels[:,n-1]
    low=gap.copy()
    def check(h):
        x=E+h
        high=np.linalg.eigvalsh(x[:,:n,:n])[:,-1]
        bottom=np.linalg.eigvalsh(x[:,n:,n:])[:,0]
        np.minimum(low,bottom-high,out=low)
    def v(q):
        return (q@V.reshape(len(E),3,-1)).reshape(E.shape)
    if curvature is None:
        for q in np.unique(faces.reshape(-1,3),axis=0):check(v(q))
    else:
        W=matrix(curvature)
        W=.5*(W+W.swapaxes(1,2))
        face=np.concatenate((np.zeros((len(faces),1,3)),faces),axis=1)
        i,j=np.triu_indices(face.shape[1])
        pairs=np.stack((face[:,i],face[:,j]),axis=2).reshape(-1,6)
        for pair in np.unique(pairs,axis=0):
            x,y=pair.reshape(2,3)
            cross=np.einsum("i,j,kijab->kab",x,y,W)
            check(.5*(v(x+y)+cross))
    return low


def _ipa_projector_ratio(t,v,curvature,vertices):
    """Radius from two derivatives of Q P(k+q) P for the occupied P and Q=1-P.

    P and Q are frozen at k. An orthogonal projector's off-diagonal block
    has norm <= 1/2, since subtracting I/2 does not change that block.
    In the transported frame it starts with -A+B, where
    A=V_cv/T and B=(V_cc A - A V_vv - W_cv/2)/T; V=q.v, W=q.q.Dv.
    Test both signs of q together. A quadratic crossing may have A=0.
    This is a local resolution diagnostic, not an error bound on the BZ.
    """
    n=t.shape[-1]
    def complex_part(x):
        return x[...,0]+1j*x[...,1]
    z=complex_part(np.asarray(v))
    D=None if curvature is None else complex_part(np.asarray(curvature)[:,:,:,n:,:n])
    def norm(x):
        if min(x.shape[-2:])==1:
            return np.linalg.norm(x.reshape(len(x),-1),axis=1)
        return np.linalg.svd(x,compute_uv=False)[:,0]
    score=np.zeros(len(t))
    keep=np.ones(len(vertices),bool)
    for i,q in enumerate(vertices):
        if not keep[i]:continue
        keep[i+1:] &= ~np.all(np.abs(vertices[i+1:]+q)<=2.e-10*np.linalg.norm(q),axis=1)
        V=(q@z.reshape(len(t),3,-1)).reshape(z[:,0].shape)
        a=V[:,n:,:n]/t
        b=V[:,n:,n:]@a-a@V[:,:n,:n]
        if D is not None:
            b-=.5*np.einsum('i,j,kijcv->kcv',q,q,D)
        b/=t
        s=2.*np.maximum(norm(a+b),norm(a-b))
        ix=np.flatnonzero(s>=1.-1.e-10)
        if len(ix):
            u=norm(a[ix])
            # Choose the radial scale where the upper estimate
            # u*r + ||B||*r^2 reaches the same off-diagonal limit.
            s[ix]=u+np.sqrt(u*u+2.*norm(b[ix]))
        score=np.maximum(score,s)
    return score


def _ipa_patch_edges(plan,indices,faces,e,velocity,w,n,bounds,kbt):
    """Probe the retained k.p jet inside a target cell. Never give a
    stationary point integration mass or replace a smaller witnessed gap.

    A positive gap on cubature nodes is only an upper bound. A displaced
    Dirac cone can fit between all the nodes. Optimize three *Rayleigh*
    values inside the true Voronoi cell, using the symmetric jet for H.
    """
    from scipy.optimize import minimize, LinearConstraint
    d=faces.shape[1]
    X=faces.reshape(-1,3)
    basis=np.linalg.svd(X,full_matrices=False)[2][:d].T
    # One linear inequality for each oriented simplex on the boundary.
    normal=np.linalg.solve(faces@basis,np.ones((*faces.shape[:2],1)))[...,0]
    normal=np.unique(normal,axis=0)
    seeds=np.unique(X@basis,axis=0)
    seeds=np.concatenate((np.zeros((1,d)),seeds*.35,seeds))
    limits=LinearConstraint(normal,-np.inf,1.)
    best=np.array([-bounds[0],bounds[1],bounds[2]])
    probes,centers={},{}
    for i in indices:
        k=plan.source[i]
        U=plan.rotation[i]
        step=plan.displacement[i]
        axes=U.T@basis
        v=np.asarray(velocity[k],np.complex128)
        v=.5*(v+v.conj().swapaxes(-1,-2))
        if w is not None:
            hess=np.asarray(w[k],np.complex128)
            hess=.5*(hess+hess.swapaxes(0,1))
            hess=.5*(hess+hess.conj().swapaxes(-1,-2))
        H=np.diag(np.asarray(e[k],np.float64))
        def compute(y):
            q=step+axes@y
            if w is None:
                mat=H+np.einsum('a,amn->mn',q,v)
                energy,states=np.linalg.eigh(mat)
                energy+=(.5*_EPC_HBAR2_ME)*np.dot(q,q)
                der=v
            else:
                dv=np.einsum('a,abmn->bmn',q,hess)
                energy,states=np.linalg.eigh(H+np.einsum('a,amn->mn',q,v+.5*dv))
                der=v+dv
            pair=states[:,n-1:n+1]
            grad=((pair.conj().T@der)@pair).diagonal(axis1=-2,axis2=-1).real
            if w is None:grad=grad+(_EPC_HBAR2_ME*q)[:,None]
            grad=grad.T@axes
            a,b=energy[n-1:n+1]
            return np.array([-a,b,b-a]),np.stack((-grad[0],grad[1],grad[1]-grad[0]))
        gap0=float('inf')
        apex=None
        def sample(y):
            nonlocal gap0,apex
            # Roundoff at a face cannot authorize extrapolation.
            y=y/max(1.,np.max(normal@y))
            val,grad=compute(y)
            if val[2]<gap0:
                gap0=float(val[2])
                apex=basis@y
            for l in np.flatnonzero(val<best):
                probes[int(l)]=dict(target=int(plan.ids[i]),source=int(k),
                                   step_inv_angstrom=(step+axes@y).tolist())
                best[l]=val[l]
            return val,grad
        starts=np.array([sample(y)[0]for y in seeds])
        for j in (2,0,1):
            def objective(y):
                val,g=compute(y)
                return val[j],g[j]
            near=starts[:,j]<=starts[:,j].min()+1.e-10
            near[0]=True
            for p in seeds[near]:
                res=minimize(objective,p,jac=True,method='SLSQP',constraints=limits,
                             options=dict(maxiter=80,ftol=1.e-13))
                if np.all(np.isfinite(res.x)):sample(res.x)
        if gap0<starts[0,2]*(1.-1.e-9):
            # Resolve the peak around the displaced extremum even when
            # the coarse centre has an ordinary gap. The target measure
            # is the entire original cell, with a different cone apex.
            centrespeed=0.
            q=step+U.T@apex
            mat=H+np.einsum("a,amn->mn",q,v)
            field=v
            if w is not None:
                field=v+np.einsum("a,abmn->bmn",q,hess)
                mat+=.5*np.einsum("a,amn->mn",q,field-v)
            _,states=np.linalg.eigh(mat)
            for dir0 in (np.unique(X,axis=0)-apex)@U:
                velocity_dir=np.einsum('a,amn->mn',dir0,field)
                small=states[:,n-1:n+1]
                bands=np.linalg.eigvalsh(small.conj().T@velocity_dir@small)
                centrespeed=max(centrespeed,float(bands[1]-bands[0]))
            radius=gap0 if gap0>_IPA_DEG_EV else 2.*kbt
            centers[i]=(apex,centrespeed/radius)
    return (-best[0],best[1],best[2]),probes,centers


def _ipa_jet_cells(frames,occupied,pose,plan,order,info,source,bounds,*,thermal=None):
    """Subdivide only where the predicted projector leaves its admissible
    off-diagonal domain. This is an input-only check.
    Each quadrature branch keeps its own band gauge, including Voronoi ties.
    """
    mask=pose[-3:,0].astype(bool)
    faces=_orbital_cell_faces(pose[-3:,1:][mask],np.asarray(plan.mesh)[mask])
    vertices=np.unique(faces.reshape(-1,3),axis=0)
    n=occupied
    scores=[]
    order_bounds=[]
    levels=[]
    for tile in frames():
        e,v,w=tile[:3]
        a=np.asarray(e)
        levels.append(a)
        t=a[:,n:,None]-a[:,None,:n]
        scores.append(_ipa_projector_ratio(np.maximum(t,_IPA_DEG_EV),v,w,vertices))
        order_bounds.append(_ipa_order_bound(a,v,w,faces,n))
    e=np.concatenate(levels)
    score=np.concatenate(scores)
    margin=np.concatenate(order_bounds)
    sector=margin<=_IPA_DEG_EV
    if info is not None:
        info.update(order_lower_ev=float(margin.min()),order_cells=np.flatnonzero(sector).tolist(),
                    projector_cells=np.flatnonzero(score>=1.-1.e-10).tolist())
    local=np.maximum(_IPA_DEG_EV,e[:,n]-e[:,n-1])
    score=np.maximum(score,np.where(sector,1.+(_IPA_DEG_EV-margin)/local,0.))
    hot=np.flatnonzero(score>=1.-1.e-10) if thermal is not None or e[:,n].min()-e[:,n-1].max()>_IPA_DEG_EV else []
    if info is not None:
        info.update(cell_max_mixing=float(score.max()),cell_indices=list(map(int,hot)),
                    cell_order=list(order),cell_nodes=len(score))
    if not len(hot):return plan,e,bounds
    a,b=e[:,n-1],e[:,n]
    observed=(max(bounds[0],a.max()),min(bounds[1],b.min()),min(bounds[2],(b-a).min()))
    bounds,queries,centers=_ipa_patch_edges(plan,hot,faces,*source,n,observed,
                                             _IPA_KBT_EV if thermal is None else float(thermal))
    if info is not None:
        info.update(edge_probe_ev=list(map(float,bounds)),edge_probe=queries)
    plain=np.setdiff1d(np.arange(len(e)),hot,assume_unique=True)
    keep,step,measure=[plain],[plan.displacement[plain]],[plan.counts[plain]]
    for i in hot:
        if i in centers:
            apex,power=centers[i]
            sides=faces-apex
            # A face through the new apex has identically zero volume.
            vol=_ipa_simplex_volume(sides)
            sides=sides[vol>1.e-13*vol.max()]
            q,w=_orbital_cell_quadrature(sides,max(float(score[i]),power),order,radial_chart=True)
            q+=apex
        else:
            q,w=_orbital_cell_quadrature(faces,float(score[i]),order,radial_chart=True)
        keep.append(np.full(len(w),i))
        # Transform *increments* to the input star before applying k.p.
        # An antiunitary branch already carries the minus sign in U.
        step.append(plan.displacement[i]+q@plan.rotation[i])
        measure.append(w*plan.counts[i])
    ix=np.concatenate(keep)
    if info is not None:info["cell_nodes"]=len(ix)
    return replace(plan,source=plan.source[ix],ids=plan.ids[ix],rotation=plan.rotation[ix],
                   antiunitary=plan.antiunitary[ix],displacement=np.concatenate(step),
                   counts=np.concatenate(measure)/plan.denominator,denominator=None),e,bounds


def _kp_compile(cls,e,velocity,w,occupied,pose,mesh,k,ops,weights,*,target,info,
                mono,hermitian,spinor,source,fingerprint,eta,edge_witness,chunk,shg_quadrature,
                thermal_kbt_ev=None,thermal_when_unresolved=False,connection_curvature=None):
    """Offline refinement. Use the same jet kernel as the live band diagnostic.

    The source grid can veto a spurious reopened gap on the finer grid.
    Neither a band path nor a spectral label enters the quadrature.
    """
    order=None
    if isinstance(target,str) and target=="cubature":target=("cubature",mesh)
    if isinstance(target,tuple) and target[:1]==("cubature",):
        if len(target) not in (2,4):
            raise ValueError("Use ('cubature', target_mesh[, radial_order, angular_order])")
        order=target[2:] or (6,4)
        if any(type(j) is not int or j<2 for j in order):
            raise ValueError("Use radial and angular quadrature orders >= 2")
        target=target[1]
    plan=_OpticalJetPlan.build(pose,mesh,k,ops,weights,target_mesh=target)
    if not 0<occupied<e.shape[1] or not np.isfinite(e).all() or np.any(np.diff(e,axis=-1)<-1.e-10):
        raise ValueError("Invalid levels in source k.p grid")
    bounds=(e[:,occupied-1].max(),e[:,occupied].min(),np.min(e[:,occupied]-e[:,occupied-1]))
    unrefined=float(bounds[1]-bounds[0])
    if edge_witness is not None:
        bounds=tuple(f(x,y) for f,x,y in zip((max,min,min),bounds,edge_witness))
    # Unitary changes of frame live entirely inside a tile. Use each
    # source only once per tile, including when velocity is on disk.
    d=e.shape[1]
    n=len(plan.source)
    step=min(int(chunk),max(1,(64<<20)//((16 if mono else 64 if connection_curvature is None else 112)*16*d*d)))
    first=True
    sampled=None
    def frames():
        nonlocal first
        if first and sampled is not None:
            first=False
            yield sampled,None,None
            return
        for lo in range(0,n,step):
            ix=slice(lo,lo+step)
            code=plan.source[ix]
            unique,inv=np.unique(code,return_inverse=True)
            def pull(source):
                return torch.from_numpy(hermitian(source[unique])[inv.reshape(-1)])
            deriv=None if mono else pull(w)
            curv=None
            if not first and connection_curvature is not None:
                curv=pull(connection_curvature)
                _verify_optical_curvature(e[code],deriv.numpy(),curv.numpy())
            z=_kp_displace(torch.as_tensor(e[code],dtype=torch.float64),pull(velocity),
                  torch.from_numpy(plan.displacement[ix]),torch,connection_curvature=curv,
                  derivative=deriv,local_commutator=mono,levels_only=first)
            if first:
                yield (z,None,None)
                continue
            levels,v,r=z[:3]
            U=torch.from_numpy(plan.rotation[ix])
            sign=torch.as_tensor(1.-2.*plan.antiunitary[ix])
            def image(a):
                b=(U@a.flatten(2)).reshape(a.shape)
                return torch.stack((b[...,0],b[...,1]*sign.reshape((len(b),)+(1,)*(b.ndim-2))),dim=-1)
            def second(b):
                u=(U@b.flatten(2)).reshape(b.shape).transpose(1,2)
                return image(u).transpose(1,2)
            term=(levels,image(v),None if r is None else second(r))
            # Under time reversal the two-form is minus its conjugate.
            yield term if curv is None else (*term,second(z[3])*sign[:,None,None,None,None,None])
        first=False
    base_ids=plan.ids
    if order is not None and any(pose[-3:,0]) and (bounds[1]-bounds[0]>_IPA_DEG_EV or thermal_kbt_ev is not None):
        first=False
        plan,centres,bounds=_ipa_jet_cells(frames,occupied,pose,plan,order,info,(e,velocity,w),bounds,
                                                  thermal=thermal_kbt_ev)
        first=True
        n=len(plan.source)
        if plan.denominator is not None:sampled=centres
    table=cls.compile(frames,occupied,pose,mesh=plan.mesh,spinor=spinor,source=source,
                      fingerprint=fingerprint,eta=eta,edge_witness=bounds,multiplicity=plan.counts,
                      _local_commutator=mono,shg_quadrature=shg_quadrature,
                      _quadrature_denominator=plan.denominator,thermal_kbt_ev=thermal_kbt_ev,
                      thermal_when_unresolved=thermal_when_unresolved)
    if info is not None:
        info.update(representatives=len(plan.points),jet_samples=n,
                    maximum_step_inv_angstrom=float(np.linalg.norm(plan.displacement,axis=1).max()),
                    nodal_gap_ev=unrefined if order is not None else float(bounds[1]-bounds[0]),target_mesh=plan.mesh,
                    local_commutator=bool(mono),ties=int(np.sum(np.bincount(base_ids)>1)))
    return _PAOStars(None,None,plan.counts,plan.operations).project(table)


def _kp_path(energies,velocity,pose,points,*,mesh,k_fractional,rotations=None,weights=None,
             velocity_derivative=None,local_commutator=False,xp=torch,chunk=16,differentiable=False):
    """Energies along a specified path in a nonmagnetic electronic frame.

    This does not predict a Hamiltonian from a structure. Supply the same
    measured or calculated k grid as for electronic optics. Use packed real
    pairs (Nk,3,N,N,2), fixed Cartesian axes and reciprocal metadata. No
    path eigenvalues are read. Never feed these points back as a BZ average.
    """
    if (int(chunk)!=chunk or chunk<1 or energies.ndim!=2 or len(energies)!=len(k_fractional)
            or energies.dtype not in (xp.float32,xp.float64) or not energies.shape[1]):
        raise ValueError("Invalid optical jet tiling, dtype or source size")
    n,b=energies.shape
    # Check the complete batch before gathering, even if a truncated
    # velocity file would happen to contain every point along this path.
    if (tuple(velocity.shape)!=(n,3,b,b,2) or velocity.dtype!=energies.dtype
            or (velocity_derivative is None)!=bool(local_commutator)
            or velocity_derivative is not None and
               (tuple(velocity_derivative.shape)!=(n,3,3,b,b,2) or velocity_derivative.dtype!=energies.dtype)):
        raise ValueError("Inconsistent optical velocity jet for the requested path")
    plan=_OpticalJetPlan.build(pose,mesh,k_fractional,rotations,weights,path=points)
    rows=[]
    for lo in range(0,len(plan.ids),int(chunk)):
        sl=slice(lo,lo+int(chunk))
        idx=_bindex(plan.source[sl],energies,xp)
        rows.append(_kp_displace(energies[idx],velocity[idx],_barray(plan.displacement[sl],energies,xp),xp,
          derivative=None if velocity_derivative is None else velocity_derivative[idx],
          local_commutator=local_commutator,levels_only=True,differentiable=differentiable))
    # At a face each contributing expansion has weight 1/number of ties.
    y=_bcat(rows,0,xp)*_barray(plan.counts[:,None]/plan.denominator,energies,xp)
    return _bscatter(y,_bindex(plan.ids,energies,xp),len(points),xp)


def _optical_fermi_level(levels,n,mass,kbt):
    """Weighted, neutral frozen bands. Hole and electron tails have equal
    log populations even if both underflow on a wide-gap mesh."""
    from scipy.optimize import brentq
    from scipy.special import logsumexp
    e=np.asarray(levels,np.float64)
    u=0. if mass is None else np.log(np.asarray(mass,np.float64))[:,None]
    def charge(mu):
        v=(e-mu)/kbt
        return logsumexp(u-np.logaddexp(0.,v[:,n:]))-logsumexp(u-np.logaddexp(0.,-v[:,:n]))
    a,b=e.min(),e.max()
    margin=kbt*math.log(2.*e.shape[1])
    return levels.new_tensor(brentq(charge,a-margin,b+margin,xtol=1.e-14))


def _fermi_vertices(e,kbt,mu):
    """Symmetric Loewner matrix f[E_m,E_n], including the Fermi surface."""
    from scipy.special import expit
    x=(e-mu)/kbt
    f,h=expit(-x),expit(x)
    a=np.abs(e[:,:,None]-e[:,None,:])/kbt
    limit=-np.expm1(-a)/np.where(a>0.,a,1.)
    return (-np.maximum(f[:,:,None],f[:,None,:])*np.maximum(h[:,:,None],h[:,None,:])*
            np.where(a>0.,limit,1.)/kbt)


def _verify_optical_curvature(levels,w,f):
    """Electronic matrices are Hermitian, Cartesian indices antisymmetric."""
    def complex_array(x):
        return x[...,0]+1j*x[...,1] if x.ndim==6 else x
    x=complex_array(f)
    y=complex_array(w)
    if (x.shape!=y.shape or x.shape!=(len(levels),3,3,levels.shape[1],levels.shape[1])
            or not np.isfinite(x).all()):
        raise ValueError("Invalid projected connection curvature")
    diff=levels[:,:,None]-levels[:,None,:]
    def bad(a,scale):
        return np.any(np.amax(abs(a),axis=(1,2,3,4))>1.e-7*np.maximum(1.,np.amax(abs(scale),axis=(1,2,3,4))))
    if (bad(x+x.swapaxes(1,2),x) or bad(x-x.conj().swapaxes(-1,-2),x) or
            bad(y-y.swapaxes(1,2)-1j*diff[:,None,None]*x,y)):
        raise ValueError("Electronic curvature violates W_ba - W_ab = i [H, F_ba]")
    return x
