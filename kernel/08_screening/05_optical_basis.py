

def compile_optical_basis(group, *, pole_model="resolvent",eta_ev=.08,band_window_ev=8.):
    """Add an optional, reproducible electronic quadrature to a new archive.

    group is ipa_transitions/<row> on a writable copy. The electronic
    source is verified before indexing. Existing tables cannot be replaced.
    Returns uncompressed bytes. Metals and empty bundles are left alone.
    """
    table=FrozenOpticalTransitions.read(group)
    return _index_multiplet(group,table,pole_model,eta_ev,band_window_ev)


def _indexed_multiplet(f,eta,limit,ne,resolved):
    tag,digest=_multiplet_signature(f,eta,limit,ne,resolved)
    dest="optical_basis/"+tag
    if dest not in f:
        return None
    bank=f[dest]
    a=bank.attrs
    order=int(a.get("order",0))
    if (a.get("schema")!=_POLE_BASIS_SCHEMA or order not in range(1,6)
            or a.get("rule")!=("resolvent" if resolved else "multiplet")
            or a.get("eta_ev")!=eta or a.get("limit_ev")!=limit or a.get("electrons")!=ne
            or bank.file.filename!=f.file.filename):
        raise ValueError("Stale electronic quadrature metadata")
    n=len(_dyad_grid(eta,limit))
    if resolved:
        count=len(bank["poles"])
        shapes=dict(linear=(n,6),odd=(n,18),side=(len(bank["side"]),7),poles=(count,),jets=(order,count,18))
    else:
        count=len(bank["ids"])
        shapes=dict(linear=(n,6),odd=(n,18),ids=(count,),jets=(order-1,count,18))
    parts={}
    for name,shape in shapes.items():
        ds=bank[name]
        if (ds.shape!=shape or ds.dtype!=np.dtype("<i4" if name=="ids" else "<f8")
                or ds.file.filename!=f.file.filename or ds.is_virtual or ds.external):
            raise ValueError("Invalid electronic quadrature layout")
        parts[name]=ds[:]
    if (_multiplet_data_seal(digest,parts,order)!=a.get("sha256")
            or any(not np.isfinite(x).all() for x in parts.values())):
        raise ValueError("Stale or corrupt electronic quadrature payload")
    if resolved:
        return parts["linear"],parts["odd"][None],parts["side"],parts["poles"],parts["jets"]
    C=np.zeros((order,n,18))
    C[0]=parts["odd"]
    C[1:,parts["ids"]]=parts["jets"]
    return parts["linear"],C


@functools.lru_cache(maxsize=20)
def _multiplet_frame(key):
    path,name,stat,eta,limit,ne,*flags=key
    if _ipa_index_file(path)!=stat:
        raise ValueError("Compact electronic frame changed during training")
    with h5py.File(path,"r") as h:
        f=h[name]
        item=None
        if "optical_basis" in f:
            item=_indexed_multiplet(f,eta,limit,ne,bool(flags and flags[0]))
        if item is None:
            item=_quantized_multiplet(f["energy"][:],f["linear"][:],f["nonlinear"][:],eta,limit,ne,*flags)
    if _ipa_index_file(path)!=stat:
        raise ValueError("Electronic source changed during the optical basis read")
    return item


def _multiplet_dc(g,eta,item):
    dc=(2.*g/(g*g+eta*eta))@item[0]
    if len(item)==5:
        t,M=item[2][:,0],item[2][:,1:]
        dc=dc+(2.*t/(t*t+eta*eta))@M
    return dc


@functools.lru_cache(maxsize=4096)
def _multiplet_origin(key):
    full=_multiplet_frame(key)
    if full is None:
        return None
    eta,limit=key[3:5]
    return _multiplet_dc(_dyad_grid(eta,limit),eta,full)


def _complete_multiplet(chart):
    """Skip the learned odd vertex only if every row supplies loop moments."""
    return isinstance(chart, dict) and bool(chart["active"].all())


def _multiplet_job(rows,cfg,screened=False):
    resolved=getattr(cfg,"optical_pole_model","multiplet")=="resolvent"
    eta,limit=_multiplet_limits(cfg.optical_eta_ipa_ev,cfg.optical_band_window_ev,resolved)
    grid=_dyad_grid(eta,limit)
    data,keys,active,sizes,alpha=[],[],[],[],[]
    for row in rows:
        key=item=value=None
        if row.gap>_IPA_DEG_EV and not getattr(row,"thermal",False):
            ne=int(row.occupied)*(1 if row.spinor else 2)
            source=_ipa_table_key(row,screened)
            if source is not None:
                key=(*source,eta,limit,ne)
                if resolved:key=(*key,True)
                value=_multiplet_origin(key)
            else:
                q=row.collective if screened else row
                item=_quantized_multiplet(q.energy,q.linear,q.nonlinear,eta,limit,ne,resolved)
                if item is not None:
                    value=_multiplet_dc(grid,eta,item)
        keys.append(key)
        alpha.append(value if value is not None else np.zeros(6))
        data.append(item)
        active.append(value is not None)
        sizes.append(len(row.pose)-3)
    if not any(active):
        return None
    return dict(eta=eta,limit=limit,grid=grid,keys=keys,data=data,dc=np.stack(alpha),
                active=np.asarray(active),sizes=np.asarray(sizes,np.float64))


def _multiplet_raw(g,coeff,w,eta,xp):
    # No packet outside the support has a nonzero coefficient. Remove
    # identically zero columns before evaluating shared real poles.
    ids=np.flatnonzero(np.any(coeff!=0.,axis=(0,2)))
    if not len(ids):
        shape=(len(w),coeff.shape[-1],2)
        return w.new_zeros(shape) if xp is torch else xp.zeros(shape,dtype=w.dtype)
    return _ipa_fixed_integral(_barray(g[ids],w,xp),coeff[:,ids],w,eta,xp,None,adjoint=False)


def _photon_slot(key, odd, photons, native, harmonic):
    # Values are immutable and material-specific. The small container lets
    # one BLAS contraction fill several separate cache entries on a miss.
    return {}


_small_photon_view=functools.lru_cache(maxsize=512)(_photon_slot)
_long_photon_view=functools.lru_cache(maxsize=160)(_photon_slot)


def _multiplet_batch(job, odd, photons, native, harmonic):
    """Reuse one retarded Cauchy transform for disjoint structures.

    Group only constant coefficients from the same quadrature rule. Neither
    the learned vertex nor a graph-dependent array enters the photon cache.
    The only cross-structure operation is a column concatenation.
    """
    cache=_small_photon_view if len(photons)<=256*8 else _long_photon_view
    x=np.frombuffer(photons,dtype=np.float64)
    width=18 if odd else 6
    zero=np.zeros((len(x),width,2))
    entries={}
    slots=[]
    for k,active in zip(job["keys"],job["active"]):
        if active and k not in entries:
            entries[k]=cache(k,odd,photons,native,harmonic)
        slots.append(entries[k] if active else {0:zero})
    pending={k:obj for k,obj in entries.items() if 0 not in obj}
    if pending:
        xp=mx if native else torch
        with MLXEngine._Scope(mx.cpu) if native else nullcontext():
            w=mx.array(x,dtype=mx.float64) if native else torch.from_numpy(x.copy())
            grid=job["grid"]
            # Bound the transient coefficient matrix under large graph batches.
            block=max(1,min(24,(4<<20)//(8*len(grid)*width)))
            keys=list(pending)
            for i in range(0,len(keys),block):
                work=keys[i:i+block]
                terms,extra=[],{}
                for k in work:
                    item=_multiplet_frame(k)
                    terms.append(item[1] if odd else item[0][None])
                    if len(item)==5:
                        if odd and len(item[3]):
                            extra[k]=_retarded_confluent(item[3],item[4],w,job["eta"]*harmonic,xp)
                        if not odd and len(item[2]):
                            extra[k]=_retarded_extra(item[2],w,job["eta"]*harmonic,xp)
                # The finite detuning Hermite poles in a Ward chart are
                # usually rare. Never run a full order-2 transform just
                # because a single transition needed the confluent limit.
                c=np.concatenate([a[:1] for a in terms],axis=-1)
                v=_multiplet_raw(grid,c,w,job["eta"]*harmonic,xp)
                hi=[np.flatnonzero(np.any(a[1:]!=0.,axis=(0,2))) for a in terms]
                if not all(len(q)==0 for q in hi):
                    active=np.unique(np.concatenate(hi))
                    d=np.zeros((max(map(len,terms)),len(active),len(work)*width))
                    for j,(a,which) in enumerate(zip(terms,hi)):
                        if len(which):
                            d[1:len(a),np.searchsorted(active,which),j*width:(j+1)*width]=a[1:,which]
                    v=v+_multiplet_raw(grid[active],d,w,job["eta"]*harmonic,xp)
                v=np.asarray(v) if native else v.numpy()
                for j,k in enumerate(work):
                    pending[k][0]=v[:,j*width:(j+1)*width].copy()
                    if k in extra:
                        pending[k][0]+=np.asarray(extra[k]) if native else extra[k].numpy()
    return np.stack([obj[0] for obj in slots])
def _multiplet_reduced(job,grid,odd,xp,harmonic=1):
    # Evaluate at h*z, scaling both energy and linewidth. The electronic
    # quadrature is fixed once, independently of the photon argument.
    if harmonic!=1:
        grid=grid*harmonic
    op=_ArrayOps(xp,grid)
    # A differentiable photon grid and an in-memory electronic space take
    # the same coefficient path without the constant quadrature cache.
    use=(xp is torch and grid.device.type=="cpu" and not grid.requires_grad)
    use=use or (xp is not torch and grid.dtype in (mx.float32,mx.float64))
    use=use and len(grid)<=2048 and all(k is not None or v is None for k,v in zip(job["keys"],job["data"]))
    if use:
        x=grid.detach().numpy() if xp is torch else np.asarray(mx.stop_gradient(grid))
        photons=np.ascontiguousarray(x,dtype=np.float64).tobytes()
        values=op.const(_multiplet_batch(job,odd,photons,xp is not torch,harmonic))
    else:
        rows=[]
        for row,key in zip(job["data"],job["keys"]):
            if key is not None:
                row=_multiplet_frame(key)
            if row is None:
                shape=(len(grid),18 if odd else 6,2)
                rows.append(grid.new_zeros(shape) if xp is torch else xp.zeros(shape,dtype=grid.dtype))
                continue
            rows.append(_multiplet_raw(job["grid"],row[1] if odd else row[0][None],grid,job["eta"]*harmonic,xp))
            if len(row)==5:
                if odd and len(row[3]):
                    rows[-1]=rows[-1]+_retarded_confluent(row[3],row[4],grid,job["eta"]*harmonic,xp)
                if not odd and len(row[2]):
                    rows[-1]=rows[-1]+_retarded_extra(row[2],grid,job["eta"]*harmonic,xp)
        values=op.stack(rows)
    full=values.reshape(len(values),len(grid),3 if odd else 1,6,2)[:,:,:,op.index(_IPA_EXPAND)]
    return full.reshape(len(values),len(grid),*((3,3,3) if odd else (3,3)),2)


def _multiplet_linear(job,residues,xp):
    """One dipole normalization, shared by all directions and photon legs.

    The electronic moments already encode the axes, oscillator ratios
    and dark subspaces. A tensor gain could turn a symmetry-forbidden
    transition bright. Learn only the scalar oscillator sum from the
    Gram trace, normalized by the extensive initial oscillator budget.
    """
    op=_ArrayOps(xp,residues)
    n=residues.shape[1]
    nominal=np.sum(np.linspace(.03,.12,n)**2)
    strength=op.sum(residues*op.eye(3),(1,2,3))/op.const(3.*nominal*job["sizes"])+1.e-20
    dc=job["dc"]
    alpha=op.const(dc[:,_IPA_EXPAND].reshape(-1,3,3))
    return dict(multiplet=job,strength=strength,alpha=alpha*strength[:,None,None],active=op.const(job["active"])>0.,
                complete=bool(job["active"].all()))


def _multiplet_rpa(pack,grid,xp,harmonic=1):
    y=_multiplet_reduced(pack["multiplet"],grid,False,xp,harmonic)
    scale=pack["strength"][:,None,None,None]
    return tuple(scale*y[...,j] for j in range(2))


def _multiplet_shg(pack,grid,drive,xp):
    """Dress the same electronic vertex three times. Only two scalar
    sectors remain free after degenerate-input exchange: the completely
    symmetric part and its orthogonal complement. The latter has zero
    static weight, so its gain cannot violate the Kleinman identity.
    """
    y=_multiplet_reduced(pack["multiplet"],grid,True,xp)
    t=pack["strength"]
    a=y*(t*xp.sqrt(t))[:,None,None,None,None,None]
    if drive is not None:
        s=(a+xp.swapaxes(a,2,3)+xp.swapaxes(a,2,4))*(1./3.)
        even=xp.mean(drive[:,::2],axis=1)
        odd=xp.mean(drive[:,1::2],axis=1) if drive.shape[1]>1 else even
        a=a+xp.tanh(even)[:,None,None,None,None,None]*s+xp.tanh(odd)[:,None,None,None,None,None]*(a-s)
    return a


def _optical_krylov_packets(x, mass, dyad, n):
    """Real positive Stieltjes quadrature on the bounded inverse-energy axis.

    mass is a normalized scalar measure. dyad is its unit-trace conditional
    Cartesian orientation, packed in six entries. Project the latter with
    squared Ritz coordinates, never with signed interpolation weights.
    The trace quadrature integrates scalar polynomials up to degree 2n-1.
    Anisotropic matrix elements do not share this scalar error estimate.
    """
    if len(x)<=n:
        return x,mass,dyad
    # Hierarchical Gauss reduction preserves these scalar moments at each
    # merge. Limit the live basis even on very dense electronic meshes.
    tile = max(4096, (2<<20)//n)
    if len(x)>tile:
        groups = []
        for j in range(0,len(x),tile):
            ids = slice(j,j+tile)
            z = mass[ids].sum()
            if z>0.:
                a,b,c = _optical_krylov_packets(x[ids],mass[ids]/z,dyad[ids],n)
                groups.append((a,z*b,c))
        data = [np.concatenate(seq,axis=0) for seq in zip(*groups)]
        return _optical_krylov_packets(*data,n)
    V = np.empty((n,len(x)),np.float64)
    A = np.zeros((n,n),np.float64)
    V[0] = np.sqrt(mass)
    for j in range(n):
        z = x*V[j]
        A[j,j] = V[j]@z
        if j==n-1:
            break
        z -= A[j,j]*V[j]
        if j:
            z -= A[j,j-1]*V[j-1]
        # Reorthogonalize, including the last direction. Tiny oscillator
        # strengths otherwise produce duplicate poles in nearby multiplets.
        Q = V[:j+1]
        z -= (Q@z)@Q
        beta = np.linalg.norm(z)
        if beta<=128.*np.finfo(np.float64).eps:
            break
        A[j+1,j] = A[j,j+1] = beta
        V[j+1] = z/beta
    k = j+1
    d,U = np.linalg.eigh(A[:k,:k])
    d = np.clip(d[::-1],x.min(),x.max())
    weights = U[0,::-1]**2
    U = U[:,::-1].T@V[:k]
    return d,weights/weights.sum(),(U*U)@dyad


def _optical_stieltjes(transition_ev, dipoles, n):
    """Condition the student on energies and polarization, not IPA amplitudes.

    This transformation only touches a frozen electronic eigenspace, on
    the CPU, once per archive row. There is no AS vertex or label input.
    Isolated degeneracies are integrated before constructing the Krylov
    sequence. A Ritz vector at a multiple root is not a physical dipole.
    """
    t = np.asarray(transition_ev,np.float64)
    r = np.asarray(dipoles,np.float64)
    if len(t)==0:
        return None
    order = np.argsort(t,kind="stable")
    t,r = t[order],r[order]
    head = np.r_[0,np.flatnonzero(np.diff(t)>1.e-10*np.maximum(t[:-1],1.))+1]
    if len(head)!=len(t):
        t = np.add.reduceat(t,head)/np.diff(np.r_[head,len(t)])
        r = np.add.reduceat(r,head,axis=0)
    trace = r[:,0]+r[:,3]+r[:,5]
    ok = trace>0.
    if not ok.any():
        return None
    w = trace[ok]/t[ok]
    w /= w.sum()
    mat = r[ok]/trace[ok,None]
    t = t[ok]
    # Map high interband energies to the origin without an energy cutoff.
    pivot = min(8.,math.sqrt(8.*t[0]))
    if len(t)>n:
        x,w,mat = _optical_krylov_packets(1./(1.+(t/pivot)**2),w,mat,n)
        t = pivot*np.sqrt(1./x-1.)
    d = np.zeros((n,3,3))
    d[:len(t)] = 3.*mat[:,_IPA_EXPAND].reshape(-1,3,3)
    v,u = np.linalg.eigh(d)
    if np.any(v < -1.e-8):
        raise ValueError("Invalid conditional dipole dyad")
    root = (u*np.sqrt(np.maximum(v,0.))[:,None,:])@u.swapaxes(-2,-1)
    # Padded entries have no oscillator strength and no angular projection.
    return np.pad(t,(0,n-len(t)),mode="edge"),np.pad(w,(0,n-len(t))),root


@functools.lru_cache(maxsize=2048)
def _optical_stieltjes_view(path,group,stat,n):
    if _ipa_index_file(path)!=stat:
        raise ValueError("Frozen electronic archive changed during use")
    with h5py.File(path,"r") as h:
        f = h[group]
        return _optical_stieltjes(f["energy"][:],f["linear"][:],n)


def _optical_packet_job(rows, cfg, *, screened=False):
    # The microscopic pole table already diagonalizes the Hartree
    # interaction. Compressing the bare table instead would reintroduce
    # the unscreened resonance at the residual stage. Pretraining stays
    # strictly independent-particle, including the energy support.
    if screened and any(q.collective is None for q in rows):
        raise ValueError("Missing microscopic collective poles")
    if getattr(cfg,"optical_pole_model","continuum") in ("multiplet","resolvent"):
        return _multiplet_job(rows,cfg,screened)
    if getattr(cfg,"optical_pole_model","continuum")!="stieltjes":
        return None
    n = 2*int(cfg.optics_poles)
    if not 4<=n<=128:
        raise ValueError("Use 2 to 64 coefficient channels for the compact optical student")
    data = []
    for tag in rows:
        if tag.gap<=_IPA_DEG_EV or getattr(tag,"thermal",False):
            item = None
        else:
            source=_ipa_table_key(tag,screened)
            q=tag.collective if screened else tag
            item=(_optical_stieltjes_view(*source,n) if source is not None
                  else _optical_stieltjes(q.energy,q.linear,n))
        active = item is not None
        if item is None:
            # Retain the standard continuum path for metals and empty frames.
            item = np.ones(n),np.full(n,1./n),np.zeros((n,3,3))
        electrons = tag.occupied*(1 if tag.spinor else 2)
        data.append((*item,electrons/(len(tag.pose)-3),active))
    if not any(q[-1] for q in data):
        return None
    pack = [np.stack(x) for x in zip(*data)]
    return (*pack,float(cfg.optical_eta_ipa_ev))


def _packet_linear(job, residues, xp):
    """Normalize the dipole response by its energy-weighted oscillator sum.

    In a complete local Hamiltonian the trace mean of the numerator is
    Ne*hbar^2/m times the Coulomb factor. In a projected space the trace
    can differ in either direction. Learn that fraction, without imposing
    the bare-electron sum on a pseudopotential or a truncated basis.
    """
    if job is None:
        return None
    if isinstance(job,dict):
        return _multiplet_linear(job,residues,xp)
    a = _ArrayOps(xp,residues)
    t,w,root,density,active,eta = job
    p = residues.shape[1]
    # Evaluate the inverse sum on the actual reduced poles (units eV^-2).
    base = np.mean(np.linspace(.03,.12,p)**2)
    trk = density*COULOMB_EV_ANGSTROM*_EPC_HBAR2_ME/(base*np.sum(w*t*t,axis=1))
    strength = a.sum(residues*a.eye(3),(-1,-2,1))*(1./(3.*p))*a.const(trk)
    t,w,root = map(a.const,(t,w,root))
    dyad = root@root
    gram = dyad*(strength[:,None]*w)[:,:,None,None]
    static = a.sum(gram/(1.+(eta/t)**2)[:,:,None,None],1)
    return dict(energy=t,mass=w,root=root,dyad=dyad,gram=gram,alpha=static,
                active=a.const(active)>0,complete=bool(np.all(active)),eta=eta)


def _packet_kernel(t, grid, eta, multiple, xp):
    # Each member is retarded in z = photon energy + i eta, even for
    # negative multiples. No grid-dependent damping or negative widths.
    u = t[:,None,:]
    x,y = u-grid[None,:,None]*multiple,eta*multiple
    f = u/(x*x+y*y)
    return _bstack((x*f,y*f),-1,xp)


def _packet_rpa(pack, grid, xp, harmonic=1):
    if "multiplet" in pack:
        return _multiplet_rpa(pack,grid,xp,harmonic)
    # Average the two analytic roots. Use the same Gram at all frequencies.
    t,eta = pack["energy"],pack["eta"]
    f = .5*(_packet_kernel(t,grid,eta,harmonic,xp)+_packet_kernel(t,grid,eta,-harmonic,xp))
    b,n = t.shape
    g = pack["gram"].reshape(b,n,9)
    return tuple((f[...,i]@g).reshape(b,-1,3,3) for i in range(2))


def _packet_select(pack, value, ordinary, xp):
    if ordinary is None:
        return value
    return xp.where(pack["active"].reshape((len(value),)+(1,)*(value.ndim-1)),value,ordinary)


def _packet_shg(pack, grid, coeff, drive, xp):
    """Retarded sum-over-states ansatz with linear cost in the node count.

    For positive pair energies T let R_a=T/(T-a*z). Contract a separable
    transition vertex between two bright dipole spaces with R_a R_b,
    for (a,b)=(2,1),(-1,1),(-1,-2). Reverse both outer legs on exchanging
    the intermediate states, then symmetrize the two identical photons.
    No complex conjugation is applied to a frequency denominator. The
    lossless DC value averages all six permutations by construction.

    A second, signed diagonal vertex describes the permanent dipole change.
    At equal intermediate energies the symmetric and mixed-sector kernels
    reduce to K1*K2 and 2*(K1-K2)/3 with K_a=(R_a+R_-a)/2. Both terms
    are odd under inversion. No SHG-derived constant enters the basis.
    """
    op = _ArrayOps(xp,grid)
    t,eta = pack["energy"],pack["eta"]
    b,n = t.shape
    p = coeff.shape[1]
    # Two quadrature nodes per independent tensor channel.
    rep = op.index(np.arange(n)//2)
    vertex = (coeff[:,:,0]+coeff[:,:,1])[:,rep]
    w,dyad = pack["mass"],pack["dyad"]
    R = op.stack([_packet_kernel(t,grid,eta,r,xp) for r in (2.,1.,-1.,-2.)],1)
    # A dipole weight carries one square root per external leg. Share
    # the incoming manifold across the separable vertices. The learned
    # vertex is extensive, both the dyads and their masses are intensive.
    y = xp.einsum("bpia,bpjav->bpijv",dyad,vertex)
    source = op.concat(((dyad*w[:,:,None,None]).reshape(b,n,9),
                       y.reshape(b,n,27)*xp.sqrt(w*(p*.5))[:,:,None]),2)
    left = R.reshape(b,-1,n,2)
    z = op.stack([left[...,i]@source for i in (0,1)],-1).reshape(b,4,-1,36,2)
    L,Y = z[...,:9,:].reshape(b,4,-1,3,3,2),z[...,9:,:].reshape(b,4,-1,9,3,2)
    def product(i,j):
        a,c = Y[:,i],xp.swapaxes(L[:,j],2,3)
        x,v = a[...,0],a[...,1]
        r,s = c[...,0],c[...,1]
        return op.stack((x@r-v@s,x@s+v@r),-1).reshape(b,-1,3,3,3,2)
    def pair(i,j):
        return product(i,j)+xp.swapaxes(product(j,i),2,4)
    total = pair(0,1)+xp.swapaxes(pair(2,1),2,3)
    total = total+xp.swapaxes(xp.swapaxes(pair(2,3),3,4),2,3)
    value = (total+xp.swapaxes(total,3,4))*(1./12.)
    if drive is not None:
        a = pack["root"]
        M = a[:,:,None]@vertex@a[:,:,None]
        sym = (_symmetrize_rank3 if xp is torch else _mlx_symmetrize_rank3)(M)
        k1,k2 = .5*(R[:,1]+R[:,2]),.5*(R[:,0]+R[:,3])
        d = ((w*p)*xp.tanh(drive[:,rep]))[:,None,:,None]
        A = _bmul(k1,k2,xp)*d
        B = (k1-k2)*((2./3.)*d)
        value = value+xp.einsum("bfpc,bpijk->bfijkc",A,sym)+xp.einsum("bfpc,bpijk->bfijkc",B,M-sym)
    return value


def _observed_photon_grid(batch, name, grid):
    """Use the unrounded archive abscissae on solvers with wide accumulators.

    A narrowed energy changes a near-resonant denominator at first order in
    delta(omega)/eta. Do not reconstruct grids from a fitted spacing. Explicit
    user photon probes bypass this label-grid adapter.
    """
    like=batch.positions
    value=torch.as_tensor(grid,dtype=like.dtype,device=like.device)
    value=value.reshape(-1) if value.ndim<=1 else value[0].reshape(-1)
    if not _epc_guard_digits(like,torch):return value
    original=None
    for record in _quantum_records(batch) or ():
        axis=(getattr(record,"photon_axes",None) or {}).get(name)
        if axis is None or axis is original:continue
        if original is not None and not np.array_equal(axis,original):
            raise ValueError(f"Incompatible full-precision {name} photon grids in one batch")
        original=axis
    if original is not None:
        axis=torch.from_numpy(original if original.flags.writeable else original.copy())
        if torch.equal(axis.float(),value):return axis
    return value


def _request_photon_grids(grids, like, frozen):
    """Retain requested coordinates up to the precision of each solver."""
    dtype=torch.float64 if frozen and _epc_guard_digits(like,torch) else like.dtype
    return {k:torch.as_tensor(v,dtype=dtype,device=like.device).reshape(-1)
            for k,v in grids.items() if v is not None}


def _ipa_cached_job(batch, mode, training, cfg):
    count = _batch_num_graphs(batch)
    job = _ipa_job(batch, mode, training, cfg.shg_energy_reference, count)
    if mode == "joint_diff" or cfg.optical_local_dipoles or np.any(job["shg"]):
        raise ValueError("Use online IPA for electronic gradients, learned dipoles or shifted SHG")
    records = _quantum_records(batch)
    if not records or len(records) != count:
        raise ValueError("Frozen IPA requires one electronic frame for every structure")
    z = _mlx_numpy_of(batch.atomic_numbers).reshape(-1)
    x = _mlx_numpy_of(batch.positions)
    cells = _mlx_numpy_of(batch.cell).reshape(count, 3, 3)
    axes = _mlx_numpy_of(batch.pbc).reshape(count, 3)
    rows = []
    ptr = _mlx_numpy_of(batch.ptr).reshape(-1)
    for i, rec in enumerate(records):
        q = rec.transitions
        if q is None:
            raise ValueError(f"Missing frozen IPA frame in row {i}")
        sl = slice(ptr[i], ptr[i+1])
        pose = FrozenOpticalTransitions.geometry(z[sl], x[sl], cells[i], axes[i])
        requested = _ipa_shg_rule(cfg)
        if (requested!="auto" and np.any(axes[i]) and not getattr(q,"thermal",False)
                and requested!=getattr(q,"shg_quadrature","product")):
            raise ValueError(f"Incompatible SHG quadrature in frozen frame {i}. Use auto or rebuild the electronic archive.")
        if (q.pose.shape != pose.shape or not np.allclose(pose, q.pose, rtol=2.e-6, atol=2.e-6)
                or q.occupied != rec.inputs.get("n_occupied") or q.spinor != bool(cfg.enable_soc)
                or (np.any(axes[i]) and getattr(cfg,"optical_mesh_policy","fixed")!="archive"
                    and _ipa_mesh_shape(q.mesh,axes[i])!=_ipa_mesh_shape(cfg.optical_k_grid,axes[i]))
                or cfg.optical_eta_ipa_ev*math.exp(-2.) < q.min_eta*(1.-1.e-7)):
            raise ValueError(f"Incompatible or stale optical frame in row {i}. Rebuild it from the electronic source.")
        if (getattr(cfg,"optical_microscopic_fields",False) and mode!="pretrain"
                and (q.collective is None or cfg.optical_local_fields)):
            raise ValueError(f"Missing microscopic vertices or duplicate field screening in row {i}")
        rows.append(q)
    policy = getattr(cfg, "optical_axis_policy", "prior")
    pair = getattr(cfg,"optical_pair_model","none")
    if pair != "none":
        frames = []
        for i,(q,record) in enumerate(zip(rows,records)):
            t = getattr(record,"electron_hole",None)
            if (t is None or t.pose.shape!=q.pose.shape or
                   not np.allclose(t.pose,q.pose,rtol=2.e-6,atol=2.e-6)):
                raise ValueError(f"Missing or incompatible electron-hole frame in row {i}")
            if pair=="orbital":
                _orbital_screening_check(q,t)
            frames.append(t)
        job.update(electron_hole=frames,pair_model=pair,pair_span=getattr(cfg,"optical_pair_span_ev",.1))
    if policy != "prior":
        job["energy_axes"] = (_ipa_energy_axes(rows,job.get("electron_hole")), policy=="calibrate")
        if pair in ("variational","projected","orbital"):
            job["energy_axes"]+=(_eh_variational_reference(rows,frames,orbital=pair=="orbital"),)
    screened = getattr(cfg,"optical_microscopic_fields",False) and mode!="pretrain"
    return dict(job,frozen_rows=rows,packets=_optical_packet_job(rows,cfg,screened=screened))


def _ipa_box_quadrature(points,hot,cell,pbc,mesh,read_dipoles,chunk):
    """Nested quadrature around sharply varying interband projectors.

    Use the variation of the positive static oscillator moment to trace
    extended valleys. A single peak witness alone misses the sides of a
    line of near-degenerate states. Each test and child weight includes
    its own reciprocal volume. No weight is left behind at a split node.
    """
    mask=np.asarray(pbc,bool)
    B=_epc_reciprocal(cell,mask)[mask]/mesh
    d=len(B)
    signs=np.array(list(itertools.product((-1.,1.),repeat=d)))
    gauss=signs*np.sqrt(1./3.)
    vertices=.5*signs@B
    parents=np.array(list(hot))
    nodes=[points[[i for i in range(len(points)) if i not in hot]]]
    masses=[np.ones(len(nodes[0]))]
    sub=np.zeros((len(parents),d))
    w=.5
    marked={}
    A=cell[mask]
    for i,sites in hot.items():
        for s,m in sites:
            if m>1.:
                marked.setdefault(i,[]).append((s@A.T*(mesh/(2.*np.pi)),m))
    integrated=0.
    budget=0.
    while len(parents):
        forced=np.zeros(len(parents),bool)
        for i,sites in marked.items():
            active=[v for v,m in sites if m*w>.5]
            if active:
                idx=np.flatnonzero(parents==i)
                for v in active:
                    forced[idx]|=np.max(np.abs(sub[idx]-v),axis=1)<=w+2.e-12
        test=np.flatnonzero(~forced)
        if len(test):
            p=points[parents[test]]
            uv=sub[test,None]+w*gauss
            q=np.zeros((len(p),len(gauss),3))
            q[:,:,mask]=uv/mesh
            q=((p[:,None]+q+.5)%1.-.5).reshape(-1,3)
            mass=w**d
            y=[]
            strength=[]
            for start in range(0,len(q),chunk):
                r,t=read_dipoles(q[start:start+chunk])
                u=r.reshape(len(r),-1,3)
                t=t.reshape(len(r),-1,1)
                g=u.conj().transpose(0,2,1)@np.divide(u,t,out=np.zeros_like(u),where=t>_IPA_DEG_EV)
                y.append(g.real)
                strength.append(_orbital_mixing(vertices*(2.*w),r))
            block=np.concatenate(y).reshape(len(test),len(gauss),-1)
            coupling=np.concatenate(strength).reshape(len(test),-1).max(1)
            norm=np.linalg.norm
            central=block.mean(1,keepdims=True)
            sig=norm(central[:,0],axis=1)
            spread=norm(block-central,axis=(1,2))/math.sqrt(len(gauss))
            rel=np.divide(spread,sig,out=np.zeros_like(spread),where=sig>0.)
            # GL2 integrates cubics. The fourth variation is the first
            # unresolved term. Use it as a monitor, not a rigorous error
            # bound. Integrate absolute variation *before* selecting
            # cells so a dark selection rule does not chase a relative
            # error all the way down to a point of zero oscillator weight.
            weight=sig*(mass*len(gauss))
            estimate=weight*np.minimum(1.,(rel*.5)**4)
            again=(coupling>.55)&(rel>1.e-10)
            # A spent parent does not fund its children's error budget.
            # Count only mass already accepted at this level or higher.
            error=estimate-2.e-3*weight
            error[again]=0.
            limit=max(0.,2.e-3*integrated-budget)
            if error.sum()>limit:
                rank=np.argsort(error)
                ordered=np.cumsum(error[rank])
                cut=np.flatnonzero(ordered>limit)
                if len(cut):
                    again|=error>=error[rank[cut[0]]]*(1.-1.e-9)
            budget+=estimate[~again].sum()
            integrated+=weight[~again].sum()
            forced[test[again]]=True
            keep=q.reshape(len(test),-1,3)[~again].reshape(-1,3)
            nodes.append(keep)
            masses.append(np.full(len(keep),mass))
        if not forced.any():break
        w*=.5
        if w<1.e-12:raise FloatingPointError("Optical subdivision cannot resolve a crossing")
        parents=np.repeat(parents[forced],len(signs))
        sub=(sub[forced,None]+w*signs).reshape(-1,d)
    weights=np.concatenate(masses)
    if abs(weights.sum()/len(points)-1.)>1.e-11 or not (weights>0.).all():
        raise ArithmeticError("Invalid optical subcell measure")
    return np.concatenate(nodes),weights


def _ipa_active_cells(points,probes,cell,pbc,mesh,read_dipoles,chunk):
    """Positive quadrature from projector variation and a second DC rule.

    A sharp interband pole can fall right on a *boundary* of the uniform
    grid. Test the vertices, not just the centres. A translated rule on
    every vertex coset has the same cell weights as the midpoint rule.
    Its difference probes missed low-energy spectral weight. This is a
    convergence monitor for the static moment, not a certified error at
    every finite frequency.
    """
    mask=np.asarray(pbc,bool)
    A=cell[mask]
    d=len(A)
    B=_epc_reciprocal(cell,mask)[mask]/mesh
    vertices=.5*np.array(list(itertools.product((-1.,1.),repeat=d)))@B
    hot={}
    def torus(x):
        return (x+.5)%1.-.5
    def channel(q):
        r,t=read_dipoles(q)
        # Positive inverse-energy moment in Cartesian units per node.
        # Keep its tensor structure when deciding what needs refinement.
        u=r.reshape(len(r),-1,3)
        w=t.reshape(len(r),-1,1)
        y=u.conj().transpose(0,2,1)@np.divide(u,w,out=np.zeros_like(u),where=w>_IPA_DEG_EV)
        return r,y.real
    centre=[]
    for start in range(0,len(points),chunk):
        r,Y=channel(points[start:start+chunk])
        centre.append(Y)
        m=_orbital_mixing(vertices,r)
        for j in np.flatnonzero(m>=1.-1.e-10):
            hot.setdefault(start+j,[]).append((np.zeros(3),float(m[j])))
    centre=np.concatenate(centre)
    dq=np.zeros_like(vertices)
    dq[:,mask]=vertices@A.T/(2.*np.pi)
    corners=torus(points[:,None]+dq)
    key=np.rint(corners.reshape(-1,3)*1.e12).astype(np.int64)%10**12
    _,where,groups=np.unique(key,axis=0,return_index=True,return_inverse=True)
    q=corners.reshape(-1,3)[where]
    vertex_parents=[[] for _ in q]
    for ix,g in enumerate(groups.reshape(-1)):
        vertex_parents[g].append(ix)
    Y=[]
    for start in range(0,len(q),chunk):
        r,block=channel(q[start:start+chunk])
        Y.append(block)
        # Bound every corner-to-opposite-corner displacement by twice
        # the support function. A strong vertex touches multiple cells.
        scores=_orbital_mixing(2.*vertices,r)
        for j in np.flatnonzero(scores>=1.-1.e-10):
            for z in vertex_parents[start+j]:
                i,l=divmod(int(z),len(vertices))
                w=_orbital_mixing(vertices-vertices[l],r[j:j+1])[0]
                if w>=1.-1.e-10:
                    hot.setdefault(i,[]).append((vertices[l],float(w)))
    shadow=np.concatenate(Y)[groups.reshape(len(points),-1)].mean(1)
    # A direct extremum can lie on a face, on a lattice seam, or
    # between vertices. Assign it to each incident box on the torus.
    q=np.unique(torus(np.asarray(probes)).round(13),axis=0)
    frac=(q[:,mask]+.5)*mesh-.5
    use=np.max(abs(frac-np.rint(frac)),axis=1)>1.e-10
    if use.any():
        q,frac=q[use],frac[use]
        shift=np.array(list(itertools.product((0,1),repeat=d)))
        a=np.floor(frac[:,None,:])+shift[None]
        delta=frac[:,None]-a
        offset=delta@B
        belongs=np.max(np.abs(delta),axis=2)<=.5+2.e-12
        index={}
        for j,key in enumerate(np.rint((points[:,mask]+.5)*mesh-.5).astype(int)%mesh):
            index.setdefault(tuple(key),[]).append(j)
        for start in range(0,len(q),chunk):
            v,_=channel(q[start:start+chunk])
            for l,r in enumerate(v):
                i=start+l
                for j in np.flatnonzero(belongs[i]):
                    key=tuple(np.rint(a[i,j]).astype(int)%mesh)
                    if key not in index:
                        continue
                    s=offset[i,j]
                    m=_orbital_mixing(vertices-s,r[None])[0]
                    if m>=1.-1.e-10:
                        for parent in index[key]:
                            hot.setdefault(parent,[]).append((s.copy(),float(m)))
    delta=shadow-centre
    norm=np.linalg.norm
    target=1.e-3*min(norm(centre.sum(0)),norm(shadow.sum(0)))
    # Do not destroy global cancellation on a well resolved torus.
    if hot or norm(delta.sum(0))>target:
        error=norm(delta,axis=(1,2))
        if hot:error[list(hot)]=0.
        # Equal-error cells in a star must be treated alike.
        order=np.argsort(error)
        cutoff=np.searchsorted(np.cumsum(error[order]),target,side="right")
        if cutoff<len(order):
            for i in np.flatnonzero(error>=error[order[cutoff]]*(1.-1.e-9)):
                hot.setdefault(i,[]).append((np.zeros(3),.5))
    return vertices,hot


def _ipa_subcells(points,probes,cell,pbc,mesh,read_dipoles,chunk):
    """Positive, locally normalized rules re-evaluated in the live Hamiltonian.

    The subdivision is a discrete quadrature decision. Its nodes carry
    the full derivative of the Hamiltonian, overlaps and dipoles.
    """
    _,hot=_ipa_active_cells(points,probes,cell,pbc,mesh,read_dipoles,chunk)
    if not hot:return None
    mask=np.asarray(pbc,bool)
    A=cell[mask]
    d=len(A)
    if d>1:
        return _ipa_box_quadrature(points,hot,cell,pbc,mesh,read_dipoles,chunk)
    plain=[i for i in range(len(points)) if i not in hot]
    pieces=[points[plain]]
    masses=[np.ones(len(plain))]
    for i,sites in hot.items():
        resolved=[]
        for s,m in sorted(sites,key=lambda x:-x[1]):
            u=s@A.T*(mesh/(2.*np.pi))
            if not any(np.max(abs(u-v[0]))<1.e-10 for v in resolved):
                resolved.append((u,m))
        # In a wire use the exact interval on each side of an apex,
        # with geometric radial refinement at sharp avoided crossings.
        line=sorted((np.clip(u[0],-.5,.5),m)for u,m in resolved)
        x=np.array([v for v,m in line])
        sides=np.r_[-.5,.5*(x[1:]+x[:-1]),.5]
        nodes=[]
        weights=[]
        for j,(v,m) in enumerate(line):
            cone=sides[j:j+2]-v
            cone=cone[abs(cone)>1.e-14]
            q,g=_orbital_cell_quadrature(cone[:,None,None],m,(8,2))
            nodes.append(q+v)
            weights.append(g*(sides[j+1]-sides[j]))
        dx,w=np.concatenate(nodes),np.concatenate(weights)
        if abs(w.sum()-1.)>1.e-11 or not (w>0.).all():
            raise ArithmeticError("Invalid optical subcell measure")
        dq=np.zeros((len(w),3))
        dq[:,mask]=dx/mesh
        pieces.append((points[i]+dq+.5)%1.-.5)
        masses.append(w)
    return np.concatenate(pieces),np.concatenate(masses)
