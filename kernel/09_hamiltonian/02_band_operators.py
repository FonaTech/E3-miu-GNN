

@dataclass(frozen=True)
class ProjectedBandOperator(_ProjectedOpticalTeacher):
    """Optional, linear final-layer fit to signed H and <r> operator blocks.

    This is a calibration teacher for data sets with a *common orthonormal*
    radial gauge, not a second message-passing network. The design matrix is
    geometry only. A single chemistry map and one ridge solve cover all
    bond types. No spectrum, eigenvector, gap or held-out row enters the fit.
    """
    shells: tuple
    radius: float
    masks: np.ndarray
    atomic: np.ndarray
    centre: np.ndarray
    axes: np.ndarray
    powers: np.ndarray
    axial: np.ndarray
    polar: np.ndarray

    @classmethod
    def fit(cls, handle, *, radius=5., degree=5, ridge=1.e-5):
        if not 1 <= degree <= 6 or not 0. < ridge < 1.:
            raise ValueError("Use degree 1 to 6 and 0 < ridge < 1")
        shells,masks,atomic,rows = _pao_training(handle,radius)
        blocks = []
        for z,a,b,edges,v in rows:
            x,Q,gate,r,_,mass = _pao_frame(z,a,b,edges,radius,torch)
            src = edges[:,0]
            blocks.append((x,Q,gate,r,mass,z[src],v[src],v[len(z):]))
        if not blocks:
            raise ValueError("Use the one-site scalar and dipole heads for isolated atoms without any bonds")
        x,Q,gate,r,mass,z,on,off = [np.concatenate(v) for v in zip(*blocks)]
        centre = x.mean(0)
        _,sing,U = np.linalg.svd((x-centre)/math.sqrt(len(x)), full_matrices=False)
        rank = min(6, int((sing > 1.e-3).sum()))
        axes = U[:rank].T/sing[:rank]
        powers = np.array(list(itertools.combinations_with_replacement(range(rank+1),degree)))
        features = _pao_design(torch.from_numpy(x), centre, axes, powers, torch).numpy()
        # Solve weighted blocks in their local frames. In particular, never
        # divide a target by a hopping cutoff, or by a vanishing tilt.
        y = torch.as_tensor(np.stack([on-atomic[z], off], 1),dtype=torch.float64)
        local = _pao_rotate(y, torch.from_numpy(Q).mT, shells, torch)
        mirror = torch.diag(local.new_tensor([1.,1.,-1.]))
        local = .5*(local+_pao_rotate(local, mirror[None].expand(len(x),3,3), shells, torch))
        axial = torch.zeros_like(local)
        # Exact azimuthal average. Even the d-X-d sector has |m| <= 5.
        for theta in np.arange(6)*(math.pi/3.):
            c,s = math.cos(theta), math.sin(theta)
            q = local.new_tensor([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
            axial += _pao_rotate(local,q[None].expand(len(x),3,3),shells,torch)/6.
        def fit(target, factor):
            result = []
            for j, strength in enumerate((mass/(mass+.01), r)):
                design = features*(strength*factor)[:,None]
                l,b,rt = np.linalg.svd(design, full_matrices=False)
                # Spectral trust region estimated solely on training operators.
                # Partition by physical unit. Never compare eV to angstrom or
                # divide by an individual near-zero bond envelope. A field
                # with unresolved directions raises a common ridge floor.
                rhs = target[:,j].reshape(len(x),4,-1)
                projection = l.T@rhs.reshape(len(x),-1)
                projected = projection.reshape(len(b),4,-1)
                strengths = max(1., np.linalg.norm(design[:,0]))
                damping = ridge*strengths
                for group in (slice(0,1),slice(1,None)):
                    observed = np.linalg.norm(rhs[:,group])
                    if not observed:
                        continue
                    energy = np.linalg.norm(projected[:,group],axis=(1,2))
                    radius_c = math.sqrt(len(powers))*observed/strengths
                    def norm(alpha):
                        return np.linalg.norm(energy*b/(b*b+alpha*alpha))
                    if norm(damping)>radius_c:
                        lo, hi = damping, max(b[0],damping)
                        while norm(hi)>radius_c:
                            hi *= 2.
                        for _ in range(40):
                            mid = math.sqrt(lo*hi)
                            if norm(mid)>radius_c:
                                lo = mid
                            else:
                                hi = mid
                        damping = hi
                inv = b/(b*b+damping**2)
                result.append((rt.T*inv)@projection)
            return np.stack(result,axis=1).reshape(len(powers),-1)
        return cls(shells,float(radius),masks,atomic,centre,axes,powers,
                   fit(axial.numpy(),1.),fit((local-axial).numpy(),gate))

    def fingerprint(self):
        digest = hashlib.sha256(repr((self.shells,self.radius)).encode())
        for x in (self.masks,self.atomic,self.centre,self.axes,self.powers,self.axial,self.polar):
            digest.update(np.ascontiguousarray(x,dtype="<f8"))
        return digest.hexdigest()

    def save(self, destination):
        """Save numbers only. The SHA binds the orbital order as well as the fit."""
        np.savez_compressed(destination, schema="e3mu-pao-v1", sha256=self.fingerprint(), **vars(self))

    @classmethod
    def load(cls, source):
        with np.load(source, allow_pickle=False) as z:
            if str(z["schema"])!="e3mu-pao-v1":
                raise ValueError("Unknown projected operator schema")
            item = cls(tuple(map(int,z["shells"])), float(z["radius"]),
                       *(z[key] for key in ("masks","atomic","centre","axes","powers","axial","polar")))
            if str(z["sha256"])!=item.fingerprint():
                raise ValueError("Projected operator digest mismatch")
        d = sum(2*l+1 for l in item.shells)
        if (not d or any(l not in (0,1,2) or item.shells.count(l)>(4,3,3)[l] for l in item.shells)
                or not 0.<item.radius<float("inf")
                or item.masks.shape!=(119,d) or item.masks.dtype.kind!="b"
                or item.atomic.shape!=(119,4,d,d)
                or item.centre.shape!=(8+2*_SHELL_DESCRIPTOR_SIZE,)
                or item.axes.ndim!=2 or item.axes.shape[0]!=len(item.centre)
                or item.powers.ndim!=2 or not item.powers.size or item.powers.dtype.kind not in "iu"
                or item.powers.min()<0 or item.powers.max()>item.axes.shape[1]
                or item.axial.shape != item.polar.shape or item.polar.shape!=(len(item.powers),8*d*d)
                or not all(np.isfinite(v).all() for v in
                           (item.atomic, item.axes, item.centre, item.axial, item.polar))):
            raise ValueError("Invalid projected operator layout")
        return item

    def blocks(self, numbers, positions, cell, edges, reverse, xp=torch):
        op = _ArrayOps(xp,positions)
        z = np.asarray(numbers,dtype=np.int64)
        if np.any((z<1)|(z>=len(self.masks))) or not self.masks[z].any(1).all():
            raise ValueError("Missing orbital basis. Supply training operators for all species first.")
        centre = op.const(self.atomic[z])
        if not len(edges):
            return centre + xp.sum(positions)*0.
        x,Q,g,r,w,_ = _pao_frame(z,positions,cell,edges,self.radius,xp)
        B = _pao_design(x,self.centre,self.axes,self.powers,xp)
        raw = B@op.const(self.axial)+(B*g[:,None])@op.const(self.polar)
        d = centre.shape[-1]
        p = _pao_rotate(raw.reshape(len(B),2,4,d,d),Q,self.shells,xp)
        on = centre + op.scatter(w[:,None,None,None]*p[:,0],op.index(edges[:,0]),len(z))
        t = p[:,1]*r[:,None,None,None]
        return op.concat((op.sym(on), .5*(t+op.T(t[op.index(reverse)]))), 0)


@functools.lru_cache(maxsize=5)
def _pao_paths(n):
    """Compressed symmetric tensors: deletion of x, y or z from each degree-n monomial."""
    powers = lambda k: tuple(itertools.combinations_with_replacement(range(3),k))
    parent = {p:i for i,p in enumerate(powers(n-1))}
    terms = powers(n)
    def remove(p,d):
        if d not in p:
            return -1
        i = p.index(d)
        return parent[p[:i]+p[i+1:]]
    ids = np.array([[remove(p,d) for d in range(3)] for p in terms])
    return (np.array([parent[p[:-1]] for p in terms]), np.array([p[-1] for p in terms]),
            np.maximum(ids,0), (ids>=0).astype(float))


def _pao_channels(z, xyz, cell, edges, radius, order, xp):
    """Local multipoles in a bond chart. Only O(2) intertwiners can leave this chart.

    At each endpoint, contract the neighbour moments with
    ((n+i t) dot d)^m (u dot d)^(l-m), where u is the bond axis.
    Store real/imaginary parts together. They acquire matching phases in the
    angular reconstruction. No azimuthal direction is defined by a small
    vector and no neighbour-of-neighbour edge list is materialized.
    """
    op = _ArrayOps(xp,xyz)
    ii,jj = edges[:,:2].T
    a,b = op.index(ii),op.index(jj)
    v = xyz[b]+op.const(edges[:,2:])@cell-xyz[a]
    r = xp.sqrt(op.floor(op.sum(v*v,1),1.e-20))
    u = _bond_axis(v,r,xp)
    axis = op.eye(3)[op.stop(xp.argmin(xp.abs(u),axis=1))]
    normal = axis-u*op.sum(axis*u,1)[:,None]
    normal = normal/xp.sqrt(op.sum(normal*normal,1))[:,None]
    tangent = (torch.linalg.cross if xp is torch else _mlx_xcross)(u,normal)
    Q = op.stack((u,normal,tangent),2)
    env = _c2_cutoff_unit(op.clip(r/radius,0.,1.))
    table = _neutral_shell_table()[z]
    x = r/op.const(table[ii,0]+table[jj,0])
    w = env*op.exp(-.45*x*x)
    mass = op.scatter(w,a,len(z))[a]
    weights = op.stack((w,env*op.exp(-.28*r*r),env*op.exp(-.4*x*x)*op.const(z[jj]/8.)),1)
    weights = weights/(1.+mass[:,None])
    mono = [xp.ones_like(w[:,None])]
    paths = []
    for l in range(1,max(4,order)+1):
        i,d,p,valid = _pao_paths(l)
        mono.append(mono[-1][:,op.index(i)]*u[:,op.index(d)])
        paths.append((op.index(p),op.const(valid)))
    moments = [op.scatter(t[:,:,None]*weights[:,None,:],a,len(z)) for t in mono]

    def multiply(t,axis,n):
        p,mask = paths[n]
        return op.sum(t[:,p]*mask[None]*axis[:,None,:],2)
    def contract(t,l):
        w0 = moments[l]
        return op.concat((op.sum(t[:,:,None]*w0[a],1),op.sum(t[:,:,None]*w0[b],1)),1)
    # sigma_v sends transverse powers to their complex conjugate.
    re,im = mono[0], xp.zeros_like(mono[0])
    channels,scalars = [], []
    for m in range(order+1):
        cr,ci = re,im
        real,imag = [],[]
        for l in range(m,len(moments)):
            real.append(contract(cr,l))
            if m:
                imag.append(contract(ci,l))
            if l+1<len(moments):
                cr = multiply(cr,u,l)
                if m:
                    ci = multiply(ci,u,l)
        c = op.concat(real,1)
        if m==0:
            scalars.append(1.7*c)
            channels.append((mono[0], None))
        else:
            h = op.concat(imag,1)
            norm = op.sum(c*c+h*h,1)[:,None]
            scalars.append(3.*xp.sqrt(norm+1.e-12))
            unit = 1./xp.sqrt(norm+.025**2)
            channels.append((c*unit,h*unit))
        if m<order:
            re,im = (multiply(re,normal,m)-multiply(im,tangent,m),
                     multiply(re,tangent,m)+multiply(im,normal,m))
    # m=0 can also be odd under transverse reflection. A wedge of polar
    # moments supplies that pseudoscalar without choosing a handed frame.
    cr,ci = channels[1]
    u0,h0,v0,j0 = cr[:,:6],ci[:,:6],cr[:,6:12],ci[:,6:12]
    odd = (u0[:,:,None]*j0[:,None,:]-h0[:,:,None]*v0[:,None,:]).reshape(len(v),36)
    channels.append((odd,None))
    desc = op.concat((1.5*r[:,None],x[:,None], op.const(.35*table[ii,1:]),
                      op.const(.35*table[jj,1:]),*scalars),1)
    return desc,Q,channels,env,w/xp.sqrt(mass*mass+.01)


def _pao_rotations(frame,shells, *, orbital_only=False):
    """Direct product on (one scalar + one polar vector) x orbitals x orbitals."""
    d = sum(2*l+1 for l in shells)
    angular = _orbital_harmonics()
    R = np.zeros((len(frame),d,d))
    st = 0
    for l in shells:
        T,n = angular[l],2*l+1
        if l==0:
            D = 1.
        elif l==1:
            D = T@frame@T.T
        else:
            U = frame[:,None]@T@np.swapaxes(frame[:,None],-1,-2)
            D = T.reshape(5,9)@U.reshape(len(frame),5,9).transpose(0,2,1)
        R[:,st:st+n,st:st+n] = D
        st += n
    if orbital_only:
        return np.einsum("mij,mkl->mikjl",R,R).reshape(len(frame),d*d,d*d)
    A = np.zeros((len(frame),4,4))
    A[:,0,0],A[:,1:,1:] = 1.,frame
    return np.einsum("mab,mij,mkl->maikbjl",A,R,R).reshape(len(frame),4*d*d,4*d*d)


@functools.lru_cache(maxsize=5)
def _pao_angular_basis(shells, *, orbital_only=False):
    """Real azimuthal harmonics of H and D. 2M+1 is an exact quadrature.

    Use ordered projected coordinate vectors to make the basis independent
    of LAPACK choices inside a degenerate eigenspace, including on reload.
    """
    M = 2*max(shells)+int(not orbital_only)
    def action(frame):
        return _pao_rotations(frame,shells,orbital_only=orbital_only)
    def rotation(x):
        c,s = math.cos(x),math.sin(x)
        return [[1.,0.,0.],[0.,c,-s],[0.,s,c]]
    theta = np.arange(2*M+1)*(2.*math.pi/(2*M+1))
    D = action(np.array([rotation(t) for t in theta]))
    parity = np.diag(action(np.diag([1.,1.,-1.])[None])[0])
    def span(P,mirror):
        # The polar orbital basis diagonalizes this coordinate reflection.
        vectors = []
        for v in P[:,parity*mirror>0].T:
            if v@v<1.e-20:
                continue
            if vectors:
                V = np.asarray(vectors)
                v = v-(V@v)@V
            norm = np.linalg.norm(v)
            if norm>1.e-8:
                vectors.append(v/norm)
        return np.asarray(vectors).reshape(-1,len(P)).T
    result = []
    for m in range(M+1):
        P = np.einsum('e,eij->ij',np.cos(m*theta)*(2. if m else 1.)/len(theta),D)
        U = span(P,1)
        V = None
        if m:
            V = action(np.array([rotation(.5*math.pi/m)]))[0]@U
        else:
            pseudoscalar = span(P,-1)
        result.append((U,V))
    result.append((pseudoscalar,None))
    return tuple(result)


def _pao_site_sources(z, edges, Q, w, centre, shells, values, scalar):
    """Dual frame synthesis on the WHOLE site.

    Distribute only the observable part of the on-site residual across
    incident directions. The Moore-Penrose inverse never divides by an
    individual edge envelope. Orthogonal orbital-shell pairs decouple.
    """
    d = centre.shape[-1]
    a = np.zeros((len(edges),scalar.shape[1]))
    residual = (values[:len(z)]-centre[z]).reshape(len(z),-1)
    st = np.cumsum([0]+[2*l+1 for l in shells])
    ix = np.arange(4*d*d).reshape(4,d,d)
    groups = {}
    for l in sorted(set(shells)):
        for h in sorted(set(shells)):
            for section in (slice(0,1),slice(1,4)):
                cols = []
                for i,p in enumerate(shells):
                    for j,q in enumerate(shells):
                        if l==p and h==q:
                            group = ix[section,st[i]:st[i+1],st[j]:st[j+1]]
                            cols.append(group.ravel())
                groups[l,h,section.start] = np.array(cols)
    for i in range(len(z)):
        use = np.flatnonzero(edges[:,0]==i)
        if not len(use):
            continue
        # Form a small SO(2) projector for each angular pair. Radial
        # replicas share the same inverse. Largest solve for d-X-d is 75.
        for (l,h,vector),sel in groups.items():
            angular = _orbital_harmonics()
            def harmonic(ell):
                t = angular[ell]
                if ell==0:
                    return np.ones((len(use),1,1))
                if ell==1:
                    return t@Q[use]@t.T
                g = Q[use,None]@t@Q[use,None].transpose(0,1,3,2)
                return t.reshape(5,9)@g.reshape(len(use),5,9).transpose(0,2,1)
            x = Q[use] if vector else np.ones((len(use),1,1))
            U = np.einsum("mab,mij,mkl->maikbjl",x,harmonic(l),harmonic(h)).reshape(len(use),len(sel[0]),-1)
            t = scalar[sel[0]]
            B = U@t[:,np.linalg.norm(t,axis=0)>1.e-8]
            M = (w[use,None,None]*(B@B.transpose(0,2,1))).sum(0)
            corrected = residual[i,sel]@np.linalg.pinv(M,rcond=1.e-7,hermitian=True)
            for y,index in zip(corrected,sel):
                active = np.flatnonzero(np.linalg.norm(scalar[index],axis=0)>1.e-8)
                if len(active):
                    a[np.ix_(use,active)] = (y@U)@scalar[np.ix_(index,active)]
    return a


def _pao_regress(x, env, axial, targets, basis, width, ridge, limit):
    """Symmetry quotient, then regularized fit in the primal basis.

    Equivalent environments share one vote. SVD is confined to each chart
    orbit so averaging over it cannot erase components with m != 0.
    The optional cap limits the dictionary size, never the training rows.
    """
    from scipy.spatial.distance import cdist
    from scipy.linalg import solve
    _,pick,labels = np.unique(x.round(8),axis=0,return_index=True,return_inverse=True)
    labels = labels.reshape(-1)
    groups = np.split(np.argsort(labels,kind='stable'),np.cumsum(np.bincount(labels))[:-1])
    weights = []
    for m,((U,V),(re,im)) in enumerate(zip(basis,axial)):
        if not U.shape[1]:
            weights.append(None)
            continue
        rhs = targets@U
        if m==0:
            rhs = np.concatenate([re,rhs],1)
            re = np.ones((len(x),1))
        opp = targets@V if V is not None else None
        spans = []
        for j,idx in enumerate(groups):
            if m==0:
                spans.append((j,np.ones(1),rhs[idx].mean(0)))
                continue
            ct,out = re[idx],rhs[idx]
            if V is not None:
                ct = np.concatenate([ct,im[idx]])
                out = np.concatenate([out,opp[idx]])
            A,s,B = np.linalg.svd(ct,full_matrices=False)
            n = math.sqrt(len(idx))
            spans.extend((j,B[l]*(s[l]/n),A[:,l]@out/n) for l in np.flatnonzero(s>1.e-8*n))
        if not spans:
            weights.append(None)
            continue
        ids,c,y = map(np.stack,zip(*spans))
        v = x[pick[ids]]
        mask = env[pick[ids]]
        ref = np.arange(len(v))
        if len(ref)>limit:
            # Reproducible geometry-only landmarks. Include both ends of
            # the sorted invariant coordinate range.
            ref = np.rint(np.linspace(0,len(v)-1,limit)).astype(int)
        anchor,dirs = v[ref],c[ref]
        out = []
        for j in range(2 if m==0 else 1):
            coef = (y if m else (y[:,U.shape[1]:] if j else y[:,:U.shape[1]]))
            B = (ridge*ridge)*np.eye(len(ref))
            T = np.zeros((len(ref),coef.shape[1]))
            for start in range(0,len(v),1024):
                s = slice(start,start+1024)
                k = np.exp(-.5*cdist(v[s],anchor,'sqeuclidean')/width**2)*(c[s]@dirs.T)
                if m or j:
                    k *= mask[s,None]
                B += k.T@k
                T += k.T@coef[s]
            W = solve(B,T,assume_a="pos",check_finite=True)
            if not np.isfinite(W).all():
                raise ValueError("Singular projected fit. Increase the ridge in operator units.")
            out.append(W)
        weights.append((anchor,dirs,np.concatenate(out,1)))
    return tuple(weights)


@dataclass(frozen=True)
class MultipoleBandOperator(_ProjectedOpticalTeacher):
    """A signed-operator teacher in the same orthogonal orbital convention.

    Multipoles resolve the azimuthal dependence missing from cylindrically
    averaged hoppings. Each orbital matrix channel (including the electric
    vertex) is a polar tensor in its own frame. The smooth radial map is
    shared across components and never takes band or spectrum labels.
    """
    shells: tuple
    radius: float
    masks: np.ndarray
    atomic: np.ndarray
    width: float
    weights: tuple

    @classmethod
    def fit(cls,handle,*,radius=7.5,width=.5,ridge=.001,limit=2048):
        if not (0.<width<float("inf") and 1.e-7<=ridge<1. and
                isinstance(limit,(int,np.integer)) and int(limit)>0):
            raise ValueError("Require positive finite width, 1e-7 <= ridge < 1, limit >= 1")
        shells,masks,atomic,rows = _pao_training(handle,radius)
        basis = _pao_angular_basis(shells)
        blocks = []
        for z,a,b,edges,values in rows:
            x,Q,channels,f,w = _pao_channels(z,a,b,edges,radius,len(basis)-2,torch)
            t = torch.as_tensor(values[len(z):],dtype=torch.float64)
            local = _pao_rotate(t[:,None].expand(-1,2,-1,-1,-1),Q.mT,shells,torch)
            site = _pao_site_sources(z,edges,Q.numpy(),w.numpy(),atomic,shells,values,basis[0][0])
            channels[0] = (site,None)
            blocks.append((x,f,local[:,0].reshape(len(x),-1),channels))
        if blocks:
            x,f,targets,batches = zip(*blocks)
            channels = []
            for parts in zip(*batches):
                real,imag = zip(*parts)
                channels.append((np.concatenate(real),np.concatenate(imag) if imag[0] is not None else None))
            weights = _pao_regress(np.concatenate(x),np.concatenate(f),channels,np.concatenate(targets),
                                   basis,width,ridge,limit)
        else:
            weights = (None,)*len(basis)
        return cls(shells,float(radius),masks,atomic,float(width),weights)

    def _numbers(self):
        out = dict(shells=np.asarray(self.shells),radius=self.radius,width=self.width,
                   masks=self.masks,atomic=self.atomic)
        for i,a in enumerate(self.weights):
            if a is not None:
                for k,v in zip(('x','u','w'),a):
                    out[k+str(i)] = v
        return out

    def fingerprint(self):
        h = hashlib.sha256(b'e3mu-pao-angular-v1')
        for name,v in self._numbers().items():
            h.update((name+str(np.shape(v))).encode())
            h.update(np.ascontiguousarray(v,dtype='<f8'))
        return h.hexdigest()

    def save(self,destination):
        np.savez_compressed(destination,schema='e3mu-pao-angular-v1',
                            sha256=self.fingerprint(),**self._numbers())

    @classmethod
    def load(cls,source):
        with np.load(source,allow_pickle=False) as z:
            if str(z['schema'])!='e3mu-pao-angular-v1':
                raise ValueError("Unknown multipole operator schema")
            shells = tuple(map(int,z['shells']))
            if not shells or any(l not in (0,1,2) or shells.count(l)>(4,3,3)[l] for l in shells):
                raise ValueError("Unsupported shells in multipole teacher")
            M = 2*max(shells)+1
            parts = tuple(tuple(z[k+str(i)] for k in ('x','u','w')) if 'x'+str(i) in z else None
                          for i in range(M+2))
            item = cls(shells,float(z['radius']),z['masks'],z['atomic'],float(z['width']),parts)
            if set(z.files)!=set(item._numbers())|{'schema','sha256'} or item.fingerprint()!=str(z['sha256']):
                raise ValueError("Multipole teacher digest mismatch")
        d = sum(2*l+1 for l in shells)
        if (item.masks.shape!=(119,d) or item.atomic.shape!=(119,4,d,d) or item.masks.dtype.kind!='b'
                or not (0.<item.radius and 0.<item.width) or
                not all(np.isfinite(v).all() for v in item._numbers().values())):
            raise ValueError("Invalid atomic frame in multipole teacher")
        for i,((U,_),weights) in enumerate(zip(_pao_angular_basis(shells),parts)):
            if weights is None:
                continue
            x,u,w = weights
            radial = 2+2*_SHELL_DESCRIPTOR_SIZE+(max(M,4)+1)*6+M
            rank = 1 if i==0 else (36 if i>M else (max(M,4)+1-i)*6)
            if (not len(x) or x.shape!=(len(x),radial) or u.shape!=(len(x),rank)
                    or w.shape!=(len(x),(2 if i==0 else 1)*U.shape[1])):
                raise ValueError("Invalid angular frame in multipole teacher")
        return item

    def blocks(self,numbers,positions,cell,edges,reverse,xp=torch):
        op = _ArrayOps(xp,positions)
        z = np.asarray(numbers,dtype=np.int64)
        if np.any((z<1)|(z>=len(self.masks))) or not self.masks[z].any(1).all():
            raise ValueError("Missing orbital basis. Supply training operators for all species first.")
        centre = op.const(self.atomic[z])
        if not len(edges):
            return centre+xp.sum(positions)*0.
        basis = _pao_angular_basis(self.shells)
        x,Q,channels,f,w = _pao_channels(z,positions,cell,edges,self.radius,len(basis)-2,xp)
        d = centre.shape[-1]
        # Bound workspace independently of coordination and dictionary size.
        values = []
        for start in range(0,len(x),512):
            s = slice(start,start+512)
            n = len(x[s])
            on = off = xp.zeros_like(x[s,:1])*op.const(np.zeros((1,4*d*d)))
            for j,((U,V),parts,(cr,ci)) in enumerate(zip(basis,self.weights,channels)):
                if parts is None:
                    continue
                anchor,dirs,coeff = map(op.const,parts)
                # Centre first to avoid cancellation of large self norms.
                a,b = x[s]-anchor[:1],anchor-anchor[:1]
                a,b = a/self.width,b/self.width
                logits = a@b.T-.5*(op.sum(a*a,1)[:,None]+op.sum(b*b,1)[None,:])
                kernel = op.exp(logits)
                if j==0:
                    c = kernel@coeff
                    on = c[:,:U.shape[1]]@op.const(U.T)
                    off = off+c[:,U.shape[1]:]@op.const(U.T)
                else:
                    off = off+((cr[s]@dirs.T*kernel)@coeff)@op.const(U.T)
                    if V is not None:
                        off = off+((ci[s]@dirs.T*kernel)@coeff)@op.const(V.T)
            tmp = op.stack((on,off),1).reshape(n,2,4,d,d)
            values.append(_pao_rotate(tmp,Q[s],self.shells,xp))
        p = op.concat(values,0)
        on = centre+op.scatter(w[:,None,None,None]*p[:,0],op.index(edges[:,0]),len(z))
        h = f[:,None,None,None]*p[:,1]
        return op.concat((op.sym(on),.5*(h+op.T(h[op.index(reverse)]))),0)


# A fitted electric vertex is optional physical state, never a target tensor.
# Keep its distribution in host memory. In particular .float() or an MLX
# weight refresh must not round its signed expansion coefficients.
_POSITION_FIT_KEY = "_electric_position_fit"


def _read_position_fit(data):
    """Decode only numeric, versioned PAO data, also for weights-only hot loads."""
    import zipfile
    stream = io.BytesIO(data)
    with zipfile.ZipFile(stream) as archive:
        items = archive.infolist()
        if (len(items)>48 or len({i.filename for i in items})!=len(items)
                or sum(i.file_size for i in items)>1<<29
                or archive.getinfo("schema.npy").file_size>1024):
            raise ValueError("Invalid or oversized electric operator archive")
    with np.load(io.BytesIO(data),allow_pickle=False) as arrays:
        kind = {"e3mu-pao-v1":ProjectedBandOperator,
                "e3mu-pao-angular-v1":MultipoleBandOperator}.get(str(arrays["schema"]))
    if kind is None:
        raise ValueError("Expected a signed projected or multipolar operator")
    fit=kind.load(io.BytesIO(data))
    # Only whole irreducible shells define a valid physical restriction.
    width=2*np.asarray(fit.shells)+1
    flags=fit.masks[:,np.cumsum(np.r_[0,width])[:-1]]
    if (not np.array_equal(np.repeat(flags,width,axis=1),fit.masks)
            or not math.isfinite(fit.radius) or not np.any(fit.masks)):
        raise ValueError("Missing or incomplete electric operator multiplets")
    return fit


def _position_fit_compatible(model,fit):
    cfg=model.cfg
    head=model.socket_modules["band_hamiltonian"]
    if (cfg.optical_local_dipoles or cfg.optical_frozen_frame or head.soc or not head.orthogonal
            or tuple(head.shells)!=fit.shells or abs(head.radius-fit.radius)>1.e-10):
        raise ValueError("Signed position fit requires the same real orthogonal shell order and "
                         "radius, without frozen transitions, spinors or another dipole correction")


def _position_layout(model,batch,plan):
    """Certify the directed (i,j,R) bijection before entering either AD kernel.

    Geometry and atomic numbers only. No target access, spin inference or
    fallback to centres for a missing chemistry. Check the hopping graph
    against the geometry. The reverse index includes periodic self images.
    """
    fit=getattr(model,"_position_fit",None)
    if fit is None:
        return None
    _position_fit_compatible(model,fit)
    numbers=_mlx_numpy_of(_batch_atomic_numbers(batch,torch.as_tensor(model.z_table_zs)))
    coords=np.asarray(_mlx_numpy_of(batch.positions),np.float64)
    lattice=np.asarray(_mlx_numpy_of(batch.cell),np.float64).reshape(-1,3,3)
    periodic=_mlx_numpy_of(batch.pbc).reshape(-1,3).astype(bool)
    rows=[]
    for i,row in enumerate(plan):
        if not row.occupied:
            rows.append(None)
            continue
        z=numbers[row.nodes]
        n=len(z)
        space=_band_support(row)
        if (np.any((z<1)|(z>=len(fit.masks))) or
                (not fit.masks[z].all() if space is None else not np.array_equal(fit.masks[z],space.active))):
            raise ValueError(f"Electric position fit at graph {i} disagrees with the active shell basis")
        x,c=coords[row.nodes],lattice[i]
        axes=periodic[i]
        edges=np.c_[row.source,row.pairs[n:]%n,row.offset[n:]].astype(np.int64)
        # Check completeness, not just two-sidedness. Omitting both images
        # of a bond can change the oscillator strength at fixed eigenvalues.
        canonical,rev=_paobonds(x,c,axes,fit.radius)
        if np.array_equal(edges,canonical):
            order=None
        else:
            keys={tuple(k):j+n for j,k in enumerate(canonical)}
            if len(edges)!=len(keys) or set(map(tuple,edges))!=keys.keys():
                raise ValueError(f"Incomplete hopping graph for the electric operator at graph {i}")
            order=np.r_[np.arange(n),[keys[tuple(k)]for k in edges]].astype(np.int64)
        rows.append((row.nodes,z,canonical,rev,order))
    return fit,rows


def _position_vertices(view,layout,xyz,cells,xp):
    """Evaluate once for both the F2 current and F3 response at this geometry.

    H comes only from the shared band socket. The fixed fit supplies
    D=<r>-(tau_i+tau_j+R)S/2. Its k jet stays inside the covariant derivative.
    """
    if layout is None:
        return view
    fit,rows=layout
    dipoles=[]
    for i,record in enumerate(rows):
        if record is None:
            dipoles.append(None)
            continue
        sites,z,edges,rev,order=record
        if _epc_guard_digits(xyz,xp):
            with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
                x,c=xyz[sites],cells[i]
                d=fit.blocks(z,x.double() if xp is torch else _mlx_epc_wide(x),
                              c.double() if xp is torch else _mlx_epc_wide(c),edges,rev,xp)[:,1:]
                d=d.float() if xp is torch else d.astype(mx.float32)
        else:
            d=fit.blocks(z,xyz[sites],cells[i],edges,rev,xp)[:,1:]
        if order is not None:
            d=d[_bindex(order,d,xp)]
        dipoles.append(_bpair(d,xp))
    return dict(view,_position_vertices=dipoles)
