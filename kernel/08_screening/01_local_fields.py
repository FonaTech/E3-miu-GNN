

def _orbital_local_clouds(pose,A,site_response,site_widths):
    """Irreducible local field model, in extensive angstrom^3 and angstrom.

    Explicit cloud widths supersede the radius estimate. In the absence
    of form factors, convert each site's isotropic response to the
    polarizability radius of a conducting sphere with the same trace.
    The lower radius for a dark site is the element's covalent radius.
    A uniform solid sphere has coordinate variance R^2/5. No size or
    polarizability of another fragment is used to set a site's width.
    """
    n=len(pose)-3
    if site_response is None:
        site_response=np.broadcast_to(A/n,(n,3,3))
    a=np.asarray(site_response,float)
    if (a.shape!=(n,3,3) or not np.isfinite(a).all() or
            not np.allclose(a,a.swapaxes(-2,-1),rtol=1.e-10,atol=1.e-10)
            or np.linalg.eigvalsh(a).min()<-1.e-10*max(1.,np.trace(A))
            or not np.allclose(a.sum(0),A,rtol=1.e-9,atol=1.e-10*max(1.,np.trace(A)))):
        raise ValueError("Provide positive site responses summing to the clamped polarizability")
    w,U=np.linalg.eigh(.5*(a+a.swapaxes(-2,-1)))
    R=U*np.sqrt(w.clip(min=0.))[:,None,:]
    if site_widths is None:
        from ase.data import covalent_radii
        Z=pose[:-3,0].astype(int)
        if np.any(Z<=0) or np.any(Z>=len(covalent_radii)) or not np.array_equal(Z,pose[:-3,0]):
            raise ValueError("Specify local Gaussian widths for sites without an element")
        site_widths=np.maximum(np.cbrt(w.sum(-1)/3.),covalent_radii[Z])/math.sqrt(5.)
    s=np.asarray(site_widths,float)
    if s.shape!=(n,) or not np.isfinite(s).all() or np.any(s<=0.):
        raise ValueError("Provide a positive Gaussian standard deviation in angstrom per site")
    return s,R


def _orbital_open_blocks(d, q, rho, O, M, s):
    """V, -grad(V) and -Hess(V) with the periodic phase removed.

    For each in-plane harmonic q integrate exp(-q^2 t-rho^2/4t)
    times 4*pi/M/(4*pi*t)^((3-d)/2) starting at (s_i^2+s_j^2)/2.
    rho is the *actual* open-space separation. The differentiated
    kernel retains both mixed imaginary blocks for a tilted dielectric.
    """
    from scipy import special
    b=.5*(s[:,None]**2+s[None,:]**2)
    rr=(rho*rho).sum(-1)
    u=.25*rr/b
    if d==0:
        def moment(j):
            a=j+.5
            return special.hyp1f1(a,a+1.,-u)/(a*np.sqrt(4.*np.pi*b)*(2.*b)**j)
        V,g,h=map(moment,range(3))
        return V[None],(g[...,None]*rho)[None],(g[...,None,None]*O
                                  -h[...,None,None]*rho[...,None]*rho[...,None,:])[None]
    q2=np.sum(q*q,axis=-1)[:,None,None]
    if d==2:
        # Two stable complementary error functions for the slab.
        r=np.sqrt(rr)
        y=np.sqrt(q2)
        z=np.sqrt(q2*b)
        a=np.exp(-y*r)*special.erfc(z-np.sqrt(u))
        g=np.exp(-q2*b-u)
        c=g*special.erfcx(z+np.sqrt(u))
        V=(np.pi/M)*(a+c)/y
        unit=rho/np.where(r>0.,r,1.)[...,None]
        C=(np.pi/M)*(a-c)[...,None]*unit
        D=((2.*math.sqrt(np.pi)/M)*g/np.sqrt(b)-q2*V)[...,None,None]*O
    elif d==1:
        # Log heat time resolves both a local self term and a q -> 0 wire.
        # No quadrature axis is stored across all pair positions.
        span=math.log1p(44./(q2.min()*b.min()))
        panels=max(1,math.ceil(span/1.5))
        dv=span/panels
        V=np.zeros((len(q),)+b.shape)
        g=np.zeros_like(V)
        h=np.zeros_like(V)
        x,w=special.roots_legendre(14)
        step=np.exp((np.arange(panels)[:,None]+(x+1.)*.5)*dv).ravel()
        wt=np.tile(w*(.5*dv/M),panels)
        chunk=max(1,262144//V.size)
        for i in range(0,len(step),chunk):
            sl=slice(i,i+chunk)
            t=b[None]*step[sl,None,None]
            weight=np.exp(-q2[:,None]*t-.25*rr/t)
            weight*=wt[None,sl,None,None]
            V+=weight.sum(1)
            weight*=.5/t
            g+=weight.sum(1)
            h+=(weight*(.5/t)).sum(1)
        C=g[...,None]*rho
        D=g[...,None,None]*O-h[...,None,None]*rho[...,None]*rho[...,None,:]
    else:
        raise ValueError("Open Coulomb kernel needs 0, 1 or 2 periodic axes")
    p=q[:,None,None,:]
    left=C[...,None]*p[...,None,:]
    D=D+V[...,None,None]*p[...,None]*p[...,None,:]-1.j*(left+left.swapaxes(-1,-2))
    return V,C+1.j*V[...,None]*p,D


def _orbital_local_harmonic(d,q,rho,O,M,s,R):
    """Static Schur complement for normalized Gaussian sources.

    V,C,D are Coulomb Grams of charges and induced dipoles. With
    alpha_i=R_i R_i^T, eliminating a dipole R_i u_i of cost |u_i|^2/2
    gives W=V-CR(I+R^T D R)^(-1)R^T C^H. Thus 0 <= W <= V even for
    rank-deficient or very large tensors. Different periodic reciprocal
    harmonics do not mix in this approximation. Open directions remain
    spatially resolved. Return inverse lengths, without e^2.
    """
    if d==3:
        z=np.exp(-.5*np.sum(q*q,axis=-1)[:,None]*s**2)
        f=(q@R.transpose(1,0,2).reshape(3,-1)).reshape(len(q),len(s),3)
        den=M/(4.*np.pi)*np.sum(q*q,axis=-1)+np.sum(z**2*np.sum(f*f,-1),axis=-1)
        return z[:,:,None]*z[:,None,:]/den[:,None,None]
    V,C,D=_orbital_open_blocks(d,q,rho,O,M,s)
    m=3*len(s)
    B=(C[...,None,:]@R).reshape(len(q),len(s),m)
    A=(R.swapaxes(-2,-1)[:,None]@D@R).swapaxes(-3,-2).reshape(len(q),m,m)
    A+=np.eye(m)
    W=V-B@np.linalg.solve(A,B.conj().swapaxes(-1,-2))
    return .5*(W+W.conj().swapaxes(-1,-2))


def _orbital_local_transfer(r,cell,M,B,k,s,R):
    """Phase-covariant Fourier symbol in the cell-periodic orbital gauge."""
    from scipy import special
    d=len(cell)
    n=len(s)
    O=np.eye(3)-B.T@cell/(2.*np.pi)
    O=.5*(O+O.T)
    rho=r@O
    def kernel(q):
        return _orbital_local_harmonic(d,q,rho,O,M,s,R)
    block=max(1,min(4096,(65536 if d<3 else 524288)//(n*n)))
    V=np.zeros((len(k),n,n),np.complex128)
    # Hold the lattice-gauge overlaps at the origin in the singular
    # cell. The equal-volume ball integrates the open separation and
    # the full directional dielectric, including off-axis components.
    radius=2.*np.pi*(special.gamma(d/2.+1.)/(M*len(k)))**(1./d)/math.sqrt(np.pi)
    a,w=special.roots_legendre(48)
    z=.5*(1.+a)
    t=radius*z**(4 if d==1 else 2)
    if d==3:
        # Integrate azimuth analytically in the dielectric eigenframe.
        # Radial Gaussian factors belong inside the dielectric as well.
        u=np.exp(-.5*(t[:,None]*s)**2)
        A=((u*u)@(R@R.swapaxes(-1,-2)).reshape(n,9)).reshape(-1,3,3)
        e=np.linalg.eigvalsh(A)+M/(4.*np.pi)
        p=e[:,:2,None]+(e[:,2:,None]-e[:,:2,None])*z**2
        mean=.5*np.sum(w/np.sqrt(p[:,0]*p[:,1]),-1)
        V[0]=u.T@((3.*w*z**5*mean/t**2)[:,None]*u)
    else:
        U=np.linalg.qr(cell.T,mode="reduced")[0]
        if d==1:
            # Remove the logarithm analytically, then integrate the
            # regular remainder. Opposite rays are complex conjugates.
            value=np.full((n,n),2./M)
            for i in range(0,len(t),block):
                sl=slice(i,i+block)
                y=kernel(t[sl,None]*U[:,0]).real+(8./M)*np.log(z[sl,None,None])
                value+=np.sum((2.*w[sl]*z[sl]**3)[:,None,None]*y,axis=0)
            V[0]=value
        else:
            last=None
            for nphi in (12,24,48,96,192,384,768):
                phi=(np.pi/nphi)*np.arange(nphi)
                unit=np.stack((np.cos(phi),np.sin(phi)),1)@U.T
                q=(t[:,None,None]*unit).reshape(-1,3)
                weight=np.repeat((2./nphi)*w*z**3,nphi)
                value=np.zeros((n,n))
                for i in range(0,len(q),block):
                    sl=slice(i,i+block)
                    value+=np.sum(weight[sl,None,None]*kernel(q[sl]).real,axis=0)
                if last is not None and np.linalg.norm(value-last)<=2.e-12*np.linalg.norm(value):
                    break
                last=value
            else:
                raise ArithmeticError("Unresolved angular dependence of screened interaction")
            V[0]=value
    qmax=math.sqrt(-math.log(1.e-16))/s.min()
    nmax=np.floor(qmax*np.linalg.norm(cell,axis=1)/(2.*np.pi)+.5).astype(int)
    shifts=itertools.product(*(range(-a,a+1) for a in nmax))
    # Bound scratch storage without a full (images, k, sites, sites) tensor.
    while True:
        modes=list(itertools.islice(shifts,max(1,8192//len(k))))
        if not modes:
            break
        q=(np.asarray(modes)[:,None,:]+k)@B
        norm=np.sum(q*q,-1)
        rows,ids=np.nonzero((norm>0.)&(norm<=qmax*qmax))
        for start in range(0,len(ids),block):
            sl=slice(start,start+block)
            p=q[rows[sl],ids[sl]]
            phase=np.exp(-1.j*(p@r.reshape(-1,3).T)).reshape(-1,n,n)
            add=kernel(p)*phase
            np.add.at(V,ids[sl],add)
    return V


def _orbital_transfer(mesh_k, pose, susceptibility, *, screening="dipoles",
                      site_response=None, site_widths=None):
    """Small-q cell average plus local-field images of the screened direct term.

    The electronic input is extensive and in A^3, without a vacuum identity.
    With dipoles the open coordinates are retained explicitly. A scalar
    site assignment is uniform only when no site responses are supplied.
    With macroscopic (archive compatibility) the variance contains both
    the site distribution and the variance of the equivalent on-site cloud.
    Within this approximation the interaction is isotropic only for an
    isotropic projected dielectric. No fictitious supercell length enters.
    """
    from scipy import special
    x=pose[:-3,1:]
    mask=pose[-3:,0].astype(bool)
    cell=pose[-3:,1:][mask]
    d=len(cell)
    A=np.asarray(susceptibility,dtype=float)
    if (A.shape!=(3,3) or not np.isfinite(A).all() or not np.allclose(A,A.T,atol=1.e-10)
            or np.trace(A)<0. or (screening=="macroscopic" and np.trace(A)==0.)
            or np.linalg.eigvalsh(A)[0]<-1.e-10):
        raise ValueError("Provide the positive electronic polarizability in extensive units")
    if screening=="dipoles":
        s,R=_orbital_local_clouds(pose,A,site_response,site_widths)
    elif screening!="macroscopic" or site_response is not None or site_widths is not None:
        raise ValueError("Local response and widths require dipoles screening")
    r=x[:,None]-x[None,:]
    sigma=(np.trace(A)/(3.*len(x)))**(1./3.)/math.sqrt(5.)
    k=np.asarray(mesh_k,dtype=np.float64)
    if (k.ndim!=2 or k.shape[1]!=3 or not len(k) or not np.isfinite(k).all()
            or np.any(abs(k[:,~mask])>1.e-9)):
        raise ValueError("Use fractional k points in periodic directions only")
    if not d:
        if len(k)!=1:
            raise ValueError("An isolated electronic frame has one point")
        if screening=="dipoles":
            w=_orbital_local_harmonic(0,k,r,np.eye(3),1.,s,R)
            return w[0]*COULOMB_EV_ANGSTROM,np.array([0])
        u=np.linalg.norm(r,axis=-1)
        w=np.divide(special.erf(u/(2.*sigma)),u,where=u>0.,out=np.full_like(u,1./(math.sqrt(math.pi)*sigma)))
        return w*COULOMB_EV_ANGSTROM/(1.+np.trace(A)/(18.*math.sqrt(math.pi)*sigma**3)),np.array([0])
    # Convolution uses k'-k, never the absolute offset of a shifted grid.
    rel=k[:,mask]-k[0,mask]
    shape=tuple(len(np.unique(np.rint(t*1.e8)%1.e8)) for t in rel.T)
    nodes=np.rint(rel*shape)
    if (np.prod(shape)!=len(k) or np.max(abs(rel*shape-nodes))>1.e-8
            or np.linalg.matrix_rank(cell)!=d):
        raise ValueError("Screened pairs require a complete uniform reciprocal mesh")
    flat=np.ravel_multi_index((nodes.astype(int)%shape).T,shape)
    ids=np.argsort(flat)
    if not np.array_equal(flat[ids],np.arange(len(ids))):
        raise ValueError("Duplicate reciprocal mesh node")
    k=(np.array(np.unravel_index(np.arange(len(k)),shape)).T+np.array(shape)//2)%shape/shape
    k=k-(np.array(shape)//2)/shape
    M=np.sqrt(np.linalg.det(cell@cell.T))
    B=(2.*np.pi)*np.linalg.solve(cell@cell.T,cell)
    if screening=="dipoles":
        V=_orbital_local_transfer(r,cell,M,B,k,s,R)
        out=np.fft.ifftn(V.reshape(shape+V.shape[1:]),axes=tuple(range(d)))*COULOMB_EV_ANGSTROM
        if not np.isfinite(out).all() or np.max(abs(out.imag))>1.e-9*max(1.,np.max(abs(out.real))):
            raise ArithmeticError("Invalid local reciprocal transfer")
        return np.ascontiguousarray(out.real),ids
    P=B.T@cell/(2.*np.pi)
    var=np.sum(((x-x.mean(0))@(np.eye(3)-P))**2)/(len(x)*max(1,3-d))
    w=np.sqrt(var+sigma*sigma)
    def coul(q):
        if d==3:
            return 4.*np.pi/q**2
        if d==2:
            return (2.*np.pi/q)*special.erfcx(q*w)
        u=(q*w)**2
        y=np.minimum(u,80.)
        # Scaled exponential integral at large argument.
        v=1./np.maximum(u,80.)
        return np.where(u<=80.,np.exp(y)*special.exp1(y),
                        v*(1.-v*(1.-v*(2.-v*(6.-v*(24.-v*(120.-v*720.)))))))
    # Equal-volume ball. Integrate the angular dependence analytically
    # in one or two dimensions and by a smooth axial integral in 3D.
    radius=2.*np.pi*(special.gamma(d/2.+1.)/(M*len(k)))**(1./d)/np.sqrt(np.pi)
    a,b=special.roots_legendre(48)
    z=(1.+a)*.5
    t=radius*z*z
    v=coul(t)
    U=np.linalg.qr(cell.T,mode='reduced')[0]
    lam=np.linalg.eigvalsh((U.T@A@U)/M).clip(min=0.)
    eps=1.+v[:,None]*t[:,None]**2*lam
    if d<3:
        weight=1./np.sqrt(eps[:,0]*eps[:,-1])
    else:
        l,m,n=eps[0]
        weight=.5*np.sum(b/np.sqrt((l+(n-l)*z*z)*(m+(n-m)*z*z)))
    V=np.zeros((len(k),len(x),len(x)),complex)
    # In the singular cell freeze the physical Bloch overlap at q=0.
    # A site-dependent phase evaluated without transporting both kets
    # would change the result when rewrapping one atom.
    V[0]=d*np.sum(b*z**(2*d-1)*v*weight*np.exp(-(t*sigma)**2))
    qmax=math.sqrt(-math.log(1.e-16))/sigma
    nmax=np.floor(qmax*np.linalg.norm(cell,axis=1)/(2.*np.pi)+.5).astype(int)
    for shift in itertools.product(*(range(-n,n+1) for n in nmax)):
        q=(k+shift)@B
        length=np.linalg.norm(q,axis=1)
        select=(length>0.)&(length<=qmax)
        if not np.any(select):
            continue
        q=q[select]
        v=coul(length[select])
        wq=v*np.exp(-(sigma*length[select])**2)/(1.+v*np.sum((q@A)*q,axis=1)/M)
        phase=np.exp(-1.j*(q@r.reshape(-1,3).T))
        V[select]+=wq[:,None,None]*phase.reshape(len(q),len(x),len(x))
    out=np.fft.ifftn(V.reshape(shape+V.shape[1:]),axes=tuple(range(d)))*(COULOMB_EV_ANGSTROM/M)
    if np.max(np.abs(out.imag))>1.e-9*max(1.,np.max(abs(out.real))):
        raise ArithmeticError("Non-Hermitian reciprocal transfer")
    return np.ascontiguousarray(out.real),ids


def _orbital_cell_faces(axes,mesh):
    """Boundary simplices of the Cartesian reciprocal Voronoi cell.

    A face is a point, a line segment or a triangle. In three dimensions
    use the centre of every polygon, so a diagonal of a square or hexagon
    never picks a preferred microscopic direction.
    """
    from ase.geometry import minkowski_reduce
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    d=len(axes)
    if not d:
        return np.empty((0,0,3))
    basis=np.linalg.solve(axes@axes.T,axes)*(2.*np.pi/np.asarray(mesh))[:,None]
    if d==1:
        return np.stack((-.5*basis,.5*basis))
    mask=np.arange(3)<d
    R=minkowski_reduce(np.pad(basis,((0,3-d),(0,0))),pbc=mask)[0]
    Q=np.linalg.qr(basis.T,mode='reduced')[0]
    raw=np.asarray(list(itertools.product((-1,0,1),repeat=d)))
    lattice=raw[np.any(raw,axis=1)]@(np.asarray(R)[:d]@Q)
    normals=lattice/np.sum(lattice*lattice,axis=1)[:,None]
    x=HalfspaceIntersection(np.column_stack((normals,-.5*np.ones(len(normals)))),
                            np.zeros(d)).intersections
    faces=[]
    for n in normals:
        on=x[np.abs(x@n-.5)<1.e-9]
        if len(on)<d:
            continue
        if d==2:
            faces.append(on)
        else:
            centre=on.mean(0)
            tangent=np.linalg.svd(n[None],full_matrices=True)[2][1:].T
            boundary=on[ConvexHull((on-centre)@tangent).vertices]
            for p,q in zip(boundary,np.roll(boundary,1,axis=0)):
                faces.append(np.stack((centre,p,q)))
    faces=np.asarray(faces)
    vol=np.abs(np.linalg.det(faces)).sum()/math.factorial(d)
    if not np.isclose(vol,abs(np.linalg.det(basis@Q)),rtol=2.e-9,atol=0.):
        raise ArithmeticError("Incomplete reciprocal Voronoi cell")
    return faces@Q.T


def _ipa_simplex_volume(faces):
    if faces.shape[1]==1:return np.linalg.norm(faces[:,0],axis=1)
    if faces.shape[1]==2:
        return np.linalg.norm(np.cross(faces[:,0],faces[:,1]),axis=1)
    return np.abs(np.linalg.det(faces))


def _orbital_cell_quadrature(faces,ratio,order,*,radial_chart=False):
    """Positive, normalized quadrature from the centre to a full set of facets.

    The radial intervals are halved until the innermost cone resolves
    interband mixing. The Jacobian r^(d-1) belongs to the *measure*.
    It must never be absorbed into a dipole or a lifetime.
    """
    from scipy.special import roots_legendre
    d=faces.shape[1]
    nr,na=order
    def rule(n):
        x,w=roots_legendre(n)
        return .5*(1.+x),.5*w
    x,w=rule(nr)
    # At the innermost vertex |dk.r_cv| <= 1/2.
    edges=np.r_[0.,np.exp2(np.arange(-max(0,math.ceil(math.log2(2.*ratio))),1))]
    h=np.diff(edges)[:,None]
    r=(edges[:-1,None]+h*x).ravel()
    weight=(h*w).ravel()*d*r**(d-1)
    if d==1:
        a=np.ones((1,1))
        area=np.ones(1)
    elif d==2:
        v,area=rule(na)
        a=np.column_stack((v,1.-v))
    else:
        # On triangular faces average the three Duffy parametrizations.
        # The last two vertices already have equal roles by Gauss symmetry.
        u,b=rule(na)
        y,z=np.meshgrid(u,u)
        a=np.stack((1.-y,y*(1.-z),y*z),axis=-1).reshape(-1,3)
        # The reciprocal Voronoi constructor supplies the facet centre
        # as vertex 0 for every ordered triangle. Fixing this vertex
        # preserves orthogonal symmetry while clustering nodes near the normal. Only
        # the two boundary vertices are equivalent under relabelling.
        if radial_chart:
            area=(2.*b[:,None]*b[None,:]*y).ravel()
        else:
            a=np.concatenate([np.roll(a,i,axis=1) for i in range(3)])
            area=np.tile((b[:,None]*b[None,:]*y*(2./3.)).ravel(),3)
        if na==1:
            a=np.full((3,3),1./6.)+.5*np.eye(3)
            area=np.full(3,1./3.)
    base=(a@faces).reshape(-1,faces.shape[-1])
    vol=_ipa_simplex_volume(faces) if radial_chart else np.sqrt(np.maximum(0.,np.linalg.det(faces@faces.transpose(0,2,1))))
    dh=((vol[:,None]/vol.sum())*area).reshape(-1)
    points=(base[:,None,:]*r[None,:,None]).reshape(-1,faces.shape[-1])
    weights=(dh[:,None]*weight).ravel()
    if abs(weights.sum()-1.)>1.e-10 or weights.min()<=0.:
        raise ArithmeticError("Invalid reciprocal cell quadrature")
    return points,weights/weights.sum()


def _orbital_mixing(vertices,dipoles):
    """Maximum singular value of the first variation of the Fermi projector.

    Blocks act from valence to conduction. Their norms are independent
    of phases and unitary rotations inside degenerate eigenspaces.
    """
    # The singular value of a row or column is its Euclidean norm.
    if min(dipoles.shape[1:3])==1:
        result=np.zeros(len(dipoles))
        for p in vertices:
            z=dipoles@p
            result=np.maximum(result,np.linalg.norm(z.reshape(len(z),-1),axis=1))
        return result
    result=np.zeros(len(dipoles))
    for i in range(0,len(dipoles),128):
        arg=dipoles[i:i+128]
        for p in vertices:
            g=arg@p
            result[i:i+len(arg)]=np.maximum(result[i:i+len(arg)],
                                          np.linalg.svd(g,compute_uv=False)[:,0])
    return result
