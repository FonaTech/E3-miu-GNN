

def _restrict_projected_blocks(positions, cell, pbc, index, blocks, radius, *,
                               order=0, onset=.9, ridge=1.e-5):
    """Offline training projection of a complete orthogonal PAO reference.

    Inputs use ijR ordering. The last axes must be square Hermitian partners,
    with optional intervening fields, e.g. H and the three midpoint residual
    position components. Use complex dtype for complex matrices. Neither the
    overlap nor a changing non-orthogonal orbital frame can be truncated this
    way. Fit only on TRAIN and keep the original Bloch targets for evaluation.

    Within an ordered *atom pair*, minimize the norm of the correction to
    the untapered block coordinates subject to the discarded Cartesian
    moments. A moment of degree n fixes i**(-n) times an atomic-gauge k jet
    at Gamma. Duplicate off-diagonal monomials deliberately give the full
    Frobenius metric, including in tilted cells. A positive ridge allows
    small discrepancies in near-inaccessible directions. This is one
    backend-independent target transform, never a k-point correction.
    """
    if (not isinstance(order,(int,np.integer)) or order not in (0,1,2) or not 0. <= onset < 1. or not 0. < radius < float("inf")
            or not 0. < ridge < float("inf")):
        raise ValueError("Specify k-jet order 0, 1 or 2, 0 <= onset < 1, and positive radius and ridge")
    xyz = np.asarray(positions,dtype=float)
    lattice = np.asarray(cell,dtype=float)
    periodic = np.asarray(pbc,dtype=bool)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not len(xyz) or lattice.shape!=(3,3)
            or periodic.shape!=(3,) or not np.isfinite(xyz).all() or not np.isfinite(lattice).all()
            or (periodic.any() and np.linalg.matrix_rank(lattice[periodic])!=int(periodic.sum()))):
        raise ValueError("Invalid cell or site coordinates")
    keys = np.asarray(index)
    x = np.asarray(blocks)
    if (keys.ndim!=2 or keys.shape[1]!=5 or keys.dtype.kind not in "iu"
            or (keys[:,:2]<0).any() or (keys[:,:2]>=len(xyz)).any()
            or np.any(keys[:,2:][:,~periodic]) or x.ndim<3 or len(x)!=len(keys)
            or x.shape[-1]!=x.shape[-2] or not math.prod(x.shape[1:]) or x.dtype.kind not in "fc" or not np.isfinite(x).all()):
        raise ValueError("Expected integer ijR and observed finite (..., d, d) PAO blocks")
    keys = keys.astype(np.int64)
    ind = {tuple(t):i for i,t in enumerate(keys)}
    if len(ind)!=len(keys):
        raise ValueError("Duplicate PAO images")
    try:
        rev = np.array([ind[j,i,-a,-b,-c] for i,j,a,b,c in keys],dtype=np.int64)
    except KeyError as exc:
        raise ValueError("Missing reciprocal PAO block") from exc
    x = x.astype(np.complex128 if np.iscomplexobj(x) else np.float64,copy=False)
    err = np.max(np.abs(x-x[rev].swapaxes(-2,-1).conj()),initial=0.)
    if err>1.e-7*max(1.,np.max(np.abs(x),initial=0.)):
        raise ValueError("Nonreciprocal matrix blocks in PAO projection")
    # Subtract the sites first to give R and -R opposite floating point vectors.
    r = (keys[:,2:]@lattice+(xyz[keys[:,1]]-xyz[keys[:,0]]))/radius
    d = np.linalg.norm(r,axis=1)
    keep = d<1.
    dst = np.cumsum(keep)-1
    assert np.array_equal(keep,keep[rev])
    width = math.prod(x.shape[1:])
    y = np.empty((int(keep.sum()),width),dtype=x.dtype)
    src = x.reshape(len(x),width)
    groups = {}
    for i,pair in enumerate(keys[:,:2]):
        groups.setdefault(tuple(pair),[]).append(i)
    stats = np.zeros((3,order+1))
    for pair,rows in groups.items():
        a = np.asarray(rows)
        b = a[keep[a]]
        if not len(b):
            if np.any(src[a]):
                raise ValueError(f"Radius omits every image of nonzero atom pair {pair}")
            continue
        t = np.minimum(1.,(1.-d[b])/(1.-onset))
        w = t**3*(10.+t*(-15.+6.*t))
        pieces = [np.ones((len(a),1))]
        for _ in range(order):
            pieces.append((r[a,:,None]*pieces[-1][:,None,:]).reshape(len(a),-1))
        basis = np.concatenate(pieces,axis=1)
        limited = basis[keep[a]]
        before = w[:,None]*src[b]
        wanted = basis.T@src[a]
        missed = wanted-limited.T@before
        W = w[:,None]*limited
        # The ridge scale remains continuous as an image leaves the graph.
        # Counting neighbours here would reintroduce jumps at the cutoff.
        A = W.T@W
        A.flat[::len(A)+1] += ridge*(1.+w@w)
        change = w[:,None]*(W@np.linalg.solve(A,missed))
        y[dst[b]] = before+change
        for k,v in enumerate((wanted,missed,missed-limited.T@change)):
            start = 0
            for j,q in enumerate(pieces):
                stop = start+q.shape[1]
                stats[k,j] += np.vdot(v[start:stop],v[start:stop]).real
                start = stop
    out = y.reshape((-1,*x.shape[1:]))
    out = .5*(out+out[dst[rev[keep]]].swapaxes(-2,-1).conj())
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite k-jet projection")
    info = dict(input_blocks=len(x), output_blocks=len(out), input_reciprocity=float(err),
                target_norm=np.sqrt(stats[0]).tolist(), taper_error=np.sqrt(stats[1]).tolist(),
                projected_error=np.sqrt(stats[2]).tolist())
    return keys[keep],out,info


def _paobonds(positions, cell, periodic, radius):
    """Canonical neighbour order, including periodic bonds to the same atom."""
    axes = np.asarray(periodic, bool)
    index, shifts = _band_image_pairs(positions, cell.copy(), axes, radius)
    offsets = np.zeros((len(shifts), 3), dtype=np.int64)
    if axes.any() and len(shifts):
        offsets[:, axes] = np.rint(shifts @ np.linalg.pinv(cell[axes])).astype(np.int64)
        if not np.allclose(shifts, offsets@cell, atol=1.e-8):
            raise ValueError("Hopping image is inconsistent with the periodic subspace")
    edges = np.column_stack([index.T, offsets])
    reverse = {tuple(key):j for j,key in enumerate(edges)}
    rev = np.array([reverse[j,i,-a,-b,-c] for i,j,a,b,c in edges], dtype=np.int64)
    if len(reverse) != len(edges) or np.any(np.equal(rev, np.arange(len(rev)))):
        raise ValueError("On-site or duplicate hopping edge in the orbital frame")
    return edges, rev


def _pao_frame(z, xyz, cell, edges, radius, xp):
    """Local right-handed bond frame and bounded chemical coordinates.
    The third axis is axial. For a collinear environment its azimuth is
    arbitrary, so only the Fourier m=0 component of the operator survives.
    """
    op = _ArrayOps(xp, xyz)
    ii, jj = edges[:, 0], edges[:, 1]
    a, b = op.index(ii), op.index(jj)
    x = xyz[b]+op.const(edges[:, 2:])@cell-xyz[a]
    r = xp.sqrt(op.floor(op.sum(x*x, 1), 1.e-20))
    u = _bond_axis(x,r,xp)
    env = _c2_cutoff_unit(op.clip(r/radius, 0., 1.))
    w = env*op.exp(-.14*r*r)
    ones = xp.ones_like(w)
    stats = op.scatter(w[:, None]*op.concat((ones[:, None], u, op.const(z[jj, None])), 1), a, len(z))
    si, sj = stats[a], stats[b]
    vi = op.sum(si[:, 1:4]*u, 1)
    vj = -op.sum(sj[:, 1:4]*u, 1)
    cross = torch.linalg.cross if xp is torch else _mlx_xcross
    # Two cross products avoid normalizing a cancellation residual parallel
    # to u on an isolated bond. All azimuth-dependent terms die as |p|^6.
    p = cross(cross(u, si[:,1:4]), u)
    p2 = op.sum(p*p, 1)
    axis = xp.argmin(xp.abs(u), axis=1)
    azimuth = op.eye(3)[axis if xp is torch else mx.stop_gradient(axis)]
    azimuth = azimuth-u*op.sum(azimuth*u, 1)[:, None]
    small = 1.e-18 if xyz.dtype == xp.float64 else 1.e-13
    y = xp.where(p2[:, None] > small, p, azimuth)
    y = y/xp.sqrt(op.sum(y*y, 1))[:, None]
    normal = cross(u,y)
    frame = op.stack((u, y, normal), -1)
    tilt = (p2/(p2+4.e-6))**3
    tab = _neutral_shell_table()
    scale = op.const(tab[z[ii], 0]+tab[z[jj], 0])
    invariant = op.stack((r/.7, (r/scale-1.)/.7, (si[:, 0]-w)*2.16, (vi-w)*(.54/.43),
                          (sj[:, 0]-w)*2.16, (vj-w)*(.54/.43), .08*(si[:, 4]-w*op.const(z[jj])),
                          .08*(sj[:, 4]-w*op.const(z[ii]))), -1)/.75
    x = op.concat((invariant, op.const(.5*tab[z[ii], 1:]), op.const(.5*tab[z[jj], 1:])), 1)
    return x, frame, tilt, env, w/(si[:, 0]+.01), si[:, 0]


def _bond_orbital_rotation(frame, shells, xp):
    """Real spherical orbital rotation and polar-vector rotation of X."""
    op = _ArrayOps(xp, frame)
    angular = _orbital_harmonics()
    # Only s,p,d shells. All radial copies see the same rotation.
    reps = {0:op.const(np.ones((1,1,1)))}
    if 1 in shells:
        b = op.const(angular[1])
        reps[1] = b@frame@b.T
    if 2 in shells:
        b = op.const(angular[2])
        d = frame[:, None]@b@op.T(frame[:, None])
        reps[2] = b.reshape(5,9)@op.T(d.reshape(len(frame), 5, 9))
    n, u = sum(2*l+1 for l in shells), 0.
    start = 0
    for ell in shells:
        stop = start+2*ell+1
        pad = op.eye(n)[start:stop]
        u = u+pad.T@reps[ell]@pad
        start = stop
    return u


def _pao_rotate(a, frame, shells, xp):
    op = _ArrayOps(xp,frame)
    n = a.shape[-1]
    u = _bond_orbital_rotation(frame,shells,xp)
    b = u[:, None, None]@a@op.T(u[:, None, None])
    p = frame[:, None]@b[:, :, 1:].reshape(len(b), 2, 3, n*n)
    return op.concat((b[:, :, :1], p.reshape(len(b), 2, 3, n, n)), 2)


def _pao_spherical(site, shells):
    """Parity-aware one-centre prior. Only same-l scalar and allowed vector blocks."""
    n = site.shape[-1]
    a = np.zeros_like(site)
    st = np.cumsum([0]+[2*l+1 for l in shells])
    for i, l in enumerate(shells):
        for j, m in enumerate(shells):
            if l == m:
                u, v = slice(st[i],st[i+1]),slice(st[j],st[j+1])
                a[:,0,u,v] = np.trace(site[:,0,u,v],axis1=-2,axis2=-1)[:,None,None]*np.eye(2*l+1)/(2*l+1)
    x = _ipa_site_basis(shells, False)
    x = x.reshape(len(x),-1).copy()
    x /= np.maximum(np.linalg.norm(x,axis=-1,keepdims=True), 1.e-14)
    a[:,1:] = (site[:,1:].reshape(len(a), -1)@x.T@x).reshape(-1,3,n,n)
    return a


def _pao_design(inputs, mu, axes, ids, xp):
    op = _ArrayOps(xp, inputs)
    y = (inputs-op.const(mu))@op.const(axes)
    y = y/xp.sqrt(9.+y*y)
    x = op.concat((xp.ones_like(inputs[:, :1]), y), 1)
    z = x[:, op.index(ids)]
    return z.prod(dim=-1) if xp is torch else mx.prod(z, axis=-1)

def _projected_frame_fields(group):
    """Signed H and position blocks must be expressed in one AO frame.

    Dataset-specific conventions may confirm, but may never override,
    the convention declared on the electronic group. Active-shell masks
    always refer to canonical whole multiplets.
    """
    n = len(group.file["structures/atom_ptr"])-1
    for key in ("orbital_basis", "orbital_order", "bloch_gauge", "frame", "frame_id",
                "reference_cell", "reference_positions", "reference_atomic_numbers"):
        attrs = [group[k].attrs for k in ("H_realspace","position_residual")]
        declared = [v[key] for v in (group.attrs,*attrs) if key in v]
        if any(not np.array_equal(v,declared[0]) for v in declared):
            raise ValueError(f"Different H and position operator {key} declarations")
        if declared and key not in group.attrs and (key!="frame_id" or len(declared)!=2):
            raise ValueError(f"Declare common {key} on the electronic group")
    return {k:_quantum_field(group,k,n) for k in ("orbital_phase","orbital_permutation","reference_cell",
                     "reference_positions","reference_atomic_numbers") if k in group}


def _projected_frame(layout,group,i,index):
    inputs = {}
    for k,field in layout.items():
        row,bits = _quantum_selection(field,i,len(group.file["structures/atom_ptr"])-1)
        v = np.asarray(field[0][row])
        if not np.all(np.isfinite(bits)&(np.asarray(bits)>0)) or not np.isfinite(v).all():
            raise ValueError(f"The signed operator requires a complete {k} at row {i}")
        inputs[k] = v
    transform = _quantum_frame(_QuantumRecord(inputs=inputs),group,i)
    if transform is None:
        return None
    perm,phase = transform
    a,b = index[:,:2].T
    # Both operators are covariant in the AO bra and ket indices.
    # The vector index of the position operator is Cartesian, not orbital.
    return (np.arange(len(index))[:,None,None],perm[a,:,None],perm[b,None,:],
            phase[a,:,None]*phase[b,None,:].conj())


def _projected_real(group,span,order,key,active,transform,i):
    value = np.asarray(group[key][span])[order]
    mask = np.asarray(group[key+"_mask"][span])[order]
    if mask.shape != active.shape or value.shape != active.shape:
        raise ValueError(f"Expected one mask entry per {key} element in row {i}")
    factor = 1.
    if transform is not None:
        block,left,right,factor = transform
        if value.ndim==3:
            pos = block,left,right
        else:
            pos = (block[:,None],np.arange(3)[None,:,None,None],left[:,None],right[:,None])
            factor = factor[:,None]
        value,mask = value[pos],mask[pos]
    if not np.isfinite(mask).all() or not np.all(mask[active]>0):
        raise ValueError(f"Incomplete active {key} multiplet in training row {i}")
    value = np.where(active,value,0.)*factor
    if not np.isfinite(value).all() or np.any(np.abs(value.imag)>1.e-10):
        raise ValueError(f"Expected a finite real canonical {key} in training row {i}")
    return value.real


def _expand_environment(src,dst,w,out):
    """Isometric embedding when adding radial copies. Preserve the old blocks."""
    n,m = [sum(2*l+1 for l in s) for s in (src,dst)]
    ids = np.arange(m*m).reshape(m,m)[:n,:n].ravel()
    old = {row[0]:row[1:] for row in _environment_table(src)}
    for charge,u,v,channels,start,stop in _environment_table(dst):
        a,b,width,i,j = old[charge]
        mat = a@u[:,ids].T
        if width!=channels or not np.allclose(mat@mat.T,np.eye(len(a)),atol=1.e-11,rtol=0.):
            raise ValueError("Changing the orbital angular subspace needs a new environment fit")
        if v is not None and not np.allclose(b@v[:,ids].T,mat,atol=1.e-11,rtol=0.):
            raise ValueError("Inconsistent azimuthal partners in the expanded basis")
        value = w[:,i:j].reshape(len(w),width,-1)@w.new_tensor(mat)
        out[:,start:stop].copy_(value.reshape(len(w),-1))


def _pao_training(handle,radius):
    g = handle["electronic"]
    if (not g.attrs.get("orthogonal_wannier") or g.attrs.get("enable_soc") or
            g.attrs.get("position_gauge") != "residual_midpoint" or
            g["H_realspace"].attrs.get("unit") != "eV" or
            g["position_residual"].attrs.get("unit") != "angstrom"):
        raise ValueError("Projected H and X need one real orthonormal, centred orbital frame (eV and angstrom)")
    if not 0. < radius < float("inf"):
        raise ValueError("Use a positive finite PAO radius")
    convention = _projected_frame_fields(g)
    shells = _orbital_shells(g.attrs["orbital_basis"])
    deg = 2*np.asarray(shells)+1
    d = deg.sum()
    masks = np.zeros((119, d), bool)
    atoms, ids = handle["structures"], np.flatnonzero(handle["metadata/split"].asstr()[:] == "train")
    atomic = np.zeros((119,4,d,d))
    count = np.zeros(119)
    if not len(ids):
        raise ValueError("No training rows for operator fitting")
    blocks = []
    for i in ids:
        sl = slice(*atoms["atom_ptr"][i:i+2])
        span = slice(*g["block_ptr"][i:i+2])
        z = atoms["atomic_numbers"][sl].astype(np.int64)
        xyz, cell = atoms["positions"][sl], atoms["cell"][i]
        pbc = atoms["pbc"][i].astype(bool)
        if not len(z) or np.any((z<1)|(z>=len(masks))):
            raise ValueError("Projected frame requires atomic numbers in [1,118]")
        active = np.repeat(g["active_shells"][sl].astype(bool),deg,axis=1)
        for a, observed in zip(z,active):
            if not observed.any() or (count[a] and not np.array_equal(masks[a],observed)):
                raise ValueError("A species changed orbital frame or has no valence orbitals")
            masks[a] = observed
            count[a] += 1.
        index = g["block_index"][span]
        lookup = {tuple(q):l for l,q in enumerate(index)}
        if len(index)!=len(lookup):
            raise ValueError("Duplicate projected operator block")
        edges, rev = _paobonds(xyz, cell, pbc, radius)
        onsite = np.zeros((len(z),5),int)
        onsite[:,:2] = np.arange(len(z))[:, None]
        keys = np.concatenate([onsite,edges])
        try:
            order = [lookup[tuple(key)] for key in keys]
        except KeyError as err:
            raise ValueError(f"Incomplete projected orbital neighbourhood in training row {i}") from err
        expected = active[keys[:,0],:,None]&active[keys[:,1],None,:]
        transform = _projected_frame(convention,g,i,keys)
        ham = _projected_real(g,span,order,"H_realspace",expected,transform,i)
        dip = _projected_real(g,span,order,"position_residual",
                np.broadcast_to(expected[:,None],(len(keys),3,d,d)),transform,i)
        v = np.concatenate((ham[:,None],dip),1)
        if not np.allclose(v, v[np.r_[np.arange(len(z)), len(z)+rev]].swapaxes(-2,-1),
                           atol=1.e-7, rtol=1.e-6):
            raise ValueError("Projected operators must be reciprocal, including periodic images")
        np.add.at(atomic, z, v[:len(z)])
        if len(edges):
            a = torch.as_tensor(xyz,dtype=torch.float64)
            b = torch.as_tensor(cell,dtype=torch.float64)
            blocks.append((z,a,b,edges,v))
    atomic = _pao_spherical(atomic/np.maximum(count,1)[:,None,None,None],shells)
    return shells,masks,atomic,blocks


@dataclass(frozen=True)
class _PAOStars:
    """Verified stars of a real, spinless, nonmagnetic projected operator.

    The k mesh must map to itself, including the half step on even meshes.
    Reduce under a subgroup only after checking all H and D blocks, not a
    lattice guess. Time reversal is free because the stored residues already
    represent reciprocal pairs. Fractional translations cancel in the trace.
    """
    ids: np.ndarray
    inverse: np.ndarray
    count: np.ndarray
    rotations: tuple

    @classmethod
    def resolve(cls,z,x,cell,periodic,edges,values,shells,mesh,*,_rotations=None):
        p = np.asarray(periodic,bool)
        shape = tuple(np.where(p,mesh,1))
        pts = np.indices(shape).reshape(3,-1).T
        order = np.arange(len(pts))
        index = np.minimum(order,order[::-1])
        def tr():
            ids,inv,count = np.unique(index_tr,return_inverse=True,return_counts=True)
            return cls(ids,inv.reshape(-1),count,())
        index_tr = index
        actions = _geometric_q_actions(np.ascontiguousarray(cell,dtype='<f8').tobytes(),
            tuple(p),np.ascontiguousarray(x,dtype='<f8').tobytes(),
            np.ascontiguousarray(z,dtype='<i8').tobytes(),1.e-9,matrices=True)
        if not actions:
            return tr()
        material = np.column_stack((np.arange(len(z)),np.arange(len(z)),np.zeros((len(z),3),int)))
        ids = np.concatenate([material,edges])
        lookup = {tuple(q):i for i,q in enumerate(ids)}
        i,j = ids[:,:2].T
        # The same change of origin is used for H and the dipole residual.
        centre = np.asarray(shape)-1
        grid = pts*2-centre
        rotations,seen = [],set()
        y = torch.as_tensor(np.asarray(values),dtype=torch.float64) if _rotations is None else None
        for r,Q,ix,delta in actions:
            matrix = tuple(r.ravel())
            if matrix in seen and _rotations is None:
                continue
            w = np.rint(np.linalg.inv(r)).astype(int)
            shift = centre-centre@w
            if np.any(shift%2):
                continue
            dst = np.column_stack((ix[i],ix[j],ids[:,2:]@r.T+delta[j]-delta[i]))
            try:
                perm = [lookup[tuple(v)] for v in dst]
            except KeyError:
                return tr()
            if _rotations is None:
                q = y.new_tensor(Q)[None].expand(len(y),-1,-1)
                rotated = _pao_rotate(y[:,None].expand(-1,2,-1,-1,-1),q,shells,torch)[:,0]
                if not torch.allclose(rotated,y[perm],atol=1.e-10,rtol=1.e-11):
                    return tr()
            else:
                if len(lookup)!=len(ids) or len(perm)*(1+len(_rotations))>2**19:return tr()
                _rotations.append(np.argsort(perm))
            dest = np.ravel_multi_index(tuple(((grid@w+centre)//2).T),shape,mode="wrap")
            index = np.minimum(index,index_tr[dest])
            rotations.append(Q)
            seen.add(matrix)
        ids,inv,count = np.unique(index,return_inverse=True,return_counts=True)
        if np.any(index[ids]!=ids) or len(rotations)<2:
            return tr()
        return cls(ids,inv.reshape(-1),count,tuple(rotations))

    def project(self,table):
        if not self.rotations:
            return table
        # Matrix on the six symmetric pairs, and its tensor product with
        # the polar output index. Average responses, never wave functions.
        c = np.eye(6)[:,_IPA_EXPAND].reshape(6,3,3)
        R = np.array(self.rotations)
        t = R[:,None]@c@R[:,None].transpose(0,1,3,2)
        M = t.reshape(len(R),6,9)[:,:,_IPA_DYADS]
        L = M.mean(0)
        T = np.einsum('mji,mab->iajb',R,M).reshape(18,18)/len(R)
        a,b = table.linear@L,table.nonlinear@T
        p = table.plasma
        if p is not None:
            p = (R@p@R.transpose(0,2,1)).mean(0)
        if table.thermal is not None:
            x=table.thermal
            table=replace(table,thermal=replace(x,moments=x.moments@T))
        return replace(table,linear=a,nonlinear=b,plasma=p).verify()

class _ProjectedOpticalTeacher:

    def predict(self, numbers, positions, cell, pbc, occupied, *, mesh=6, eta=.08, xp=torch, symmetry=False,
                shg_quadrature="product"):
        """Return H, bond D and the compiled reciprocal teacher. No input labels.

        Shell masks remove *whole* multiplets from the solve. There are no
        zero-padded ghost bands. Geometry, cell and Z are independent arrays.
        """
        z = np.asarray(numbers,dtype=np.int64)
        x, a, axes = np.asarray(positions,float), np.asarray(cell,float), np.asarray(pbc,bool)
        if not len(z) or z.ndim!=1 or not isinstance(mesh,(int,np.integer)) or mesh<1:
            raise ValueError("Expected a nonempty species vector and a positive integer mesh")
        if x.shape!=(len(z),3) or a.shape!=(3,3) or axes.shape!=(3,) or not np.isfinite(x).all():
            raise ValueError("Expected positions (N,3), lattice (3,3), periodic flags (3,)")
        if not np.isfinite(a).all() or (axes.any() and np.linalg.matrix_rank(a[axes])!=axes.sum()):
            raise ValueError("Invalid lattice in the periodic subspace")
        edges, rev = _paobonds(x,a,axes,self.radius)
        n = len(z)
        k = _ipa_quadrature(tuple(axes),int(mesh))
        row = _BandRow(slice(0,n), np.arange(len(rev)),
            np.r_[np.arange(n)*(n+1),edges[:,0]*n+edges[:,1]],edges[:,0],
            np.vstack((np.zeros((n,3),dtype=np.int64),edges[:,2:])),k,occupied,
            orthogonal=True,real_hopping=True)
        with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
            def array(v):
                return torch.as_tensor(v,dtype=torch.float64) if xp is torch else mx.array(v,dtype=mx.float64)
            xyz, lattice = array(x), array(a)
            values = self.blocks(z,xyz,lattice,edges,rev,xp)
            h, dip = _bpair(values[:,0],xp), _bpair(values[:,1:],xp)
            sel = _bindex(np.flatnonzero(self.masks[z]), xyz, xp)
            def reduce(m):
                if xp is torch:
                    return m.index_select(-3,sel).index_select(-2,sel)
                return mx.take(mx.take(m,sel,axis=-3),sel,axis=-2)
            stars = None
            if symmetry and len(k)>1:
                stars = _PAOStars.resolve(z,x,a,axes,edges,values,self.shells,int(mesh))
                k = k[stars.ids]
            def frames():
                for first in range(0,len(k),16):
                    pts = k[first:first+16]
                    ph = _band_phase(pts,row.offset,h,xp)
                    hj,_ = _ipa_jet(h,None,row,pts,xyz,lattice,xp,phase=ph)
                    site = tuple(map(reduce,_ipa_position_jet(dip,row,pts,xyz,lattice,ph,True,xp)))
                    yield _ipa_rotate_jet(reduce(hj),None,xp,site)
            def levels_at(points):
                return _band_values(reduce(_bloch_blocks(h,row,points,xp)), None, xp)
            witness = None
            if any(axes):
                witness = _ipa_extrema(levels_at(_ipa_edge_probes(tuple(axes),True)),occupied,xp)
            pose = FrozenOpticalTransitions.geometry(z,x,a,axes)
            # Reuse the frame for small samples only. For large grids do
            # not retain the first and second Bloch jets across tiles.
            if len(k)*len(sel)**2 <= 16384:
                data = list(frames())
                levels = _bcat([s[0] for s in data],0,xp)
            else:
                data = frames
                levels = _bcat([levels_at(k[i:i+16]) for i in range(0,len(k),16)],0,xp)
            witness = _ipa_edge_guard(levels_at,occupied,axes,k,mesh,levels,witness,xp)
            table = FrozenOpticalTransitions.compile(data,occupied,pose,mesh=mesh,
                source="projected_train",fingerprint=self.fingerprint(),eta=eta,edge_witness=witness,
                multiplicity=None if stars is None else stars.count,shg_quadrature=shg_quadrature)
            levels = np.asarray(levels)
            if stars is not None:
                table = stars.project(table)
                levels = levels[stars.inverse]
            return dict(H_realspace=h,position_residual=dip,band_layout=row,eigenvalues_k=levels,
                        integrated_k_points=len(k),transitions=table)
