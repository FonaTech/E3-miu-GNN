
_BAND_RADIAL_SIZE = 24
_BAND_LOCAL_FIELDS = ("environment_shift", "ligand_field")
_BAND_PAIR_FIELDS = ("bond_shell", "spin_orbit_shell")
_BAND_EXTENSION = ("shell_energy", "radial", "radial_chem", "soc_shell", "crystal_field", "species_energy",
                   *_BAND_LOCAL_FIELDS, *_BAND_PAIR_FIELDS, "multicentre", "site_triangle")


@functools.lru_cache(maxsize=24)
def _two_centre_tables(shells, *, ds=0.):
    """Natural-parity two-centre harmonics in the same real CG convention.

    Each ordered pair has min(l1,l2)+1 independent radial integrals. In
    particular the s_A-p_B and p_A-s_B integrals need not be negatives
    of each other, even when every site vector vanishes by site symmetry.
    """
    sectors, table, angular = _orbital_cg(shells)
    n = angular.shape[-1]
    diagonal = np.repeat(np.eye(len(shells)), [2*l+1 for l in shells], axis=1)
    diagonal = diagonal[:, :, None]*np.eye(n)[None]
    # Coefficients of localized trial orbitals, projected with the same
    # intertwiners. A choice of the z axis here only sets the sigma/pi
    # convention. The resulting reduced matrix elements are scalars.
    sizes = np.array([2*l+1 for l in shells])
    start = np.r_[0, sizes.cumsum()]
    bond = np.zeros((n, n))
    for i, a in enumerate(shells):
        for j, b in enumerate(shells):
            block = bond[start[i]:start[i+1], start[j]:start[j+1]]
            if a == b == 0 and i == j == 0:
                block[0, 0] = -1.
            elif a == b == 1:
                block[:] = np.diag([-.44, 1.65, -.44])
            elif a == 0 and b == 1:
                block[0, 1] = 1.13 if i == 0 else 1.
            elif a == 1 and b == 0:
                block[1, 0] = -1.13 if j == 0 else -1.
            elif b == a == 2:
                block[:] = ds*np.diag([-.13,.70,-1.15,.70,-.13])
            elif a == 2 and b == 0:
                block[2, 0] = -ds
            elif a == 0 and b == 2:
                block[0, 2] = -ds
            elif a == 1 and b == 2:
                block[0, 1] = block[2, 3] = .6*ds
                block[1, 2] = -1.25*ds
            elif a == 2 and b == 1:
                block[1, 0] = block[3, 2] = -.6*ds
                block[2, 1] = 1.25*ds
    pieces, reduced, angular_rows, at = [], [], [], 0
    for l, odd, copies in sectors:
        size = (2*l+1)*copies
        if not odd:
            t = table[at:at+size]
            angular_rows.append(t)
            harmonics = _orbital_harmonics()[l].reshape(2*l+1, -1)
            ref = harmonics[:, -1]  # u = (0, 0, 1)
            reduced.extend(((t @ bond.ravel()).reshape(copies, -1) @ ref)/(ref @ ref))
            pieces.append((l, copies, harmonics))
        at += size
    return diagonal, pieces, np.concatenate(angular_rows, axis=0), np.asarray(reduced)


def _bond_radial_basis(r, radius, k, xp):
    """Normalized radial interpolant shared by hopping and bond derivatives."""
    x = r/radius
    z = (x[:, None]*(k-1)-_barray(np.arange(k), r, xp))/.72
    basis = torch.exp(-.5*z*z) if xp is torch else _mlx_exp(-.5*z*z)
    envelope = _c2_cutoff_unit(xp.clip((x-.78)/.22, 0., 1.))
    basis = basis*(envelope/(_bsum(basis, 1, xp)+1.e-30))[:, None]
    return basis


def _epc_guard_digits(x, xp):
    """Extra accumulation precision where the Hermitian solver already supports it."""
    return x.dtype == xp.float32 and (xp is not torch or x.device.type == "cpu")


def _epc_real_blocks(p, features, edges, basis, basis3, shells, soc, orthogonal, moments, radius, xp, *, paired=None):
    """Avoid intermediate rounding of close-band spinors' real-space generator.

    Accumulate angular, radial, ligand and on-site matrix elements together
    on the Hermitian solver's native stream. The backbone, all learned
    features, stored blocks and public results remain in working precision.
    """
    def wide(x):
        if xp is torch:
            return x.double() if torch.is_tensor(x) and x.dtype == torch.float32 else x
        return x.astype(mx.float64) if isinstance(x, mx.array) and x.dtype == mx.float32 else x
    def lift(values, keys):
        return {k: wide(values[k]) for k in keys if k in values}
    with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
        w = lift(p, p)
        nodes = lift(features, ("s", "v", "a", "t2", "t3", "site_z", "band_source_s", "band_site_z", "band_multipoles"))
        geom = lift(edges, ("edge_s", "edge_s_anti", "edge_v", "edge_v_sym", "edge_a", "edge_a_sym",
                            "edge_t2", "edge_t2_sym", "edge_t3", "edge_t3_anti", "edge_index",
                            "edge_rev_index", "is_onsite_edge", "edge_vec"))
        v = geom["edge_vec"]
        geom["edge_r"] = xp.sqrt(xp.clip(_bsum(v*v, -1, xp), 1.e-24, None))
        spare = lift(paired, paired) if paired is not None else None
        blocks = _band_real_blocks(w, nodes, geom, wide(basis), wide(basis3), shells, soc, orthogonal,
                                   wide(moments), xp, radius=radius, paired=spare)
        return tuple(a.float() if xp is torch else a.astype(mx.float32) for a in blocks)


@functools.lru_cache(maxsize=24)
def _band_ligand_axes(shells):
    """Traceless parts of a local sigma-bond projector, resolved by rank.

    Rotate |l,0><l,0| in the real CG basis. For a p shell this has
    one L=2 contribution. The two L=2,4 contributions on d orbitals
    admit independent strengths, as required with ligand pi bonding.
    The isotropic trace remains entirely with the existing energy head.
    """
    n = sum(2*l+1 for l in shells)
    _, pieces, table, _ = _two_centre_tables(shells)
    result = {}
    start = 0
    for rank, copies, tensor in pieces:
        stop = start+copies*(2*rank+1)
        if rank in (2, 4):
            rows = table[start:stop].reshape(copies, 2*rank+1, n*n)
            pole = tensor[:, -1]
            selected, reduced = [], []
            for l in (1, 2):
                if l not in shells or 2*l < rank:
                    continue
                pos = sum(2*a+1 for a in shells[:shells.index(l)]) + l
                weights = (rows[:, :, pos*(n+1)] @ pole) / (pole @ pole)
                selected.append(l)
                reduced.append(np.einsum("c,cmi->mi", weights, rows))
            if reduced:
                result[rank] = (tuple(selected), np.stack(reduced))
        start = stop
    return result


@functools.lru_cache(maxsize=24)
def _band_ligand_matrix(shells, angular):
    """Scalar potential in eV per bond and traceless changes of the active shells."""
    basis = _two_centre_tables(shells)[0]
    n = basis.shape[-1]
    rows = []
    if angular:
        rows.extend(.25*block.reshape(-1, n*n) for _, block in _band_ligand_axes(shells).values())
    rows.append(basis.reshape(-1, n*n))
    return np.concatenate(rows, axis=0)


def _chemical_hopping(p, z, src, dst, r, envelope, xp):
    """Bilinear two-centre transfer in invariant shell descriptors.

    The electronic kinetic unit hbar²/(m r²) has energy units. Use a
    Bohr-radius soft core and a smooth contact reducer to complement the
    absolute radial interpolant. Nonseparable donor/acceptor coefficients
    remain linear in the real-space fit. Reciprocity is imposed once,
    together with the other directed matrix elements.
    """
    atoms = _barray(_neutral_shell_table(), r, xp)[z.reshape(-1)]
    left, right = atoms[src], atoms[dst]
    x = r/(left[:, 0]+right[:, 0]+1.e-3)
    x2 = x*x
    unit = 7.619964232*envelope/((r*r+.529177210903**2)*(1.+x2*x2))
    pair = (left[:, 1:, None]*right[:, None, 1:]).reshape(len(r), -1)
    return (pair @ p["bond_shell"]) * (unit/math.sqrt(_SHELL_DESCRIPTOR_SIZE))[:, None]


@functools.lru_cache(maxsize=16)
def _environment_table(shells):
    """Real O(2) intertwiners for the Hamiltonian in a right-handed local basis."""
    # The orbital pair transforms as D_i x D_j, graded by the azimuthal order.
    sectors = []
    i = 0
    for m, (u, v) in enumerate(_pao_angular_basis(shells, orbital_only=True)):
        parity = -1 if m==2*max(shells)+1 else 1
        keep = np.sum(u*u,0)>.99
        if not np.any(keep):
            continue
        a = u[:,keep].T.copy()
        b = v[:,keep].T.copy() if v is not None else None
        n = (1 if parity < 0 else (5-m))*3
        j = i+n*len(a)
        sectors.append((m if parity>0 else -1,a,b,n,i,j))
        i = j
    return tuple(sectors)


def _multicentre_moments(vec, numbers, index, radius, xp, *, reduction=None):
    """Ranks zero through four of the local density, once per atom.
    The radius is bounded by the core halo so Exact-AD has every neighbour
    of both endpoints. All angular channels die smoothly with the cutoff.
    """
    if numbers is None:
        raise ValueError("The multipole hopping model requires atomic numbers")
    op = _ArrayOps(xp,vec)
    a,b = index
    if not len(vec):
        return op.const(np.zeros((len(numbers),35,3)))
    r = xp.sqrt(op.floor(op.sum(vec*vec,1),1.e-24))
    u = _bond_axis(vec,r,xp)
    z = numbers.reshape(-1)
    table = op.const(_neutral_shell_table())[z]
    x = r/(table[a,0]+table[b,0]+1.e-3)
    # Smooth chemical moment at the source of a directed, translated hopping.
    env = _c2_cutoff_unit(op.clip(r/radius,0.,1.))
    w = xp.where(r>1.e-10,env/(1.+x*x*x*x),xp.zeros_like(r))
    weights = op.stack((w,w*2.*(x-1.),w*table[b,-1]),1)
    mono = [xp.ones_like(w[:,None])]
    for l in range(1,5):
        i,d,_,_ = _pao_paths(l)
        mono.append(mono[-1][:,op.index(i)]*u[:,op.index(d)])
    tensor = op.concat(mono,1)
    q = tensor[:,:,None]*weights[:,None,:]
    if reduction is None:
        moments = op.scatter(q,a,len(z))
    else:
        order, segment = reduction
        moments = segment.sum(q if order is None else q[order])
    return moments/(1.+moments[:,:1,:1])


def _multicentre_design(features, edges, shells, radial, xp):
    """Contract each local moment with u^(l-m) (n + i t)^m in a bond frame.

    The real and imaginary parts are the two partners of the same O(2)
    representation. Their coefficient is shared exactly. Reflection gives
    complex conjugation. Switching the arbitrary transverse axis cannot
    change a matrix element, even for collinear and tetrahedral sites.
    """
    r = edges["edge_r"]
    op = _ArrayOps(xp,r)
    a,b = edges["edge_index"]
    u = _bond_axis(edges["edge_vec"],r,xp)
    axis = op.eye(3)[op.stop(xp.argmin(xp.abs(u),axis=1))]
    normal = axis-u*op.sum(axis*u,1)[:,None]
    normal = normal/xp.sqrt(op.sum(normal*normal,1))[:,None]
    tangent = (torch.linalg.cross if xp is torch else _mlx_xcross)(u,normal)
    frame = op.stack((u,normal,tangent),2)
    mom = features["band_multipoles"]
    z = features.get("band_site_z",features.get("bond_z",features["site_z"])).reshape(-1)
    size = op.const(_neutral_shell_table()[:,-1])[z]
    paths, moments = [], []
    start = 0
    for l in range(5):
        stop = start+(l+1)*(l+2)//2
        moments.append(mom[:,start:stop,:][a])
        start = stop
        _,_,p,valid = _pao_paths(l+1)
        paths.append((op.index(p),op.const(valid)))

    def mul(x,u,l):
        p,mask = paths[l]
        return op.sum(x[:,p]*mask[None]*u[:,None,:],2)
    def contract(t,l):
        return op.sum(t[:,:,None]*moments[l],1)

    D = _bond_orbital_rotation(frame,shells,xp)
    re, im = xp.ones_like(r[:,None]),xp.zeros_like(r[:,None])
    factors = []
    wedge = None  # transverse pseudoscalar exists only after both m=1 partners
    for m, A, B, n, i, j in _environment_table(shells):
        cr, ci = re, im
        real, imag = [], []
        if m < 0:
            if wedge is None:
                raise ValueError("An odd m=0 sector requires both polar m=1 moments")
            real = wedge
            imag = None
        else:
            for l in range(m,5):
                real.append(contract(cr,l))
                if m:
                    imag.append(contract(ci,l))
                if l<4:
                    cr = mul(cr,u,l)
                    if m:
                        ci = mul(ci,u,l)
            real,imag = op.concat(real,1),op.concat(imag,1) if m else None
            if m:
                mag = 1./xp.sqrt(.025**2+op.sum(real*real+imag*imag,1)[:,None])
                real,imag = real*mag,imag*mag
            if m == 1:
                wedge = real[:,:3]*imag[:,3:6]-imag[:,:3]*real[:,3:6]
            if m < 2*max(shells):
                re,im = (mul(re,normal,m)-mul(im,tangent,m),mul(re,tangent,m)+mul(im,normal,m))
        factors.append((real,imag,op.const(A),op.const(B) if B is not None else None,i,j))
    radial = op.concat((radial,radial*size[a][:,None],radial*size[b][:,None]),1)
    return D, radial, factors


@functools.lru_cache(maxsize=1)
def _site_triangle_basis():
    # A field built from one bond cannot distinguish two differently
    # oriented environments with the same bond-length histogram. Couple
    # *two* neighbour moments before projecting onto an orbital block.
    # Contraction with the same c.g. intertwiners as H fixes all signs.
    proj = np.zeros((25,35))
    start = 0
    for l,T in enumerate(_orbital_harmonics()):
        powers = tuple(itertools.combinations_with_replacement(range(3),l))
        for c,indices in enumerate(itertools.product(range(3),repeat=l)):
            proj[l*l:(l+1)**2,start+powers.index(tuple(sorted(indices)))] += T.reshape(2*l+1,-1)[:,c]
        start += len(powers)
    groups,rows,_ = _orbital_cg((0,1,2))
    spans = {}
    shift = 0
    for l,odd,mul in groups:
        count = (2*l+1)*mul
        spans[l,odd] = (slice(shift,shift+count),mul)
        shift += count
    return proj,rows,spans


def _site_triangle_channels(moment,shells,xp):
    proj,rows,spans = _site_triangle_basis()
    op = _ArrayOps(xp,moment)
    values = op.const(proj)@moment
    n = len(values)
    # Form the 1 ⊕ 3 ⊕ 5 representation for each radial channel. The
    # rank-3 and rank-4 single-neighbour moments are retained as well.
    low = xp.swapaxes(values[:,:9],1,2)
    pairs = (low[:,:,None,:,None]*low[:,None,:,None,:]).reshape(n,9,81)
    channels = pairs@op.const(rows.T)
    # Local response to a change of monopole and anisotropy. These
    # are invariants assembled from the same radial moments on every site.
    power = op.concat((xp.ones_like(values[:,:1,0]),values[:,0,:],
                       _bsum(values[:,1:4,0]**2,1,xp)[:,None],
                       _bsum(values[:,4:9,0]**2,1,xp)[:,None]),1)
    result = []
    for l,odd,_ in _orbital_cg(shells)[0]:
        take,mul = spans[l,odd]
        u = xp.swapaxes(channels[:,:,take].reshape(n,9*mul,2*l+1),1,2)
        if not odd:
            u = op.concat((values[:,l*l:(l+1)**2],u),2)
        result.append((u[:,:,:,None]*power[:,None,None,:]).reshape(n,2*l+1,-1))
    return result


def _site_triangle_width():
    return 6*max(9*n+3*(1-odd) for (l,odd),(_,n) in _site_triangle_basis()[2].items())


def _site_triangle_blocks(weight,features,shells,xp):
    groups,T,D = _orbital_cg(shells)
    n = len(features["s"])
    inputs = features.get("site_triangle")
    if inputs is None:
        inputs = _site_triangle_channels(features["band_multipoles"][:n],shells,xp)
    start = 0
    components = []
    for (l,odd,copies),v in zip(groups,inputs):
        q = v@weight[start:start+copies,:v.shape[-1]].T
        components.append(xp.swapaxes(q,1,2).reshape(n,(2*l+1)*copies))
        start += copies
    return (_bcat(components,1,xp)@_barray(T,weight,xp)).reshape(n,D.shape[-1],D.shape[-1])


def _multicentre_hopping(weight, design, xp):
    D, radial, factors = design
    n, d = len(radial),D.shape[-1]
    op = _ArrayOps(xp,radial)
    # Contract one sector at a time for large d-shell bases.
    c = radial@weight if n*weight.shape[1] <= 2**20 else None
    block = 0.
    for real,imag,A,B,start,stop in factors:
        coeff = radial@weight[:,start:stop] if c is None else c[:,start:stop]
        v = coeff.reshape(n,-1,len(A))
        block = block+(real[:,None,:]@v)[:,0]@A
        if B is not None:
            block = block+(imag[:,None,:]@v)[:,0]@B
    return D@block.reshape(n,d,d)@op.T(D)


def _two_centre_hopping(p, features, edges, shells, radius, xp, *, paired=None):
    """C² band-only radial channel with centre-specific chemical modulation.

    The PES cutoff and radial grid stay untouched. Contract features at
    atoms before gathering. The final adjoint projection pairs opposite
    translated blocks, including self images, once in _band_real_blocks.
    """
    _, pieces, table, _ = _two_centre_tables(shells)
    r = edges["edge_r"]
    u = _bond_axis(edges["edge_vec"],r,xp)
    source = edges["edge_index"][0]
    s = features.get("band_source_s", features["s"])
    s = s / xp.sqrt(s.shape[1] + _bsum(s*s, 1, xp))[:, None]
    k, width = p["radial"].shape
    chemistry = (s @ p["radial_chem"]).reshape(-1, k, width)
    basis = _bond_radial_basis(r, radius, k, xp)
    radial = basis @ p["radial"] + (basis[:, None, :] @ chemistry[source])[:, 0]
    field = basis @ p["crystal_field"] if "crystal_field" in p else None
    # A scalar shift depends on the ligand species. The angular
    # response to the same bond depends on the central shell. Both
    # are on-site fields, including contributions from periodic images.
    species = features.get("band_site_z", features.get("site_z"))
    if species is not None and "bond_shell" in p:
        radial = radial+_chemical_hopping(p, features.get("bond_z", species), source, edges["edge_index"][1], r,
                                           _bsum(basis, 1, xp), xp)
    count = features.get("band_central_edges", r.shape[0])
    ligand = shift = None
    if species is not None and "environment_shift" in p:
        z = species.reshape(-1)
        # Local AD carries a second copy for reciprocal hopping only.
        block = basis[:count, None, :]
        other = z[edges["edge_index"][1][:count]]
        shift = (block @ p["environment_shift"][other])[:, 0]
        if "ligand_field" in p:
            center = z[source[:count]]
            ligand = (block @ p["ligand_field"][center])[:, 0]
            axes = _band_ligand_axes(shells)
            pos = 0
    # A polar derivative has its own reduced radial matrix elements.
    # In the paired path all three channels see identical directions,
    # cutoff and interpolant. One angular expansion suffices.
    channels = 1
    if paired is not None:
        if paired["bond_response"].shape[0] != k:
            raise ValueError("Mismatched bond and hopping radial grids")
        bond = _epc_bond_radial(paired["bond_response"], basis, edges, xp,
                                features, paired.get("bond_contrast"))
        radial = _bcat((radial[:, None], bond), 1, xp)
        channels = 3
    offset = 0
    powers = [xp.ones_like(r[:, None]), u]
    values, start = [], 0
    local, fields = [], []
    for l, copies, tensor in pieces:
        while len(powers) <= l:
            powers.append((powers[-1][:, :, None]*u[:, None, :]).reshape(r.shape[0], -1))
        y = powers[l] @ _barray(tensor, r, xp).T
        scalars = radial[..., start:start+copies]
        if paired is None:
            values.append((scalars[:, :, None]*y[:, None, :]).reshape(r.shape[0], -1))
        else:
            values.append((scalars[..., None]*y[:, None, None, :]).reshape(r.shape[0], channels, -1))
        start += copies
        if ligand is not None and l in axes:
            ids, _ = axes[l]
            sl = ligand[:, pos:pos+len(ids)]
            fields.append((sl[:, :, None]*y[:count, None, :]).reshape(count, -1))
            pos += len(ids)
        if field is not None and l >= 3:
            # Tetrahedral p-d mixing and cubic e_g/t_2g splitting survive
            # even when the first two moments of a neighbour shell vanish.
            scale = field[:, offset:offset+copies]
            local.append((scale[:count, :, None]*y[:count, None, :]).reshape(count, -1))
            offset += copies
    n = _orbital_cg(shells)[2].shape[1]
    transform = _barray(table, r, xp)
    coeff = _bcat(values, -1, xp).reshape(r.shape[0]*channels, -1) @ transform
    hopping = coeff.reshape(-1, n, n)
    onsite = None
    if local or shift is not None:
        # One reduction over central bonds. Contract only after the
        # reduction, keeping the per-edge allocation independent of n².
        split = sum(v.shape[1] for v in local)
        items = local+fields
        if shift is not None:
            items.append(shift)
        x = _bcat(items, 1, xp)*(~edges["is_onsite_edge"][:count])[:, None]
        if "band_shell_reduce" in features:
            order, segment = features["band_shell_reduce"]
            shell = segment.sum(x if order is None else x[order])
        else:
            shell = _bscatter(x, source[:count], features["s"].shape[0], xp)
        if local:
            # Keep the historical contraction and summation order.
            onsite = .25*(shell[:, :split] @ transform[-split:]).reshape(-1, n, n)
        if shift is not None:
            polar = _band_ligand_matrix(shells, ligand is not None)
            value = (shell[:, split:] @ _barray(polar, r, xp)).reshape(-1, n, n)
            onsite = value if onsite is None else onsite+value
    extra = None
    if "multicentre" in p:
        design = features.get("band_environment_design")
        if design is None:
            design = _multicentre_design(features, edges, shells, basis, xp)
        extra = _multicentre_hopping(p["multicentre"], design, xp)
    if paired is None:
        return hopping if extra is None else hopping+extra, onsite
    packed = hopping.reshape(r.shape[0], channels, n, n)
    bond = _epc_stretch_pairs(packed[:, 1:], edges, False, xp)
    return packed[:, 0] if extra is None else packed[:, 0]+extra, onsite, bond, basis @ paired["bond_turn"]


def _band_metric_seed_size(shells):
    """Keep the legacy on-site seed and block norm fixed when appending p*, d*."""
    return sum(2*l+1 for l in shells[:4])


def _band_real_blocks(p, features, edges, basis, basis3, shells, soc, orthogonal, moments, xp, *,
                      derivative=False, radius=7.5, epc_precision=False, paired=None):
    if epc_precision:
        return _epc_real_blocks(p, features, edges, basis, basis3, shells, soc, orthogonal,
                                moments, radius, xp, paired=paired)
    # With S=I its derivative vanishes identically. Pack the independent
    # polar derivative into that otherwise unused contraction lane. The
    # Hamiltonian and the derivative share harmonics, never coefficients.
    if paired is not None and (soc or not orthogonal or derivative):
        raise ValueError("Paired EPC projection requires real, orthogonal orbitals")
    def weight(name):
        if paired is not None:
            return _bcat((p[name][:1], paired[name][:1]), 0, xp)
        return p[name][:1] if orthogonal else p[name]
    h0, l0 = _orbital_blocks(features, weight("onsite"), shells, basis, basis3, xp, False)
    if "site_triangle" in p:
        h0 = h0+_site_triangle_blocks(p["site_triangle"],features,shells,xp)
    rev, onsite = edges["edge_rev_index"], edges["is_onsite_edge"]
    # MLX cannot scatter the adjoint of a gather into a zero-length
    # axis. Empty crystals still have a differentiable on-site operator.
    if rev.shape[0]:
        he, se = _orbital_blocks(edges, weight("hopping"), shells, basis, basis3, xp, True)
    else:
        he = se = _barray(np.empty((0, h0.shape[1], h0.shape[2])), h0, xp)
    derivatives = []
    if "shell_energy" in p:
        orbitals = _barray(_two_centre_tables(shells)[0], h0, xp)
        energies = p["shell_energy"][None]
        z = features.get("site_z")
        if z is not None and "species_energy" in p:
            # A chemical shift is shared by every m and spin in the shell.
            # It survives changes in the size/order of the element table.
            energies = energies + p["species_energy"][z.reshape(-1)]
        h0 = h0 + (energies @ orbitals.reshape(len(shells), -1)).reshape(-1, *h0.shape[1:])
        if rev.shape[0]:
            hopping, crystal, *derivatives = _two_centre_hopping(
                p, features, edges, shells, radius, xp, paired=paired)
            he = he + hopping
            if crystal is not None:
                h0 = h0 + crystal
    valid = (rev >= 0) & ~onsite
    rev = xp.where(valid, rev, xp.zeros_like(rev))
    def reciprocal(x, odd=False):
        return .5 * (x + (-1. if odd else 1.)*_bt(x[rev], xp)) * valid[:, None, None]
    h0 = .5*(h0 + _bt(h0, xp))
    n = h0.shape[-1]
    if paired is not None:
        b = reciprocal(se) if rev.shape[0] else se
        polar = _bpair(.5*(l0+_bt(l0, xp)), xp), _bpair(b, xp)
    eye = _barray(np.eye(n), h0, xp)
    if derivative:
        # A metric derivative is Hermitian but need not be positive.
        s0 = .5*(l0 + _bt(l0, xp)) * (0. if orthogonal else 1.)
    else:
        # A scalar seed avoids a stationary diagonal at L=0. Limit the
        # positive update in an orbital-frame invariant norm. Together
        # with the hopping bound, 0.15 I <= S(k) <= 6.85 I, so even
        # extreme on-site anisotropy gives condition number < 46.
        if orthogonal:
            s0 = xp.broadcast_to(eye, h0.shape)
        else:
            # Seed only the legacy angular manifold. Seeding a new shell
            # would alter even the old diagonal via the shared norm.
            d = _band_metric_seed_size(shells)
            seed = eye if n == d else _barray(np.diag(np.arange(n) < d), h0, xp)
            l0 = l0 + .01*seed
            l0 = l0 / xp.sqrt(1. + .2*_bsum(l0*l0, (1, 2), xp))[:, None, None]
            s0 = eye + l0 @ _bt(l0, xp)
    if rev.shape[0]:
        he = reciprocal(he)
        se = xp.zeros_like(se) if orthogonal else reciprocal(se)
    if not soc:
        base = _bpair(h0, xp), _bpair(he, xp), _bpair(s0, xp), _bpair(se, xp)
        return base if paired is None else (*base, *polar, *derivatives)
    angular = _barray(_orbital_cg(shells)[2], h0, xp)
    a = features.get("a")
    if a is None:
        a = xp.zeros_like(features["v"])
    # Atomic L.S and environment-dependent axial SOC are time-even.
    atomic = (features["s"] @ p["soc_atomic"])[:, None, None, None]*angular[None]
    if "soc_shell" in p:
        shell_soc = _bsum(p["soc_shell"][:, None, None]*orbitals, 0, xp)
        atomic = atomic + (shell_soc[None] @ angular)[None]
        if features.get("site_z") is not None and "spin_orbit_shell" in p:
            # An invariant per-site radial coefficient times the atomic
            # angular generators is time-even. Never split a Kramers pair.
            spin_z = features["site_z"].reshape(-1)
            site = p["spin_orbit_shell"][spin_z]
            diag = site @ _barray(np.repeat(np.eye(len(shells)), [2*l+1 for l in shells], axis=1), h0, xp)
            atomic = atomic+diag[:, None, :, None]*angular[None]
    axial = xp.einsum("nhm,h->nm", a, p["soc_axis"])
    atomic = atomic + xp.einsum("nm,mlij->nlij", axial, _barray(
        np.einsum("mlb,bij->mlij", np.cross(np.eye(3)[:, None], np.eye(3)[None]), _orbital_cg(shells)[2]), h0, xp))
    mag = None
    if moments is not None:
        mag = (features["s"] @ p["exchange"])[:, None, None, None]*moments[:, :, None, None]*eye[None, None]
    if not rev.shape[0]:
        empty = _barray(np.empty((0, 2*n, 2*n, 2)), h0, xp)
        return _spinor_expand(h0, atomic, mag, xp), empty, _spinor_expand(s0, None, None, xp), empty
    edge_axis = xp.einsum("nhm,h->nm", edges["edge_a"] + edges["edge_a_sym"], p["soc_axis"])
    raw = (edges["edge_s"] @ p["soc_atomic"])[:, None, None, None]*angular[None]
    raw = raw + edge_axis[:, :, None, None]*eye[None, None]
    axial_hop = .5*(raw - _bt(raw[rev], xp))*valid[:, None, None, None]
    return (_spinor_expand(h0, atomic, mag, xp), _spinor_expand(he, axial_hop, None, xp),
            _spinor_expand(s0, None, None, xp), _spinor_expand(se, None, None, xp))
