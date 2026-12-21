

def _epc_incidence_layout(n, pairs, offsets, partner):
    # Start with the site's own displacement and every hopping neighbor.
    src, dst = np.divmod(pairs, n)
    count = np.bincount(src, minlength=n)
    order = src.argsort(kind="stable")
    starts = np.cumsum(count)-count
    m = count[src]
    e = np.repeat(np.arange(len(src)), m)
    point = order[np.repeat(starts[src]-np.cumsum(m)+m, m) + np.arange(len(e))]
    first = np.column_stack((e, dst[point], offsets[point]))
    flipped = np.column_stack((partner[e], dst[point], offsets[point]-offsets[e]))
    # Integer column sorting avoids structured-record comparisons and
    # has no dependence on the range of image indices or a packed hash.
    tri = np.concatenate((first, flipped))
    order = np.lexsort(tri.T[::-1])
    unique = tri[order]
    begin = np.r_[True, (unique[1:] != unique[:-1]).any(axis=1)]
    triples = unique[begin]
    ids = np.empty_like(order)
    ids[order] = np.cumsum(begin)-1
    # A duplicate describes the same physical atom. Keep one displacement row.
    left, right = np.split(ids, 2)
    rev = np.empty(len(triples), dtype=int)
    rev[left], rev[right] = right, left
    bond = np.full(len(triples), -1, dtype=int)
    bond[left] = point
    sizes = np.bincount(triples[:, 0], minlength=len(src))
    return triples, rev, bond, sizes


def _epc_triplet_index(rows, device):
    """Sparse row metadata for g_short_realspace: H row, primitive atom, R_p."""
    index = np.concatenate([np.column_stack((r.records[r.triples[:, 0]],
                                            r.triples[:, 1]+r.band.nodes.start, r.triples[:, 2:]))
                            for r in rows])
    return torch.as_tensor(index, device=device, dtype=torch.long)


def _epc_rotation_stencil(row, positions, cell, radius):
    """Local least-squares angular displacement on the fixed observation geometry.

    Solve sum w (|r|^2 I - r r^T) theta = sum w r x (u_j - u_i).
    The small 3x3 stencil per site is geometry metadata, like Bloch phases.
    A smooth inverse suppresses unresolved twists of isolated/linear sites.
    """
    n = len(positions)
    src, dst = np.divmod(row.pairs[n:], n)
    r = positions[dst]+row.offset[n:]@cell-positions[src]
    length2 = np.einsum("ij,ij->i", r, r)
    weight = _c2_cutoff_unit(np.minimum(1., np.sqrt(length2)/radius))**2
    gram = np.zeros((n, 3, 3))
    np.add.at(gram, src, weight[:, None, None]*(length2[:, None, None]*np.eye(3)-r[:, :, None]*r[:, None]))
    values, frame = np.linalg.eigh(gram)
    inv = (frame*(values/(values**2+1.e-14))[:, None, :])@frame.transpose(0, 2, 1)
    # Columns of skew are r cross e_a.
    skew = np.cross(r[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
    links = inv[src]@(weight[:, None, None]*skew)
    home = np.zeros_like(gram)
    np.add.at(home, src, -links)
    return np.concatenate((home, links))


@functools.lru_cache(maxsize=16)
def _epc_generators(shells, soc):
    # Active rotations in the real (py,pz,px) convention and, if present,
    # the spin-1/2 representation on the interleaved spin index.
    orbital = -_orbital_cg(shells)[2]
    if not soc:
        return orbital
    sigma = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])
    g = np.kron(orbital, np.eye(2))-.5j*np.kron(np.eye(orbital.shape[-1]), sigma)
    return np.stack((g.real, g.imag), -1)


def _epc_rotation_blocks(matrix, shells, soc, atoms, xp):
    """Rotational Ward identity dM/dtheta = [J,M] for M=H,S."""
    generators = _barray(_epc_generators(shells, soc), matrix, xp)
    if not soc:
        value = matrix[:, None, :, :, 0]
        return _bpair(generators@value-value@generators, xp)
    # Positions vary at fixed external moments. Strip the orbital identity
    # times the onsite exchange field before rotating the spin frame.
    d = matrix.shape[1]//2
    identity = _barray(np.eye(d), matrix, xp)
    onsite = matrix[:atoms].reshape(atoms, d, 2, d, 2, 2)
    trace = xp.einsum("niujvc,ij->nuvc", onsite, identity)/float(d)
    scalar = identity[None, :, None, :, None, None]*trace[:, None, :, None, :, :]
    h = _bcat(((onsite-scalar).reshape(atoms, 2*d, 2*d, 2), matrix[atoms:]), 0, xp)
    return _epc_mm(generators, h[:, None], xp)-_epc_mm(h[:, None], generators, xp)


def _epc_stretch_scale(r):
    """Finite-core inverse-cube envelope for a bond perturbation."""
    return 3.*(7./(1.+r*r))**1.5


def _epc_species_features(nodes, xp):
    """Smooth local scalar environment, with no table of material or pair IDs."""
    x = nodes.get("band_source_s", nodes["s"])
    return x/xp.sqrt(.01*x.shape[-1]+_bsum(x*x, -1, xp))[:, None]


def _epc_bond_radial(weight, basis, edges, xp, nodes=None, contrast=None):
    """Exchange-odd reduced matrix elements in addition to the central response.

    The two possible s-p matrix elements of a heteronuclear pair are independent.
    The extra coefficient changes sign with the endpoints *before* Hermitian
    pairing. Identical local environments cancel exactly, including self images.
    Project once per atom and contract radial support before taking the difference.
    """
    values = basis @ weight
    if contrast is not None:
        indices = edges["edge_index"]
        k = weight.shape[0]
        env = (_epc_species_features(nodes, xp) @ contrast).reshape(-1, k, weight.shape[1])
        left = basis[:, None, :]
        odd = (left @ env[indices[0]])[:, 0]-(left @ env[indices[1]])[:, 0]
        values = values+odd
    return values.reshape(basis.shape[0], 2, weight.shape[1]//2)


def _epc_bond_blocks(w, edges, shells, soc, radius, xp, *, radial_basis=None, nodes=None, contrast=None):
    """Length derivatives of hopping and of a ligand-induced on-site block.

    These are independent reduced matrix elements in eV/Å. Slater-Koster
    angular factors rotate with the orbitals. Only a change in bond length
    can excite them, so they add no rigid translation or rotation.
    """
    r, vec = edges["edge_r"], edges["edge_vec"]
    _, pieces, table, _ = _two_centre_tables(shells)
    u = _bond_axis(vec,r,xp)
    k = w.shape[0]
    basis = _bond_radial_basis(r, radius, k, xp) if radial_basis is None else radial_basis
    radial = _epc_bond_radial(w, basis, edges, xp, nodes, contrast)
    powers = [xp.ones_like(r[:, None]), u]
    out, start = [], 0
    for l, copies, tensor in pieces:
        while len(powers) <= l:
            powers.append((powers[-1][:, :, None]*u[:, None, :]).reshape(r.shape[0], -1))
        y = powers[l] @ _barray(tensor, r, xp).T
        scale = radial[:, :, start:start+copies]
        out.append((scale[:, :, :, None]*y[:, None, None, :]).reshape(r.shape[0], 2, -1))
        start += copies
    d = _orbital_cg(shells)[2].shape[1]
    coeff = (_bcat(out, 2, xp).reshape(len(r)*2, -1) @ _barray(table, r, xp)).reshape(len(r), 2, d, d)
    return _epc_stretch_pairs(coeff, edges, soc, xp)


def _epc_stretch_pairs(coeff, edges, soc, xp):
    """Hermitian longitudinal derivative on a translated edge and its origin."""
    r, rev = edges["edge_r"], edges["edge_rev_index"]
    valid = (rev >= 0) & ~edges["is_onsite_edge"]
    back = xp.where(valid, rev, xp.zeros_like(rev))
    direct = .5*(coeff[:, 0]+_bt(coeff[:, 0][back], xp))
    local = .5*(coeff[:, 1]+_bt(coeff[:, 1], xp))
    # Smooth r^-3 tail with a bounded core. The outer C² taper is in
    # the interpolant. No extra derivative of the rotational connection.
    scale = _epc_stretch_scale(r)
    result = _bstack((direct, local), 1, xp)*(scale*valid)[:, None, None, None]
    if soc:
        d = coeff.shape[-1]
        spin = _barray(np.eye(2), r, xp)
        result = (result[:, :, :, None, :, None]*spin[None, None, None, :, None, :]).reshape(len(r), 2, 2*d, 2*d)
    return result


def _epc_strain_wave(short, row, q, displacement, slab, xp):
    """Bond length variation with the cell-gauge displacement phase."""
    n = len(row.masses)
    pair = row.band.pairs[slab]
    src, dst = np.divmod(pair, n)
    unit = short["_epc_unit"]
    ii, jj = _bindex(src, unit, xp), _bindex(dst, unit, xp)
    ids = _bindex(row.records[slab], unit, xp)
    if np.ndim(q) == 2:
        waves = xp.swapaxes(_band_phase(q, row.band.offset[slab], unit, xp), 0, 1)
        disp = xp.swapaxes(displacement.reshape(-1, n, 3, 2), 0, 1)
        carried = _bmul(disp[jj].reshape(len(pair), len(q), -1, 3, 2), waves[:, :, None, None], xp)
        delta = carried.reshape(len(pair), -1, 3, 2)-disp[ii]
    else:
        wave = _band_phase(q[None], row.band.offset[slab], unit, xp)[0]
        disp = xp.swapaxes(displacement, 0, 1)
        delta = _bmul(disp[jj], wave[:, None, None], xp)-disp[ii]
    return _bsum(unit[ids, None, :, None]*delta, 2, xp), ii, ids


def _epc_strain_fold(short, row, q, displacement, xp):
    n = len(row.masses)
    ds, ii, ids = _epc_strain_wave(short, row, q, displacement, slice(n, None), xp)
    val = short["_epc_stretch"][ids]
    gain = ds[:, :, None, None, :]
    onsite = _bscatter(val[:, 1, None, :, :, None]*gain, ii, n, xp)
    return _bcat((onsite, val[:, 0, None, :, :, None]*gain), 0, xp)


def _epc_bond_triplets(row, blocks, unit, xp):
    """Explicit export only. Four incidences per translated bond, including recoil."""
    n = len(row.masses)
    e = np.arange(n, len(row.records))
    source = row.band.pairs[e]//n
    ids = row.triples[:, 0]
    # For each electronic block, the zero-image perturbation of its
    # central atom and each positive-index neighbour occur exactly once.
    home = np.empty(len(row.records), dtype=np.int64)
    direct, local = np.empty_like(home), np.empty_like(home)
    def assign(table, key, mask):
        indices = np.flatnonzero(mask)
        table[key[indices]] = indices
    assign(home, ids, (row.triples[:, 1] == row.band.pairs[ids]//n) & (row.triples[:, 2:] == 0).all(1))
    assign(direct, ids, (ids >= n) & (ids == row.bond))
    assign(local, row.bond, (ids < n) & (row.bond >= n))
    links = _bindex(row.records[n:], unit, xp)
    values = blocks[links, :, :, :, None]*unit[links, None, None, None, :]
    target = np.concatenate((direct[e], home[e], local[e], home[source]))
    data = _bcat((values[:, 0], -values[:, 0], values[:, 1], -values[:, 1]), 0, xp)
    return _bpair(_bscatter(data, _bindex(target, unit, xp), len(ids), xp), xp)


# [u]_x maps a relative displacement to the axial vector u cross du.
_EPC_CROSS = np.cross(np.eye(3)[:, None, :], np.eye(3)[None]).transpose(0, 2, 1).reshape(3, 9)


def _epc_bond_frame(rot, axis, strength, skew, incidence, xp):
    """Add the bond tilt relative to the local co-rotating frame.

    For a rigid motion u cross (v_j-v_i)/r = (I-uu^T) theta. Subtract
    this part of the site rotation, keeping its axial twist exactly once.
    This leaves the Ward identity intact and admits transverse shear even
    when the mean local rotation vanishes. Each end contributes one half
    through the same translated partner map as the longitudinal response.
    """
    normal = _bsum(axis[:, :, None]*rot, 1, xp)
    tilt = incidence[:, None, None]*skew
    return rot+tilt-strength[:, None, None]*(rot-axis[:, :, None]*normal[:, None, :])


# A derivative of matrix elements in a basis moving with the ions and a
# perturbation of the potential in fixed electronic coordinates differ by
# the connection of that basis. At q=0 the latter obeys the operator ASR
# i[H,p]/hbar (Lihm & Park, arXiv:2003.01316, Eq. S5). Only its intraband
# and exactly degenerate blocks vanish in a rigid translation.
_EPC_FRAME_RADII = (.20, .40)  # fractions of the electronic cutoff
_EPC_HBAR2_ME = 7.61996423     # eV angstrom^2


@functools.lru_cache(maxsize=32)
def _epc_translation_basis(shells, soc):
    """Real skew polar generators between l and l+1, spin scalar."""
    basis = _orbital_harmonics()
    offset = np.cumsum([0]+[2*l+1 for l in shells])
    d = int(offset[-1])
    out = []
    for a, l in enumerate(shells):
        for b, p in enumerate(shells):
            if p != l+1:
                continue
            block = np.zeros((3, d, d))
            block[:, offset[a]:offset[a+1], offset[b]:offset[b+1]] = np.einsum(
                "in,jna->aij", basis[l].reshape(2*l+1, -1), basis[p].reshape(2*p+1, -1, 3))
            block = block-block.transpose(0, 2, 1)
            out.append(np.kron(block, np.eye(2)) if soc else block)
    width = d*(2 if soc else 1)
    return np.asarray(out, dtype=float).reshape(-1, 3, width, width)


def _epc_lab_features(parameters, s, edges, radius, xp):
    """Isotope-independent connection coefficients in inverse angstrom.

    The displacement frame follows a local partition of unity, including
    each central site once. Rigid motion is reproduced at both scales.
    Only the external phonon normalization depends on masses.
    """
    weights = parameters["translation"]
    latent = s/xp.sqrt(s.shape[1]+_bsum(s*s, 1, xp))[:, None]
    coeff = (latent @ weights[1:]+weights[0]).reshape(len(s), len(_EPC_FRAME_RADII), -1)
    r = edges["edge_r"]/radius
    widths = _barray(np.asarray(_EPC_FRAME_RADII), s, xp)
    exponent = -.5*(r[:, None]/widths[None])**2
    envelope = edges["cutoff"][:, None]*(torch.exp(exponent) if xp is torch else _mlx_exp(exponent))
    central = xp.ones_like(coeff[:, :, 0])
    vec = _bcat((xp.zeros_like(central[:, :1])*_barray(np.zeros((1, 3)), s, xp),
                 edges["edge_vec"]), 0, xp)
    return {"_epc_connection": coeff, "_epc_partition": _bcat((central, envelope), 0, xp),
            "_epc_link": vec/_EPC_HBAR2_ME}


def _epc_translation_tile(out, row, e, c, shifted, displacement, xp):
    """Act once per distinct incoming and outgoing frame, for a compact q batch.

    For spinless orthogonal orbitals, group images by (i,j). Both the
    acoustic smoothing and the velocity are sums over those same images.
    Contract their small Bloch factors before the orbital matrix products.
    The general sparse action remains available for large and spinor cases.
    """
    r, n = row.band, len(row.masses)
    k, incoming = e.shape
    size, outgoing = c.shape[1], shifted[0][0].shape[-1]
    columns = max(incoming, outgoing)
    d, scales = size//n, len(_EPC_FRAME_RADII)
    q, modes = displacement.shape[:2]
    batch = k*(1+q)
    ix, mask = row.image_layout
    width = ix.shape[1]
    pairs = n*n
    ids = _bindex(row.records[ix], c, xp)
    keep = _barray(mask, c, xp)
    w = out["_epc_partition"][ids]*keep[:, :, None]
    average = _bsum(w.reshape(n, n*width, scales), 1, xp)
    w = (w.reshape(n, n*width, scales)/average[:, None]).reshape(pairs, width, scales)
    z = out["_epc_connection"][r.nodes]
    link = out["_epc_link"][ids]
    h = out["H_realspace"][ids][..., 0].reshape(pairs, width, d*d)
    def permute(x, *axes):
        return x.permute(*axes) if xp is torch else mx.transpose(x, axes)

    # W(q) u(q) gives one normalized displacement per site and scale.
    phase = _band_phase(row.q, r.offset, c, xp)
    phase = xp.swapaxes(phase, 0, 1).reshape(len(r.pairs), q*2)[_bindex(ix, c, xp)]
    avg = (_bt(phase, xp) @ w).reshape(n, n, q, 2, scales)
    smooth = permute(avg, 2, 0, 4, 1, 3).reshape(q, n*scales, n, 2)
    u = xp.swapaxes(displacement, 1, 2).reshape(q, n, modes*3, 2)
    motion = _epc_mm(smooth, u, xp).reshape(q, n*scales, modes, 3, 2)
    motion = xp.swapaxes(motion, 1, 2).reshape(q, 1, modes, n*scales*3, 2)

    # V(k) = sum_R exp(ikR) r_ij(R) H_ij(R)/(hbar^2/m_e).
    points = np.concatenate((r.k[None], r.k[None]+row.q[:, None]), axis=0)
    phase_k = _band_phase(points.reshape(batch, 3), r.offset, c, xp)
    phase_k = permute(phase_k, 1, 0, 2)[_bindex(ix, c, xp)]
    factors = phase_k[:, :, :, None, :]*(keep[:, :, None]*link)[:, :, None, :, None]
    field = _bt(factors.reshape(pairs, width, batch*6), xp) @ h
    field = field.reshape(n, n, batch, 3, 2, d, d)
    coef = z[:, :, -1]
    velocity = .5*(coef[:, None]+coef[None, :])
    field = field[:, :, :, None]*velocity[:, :, None, :, None, None, None, None]
    operator = permute(field, 2, 0, 3, 4, 6, 1, 7, 5).reshape(batch, n, scales, 3, d, size, 2)
    def pad(x):
        if columns == x.shape[-2]:
            return x
        blank = xp.broadcast_to(xp.zeros_like(x[..., :1, :]), (*x.shape[:-2], columns-x.shape[-2], 2))
        return _bcat((x, blank), -2, xp)
    states = _bstack([pad(c)]+[pad(y[1]) for y in shifted], 0, xp).reshape(batch, size, columns, 2)
    acted = _epc_mm(operator, states[:, None, None, None], xp)
    sites = states.reshape(batch, n, 1, 1, d, columns, 2)
    basis = row.translation_basis
    if len(basis):
        local = z[:, :, :-1] @ _barray(basis.reshape(len(basis), -1), c, xp)
        local = local.reshape(n, scales, 3, d, d)
        term = local[None] @ sites.reshape(batch, n, 1, 1, d, columns*2)
        acted = acted+term.reshape(acted.shape)

    x = sites.reshape(1+q, k, n, 1, 1, d, columns, 2)
    a = acted.reshape(1+q, k, n, scales, 3, d, columns, 2)
    both = .5*(_epc_mm(_bdagger(x[1:, ..., :outgoing, :], xp), a[:1, ..., :incoming, :], xp)
               -_epc_mm(_bdagger(a[1:, ..., :outgoing, :], xp), x[:1, ..., :incoming, :], xp))
    coeff = _epc_mm(motion, both.reshape(q, k, n*scales*3, outgoing*incoming, 2), xp)
    final = _bstack([y[0] for y in shifted], 0, xp)
    return coeff.reshape(q, k, modes, outgoing, incoming, 2)*(e[None, :, None, None, :, None]-final[:, :, None, :, None, None])


def _epc_incident_action(out, row, k, c, xp, *, elements=1 << 21):
    """Contract incoming columns first, then group all paths by the moving image.

    Row order is (R_p, ion, displacement, site, orbital). After contraction
    the short vertex costs one Fourier transform per q tile. Limit the cache
    to the incident window, never a tensor of all initial and final states.
    """
    r = row.band
    t = row.triples
    n, nk, ni = len(row.masses), len(k), c.shape[-2]
    d = c.shape[1]//n
    field = out["_epc_field"]
    paths = field.shape[1]
    ne = len(row.records)
    if not (ne > n and r.orthogonal and len(t)) or ne*paths*nk*d*ni*2 > elements:
        return None
    vectors = np.vstack((t[:, 2:], r.offset)).astype(np.int64)
    span = np.ptp(vectors, axis=0)+1
    if math.prod(map(int, span)) > np.iinfo(np.int64).max:
        return None
    code = np.ravel_multi_index((vectors-vectors.min(0)).T, span)
    _, where, inverse = np.unique(code, return_index=True, return_inverse=True)
    images = vectors[where]
    nr = len(images)
    columns = nk*d*ni*2
    total = nr*n*n
    if total*3*columns > elements:
        return None
    ti, ri = np.split(inverse.reshape(-1), [len(t)])
    src, dst = np.divmod(r.pairs, n)
    ii, jj, ids = (_bindex(x, c, xp) for x in (src, dst, row.records))
    phase = xp.swapaxes(_band_phase(k, r.offset, c, xp), 0, 1)
    incoming = xp.swapaxes(c.reshape(nk,n,d,ni,2), 0, 1)
    # Do not contract only unique i,j pairs. Each R_e carries a k phase.
    y = _epc_mm(out["_epc_hop_h"][ids, :, None], incoming[jj, None], xp)
    y = _bmul(phase[:,None,:,None,None], y, xp).reshape(ne,paths,columns)
    move = (ti*n+t[:,1])*n + src[t[:,0]]
    width = max(1, elements//(columns*(paths+3)))
    result = None
    for start in range(0, len(t), width):
        sl = slice(start, start+width)
        v = _bt(field[sl], xp) @ y[_bindex(t[sl,0], c, xp)]
        arm = _bscatter(v, _bindex(move[sl], c, xp), total, xp)
        result = arm if result is None else result+arm
    if "_epc_stretch" in out:
        h = out["_epc_stretch"][ids[n:]]
        remote = _epc_mm(_bpair(h[:,0],xp)[:,None], incoming[jj[n:]],xp)
        local = _epc_mm(_bpair(h[:,1],xp)[:,None], incoming[ii[n:]],xp)
        dh = local+_bmul(phase[n:,:,None,None], remote, xp)
        strain = out["_epc_unit"][ids[n:],:,None]*dh.reshape(ne-n,1,columns)
        end = (ri[n:]*n+dst[n:])*n+src[n:]
        start = (ri[0]*n+src[n:])*n+src[n:]
        result = result+_bscatter(_bcat((strain,-strain),0,xp),_bindex(np.r_[end,start], c, xp),total,xp)
    axes = (0,1,3,4,2,5,6,7)
    y = result.reshape(nr,n,n,3,nk,d,ni,2)
    y = (y.permute(*axes) if xp is torch else mx.transpose(y, axes)).reshape(nr,-1,2)
    if xp is not torch:
        mx.eval(y)
    return images, y


def _epc_incident_tile(out, row, points, k, incoming, shifted, action, frames, xp, *, source=None, polar=None):
    """Finish a tile with the original phonon, phase and electronic gauges."""
    e,c = incoming
    images, table = action
    nz, n = len(points), len(row.masses)
    nk, size, ni = c.shape[:3]
    f = _bstack([y[0] for y in shifted], 0, xp)
    v = _bstack([y[1] for y in shifted], 0, xp)
    nf = f.shape[-1]
    modes = np.stack([m[ids] for _, _, m, ids in frames])
    nm = modes.shape[1]
    u = _barray(modes/np.sqrt(row.masses)[None,None,:,None,None], c, xp)
    wave = _band_phase(points, images, c, xp)
    y = _epc_mm(wave, table, xp).reshape(nz, 3*n, nk*size*ni, 2)
    y = _epc_mm(u.reshape(nz,nm,3*n,2), y, xp).reshape(nz,nm,nk,size,ni,2)
    short = _epc_mm(_bdagger(v,xp)[:,None], y, xp)
    short = xp.swapaxes(short, 1, 2)
    if source is not None and source is not c:
        # Eigensolver phases (and frames of a multiplet) can depend on
        # the batch size. Rotate only the cached action into this tile's
        # gauge before adding the connection and the polar potential.
        gauge = _epc_mm(_bdagger(source, xp), c, xp)
        short = _epc_mm(short, gauge[None,:,None], xp)
    if row.translation_basis is not None:
        sub = replace(row, band=replace(row.band, k=k), q=points,
                      image_layout=_epc_image_layout(row.band, n))
        short = short+_epc_translation_tile(out, sub, e, c, shifted, u, xp)
    if all(item[0] is None for item in frames):
        return short, short
    if polar is not None:
        phase, charge, dielectric = polar
        delta = xp.swapaxes(u.reshape(nz, nm, 3*n, 2), 1, 2)
        rho = _epc_mm(charge, delta, xp)*dielectric[..., None, None]
        value = _epc_mm(xp.swapaxes(phase, 1, 2), rho, xp)
        pot = xp.swapaxes(_bstack((-value[..., 1], value[..., 0]), -1, xp), 1, 2)
    else:
        potentials = []
        for j,(fields,*_) in enumerate(frames):
            if fields is None:
                potentials.append(xp.zeros_like(u[j,:,:,0]))
            else:
                phase, charge, dielectric = fields
                delta = xp.swapaxes(u[j].reshape(nm, 3*n, 2), 0, 1)
                rho = _epc_mm(charge, delta, xp)*dielectric[:,None,None]
                value = _epc_mm(xp.swapaxes(phase, 0, 1), rho, xp)
                potentials.append(xp.swapaxes(_bstack((-value[...,1], value[...,0]), -1, xp), 0, 1))
        # In an orthogonal frame only the on-site S=I blocks survive.
        pot = _bstack(potentials, 0, xp)
    site = c.reshape(nk,n,size//n,ni,2)
    y = _bmul(pot[:,:,None,:,None,None], site[None,None], xp).reshape(nz,nm,nk,size,ni,2)
    long = xp.swapaxes(_epc_mm(_bdagger(v,xp)[:,None], y, xp), 1, 2)
    return short, short+long

def _epc_lab_amplitude(out, row, points, q, incoming, outgoing, displacement, xp):
    """Convert a comoving short-range vertex into a fixed-frame amplitude.

    The anti-Hermitian translation generator consists of atomic matrix
    elements and a bond contribution proportional to [H,r]. Smooth its
    displacement over neighbors and symmetrize between endpoints. Then
    T(-q) = -T(q)^dagger (with the corresponding k shift). For a general
    orbital metric add (ei-ef) Cf^dag (S_f T + T S_i) Ci / 2. The metric
    form follows by transforming *both* dH and dS, with the half-sum of
    incoming and outgoing energies. Act on the requested columns only.
    """
    e, c = incoming
    f, v = outgoing
    band, basis = row.band, row.translation_basis
    support = _band_support(band)
    if support is not None:
        c,v = support.lift(c,xp),support.lift(v,xp)
    n, d = len(row.masses), basis.shape[-1]
    ki, ni, nf = len(points), e.shape[-1], f.shape[-1]
    nm = len(displacement)
    ids = _bindex(row.records, c, xp)
    src, dst = np.divmod(band.pairs, n)
    ii, jj = _bindex(src, c, xp), _bindex(dst, c, xp)
    smooth = out["_epc_partition"][ids]
    z = out["_epc_connection"][band.nodes]
    # All images contribute to the local acoustic displacement, even
    # i == j with R != 0. Only the central atom carries unit self weight.
    norm = _bscatter(smooth, ii, n, xp)
    frac = smooth/norm[ii]
    phase = _band_phase(np.asarray(q)[None], band.offset, c, xp)[0]
    u = xp.swapaxes(displacement, 0, 1)
    carried = _bmul(u[jj], phase[:, None, None], xp)
    motion = _bscatter(carried[:, None]*frac[:, :, None, None, None], ii, n, xp)
    axes = (2, 0, 1, 3, 4)
    motion = motion.permute(*axes) if xp is torch else mx.transpose(motion, axes)
    motion = motion.reshape(nm, -1, 2)
    coef = z[:, :, -1]
    vector = out["_epc_link"][ids]
    velocity = .5*(coef[ii]+coef[jj])[:, :, None]*vector[:, None]
    local = None
    if len(basis):
        local = (z[:, :, :-1] @ _barray(basis.reshape(len(basis), -1), c, xp))
        local = _bpair(local.reshape(n, z.shape[1], 3, d, d), xp)

    h = out["H_realspace"][ids]
    metric = None
    if not band.orthogonal:
        metric = out["S_realspace"][ids]
        if support is not None:
            # Remove the complement *between* S and [H,r], not just
            # in the incoming and outgoing frames. Otherwise S Q T leaks.
            mask = _barray(support.valid_blocks(band.pairs),c,xp)[...,None]
            h,metric = h*mask,metric*mask
        # In a nonorthogonal basis a shift in energy adds a multiple
        # of S even on links. Remove that scalar *before* forming [H,r].
        eye = _barray(np.eye(d), c, xp)
        def trace(x):
            return _bsum(x[:n, :, :, 0]*eye, (1, 2), xp)
        origin = trace(h)/trace(metric)
        h = h-.5*(origin[ii]+origin[jj])[:, None, None, None]*metric

    def frame(w, k):
        w = w.reshape(ki, n, d, w.shape[-2], 2)
        phase_k = _band_phase(k, band.offset, c, xp)
        # Do not form T as a dense (3N) x (Nd) x (Nd) tensor. The
        # velocity part only needs a sparse action on the retained bands.
        step = max(1, (1 << 19)//(ki*d*w.shape[-2]*3*z.shape[1]))
        def apply(matrix, x, with_velocity):
            result = None
            for start in range(0, len(src), step):
                sl = slice(start, start+step)
                y = _epc_mm(matrix[sl][None], x[:, jj[sl]], xp)
                y = _bmul(y, phase_k[:, sl, None, None], xp)
                if with_velocity:
                    y = y[:, :, None, None]*velocity[None, sl, :, :, None, None, None]
                folded = xp.swapaxes(_bscatter(xp.swapaxes(y, 0, 1), ii[sl], n, xp), 0, 1)
                result = folded if result is None else result+folded
            return result
        def generator(x):
            y = apply(h, x, True)
            if local is not None:
                y = y+_epc_mm(local[None], x[:, :, None, None], xp)
            return x[:, :, None, None], y
        base = generator(w)
        return (base, generator(apply(metric, w, False))) if metric is not None else (base,)

    left = frame(v, np.asarray(points)+np.asarray(q)[None])
    right = frame(c, points)
    def sandwich(l, r):
        y, ay = l
        x, ax = r
        a = .5*(_epc_mm(_bdagger(y, xp), ax, xp)-_epc_mm(_bdagger(ay, xp), x, xp))
        return _epc_mm(motion[None], a.reshape(ki, motion.shape[1], nf*ni, 2), xp)
    if metric is None:
        projected = sandwich(left[0], right[0])
    else:
        projected = .5*(sandwich(left[1], right[0])+sandwich(left[0], right[1]))
    return projected.reshape(ki, nm, nf, ni, 2)*(e[:, None, None, :, None]-f[:, None, :, None, None])


def _epc_short_blocks(parameters, nodes, edges, basis, basis3, shells, soc, orthogonal, rows, xp, *,
                      orbital, radius=7.5, paired=None, linear_work=False):
    """Two equivariant orbital operators times a polar bond-environment field.

    Each local perturbation has a recoil on its center before the ASR projection.
    This also makes a neighbor entering the smooth cutoff a continuous event.
    """
    s = nodes["s"]
    log_scale = parameters.get("log_q_tf")
    if log_scale is None:
        q_tf = _barray(np.ones(1), s, xp)
    else:
        exponent = 4.*xp.tanh(log_scale/4.)
        q_tf = torch.exp(exponent) if xp is torch else _mlx_exp(exponent)
    origin = {"_epc_q_tf": q_tf}
    stencil = next((r.internal_strain for r in rows if r.internal_strain is not None), None)
    if "internal_stiffness" in parameters and stencil is not None:
        origin["_epc_stiffness"] = _epc_site_stiffness(parameters, nodes, edges, stencil.radius, xp,
                                                       linear_work=linear_work)
    if rows and rows[0].requested == ("phonon_freq_mev",):
        return origin
    if paired is None:
        h0, he, s0, se = _band_real_blocks(parameters, nodes, edges, basis, basis3, shells,
                                           soc, orthogonal, None, xp, derivative=True)
    else:
        h0, he = paired[:2]
        s0, se = xp.zeros_like(h0), xp.zeros_like(he)
    raw = (_bcat((h0, he), 0, xp), _bcat((s0, se), 0, xp))
    use_rotation = soc or shells != (0,)
    if use_rotation:
        def rotating(a, key):
            generator = _epc_rotation_blocks(orbital[key], shells, soc, len(nodes["s"]), xp)
            return _bcat((a[:, None], generator), 1, xp)
        h = rotating(raw[0], "H_realspace")
        raw = h, xp.zeros_like(h) if orthogonal else rotating(raw[1], "S_realspace")
    else:
        raw = tuple(a[:, None] for a in raw)
    unit = _bond_axis(edges["edge_vec"],edges["edge_r"],xp)
    vectors = _bcat((xp.zeros_like(s[:, :1])*_barray(np.zeros((1, 3)), s, xp), unit), 0, xp)
    stretch = turn = None
    if "bond_response" in parameters and unit.shape[0]:
        r, weight = edges["edge_r"], parameters["bond_response"]
        if paired is not None and len(paired) == 4:
            bond, tilt = paired[2:]
        else:
            rb = _bond_radial_basis(r, radius, weight.shape[0], xp)
            bond = _epc_bond_blocks(weight, edges, shells, soc, radius, xp, radial_basis=rb,
                                    nodes=nodes, contrast=parameters.get("bond_contrast"))
            tilt = rb @ parameters["bond_turn"] if "bond_turn" in parameters else None
        if use_rotation and "bond_turn" in parameters:
            # Only O(E) radial interpolation and skew matrices. No second
            # displacement-orbital product or expansion over phonon modes.
            turn = _bcat((xp.zeros_like(s[:, 0]), tilt), 0, xp)
            skew = (vectors @ _barray(_EPC_CROSS, s, xp)).reshape(-1, 3, 3)
            inv = _bcat((xp.zeros_like(s[:, 0]), 1./r), 0, xp)
            skew = skew*(turn*inv)[:, None, None]
        stretch = _bcat((xp.broadcast_to(xp.zeros_like(h0[..., 0])[:, None], (len(s), *bond.shape[1:])),
                         bond), 0, xp)
    cut = _bcat((xp.zeros_like(s[:, 0]), edges["cutoff"]), 0, xp)
    # Smooth inverse-cube envelope for a bond derivative, normalized at
    # 1 angstrom. The differentiable C2 cutoff is already in each hopping.
    radial = _bcat((xp.zeros_like(s[:, 0]), (2./(1.+edges["edge_r"]**2))**1.5), 0, xp)
    # Project once per atom, not once per (i, j, kappa, image) tuple.
    environment = s @ parameters["environment"]
    fields, output = [], [[], []]
    for row in rows:
        def index(a):
            return _bindex(a, s, xp)
        rec = index(row.records)
        # The incidence table is lexicographically sorted by edge, atom, R.
        # One CSR per graph keeps both ASR reductions free of Metal atomics.
        csr = (_mlx_segments(row.triples[:, 0], len(row.records), s.dtype)
               if xp is not torch and _mlx_uses_kernel(s) else None)
        def sum_edges(values):
            return csr.sum(values) if csr is not None else _bscatter(values, eid, len(row.records), xp)
        eid, atom = index(row.triples[:, 0]), index(row.triples[:, 1])
        n = row.band.nodes.stop-row.band.nodes.start
        neighbor = index(np.maximum(row.bond, 0))
        src, dst = np.divmod(row.band.pairs, n)
        f = environment[row.band.nodes]
        # Three centers i, j and kappa enter this scalar invariant separately.
        embedding = (f[index(src)][eid] + .5*f[index(dst)][eid] + f[atom])
        a = vectors[rec][eid]
        b = vectors[rec][neighbor]
        angular = _bsum(a*b, -1, xp)
        gain = xp.tanh(embedding)
        window = (cut*radial)[rec][neighbor]
        # Separate the two-center stretch from the response to other
        # neighbours. Bond indices distinguish periodic images of one atom.
        ids = row.triples[:, 0]
        onsite = _barray((ids < n).astype(float), s, xp)
        direct = _barray(((ids >= n) & (ids == row.bond)).astype(float), s, xp)
        # These displacements are pure stretches. Each recoil is central
        # and therefore has zero net force AND torque under a rigid motion.
        field = (window*(gain+onsite)*(1.+.5*angular))[:, None]*b
        field = field + (direct*radial[rec][eid])[:, None]*a
        center = (row.triples[:, 1] == src[row.triples[:, 0]]) & np.all(row.triples[:, 2:] == 0, axis=1)
        recoil = _barray(center.astype(float), s, xp)
        field = field - recoil[:, None]*sum_edges(field)[eid]
        field = field[:, None, :]
        if use_rotation:
            rot = _barray(row.rotation, s, xp)[neighbor]
            rot = rot*_barray((row.bond >= 0).astype(float), s, xp)[:, None, None]
            if turn is not None:
                block = rec[eid]
                rot = _epc_bond_frame(rot, a, turn[block], skew[block], direct-recoil, xp)
            field = _bcat((field, rot), 1, xp)
        field = .5*(field+field[index(row.partner)])
        mean = sum_edges(field)/_barray(row.counts, s, xp)[:, None, None]
        field = field-mean[eid]
        fields.append(field)
        if not row.compact:
            for group, values in zip(output, raw):
                vertex = xp.einsum("tpijc,tpa->tijac", values[rec][eid], field)
                if group is output[0] and stretch is not None and len(row.records) > n:
                    vertex = vertex + _epc_bond_triplets(row, stretch, vectors, xp)
                group.append(vertex)
    result = dict(zip(_EPC_FACTORS[:3], (*raw, _bcat(fields, 0, xp))))
    if stretch is not None:
        result["_epc_stretch"], result["_epc_unit"] = stretch, vectors
    result.update(origin)
    if any(getattr(row, "translation_basis", None) is not None for row in rows):
        result.update(_epc_lab_features(parameters, s, edges, radius, xp))
    if output[0]:
        result.update(zip(_EPC_SHORT, (_bcat(blocks, 0, xp) for blocks in output)))
    return result


def _epc_gamma_probe(h, s, rows, xp):
    """One Hutchinson projection of both Jacobians, shared between backends."""
    probe = 0.
    for row in rows:
        if row.probe is None:
            continue
        ids = _bindex(row.records, h, xp)
        scale = _barray(row.probe, h, xp)
        probe = probe + _bsum((h[ids]*scale[0] + s[ids]*scale[1]), (0, 1, 2, 3), xp)
    return probe


def _epc_gamma_error(short, rows, target, xp):
    """Contract the stochastic matrix probes before broadcasting over ions."""
    pieces = []
    start = 0
    for row in rows:
        end = start+len(row.triples)
        if row.probe is not None:
            n = row.band.nodes.stop-row.band.nodes.start
            ids = _bindex(row.records, target, xp)
            eid, atom = (_bindex(row.triples[:, j], target, xp) for j in (0, 1))
            scale = _barray(row.probe, target, xp)
            coeff = sum(_bsum(short[key][ids]*scale[i, :, None], (2, 3, 4), xp)
                        for i, key in enumerate(_EPC_FACTORS[:2]))
            predicted = _bsum(short["_epc_field"][start:end]*coeff[eid, :, None], 1, xp)
            diff = _bscatter(predicted, atom, n, xp)-target[row.band.nodes]
            if "_epc_stretch" in short and len(row.records) > n:
                src, dst = np.divmod(row.band.pairs[n:], n)
                a, b = _bindex(src, target, xp), _bindex(dst, target, xp)
                val = short["_epc_stretch"][ids[n:]]
                p = scale[0, :, :, :, 0]
                f = _bsum(val[:, 0]*p[n:]+val[:, 1]*p[a], (1, 2), xp)
                du = f[:, None]*short["_epc_unit"][ids[n:]]
                diff = diff + _bscatter(du, b, n, xp) - _bscatter(du, a, n, xp)
            pieces.append(_bsum(diff*diff, (0, 1), xp)/(3*n))
        else:
            pieces.append(short["_epc_field"][start, 0, 0]*0.)
        start = end
    return _bstack(pieces, 0, xp)


def _epc_triplet_projection(field, row, q, displacement, xp):
    """Contract only present triples. Output [electronic edge, mode, path, 2]."""
    triples = row.triples
    paths, modes = field.shape[1], displacement.shape[0]
    u = xp.swapaxes(displacement, 0, 1).reshape(len(row.masses), modes, 3, 2)
    u = xp.swapaxes(u, 1, 2).reshape(len(row.masses), 3, 2*modes)
    step = max(1, (1 << 18)//(paths*modes))
    result = None
    for i in range(0, len(triples), step):
        indexes = triples[i:i+step]
        phase = _band_phase(q[None], indexes[:, 2:], field, xp)[0]
        atom = _bindex(indexes[:, 1], field, xp)
        eid = _bindex(indexes[:, 0], field, xp)
        v = (field[i:i+step] @ u[atom]).reshape(len(indexes), paths, modes, 2)
        v = _bmul(v, phase[:, None, None], xp)
        block = _bscatter(v, eid, len(row.records), xp)
        result = block if result is None else result+block
    return xp.swapaxes(result, 1, 2)


def _epc_image_layout(band, n):
    """Return dense (site pair, image) indices only on image-rich cells."""
    ne = len(band.pairs)
    if ne < max(24, 4*n*n):
        return None
    count = np.bincount(band.pairs, minlength=n*n)
    width = int(count.max())
    if width*n*n > 2*ne:
        return None
    start = np.cumsum(count)-count
    index = start[:, None]+np.arange(width)[None, :]
    mask = index < (start+count)[:, None]
    return np.argsort(band.pairs, kind="stable")[np.where(mask, index, 0)], mask
