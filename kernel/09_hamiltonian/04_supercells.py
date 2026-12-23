

def _phonon_image_graph(batch, geometry, group, moments):
    """Complete translation quotient for a central row of the Hessian.

    Sum *all* cell energies once. A displacement on atom i in the origin
    couples to every replica j(R). In the quotient their force constants
    add exactly because their phase agrees for every requested q.
    """
    reps, basis, mod, ids = group
    pos, index = batch.positions, batch.edge_index
    n, count = len(pos), len(reps)
    off = _resolve_edge_topology(index, batch.shifts, geometry, batch.batch, pair_reverse=False)[0]

    def lift(edges, offsets):
        # The neighbor may be in the same quotient cell even when the
        # physical bond is a nonzero self-image. Preserve every displacement.
        if not edges.shape[1]:
            return edges
        steps, inv = np.unique(offsets.cpu().numpy(), axis=0, return_inverse=True)
        labels = (reps[:, None]+steps[None]) @ basis.T % mod
        image = np.array([ids[tuple(x)] for x in labels.reshape(-1, len(basis)).tolist()])
        image = image.reshape(count, -1)[:, inv.reshape(-1)]
        a = torch.arange(count, device=pos.device)[:, None]
        b = torch.as_tensor(image, device=pos.device, dtype=torch.long)
        return torch.stack(((edges[0]+n*a).reshape(-1), (edges[1]+n*b).reshape(-1)))

    order = torch.argsort(index[0], stable=True)
    prim = torch.arange(n, device=pos.device).repeat(count)
    cell = torch.as_tensor(reps, device=pos.device).repeat_interleave(n, 0)
    u = torch.zeros((n*count, 3), device=pos.device, dtype=pos.dtype, requires_grad=True)
    g = batch.clone()
    g.edge_index = lift(index[:, order], off[order])
    g.shifts = batch.shifts[order].repeat(count, 1)
    if getattr(batch, "unit_shifts", None) is not None:
        g.unit_shifts = batch.unit_shifts[order].repeat(count, 1)
    g.positions = pos[prim]+u
    g.ptr, g.batch = prim.new_tensor([0, len(prim)]), torch.zeros_like(prim)
    g.num_nodes = len(prim)
    for name in ("atomic_numbers", "atom_types", "node_attrs", "z", "spins", "reference_spins",
                 "film_condition", "film_activity"):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and v.ndim and v.shape[0] == n:
            setattr(g, name, v[prim])
    links = None if moments is None else lift(*moments)
    return UnfoldedSupercellGraph(g, u, prim, cell, g.edge_index[0] < n, off[order], index[:, :0], links)


def _commensurate_image_graph(batch, num_hops, geometry, points):
    """Exact quotient of the PES tape by translations invisible to every q.

    For B_q u at cell R the only displacement factor is exp(2πi q·R).
    Equal characters can share a variable *before* both differentiations.
    Keep the Cartesian shift of every original edge, including self-images.
    Energies are still summed only in the central primitive cell. This is
    valid for B_q† H B_q and its weight derivatives, never for a free
    real-space Jacobian. Unresolved fractions retain the full local cone.
    """
    q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(q) or len(q) > 32 or not np.isfinite(q).all():
        return None
    # The denominator limits the optimization alone. Never round an
    # incommensurate probe to the closest available reciprocal mesh.
    denominator = np.arange(1, 65, dtype=np.int64)
    multiples = q[None]*denominator[:, None, None]
    matched = np.flatnonzero(np.max(abs(multiples-np.rint(multiples)), axis=(1, 2)) <= 1.e-14)
    if not len(matched):
        return None
    mod = int(denominator[matched[0]])
    basis = np.unique(np.rint(q*mod).astype(np.int64) % mod, axis=0)
    index, pos = batch.edge_index, batch.positions
    n = len(pos)
    offset = _resolve_edge_topology(index, batch.shifts, geometry, batch.batch)[0]
    if not len(offset) or not bool(offset.any()):
        return None
    delta = (offset.cpu().numpy() @ basis.T) % mod
    graph = [[] for _ in range(n)]
    for e, (i, j) in enumerate(index.T.tolist()):
        graph[i].append((j, e, tuple(delta[e].tolist())))
    shift = offset.tolist()
    root = (0,)*len(basis)
    ids = {(i, root): i for i in range(n)}
    representatives = [(0, 0, 0)]*n
    vertices = list(ids)
    src, dst, edge = [], [], []
    first = 0
    for depth in range(num_hops+1):
        stop = len(vertices)
        for a in range(first, stop):
            i, phase = vertices[a]
            for j, e, step in graph[i]:
                key = (j, tuple((x+y) % mod for x, y in zip(phase, step)))
                b = ids.get(key)
                if b is None:
                    if depth == num_hops:
                        continue
                    b = ids[key] = len(vertices)
                    vertices.append(key)
                    representatives.append(tuple(x+y for x, y in zip(representatives[a], shift[e])))
                src.append(a)
                dst.append(b)
                edge.append(e)
        first = stop
        if first == len(vertices):
            break
    def integer(x):
        return torch.as_tensor(x, device=pos.device, dtype=torch.long)
    prim = integer([i for i, _ in vertices])
    cell = integer(representatives)
    u = torch.zeros((len(prim), 3), device=pos.device, dtype=pos.dtype, requires_grad=True)
    g = batch.clone()
    g.positions, g.edge_index = pos[prim]+u, integer([src, dst])
    idx = integer(edge)
    g.shifts = batch.shifts[idx]
    if getattr(batch, "unit_shifts", None) is not None:
        g.unit_shifts = batch.unit_shifts[idx]
    g.ptr, g.batch = integer([0, len(prim)]), torch.zeros_like(prim)
    g.num_nodes = len(prim)
    for name in ("atomic_numbers", "atom_types", "node_attrs", "z", "spins", "reference_spins",
                 "film_condition", "film_activity"):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and v.ndim and v.shape[0] == n:
            setattr(g, name, v[prim])
    center = g.edge_index[0] < n
    return UnfoldedSupercellGraph(g, u, prim, cell, center, offset[idx[center]], index[:, :0])


def _harmonic_image_graph(batch, geometry, *, force=False):
    """Three samples of the real span of {1, exp(iqR), exp(-iqR)}.

    This representation is exact for a Hessian at the periodic reference
    geometry. First variations carry only ±q. The second variation of a
    local map is contracted with a zero-momentum adjoint, so only the mean
    of products of two first variations survives. The three-point discrete
    Fourier rule integrates these products exactly. It does NOT represent
    finite displacements, unrestricted image derivatives or cubic IFCs.
    """
    pos, index = batch.positions, batch.edge_index
    n = len(pos)
    order = torch.argsort(index[0], stable=True)
    shift = batch.shifts[order]
    index = index[:, order]
    off = _resolve_edge_topology(index, shift, geometry, batch.batch)[0]
    if not force and (not off.numel() or not bool(off.any())):
        return None
    prim = torch.arange(n, device=pos.device).repeat(3)
    g = batch.clone()
    g.edge_index = torch.cat((index, index+n, index+2*n), 1)
    g.shifts = shift.repeat(3, 1)
    if getattr(batch, "unit_shifts", None) is not None:
        g.unit_shifts = batch.unit_shifts[order].repeat(3, 1)
    u = torch.zeros((3*n, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
    g.positions = pos[prim]+u
    g.ptr, g.batch = prim.new_tensor([0, 3*n]), torch.zeros_like(prim)
    g.num_nodes = 3*n
    for name in ("atomic_numbers", "atom_types", "node_attrs", "z", "spins", "reference_spins",
                 "film_condition", "film_activity"):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and v.ndim and v.shape[0] == n:
            setattr(g, name, v[prim])
    # Samples are coordinates in a real harmonic basis, not physical
    # translated sites. R is carried exclusively by the edge transfer.
    return UnfoldedSupercellGraph(g, u, prim, prim.new_zeros((3*n, 3)), g.edge_index[0] < n, off, index[:, :0])


def _harmonic_transfer(offsets, q, like, xp):
    """Real shift of samples at angles 0, 2π/3 and 4π/3 by 2πq.R."""
    t = offsets @ (np.asarray(q, dtype=float)-np.rint(q))
    t = t-np.rint(t)
    d = (2./3.)*np.sin(np.pi*t)**2
    y = np.where(np.abs(t) == .5, 0., np.sin(2.*np.pi*t)/math.sqrt(3.))
    a, b, c = d+y, d-y, 1.-2.*d
    # Column zero is implicit by partition of unity.
    return _barray(np.stack((a, b, c, a, b, c), -1).reshape(-1, 3, 2), like, xp)


class LocalSupercellUnfolder:
    """Cache fixed neighbor lists across k, q, modes and VJP chunks of one structure."""
    def __init__(self, batch, core, radius, *, energy_only=False, phonon_points=None, moments=None,
                 extra_hop=False, force_rows=False, image_limit=None, phonon_group=None):
        geometry = PeriodicGeometry.from_batch(batch)
        depth = len(core.layers)+int(extra_hop)
        if force_rows:
            # Central forces depend on all site energies whose receptive
            # fields reach the origin, and on the neighbours of those sites.
            if not energy_only or phonon_points is not None or moments is not None:
                raise ValueError("Real-space force rows require a full, energy-only image graph")
            off = _resolve_edge_topology(batch.edge_index, batch.shifts, geometry, batch.batch)
            if (off[2] < 0).any():
                raise ValueError("Force-constant extraction requires reciprocal PES edges")
            depth *= 2
        if energy_only:
            # Only central energies enter B(q)^* H B(q). Their cone does
            # not include the outer hopping shell or its endpoint images.
            idx, shifts = batch.edge_index[:, :0], batch.shifts[:0]
        else:
            idx, shifts = ((batch.edge_index, batch.shifts) if radius <= core.r_max
                           else _band_edge_indices(batch, geometry, radius))
        off, _, rev = _resolve_edge_topology(idx, shifts, geometry, batch.batch)
        if (rev < 0).any():
            raise ValueError("Exact-AD needs reciprocal hopping edges")
        self.links, self.offsets = idx, off
        self.graph, self.folded_q, self.harmonic_R = None, None, None
        self.phonon_group = phonon_group
        if phonon_group is not None:
            if not energy_only or force_rows or phonon_points is None:
                raise ValueError("Folded force rows require the energy-only phonon mesh")
            self.graph = _phonon_image_graph(batch, geometry, phonon_group, moments)
            self.folded_q = np.array(phonon_points, dtype=float, copy=True).reshape(-1, 3)
        elif energy_only and phonon_points is not None:
            points = np.array(phonon_points, dtype=float, copy=True).reshape(-1, 3)
            # A single TRIM needs at most two physical images. For a
            # general mesh use three real harmonics even at irrational q.
            trim = np.all(np.abs(2.*points-np.rint(2.*points)) <= 1.e-14)
            if trim and len(points) and moments is None:
                self.graph = _commensurate_image_graph(batch, depth, geometry, points)
            if (self.graph is None or len(self.graph.node_prim_idx) > 3*len(batch.positions)) and (
                    isinstance(core, (FastEquivariantCoreO3, FastEquivariantCore)) and len(core.layers)):
                harmonics = _harmonic_image_graph(batch, geometry,
                                                  force=moments is not None and bool(moments[1].any()))
                if harmonics is not None:
                    self.graph = harmonics
                    self.harmonic_R = harmonics.center_edge_R_e.detach().cpu().numpy()
            if self.graph is not None and len(points):
                self.folded_q = points
        if self.graph is None:
            self.graph = build_local_unfolded_graph(batch, depth, geometry,
                                                     targets=(idx, off), auxiliary=moments, image_limit=image_limit)
        e = idx.size(1)
        # Project against the reverse of the SAME displaced bond. Using
        # j(0)->i(-R) would replace its q phase by that of a different image.
        h = self.graph.hopping
        self.index = torch.cat((h, h.flip(0)), dim=1)
        self.rev = torch.arange(2*e, device=idx.device).roll(e)
        self.onsite = self.index[0] == self.index[1]


def _mode_displacements(mode, masses, offsets, prim, q, like, xp):
    if torch.is_tensor(mode) and mode.is_complex():
        mode = torch.view_as_real(mode.resolve_conj())
    elif not torch.is_tensor(mode) and not (xp is not torch and isinstance(mode, mx.array)):
        mode = np.asarray(mode)
        if np.iscomplexobj(mode):
            mode = np.stack((mode.real, mode.imag), -1)
    values = _barray(mode, like, xp)
    masses = np.asarray(masses, dtype=float)
    if not np.isfinite(masses).all() or (masses <= 0).any() or tuple(values.shape) not in ((len(masses), 3), (len(masses), 3, 2)):
        raise ValueError("One positive mass and one three-vector per primitive atom are required")
    if values.ndim == 2:
        values = _bpair(values, xp)
    phase = _band_phase(np.asarray(q).reshape(1, 3), offsets, like, xp)[0]
    return _bmul(phase[:, None], (values / _barray(np.sqrt(masses), like, xp)[:, None, None])[prim], xp)


class _ExactLayerNorm(torch.nn.LayerNorm):
    """Keep the dependence on mean and variance in mixed third derivatives."""
    def forward(self, x):
        axes = tuple(range(-len(self.normalized_shape), 0))
        dx = x-x.mean(axes, keepdim=True)
        z = dx*torch.rsqrt(dx.square().mean(axes, keepdim=True)+self.eps)
        if self.weight is not None:
            z = z*self.weight
        return z if self.bias is None else z+self.bias


def _exact_norm_view(module):
    # Fused LayerNorm backward saves detached statistics. Its first two
    # derivatives agree, but differentiating the Hessian again loses terms.
    # Share all parameters and leave the live PES and its fused fast path alone.
    if type(module) is torch.nn.LayerNorm:
        view = copy.copy(module)
        view.__class__ = _ExactLayerNorm
        return view
    children = {k: _exact_norm_view(m) if m is not None else None for k, m in module._modules.items()}
    if all(m is module._modules[k] for k, m in children.items()):
        return module
    view = copy.copy(module)
    view._modules = children
    return view


def _complex_numpy(value):
    pair = _mlx_numpy_of(value)
    if np.iscomplexobj(pair):
        return pair
    if pair.shape[-1:] != (2,):
        raise ValueError("A complex observation must end with real and imaginary parts")
    return pair[..., 0]+1j*pair[..., 1]


def _exact_precision_scope(method):
    """FP64 exact derivatives use the MLX CPU stream even inside a Metal forward."""
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        use_mlx = (self.xp is not torch if hasattr(self, "xp") else
                   (kwargs.get("engine") or compute_engine()) == "mlx")
        if use_mlx:
            if mx is None and not _mlx_is_available():
                raise RuntimeError("The MLX backend is unavailable for Exact-AD")
            with MLXEngine._Scope(mx.cpu):
                return method(self, *args, **kwargs)
        return method(self, *args, **kwargs)
    return wrapped


def _mass_translations(masses):
    weights = np.sqrt(np.asarray(masses, dtype=np.float64))
    return np.kron((weights/np.linalg.norm(weights))[:, None], np.eye(3))


_IONIC_AUDIT_KEYS = ("ionic_physical_reduced", "ionic_min_thz2", "ionic_unstable_modes",
                     "ionic_stable", "ionic_probed")
_FREQUENCY_SQ_THZ = 1.602176634e-19/(1.66053906660e-27*1.e-20*(2.*math.pi*1.e12)**2)


def _internal_ion_map(pos, periodic, masses):
    """Cartesian displacements per unit mass-normal coordinate, fixed reference.

    Remove all and only rigid rotations compatible with the cell: all for a
    molecule, rotation about the axis for a chain, none for a sheet or bulk.
    Linear molecules have two rotational generators; an isolated atom has none.
    """
    roots = np.sqrt(np.asarray(masses))
    offset = pos - np.average(pos,axis=0,weights=masses)
    columns = [_mass_translations(masses)]
    if len(periodic)<2:
        axes = np.eye(3) if not len(periodic) else periodic/np.linalg.norm(periodic)
        rot = np.cross(axes[:,None,:],offset[None])*roots[None,:,None]
        scale = np.linalg.norm(rot)
        if scale > 1.e-12:
            columns.append(rot.reshape(len(axes),-1).T/scale)
    basis, sv, _ = np.linalg.svd(np.concatenate(columns, axis=1),full_matrices=True)
    return basis[:,int((sv>1.e-10).sum()):]/np.repeat(roots,3)[:,None]


def _ionic_layout(model,batch,selected):
    """No labels enter the compliance. Selected is None for a full prediction."""
    _require_curvature_cutoff(model.cfg, "ionic dielectric response")
    geometry = PeriodicGeometry.from_batch(batch)
    cells = _mlx_numpy_of(geometry.cell).astype(np.float64)
    axes = _mlx_numpy_of(geometry.periodic_axes)
    xyz = _mlx_numpy_of(batch.positions).astype(np.float64)
    offsets = np.r_[0,np.cumsum(np.bincount(_mlx_numpy_of(batch.batch)))]
    frames = {}
    host = {}
    for g in range(len(cells)):
        if selected is not None and g not in selected:
            continue
        nodes = slice(int(offsets[g]),int(offsets[g+1]))
        masses = _phonon_site_masses(model,batch,g,nodes,host=host)
        mat = _internal_ion_map(xyz[nodes],cells[g,axes[g]],masses)
        frames[g] = (nodes,mat)
    return frames


def _ionic_inverse_weights(e,eta,ops,*,divided=False):
    """C² compliance including both endpoints of the low-frequency window.

    For lambda/eta = z, z³(15-24z+10z²) and its first two derivatives
    join zero at z=0 and 1/z at z=1. Applying the usual quintic cutoff
    *before* division by lambda would leave a curvature jump at zero.
    """
    xp = ops.xp
    z = ops.clip(e/eta,0.,1.)
    inv = 1./ops.floor(e,eta)
    stable = e>=eta
    f = xp.where(stable,inv,z*z*z*(15.+z*(10.*z-24.))/eta)
    if not divided:
        return f
    df = xp.where(stable,-inv*inv,z*z*(45.+z*(50.*z-96.))/(eta*eta))
    diff = e[:,None]-e[None,:]
    close = xp.abs(diff)<=(1.e-6 if e.dtype==xp.float64 else 1.e-3)*ops.floor(
        xp.abs(e[:,None])+xp.abs(e[None,:]),eta)
    dd = (f[:,None]-f[None,:])/xp.where(close,xp.ones_like(diff),diff)
    dd = xp.where(close,.5*(df[:,None]+df[None,:]),dd)
    # No divided subtraction, even for exactly repeated stable roots.
    return xp.where(stable[:,None]&stable[None,:],-inv[:,None]*inv[None,:],dd)


def _ionic_quadratic(d,b,eta,ops):
    """Three field loads suffice. Avoid a dense inverse or its derivative tensor."""
    xp = ops.xp
    frozen = ops.stop(d)
    e,u = torch.linalg.eigh(frozen) if ops.torch else xp.linalg.eigh(frozen,stream=xp.cpu)
    g = ops.T(u)@b
    f = _ionic_inverse_weights(e,eta,ops)
    ans = ops.T(g)@(f[:,None]*g)
    return ans,e,u


def _ionic_tangent(dd,u,b,bar,ops):
    t = ops.T(u)@b
    return ops.T(t)@((bar*(ops.T(u)@dd@u))@t)


def _symmetric_filter(x,eta,ops,loads=None,*,sweep32=False,cartesian=None):
    """Restrict the Fréchet derivative to the field space.

    Energies used to diagnose unstable branches are detached. Differentiate
    the physical bilinear form, including the full projector of a multiplet.
    """
    b = ops.eye(len(x)) if loads is None else loads
    def stationary_response(u):
        # Pull just three displacements back to the laboratory frame.
        # Stationarity removes the derivatives of the minimizers.
        v = ops.stop(u)
        h,f = x,b
        if cartesian is not None:
            h,j,f = cartesian
            v = j@v
        t = ops.T(f)@v
        return t+ops.T(t)-ops.T(v)@(h@v)
    # On a positive internal Hessian the window is identically unity.
    # The energy at the minimizing displacement gives both the inverse
    # quadratic form and its full first variation. Reuse the three loads
    # across the adjoint instead of forming all d^2 eigenvector weights.
    if len(x)>=12 and loads is not None and (not ops.torch or x.device.type=="cpu"):
        frozen = ops.stop(x)
        if sweep32 and len(x)>=96:
            # Use the low-precision spectrum as a preconditioner only.
            # Near the stability boundary, recompute the entire projector.
            if ops.torch:
                e,q = torch.linalg.eigh(frozen.float())
                e,q = e.double(),q.double()
            else:
                e,q = mx.linalg.eigh(frozen.astype(mx.float32),stream=mx.cpu)
                e,q = e.astype(mx.float64),q.astype(mx.float64)
            uncertainty = 12.*len(x)*float(np.finfo(np.float32).eps)
            if float((e[0]-uncertainty*e[-1]).item())>eta:
                def solve(rhs):
                    return q@((ops.T(q)@rhs)/e[:,None])
                f = ops.stop(b)
                u = solve(f)
                u = u+solve(f-frozen@u)
                v = q[:,:1]
                low = (ops.T(v)@(frozen@v))/(ops.T(v)@v)
                # Test the true residual of all three displacements,
                # not the residual in the eigenbasis of the preconditioner.
                ex = frozen@u-f
                col = ops.sum(ex*ex,0)
                tol = 1.e-16*ops.floor(ops.sum(f*f,0),1.e-30)
                if float((col/tol).max().item())<=1.:
                    return stationary_response(u),ops.concat((low.reshape(1),e[1:]))
        elif ops.torch or all(hasattr(mx.linalg,q) for q in ("eigvalsh","cholesky","solve_triangular")):
            values = torch.linalg.eigvalsh(frozen) if ops.torch else mx.linalg.eigvalsh(frozen,stream=mx.cpu)
            if float(values[0].item())>eta:
                if ops.torch:
                    u = torch.cholesky_solve(ops.stop(b),torch.linalg.cholesky(frozen))
                else:
                    u = _mlx_spd_columns(frozen,ops.stop(b))
                return stationary_response(u),values
    if not ops.torch:
        out,e,_ = _mlx_ionic_quadratic(x,b,ops.const(eta))
        return out,ops.stop(e)
    out,e,u = _ionic_quadratic(x,b,eta,ops)
    if torch.is_grad_enabled():
        dd = _ionic_inverse_weights(e,eta,ops,divided=True)
        out = out+_ionic_tangent(x-ops.stop(x),u,b,dd,ops)
    return out,e


def _ionic_susceptibility(hessian, born, frame, soft_thz2, xp):
    """Gamma response at fixed strain and short-circuit boundary in A^3.

    hessian is d²E/du² in eV/A². The field axis precedes the displacement
    axis in born. The internal basis incorporates M^(-1/2) on both sides.
    MLX already diagonalizes this matrix on its CPU stream. Retain guard
    digits throughout this small solve, including its two projections.
    """
    if frame.shape[1]==0:
        zeros = xp.zeros_like(born[0])
        return zeros,zeros[0,0],zeros[0,0]
    with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
        dt = hessian.dtype
        def cast(v,dtype):
            return v.to(dtype) if xp is torch else v.astype(dtype)
        if _epc_guard_digits(hessian,xp):
            hessian,born = cast(hessian,xp.float64),cast(born,xp.float64)
        ops = _ArrayOps(xp,hessian)
        j = ops.const(frame)
        d = ops.sym(ops.T(j)@hessian@j)
        Z = born-ops.sum(born,0)[None]/born.shape[0]
        charge = ops.T(Z).reshape(-1,3)
        coupling = ops.T(j)@charge
        gram,ev = _symmetric_filter(d,float(soft_thz2)/_FREQUENCY_SQ_THZ,ops,coupling,
                                    sweep32=(dt==xp.float32),cartesian=(hessian,j,charge))
        alpha = ops.sym(gram)/ALPHA_VOLUME_TO_EV_PER_FIELD2
        count = ops.sum(xp.where(ev<0.,xp.ones_like(ev),xp.zeros_like(ev)),0)
        return cast(alpha,dt),cast(ev[0]*_FREQUENCY_SQ_THZ,dt),cast(count,dt)


def _ionic_close(out, born, layout, hessians, damping, scale, measure, dim, xp, gate=None, *, distill=False):
    """Response of stable modes. A false ionic_stable excludes a thermodynamic interpretation."""
    ops = _ArrayOps(xp,born)
    alphas,low,counts,probed,stable = [],[],[],[],[]
    for g in range(measure.shape[0]):
        if g in layout:
            nodes,frame = layout[g]
            a,threshold,count = _ionic_susceptibility(hessians[g],born[nodes]/scale,frame,damping,xp)
            status = (threshold>=damping) if frame.shape[1] else xp.ones_like(threshold)>0
        else:
            a = xp.zeros_like(born[0])
            count = threshold = a[0,0]
            status = count>0
        alphas.append(a)
        low.append(threshold)
        counts.append(count)
        probed.append(float(g in layout))
        stable.append(status)
    weight = xp.where(dim==3,ops.const(4.*math.pi),ops.const(1.))/measure
    reduced = ops.stack(alphas)*weight[:,None,None]
    if distill:
        reduced = ops.stop(reduced)
    result = dict(out,ionic_physical_reduced=reduced,ionic_min_thz2=ops.stack(low),
                  ionic_unstable_modes=ops.stack(counts),ionic_probed=ops.const(probed),
                  ionic_stable=ops.stack(stable)*xp.ones_like(measure))
    if not distill:
        if gate is not None:
            free = out["ionic_polarizability_reduced"]
            scale = ops.sum((free+reduced)*ops.eye(3),(-1,-2))
            c = ops.eye(3)+.5*xp.tanh(gate)*(free-reduced)/ops.floor(scale[:,None,None],1.e-12)
            reduced = ops.sym(c@reduced@ops.T(c))
        result.update(ionic_polarizability_reduced=reduced,
                      relaxed_polarizability_reduced=out["static_polarizability_reduced"]+reduced)
    return result


def _gamma_row_layout(layout, natom):
    """Pack independent batch Hessians by local row, never by batch square."""
    sizes = {g:3*(nodes.stop-nodes.start) for g,(nodes,j) in layout.items() if j.shape[1]}
    rows = np.full(3*natom,-1,dtype=np.int64)
    for g,n in sizes.items():
        start = 3*layout[g][0].start
        rows[start:start+n] = np.arange(n)
    return rows, max(sizes.values(),default=0)


def _gamma_unpack(matrix,layout,xp):
    out = {}
    for g,(s,j) in layout.items():
        lo,hi = 3*s.start,3*s.stop
        if j.shape[1]:
            m = matrix[:hi-lo,lo:hi]
            out[g] = .5*(m+_bt(m,xp))
        else:
            out[g] = matrix[:0,:0]
    return out


def _gamma_blocks_torch(energy,pos,layout,training):
    rows,n = _gamma_row_layout(layout,len(pos))
    if not n:
        return _gamma_unpack(pos.reshape(1,-1),layout,torch)
    grad = torch.autograd.grad(energy.sum(),pos,create_graph=True,retain_graph=True,allow_unused=True)[0]
    if grad is None or not grad.requires_grad:
        return _gamma_unpack(pos.new_zeros(n,pos.numel()),layout,torch)
    cols = []
    ids = torch.as_tensor(rows,device=pos.device)
    for j in range(n):
        seed = (ids==j).reshape_as(pos).to(pos)
        value = torch.autograd.grad(grad,pos,seed,create_graph=training,retain_graph=True,allow_unused=True)[0]
        cols.append(torch.zeros_like(pos) if value is None else value)
    return _gamma_unpack(torch.stack(cols).reshape(n,-1),layout,torch)


def _gamma_blocks_mlx(energy,pos,layout,training,*,vectorize=True):
    rows,n = _gamma_row_layout(layout,pos.shape[0])
    if not n:
        return _gamma_unpack(pos.reshape(1,-1),layout,mx)
    grad = mx.grad(energy)
    def column(seed):
        return mx.vjp(grad,[pos],[seed])[1][0]
    ids = mx.array(rows,dtype=mx.int32)
    parts = []
    # The charge-constrained and induced-dipole solvers have custom VJPs.
    # Keep the primal SPD solve shared where the transformation allows vmap.
    for j in range(0,n,6):
        block = mx.arange(j,min(n,j+6))[:,None]
        seeds = (ids[None]==block).astype(pos.dtype).reshape(-1,*pos.shape)
        vals = (_mlx_curvature_map(column)(seeds) if vectorize else
                mx.stack([column(seeds[k]) for k in range(seeds.shape[0])]))
        parts.append(vals if training else mx.stop_gradient(vals))
    return _gamma_unpack(mx.concatenate(parts).reshape(n,-1),layout,mx)


def _ionic_anchor_rows(model,batch,cfg,epoch,step):
    """One random independent geometry per interval. Deterministic after restart."""
    if (getattr(model.cfg,"ionic_closure","legacy")!="distill" or not cfg.w_ionic_anchor
            or (step-1)%cfg.ionic_anchor_interval or not "static_em" in model.active_sockets):
        return None
    rng = np.random.default_rng([int(cfg.seed)%(2**32),int(epoch),int(step)])
    return (int(rng.integers(0,_batch_num_graphs(batch))),)


def _ionic_anchor_loss(out,cfg,terms,metrics):
    active = out.get("ionic_probed")
    if active is None:
        return
    selected = active.detach()>0.
    stable = (out["ionic_stable"].detach()>0.) & selected
    metrics["optical_ionic_unresolved"] = (float((selected & ~stable).sum()),int(selected.sum()))
    if cfg.model.ionic_closure!="distill" or not cfg.w_ionic_anchor or not bool(stable.any()):
        return
    ref = out["ionic_physical_reduced"].detach()[stable]
    pred = out["ionic_polarizability_reduced"][stable]
    # The same reversible compression and bounded individual influence as the
    # observed dielectric objective. No pseudo-label enters validation scores.
    residual = torch.asinh(pred)-torch.asinh(ref)
    loss = torch.nn.functional.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.25,reduction="none").mean((-2,-1))
    loss = _optical_sample_cap(loss,cfg.optical_sample_loss_cap,torch)
    terms.append(float(cfg.w_ionic_anchor)*loss.mean())
    metrics["optical_ionic_anchor"] = (float(loss.detach().sum()),len(loss))


def _bloch_quotient(q, pbc, repeats=None, *, max_cells=4096):
    """Integer kernel of the Bloch character. No rounding to another wavevector.

    Return the supercell change of basis and one representative per coset.
    A diagonal zone-boundary wave needs two images, not eight. A supplied
    diagonal box is useful to reproduce a particular finite-displacement run.
    """
    from fractions import Fraction
    wave = np.asarray(q,dtype=np.float64).reshape(3)
    axes = np.flatnonzero(pbc)
    if not np.isfinite(wave).all() or np.any(wave[~np.asarray(pbc,bool)]!=0.):
        raise ValueError("q must be finite and inside the periodic subspace")
    if repeats is not None:
        size = np.asarray(repeats)
        if (size.shape!=(3,) or np.any(size<1) or not np.equal(size,size.astype(int)).all()
                or np.any(size[~np.asarray(pbc,bool)]!=1)):
            raise ValueError("Supercell repeats require positive integers on periodic axes only")
        phase = wave*size
        if np.max(np.abs(phase-phase.round()))>2.e-13:
            raise ValueError("The specified supercell does not carry this Bloch wave")
        if math.prod(map(int,size))>max_cells:
            raise MemoryError("Exact coupled cell exceeds the specified workspace")
        return np.diag(size.astype(int)),np.indices(tuple(size.astype(int))).reshape(3,-1).T
    fracs = [Fraction(float(x)).limit_denominator(max_cells) for x in wave]
    if not np.array_equal([float(f) for f in fracs],wave):
        raise ValueError("Use an exactly commensurate q for the coupled Hessian, or increase workspace")
    order = math.lcm(*(x.denominator for x in fracs))
    if order>max_cells:
        raise MemoryError("Exact coupled Bloch quotient exceeds the specified workspace")
    U = np.eye(3,dtype=np.int64)
    if order==1:
        return U,np.zeros((1,3),np.int64)
    a = np.array([int(f*order)%order for f in fracs])
    a = np.where(2*a>order,a-order,a)
    root = axes[0]
    for j in axes[1:]:
        while a[j]!=0:
            n = a[root]//a[j]
            a[root],a[j] = a[j],n*a[j]-a[root]
            U[[root,j]] = np.stack((U[j],n*U[j]-U[root]))
    offsets = np.arange(order)[:,None]*U[root]
    U[root] *= order
    # Shorten the basis using unimodular integer row operations. In
    # particular avoid a pathological real-space neighbor enumeration.
    for _ in range(16):
        changed = False
        for i,j in itertools.permutations(axes,2):
            k = int(np.rint((U[i]@U[j])/(U[j]@U[j])))
            if k and np.linalg.norm(U[i]-k*U[j])<np.linalg.norm(U[i]):
                U[i] -= k*U[j]
                changed = True
        if not changed:
            break
    if (round(np.linalg.det(U))!=order or
            np.max(np.abs(U@wave-np.rint(U@wave)))>1.e-10):
        raise ArithmeticError("Invalid integer Bloch quotient")
    # Keep positions close to the periodic cell without altering the character.
    offsets -= np.rint(offsets@np.linalg.inv(U)).astype(np.int64)@U
    return U,offsets


def _coupled_image(model,batch,U,offsets):
    """Make an unlabeled physical image. Only intensive fields and site attributes replicate."""
    ncell = len(offsets)
    L = _mlx_numpy_of(batch.cell).astype(np.float64).reshape(3,3)
    position = _mlx_numpy_of(batch.positions).astype(np.float64)
    xyz = (position[None]+(offsets@L)[:,None]).reshape(-1,3)
    z = _mlx_numpy_of(_batch_atomic_numbers(batch,torch.as_tensor(model.z_table_zs)))
    charge = float(_mlx_numpy_of(_batch_total_charge(batch,1,batch.positions.dtype))[0])
    values = {"field":_mlx_numpy_of(_batch_field(batch,1)).reshape(3),
              "total_charge":charge*ncell}
    if getattr(batch,"spins",None) is not None:
        values["spins"] = np.tile(_mlx_numpy_of(batch.spins).reshape(-1,3),(ncell,1))
    branch = _polarization_inputs(batch, 1)
    if branch is not None:
        # The translated copy has the same local charge coordinates in the enlarged cell.
        origins = _mlx_numpy_of(branch[0]).astype(np.float64)
        values["polarization_origins"] = (origins[None] + offsets[:, None]).reshape(-1, 3) @ np.linalg.inv(U)
    record = Configuration(atomic_numbers=np.tile(z,ncell),positions=xyz,cell=U@L,
        pbc=tuple(map(bool,batch.pbc.reshape(-1))),properties=values,property_weights={})
    with _temporary_default_dtype(torch.float64):
        g = AtomicData.from_config(record,z_table=AtomicNumberTable(model.z_table_zs),cutoff=model.cfg.r_max)
    image = _TGBatch.from_data_list([g])
    image._curvature_probe = True
    image._skip_material_readouts = True
    return image.to(next(model.parameters()).device)


def _coupled_view(model):
    """Same weights and energetic sockets. No observable can request another Hessian."""
    view = copy.copy(model)
    view.cfg = replace(model.cfg,static_em_closure_mode="legacy",ionic_closure="legacy",
                       elastic_eval_mode="head")
    if hasattr(view,"active_sockets"):
        view.active_sockets = frozenset(view.active_sockets).intersection(
            ("pes_core","electrostatics_qeq","polarization_deq","d4_dispersion","spin_hamiltonian"))
    view._response_phantom_active = False
    view._ground_auxiliary_heads = False
    return view
