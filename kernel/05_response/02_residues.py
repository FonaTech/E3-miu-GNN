

def _optical_local_frame(vector, quadrupole, cartesian, xp):
    """Normalize a local (0e + 1o + 2e) feature in an orthonormal basis.

    The off-diagonal 1o x 2e block of the projector on (1,v,Q) has
    Frobenius norm ||v|| ||Q|| / (1+||v||²+||Q||²) <= 1/2. The
    scalar coordinate fixes the small-field Jacobian to identity.
    Normalize per site and latent channel *before* summation. No
    normalization of the physical residues or spectral amplitudes.
    """
    n = xp.sqrt(1. + xp.sum(vector*vector,axis=-1,keepdims=True)
                + xp.sum(quadrupole*quadrupole,axis=-1,keepdims=True))
    return vector/n, cartesian/n[..., None]


@functools.lru_cache(maxsize=2)
def _shg_exterior_indices(width):
    i, j = np.triu_indices(width, 1)
    return i*width+j, j*width+i


def _shg_bond_coordinates(sites, src, dst, xp):
    """Alternating forms on site descriptors, including simple contrasts.

    A coefficient of the form f(i)-f(j) sums to zero around every
    oriented cycle at fixed radius. The exterior product also spans
    pair contrasts that do not admit a single-site potential. The
    constant coordinate includes the original difference subspace.
    """
    a = _bcat((xp.ones_like(sites[:, :1]), sites), 1, xp)
    i, j = _shg_exterior_indices(a.shape[1])
    pairs = (a[src, :, None] * a[dst, None, :]).reshape(len(src), a.shape[1]**2)
    return pairs[:, _bindex(i, a, xp)]-pairs[:, _bindex(j, a, xp)]


def _shg_bond_response(z, src, dst, u, cutoff, basis3, matrix, edge_sum, xp):
    """Invariant exchange-odd bond polarizability in the fully symmetric part.

    Reversing a directed pair flips both its coefficient and its odd spatial
    basis. Inverting the crystal flips only the spatial basis. Contraction
    uses the existing graph, two irreducible moments and the core envelope.
    The short-distance response has no dependence on the lab axes, vacuum
    height, graph size or element order. There is no charge-transfer model
    implicit in these coefficients.
    """
    if z is None:
        raise ValueError("SHG bond response requires one atomic number per site")
    z = z.reshape(-1)
    _, poles, orders, width = matrix.shape
    if not len(src):
        return xp.broadcast_to(matrix.sum()*0.+u.sum()*0., (len(z), poles, 3, 3, 3))
    sites = _barray(_neutral_shell_table()[:, 1:], u, xp)[xp.where((z > 0) & (z < 119), z, 0)]
    # The positive self mass makes the environment smooth even when
    # the last neighbour disappears. Every edge still carries its cutoff.
    env = edge_sum(cutoff[:, None]*_bcat((xp.ones_like(u[:, :1]), sites[dst]), 1, xp))
    sites = _bcat((sites, env[:, 1:]/(1.+env[:, :1])), 1, xp)
    features = _shg_bond_coordinates(sites, src, dst, xp)
    weights = (features @ matrix.reshape(-1, width).T).reshape(len(u), 2*poles, orders)
    x = 2.*cutoff-1.
    radial = _bstack((cutoff, cutoff*x, cutoff*(2.*x*x-1.)), 1, xp)
    # Half for directed edges. The normalization depends only on the basis.
    gain = _bsum(weights*radial[:, None], 2, xp)*(.5/math.sqrt(width*orders))
    frame = basis3.reshape(7, 27)
    cube = (u[:, :, None, None]*u[:, None, :, None]*u[:, None, None, :]).reshape(-1, 27)
    octupoles = gain[:, :poles, None]*(cube@frame.T)[:, None]
    dipoles = gain[:, poles:, None]*u[:, None]
    moments = edge_sum(_bcat((octupoles, dipoles), 2, xp).reshape(-1, poles*10)).reshape(len(z), poles, 10)
    cubic = (moments[..., :7]@frame).reshape(len(z), poles, 3, 3, 3)
    polar = moments[..., 7:]
    eye = _barray(np.eye(3), u, xp)
    return cubic + .2*(polar[..., :, None, None]*eye + polar[..., None, :, None]*eye[:, None, :]
                       + polar[..., None, None, :]*eye[:, :, None])


class UniversalRank3Residue(torch.nn.Module):
    """Odd rank-three residues with an exact static Kleinman limit.

    Channel 0 projects the last-shell odd rank-three density onto the
    fully symmetric STF basis plus an independent polar trace. Channel 1
    spans the mixed sector through a vector-tensor product and a polar
    trace with its fully symmetric part removed. At
    ``omega -> 0`` the second kernel ``K2 - K1`` vanishes, so the surviving
    tensor is fully permutation symmetric (Kleinman). Both channels are
    odd under inversion. All learned coefficients are invariant, while
    the cubic density and polar vectors change sign under inversion.
    Inversion-related sites therefore cancel.
    """

    def __init__(self, hidden: int, count: int, *, normalize_multipoles: bool = False,
                 bond_response: bool = False):
        super().__init__()
        self.normalize_multipoles = bool(normalize_multipoles)
        self.count = int(count)
        self.hidden = int(hidden)
        self.sym = _l1_mlp(hidden, self.count)
        self.mix = _l1_mlp(hidden, self.count * self.hidden)
        self.amplitude = _optical_mlp(hidden, 1)
        torch.nn.init.normal_(self.sym[-1].weight, std=1e-2)
        # A constant gate cancels on reciprocal bonds; retain its initialization draw only.
        self.sym[-1].register_parameter("bias", None)
        torch.nn.init.normal_(self.mix[-1].weight, std=1e-2)
        torch.nn.init.zeros_(self.mix[-1].bias)
        self.register_buffer("st2_basis", _build_st_basis(torch.get_default_dtype()),
                             persistent=False)
        self.register_buffer("st3_basis", _build_st3_basis(torch.get_default_dtype()),
                             persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.polar = torch.nn.Linear(2*hidden, 2*self.count, bias=False)
            torch.nn.init.zeros_(self.polar.weight)
        self.radial_multiplets = torch.nn.Parameter(torch.zeros(2, self.count, 5, hidden))
        self.site_multiplets = torch.nn.Parameter(torch.zeros(2, self.count, hidden+1))
        self.mixed_multiplets = torch.nn.Parameter(torch.zeros(self.count, 6, hidden+1))
        width = 2*_SHELL_DESCRIPTOR_SIZE
        self.bond_response = (torch.nn.Parameter(torch.zeros(2, self.count, 3, width*(width+1)//2))
                              if bond_response else None)
        # Off keeps the exact v3 parameter schema. Missing tensors in a
        # saved v4 state must not be mistaken for an opt-in upgrade.
        self._version = 4 if bond_response else 3

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if (self.bond_response is not None and local_metadata.get("version", 1) < 4
                and prefix+"sym.2.weight" in state_dict):
            state_dict.setdefault(prefix+"bond_response", torch.zeros_like(self.bond_response))
        if local_metadata.get("version", 1) < 3 and prefix+"sym.2.weight" in state_dict:
            state_dict.setdefault(prefix+"radial_multiplets", torch.zeros_like(self.radial_multiplets))
            state_dict.setdefault(prefix+"site_multiplets", torch.zeros_like(self.site_multiplets))
            state_dict.setdefault(prefix+"mixed_multiplets", torch.zeros_like(self.mixed_multiplets))
        if (local_metadata.get("version", 1 if not prefix else 2) < 2
                and prefix+"sym.2.weight" in state_dict):
            state_dict.setdefault(prefix+"polar.weight", torch.zeros_like(self.polar.weight))
        if prefix + "amplitude.weight" in state_dict:
            state_dict.pop(prefix + "sym.2.bias", None)  # identically cancelling legacy coefficient
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def forward(self, state: BackboneState, pooled=None) -> torch.Tensor:
        num_graphs, nodes = state.num_graphs, state.s.shape[0]
        u = state.edge_vec / state.edge_r.clamp_min(1e-9)[:, None]
        cubic = state.cutoff[:, None, None, None] * (
            u[:, :, None, None] * u[:, None, :, None] * u[:, None, None, :])
        local3 = scatter_sum(cubic.flatten(1), state.edge_index[0], dim_size=nodes)
        local3 = local3.reshape(nodes, 3, 3, 3)
        basis3 = self.st3_basis.to(local3)
        symmetric_local = _symmetrize_rank3(local3)
        coefficients = torch.einsum("nijk,hijk->nh", symmetric_local, basis3)
        reconstruction = torch.einsum("nh,hijk->nijk", coefficients, basis3)
        # The reconstruction is covariant; the per-pole gate is a scalar from
        # the invariant node features, so no non-equivariant coefficient
        # mixing enters. The gate is odd through ``reconstruction``.
        # Every directed bond has its reverse. A graph-constant gate on u⊗3
        # sums to zero exactly; eliminate it before the finite-precision sum.
        hidden = site_hidden = self.sym[1](self.sym[0](state.s))
        hidden = hidden - scatter_mean(hidden, state.node_batch, dim_size=num_graphs)[state.node_batch]
        gate = torch.nn.functional.linear(hidden, self.sym[-1].weight)
        channel0 = gate[..., None, None, None] * reconstruction[:, None]
        radial, mixed = _shg_radial_multiplets(
            hidden, u, state.cutoff, basis3, self.radial_multiplets,
            lambda x: scatter_sum(x, state.edge_index[0], dim_size=nodes), torch,
            site=(site_hidden, local3, self.site_multiplets), mixed=self.mixed_multiplets)
        channel0 = channel0+radial
        if getattr(self, "bond_response", None) is not None:
            channel0 = channel0 + _shg_bond_response(
                state.site_z, state.edge_index[0], state.edge_index[1], u, state.cutoff, basis3,
                self.bond_response, lambda x: scatter_sum(x, state.edge_index[0], dim_size=nodes), torch)
        channel0 = _symmetrize_rank3(channel0)
        local_t2 = torch.einsum("nhk,kij->nhij", state.t2,
                                self.st2_basis.to(state.t2))
        weight1 = self.mix(state.s).reshape(nodes, self.count, self.hidden)
        vector = state.v
        if self.normalize_multipoles:
            vector, local_t2 = _optical_local_frame(vector, state.t2, local_t2, torch)
        raw1 = torch.einsum("nph,nhi,nhjk->npijk", weight1, vector, local_t2)
        raw1 = raw1+mixed
        channel1 = raw1 - _symmetrize_rank3(raw1)
        stacked = torch.stack((channel0, channel1), dim=2)
        if pooled is None:
            pooled = scatter_mean(state.s, state.node_batch, dim_size=num_graphs)
        amplitude = torch.exp(8.0 * torch.tanh(self.amplitude(pooled).squeeze(-1) / 8.0))
        stacked = scatter_sum(stacked.flatten(1), state.node_batch, dim_size=num_graphs)
        stacked = stacked.reshape(num_graphs, self.count, 2, 3, 3, 3)
        stacked = stacked+_shg_polar_traces(hidden, vector, local3, self.polar.weight,
                                           lambda x: scatter_sum(x, state.node_batch, dim_size=num_graphs),
                                           num_graphs, torch)
        return stacked * amplitude[:, None, None, None, None, None]


def _optical_multiply(x, y, xp=torch):
    """Complex product of two (..., 2) real/imaginary pairs."""
    return xp.stack((x[..., 0] * y[..., 0] - x[..., 1] * y[..., 1],
                     x[..., 0] * y[..., 1] + x[..., 1] * y[..., 0]), axis=-1)


def _ionic_rotation_projector(pos, rank, parallel, mean, expand, xp):
    """Rotations at fixed lattice. Return normalized R and (mean R^T R)^+.

    No free rotation survives two independent lattice vectors. A wire
    admits rotation about its axis and an isolated molecule admits all
    three rotations, of which only two move a linear molecule.
    """
    tr = lambda x: xp.swapaxes(x, -1, -2)
    r = pos-expand(mean(pos))
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    zero = xp.zeros_like(x)
    skew = xp.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=1).reshape(-1, 3, 3)
    free = expand((rank == 0)[:, None, None])
    wire = (rank == 1)[:, None, None]
    rot = xp.where(free, skew, skew @ expand(xp.where(wire, parallel, 0.)))
    # A collinear wire has no axial displacement. Ignore only transverse
    # components at roundoff from a rotated/wrapped axial coordinate.
    eps = (torch.finfo(pos.dtype).eps if xp is torch else
           np.finfo(np.float64 if _mlx_is_f64(pos) else np.float32).eps)
    mag = mean(_bsum(rot*rot, (-2, -1), xp))
    visible = mag > (16.*eps)**2*mean(_bsum(r*r, -1, xp))
    scale = xp.sqrt(xp.where(visible, mag, 1.))
    rot = xp.where(expand(visible[:, None, None]), rot/expand(scale[:, None, None]), 0.)
    inertia = mean(tr(rot) @ rot)
    a, b, c = inertia[:, 0, 0], inertia[:, 0, 1], inertia[:, 0, 2]
    d, e, f = inertia[:, 1, 1], inertia[:, 1, 2], inertia[:, 2, 2]
    aa, ab, ac = d*f-e*e, c*e-b*f, b*e-c*d
    dd, de, ff = a*f-c*c, b*c-a*e, a*d-b*b
    adj = xp.stack((aa, ab, ac, ab, dd, de, ac, de, ff), axis=1).reshape(-1, 3, 3)
    det = a*aa+b*ab+c*ac
    full = (rank == 0) & (det > 4.*eps)
    # Unit trace fixes the nonzero eigenvalues of a linear rotor to
    # (1/2,1/2) and of the axial rotor to (1). Avoid eigenvector VJPs.
    reduced = xp.where(wire, inertia, 4.*inertia)
    inv = xp.where(full[:, None, None], adj/xp.where(full, det, 1.)[:, None, None], reduced)
    return rot, inv


def _ionic_internal_gram(factor, features, mean, expand, xp, *, rotation=None):
    """Per-atom Gram of an internal displacement response, not a PES Hessian.

    A static lattice increment has the form Z H^+ Z^T. Model its square
    root on the complement of the rigid modes. Centering alone would
    remove the mean compliance and all bias gradients. Carry the mean
    on independent contrasts of the invariant site descriptors instead.
    For variance v, the unresolved common amplitude is 1/(1+v), so the
    fraction carried by contrasts is 1-1/(1+v)^2. It vanishes smoothly
    for equivalent sites and is independent of supercell multiplicity.
    """
    tr = lambda x: xp.swapaxes(x, -1, -2)
    shared = expand(mean(factor))
    local = factor-shared
    z = features-expand(mean(features))
    v = mean(_bsum(z*z, -1, xp))
    if rotation is None:
        gain = expand((v*(v+2.)/((1.+v)*(1.+v)))[:, None, None])
        return local @ tr(local) + gain*(shared @ tr(shared))
    # Work in displacement space, without a 3N-by-3N projector.
    rot, inv = rotation
    def clean(a):
        return a-expand(mean(a @ rot) @ inv) @ tr(rot)
    local = clean(local)
    strengths = z*expand((xp.sqrt(v+2.)/(1.+v))[:, None])
    n, width = strengths.shape
    collective = (strengths[:, :, None, None]*shared[:, None]).reshape(n, width*3, 3)
    block = clean(collective).reshape(n, width, 3, 3)
    return local @ tr(local) + _bsum(block @ tr(block), 1, xp)


class IonicPolarizabilityHead(torch.nn.Module):
    """Ionic (lattice) static polarizability, positive semidefinite.

    The construction follows ``StaticEMSocket``: ``L = a I + b P_perp + c T2``
    with ``T2`` a traceless symmetric tensor. Project the factors onto
    internal displacements before the Gram contraction. Older checkpoints
    retain their unprojected Gram. Every term transforms as ``R L_n R^T``,
    so the result is symmetric, positive semidefinite and SO(3) covariant,
    also for tilted sheets. The atom sum keeps it extensive, so the reduced
    measure is supercell invariant.

    ``T2`` is the traceless second moment of the bond unit vectors,
    ``sum_j (u_ij u_ij^T - I/3)``, contracted with one node weight per output
    element. ``u_ij`` is polar, so ``T2`` rotates as ``R T2 R^T`` and is
    invariant under inversion for either parity setting. The 2e node channel
    of the backbone is not used here. That channel carries ``S_2``-only
    anisotropy, which is a different object from the bond second moment, and
    the per-atom bond moment keeps the anisotropy tied to the local
    coordination that drives the lattice response.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = int(hidden)
        self.scalar = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 2))
        self.moment = torch.nn.Linear(hidden, 1)
        self.log_scale = torch.nn.Parameter(torch.zeros(()))
        # A small isotropic start breaks the L = 0 stationary point of L L^T
        # and sets the unprojected Gram scale to about 0.01 A^3 per atom.
        torch.nn.init.normal_(self.scalar[-1].weight, std=1e-2)
        torch.nn.init.zeros_(self.scalar[-1].bias)
        with torch.no_grad():
            self.scalar[-1].bias[0].fill_(0.1)
        torch.nn.init.normal_(self.moment.weight, std=1e-2)
        torch.nn.init.zeros_(self.moment.bias)
        self.register_buffer("internal_modes", torch.tensor(True))
        self.project_internal = True

    _version = 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if local_metadata.get("version", 1) < 2 and prefix+"scalar.2.weight" in state_dict:
            state_dict.setdefault(prefix+"internal_modes", torch.tensor(False))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self.project_internal = bool(self.internal_modes.item())

    def forward(self, state: BackboneState, basis: torch.Tensor) -> torch.Tensor:
        eye = _pg_eye(state.s.dtype, state.s.device)
        scalars = self.scalar(state.s)
        # Node-local traceless second moment of the bond directions.
        src = state.edge_index[0]
        unit = state.edge_vec / state.edge_r.clamp_min(1e-12).unsqueeze(-1)
        element = 0.25 * torch.einsum("ec,ed->ecd", unit, unit) - eye / 12.0
        moment = self.moment(state.edge_s)[:, 0]
        weight = state.cutoff * (4.*moment if self.project_internal else torch.tanh(moment))
        node_moment = scatter_sum(
            weight[:, None, None] * element, src, dim_size=state.num_nodes)
        node_count = scatter_sum(
            state.cutoff, src, dim_size=state.num_nodes).clamp_min(1.0)
        anisotropy = node_moment / node_count[:, None, None]
        perpendicular = state.geometry.perpendicular.to(state.s)[state.node_batch]
        factor = (scalars[:, 0, None, None] * eye
                  + scalars[:, 1, None, None] * perpendicular
                  + anisotropy)
        if self.project_internal:
            ids = state.node_batch
            mean = lambda x: scatter_mean(x, ids, dim_size=state.num_graphs)
            expand = lambda x: x[ids]
            geo = state.geometry
            rotation = None
            if state.positions is not None and geo.free_rotation is not False:
                rotation = _ionic_rotation_projector(state.positions.to(state.s), geo.dimension,
                                                      geo.parallel.to(state.s), mean, expand, torch)
            atomic = _ionic_internal_gram(factor, state.s, mean, expand, torch, rotation=rotation)
        else:
            atomic = factor @ factor.transpose(-1, -2)
        total = scatter_sum(atomic.reshape(-1, 9), state.node_batch,
                            dim_size=state.num_graphs).reshape(-1, 3, 3)
        return total * torch.exp(self.log_scale)


def _sheet_binding_density(total, measure, sheet, xp):
    area = xp.where(sheet > 0, measure, xp.ones_like(measure))
    return total * sheet / _ArrayOps(xp,total).floor(area,1.e-12)


class SheetBindingHead(torch.nn.Module):
    """Bilayer binding energy per sheet area (meV/A^2).

    An invariant per-atom energy (meV) from the L=0 node channel is summed and
    divided by the in-plane area ``|a1 x a2|``. The output is SO(3)
    invariant and is zero for every graph whose lattice rank is not two.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 1))
        torch.nn.init.normal_(self.mlp[-1].weight, std=1e-2)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, state: BackboneState) -> torch.Tensor:
        atomic = self.mlp(state.s)[:, 0]
        total = scatter_sum(atomic, state.node_batch, dim_size=state.num_graphs)
        geometry = state.geometry
        sheet = (geometry.dimension == 2).to(total)
        return _sheet_binding_density(total, geometry.area.to(total), sheet, torch)


def _averaged_sqrt_edge(x, span, xp):
    """Average sqrt(max(x-t, 0)) for t uniform on [0, span], including its finite edge derivative."""
    # Far above the edge, factor the difference of cubes to avoid cancellation.
    far = x > span
    root = xp.sqrt(xp.where(far, x, span))
    excess = xp.where(far, x - span, 0.)
    small_root = xp.where(far, xp.sqrt(xp.where(far, excess, 1.)), 0.)
    outside = root + excess / (root + small_root)
    # At x=span both analytic branches have slope 1/sqrt(span).
    # clip gives zero there in MLX, creating a false stationary point.
    fraction = xp.where(far, 1., xp.where(x > 0., x/span, 0.))
    inside = fraction ** 1.5 * xp.sqrt(span)
    return (2. / 3.) * xp.where(far, outside, inside)


def _interband_coefficients(centers, widths, dc, edge, metal, xp):
    """Intrinsic causal pole coefficients, including the high-frequency numerator."""
    raw = .15*edge
    sigma = xp.where(raw < .04, .04, xp.where(raw > .35, .35, raw))
    # The dispersion of continuum thresholds starts at the specified
    # gap. Observation broadening is applied on the complex frequency.
    lower = edge * edge
    upper = (edge + sigma) ** 2
    span = (upper - lower)[:, None]
    shift_dc = _averaged_sqrt_edge(upper[:, None], span, xp)
    p = metal[:, None]
    # Keep the stated damping at each pole as its continuum opens. Without
    # this normalization a near-edge pole can become narrower than the grid.
    velocity_at_pole = _averaged_sqrt_edge(centers ** 2 - lower[:, None], span, xp)
    # A soft pole may approach the threshold closer than one lifetime.
    # Bound its normalization by the velocity one linewidth above the
    # edge so the strength stays finite in that limit.
    reference = _averaged_sqrt_edge(2.*edge[:, None]*widths + widths*widths, span, xp)
    velocity = xp.sqrt(velocity_at_pole*velocity_at_pole + reference*reference)
    pole_damping = p * centers + (1. - p) * velocity
    damping = 2. * widths / (centers * pole_damping)
    base = 1. + (widths / centers) ** 2
    numerator = dc * (base + damping * (1. - p) * shift_dc)
    return lower, upper, span, p, base, damping, numerator


def _electronic_moment(centers, widths, dc, edge, metal, residues, xp):
    """Coefficient of -1/z² in alpha(z), before dimensional projection."""
    numerator = _interband_coefficients(centers, widths, dc, edge, metal, xp)[-1]
    return xp.einsum("bp,bpij->bij", numerator*centers*centers, residues)


def _oscillator_factor(moment, capacity, xp):
    """Common amplitude factor for a tensor oscillator budget.

    In three dimensions lambda_max(B) <= b + sqrt(2/3)||B - b I||_F
    where b = tr(B)/3. Apply this bound to (M + C I)^256 and undo
    eight normalized squarings. Equal principal moments saturate the
    isotropic bound, even at degeneracy. The offset prevents division
    by zero at vanishing moment. All operations are homogeneous.
    """
    trace = moment[:, 0, 0] + moment[:, 1, 1] + moment[:, 2, 2]
    scale = capacity + trace
    valid = scale > 0.
    scale = xp.where(valid, scale, xp.ones_like(scale))
    t = capacity / scale
    eye = _barray(np.eye(3), moment, xp)
    a = moment / scale[:, None, None] + xp.where(valid, t, 1.)[:, None, None]*eye
    stop = torch.Tensor.detach if xp is torch else mx.stop_gradient
    factors = []
    for _ in range(8):
        a = a @ a
        mean = (a[:, 0, 0] + a[:, 1, 1] + a[:, 2, 2])/3.
        weight = stop(mean)
        a = a / weight[:, None, None]
        factors.append(weight)
    mean = mean/weight
    delta = a - mean[:, None, None]*eye
    upper = mean + xp.sqrt((2./3.)*xp.sum(delta*delta, axis=(-2, -1)) + 1.e-14)
    for weight in reversed(factors):
        upper = xp.sqrt(upper*weight)
    # Compact C3 rounding of max(C, lambda_max) near the budget.
    gap = upper - 2.*t
    width = 1.e-5
    h = xp.clip(.5*(gap/width + 1.), 0., 1.)
    h2 = h*h
    excess = xp.where(gap >= width, gap, width*h2*h2*(5. + h*(2.*h - 6.)))
    denominator = t + excess
    return t / xp.where(denominator > 0., denominator, 1.)


def _electron_capacity(z, charge, like, reduce, xp):
    if z is None:
        raise ValueError("Optical sum budget requires atomic numbers")
    z = z.reshape(-1)
    total = reduce(z.to(like) if xp is torch else z.astype(like.dtype))
    ne = total if charge is None else total-charge.reshape(-1)
    return (COULOMB_EV_ANGSTROM*_EPC_HBAR2_ME)*_ArrayOps(xp,like).floor(ne,0.)
