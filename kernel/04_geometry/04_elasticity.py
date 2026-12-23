

def _elastic_cartesian(amplitude0,amplitude1,l2,x,z,y,eye,projector,measure,u,v,sheet,xp):
    """Two scalar, two traceless and one harmonic channel. Same Mandel metric in any plane."""
    iso = xp.einsum("ij,kl->ijkl",eye,eye)
    sym = xp.einsum("ik,jl->ijkl",eye,eye)+xp.einsum("il,jk->ijkl",eye,eye)
    first = xp.einsum("ij,bkl->bijkl",eye,x)+xp.einsum("bij,kl->bijkl",x,eye)
    second = (xp.einsum("ik,bjl->bijkl",eye,z)+xp.einsum("il,bjk->bijkl",eye,z)
              +xp.einsum("jk,bil->bijkl",eye,z)+xp.einsum("jl,bik->bijkl",eye,z))
    raw = (amplitude0[:,None,None,None,None]*iso+amplitude1[:,None,None,None,None]*sym
           +l2[:,0,None,None,None,None]*first+l2[:,1,None,None,None,None]*second+y)
    op = _ArrayOps(xp,raw)
    C = xp.einsum("bpi,bqj,brk,bsl,bijkl->bpqrs",projector,projector,projector,projector,raw)
    C = C/op.floor(measure,1.e-12)[:,None,None,None,None]
    if xp is torch:
        voigt = _elastic_voigt(C)
    else:
        select = op.const(_VOIGT_SELECTOR)
        voigt = xp.einsum("Aij,bijkl,Bkl->bAB",select,C,select)
    frame = op.stack((u[:,:,None]*u[:,None,:],v[:,:,None]*v[:,None,:],
                      (u[:,:,None]*v[:,None,:]+v[:,:,None]*u[:,None,:])/math.sqrt(2.)),1)
    mandel = xp.einsum("bAij,bijkl,bBkl->bAB",frame,C,frame)
    return dict(elastic_tensor=C,elastic_voigt=voigt,
                stiffness_sheet=mandel*(_L1_EV_PER_ANGSTROM2_TO_N_PER_M*sheet[:,None,None]))


_VOIGT_SELECTOR = np.eye(9)[[0,4,8,5,2,1]].reshape(6,3,3)


def _bond_axis(v,r,xp):
    return _mlx_axis_ratio(v,r) if mx is not None and xp is mx else v/r[:,None]


def _spin_edge_norm(x,xp):
    """Bond-feature length with the zero subgradient on absent channels.

    At the outer support both the gated vector and its first two spatial
    derivatives vanish. Evaluating a square-root pullback at zero would
    nevertheless inject NaNs into forces and their parameter derivatives.
    Keep the exact norm at every nonzero argument, with no length shift.
    """
    if xp is torch:
        return _torch_bond_norm(x)
    square=mx.sum(x*x,axis=-1)
    empty=square==0.
    return mx.where(empty,0.,mx.sqrt(mx.where(empty,1.,square)))


def _spin_site(di,raw,spins,xp):
    op = _ArrayOps(xp,di)
    D = op.sym(di)
    trace = ((D[:,0,0]+D[:,1,1]+D[:,2,2])/3. if xp is not torch
             else torch.diagonal(D,dim1=-2,dim2=-1).sum(-1)/3.)
    D = D-trace[:,None,None]*op.eye(3)
    softplus = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    moment = softplus(raw+_SOFTPLUS_UNIT_SHIFT)
    return D, moment[:,None]*spins


def _bond_dmi(v_i, v_j, direction, weights, xp):
    """An even axial vector, odd under reversal of the directed bond."""
    polar = _bsum((v_i + v_j) * weights[None, :, None], 1, xp)
    return (torch.cross(polar, direction, dim=-1) if xp is torch else _mlx_xcross(polar, direction))


def _spin_exchange(j,gate,cross,reverse,a,b,si,sj,width,dmi_enabled,envelope,xp,bond=None):
    if reverse is not None:
        cross,site = .5*(cross-reverse),a-b
    else:
        site = a+b
    axial = _bsum(gate[...,None]*site,1,xp)+_bsum(cross,1,xp)/width
    if bond is not None:
        axial = axial + bond
    dmi = axial if dmi_enabled else xp.zeros_like(axial)
    if envelope is not None:
        j,dmi = j*envelope,dmi*envelope[:,None]
    vector = torch.cross(si,sj,dim=-1) if xp is torch else _mlx_xcross(si,sj)
    E = -j*_bsum(si*sj,-1,xp)+_bsum(dmi*vector,-1,xp)
    return E,j,dmi


def _pole_parameters(packed,threshold,log_step,spacing,q0,floor,xp):
    # Sampling broadens an unresolved resonance, never its static weight.
    softplus = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    delta = 1.e-5+softplus(packed[:,0]+log_step)
    centers = threshold[:,None]+(torch.cumsum(delta,dim=1) if xp is torch else mx.cumsum(delta,axis=1))
    minimum = (torch.maximum(1.5*spacing,centers.new_tensor(floor)) if xp is torch
               else max(1.5*spacing,floor))
    damping = centers*(softplus(packed[:,1])/q0)
    centers = _ArrayOps(xp,packed).floor(centers,1.e-3)
    eta = (damping+floor)/centers
    return centers,minimum+damping,1./(1.+eta*eta)


def _optical_gram(params,local_t2,eye,perpendicular,xp):
    anisotropy = .25*xp.einsum("nph,nhij->npij",params[...,2:],local_t2)
    factor = (params[...,0,None,None]*eye+params[...,1,None,None]*perpendicular[:,None]+anisotropy)
    return xp.einsum("npij,npkj->npik",factor,factor)


def _thole_damping(argument, xp):
    """Evaluate the first two positive exponential tails at short distances."""
    decay = _ArrayOps(xp, argument).exp(-argument)
    small = argument < .25
    # f5 = exp(-x) x^2 sum_{j>=0} x^j/(j+2)!. This form retains the
    # O(r^6) term and its derivatives when exp(-x) rounds to one.
    x = xp.where(small, argument, xp.zeros_like(argument))
    tail = 1. / math.factorial(15)
    for k in range(14, 1, -1):
        tail = 1. / math.factorial(k) + x * tail
    fifth = (x*x*decay) * tail
    f3 = xp.where(small, x*decay + fifth, 1.-decay)
    f5 = xp.where(small, fifth, 1.-(1.+argument)*decay)
    return f3, f5


def _thole_response(r,raw_inv_r3,scale,damping,dyad,diagonal_free,xp):
    """Thole damping applied to the same metric pair moments on both devices."""
    op = _ArrayOps(xp,r)
    argument = op.clip(float(damping)*(r/scale)**3,0.,50.)
    f3, f5 = _thole_damping(argument, xp)
    f3 = f3*diagonal_free
    f5 = f5*diagonal_free
    T = 3.*f5[...,None,None]*dyad-f3[...,None,None]*op.eye(3)
    return raw_inv_r3*f3,COULOMB_EV_ANGSTROM*raw_inv_r3[...,None,None]*T


def _traceless_fourth(u,xp):
    """Projection of u^4 onto the L=4 harmonic subspace of a rank-4 tensor."""
    eye = _ArrayOps(xp,u).eye(3)
    u2 = u[:, :, None] * u[:, None, :]
    u4 = u2[:, :, :, None, None] * u2[:, None, None, :, :]
    trace2 = (xp.einsum("ij,ekl->eijkl", eye, u2)
              + xp.einsum("ik,ejl->eijkl", eye, u2)
              + xp.einsum("il,ejk->eijkl", eye, u2)
              + xp.einsum("jk,eil->eijkl", eye, u2)
              + xp.einsum("jl,eik->eijkl", eye, u2)
              + xp.einsum("kl,eij->eijkl", eye, u2))
    trace0 = (xp.einsum("ij,kl->ijkl", eye, eye)
              + xp.einsum("ik,jl->ijkl", eye, eye)
              + xp.einsum("il,jk->ijkl", eye, eye))
    return u4 - trace2 / 7.0 + trace0[None] / 35.0


def _elastic_irreps(scale, weight, correction, tensor, mix, basis, reduce, xp):
    """Extensive L=0 scalars and two independent L=2 node contractions."""
    per_atom = xp.einsum("nhk,h->nk", tensor, mix)
    coeff = reduce(weight * per_atom)
    delta = (torch.einsum("nh,nhk->nk", correction, tensor) if xp is torch
             else mx.sum(correction[..., None] * tensor, axis=1))
    second = coeff + reduce(delta)
    def decode(v):
        if xp is torch:
            return torch.einsum("bk,kij->bij", v, basis.to(v))
        return (v @ basis.reshape(5,9)).reshape(-1,3,3)
    return reduce(scale[:,0]), reduce(scale[:,1]), decode(coeff), decode(second)


class ElasticTensorKernel(torch.nn.Module):
    """Complete elastic tensor as an exact L=0 + L=2 + L=4 decomposition.

    With minor and major symmetries a 3D elastic tensor has 21 independent
    components: two L=0 scalars, two independent traceless L=2 tensors,
    and one L=4 harmonic. The same parameters
    serve a molecule (no periodic block), a wire (axial block), a sheet
    (in-plane block), and a crystal (full block) through
    ``PeriodicGeometry``. Output units are eV/A^d, with the sheet stiffness
    also reported in N/m.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = int(hidden)
        self.scalar = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 2))
        self.l2_channel = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 2))
        self.l2_atom = torch.nn.Linear(hidden, 1)
        self.l2_mix = torch.nn.Parameter(torch.ones(hidden) / max(1, hidden))
        self.l4_edge = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 1))
        # An independent node-conditioned contraction frees the second L=2
        # tensor. Its zero value exactly reproduces the old tied channels.
        with torch.random.fork_rng(devices=[]):
            self.l2_delta = torch.nn.Linear(hidden, hidden)
        for head in (self.scalar, self.l2_channel, self.l4_edge):
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()),
                             persistent=False)

    _version = 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        keys = [prefix + "l2_delta." + part for part in ("weight", "bias")]
        if (local_metadata.get("version", 1) < 2 and prefix + "l2_mix" in state_dict
                and not any(k in state_dict for k in keys)):
            for k, param in zip(keys, self.l2_delta.parameters()):
                state_dict[k] = torch.zeros_like(param)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @staticmethod
    def _harmonic_l4(u: torch.Tensor) -> torch.Tensor:
        """Project u^4 onto the L=4 harmonic subspace of a rank-4 tensor."""
        return _traceless_fourth(u,torch)

    def forward(self, state: BackboneState) -> Dict[str, torch.Tensor]:
        geometry = state.geometry
        dtype, device = state.s.dtype, state.s.device
        eye = _pg_eye(dtype, device)
        batch_index = state.node_batch
        num_graphs = state.num_graphs
        pooled = scatter_mean(state.s, batch_index, dim_size=num_graphs)
        l2_weights = self.l2_channel(pooled)
        amplitude0, amplitude1, x, z = _elastic_irreps(
            self.scalar(state.s), self.l2_atom(state.s), self.l2_delta(state.s), state.t2,
            self.l2_mix, self.st_basis, lambda y: scatter_sum(y,batch_index,dim_size=num_graphs), torch)
        edge_batch = batch_index[state.edge_index[0]]
        edge_weight = self.l4_edge(state.edge_s).squeeze(-1)
        u = state.edge_vec / state.edge_r.clamp_min(1e-12).unsqueeze(-1)
        harmonic = self._harmonic_l4(u) * (edge_weight * state.cutoff).view(-1, 1, 1, 1, 1)
        y = scatter_sum(harmonic.reshape(harmonic.shape[0], 81), edge_batch,
                        dim_size=num_graphs).reshape(num_graphs, 3, 3, 3, 3)
        return _elastic_cartesian(amplitude0,amplitude1,l2_weights,x,z,y,eye,geometry.parallel,
                geometry.measure(),geometry.plane_u,geometry.plane_v,(geometry.dimension==2).to(dtype),torch)


def _elastic_voigt(tensor: torch.Tensor) -> torch.Tensor:
    """Map a (B,3,3,3,3) tensor to the 6x6 Voigt matrix [xx,yy,zz,yz,xz,xy]."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    rows = []
    for first in pairs:
        entries = [tensor[:, first[0], first[1], second[0], second[1]]
                   for second in pairs]
        rows.append(torch.stack(entries, dim=-1))
    return torch.stack(rows, dim=-2)
