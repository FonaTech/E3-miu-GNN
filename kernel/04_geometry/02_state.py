

@dataclass
class BackboneState:
    """Single-pass node and edge representation shared by every socket.

    The node channels follow ``FastEquivariantBlockO3``: scalar (0e), polar
    vector (1o), axial vector (1e), and symmetric-traceless rank-2 (2e), with
    an optional rank-3 (3o) channel. Edge channels are the last-layer bond
    representation, aligned with the same parity assignment.
    """

    s: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    t2: torch.Tensor
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    edge_r: torch.Tensor
    cutoff: torch.Tensor
    edge_s: torch.Tensor
    edge_v: torch.Tensor
    edge_a: torch.Tensor
    edge_t2: torch.Tensor
    edge_rbf: Optional[torch.Tensor]
    geometry: PeriodicGeometry
    node_batch: torch.Tensor
    num_graphs: int
    t3: Optional[torch.Tensor] = None
    edge_t3: Optional[torch.Tensor] = None
    zero_field_q: Optional[torch.Tensor] = None
    zero_field_mu: Optional[torch.Tensor] = None
    band_edge_projection: Optional[torch.Tensor] = None
    band_multipoles: Optional[torch.Tensor] = None
    edge_shifts: Optional[torch.Tensor] = None
    edge_cell_offsets: Optional[torch.Tensor] = None
    edge_rev_index: Optional[torch.Tensor] = None
    is_onsite_edge: Optional[torch.Tensor] = None
    edge_s_anti: Optional[torch.Tensor] = None
    edge_v_sym: Optional[torch.Tensor] = None
    edge_a_sym: Optional[torch.Tensor] = None
    edge_t2_sym: Optional[torch.Tensor] = None
    edge_t3_anti: Optional[torch.Tensor] = None
    site_z: Optional[torch.Tensor] = None
    positions: Optional[torch.Tensor] = None
    band_inline: Optional["BandInlineContext"] = None
    total_charge: Optional[torch.Tensor] = None

    @property
    def num_nodes(self) -> int:
        return int(self.s.shape[0])

    def detach(self) -> "BackboneState":
        fields = {}
        for name in ("s", "v", "a", "t2", "t3", "edge_s", "edge_v", "edge_a",
                     "edge_t2", "edge_t3", "zero_field_q", "zero_field_mu", "band_edge_projection", "band_multipoles",
                     "edge_shifts", "edge_vec", "edge_r", "edge_rbf", "cutoff", "edge_s_anti",
                     "edge_v_sym", "edge_a_sym", "edge_t2_sym", "edge_t3_anti", "site_z", "positions", "band_inline", "total_charge"):
            value = getattr(self, name)
            fields[name] = None if value is None else value.detach()
        return dataclasses.replace(self, **fields)

    def pooled_scalars(self) -> torch.Tensor:
        return scatter_mean(self.s, self.node_batch, dim_size=self.num_graphs)

    def graph_sum(self, value: torch.Tensor) -> torch.Tensor:
        return scatter_sum(value, self.node_batch, dim_size=self.num_graphs)


class EquivariantEdgeReadout(torch.nn.Module):
    """Learnable last-layer bond features with the node parity assignment.

    The readout acts on the final node representation and the bond geometry,
    so one backbone pass serves bond-level sockets (electron-phonon coupling,
    band Hamiltonians, L=4 elasticity) without re-running message passing.
    """

    def __init__(self, hidden: int, rbf_dim: int, enable_parity_split: bool = False):
        super().__init__()
        self.hidden = int(hidden)
        self.scalar = torch.nn.Sequential(
            torch.nn.Linear(2 * self.hidden + int(rbf_dim), self.hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden, self.hidden),
        )
        self.gates = torch.nn.Sequential(
            torch.nn.Linear(int(rbf_dim), self.hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden, 4 * self.hidden),
        )
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()),
                             persistent=False)
        # Start as an identity-preserving bond readout: the gates are zero and
        # the scalar path begins at half the summed node scalar.
        torch.nn.init.zeros_(self.gates[-1].weight)
        torch.nn.init.zeros_(self.gates[-1].bias)
        self.enable_parity_split = False
        if enable_parity_split:
            self.enable_split()

    def enable_split(self):
        if self.enable_parity_split:
            return
        # No change to the random stream or the old scalar/gate matrices.
        with torch.random.fork_rng(devices=[]):
            h = self.hidden
            self.anti_ctx = torch.nn.Sequential(torch.nn.Linear(self.scalar[0].in_features, h),
                                                torch.nn.SiLU(), torch.nn.Linear(h, h))
            self.anti_proj = torch.nn.Linear(h, h, bias=False)
            self.sym_gates = torch.nn.Sequential(torch.nn.Linear(self.gates[0].in_features, h),
                                                 torch.nn.SiLU(), torch.nn.Linear(h, 5*h))
            for layer in (self.anti_ctx[-1], self.sym_gates[-1]):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
            for layer in (self.anti_ctx, self.anti_proj, self.sym_gates):
                layer.to(self.scalar[0].weight)
        self.enable_parity_split = True

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if self.enable_parity_split and prefix + "scalar.0.weight" in state_dict:
            keys = [key for key in self.state_dict() if key.startswith(("anti_", "sym_gates."))]
            if not any(prefix + key in state_dict for key in keys):
                for key in keys:
                    v = self.state_dict()[key]
                    state_dict[prefix + key] = torch.zeros_like(v) if ".2." in key else v
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, state: BackboneState, rbf: torch.Tensor) -> Dict[str, torch.Tensor]:
        src, dst = state.edge_index
        cutoff = state.cutoff
        # Symmetric under src <-> dst: a sum and a smooth absolute difference
        # never depend on the bond orientation.
        pair = torch.cat((
            state.s[src] + state.s[dst],
            torch.sqrt((state.s[src] - state.s[dst]).square() + 1e-4) - 1e-2,
            rbf,
        ), dim=-1)
        h = self.scalar(pair) * cutoff.unsqueeze(-1)
        gates = self.gates(rbf) * cutoff.unsqueeze(-1)
        g_s, g_v, g_a, g_t = torch.chunk(gates, 4, dim=-1)
        scale = 0.25 * torch.tanh(g_s)
        edge_s = h * (1.0 + scale)
        u = state.edge_vec / state.edge_r.clamp_min(1e-12).unsqueeze(-1)
        uu = torch.einsum("ec,kcd,ed->ek", u, self.st_basis.to(u), u)
        gain_v = 0.25 * torch.tanh(g_v)
        gain_a = 0.25 * torch.tanh(g_a)
        gain_t = 0.25 * torch.tanh(g_t)
        edge_v = gain_v.unsqueeze(-1) * (state.v[dst] - state.v[src]) \
            + h.unsqueeze(-1) * u.unsqueeze(1)
        edge_a = gain_a.unsqueeze(-1) * (state.a[dst] - state.a[src])
        edge_t2 = gain_t.unsqueeze(-1) * (state.t2[dst] - state.t2[src]) \
            + h.unsqueeze(-1) * uu.unsqueeze(1)
        out = {"edge_s": edge_s, "edge_v": edge_v, "edge_a": edge_a, "edge_t2": edge_t2}
        if self.enable_parity_split:
            anti = self.anti_ctx(pair) * cutoff[:, None] * self.anti_proj(state.s[dst] - state.s[src])
            if state.is_onsite_edge is not None:
                anti = anti.masked_fill(state.is_onsite_edge[:, None], 0.)
            sv, sa, st, s3, d3 = (.25 * torch.tanh(self.sym_gates(rbf) * cutoff[:, None])).chunk(5, -1)
            out.update(edge_s_anti=anti, edge_v_sym=sv[..., None] * (state.v[src] + state.v[dst]),
                       edge_a_sym=sa[..., None] * (state.a[src] + state.a[dst]),
                       edge_t2_sym=st[..., None] * (state.t2[src] + state.t2[dst]))
            if state.t3 is not None:
                out.update(edge_t3=s3[..., None] * (state.t3[src] + state.t3[dst]),
                           edge_t3_anti=d3[..., None] * (state.t3[dst] - state.t3[src]))
        return out


@torch.no_grad()
def _resolve_edge_topology(edge_index, shifts, geometry, node_batch, *, pair_reverse=True):
    """Match (i,j,R) to (j,i,-R), with no bit limits on endpoints or translations.

    Only the discrete topology is detached. Cartesian displacements and strain
    derivatives are always reconstructed from the live coordinates and cell.
    """
    n = edge_index.shape[1]
    device = edge_index.device
    if not n:
        return (edge_index.new_empty((0, 3), dtype=torch.long),
                edge_index.new_empty(0, dtype=torch.bool), edge_index.new_empty(0, dtype=torch.long))
    work = torch.device("cpu") if device.type == "mps" else device
    src, dst = edge_index.to(device=work, dtype=torch.long)
    if shifts is None:
        offsets = src.new_zeros((n, 3))
    else:
        cells = geometry.cell.to(work).double()
        mask = getattr(geometry, "periodic_axes", None)
        if mask is not None:
            cells = cells * mask.to(work)[..., None]
        owner = node_batch.to(work)[src]
        # Restrict the pseudoinverse to the periodic subspace. A singular or
        # nonorthogonal vacuum filler must not change an image index.
        vec = shifts.to(work).double()
        offsets = torch.einsum("ei,eij->ej", vec, torch.linalg.pinv(cells)[owner]).round().long()
        back = torch.einsum("ei,eij->ej", offsets.double(), cells[owner])
        if not torch.allclose(back, vec, atol=2.e-5, rtol=2.e-5):
            raise ValueError("Edge shift is not a periodic lattice translation")
    onsite = (src == dst) & (offsets == 0).all(-1)
    if not pair_reverse:
        return offsets.to(device), onsite.to(device), None
    keys = torch.cat((src[:, None], dst[:, None], offsets), dim=-1)
    inverse = torch.cat((dst[:, None], src[:, None], -offsets), dim=-1)
    _, codes = torch.unique(torch.cat((keys, inverse)), dim=0, return_inverse=True)
    fwd, rev = codes.chunk(2)
    sorted_keys, order = torch.sort(fwd, stable=True)
    # The kth duplicate pairs only to the kth reverse duplicate.
    ordinal = torch.arange(n, device=work) - torch.searchsorted(sorted_keys, sorted_keys)
    index = torch.searchsorted(sorted_keys, rev) + ordinal[order.argsort()]
    safe = index.clamp_max(n - 1)
    matched = (index < n) & (sorted_keys[safe] == rev)
    reverse = torch.where(matched, order[safe], -1)
    return offsets.to(device), onsite.to(device), reverse.to(device)


def _band_image_pairs(xyz, cell, pbc, radius, *, ordered=False):
    """Exact small-cell enumeration, with sparse cell lists for large cells.

    For any accepted image, each fractional component is bounded by
    radius*||dual_i||. Centering the search on the individual pair also
    handles unwrapped positions, oblique cells and zero vacuum vectors.
    Raw block labels without (i,j,R) retain the legacy neighbour order.
    """
    periodic = cell[np.asarray(pbc, bool)]
    n = len(xyz)
    if not ordered and len(periodic) and n <= 96:
        dual = np.linalg.solve(periodic @ periodic.T, periodic).T
        limits = np.floor(radius*np.linalg.norm(dual, axis=0)+.500000001).astype(np.int64)
        count = n*n*math.prod(2*int(a)+1 for a in limits)
        if count <= 65536:
            idx = np.arange(n)
            diff = xyz[None] - xyz[:, None]
            origin = -np.rint(diff @ dual).astype(np.int64)
            grid = np.indices(tuple(2*limits+1), dtype=np.int64).reshape(len(limits), -1).T-limits
            offsets = origin[:, :, None, :] + grid[None, None]
            shifts = offsets @ periodic
            vectors = diff[:, :, None] + shifts
            hits = np.einsum("...a,...a->...", vectors, vectors) < radius*radius
            hits[idx, idx, len(grid)//2] = False
            src, dst, image = np.nonzero(hits)
            return np.stack((src, dst)), shifts[src, dst, image]
    cfg = SimpleNamespace(positions=xyz, cell=cell, pbc=pbc, atomic_numbers=np.ones(n, dtype=np.int64))
    return _configuration_neighbor_topology(cfg, cutoff=radius)


@functools.lru_cache(maxsize=64)
def _band_image_cache(positions, lattice, pbc, radius, ordered):
    # Only discrete topology is retained. No mutable tensor, graph, live
    # coordinate derivative or device allocation survives an optimizer step.
    xyz = np.frombuffer(positions, dtype=np.float64).reshape(-1, 3)
    cell = np.frombuffer(lattice, dtype=np.float64).reshape(3, 3)
    return _band_image_pairs(xyz, cell.copy(), pbc, radius, ordered=ordered)


def _band_edge_indices(batch, geometry, radius):
    """Keep the same lattice-image graph on Torch, MLX and local AD."""
    edges, translations = [], []
    records = _quantum_records(batch)
    # Batch transfers, not device synchronizations inside the graph loop.
    coords = batch.positions.detach().cpu().double().numpy()
    cells = geometry.cell.detach().cpu().double().numpy()
    axes = geometry.periodic_axes.detach().cpu().numpy()
    owner = batch.batch.detach().cpu().numpy()
    for i in range(len(cells)):
        rows = np.flatnonzero(owner == i)
        xyz, cell = coords[rows], cells[i]
        pbc = tuple(map(bool, axes[i]))
        ordered = bool(records and any(k in records[i].targets and k not in records[i].block_index
                                      for k in ("hamiltonian_realspace_ev", "overlap_realspace")))
        if len(rows) <= 32 and (not any(pbc) or
                               np.min(np.linalg.svd(cell[axes[i]], compute_uv=False)) >= radius*.25):
            edge, shift = _band_image_cache(xyz.tobytes(), cell.tobytes(), pbc, radius, ordered)
        else:
            edge, shift = _band_image_pairs(xyz, cell.copy(), pbc, radius, ordered=ordered)
        edges.append(rows[edge])
        translations.append(shift)
    return (torch.as_tensor(np.concatenate(edges, axis=1), device=batch.positions.device, dtype=torch.long),
            batch.positions.new_tensor(np.concatenate(translations)))


def _band_cutoff(value):
    radius = 7.5 if value is None else float(value)
    if not math.isfinite(radius) or radius <= 0.:
        raise ValueError("band_cutoff must be a positive length in angstroms")
    return radius


def _hopping_envelope(x):
    """C² switch for orbital features, in the same operation order on both backends.

    Evaluate the cubic zero explicitly. A device pow(x, 3) at the cutoff
    can lose enough bits to perturb the eigenvectors of a close pair.
    """
    y = 1.-x
    return y*y*y*(1.+3.*x+6.*(x*x))


def _epc_readout_call(module, *args):
    """Accumulate a sensitive EPC input once using differentiable weight casts."""
    cast = {k: v.double() for k, v in itertools.chain(module.named_parameters(), module.named_buffers())
            if v.is_floating_point()}
    return torch.func.functional_call(module, cast, args)


def _epc_core_output(core, batch):
    # One backbone evaluation. Keep the cast on the graph and return working
    # precision features to all sockets. Do not change any stored parameter.
    inputs = copy.copy(batch)
    for name in ("positions", "shifts", "node_attrs", "film_condition", "film_activity"):
        x = getattr(batch, name, None)
        if torch.is_tensor(x) and x.is_floating_point():
            setattr(inputs, name, x.double())
    return tuple(x.float() if torch.is_tensor(x) and x.dtype == torch.float64 else x
                 for x in _epc_readout_call(core, inputs))


def _build_band_graph(state, batch, core, readout, band_cutoff=None, *, epc_precision=False, multipole=False):
    """Project the final node features onto hopping edges, without a core pass."""
    radius = _band_cutoff(band_cutoff)
    if radius <= core.r_max:
        index, shift = state.edge_index, state.edge_shifts
    else:
        index, shift = _band_edge_indices(batch, state.geometry, radius)
    if index is state.edge_index and state.edge_rev_index is not None:
        off, onsite, reverse = state.edge_cell_offsets, state.is_onsite_edge, state.edge_rev_index
    else:
        off, onsite, reverse = _resolve_edge_topology(index, shift, state.geometry, state.node_batch)
    src, dst = index
    pos, cell = batch.positions, state.geometry.cell
    if epc_precision:
        pos, cell = pos.double(), cell.double()
    shift = torch.einsum("ei,eij->ej", off.to(pos), cell[state.node_batch[src]])
    vector = pos[dst] + shift - pos[src]
    length = _torch_bond_norm(vector).clamp_min(1.e-12)
    cutoff = _hopping_envelope((length / radius).clamp(0., 1.))
    # Dilate the radial coordinates with the hopping radius, preserving
    # sensitivity past the last center of the original PES basis.
    scaled = length * (core.r_max / radius)
    rbf = _epc_readout_call(core.rbf, scaled) if epc_precision else core.rbf(scaled)
    band = replace(state, site_z=getattr(batch, "atomic_numbers", getattr(batch, "z", None)),
                   edge_index=index, edge_shifts=shift, edge_cell_offsets=off,
                   is_onsite_edge=onsite, edge_rev_index=reverse, edge_vec=vector,
                   edge_r=length, cutoff=cutoff, edge_rbf=rbf)
    if multipole:
        band.band_multipoles = _multicentre_moments(vector, band.site_z, index,
                                                      min(radius,core.r_max), torch).to(state.s)
    if not epc_precision:
        return replace(band, **readout(band, rbf))
    wide = replace(band, **{k: getattr(band, k).double() for k in ("s", "v", "a", "t2", "t3")
                            if getattr(band, k) is not None})
    edge = _epc_readout_call(readout, wide, rbf)
    return replace(band, edge_shifts=shift.float(), edge_vec=vector.float(), edge_r=length.float(),
                   cutoff=cutoff.float(), edge_rbf=rbf.float(), **{k: v.float() for k, v in edge.items()})


def build_backbone_state(core: torch.nn.Module, batch: Any,
                         edge_readout: Optional[EquivariantEdgeReadout] = None,
                         *, epc_precision: bool = False) -> BackboneState:
    """Run the single native backbone once and package node and edge features."""
    output = _epc_core_output(core, batch) if epc_precision else core(batch)
    if len(output) == 6:  # SO(3) fallback: s, v, t2, edge_vec, r, cutoff
        s, v, t2, edge_vec, r, cutoff = output
        a = torch.zeros_like(v)
        t3 = None
    else:
        s, v, a, t2, t3, edge_vec, r, cutoff = output
    geometry = PeriodicGeometry.from_batch(batch)
    edge_index = batch.edge_index
    rbf = core.rbf(r) if hasattr(core, "rbf") else torch.zeros(
        (r.shape[0], 1), dtype=r.dtype, device=r.device)
    state = BackboneState(
        s=s, v=v, a=a, t2=t2, t3=t3,
        edge_index=edge_index, edge_vec=edge_vec, edge_r=r, cutoff=cutoff,
        edge_s=s.new_zeros((edge_index.shape[1], s.shape[1])),
        edge_v=v.new_zeros((edge_index.shape[1],) + v.shape[1:]),
        edge_a=a.new_zeros((edge_index.shape[1],) + a.shape[1:]),
        edge_t2=t2.new_zeros((edge_index.shape[1],) + t2.shape[1:]),
        edge_t3=None if t3 is None else t3.new_zeros((edge_index.shape[1],) + t3.shape[1:]),
        edge_rbf=rbf,
        geometry=geometry, node_batch=batch.batch, num_graphs=_batch_num_graphs(batch),
        band_edge_projection=_band_edge_projection(batch, s), edge_shifts=getattr(batch, "shifts", None),
        positions=batch.positions, site_z=getattr(batch, "atomic_numbers", getattr(batch, "z", None)),
        total_charge=(None if getattr(batch, "total_charge", None) is None else
                      _batch_total_charge(batch, _batch_num_graphs(batch), s.dtype)),
    )
    if getattr(edge_readout, "enable_parity_split", False):
        state.edge_cell_offsets, state.is_onsite_edge, state.edge_rev_index = _resolve_edge_topology(
            edge_index, state.edge_shifts, geometry, batch.batch)
    if edge_readout is not None:
        edge = edge_readout(state, rbf)
    else:
        src, dst = edge_index
        edge = {
            "edge_s": 0.5 * (s[src] + s[dst]) * cutoff.unsqueeze(-1),
            "edge_v": (v[dst] - v[src]) * cutoff.unsqueeze(-1).unsqueeze(-1),
            "edge_a": (a[dst] - a[src]) * cutoff.unsqueeze(-1).unsqueeze(-1),
            "edge_t2": (t2[dst] - t2[src]) * cutoff.unsqueeze(-1).unsqueeze(-1),
        }
    for key, value in edge.items():
        setattr(state, key, value)
    return state
