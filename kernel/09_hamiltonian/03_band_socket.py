

class BandHamiltonianSocket(PhysicsSocket):
    """Equivariant orbital blocks on top of the final shared features."""

    socket_id = "band_hamiltonian"
    reserved = False

    def restrict_operator(self, positions, cell, pbc, index, blocks, **kwargs):
        """Taper signed PAO labels while preserving low Bloch moments at this socket's radius."""
        if not self.orthogonal:
            raise ValueError("Project H and position only in a fixed orthonormal orbital frame")
        d = (1+int(self.soc))*sum(2*l+1 for l in self.shells)
        if np.shape(blocks)[-2:]!=(d,d):
            raise ValueError("PAO block dimensions differ from the socket basis")
        return _restrict_projected_blocks(positions,cell,pbc,index,blocks,self.radius,**kwargs)

    def fit_projected_operator(self, handle, *, angular="axial", **kwargs):
        """Calibrate an optional frozen teacher on the electronic TRAIN split."""
        if self.soc or not self.orthogonal:
            raise ValueError("Use the general Bloch solver for spinor and nonorthogonal operators")
        if self.shells != _orbital_shells(handle["electronic"].attrs["orbital_basis"]):
            raise ValueError("Inconsistent radial shell order")
        choices = {"axial": ProjectedBandOperator, "multipole": MultipoleBandOperator}
        if angular not in choices:
            raise ValueError("Expected angular='axial' or 'multipole'")
        return choices[angular].fit(handle, radius=self.radius, **kwargs)

    # The band solver is a DFT teacher. QP and exciton shifts are not its
    # labels. No zero-filled stub may act as a teacher before it is available.
    distillation_targets = ("fundamental_gap_pos_ev", "direct_gap_ev", "zero_gap_logit")

    @classmethod
    def distillation_loss(cls, student, teacher):
        """Graph-aligned teacher mapping, optionally with a boolean 'mask'.

        One-way distillation, sharing the loss on Torch and MLX bridge outputs.
        Regress the conditional positive gap only on the insulating mass.
        A metal may still have a finite vertical interband transition.
        """
        if teacher.get("axis") == "ipa":
            student = {name:student["ipa_"+name] for name in cls.distillation_targets}
        def aligned(name):
            target = torch.as_tensor(teacher[name], device=student[name].device,
                                     dtype=student[name].dtype).detach()
            return target.reshape_as(student[name])
        fundamental, direct, logit = cls.distillation_targets
        valid = torch.as_tensor(teacher.get("mask", True), device=student[logit].device,
                                dtype=torch.bool).reshape(-1).expand_as(student[logit])
        if not bool(valid.any()):
            return student[logit].sum() * 0.
        eg, ed, z = [aligned(key)[valid] for key in cls.distillation_targets]
        if not bool(torch.isfinite(torch.stack((eg, ed, z))).all()) or bool(((eg < 0.) | (ed < eg)).any()):
            raise ValueError("Band teacher must have finite ordered DFT gaps and logits")
        p = z.sigmoid()
        delta = student[logit][valid] - z
        kl = torch.nn.functional.softplus(student[logit][valid]) - torch.nn.functional.softplus(z) - p * delta
        def regression(key, target):
            return torch.nn.functional.smooth_l1_loss(student[key][valid], target, beta=.25, reduction="none")
        f_loss, d_loss = regression(fundamental, eg), regression(direct, ed)
        if "upper_bound" in teacher:
            def flag(key):
                return torch.as_tensor(teacher.get(key, False), dtype=torch.bool, device=z.device
                                       ).reshape(-1).expand_as(student[logit])[valid]
            upper = flag("upper_bound")
            # A restricted k set can miss a smaller gap or an indirect
            # overlap. It cannot disprove a smaller gap or a higher p_metal.
            f_loss = f_loss.masked_fill(flag("skip_fundamental") | (upper & (student[fundamental][valid] <= eg)), 0.)
            d_loss = d_loss.masked_fill(flag("skip_direct") | (upper & (student[direct][valid] <= ed)), 0.)
            kl = kl.masked_fill(flag("skip_metal") | (upper & (delta >= 0.)), 0.)
        return ((1. - p) * f_loss + d_loss + kl).mean()

    def __init__(self, hidden: int, cfg=None, core=None, readout=None):
        super().__init__(SocketUISpec(
            socket_id=self.socket_id, title="Band Hamiltonian",
            summary="Equivariant real-space orbital blocks and nonorthogonal Bloch bands.",
            group="electronic", stages=("response", "joint"),
            targets=("hopping", "band_edges", *_BAND_TARGETS.values()),
            controls=(ControlSpec("orbital_basis", "Orbital basis", "choice", "spd",
                                  choices=_ORBITAL_CHOICES),
                      _closure_control("band_environment"),
                      ControlSpec("band_cutoff", "Hopping cutoff (Å)", "float", 7.5, minimum=1.e-4),
                      ControlSpec("enable_soc", "Spin–orbit coupling", "bool", False),
                      ControlSpec("orthogonal_wannier", "Orthogonal Wannier basis", "bool", False),
                      ControlSpec("k_path", "k points along the path", "int", 1, minimum=1, maximum=4096),
                      ControlSpec("band_k_samples", "Training k points (0 = all)", "int", 0, minimum=0),
                      ControlSpec("w_band_distillation", "Band gap distillation weight", "float", 1., minimum=0.)),
            loss_fields=tuple((label, "w_band_hamiltonian") for label in _BAND_TARGETS.values()),
            default_weight=0.0))
        self.shells = _orbital_shells(getattr(cfg, "orbital_basis_spec", None) or getattr(cfg, "orbital_basis", None))
        self.soc = bool(getattr(cfg, "enable_soc", False))
        self.orthogonal = bool(getattr(cfg, "orthogonal_wannier", False))
        self.radius = _band_cutoff(getattr(cfg, "band_cutoff", None))
        self.k_path = getattr(cfg, "k_path", None)
        # Shared modules have exactly one registered owner.
        object.__setattr__(self, "_core", core)
        object.__setattr__(self, "_readout", readout)
        width = sum(v[2] for v in _orbital_cg(self.shells)[0])
        self.onsite = torch.nn.Parameter(torch.zeros(2, width, hidden))
        self.hopping = torch.nn.Parameter(torch.zeros(2, width, hidden))
        n = len(_two_centre_tables(self.shells)[3])
        self.shell_energy = torch.nn.Parameter(torch.zeros(len(self.shells)))
        self.species_energy = torch.nn.Parameter(torch.zeros(119, len(self.shells)))
        self.radial = torch.nn.Parameter(torch.zeros(_BAND_RADIAL_SIZE, n))
        self.radial_chem = torch.nn.Parameter(torch.zeros(hidden, _BAND_RADIAL_SIZE*n))
        kind = getattr(cfg, "band_environment", "legacy")
        if kind not in _CLOSURE_CHOICES["band_environment"]:
            raise ValueError("Unknown Hamiltonian bond environment")
        # A saved model with this disabled still has a v5 band readout.
        self._version = {"legacy":5,"multipole":6,"coupled":7}[kind]
        if kind=="coupled":
            self.site_triangle = torch.nn.Parameter(torch.zeros(width,_site_triangle_width()))
        if kind in ("multipole","coupled"):
            width = _environment_table(self.shells)[-1][-1]
            self.multicentre = torch.nn.Parameter(torch.zeros(3*_BAND_RADIAL_SIZE, width))
        self.bond_shell = torch.nn.Parameter(torch.zeros(_SHELL_DESCRIPTOR_SIZE**2, n))
        high = sum(c for l, c, _ in _two_centre_tables(self.shells)[1] if l >= 3)
        if high:
            self.crystal_field = torch.nn.Parameter(torch.zeros(_BAND_RADIAL_SIZE, high))
        # No extra GNN or second bond graph. Each reduced coefficient
        # acts on a complete angular multiplet, even in spinor bases.
        self.environment_shift = torch.nn.Parameter(torch.zeros(119, _BAND_RADIAL_SIZE, len(self.shells)))
        angular = sum(len(ids) for ids, _ in _band_ligand_axes(self.shells).values())
        if angular:
            self.ligand_field = torch.nn.Parameter(torch.zeros(119, _BAND_RADIAL_SIZE, angular))
        if self.soc:
            self.soc_shell = torch.nn.Parameter(torch.zeros(len(self.shells)))
            self.spin_orbit_shell = torch.nn.Parameter(torch.zeros(119, len(self.shells)))
            self.soc_atomic = torch.nn.Parameter(torch.zeros(hidden))
            self.soc_axis = torch.nn.Parameter(torch.zeros(hidden))
            self.exchange = torch.nn.Parameter(torch.zeros(hidden))
        self.register_buffer("basis", _build_st_basis(torch.float64), persistent=False)
        self.register_buffer("basis3", _build_st3_basis(torch.float64), persistent=False)

    _version = 6

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        absent = local_metadata.get("version", 1) < 4 and not any(k.startswith(prefix) for k in state_dict)
        legacy = (local_metadata.get("version", 1) < 2 and
                  not any(prefix + k in state_dict for k in _BAND_EXTENSION))
        if local_metadata.get("version", 1)<7 and hasattr(self,"site_triangle"):
            state_dict.setdefault(prefix+"site_triangle",torch.zeros_like(self.site_triangle))
        if local_metadata.get("version", 1) < 6 and hasattr(self, "multicentre"):
            state_dict.setdefault(prefix+"multicentre",torch.zeros_like(self.multicentre))
        if local_metadata.get("version", 1) < 5 and not any(prefix+k in state_dict for k in _BAND_PAIR_FIELDS):
            for key in _BAND_PAIR_FIELDS:
                if hasattr(self, key):
                    state_dict[prefix+key] = torch.zeros_like(getattr(self, key))
        if local_metadata.get("version", 1) < 4 and not any(prefix+k in state_dict for k in _BAND_LOCAL_FIELDS):
            for key in _BAND_LOCAL_FIELDS:
                if hasattr(self, key):
                    state_dict[prefix+key] = torch.zeros_like(getattr(self, key))
        if local_metadata.get("version", 1) < 3:
            state_dict.setdefault(prefix + "species_energy", torch.zeros_like(self.species_energy))
        if absent or legacy:
            for key, p in self.named_parameters():
                if absent or key in _BAND_EXTENSION:
                    state_dict[prefix + key] = torch.zeros_like(p)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def realspace(self, state, moments=None, *, epc_precision=False, paired=None):
        nodes = vars(state)
        if hasattr(self,"multicentre") and nodes.get("band_multipoles") is None:
            radius = min(self.radius, getattr(self._core,"r_max",self.radius))
            nodes = dict(nodes,band_multipoles=_multicentre_moments(
                state.edge_vec,state.site_z,state.edge_index,radius,torch))
        return _band_real_blocks(dict(self.named_parameters()), nodes, vars(state),
                                 self.basis.to(state.s), self.basis3.to(state.s), self.shells,
                                 self.soc, self.orthogonal, moments, torch, radius=self.radius,
                                 epc_precision=epc_precision, paired=paired)

    def forward(self, state, batch, moments=None):
        if self._core is not None:
            state = _build_band_graph(state, batch, self._core, self._readout, self.radius,
                                      multipole=hasattr(self, "multicentre"))
        plan = _band_plan(batch, state.edge_index, state.edge_cell_offsets, self.shells, self.soc,
                          self.k_path, orthogonal=self.orthogonal)
        return _band_observables(self.realspace(state, moments), plan, torch)

    def energy(self, state, batch, context, *, detach_band_edge: bool = False):
        out = self(state, batch, context.cache.get("magnetic_moments"))
        state.band_edge_projection = _band_path_population(out, torch, detach=detach_band_edge)
        out["band_teacher"] = _band_teacher(out)
        out["direct_gap_ev"] = out["band_direct_gap_ev"]
        out["energy"] = state.s.new_zeros(state.num_graphs)
        return out


@dataclass
class UnfoldedSupercellGraph:
    """Finite dependency cone. Every image has an independent displacement."""
    unfolded_batch: Any
    u_unfold: torch.Tensor
    node_prim_idx: torch.Tensor
    node_cell_offset: torch.Tensor
    center_edge_mask: torch.Tensor
    center_edge_R_e: torch.Tensor
    hopping: Optional[torch.Tensor] = None
    moment_links: Optional[torch.Tensor] = None


def build_local_unfolded_graph(prim_batch, num_hops, geometry, *, targets=None, auxiliary=None, image_limit=None):
    """Construct an image-unfolded local supercell graph of depth ``num_hops`` for exact-AD phonons and EPC."""
    if len(geometry.cell) != 1 or num_hops < 0:
        raise ValueError("Local unfolding needs one primitive structure and a nonnegative depth")
    pos = prim_batch.positions
    n = len(pos)
    index = prim_batch.edge_index
    offsets = _resolve_edge_topology(index, prim_batch.shifts, geometry, prim_batch.batch)[0]
    adjacency = [[] for _ in range(n)]
    for i, j, x, y, z in torch.cat((index.T, offsets), 1).tolist():
        adjacency[i].append((j, x, y, z))
    ids = {(i, 0, 0, 0): i for i in range(n)}
    if targets is not None:
        # The receptive field surrounds BOTH endpoints, even beyond the PES radius.
        links, translations = targets
        endpoints = [ids.setdefault(tuple(key), len(ids))
                     for key in torch.cat((links[1, :, None], translations), 1).tolist()]
    def neighbors(key):
        i, x, y, z = key
        for j, dx, dy, dz in adjacency[i]:
            yield j, x+dx, y+dy, z+dz
    if image_limit is not None and len(ids) > image_limit:
        raise MemoryError("Central force rows exceed workspace. Use the harmonic HVP path.")
    frontier = list(ids)
    for _ in range(num_hops):
        extra = []
        for key in frontier:
            for nxt in neighbors(key):
                if nxt not in ids:
                    if image_limit is not None and len(ids) >= image_limit:
                        raise MemoryError("Force derivative halo exceeds workspace. Use the harmonic HVP path.")
                    ids[nxt] = len(ids)
                    extra.append(nxt)
        frontier = extra
        if not extra:
            break
    # The extra moment bonds are analytic functions of displacements.
    # They require endpoints but no message-passing halo of their own.
    if auxiliary is not None:
        ends, steps = auxiliary
        images = torch.cat((ends[1, :, None], steps), 1).tolist()
        side = [ids.setdefault(tuple(key), len(ids)) for key in images]
    def integer(x):
        return torch.as_tensor(x, device=pos.device, dtype=torch.long)
    vertices = integer(list(ids))
    prim, offset = vertices[:, 0], vertices[:, 1:]
    src, dst = [], []
    for key, u in ids.items():
        for nxt in neighbors(key):
            if nxt in ids:
                src.append(u)
                dst.append(ids[nxt])
    edges = integer([src, dst])
    center = edges[0] < n
    u = torch.zeros((len(ids), 3), device=pos.device, dtype=pos.dtype, requires_grad=True)
    g = prim_batch.clone()
    g.positions = pos[prim] + offset.to(pos) @ geometry.cell[0] + u
    g.edge_index, g.shifts = edges, pos.new_zeros((len(src), 3))
    g.ptr, g.batch = integer([0, len(ids)]), torch.zeros_like(prim)
    g.num_nodes = len(ids)
    for name in ("atomic_numbers", "atom_types", "node_attrs", "z", "spins", "reference_spins", "film_condition", "film_activity"):
        value = getattr(prim_batch, name, None)
        if torch.is_tensor(value) and value.ndim and value.shape[0] == n:
            setattr(g, name, value[prim])
    hopping = None if targets is None else torch.stack((links[0], integer(endpoints)))
    result = UnfoldedSupercellGraph(g, u, prim, offset, center, offset[edges[1, center]], hopping)
    if auxiliary is not None:
        result.moment_links = torch.stack((ends[0], integer(side)))
    return result


def _phonon_translation_group(points, edges, hidden):
    """Characters of a small finite Born-von Karman group, or None.

    Take Z^3 modulo the common kernel of the observed Bloch phases.
    A diagonal half-translation needs two cells, not a 2 x 2 x 2 box.
    Reject noncommensurate probes and expensive groups without changing q.
    """
    q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(q) or len(q) > 64 or not np.isfinite(q).all():
        return None
    # Require the actual floating point representation of a fraction.
    # In particular a small nonzero q can never be snapped to Gamma.
    mod = next((d for d in range(1, 65) if np.array_equal(q, np.rint(q*d)/d)), None)
    if mod is None:
        return None
    characters = np.unique(np.rint(q*mod).astype(np.int64) % mod, axis=0)
    cap = min(16, 2*len(characters))
    # At least a six-direction block should fit under the same working
    # bound as streaming the ordinary three-harmonic displacement graph.
    cap = min(cap, max(3, (1 << 19)//max(1, int(edges)*int(hidden))))
    reps = [(0, 0, 0)]
    ids = {(0,)*len(characters): 0}
    for r in reps:
        for axis in range(3):
            step = list(r)
            step[axis] += 1
            label = tuple((characters @ step % mod).tolist())
            if label in ids:
                continue
            if len(reps) >= cap:
                return None
            ids[label] = len(reps)
            reps.append(tuple(step))
    return np.asarray(reps, dtype=np.int64), characters, mod, ids
