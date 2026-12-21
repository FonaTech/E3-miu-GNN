

def build_default_socket_registry(model: Any) -> SocketRegistry:
    """Bind all eleven physics sockets to one model instance."""
    registry = SocketRegistry()
    registry.register(PESCoreSocket(model.ground))
    registry.register(ElectrostaticsQEqSocket(model.qeq, int(model.cfg.num_channels)))
    registry.register(D4DispersionSocket(getattr(model, "d4", None)))
    registry.register(ElasticMechanicsSocket(int(model.cfg.num_channels)))
    registry.register(StaticEMSocket(int(model.cfg.num_channels),
                                     getattr(model, "optical", None)))
    registry.register(LinearOpticsRPASocket(model.optical))
    registry.register(ExcitonBSESocket(model.optical))
    registry.register(NonlinearSHGSocket(model.optical))
    registry.register(SpinHamiltonianSocket(getattr(model, "spin_layer", None)))
    registry.register(ElectronPhononSocket(int(model.cfg.num_channels), model.cfg))
    registry.register(BandHamiltonianSocket(int(model.cfg.num_channels), model.cfg,
                                            getattr(model.ground, "core", None), getattr(model, "edge_readout", None)))
    return registry


def unified_state_mapping(state_dict: Dict[str, torch.Tensor], fmt: str,
                          ) -> Tuple[Dict[str, torch.Tensor], Dict[str, str], Dict[str, str]]:
    """Map released keys onto the unified socket layout.

    Returns the mapped tensors, a rename table, and a dropped-key report. The
    response backbone and the 2D optical pole parameterization are retired by
    design; their keys cannot be reused by a different physical model.
    """
    mapped: Dict[str, torch.Tensor] = {}
    renamed: Dict[str, str] = {}
    dropped: Dict[str, str] = {}
    legacy_2d = fmt == _M2D_FORMAT or fmt == "e3mu-mixed-2d-v1"
    for key, value in state_dict.items():
        new = str(key)
        if new.startswith("module."):
            new = new[len("module."):]
            renamed[key] = new
        if new.startswith("response.core."):
            dropped[key] = "private response backbone retired in v6"
            continue
        if legacy_2d and (new.startswith("response.") or new.startswith("optical.")):
            dropped[key] = "2D optical pole parameterization superseded by the unified bank"
            continue
        mapped[new] = value
    return mapped, renamed, dropped


# Optional conservative moment expansion. The same scalar enters total
# energy, stress, forces, strain tangents and the harmonic adjoint. Its
# neighbourhood can be wider than the message-passing graph. There is no
# second electronic backbone or separately predicted force constant.
_MOMENT_RADIAL = 14
_MOMENT_COUNT = _MOMENT_RADIAL + 3*(_MOMENT_RADIAL*(_MOMENT_RADIAL+1)//2)


def _moment_topology(batch, radius, core_radius):
    geo = PeriodicGeometry.from_batch(batch)
    if radius <= core_radius:
        edges, shifts = batch.edge_index, batch.shifts
    else:
        edges, shifts = _band_edge_indices(batch, geo, radius)
    offsets, onsite, _ = _resolve_edge_topology(edges, shifts, geo, batch.batch, pair_reverse=False)
    return edges[:, ~onsite], offsets[~onsite]


def _moment_edge_torch(vectors: torch.Tensor, radius: float) -> torch.Tensor:
    """Normalized real Y_l times the compact radial envelope."""
    k = 14  # _MOMENT_RADIAL, also compiled for the portable TorchScript core
    r = _torch_bond_norm(vectors).clamp_min(1.e-12)
    x, y, z = (vectors/r[:, None]).unbind(-1)
    h = math.sqrt(3.)
    angular = torch.stack((torch.ones_like(r), x, y, z,
                           h*x*y, h*y*z, 1.5*z*z-.5, h*x*z, .5*h*(x*x-y*y)), -1)
    # The radial scale follows the geometric cutoff. The outer 28 percent
    # has zero value, first and second derivatives at the support boundary.
    t = r/radius
    a = ((t-.72)/.28).clamp(0., 1.)
    c = (1.-a)**3*(1.+3.*a+6.*a*a)
    centers = torch.arange(k, device=r.device, dtype=r.dtype)/float(k-1)
    phi = torch.exp(-.5*((t[:, None]-centers[None, :])/.044)**2)*c[:, None]
    return phi[:, :, None]*angular[:, None, :]


def _moment_torch(vectors: torch.Tensor, src: torch.Tensor, atoms: int, radius: float) -> torch.Tensor:
    edge = _moment_edge_torch(vectors, radius)
    moments = vectors.new_zeros((atoms, 14, 9)).index_add(0, src, edge)
    return _moment_invariants_torch(moments)


def _moment_invariants_torch(moments: torch.Tensor) -> torch.Tensor:
    k = 14
    pair = .5*moments[:, :, 0]
    a0, a1, a2 = moments[:, :, :1], moments[:, :, 1:4], moments[:, :, 4:]
    grams = torch.stack((a0@a0.transpose(1, 2), a1@a1.transpose(1, 2), a2@a2.transpose(1, 2)), 1)
    ij = torch.triu_indices(k, k, device=moments.device)
    # Mandel-like packing preserves the Frobenius norm of each symmetric block.
    scale = 1.+(math.sqrt(2.)-1.)*(ij[0]!=ij[1]).to(moments.dtype)
    power = .1*grams[:, :, ij[0], ij[1]]*scale
    return torch.cat((pair, power.flatten(1)), dim=1)


def _moment_edge_mlx(vectors, radius):
    k = _MOMENT_RADIAL
    r = mx.sqrt(_mlx_clamp(mx.sum(vectors*vectors, -1), lo=1.e-24))
    u = _mlx_axis_ratio(vectors, r)
    x, y, z = [u[:, i] for i in range(3)]
    h = math.sqrt(3.)
    angular = mx.stack((mx.ones_like(r), x, y, z,
                        h*x*y, h*y*z, 1.5*z*z-.5, h*x*z, .5*h*(x*x-y*y)), -1)
    t = r/radius
    a = mx.clip((t-.72)/.28, 0., 1.)
    c = (1.-a)**3*(1.+3.*a+6.*a*a)
    centers = mx.arange(k, dtype=r.dtype)/float(k-1)
    phi = _mlx_exp(-.5*((t[:, None]-centers[None, :])/.044)**2)*c[:, None]
    return phi[:, :, None]*angular[:, None, :]


def _moment_basis(vectors, src, atoms, radius, xp):
    if xp is torch:
        return _moment_torch(vectors, src, atoms, radius)
    moments = _bscatter(_moment_edge_mlx(vectors, radius), src, atoms, mx)
    return _moment_invariants_mlx(moments)


def _moment_invariants_mlx(moments):
    k, atoms = _MOMENT_RADIAL, len(moments)
    pair = .5*moments[:, :, 0]
    grams = mx.stack([v@mx.swapaxes(v, 1, 2) for v in
                      (moments[:, :, :1], moments[:, :, 1:4], moments[:, :, 4:])], 1)
    i, j = np.triu_indices(k)
    packed = mx.take(grams.reshape(atoms, 3, k*k), mx.array(i*k+j, mx.int32), axis=2)
    power = .1*packed*mx.array(np.where(i == j, 1., math.sqrt(2.)), dtype=moments.dtype)
    return mx.concatenate((pair, power.reshape(atoms, -1)), axis=1)


def _moment_layout(batch, radius, core_radius, xp, like, *, graph=None):
    # Differentiate the lattice shift using integer images, not a frozen
    # Cartesian translation. This includes (i,i,R != 0) in the virial.
    index, offset = _moment_topology(batch, radius, core_radius)
    owner = batch.batch[index[0]]
    if xp is torch:
        return (radius, index[0], index[1], owner, offset.to(like))
    if len(owner) and _mlx_uses_kernel(like):
        # Forces differentiate three repeated gathers (two endpoints and
        # one cell). Share the exact core reduction plan for the same graph.
        fields = ("src", "dst", "edge_graph")
        if graph is not None and radius <= core_radius and len(owner) == len(graph.src):
            order = graph.edge_perm
            src, dst, cell = (getattr(graph, name) for name in fields)
            reads = tuple(graph.extras.get("read_"+name) for name in fields)
            segments = graph.edge_seg
        else:
            atoms = len(batch.positions)
            indices = _mlx_numpy_of(index)
            order = np.argsort(indices[0], kind="stable")
            hosts = (indices[0, order], indices[1, order], _mlx_numpy_of(owner)[order])
            src, dst, cell = [mx.array(ids, mx.int32) for ids in hosts]
            counts = (atoms, atoms, len(batch.cell.reshape(-1, 3, 3)))
            reads = tuple(_mlx_ordered_take(i, a, n) for i, a, n in zip((src, dst, cell), hosts, counts))
            segments = _mlx_segments(hosts[0], atoms, like.dtype)
        image = _mlx_numpy_of(offset)
        shift = mx.array(image if order is None else image[order], dtype=like.dtype)
        return (radius, src, dst, cell, shift, segments, reads)
    return (radius, *(_mlx_to_mx(i, mx.int32) for i in (index[0], index[1], owner)), _mlx_to_mx(offset, like.dtype))


def _moment_energy(positions, cells, types, params, layout, xp):
    radius, src, dst, owner, offset = layout[:5]
    if len(layout) > 5:
        segments, (a, b, c) = layout[5:]
        def read(op, x, ids):
            return op(x) if op is not None and x.dtype == mx.float32 else mx.take(x, ids, axis=0)
        shift = (offset[:, None, :]@read(c, cells, owner))[:, 0]
        r = read(b, positions, dst) + shift - read(a, positions, src)
        basis = _moment_invariants_mlx(segments.sum(_moment_edge_mlx(r, radius)))
        return _bsum(basis*params[types], 1, xp)
    if not len(src):
        return positions[:, 0]*0.
    shift = (offset[:, None, :]@cells[owner])[:, 0]
    r = positions[dst] + shift - positions[src]
    basis = _moment_basis(r, src, len(positions), radius, xp)
    return _bsum(basis*params[types], 1, xp)


class UniversalL1Potential(torch.nn.Module):
    """Single local PES kernel for molecular, sheet and bulk structures.

    The caller supplies atom graphs, optional reference and charge inputs, and
    the observables it needs. Source names and loss masks stay with adapters.
    Both checkpoint layouts store the same ground core and energy-head keys.
    """

    moment_cutoff = 0.  # whole-module checkpoints saved before the optional readout

    def __init__(self, z_table, cfg, atomic_offsets, *, condition_charge=False,
                 auxiliary=()):
        super().__init__()
        self.core = _l1_core(z_table, cfg)
        hidden = int(cfg.num_channels)
        offsets = torch.as_tensor(atomic_offsets, dtype=torch.get_default_dtype())
        if offsets.ndim not in (1, 2) or offsets.shape[-1] != len(z_table):
            raise ValueError("Supply elemental energy offsets, optionally indexed by PES reference.")
        self.energy_head = _l1_mlp(hidden, 1 if offsets.ndim == 1 else len(offsets))
        self.moment_cutoff = float(getattr(cfg, "pes_moment_cutoff", None) or 0.)
        if self.moment_cutoff:
            self._version = 2
            self.moment_coefficients = torch.nn.Parameter(torch.zeros(len(z_table), _MOMENT_COUNT))
        # Keep these public names for both released checkpoint schemas.
        self.register_buffer("atomic_energies" if offsets.ndim == 1 else "atomic_offsets", offsets)
        self.energy_reference_offsets = cfg.energy_reference_offsets if offsets.ndim == 1 else {}
        self.reference_elements = tuple(z_table.zs)
        if condition_charge:
            with torch.random.fork_rng(devices=[]):
                self.charge_head = torch.nn.Linear(2, hidden, bias=False)
            torch.nn.init.zeros_(self.charge_head.weight)
        for name in auxiliary:
            spec = _L1_AUXILIARY_READOUTS[name]
            setattr(self, spec.module, _l1_mlp(hidden, spec.channels))
        if auxiliary:
            self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()), persistent=False)
        if "stiffness_sheet" in auxiliary and cfg.physics_revision >= 2:
            # A zero-start correction preserves the initialization of existing heads.
            with torch.random.fork_rng(devices=[]):
                self.elastic_l4 = torch.nn.Linear(hidden, 1)
            torch.nn.init.zeros_(self.elastic_l4.weight)
            torch.nn.init.zeros_(self.elastic_l4.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if self.moment_cutoff and local_metadata.get("version", 1) < 2:
            state_dict.setdefault(prefix+"moment_coefficients", torch.zeros_like(self.moment_coefficients))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def _features(self, batch, state: Optional[BackboneState] = None):
        if state is not None:
            # A shared backbone pass already produced these channels; reuse
            # them instead of running a second message-passing stack.
            return dict(s=state.s, v=state.v, a=state.a, t2=state.t2,
                        t3=state.t3)
        out = self.core(batch)
        if len(out) == 6:  # SO(3): s, v, t2, edge_vec, r, cutoff
            return dict(s=out[0], v=out[1], a=None, t2=out[2], t3=None)
        return dict(s=out[0], v=out[1], a=out[2], t2=out[3],
                    t3=out[4] if self.core.use_l3 else None)

    def reference_energy_delta(self, batch):
        references = getattr(batch, "energy_reference", None)
        if not self.energy_reference_offsets or references is None:
            return None
        if isinstance(references, str):
            references = [references]
        if not any(reference in self.energy_reference_offsets for reference in references):
            return None
        priors = self.atomic_energies.detach().cpu().tolist()
        rows = [self.energy_reference_offsets.get(reference, {}) for reference in references]
        table = self.atomic_energies.new_tensor([
            [row.get(str(z), prior + float(row.get("__default_shift__", 0.0))) - prior
             for z, prior in zip(self.reference_elements, priors)]
            for row in rows
        ])
        return table[batch.batch, batch.atom_types.reshape(-1).long()]

    def read_energy(self, batch, scalar):
        if hasattr(self, "charge_head"):
            scalar = scalar + self.charge_head(_l1_charge_descriptor(batch))[batch.batch]
        values = self.energy_head(scalar)
        types = batch.atom_types.reshape(-1).to(torch.long)
        if hasattr(self, "atomic_offsets"):
            refs = batch.energy_reference_slot.reshape(-1)[batch.batch]
            atomic = values.gather(1, refs[:, None])[:, 0]
            if not getattr(batch, "_omit_elemental_offsets", False):
                atomic = atomic + self.atomic_offsets[refs, types]
        elif getattr(batch, "_omit_elemental_offsets", False):
            atomic = values[:, 0]
        else:
            atomic = values[:, 0] + self.atomic_energies[types]
            reference_delta = self.reference_energy_delta(batch)
            if reference_delta is not None:
                atomic = atomic + reference_delta
        if self.moment_cutoff:
            layout = _moment_layout(batch, self.moment_cutoff, self.core.r_max, torch, batch.positions)
            atomic = atomic + _moment_energy(batch.positions, batch.cell.reshape(-1, 3, 3), types,
                                              self.moment_coefficients, layout, torch)
        return scatter_sum(atomic, batch.batch, dim_size=batch.ptr.numel() - 1), atomic

    def forward(self, batch, *, forces=None, stress=None, auxiliary=None,
                create_graph=False, state: Optional[BackboneState] = None):
        # The untouched legacy Python call signature returns (E, E_atom).
        # Every caller that requests observables receives the same named output.
        legacy_tuple = (hasattr(self, "atomic_energies")
                        and forces is stress is auxiliary is None and state is None)
        if auxiliary is True:
            auxiliary = tuple(name for name, spec in _L1_AUXILIARY_READOUTS.items()
                              if hasattr(self, spec.module))
        elif not auxiliary:
            auxiliary = ()
        unsupported = [name for name in auxiliary if name not in _L1_AUXILIARY_READOUTS
                       or not hasattr(self, _L1_AUXILIARY_READOUTS[name].module)]
        if unsupported:
            raise ValueError(f"L1 has no registered head for {unsupported}.")
        # Direct calls to the local potential use PyTorch. The coupled
        # model supplies the shared state when the MLX engine is active.
        # Keep this distinction explicit when a caller selects MLX before
        # invoking a stand-alone potential.
        if state is None and compute_engine() == "mlx":
            warnings.warn(
                "Direct evaluation of UniversalL1Potential uses PyTorch. "
                "Use MixedGranularityE3GNN "
                "with MLXEngine for native MLX execution.",
                RuntimeWarning, stacklevel=2,
            )
        geometry = None
        if forces or stress:
            geometry = _prepare_differentiable_geometry(
                batch, compute_forces=bool(forces), compute_bec=False,
                compute_stress=bool(stress), include_sheet=bool(stress), detach_positions=True)
            batch = geometry.batch
        # A supplied state derives from the undifferentiated batch, so it
        # cannot carry position derivatives. Recomputation on the geometry
        # batch keeps the conservative force exact while still using one core.
        features = self._features(batch, state if geometry is None else None)
        scalar = features["s"]
        energy, atomic = self.read_energy(batch, scalar)
        if legacy_tuple:
            return energy, atomic
        output = {"energy": energy}
        if geometry is not None:
            inputs = ([geometry.base_positions] if forces else []) + ([geometry.strain] if stress else [])
            gradients = _l1_energy_gradients(energy, inputs, create_graph=create_graph)
            if forces:
                output["forces"] = -gradients[0]
            if stress:
                output.update(
                    stress_3d=_l1_volume_stress(gradients[-1], geometry.volumes,
                                                geometry.stress_eligible, torch),
                    stress_sheet=_l1_sheet_stress(gradients[-1], geometry.sheet_area,
                                                  geometry.sheet_eligible, torch),
                    stress_wire=_l1_wire_stress(gradients[-1], geometry.wire_length,
                                                geometry.wire_eligible, torch),
                )
        if auxiliary:
            area = geometry.sheet_area if stress else _l1_periodic_geometry(batch)[1]
            area = area.clamp_min(1e-12)
            eye = torch.eye(3, device=scalar.device, dtype=scalar.dtype)

            def sum_atoms(value):
                flat = value.reshape(value.shape[0], math.prod(value.shape[1:]))
                return scatter_sum(flat, batch.batch, dim_size=len(area)).reshape(len(area), *value.shape[1:])

            for name in auxiliary:
                spec = _L1_AUXILIARY_READOUTS[name]
                output[name] = spec.evaluate(getattr(self, spec.module)(scalar), features,
                                             self.st_basis, eye, sum_atoms, area, torch)
            if "stiffness_sheet" in auxiliary and hasattr(self, "elastic_l4"):
                src, dst = batch.edge_index
                vector = batch.positions[dst] + batch.shifts - batch.positions[src]
                distance = _torch_bond_norm(vector).clamp(min=1e-12)

                def sum_edges(value):
                    flat = value.reshape(value.shape[0], math.prod(value.shape[1:]))
                    return scatter_sum(flat, src, dim_size=scalar.shape[0]).reshape(scalar.shape[0], *value.shape[1:])

                output["stiffness_sheet"] = output["stiffness_sheet"] + _l1_rank4_elasticity(
                    self.elastic_l4(scalar), vector / distance[:, None], self.core.cutoff(distance),
                    sum_edges, sum_atoms, area, eye, torch,
                )
        return output


class BackupGroundModel(UniversalL1Potential):
    """Import and pickle compatibility for the historical L1 constructor."""

    def __init__(self, *, z_table, atomic_energies_1d, cfg):
        offsets = np.asarray(atomic_energies_1d, dtype=float).reshape(-1)
        super().__init__(z_table, cfg, offsets)


class EquivariantAdapter(torch.nn.Module):
    """Lightweight response adapter over the shared backbone state.

    The response branch must not own a second message-passing stack. This
    bottleneck mixes the invariant scalar channels and produces per-channel
    gates for the polar, axial, and rank-2 channels, so every output stays in
    the same rotation and reflection laws as its input. All gates start at zero, which
    makes the adapter an exact identity at initialization and keeps released
    response heads loadable.
    """

    def __init__(self, hidden: int, bottleneck: int = 16):
        super().__init__()
        self.hidden = int(hidden)
        self.down = torch.nn.Linear(self.hidden, int(bottleneck))
        self.up_scalar = torch.nn.Linear(int(bottleneck), self.hidden)
        self.up_polar = torch.nn.Linear(int(bottleneck), self.hidden, bias=False)
        self.up_axial = torch.nn.Linear(int(bottleneck), self.hidden, bias=False)
        self.up_tensor = torch.nn.Linear(int(bottleneck), self.hidden, bias=False)
        for head in (self.up_scalar, self.up_polar, self.up_axial, self.up_tensor):
            torch.nn.init.zeros_(head.weight)
            if head.bias is not None:
                torch.nn.init.zeros_(head.bias)

    def forward(self, state: BackboneState) -> Dict[str, torch.Tensor]:
        z = torch.nn.functional.silu(self.down(state.s))
        s = state.s + self.up_scalar(z)
        gain_v = torch.tanh(self.up_polar(z)).unsqueeze(-1)
        gain_a = torch.tanh(self.up_axial(z)).unsqueeze(-1)
        gain_t = torch.tanh(self.up_tensor(z)).unsqueeze(-1)
        return {"s": s, "v": state.v * (1.0 + gain_v),
                "a": state.a * (1.0 + gain_a),
                "t2": state.t2 * (1.0 + gain_t),
                "t3": None if state.t3 is None else state.t3 * (1.0 + gain_t)}


_SOFTPLUS_UNIT_SHIFT = math.log(math.e - 1.)


def _bounded_atomic_alpha(iso, aniso, eye, xp):
    """Bound the anisotropic Frobenius norm by 0.85 times the positive isotropic response."""
    if xp is torch:
        tiny = torch.finfo(iso.dtype).tiny
        largest = torch.amax(aniso.abs(), dim=(-2, -1), keepdim=True)
    else:
        tiny = np.finfo(_mlx_np_dtype(iso.dtype)).tiny
        largest = mx.max(mx.abs(aniso), axis=(-2, -1), keepdims=True)
    # Rescale before squaring, including the 1e-12 regularizer in the same units.
    magnitude = xp.where(largest > 1., largest, 1.)
    unit = aniso / magnitude
    norm = xp.sqrt(xp.sum(unit * unit, axis=(-2, -1), keepdims=True) + (1e-6 / magnitude) ** 2)
    # Keep the 15% eigenvalue margin representable even on devices that flush subnormals.
    iso = xp.where(iso > 16. * tiny, iso, 16. * tiny)[:, None, None]
    bound = .85 * iso
    bounded = unit * (bound / (bound / magnitude + norm))
    return iso * eye + .5 * bounded + .5 * xp.swapaxes(bounded, -1, -2)


class BackupResponseModel(torch.nn.Module):
    """Field-response heads reading the shared backbone state.

    The former private equivariant core is retired: one native backbone
    produces the node and edge channels, and ``EquivariantAdapter`` maps them
    into the response representation. Every head below is unchanged so
    released response weights still load without reinitialization.
    """
    def __init__(self, *, z_table, cfg):
        super().__init__()
        self.cfg = cfg
        self.hidden = int(cfg.num_channels)
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()), persistent=False)
        self.adapter = EquivariantAdapter(self.hidden)
        self.q_head = torch.nn.Sequential(torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1))
        self.mu_gate = torch.nn.Sequential(torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, self.hidden), torch.nn.Tanh())
        self.alpha_iso_head = torch.nn.Sequential(torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1))
        self.alpha_aniso_gate = torch.nn.Sequential(torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, self.hidden))
        self.chi_head = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1)
        )
        self.hardness_head = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1)
        )
        self.c6_scale_head = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1)
        )
        torch.nn.init.zeros_(self.c6_scale_head[-1].weight)
        torch.nn.init.zeros_(self.c6_scale_head[-1].bias)

    def forward_components(self, batch, state: Optional[BackboneState] = None) -> Dict[str, torch.Tensor]:
        if state is None:
            raise ValueError(
                "BackupResponseModel reads the shared backbone state; pass the "
                "BackboneState produced by the single native core."
            )
        features = self.adapter(state)
        s, v, t = features["s"], features["v"], features["t2"]
        a = features["a"]

        # Partial charges used in the long-range electrostatic correction.
        q = self.q_head(s).squeeze(-1)

        # Atomic dipoles are read out from the polar-vector channel.
        w_mu = self.mu_gate(s)
        atomic_dipoles = torch.sum(w_mu.unsqueeze(-1) * v, dim=1)

        # Polarizability is decomposed into isotropic and anisotropic parts.
        # The isotropic component is kept positive with softplus.
        alpha_raw = self.alpha_iso_head(s).squeeze(-1)
        alpha_iso = torch.nn.functional.softplus(alpha_raw)
        w_a = self.alpha_aniso_gate(s)
        alpha_l2 = torch.einsum("nh,nhk->nk", w_a, t)
        alpha_aniso = torch.einsum("nk,kcd->ncd", alpha_l2, self.st_basis)
        I = torch.eye(3, dtype=t.dtype, device=t.device).view(1, 3, 3)
        atomic_alpha = _bounded_atomic_alpha(alpha_iso, alpha_aniso, I, torch)

        num_graphs = int(batch.ptr.numel() - 1)
        alpha = scatter_sum(atomic_alpha, batch.batch, dim_size=num_graphs)


        hardness = torch.nn.functional.softplus(self.hardness_head(s).squeeze(-1))
        hardness = hardness + float(getattr(self.cfg, "qeq_hardness_min", 0.25))
        return {
            "raw_charges": q,
            "atomic_dipoles": atomic_dipoles,
            "atomic_polarizability": atomic_alpha,
            "polarizability": alpha,
            "chi": self.chi_head(s).squeeze(-1),
            "hardness": hardness,
            "c6_scale": torch.nn.functional.softplus(self.c6_scale_head(s).squeeze(-1) + _SOFTPLUS_UNIT_SHIFT),
            "scalar_features": s,
            "polar_features": v,
            "tensor_features": t,
            "axial_features": a,
        }

    def forward(self, batch, state: Optional[BackboneState] = None):
        components = self.forward_components(batch, state)
        return (
            components["raw_charges"],
            components["atomic_dipoles"],
            components["polarizability"],
        )
