

# Smooth even approximation to the absolute site-feature difference.
_SPIN_SITE_SMOOTHING = 0.01


def _spin_bond_representatives(src, dst, shifts):
    """One orientation of (i,j,T) ~ (j,i,-T) in a bidirectional neighbor list."""
    ordered = src < dst
    if shifts is None:
        return ordered
    # For self-images, T and -T have identical endpoints. Their largest
    # Cartesian components have opposite signs, including on tilted cells.
    axis = shifts.abs().argmax(dim=-1, keepdim=True)
    positive_image = shifts.gather(1, axis).squeeze(-1) > 0
    return ordered | ((src == dst) & positive_image)


class TimeReversalSpinHamiltonian(torch.nn.Module):
    """Geometry-parameterized J/D/DMI Hamiltonian, exactly even under S -> -S."""

    _version = 2

    def __init__(self, hidden: int, rbf_dim: int, spin_cutoff: float, enable_dmi: bool,
                 smooth_pairs: bool = True, exchange_odd: bool = True, cutoff_c2: bool = True):
        super().__init__()
        self.hidden = int(hidden)
        self.spin_cutoff = float(spin_cutoff)
        self.enable_dmi = bool(enable_dmi)
        self.smooth_pairs = smooth_pairs
        self.exchange_odd = exchange_odd
        self.bond_dmi = (torch.nn.Parameter(torch.zeros(self.hidden))
                         if self.enable_dmi and exchange_odd else None)
        self.cutoff = (PolynomialCutoff if cutoff_c2 else CosineCutoff)(self.spin_cutoff)
        self.rbf = GaussianRBF(rbf_dim, self.spin_cutoff)
        pair_dim = 2 * self.hidden + rbf_dim
        self.j_head = torch.nn.Sequential(
            torch.nn.Linear(pair_dim, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, 1)
        )
        self.dmi_gate = torch.nn.Sequential(
            torch.nn.Linear(pair_dim, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, self.hidden)
        )
        self.polar_a = torch.nn.Linear(self.hidden, self.hidden, bias=False)
        self.polar_b = torch.nn.Linear(self.hidden, self.hidden, bias=False)
        self.di_gate = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(), torch.nn.Linear(self.hidden, self.hidden)
        )
        self.moment_head = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden, 1),
        )
        for head in (self.j_head, self.di_gate, self.dmi_gate, self.moment_head):
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)
        # The ungated DMI cross product must start at zero with a trainable first derivative.
        torch.nn.init.zeros_(self.polar_b.weight)
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if (self.bond_dmi is not None and local_metadata.get("version", 1) < 2
                and prefix + "polar_a.weight" in state_dict):
            state_dict.setdefault(prefix + "bond_dmi", torch.zeros_like(self.bond_dmi))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def forward(
        self,
        *,
        batch: Any,
        scalar_features: torch.Tensor,
        polar_features: torch.Tensor,
        axial_features: torch.Tensor,
        tensor_features: torch.Tensor,
        spins: torch.Tensor,
        edge_pair_scalar: Optional[torch.Tensor] = None,
        edge_r: Optional[torch.Tensor] = None,
        edge_vec: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        src_all, dst_all = batch.edge_index[0], batch.edge_index[1]
        di_weights = self.di_gate(scalar_features)
        di_l2 = torch.einsum("nh,nhk->nk", di_weights, tensor_features)
        di = torch.einsum("nk,kcd->ncd", di_l2, self.st_basis)
        di,magnetic_moments = _spin_site(di,self.moment_head(scalar_features).squeeze(-1),spins,torch)
        shifts = getattr(batch, "shifts", None)
        if edge_vec is None:
            edge_vec = batch.positions[dst_all] - batch.positions[src_all]
            if shifts is not None:
                edge_vec = edge_vec + shifts
        if edge_r is None:
            edge_r = torch.linalg.norm(edge_vec, dim=-1)
        pair_mask = _spin_bond_representatives(src_all, dst_all, shifts) & (edge_r <= self.spin_cutoff)
        src, dst = src_all[pair_mask], dst_all[pair_mask]
        r = edge_r[pair_mask].clamp(min=1e-10)
        if src.numel() == 0:
            n_graphs = _batch_num_graphs(batch)
            atom_energy = torch.einsum("ni,nij,nj->n", spins, di, spins)
            single_ion_energy = scatter_sum(atom_energy, batch.batch, dim_size=n_graphs)
            return {
                "energy": single_ion_energy,
                "pair_index": torch.zeros((2, 0), dtype=torch.long, device=spins.device),
                "Jij": torch.zeros((0,), dtype=spins.dtype, device=spins.device),
                "Di": di,
                "DMIij": torch.zeros((0, 3), dtype=spins.dtype, device=spins.device),
                "magnetic_moments": magnetic_moments,
            }
        if edge_pair_scalar is not None:
            # Reuse the bond representation from the shared backbone pass; the
            # socket must not rebuild edge vectors or radial bases.
            pair_scalar = edge_pair_scalar.to(scalar_features)[pair_mask]
        else:
            pair_scalar = torch.cat(
                [
                    scalar_features[src] + scalar_features[dst],
                    torch.sqrt((scalar_features[src] - scalar_features[dst]).square() + _SPIN_SITE_SMOOTHING**2)
                    - _SPIN_SITE_SMOOTHING,
                    self.rbf(r),
                ],
                dim=-1,
            )
        jij = self.j_head(pair_scalar).squeeze(-1)
        gate = self.dmi_gate(pair_scalar)
        p_src, p_dst = polar_features[src].transpose(1, 2), polar_features[dst].transpose(1, 2)
        p_a = self.polar_a(p_src).transpose(1, 2)
        p_b = self.polar_b(p_dst).transpose(1, 2)
        pair_cross = torch.cross(p_a, p_b, dim=-1)
        reverse = None
        if getattr(self,"exchange_odd",False):
            reverse = torch.cross(self.polar_a(p_dst).transpose(1,2),self.polar_b(p_src).transpose(1,2),dim=-1)
        bond = None
        if getattr(self, "bond_dmi", None) is not None:
            direction = edge_vec[pair_mask] / r[:, None]
            bond = _bond_dmi(polar_features[src], polar_features[dst], direction, self.bond_dmi, torch)
        envelope = self.cutoff(r) if getattr(self,"smooth_pairs",False) else None
        pair_energy,jij,dmi = _spin_exchange(jij,gate,pair_cross,reverse,axial_features[src],axial_features[dst],
                                             spins[src],spins[dst],self.hidden,self.enable_dmi,envelope,torch,bond)
        atom_energy = torch.einsum("ni,nij,nj->n", spins, di, spins)
        pair_graph = batch.batch[src]
        n_graphs = _batch_num_graphs(batch)
        energy = scatter_sum(pair_energy, pair_graph, dim_size=n_graphs)
        energy = energy + scatter_sum(atom_energy, batch.batch, dim_size=n_graphs)
        return {
            "energy": energy,
            "pair_index": torch.stack([src, dst], dim=0),
            "Jij": jij,
            "Di": di,
            "DMIij": dmi,
            "magnetic_moments": magnetic_moments,
        }


# [LEGACY COMPAT] Fixed-basis historical orbital alignment only.
class WavefunctionHamiltonianHead(torch.nn.Module):
    """Predict an auxiliary electronic Hamiltonian in one fixed aligned basis.

    The head maps graph-pooled scalar Response features to the K(K+1)/2 unique
    entries of a real-symmetric K x K matrix.  Expanding those entries with a
    fixed symmetric basis makes ``H_pred == H_pred.T`` exact, rather than asking
    the loss to learn Hermiticity statistically.

    Physical scope:
        * The output represents the finite orbital/Wannier subspace declared by
          the dataset, not a real-space many-electron wavefunction or a complete
          Kohn-Sham operator.
        * It is not ``TimeReversalSpinHamiltonian``: no spin J, Di, or DMI label
          is accepted as orbital supervision.
        * It is an auxiliary Response output.  WALoss gradients update this head
          and shared Response features, but this matrix is not added to the PES
          energy used for conservative forces and stress.
        * Graph-pooled scalar features are rotation invariant.  Consequently the
          target orbital basis must be canonical under global rotation.  A
          lab-frame p/d-orbital matrix requires upstream co-rotation/alignment or
          a future equivariant orbital head; arbitrary oriented matrices must not
          be fed to this scalar readout.

    The head predicts only H.  U_ref comes from training data and is used by the
    loss as a constant basis transform, which removes predicted-eigensolver
    backpropagation from the optimization graph.
    """

    def __init__(self, hidden: int, dimension: int):
        super().__init__()
        self.hidden = int(hidden)
        self.dimension = int(dimension)
        if self.hidden <= 0:
            raise ValueError("WavefunctionHamiltonianHead hidden size must be positive")
        if self.dimension <= 0:
            raise ValueError(
                "WALoss requires waloss_dim > 0 (the aligned orbital subspace size)"
            )
        packed_size = self.dimension * (self.dimension + 1) // 2
        self.readout = torch.nn.Sequential(
            torch.nn.Linear(self.hidden, self.hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden, packed_size),
        )
        # Pack one lower triangle, then mirror every off-diagonal coefficient.
        # This fixed linear expansion has no learned symmetry-breaking degree of
        # freedom and avoids averaging two independently predicted H_ij/H_ji.
        row, column = torch.tril_indices(self.dimension, self.dimension)
        basis = torch.zeros(
            (packed_size, self.dimension, self.dimension),
            dtype=torch.get_default_dtype(),
        )
        basis[torch.arange(packed_size), row, column] = 1.0
        off_diagonal = row != column
        basis[
            torch.arange(packed_size)[off_diagonal],
            column[off_diagonal],
            row[off_diagonal],
        ] = 1.0
        self.register_buffer("symmetric_basis", basis, persistent=False)

    def forward(
        self,
        scalar_features: torch.Tensor,
        batch_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        # WALoss labels are graph-level matrices.  Mean pooling removes the
        # trivial dependence on atom count while retaining the learned chemical
        # environment in the invariant scalar Response channels.
        pooled = scatter_mean(
            scalar_features,
            batch_index,
            dim_size=int(num_graphs),
        )
        packed = self.readout(pooled)
        basis = self.symmetric_basis.to(dtype=packed.dtype, device=packed.device)
        return torch.einsum("bp,pij->bij", packed, basis)


def _restore_whole_interactions(model):
    """Recover physics switches before reconstructing any missing sockets."""
    # A dataclass inherits defaults for attributes missing from a pickle.
    # Read the instance first, before replace() can materialize those defaults.
    fields = vars(model.cfg)
    qeq = getattr(model, "qeq", None)
    response = getattr(model, "polarization_solver", None)
    spin = getattr(model, "spin_layer", None)
    fields.setdefault("epc_sheet_dipoles", False)
    fields.setdefault("deq_permanent_interactions", getattr(response, "permanent_interactions", False))
    if response is not None:
        response.permanent_interactions = fields["deq_permanent_interactions"]
    hardness = float(model.cfg.qeq_hardness_min)
    fields.setdefault("qeq_molecular_hardness_min", hardness + getattr(qeq, "molecular_hardness_boost", 0.))
    if qeq is not None and not hasattr(qeq, "molecular_hardness_boost"):
        qeq.molecular_hardness_boost = max(0., float(model.cfg.qeq_molecular_hardness_min) - hardness)
    fields.setdefault("dmi_exchange_odd", getattr(spin, "exchange_odd", False))
    if spin is not None and not hasattr(spin, "bond_dmi"):
        if spin.enable_dmi and fields["dmi_exchange_odd"]:
            like = spin.polar_a.weight
            spin.bond_dmi = torch.nn.Parameter(like.new_zeros(spin.hidden), requires_grad=like.requires_grad)
        else:
            spin.bond_dmi = None
    model._restore_electrostatic_convention(fields.get("physics_revision", 1))


def _restore_whole_response_extensions(model):
    """Trusted whole-module loads bypass PyTorch's per-layer version hooks.

    Append the same zero directions as a pre-extension state dictionary.
    Do not reconstruct existing sockets, change spin conventions, draw
    new random features or reactivate a frozen response stage.
    """
    def extend(module, field, shape, like):
        if not hasattr(module, field):
            value = torch.nn.Parameter(like.new_zeros(shape), requires_grad=like.requires_grad)
            module.register_parameter(field, value)
    sockets = getattr(model, "socket_modules", {})
    if "band_hamiltonian" in sockets:
        b = sockets["band_hamiltonian"]
        if hasattr(b, "radial"):
            extend(b, "bond_shell", (_SHELL_DESCRIPTOR_SIZE**2, b.radial.shape[-1]), b.radial)
            if b.soc:
                extend(b, "spin_orbit_shell", (119, len(b.shells)), b.soc_shell)
    if "epc_socket" in sockets:
        a = sockets["epc_socket"]
        if hasattr(a, "onsite"):
            if not hasattr(a, "linear_work"):
                a.register_buffer("linear_work", torch.tensor(hasattr(a, "internal_stiffness"), device=a.onsite.device))
            a._linear_work = bool(a.linear_work.item())
            extend(a, "internal_stiffness", (a.onsite.shape[-1]+1, 7), a.onsite)
            extend(a, "shell_stiffness", (_ENVIRONMENT_WIDTH, 7), a.onsite)
    opt = getattr(model, "optical", None)
    if opt is None:
        return
    like = opt.prior.gap.weight
    h = opt.prior.gap.in_features
    extend(opt, "contact", (_ENVIRONMENT_WIDTH, h), like)
    extend(opt, "shg_contact", (_ENVIRONMENT_WIDTH, h), like)
    if not hasattr(opt, "shg_drive"):
        with torch.random.fork_rng(devices=[]):
            layer = torch.nn.Linear(h, opt.count, device="cpu").to(like)
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
        opt.shg_drive = layer.train(opt.training).requires_grad_(opt.shg_bank.head[-1].weight.requires_grad)
    if not hasattr(opt, "shg_permutation"):
        opt.register_buffer("shg_permutation", like.new_zeros((), dtype=torch.bool))
    opt.permuted_shg = bool(opt.shg_permutation.item())


def _refresh_harmonic_bases(model):
    """Rebuild fixed Cartesian STF bases in the destination precision.

    Widening rounded basis entries leaves an anisotropic projection error
    even in exact arithmetic. These buffers describe the representation,
    not learned coefficients. Recreate only nonpersistent bases, once per
    precision transition. Keep the inactive L=3 sentinel exactly zero.
    """
    built = {}
    for block in model.modules():
        orbitals = isinstance(block, (BandHamiltonianSocket, ElectronPhononSocket))
        names = ("basis", "basis3") if orbitals else ("st_basis", "st2_basis", "st3_basis")
        for name in names:
            if name not in block._non_persistent_buffers_set:
                continue
            old = block._buffers.get(name)
            if old is None or old.dtype not in (torch.float32, torch.float64) or old.is_meta:
                continue
            if orbitals and old.dtype != torch.float64:
                continue  # Orbital buffers use FP64 constants even in a fresh FP32 module.
            rank3 = name in ("st3_basis", "basis3")
            if rank3 and not getattr(block, "use_l3", True):
                continue
            key = (rank3, old.dtype)
            if key not in built:
                with torch.device("cpu"):
                    built[key] = (_build_st3_basis if rank3 else _build_st_basis)(old.dtype)
            basis = built[key]
            if basis.shape == old.shape:
                block._buffers[name] = basis.to(device=old.device, copy=True)
