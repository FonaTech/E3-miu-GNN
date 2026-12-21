

# [LEGACY COMPAT] Pre-parity checkpoints and their matching export ABI.
class FastEquivariantCore(torch.nn.Module):
    """Baseline SO(3) equivariant core with scalar, vector, and L=2 channels."""

    def __init__(self, *, num_elements, hidden, num_layers, rbf_dim, r_max,
                 smooth_neighbors=True, cutoff_c2=True):
        super().__init__()
        self.num_elements = int(num_elements)
        self.hidden = int(hidden)
        self.r_max = float(r_max)
        self.embed = torch.nn.Linear(self.num_elements, self.hidden, bias=False)
        self.rbf = GaussianRBF(rbf_dim, self.r_max)
        self.cutoff = (PolynomialCutoff if cutoff_c2 else CosineCutoff)(self.r_max)
        self.smooth_neighbors = smooth_neighbors
        self.layers = torch.nn.ModuleList([
            FastEquivariantBlock(self.hidden, rbf_dim, smooth_neighbors=smooth_neighbors)
            for _ in range(int(num_layers))
        ])

    def forward(self, batch):
        pos = batch.positions
        edge_index = batch.edge_index
        shifts = getattr(batch, "shifts", None)
        if shifts is None:
            shifts = torch.zeros((edge_index.shape[1], 3), dtype=pos.dtype, device=pos.device)
        src, dst = edge_index[0], edge_index[1]
        edge_vec = pos[dst] + shifts - pos[src]
        r = _torch_bond_norm(edge_vec).clamp(min=1e-12)
        rbf = self.rbf(r)
        cutoff = self.cutoff(r)

        if hasattr(batch, "atom_types"):
            atom_types = batch.atom_types.view(-1).to(dtype=torch.long, device=pos.device)
            w = self.embed.weight.transpose(0, 1)  # (n_el,H)
            s = torch.nn.functional.embedding(atom_types, w)
        elif hasattr(batch, "node_attrs"):
            s = self.embed(batch.node_attrs.to(device=pos.device, dtype=pos.dtype))
        else:
            raise ValueError("FastEquivariantCore requires atom_types or node_attrs")

        v = torch.zeros((pos.shape[0], self.hidden, 3), dtype=pos.dtype, device=pos.device)
        t = torch.zeros((pos.shape[0], self.hidden, 5), dtype=pos.dtype, device=pos.device)
        for layer in self.layers:
            s, v, t = layer(s=s, v=v, t=t, edge_index=edge_index, edge_vec=edge_vec, r=r, rbf=rbf,
                            cutoff=cutoff, num_nodes=int(pos.shape[0]), bloch_transfer=getattr(batch, "_bloch_transfer", None))
        return s, v, t, edge_vec, r, cutoff

    def forward_state(self, batch: Any,
                      edge_readout: Optional["EquivariantEdgeReadout"] = None) -> "BackboneState":
        """Run the SO(3) backbone once and expose node and edge channels."""
        return build_backbone_state(self, batch, edge_readout)


class FastEquivariantCoreO3(torch.nn.Module):
    """Default E(3)-equivariant core built from ``FastEquivariantBlockO3``.

    Output tuple:
        ``(s, v, a, t2, t3, edge_vec, r, cutoff)``

    This module is a drop-in replacement for ``FastEquivariantCore`` whenever
    parity separation or L=3 channels are enabled in ``ModelConfig``.
    """

    def __init__(
        self,
        *,
        num_elements: int,
        type_zs: Optional[Sequence[int]] = None,
        cfg: Optional["ModelConfig"] = None,
        hidden: int,
        num_layers: int,
        rbf_dim: int,
        r_max: float,
    ):
        super().__init__()
        self.num_elements = int(num_elements)
        self.hidden = int(hidden)
        self.r_max = float(r_max)
        self.cfg = cfg if cfg is not None else ModelConfig()

        self.use_l3 = bool(getattr(self.cfg, "e3mu_use_l3", False))
        self.smooth_neighbors = self.cfg.physics_revision >= 2

        # Fallback one-hot embedding used when periodic-table features are disabled.
        self.embed = torch.nn.Linear(self.num_elements, self.hidden, bias=False)
        if type_zs is None:
            type_zs = list(range(1, int(self.num_elements) + 1))
        self.register_buffer(
            "type_zs",
            torch.tensor([int(z) for z in type_zs], dtype=torch.long),
            persistent=False,
        )

        self.rbf = _make_e3mu_rbf(self.cfg, rbf_dim, self.r_max)
        self.cutoff = (PolynomialCutoff if self.cfg.cutoff_c2 else CosineCutoff)(self.r_max)
        self.layers = torch.nn.ModuleList(
            [FastEquivariantBlockO3(self.hidden, rbf_dim, use_l3=self.use_l3,
                                     smooth_neighbors=self.smooth_neighbors)
             for _ in range(int(num_layers))]
        )
        self.enable_film = bool(getattr(self.cfg, "enable_film", False))
        self.film_layers = torch.nn.ModuleList(
            [torch.nn.Linear(4, 3 * self.hidden) for _ in range(int(num_layers))]
            if self.enable_film else []
        )

        # Optional periodic-table descriptor encoder.
        self.element_encoder: Optional[PeriodicTableEmbedder] = None
        if bool(getattr(self.cfg, "enable_continuous_chem", False)):
            try:
                self.element_encoder = PeriodicTableEmbedder(
                    embedding_dim=self.hidden,
                    max_z=int(getattr(self.cfg, "chem_max_z", 96)),
                    aug_prob=float(getattr(self.cfg, "chem_aug_prob", 0.0)),
                    aug_noise_std=float(getattr(self.cfg, "chem_aug_noise_std", 0.0)),
                    aug_mix_max=float(getattr(self.cfg, "chem_aug_mix_max", 0.0)),
                )
            except Exception:
                self.element_encoder = None

    def forward(self, batch: Any) -> Tuple[torch.Tensor, ...]:
        pos = batch.positions
        edge_index = batch.edge_index
        shifts = getattr(batch, "shifts", None)
        if shifts is None:
            shifts = torch.zeros((edge_index.shape[1], 3), dtype=pos.dtype, device=pos.device)
        src = edge_index[0]
        dst = edge_index[1]
        edge_vec = pos[dst] + shifts - pos[src]
        r = _torch_bond_norm(edge_vec).clamp(min=1e-12)
        rbf = self.rbf(r)
        cutoff = self.cutoff(r)

        # Initial scalar embedding from either element descriptors or one-hot types.
        if self.element_encoder is not None:
            # Resolve atomic numbers from various batch layouts.
            if hasattr(batch, "atomic_numbers"):
                z = getattr(batch, "atomic_numbers").view(-1).to(device=pos.device, dtype=torch.long)
            elif hasattr(batch, "z"):
                z = getattr(batch, "z").view(-1).to(device=pos.device, dtype=torch.long)
            elif hasattr(batch, "atom_types"):
                atom_types = batch.atom_types.view(-1).to(device=pos.device, dtype=torch.long)
                z = self.type_zs.to(device=pos.device)[torch.clamp(atom_types, 0, self.type_zs.numel() - 1)]
            else:
                idx = torch.argmax(batch.node_attrs, dim=-1).to(device=pos.device, dtype=torch.long)
                z = self.type_zs.to(device=pos.device)[torch.clamp(idx, 0, self.type_zs.numel() - 1)]
            s = self.element_encoder(z)
        else:
            if hasattr(batch, "atom_types"):
                atom_types = batch.atom_types.view(-1).to(dtype=torch.long, device=pos.device)
                w = self.embed.weight.transpose(0, 1)
                s = torch.nn.functional.embedding(atom_types, w)
            elif hasattr(batch, "node_attrs"):
                s = self.embed(batch.node_attrs.to(device=pos.device, dtype=pos.dtype))
            else:
                raise ValueError("FastEquivariantCoreO3 requires atom_types, node_attrs, or atomic_numbers")

        n = int(pos.shape[0])
        v = torch.zeros((n, self.hidden, 3), dtype=pos.dtype, device=pos.device)   # polar
        a = torch.zeros((n, self.hidden, 3), dtype=pos.dtype, device=pos.device)   # axial
        t2 = torch.zeros((n, self.hidden, 5), dtype=pos.dtype, device=pos.device)
        t3 = torch.zeros((n, self.hidden, 7), dtype=pos.dtype, device=pos.device)

        film_condition = getattr(batch, "film_condition", None)
        film_activity = getattr(batch, "film_activity", None)
        if film_condition is not None:
            film_condition = film_condition.to(device=pos.device, dtype=pos.dtype)
            if film_condition.ndim != 2 or film_condition.shape != (n, 4):
                raise ValueError(
                    f"film_condition must have shape ({n}, 4), got {tuple(film_condition.shape)}"
                )
        if film_activity is not None:
            film_activity = film_activity.to(
                device=pos.device, dtype=pos.dtype
            ).reshape(-1, 1)
            if film_activity.shape != (n, 1):
                raise ValueError(
                    f"film_activity must have shape ({n}, 1), got "
                    f"{tuple(film_activity.shape)}"
                )

        for layer_idx, layer in enumerate(self.layers):
            if self.enable_film and film_condition is not None:
                film_values = self.film_layers[layer_idx](film_condition)
                if film_activity is not None:
                    film_values = film_values * film_activity
                gamma_s, beta_s, gamma_tensor = torch.chunk(
                    film_values, 3, dim=-1
                )
                gamma_s = 0.25 * torch.tanh(gamma_s)
                beta_s = _smooth_scalar_bound(beta_s, max_abs=5.0)
                gamma_tensor = 0.25 * torch.tanh(gamma_tensor)
                s = s * (1.0 + gamma_s) + beta_s
                gate = (1.0 + gamma_tensor).unsqueeze(-1)
                v = v * gate
                a = a * gate
                t2 = t2 * gate
                t3 = t3 * gate
            s, v, a, t2, t3 = layer(
                s=s, v=v, a=a, t2=t2, t3=t3,
                edge_index=edge_index, edge_vec=edge_vec, r=r, rbf=rbf,
                cutoff=cutoff, num_nodes=n, bloch_transfer=getattr(batch, "_bloch_transfer", None),
            )

        return s, v, a, t2, t3, edge_vec, r, cutoff

    def forward_state(self, batch: Any,
                      edge_readout: Optional["EquivariantEdgeReadout"] = None) -> "BackboneState":
        """Run the native backbone once and expose node and edge channels."""
        return build_backbone_state(self, batch, edge_readout)
