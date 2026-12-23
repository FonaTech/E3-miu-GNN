

# ══════════════════════════════════════════════════════════════════════════
# SECTION: TorchScript Export
# TorchScript-friendly wrappers for exporting the ground-state model in a
# SevenNet-compatible format.
# ══════════════════════════════════════════════════════════════════════════

# SO(3) TorchScript core with multi-RBF support.
# ``@torch.jit.interface`` is avoided here because older PyTorch versions do
# not handle it reliably in class-body annotations.
# TorchScript loses Python's keyword-only boundary on reload. Bind the tensor
# signature with the optional transfer last, leaving the eager API unchanged.
class _PortableBlock(FastEquivariantBlock):
    forward = FastEquivariantBlock._messages


class _PortableBlockO3(FastEquivariantBlockO3):
    forward = FastEquivariantBlockO3._messages


class _FastEquivariantCoreTS(torch.nn.Module):
    def __init__(self, num_elements: int, hidden: int, num_layers: int, rbf_dim: int,
                 r_max: float, rbf_type: str, smooth_neighbors: bool, cutoff_c2: bool = False):
        super().__init__()
        self.num_elements = int(num_elements)
        self.hidden = int(hidden)
        self.r_max = float(r_max)
        self.embed = torch.nn.Linear(self.num_elements, self.hidden, bias=False)
        _rdim = int(rbf_dim); _rmax = float(r_max)
        self.rbf_gaussian   = GaussianRBF(_rdim, _rmax)
        self.rbf_bessel     = BesselRBF(_rdim, _rmax)
        self.rbf_trainable  = TrainableGaussianRBF(_rdim, _rmax)
        if rbf_type == "bessel":
            self.rbf_mode = 1
        elif rbf_type == "trainable_gaussian":
            self.rbf_mode = 2
        else:
            self.rbf_mode = 0
        self.cutoff = (PolynomialCutoff if cutoff_c2 else CosineCutoff)(self.r_max)
        self.layers = torch.nn.ModuleList(
            [_PortableBlock(self.hidden, int(rbf_dim), smooth_neighbors=smooth_neighbors) for _ in range(int(num_layers))]
        )

    def _rbf(self, r: torch.Tensor) -> torch.Tensor:
        if self.rbf_mode == 1:
            return self.rbf_bessel(r)
        elif self.rbf_mode == 2:
            return self.rbf_trainable(r)
        return self.rbf_gaussian(r)

    def forward(self, *, positions: torch.Tensor, edge_index: torch.Tensor,
                shifts: torch.Tensor, atom_types: torch.Tensor) -> torch.Tensor:
        src = edge_index[0]; dst = edge_index[1]
        edge_vec = positions[dst] + shifts - positions[src]
        r = _torch_bond_norm(edge_vec).clamp(min=1e-12)
        rbf = self._rbf(r); cutoff = self.cutoff(r)
        w = self.embed.weight.transpose(0, 1)
        s = torch.nn.functional.embedding(atom_types.view(-1).to(torch.long), w)
        n = int(positions.shape[0])
        v = torch.zeros((n, self.hidden, 3), dtype=positions.dtype, device=positions.device)
        t = torch.zeros((n, self.hidden, 5), dtype=positions.dtype, device=positions.device)
        for layer in self.layers:
            s, v, t = layer(s=s, v=v, t=t, edge_index=edge_index, edge_vec=edge_vec,
                            r=r, rbf=rbf, cutoff=cutoff, num_nodes=n)
        return s


# E(3)-equivariant TorchScript core with separate parities and multi-RBF support.
class _FastEquivariantCoreO3TS(torch.nn.Module):
    def __init__(self, num_elements: int, hidden: int, num_layers: int, rbf_dim: int,
                 r_max: float, use_l3: bool, rbf_type: str,
                 type_zs: Sequence[int], enable_continuous_chem: bool,
                 chem_max_z: int, enable_film: bool, smooth_neighbors: bool, cutoff_c2: bool = False):
        super().__init__()
        self.num_elements = int(num_elements)
        self.hidden = int(hidden)
        self.r_max = float(r_max)
        self.use_l3 = bool(use_l3)
        self.enable_continuous_chem = bool(enable_continuous_chem)
        self.enable_film = bool(enable_film)
        self.embed = torch.nn.Linear(self.num_elements, self.hidden, bias=False)
        self.register_buffer(
            "type_zs",
            torch.tensor([int(z) for z in type_zs], dtype=torch.long),
            persistent=False,
        )
        _rdim = int(rbf_dim); _rmax = float(r_max)
        self.rbf_gaussian   = GaussianRBF(_rdim, _rmax)
        self.rbf_bessel     = BesselRBF(_rdim, _rmax)
        self.rbf_trainable  = TrainableGaussianRBF(_rdim, _rmax)
        self.element_encoder = PeriodicTableEmbedder(
            embedding_dim=self.hidden,
            max_z=int(chem_max_z),
            aug_prob=0.0,
            aug_noise_std=0.0,
            aug_mix_max=0.0,
        )
        if rbf_type == "bessel":
            self.rbf_mode = 1
        elif rbf_type == "trainable_gaussian":
            self.rbf_mode = 2
        else:
            self.rbf_mode = 0
        self.cutoff = (PolynomialCutoff if cutoff_c2 else CosineCutoff)(self.r_max)
        self.layers = torch.nn.ModuleList(
            [_PortableBlockO3(self.hidden, int(rbf_dim), use_l3=self.use_l3,
                                     smooth_neighbors=smooth_neighbors)
             for _ in range(int(num_layers))]
        )
        # Retain FiLM parameters for state-dict compatibility. The portable
        # TorchScript forward is ground-only and deliberately does not use them.
        self.film_layers = torch.nn.ModuleList(
            [torch.nn.Linear(4, 3 * self.hidden) for _ in range(int(num_layers))]
        )

    def _rbf(self, r: torch.Tensor) -> torch.Tensor:
        if self.rbf_mode == 1:
            return self.rbf_bessel(r)
        elif self.rbf_mode == 2:
            return self.rbf_trainable(r)
        return self.rbf_gaussian(r)

    def forward(self, *, positions: torch.Tensor, edge_index: torch.Tensor,
                shifts: torch.Tensor, atom_types: torch.Tensor) -> torch.Tensor:
        src = edge_index[0]; dst = edge_index[1]
        edge_vec = positions[dst] + shifts - positions[src]
        r = _torch_bond_norm(edge_vec).clamp(min=1e-12)
        rbf = self._rbf(r); cutoff = self.cutoff(r)
        atom_types = atom_types.view(-1).to(torch.long)
        if self.enable_continuous_chem:
            idx = torch.clamp(atom_types, 0, self.type_zs.numel() - 1)
            s = self.element_encoder(self.type_zs[idx])
        else:
            w = self.embed.weight.transpose(0, 1)
            s = torch.nn.functional.embedding(atom_types, w)
        n = int(positions.shape[0])
        v  = torch.zeros((n, self.hidden, 3), dtype=positions.dtype, device=positions.device)
        a  = torch.zeros((n, self.hidden, 3), dtype=positions.dtype, device=positions.device)
        t2 = torch.zeros((n, self.hidden, 5), dtype=positions.dtype, device=positions.device)
        t3 = torch.zeros((n, self.hidden, 7), dtype=positions.dtype, device=positions.device)
        for layer in self.layers:
            # The portable export is explicitly ground-only, so FiLM is not
            # evaluated even when its parameters are present in the checkpoint.
            s, v, a, t2, t3 = layer(s=s, v=v, a=a, t2=t2, t3=t3, edge_index=edge_index,
                                     edge_vec=edge_vec, r=r, rbf=rbf, cutoff=cutoff, num_nodes=n)
        return s


# SO(3) ground-model wrapper used during SevenNet export.
class _E3MUGroundModelSO3TS(torch.nn.Module):
    def __init__(self, num_elements: int, atomic_energies_1d: Any, cfg: ModelConfig):
        super().__init__()
        self.inversion_average = False
        self.core = _FastEquivariantCoreTS(
            num_elements=int(num_elements), hidden=int(cfg.num_channels),
            num_layers=int(cfg.num_interactions), rbf_dim=int(cfg.num_radial_basis),
            r_max=float(cfg.r_max), rbf_type=str(getattr(cfg, "rbf_type", "gaussian")),
            smooth_neighbors=cfg.physics_revision >= 2, cutoff_c2=cfg.cutoff_c2,
        )
        self.energy_head = torch.nn.Sequential(
            torch.nn.Linear(int(cfg.num_channels), int(cfg.num_channels)),
            torch.nn.SiLU(),
            torch.nn.Linear(int(cfg.num_channels), 1),
        )
        self.register_buffer(
            "atomic_energies",
            torch.tensor(np.asarray(atomic_energies_1d, dtype=float).reshape(-1),
                         dtype=torch.get_default_dtype()),
        )

        self.core_radius = float(cfg.r_max)
        self.moment_cutoff = float(getattr(cfg, "pes_moment_cutoff", None) or 0.)
        self.register_parameter("moment_coefficients", torch.nn.Parameter(
            torch.zeros(num_elements, _MOMENT_COUNT)) if self.moment_cutoff else None)

    def forward(self, *, positions: torch.Tensor, edge_index: torch.Tensor,
                shifts: torch.Tensor, atom_types: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.moment_coefficients
        correction = positions[:, 0]*0.
        if weights is not None:
            src, dst = edge_index[0], edge_index[1]
            vec = positions[dst]+shifts-positions[src]
            keep = (src != dst) | (shifts != 0.).any(1)
            moments = _moment_torch(vec[keep], src[keep], positions.size(0), self.moment_cutoff)
            correction = (moments*weights[atom_types.reshape(-1).long()]).sum(1)
            if self.core_radius < self.moment_cutoff:
                core_edges = (vec*vec).sum(1) < self.core_radius**2
                edge_index, shifts = edge_index[:, core_edges], shifts[core_edges]
        s = self.core(positions=positions, edge_index=edge_index, shifts=shifts, atom_types=atom_types)
        e_atom = self.energy_head(s).squeeze(-1)+correction
        e_atom = e_atom + self.atomic_energies[atom_types.view(-1).to(torch.long)]
        return torch.sum(e_atom), e_atom


# Preserve the legacy class name for backward compatibility.
_E3MUGroundModelTS = _E3MUGroundModelSO3TS


# E(3)-equivariant ground-model wrapper used during SevenNet export.
class _E3MUGroundModelO3TS(torch.nn.Module):
    def __init__(self, num_elements: int, atomic_energies_1d: Any, cfg: ModelConfig):
        super().__init__()
        self.core = _FastEquivariantCoreO3TS(
            num_elements=int(num_elements), hidden=int(cfg.num_channels),
            num_layers=int(cfg.num_interactions), rbf_dim=int(cfg.num_radial_basis),
            r_max=float(cfg.r_max),
            use_l3=bool(getattr(cfg, "e3mu_use_l3", False)),
            rbf_type=str(getattr(cfg, "rbf_type", "gaussian")),
            type_zs=list(range(1, int(num_elements) + 1)),
            enable_continuous_chem=bool(getattr(cfg, "enable_continuous_chem", False)),
            chem_max_z=int(getattr(cfg, "chem_max_z", 96)),
            enable_film=bool(getattr(cfg, "enable_film", False)),
            smooth_neighbors=cfg.physics_revision >= 2, cutoff_c2=cfg.cutoff_c2,
        )
        self.energy_head = torch.nn.Sequential(
            torch.nn.Linear(int(cfg.num_channels), int(cfg.num_channels)),
            torch.nn.SiLU(),
            torch.nn.Linear(int(cfg.num_channels), 1),
        )
        self.register_buffer(
            "atomic_energies",
            torch.tensor(np.asarray(atomic_energies_1d, dtype=float).reshape(-1),
                         dtype=torch.get_default_dtype()),
        )

        self.core_radius = float(cfg.r_max)
        self.moment_cutoff = float(getattr(cfg, "pes_moment_cutoff", None) or 0.)
        self.register_parameter("moment_coefficients", torch.nn.Parameter(
            torch.zeros(num_elements, _MOMENT_COUNT)) if self.moment_cutoff else None)

    def forward(self, *, positions: torch.Tensor, edge_index: torch.Tensor,
                shifts: torch.Tensor, atom_types: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.moment_coefficients
        correction = positions[:, 0]*0.
        if weights is not None:
            src, dst = edge_index[0], edge_index[1]
            vec = positions[dst]+shifts-positions[src]
            keep = (src != dst) | (shifts != 0.).any(1)
            moments = _moment_torch(vec[keep], src[keep], positions.size(0), self.moment_cutoff)
            correction = (moments*weights[atom_types.reshape(-1).long()]).sum(1)
            if self.core_radius < self.moment_cutoff:
                core_edges = (vec*vec).sum(1) < self.core_radius**2
                edge_index, shifts = edge_index[:, core_edges], shifts[core_edges]
        s = self.core(positions=positions, edge_index=edge_index, shifts=shifts, atom_types=atom_types)
        e_atom = self.energy_head(s).squeeze(-1)+correction
        e_atom = e_atom + self.atomic_energies[atom_types.view(-1).to(torch.long)]
        return torch.sum(e_atom), e_atom


# Thin wrappers matching the SevenNet inference contract.
class E3MUAsSevenNetTorchScriptModel(torch.nn.Module):
    """SevenNet-compatible wrapper for SO(3) ground model."""
    def __init__(self, ground: _E3MUGroundModelSO3TS):
        super().__init__()
        self.ground = ground

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos = data["pos"]
        if not pos.requires_grad:
            pos = pos.clone().requires_grad_(True)
        edge_index = data["edge_index"].to(torch.long)
        shift = data["pbc_shift"].to(dtype=pos.dtype)
        cell = data["cell_lattice_vectors"].to(dtype=pos.dtype)
        if cell.ndim == 3:
            cell = cell[0]
        shifts_cart = torch.matmul(shift, cell)
        atom_types = data["x"].view(-1).to(torch.long)
        e_total, e_atom = self.ground(positions=pos, edge_index=edge_index,
                                       shifts=shifts_cart, atom_types=atom_types)
        grad_opt = torch.autograd.grad([e_total], [pos], create_graph=False, allow_unused=True)[0]
        if grad_opt is None:
            grad = torch.zeros_like(pos)
        else:
            grad = grad_opt
        return {
            "inferred_total_energy": e_total,
            "atomic_energy": e_atom,
            "inferred_force": -grad,
            "inferred_stress": torch.zeros(6, dtype=pos.dtype, device=pos.device),
            "edge_index": edge_index,
            "num_atoms": data["num_atoms"],
        }


class E3MUAsSevenNetTorchScriptModelO3(torch.nn.Module):
    """SevenNet-compatible wrapper for the E(3)-equivariant ground model."""
    def __init__(self, ground: _E3MUGroundModelO3TS):
        super().__init__()
        self.ground = ground

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos = data["pos"]
        if not pos.requires_grad:
            pos = pos.clone().requires_grad_(True)
        edge_index = data["edge_index"].to(torch.long)
        shift = data["pbc_shift"].to(dtype=pos.dtype)
        cell = data["cell_lattice_vectors"].to(dtype=pos.dtype)
        if cell.ndim == 3:
            cell = cell[0]
        shifts_cart = torch.matmul(shift, cell)
        atom_types = data["x"].view(-1).to(torch.long)
        e_total, e_atom = self.ground(positions=pos, edge_index=edge_index,
                                       shifts=shifts_cart, atom_types=atom_types)
        grad_opt = torch.autograd.grad([e_total], [pos], create_graph=False, allow_unused=True)[0]
        if grad_opt is None:
            grad = torch.zeros_like(pos)
        else:
            grad = grad_opt
        return {
            "inferred_total_energy": e_total,
            "atomic_energy": e_atom,
            "inferred_force": -grad,
            "inferred_stress": torch.zeros(6, dtype=pos.dtype, device=pos.device),
            "edge_index": edge_index,
            "num_atoms": data["num_atoms"],
        }


def export_sevennet_torchscript(ckpt_path: str, log: Callable, *, output: Optional[str] = None) -> None:
    """Export the ground-state short-range potential of a checkpoint to a SevenNet-compatible TorchScript file."""
    def _remap_rbf_state_dict(sd: Dict[str, Any], rbf_type: str) -> Dict[str, Any]:
        target = (
            "rbf_bessel" if rbf_type == "bessel"
            else "rbf_trainable" if rbf_type == "trainable_gaussian"
            else "rbf_gaussian"
        )
        return {
            (k.replace("core.rbf.", f"core.{target}.", 1) if k.startswith("core.rbf.") else k): v
            for k, v in sd.items()
        }

    def _load_export_state_dict(ground: torch.nn.Module, sd: Dict[str, Any], cfg_obj: ModelConfig) -> None:
        mapped = _remap_rbf_state_dict(sd, str(getattr(cfg_obj, "rbf_type", "gaussian")))
        incompat = ground.load_state_dict(mapped, strict=False)

        active_rbf = (
            "rbf_bessel" if getattr(cfg_obj, "rbf_type", "gaussian") == "bessel"
            else "rbf_trainable" if getattr(cfg_obj, "rbf_type", "gaussian") == "trainable_gaussian"
            else "rbf_gaussian"
        )
        inactive_rbf_prefixes = [
            f"core.{name}."
            for name in ("rbf_gaussian", "rbf_bessel", "rbf_trainable")
            if name != active_rbf
        ]
        allowed_missing_prefixes = list(inactive_rbf_prefixes)
        if not bool(getattr(cfg_obj, "enable_continuous_chem", False)):
            allowed_missing_prefixes.append("core.element_encoder.")
        if not bool(getattr(cfg_obj, "enable_film", False)):
            allowed_missing_prefixes.append("core.film_layers.")

        remaining_missing = [
            k for k in incompat.missing_keys
            if not any(k.startswith(prefix) for prefix in allowed_missing_prefixes)
        ]
        remaining_unexpected = list(incompat.unexpected_keys)
        if remaining_missing or remaining_unexpected:
            raise RuntimeError(
                "Error(s) in loading export state_dict:\n"
                f"  Missing keys: {remaining_missing}\n"
                f"  Unexpected keys: {remaining_unexpected}"
            )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_values = {k: v for k, v in ckpt["model_config"].items()
                  if k in ModelConfig.__dataclass_fields__}
    cfg_values.setdefault("d4_periodic_mode", "legacy")
    cfg_values.setdefault("physics_revision", 1)
    cfg_values.setdefault("periodic_charge_displacement", True)
    cfg_values.setdefault("periodic_charge_flow", False)
    cfg_values.setdefault("qeq_gaussian_pme", False)
    cfg_values.setdefault("qeq_gaussian_molecular", False)
    cfg_values.setdefault("qeq_molecular_hardness_min", cfg_values.get("qeq_hardness_min", .25))
    cfg_values.setdefault("film_zero_field", False)
    cfg_values.setdefault("cutoff_c2", False)
    cfg_values.setdefault("dmi_exchange_odd", False)
    cfg_values.setdefault("scp_tensor", False)
    cfg_values.setdefault("deq_permanent_interactions", False)
    cfg_values.setdefault("epc_sheet_dipoles", False)
    cfg = ModelConfig(**cfg_values)
    zs: List[int] = list(ckpt["z_table_zs"])
    ae = np.asarray(ckpt["atomic_energies"], dtype=float).reshape(-1)
    symbols = [ASE_CHEMICAL_SYMBOLS[z] for z in zs]

    use_o3 = bool(getattr(cfg, "e3mu_use_parity", False) or getattr(cfg, "e3mu_use_l3", False))

    source = Path(ckpt_path).expanduser().resolve()
    target = (source.with_name(f"{source.stem}_compat_sevennet.pt") if output is None
              else Path(output).expanduser().resolve())
    if target == source or (target.exists() and target.samefile(source)):
        raise ValueError("A SevenNet export requires a path distinct from its source checkpoint.")
    target.parent.mkdir(parents=True, exist_ok=True)
    out_path = str(target)
    extra = {
        "chemical_symbols_to_index": " ".join(symbols).encode("utf-8"),
        "cutoff": str(max(float(cfg.r_max), float(cfg.pes_moment_cutoff or 0.))).encode("utf-8"),
        "num_species": str(len(symbols)).encode("utf-8"),
    }

    if not use_o3:
        # The classic training core uses a fixed Gaussian radial basis.
        cfg.rbf_type = "gaussian"
    # Saving is usually requested after the training precision scope has ended.
    # Use the actual weights, including an FP32 model saved with an FP64 request.
    state = ckpt["ground_state_dict"]
    dtype = state["energy_head.0.weight"].dtype
    ground_type = _E3MUGroundModelO3TS if use_o3 else _E3MUGroundModelSO3TS
    adapter = E3MUAsSevenNetTorchScriptModelO3 if use_o3 else E3MUAsSevenNetTorchScriptModel
    with torch.random.fork_rng(devices=[]), _temporary_default_dtype(dtype):
        ground = ground_type(num_elements=len(zs), atomic_energies_1d=ae, cfg=cfg)
        if use_o3:
            ground.core.type_zs.copy_(torch.tensor(zs, dtype=torch.long))
        _load_export_state_dict(ground, state, cfg)
        scripted = torch.jit.script(adapter(ground.eval()).eval())
    # A script that ran in the current process can still fail to deserialize.
    # Validate the actual artifact before replacing any previous export.
    with tempfile.TemporaryDirectory(dir=Path(out_path).parent) as d:
        candidate = str(Path(d)/Path(out_path).name)
        torch.jit.save(scripted, candidate, _extra_files=extra)
        torch.jit.load(candidate, map_location="cpu")
        os.replace(candidate, out_path)
    arch = "O3" if use_o3 else "SO3"
    rbf = str(getattr(cfg, "rbf_type", "gaussian"))
    log(f"[{_now()}] Exported SevenNet TS ({arch}, rbf={rbf}): {out_path}")
