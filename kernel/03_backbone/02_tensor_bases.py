
# ══════════════════════════════════════════════════════════════════════════
# SECTION: E3-miu-GNN core
# Core tensor bases, element encoders, and equivariant message-passing blocks.
# ══════════════════════════════════════════════════════════════════════════

def _build_st_basis(dtype: torch.dtype) -> torch.Tensor:
    """Build the real basis for symmetric-traceless rank-2 tensors.

    The returned matrix is the fixed projection basis used to map Cartesian
    vector products into the 5-component L=2 representation.
    """
    s2 = 1.0 / math.sqrt(2.0)
    s6 = 1.0 / math.sqrt(6.0)
    B = torch.zeros((5, 3, 3), dtype=dtype)
    B[0, 0, 0] = s2; B[0, 1, 1] = -s2
    B[1, 0, 0] = -s6; B[1, 1, 1] = -s6; B[1, 2, 2] = 2.0 * s6
    B[2, 0, 1] = s2; B[2, 1, 0] = s2
    B[3, 0, 2] = s2; B[3, 2, 0] = s2
    B[4, 1, 2] = s2; B[4, 2, 1] = s2
    return B


def _build_st3_basis(dtype: torch.dtype) -> torch.Tensor:
    """Build an orthonormal basis for rank-3 symmetric-traceless tensors.

    A deterministic Gram-Schmidt procedure is used so that every run produces
    the same 7 real basis tensors for the L=3 channel.

    Returns:
        Tensor of shape ``(7, 3, 3, 3)`` whose basis elements are fully
        symmetric, traceless, and mutually orthonormal.
    """
    # 10 symmetric monomials of degree 3: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
    cand: List[torch.Tensor] = []
    for a in range(3):
        for b in range(a, 3):
            for c in range(b, 3):
                T = torch.zeros((3, 3, 3), dtype=dtype)
                idx = (a, b, c)
                # Symmetrise over index permutations.
                perms = sorted({p for p in itertools.permutations(idx)})
                for p in perms:
                    T[p] = T[p] + 1.0
                T = T / float(len(perms))
                cand.append(T)

    def _proj_traceless(T: torch.Tensor) -> torch.Tensor:
        # For symmetric rank-3 tensors, the traceless projection is:
        #   ST(T) = T - (1/5) * (delta_ij t_k + delta_ik t_j + delta_jk t_i)
        # where t_k = sum_i T_{iik}.
        t = torch.einsum("iik->k", T)
        out = T.clone()
        for i in range(3):
            out[i, i, :] -= 0.2 * t
            out[i, :, i] -= 0.2 * t
            out[:, i, i] -= 0.2 * t
        return out

    vecs = [_proj_traceless(T).reshape(-1) for T in cand]
    basis_vecs: List[torch.Tensor] = []
    for v in vecs:
        for b in basis_vecs:
            v = v - torch.dot(v, b) * b
        n = torch.linalg.norm(v)
        if float(n) > 1e-6:
            basis_vecs.append(v / n)

    if len(basis_vecs) != 7:
        raise RuntimeError(f"ST3 basis construction failed: expected 7 vectors, got {len(basis_vecs)}")
    return torch.stack(basis_vecs, dim=0).reshape(7, 3, 3, 3)


# --------------------------------------------------------------------------
# Continuous chemical-space embedding helpers.
# Utilities for constructing periodic-table descriptors used by the optional
# learned element encoder.
# --------------------------------------------------------------------------

def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _valence_electron_count_from_group(group: Optional[int]) -> float:
    """Heuristic valence electron count from periodic-table IUPAC group (1..18)."""
    if group is None:
        return 0.0
    g = int(group)
    if g in (1, 2):
        return float(g)
    if 13 <= g <= 18:
        return float(g - 10)
    return float(g)


def _build_periodic_table_property_matrix(
    *,
    max_z: int,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Build a descriptor table for elements ``1..max_z``.

    The routine prefers pymatgen because its chemical metadata is richer, but
    falls back to ASE when pymatgen is unavailable.

    Features:
        0. group id
        1. period
        2. Pauling electronegativity
        3. atomic radius (Angstrom)
        4. first ionization energy (eV)
        5. electron affinity (eV)
        6. valence-electron proxy
        7. atomic mass (amu)
    """
    max_z = int(max(1, max_z))
    feat_names = [
        "group", "period", "en_pauling", "atomic_radius_A",
        "ionization_eV", "electron_affinity_eV", "valence_e_proxy", "atomic_mass_amu",
    ]
    props = np.full((max_z, len(feat_names)), np.nan, dtype=float)

    try:
        from pymatgen.core.periodic_table import Element as _PMGElement  # type: ignore
        import warnings

        def _getattr_safe(obj: Any, name: str) -> Any:
            try:
                return getattr(obj, name)
            except Exception:
                return None

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No Pauling electronegativity*", category=UserWarning)
            for z in range(1, max_z + 1):
                try:
                    el = _PMGElement.from_Z(z)
                except Exception:
                    continue
                group = _getattr_safe(el, "group")
                period = _getattr_safe(el, "row")
                en = _getattr_safe(el, "X")
                r = _getattr_safe(el, "atomic_radius")
                ie = _getattr_safe(el, "ionization_energy")
                ea = _getattr_safe(el, "electron_affinity")
                mass = _getattr_safe(el, "atomic_mass")
                props[z - 1, 0] = _safe_float(group, default=float("nan"))
                props[z - 1, 1] = _safe_float(period, default=float("nan"))
                props[z - 1, 2] = _safe_float(en, default=float("nan"))
                props[z - 1, 3] = _safe_float(r, default=float("nan"))
                props[z - 1, 4] = _safe_float(ie, default=float("nan"))
                props[z - 1, 5] = _safe_float(ea, default=float("nan"))
                try:
                    gi = None if group is None else int(group)
                except Exception:
                    gi = None
                props[z - 1, 6] = _valence_electron_count_from_group(gi)
                props[z - 1, 7] = _safe_float(mass, default=float("nan"))
        if log is not None:
            log(f"[{_now()}] PeriodicTableEmbedder: descriptors loaded via pymatgen (max_z={max_z}).")
    except Exception as e:
        if log is not None:
            log(f"[{_now()}] WARN: pymatgen unavailable ({type(e).__name__}: {e}); using ASE fallback for element descriptors.")
        try:
            from ase.data import atomic_masses as _ase_masses, covalent_radii as _ase_radii  # type: ignore
        except Exception:
            _ase_masses = None
            _ase_radii = None
        for z in range(1, max_z + 1):
            props[z - 1, 3] = float(_ase_radii[z]) if _ase_radii is not None and z < len(_ase_radii) else float("nan")
            props[z - 1, 7] = float(_ase_masses[z]) if _ase_masses is not None and z < len(_ase_masses) else float("nan")

    # Impute NaNs with column means.
    finite_count = np.sum(np.isfinite(props), axis=0)
    finite_sum = np.nansum(props, axis=0)
    col_mean = np.divide(
        finite_sum,
        finite_count,
        out=np.zeros_like(finite_sum),
        where=finite_count > 0,
    )
    inds = np.where(~np.isfinite(props))
    props[inds] = np.take(col_mean, inds[1])

    # Z-score normalization.
    mean = props.mean(axis=0, keepdims=True)
    std = props.std(axis=0, keepdims=True) + 1e-6
    props = (props - mean) / std

    return torch.tensor(props, dtype=torch.get_default_dtype()), feat_names


class PeriodicTableEmbedder(torch.nn.Module):
    """
    Physics-informed element embedding: Z -> V_phys(Z) -> MLP -> h0

    Reduces the "one-hot island" effect and improves transfer across chemically similar
    elements (same group/period) by encoding periodic-table physical descriptors
    (electronegativity, atomic radius, ionization energy, etc.) as a continuous input.

    Optionally applies alchemical augmentation during training to further improve
    chemical transferability.
    """

    def __init__(
        self,
        *,
        embedding_dim: int,
        max_z: int = 96,
        aug_prob: float = 0.0,
        aug_noise_std: float = 0.0,
        aug_mix_max: float = 0.0,
        log: Optional[Callable[[str], None]] = None,
    ):
        super().__init__()
        self.max_z = int(max(1, max_z))
        self.embedding_dim = int(embedding_dim)
        self.aug_prob = float(max(0.0, aug_prob))
        self.aug_noise_std = float(max(0.0, aug_noise_std))
        self.aug_mix_max = float(max(0.0, aug_mix_max))

        prop_matrix, feat_names = _build_periodic_table_property_matrix(max_z=self.max_z, log=log)
        self._feat_names = list(feat_names)
        self.register_buffer("prop_matrix", prop_matrix, persistent=True)

        n_feat = int(self.prop_matrix.shape[1])
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(n_feat, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, self.embedding_dim),
            torch.nn.LayerNorm(self.embedding_dim),
        )

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        z = atomic_numbers.to(dtype=torch.long)
        z = torch.clamp(z, 1, int(self.max_z))
        idx = z - 1
        phys = self.prop_matrix[idx]  # (n_nodes, n_feat)

        if self.training and self.aug_prob > 0.0:
            m = (torch.rand((phys.shape[0],), device=phys.device) < float(self.aug_prob)).view(-1, 1)
            if self.aug_mix_max > 0.0:
                idx2 = torch.randint(low=0, high=int(self.max_z), size=(phys.shape[0],), device=phys.device)
                phys2 = self.prop_matrix[idx2]
                lam = torch.rand((phys.shape[0], 1), device=phys.device) * float(min(1.0, self.aug_mix_max))
                phys = torch.where(m, (1.0 - lam) * phys + lam * phys2, phys)
            if self.aug_noise_std > 0.0:
                noise = float(self.aug_noise_std) * torch.randn_like(phys)
                phys = torch.where(m, phys + noise, phys)

        return self.encoder(phys.to(dtype=self.prop_matrix.dtype))
