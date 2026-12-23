

_FORCE_KINDS = ("unknown", "equilibrium", "displacement", "strain", "thermal", "non_equilibrium")
_FORCE_QUIET_EV_A = .01
_FORCE_LARGE_EV_A = .5


def _force_stratum(kind, maximum, rank=0):
    """The force bin is observational. Never infer displacement provenance from a force."""
    name = _configuration_kind(kind)
    code = _FORCE_KINDS.index(name) if name in _FORCE_KINDS else 0
    return (1 + 3 * (code + len(_FORCE_KINDS) * int(rank))
            + int(maximum > _FORCE_QUIET_EV_A) + int(maximum >= _FORCE_LARGE_EV_A))


def _stream_force_strata(plan, rows):
    """Selected train records only. Do not build graphs or cache atomic force arrays."""
    rows = np.asarray(rows, dtype=np.int64)
    observed = plan.label_masks.get("forces")
    if observed is None or not np.any(observed[rows]):
        return None
    kinds = plan.metadata_values.get("configuration_type") or plan.metadata_values.get("config_type")
    codes = np.zeros(len(rows), dtype=np.uint8)
    slots = np.flatnonzero(observed[rows])
    slots = slots[np.argsort(rows[slots], kind="stable")]
    ptr = plan.atom_ptr
    with h5py.File(plan.path, "r") as h:
        forces = h["labels/forces"]
        ranks = np.asarray(h["structures/pbc"], dtype=bool).reshape(-1, 3).sum(1, dtype=np.uint8)
        for start in range(0, slots.size, 2048):
            part = slots[start:start + 2048]
            for run in np.split(part, np.flatnonzero(np.diff(rows[part]) != 1) + 1):
                ids = rows[run]
                left = int(ptr[ids[0]])
                # Never read through held-out gaps between runs.
                values = np.asarray(forces[left:int(ptr[ids[-1]+1])], dtype=np.float64)
                norms = np.linalg.norm(values, axis=-1)
                maxima = np.maximum.reduceat(norms, ptr[ids] - left)
                for pos, row, maximum in zip(run, ids, maxima):
                    if np.isfinite(maximum):
                        codes[pos] = _force_stratum(kinds[row] if kinds else None, maximum, ranks[row])
    return codes


def _stratified_force_weights(batch, target, weight):
    """Balance observed structures and soften rare-stratum imbalance, train only.

    Preserve explicit atom/graph confidence weights. Bin by invariant force
    norm within each periodic rank, without giving outliers unbounded leverage.
    """
    graph = batch.batch
    n = _batch_num_graphs(batch)
    active = weight > 0
    count = scatter_sum(active.to(weight.dtype), graph, dim_size=n)
    maxima = weight.new_zeros(n)
    maxima.scatter_reduce_(0, graph, torch.where(active, target.detach().norm(dim=-1), 0.),
                           reduce="amax", include_self=True)
    kinds = getattr(batch, "configuration_type", None) or ["unknown"] * n
    ranks = batch.pbc.reshape(n, 3).sum(1).long()
    labels = torch.tensor([_force_stratum(k, 0.) for k in kinds], device=graph.device, dtype=torch.long)
    labels = labels + (maxima > _FORCE_QUIET_EV_A).long() + (maxima >= _FORCE_LARGE_EV_A).long()
    labels = labels + (3 * len(_FORCE_KINDS)) * ranks
    sizes = scatter_sum((count > 0).to(weight.dtype), labels, dim_size=1 + 12 * len(_FORCE_KINDS))
    boost = (sizes.max() / sizes[labels].clamp_min(1.)).sqrt().clamp(1., 4.)
    return weight * (boost / count.clamp_min(1.))[graph]


def _mechanical_balance_codes(
    label_masks: Dict[str, np.ndarray], rows: np.ndarray,
    band_gap_values: Optional[np.ndarray] = None, band_gap_mask: Optional[np.ndarray] = None,
    *, gap_classes: Optional[np.ndarray] = None, force_strata: Optional[np.ndarray] = None,
    response_codes: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Combine varying mechanics and sparse response strata while reserving low bits for gap classes."""
    codes = None
    bit = 0
    for name in _STRESS_BALANCE_LABELS:
        if name not in label_masks:
            continue
        observed = np.asarray(label_masks[name][rows], dtype=bool)
        if not observed.any() or observed.all():
            continue
        if codes is None:
            codes = np.zeros(len(rows), dtype=np.int16)
        codes[observed] |= 1 << bit
        bit += 1
    if force_strata is not None and len(force_strata) and np.any(force_strata != force_strata[0]):
        strata = np.asarray(force_strata, dtype=np.int32)
        if strata.shape != (len(rows),):
            raise ValueError("Force strata must match the training selection")
        codes = (strata << bit) | (0 if codes is None else codes)
        bit += int(math.ceil(math.log2(max(2, int(strata.max()) + 1))))
    if response_codes is not None and len(response_codes) and np.any(response_codes != response_codes[0]):
        resp = np.asarray(response_codes, dtype=np.int32)
        if resp.shape != (len(rows),):
            raise ValueError("Response strata must match the training selection")
        codes = (resp << bit) | (0 if codes is None else codes.astype(np.int32))
    if band_gap_values is not None:
        mask = np.isfinite(band_gap_values) if band_gap_mask is None else band_gap_mask
        gap_classes = _gap_classes_numpy(band_gap_values, mask)
    if gap_classes is not None:
        classes = np.asarray(gap_classes[rows], dtype=np.int32)
        if classes.size and np.any(classes != classes[0]):
            mechanical = np.zeros_like(classes) if codes is None else codes.astype(np.int32)
            return (mechanical << 2) | classes
    return codes


def _drop_training_remainder(count: int, batch_size: int, training: bool) -> bool:
    # Per-graph normalization and ragged reduction support singleton batches.
    # Every selected structure must contribute, including rare response labels
    # in a partial final batch of an otherwise homogeneous stream.
    return False


@dataclass(frozen=True)
class _SupplementTarget:
    """One of the five supplementary objectives."""
    weight: str
    output: str
    scale: float
    socket: str
    ground: bool = False


# label -> TrainConfig weight, model output, Huber scale (label units),
# owning socket. ``ground`` heads are evaluated in Base mode by
# ``MixedGranularityE3GNN.ground_auxiliary``.
_SUPPLEMENT_TARGETS: Dict[str, _SupplementTarget] = {
    "ionic_polarizability_reduced": _SupplementTarget(
        "w_ionic_dielectric", "ionic_polarizability_reduced", 1.0, "static_em"),
    "relaxed_polarizability_reduced": _SupplementTarget(
        "w_relaxed_dielectric", "relaxed_polarizability_reduced", 1.0, "static_em"),
    "stiffness_sheet": _SupplementTarget(
        "w_stiffness_sheet", "stiffness_sheet", 10.0, "elastic_mechanics", ground=True),
    "exciton_binding": _SupplementTarget(
        "w_exciton_binding", "optical_binding", 0.25, "exciton_bse"),
    "binding_energy_areal": _SupplementTarget(
        "w_binding_energy_areal", "binding_energy_areal", 5.0, "pes_core", ground=True),
}
for _name, _spec in _SUPPLEMENT_TARGETS.items():
    VALIDATION_MAE_SCALES.setdefault(_name, _spec.scale)

POLARIZABILITY_ASINH_SCALES = {
    "static_polarizability_reduced": dict(enumerate((10., 5., 10., 5.))),
    "ionic_polarizability_reduced": dict(enumerate((10., 5., 5., 2.))),
    "relaxed_polarizability_reduced": dict(enumerate((25., 15., 5., 8.))),
}


def _optical_loss_dimensions(batch, prediction):
    if getattr(batch, "positions", None) is None:
        dimensions = getattr(batch, "dimension", 0)
        return torch.as_tensor(dimensions, device=prediction.device).expand(prediction.shape[0])
    return PeriodicGeometry.from_batch(batch).n_periodic.to(prediction.device)


def _gap_ground_truth(batch, like):
    for name in ("band_gap", "optical_gap", "egap"):
        value = getattr(batch, name, None)
        if value is None:
            continue
        target = torch.as_tensor(value, dtype=like.dtype, device=like.device).reshape(-1)
        mask = getattr(batch, name + "_mask", None)
        if mask is None and name == "band_gap":
            mask = getattr(batch, "band_gap_weight", None)
        if mask is None and name != "band_gap":
            mask = target > _FUNDAMENTAL_GAP_FLOOR
        return target, mask
    return None, None


def _gap_observed(target, mask):
    if mask is None:
        return torch.ones_like(target, dtype=torch.bool)
    bits = torch.as_tensor(mask, device=target.device)
    bits = bits.expand_as(target) if bits.ndim == 0 else bits.reshape_as(target)
    return bits if bits.dtype == torch.bool else (bits > 0.) & torch.isfinite(bits)


def _gap_classes_tensor(target, mask):
    observed = torch.isfinite(target)
    if mask is not None:
        observed = observed & _gap_observed(target, mask)
    return observed & (target == 0.), observed & (target > _FUNDAMENTAL_GAP_FLOOR)


def _gap_loss_weights(cfg):
    legacy = getattr(cfg, "w_optical_prior", None)
    defaults = TrainConfig.__dataclass_fields__
    values = tuple(float(getattr(cfg, key, defaults[key].default)) for key in _GAP_LOSS_FIELDS)
    if legacy is not None and values == tuple(defaults[key].default for key in _GAP_LOSS_FIELDS):
        values = (float(legacy), float(legacy), .25 * float(legacy))
    if any(not math.isfinite(value) or value < 0. for value in values):
        raise ValueError("Electronic gap weights must be finite and non-negative")
    return values


def _configuration_kind(value):
    token = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    for kind, names in (
        ("equilibrium", {"equilibrium", "relaxed", "optimized", "minimum"}),
        ("displacement", {"displacement", "finite_displacement", "displaced", "rattle", "rattled"}),
        ("strain", {"strain", "strained", "strain_grid"}),
        ("thermal", {"thermal", "aimd", "md", "molecular_dynamics"}),
        ("non_equilibrium", {"non_equilibrium", "nonequilibrium", "non_eq", "noneq"}),
    ):
        if token in names:
            return kind
    return "unknown" if token in ("", "none", "unknown", "default") else token


def _wire_rotation(pos, periodic):
    """Unit axial generator at the current geometry, absent for an axial chain."""
    if periodic is None or len(periodic) != 1:
        return None
    axis = periodic[0] / np.linalg.norm(periodic[0])
    mode = np.cross(axis, pos - pos.mean(0)).reshape(-1)
    length = np.linalg.norm(mode)
    return torch.as_tensor(mode / length, dtype=torch.float64) if length > 1.e-12 else None


def _internal_displacements(n, pos=None, periodic=None):
    """Cartesian complement of translations and the free axial rotation."""
    if periodic is not None and len(periodic) == 1:
        return _internal_ion_map(pos, periodic, np.ones(n))
    return np.kron(np.linalg.qr(np.ones((n, 1)), mode="complete")[0][:, 1:], np.eye(3))


def _periodic_mandel_basis(periodic):
    q, r = np.linalg.qr(periodic.T)
    # Choose the same directed Gram-Schmidt axes as the label adapter.
    axes = q.T * np.sign(np.diag(r))[:, None]
    modes = [np.outer(v, v) for v in axes]
    modes.extend((np.outer(u, v) + np.outer(v, u)) / math.sqrt(2.)
                 for u, v in itertools.combinations(axes, 2))
    return modes


def _green_deformation(mode, scale):
    eig, rotation = np.linalg.eigh(np.eye(3) + (2. * scale) * mode)
    return (rotation * np.sqrt(eig)) @ rotation.T


def _elastic_neighbor_cache(graph, reference, lattice, cutoff, displacement):
    """Verlet list for fixed-cell internal probes only, local to one solve."""
    candidates = None

    def neighbors(xyz):
        nonlocal candidates
        # The relative separation of two atoms can move by at most 2h.
        # A strained cell changes the periodic images and must never use this list.
        if np.linalg.norm(xyz - reference, axis=1).max() > displacement + 1.e-10:
            return None
        if candidates is None:
            structure = SimpleNamespace(positions=reference, atomic_numbers=graph.atomic_numbers.numpy(),
                                        pbc=tuple(map(bool, graph.pbc.reshape(3))), cell=lattice.copy())
            candidates = _configuration_neighbor_topology(structure, cutoff=cutoff + 2.*displacement + 1.e-8)
        edges, shifts = candidates
        src, dst = edges
        vector = xyz[dst] + shifts - xyz[src]
        active = np.einsum("ij,ij->i", vector, vector) < cutoff**2
        return edges[:, active], shifts[active]

    return neighbors


def _strain_sample(g, xyz, lattice, cutoff, *, neighbors=None):
    # Neighbor lists must include periodic images crossing the cutoff on either side.
    sample = g.clone()
    dtype = g.positions.dtype
    sample.positions = torch.as_tensor(xyz, dtype=dtype).clone()
    sample.cell = torch.as_tensor(lattice, dtype=dtype).reshape_as(g.cell)
    if neighbors is None:
        structure = SimpleNamespace(positions=xyz, atomic_numbers=g.atomic_numbers.numpy(),
                                    pbc=tuple(map(bool, g.pbc.reshape(3))), cell=lattice.copy())
        neighbors = _configuration_neighbor_topology(structure, cutoff=cutoff)
    edges, shifts = neighbors
    sample.edge_index = torch.as_tensor(edges, dtype=torch.long)
    sample.shifts = torch.as_tensor(shifts, dtype=dtype)
    return sample


def _relaxed_stiffness(clamped, hessian, force_strain, measure, pos=None, periodic=None):
    """Static internal relaxation at fixed macroscopic strain, excluding translations."""
    n = len(hessian) // 3
    if n == 1:
        return clamped.copy()
    # Orthonormal basis of all Gamma-point internal displacements.
    internal = _internal_displacements(n, pos, periodic)
    k = internal.T @ ((hessian + hessian.T) * .5) @ internal
    eigenvalues = np.linalg.eigvalsh(k)
    if eigenvalues[0] <= max(1.e-6, 1.e-5 * eigenvalues[-1]):
        return None  # An unstable or unresolved mode cannot be safely eliminated.
    coupling = internal.T @ force_strain
    return clamped - (coupling.T @ np.linalg.solve(k, coupling)) / measure


@dataclass
class _ElasticWorkBudget:
    """Amortize complete probes against actual training work, never truncate a solve."""
    target: float
    credit: float = 0.
    reserve: float = 0.

    @property
    def ready(self):
        return self.credit >= self.reserve

    def charge(self, elapsed, probe):
        ordinary = max(0., elapsed - probe)
        if self.target > 0.:
            # Bootstrap with one complete probe. Pay it back and reserve
            # enough for another similar batch. Never bank idle epochs.
            if probe > 0.:
                self.reserve = probe
            self.credit = min(self.reserve, self.credit + self.target * ordinary - probe)
        return ordinary


def _require_curvature_cutoff(cfg, task="elastic consistency"):
    if not cfg.cutoff_c2:
        raise ValueError(f"{task} requires cutoff_c2=True for continuous second derivatives at the cutoff")


def _elastic_training_weight(cfg, epoch, step):
    """Count epochs since unfreezing. Restart sampling on each new shuffled epoch."""
    if cfg.mode not in ("base", "joint") or cfg.w_elastic_consistency <= 0.:
        return 0.
    frozen = cfg.warmup_freeze_epochs if cfg.mode == "joint" else 0
    warmup = min(cfg.elastic_consistency_warmup_epochs, max(0, cfg.epochs - frozen - 1))
    age = epoch - frozen - warmup
    if age <= 0 or (step - 1) % cfg.elastic_consistency_interval:
        return 0.
    return float(cfg.w_elastic_consistency) * min(1., age / cfg.elastic_consistency_ramp_epochs)


def _elastic_ion_convention(cfg, graph):
    if cfg.elastic_ion_mode != "auto":
        return cfg.elastic_ion_mode
    mode = getattr(graph, "elastic_ion_mode", "auto")
    if mode in ("clamped", "relaxed"):
        return mode
    if mode not in ("", "auto"):
        raise ValueError(f"Unknown elastic_ion_mode={mode!r}")
    # In a relaxed-label run, a missing measurement does not change the
    # physical meaning of the readout. Explicit data/experiment tags win.
    observed = getattr(graph, "stiffness_sheet_mask", None)
    return ("relaxed" if cfg.w_stiffness_sheet > 0. or
            (observed is not None and bool(observed.any())) else "clamped")


def _elastic_schur(k, b):
    """b = d²E/dq dH in the internal basis. Retain BOTH derivatives."""
    k = (k + k.T) * .5
    with torch.no_grad():
        if not torch.isfinite(k).all() or not torch.isfinite(b).all():
            raise FloatingPointError("Nonfinite internal stiffness or strain coupling")
        eigen = torch.linalg.eigvalsh(k)
        if eigen[0] <= max(1.e-6, 1.e-5 * float(eigen[-1])):
            return None
    return b.T @ torch.linalg.solve(k, b)


def _elastic_project(v, rotation=None):
    """Remove rigid motion with linear storage."""
    xyz = v.reshape(-1, 3)
    u = (xyz - xyz.mean(0)).reshape(-1)
    if rotation is not None:
        axis = rotation.to(u)
        u = u - axis * (axis @ u)
    return u.reshape_as(v)


def _elastic_frame_seed(pos, periodic):
    axes = []
    for row in itertools.chain(periodic, pos - pos.mean(axis=0)):
        v = row.copy()
        for axis in axes:
            v -= axis * (axis @ v)
        length = np.linalg.norm(v)
        if length > 1.e-10:
            axes.append(v / length)
        if len(axes) == 3:
            break
    if len(axes) < 3:
        axes = np.linalg.qr(np.stack(axes, axis=1), mode="complete")[0].T
    random = np.random.default_rng(117).standard_normal(pos.shape) @ np.asarray(axes)
    return random


def _elastic_stability_probe(action, pos, periodic, budget, *, witness=None):
    """Look for negative modes invisible to a particular strain RHS.

    A short independent Krylov projection is a veto, not a certificate of
    stability in the unobserved complement. Its workspace is linear in N.
    """
    # Build the random direction in a material frame. Rotating the cell
    # rotates the probe, without consuming either training random stream.
    random = _elastic_frame_seed(pos, periodic)
    rotation = _wire_rotation(pos, periodic)
    r = _elastic_project(torch.from_numpy(random.ravel()), rotation)
    vectors, images = [], []
    for _ in range(min(8, int(budget), pos.size - 3 - int(rotation is not None))):
        q = r / r.norm()
        hq = _elastic_project(action(q).detach(), rotation)
        if not torch.isfinite(hq).all():
            raise FloatingPointError("Nonfinite internal curvature probe")
        vectors.append(q)
        images.append(hq)
        basis = torch.stack(vectors)
        k = basis @ torch.stack(images).T
        eig = torch.linalg.eigvalsh(.5 * (k + k.T))
        if eig[0] <= max(1.e-6, 1.e-5 * float(eig[-1])):
            if witness is not None:
                direction = torch.linalg.eigh(.5*(k+k.T))[1][:, 0] @ basis
                witness.append(direction.detach())
            return False, len(vectors)
        r = hq - (basis @ hq) @ basis
        r = r - (basis @ r) @ basis
        if r.norm() <= 1.e-8 * hq.norm():
            break
    return True, len(vectors)
