

def _expanded_property_weight(
    batch: Any,
    name: str,
    prediction: torch.Tensor,
    *,
    atomwise: bool,
) -> torch.Tensor:
    raw = getattr(batch, f"{name}_weight", None)
    if raw is None:
        weight = prediction.new_ones((prediction.shape[0],))
    else:
        weight = torch.as_tensor(raw, dtype=prediction.dtype, device=prediction.device).reshape(-1)
    if atomwise and weight.numel() == _batch_num_graphs(batch) and weight.numel() > 1:
        weight = weight[batch.batch]
    if weight.numel() == 1 and prediction.shape[0] > 1:
        weight = weight.expand(prediction.shape[0])
    if weight.numel() != prediction.shape[0]:
        raise ValueError(
            f"{name}_weight has {weight.numel()} entries for prediction shape {tuple(prediction.shape)}"
        )
    bits = getattr(batch, "bec_mask", None) if name == "bec" and atomwise else None
    if bits is not None:
        # A masked-out tensor component is neither a zero target nor
        # evidence for a zero polar field. Share this logic with inference
        # diagnostics and the loss-only upper bound on the ionic shift.
        bits = torch.as_tensor(bits, device=prediction.device)
        if bits.is_floating_point() and not torch.isfinite(bits).all():
            raise ValueError("bec_mask contains non-finite entries")
        n, graphs = len(prediction), _batch_num_graphs(batch)
        if bits.numel() == prediction.numel():
            bits = bits.reshape_as(prediction)
        elif bits.numel() in (1, n, graphs):
            bits = bits.reshape(-1, 1, 1)
        if bits.ndim == 3 and len(bits) == graphs and graphs > 1:
            bits = bits[batch.batch]
        bits = torch.broadcast_to(bits, prediction.shape)
        weight = weight.reshape(-1, 1, 1)*(bits > 0)
    return weight


def _absolute_dipole_weights(batch, weights, model_config):
    """Suppress labels without an absolute molecular dipole convention."""
    pbc = getattr(batch, "pbc", None)
    if model_config.periodic_charge_flow and not model_config.periodic_charge_displacement and pbc is not None:
        valid = ~pbc.reshape(-1, 3).any(dim=-1)
        branch = _polarization_inputs(batch, len(valid))
        if branch is not None:
            valid = valid | branch[1].to(valid.device)
        return weights * valid.to(weights.device)
    return weights


def _batch_has_label(batch: Any, name: str) -> bool:
    """Check a collated label mask before constructing expensive derivatives."""
    raw = getattr(batch, f"{name}_weight", None)
    if raw is None:
        return False
    weight = torch.as_tensor(raw).detach()
    return bool(torch.any(torch.isfinite(weight) & (weight > 0.0)).cpu())


ELECTRIC_COUPLING_LABELS: Tuple[str, ...] = (
    "charges", "dipole", "atomic_dipoles", "polarizability",
    "atomic_polarizability", "bec", "piezoelectric", "field", "total_charge",
)
SPIN_COUPLING_LABELS: Tuple[str, ...] = (
    "spins", "magnetic_moments", "effective_field", "J_effective", "Di",
    "Di_effective", "DMI_effective",
    "magnetoelastic_stress", "reference_spins",
)


def _graph_label_activity(
    batch: Any,
    names: Sequence[str],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a per-graph 0/1 mask for at least one associated active label."""
    graph_count = _batch_num_graphs(batch)
    activity = torch.zeros(
        (graph_count,), dtype=torch.bool, device=batch.positions.device
    )
    for name in names:
        raw = getattr(batch, f"{name}_weight", None)
        if raw is None:
            # For optional consistency losses, explicit external conditions
            # can identify eligible samples in older data without these weights.
            if name == "field" and hasattr(batch, "field"):
                value = torch.as_tensor(
                    batch.field, dtype=dtype, device=batch.positions.device
                )
                if value.numel() != graph_count * 3:
                    raise ValueError(
                        f"field has {value.numel()} values; expected {graph_count * 3}"
                    )
                active = torch.any(
                    torch.abs(value.reshape(graph_count, 3)) > 0.0, dim=-1
                )
                activity |= active
            elif name == "total_charge" and hasattr(batch, "total_charge"):
                value = torch.as_tensor(
                    batch.total_charge, dtype=dtype, device=batch.positions.device
                ).reshape(-1)
                if value.numel() == 1:
                    value = value.expand(graph_count)
                if value.numel() != graph_count:
                    raise ValueError(
                        f"total_charge has {value.numel()} values; expected {graph_count}"
                    )
                activity |= torch.isfinite(value) & (torch.abs(value) > 0.0)
            continue
        weight = torch.as_tensor(raw, device=batch.positions.device).reshape(-1)
        active = torch.isfinite(weight) & (weight > 0.0)
        if active.numel() == 1:
            activity |= active.expand(graph_count)
        elif active.numel() == graph_count:
            activity |= active
        elif active.numel() == int(batch.positions.shape[0]):
            counts = scatter_sum(
                active.to(dtype=dtype), batch.batch, dim_size=graph_count
            )
            activity |= counts > 0.0
        else:
            raise ValueError(
                f"{name}_weight has {active.numel()} entries; expected 1, "
                f"{graph_count}, or {int(batch.positions.shape[0])}"
            )
    return activity.to(dtype=dtype)


def _workflow_uses_response_terms(cfg: Any) -> bool:
    """Joint and response workflows use one Hamiltonian for all their batches."""
    return str(getattr(cfg, "mode", "joint")).strip().lower() != "base"


def _masked_mae_statistics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> Tuple[float, int]:
    expanded = weight.detach()
    while expanded.ndim < prediction.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(prediction)
    active = expanded > 0.0
    count = int(torch.count_nonzero(active).item())
    if count == 0:
        return 0.0, 0
    absolute = torch.abs(prediction.detach()[active] - target.detach()[active])
    return float(torch.sum(absolute * expanded[active]).cpu()), count


def _batch_structure_summary(batch: Any, *, limit: int = 8) -> str:
    """Return compact structure identifiers for numerical-error diagnostics."""
    raw = getattr(batch, "group_id", None)
    if raw is None:
        identifiers: List[str] = []
    elif isinstance(raw, str):
        identifiers = [raw]
    elif isinstance(raw, (list, tuple)):
        identifiers = [str(value) for value in raw]
    else:
        identifiers = [str(raw)]
    if len(identifiers) > limit:
        identifiers = identifiers[:limit] + [f"...+{len(identifiers) - limit}"]
    atom_count = int(batch.positions.shape[0])
    edge_count = int(batch.edge_index.shape[1])
    return (
        f"structures={identifiers or ['unknown']} atoms={atom_count} "
        f"edges={edge_count}"
    )


def _batch_structure_ids(batch: Any) -> List[str]:
    """Return stable sample IDs, falling back to leakage-safe group IDs."""
    for attribute in ("sample_id", "group_id"):
        raw = getattr(batch, attribute, None)
        if raw is None:
            continue
        if isinstance(raw, str):
            return [raw]
        if isinstance(raw, (list, tuple)):
            return [str(value) for value in raw]
        return [str(raw)]
    return [f"unknown-{index}" for index in range(_batch_num_graphs(batch))]


class _BadSampleError(FloatingPointError):
    """Signals a numerical failure that can be isolated at structure level."""

    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = str(kind)
        self.detail = str(detail)


def _is_isolatable_numerical_exception(exc: BaseException) -> bool:
    if isinstance(exc, (_BadSampleError, FloatingPointError, torch.linalg.LinAlgError)):
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "non-finite", "nan", "infinity", "singular", "ill-conditioned",
            "failed to converge", "cholesky", "linalg.eigh", "linalg.eig",
        )
    )


def _split_graph_batch(batch: Any) -> List[AtomicData]:
    """Detach a PyG batch into independent CPU graphs for fault isolation."""
    graphs = batch.detach().cpu().to_data_list()
    for graph in graphs:
        if hasattr(graph, "film_condition"):
            graph.film_condition = None
    return graphs


def _atomic_data_is_finite(graph: AtomicData) -> Tuple[bool, List[str]]:
    """Check geometry and every active label before accelerator execution."""
    invalid = []
    names = set(graph.keys() if callable(graph.keys) else graph.keys)
    for name in names:
        value = getattr(graph, name, None)
        if not torch.is_tensor(value) or not (value.is_floating_point() or value.is_complex()):
            continue
        finite = torch.isfinite(value)
        if bool(finite.all()):
            continue
        active = torch.ones_like(finite)
        if name in _HDF5_PHYSICAL_INPUTS:
            invalid.append(name)
            continue
        for suffix in ("_mask", "_weight"):
            gate = getattr(graph, name + suffix, None)
            if gate is None:
                continue
            gate = torch.as_tensor(gate, device=value.device)
            while gate.ndim < value.ndim:
                gate = gate.unsqueeze(-1)
            active &= gate > 0
        if bool((active & ~finite).any()):
            invalid.append(name)
    return not invalid, sorted(invalid)


def _collate_response_graphs(graphs):
    """Fill absent optical labels on a shared photon grid before PyG collation."""
    graphs = list(graphs)
    if any("energy_tail" in g for g in graphs):
        for i, g in enumerate(graphs):
            if "energy_tail" not in g:
                graphs[i] = copy.copy(g)
                graphs[i].energy_tail = g.positions.new_zeros(())
    for channel in _SUPERVISED_SPECTRA:
        name, energy = channel + "_spectrum", channel + "_energy"
        source = next((g for g in graphs if name in g), None)
        if source is None:
            continue
        for i, graph in enumerate(graphs):
            if name in graph:
                if not torch.equal(graph[energy], source[energy]):
                    raise ValueError(f"Incompatible {channel} photon grids in one batch")
            else:
                graph = copy.copy(graph)
                graph[name] = torch.zeros_like(source[name])
                graph[name + "_mask"] = torch.zeros_like(source[name + "_mask"])
                graph[energy] = source[energy]
                graphs[i] = graph
    if any("band_edge_projection" in graph for graph in graphs):
        for i, graph in enumerate(graphs):
            if "band_edge_projection" not in graph:
                graphs[i] = copy.copy(graph)
                graphs[i].band_edge_projection = graph.positions.new_zeros(graph.num_nodes)
    if any("quantum_record" in graph for graph in graphs):
        for i, graph in enumerate(graphs):
            if "quantum_record" not in graph:
                graphs[i] = copy.copy(graph)
                graphs[i].quantum_record = _QuantumRecord()
    return _TGBatch.from_data_list(graphs)


def _collate_valid_atomic_data(
    values: Sequence[AtomicData],
    *,
    invalid_callback: Optional[Callable[[AtomicData, Sequence[str]], None]] = None,
) -> Optional[_TGBatch]:
    valid: List[AtomicData] = []
    for graph in values:
        finite, invalid_fields = _atomic_data_is_finite(graph)
        if finite:
            valid.append(graph)
        elif invalid_callback is not None:
            invalid_callback(graph, invalid_fields)
        else:
            warnings.warn(f"Rejected nonfinite graph {getattr(graph, 'sample_id', '')}: {invalid_fields}", RuntimeWarning)
    return _collate_response_graphs(valid) if valid else None


def _nonfinite_gradient_parameters(
    model: torch.nn.Module,
    *,
    limit: int = 12,
) -> List[str]:
    """List parameters whose gradient contains NaN or Inf."""
    failures: List[str] = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        finite = torch.isfinite(gradient.detach())
        if not bool(finite.all().cpu()):
            bad_count = int((~finite).sum().detach().cpu())
            failures.append(f"{name} ({bad_count}/{gradient.numel()} non-finite)")
            if len(failures) >= limit:
                break
    return failures


def _host_reductions(values):
    """Keep reduction order across mixed optimizer/device slots.

    A list of scalar .cpu() calls forces a device barrier for every model
    tensor. Transfer one small vector per device/dtype, retaining the same
    host precision, failure names and deterministic accumulation order.
    """
    slots = {}
    out = []
    for value in values:
        key = value.device, value.dtype
        slots.setdefault(key, []).append((len(out), value))
        out.append(None)
    for entries in slots.values():
        indices, scalars = zip(*entries)
        for i, v in zip(indices, torch.stack(scalars).detach().cpu().tolist()):
            out[i] = v
    return out


def _max_magnitudes(tensors):
    # CPU amax propagates NaN as well as both infinities. On accelerators
    # keep an explicit isfinite test independent of device max semantics.
    def peak(x):
        x = x.detach()
        if not x.numel():
            return x.real.new_zeros(())
        a = x.abs().amax()
        if x.device.type != "cpu":
            a = torch.where(torch.isfinite(x).all(), a, float("nan"))
        return a
    return _host_reductions(peak(x) for x in tensors)


def _nonfinite_state_entries(named_tensors, limit):
    entries = [(str(k), t) for k, t in named_tensors
               if torch.is_tensor(t) and (t.is_floating_point() or t.is_complex())]
    values = _max_magnitudes(t for _, t in entries)
    return [k for (k, _), v in zip(entries, values) if not math.isfinite(v)][:limit]


def _nonfinite_model_state_names(
    model: torch.nn.Module,
    *,
    limit: int = 12,
) -> List[str]:
    """List parameters or persistent buffers corrupted by an optimizer update."""
    return _nonfinite_state_entries(model.state_dict().items(), limit)


def _nonfinite_optimizer_state_names(
    optimizer: torch.optim.Optimizer,
    *,
    limit: int = 12,
) -> List[str]:
    """List non-finite Adam moment tensors after a nominally finite update."""
    parameter_names = {
        id(parameter): name
        for group_index, group in enumerate(optimizer.param_groups)
        for parameter_index, parameter in enumerate(group["params"])
        for name in [f"group{group_index}.param{parameter_index}"]
    }
    return _nonfinite_state_entries(
        ((f"{parameter_names.get(id(p), 'parameter')}.{key}", t)
         for p, state in optimizer.state.items() for key, t in state.items()), limit)


@functools.lru_cache(maxsize=8)
def _moment_work_metric(radius):
    """Radial Sobolev metric in the exact packed moment coordinates.

    Measure the first two Taylor coefficients over one Bohr, including
    the smooth cutoff. A bond appears both in the linear dictionary and
    on the diagonal of every power spectrum. Use the derivative of that
    sum, not three penalties on independent copies of the same contact.
    The two-neighbour block includes the mixed derivative. Angular order
    and element identity are never projected onto a chosen crystal.
    """
    n = _MOMENT_RADIAL
    r, w = np.polynomial.legendre.leggauss(64)
    t = np.r_[.36*(r+1.), .72+.14*(r+1.)]
    sigma = .044
    w = np.r_[.36*w, .14*w]/(math.sqrt(math.pi)*sigma)
    x = (t[:, None]-np.linspace(0., 1., n))/sigma
    g = np.exp(-.5*x*x)
    a = np.clip((t[:, None]-.72)/.28, 0., 1.)
    c = (1.-a)**3*(1.+3.*a+6.*a*a)
    first = -30.*a*a*(1.-a)**2/.28
    second = -60.*a*(1.-a)*(1.-2.*a)/(.28*.28)
    length = .529177210903/float(radius)
    f = g*c
    df = length*g*(first-x*c/sigma)
    d2 = length**2*g*(second-2.*x*first/sigma+(x*x-1.)*c/(sigma*sigma))
    i, j = np.triu_indices(n)
    def pack(u, v):
        return np.where(i == j, u[:, i]*v[:, j],
                        (u[:, i]*v[:, j]+u[:, j]*v[:, i])/math.sqrt(2.))
    def gram(a):
        return a.T @ (w[:, None]*a)
    # Combine .5 phi + .1 sum_l phi (x) phi at equal neighbours.
    Q = gram(np.column_stack((df, *([.4*pack(f, df)]*3))))
    Q += .25*gram(np.column_stack((d2, *([.4*(pack(f, d2)+pack(df, df))]*3))))
    m, h, l = gram(f), gram(df), gram(d2)
    A = np.kron(h, m)+np.kron(m, h)+.25*(np.kron(l, m)+np.kron(m, l)+2.*np.kron(h, h))
    op = pack(np.eye(n)[np.arange(n*n)//n], np.eye(n)[np.arange(n*n)%n])
    packed = op.T@A@op
    for angular in range(3):
        block = slice(n+angular*len(i), n+(angular+1)*len(i))
        Q[block, block] += packed
    values, basis = np.linalg.eigh(.5*(Q+Q.T))
    return (basis*(1.+np.maximum(values, 0.))**(-1.))@basis.T


@torch.no_grad()
def _moment_radial_operator(like):
    """Neighbour averaging along the common radial coordinate of each power block.

    At fixed angular order and fixed radial lag j-i, translate (i,j) together.
    The pair block is the same one-dimensional chain. Its Neumann step
    K = I - D.T @ D / 4 preserves constants even on a one-entry chain.
    It never mixes a diagonal with a Mandel-scaled off-diagonal.
    """
    n = _MOMENT_RADIAL
    op = np.eye(_MOMENT_COUNT)
    i, j = np.triu_indices(n)
    pair = np.arange(n)
    for block in range(-1, 3):
        if block < 0:
            a, b = pair[:-1], pair[1:]
        else:
            a = np.flatnonzero(j < n-1)
            # Moving from (i,j) to (i+1,j+1) skips n-i packed entries.
            b = a + n - i[a]
            start = n + block*len(i)
            a, b = start+a, start+b
        op[a, a] -= .25
        op[b, b] -= .25
        op[a, b] += .25
        op[b, a] += .25
    # Three lazy nearest-centre passes have an interior cos^6 response.
    # The even, dyadic stencil damps grid-scale ringing without throwing
    # away any radial degree of freedom (finite reflecting chains).
    step = op @ op @ op
    return torch.as_tensor(step, dtype=like.dtype, device="cpu").to(like.device)


def _moment_radial_step(step, operator):
    """Metric for the new energy step under incomplete (spectra-only) curvature data.

    HVPs resolve second derivatives of a radial expansion. An oscillatory
    coefficient step can have little first-order work but very large curvature
    between the distances actually seen. Transfer only the smooth common
    increment. Each chemical contrast keeps equal direct and smoothed paths:
    P_mean K^3 + (I-P_mean)(I+K^3)/2. This is a self-adjoint positive
    contraction, not a projection on positive force constants. It acts on
    neither stored energies nor unperturbed model parameters. Torch and
    MLX use the same optimizer after the parameter VJP.
    """
    common = step.mean(dim=0)
    return (step-common)*.5 + (.5*step+.5*common) @ operator


@torch.no_grad()
def _moment_affine_rows(batch, ground):
    """Sensitivity of the invariant dictionary to homogeneous deformation.

    Use the complete symmetric Cartesian tangent of relative positions, not
    a 3-D stress label. This is an internal deformation also for a molecule.
    Lattice images move with the sites. Changing vacuum cannot change it.
    """
    index, image = _moment_topology(batch, ground.moment_cutoff, ground.core.r_max)
    src, dst = index
    pos = batch.positions.detach()
    n, ng = len(pos), len(batch.ptr)-1
    if not len(src):
        return pos.new_zeros((ng, 6, _MOMENT_COUNT))
    shift = image.to(pos)[:, None]@batch.cell.reshape(-1, 3, 3)[batch.batch[src]]
    r = pos[dst]-pos[src]+shift[:, 0]
    groups = batch.batch
    if pos.device.type == "mps":
        # Forward AD of the fixed dictionary does not require a device tape.
        r, src, groups = r.cpu(), src.cpu(), groups.cpu()
    # The optimizer is shared by Torch and native MLX. The six forward
    # tangents are only of a fixed local dictionary, with no network tape.
    basis = torch.cat((torch.eye(3, dtype=pos.dtype)[None]/math.sqrt(3.),
                       _build_st_basis(r.dtype))).to(r.device)
    def read(v):
        return _moment_torch(v, src, n, ground.moment_cutoff)
    def tangent(direction):
        return torch.func.jvp(read, (r,), (r@direction,))[1]
    # Cap temporary edge features on large graphs. No atom or bond cap.
    chunk = max(1, min(6, (1 << 20)//(_MOMENT_RADIAL*9*len(src))))
    values = torch.vmap(tangent, chunk_size=chunk)(basis)
    return scatter_sum(values.transpose(0, 1), groups, dim_size=ng)


@torch.no_grad()
def _moment_affine_prox_(parameter, origin, rows, rate=1., *, previous=None):
    """Damp new first-order work while fitting curvature, without target synthesis.

    Let R_g have six rows in an orthonormal strain basis and unit Frobenius
    norm per structure. For each species minimize
      ||x - (proposal - origin)||² + rate * sum_g ||R_g x||².
    This suppresses dictionary directions sensitive to homogeneous work,
    without forcing forces, pressure, or soft modes to zero. It cannot
    increase the update norm from the imported potential. No inference
    state is added and a zero-rate step is the identity.
    """
    if not len(rows) or rate <= 0.:
        return
    device = "cpu" if rows.device.type == "mps" else rows.device
    dtype = torch.float64 if rows.dtype == torch.float64 else torch.float32
    a = rows.to(device=device, dtype=dtype)
    norm = torch.linalg.vector_norm(a, dim=(-1,-2), keepdim=True)
    a = (a/norm.clamp_min(torch.finfo(dtype).eps)).flatten(0,1)*math.sqrt(rate)
    delta = (parameter-origin).to(device=device, dtype=dtype).T
    # Solve on the smaller of the strain and fixed dictionary spaces.
    if len(a) < a.shape[1]:
        eye = torch.eye(len(a), device=device, dtype=dtype)
        correction = a.T@torch.linalg.solve(eye+a@a.T, a@delta)
    else:
        eye = torch.eye(a.shape[1], device=device, dtype=dtype)
        correction = delta-torch.linalg.solve(eye+a.T@a, delta)
    if previous is not None:
        # A constraint must not drive motion as the learning rate vanishes.
        # Limit its norm to the step just proposed by the optimizer.
        limit = torch.linalg.vector_norm((parameter-previous).to(device=device, dtype=dtype))
        length = torch.linalg.vector_norm(correction).clamp_min(torch.finfo(dtype).tiny)
        correction = correction*torch.minimum(torch.ones_like(length), limit/length)
    parameter.sub_(correction.T.to(parameter))


@torch.no_grad()
def _moment_common_direction_(ground) -> None:
    """Precondition a shared radial/angular trend without tying species.

    Species occupy rows.  I + 11^T/Z adds a normalized common parameter
    direction to the independent ones. Its eigenvalues are 2 on the mean
    and 1 on every contrast. Apply once on the accumulated cotangent before
    clipping, in the common Torch/MLX optimizer. No inference state changes.
    """
    p = getattr(ground, "moment_coefficients", None)
    if p is not None and p.requires_grad and p.grad is not None and len(p) > 1:
        p.grad.add_(p.grad.mean(dim=0, keepdim=True))


def _clip_grad_norm_stable(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
) -> float:
    """Clip a global L2 gradient norm without overflowing float32 reductions."""
    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return 0.0
    limit = float(max_norm)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("grad_clip_norm must be finite and greater than zero")
    maxima = _max_magnitudes(gradients)
    if not all(map(math.isfinite, maxima)):
        return float("nan")
    scale = max(maxima, default=0.0)
    if scale == 0.0:
        return 0.0

    # Dividing first keeps every squared term <= 1.  Python float combines the
    # per-tensor sums in float64 even on MPS, where tensors themselves remain
    # float32.  This avoids the inf norm / finite gradients failure mode of the
    # standard reduction for very large but still representable gradients.
    def square_sum(gradient):
        value = gradient.detach()
        normalized = (value.float() if value.dtype in (torch.float16, torch.bfloat16) else value) / scale
        return torch.sum(normalized.abs().square() if normalized.is_complex() else normalized * normalized)
    scaled_square_sum = 0.0
    for subtotal in _host_reductions(square_sum(g) for g in gradients):
        scaled_square_sum += subtotal
    total_norm = scale * math.sqrt(max(0.0, scaled_square_sum))
    if not math.isfinite(total_norm):
        return total_norm
    coefficient = min(1.0, limit / (total_norm + 1e-12))
    if coefficient < 1.0:
        with torch.no_grad():
            for gradient in gradients:
                gradient.mul_(coefficient)
    return total_norm


def _fit_forward(model, batch, options, energy):
    """Fit extensive energies in a fixed elemental gauge.

    Only constants independent of positions, strain, fields and parameters may
    be moved. Accumulate those offsets in double precision on the Torch side
    of the loss. The graph, its derivatives and the MLX bridge stay in FP32.
    The normal model call and the checkpoint state remain absolute.
    """
    core = getattr(model, "ground", None)
    if (not energy or not isinstance(core, UniversalL1Potential)
            or batch.positions.dtype != torch.float32 or batch.positions.device.type == "mps"
            or not hasattr(batch, "ptr") or not hasattr(batch, "atom_types")):
        return model(batch, **options)
    types = batch.atom_types.reshape(-1).long()
    if hasattr(core, "atomic_offsets"):
        refs = batch.energy_reference_slot.reshape(-1)[batch.batch]
        base = core.atomic_offsets[refs, types].double()
    else:
        base = core.atomic_energies[types].double()
        delta = core.reference_energy_delta(batch)
        if delta is not None:
            base = base + delta.double()
    if base.requires_grad:
        return model(batch, **options)
    origin = scatter_sum(base, batch.batch, dim_size=batch.ptr.numel() - 1)
    # Scope the choice to this forward, including any internal reference
    # calculation. A later strain probe must see the ordinary absolute model.
    view = copy.copy(batch)
    view._omit_elemental_offsets = True
    out = model(view, **options)
    origin = origin.reshape_as(out["energy"])
    out["_fit_origin"], out["_fit_energy"] = origin, out["energy"]
    for name in ("energy", "energy_short"):
        if name in out:
            out[name] = (out[name].double() + origin).to(out[name].dtype)
    return out


def _fit_energy_error(out, batch):
    """Subtract before normalizing. Never expose an unobserved label as output."""
    if "_fit_origin" not in out:
        return out["energy"] - batch.energy.to(out["energy"]).reshape_as(out["energy"])
    o = out["_fit_origin"]
    target = batch.energy.to(o).reshape_as(o)
    tail = getattr(batch, "energy_tail", None)
    if tail is not None:
        target = target + tail.to(o).reshape_as(o)
    return (out["_fit_energy"].double() - (target - o)).to(out["energy"].dtype)


def _fit_energy_pair(out, batch, counts):
    if "_fit_origin" not in out:
        y = out["energy"]
        return y / counts, batch.energy.to(y).reshape_as(y) / counts
    error = _fit_energy_error(out, batch) / counts
    return error, torch.zeros_like(error)


def _validation_values(value):
    """Release the position/field tape at the boundary of an evaluation forward.

    Forces, stresses and Born tensors may require internal AD. The subsequent
    scoring and spectrum reducers only need their values. Do not modify the
    public model outputs or any tensors shared with the training batch.
    """
    if torch.is_tensor(value):
        return value.detach() if value.requires_grad else value
    if isinstance(value, dict):
        return {k:_validation_values(v) for k,v in value.items()}
    if isinstance(value, list):
        return [_validation_values(v) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_validation_values(v) for v in value)
    return value


def _nonfinite_output_names(outputs: Dict[str, Any]) -> List[str]:
    """List model outputs containing NaN or Inf for focused diagnostics."""
    failures: List[str] = []
    for name, value in outputs.items():
        if torch.is_tensor(value) and not bool(
            torch.isfinite(value.detach()).all().cpu()
        ):
            failures.append(str(name))
    return failures


def _waloss_terms_for_batch(
    out: Dict[str, Any], batch: Any, cfg: TrainConfig
) -> Dict[str, torch.Tensor]:
    """Bind collated WALoss labels/masks to the mathematical primitive.

    PyG stores the two graph masks independently for general label handling, but
    WALoss is defined only for a paired (H_ref, U_ref).  Taking their minimum is
    the differentiable equivalent of a logical AND and prevents either padded
    tensor from becoming supervision.  Reference validation is disabled in the
    hot epoch loop because extXYZ/HDF5 ingestion has already checked symmetry,
    orthogonality, and diagonalization; repeating the O(K^3) test in every epoch
    would add synchronization and cubic work without new information.
    """
    if "orbital_hamiltonian" not in out:
        raise ValueError("The selected model does not provide an orbital Hamiltonian")
    prediction = out["orbital_hamiltonian"]
    reference = torch.as_tensor(
        batch.orbital_hamiltonian,
        dtype=prediction.dtype,
        device=prediction.device,
    ).reshape_as(prediction)
    eigenvectors = torch.as_tensor(
        batch.orbital_eigenvectors,
        dtype=prediction.dtype,
        device=prediction.device,
    ).reshape_as(prediction)
    hamiltonian_weight = _expanded_property_weight(
        batch, "orbital_hamiltonian", prediction, atomwise=False
    )
    eigenvector_weight = _expanded_property_weight(
        batch, "orbital_eigenvectors", prediction, atomwise=False
    )
    # A row is valid only where both physical objects exist.  This also supports
    # non-binary confidence weights without allowing the weaker member of the
    # pair to be overridden by the stronger one.
    graph_weight = torch.minimum(hamiltonian_weight, eigenvector_weight)
    return wavefunction_alignment_loss(
        prediction,
        reference,
        eigenvectors,
        diagonal_weight=float(cfg.waloss_diagonal_weight),
        off_diagonal_weight=float(cfg.waloss_off_diagonal_weight),
        sample_weight=graph_weight,
        # Canonical/extXYZ ingestion has already performed the expensive data
        # contract check. Avoid a second O(K^3) orthogonality test every epoch.
        validate_reference=False,
    )


def _born_tensor_loss(prediction, target, weight, xp=torch):
    """Pseudo-Huber on the action of a Born tensor on unit displacements.

    A complete tensor has m = ||dZ||_F^2 / 9. Its mean squared charge
    response to a uniformly distributed unit displacement is 3m. Set
    the crossover at one elementary charge, independent of system size
    or orientation. 2m/(1 + sqrt(1 + 3m)) has the same curvature at
    zero as MSE and nonzero bounded influence at large residuals.
    Keep component weights, including the multiplicity of observed atoms.
    """
    shape = prediction.shape
    w = xp.broadcast_to(weight.reshape(shape[0], -1), (shape[0], 9))
    y = target.reshape(-1, 9)
    x = prediction.reshape(-1, 9)
    # Select before forming the residual. Normalize before squaring.
    active = w > 0.
    delta = xp.where(active, x, 0.) - xp.where(active, y, 0.)
    w = xp.where(active, w, 0.)
    size = _bsum(w, 1, xp)
    scale = _bmax(xp.abs(delta), 1, xp)
    scale = xp.where(scale > 1., scale, 1.)
    scale = scale.detach() if xp is torch else mx.stop_gradient(scale)
    m = _bsum(w*(delta/scale[:, None])**2, 1, xp)/xp.where(size > 0., size, 1.)
    inv = 1./scale
    risk = (2.*m/(inv + xp.sqrt(inv*inv + 3.*m))) * scale
    count = size.sum()
    return ((size/xp.where(count > 0., count, 1.))*risk).sum()


def _additional_physics_loss(
    out: Dict[str, torch.Tensor],
    batch: Any,
    cfg: TrainConfig,
    *,
    metric_targets: Sequence[str] = (),
    weighted_terms=None,
) -> Tuple[torch.Tensor, Dict[str, Tuple[float, int]]]:
    zero = torch.zeros((), dtype=batch.positions.dtype, device=batch.positions.device)
    total = zero

    def contribution(name, value):
        if weighted_terms is not None:
            weighted_terms[name] = value.detach()
        return value

    metrics: Dict[str, Tuple[float, int]] = {}
    specs = [
        ("charges", "charges", float(cfg.w_charges), True),
        ("atomic_dipoles", "atomic_dipoles", float(cfg.w_atomic_dipoles), True),
        ("atomic_polarizability", "atomic_polarizability", float(cfg.w_atomic_polarizability), True),
        ("c6", "c6", float(cfg.w_c6), True),
        ("bec", "bec", float(cfg.w_bec), True),
        ("piezoelectric", "piezoelectric", float(cfg.w_piezoelectric), False),
        (
            "magnetoelastic_stress",
            "magnetoelastic_stress",
            float(cfg.w_magnetoelastic),
            False,
        ),
        ("magnetic_moments", "magnetic_moments", float(cfg.w_magnetic_moments), True),
        ("effective_field", "effective_field", float(cfg.w_effective_field), True),
        ("J_effective", "J_effective", float(cfg.w_j), False),
        ("DMI_effective", "DMI_effective", float(cfg.w_dmi), False),
    ]
    requested_metrics = {str(value) for value in metric_targets}
    for target_name, output_name, coefficient, atomwise in specs:
        collect_metric = target_name in requested_metrics
        if coefficient <= 0.0 and not collect_metric:
            continue
        if output_name not in out:
            raise ValueError(f"Model does not provide required output {output_name!r}")
        prediction = out[output_name]
        target = torch.as_tensor(
            getattr(batch, target_name), dtype=prediction.dtype, device=prediction.device
        ).reshape_as(prediction)
        weight = _expanded_property_weight(
            batch, target_name, prediction, atomwise=atomwise
        )
        if float(weight.sum().detach().cpu()) <= 0.0:
            continue
        if target_name == "c6" and "dispersion_activity" in out:
            selected = out["dispersion_activity"].reshape(-1)[batch.batch] > 0.
            if coefficient > 0.0 and bool(((weight > 0.) & ~selected).any()):
                raise ValueError("C6 supervision requires active D4 on every labeled structure. "
                                 "For periodic sites select d4_periodic_mode='bj2'.")
            weight = weight * selected.to(weight)
            if not bool((weight > 0.).any()):
                continue
        if coefficient > 0.0:
            if target_name == "bec":
                # As for the other per-atom observations, both engines share
                # the differentiable output bridge. No extra host round trip.
                valid = weight.reshape(len(target), -1) > 0.
                if not bool((torch.isfinite(target.reshape(len(target), -1)) | ~valid).all()):
                    raise FloatingPointError("An active Born charge contains NaN or Inf")
                risk = _born_tensor_loss(prediction, target, weight)
            else:
                risk = _weighted_mse(prediction, target, weight)
            total = total + contribution(target_name, coefficient*risk)
        metrics[target_name] = _masked_mae_statistics(prediction, target, weight)

    waloss_requested = bool(
        float(getattr(cfg, "w_waloss", 0.0)) > 0.0
        or {"orbital_energies", "orbital_couplings"} & requested_metrics
    )
    if (
        waloss_requested
        and _batch_has_label(batch, "orbital_hamiltonian")
        and _batch_has_label(batch, "orbital_eigenvectors")
    ):
        terms = _waloss_terms_for_batch(out, batch, cfg)
        # Cache the decomposed terms for diagnostics/plots.  Only `terms["loss"]`
        # enters optimization; the orbital MAEs remain independent validation
        # observables and cannot be improved by lowering w_waloss itself.
        out["_waloss_terms"] = terms
        if float(getattr(cfg, "w_waloss", 0.0)) > 0.0:
            total = total + contribution("waloss", float(cfg.w_waloss) * terms["loss"])
        graph_weight = terms["sample_weight"]
        metrics["orbital_energies"] = _masked_mae_statistics(
            terms["diagonal_prediction"],
            terms["diagonal_reference"],
            graph_weight,
        )
        metrics["orbital_couplings"] = _masked_mae_statistics(
            terms["off_diagonal_prediction"],
            terms["off_diagonal_reference"],
            graph_weight,
        )

    if "total_charge" in requested_metrics:
        if "charges" not in out:
            raise ValueError("Model does not provide atomic charges for total-charge validation")
        graph_count = _batch_num_graphs(batch)
        predicted_charge = scatter_sum(
            out["charges"], batch.batch, dim_size=graph_count
        ).reshape(-1)
        target_charge = _batch_total_charge(
            batch, graph_count, predicted_charge.dtype
        ).to(device=predicted_charge.device)
        charge_weight = _expanded_property_weight(
            batch, "total_charge", predicted_charge, atomwise=False
        )
        if float(charge_weight.sum().detach().cpu()) > 0.0:
            metrics["total_charge"] = _masked_mae_statistics(
                predicted_charge, target_charge, charge_weight
            )

    if float(cfg.w_di) > 0.0 or bool({"Di", "Di_effective"} & requested_metrics):
        use_effective = (
            hasattr(batch, "Di_effective_weight")
            and float(torch.as_tensor(batch.Di_effective_weight).sum().detach().cpu()) > 0.0
        )
        target_name = "Di_effective" if use_effective else "Di"
        output_name = target_name
        prediction = out[output_name]
        target = torch.as_tensor(
            getattr(batch, target_name), dtype=prediction.dtype, device=prediction.device
        ).reshape_as(prediction)
        weight = _expanded_property_weight(
            batch, target_name, prediction, atomwise=not use_effective
        )
        if float(weight.sum().detach().cpu()) > 0.0:
            if float(cfg.w_di) > 0.0:
                total = total + contribution(target_name, float(cfg.w_di) * _weighted_mse(prediction, target, weight))
            metrics[target_name] = _masked_mae_statistics(prediction, target, weight)

    bec_rule_weight = float(getattr(cfg, "w_bec_sum_rule", 0.0))
    if bec_rule_weight > 0.0 and "bec" in out and _batch_has_label(batch, "bec"):
        graph_count = _batch_num_graphs(batch)
        atom_count = scatter_sum(
            torch.ones(
                (batch.positions.shape[0],),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            ),
            batch.batch,
            dim_size=graph_count,
        )
        bec_sum = scatter_sum(out["bec"], batch.batch, dim_size=graph_count)
        # Divide by sqrt(N), not N: the exact acoustic sum rule remains zero,
        # while stochastic component errors retain comparable scale across cells.
        normalized_sum = bec_sum / torch.sqrt(atom_count.clamp(min=1.0)).view(
            -1, 1, 1
        )
        graph_weight = _graph_label_activity(
            batch, ("bec",), dtype=normalized_sum.dtype
        )
        total = total + contribution("bec_sum_rule", bec_rule_weight * _weighted_mse(
            normalized_sum, torch.zeros_like(normalized_sum), graph_weight))
        metrics["bec_sum_rule"] = _masked_mae_statistics(
            normalized_sum, torch.zeros_like(normalized_sum), graph_weight
        )

    coupling_weight = float(getattr(cfg, "w_coupling_consistency", 0.0))
    if coupling_weight > 0.0 and "coupling_residual" in out:
        activity = _graph_label_activity(
            batch,
            ELECTRIC_COUPLING_LABELS + SPIN_COUPLING_LABELS,
            dtype=out["coupling_residual"].dtype,
        )
        if bool(torch.any(activity > 0.0).detach().cpu()):
            residual = out["coupling_residual"]
            total = total + contribution("coupling_consistency", coupling_weight * _weighted_mse(
                residual, torch.zeros_like(residual), activity))
            metrics["coupling_consistency"] = _masked_mae_statistics(
                residual, torch.zeros_like(residual), activity
            )
    return total, metrics


# --------------------------------------------------------------------------
# AutoSearch.
# Paired one-factor sensitivity screening followed by low-dimensional,
# physics-group local refinement and independent confirmation.
# --------------------------------------------------------------------------


class _AutoSearchMemoryPressureError(MemoryError):
    """Raised only when Auto Research reaches an actual memory-pressure limit."""

def _search_effect_scale(score: float) -> float:
    return max(abs(float(score)), math.ulp(1.0))


def _search_effect_percent(relative: float) -> str:
    return f"{100.0 * relative:+.6g}%" if relative else "0%"
