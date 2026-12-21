

def scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    """Mean-reduce ``src`` along ``dim`` grouped by integer ``index`` (size ``dim_size``)."""
    if dim != 0:
        raise NotImplementedError("scatter_mean supports dim=0 only")
    if index.dtype != torch.long:
        index = index.to(torch.long)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    out = scatter_sum(src=src, index=index, dim=0, dim_size=dim_size)
    ones = torch.ones((index.shape[0],), dtype=src.dtype, device=src.device)
    counts = scatter_sum(src=ones, index=index, dim=0, dim_size=dim_size).clamp(min=1.0)
    if out.ndim == 1:
        return out / counts
    if out.ndim == 2:
        return out / counts.unsqueeze(-1)
    if out.ndim == 3:
        return out / counts.unsqueeze(-1).unsqueeze(-1)
    if out.ndim == 4:
        return out / counts.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    raise NotImplementedError("scatter_mean unsupported out.ndim (expected 1..4)")


def _reshape_batched_cell(cell: torch.Tensor, num_graphs: int) -> torch.Tensor:
    if cell.ndim == 2:
        if cell.shape == (3, 3):
            return cell.unsqueeze(0).expand(int(num_graphs), 3, 3)
        if cell.shape[1] == 3 and cell.shape[0] == 3 * int(num_graphs):
            return cell.view(int(num_graphs), 3, 3)
        raise ValueError(
            f"Unexpected cell shape {tuple(cell.shape)} for num_graphs={int(num_graphs)}; "
            "expected (3,3) or (3*num_graphs,3)."
        )
    if cell.ndim == 3:
        if cell.shape != (int(num_graphs), 3, 3):
            raise ValueError(
                f"Unexpected 3D cell shape {tuple(cell.shape)} for num_graphs={int(num_graphs)}; "
                "expected (num_graphs,3,3)."
            )
        return cell
    raise ValueError(f"Unexpected cell.ndim={int(cell.ndim)}; expected 2 or 3.")


def minimal_image_relative_positions(
    *, positions: torch.Tensor, center: torch.Tensor, batch: torch.Tensor,
    cell: torch.Tensor, pbc: Optional[torch.Tensor], num_graphs: int
) -> torch.Tensor:
    """Compute periodic minimum-image displacements relative to per-graph reference centers."""
    rel = positions - center[batch]
    if pbc is None:
        return rel
    cell_b = _reshape_batched_cell(cell, int(num_graphs)).to(device=positions.device, dtype=positions.dtype)
    pbc_b = _as_bool_tensor(pbc, device=positions.device)
    if pbc_b is None:
        return rel
    if pbc_b.ndim == 1:
        pbc_b = pbc_b.reshape(-1, 3)
    if pbc_b.shape[0] != int(num_graphs):
        pbc_b = pbc_b.expand(int(num_graphs), 3)
    if not bool(pbc_b.any().item()):
        return rel
    # A 1D/2D graph may carry a rank-deficient cell (zero vacuum rows), and a
    # mixed batch may contain a 0D graph whose cell is exactly zero. Keep the
    # non-periodic graphs untouched and use a pseudo-inverse for the periodic
    # rows so the minimum-image shift never inverts a singular matrix.
    active_graphs = pbc_b.any(dim=-1)
    eye = torch.eye(3, dtype=positions.dtype, device=positions.device)
    safe_cell = torch.where(active_graphs[:, None, None], cell_b, eye)
    singular = torch.linalg.det(safe_cell).abs() <= 1e-10
    exact = torch.linalg.inv(torch.where(singular[:, None, None], eye, safe_cell))
    if positions.device.type == "mps":
        # torch.where would still execute an unsupported full-batch SVD.
        # Only singular cells need an explicit CPU pseudoinverse. Integer
        # image selection is locally constant and has no strain derivative.
        inv_cell = exact
        if bool(singular.any()):
            inv_cell = exact.clone()
            inv_cell[singular] = torch.linalg.pinv(safe_cell[singular].detach().cpu()).to(positions)
    else:
        inv_cell = torch.where(singular[:, None, None],
                               torch.linalg.pinv(safe_cell), exact)
    frac = torch.einsum("ni,nij->nj", rel, inv_cell[batch])
    pbc_a = pbc_b[batch].to(dtype=positions.dtype)
    frac = torch.round(frac) * pbc_a
    wrapped = rel - torch.einsum("ni,nij->nj", frac, safe_cell[batch])
    return torch.where(active_graphs[batch][:, None], wrapped, rel)


def _weighted_mse(pred: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
    if weight is None:
        return torch.mean((pred - target) ** 2)
    expanded = weight.to(device=pred.device, dtype=pred.dtype)
    while expanded.ndim < pred.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(pred)
    active = expanded > 0.0
    if not bool(torch.any(active).detach().cpu()):
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    if not bool(torch.isfinite(target[active]).all().detach().cpu()):
        raise FloatingPointError("An active MSE target contains NaN or Inf")
    difference = pred[active] - target[active]
    active_weight = expanded[active]
    return torch.sum(difference * difference * active_weight) / torch.sum(
        active_weight
    ).clamp(min=1e-12)


def wavefunction_alignment_loss(
    predicted_hamiltonian: torch.Tensor,
    reference_hamiltonian: torch.Tensor,
    reference_eigenvectors: torch.Tensor,
    *,
    diagonal_weight: float = 1.0,
    off_diagonal_weight: float = 1.0,
    sample_weight: Optional[torch.Tensor] = None,
    validate_reference: bool = True,
    matrix_atol: float = WALOSS_MATRIX_ATOL,
) -> Dict[str, torch.Tensor]:
    """Evaluate the proposal's wavefunction-alignment loss (WALoss).

    Physical problem
    ----------------
    Matrix entries of an electronic Hamiltonian are gauge-dependent.  A direct
    element-wise MSE does not distinguish an orbital-energy shift from a change
    in orbital mixing, and near-degenerate eigenvectors may rotate strongly
    under a small operator perturbation.  WALoss evaluates the prediction in a
    physically identified reference eigenspace instead.

    Definition
    ----------
    ``reference_eigenvectors`` stores ``U_ref`` by columns.  For every graph,

    ``H_pred_aligned = U_ref^H @ H_pred @ U_ref``

    ``H_ref_aligned  = U_ref^H @ H_ref  @ U_ref``.

    A valid reference eigensystem makes ``H_ref_aligned`` diagonal.  The
    diagonal loss measures orbital-energy error.  The strict upper triangle
    measures residual mixing/coupling in the reference eigenspace and avoids
    double-counting Hermitian pairs.  Both components are divided by their own
    number of active entries, so the O(K^2) coupling population cannot dominate
    the O(K) energy population merely through multiplicity.

    Gradient and PINN interpretation
    --------------------------------
    The predicted matrix is symmetrized and transformed with *fixed reference
    data*.  No eigensolver is applied to ``H_pred`` and no gradient passes
    through ``U_ref``.  The differentiable path is therefore the two basis
    products followed by the Hamiltonian readout and shared Response features.
    This is the physics-informed constraint meant by the proposal: operator
    symmetry, a valid reference eigenproblem, and losses on spectral/mixing
    quantities.  It is not a real-space Schrodinger or Kohn-Sham PDE residual.

    Gauge and model limits
    ----------------------
    A common unitary rotation of ``H_pred``, ``H_ref``, and ``U_ref`` leaves the
    scalar loss unchanged.  That invariance does not repair unrelated per-row
    gauges: the dataset must already share one ordered orbital/Wannier subspace,
    energy reference, spin/k-point convention, and electronic-structure method.
    Degenerate manifolds require an upstream stable subspace gauge because this
    implementation compares supplied vectors rather than gauge-free projectors.
    The primitive accepts complex-Hermitian tensors; the current canonical data
    writer and model head are restricted to real-symmetric matrices.

    Args:
        predicted_hamiltonian: ``(B, K, K)`` learned electronic matrices.
        reference_hamiltonian: Paired reference matrices in the same raw basis.
        reference_eigenvectors: Reference eigenvectors by columns.
        diagonal_weight: Internal weight for orbital-energy MSE.
        off_diagonal_weight: Internal weight for orbital-mixing/coupling MSE.
        sample_weight: Optional non-negative graph mask/weight of shape ``(B,)``.
        validate_reference: Recheck Hermiticity, orthonormality, and the
            reference eigenproblem.  Training disables this only after ingestion
            has applied the same checks once.
        matrix_atol: Absolute base tolerance for reference validation.

    Returns:
        Total/component losses, component MAEs, aligned values used by validation
        plots (magnitudes for complex tensors), and the effective per-graph
        mask.  ``loss`` is multiplied by the outer ``w_waloss`` only in the
        multi-task trainer.
    """
    predicted = torch.as_tensor(predicted_hamiltonian)
    reference = torch.as_tensor(
        reference_hamiltonian, device=predicted.device, dtype=predicted.dtype
    )
    eigenvectors = torch.as_tensor(
        reference_eigenvectors, device=predicted.device, dtype=predicted.dtype
    )
    if predicted.ndim == 2:
        predicted = predicted.unsqueeze(0)
    if reference.ndim == 2:
        reference = reference.unsqueeze(0)
    if eigenvectors.ndim == 2:
        eigenvectors = eigenvectors.unsqueeze(0)
    if (
        predicted.ndim != 3
        or predicted.shape[-1] != predicted.shape[-2]
        or predicted.shape[-1] <= 0
    ):
        raise ValueError(
            "predicted_hamiltonian must have shape (batch, K, K), got "
            f"{tuple(predicted.shape)}"
        )
    if reference.shape != predicted.shape or eigenvectors.shape != predicted.shape:
        raise ValueError(
            "WALoss tensors must share shape (batch, K, K): "
            f"pred={tuple(predicted.shape)} H_ref={tuple(reference.shape)} "
            f"U_ref={tuple(eigenvectors.shape)}"
        )
    if not bool(torch.isfinite(reference).all().detach().cpu()):
        raise ValueError("reference_hamiltonian contains NaN or Inf")
    if not bool(torch.isfinite(eigenvectors).all().detach().cpu()):
        raise ValueError("reference_eigenvectors contains NaN or Inf")
    if not math.isfinite(float(diagonal_weight)) or float(diagonal_weight) < 0.0:
        raise ValueError("WALoss diagonal_weight must be finite and non-negative")
    if not math.isfinite(float(off_diagonal_weight)) or float(off_diagonal_weight) < 0.0:
        raise ValueError("WALoss off_diagonal_weight must be finite and non-negative")
    if float(diagonal_weight) == 0.0 and float(off_diagonal_weight) == 0.0:
        raise ValueError("At least one WALoss component weight must be positive")

    # U_ref is fixed supervision.  Computing the reference transform outside
    # the learned path makes the exact physical target explicit and auditable.
    adjoint = reference.mH
    aligned_reference = eigenvectors.mH @ reference @ eigenvectors
    if validate_reference:
        tolerance = float(matrix_atol)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("matrix_atol must be finite and greater than zero")
        hermitian_residual = torch.max(torch.abs(reference - adjoint)).detach()
        identity = torch.eye(
            predicted.shape[-1], dtype=predicted.dtype, device=predicted.device
        ).expand(predicted.shape[0], -1, -1)
        orthogonality_residual = torch.max(
            torch.abs(eigenvectors.mH @ eigenvectors - identity)
        ).detach()
        if float(hermitian_residual.cpu()) > tolerance:
            raise ValueError(
                "reference_hamiltonian is not Hermitian within "
                f"atol={tolerance:g}"
            )
        if float(orthogonality_residual.cpu()) > tolerance:
            raise ValueError(
                "reference_eigenvectors are not orthonormal within "
                f"atol={tolerance:g}"
            )
        aligned_diagonal = torch.diag_embed(
            torch.diagonal(aligned_reference, dim1=-2, dim2=-1)
        )
        diagonalization_residual = torch.max(
            torch.abs(aligned_reference - aligned_diagonal)
        ).detach()
        reference_scale = max(
            1.0, float(torch.max(torch.abs(reference)).detach().cpu())
        )
        if float(diagonalization_residual.cpu()) > tolerance * reference_scale:
            raise ValueError(
                "reference_eigenvectors do not diagonalize "
                "reference_hamiltonian within "
                f"atol={tolerance:g} (scaled limit="
                f"{tolerance * reference_scale:.6g})"
            )

    # Enforce the Hermitian operator class by construction of the loss.  The
    # current head is already exactly symmetric, but this projection keeps the
    # public primitive safe for custom differentiable predictors.
    predicted = 0.5 * (predicted + predicted.mH)
    aligned_prediction = eigenvectors.mH @ predicted @ eigenvectors
    diagonal_prediction = torch.diagonal(
        aligned_prediction, dim1=-2, dim2=-1
    )
    diagonal_reference = torch.diagonal(
        aligned_reference, dim1=-2, dim2=-1
    )
    dimension = int(predicted.shape[-1])
    # Use i < j only.  For a Hermitian matrix H_ji is the conjugate of H_ij, so
    # including both triangles would count every physical coupling twice.
    upper = torch.triu_indices(
        dimension, dimension, offset=1, device=predicted.device
    )
    off_prediction = aligned_prediction[:, upper[0], upper[1]]
    off_reference = aligned_reference[:, upper[0], upper[1]]

    if sample_weight is None:
        graph_weight = torch.ones(
            (predicted.shape[0],),
            dtype=predicted.real.dtype,
            device=predicted.device,
        )
    else:
        graph_weight = torch.as_tensor(
            sample_weight,
            dtype=predicted.real.dtype,
            device=predicted.device,
        ).reshape(-1)
        if graph_weight.shape[0] != predicted.shape[0]:
            raise ValueError(
                "sample_weight must have one value per Hamiltonian, got "
                f"{tuple(graph_weight.shape)} for batch={predicted.shape[0]}"
            )
    if not bool(torch.isfinite(graph_weight).all().detach().cpu()):
        raise ValueError("WALoss sample weights must be finite")
    if bool(torch.any(graph_weight < 0.0).detach().cpu()):
        raise ValueError("WALoss sample weights cannot be negative")

    def weighted_component(
        prediction: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Expanding the graph mask over only this component population makes the
        # denominator sum_g m_g*d_component.  Diagonal and coupling losses are
        # therefore comparable across K and across partially labeled batches.
        if prediction.shape[-1] == 0:
            zero = torch.zeros(
                (), dtype=predicted.real.dtype, device=predicted.device
            )
            return zero, zero
        expanded = graph_weight.view(-1, 1).expand_as(prediction.real)
        denominator = torch.sum(expanded).clamp(min=1e-12)
        difference = prediction - target
        squared = torch.abs(difference) ** 2
        absolute = torch.abs(difference)
        return (
            torch.sum(squared * expanded) / denominator,
            torch.sum(absolute * expanded) / denominator,
        )

    diagonal_loss, diagonal_mae = weighted_component(
        diagonal_prediction, diagonal_reference
    )
    off_diagonal_loss, off_diagonal_mae = weighted_component(
        off_prediction, off_reference
    )
    total = (
        float(diagonal_weight) * diagonal_loss
        + float(off_diagonal_weight) * off_diagonal_loss
    )
    metric_diagonal_prediction = (
        torch.abs(diagonal_prediction)
        if torch.is_complex(diagonal_prediction)
        else diagonal_prediction
    )
    metric_diagonal_reference = (
        torch.abs(diagonal_reference)
        if torch.is_complex(diagonal_reference)
        else diagonal_reference
    )
    metric_off_prediction = (
        torch.abs(off_prediction) if torch.is_complex(off_prediction) else off_prediction
    )
    metric_off_reference = (
        torch.abs(off_reference) if torch.is_complex(off_reference) else off_reference
    )
    return {
        "loss": total,
        "diagonal_loss": diagonal_loss,
        "off_diagonal_loss": off_diagonal_loss,
        "diagonal_mae": diagonal_mae,
        "off_diagonal_mae": off_diagonal_mae,
        "diagonal_prediction": metric_diagonal_prediction,
        "diagonal_reference": metric_diagonal_reference,
        "off_diagonal_prediction": metric_off_prediction,
        "off_diagonal_reference": metric_off_reference,
        "sample_weight": graph_weight,
    }


def _weighted_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor],
    *,
    delta: float,
) -> torch.Tensor:
    """Weighted Huber loss scaled to match MSE in the quadratic region."""
    threshold = float(delta)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Huber delta must be finite and greater than zero")
    if weight is None:
        absolute = torch.abs(pred - target)
        values = torch.where(
            absolute <= threshold,
            absolute * absolute,
            2.0 * threshold * absolute - threshold * threshold,
        )
        return torch.mean(values)
    expanded = weight.to(device=pred.device, dtype=pred.dtype)
    while expanded.ndim < pred.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(pred)
    active = expanded > 0.0
    if not bool(torch.any(active).detach().cpu()):
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    if not bool(torch.isfinite(target[active]).all().detach().cpu()):
        raise FloatingPointError("An active Huber target contains NaN or Inf")
    absolute = torch.abs(pred[active] - target[active])
    values = torch.where(
        absolute <= threshold,
        absolute * absolute,
        2.0 * threshold * absolute - threshold * threshold,
    )
    active_weight = expanded[active]
    return torch.sum(values * active_weight) / torch.sum(active_weight).clamp(min=1e-12)


def _configured_huber_or_mse(pred, target, weight, cfg, setting):
    delta = float(getattr(cfg, setting))
    if not math.isfinite(delta) or delta < 0.:
        raise ValueError(f"{setting} must be finite and nonnegative")
    if delta == 0.:
        return _weighted_mse(pred, target, weight)
    return _weighted_huber(pred, target, weight, delta=delta)


def _configured_energy_loss(pred, target, weight, cfg):
    return _configured_huber_or_mse(pred, target, weight, cfg, "energy_huber_delta")


def _mechanical_norm_loss(pred, target, weight, *, shear=0, delta=None):
    """MSE or radial Huber in an orthonormal Cartesian / Mandel basis.

    One confidence per atom or stress block. The crossover is an RMS in
    the original physical units. Do not choose a different influence
    function when a large residual happens to point along a lattice axis.
    """
    w = pred.new_ones(len(pred)) if weight is None else weight.to(pred).reshape(-1)
    if w.numel() not in (1, len(pred)):
        raise ValueError("Expected one confidence per mechanical vector or tensor")
    w = w.expand(len(pred))
    active = w > 0.
    clean = torch.where(active[:, None], target, 0.)
    if not bool((torch.isfinite(w).all() & torch.isfinite(clean).all()).detach().cpu()):
        raise FloatingPointError("Nonfinite mechanical confidence or active observation")
    residual = torch.where(active[:, None], pred, 0.)-clean
    if shear:
        # Off-diagonal entries occur twice in A:B. Reporting uses the
        # unchanged tensor components, including the unscaled shear.
        residual = torch.cat((residual[:, :-shear], math.sqrt(2.)*residual[:, -shear:]), dim=1)
    ms = residual.square().mean(1)
    if delta is not None:
        if not math.isfinite(delta) or delta <= 0.:
            raise ValueError("Mechanical Huber delta must be finite and positive")
        # Flat branch of sqrt is never evaluated at its singular point.
        square = delta*delta
        ms = torch.where(ms <= square, ms, 2.*delta*torch.sqrt(ms.clamp_min(square))-square)
    w = torch.where(active, w, 0.)
    return (w*ms).sum()/w.sum().clamp_min(1.e-12)


def _configured_force_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor],
    cfg: "TrainConfig",
) -> torch.Tensor:
    scale = float(getattr(cfg, "force_residual_scale", 1.))
    if not math.isfinite(scale) or scale <= 0.:
        raise ValueError("force_residual_scale must be finite and positive")
    pred, target = pred / scale, target / scale
    loss_name = str(getattr(cfg, "force_loss", _train_config_default("force_loss"))).strip().lower()
    if loss_name == "mse":
        return _weighted_mse(pred, target, weight)
    if loss_name == "huber":
        return _mechanical_norm_loss(
            pred, target, weight,
            delta=float(getattr(cfg, "force_huber_delta", _train_config_default("force_huber_delta"))) / scale,
        )
    raise ValueError(f"Unsupported force_loss={loss_name!r}; expected 'mse' or 'huber'")


def _symmetric_tensor_components(tensor: torch.Tensor) -> torch.Tensor:
    """Return six independent symmetric components in ASE Voigt order."""
    value = 0.5 * (tensor + tensor.transpose(-1, -2))
    return torch.stack(
        (
            value[..., 0, 0],
            value[..., 1, 1],
            value[..., 2, 2],
            value[..., 1, 2],
            value[..., 0, 2],
            value[..., 0, 1],
        ),
        dim=-1,
    )


def _configured_stress_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor],
    cfg: "TrainConfig",
) -> torch.Tensor:
    scale = float(getattr(cfg, "stress_residual_scale", 1.))
    if not math.isfinite(scale) or scale <= 0.:
        raise ValueError("stress_residual_scale must be finite and positive")
    prediction = _symmetric_tensor_components(pred) / scale
    reference = _symmetric_tensor_components(target) / scale
    loss_name = str(getattr(cfg, "stress_loss", _train_config_default("stress_loss"))).strip().lower()
    if loss_name == "mse":
        return _mechanical_norm_loss(prediction, reference, weight, shear=3)
    if loss_name == "huber":
        return _mechanical_norm_loss(
            prediction, reference, weight, shear=3,
            delta=float(getattr(cfg, "stress_huber_delta", _train_config_default("stress_huber_delta"))) / scale,
        )
    raise ValueError(
        f"Unsupported stress_loss={loss_name!r}; expected 'mse' or 'huber'"
    )


# Reduced-dimension stress supervision
# ------------------------------------
# The conservative heads emit three mutually exclusive stresses: ``stress``
# (eV/Angstrom^3) on fully periodic cells, ``stress_sheet`` (N/m) on
# pbc.sum()==2 sheets and ``stress_wire`` (eV/Angstrom) on pbc.sum()==1
# wires; the other two are exact zeros on each graph. Each label is therefore
# weighted by the dimension mask of its own head, so a 1D/2D graph never
# compares a zero 3D prediction to a nonzero label. The strain projector
# only deforms periodic directions, so a sheet stress is determined on its
# in-plane block (uu, vv, uv) and a wire stress on its axial component; the
# loss uses exactly those components, rotated into the cell's own frame.
_DIMENSIONAL_STRESS_TARGETS: Tuple[str, ...] = ("stress_sheet", "stress_wire")
_STRESS_BALANCE_LABELS = ("forces", "stress", *_DIMENSIONAL_STRESS_TARGETS)


def _volume_stress_mask(batch: Any, like: torch.Tensor) -> torch.Tensor:
    """1 on graphs whose ``stress`` head is defined (pbc all True, V > 0)."""
    pbc = getattr(batch, "pbc", None)
    cell = getattr(batch, "cell", None)
    if pbc is None or cell is None:
        return torch.ones(like.shape[0], dtype=like.dtype, device=like.device)
    pbc = torch.as_tensor(pbc, device=like.device).reshape(-1, 3).bool()
    cells = torch.as_tensor(cell, dtype=like.dtype, device=like.device).reshape(-1, 3, 3)
    volume = torch.linalg.det(cells).abs()
    eligible = pbc.all(dim=-1) & torch.isfinite(volume) & (volume > 1e-10)
    return eligible.to(like.dtype)
