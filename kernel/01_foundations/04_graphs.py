

# ══════════════════════════════════════════════════════════════════════════
# SECTION: Core Data Structures — AtomicNumberTable, Configuration, AtomicData
# Bridge between parsed raw frames and PyG graph objects fed to the GNN.
# ══════════════════════════════════════════════════════════════════════════

class AtomicNumberTable:
    """Bidirectional mapping between atomic numbers and contiguous integer indices.

    The GNN embedding layer uses 0-based indices rather than atomic numbers
    directly (which can be sparse up to Z=118).  This table defines the
    mapping for the species present in the training dataset.

    Attributes:
        zs:          Ordered list of unique atomic numbers (e.g. [1, 6, 8]).
        z_to_index:  Dict mapping Z → contiguous index.
    """
    def __init__(self, zs: Sequence[int]):
        self.zs = [int(z) for z in zs]
        self.z_to_index = {int(z): i for i, z in enumerate(self.zs)}
    def __len__(self) -> int:
        return len(self.zs)


def _fast_nonperiodic_neighborhood(
    positions: np.ndarray,
    cutoff: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a deterministic directed neighbor list without ASE overhead."""
    coordinates = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    atom_count = int(coordinates.shape[0])
    if atom_count <= 1:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
        )
    if atom_count <= 512 or _SciPyKDTree is None:
        # The exact vectorized path is faster for typical atomistic structures
        # and makes the cutoff decision directly in float64 with no candidates.
        delta = coordinates[:, None, :] - coordinates[None, :, :]
        distance2 = np.einsum("ijk,ijk->ij", delta, delta)
        undirected = np.argwhere(
            np.triu(distance2 < float(cutoff) ** 2, k=1)
        ).astype(np.int64, copy=False)
    else:
        candidates = _SciPyKDTree(coordinates).query_pairs(
            np.nextafter(float(cutoff), math.inf),
            eps=0.0,
            output_type="ndarray",
        )
        candidates = np.asarray(candidates, dtype=np.int64).reshape(-1, 2)
        if candidates.size:
            # Recheck candidates in float64 with the same strict cutoff rule as
            # ASE. KD-tree only accelerates discovery; it never decides labels.
            delta = coordinates[candidates[:, 0]] - coordinates[candidates[:, 1]]
            distance2 = np.einsum("ij,ij->i", delta, delta)
            undirected = candidates[distance2 < float(cutoff) ** 2]
        else:
            undirected = candidates
    if undirected.size == 0:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
        )
    order = np.lexsort((undirected[:, 1], undirected[:, 0]))
    undirected = undirected[order]
    sources = np.concatenate([undirected[:, 0], undirected[:, 1]])
    destinations = np.concatenate([undirected[:, 1], undirected[:, 0]])
    directed_order = np.lexsort((destinations, sources))
    edge_index = np.stack(
        [sources[directed_order], destinations[directed_order]], axis=0
    ).astype(np.int64, copy=False)
    shifts = np.zeros((edge_index.shape[1], 3), dtype=np.float64)
    return edge_index, shifts


@dataclass
class Configuration:
    """Intermediate data object holding geometry + labels for one molecular configuration.

    Sits between raw ``ExtXYZFrame`` (disk I/O) and ``AtomicData`` (graph object).
    Provides a clean interface for dataset subsetting and train/val splitting without
    triggering expensive neighbor-list computation.

    Attributes:
        atomic_numbers:    Integer Z values, shape (N,).
        positions:         Cartesian positions in Angstroms, shape (N, 3).
        properties:        Dict of physical labels (energy, forces, field, dipole, …).
        property_weights:  Dict of per-label training weights (0 = label absent).
        cell:              Lattice matrix (3, 3); None interpreted as aperiodic.
        pbc:               Periodic boundary flags (x, y, z).
        weight:            Overall sample weight (default 1.0).
        config_type:       Human-readable tag (e.g. "Default", "transition_state").
        head:              Multi-head training target identifier (default "Default").
    """
    atomic_numbers: np.ndarray
    positions: np.ndarray
    properties: Dict[str, Any]
    property_weights: Dict[str, float]
    cell: Optional[np.ndarray] = None
    pbc: Tuple[bool, bool, bool] = (False, False, False)
    weight: float = 1.0
    config_type: str = "Default"
    head: str = "Default"


def _sheet_mandel_basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return the rank-2 Mandel basis (uu, vv, (uv + vu)/sqrt(2)) of a plane."""
    shear = (np.outer(u, v) + np.outer(v, u)) / math.sqrt(2.0)
    return np.stack((np.outer(u, u), np.outer(v, v), shear))


def _sheet_label_frame(handle, dataset, row):
    """Per-structure orthonormal rows override a shared label attribute."""
    key = "metadata/stiffness_sheet_frame"
    if key in handle:
        return handle[key][row]
    return dataset.attrs.get("stiffness_sheet_frame", dataset.attrs.get("mandel_axes"))


def _stiffness_sheet_to_model_frame(value: Any, cell: Any, pbc: Any, mask=None, *, frame=None):
    """Transport the local fourth-rank tensor in orthonormal Mandel coordinates.

    The label axes are two tangent Cartesian rows. They must rotate with the
    cell, including under reflections. 'lattice' is the Gram-Schmidt frame of
    the ordered periodic rows. Historical flat labels use Cartesian x, y.
    M_ab = <B_model_a, B_label_b> implicitly lifts and projects all four
    indices, including the sqrt(2) shear on each side, without a 3^4 array.
    """
    tensor = np.asarray(value, dtype=float).reshape(3, 3)
    if mask is not None:
        # C_AB and C_BA are the same mixed derivative. A triangular
        # measurement supplies one value, two measurements are averaged.
        tensor, mask = _clean_masked_label(tensor, mask)
        copies = mask.astype(int) + mask.T.astype(int)
        tensor = (tensor + tensor.T) / np.maximum(copies, 1)
        mask = copies > 0
    rows = np.asarray(cell, dtype=float).reshape(3, 3)
    flags = np.asarray(pbc, dtype=bool).reshape(3)
    active = flags & (np.linalg.norm(rows, axis=-1) > 1e-8)
    selected = np.flatnonzero(active)
    if selected.size != 2 or not np.isfinite(tensor).all():
        return np.zeros((3, 3)), False
    first, second = rows[selected[0]], rows[selected[1]]
    cross = np.cross(first, second)
    area = float(np.linalg.norm(cross))
    if area <= 1e-12:
        return np.zeros((3, 3)), False
    normal = cross / area
    plane_u = first / max(float(np.linalg.norm(first)), 1e-8)
    orthogonal = second - float(np.dot(second, plane_u)) * plane_u
    plane_v = orthogonal / max(float(np.linalg.norm(orthogonal)), 1e-8)
    model_basis = _sheet_mandel_basis(plane_u, plane_v)
    if frame is None:
        frame = "cartesian_xy"
        if abs(abs(float(normal[2])) - 1.0) > 1e-8:
            warnings.warn("Tilted stiffness_sheet without stiffness_sheet_frame. Assuming lattice Mandel axes. "
                          "Supply the rotated label axes for Cartesian data.", stacklevel=2)
            frame = "lattice"
    if isinstance(frame, bytes):
        frame = frame.decode()
    if isinstance(frame, str):
        name = frame.strip().lower()
        if name == "lattice":
            transform = np.eye(3)
        elif name in ("xy", "cartesian_xy"):
            if abs(abs(float(normal[2])) - 1.) > 1.e-8:
                raise ValueError("Cartesian xy is not tangent. Rotate the two stiffness_sheet_frame axes with the cell.")
            transform = np.einsum("aij,bij->ab", model_basis, _sheet_mandel_basis(*np.eye(3)[:2]))
        else:
            raise ValueError("stiffness_sheet_frame needs lattice, cartesian_xy or two Cartesian unit rows")
    else:
        axes = np.asarray(frame, dtype=float).reshape(-1, 3)
        if (axes.shape != (2, 3) or not np.isfinite(axes).all() or
                np.max(np.abs(axes @ axes.T - np.eye(2))) > 1.e-6 or np.max(np.abs(axes @ normal)) > 1.e-6):
            raise ValueError("stiffness_sheet_frame needs two orthonormal rows tangent to the periodic plane")
        # Nearest O(2) matrix removes float32 input drift without choosing handedness.
        left, _, right = np.linalg.svd(axes @ np.stack((plane_u, plane_v)).T)
        u, v = (left @ right) @ np.stack((plane_u, plane_v))
        transform = np.einsum("aij,bij->ab", model_basis, _sheet_mandel_basis(u, v))
    symmetric = 0.5 * (tensor + tensor.T)
    rotated = transform @ symmetric @ transform.T
    if mask is None:
        return rotated, True
    dependencies = np.abs(transform) > 1e-12
    missing = ~(mask & mask.T)
    observed = ~(dependencies @ missing @ dependencies.T)
    return _clean_masked_label(rotated, observed)


# Graph-level targets of the five supplementary readouts. Each one is
# stored as ``(1, ...)`` with an element mask ``<name>_mask`` of the same
# shape, so a structure may carry any subset of them.
_SUPPLEMENT_GRAPH_LABELS: Dict[str, Tuple[int, ...]] = {
    "ionic_polarizability_reduced": (3, 3),
    "relaxed_polarizability_reduced": (3, 3),
    "stiffness_sheet": (3, 3),
    "exciton_binding": (),
    "binding_energy_areal": (),
}


# Optional second mean-field reference, e.g. scalar IPA optics with spinor
# bands. Both axes are separately ordered. Neither is a quasiparticle shift.
_IPA_LABELS = {"ipa_band_gap": "ipa_band_gap_ev", "ipa_direct_gap": "ipa_direct_gap_ev"}
_TRANSITION_LABELS = {"direct_gap": "direct_gap_ev", "qp_direct_gap": "qp_direct_gap_ev", **_IPA_LABELS}
_COMPONENT_GRAPH_LABELS = {"static_polarizability_reduced": (3, 3), **_SUPPLEMENT_GRAPH_LABELS,
                           **dict.fromkeys(_TRANSITION_LABELS, ())}
_SPECTRAL_CHANNELS = ("rpa", "bse", "shg")
# Interband independent-particle polarizability is a separate observable.
# Never reinterpret a legacy "rpa" archive as unscreened data.
_SUPERVISED_SPECTRA = (*_SPECTRAL_CHANNELS, "ipa")
_EXTXYZ_RESPONSE_FIELDS = tuple(
    name + suffix
    for name in (*_COMPONENT_GRAPH_LABELS, "band_gap", "optical_gap", "egap",
                 *(channel + "_spectrum" for channel in _SUPERVISED_SPECTRA))
    for suffix in ("", "_mask", "_weight")
) + tuple(channel + "_energy" for channel in _SUPERVISED_SPECTRA) + (
    "rpa_interband_only", "linear_retarded_eta_ev", "static_from_linear_spectrum",
    "bse_native_axis", "bse_resonant_eta_ev", "bse_resonant_reference", "shg_observation_gain", "shg_retarded_eta_ev", "gap_method", "stress", "stress_weight",
    "stress_sheet", "stress_sheet_weight", "stress_wire", "stress_wire_weight", "stiffness_sheet_frame",
)


def _clean_masked_label(value, mask):
    """Return owned values and observed bits in the same tensor frame."""
    values = np.asarray(value)
    observed = np.asarray(mask)
    if not np.isfinite(observed).all():
        raise ValueError("Nonfinite observation mask")
    if observed.shape != values.shape:
        if observed.size == values.size:
            observed = observed.reshape(values.shape)
        elif observed.ndim and observed.shape == values.shape[:observed.ndim]:
            observed = observed.reshape(observed.shape + (1,) * (values.ndim - observed.ndim))
        elif values.shape[-1:] == (2,) and observed.shape == values.shape[1:-1]:
            observed = observed[..., None]
    valid = np.array(np.broadcast_to(observed > 0, values.shape), dtype=bool, copy=True)
    valid &= np.isfinite(values)
    return np.where(valid, values, 0).astype(values.dtype, copy=False), valid


def _set_energy_label(data, energy):
    """Keep the low word of a measured energy before casting the graph to FP32."""
    value = float(energy)
    data.energy = torch.tensor(value, dtype=torch.get_default_dtype())
    high = float(data.energy)
    data.energy_tail = data.energy.new_tensor(value - high if math.isfinite(high) else 0.)


def _validate_polarization_origins(value, count, pbc):
    """Fractional translations on the periodic sublattice, one row per atom."""
    array = np.asarray(value)
    if array.shape != (count, 3) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"polarization_origins must be a finite real array of shape ({count}, 3)")
    axes = np.asarray(pbc, dtype=bool).reshape(3)
    if np.any(array[:, ~axes] != 0.):
        raise ValueError("polarization_origins must vanish along nonperiodic cell rows")
    return array.astype(float, copy=False)


def _set_polarization_origins(data, props, pbc):
    """An explicit zero origin selects the input cell. Missing origins use open directions."""
    active = "polarization_origins" in props
    data.has_polarization_origins = torch.tensor([active], dtype=torch.bool)
    if active:
        origins = _validate_polarization_origins(props["polarization_origins"], data.num_nodes, pbc)
        data.polarization_origins = data.positions.new_tensor(origins)
    else:
        data.polarization_origins = torch.zeros_like(data.positions)


class AtomicData(_TGData):
    """PyG graph object consumed directly by the model.

    This container sits at the final step of the data pipeline:
        ExtXYZFrame / Configuration -> AtomicData -> Batched PyG graph

    In addition to geometry and graph connectivity, it stores all supervised
    labels and their per-target weights so the training loop can assemble the
    multi-objective loss without any extra bookkeeping.
    """

    @staticmethod
    def from_config(
        cfg: Configuration,
        *,
        z_table: AtomicNumberTable,
        cutoff: float,
        topology: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "AtomicData":
        cell_np = np.asarray(cfg.cell if cfg.cell is not None else np.eye(3) * 100.0, dtype=float).reshape(3, 3).copy()
        if topology is None:
            edge_index_np, shifts_np = _configuration_neighbor_topology(
                cfg, cutoff=float(cutoff), cell=cell_np
            )
        else:
            edge_index_np, shifts_np = topology
        edge_index = torch.tensor(
            np.asarray(edge_index_np, dtype=np.int64), dtype=torch.long
        )
        shifts = torch.tensor(
            np.asarray(shifts_np, dtype=float), dtype=torch.get_default_dtype()
        )
        atom_types = torch.tensor([z_table.z_to_index[int(z)] for z in cfg.atomic_numbers], dtype=torch.long)

        cell = cell_np
        data = AtomicData(
            positions=torch.tensor(np.asarray(cfg.positions, dtype=float), dtype=torch.get_default_dtype()),
            atom_types=atom_types,
            atomic_numbers=torch.tensor(
                np.asarray(cfg.atomic_numbers, dtype=np.int64), dtype=torch.long
            ),
            edge_index=edge_index,
            shifts=shifts,
            cell=torch.tensor(cell, dtype=torch.get_default_dtype()),
            pbc=torch.tensor(np.asarray(cfg.pbc, dtype=bool), dtype=torch.bool).view(1, 3),
        )
        data.num_nodes = int(atom_types.numel())

        props = dict(cfg.properties or {})
        wts = dict(cfg.property_weights or {})
        _set_polarization_origins(data, props, cfg.pbc)
        data.group_id = str(props.get("group_id", "unknown"))
        data.sample_id = str(props.get("sample_id", data.group_id))
        data.parent_id = str(props.get("parent_id") or data.group_id)
        data.configuration_type = str(props.get("configuration_type") or props.get("config_type") or cfg.config_type)
        data.dataset_role = str(props.get("dataset_role", "unknown"))
        data.energy_reference = str(props.get("energy_reference", ""))
        data.elastic_ion_mode = str(props.get("elastic_ion_mode") or "auto").strip().lower()

        has_energy = "energy" in props
        has_forces = "forces" in props
        has_stress = "stress" in props
        _set_energy_label(data, props.get("energy", 0.0))
        data.forces = torch.tensor(
            np.asarray(props.get("forces", np.zeros((int(data.num_nodes), 3))), dtype=float),
            dtype=torch.get_default_dtype(),
        ).reshape(int(data.num_nodes), 3)

        has_field = "field" in props
        if has_field:
            data.field = torch.tensor(np.asarray(props["field"], dtype=float), dtype=torch.get_default_dtype()).view(1, 3)
        else:
            data.field = torch.zeros((1, 3), dtype=torch.get_default_dtype())
        data.field_weight = torch.tensor(
            float(wts.get("field", 1.0 if has_field else 0.0)),
            dtype=torch.get_default_dtype(),
        )

        if "dipole" in props:
            data.dipole = torch.tensor(np.asarray(props["dipole"], dtype=float), dtype=torch.get_default_dtype()).view(1, 3)
        else:
            data.dipole = torch.zeros((1, 3), dtype=torch.get_default_dtype())

        if "polarizability" in props:
            data.polarizability = torch.tensor(np.asarray(props["polarizability"], dtype=float), dtype=torch.get_default_dtype()).view(1, 3, 3)
        else:
            data.polarizability = torch.zeros((1, 3, 3), dtype=torch.get_default_dtype())

        has_total_charge = "total_charge" in props
        data.total_charge = torch.tensor(float(props.get("total_charge", 0.0)), dtype=torch.get_default_dtype())
        data.total_charge_weight = torch.tensor(
            float(wts.get("total_charge", 1.0 if has_total_charge else 0.0)),
            dtype=torch.get_default_dtype(),
        )

        # Per-property weights (0 for missing labels).
        data.energy_weight = torch.tensor(
            float(wts.get("energy", 1.0 if has_energy else 0.0)), dtype=torch.get_default_dtype()
        )
        data.forces_weight = torch.tensor(
            float(wts.get("forces", 1.0 if has_forces else 0.0)), dtype=torch.get_default_dtype()
        )
        stress = np.asarray(
            props.get("stress", np.zeros((3, 3))), dtype=float
        ).reshape(3, 3)
        stress = 0.5 * (stress + stress.T)
        cell_volume = abs(float(np.linalg.det(cell_np)))
        stress_eligible = bool(all(bool(value) for value in cfg.pbc)) and bool(
            np.isfinite(cell_volume) and cell_volume > 1e-10
        )
        data.stress = torch.tensor(
            stress, dtype=torch.get_default_dtype()
        ).view(1, 3, 3)
        data.stress_weight = torch.tensor(
            float(
                wts.get("stress", 1.0 if has_stress else 0.0)
                if stress_eligible
                else 0.0
            ),
            dtype=torch.get_default_dtype(),
        )
        # This ColabFit flag is retained as provenance. OMat24 cauchy_stress is
        # already intensive eV/Angstrom^3 even when the flag is false; dividing
        # by volume again would corrupt the label.
        data.stress_volume_normalized = torch.tensor(
            float(props.get("stress_volume_normalized", 0.0)),
            dtype=torch.get_default_dtype(),
        )
        data.stress_eligible = torch.tensor(stress_eligible, dtype=torch.bool)
        data.dipole_weight = torch.tensor(float(wts.get("dipole", 0.0)), dtype=torch.get_default_dtype()).view(1, 1)
        data.polarizability_weight = torch.tensor(float(wts.get("polarizability", 0.0)), dtype=torch.get_default_dtype())
        # WALoss is graph-level supervision.  PyG batches require every graph to
        # carry tensors of the same shape, so an unlabeled graph receives K x K
        # zero *padding* and a zero weight.  The padding is never a physical zero
        # Hamiltonian: the paired masks below are the sole validity authority.
        #
        # The two labels are inseparable because H_ref defines the reference
        # operator while U_ref defines the eigenspace in which its diagonal
        # (orbital energies) and off-diagonal (mixing/coupling) errors are read.
        hamiltonian_value = props.get("orbital_hamiltonian")
        eigenvector_value = props.get("orbital_eigenvectors")
        if (hamiltonian_value is None) != (eigenvector_value is None):
            raise ValueError(
                "WALoss AtomicData requires paired orbital_hamiltonian and "
                "orbital_eigenvectors labels"
            )
        inferred_wavefunction_dim = (
            int(np.asarray(hamiltonian_value).shape[0])
            if hamiltonian_value is not None
            else 0
        )
        wavefunction_dim = int(
            props.get("wavefunction_dim", inferred_wavefunction_dim) or 0
        )
        if wavefunction_dim < 0:
            raise ValueError("wavefunction_dim cannot be negative")
        if hamiltonian_value is not None:
            hamiltonian_array = np.asarray(hamiltonian_value, dtype=float)
            eigenvector_array = np.asarray(eigenvector_value, dtype=float)
            expected_wavefunction_shape = (wavefunction_dim, wavefunction_dim)
            if (
                hamiltonian_array.shape != expected_wavefunction_shape
                or eigenvector_array.shape != expected_wavefunction_shape
            ):
                raise ValueError(
                    "WALoss labels do not match wavefunction_dim="
                    f"{wavefunction_dim}: H={hamiltonian_array.shape}, "
                    f"U={eigenvector_array.shape}"
                )
            _validate_reference_eigensystem_numpy(
                hamiltonian_array,
                eigenvector_array,
                context="WALoss AtomicData",
            )
            wavefunction_present = 1.0
        else:
            hamiltonian_array = np.zeros(
                (wavefunction_dim, wavefunction_dim), dtype=float
            )
            eigenvector_array = np.zeros_like(hamiltonian_array)
            wavefunction_present = 0.0
        data.orbital_hamiltonian = torch.tensor(
            hamiltonian_array, dtype=torch.get_default_dtype()
        ).view(1, wavefunction_dim, wavefunction_dim)
        data.orbital_eigenvectors = torch.tensor(
            eigenvector_array, dtype=torch.get_default_dtype()
        ).view(1, wavefunction_dim, wavefunction_dim)
        data.orbital_hamiltonian_weight = torch.tensor(
            float(wts.get("orbital_hamiltonian", wavefunction_present)),
            dtype=torch.get_default_dtype(),
        )
        data.orbital_eigenvectors_weight = torch.tensor(
            float(wts.get("orbital_eigenvectors", wavefunction_present)),
            dtype=torch.get_default_dtype(),
        )
        per_atom_shapes = {
            "charges": (-1,),
            "atomic_dipoles": (-1, 3),
            "atomic_polarizability": (-1, 3, 3),
            "c6": (-1,),
            "bec": (-1, 3, 3),
            "spins": (-1, 3),
            "magnetic_moments": (-1, 3),
            "effective_field": (-1, 3),
            "Di": (-1, 3, 3),
            "reference_spins": (-1, 3),
        }
        for name, shape in per_atom_shapes.items():
            value = props.get(name)
            if value is None:
                value_tensor = torch.zeros(
                    tuple(int(data.num_nodes) if dim == -1 else dim for dim in shape),
                    dtype=torch.get_default_dtype(),
                )
                present = 0.0
            else:
                value_tensor = torch.tensor(np.asarray(value, dtype=float), dtype=torch.get_default_dtype()).reshape(
                    tuple(int(data.num_nodes) if dim == -1 else dim for dim in shape)
                )
                present = 1.0
            setattr(data, name, value_tensor)
            setattr(data, f"{name}_weight", torch.tensor(float(wts.get(name, present)), dtype=torch.get_default_dtype()))
        structure_shapes = {
            "J_effective": (),
            "DMI_effective": (1, 3),
            "Di_effective": (1, 3, 3),
            "spin_mapping_rmse": (),
            "piezoelectric": (1, 3, 3, 3),
            "magnetoelastic_stress": (1, 3, 3),
            "strain": (1, 3, 3),
            # Every graph carries both reduced-dimension stresses so mixed
            # 0D/1D/2D/3D batches collate; an absent label has weight zero.
            "stress_sheet": (1, 3, 3),
            "stress_wire": (1, 3, 3),
        }
        for name, shape in structure_shapes.items():
            value = props.get(name)
            present = float(value is not None)
            if value is None:
                value_tensor = torch.zeros(shape or (), dtype=torch.get_default_dtype())
            else:
                value_tensor = torch.tensor(
                    np.asarray(value, dtype=float), dtype=torch.get_default_dtype()
                ).reshape(shape or ())
            setattr(data, name, value_tensor)
            setattr(data, f"{name}_weight", torch.tensor(float(wts.get(name, present)), dtype=torch.get_default_dtype()))
        # Every graph carries the five supplement targets so mixed batches
        # collate; an absent label has an all-False mask.
        for name, shape in _COMPONENT_GRAPH_LABELS.items():
            value = props.get(name)
            weight = float(wts.get(name, props.get(name + "_weight", float(value is not None))))
            if not np.isfinite(weight):
                raise ValueError(f"Nonfinite {name}_weight")
            values = np.zeros(shape) if value is None else np.asarray(value, dtype=float).reshape(shape)
            mask = props.get(name + "_mask", True)
            if value is not None and weight > 0 and name + "_mask" not in props and not np.isfinite(values).all():
                raise ValueError(f"Nonfinite active {name} label without a component mask")
            values, observed = _clean_masked_label(values, mask)
            if weight <= 0 or value is None:
                observed.fill(False)
                values.fill(0)
            if name == "stiffness_sheet" and observed.any():
                values, observed = _stiffness_sheet_to_model_frame(
                    values, cell, cfg.pbc, observed, frame=props.get("stiffness_sheet_frame"))
                observed = np.broadcast_to(observed, shape).copy()
            setattr(data, name, torch.as_tensor(values, dtype=data.positions.dtype).reshape((1,) + shape))
            setattr(data, name + "_mask", torch.as_tensor(observed).reshape((1,) + shape))
        gap_name = next((name for name in ("band_gap", "optical_gap", "egap") if name in props), "band_gap")
        gap_value = props.get(gap_name)
        gap = float(gap_value) if gap_value is not None else float("nan")
        gap_weight = float(wts.get(gap_name, props.get(gap_name + "_weight", 1.0)))
        gap_mask = props.get(gap_name + "_mask", True)
        if not np.isfinite(gap_weight) or not np.isfinite(gap_mask).all():
            raise ValueError("Nonfinite band gap weight or mask")
        if gap_value is not None and gap_weight > 0 and gap_name + "_mask" not in props and not math.isfinite(gap):
            raise ValueError("Nonfinite active band gap")
        observed = bool(gap_mask) and math.isfinite(gap) and gap >= 0 and gap_weight > 0
        data.band_gap = torch.tensor([gap if observed else 0.0], dtype=torch.get_default_dtype())
        data.band_gap_mask = torch.tensor([observed], dtype=torch.bool)
        data.gap_method = str(props.get("gap_method", ""))
        data.bse_resonant_eta_ev = torch.tensor([_bse_eta(props.get("bse_resonant_eta_ev", -1.))],
                                                 dtype=torch.get_default_dtype())
        data.bse_native_axis = torch.tensor([_coerce_config_bool(props.get("bse_native_axis", False))])
        data.bse_resonant_reference = _bse_reference(props.get("bse_resonant_reference"))
        if data.bse_resonant_reference != "kernel" and bool(data.bse_native_axis.item()):
            raise ValueError("Choose a QP material with a shifted resonant observation, or a native material alone")
        if "quantum_record" in props:
            data.quantum_record = props["quantum_record"]
        population = props.get("band_edge_projection")
        if population is None and props.get("quantum_record") is not None:
            population = props["quantum_record"].inputs.get("band_edge_projection")
        if population is not None:
            data.band_edge_projection = torch.as_tensor(
                _site_population(population,data.num_nodes),dtype=data.positions.dtype)
        pump_eta = _shg_pump_eta(props.get("shg_retarded_eta_ev",0.))
        data.shg_retarded_eta_ev = torch.tensor([pump_eta],dtype=torch.get_default_dtype())
        data.shg_observation_gain = torch.tensor([_observation_gain(props.get("shg_observation_gain", 1.))],
                                                  dtype=torch.get_default_dtype())
        data.shg_energy_reference = str(props.get("shg_energy_reference") or "auto").strip().lower()
        data.rpa_interband_only = torch.tensor([_coerce_config_bool(props.get("rpa_interband_only", False))])
        data.linear_retarded_eta_ev = torch.tensor([_linear_eta(props.get("linear_retarded_eta_ev",0.))],
                                                    dtype=torch.get_default_dtype())
        data.static_from_linear_spectrum = torch.tensor([_coerce_config_bool(props.get("static_from_linear_spectrum",False))])
        for channel in _SUPERVISED_SPECTRA:
            name = f"{channel}_spectrum"
            if name in props:
                weight = float(wts.get(name, props.get(name + "_weight", 1.0)))
                if not np.isfinite(weight):
                    raise ValueError(f"Nonfinite {name}_weight")
                values, mask = _clean_masked_label(props[name], props.get(name + "_mask", True))
                if weight <= 0:
                    values.fill(0)
                    mask.fill(False)
                data[name] = torch.as_tensor(values, dtype=data.positions.dtype).unsqueeze(0)
                data[name + "_mask"] = torch.as_tensor(mask).unsqueeze(0)
                grid = np.atleast_1d(np.asarray(props[f"{channel}_energy"], dtype=float))
                if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all() or grid[0] < 0 or (np.diff(grid) <= 0).any():
                    raise ValueError(f"Invalid {channel} photon grid")
                data[f"{channel}_energy"] = torch.as_tensor(grid, dtype=data.positions.dtype).unsqueeze(0)
        if (data.positions.dtype==torch.float32 and getattr(props.get("quantum_record"),"transitions",None) is not None):
            axes={c:np.atleast_1d(np.asarray(props[c+"_energy"],dtype=float))
                  for c in _SUPERVISED_SPECTRA if c+"_spectrum" in props}
            if axes:data.quantum_record=replace(data.quantum_record,photon_axes=axes)
        data.source = str(props.get("source", "unknown"))
        data.method_id = str(props.get("method_id", "unknown"))
        data.system_id = str(props.get("system_id", "unknown"))
        data.group_id = str(props.get("group_id", "unknown"))
        data.sample_id = str(props.get("sample_id", data.group_id))
        return data


def _configuration_neighbor_topology(
    cfg: Configuration,
    *,
    cutoff: float,
    cell: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the exact topology used by both materialized and streamed graphs."""
    cell_np = np.asarray(
        cell if cell is not None else (
            cfg.cell if cfg.cell is not None else np.eye(3) * 100.0
        ),
        dtype=float,
    ).reshape(3, 3)
    if not any(bool(value) for value in cfg.pbc):
        return _fast_nonperiodic_neighborhood(
            np.asarray(cfg.positions, dtype=float), float(cutoff)
        )
    if HAS_MACE_NEIGHBORHOOD and _mace_get_neighborhood is not None:
        edge_index, shifts, _unit_shifts, _cell_used = _mace_get_neighborhood(
            positions=np.asarray(cfg.positions, dtype=float),
            cutoff=float(cutoff),
            pbc=cfg.pbc,
            cell=cell_np,
            true_self_interaction=False,
        )
        return (
            np.asarray(edge_index, dtype=np.int64),
            np.asarray(shifts, dtype=np.float64),
        )
    atoms = Atoms(
        numbers=cfg.atomic_numbers,
        positions=cfg.positions,
        cell=cell_np,
        pbc=cfg.pbc,
    )
    i, j, unit_shifts = neighbor_list("ijS", atoms, cutoff=float(cutoff))
    shift_vectors = np.einsum(
        "ni,ij->nj",
        np.asarray(unit_shifts, dtype=float),
        np.asarray(atoms.cell.array, dtype=float),
    )
    return np.stack([i, j], axis=0).astype(np.int64), shift_vectors


def load_extxyz_configurations(
    path: str,
    keys: DatasetKeys,
    *,
    require_energy: bool,
    require_forces: bool,
    require_field: bool,
    stop_flag: Optional[Callable[[], bool]] = None,
    log: Optional[Callable[[str], None]] = None,
    max_frames: Optional[int] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
) -> Tuple[List[Configuration], List[np.ndarray]]:
    """Convert raw extXYZ frames into ``Configuration`` objects plus fields.

    The returned configurations keep labels in plain NumPy form and delay graph
    construction until the cutoff and element table are known.

    Args:
        path:           Input extXYZ file.
        keys:           DatasetKeys describing label names in the file.
        require_energy: Require every frame to contain an energy label.
        require_forces: Require every frame to contain force labels.
        require_field:  Require every frame to contain an external field label.
        stop_flag:      Optional early-stop callback.
        log:            Optional progress logger.

    Returns:
        Tuple ``(configs, fields)`` where ``fields`` stores the per-frame
        external electric field vectors.

    Raises:
        KeyError: If a required label is missing from any frame.
    """
    frames = load_extxyz_frames(
        path,
        keys,
        require_field=require_field,
        stop_flag=stop_flag,
        log=log,
        max_frames=max_frames,
        sample_fraction=sample_fraction,
        sample_seed=sample_seed,
    )
    wavefunction_dimensions = {
        int(frame.orbital_hamiltonian.shape[0])
        for frame in frames
        if frame.orbital_hamiltonian is not None
    }
    if len(wavefunction_dimensions) > 1:
        raise ValueError(
            "WALoss requires one fixed aligned orbital subspace per dataset; "
            f"found dimensions {sorted(wavefunction_dimensions)}"
        )
    wavefunction_dimension = next(iter(wavefunction_dimensions), 0)
    configs: List[Configuration] = []
    fields: List[np.ndarray] = []
    for fr in frames:
        if require_energy and fr.energy_weight <= 0.0:
            raise KeyError(f"Missing '{keys.energy_key}' in dataset: {path}")
        if require_forces and fr.forces_weight <= 0.0:
            raise KeyError(f"Missing '{keys.forces_key}' in dataset: {path}")

        props: Dict[str, Any] = {}
        wts: Dict[str, float] = {}
        if fr.energy_weight > 0.0:
            props["energy"] = float(fr.energy)
            wts["energy"] = float(fr.energy_weight)
        if fr.forces_weight > 0.0:
            props["forces"] = np.asarray(fr.forces, dtype=float)
            wts["forces"] = float(fr.forces_weight)
        props["field"] = np.asarray(fr.field, dtype=float).reshape(3)
        if fr.dipole_weight > 0.0:
            props["dipole"] = np.asarray(fr.dipole, dtype=float).reshape(3)
            wts["dipole"] = float(fr.dipole_weight)
        if fr.polarizability_weight > 0.0:
            props["polarizability"] = np.asarray(fr.polarizability, dtype=float).reshape(3, 3)
            wts["polarizability"] = float(fr.polarizability_weight)
        props["total_charge"] = float(fr.total_charge)
        if wavefunction_dimension > 0:
            props["wavefunction_dim"] = int(wavefunction_dimension)
        if fr.orbital_hamiltonian is not None:
            props["orbital_hamiltonian"] = np.asarray(
                fr.orbital_hamiltonian, dtype=float
            )
            props["orbital_eigenvectors"] = np.asarray(
                fr.orbital_eigenvectors, dtype=float
            )
            wts["orbital_hamiltonian"] = 1.0
            wts["orbital_eigenvectors"] = 1.0
        for name in (
            "charges", "atomic_dipoles", "atomic_polarizability", "c6", "bec",
            "spins", "magnetic_moments", "effective_field",
        ):
            value = getattr(fr, name)
            if value is not None:
                props[name] = np.asarray(value, dtype=float)
                wts[name] = 1.0
        props["source"] = fr.source
        props["method_id"] = fr.method_id
        props["system_id"] = fr.system_id
        props.update(fr.metadata)
        for key in ("stress", "stress_sheet", "stress_wire"):
            if key in props:
                wts[key] = float(props.get(key + "_weight", 1.))
        props["group_id"] = fr.group_id

        cell = np.asarray(fr.cell, dtype=float).reshape(3, 3) if fr.has_lattice else np.eye(3, dtype=float) * 100.0
        cfg = Configuration(
            atomic_numbers=np.asarray(fr.atomic_numbers, dtype=int),
            positions=np.asarray(fr.positions, dtype=float),
            properties=props,
            property_weights=wts,
            cell=cell,
            pbc=tuple(bool(x) for x in fr.pbc),
            weight=1.0,
            config_type="Default",
            head="Default",
        )
        configs.append(cfg)
        fields.append(np.asarray(fr.field, dtype=float).reshape(3))
    return configs, fields


def fit_atomic_energies_from_configs(configs: Sequence[Configuration], zs: Sequence[int]) -> np.ndarray:
    """Fit per-element atomic reference energies from labeled configurations.

    The fit uses composition counts with a weak ridge prior.  This remains
    finite when a small AutoSearch subset does not span every element or when
    several elemental composition columns are linearly dependent.
    """
    z_to_col = {int(z): i for i, z in enumerate(zs)}
    y: List[float] = []
    A: List[np.ndarray] = []
    weights: List[float] = []
    for cfg in configs:
        if cfg.properties.get("energy") is None:
            raise KeyError("Configuration missing 'energy' in properties")
        energy = float(cfg.properties["energy"])
        weight = float(cfg.property_weights.get("energy", 1.0))
        if not math.isfinite(energy) or not math.isfinite(weight) or weight <= 0.0:
            continue
        y.append(energy)
        weights.append(weight)
        counts = np.zeros((len(zs),), dtype=float)
        for z in np.asarray(cfg.atomic_numbers, dtype=int):
            counts[z_to_col[int(z)]] += 1.0
        A.append(counts)
    if not y:
        raise ValueError("Cannot fit atomic energies: empty dataset")

    A_arr = np.asarray(A, dtype=np.float64)
    y_arr = np.asarray(y, dtype=float)
    sample_scale = np.sqrt(np.asarray(weights, dtype=np.float64))
    A_weighted = A_arr * sample_scale[:, None]
    y_weighted = y_arr * sample_scale

    atoms_per_structure = np.sum(A_arr, axis=1)
    prior = float(np.median(y_arr / np.maximum(atoms_per_structure, 1.0)))
    largest_singular = float(np.linalg.norm(A_weighted, ord=2))
    ridge_root = max(1e-12, 1e-3 * largest_singular)
    augmented_a = np.concatenate(
        [A_weighted, ridge_root * np.eye(len(zs), dtype=np.float64)], axis=0
    )
    augmented_y = np.concatenate(
        [y_weighted, ridge_root * np.full(len(zs), prior, dtype=np.float64)]
    )
    x, *_ = np.linalg.lstsq(augmented_a, augmented_y, rcond=None)
    if not np.isfinite(x).all():
        raise FloatingPointError("Atomic reference-energy fit produced non-finite values")
    return np.asarray(x, dtype=float).reshape(-1)


def _prepare_legacy_dataset_role(
    configurations: Sequence[Configuration],
    *,
    role: str,
    suppress_ground_labels: bool,
) -> Tuple[List[Configuration], Dict[str, int]]:
    """Copy legacy configurations and isolate static/response supervision."""
    prepared: List[Configuration] = []
    masked = {"energy": 0, "forces": 0}
    for index, cfg in enumerate(configurations):
        properties = dict(cfg.properties)
        weights = dict(cfg.property_weights)
        original_group = str(properties.get("group_id", f"structure-{index}"))
        properties["group_id"] = f"{role}:{original_group}"
        properties["dataset_role"] = str(role)
        if suppress_ground_labels:
            for name in masked:
                if float(weights.get(name, 0.0)) > 0.0:
                    masked[name] += 1
                weights[name] = 0.0
        prepared.append(replace(cfg, properties=properties, property_weights=weights))
    return prepared, masked


def _field_graph(cfg, field_value, z_table, cutoff):
    properties = dict(cfg.properties, field=np.asarray(field_value, dtype=float).reshape(3))
    source = replace(cfg, properties=properties, property_weights=dict(cfg.property_weights))
    return AtomicData.from_config(source, z_table=z_table, cutoff=float(cutoff))


def configs_to_atomicdata_list(
    configs: Sequence[Configuration],
    fields: Sequence[np.ndarray],
    *,
    z_table: AtomicNumberTable,
    r_max: float,
) -> List[AtomicData]:
    """Convert configurations into graph objects using a fixed cutoff and Z table."""
    if len(configs) != len(fields):
        raise ValueError("Each configuration needs one electric field vector")
    return [_field_graph(c, f, z_table, r_max) for c, f in zip(configs, fields)]
