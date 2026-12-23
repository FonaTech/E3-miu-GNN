

HDF5_STRUCTURE_LABELS: Dict[str, Tuple[int, ...]] = {
    "energy": (),
    "band_gap": (),
    **dict.fromkeys(_TRANSITION_LABELS, ()),
    "energy_base": (),
    "energy_dispersion": (),
    "field": (3,),
    "dipole": (3,),
    "polarizability": (3, 3),
    "total_charge": (),
    "J_effective": (),
    "DMI_effective": (3,),
    "Di_effective": (3, 3),
    "spin_mapping_rmse": (),
    "spin_variant": (),
    "soc": (),
    # OMat24 publishes the symmetric Cauchy stress in eV/Angstrom^3. Training
    # derives it from the homogeneous cell-strain derivative of the same total
    # energy used for conservative forces.
    "stress": (3, 3),
    "stress_volume_normalized": (),
    # Reduced-dimension stresses share the Cartesian (3, 3) frame of the
    # positions. stress_sheet is (1/A) dE/d(strain) in N/m for pbc.sum()==2
    # and stress_wire is (1/L) dE/d(strain) in eV/Angstrom for pbc.sum()==1.
    # Training compares only the in-plane block (sheet) or the axial
    # component (wire); the remaining entries are not constrained by strain.
    "stress_sheet": (3, 3),
    "stress_wire": (3, 3),
    # Clamped-ion e_{i,jk} = dP_i/d(strain_jk), stored as a full tensor in
    # C/m^2.  The last two axes are symmetric; no engineering-shear factor is
    # folded into the stored value.
    "piezoelectric": (3, 3, 3),
    # Difference in total DFT stress between a spin state and a same-geometry,
    # same-method reference state.  It is supervised against the derivative of
    # the corresponding learned spin-energy difference.
    "magnetoelastic_stress": (3, 3),
    # Optional provenance state for systematically strained response families.
    "strain": (3, 3),
    # Static dielectric response in the reduced measure of
    # static_polarizability_reduced: A^3 (0D), A^2 (1D), A (2D), and the
    # dimensionless 4 pi alpha / V contribution (3D). The relaxed tensor is
    # the electronic plus the ionic part; each label has its own mask.
    "ionic_polarizability_reduced": (3, 3),
    "relaxed_polarizability_reduced": (3, 3),
    # Relaxed-ion 2D stiffness in N/m, Mandel basis (xx, yy, sqrt(2) xy) of
    # the Cartesian x/y axes; pbc.sum()==2 with the sheet normal along +-z.
    "stiffness_sheet": (3, 3),
    # Lowest-exciton binding energy (eV) and the bilayer binding energy per
    # sheet area (meV/A^2, pbc.sum()==2).
    "exciton_binding": (),
    "binding_energy_areal": (),
}
HDF5_ATOM_LABELS: Dict[str, Tuple[int, ...]] = {
    "forces": (3,),
    "forces_base": (3,),
    "forces_dispersion": (3,),
    "charges": (),
    "atomic_dipoles": (3,),
    "atomic_polarizability": (3, 3),
    "c6": (),
    "bec": (3, 3),
    "spins": (3,),
    "magnetic_moments": (3,),
    "effective_field": (3,),
    "Di": (3, 3),
    "reference_spins": (3,),
}
# ---------------------------------------------------------------------------
# WALoss physical and data contract (proposal V5.1, pp. 21-22, Formula 19)
# ---------------------------------------------------------------------------
#
# Physical motivation
# ~~~~~~~~~~~~~~~~~~~
# An electronic Hamiltonian is an operator, whereas its individual matrix
# entries depend on the chosen orbital gauge.  Element-wise MSE therefore mixes
# two physically different errors: displacement of eigenvalues (orbital
# energies) and rotation/mixing of eigenvectors (wavefunctions in the selected
# finite subspace).  Many small entry errors can combine into a significant
# operator perturbation; eigenvectors are especially sensitive when spectral
# gaps are small.  The proposal calls for a wavefunction-alignment loss (WALoss)
# that measures those two effects after a differentiable basis transformation.
#
# Stable realization used here
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Every labeled graph supplies a reference Hamiltonian H_ref and a matrix U_ref
# whose columns are reference eigenvectors.  The network predicts H_pred in the
# same *raw, ordered* orbital/Wannier basis.  The loss forms
#
#     H_pred_aligned = U_ref^H @ H_pred @ U_ref
#     H_ref_aligned  = U_ref^H @ H_ref  @ U_ref = diag(epsilon_ref).
#
# The diagonal residual directly supervises orbital energies.  The strict
# upper-triangle residual supervises residual orbital mixing/coupling without
# counting both H_ij and H_ji.  Each population is normalized independently;
# otherwise K(K-1)/2 coupling entries would dominate K diagonal entries simply
# because there are more of them.  For a non-degenerate reference spectrum,
# driving the aligned off-diagonal block to zero makes H_pred share the
# reference eigendirections.  The code never differentiates an eigensolver:
# U_ref is fixed data, so gradients follow only
#
#     loss -> basis products -> H_pred -> Hamiltonian head -> Response features.
#
# The proposal prose mentions both predicted and reference eigenvectors but does
# not provide a closed equation, while explicitly requiring avoidance of
# eigensolver backpropagation.  This implementation resolves that ambiguity by
# treating U_ref as the alignment frame and predicting H only.  Adding a future
# U_pred head would require its own orthogonality, phase/permutation, and
# degenerate-subspace contract; it must not be inserted as an unconstrained
# matrix or obtained from a differentiable eigensolver in this training path.
#
# The proposal describes this as PINN-based.  In this implementation,
# "physics-informed" means enforcing Hermiticity/symmetry, eigenpair
# consistency, and observable-level spectral/mixing residuals.  It is not a
# real-space Schrodinger-equation residual and does not solve Kohn-Sham DFT.
# Reference matrices will normally come from fixed-nuclei electronic-structure
# calculations under a Born-Oppenheimer model, so the learned R -> H map inherits
# that method's validity domain.  WALoss cannot by itself repair a failed BO
# approximation or create Mott/Hubbard physics absent from the reference method
# and chosen subspace; such claims require correlated labels and independent
# spectral validation.
#
# Dataset assumptions and validity domain
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# - H_ref and U_ref are an inseparable pair; missing labels are masked, never
#   interpreted as zero observations.
# - One HDF5 file has one positive fixed K so graphs can share a model head and
#   batch tensor shape.  These labels are kept outside HDF5_STRUCTURE_LABELS,
#   whose shapes are compile-time constants such as (3, 3).
# - All rows must use the same subspace, orbital order, gauge, spin channel,
#   k-point convention, energy zero, and electronic-structure method.  Shape
#   validation cannot establish this scientific provenance.
# - A per-row arbitrary unitary gauge is not learnable because that gauge is not
#   an input to the network.  Rotate/project upstream data into a common basis.
# - The vector loss compares the supplied U_ref in a consistent gauge.
#   Align the basis within degenerate and nearly degenerate subspaces
#   across the structures used for supervision.
# - This auxiliary readout uses a fixed-size real symmetric matrix.
#   The loss primitive also accepts complex Hermitian matrices.
#   BandHamiltonianSocket handles spinors, orbital overlap and
#   wave-vector-dependent electronic bands in a separate calculation.
# - This graph-level Hamiltonian regularizes the response features.
#   The spin Hamiltonian supplies the J, Di and DMI energy terms.
#   The auxiliary matrix contributes to its own objective only.
HDF5_WAVEFUNCTION_LABELS: Tuple[str, ...] = (
    "orbital_hamiltonian",
    "orbital_eigenvectors",
)
_HDF5_PHYSICAL_INPUTS = frozenset(("field", "total_charge", "spins", "reference_spins"))


HDF5_ALL_STRUCTURE_LABELS: Tuple[str, ...] = (
    *HDF5_STRUCTURE_LABELS,
    *HDF5_WAVEFUNCTION_LABELS,
)
WALOSS_MATRIX_ATOL = 1e-6
HDF5_UNITS = {
    "band_gap": "eV",
    **dict.fromkeys(_TRANSITION_LABELS, "eV"),
    "atomic_numbers": "dimensionless",
    "cell": "angstrom",
    "pbc": "boolean",
    "positions": "angstrom",
    "energy": "eV",
    "energy_base": "eV",
    "energy_dispersion": "eV",
    "forces": "eV/angstrom",
    "forces_base": "eV/angstrom",
    "forces_dispersion": "eV/angstrom",
    "field": "V/angstrom",
    "dipole": "e*angstrom",
    "polarizability": "angstrom^3",
    "total_charge": "e",
    "charges": "e",
    "atomic_dipoles": "e*angstrom",
    "atomic_polarizability": "angstrom^3",
    "c6": "eV*angstrom^6",
    "bec": "e",
    "spins": "dimensionless",
    "magnetic_moments": "mu_B",
    "effective_field": "eV/spin",
    "Di": "eV",
    "J_effective": "eV",
    "DMI_effective": "eV",
    "Di_effective": "eV",
    "spin_mapping_rmse": "eV",
    "spin_variant": "integer_id",
    "soc": "boolean",
    "stress": "eV/angstrom^3",
    "stress_volume_normalized": "boolean",
    "stress_sheet": "N/m",
    "stress_wire": "eV/angstrom",
    "piezoelectric": "C/m^2",
    "magnetoelastic_stress": "eV/angstrom^3",
    "strain": "dimensionless",
    "ionic_polarizability_reduced": "reduced_polarizability",
    "relaxed_polarizability_reduced": "reduced_polarizability",
    "stiffness_sheet": "N/m",
    "exciton_binding": "eV",
    "binding_energy_areal": "meV/angstrom^2",
    "optical_binding": "eV",
    "reference_spins": "dimensionless",
    "orbital_hamiltonian": "eV",
    "orbital_eigenvectors": "dimensionless",
}


def _validate_reference_eigensystem_numpy(
    hamiltonian: Any,
    eigenvectors: Any,
    *,
    context: str,
    matrix_atol: float = WALOSS_MATRIX_ATOL,
) -> int:
    """Validate the real reference eigensystem used by canonical WALoss data.

    This is the ingestion boundary for the physical identities assumed by the
    differentiable loss:

    ``H_ref = H_ref.T``, ``U_ref.T @ U_ref = I``, and
    ``offdiag(U_ref.T @ H_ref @ U_ref) = 0``.

    Orthogonality alone is insufficient: an arbitrary orthogonal matrix can
    satisfy ``U.T @ U = I`` while defining the wrong eigenspace.  The final
    residual test therefore checks that the supplied columns are eigenvectors
    of their paired Hamiltonian.  The threshold scales with ``max(1, |H|)`` so
    the same tolerance remains meaningful for different energy magnitudes.

    This routine intentionally cannot validate cross-record orbital ordering,
    phase/gauge continuity, DFT method, k point, spin channel, or energy zero;
    those are provenance requirements of the dataset producer.

    Returns:
        The positive common matrix dimension K after successful validation.
    """
    reference = np.asarray(hamiltonian, dtype=np.float64)
    basis = np.asarray(eigenvectors, dtype=np.float64)
    if (
        reference.ndim != 2
        or reference.shape[0] <= 0
        or reference.shape[0] != reference.shape[1]
        or basis.shape != reference.shape
    ):
        raise ValueError(
            f"{context}: WALoss matrices must share a non-empty square shape, "
            f"got H={reference.shape}, U={basis.shape}"
        )
    if not np.isfinite(reference).all() or not np.isfinite(basis).all():
        raise ValueError(f"{context}: WALoss matrices must contain only finite values")
    tolerance = float(matrix_atol)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("WALoss matrix_atol must be finite and greater than zero")
    if not np.allclose(
        reference, reference.T, rtol=0.0, atol=tolerance
    ):
        raise ValueError(f"{context}: orbital_hamiltonian must be real symmetric")
    identity = np.eye(reference.shape[0], dtype=np.float64)
    if not np.allclose(
        basis.T @ basis, identity, rtol=0.0, atol=tolerance
    ):
        raise ValueError(
            f"{context}: orbital_eigenvectors columns must be orthonormal"
        )
    # If U_ref contains the eigenvectors of H_ref by columns, this similarity
    # transform is diagonal.  A nonzero off-diagonal residual is evidence of a
    # mismatched H/U pair, not a physical coupling target for WALoss.
    aligned = basis.T @ reference @ basis
    off_diagonal = aligned - np.diag(np.diag(aligned))
    scale = max(1.0, float(np.max(np.abs(reference))))
    residual = float(np.max(np.abs(off_diagonal)))
    if residual > tolerance * scale:
        raise ValueError(
            f"{context}: orbital_eigenvectors do not diagonalize "
            "orbital_hamiltonian "
            f"(max aligned off-diagonal={residual:.6g}, "
            f"limit={tolerance * scale:.6g})"
        )
    return int(reference.shape[0])


def _wavefunction_dimension_from_hdf5_labels(labels: Any) -> int:
    """Validate the optional fixed orbital subspace declared by an HDF5 file."""
    present = [name for name in HDF5_WAVEFUNCTION_LABELS if name in labels]
    if not present:
        return 0
    if len(present) != len(HDF5_WAVEFUNCTION_LABELS):
        missing = sorted(set(HDF5_WAVEFUNCTION_LABELS) - set(present))
        raise ValueError(f"Canonical WALoss payload is missing labels {missing}")
    shapes = {
        name: tuple(int(value) for value in labels[name].shape[1:])
        for name in HDF5_WAVEFUNCTION_LABELS
    }
    unique_shapes = set(shapes.values())
    if len(unique_shapes) != 1:
        raise ValueError(f"Canonical WALoss label shapes differ: {shapes}")
    shape = next(iter(unique_shapes))
    if len(shape) != 2 or shape[0] <= 0 or shape[0] != shape[1]:
        raise ValueError(f"Canonical WALoss labels must have shape (N, K, K): {shapes}")
    return int(shape[0])


def _wavefunction_dimension_from_configurations(
    configurations: Sequence[Configuration],
) -> int:
    """Infer and validate one fixed aligned orbital dimension in memory."""
    dimensions: set[int] = set()
    for index, configuration in enumerate(configurations):
        props = dict(configuration.properties or {})
        active = {
            name
            for name in HDF5_WAVEFUNCTION_LABELS
            if name in props
            and float(configuration.property_weights.get(name, 1.0)) > 0.0
        }
        if active and active != set(HDF5_WAVEFUNCTION_LABELS):
            missing = sorted(set(HDF5_WAVEFUNCTION_LABELS) - active)
            raise ValueError(
                f"Configuration {index}: WALoss supervision is missing {missing}"
            )
        declared = int(props.get("wavefunction_dim", 0) or 0)
        if declared < 0:
            raise ValueError(f"Configuration {index}: wavefunction_dim is negative")
        if active:
            hamiltonian = np.asarray(props["orbital_hamiltonian"], dtype=float)
            eigenvectors = np.asarray(props["orbital_eigenvectors"], dtype=float)
            inferred = _validate_reference_eigensystem_numpy(
                hamiltonian,
                eigenvectors,
                context=f"Configuration {index}",
            )
            if declared not in (0, inferred):
                raise ValueError(
                    f"Configuration {index}: wavefunction_dim={declared} does not "
                    f"match matrix dimension {inferred}"
                )
            declared = inferred
        if declared > 0:
            dimensions.add(declared)
    if len(dimensions) > 1:
        raise ValueError(
            "WALoss requires one fixed aligned orbital subspace; found "
            f"dimensions {sorted(dimensions)}"
        )
    return next(iter(dimensions), 0)


def _propagate_wavefunction_dimension(
    configurations: Sequence[Configuration], dimension: int
) -> None:
    """Attach a shared dimension so unlabeled records collate with labeled ones."""
    size = int(dimension)
    if size <= 0:
        return
    for configuration in configurations:
        configuration.properties["wavefunction_dim"] = size


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """Compute the streaming SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_split(group_id: str, *, train: int = 80, val: int = 10) -> str:
    """Map a physical parent ``group_id`` deterministically into ``train`` / ``val`` / ``test``."""
    bucket = int(hashlib.sha256(str(group_id).encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < train:
        return "train"
    if bucket < train + val:
        return "val"
    return "test"


_DATASET_PREPARATION_EXPORTS = frozenset({
    "NEO_MANIFEST_VERSION",
    "NEO_HF_TIER_PATHS",
    "NEO_HF_REQUIRED_DOCUMENTS",
    "assign_stable_group_splits",
    "download_with_sha256",
    "write_hdf5_dataset",
    "write_hdf5_dataset_stream",
    "extxyz_to_hdf5",
    "rebuild_qm7x_hdf5",
    "extract_verified_zip_member",
    "scan_jarvis_multi_element_candidates",
    "select_jarvis_multi_element_candidates",
    "rebuild_jarvis_multi_element_hdf5",
    "select_jarvis_dfpt_candidates",
    "download_jarvis_dfpt_archives",
    "rebuild_jarvis_dfpt_hdf5",
    "rebuild_so3lr_hdf5",
    "rebuild_deepspin_hdf5",
    "scan_mptrj_magnetic_candidates",
    "select_mptrj_magnetic_candidates",
    "rebuild_mptrj_magnetic_hdf5",
    "rebuild_mptrj_large_hdf5",
    "enrich_mptrj_stress_hdf5",
    "select_static_mptrj_parquet_rows",
    "rebuild_static_mptrj_hdf5",
    "rebuild_scfnn_from_combined_extxyz",
    "rebuild_bec_from_combined_response",
    "select_neo_stratified_hdf5_indices",
    "build_neo_stratified_tier",
    "audit_neo_tier_hierarchy",
    "build_neo_mixed_dataset",
    "build_neo_smoke_dataset",
    "validate_neo_hdf5",
    "hdf5_dataset_summary",
    "build_neo_omat24_composite",
    "build_neo_composite_half",
    "pack_omat24_selection_in_composite",
    "embed_omat24_parquet_in_composite",
    "embed_neo_large_in_composite",
    "prepare_neo_huggingface_release",
    "generate_vasp_magnetic_jobs",
    "run_vasp_job",
    "attach_spin_energy_mappings",
    "collect_vasp_magnetic_jobs",
    "_base_magnetic_structures",
    "_initial_spin_vectors",
    "_order_atoms_for_vasp",
    "_spin_family",
    "_spin_mapping_features",
})


def _load_dataset_preparation_module() -> Any:
    """Load the sibling offline-tool module without relying on the CWD."""
    module_name = "Datasets_Preparation"
    source = Path(__file__).with_name(f"{module_name}.py").resolve()
    existing = sys.modules.get(module_name)
    if existing is not None:
        raw_path = getattr(existing, "__file__", None)
        if raw_path and Path(raw_path).resolve() == source:
            return existing
    if not source.is_file():
        raise ModuleNotFoundError(
            f"Offline dataset tools are unavailable: {source} does not exist"
        )
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load offline dataset tools from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(module_name) is module:
            del sys.modules[module_name]
        raise
    return module


def __getattr__(name: str) -> Any:
    """Resolve legacy dataset-preparation APIs only when explicitly requested."""
    if name not in _DATASET_PREPARATION_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    preparation = _load_dataset_preparation_module()

    value = getattr(preparation, name)
    globals()[name] = value
    return value


_HDF5_ROW_LABELS = frozenset((
    *HDF5_ALL_STRUCTURE_LABELS, *HDF5_ATOM_LABELS, *_COMPONENT_GRAPH_LABELS, "optical_gap",
    *(name + "_spectrum" for name in _SUPERVISED_SPECTRA),
))


def _hdf5_structure_index(handle):
    """Validate the shared atom and metadata axes before selecting any rows."""
    schema = str(handle.attrs.get("schema_version", ""))
    if schema not in {HDF5_SCHEMA_VERSION, COMPOSITE_HDF5_SCHEMA_VERSION}:
        raise ValueError(f"Unsupported HDF5 schema: {schema!r}")
    missing = [key for key in HDF5_CANONICAL_ROOT_GROUPS
               if not isinstance(handle.get(key), h5py.Group)]
    if missing:
        raise ValueError("HDF5 file does not contain a canonical numerical payload: "
                         + ", ".join(missing))
    ptr = handle.get("structures/atom_ptr")
    if (not isinstance(ptr, h5py.Dataset) or ptr.ndim != 1 or ptr.size < 2
            or ptr.dtype.kind not in "iu"):
        raise ValueError("structures/atom_ptr must be a nonempty integer partition")
    offsets = np.asarray(ptr, dtype=np.int64)
    if offsets[0] != 0 or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("structures/atom_ptr must start at zero and increase strictly")
    count, atoms = offsets.size - 1, int(offsets[-1])
    expected = {"atomic_numbers": (atoms,), "positions": (atoms, 3),
                "cell": (count, 3, 3), "pbc": (count, 3)}
    for name, shape in expected.items():
        column = handle.get(f"structures/{name}")
        if not isinstance(column, h5py.Dataset) or column.shape != shape:
            raise ValueError(f"structures/{name} must have shape {shape} for this atom_ptr")
    if "structures/polarization_origins" in handle or "structures/has_polarization_origins" in handle:
        origins = handle.get("structures/polarization_origins")
        active = handle.get("structures/has_polarization_origins")
        if (not isinstance(origins, h5py.Dataset) or origins.shape != (atoms, 3)
                or origins.dtype.kind not in "iuf"):
            raise ValueError(f"structures/polarization_origins requires a real array of shape ({atoms}, 3)")
        if not isinstance(active, h5py.Dataset) or active.shape != (count,) or active.dtype.kind != "b":
            raise ValueError("structures/has_polarization_origins requires a Boolean flag per structure")
    metadata = handle["metadata"]
    invalid = []
    for name in HDF5_METADATA_FIELDS:
        if name not in metadata:
            continue
        column = metadata[name]
        if (not isinstance(column, h5py.Dataset) or column.shape != (count,)
                or h5py.check_string_dtype(column.dtype) is None):
            invalid.append(f"metadata/{name}")
    if invalid:
        raise ValueError(f"Expected one string per structure ({count}) in " + ", ".join(invalid))
    labels, masks = handle["labels"], handle["masks"]
    for name in (labels.keys() | masks.keys()) & _HDF5_ROW_LABELS:
        data, mask = labels.get(name), masks.get(name)
        size = atoms if name in HDF5_ATOM_LABELS else count
        if not isinstance(data, h5py.Dataset) or not data.ndim or len(data) != size:
            raise ValueError(f"Expected {size} rows in labels/{name}")
        if mask is not None and (not isinstance(mask, h5py.Dataset) or not mask.ndim or len(mask) != count):
            raise ValueError(f"Expected {count} rows in masks/{name}")
    return offsets


def _hdf5_label_weights(handle, count):
    """Optional row weights refine the Boolean support of scalar and atom labels."""
    group = handle.get("weights")
    result = {}
    if group is not None:
        for name in group:
            if name not in _HDF5_ROW_LABELS or name in _COMPONENT_GRAPH_LABELS or name.endswith("_spectrum"):
                continue
            values = np.asarray(group[name], dtype=float)
            if values.shape != (count,) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"weights/{name} must contain one finite nonnegative value per structure")
            result[name] = values
    return result


def _apply_hdf5_weights(weights, columns, index):
    for name, column in columns.items():
        if weights.get(name, 0.) > 0.:
            weights[name] = float(column[index])


def _read_polarization_origins(structures, row, start, end, props):
    if "has_polarization_origins" in structures and structures["has_polarization_origins"][row]:
        props["polarization_origins"] = _validate_polarization_origins(
            structures["polarization_origins"][start:end], end - start, structures["pbc"][row]
        )


DEEPSPIN_NIO_MOMENT = 1.2737  # mu_B
DEEPSPIN_NIO_RADIUS = 0.4  # Å
DEEPSPIN_NIO_SOURCE = "github:yangtengleo/DeepSPIN@526ade353906f21cf4d8cb32db3d53ce83e1ed53"

# Fingerprints of the 100 original Neo rows in force.raw order. The source
# and the old numeric values must both match. Repacking or taking a subset
# preserves the units, even if the archive no longer has its root metadata.
# SHA-256 prefixes cover [0.4 * force[32:48], zeros((16, 3))] as <f4.
_NIO_V1_FIELDS = frozenset((
    "0db45d90dcee5451", "1c12a6ff5e87a043", "e0861b32d144394f", "ade23ad726cc8dae", "438c2f017b1ee501",
    "2043a92e17003079", "4f835959622030d7", "21286105750dca79", "5faf61a3a7bfffb8", "d050e27fc8136ea5",
    "ee8d31f2cbbaf80b", "e0dea6cc288a7aa4", "a4e8c5977640f1a9", "c3624c0b69ed9a19", "2b35852ae616c058",
    "e249ad8a92b2257b", "752b156357105ead", "48ea708def1499e1", "468121be0fbe7731", "674d875c1f8d78f1",
    "1ad9f888b6335be4", "8f2b3ff645d5a6b1", "08e2b5ba0c7b6dba", "1405d6ba25f7fb04", "765ba6edbb7d9b08",
    "baebe404ac56c881", "33c2961d8696b357", "67c5dee1debb3b97", "dcd239ac76739366", "87fa495769548b5a",
    "0e736be5f79dd8d0", "12c7b6c7eeaf8c94", "17656db604131082", "ae2668e67508e5f2", "02b3d3493340e78b",
    "cdbb5421eb0a1296", "fb07f17834782a00", "910aeaaf686632fb", "0aeac00aebbc327a", "526751ed4d22a8a3",
    "934038a267f8923b", "7e4f952c6d6737c8", "43c4dade4c7e44b3", "509b46b532967920", "4a339d5f668e7b3a",
    "6f73af0f2c9d9cb1", "5ef2a4ba8768eba1", "73c8e4fb27e22530", "9291ec3b53bb6464", "205c9a7aae2d14f9",
    "673506630ba90ca8", "6a36a8374d93e848", "d709439dbb5552ec", "384d9746e38f4fe6", "d608ac8301f5b804",
    "1bb3960a59506139", "77ead1da62cde559", "c9d1960cb2da91ee", "c209f36f3cc8bcf9", "595b6bf8f9c1ed03",
    "c80d8f78a70dedda", "ac55d6e546d0f689", "c4546a56629be813", "dbda834df790ebff", "f7903262acaad0d9",
    "5ddf474c9c62451c", "90666bc8ce2ce1d7", "fa572634f6b47314", "43dcb8ea953f37ad", "9a91c2c8f0dc8d9b",
    "d58107b337b6262a", "22341a9bc2021e3f", "5e4a2f1b02e5b417", "bebce578b00411fa", "575f2209f7e029aa",
    "9f9d9cc763a22451", "1dacc6053e892ca5", "5cd8da8c2a1bf51a", "e72604f2fe3eed54", "9fc1cfb69a03fa7f",
    "ab7bf684f805a2e3", "8a091ed32fe2b85f", "fb94dd5f108e9c21", "3ff1b7c385bb47fb", "bb9d4d54c821ba61",
    "46917db3b0d2aadd", "fe711d5415e71830", "313bcb90af7d8725", "a8a5e649748079dc", "521769b941b9db1b",
    "b28468627dafa453", "933bb2a599a75587", "43d52a3db4e5ac27", "76a41d1483eadeaf", "bbdfb9393e63d3db",
    "cfb2a89283616084", "837585736d742dbf", "2eeee74872c97024", "556bd3c545502c88", "1499d33734da5686",
))


def _normalize_spin_derivative(props):
    """Read the original NiO archive in eV per unit spin without changing the file."""
    if (props.get("source") != "DeepSPIN-NiO" or
            props.get("provenance_id") != DEEPSPIN_NIO_SOURCE or
            "effective_field" not in props):
        return
    values = np.asarray(props["effective_field"])
    if values.shape != (32, 3):
        return
    key = hashlib.sha256(values.astype("<f4").tobytes()).hexdigest()[:16]
    if key in _NIO_V1_FIELDS:
        props["effective_field"] = values / DEEPSPIN_NIO_RADIUS * DEEPSPIN_NIO_MOMENT
