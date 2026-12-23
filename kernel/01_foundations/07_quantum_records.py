

# Canonical electronic/EPC records are ragged even for a fixed orbital basis.
# Keep host arrays graph-local until the response loss contracts a labelled
# block. In particular PyG must never offset a k index as if it were an atom.
_BAND_TARGETS = {
    "eigenvalues": "band_eigenvalues_ev", "band_gap_ev": "band_gap_ev",
    "direct_gap_ev": "band_direct_gap_ev", "H_realspace": "hamiltonian_realspace_ev",
    "S_realspace": "overlap_realspace",
}
_EPC_TARGETS = {"g_mnnu_sq": "epc_g_mev", "linewidth_mev": "electron_linewidth_mev",
                "phonon_freq_mev": "phonon_freq_mev"}
_QUANTUM_LABELS = (*_BAND_TARGETS.values(), *_EPC_TARGETS.values())
_QUANTUM_RANKS = {"k_points": 2, "q_points": 2, "eigenvalues": 2, "eigenvectors": 3,
                  "phonon_freq_mev": 2, "dynamical_short": 3, "phonon_modes": 4, "g_mnnu_sq": 5, "g_mnnu": 5,
                  "linewidth_mev": 2, "H_realspace": 3, "S_realspace": 3,
                  "block_index": 2, "band_gap_ev": 0, "direct_gap_ev": 0,
                  "n_occupied": 0, "fermi_ev": 0, "vbm_ev": 0, "mean_potential_ev": 0,
                  "energy_zero_ev": 0}
_BAND_FRAME_FIELDS = {"active_shells": 2, "orbital_permutation": 2, "orbital_phase": 2, "reference_cell": 2,
                      "reference_positions": 2, "reference_atomic_numbers": 1,
                      "band_edge_projection": 1, "active_electrons": 0, "k_weights": 1, "band_indices": 1}
_EPC_FRAME_FIELDS = {"q_weights": 1, "epc_initial_bands": 1, "epc_final_bands": 1,
                     "dynamical_quadrupole": 4, "epc_born_input": 3, "q_tf_inv_angstrom": 0, "masses_amu": 1,
                     "temperature_k": 0, "temperature_grid_k": 1, "chemical_potentials_ev": 1,
                     "scattering_bands": 1, "phfreq_cutoff_mev": 0, "broadening_ev": 0, "epc_screening_input": 2,
                     "epc_range_tensor": 2, "epc_phase_origin": 0, "epc_lab_frame": 0,
                     "epc_metal_input": 0, "epc_dn_dmu": 0, "epc_initial_groups": 2, "epc_final_groups": 3, "epc_mode_groups": 2}
_QUANTUM_RANKS.update(_BAND_FRAME_FIELDS)
_QUANTUM_RANKS.update(_EPC_FRAME_FIELDS)
_QUANTUM_COMPLEX = {"dynamical_short", "g_mnnu", "eigenvectors", "phonon_modes", "H_realspace", "S_realspace", "orbital_phase"}


@dataclass
class _QuantumRecord:
    inputs: Dict[str, Any] = field(default_factory=dict)
    targets: Dict[str, Any] = field(default_factory=dict)
    block_index: Dict[str, np.ndarray] = field(default_factory=dict)
    epc_range: Optional[str] = None
    phase_target: Optional[Tuple[np.ndarray, np.ndarray]] = None
    # A mass-weighted short-range operator is a PES target only. It
    # never supplies a mode, a frequency or a screening input at inference.
    dynamical_target: Optional[Tuple[np.ndarray, np.ndarray, Union[float, np.ndarray]]] = None
    gap_scope: Optional[str] = None
    force_purity: Optional[np.ndarray] = None
    transitions: Optional["FrozenOpticalTransitions | _IndexedOpticalFrame"] = None
    electron_hole: Optional["ElectronHoleTransitions"] = None
    optical_cubature: Optional["OpticalKRule"] = None
    shg_symmetry: Optional["_EquilibriumSHG"] = None
    shg_sampling: Optional["_SHGSampling"] = None
    # Host constants only. Never move a double tensor onto an FP32-only device.
    photon_axes: Optional[Dict[str, np.ndarray]] = None

    @property
    def epc(self):
        return any(key in self.targets for key in _EPC_TARGETS.values())


def _quantum_groups(handle):
    for name, fields in (("electronic", _BAND_TARGETS), ("epc", _EPC_TARGETS)):
        if name in handle:
            if name == "epc" and "g_mnnu" in handle[name]:
                if "g_mnnu_sq" in handle[name]:
                    raise ValueError("Use one EPC amplitude source, g_mnnu or g_mnnu_sq")
                fields = {**fields, "g_mnnu": "epc_g_mev"}
            yield handle[name], fields


def _quantum_field(group, key, n):
    """Return a dataset, optional mask and a selector per graph.

    Dense [B,...], single-structure [...], shared meshes and row pointers
    (k_ptr/q_ptr/block_ptr) are distinct layouts. CSR indices are local
    primitive atom ids and integer lattice translations, never distances.
    """
    obj = group[key]
    csr = isinstance(obj, h5py.Group)
    ds = obj["data"] if csr else obj
    mask = obj.get("mask") if csr else group.get(key + "_mask")
    if mask is None:
        mask = group.get("masks/" + key)
    if mask is None:
        mask = group.file.get("masks/" + group.name.strip("/") + "/" + key)
    if mask is None:
        mask = group.file.get("masks/" + key)
    rank = _QUANTUM_RANKS[key]
    if key == "linewidth_mev" and "temperature_grid_k" in group:
        rank = 3  # [k,T,initial], also compatible with ragged k_ptr
    if key in _QUANTUM_COMPLEX and ds.dtype.kind != "c" and ds.ndim > rank and ds.shape[-1] == 2:
        # A batched real 2x2 matrix can look like a single complex
        # pair. Prefer the leading structure axis in this one ambiguity,
        # unless the source explicitly sets complex_pair=True.
        paired = (ds.ndim == rank+2 or csr or ds.shape[0] != n or key in ("phonon_modes", "g_mnnu")
                  or (key != "orbital_phase" and ds.shape[-3] == ds.shape[-2] != 2))
        if ds.attrs.get("complex_pair", paired):
            rank += 1
    axis = ("block" if key in ("H_realspace", "S_realspace", "block_index") else
            "q" if key in ("dynamical_short", "phonon_modes", "phonon_freq_mev", "q_points", "q_weights", "epc_mode_groups") else
            "atom" if key in ("active_shells", "band_edge_projection", "orbital_phase", "orbital_permutation", "reference_positions",
                              "reference_atomic_numbers", "dynamical_quadrupole", "epc_born_input", "masses_amu") else
            "common" if key in ("reference_cell", "band_indices", "epc_initial_bands", "epc_final_bands",
                                "epc_screening_input", "temperature_grid_k", "chemical_potentials_ev",
                                "scattering_bands", "epc_range_tensor") else "k")
    ptr = group.get(axis + "_ptr") if rank and axis != "common" else None
    if axis == "atom" and ptr is None and ds.ndim == rank:
        ptr = group.file.get("structures/atom_ptr")
    if csr:
        if key not in ("H_realspace", "S_realspace"):
            raise ValueError(f"{obj.name} is not a supported CSR field")
        boundaries = np.asarray(group.file["structures/atom_ptr"], dtype=np.int64)
        if obj["indptr"].shape != (int(boundaries[-1])+1,):
            raise ValueError(f"{obj.name}/indptr must have one entry per atom plus one")
        ptr = np.asarray(obj["indptr"][boundaries], dtype=np.int64)
    if ptr is not None:
        ptr = np.asarray(ptr, dtype=np.int64)
        if ptr.shape != (n+1,) or ptr[0] or ptr[-1] != len(ds) or (np.diff(ptr) < 0).any():
            raise ValueError(f"Bad {axis} pointers for {ds.name}")
        return ds, mask, ptr
    if ds.ndim == rank+1 and ds.shape[0] == n:
        return ds, mask, "batch"
    if ds.ndim == rank and (n == 1 or key in ("k_points", "q_points", "k_weights", "q_weights")
                            or axis == "common" or (not rank and key in _EPC_FRAME_FIELDS)):
        return ds, mask, "common"
    raise ValueError(f"{ds.name} shape {ds.shape} needs a structure axis or {axis}_ptr")


def _quantum_layout(handle):
    n = len(handle["structures/atom_ptr"])-1
    # A stream worker owns the read-only handle. Keep its pointer arrays
    # in Python for its lifetime rather than rescanning all atoms per batch.
    cached = getattr(handle, "_e3mu_quantum_layout", None)
    if cached is not None:
        return cached
    extra = ("k_points", "n_occupied", "eigenvectors", "fermi_ev", "block_index",
             "energy_zero_ev", "vbm_ev", "mean_potential_ev", *_BAND_FRAME_FIELDS)
    layout = {key: _quantum_field(group, key, n) for group, fields in _quantum_groups(handle)
              for key in (*fields, *(extra if fields is _BAND_TARGETS else ("q_points", "phonon_modes", "dynamical_short", *_EPC_FRAME_FIELDS)))
              if key in group}
    if handle.mode == "r":
        handle._e3mu_quantum_layout = layout
    return layout


def _quantum_selection(layout, i, n):
    ds, mask, kind = layout
    row = slice(*kind[i:i+2]) if isinstance(kind, np.ndarray) else i if kind == "batch" else ()
    if mask is None:
        return row, True
    if mask.ndim == 0:
        return row, mask[()]
    if mask.shape == (n,) or mask.shape[0] == n and mask.shape[0] != ds.shape[0]:
        return row, mask[i]
    return row, mask[row]


def _quantum_support(handle, n):
    """Scan observation bits only. Do not load five-axis g^2 to index a file."""
    def observed(group, key):
        layout = _quantum_field(group, key, n)
        ds, mask, kind = layout
        rows = np.diff(kind) > 0 if isinstance(kind, np.ndarray) else np.full(n, ds.size > 0)
        if mask is not None:
            if mask.shape == (n,):
                values = np.asarray(mask)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite mask for {ds.name}")
                rows &= values > 0
            else:
                for i in np.flatnonzero(rows):
                    _, bits = _quantum_selection(layout, i, n)
                    if not np.isfinite(bits).all():
                        raise ValueError(f"Nonfinite mask for {ds.name}")
                    rows[i] = np.any(bits > 0)
        return rows
    result = {}
    for group, fields in _quantum_groups(handle):
        for key, metric in fields.items():
            if key not in group:
                continue
            rows = observed(group, key)
            if key == "phonon_freq_mev" and "phonon_modes" in group:
                rows &= ~observed(group, "phonon_modes")
                if not rows.any():
                    continue
            result[metric] = rows
        if group.name == "/epc" and "dynamical_short" in group:
            result["dynamical_short"] = observed(group, "dynamical_short")
    return result


def _quantum_csr_index(obj, row, i):
    atom = obj.file["structures/atom_ptr"]
    first, last = map(int, atom[i:i+2])
    p = np.asarray(obj["indptr"][first:last+1], dtype=np.int64)
    col = np.asarray(obj["indices"][row], dtype=np.int64)
    if np.any(np.diff(p) < 0):
        raise ValueError(f"{obj.name} CSR indptr is not monotone")
    src = np.repeat(np.arange(last-first), np.diff(p))
    if col.ndim == 2 and col.shape[1] == 4:
        col, offsets = col[:, 0], col[:, 1:]
    else:
        name = "cell_offsets" if "cell_offsets" in obj else "R"
        offsets = np.asarray(obj[name][row]) if name in obj else np.zeros((len(col), 3), dtype=int)
    if obj.attrs.get("global_indices", False):
        col = col-first
    if offsets.shape != (len(src), 3) or not np.equal(offsets, offsets.round()).all() or (
            col.shape != src.shape or (col < 0).any() or (col >= last-first).any()):
        raise ValueError(f"Invalid CSR block indices in {obj.name}")
    return np.column_stack((src, col, offsets)).astype(np.int64)


def _band_occupation_count(value):
    """Number of occupied eigenvectors, with zero reserved for unspecified filling."""
    raw = np.asarray(value)
    if raw.size == 1 and raw.dtype.kind in "iuf":
        scalar = raw.item()
        if math.isfinite(scalar) and 0 <= scalar < 2**63 and int(scalar) == scalar:
            return int(scalar)
    raise ValueError("n_occupied must be a nonnegative integer eigenvector count")


def _quantum_axis_indices(value, width, field):
    """Column order is spectral order. Never shift an observed window silently."""
    ids = np.asarray(value)
    if (ids.ndim != 1 or not ids.size or not np.isfinite(ids).all() or
            not np.equal(ids, np.rint(ids)).all() or ids[0] < 0 or
            (np.diff(ids.astype(float)) <= 0).any() or (width and ids[-1] >= width)):
        raise ValueError(f"{field} must list increasing zero-based band indices in the model basis")
    return ids.astype(np.int64)


def _local_orbital_order(shells):
    names = (("s",), ("py", "pz", "px"), ("dxy", "dyz", "dz2", "dxz", "dx2-y2"))
    return tuple(label+"*"*shells[:i].count(l) for i,l in enumerate(shells) for label in names[l])


def _quantum_frame(record, group, row):
    """Transform declared orbital frames once, before H -> H - mu S.

    permutation[i,a] is the source column for canonical orbital a of atom i.
    The corresponding source ket equals phase[i,a] times the canonical ket.
    This gives H_can = U H_src U†, C_can = U C_src. Translation phases in
    atomic-gauge eigenvectors are additional to those local orbital phases.
    """
    if group is None:
        return
    inp = record.inputs
    attrs = group.attrs
    def attr(key, default=""):
        v = attrs.get(key, default)
        return v.decode() if isinstance(v, bytes) else v
    def flag(name):
        value = str(attr(name)).strip().lower()
        if value not in ("true", "false", "0", "1"):
            raise ValueError(f"Declare {name} as true or false")
        return value in ("true", "1")
    basis = attr("orbital_basis", attr("orbital_basis_spec"))
    if basis:
        inp["orbital_basis"] = _orbital_name(_orbital_shells(basis))
    if "enable_soc" in attrs:
        inp["enable_soc"] = flag("enable_soc")
    if "gap_scope" in attrs:
        scope = str(attr("gap_scope")).strip().lower()
        if scope not in ("path", "subset", "mesh", "full", "bz"):
            raise ValueError("electronic/gap_scope must describe a path, subset, mesh, full or BZ gap")
        record.gap_scope = scope
    if "gap_reference" in attrs and "enable_soc" in inp:
        reference = str(attr("gap_reference")).strip().lower()
        if reference in ("scalar", "spinor") and (reference == "spinor") != inp["enable_soc"]:
            raise ValueError("Gap reference conflicts with the electronic spinor convention")
    if "active_electrons" in inp:
        spin = inp.get("enable_soc")
        if spin is None:
            raise ValueError("active_electrons requires explicit enable_soc and excludes frozen cores")
        occ = _band_occupation_count(float(inp["active_electrons"])/(1 if spin else 2))
        if int(inp.get("n_occupied", occ)) != occ:
            raise ValueError("Inconsistent active_electrons and n_occupied")
        inp["n_occupied"] = occ
    if "band_indices" in inp:
        ids = inp["band_indices"]
        band = record.targets.get("band_eigenvalues_ev")
        if band is not None and len(ids) != band[0].shape[1]:
            raise ValueError("band_indices length does not match eigenvalues")
    gauge = str(attr("bloch_gauge", "cell")).lower()
    if gauge not in ("cell", "atomic"):
        raise ValueError("Expected cell or atomic Bloch gauge")
    order = attr("orbital_order", None)
    spin_order = str(attr("spin_order", "interleaved")).lower()
    if spin_order not in ("interleaved", "blocked"):
        raise ValueError("Expected interleaved or blocked spins")
    changed = (order is not None or spin_order == "blocked" or "orbital_permutation" in inp or
               "orbital_phase" in inp or (gauge == "atomic" and "eigenvectors" in inp))
    if not changed and not any(k in inp for k in ("reference_cell", "reference_atomic_numbers", "reference_positions")):
        return
    data = group.file["structures"]
    start, stop = map(int, data["atom_ptr"][row:row+2])
    n = stop-start
    for key, name in (("reference_cell", "cell"), ("reference_atomic_numbers", "atomic_numbers"),
                      ("reference_positions", "positions")):
        if key in inp:
            expected = data[name][row] if name == "cell" else data[name][start:stop]
            if inp[key].shape != expected.shape or not np.allclose(inp[key], expected, atol=1.e-6, rtol=1.e-7):
                raise ValueError(f"Inconsistent primitive frame {key} at row {row}")
    if not changed:
        return
    if not basis or "enable_soc" not in inp:
        raise ValueError("Orbital conversion requires declared orbital_basis and enable_soc")
    soc = inp["enable_soc"]
    canonical = _local_orbital_order(_orbital_shells(basis))
    d = len(canonical)*(2 if soc else 1)
    if "orbital_permutation" in inp:
        if order is not None or spin_order != "interleaved":
            raise ValueError("orbital_permutation already specifies the complete spin-orbital order")
        perm = inp["orbital_permutation"]
        if perm.shape != (n, d) or not np.array_equal(np.sort(perm, axis=1), np.tile(np.arange(d), (n, 1))):
            raise ValueError("Expected a zero-based bijection per atom")
        perm = perm.astype(np.int64)
    else:
        if order is None:
            order = canonical
        elif isinstance(order, str):
            order = order.replace(",", " ").split()
        order = [str(x.decode() if isinstance(x, bytes) else x).lower().replace("_", "") for x in order]
        if sorted(order) != sorted(canonical):
            # Legacy files gave p and d radial copies the same names.
            # Match the nth occurrence bijectively, never reuse column zero.
            old = [v.rstrip("*") if v[0] in ("p","d") else v for v in canonical]
            if sorted(order)!=sorted(old):
                raise ValueError(f"Source orbital_order incompatible with {canonical}")
            order = [s+"*"*order[:j].count(s) if s[0] in ("p","d") else s for j,s in enumerate(order)]
        ids = np.array([order.index(label) for label in canonical])
        if soc:
            ids = ((2*ids[:, None]+np.arange(2)) if spin_order == "interleaved" else
                   (ids[:, None]+len(ids)*np.arange(2))).ravel()
        elif spin_order == "blocked":
            raise ValueError("Blocked spin order requires spinors")
        perm = np.tile(ids, (n, 1))
    phase = inp.get("orbital_phase", np.ones((n, d)))
    if phase.shape == (n, d, 2):
        phase = phase[..., 0]+1j*phase[..., 1]
    if phase.shape != (n, d) or not np.allclose(np.abs(phase), 1., atol=1.e-6, rtol=0.):
        raise ValueError("orbital_phase must have unit modulus per local spin-orbital")
    phase = phase/np.abs(phase)
    # NumPy can dispatch complex multiply to different fused/vector
    # kernels depending on the address or stride of a gathered column.
    # Use the same real operations for compact and ragged storage. Keep
    # a single (Re, Im) array and never expand a complex band matrix.
    def rotate(a, b, cos, sin):
        return (a*cos-b*sin, a*sin+b*cos)
    for key in ("hamiltonian_realspace_ev", "overlap_realspace"):
        if key not in record.targets:
            continue
        idx = record.block_index.get(key)
        v, mask = record.targets[key]
        if v.shape[1:] != (d, d, 2):
            raise ValueError("Declared orbital count does not match block width")
        if idx is None and n > 1:
            raise ValueError("Orbital frame conversion requires image-resolved block_index")
        ii, jj = idx[:, :2].T if idx is not None else np.zeros((2, len(v)), dtype=int)
        if (np.minimum(ii, jj) < 0).any() or (np.maximum(ii, jj) >= n).any():
            raise ValueError("Invalid local atom in orbital block_index")
        pos = (np.arange(len(v))[:, None, None], perm[ii, :, None], perm[jj, None, :])
        v, mask = v[pos], mask[pos]
        left, right = phase[ii, :, None], phase[jj, None, :]
        real, imag = rotate(left.real, left.imag, right.real, -right.imag)
        missing = mask[..., 0] ^ mask[..., 1]
        if np.any(missing & (np.abs(imag) > 1.e-12) & (np.abs(real) > 1.e-12)):
            raise ValueError("A complex orbital rotation needs both real and imaginary components")
        mask = np.where((np.abs(real) < 1.e-12)[..., None], mask[..., ::-1], mask)
        realigned = np.stack(rotate(v[..., 0], v[..., 1], real, imag), -1)
        record.targets[key] = (np.where(mask, realigned, 0.), mask)
    if "eigenvectors" in inp:
        vec = inp["eigenvectors"]
        if vec.ndim != 4 or vec.shape[1] != n*d or vec.shape[-1] != 2:
            raise ValueError("Eigenvector rows must match primitive atoms and spin-orbitals")
        ids = (perm+np.arange(n)[:, None]*d).ravel()
        # Gather the orbital axis alone. Combining two nonadjacent advanced
        # indices silently puts the orbital axis before k in NumPy.
        vec = np.take(vec, ids, axis=1)
        real = phase.real[None]
        imag = phase.imag[None]
        if gauge == "atomic":
            axes = np.asarray(data["pbc"][row], bool)
            reciprocal = _epc_reciprocal(data["cell"][row], axes)
            k = inp.get("k_points")
            if k is None or len(k) != len(vec):
                raise ValueError("Atomic Bloch gauge requires the actual fractional k mesh")
            # Compose the two gauges once per atom / spin-orbital, not
            # once per band. No repeated (k, atom*d, band) phase.
            angle = ((k@reciprocal)@data["positions"][start:stop].T)[..., None]
            real, imag = rotate(real, imag, np.cos(angle), np.sin(angle))
        inp["eigenvectors"] = np.stack(rotate(
            vec[..., 0], vec[..., 1], real.reshape(-1, n*d, 1), imag.reshape(-1, n*d, 1)), -1)
    return perm, phase


def _align_quantum_reference(record, electronic, row):
    """Put H, eigenvalues and electronic chemical potential in one energy frame.

    Already aligned files without reference metadata pass unchanged. In a
    nonorthogonal basis an energy shift is H(R) -> H(R) - mu S(R), including
    hopping blocks. A scalar shift of only the on-site diagonal would
    incorrectly change dispersions, gaps and velocities.
    """
    inputs, targets = record.inputs, record.targets
    bands = targets.get("band_eigenvalues_ev")
    if bands is not None:
        ev, observed = bands
        if ev.ndim != 2:
            raise ValueError(f"Expected a k x band eigenvalue array at row {row}")
        if observed.all() and ev.shape[1] > 1 and "n_occupied" not in inputs and "band_indices" not in inputs:
            if "fermi_ev" in inputs:
                counts = (ev < inputs["fermi_ev"]).sum(-1)
                if np.all(counts == counts[0]) and 0 < counts[0] < ev.shape[1]:
                    inputs["n_occupied"] = int(counts[0])
            # A unique pair of adjacent bands can specify the occupied
            # subspace when the source supplies gaps but no Fermi energy.
            if "n_occupied" not in inputs:
                gaps = {"band_gap_ev": np.maximum(0., ev[:, 1:].min(0)-ev[:, :-1].max(0)),
                        "band_direct_gap_ev": np.diff(ev, axis=-1).min(0)}
                matches = [np.isclose(v, targets[k][0], atol=1.e-5, rtol=1.e-5) for k, v in gaps.items()
                           if k in targets and targets[k][1].all() and float(targets[k][0]) > 0.]
                if matches:
                    ids = np.flatnonzero(np.logical_and.reduce(matches))
                    if len(ids) == 1:
                        inputs["n_occupied"] = int(ids[0]+1)
    if electronic is None:
        return
    default = "energy_zero_ev" if "energy_zero_ev" in inputs else "fermi_ev" if "fermi_ev" in inputs else "as_stored"
    reference = electronic.attrs.get("energy_reference", default)
    if isinstance(reference, bytes):
        reference = reference.decode()
    reference = str(reference).strip().lower()
    if reference in ("as_stored", "aligned", "none") or (not targets and "chemical_potentials_ev" not in inputs):
        return
    key = {"fermi": "fermi_ev", "ef": "fermi_ev", "vbm": "vbm_ev",
           "mean_potential": "mean_potential_ev"}.get(reference, reference)
    if key == "vbm_ev" and key not in inputs and bands is not None and "n_occupied" in inputs:
        count = int(inputs["n_occupied"])
        ids = inputs.get("band_indices", np.arange(ev.shape[-1]))
        col = np.flatnonzero(ids == count-1)
        if col.size and observed[:, col[0]].all():
            inputs[key] = ev[:, col[0]].max()
    if key not in ("fermi_ev", "energy_zero_ev", "vbm_ev", "mean_potential_ev") or key not in inputs:
        raise ValueError(f"Missing or unsupported electronic energy reference {reference!r} at row {row}")
    mu = float(inputs[key])
    if not mu:
        return
    if bands is not None:
        targets["band_eigenvalues_ev"] = np.where(observed, ev-mu, 0.), observed
    for key in ("fermi_ev", "vbm_ev", "mean_potential_ev", "energy_zero_ev"):
        if key in inputs:
            inputs[key] = float(inputs[key])-mu
    if "chemical_potentials_ev" in inputs:
        inputs["chemical_potentials_ev"] = np.asarray(inputs["chemical_potentials_ev"], float)-mu
    hkey, skey = "hamiltonian_realspace_ev", "overlap_realspace"
    if hkey not in targets:
        return
    h, bits = targets[hkey]
    hi = record.block_index.get(hkey)
    if skey in targets:
        s, mask = targets[skey]
        si = record.block_index.get(skey)
        if (hi is None) != (si is None):
            raise ValueError("Reference alignment requires matching H/S block indices")
        if hi is not None and not np.array_equal(hi, si):
            lookup = {tuple(key): j for j, key in enumerate(si)}
            if len(lookup) != len(si) or any(tuple(key) not in lookup for key in hi):
                raise ValueError("Reference alignment requires unambiguous overlap blocks for labelled H")
            indices = [lookup[tuple(key)] for key in hi]
            s, mask = s[indices], mask[indices]
        if s.shape != h.shape or np.any(bits & ~mask):
            raise ValueError("Reference alignment requires S for every observed H element")
    elif electronic.attrs.get("orthogonal_wannier", False):
        if hi is None:
            ptr = electronic.file["structures/atom_ptr"]
            onsite = np.arange(len(h)) < (ptr[row+1]-ptr[row])
        else:
            onsite = (hi[:, 0] == hi[:, 1]) & (hi[:, 2:] == 0).all(-1)
        s = np.zeros_like(h)
        s[onsite, :, :, 0] = np.eye(h.shape[-2])
    else:
        raise ValueError("Shifting H requires S_realspace or orthogonal_wannier=True. "
                         "Declare energy_reference='as_stored' for pre-aligned H.")
    targets[hkey] = np.where(bits, h-mu*s, 0.), bits


def _short_dynamical_reference(values, mask, atoms, q, ds, i):
    """Audit short-range D in mass coordinates. Each q is one indivisible label."""
    def attribute(key, fallback=""):
        a = ds.attrs.get(key, fallback)
        return str(a.decode() if isinstance(a, bytes) else a).strip().lower()
    n = 3*atoms
    if q is None or values.shape != (len(q), n, n, 2):
        raise ValueError(f"{ds.name} requires q_points and Q x 3N x 3N complex matrices at row {i}")
    unit = attribute("unit", attribute("units")).replace("å", "angstrom").replace("^", "").replace("²", "2")
    if (unit not in ("ev/angstrom2/amu", "ev/angstrom2/u") or attribute("range") != "short"
            or attribute("bloch_gauge") != "cell"):
        raise ValueError(f"{ds.name} needs short, cell-periodic eV/angstrom^2/amu labels")
    if "epc_range_tensor" in ds.attrs:
        if "epc_ewald" in ds.attrs:
            raise ValueError(f"{ds.name} must specify exactly one short-range separation")
        ewald = _epc_metric_tensor(ds.attrs["epc_range_tensor"])
    else:
        ewald = float(ds.attrs.get("epc_ewald", np.nan))
        if not math.isfinite(ewald) or ewald <= 0.:
            raise ValueError(f"{ds.name} needs the positive epc_ewald used for dipole subtraction")
    bits = mask.reshape(len(q), -1)
    keep = bits.all(-1)
    if np.any(keep != bits.any(-1)):
        raise ValueError(f"Partial or nonfinite phonon operator in {ds.name} row {i}")
    if not keep.any():
        return None
    z = values[..., 0]+1j*values[..., 1]
    tol = 2.e-6 if values.dtype.itemsize <= 4 else 1.e-11
    scale = np.max(np.abs(z), axis=(1, 2)).clip(min=1.e-15)
    if np.any(np.max(abs(z-z.conj().transpose(0, 2, 1)), axis=(1, 2)) > tol*scale):
        raise ValueError(f"Non-Hermitian phonon operator in {ds.name} row {i}")
    return np.ascontiguousarray(values, dtype=np.float64), keep, ewald


# Band windows are independent of a ragged k/q grid. A column mask
# describes the same Hilbert subspace on every dependent tensor.
_QUANTUM_COLUMN_FIELDS = ("band_indices", "epc_initial_bands", "epc_final_bands", "scattering_bands")
_QUANTUM_COLUMN_AXES = {
    "eigenvalues": (("band_indices", 1),),
    "eigenvectors": (("band_indices", 2),),
    "epc_initial_groups": (("epc_initial_bands", 1),),
    "epc_final_groups": (("epc_final_bands", 2),),
    "linewidth_mev": (("epc_initial_bands", -1),),
    "g_mnnu": (("epc_final_bands", 2), ("epc_initial_bands", 3)),
    "g_mnnu_sq": (("epc_final_bands", 2), ("epc_initial_bands", 3)),
}


def _electronic_optical_inputs(handle, i, record, *, transitions=True, pairs=True, cubature=True):
    """Optional *input* operators shared by training and blind prediction.

    This code must stay independent of supervised band columns, spectra
    and their masks. A live calculation need not open an external teacher.
    """
    row=str(int(i))
    if "optical_symmetry" in handle:
        record.shg_symmetry=_EquilibriumSHG.read(handle,i)
    if (transitions or "optical_preparation" in handle) and "ipa_transitions" in handle:
        node=handle["ipa_transitions"].get(row)
        if node is not None and (transitions or "sampled_shg" in node):
            frame=_IndexedOpticalFrame.open(node)
            if transitions:record.transitions=frame
            if "sampled_shg" in node:record.shg_sampling=_SHGSampling.read(node,frame)
    if cubature and "optical_cubature" in handle:
        node=handle["optical_cubature"].get(row)
        if node is not None:
            record.optical_cubature=OpticalKRule.read(node)
    if pairs and "electron_hole" in handle:
        node=handle["electron_hole"].get(row)
        if node is not None:
            record.electron_hole=ElectronHoleTransitions.read(node)
    return record


def _optical_observation_metadata(handle,index,channel,*,inference=False,spectrum=None):
    """Resolve the observation convention without reading a spectral value.

    An input-only archive may declare the same contract under metadata
    or on the root. Per-row declarations override shared attributes.
    """
    if spectrum is None:spectrum=handle.get("labels/"+channel+"_spectrum")
    attrs=spectrum.attrs if spectrum is not None else {}
    def read(key,default,alias=None):
        ds=handle.get("metadata/"+key)
        if ds is None and key=="rpa_interband_only" and not inference:
            ds=handle.get("labels/"+key)
        if ds is None:
            raw=attrs.get(alias or key,attrs.get(key,handle.attrs.get(key,default)))
        else:
            raw=ds[index] if ds.ndim else ds[()]
        val=np.asarray(raw).item()
        return val.decode() if isinstance(val,bytes) else val
    def flag(name):
        value=read(name,False)
        if isinstance(value,(float,int)) and value not in (0.,1.):
            raise ValueError(f"Invalid {name} at row {index}")
        return _coerce_config_bool(value)
    if channel=="bse":
        return dict(bse_resonant_eta_ev=_bse_eta(read("bse_resonant_eta_ev",-1.)),
                    bse_native_axis=flag("bse_native_axis"),
                    bse_resonant_reference=_bse_reference(read("bse_resonant_reference","kernel")))
    if channel=="shg":
        m=dict(shg_observation_gain=_observation_gain(read("shg_observation_gain",1.,"observation_gain")))
        m["shg_retarded_eta_ev"]=_shg_pump_eta(read("shg_retarded_eta_ev",0.))
        ref=read("shg_energy_reference",None)
        if ref is not None:m["shg_energy_reference"]=str(ref)
        return m
    if channel in ("rpa","ipa"):
        # IPA and screened RPA share a frequency argument. Keep an omitted
        # declaration distinct from an explicit request for zero width.
        info = dict(rpa_interband_only=flag("rpa_interband_only")) if channel=="rpa" else {}
        width=read("linear_retarded_eta_ev",None)
        if width is not None:info["linear_retarded_eta_ev"]=_linear_eta(width)
        if channel=="rpa" and flag("static_from_linear_spectrum"):
            info["static_from_linear_spectrum"]=True
        return info
    raise ValueError(f"Unsupported spectrum {channel!r}")


def _merge_linear_metadata(fields, values):
    key="linear_retarded_eta_ev"
    if key in values and key in fields and not math.isclose(values[key], fields[key], rel_tol=1.e-6):
        raise ValueError("IPA and RPA require the same observation width in one row")
    fields.update(values)


def _read_quantum_record(handle, i, layout, *, mesh_only=False):
    n = len(handle["structures/atom_ptr"])-1
    record = _QuantumRecord()
    complex_g = None
    meshes = {}
    axes = {"k_weights": ("k",), "q_weights": ("q",),
            "epc_initial_groups": ("k",), "epc_final_groups": ("k", "q"), "epc_mode_groups": ("q",),
            "eigenvalues": ("k",), "eigenvectors": ("k",), "linewidth_mev": ("k",),
            "dynamical_short": ("q",), "phonon_freq_mev": ("q",), "phonon_modes": ("q",), "g_mnnu_sq": ("k", "q"),
            "g_mnnu": ("k", "q")}
    # Trim each padded k or q slot from every tensor in that same frame.
    order = dict.fromkeys(_QUANTUM_COLUMN_FIELDS, 0)
    order.update(k_points=0, q_points=0, phonon_modes=1)
    columns = {}
    for key in sorted(layout, key=lambda k: order.get(k, 2)):
        if mesh_only and key not in ("k_points", "q_points", "n_occupied", "active_electrons",
                                     "active_shells", "band_edge_projection", "k_weights", "band_indices", *_EPC_FRAME_FIELDS):
            if ("chemical_potentials_ev" not in layout or
                    key not in ("fermi_ev", "energy_zero_ev", "mean_potential_ev", "vbm_ev")):
                continue
        field_spec = layout[key]
        ds = field_spec[0]
        row, bits = _quantum_selection(field_spec, i, n)
        if not np.isfinite(bits).all():
            raise ValueError(f"Nonfinite mask for {ds.name} at row {i}")
        if not np.any(bits > 0):
            if key in ("k_points", "q_points"):
                meshes[key[0]] = np.zeros(0, dtype=bool)
            elif key in _QUANTUM_COLUMN_FIELDS and np.ndim(bits) == 1:
                columns[key] = np.zeros_like(bits, dtype=bool)
            continue
        if any(axis in meshes and not meshes[axis].any() for axis in axes.get(key, ())):
            continue
        raw = np.asarray(ds[row])
        if not raw.size:
            continue
        if np.iscomplexobj(raw):
            raw = np.stack((raw.real, raw.imag), -1)
        if key in ("H_realspace", "S_realspace", "eigenvectors", "dynamical_short") and raw.ndim == 3:
            raw = np.stack((raw, np.zeros_like(raw)), -1)
        if key in ("k_points", "q_points") and np.ndim(bits):
            if raw.ndim != 2 or raw.shape[-1] != 3:
                raise ValueError(f"Invalid mesh {ds.name} at row {i}")
            valid = np.asarray(bits).reshape(len(raw), -1) > 0
            if np.any(valid.any(-1) != valid.all(-1)):
                raise ValueError(f"Partial reciprocal point at {ds.name} row {i}")
            meshes[key[0]] = valid[:, 0]
            raw, bits = raw[valid[:, 0]], True
        if key in _QUANTUM_COLUMN_FIELDS:
            if raw.ndim != 1:
                raise ValueError(f"Expected a one-dimensional band map in {ds.name} row {i}")
            keep = np.broadcast_to(np.asarray(bits) > 0, raw.shape)
            if not np.isfinite(raw[keep]).all():
                raise ValueError(f"Nonfinite active band index in {ds.name} row {i}")
            if not keep.all():
                columns[key] = keep
                raw, bits = raw[keep], True
        values, mask = _clean_masked_label(raw, bits)
        if key == "band_edge_projection":
            start, stop = handle["structures/atom_ptr"][i:i+2]
            if not mask.all():
                raise ValueError(f"Incomplete optical conditioning field {ds.name} at row {i}")
            values = _site_population(values,int(stop-start))
        for dim, axis in enumerate(axes.get(key, ())):
            keep = meshes.get(axis)
            if keep is not None and not keep.all():
                if values.shape[dim] != len(keep):
                    raise ValueError(f"Mesh mismatch at {ds.name} row {i} axis {axis}")
                values, mask = np.compress(keep, values, axis=dim), np.compress(keep, mask, axis=dim)
        for field_name, dim in _QUANTUM_COLUMN_AXES.get(key, ()):
            keep = columns.get(field_name)
            if keep is None:
                continue
            if values.ndim <= dim or values.shape[dim] != len(keep):
                raise ValueError(f"Band window mismatch in {ds.name} row {i} for {field_name}")
            if np.moveaxis(mask, dim, 0)[~keep].any():
                raise ValueError(f"Observed {ds.name} outside declared {field_name} at row {i}")
            values, mask = np.compress(keep, values, axis=dim), np.compress(keep, mask, axis=dim)
        if key in ("dynamical_short", "phonon_freq_mev", "epc_mode_groups", "phonon_modes", "g_mnnu_sq", "g_mnnu"):
            # Dense HDF5 may pad a batch to the largest cell. Only masked
            # padding may extend beyond the 3N physical displacement space.
            ptr = handle["structures/atom_ptr"]
            first_atom, last_atom = ptr[i:i+2]
            atoms = int(last_atom-first_atom)
            limits = {4: 3*atoms} if key in ("g_mnnu_sq", "g_mnnu") else {1: 3*atoms}
            if key == "phonon_modes":
                limits[2] = atoms
            elif key == "dynamical_short":
                limits[2] = 3*atoms
            for axis, limit in limits.items():
                if values.ndim <= axis:
                    raise ValueError(f"Missing phonon dimension in {ds.name} row {i}")
                if values.shape[axis] > limit:
                    take = [slice(None)]*values.ndim
                    take[axis] = slice(limit, None)
                    if mask[tuple(take)].any():
                        raise ValueError(f"Active {ds.name} beyond the physical 3N space at row {i}")
                    take[axis] = slice(limit)
                    values, mask = values[tuple(take)], mask[tuple(take)]
        if key == "dynamical_short":
            record.dynamical_target = _short_dynamical_reference(
                values, mask, atoms, record.inputs.get("q_points"), ds, i)
            continue
        if key in _QUANTUM_COLUMN_FIELDS:
            base = ds.attrs.get("index_base", 0)
            if base not in (0, 1):
                raise ValueError("Band index_base must be zero or one")
            values = _quantum_axis_indices(values.astype(np.float64)-base, None, key)
        if key in ("epc_initial_groups", "epc_final_groups", "epc_mode_groups", "block_index"):
            if values.dtype.kind not in "iuf" or np.any(values != np.rint(values)) or np.any(abs(values) >= 2.**63):
                raise ValueError(f"{key} needs integer indices")
            values = values.astype(np.int64)
            if key == "block_index" and (values.ndim != 2 or values.shape[1] != 5):
                raise ValueError("Expected block_index rows (source, target, R1, R2, R3)")
        if key == "epc_range_tensor":
            unit = ds.attrs.get("unit", ds.attrs.get("units", "angstrom^2"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).lower().replace("å", "angstrom")
            if unit.replace("^", "").replace("²", "2") not in ("angstrom2", "a2"):
                raise ValueError("EPC Ewald attenuation Q.T @ A @ Q requires A in angstrom^2")
        if key == "epc_phase_origin":
            base = ds.attrs.get("index_base", 0)
            if base not in (0, 1):
                raise ValueError("epc_phase_origin index_base must be zero or one")
            values = np.asarray(values, np.float64)-base
        if key == "dynamical_quadrupole":
            unit = ds.attrs.get("unit", ds.attrs.get("units", "e angstrom"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).lower().replace(" ", "").replace("å", "angstrom")
            if unit in ("ebohr", "ea0"):
                values = values*.529177210903
            elif unit not in ("eangstrom", "e*angstrom"):
                raise ValueError("Dynamical quadrupoles require e angstrom or e bohr")
            values = _validate_epc_quadrupole(values, len(values))
        if key == "masses_amu":
            unit = ds.attrs.get("unit", ds.attrs.get("units", "amu"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).strip().lower()
            if unit not in ("u", "amu", "da") or (values <= 0.).any():
                raise ValueError("masses_amu requires positive atomic masses in u")
        if key == "epc_dn_dmu":
            # Static number response per physical periodic measure, both spins.
            # No hidden conversion by the volume of vacuum-padded cells.
            unit = ds.attrs.get("unit", ds.attrs.get("units", "1/(eV angstrom^d)"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).lower().replace(" ", "").replace("å", "angstrom")
            units = ("1/(evangstrom^d)", "ev^-1angstrom^-d")
            if unit not in units and "structures/pbc" in handle:
                rank = int(np.count_nonzero(handle["structures/pbc"][i]))
                units += tuple(s.replace("d", str(rank)) for s in units)
            if (values < 0.).any() or unit not in units:
                raise ValueError("epc_dn_dmu requires nonnegative dn/dmu in 1/(eV angstrom^d)")
        if key == "linewidth_mev":
            width = ds.attrs.get("convention", "imsigma")
            width = str(width.decode() if isinstance(width, bytes) else width).lower()
            if width in ("fwhm", "2imsigma"):
                values = values*.5
            elif width not in ("imsigma", "hwhm"):
                raise ValueError("linewidth_mev convention must be imsigma, HWHM or FWHM")
            if (values < 0.).any():
                raise ValueError("Store positive absolute electronic linewidths")
        if key == "g_mnnu":
            unit = ds.attrs.get("unit", ds.attrs.get("units", "eV"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).lower()
            if unit not in ("ev", "mev"):
                raise ValueError("Complex g_mnnu must be in eV or meV")
            amplitude = values*.001 if unit == "mev" else values
            complex_g = amplitude
            values, mask, record.phase_target = _epc_phase_reference(amplitude, mask)
        if key == "g_mnnu_sq":
            unit = ds.attrs.get("unit", ds.attrs.get("units", "eV^2"))
            unit = str(unit.decode() if isinstance(unit, bytes) else unit).lower().replace("^", "").replace("²", "2")
            if unit not in ("ev2", "mev2") or (values < 0).any():
                raise ValueError("g_mnnu_sq must be nonnegative in eV^2 or meV^2")
            if unit == "mev2":
                values = values*1.e-6
        if key in ("g_mnnu_sq", "g_mnnu"):
            key = "g_mnnu_sq"  # both representations share a physical MAE
            convention = ds.attrs.get("range", "total")
            if isinstance(convention, bytes):
                convention = convention.decode("ascii")
            record.epc_range = str(convention).strip().lower()
            if record.epc_range not in ("total", "short"):
                raise ValueError("g_mnnu_sq range must be total or short (dipole subtracted)")
        if (key == "phonon_freq_mev" and "phonon_modes" in record.inputs) or key not in (*_BAND_TARGETS, *_EPC_TARGETS):
            if not mask.all():
                raise ValueError(f"Incomplete conditioning field {ds.name} at row {i}")
            record.inputs[key] = _band_occupation_count(values) if key == "n_occupied" else values
        elif mask.any():
            metric = (_BAND_TARGETS if key in _BAND_TARGETS else _EPC_TARGETS)[key]
            record.targets[metric] = (values, mask)
            if ds.name.endswith("/data"):
                record.block_index[metric] = _quantum_csr_index(ds.parent, row, i)
    for name in ("hamiltonian_realspace_ev", "overlap_realspace"):
        if name in record.targets and "block_index" in record.inputs:
            record.block_index.setdefault(name, record.inputs["block_index"])
    _quantum_frame(record, handle.get("electronic"), i)
    _orbital_record(record,handle.get("electronic"),i)
    if not mesh_only or "chemical_potentials_ev" in record.inputs:
        _align_quantum_reference(record, handle.get("electronic"), i)
    if "phonon_modes" in record.inputs:
        if "phonon_freq_mev" not in record.inputs:
            raise ValueError("Phonon modes require their frequency grid")
        # Reorder the last g^2 index together with a supplied phonon frame.
        if "epc_g_mev" in record.targets:
            order = record.inputs["phonon_freq_mev"].argsort(axis=1, kind="stable")
            if "epc_mode_groups" in record.inputs:
                record.inputs["epc_mode_groups"] = np.take_along_axis(record.inputs["epc_mode_groups"], order, axis=1)
            record.targets["epc_g_mev"] = tuple(np.take_along_axis(v, order[None, :, None, None, :], axis=-1)
                                                for v in record.targets["epc_g_mev"])
    elif "phonon_freq_mev" in record.targets and "epc_g_mev" in record.targets:
        # The eigensolver returns a signed, sorted spectrum. Sorting just
        # the frequencies would silently permute the force derivatives.
        # Do not infer any missing branch order from a partial row.
        omega, seen = record.targets["phonon_freq_mev"]
        shape = record.targets["epc_g_mev"][0].shape
        if len(shape) != 5 or (shape[1], shape[-1]) != omega.shape:
            raise ValueError("The g and frequency observations must share a q-by-mode frame")
        complete = np.all(seen, axis=1)
        if complex_g is not None and record.phase_target is not None:
            # Purity is homogeneous of degree zero. Multiplying g by
            # sqrt(E) gives the perturbation up to a common scalar.
            # Only a complete, positive mode frame is identifiable.
            keep = record.phase_target[1] & (complete & (omega > 0.).all(-1))[None]
            if keep.any():
                force = np.zeros_like(record.phase_target[0])
                ki, qi = np.nonzero(keep)
                chunk = max(1, (1 << 18)//math.prod(complex_g.shape[2:]))
                for start in range(0, len(ki), chunk):
                    a, b = ki[start:start+chunk], qi[start:start+chunk]
                    weight = omega[b]/omega[b].mean(-1, keepdims=True)
                    part = complex_g[a, b]*np.sqrt(weight)[:, None, None, :, None]
                    force[a, b] = _epc_purities(torch.from_numpy(part).double().movedim(3, 1), torch).numpy()
                record.force_purity = force
        if np.any(np.diff(omega[complete], axis=-1) < 0.):
            order = np.broadcast_to(np.arange(omega.shape[-1]), omega.shape).copy()
            order[complete] = omega[complete].argsort(axis=-1, kind="stable")
            record.targets["phonon_freq_mev"] = (np.take_along_axis(omega, order, axis=-1), seen)
            if "epc_mode_groups" in record.inputs:
                record.inputs["epc_mode_groups"] = np.take_along_axis(record.inputs["epc_mode_groups"], order, axis=-1)
            record.targets["epc_g_mev"] = tuple(np.take_along_axis(v, order[None, :, None, None, :], axis=-1)
                                                for v in record.targets["epc_g_mev"])
    if not mesh_only:
        _electronic_optical_inputs(handle,i,record)
    return record


def _quantum_records(batch):
    records = getattr(batch, "quantum_record", None)
    return [records] if isinstance(records, _QuantumRecord) else records


def _quantum_requested(batch, socket_id):
    work = getattr(batch, "_band_snapshot", None)
    if work is not None:
        return socket_id == "band_hamiltonian" or (socket_id == "epc_socket" and work["epc"])
    # Label filtering belongs to supervised calls only. Explicit inference,
    # including a new k path without any targets, always remains available.
    return (not getattr(batch, "_curvature_probe", False) and
            (not getattr(batch, "_quantum_label_filter", False) or any(
                socket_id in _quantum_sockets(r.targets) for r in (_quantum_records(batch) or ()))))


def _quantum_sockets(labels):
    keys = set(labels)
    epc = not keys.isdisjoint(_EPC_TARGETS.values())
    band = epc or not keys.isdisjoint(_BAND_TARGETS.values())
    return ({"epc_socket"} if epc else set()) | ({"band_hamiltonian"} if band else set())


def _observed_rows(dataset, name, count):
    """Reduce masks only, bounding temporary storage independently of the frequency grid."""
    if not dataset.shape or dataset.shape[0] != count:
        raise ValueError(f"Unexpected observation axis for {name}")
    width = max(1, math.prod(dataset.shape[1:]) * dataset.dtype.itemsize)
    step = max(1, (4 << 20) // width)
    valid = np.empty(count, dtype=bool)
    for start in range(0, count, step):
        block = np.asarray(dataset[start:start+step])
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite mask for {name}")
        valid[start:start+len(block)] = (block > 0).reshape(len(block), -1).any(axis=1)
    return valid


def _component_observations(handle, name, count):
    """The router and stream planner must agree on sparse secondary axes."""
    mask = handle.get("masks/"+name)
    if mask is None:
        mask = handle.get("labels/"+name+"_mask")
    rows = np.ones(count, dtype=bool) if mask is None else _observed_rows(mask, name, count)
    weight = handle.get("weights/"+name)
    if weight is None:
        weight = handle.get("labels/"+name+"_weight")
    if weight is not None:
        raw = weight[:].reshape(count)
        if not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite weight for {name}")
        rows &= raw > 0.
    return rows


def _hdf5_observation_counts(handle, count):
    """Count structures with at least one observed component per target."""
    return {
        name: int(_component_observations(handle, name, count).sum())
        for name, column in handle["masks"].items() if isinstance(column, h5py.Dataset)
    }


def _hdf5_component_axes(handle):
    """Map storage names to observations once per canonical data source.

    A spinor fundamental gap and a scalar vertical gap need not be
    ordered. Remap only an explicitly declared second reference. In
    particular, a SOC switch alone does not identify an optical method.
    """
    labels = handle["labels"]
    fields = {name: name for name in _COMPONENT_GRAPH_LABELS.keys() & labels.keys()}
    if "direct_gap" not in fields:
        return fields
    def reference(name):
        if name not in labels:
            return ""
        value = labels[name].attrs.get("energy_reference", "")
        if isinstance(value, bytes):
            value = value.decode()
        return str(value).lower().strip().replace("-", "_")
    primary, direct = reference("band_gap"), reference("direct_gap")
    scalar = {"scalar", "nosoc", "pbe_scalar", "pbe_nosoc"}
    spinor = {"spinor", "soc", "pbe_spinor", "pbe_soc"}
    if direct == "ipa" or (primary in spinor and direct in scalar):
        if "ipa_direct_gap" in fields:
            raise ValueError("Two vertical gaps declare the IPA reference. Label the spinor and IPA axes separately.")
        fields["direct_gap"] = "ipa_direct_gap"
    return fields


def _read_hdf5_electronic_labels(handle, index, props, weights, optical_grids, component_names=None, quantum=None, spectra=None):
    if quantum is None:
        quantum = _quantum_layout(handle)
    if quantum or "optical_symmetry" in handle:
        props["quantum_record"] = _read_quantum_record(handle, index, quantum)
    labels, masks = handle["labels"], handle["masks"]
    if component_names is None:
        component_names = _hdf5_component_axes(handle)
    for name in component_names:
        raw_weight = handle.get("weights/" + name)
        if raw_weight is None:
            raw_weight = labels.get(name + "_weight")
        weight = float(raw_weight[index]) if raw_weight is not None else 1.0
        if not np.isfinite(weight):
            raise ValueError(f"Nonfinite {name}_weight at row {index}")
        dataset = masks.get(name)
        if dataset is None:
            dataset = labels.get(name + "_mask")
        mask = dataset[index] if dataset is not None else True
        if weight <= 0 or not np.any(mask):
            continue
        value = np.asarray(labels[name][index])
        if dataset is None and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite active {name} at row {index}")
        key = component_names[name] if isinstance(component_names, dict) else name
        props[key], props[key + "_mask"] = _clean_masked_label(value, mask)
        if key == "stiffness_sheet":
            props["stiffness_sheet_frame"] = _sheet_label_frame(handle, labels[name], index)
        weights[key] = weight
    if "band_gap" not in labels and "optical_gap" in labels and "optical_gap" in masks:
        observed = masks["optical_gap"][index]
        if not np.isfinite(observed).all():
            raise ValueError(f"Nonfinite optical gap mask at row {index}")
        if np.any(observed > 0):
            gap = float(np.asarray(labels["optical_gap"][index]).item())
            mixed_gap = handle.attrs.get("collection") in {_M2D_JOINT_COLLECTION, "mixed-2d-l1-v1"}
            if not mixed_gap or np.isfinite(gap):
                props["band_gap"] = gap
                weights["band_gap"] = 1.0
    if "rpa" not in optical_grids and "static_polarizability_reduced" in props:
        _merge_linear_metadata(props, _optical_observation_metadata(handle,index,"rpa"))
    for channel, grid in optical_grids.items():
        name = f"{channel}_spectrum"
        curves,bits=(labels[name],masks[name]) if spectra is None else spectra[name]
        _merge_linear_metadata(props,_optical_observation_metadata(handle,index,channel,spectrum=curves))
        mask = bits[index]
        weight = handle.get("weights/" + name)
        if weight is not None:
            weights[name] = float(weight[index])
            if not math.isfinite(weights[name]) or weights[name] < 0:
                raise ValueError(f"Invalid {name} weight at row {index}")
            if not weights[name]:
                mask = False
        value = curves[index] if np.any(mask) else np.zeros(curves.shape[1:],dtype=curves.dtype)
        props[name], props[name + "_mask"] = _clean_masked_label(value, mask)
        props[f"{channel}_energy"] = grid


def _read_hdf5_configuration_at(
    handle: Any,
    plan: HDF5StreamPlan,
    index: int,
    *,
    include_labels: bool = True,
) -> Configuration:
    """Read one indexed canonical structure without retaining corpus arrays."""
    structure_index = int(index)
    start = int(plan.atom_ptr[structure_index])
    end = int(plan.atom_ptr[structure_index + 1])
    structures = handle["structures"]
    props: Dict[str, Any] = {"group_id": plan.group_ids[structure_index]}
    _read_polarization_origins(structures, structure_index, start, end, props)
    wavefunction_shape = plan.label_shapes.get("orbital_hamiltonian", ())
    if wavefunction_shape:
        props["wavefunction_dim"] = int(wavefunction_shape[0])
    weights: Dict[str, float] = {}
    if include_labels:
        labels = handle["labels"]
        for name in HDF5_ALL_STRUCTURE_LABELS:
            if name in _COMPONENT_GRAPH_LABELS:
                continue
            mask = plan.label_masks.get(name)
            observed = mask is not None and bool(mask[structure_index])
            if name not in labels or not (observed or name in _HDF5_PHYSICAL_INPUTS):
                continue
            value = np.asarray(labels[name][structure_index])
            if observed or np.isfinite(value).all():
                props[name] = float(value) if value.shape == () else value
                weights[name] = float(observed)
        for name in HDF5_ATOM_LABELS:
            mask = plan.label_masks.get(name)
            observed = mask is not None and bool(mask[structure_index])
            if name not in labels or not (observed or name in _HDF5_PHYSICAL_INPUTS):
                continue
            value = np.asarray(labels[name][start:end])
            if observed or np.isfinite(value).all():
                props[name] = value
                weights[name] = float(observed)
        _apply_hdf5_weights(weights, plan.label_weights, structure_index)
        _read_hdf5_electronic_labels(handle, structure_index, props, weights, plan.optical_grids,
                                     getattr(plan, "component_axes", None))
    for name, values in plan.metadata_values.items():
        props[name] = values[structure_index]
    _normalize_spin_derivative(props)
    return Configuration(
        atomic_numbers=np.asarray(
            structures["atomic_numbers"][start:end], dtype=int
        ),
        positions=np.asarray(structures["positions"][start:end], dtype=float),
        properties=props,
        property_weights=weights,
        cell=np.asarray(structures["cell"][structure_index], dtype=float),
        pbc=tuple(bool(value) for value in structures["pbc"][structure_index]),
        config_type=props.get("config_type") or props.get("configuration_type") or "Default",
        head=str(props.get("method_id", "Default")),
    )


def _read_hdf5_configurations_at(
    handle: Any,
    plan: HDF5StreamPlan,
    indices: Sequence[int],
    *,
    include_labels: bool = True,
    spectra=None,
) -> List[Configuration]:
    """Read one batch with coalesced structure and ragged atom-array access."""
    requested = np.asarray(indices, dtype=np.int64).reshape(-1)
    if requested.size == 0:
        return []
    unique, inverse = np.unique(requested, return_inverse=True)
    if np.any((unique < 0) | (unique >= len(plan.group_ids))):
        raise IndexError("Canonical HDF5 structure index is out of range")
    starts = np.asarray(plan.atom_ptr[unique], dtype=np.int64)
    ends = np.asarray(plan.atom_ptr[unique + 1], dtype=np.int64)

    def ragged_rows(dataset: Any, selected: np.ndarray) -> Dict[int, np.ndarray]:
        selected = np.asarray(selected, dtype=np.int64).reshape(-1)
        output: Dict[int, np.ndarray] = {}
        cursor = 0
        while cursor < selected.size:
            run_end = cursor + 1
            while (
                run_end < selected.size
                and int(starts[selected[run_end]]) == int(ends[selected[run_end - 1]])
            ):
                run_end += 1
            atom_start = int(starts[selected[cursor]])
            atom_end = int(ends[selected[run_end - 1]])
            block = np.asarray(dataset[atom_start:atom_end])
            local = 0
            for offset in range(cursor, run_end):
                unique_position = int(selected[offset])
                count = int(ends[unique_position] - starts[unique_position])
                output[unique_position] = block[local:local + count]
                local += count
            cursor = run_end
        return output

    structures = handle["structures"]
    all_unique_positions = np.arange(unique.size, dtype=np.int64)
    numbers = ragged_rows(structures["atomic_numbers"], all_unique_positions)
    positions = ragged_rows(structures["positions"], all_unique_positions)
    cells = np.asarray(structures["cell"][unique.tolist()], dtype=float)
    pbc_values = np.asarray(structures["pbc"][unique.tolist()], dtype=bool)
    wavefunction_shape = plan.label_shapes.get("orbital_hamiltonian", ())
    properties: List[Dict[str, Any]] = [
        {
            "group_id": plan.group_ids[int(index)],
            **(
                {"wavefunction_dim": int(wavefunction_shape[0])}
                if wavefunction_shape
                else {}
            ),
        }
        for index in unique
    ]
    weights: List[Dict[str, float]] = [{} for _index in unique]
    if "has_polarization_origins" in structures:
        selected = np.flatnonzero(structures["has_polarization_origins"][unique.tolist()])
        origins = ragged_rows(structures["polarization_origins"], selected)
        for j in selected:
            properties[j]["polarization_origins"] = _validate_polarization_origins(
                origins[j], int(ends[j] - starts[j]), pbc_values[j]
            )

    if include_labels:
        labels = handle["labels"]
        for name in HDF5_ALL_STRUCTURE_LABELS:
            if name in _COMPONENT_GRAPH_LABELS:
                continue
            mask = plan.label_masks.get(name)
            if name not in labels or (mask is None and name not in _HDF5_PHYSICAL_INPUTS):
                continue
            observed = np.asarray(mask, dtype=bool)[unique] if mask is not None else np.zeros(unique.size, dtype=bool)
            active = all_unique_positions if name in _HDF5_PHYSICAL_INPUTS else np.flatnonzero(observed)
            if not active.size:
                continue
            values = np.asarray(labels[name][unique[active].tolist()])
            for value_position, unique_position in enumerate(active):
                value = np.asarray(values[value_position])
                if observed[unique_position] or np.isfinite(value).all():
                    properties[int(unique_position)][name] = float(value) if value.shape == () else value
                    weights[int(unique_position)][name] = float(observed[unique_position])
        for name in HDF5_ATOM_LABELS:
            mask = plan.label_masks.get(name)
            if name not in labels or (mask is None and name not in _HDF5_PHYSICAL_INPUTS):
                continue
            observed = np.asarray(mask, dtype=bool)[unique] if mask is not None else np.zeros(unique.size, dtype=bool)
            active = all_unique_positions if name in _HDF5_PHYSICAL_INPUTS else np.flatnonzero(observed)
            values = ragged_rows(labels[name], active)
            for unique_position, value in values.items():
                if observed[unique_position] or np.isfinite(value).all():
                    properties[unique_position][name] = value
                    weights[unique_position][name] = float(observed[unique_position])
        if plan.label_weights:
            for i, index in enumerate(unique):
                _apply_hdf5_weights(weights[i], plan.label_weights, index)
        component_names = getattr(plan, "component_axes", None)
        if component_names is None:
            component_names = _hdf5_component_axes(handle)
        quantum = _quantum_layout(handle)
        if quantum or plan.optical_grids or component_names or ("band_gap" not in labels and "optical_gap" in labels):
            for i, index in enumerate(unique):
                _read_hdf5_electronic_labels(handle, int(index), properties[i], weights[i], plan.optical_grids, component_names, quantum, spectra)
    for name, values in plan.metadata_values.items():
        for i, structure_index in enumerate(unique):
            properties[i][name] = values[int(structure_index)]
    for props in properties:
        _normalize_spin_derivative(props)

    configurations = [
        Configuration(
            atomic_numbers=np.asarray(numbers[position], dtype=int),
            positions=np.asarray(positions[position], dtype=float),
            properties=properties[position],
            property_weights=weights[position],
            cell=cells[position],
            pbc=tuple(bool(value) for value in pbc_values[position]),
            config_type=(properties[position].get("config_type")
                         or properties[position].get("configuration_type") or "Default"),
            head=str(properties[position].get("method_id", "Default")),
        )
        for position in range(unique.size)
    ]
    return [configurations[int(position)] for position in inverse]
