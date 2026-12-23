

# ══════════════════════════════════════════════════════════════════════════
# SECTION: Data Structures
# DatasetKeys, ExtXYZFrame, and the raw extXYZ file parser.
# These form the first stage of the data pipeline: disk → Python objects.
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class DatasetKeys:
    """Configurable key names for physical quantities stored in extXYZ comment lines.

    Separating keys from code lets users with non-standard column names (e.g.
    from GPAW, VASP, or custom DFT outputs) connect their datasets without
    modifying any parsing logic.

    Attributes:
        energy_key:          Key for total system energy E_PES (0th-order, eV).
        forces_key:          Key for atomic force vectors F (eV/Angstrom).
        field_key:           Key for external electric field vector epsilon (eV/Angstrom/e).
        dipole_key:          Key for molecular dipole moment mu (e*Angstrom).
        polarizability_key:  Key for polarizability tensor alpha (Angstrom^3).
        total_charge_key:    Key for total system charge Q (e), used for charge-centre
                             correction when computing the dipole from partial charges.
        orbital_hamiltonian_key:
                             Optional graph-level K x K electronic Hamiltonian in eV.
                             K and the ordered orbital/Wannier gauge must be common to
                             the complete WALoss dataset.
        orbital_eigenvectors_key:
                             Optional K x K reference eigenvectors stored by columns.
                             These are constant supervision, not a model prediction and
                             not the classical-spin eigenvectors of J/Di/DMI.
    """
    energy_key: str = "energy"                       # E_PES (0th order)
    forces_key: str = "forces"                       # F (total atomic force)
    field_key: str = "field"                         # epsilon (external electric field)
    dipole_key: str = "dipole"                       # mu (1st-order response)
    polarizability_key: str = "polarizability"       # alpha (2nd-order response)
    total_charge_key: str = "total_charge"           # Q (for charge-centre correction)
    charges_key: str = "charges"
    atomic_dipoles_key: str = "atomic_dipoles"
    atomic_polarizability_key: str = "atomic_polarizability"
    c6_key: str = "c6"
    bec_key: str = "bec"
    spins_key: str = "spins"
    magnetic_moments_key: str = "magmoms"
    effective_field_key: str = "effective_field"
    orbital_hamiltonian_key: str = "orbital_hamiltonian"
    orbital_eigenvectors_key: str = "orbital_eigenvectors"
    source_key: str = "source"
    method_key: str = "method_id"
    system_key: str = "system_id"
    group_key: str = "group_id"
    split_key: str = "split"


@dataclass
class ExtXYZFrame:
    """Container for a single parsed extXYZ snapshot (one molecular geometry).

    This is an intermediate representation produced by ``load_extxyz_frames``
    before any graph construction.  All numerical data is stored as raw NumPy
    arrays so that graph building (and the associated cutoff / PBC logic) can
    be deferred until needed.

    Attributes:
        atomic_numbers:          Integer atomic numbers, shape (N,).
        positions:               Cartesian coordinates in Angstroms, shape (N, 3).
        cell:                    Lattice matrix in Angstroms, shape (3, 3).
                                 Set to 100*I for non-periodic systems.
        has_lattice:             True if the frame contains a ``Lattice`` key.
        pbc:                     Periodic boundary condition flags (x, y, z).
        energy:                  Total energy in eV (0 if absent).
        forces:                  Atomic forces in eV/Ang, shape (N, 3) (zeros if absent).
        field:                   External electric field in eV/Ang/e, shape (3,).
        dipole:                  Dipole moment in e*Ang, shape (3,).
        polarizability:          Polarizability tensor in Ang^3, shape (3, 3).
        total_charge:            Net charge in electrons.
        energy_weight:           1.0 if energy label present, else 0.0.
        forces_weight:           1.0 if force labels present, else 0.0.
        dipole_weight:           1.0 if dipole label present, else 0.0.
        polarizability_weight:   1.0 if polarizability label present, else 0.0.
        orbital_hamiltonian:     Optional real-symmetric K x K electronic matrix (eV).
        orbital_eigenvectors:    Optional orthonormal reference eigenvectors, columns.
                                 Both fields must be present together. They describe a
                                 finite aligned subspace, not a real-space wavefunction.
    """
    atomic_numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    has_lattice: bool
    pbc: Tuple[bool, bool, bool]
    energy: float
    forces: np.ndarray
    field: np.ndarray
    dipole: np.ndarray
    polarizability: np.ndarray
    total_charge: float
    energy_weight: float
    forces_weight: float
    dipole_weight: float
    polarizability_weight: float
    charges: Optional[np.ndarray] = None
    atomic_dipoles: Optional[np.ndarray] = None
    atomic_polarizability: Optional[np.ndarray] = None
    c6: Optional[np.ndarray] = None
    bec: Optional[np.ndarray] = None
    spins: Optional[np.ndarray] = None
    magnetic_moments: Optional[np.ndarray] = None
    effective_field: Optional[np.ndarray] = None
    orbital_hamiltonian: Optional[np.ndarray] = None
    orbital_eigenvectors: Optional[np.ndarray] = None
    source: str = "unknown"
    method_id: str = "unknown"
    system_id: str = "unknown"
    group_id: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)


def _extxyz_lattice(info):
    """ASE's metadata parser returns cell columns. All graph inputs use rows."""
    raw = info.get("Lattice")
    present = raw is not None
    pbc = _parse_pbc(info["pbc"]) if "pbc" in info else (present,) * 3
    if not present:
        return np.eye(3)*100., pbc, False
    cell = np.asarray(raw, dtype=float).reshape(3,3).T.copy()
    if not np.isfinite(cell).all():
        raise ValueError("Nonfinite extXYZ Lattice")
    return cell, pbc, True


def load_extxyz_frames(
    path: str,
    keys: DatasetKeys,
    *,
    require_field: bool,
    stop_flag: Optional[Callable[[], bool]] = None,
    log: Optional[Callable[[str], None]] = None,
    max_frames: Optional[int] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = 0,
) -> List[ExtXYZFrame]:
    """Parse an extended XYZ file into a list of raw ``ExtXYZFrame`` objects.

    Supports both plain text and gzip-compressed (.gz) files.  Per-atom
    properties are decoded according to the ``Properties`` key in each frame's
    comment line; missing labels produce zero-valued arrays with weight=0.

    Args:
        path:          Filesystem path to the extXYZ file.
        keys:          DatasetKeys mapping label names to their column identifiers.
        require_field: If True, raise KeyError when a frame lacks the field label.
        stop_flag:     Optional callable; parsing stops early when it returns True.
        log:           Optional logging callable for progress messages.

    Returns:
        List of ExtXYZFrame objects, one per successfully parsed frame.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError:          If ``require_field=True`` and a frame has no field label.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if log: log(f"[{_now()}] Reading raw frames from {p.name} ...")

    fraction = float(sample_fraction)
    if not (0.0 < fraction <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    frames: List[ExtXYZFrame] = []
    with _open_text(str(p)) as f:
        count = 0
        while True:
            if stop_flag is not None and stop_flag():
                break
            line = f.readline()
            if not line: break
            line = line.strip()
            if not line: continue

            # First line of each frame is the atom count.
            nat = int(line)
            comment = f.readline()
            if comment is None: break
            c = comment.strip()

            # Parse the comment line as a key=value dictionary (ASE convention).
            info: Dict[str, Any] = {}
            if c and "=" in c:
                try:
                    info = key_val_str_to_dict(c)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid extXYZ metadata at frame {count}") from exc

            group_value = str(info.get(keys.group_key, info.get("parent_id", info.get("sample_id", count))))
            if fraction < 1.0:
                digest = hashlib.sha256(
                    f"{int(sample_seed)}|{group_value}".encode("utf-8")
                ).digest()
                selected = int.from_bytes(digest[:8], "big") / float(1 << 64) < fraction
                if not selected:
                    for _ in range(nat):
                        f.readline()
                    count += 1
                    if log and count % 5000 == 0:
                        log(f"[{_now()}] Scanned {count} frames...")
                    continue

            # Default Properties spec: species + pos (no forces).
            props = _parse_properties_spec(info.get("Properties", "species:S:1:pos:R:3"))
            symbols: List[str] = []
            zs: List[int] = []
            positions = np.zeros((nat, 3), dtype=float)
            forces: Optional[np.ndarray] = None
            force_names = {str(keys.forces_key), "forces", "force", "F"}
            per_atom: Dict[str, np.ndarray] = {}
            extra_names: Dict[str, Tuple[set, int]] = {
                "charges": ({str(keys.charges_key), "charges", "charge", "q", "hCHG"}, 1),
                "atomic_dipoles": ({str(keys.atomic_dipoles_key), "atomic_dipoles", "hVDIP"}, 3),
                "atomic_polarizability": ({str(keys.atomic_polarizability_key), "atomic_polarizability", "atPOL"}, -1),
                "c6": ({str(keys.c6_key), "c6", "C6", "atC6"}, 1),
                "bec": ({str(keys.bec_key), "bec", "BEC"}, 9),
                "spins": ({str(keys.spins_key), "spins", "spin"}, 3),
                "magnetic_moments": ({str(keys.magnetic_moments_key), "magmoms", "magmom", "magnetic_moments"}, -1),
                "effective_field": ({str(keys.effective_field_key), "effective_field", "spin_field"}, 3),
                "band_edge_projection": ({"band_edge_projection"},1),
                "polarization_origins": ({"polarization_origins"}, 3),
            }

            # Read per-atom rows, dispatching tokens by the Properties spec.
            for ai in range(nat):
                row = f.readline()
                tokens = row.strip().split()
                t = 0
                for name, _typ, count_p in props:
                    vals = tokens[t : t + count_p]
                    t += count_p
                    if name == "polarization_origins" and count_p != 3:
                        raise ValueError("polarization_origins requires three fractional coordinates per atom")
                    if name in ("species", "symbol") and count_p == 1:
                        symbols.append(str(vals[0]).strip())
                    elif name in ("Z", "atomic_number", "atomic_numbers") and count_p == 1:
                        zs.append(int(float(vals[0])))
                    elif name in ("pos", "positions") and count_p >= 3:
                        positions[ai, :] = [float(vals[0]), float(vals[1]), float(vals[2])]
                    elif name in force_names and count_p == 3:
                        if forces is None: forces = np.zeros((nat, 3), dtype=float)
                        forces[ai, :] = [float(vals[0]), float(vals[1]), float(vals[2])]
                    else:
                        for canonical, (aliases, expected) in extra_names.items():
                            if name not in aliases or (expected > 0 and count_p != expected):
                                continue
                            width = count_p
                            if canonical not in per_atom:
                                per_atom[canonical] = np.zeros((nat, width), dtype=float)
                            per_atom[canonical][ai, :] = [float(x) for x in vals]
                            break

            # Resolve atomic numbers: prefer explicit Z column over chemical symbols.
            if zs:
                atomic_numbers = np.asarray(zs, dtype=int)
            else:
                atomic_numbers = np.asarray([ASE_ATOMIC_NUMBERS[str(s).capitalize()] for s in symbols], dtype=int)

            cell_arr, pbc, has_lattice = _extxyz_lattice(info)

            # Energy: first matching key wins; missing label → weight=0.
            energy_val = next((info[k] for k in (keys.energy_key, "energy") if k in info), None)
            energy = float(energy_val) if energy_val is not None else 0.0
            e_w = 1.0 if energy_val is not None else 0.0
            f_w = 1.0 if forces is not None else 0.0
            if forces is None: forces = np.zeros((nat, 3), dtype=float)

            # External field: required when ``require_field=True``.
            field_val = next((info[k] for k in (keys.field_key, "field") if k in info), None)
            if field_val is None:
                if require_field: raise KeyError(f"Missing '{keys.field_key}'")
                field = np.zeros(3, dtype=float)
            else:
                field = parse_vector3(field_val, name=keys.field_key)

            # Dipole moment (mu): 1st-order field response.
            dip = next((info[k] for k in (keys.dipole_key, "dipole") if k in info), None)
            if dip is None:
                dipole = np.zeros(3, dtype=float)
                d_w = 0.0
            else:
                dipole = parse_vector3(dip, name=keys.dipole_key)
                d_w = 1.0

            # Polarizability (alpha): 2nd-order field response.
            pol = next((info[k] for k in (keys.polarizability_key, "polarizability") if k in info), None)
            if pol is None:
                polarizability = np.zeros((3, 3), dtype=float)
                a_w = 0.0
            else:
                polarizability = parse_matrix3x3(pol, name=keys.polarizability_key)
                a_w = 1.0

            total_charge = float(info.get(keys.total_charge_key, 0.0))

            hamiltonian_value = next(
                (
                    info[name]
                    for name in (
                        keys.orbital_hamiltonian_key,
                        "orbital_hamiltonian",
                        "hamiltonian",
                    )
                    if name in info
                ),
                None,
            )
            eigenvector_value = next(
                (
                    info[name]
                    for name in (
                        keys.orbital_eigenvectors_key,
                        "orbital_eigenvectors",
                        "wavefunctions",
                    )
                    if name in info
                ),
                None,
            )
            if (hamiltonian_value is None) != (eigenvector_value is None):
                raise ValueError(
                    "Wavefunction supervision requires both orbital_hamiltonian "
                    "and orbital_eigenvectors in each labeled frame"
                )
            orbital_hamiltonian = (
                None
                if hamiltonian_value is None
                else parse_square_matrix(
                    hamiltonian_value, name=keys.orbital_hamiltonian_key
                )
            )
            orbital_eigenvectors = (
                None
                if eigenvector_value is None
                else parse_square_matrix(
                    eigenvector_value, name=keys.orbital_eigenvectors_key
                )
            )
            if (
                orbital_hamiltonian is not None
                and orbital_eigenvectors is not None
                and orbital_hamiltonian.shape != orbital_eigenvectors.shape
            ):
                raise ValueError(
                    "orbital_hamiltonian and orbital_eigenvectors must have the "
                    "same square shape"
                )

            atomic_polar = per_atom.get("atomic_polarizability")
            if atomic_polar is not None and atomic_polar.shape[1] == 9:
                atomic_polar = atomic_polar.reshape(nat, 3, 3)
            elif atomic_polar is not None and atomic_polar.shape[1] == 1:
                atomic_polar = np.eye(3)[None, :, :] * atomic_polar.reshape(nat, 1, 1)
            bec = per_atom.get("bec")
            if bec is not None:
                bec = bec.reshape(nat, 3, 3)
            magmoms = per_atom.get("magnetic_moments")
            if magmoms is not None and magmoms.shape[1] == 1:
                magmoms = np.pad(magmoms, ((0, 0), (0, 2)))

            frames.append(ExtXYZFrame(
                atomic_numbers=atomic_numbers, positions=positions, cell=cell_arr, has_lattice=has_lattice,
                pbc=pbc, energy=energy, forces=forces, field=field, dipole=dipole, polarizability=polarizability,
                total_charge=total_charge, energy_weight=e_w, forces_weight=f_w, dipole_weight=d_w,
                polarizability_weight=a_w,
                charges=(None if "charges" not in per_atom else per_atom["charges"].reshape(nat)),
                atomic_dipoles=per_atom.get("atomic_dipoles"),
                atomic_polarizability=atomic_polar,
                c6=(None if "c6" not in per_atom else per_atom["c6"].reshape(nat)),
                bec=bec,
                spins=per_atom.get("spins"),
                magnetic_moments=magmoms,
                effective_field=per_atom.get("effective_field"),
                orbital_hamiltonian=orbital_hamiltonian,
                orbital_eigenvectors=orbital_eigenvectors,
                source=str(info.get(keys.source_key, "unknown")),
                method_id=str(info.get(keys.method_key, "unknown")),
                system_id=str(info.get(keys.system_key, "unknown")),
                group_id=group_value,
                metadata={"sample_id": f"{group_value}#{count}",
                          **({"polarization_origins":per_atom["polarization_origins"]}
                             if "polarization_origins" in per_atom else {}),
                          **({"band_edge_projection":per_atom["band_edge_projection"]}
                             if "band_edge_projection" in per_atom else {}),
                          **{name: str(info[name]) for name in HDF5_METADATA_FIELDS if name in info},
                          **({"split": str(info[keys.split_key])} if keys.split_key in info else {}),
                          **{name: info[name] for name in _EXTXYZ_RESPONSE_FIELDS if name in info}},
            ))
            count += 1
            if max_frames is not None and count >= int(max_frames):
                break
            if log and count % 5000 == 0:
                log(f"[{_now()}] Read {count} frames...")

    if log:
        suffix = f" from {count} scanned" if fraction < 1.0 else ""
        log(f"[{_now()}] Finished reading {len(frames)} frames{suffix}.")
    return frames
