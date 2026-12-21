

_CAPABILITY_STRUCTURE_ALIASES: Dict[str, set] = {
    "energy": {"energy"},
    "energy_dispersion": {"energy_dispersion"},
    "field": {"field"},
    "dipole": {"dipole"},
    "polarizability": {"polarizability"},
    "total_charge": {"total_charge"},
    "J_effective": {"J_effective", "j_effective"},
    "DMI_effective": {"DMI_effective", "dmi_effective"},
    "Di_effective": {"Di_effective", "di_effective"},
    "soc": {"soc"},
    "orbital_hamiltonian": {"orbital_hamiltonian", "hamiltonian"},
    "orbital_eigenvectors": {"orbital_eigenvectors", "wavefunctions"},
    **{name: {name} for name in _COMPONENT_GRAPH_LABELS},
    **{name+"_spectrum": {name+"_spectrum"} for name in _SUPERVISED_SPECTRA},
    "stress": {"stress"}, "stress_sheet": {"stress_sheet"}, "stress_wire": {"stress_wire"},
    "band_gap": {"band_gap", "optical_gap", "egap"},
}
_CAPABILITY_ATOM_ALIASES: Dict[str, set] = {
    "forces": {"forces", "force", "F"},
    "forces_dispersion": {"forces_dispersion"},
    "charges": {"charges", "charge", "q", "hCHG"},
    "atomic_dipoles": {"atomic_dipoles", "hVDIP"},
    "atomic_polarizability": {"atomic_polarizability", "atPOL"},
    "c6": {"c6", "C6", "atC6"},
    "bec": {"bec", "BEC"},
    "spins": {"spins", "spin"},
    "magnetic_moments": {"magmoms", "magmom", "magnetic_moments"},
    "effective_field": {"effective_field", "spin_field"},
    "Di": {"Di", "di"},
}


def inspect_dataset_capabilities(path: str) -> Dict[str, Any]:
    """Read only dataset metadata needed by the GUI architecture guard."""
    dataset = Path(path).expanduser()
    if not dataset.is_file():
        raise FileNotFoundError(str(dataset))
    labels: Dict[str, int] = {}
    elements: set = set()
    structures = 0
    periodic_structures = 0
    wavefunction_dim = 0
    domain_counts = dict.fromkeys(range(4), 0)
    zero_vacuum = 0

    adapter = dataset_adapter(str(dataset))
    if adapter.storage=="records":
        manifest = adapter.target_manifest(str(dataset))
        return dict(path=str(dataset.resolve()),kind=adapter.kind,structures=manifest.structure_count,
                    periodic_structures=manifest.structure_count-manifest.domain_counts[0],
                    elements=list(manifest.elements),
                    labels={key:value.train for key,value in manifest.available_labels.items() if value.train},
                    wavefunction_dim=manifest.wavefunction_dim)
    if _is_hdf5_path(str(dataset)):
        if not HAS_H5PY:
            raise RuntimeError("HDF5 capability detection requires h5py")
        with h5py.File(dataset, "r") as handle:
            if str(handle.attrs.get("schema_version", "")) == COMPOSITE_HDF5_SCHEMA_VERSION:
                return inspect_composite_dataset(str(dataset), verify_sources=False)
            ptr = np.asarray(handle["structures/atom_ptr"], dtype=np.int64)
            structures = int(len(ptr) - 1)
            elements.update(
                int(value)
                for value in np.unique(handle["structures/atomic_numbers"][:])
            )
            if "masks" in handle:
                labels = {
                    str(name): int(np.count_nonzero(handle["masks"][name][:]))
                    for name in handle["masks"].keys()
                }
            wavefunction_dim = _wavefunction_dimension_from_hdf5_labels(
                handle["labels"]
            )
            if "structures/pbc" in handle:
                pbc = np.asarray(handle["structures/pbc"], dtype=bool).reshape(-1, 3)
                periodic_structures = int(np.count_nonzero(np.any(pbc, axis=1)))
        kind = "canonical HDF5"
    else:
        with _open_text(str(dataset)) as handle:
            while True:
                first_line = handle.readline()
                if not first_line:
                    break
                first_line = first_line.strip()
                if not first_line:
                    continue
                atom_count = int(first_line)
                comment = handle.readline()
                if not comment:
                    break
                try:
                    info = key_val_str_to_dict(comment.strip())
                except Exception:
                    info = {}
                try:
                    properties = _parse_properties_spec(
                        str(info.get("Properties", "species:S:1:pos:R:3"))
                    )
                except Exception:
                    properties = [("species", "S", 1), ("pos", "R", 3)]
                property_names = {name for name, _kind, _width in properties}
                frame_labels = {
                    canonical
                    for canonical, aliases in _CAPABILITY_STRUCTURE_ALIASES.items()
                    if any(alias in info for alias in aliases)
                }
                frame_labels.update(
                    canonical
                    for canonical, aliases in _CAPABILITY_ATOM_ALIASES.items()
                    if bool(property_names & aliases)
                )
                for name in frame_labels & _COMPONENT_GRAPH_LABELS.keys():
                    weight = float(info.get(name+"_weight", 1.))
                    if not math.isfinite(weight):
                        raise ValueError(f"Nonfinite weight for {name}")
                    if weight <= 0. or not np.any(np.asarray(info.get(name+"_mask", True)) > 0):
                        frame_labels.remove(name)
                for label in frame_labels:
                    labels[label] = labels.get(label, 0) + 1
                if set(HDF5_WAVEFUNCTION_LABELS) <= frame_labels:
                    raw_hamiltonian = next(
                        info[name]
                        for name in ("orbital_hamiltonian", "hamiltonian")
                        if name in info
                    )
                    frame_wavefunction_dim = int(
                        parse_square_matrix(
                            raw_hamiltonian, name="orbital_hamiltonian"
                        ).shape[0]
                    )
                    if wavefunction_dim not in (0, frame_wavefunction_dim):
                        raise ValueError(
                            "Legacy extXYZ WALoss orbital dimension changes from "
                            f"{wavefunction_dim} to {frame_wavefunction_dim}"
                        )
                    wavefunction_dim = frame_wavefunction_dim

                cell, pbc, _ = _extxyz_lattice(info)
                domain_counts[sum(map(bool, pbc))] += 1
                zero_vacuum += int(_is_zero_vacuum_sheet(cell, pbc))
                periodic_structures += int(any(pbc))

                offsets: Dict[str, Tuple[int, int]] = {}
                offset = 0
                for name, _kind, width in properties:
                    offsets[name] = (offset, int(width))
                    offset += int(width)
                symbol_column = next(
                    (offsets[name] for name in ("species", "symbol") if name in offsets),
                    None,
                )
                number_column = next(
                    (
                        offsets[name]
                        for name in ("Z", "atomic_number", "atomic_numbers")
                        if name in offsets
                    ),
                    None,
                )
                for _atom_index in range(atom_count):
                    row = handle.readline()
                    if not row:
                        raise ValueError(f"Unexpected end of file in {dataset}")
                    tokens = row.split()
                    try:
                        if number_column is not None:
                            elements.add(int(float(tokens[number_column[0]])))
                        elif symbol_column is not None:
                            symbol = str(tokens[symbol_column[0]]).capitalize()
                            elements.add(int(ASE_ATOMIC_NUMBERS[symbol]))
                    except (IndexError, KeyError, ValueError):
                        continue
                structures += 1
        kind = "legacy extXYZ"

    return {
        "ready": True,
        "path": str(dataset.resolve()),
        "kind": kind,
        "structures": int(structures),
        "periodic_structures": int(periodic_structures),
        "elements": sorted(int(value) for value in elements),
        "labels": {str(name): int(count) for name, count in labels.items()},
        "wavefunction_dim": int(wavefunction_dim),
        **({"domain_counts": domain_counts, "zero_vacuum_sheet_count": zero_vacuum}
           if kind == "legacy extXYZ" else {}),
    }


def architecture_switch_availability(
    capability: Dict[str, Any],
    *,
    has_torchpme: bool = HAS_TORCHPME,
    has_dftd4: bool = HAS_TAD_DFTD4,
) -> Dict[str, Tuple[bool, str]]:
    """Return data-aware availability and a concise reason for every switch."""
    keys = (
        "e3mu_use_parity", "e3mu_use_l3", "enable_continuous_chem",
        "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
        "enable_spin", "enable_film", "enable_dmi", "enable_waloss",
    )
    if not bool(capability.get("ready")):
        return {key: (True, "Select a dataset to evaluate this switch") for key in keys}

    labels = {
        str(name)
        for name, count in dict(capability.get("labels", {})).items()
        if int(count) > 0
    }
    elements = set(capability.get("elements", []))
    periodic = int(capability.get("periodic_structures", 0)) > 0
    local_signal = bool(labels & {"energy", "forces"})
    electric_signal = bool(
        labels
        & {
            "charges", "dipole", "polarizability", "atomic_dipoles",
            "atomic_polarizability", "c6", "bec", "piezoelectric",
        }
    )
    polarization_signal = bool(
        labels
        & {"dipole", "polarizability", "atomic_polarizability", "bec", "piezoelectric"}
    )
    dispersion_signal = bool(
        labels & {"energy", "forces", "energy_dispersion", "forces_dispersion", "c6"}
    )
    periodic_only = periodic and int(capability.get("periodic_structures", 0)) == int(capability.get("structures", -1))
    magnetic_targets = bool(
        labels
        & {
            "magnetic_moments", "effective_field", "J_effective", "Di",
            "Di_effective", "DMI_effective", "magnetoelastic_stress",
        }
    )
    spin_signal = "spins" in labels and (magnetic_targets or "energy" in labels)
    dmi_signal = spin_signal and (
        "DMI_effective" in labels or ("soc" in labels and "energy" in labels)
    )
    waloss_signal = set(HDF5_WAVEFUNCTION_LABELS) <= labels

    availability: Dict[str, Tuple[bool, str]] = {
        "e3mu_use_parity": (True, "Core symmetry option; independent of labels"),
        "e3mu_use_l3": (True, "Higher-order geometric channel; independent of labels"),
        "enable_continuous_chem": (
            len(elements) > 1,
            "Requires at least two chemical elements" if len(elements) <= 1 else "Supported",
        ),
        "enable_qeq": (
            electric_signal,
            "Requires charge, dipole, polarizability, C6, or BEC supervision"
            if not electric_signal else "Supported",
        ),
        "enable_pme": (
            electric_signal and periodic and has_torchpme,
            "torch-pme is not installed"
            if not has_torchpme
            else "Requires periodic structures"
            if not periodic
            else "Requires electric-response supervision"
            if not electric_signal
            else "Supported",
        ),
        "enable_deq": (
            polarization_signal,
            "Requires dipole, polarizability, atomic polarizability, or BEC labels"
            if not polarization_signal else "Supported",
        ),
        "enable_d4": (
            dispersion_signal and (has_dftd4 or periodic_only),
            "Molecular D4 requires tad-dftd4" if not (has_dftd4 or periodic_only)
            else "Requires energy, force, dispersion-energy, or C6 labels" if not dispersion_signal
            else "Periodic D4(BJ) pair sums" if periodic_only else "Molecular D4 and periodic D4(BJ) pair sums",
        ),
        "enable_spin": (
            spin_signal,
            "Requires spin vectors plus magnetic or spin-resolved energy labels"
            if not spin_signal else "Supported",
        ),
        "enable_film": (
            local_signal and (electric_signal or spin_signal),
            "Requires local energy/force labels and an electric or spin domain"
            if not (local_signal and (electric_signal or spin_signal)) else "Supported",
        ),
        "enable_dmi": (
            dmi_signal,
            "Requires DMI labels or SOC spin-energy configurations"
            if not dmi_signal else "Supported",
        ),
        "enable_waloss": (
            waloss_signal,
            "Requires paired orbital_hamiltonian and orbital_eigenvectors labels"
            if not waloss_signal else "Supported",
        ),
    }
    return availability


ARCHITECTURE_SWITCH_PARAMETERS: Tuple[str, ...] = (
    "e3mu_use_parity",
    "e3mu_use_l3",
    "enable_continuous_chem",
    "enable_qeq",
    "enable_pme",
    "enable_deq",
    "enable_d4",
    "enable_spin",
    "enable_film",
    "enable_dmi",
    "enable_waloss",
)

DATASET_LOSS_LABELS: Dict[str, set] = {
    "w_energy": {"energy"},
    "w_forces": {"forces"},
    "w_stress": {"stress"},
    "w_piezoelectric": {"piezoelectric"},
    "w_magnetoelastic": {"magnetoelastic_stress", "reference_spins"},
    "w_dipole": {"dipole"},
    "w_polarizability": {"polarizability"},
    "w_charges": {"charges"},
    "w_atomic_dipoles": {"atomic_dipoles"},
    "w_atomic_polarizability": {"atomic_polarizability"},
    "w_c6": {"c6"},
    "w_bec": {"bec"},
    "w_magnetic_moments": {"magnetic_moments"},
    "w_effective_field": {"effective_field"},
    "w_j": {"J_effective"},
    "w_di": {"Di", "Di_effective"},
    "w_dmi": {"DMI_effective"},
    # WALoss is identifiable only from the paired operator/eigenspace payload.
    # Capability gating uses this set as an AND requirement; neither matrix on
    # its own is treated as sufficient electronic supervision.
    "w_waloss": {"orbital_hamiltonian", "orbital_eigenvectors"},
    "w_bec_sum_rule": {"bec"},
    "w_coupling_consistency": {
        "field", "total_charge", "spins", "charges", "dipole",
        "atomic_dipoles", "polarizability",
        "atomic_polarizability", "bec", "magnetic_moments",
        "effective_field", "J_effective", "Di", "Di_effective",
        "DMI_effective",
        "piezoelectric", "magnetoelastic_stress", "reference_spins",
    },
}


def _architecture_value(values: Any, name: str, default: bool = False) -> bool:
    if isinstance(values, dict):
        return bool(values.get(name, default))
    return bool(getattr(values, name, default))


def _parameter_value(values: Any, name: str, default: Any) -> Any:
    if isinstance(values, dict):
        return values.get(name, default)
    return getattr(values, name, default)


def _live_numeric_parameter(
    values: Any,
    name: str,
    default: Any,
    converter: Callable[[Any], Any] = float,
) -> Any:
    """Read transient GUI numeric text without raising during editing.

    Live tooltips and search previews run on every ``textChanged`` signal. An
    empty or partially typed value is therefore expected; strict validation is
    still performed when a training/search action is started.
    """
    value = _parameter_value(values, name, default)
    try:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError
        converted = converter(value)
        if isinstance(converted, float) and not math.isfinite(converted):
            raise ValueError
        return converted
    except (TypeError, ValueError, OverflowError):
        return converter(default)


def _plan_structure_batches(
    item_loads: Sequence[int],
    batch_size: int,
    *,
    max_load: Optional[int] = None,
) -> Tuple[List[List[int]], List[int]]:
    """Best-fit deterministic packing used by the MPS edge safety policy."""
    limit = max(1, int(batch_size))
    loads = [max(0, int(value)) for value in item_loads]
    ranked = sorted(range(len(loads)), key=lambda index: loads[index], reverse=True)
    batches: List[List[int]] = []
    batch_loads: List[int] = []
    for index in ranked:
        item_load = loads[index]
        candidates = [
            batch_index
            for batch_index, indices in enumerate(batches)
            if len(indices) < limit
            and (max_load is None or batch_loads[batch_index] + item_load <= max_load)
        ]
        if candidates:
            target = max(candidates, key=lambda batch_index: batch_loads[batch_index])
            batches[target].append(index)
            batch_loads[target] += item_load
        else:
            batches.append([index])
            batch_loads.append(item_load)
    return batches, batch_loads


def _count_ordered_structure_batch_chunks(
    load_chunks: Iterable[Sequence[int]],
    batch_size: int,
    *,
    max_load: Optional[int],
) -> int:
    """Count sequential greedy batches while retaining state across chunks."""
    limit = max(1, int(batch_size))
    budget = int(max_load) if max_load is not None else None
    steps = 0
    current_size = 0
    current_load = 0
    for raw_chunk in load_chunks:
        loads = np.asarray(raw_chunk, dtype=np.int64).reshape(-1)
        for raw_load in loads:
            load = max(0, int(raw_load))
            if current_size and (
                current_size >= limit
                or (budget is not None and current_load + load > budget)
            ):
                steps += 1
                current_size = 0
                current_load = 0
            current_size += 1
            current_load += load
    if current_size:
        steps += 1
    return int(steps)


def architecture_parameter_relevance(values: Any) -> Dict[str, Tuple[bool, str]]:
    """Resolve which controls are meaningful for a fixed architecture.

    The result is intentionally GUI-toolkit agnostic. Both the Qt front end and
    AutoSearch use this function so inactive sublayers cannot retain editable
    solver controls or enter the search space accidentally.
    """
    qeq = _architecture_value(values, "enable_qeq")
    pme = _architecture_value(values, "enable_pme")
    deq = _architecture_value(values, "enable_deq")
    d4 = _architecture_value(values, "enable_d4")
    spin = _architecture_value(values, "enable_spin")
    waloss = _architecture_value(values, "enable_waloss")
    film = _architecture_value(values, "enable_film")
    dmi = _architecture_value(values, "enable_dmi")
    continuous_chem = _architecture_value(values, "enable_continuous_chem")
    electrostatic = qeq or pme
    electric_domain = electrostatic or deq or d4
    mixed_domain = electric_domain or spin

    return {
        "enable_dmi": (
            spin,
            "DMI is part of the spin Hamiltonian and requires Spin.",
        ),
        "enable_film": (
            mixed_domain,
            "FiLM feedback requires at least one electric or spin domain layer.",
        ),
        "qeq_smearing": (
            electrostatic or deq,
            "Used only by QEq/PME electrostatics or DEQ dipole damping.",
        ),
        "qeq_hardness_min": (
            electrostatic,
            "Atomic hardness is used only by QEq/PME charge equilibration.",
        ),
        "qeq_gaussian_molecular": (
            electrostatic,
            "Applies to nonperiodic structures when QEq or PME is active.",
        ),
        "qeq_molecular_hardness_min": (
            electrostatic and _architecture_value(values, "qeq_gaussian_molecular"),
            "Used by the Gaussian QEq kernel for nonperiodic structures.",
        ),
        "film_zero_field": (
            electrostatic,
            "Uses a zero-field reference for electric feedback and charge-dependent dispersion.",
        ),
        "qeq_stability_floor": (
            electrostatic,
            "The neutral-space stability floor is used only by QEq/PME.",
        ),
        "qeq_pme_smearing": (
            pme,
            "Real/reciprocal Ewald splitting is active only when PME is enabled.",
        ),
        "qeq_pme_lr_wavelength": (
            pme,
            "The reciprocal-space wavelength is active only when PME is enabled.",
        ),
        "deq_max_iter": (False, "Legacy setting; the stable direct DEQ solve has no iteration cap."),
        "deq_tol": (False, "Diagnostic compatibility setting; the direct DEQ solve is not tolerance-truncated."),
        "deq_damping": (
            deq,
            "Thole damping is used only by the DEQ induced-dipole interaction.",
        ),
        "deq_alpha_max": (deq, "The polarizability cap is used only by DEQ polarization."),
        "d4_functional": (d4, "The reference functional is used only by D4 dispersion."),
        "spin_cutoff": (spin, "Magnetic pair construction is active only when Spin is enabled."),
        "coupling_iterations": (film, "Outer coupling iterations are used only by FiLM feedback."),
        "coupling_tol": (False, "Diagnostic compatibility setting; FiLM uses a fixed number of updates."),
        "chem_max_z": (
            continuous_chem,
            "The periodic-table descriptor table is used only by continuous chemistry.",
        ),
        "chem_aug_prob": (
            continuous_chem,
            "Alchemical augmentation is used only by continuous chemistry.",
        ),
        "chem_aug_noise_std": (
            continuous_chem,
            "Descriptor noise is used only by continuous chemistry.",
        ),
        "chem_aug_mix_max": (
            continuous_chem,
            "Element mixing is used only by continuous chemistry.",
        ),
        "w_charges": (electrostatic, "Charge supervision requires QEq or PME."),
        "w_atomic_dipoles": (
            electrostatic or deq,
            "Atomic dipole supervision requires an electrostatic or DEQ domain.",
        ),
        "w_atomic_polarizability": (
            electrostatic or deq,
            "Atomic polarizability supervision requires an electrostatic or DEQ domain.",
        ),
        "w_c6": (d4, "C6 supervision is meaningful only when D4 is enabled."),
        "w_piezoelectric": (
            electrostatic or deq,
            "Piezoelectric supervision requires an electric-response Hamiltonian.",
        ),
        "w_magnetoelastic": (
            spin,
            "Magnetoelastic supervision requires the spin Hamiltonian.",
        ),
        "w_coupling_consistency": (
            film,
            "Coupling consistency is defined only for FiLM feedback.",
        ),
        "w_magnetic_moments": (spin, "Magnetic moments require the spin Hamiltonian."),
        "w_effective_field": (spin, "Effective spin fields require the spin Hamiltonian."),
        "w_j": (spin, "Exchange J requires the spin Hamiltonian."),
        "w_di": (spin, "Single-ion anisotropy Di requires the spin Hamiltonian."),
        "w_dmi": (spin and dmi, "DMI supervision requires both Spin and DMI."),
        "waloss_dim": (
            waloss,
            "The aligned orbital dimension is used only by the WALoss head.",
        ),
        "w_waloss": (
            waloss,
            "Wavefunction alignment supervision requires the WALoss head.",
        ),
        "waloss_diagonal_weight": (
            waloss,
            "The diagonal orbital-energy term is used only by WALoss.",
        ),
        "waloss_off_diagonal_weight": (
            waloss,
            "The off-diagonal orbital-coupling term is used only by WALoss.",
        ),
    }


def dataset_loss_parameter_availability(
    capability: Dict[str, Any],
) -> Dict[str, Tuple[bool, str]]:
    """Return whether each loss parameter has labels in the selected dataset."""
    if not bool(capability.get("ready")):
        return {
            name: (True, "Select a dataset to verify target labels")
            for name in DATASET_LOSS_LABELS
        }
    labels = {
        str(name)
        for name, count in dict(capability.get("labels", {})).items()
        if int(count) > 0
    }
    result: Dict[str, Tuple[bool, str]] = {}
    for name, supported_labels in DATASET_LOSS_LABELS.items():
        available = (
            supported_labels <= labels
            if name in {"w_magnetoelastic", "w_waloss"}
            else bool(labels & supported_labels)
        )
        result[name] = (
            bool(available),
            "Supported"
            if available
            else f"Dataset has no {'/'.join(sorted(supported_labels))} labels.",
        )
    return result


def architecture_locked_search_exclusions(
    values: Any,
    capability: Optional[Dict[str, Any]] = None,
) -> set:
    """Return dimensions excluded when AutoSearch respects the selected architecture."""
    excluded = set(ARCHITECTURE_SWITCH_PARAMETERS)
    excluded.update(
        name
        for name, (relevant, _reason) in architecture_parameter_relevance(values).items()
        if not relevant
    )
    if capability is not None:
        excluded.update(
            name
            for name, (available, _reason) in architecture_switch_availability(capability).items()
            if not available
        )
        excluded.update(
            name
            for name, (available, _reason) in dataset_loss_parameter_availability(capability).items()
            if not available
        )
    return excluded


def dynamic_parameter_reference_ranges(
    values: Any,
    capability: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Describe reference ranges that depend on the current model and dataset."""
    capability = capability or {"ready": False}
    structures = max(0, int(capability.get("structures", 0) or 0))
    periodic = int(capability.get("periodic_structures", 0) or 0) > 0
    elements = []
    for value in capability.get("elements", []):
        try:
            elements.append(int(value))
        except (TypeError, ValueError, OverflowError):
            continue
    r_max = max(0.5, _live_numeric_parameter(values, "r_max", 5.0))
    hardness = max(
        1e-4, _live_numeric_parameter(values, "qeq_hardness_min", 0.25)
    )
    deq_tol = max(1e-10, _live_numeric_parameter(values, "deq_tol", 1e-6))
    channels = max(
        1, _live_numeric_parameter(values, "num_channels", 64, lambda x: int(float(x)))
    )
    active_physics = sum(
        int(_architecture_value(values, name))
        for name in (
            "enable_qeq", "enable_pme", "enable_deq", "enable_d4",
            "enable_spin", "enable_film", "enable_waloss",
        )
    )
    r_low, r_high = ((5.0, 10.0) if periodic else (4.0, 8.0))
    if _architecture_value(values, "enable_spin"):
        spin_value = _compatible_spin_cutoff(
            r_max, _live_numeric_parameter(values, "spin_cutoff", r_max)
        )
        r_low = max(r_low, min(spin_value, 8.0))
        r_high = max(r_high, r_low)
    spin_low = min(r_max, max(0.5, min(4.0, 0.65 * r_max)))
    qeq_smear_low = max(0.10, 0.03 * r_max)
    qeq_smear_high = min(1.20, max(0.35, 0.16 * r_max))
    stability_low = max(1e-3, 0.04 * hardness)
    stability_high = max(stability_low * 5.0, min(2.0, 4.0 * hardness))
    min_validation = 0.2 if 0 < structures < 50 else 0.1 if structures < 500 else 0.05
    max_validation = 0.3 if 0 < structures < 50 else 0.2
    recommended_search_structures = max(100, 5 * len(elements))
    min_subset = (
        min(100.0, 100.0 * recommended_search_structures / structures)
        if structures else 1.0
    )
    lr_high = 2e-3 if channels >= 96 or active_physics >= 4 else 5e-3
    channel_range = "64-128" if active_physics >= 4 else "32-96"

    return {
        "r_max": (
            f"{r_low:.1f}-{r_high:.1f} Angstrom"
            + ("; must be >= Spin cutoff" if _architecture_value(values, "enable_spin") else "")
        ),
        "spin_cutoff": f"{spin_low:.2g}-{r_max:.3g} Angstrom; cannot exceed r_max",
        "num_channels": f"{channel_range}; more active physics layers favor the upper half",
        "num_interactions": "2-4 message-passing blocks; use 1-2 only for very small smoke tests",
        "num_radial_basis": "6-16; increase with r_max and geometric diversity",
        "lr": f"1e-4-{lr_high:.0e}; large/back-coupled models favor the lower half",
        "batch_size": (
            "1-8 for Spin/PME/FiLM-heavy models; 2-16 otherwise"
            if active_physics >= 3 else "2-16; reduce when memory or force Hessians dominate"
        ),
        "val_fraction": f"{min_validation:.2g}-{max_validation:.2g} for {structures or 'unknown'} structures",
        "qeq_smearing": f"{qeq_smear_low:.3g}-{qeq_smear_high:.3g} Angstrom for r_max={r_max:.3g}",
        "qeq_hardness_min": "0.05-2.0 eV; raise it when charge amplitudes or conditioning are unstable",
        "qeq_stability_floor": f"{stability_low:.3g}-{stability_high:.3g} eV from hardness={hardness:.3g}",
        "qeq_pme_smearing": "0.5-2.0 Angstrom; balance real- and reciprocal-space work",
        "qeq_pme_lr_wavelength": f"{max(0.35, 0.08 * r_max):.3g}-{min(2.0, 0.30 * r_max):.3g} Angstrom",
        "deq_max_iter": "35-100; tighter tolerance and strong polarizability require more iterations",
        "deq_tol": "1e-7-1e-4; 1e-6 is a balanced training default",
        "deq_damping": (
            "0.2-0.8 dimensionless Thole parameter; lower values damp short-range "
            "dipole coupling more strongly"
        ),
        "deq_alpha_max": "10-300 Angstrom^3; keep close to the largest plausible atomic response",
        "coupling_iterations": "1-4 outer updates; start at 2",
        "coupling_tol": f"{max(1e-8, deq_tol * 0.1):.1e}-{max(1e-4, deq_tol * 100):.1e} relative to DEQ tol={deq_tol:.1e}",
        "chem_max_z": f"{max(elements) if elements else 1}-118; must cover every selected element",
        "chem_aug_prob": "0-0.30; start at 0.05 only after a stable non-augmented baseline",
        "chem_aug_noise_std": "0-0.10 standardized descriptor units",
        "chem_aug_mix_max": "0-0.30; keep below 0.15 for chemically narrow datasets",
        "auto_subset": (
            f"{min_subset:.3g}-100%; aim for at least "
            f"{recommended_search_structures} sampled structures "
            f"(5 per detected element, minimum 100)"
        ),
    }
