
# ══════════════════════════════════════════════════════════════════════════
# Mixed-2D archive: zero-field L1 and frequency-resolved L2 (PyTorch).
# ══════════════════════════════════════════════════════════════════════════

_M2D_FORMAT = "e3mu-mixed-2d-v1"
_M2D_JOINT_COLLECTION = "mixed-l1-l2-2d-v1"
_M2D_DEFAULT_MASS_ROWS = 8192
_M2D_RESPONSE_TASKS = ("electronic_linear_optical", "ionic_relaxed_static", "bse", "shg")
_M2D_STRESS_SI = _L1_EV_PER_ANGSTROM2_TO_N_PER_M
@dataclass(frozen=True)
class _Mixed2DTarget:
    title: str
    unit: str
    stream: str
    mask: str
    weight: float
    scale: float
    spectral_axes: str = ""
    l1_batch: str = ""
    l1_readout: str = ""


# Register each target once with its archive mask, data domain, units and
# objective scale. L1 readouts supply the batch attribute and compute family
# here, with the physical prediction supplied by the Torch and MLX adapters.
# The same IDs go to Physics, Losses, Search and Live Analysis.
_M2D_TARGETS = {
    "energy": _Mixed2DTarget("Energy per atom", "eV/atom", "pes", "masks/energy",
                            1., .25, l1_batch="energy", l1_readout="energy"),
    "forces": _Mixed2DTarget("Atomic forces", "eV/angstrom", "pes", "masks/forces",
                            5., .5, l1_batch="forces", l1_readout="forces"),
    "stress_3d": _Mixed2DTarget("Volume stress", "eV/angstrom^3", "mass", "masks/stress",
                               1., .02, l1_batch="stress", l1_readout="stress"),
    "stress_sheet": _Mixed2DTarget("Sheet stress", "N/m", "sheet", "ground_aux/masks/stress_sheet",
                                  1., 1., l1_batch="m2d_stress_sheet", l1_readout="stress"),
    "binding_energy_areal": _Mixed2DTarget("Bilayer binding energy", "meV/angstrom^2", "sheet",
                                          "ground_aux/masks/binding_energy_areal", .5, 5.,
                                          l1_batch="m2d_binding_energy_areal", l1_readout="auxiliary"),
    "stiffness_sheet": _Mixed2DTarget("Relaxed sheet stiffness", "N/m", "sheet",
                                     "ground_aux/masks/stiffness_sheet_raw", .001, 10.,
                                     l1_batch="m2d_stiffness_sheet_raw", l1_readout="auxiliary"),
    "electronic": _Mixed2DTarget("Electronic static dielectric", "angstrom", "response", "electronic_linear_optical/response/masks/electronic", 1., 1.),
    "ionic": _Mixed2DTarget("Ionic static dielectric", "angstrom", "response", "ionic_relaxed_static/response/masks/ionic", .5, 1.),
    "relaxed": _Mixed2DTarget("Relaxed static dielectric", "angstrom", "response", "ionic_relaxed_static/response/masks/relaxed", .5, 2.),
    "rpa": _Mixed2DTarget("RPA linear optics", "angstrom", "response", "electronic_linear_optical/response/masks/optical_diag", .5, 2., "diagonal"),
    "bse": _Mixed2DTarget("BSE optical spectrum", "angstrom", "response", "bse/masks/polarizability_diag_axis", .5, 2., "diagonal"),
    "exciton_binding": _Mixed2DTarget("Exciton binding energy", "eV", "response", "bse/masks/binding_energy", 1., .25),
    "shg": _Mixed2DTarget("Second-harmonic response", "nm^2/V", "response", "shg/masks/chi2_sheet", .5, 1., "rank3"),
}
_M2D_SPECTRA = {name: target.spectral_axes for name, target in _M2D_TARGETS.items() if target.spectral_axes}
_M2D_L1_TARGETS = {name: target for name, target in _M2D_TARGETS.items() if target.l1_batch}
_M2D_L1_AUXILIARY = frozenset(name for name, spec in _M2D_L1_TARGETS.items() if spec.l1_readout == "auxiliary")
_M2D_WEIGHTS = {name: target.weight for name, target in _M2D_TARGETS.items()}
_M2D_LOSS_SCALES = {name: target.scale for name, target in _M2D_TARGETS.items()}
_M2D_SHEET_SCALE_FLOORS = {"forces": .05, "stress_sheet": .25}
_M2D_RELAXED_WEIGHTS = {"forces": 3.0, "stiffness_sheet": .075}
_M2D_RELAXED_FORCE_MAX = _FORCE_QUIET_EV_A  # eV/angstrom, maximum atomic force norm per structure
_M2D_RELAXED_FRACTION = .95
_M2D_BINDING_ASINH_SCALE = 10.  # meV/angstrom^2
_M2D_BINDING_TAIL = 150.  # meV/angstrom^2, applied to the archived reference
_M2D_OPTICAL = frozenset(name for name, target in _M2D_TARGETS.items() if target.stream == "response")
_M2D_WEIGHT_KEYS = {name: "m2d_weight_" + name for name in _M2D_TARGETS}
_M2D_TOGGLE_KEYS = {name: "m2d_use_" + name for name in _M2D_TARGETS}
_M2D_AUTO_WEIGHT_KEYS = frozenset(_M2D_WEIGHT_KEYS[name] for name in _M2D_RELAXED_WEIGHTS)
VALIDATION_METRIC_UNITS.update({name: target.unit for name, target in _M2D_TARGETS.items()})
VALIDATION_METRIC_LABELS.update({name: target.title + " MAE" for name, target in _M2D_TARGETS.items()
                                 if name not in VALIDATION_METRIC_LABELS})
VALIDATION_MAE_SCALES.update({name: target.scale for name, target in _M2D_TARGETS.items()
                             if name not in VALIDATION_MAE_SCALES})

@dataclass(frozen=True)
class _Mixed2DMode:
    title: str
    stage: str
    requires: tuple

_M2D_MODES = {
    "base": _Mixed2DMode("L1 Base", "ground", ("ground",)),
    "response": _Mixed2DMode("Response", "response", ("response",)),
    "joint": _Mixed2DMode("Mixed Joint", "joint", ("ground", "response")),
    "pretrain": _Mixed2DMode("L1 Base · Mass", "pretrain", ("pretrain",)),
    "full_chain": _Mixed2DMode("Full Chain", "joint", ("ground", "response")),
}
@dataclass(frozen=True)
class _NativeTrainingStage:
    key: str
    mode: str
    title: str
    epoch_field: str
    suffix: str


_M2D_WORKFLOW_STAGES = {
    "base": _NativeTrainingStage("ground", "ground", _M2D_MODES["base"].title, "m2d_base_epochs", "ground"),
    "pretrain": _NativeTrainingStage("pretrain", "pretrain", _M2D_MODES["pretrain"].title, "m2d_base_epochs", "mass"),
    "response": _NativeTrainingStage("response", "response", _M2D_MODES["response"].title, "m2d_response_epochs", "response"),
    "joint": _NativeTrainingStage("joint", "joint", _M2D_MODES["joint"].title, "m2d_joint_epochs", "joint"),
    "joint_ft": _NativeTrainingStage("joint_ft", "joint", "Joint FT", "m2d_joint_ft_epochs", "joint_ft"),
}
_M2D_EPOCH_FIELDS = {
    "m2d_base_epochs": ("L1 Base epochs", "0", _int_rule(0), None),
    "m2d_response_epochs": ("Response epochs", "0", _int_rule(0), None),
    "m2d_joint_epochs": ("Mixed Joint epochs", "0", _int_rule(0), None),
    "m2d_joint_ft_epochs": ("Extra Joint FT epochs", "0", _int_rule(0), None),
}


def _legacy_joint_cascade(epochs, lr, stages):
    """The published progressive schedule for traditional Full Chain."""
    return tuple((max(2, epochs // (4 * (2**i))), lr * (.2 ** (i + 1))) for i in range(stages))


_M2D_L1_SYMMETRIES = {"o3-l3": (True, True), "o3": (True, False), "so3": (False, False)}
_L1_SYMMETRY_LABELS = {"o3-l3": "E(3) through rank 3", "o3": "E(3) through rank 2", "so3": "classic SO(3)"}
_SHARED_L1_CONTROLS = ("m2d_l1_symmetry", "m2d_continuous_chem")
_M2D_PHYSICS_FIELDS = {*_SHARED_L1_CONTROLS, "m2d_oscillators"}
_M2D_OSCILLATOR_OBSERVABLES = frozenset(("electronic", "relaxed", "rpa", "bse", "shg"))
_M2D_ARCH_FIELDS = {
    "m2d_l1_symmetry": "l1_symmetry", "m2d_continuous_chem": "continuous_chem",
    "num_channels": "channels", "num_interactions": "interactions", "r_max": "r_max",
    "num_radial_basis": "radial_basis", "rbf_type": "rbf_type", "dtype": "dtype",
    "chem_max_z": "chem_max_z",
    "m2d_oscillators": "oscillators",
}
_M2D_COMMON_FIELDS = (
    "epochs", "batch_size", "lr", "lr_scheduler",
    "stress_loss", "stress_huber_delta", "device", "cpu_threads", "seed", "save_epoch_artifacts", "save_epoch_plots",
    "cache_neighbor_graphs", "stream_hdf5", *_M2D_ARCH_FIELDS,
)
_M2D_SETTINGS = {
    "m2d_l1_symmetry": ("L1 symmetry", "o3-l3", None, tuple(_M2D_L1_SYMMETRIES)),
    "m2d_continuous_chem": ("Continuous chemical descriptors (E(3))", False, None, None),
    "m2d_oscillators": ("Response oscillators", "24", _int_rule(2), None),
    "m2d_base_partition": ("L1 training data", "auto", None, ("auto", "sheet", "foundation")),
    "m2d_workers": ("DataLoader workers", "0", _int_rule(0), None),
    "m2d_topology_cache": ("Existing graph cache (optional)", "", None, None),
    "m2d_sample_cap": ("Diagnostic rows per split / stream", "0", _int_rule(0), None),
    "m2d_balance_binding": ("Balance bilayer labels across batches", False, None, None),
    "m2d_independent_rpa_edge": ("Independent low-energy RPA poles", False, None, None),
    "m2d_joint_mass_rows": ("Foundation rows per joint epoch", str(_M2D_DEFAULT_MASS_ROWS), _int_rule(-1), None),
    "m2d_spectral_points": ("Training frequencies (0 or at least 2)", "0", _int_rule(0), None),
    "m2d_force_loss": ("Force loss", "huber", None, ("huber", "mse")),
    "m2d_force_huber_delta": ("Force Huber delta (eV/Å, 0 = auto)", "0", _float_rule(0.), None),
    "m2d_sheet_huber_delta": ("Sheet stress Huber delta (N/m, 0 = auto)", "0", _float_rule(0.), None),
    "m2d_include_unsafe_train": ("Include non-strict training rows", False, None, None),
    "m2d_freeze_backbone": ("Freeze checkpoint backbone", False, None, None),
    "m2d_baseline": ("Stable response baseline", False, None, None),
    "m2d_prototype_holdout": ("Independent dielectric/RPA prototype split", False, None, None),
}
_M2D_EXPORT_FIELDS = {
    "m2d_structure": ("Slab geometry", "", None, None),
    "m2d_sample_id": ("Archive sample ID", "", None, None),
    "m2d_export_out": ("Optical output", "optical_response.npz", None, None),
    "m2d_as_slab": ("Treat a/b as the periodic plane", False, None, None),
    "m2d_allow_unseen": ("Allow marked element extrapolation", False, None, None),
    "m2d_min_ev": ("Minimum photon energy (eV, optional)", "", None, None),
    "m2d_max_ev": ("Maximum photon energy (eV, optional)", "", None, None),
    "m2d_points": ("Photon energy points", "251", _int_rule(2), None),
    "m2d_verify_dir": ("Verification output folder", "optical_verification", None, None),
    "m2d_verify_mode": ("Verification", "check", None, ("check", "benchmark")),
    "m2d_verify_split": ("Verification split", "test", None, ("val", "test")),
    "m2d_verify_limit": ("Benchmark row limit (0 = complete)", "0", _int_rule(0), None),
}
for _name, _target in _M2D_TARGETS.items():
    _weight_key, _toggle_key = _M2D_WEIGHT_KEYS[_name], _M2D_TOGGLE_KEYS[_name]
    GUI_DEFAULTS.update({_weight_key: "" if _weight_key in _M2D_AUTO_WEIGHT_KEYS else str(_target.weight),
                         _toggle_key: True})
    GUI_NUMERIC_RULES[_weight_key] = _float_rule(0.)
    PARAMETER_INFO[_weight_key] = _p(
        f"{_target.title} loss weight", "Dimensionless multiplier applied after scaling the residual.",
        f"Native label unit: {_target.unit}. Residual scale: {_target.scale:g} {_target.unit}.",
        (f"Blank uses {_M2D_RELAXED_WEIGHTS[_name]:g} on mostly relaxed sheet data, "
         f"or {_target.weight:g} elsewhere." if _weight_key in _M2D_AUTO_WEIGHT_KEYS else f"Default {_target.weight:g}."),
        "Positive weights enable the objective when the Physics switch is on and labels are present.",
    )
    PARAMETER_INFO[_toggle_key] = _p(
        _target.title, "Select this observable for training and compatible optical export.",
        f"The archive mask identifies observed components in {_target.unit}.",
        "Enabled automatically when the current archive and training mode supply this target.",
    )
for _key, (_title, _default, _rule, _items) in {**_M2D_SETTINGS, **_M2D_EPOCH_FIELDS, **_M2D_EXPORT_FIELDS}.items():
    GUI_DEFAULTS[_key] = _default
    if _rule is not None:
        GUI_NUMERIC_RULES[_key] = _rule
    PARAMETER_INFO[_key] = _p(_title, _title + " for the native archive.",
                              "The current dataset and training mode determine applicability.",
                              f"Default: {_default if _default != '' else 'optional'}.")


for _key, (_title, _, _, _) in _M2D_EPOCH_FIELDS.items():
    PARAMETER_INFO[_key] = _p(
        _title, "Sets the epoch budget for this Full Chain stage.",
        "Zero omits the optional Joint FT pass." if _key == "m2d_joint_ft_epochs"
        else "Zero inherits the main Epochs value.",
        "Epoch counts follow the stages in the Training schedule.",
    )


PARAMETER_INFO["m2d_l1_symmetry"] = _p(
    "L1 symmetry", "Choose the E(3) core through rank 2 or 3, or the legacy SO(3) core.",
    "The E(3) core preserves reflection parity. The SHG readout can form rank-three tensors from bonds.",
    "For an existing checkpoint, use its stored L1 architecture.",
)
PARAMETER_INFO["m2d_continuous_chem"] = _p(
    "Continuous chemical descriptors", "Replace the E(3) element embedding with periodic-table descriptors.",
    "The atom offset table and label coverage still follow the dataset's element vocabulary.",
    "Use the checkpoint's setting when transferring weights.",
)


@dataclass(frozen=True)
class _Mixed2DSource:
    root: Path
    ground: Optional[Path]
    response: Optional[Path]
    mass: Optional[Path]
    integrated: bool = False
    protocol: Optional[Path] = None


def _m2d_file_kind(path):
    if not HAS_H5PY or not path:
        return None
    candidate = Path(path).expanduser()
    try:
        if not candidate.is_file() or not h5py.is_hdf5(candidate):
            return None
        with h5py.File(candidate, "r") as handle:
            if handle.attrs.get("schema_version") == "mixed-2d-response-v1":
                return "response"
            return {_M2D_JOINT_COLLECTION: "joint", "mixed-2d-l1-v1": "ground",
                    "mass-l1-v1": "mass"}.get(handle.attrs.get("collection"))
    except OSError:
        return None


def _m2d_source(path, companion=None):
    if not HAS_H5PY or not str(path).strip():
        return None
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        candidate = lambda name: (path / name) if (path / name).is_file() else None
        ground, response, mass = (candidate(name) for name in ("ground_2d.h5", "responses.h5", "mass_l1.h5"))
        if not any((ground, mass)):
            return None
        return _Mixed2DSource(path, ground, response, mass, protocol=candidate("prototype_holdout.jsonl"))
    if not path.is_file() or not h5py.is_hdf5(path):
        return None
    other = Path(companion).expanduser().resolve() if companion else None
    with h5py.File(path, "r") as h:
        kind = h.attrs.get("collection")
        if kind == _M2D_JOINT_COLLECTION:
            mass = path if not bool(h.attrs.get("sheet_only", False)) and h["metadata/train_mass_joint"][:].any() else None
            protocol = path if "protocol/prototype_holdout_jsonl" in h else None
            return _Mixed2DSource(path, path, path, mass, True, protocol)
        if kind == "mass-l1-v1":
            return _Mixed2DSource(path, None, None, path)
        if kind == "mixed-2d-l1-v1" or h.attrs.get("schema_version") == "mixed-2d-response-v1":
            if kind == "mixed-2d-l1-v1":
                ground, response = path, other
            else:
                ground, response = other or path.with_name("ground_2d.h5"), path
            if not ground.is_file():
                raise ValueError("Response labels need their matching ground_2d.h5 structure file in Data.")
            if response is not None and not response.is_file():
                raise ValueError("The selected response file does not exist.")
            protocol = response.with_name("prototype_holdout.jsonl") if response else None
            return _Mixed2DSource(path, ground, response, None,
                                  protocol=protocol if protocol and protocol.is_file() else None)
    return None


def _m2d_mask_rows(group, path):
    if path not in group:
        if path == "masks/polarizability_diag_axis" and "channel_ptr" in group:
            return (np.diff(group["channel_ptr"][:]).reshape(-1, 3) > 0).any(axis=1)
        if "ground_row" in group:
            return np.zeros(len(group["ground_row"]), dtype=bool)
        if "structures/atom_ptr" in group:
            return np.zeros(len(group["structures/atom_ptr"]) - 1, dtype=bool)
        raise ValueError(f"Could not resolve the row count for {group.name}/{path}")
    dataset = group[path]
    mask = dataset[:, 1:] if dataset.ndim > 1 and path.endswith("/optical_diag") else dataset[:]
    if path.endswith("/electronic"):
        values = group[path.replace("/masks/", "/labels/")][:]
        _, mask = _clean_masked_label(values, mask)
    if not np.isfinite(mask).all():
        raise ValueError(f"Nonfinite mask in {group.name}/{path}")
    mask = mask > 0
    if mask.ndim > 1:
        mask = mask.any(axis=tuple(range(1, mask.ndim)))
    return mask.astype(bool, copy=False)


def _m2d_electronic_axes(handle, n):
    """Apply a single electronic reference convention in discovery and training."""
    spinor = all("ground_aux/"+k+"/gap_pbe_direct_soc" in handle for k in ("labels", "masks"))
    axes = {"fundamental_gap":"gap_pbe", "qp_direct_gap":"gap_gw_direct",
            "direct_gap":"gap_pbe_direct_soc" if spinor else "gap_pbe_direct_nosoc"}
    if spinor:
        axes.update(ipa_direct_gap="gap_pbe_direct_nosoc", ipa_band_gap="gap_pbe_nosoc")
    for target, key in axes.items():
        label, mask = "ground_aux/labels/"+key, "ground_aux/masks/"+key
        if label in handle and mask in handle:
            _m2d_require_units(handle, label, "eV")
            data = np.asarray(handle[label][:], dtype=float).reshape(n)
            # A column mask (N,1) multiplied by (N,) creates spurious N x N supervision.
            bits = np.asarray(handle[mask][:]).reshape(n)
            if not np.isfinite(bits).all():
                raise ValueError(f"Nonfinite mask for {key}")
            known = (bits > 0) & np.isfinite(data) & (data >= 0.)
            yield target, np.where(known, data, np.nan)


def _m2d_support(h, n, tables):
    support = {}
    for name in sorted(_M2D_OPTICAL):
        spec = _M2D_TARGETS[name]
        task, path = spec.mask.split("/", 1)
        bits = np.zeros(n, dtype=bool)
        if task in tables:
            rows = tables[task]
            valid = rows >= 0
            bits[valid] = _m2d_mask_rows(h[task], path)[rows[valid]]
        if name == "electronic" and "ionic_relaxed_static" in tables:
            rows = tables["ionic_relaxed_static"]
            valid = (rows >= 0) & ~bits
            bits[valid] = _m2d_mask_rows(h["ionic_relaxed_static"], path)[rows[valid]]
        support[name] = bits
    return support


_M2D_METADATA = {
    "alpha_2d": "Polarizability volume per in-plane area (angstrom), archive C2DB convention.",
    "electronic_static": "Zero-bias, clamped-ion limit of the RPA readout.",
    "ionic_static": "Harmonic lattice response at fixed lattice vectors.",
    "relaxed_static": "Sum of the clamped-ion and lattice response at fixed lattice vectors.",
    "rpa": "C2DB RPA@PBE, no-SOC interband convention, photon energy in eV.",
    "bse": "C2DB BSE, native eV axis before web-panel scissors shift; xx and zz observed in archive axes.",
    "exciton_binding": "Signed, source-defined C2DB ASR binding target in eV.",
    "shg": "Electric-dipole sheet chi^(2)(-2w;w,w), nm^2/V; output index i, inputs j,k.",
}


def _m2d_require_units(handle, path, unit):
    actual = handle[path].attrs.get("unit")
    if actual != unit:
        raise ValueError(f"{path} uses {actual!r}, expected {unit!r}")


# Sampling stratum boundary for rare low-gap response rows (C2DB convention, eV).
_M2D_LOW_GAP_EV = 0.05
