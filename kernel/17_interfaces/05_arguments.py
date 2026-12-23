

def _add_optical_train_arguments(parser):
    parser.add_argument("--independent-ipa",action=argparse.BooleanOptionalAction, default=None,
                        help=PARAMETER_INFO["independent_ipa"].purpose)
    parser.add_argument("--learn-ipa-response", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable paired bare-IPA susceptibility and Dyson local-field RPA screening")
    parser.add_argument("--validation-task-scope", choices=("observed", "supervised"),
                        help=PARAMETER_INFO["validation_task_scope"].purpose)
    parser.add_argument("--optical-delta-mode", choices=_IPA_MODES, help=PARAMETER_INFO["optical_delta_mode"].purpose)
    parser.add_argument("--optical-position-fit", help=PARAMETER_INFO["optical_position_fit"].purpose)
    for name in _IPA_MODEL_FIELDS:
        kind = ModelConfig.__dataclass_fields__[name].default
        options = ({"action": argparse.BooleanOptionalAction} if isinstance(kind, bool) else {"type": type(kind)})
        parser.add_argument("--"+name.replace("_", "-"), default=None, help=PARAMETER_INFO[name].purpose, **options)
    for key in (*_OPTICAL_TRAIN_FIELDS, "lr_ground"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, help=PARAMETER_INFO[key].purpose)


def _add_gap_threshold_arguments(parser):
    parser.add_argument("--gap-threshold-mode", type=_gap_threshold_mode, choices=_GAP_THRESHOLD_MODES)
    parser.add_argument("--gap-fixed-threshold", type=_gap_threshold)


def _m2d_add_cli(subparsers):
    train = subparsers.add_parser("train-2d", help="Train L1 or L2 directly on the mixed-2D HDF5 bundle")
    for key in (*_GAP_LOSS_FIELDS, "w_optical_prior"):
        train.add_argument("--" + key.replace("_", "-"), type=float)
    _add_gap_threshold_arguments(train)
    _add_optical_train_arguments(train)
    _add_elastic_train_arguments(train)
    train.add_argument("--bundle", required=True, help="The unified HDF5 file or original mixed-2D directory")
    train.add_argument("--subset-fraction", "--fraction", dest="fraction", type=float, default=1.)
    train.add_argument("--warmup-freeze-epochs", type=int, default=0)
    train.add_argument("--w-ipa", type=float, help="Bare independent-particle optical spectrum loss weight")
    train.add_argument("--w-static-polarizability-reduced", type=float)
    train.add_argument("--joint-mass-rows", "--mixed2d-joint-mass-rows", type=int, default=None,
                       help="Foundation rows per joint epoch (8192 with a mass partition; 0 for sheet-only, -1 uses all eligible rows)")
    train.add_argument("--mode", choices=("pretrain","ground","response","joint"), default="joint")
    train.add_argument("--out", required=True, help="Output weights-only checkpoint")
    train.add_argument("--init-checkpoint", help="Transfer from a previous train-2d checkpoint")
    train.add_argument("--freeze-backbone", action="store_true")
    train.add_argument("--no-epoch-plots", action="store_true", help="Keep checkpoints and metrics without rendering plots")
    train.add_argument("--balance-binding", action="store_true",
                       help="Distribute labeled bilayers across ground batches without replacement")
    train.add_argument("--independent-rpa-edge", action="store_true",
                       help="Fit low-energy interband poles independently of the auxiliary gap estimate")
    train.add_argument("--retain-ground", action="store_true",
                       help="In Response mode, carry the initialized L1 into the output checkpoint and freeze it")
    train.add_argument("--include-unsafe-train", "--mixed2d-include-unsafe-train", action="store_true",
                       help="Disable the stricter pretraining/2D transfer holdout mask")
    train.add_argument("--baseline", "--mixed2d-baseline", action="store_true", help="Train on the curated response baseline masks")
    train.add_argument("--prototype-holdout", "--mixed2d-prototype-holdout", action="store_true", help="Independent static/RPA prototype benchmark")
    train.add_argument("--dtype", choices=("float32","float64"))
    train.add_argument("--channels", type=int)
    train.add_argument("--interactions", type=int)
    train.add_argument("--oscillators", "--optics-poles", type=int)
    train.add_argument("--l1-symmetry", choices=tuple(_M2D_L1_SYMMETRIES),
                       help="E(3) backbone through rank 3 (o3-l3, default) or rank 2 (o3), or legacy so3")
    train.add_argument("--continuous-chem", action=argparse.BooleanOptionalAction, default=None,
                       help="Use periodic-table descriptors in E(3) backbones")
    train.add_argument("--radial-basis", type=int)
    train.add_argument("--chem-max-z", type=int, help="Largest element in the continuous chemical descriptor table")
    train.add_argument("--rbf-type", choices=("gaussian", "trainable_gaussian", "bessel"))
    train.add_argument("--lr-scheduler", choices=("flat", "cosine", "warmup-cosine"), default=None)
    for observable in ("force", "stress"):
        train.add_argument(f"--{observable}-loss", choices=("mse", "huber"), default="huber")
    train.add_argument("--force-huber-delta", type=float, help="Force threshold in eV/Å. By default, use the force scale.")
    train.add_argument("--stress-huber-delta", type=float, help="Volume stress threshold in eV/Å³.")
    train.add_argument("--sheet-huber-delta", "--sheet-stress-huber-delta", type=float, help="Sheet stress threshold in N/m. By default, use the sheet scale.")
    train.add_argument("--r-max", type=float)
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--topology-cache", help="Optional topology cache for the canonical archive")
    train.add_argument("--weight", action="append", default=[], metavar="TASK=VALUE",
                       help="Override a loss weight; supported tasks: " + ", ".join(_M2D_WEIGHTS))
    train.add_argument("--spectral-points", type=int, default=0, help="Use all frequencies unless subsampling is requested")
    train.add_argument("--seed", type=int, default=20261205)
    _add_desktop_options(train, legacy=True)
    evaluation = subparsers.add_parser("evaluate-2d", help="Evaluate native units on a published held-out split")
    evaluation.add_argument("checkpoint")
    evaluation.add_argument("--bundle", required=True)
    evaluation.add_argument("--split", choices=("train","val","test","all"), default="test")
    evaluation.add_argument("--match-training-validation", action="store_true")
    evaluation.add_argument("--mode", choices=("base", "ground", "joint", "response", "pretrain"))
    evaluation.add_argument("--joint-mass-rows", type=int)
    evaluation.add_argument("--epc-ad-mode", choices=("head", "hybrid", "exact"))
    for parser in (train,evaluation):
        parser.add_argument("--max-samples", type=int, default=0,
                            help="Diagnostic cap per split and stream; 0 uses the complete selected split")
        parser.add_argument("--batch-size", type=int, default=4,
                            help="Structures per batch. PyTorch MPS may split graph execution using its edge budget.")
    predict = subparsers.add_parser("predict", aliases=["predict-2d"],
                                   help="Export 0D–3D tensors and spectra to JSON or NPZ")
    predict.add_argument("checkpoint")
    predict.add_argument("--model-mode", choices=("auto", "ground_only", "full_coupled"), default="auto",
                         help="Use the trained surface, the base potential, or all active sockets.")
    _add_gap_threshold_arguments(predict)
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--structure", help="An ASE-readable geometry such as extXYZ, CIF or POSCAR")
    source.add_argument("--sample-id", help="ground_2d sample ID; use with --bundle")
    predict.add_argument("--bundle")
    predict.add_argument("--frame", type=int, default=0)
    predict.add_argument("--as-xy-slab", action="store_true", help="Use a,b as the periodic plane of a verified slab")
    predict.add_argument("--charge", type=float)
    predict.add_argument("--energy-reference")
    predict.add_argument("--allow-unseen-elements", action="store_true")
    predict.add_argument("--observable", action="append",
                         choices=tuple(k for k in _M2D_WEIGHTS if k != "stress_3d")+("ipa",)+_BAND_EXPORTS+_EPC_EXPORTS,
                         help="Repeat for each tensor. electronic, ionic and relaxed select the corresponding "
                              "reduced polarizabilities, and exciton_binding selects optical_binding in eV.")
    path_group = predict.add_mutually_exclusive_group()
    path_group.add_argument("--k-path", type=int, help="Number of k points from Gamma to the first zone face")
    path_group.add_argument("--k-point", type=float, nargs=3, action="append", help="Fractional k point, repeatable")
    grid_group = predict.add_mutually_exclusive_group()
    grid_group.add_argument("--q-grid", type=int, help="q samples per periodic axis")
    grid_group.add_argument("--q-point", type=float, nargs=3, action="append", help="Fractional q point, repeatable")
    predict.add_argument("--n-occupied", type=int, help="Number of occupied eigenvectors, counting spinors separately")
    predict.add_argument("--fermi-ev", type=float, help="Chemical potential in the learned Hamiltonian energy frame")
    predict.add_argument("--epc-ad-mode", choices=("head", "hybrid", "exact"), help="Bloch vertex source at inference")
    predict.add_argument("--frohlich-metal-gate", action=argparse.BooleanOptionalAction, default=None)
    predict.add_argument("--min-ev", type=float)
    predict.add_argument("--max-ev", type=float)
    predict.add_argument("--points",type=int,help="Number of uniformly spaced energies (default 251)")
    predict.add_argument("--archive-photon-grids",action="store_true",
                         help="Use the bundle's recorded per-channel energy grids, without reading spectral values")
    predict.add_argument("--rpa-interband-only",action=argparse.BooleanOptionalAction,default=None,
                         help="Choose the observable RPA scope while retaining the physical total and interband responses")
    predict.add_argument("--bse-native-axis",action=argparse.BooleanOptionalAction,default=None,
                         help="Interpret BSE on the native electronic axis without a quasiparticle shift")
    predict.add_argument("--bse-resonant-reference",type=_bse_reference,choices=_BSE_REFERENCES,
                         help="Observation only: translate QP poles to the direct or IPA axis, preserving oscillator weights")
    predict.add_argument("--bse-resonant-eta-ev",type=_bse_eta,help="BSE observable width in eV. Zero requests the full causal response")
    predict.add_argument("--shg-energy-reference",type=_shg_reference,choices=("ipa","bse"))
    predict.add_argument("--linear-retarded-eta-ev",type=_linear_eta,
                         help="Imaginary frequency offset for continuum IPA and RPA observations in eV. Retains intrinsic spectra.")
    predict.add_argument("--shg-retarded-eta-ev",type=_shg_pump_eta,
                         help="Continuum SHG pump width in eV. The output leg uses twice this width. Zero selects the intrinsic spectrum.")
    predict.add_argument("--shg-observation-gain",type=_observation_gain,
                         help="Positive observation factor. The physical SHG spectrum is always retained")
    predict.add_argument("--out", required=True, help="Output .json or .npz file")
    for parser in (train,evaluation,predict):
        parser.add_argument("--companion", help="Matching standalone ground or response HDF5 file")
        parser.add_argument("--device", default="auto")
    train.add_argument("--cpu-threads", default="auto", help="Auto or a positive integer")
    for parser in (evaluation,predict):
        _add_inference_arguments(parser)


def _m2d_archive_report(path, companion=None):
    """Read native geometry/supervision masks once, keyed by the archive version."""
    source = _m2d_source(path, companion)
    if source is None:
        return None
    report = {"source": source, "profiles": {}, "elements": [], "structures": 0,
              "joint_mass_count": 0, "summary": {}, "references": {}}
    species = set()
    for file in dict.fromkeys(filter(None, (source.ground, source.mass))):
        with h5py.File(file, "r") as h:
            size = len(h["structures/atom_ptr"]) - 1
            report["structures"] += size
            numbers = h["structures/atomic_numbers"]
            for start in range(0, len(numbers), 1_000_000):
                species.update(map(int, np.unique(numbers[start:start + 1_000_000])))
            if source.integrated:
                report["summary"] = json.loads(h.attrs.get("summary_json", "{}"))
                allowed_mass = h["metadata/train_mass_joint"][:]
                report["joint_mass_count"] = int(allowed_mass.sum())
                is_sheet = h["metadata/is_2d_source"][:]
            else:
                is_sheet = np.full(size, file == source.ground, dtype=bool)
            split = h["metadata/split"].asstr()[:]
            reference_ids = h["metadata/energy_reference"].asstr()[:]
            reference_ids[reference_ids == ""] = "geometry-only"
            if source.integrated and report["joint_mass_count"]:
                report["references"]["joint_mass"] = sorted(set(reference_ids[allowed_mass]))
            valid = (~h["metadata/duplicate_cross_split"][:] if "metadata/duplicate_cross_split" in h
                     else np.ones(size, dtype=bool))
            if source.integrated and report["joint_mass_count"]:
                volume = _m2d_mask_rows(h, "masks/stress")
                report["joint_mass_volume_count"] = int((valid & allowed_mass & volume).sum())
                report["joint_mass_val_volume_count"] = int((valid & ~is_sheet & (split == "val") & volume).sum())
            def collect(profile, labels, keep, strict, assignment=split):
                val = keep & (assignment == "val")
                train = keep & (assignment == "train")
                report["profiles"][profile] = {
                    name: (int(np.count_nonzero(mask & train & strict)), int(np.count_nonzero(mask & val)),
                           int(np.count_nonzero(mask & train))) for name, mask in labels.items()
                }
            for profile, domain, strict_key, partition in (
                ("ground", {"pes", "sheet"}, "train_2d_strict", is_sheet),
                ("pretrain", {"pes", "mass"}, "train_2d_transfer", ~is_sheet),
            ):
                if not partition.any() or (profile == "pretrain" and source.mass is None):
                    continue
                report["references"][profile] = sorted(set(reference_ids[partition]))
                collect(profile, {n: _m2d_mask_rows(h, target.mask) for n, target in _M2D_TARGETS.items()
                                  if target.stream in domain}, partition & (valid if profile == "ground" else True),
                        h["metadata/" + strict_key][:])
            if file == source.ground:
                eligible = valid & is_sheet & (split == "train")
                strict = h["metadata/train_2d_strict"][:]
                force_mask = _m2d_mask_rows(h, _M2D_TARGETS["forces"].mask)
                strict_profile = _m2d_sheet_force_profile(h, eligible & strict, force_mask)
                report["ground_mechanics"] = {
                    "strict": strict_profile,
                    "unsafe": (_m2d_sheet_force_profile(h, eligible, force_mask)
                               if np.any(eligible & ~strict & force_mask) else strict_profile),
                }
            if file != source.ground or source.response is None:
                continue
            with h5py.File(source.response, "r") as handle:
                r = handle["responses"] if source.integrated else handle
                if r.attrs.get("schema_version") != "mixed-2d-response-v1":
                    raise ValueError("Expected a mixed-2d-response-v1 companion archive.")
                tables, baseline = {}, {}
                ids = h["metadata/sample_id"].asstr()[:]
                for task in _M2D_RESPONSE_TASKS:
                    group = r[task]
                    rows = group["ground_row"][:]
                    uid = group["metadata/sample_id" if "metadata" in group else "uid"].asstr()[:]
                    if (len(rows) != len(uid) or len(np.unique(rows)) != len(rows)
                            or np.any(rows < 0) or np.any(rows >= size) or not is_sheet[rows].all()
                            or any(ids[row] != "c2db:" + name for row, name in zip(rows, uid))):
                        raise ValueError(f"Response-to-structure join mismatch for {task}")
                    if "metadata/split" in group and np.any(group["metadata/split"].asstr()[:] != split[rows]):
                        raise ValueError(f"Response-to-structure split mismatch for {task}")
                    table = np.full(size, -1, dtype=np.int64)
                    table[rows] = np.arange(len(rows))
                    tables[task] = table
                    safe = group["metadata/baseline_subset" if "metadata" in group else "baseline_stable"][:]
                    baseline[task] = table.copy()
                    baseline[task][rows[~safe]] = -1
                strict = h["metadata/train_2d_strict"][:]
                priors = dict(_m2d_electronic_axes(h,size))
                def response_labels(index):
                    labels = _m2d_support(r, size, index)
                    # Auxiliary gaps are attached only on selected optical rows.
                    selected = np.logical_or.reduce(list(labels.values()))
                    labels.update({key: selected & np.isfinite(data) for key,data in priors.items()})
                    return labels
                for variant, index in (("response", tables), ("baseline", baseline)):
                    collect(variant, response_labels(index), valid & is_sheet, strict)
                if source.protocol:
                    assignments = (bytes(h["protocol/prototype_holdout_jsonl"][:]).splitlines()
                                   if source.integrated else source.protocol.read_bytes().splitlines())
                    if assignments:
                        alt = np.full(size, "", dtype="<U5")
                        for line in assignments:
                            entry = json.loads(line)
                            alt[int(entry["ground_row"])] = entry["split"]
                        for variation, index in (("prototype", tables), ("prototype_baseline", baseline)):
                            support = response_labels({k: index[k] for k in _M2D_RESPONSE_TASKS[:2]})
                            collect(variation, support, valid & is_sheet, np.ones(size, dtype=bool), alt)
    report["elements"] = sorted(species)
    return report


# =========================================================================
# Dataset manifest, socket router and GUI configuration schema v6
#
# DatasetManifest.inspect() is the single dataset probe for unified HDF5,
# Mixed-2D archives and extXYZ. SocketRouter intersects one manifest with
# the SocketUISpec of every registered socket and derives the three UI
# states, the effective loss weights and the Ewald/vacuum policy. The GUI reads
# only these two objects; it holds no per-dataset-family branch.
# =========================================================================

# Manifest label names. Every name below is always present in
# DatasetManifest.available_labels (zero counts when absent), so a consumer
# can index any of them without a membership test.
MANIFEST_LABELS: Tuple[str, ...] = (
    "energy", "forces", "stress", "stress_sheet", "stress_wire",
    "binding_energy_areal", "stiffness_sheet",
    "charges", "dipole", "born_effective_charges", "atomic_dipoles",
    "piezoelectric", "c6",
    "polarizability", "alpha_static", "static_polarizability_reduced",
    "ionic_polarizability_reduced", "relaxed_polarizability_reduced",
    "atomic_polarizability",
    "ipa_spectrum", "optical_spectrum", "bse_spectrum", "exciton_binding", "shg", "band_gap",
    "magnetic_moment", "magnetic_forces", "J_effective", "Di_effective",
    "DMI_effective", "magnetoelastic_stress",
    "wavefunction", *_TRANSITION_LABELS, *_QUANTUM_LABELS,
)
# Canonical HDF5 / extXYZ storage names mapped onto manifest names. Names not
# listed map to themselves when they appear in MANIFEST_LABELS.
_MANIFEST_STORAGE_ALIASES: Dict[str, str] = {
    "bec": "born_effective_charges",
    "magnetic_moments": "magnetic_moment",
    "effective_field": "magnetic_forces",
    "Di": "Di_effective",
    "rpa_spectrum": "optical_spectrum",
    "shg_spectrum": "shg",
    "optical_gap": "band_gap",
    "egap": "band_gap",
    "relaxed_polarizability_reduced": "relaxed_polarizability_reduced",
    "orbital_hamiltonian": "wavefunction",
}
# Mixed-2D archive target ids mapped onto manifest names. The archive's
# electronic static tensor is the intensive reduced measure (alpha/A for a
# sheet), so it is reported as static_polarizability_reduced, never as the
# extensive alpha_static.
_MANIFEST_ARCHIVE_ALIASES: Dict[str, str] = {
    **{name:name for name in _TRANSITION_LABELS},
    "energy": "energy", "forces": "forces", "stress_3d": "stress",
    "stress_sheet": "stress_sheet", "binding_energy_areal": "binding_energy_areal",
    "stiffness_sheet": "stiffness_sheet",
    "electronic": "static_polarizability_reduced",
    "ionic": "ionic_polarizability_reduced",
    "relaxed": "relaxed_polarizability_reduced",
    "rpa": "optical_spectrum", "bse": "bse_spectrum",
    "exciton_binding": "exciton_binding", "shg": "shg",
    **{name: "band_gap" for name in ("band_gap", "fundamental_gap", "gap_pbe", "optical_gap")},
}
# L1 (Base) labels; every other supervised label belongs to Response.
MANIFEST_GROUND_LABELS = frozenset({
    "energy", "forces", "stress", "stress_sheet", "stress_wire",
    "binding_energy_areal", "stiffness_sheet",
})
MANIFEST_WORKFLOW_STAGES: Tuple[str, ...] = ("pretrain", "ground", "response", "joint", "full_chain")


@dataclass
class LabelSupport:
    """Structures that carry one label, counted per split and selection."""

    train: int = 0          # rows the trainer would use (strict unless unsafe is opted in)
    val: int = 0
    strict: int = 0         # training rows that pass the archive's strict filter
    unsafe: int = 0         # extra training rows admitted only by include_unsafe_train
    baseline: int = 0       # training rows of the stable-response baseline subset
    prototype: int = 0      # rows of the prototype hold-out split

    def merge(self, other: "LabelSupport") -> "LabelSupport":
        return LabelSupport(*(a + b for a, b in zip(astuple(self), astuple(other))))

    @property
    def supervised(self) -> bool:
        return self.train > 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def _empty_label_table() -> Dict[str, LabelSupport]:
    return {name: LabelSupport() for name in MANIFEST_LABELS}
