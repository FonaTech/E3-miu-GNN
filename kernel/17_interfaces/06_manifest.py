

@dataclass
class DatasetManifest:
    """Structured summary of one training dataset for routing and the GUI."""

    source_kind: str = "none"            # unified_hdf5 | composite_hdf5 | mixed2d_archive | extxyz | none
    paths: Tuple[str, ...] = ()
    integrated: bool = False
    structure_count: int = 0
    elements: Tuple[int, ...] = ()
    splits: Dict[str, int] = field(default_factory=dict)
    domains: Tuple[int, ...] = ()
    domain_counts: Dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})
    zero_vacuum_sheet_count: int = 0
    available_labels: Dict[str, LabelSupport] = field(default_factory=_empty_label_table)
    energy_references: Dict[str, List[str]] = field(default_factory=dict)
    ground_mechanics: Optional[Dict[str, Any]] = None
    has_response_companion: bool = False
    joint_mass_count: int = 0
    workflow_stages: Tuple[str, ...] = ()
    wavefunction_dim: int = 0
    notes: Tuple[str, ...] = ()
    # Raw archive report, kept for the CLI wrapper and diagnostics only.
    archive_report: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)

    # ---------------------------------------------------------------- queries
    def label_count(self, name: str) -> int:
        support = self.available_labels.get(name)
        return int(support.train) if support is not None else 0

    def has_label(self, name: str) -> bool:
        return self.label_count(name) > 0

    @property
    def supervised_labels(self) -> Tuple[str, ...]:
        return tuple(name for name, support in self.available_labels.items() if support.supervised)

    @property
    def ready(self) -> bool:
        return self.structure_count > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_kind": self.source_kind, "paths": list(self.paths),
            "integrated": bool(self.integrated), "structure_count": int(self.structure_count),
            "elements": list(self.elements), "splits": dict(self.splits),
            "domains": list(self.domains),
            "domain_counts": {str(key): int(value) for key, value in self.domain_counts.items()},
            "zero_vacuum_sheet_count": int(self.zero_vacuum_sheet_count),
            "available_labels": {name: support.to_dict()
                                 for name, support in self.available_labels.items()},
            "energy_references": dict(self.energy_references),
            "ground_mechanics": self.ground_mechanics,
            "has_response_companion": bool(self.has_response_companion),
            "joint_mass_count": int(self.joint_mass_count),
            "workflow_stages": list(self.workflow_stages),
            "wavefunction_dim": int(self.wavefunction_dim),
            "notes": list(self.notes),
        }

    def capability(self) -> Dict[str, Any]:
        """Capability dictionary in the shape of inspect_dataset_capabilities.

        Storage label names are restored so existing helpers (search space,
        reference ranges, architecture relevance) keep working unchanged.
        """
        reverse = {value: key for key, value in _MANIFEST_STORAGE_ALIASES.items()
                   if key in DATASET_STORAGE_LABELS}
        labels = {reverse.get(name, name): support.train
                  for name, support in self.available_labels.items() if support.train}
        if labels.get("orbital_hamiltonian"):
            labels["orbital_eigenvectors"] = labels["orbital_hamiltonian"]
        return {
            "ready": self.ready, "path": self.paths[0] if self.paths else "",
            "kind": self.source_kind, "structures": int(self.structure_count),
            "periodic_structures": int(sum(count for rank, count in self.domain_counts.items() if rank > 0)),
            "elements": list(self.elements), "labels": labels,
            "wavefunction_dim": int(self.wavefunction_dim),
        }

    def summary_lines(self) -> List[str]:
        """Plain-text overview for the Data page."""
        if not self.ready:
            return ["No dataset selected."]
        dims = " · ".join(f"{rank}D {self.domain_counts.get(rank, 0)}" for rank in (0, 1, 2, 3))
        split_text = ", ".join(f"{name} {count}" for name, count in self.splits.items() if count)
        labels = [f"{name} ({support.train}/{support.val})"
                  for name, support in self.available_labels.items() if support.train or support.val]
        lines = [
            f"{self.source_kind} · {self.structure_count} structures · splits: {split_text or 'none'}",
            f"Lattice rank: {dims}",
            "Elements: " + (", ".join(ASE_CHEMICAL_SYMBOLS[z] if 0 < z < len(ASE_CHEMICAL_SYMBOLS)
                                       else str(z) for z in self.elements) or "none"),
            "Labels (train/val): " + (", ".join(labels) or "none"),
            "Workflow stages: " + (", ".join(self.workflow_stages) or "none"),
        ]
        if self.zero_vacuum_sheet_count:
            lines.append(ZERO_VACUUM_PME_NOTICE.format(count=self.zero_vacuum_sheet_count))
        lines.extend(self.notes)
        return lines

    # ------------------------------------------------------------- inspection
    @classmethod
    def inspect(cls, path: Any, companion: Optional[str] = None) -> "DatasetManifest":
        """Probe one dataset; ``companion`` is a response file or a legacy pair.

        ``path`` may be a string or a sequence of paths (legacy static plus
        response extXYZ). Mixed-2D archives are recognised first, then
        canonical and composite HDF5, then extXYZ.
        """
        paths = [str(item) for item in (path if isinstance(path, (list, tuple)) else [path])
                 if str(item or "").strip()]
        if companion and str(companion).strip() and not paths:
            paths = [str(companion)]
            companion = None
        if not paths:
            return cls()
        primary = paths[0]
        extra = paths[1:]
        if companion and str(companion).strip():
            extra = [item for item in extra if item != str(companion)]
        adapter = dataset_adapter(primary)
        if adapter.storage=="archive":
            return adapter.target_manifest(primary,companion=companion or (extra[0] if extra else None),cls=cls)
        manifests = [cls._inspect_single(item) for item in [primary, *extra]
                     + ([str(companion)] if companion and str(companion).strip() else [])]
        return cls._merge(manifests)

    @classmethod
    def _inspect_single(cls, path: str) -> "DatasetManifest":
        if not Path(path).expanduser().is_file():
            raise FileNotFoundError(path)
        if _is_hdf5_path(path) and not HAS_H5PY:
            raise RuntimeError("HDF5 dataset inspection requires h5py")
        return dataset_adapter(path).target_manifest(path,cls=cls)

    @staticmethod
    def _split_name(value: str) -> str:
        text = str(value or "").strip().lower()
        if text in {"train", "training"}:
            return "train"
        if text in {"val", "valid", "validation"}:
            return "val"
        if text in {"test", "testing"}:
            return "test"
        if text in {"prototype", "holdout", "prototype_holdout"}:
            return "prototype"
        return "unassigned"

    @classmethod
    def _finish(cls, manifest: "DatasetManifest") -> "DatasetManifest":
        manifest.domains = tuple(rank for rank in (0, 1, 2, 3) if manifest.domain_counts.get(rank, 0))
        if not manifest.workflow_stages:
            ground = any(manifest.available_labels[name].train for name in MANIFEST_GROUND_LABELS)
            response = any(support.train for name, support in manifest.available_labels.items()
                           if name not in MANIFEST_GROUND_LABELS)
            stages = []
            if ground:
                stages.append("ground")
            if response:
                stages.append("response")
            if ground and response:
                stages.extend(("joint", "full_chain"))
            manifest.workflow_stages = tuple(stages)
        return manifest

    @classmethod
    def _inspect_unified_hdf5(cls, path: str) -> "DatasetManifest":
        manifest = cls(source_kind="unified_hdf5", paths=(str(Path(path).expanduser().resolve()),))
        with h5py.File(path, "r") as handle:
            ptr = np.asarray(handle["structures/atom_ptr"], dtype=np.int64)
            size = int(len(ptr) - 1)
            manifest.structure_count = size
            numbers = handle["structures/atomic_numbers"]
            species: set = set()
            for start in range(0, len(numbers), 1_000_000):
                species.update(int(z) for z in np.unique(numbers[start:start + 1_000_000]))
            manifest.elements = tuple(sorted(species))
            if "structures/pbc" in handle:
                pbc = np.asarray(handle["structures/pbc"], dtype=bool).reshape(-1, 3)
                cells = (np.asarray(handle["structures/cell"], dtype=float).reshape(-1, 3, 3)
                         if "structures/cell" in handle else np.zeros((size, 3, 3)))
            else:
                pbc = np.zeros((size, 3), dtype=bool)
                cells = np.zeros((size, 3, 3))
            ranks = pbc.sum(axis=1)
            manifest.domain_counts = {rank: int(np.count_nonzero(ranks == rank)) for rank in (0, 1, 2, 3)}
            manifest.zero_vacuum_sheet_count = int(np.count_nonzero(_zero_vacuum_sheet_mask(cells, pbc)))
            if "metadata/split" in handle:
                split = np.array([cls._split_name(item) for item in handle["metadata/split"].asstr()[:]])
            else:
                split = np.full(size, "unassigned")
            manifest.splits = {name: int(np.count_nonzero(split == name))
                               for name in ("train", "val", "test", "prototype", "unassigned")
                               if name != "unassigned" or np.any(split == name)}
            train_rows = (split == "train") | (split == "unassigned")
            val_rows = split == "val"
            prototype_rows = split == "prototype"
            labels = _empty_label_table()
            names = set(handle["labels"]) if "labels" in handle else set()
            axes = _hdf5_component_axes(handle) if names else {}
            for storage in sorted(names):
                manifest_name = axes.get(storage, _MANIFEST_STORAGE_ALIASES.get(storage, storage))
                if manifest_name not in labels:
                    continue
                if storage == "orbital_hamiltonian" and not set(HDF5_WAVEFUNCTION_LABELS) <= names:
                    continue
                rows = cls._structure_mask(handle, storage, ptr)
                support = LabelSupport(
                    train=int(np.count_nonzero(rows & train_rows)),
                    val=int(np.count_nonzero(rows & val_rows)),
                    strict=int(np.count_nonzero(rows & train_rows)),
                    prototype=int(np.count_nonzero(rows & prototype_rows)))
                labels[manifest_name] = labels[manifest_name].merge(support)
            for name, rows in _quantum_support(handle, size).items():
                labels[name] = LabelSupport(train=int(np.count_nonzero(rows & train_rows)),
                                            val=int(np.count_nonzero(rows & val_rows)),
                                            strict=int(np.count_nonzero(rows & train_rows)),
                                            prototype=int(np.count_nonzero(rows & prototype_rows)))
            manifest.available_labels = labels
            if "labels" in handle:
                manifest.wavefunction_dim = int(_wavefunction_dimension_from_hdf5_labels(handle["labels"]))
            if "metadata/energy_reference" in handle:
                references = sorted(set(handle["metadata/energy_reference"].asstr()[:]) - {""})
                if references:
                    manifest.energy_references = {"all": references}
        return cls._finish(manifest)

    @staticmethod
    def _structure_mask(handle: Any, storage: str, ptr: np.ndarray) -> np.ndarray:
        """Per-structure availability of one label from its mask or array."""
        size = int(len(ptr) - 1)
        if storage in _COMPONENT_GRAPH_LABELS:
            return _component_observations(handle, storage, size)
        if "masks" in handle and storage in handle["masks"]:
            ds = handle["masks"][storage]
            mask = _observed_rows(ds, storage, len(ds))
            if mask.shape[0] == size:
                return mask
            if mask.shape[0] == int(ptr[-1]) and size:
                counts = np.diff(ptr)
                result = np.zeros(size, dtype=bool)
                nonempty = counts > 0
                result[nonempty] = np.logical_or.reduceat(mask, ptr[:-1][nonempty])
                return result
            return np.zeros(size, dtype=bool)
        # A label array without a mask is fully observed.
        return np.ones(size, dtype=bool)

    @classmethod
    def _inspect_composite(cls, path: str) -> "DatasetManifest":
        report = inspect_composite_dataset(str(path), verify_sources=False)
        manifest = cls(source_kind="composite_hdf5", paths=(str(Path(path).expanduser().resolve()),))
        manifest.structure_count = int(report.get("structures", 0))
        manifest.elements = tuple(int(z) for z in report.get("elements", ()))
        periodic = int(report.get("periodic_structures", manifest.structure_count))
        manifest.domain_counts = {0: max(0, manifest.structure_count - periodic), 1: 0, 2: 0, 3: periodic}
        manifest.splits = {"train": manifest.structure_count, "val": 0, "test": 0, "prototype": 0}
        labels = _empty_label_table()
        for storage, count in dict(report.get("labels", {})).items():
            name = _MANIFEST_STORAGE_ALIASES.get(storage, storage)
            if name in labels:
                labels[name] = LabelSupport(train=int(count), strict=int(count))
        manifest.available_labels = labels
        manifest.notes = ("Composite index: periodic structures are counted as 3D and the "
                          "zero-vacuum check runs per batch during training.",)
        return cls._finish(manifest)

    @classmethod
    def _inspect_extxyz(cls, path: str) -> "DatasetManifest":
        capability = inspect_dataset_capabilities(path)
        manifest = cls(source_kind="extxyz", paths=(str(Path(path).expanduser().resolve()),))
        manifest.structure_count = int(capability.get("structures", 0))
        manifest.elements = tuple(int(z) for z in capability.get("elements", ()))
        manifest.wavefunction_dim = int(capability.get("wavefunction_dim", 0))
        manifest.domain_counts = capability["domain_counts"]
        manifest.zero_vacuum_sheet_count = capability["zero_vacuum_sheet_count"]
        manifest.splits = {"train": 0, "val": 0, "test": 0, "prototype": 0,
                           "unassigned": manifest.structure_count}
        labels = _empty_label_table()
        for storage, count in dict(capability.get("labels", {})).items():
            name = _MANIFEST_STORAGE_ALIASES.get(storage, storage)
            if name in labels and name != "wavefunction":
                labels[name] = LabelSupport(train=int(count), strict=int(count))
        if manifest.wavefunction_dim:
            count = int(capability["labels"].get("orbital_hamiltonian", 0))
            labels["wavefunction"] = LabelSupport(train=count, strict=count)
        manifest.available_labels = labels
        return cls._finish(manifest)

    @classmethod
    def _inspect_archive(cls, path: str, companion: Optional[str]) -> "DatasetManifest":
        report = _m2d_archive_report(path, companion)
        source = report["source"]
        manifest = cls(source_kind="mixed2d_archive", archive_report=report,
                       integrated=bool(source.integrated))
        manifest.paths = tuple(dict.fromkeys(str(item) for item in
                                             (source.root, source.ground, source.response, source.mass)
                                             if item is not None))
        manifest.structure_count = int(report["structures"])
        manifest.elements = tuple(int(z) for z in report["elements"])
        counts = {0: 0, 1: 0, 2: 0, 3: 0}
        zero_vacuum = 0
        splits = {"train": 0, "val": 0, "test": 0, "prototype": 0}
        for file in dict.fromkeys(filter(None, (source.ground, source.mass))):
            with h5py.File(file, "r") as handle:
                pbc = np.asarray(handle["structures/pbc"], dtype=bool).reshape(-1, 3)
                cells = np.asarray(handle["structures/cell"], dtype=float).reshape(-1, 3, 3)
                ranks = pbc.sum(axis=1)
                for rank in counts:
                    counts[rank] += int(np.count_nonzero(ranks == rank))
                zero_vacuum += int(np.count_nonzero(_zero_vacuum_sheet_mask(cells, pbc)))
                for value in handle["metadata/split"].asstr()[:]:
                    name = cls._split_name(value)
                    splits[name] = splits.get(name, 0) + 1
        profiles = report.get("profiles", {})
        prototype_rows = 0
        if "prototype" in profiles:
            prototype_rows = max((all_train for _strict, _val, all_train in profiles["prototype"].values()),
                                 default=0)
        splits["prototype"] = int(prototype_rows)
        manifest.splits = {key: int(value) for key, value in splits.items() if key != "unassigned" or value}
        manifest.domain_counts = counts
        manifest.zero_vacuum_sheet_count = zero_vacuum
        labels = _empty_label_table()
        for profile in ("ground", "pretrain", "response"):
            for target, (strict, val, all_train) in profiles.get(profile, {}).items():
                name = _MANIFEST_ARCHIVE_ALIASES.get(target)
                if name is None:
                    continue
                labels[name] = labels[name].merge(LabelSupport(
                    train=int(strict), val=int(val), strict=int(strict),
                    unsafe=int(max(0, all_train - strict))))
        for profile, field_name in (("baseline", "baseline"), ("prototype", "prototype")):
            for target, (strict, _val, all_train) in profiles.get(profile, {}).items():
                name = _MANIFEST_ARCHIVE_ALIASES.get(target)
                if name is None:
                    continue
                current = labels[name]
                setattr(current, field_name, getattr(current, field_name)
                        + int(strict if field_name == "baseline" else all_train))
        has_gap_profile = any(_MANIFEST_ARCHIVE_ALIASES.get(target) == "band_gap"
                              for name in ("ground", "pretrain", "response")
                              for target in profiles.get(name, {}))
        if not has_gap_profile:
            for file in dict.fromkeys(filter(None, (source.ground, source.mass))):
                with h5py.File(file, "r") as handle:
                    splits = np.asarray([cls._split_name(value)
                                         for value in handle["metadata/split"].asstr()[:]])
                    observed = np.zeros(len(splits), dtype=bool)
                    for root in ("", "ground_aux/"):
                        for name in ("band_gap", "fundamental_gap", "gap_pbe", "optical_gap"):
                            label, mask = f"{root}labels/{name}", f"{root}masks/{name}"
                            if label in handle and mask in handle:
                                observed |= _gap_classes_numpy(handle[label][:], handle[mask][:]) > 0
                    training = observed & (splits == "train")
                    strict_key = ("metadata/train_2d_strict" if file == source.ground
                                  else "metadata/train_2d_transfer")
                    strict = training & (np.asarray(handle[strict_key], dtype=bool)
                                         if strict_key in handle else True)
                    if "metadata/duplicate_cross_split" in handle:
                        strict &= ~np.asarray(handle["metadata/duplicate_cross_split"], dtype=bool)
                    labels["band_gap"] = labels["band_gap"].merge(LabelSupport(
                        train=int(strict.sum()), strict=int(strict.sum()),
                        val=int(np.count_nonzero(observed & (splits == "val"))),
                        unsafe=int(np.count_nonzero(training & ~strict))))
        manifest.available_labels = labels
        manifest.energy_references = {key: list(value) for key, value in report.get("references", {}).items()}
        manifest.ground_mechanics = report.get("ground_mechanics")
        manifest.has_response_companion = source.response is not None
        manifest.joint_mass_count = int(report.get("joint_mass_count", 0))
        stages = []
        ground_ok = any(strict for strict, _val, _all in profiles.get("ground", {}).values())
        response_ok = any(strict for strict, _val, _all in profiles.get("response", {}).values())
        if any(strict for strict, _val, _all in profiles.get("pretrain", {}).values()):
            stages.append("pretrain")
        if ground_ok:
            stages.append("ground")
        if response_ok:
            stages.append("response")
        if ground_ok and response_ok:
            stages.extend(("joint", "full_chain"))
        manifest.workflow_stages = tuple(stages)
        return cls._finish(manifest)

    @classmethod
    def _merge(cls, manifests: Sequence["DatasetManifest"]) -> "DatasetManifest":
        if len(manifests) == 1:
            return manifests[0]
        merged = cls(source_kind="+".join(dict.fromkeys(item.source_kind for item in manifests)))
        merged.paths = tuple(path for item in manifests for path in item.paths)
        merged.structure_count = sum(item.structure_count for item in manifests)
        merged.elements = tuple(sorted(set().union(*(item.elements for item in manifests))))
        merged.domain_counts = {rank: sum(item.domain_counts.get(rank, 0) for item in manifests)
                                for rank in (0, 1, 2, 3)}
        merged.zero_vacuum_sheet_count = sum(item.zero_vacuum_sheet_count for item in manifests)
        merged.splits = {}
        for item in manifests:
            for key, value in item.splits.items():
                merged.splits[key] = merged.splits.get(key, 0) + int(value)
        labels = _empty_label_table()
        for item in manifests:
            for name, support in item.available_labels.items():
                labels[name] = labels.get(name, LabelSupport()).merge(support)
        merged.available_labels = labels
        if len({m.wavefunction_dim for m in manifests if m.wavefunction_dim}) > 1:
            raise ValueError("Selected datasets use incompatible WALoss orbital dimensions.")
        merged.wavefunction_dim = max((item.wavefunction_dim for item in manifests), default=0)
        merged.has_response_companion = len(manifests) > 1
        merged.notes = tuple(note for item in manifests for note in item.notes)
        return cls._finish(merged)


# Storage names accepted by the capability-based helpers.
DATASET_STORAGE_LABELS = frozenset(set(HDF5_UNITS) | {"orbital_hamiltonian", "orbital_eigenvectors",
                                                      "ipa_spectrum","rpa_spectrum", "shg_spectrum", "optical_gap"})


def _composite_selection(composite,stage,sections):
    large = composite.large_plan
    omat_rows, large_rows = [], []
    for section in sections:
        if section == "test":
            omat = np.flatnonzero(composite.split_codes == 2) if stage != "response" else []
            rows = [i for i, label in enumerate(large.split_values) if label == section
                    and _curriculum_role_matches(_large_curriculum_role(large.label_masks, i)[1], stage)]
        else:
            omat = getattr(composite, section + "_omat_indices")
            rows = getattr(composite, section + "_large_indices")
        omat_rows.append(np.asarray(omat, dtype=np.int64))
        large_rows.append(np.asarray(rows, dtype=np.int64))
    omat = np.unique(np.concatenate(omat_rows))
    rows = np.unique(np.concatenate(large_rows))
    return omat,rows
