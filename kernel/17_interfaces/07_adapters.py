

@dataclass(frozen=True)
class DatasetAdapter:
    """One file family. Machine readers see configurations, trainers consume native graphs.

    Custom readers yield Configuration instances in internal units. This is
    also the extension boundary for DFT trajectories with noncanonical columns.
    A streamed mixed archive keeps its original split, role and companion joins.
    """
    kind: str
    accepts: Callable
    reader: Optional[Callable] = None
    inspector: Optional[str] = None
    storage: str = "records"

    def can_handle(self,path):
        return bool(self.accepts(Path(path).expanduser()))

    def archive(self,cfg):
        return _mixed2d_archive_for_config(cfg) if self.storage=="archive" else None

    def target_manifest(self,path,*,companion=None,cls=None):
        cls = DatasetManifest if cls is None else cls
        if self.inspector:
            method = getattr(cls,self.inspector)
            return method(path,companion) if self.storage=="archive" else method(path)
        result = cls(source_kind=self.kind,paths=(str(Path(path).expanduser().resolve()),))
        elements = set()
        for c in self.reader(path):
            result.structure_count += 1
            elements.update(int(z) for z in c.atomic_numbers)
            result.domain_counts[int(sum(c.pbc))] += 1
            split = cls._split_name(c.properties.get("split",""))
            result.splits[split] = result.splits.get(split,0)+1
            train = int(split in ("train","unassigned"))
            for key,value in c.property_weights.items():
                label = _MANIFEST_STORAGE_ALIASES.get(key,key)
                if label not in result.available_labels or value<=0. or key not in c.properties:
                    continue
                observed = c.properties.get(key+"_mask",True)
                if not np.any(np.asarray(observed)&np.isfinite(c.properties[key])):
                    continue
                count = LabelSupport(train=train,strict=train,val=int(split=="val"),
                                     prototype=int(split=="prototype"))
                result.available_labels[label] = result.available_labels[label].merge(count)
        result.elements = tuple(sorted(elements))
        return cls._finish(result)

    def recommended_sockets(self,path,**kwargs):
        states = SocketRouter().resolve(self.target_manifest(path,**kwargs))
        return tuple(s.socket_id for s in states if s.enabled)

    def iter_records(self,path,*,split="train",mode=None,companion=None,seed=0,
                     cutoff=5.,z_table=None,joint_mass_rows=None):
        """Read one split as AtomicData. No sampling, label synthesis or inference."""
        if split not in ("train","val","test","all","unassigned","prototype"):
            raise ValueError(f"Unknown split {split!r}")
        sections = ("train","val","test") if split=="all" else (split,)
        if self.storage=="archive":
            stage = mode or _m2d_file_kind(path)
            stage = {"base":"ground","mass":"pretrain"}.get(stage,stage)
            a = Mixed2DArchive(path,stage,seed=seed,companion=companion,joint_mass_rows=joint_mass_rows)
            selection = np.unique(np.concatenate([_mixed2d_dataset_indices(a,s,seed=seed,
                         include_foundation=bool(a.joint_mass_rows)) for s in sections]))
            role = "joint" if a.pes and a.optical else "pes" if a.pes else "response"
            stream = Mixed2DGraphDataset(a,role,selection,z_table=z_table or AtomicNumberTable(a.zs),cutoff=cutoff)
        elif self.storage=="composite":
            stage = mode or "joint"
            p = prepare_composite_stream_plan(path,mode=stage,val_fraction=.1,seed=seed)
            i,j = _composite_selection(p,stage,sections)
            stream = CompositeAtomicDataDataset(p,i,j,z_table=z_table or AtomicNumberTable(p.elements),
                                                cutoff=cutoff,evaluate_observed=True)
        else:
            if z_table is None:
                z_table = AtomicNumberTable(self.target_manifest(path).elements)
            if self.storage=="hdf5":
                raw = iter_hdf5_configurations(path)
            elif self.storage=="extxyz":
                raw = load_extxyz_configurations(path,DatasetKeys(),require_energy=False,
                                                 require_forces=False,require_field=False)[0]
            else:
                raw = self.reader(path)
            for c in raw:
                assignment = DatasetManifest._split_name(c.properties.get("split",""))
                if split=="all" or split==assignment:
                    yield AtomicData.from_config(c,z_table=z_table,cutoff=cutoff)
            return
        try:
            for i in range(len(stream)):
                yield stream[i]
        finally:
            stream.close()


def _iter_reference_trajectory(path):
    """ASE single-point labels only. Never invoke the attached calculator."""
    from ase.io import iread
    from ase.stress import voigt_6_to_full_3x3_stress
    for i,atoms in enumerate(iread(str(path),index=":")):
        meta = dict(atoms.info)
        raw = getattr(atoms.calc,"results",{}) or {}
        props = {k:meta[k] for k in ("method_id","system_id","sample_id","split","energy_reference",
                 "group_id","total_charge","field","source","parent_id") if k in meta}
        props.setdefault("group_id",props.get("parent_id",Path(path).stem))
        props.setdefault("sample_id",f"{Path(path).stem}/{i}")
        weights = {}
        for key in ("energy","forces","stress","dipole","polarizability","charges","stress_sheet",
                    "stress_wire","binding_energy_areal","stiffness_sheet","band_gap","optical_gap",
                    "exciton_binding","static_polarizability_reduced","ionic_polarizability_reduced",
                    "relaxed_polarizability_reduced","ipa_spectrum","rpa_spectrum","bse_spectrum","shg_spectrum"):
            item = raw.get(key,meta.get(key,atoms.arrays.get(key)))
            if item is None:
                continue
            if key=="stress" and np.shape(item)==(6,):
                item = voigt_6_to_full_3x3_stress(item)
            props[key] = item
            weights[key] = float(meta.get(key+"_weight",1.))
            if key+"_mask" in meta:
                props[key+"_mask"] = meta[key+"_mask"]
            if key.endswith("_spectrum"):
                name = key.split("_")[0]+"_energy"
                props[name] = meta[name]
        yield Configuration(atomic_numbers=atoms.numbers.copy(),positions=atoms.positions.copy(),
             pbc=tuple(map(bool,atoms.pbc)),cell=atoms.cell.array.copy(),properties=props,property_weights=weights)


def _iter_reference_parquet(path):
    """Stream ColabFit OMat24 or normalized trajectories with explicit units.

    Native codes use incompatible conventions for stress and energy.
    In particular a trajectory field in kbar is not an ASE tensile stress.
    """
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    names = set(f.schema_arrow.names)
    metadata = f.schema_arrow.metadata or {}
    omat = {"atomic_forces","energy","configuration_id","atomic_numbers","cell","positions","pbc"}<=names
    if not omat and metadata.get(b"kai2_units")!=b"ase-eV-A-tensile":
        raise ValueError("Normalize the Parquet trajectory to ASE units and declare kai2_units=ase-eV-A-tensile")
    for rows in f.iter_batches(batch_size=256):
        for row in rows.to_pylist():
            if omat:
                c = _omat24_configuration_from_row(row,corpus_name=_omat24_corpus_name_from_path(str(path)))
            else:
                props = {k:row[k] for k in ("method_id","source","sample_id","energy_reference","parent_id",
                         "field","energy","forces","stress","stress_sheet","stress_wire","band_gap")
                         if row.get(k) is not None}
                group = row.get("group_id") or row.get("parent_id") or row.get("material_id")
                if group is None:
                    raise ValueError("A trajectory needs its parent material to prevent split leakage")
                props["group_id"] = str(group)
                props["split"] = row.get("split") or stable_split(str(group))
                weights = {k:1. for k in ("energy","forces","stress","stress_sheet","stress_wire","band_gap")
                           if k in props}
                c = Configuration(atomic_numbers=np.array(row["atomic_numbers"],int),
                    positions=np.asarray(row["positions"],float).reshape(-1,3),
                    cell=np.asarray(row["cell"],float).reshape(3,3),pbc=tuple(map(bool,row["pbc"])),
                    properties=props,property_weights=weights)
                _validate_configuration(c,context=str(path))
            yield c


def register_dataset_adapter(adapter,*,first=False):
    """Register a custom ``DatasetAdapter`` into the global archive discovery registry."""
    if not isinstance(adapter,DatasetAdapter) or any(d.kind==adapter.kind for d in _DATASET_ADAPTERS):
        raise ValueError("Adapters need distinct identifiers")
    if adapter.storage=="records" and not callable(adapter.reader):
        raise ValueError("A trajectory adapter requires a record reader")
    _DATASET_ADAPTERS.insert(0 if first else len(_DATASET_ADAPTERS),adapter)


def dataset_adapter(path):
    """Return the first registered ``DatasetAdapter`` able to read ``path``."""
    for a in _DATASET_ADAPTERS:
        if a.can_handle(path):
            return a
    return _XYZ_ADAPTER


_DATASET_ADAPTERS = [
    DatasetAdapter("mixed2d_archive",lambda p:_is_hdf5_path(str(p)) and _m2d_file_kind(p) is not None,
                   inspector="_inspect_archive",storage="archive"),
    DatasetAdapter("composite_hdf5",lambda p:_is_hdf5_path(str(p)) and _is_composite_hdf5_path(str(p)),
                   inspector="_inspect_composite",storage="composite"),
    DatasetAdapter("unified_hdf5",lambda p:_is_hdf5_path(str(p)),inspector="_inspect_unified_hdf5",storage="hdf5"),
    DatasetAdapter("ase_trajectory",lambda p:p.suffix.lower()==".traj",reader=_iter_reference_trajectory),
    DatasetAdapter("parquet",lambda p:p.suffix.lower()==".parquet",reader=_iter_reference_parquet),
]
_XYZ_ADAPTER = DatasetAdapter("extxyz",lambda p:p.name.lower().endswith((".xyz",".xyz.gz",".extxyz",".extxyz.gz")),
                              storage="extxyz",inspector="_inspect_extxyz")


def inspect_dataset_manifest(path: Any, companion: Optional[str] = None) -> DatasetManifest:
    """Module-level alias of DatasetManifest.inspect for scripts."""
    return DatasetManifest.inspect(path, companion)


# ---------------------------------------------------------------------------
# Socket router
# ---------------------------------------------------------------------------
# Weights that are not owned by a physics socket. They stay on the Losses
# page and are gated only by their own labels.
NON_SOCKET_LOSS_FIELDS: Dict[str, Tuple[str, ...]] = {
    "w_waloss": ("wavefunction",),
    "w_coupling_consistency": (),
}
# Default weights of the supplementary targets added to the unified loss
# card. The values reuse the validated archive weights (_M2D_TARGETS) and the
# dimensional-stress defaults; the legacy 3D weights keep their old defaults.
SOCKET_LOSS_DEFAULTS: Dict[str, float] = {
    "w_stress_sheet": _train_config_default("w_stress_sheet"),
    "w_stress_wire": _train_config_default("w_stress_wire"),
    "w_binding_energy_areal": float(_M2D_WEIGHTS["binding_energy_areal"]),
    "w_stiffness_sheet": float(_M2D_WEIGHTS["stiffness_sheet"]),
    "w_static_polarizability_reduced": float(_M2D_WEIGHTS["electronic"]),
    "w_alpha_static": 1.0,
    "w_ionic_dielectric": float(_M2D_WEIGHTS["ionic"]),
    "w_relaxed_dielectric": float(_M2D_WEIGHTS["relaxed"]),
    "w_ipa": _train_config_default("w_ipa"),
    "w_rpa": float(_M2D_WEIGHTS["rpa"]),
    "w_bse": float(_M2D_WEIGHTS["bse"]),
    "w_shg": float(_M2D_WEIGHTS["shg"]),
    "w_exciton_binding": float(_M2D_WEIGHTS["exciton_binding"]),
    **{key: _train_config_default(key) for key in _GAP_LOSS_FIELDS},
}
# Register a non-core, non-reserved SocketUISpec to expose it in both GUI panels
# and to gate its declared Losses fields. Use this map only for sockets with an
# independent ModelConfig.enable_* flag and a corresponding architecture control.
SOCKET_MODEL_FLAGS: Dict[str, str] = {
    "electrostatics_qeq": "enable_qeq",
    "d4_dispersion": "enable_d4",
    "spin_hamiltonian": "enable_spin",
}
_GUI_SOCKET_DEPENDENT_SWITCHES = {
    "electrostatics_qeq": "enable_pme",
    "spin_hamiltonian": "enable_dmi",
}

_UI_SOCKET_REGISTRY: Optional[SocketRegistry] = None


def build_socket_ui_registry() -> SocketRegistry:
    """Registry with the same SocketUISpec objects as a model, built once.

    The GUI needs the declarations and backend availability before any model
    exists. The heavy optional layers (QEq, D4, spin) are passed as None;
    ``backend_available()`` answers for them. Construction uses a forked RNG
    so the global seed of a later training run is untouched.
    """
    global _UI_SOCKET_REGISTRY
    if _UI_SOCKET_REGISTRY is None:
        cfg = ModelConfig(num_channels=4, num_radial_basis=2, num_interactions=1)
        with torch.random.fork_rng(devices=[]):
            host = SimpleNamespace(
                cfg=cfg, ground=None, qeq=None, d4=None, spin_layer=None,
                optical=UniversalOpticalKernel(4, count=2))
            _UI_SOCKET_REGISTRY = build_default_socket_registry(host)
    return _UI_SOCKET_REGISTRY
